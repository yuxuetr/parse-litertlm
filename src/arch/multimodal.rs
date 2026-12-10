use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::dag::{ModelDag, OperatorNode, SubgraphDag};

use super::lm::{
  analyze_language_model, find_longest_residual_seed, infer_unfused_mlp_intermediate,
  trace_residual_spine,
};
use super::pipeline::primary_output_port;
use super::quant::{collect_quant_aux_tensors, format_tensor_quant, summarize_model_weights};
use super::vision::{detect_vit_norm_kind, infer_vit_heads};
use super::{
  AudioEncoderArch, AudioEncoderKind, AudioLayerArch, ComponentRole, MtpDrafterArch,
  MultimodalAdapterArch, NormInfo, NormKind, NormPlacement, ProjectionInfo, attr_f64, attr_usize,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioSegKind {
  Attn,
  Conv,
  Ffn,
  Other,
}

/// Recovers block-level structure (Conformer or Transformer layers, stem subsampling convs,
/// depthwise conv kernel, heads, FFN dim, norms) for an `AudioEncoder` component.
pub(super) fn analyze_audio_encoder(
  model: &ModelDag,
  frontend: Option<&ModelDag>,
  adapter: Option<&ModelDag>,
) -> Option<AudioEncoderArch> {
  let (sig_key, sg_idx) = match model.signatures.first() {
    Some(sig) => (sig.signature_key.clone(), sig.subgraph_index),
    None => {
      let sg = model.subgraphs.first()?;
      (
        sg.name.clone().unwrap_or_else(|| "main".to_owned()),
        sg.index,
      )
    }
  };
  let sg = model.subgraphs.get(sg_idx)?;
  if sg.operators.is_empty() {
    return None;
  }

  let mut hidden_size = None;
  let mut num_heads = None;
  let mut head_dim = None;
  let mut ffn_dim = None;
  let mut conv_kernel_size = None;
  let mut norm_kind = None;
  let mut layers = Vec::new();

  if let Some(seed) = find_longest_residual_seed(sg, true)
    && let Some(seed_t) = sg.tensors.get(seed)
  {
    let stream_shape = seed_t.shape.clone();
    hidden_size = stream_shape
      .last()
      .copied()
      .and_then(|d| usize::try_from(d).ok());
    let spine = trace_residual_spine(sg, seed, &stream_shape);

    let classified: Vec<(AudioSegKind, Vec<&OperatorNode>, Option<usize>)> = spine
      .iter()
      .map(|seg| {
        let ops: Vec<&OperatorNode> = seg
          .op_indices
          .iter()
          .filter_map(|&i| sg.operators.get(i))
          .collect();
        let (kind, ksize) = classify_audio_segment(sg, &ops);
        (kind, ops, ksize)
      })
      .collect();

    let mut i = 0;
    while i < spine.len() {
      let (k0, ops0, _) = &classified[i];
      // Macaron Conformer starts with half-step FFN1 immediately before Attention.
      let (ffn1_range, attn_idx) = if *k0 == AudioSegKind::Ffn
        && classified
          .get(i + 1)
          .is_some_and(|(k, _, _)| *k == AudioSegKind::Attn)
      {
        if ffn_dim.is_none() {
          ffn_dim = infer_unfused_mlp_intermediate(sg, ops0);
        }
        if norm_kind.is_none() {
          norm_kind = detect_vit_norm_kind(ops0);
        }
        (Some(spine[i].op_range), i + 1)
      } else if *k0 == AudioSegKind::Attn {
        (None, i)
      } else {
        i += 1;
        continue;
      };

      let attn_seg = &spine[attn_idx];
      let attn_ops = &classified[attn_idx].1;
      if norm_kind.is_none() {
        norm_kind = detect_vit_norm_kind(attn_ops);
      }
      if num_heads.is_none() || head_dim.is_none() {
        let (nh, hd) = infer_audio_heads(sg, attn_ops, hidden_size);
        if num_heads.is_none() {
          num_heads = nh;
        }
        if head_dim.is_none() {
          head_dim = hd;
        }
      }

      let mut cursor = attn_idx + 1;
      let mut conv_range = None;
      let mut layer_conv_k = None;
      if let Some((AudioSegKind::Conv, conv_ops, ksize)) = classified.get(cursor) {
        conv_range = Some(spine[cursor].op_range);
        layer_conv_k = *ksize;
        if conv_kernel_size.is_none() {
          conv_kernel_size = *ksize;
        }
        if norm_kind.is_none() {
          norm_kind = detect_vit_norm_kind(conv_ops);
        }
        cursor += 1;
      }

      let mut ffn2_range = None;
      if let Some((AudioSegKind::Ffn, ffn2_ops, _)) = classified.get(cursor) {
        // Avoid swallowing the next Macaron Conformer layer's FFN1 if there is already a
        // trailing FFN or if a single FFN sits directly before the next Attention without a Conv
        // and we already matched FFN1? Actually in Macaron Conformer each layer has FFN2 followed
        // by next layer's FFN1 (two consecutive FFNs), so consuming one FFN as FFN2 leaves the
        // second FFN as the next layer's FFN1!
        ffn2_range = Some(spine[cursor].op_range);
        if ffn_dim.is_none() {
          ffn_dim = infer_unfused_mlp_intermediate(sg, ffn2_ops);
        }
        if norm_kind.is_none() {
          norm_kind = detect_vit_norm_kind(ffn2_ops);
        }
        cursor += 1;
      }

      let start = ffn1_range.map_or(attn_seg.op_range.0, |r| r.0);
      let end = ffn2_range
        .map(|r| r.1)
        .or(conv_range.map(|r| r.1))
        .unwrap_or(attn_seg.op_range.1);

      let layer_index = layers.len();
      layers.push(AudioLayerArch {
        layer_index,
        op_range: (start, end),
        ffn1_op_range: ffn1_range,
        attn_op_range: Some(attn_seg.op_range),
        conv_op_range: conv_range,
        ffn2_op_range: ffn2_range,
        conv_kernel: layer_conv_k,
      });

      i = cursor;
    }
  }

  let first_layer_start = layers
    .first()
    .map_or(sg.operators.len(), |layer| layer.op_range.0);
  let subsampling_conv_layers = sg
    .operators
    .iter()
    .take(first_layer_start)
    .filter(|o| matches!(o.op_name.as_str(), "CONV_2D" | "DEPTHWISE_CONV_2D"))
    .count();

  let kind = if layers.iter().any(|l| l.conv_op_range.is_some()) || conv_kernel_size.is_some() {
    AudioEncoderKind::Conformer
  } else if !layers.is_empty() {
    AudioEncoderKind::Transformer
  } else {
    AudioEncoderKind::Unknown
  };

  let has_relative_or_rotary_pos = (sg.operators.iter().any(|o| o.op_name == "COS")
    && sg.operators.iter().any(|o| o.op_name == "SIN"))
    || sg.operators.iter().any(|o| {
      o.composite
        .as_ref()
        .is_some_and(|c| c.name.contains("rope") || c.name.contains("rel_pos"))
    });

  let input_shapes = collect_signature_port_shapes(model, sg, true);
  let output_shape = primary_output_port(model).map(|(_, _, shape)| shape);
  let frontend_section_index = frontend.and_then(|f| f.section_index);
  let adapter_section_index = adapter.and_then(|a| a.section_index);
  let adapter_output_shape = adapter.and_then(primary_output_port).map(|(_, _, s)| s);
  let metrics = summarize_model_weights(model);

  Some(AudioEncoderArch {
    section_index: model.section_index,
    canonical_signature: sig_key,
    canonical_subgraph: sg_idx,
    kind,
    num_layers: layers.len(),
    hidden_size,
    num_heads,
    head_dim,
    ffn_dim,
    conv_kernel_size,
    subsampling_conv_layers,
    norm_kind,
    has_relative_or_rotary_pos,
    input_shapes,
    output_shape,
    frontend_section_index,
    adapter_section_index,
    adapter_output_shape,
    layers,
    weight_bytes: metrics.total_bytes,
    estimated_params: metrics.total_params,
  })
}

fn classify_audio_segment(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
) -> (AudioSegKind, Option<usize>) {
  let is_attn = (ops.iter().any(|o| o.op_name == "BATCH_MATMUL")
    && ops.iter().any(|o| o.op_name == "SOFTMAX"))
    || ops.iter().any(|o| {
      o.composite.as_ref().is_some_and(|c| {
        c.name == "odml.sdpa_transposed" || c.name == "odml.scaled_dot_product_attention"
      })
    });
  if is_attn {
    return (AudioSegKind::Attn, None);
  }

  if let Some(ksize) = detect_conv_module_kernel(sg, ops) {
    return (AudioSegKind::Conv, Some(ksize));
  }
  if ops.iter().any(|o| {
    o.op_name == "DEPTHWISE_CONV_2D"
      || o
        .composite
        .as_ref()
        .is_some_and(|c| c.name.contains("conv"))
  }) {
    return (AudioSegKind::Conv, None);
  }

  let fc_count = ops
    .iter()
    .filter(|o| o.op_name == "FULLY_CONNECTED")
    .count();
  let has_act = ops.iter().any(|o| {
    matches!(
      o.op_name.as_str(),
      "GELU" | "LOGISTIC" | "RELU" | "RELU6" | "HARD_SWISH"
    ) || o
      .composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.swiglu" || c.name == "odml.geglu")
  });
  if fc_count >= 2 || (fc_count >= 1 && has_act) {
    return (AudioSegKind::Ffn, None);
  }

  (AudioSegKind::Other, None)
}

fn detect_conv_module_kernel(sg: &SubgraphDag, ops: &[&OperatorNode]) -> Option<usize> {
  for op in ops {
    if let Some(comp) = &op.composite
      && comp.name.contains("conv")
      && let Some(k) = attr_usize(comp.attributes.as_ref(), "kernel_size")
      && k > 1
    {
      return Some(k);
    }
    if matches!(op.op_name.as_str(), "DEPTHWISE_CONV_2D" | "CONV_2D")
      && let Some(Some(w_idx)) = op.inputs.get(1)
      && let Some(w) = sg.tensors.get(*w_idx)
      && w.shape.len() == 4
    {
      // TFLite CONV_2D: [out_c, kh, kw, in_c]; DEPTHWISE_CONV_2D: [1, kh, kw, out_c].
      let kh = usize::try_from(w.shape[1]).ok().unwrap_or(0);
      let kw = usize::try_from(w.shape[2]).ok().unwrap_or(0);
      let k = kh.max(kw);
      if k > 1 {
        return Some(k);
      }
    }
  }
  None
}

fn infer_audio_heads(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  hidden_size: Option<usize>,
) -> (Option<usize>, Option<usize>) {
  // Check fused SDPA composite inputs first: Q tensor is typically `[B, T, H, D]`.
  for op in ops {
    if let Some(comp) = &op.composite
      && matches!(
        comp.name.as_str(),
        "odml.scaled_dot_product_attention" | "odml.sdpa_transposed"
      )
      && let Some(Some(q_idx)) = op.inputs.first()
      && let Some(q) = sg.tensors.get(*q_idx)
      && q.shape.len() == 4
    {
      let h = usize::try_from(q.shape[2]).ok();
      let hd = usize::try_from(q.shape[3]).ok();
      if h.is_some() && hd.is_some() {
        return (h, hd);
      }
    }
  }
  infer_vit_heads(sg, ops, hidden_size)
}

/// Recovers Multi-Token Prediction speculative drafter (`tf_lite_mtp_drafter` / `tf_lite_mtp_aux`)
/// fusion projections, Transformer layers, and optional LM head.
pub(super) fn analyze_mtp_drafter(model: &ModelDag) -> Option<MtpDrafterArch> {
  let lm_opt = analyze_language_model(model, None);
  let (sig_key, sg_idx) = match (&lm_opt, model.signatures.first()) {
    (Some(lm), _) => (lm.canonical_signature.clone(), lm.canonical_subgraph),
    (None, Some(sig)) => (sig.signature_key.clone(), sig.subgraph_index),
    (None, None) => {
      let sg = model.subgraphs.first()?;
      (
        sg.name.clone().unwrap_or_else(|| "main".to_owned()),
        sg.index,
      )
    }
  };
  let sg = model.subgraphs.get(sg_idx)?;
  if sg.operators.is_empty() {
    return None;
  }

  let input_shapes = collect_signature_port_shapes(model, sg, true);
  let output_shapes = collect_signature_port_shapes(model, sg, false);

  let first_layer_start = lm_opt
    .as_ref()
    .and_then(|lm| lm.layers.first().map(|l| l.op_range.0))
    .unwrap_or(sg.operators.len());

  let quant_aux = collect_quant_aux_tensors(sg);
  let pre_ops: Vec<&OperatorNode> = sg.operators.iter().take(first_layer_start).collect();
  let fusion_projections = collect_named_fc_projections(sg, &pre_ops, &quant_aux, "fusion_proj");

  let (layers, hidden_size, vocab_size, head) = match lm_opt {
    Some(lm) => (
      lm.layers,
      lm.dimensions.hidden_size,
      lm.dimensions.vocab_size,
      lm.head,
    ),
    None => (Vec::new(), None, None, None),
  };

  let hidden_size = hidden_size.or_else(|| {
    input_shapes
      .values()
      .find_map(|s| s.last().copied().and_then(|d| usize::try_from(d).ok()))
  });

  let metrics = summarize_model_weights(model);

  Some(MtpDrafterArch {
    section_index: model.section_index,
    canonical_signature: sig_key,
    canonical_subgraph: sg_idx,
    num_layers: layers.len(),
    hidden_size,
    vocab_size,
    input_shapes,
    output_shapes,
    fusion_projections,
    layers,
    head,
    weight_bytes: metrics.total_bytes,
    estimated_params: metrics.total_params,
  })
}

/// Recovers pooling/downsampling ops, norms, activation, and projection matrices of a
/// multimodal adapter (`VisionAdapter` or `AudioAdapter`).
pub(super) fn analyze_multimodal_adapter(
  model: &ModelDag,
  role: ComponentRole,
) -> Option<MultimodalAdapterArch> {
  let (sig_key, sg_idx) = match model.signatures.first() {
    Some(sig) => (sig.signature_key.clone(), sig.subgraph_index),
    None => {
      let sg = model.subgraphs.first()?;
      (
        sg.name.clone().unwrap_or_else(|| "main".to_owned()),
        sg.index,
      )
    }
  };
  let sg = model.subgraphs.get(sg_idx)?;
  if sg.operators.is_empty() {
    return None;
  }

  let input_shape = model
    .signatures
    .first()
    .and_then(|sig| sig.inputs.first())
    .and_then(|p| sg.tensors.get(p.tensor_index))
    .or_else(|| sg.inputs.first().and_then(|&idx| sg.tensors.get(idx)))
    .map(|t| t.shape.clone());
  let output_shape = primary_output_port(model).map(|(_, _, s)| s).or_else(|| {
    sg.outputs
      .first()
      .and_then(|&idx| sg.tensors.get(idx))
      .map(|t| t.shape.clone())
  });

  let input_dim = input_shape
    .as_ref()
    .and_then(|s| s.last().copied())
    .and_then(|d| usize::try_from(d).ok());
  let output_dim = output_shape
    .as_ref()
    .and_then(|s| s.last().copied())
    .and_then(|d| usize::try_from(d).ok());

  let all_ops: Vec<&OperatorNode> = sg.operators.iter().collect();
  let has_unfused_norm =
    all_ops.iter().any(|o| o.op_name == "RSQRT") && all_ops.iter().any(|o| o.op_name == "MEAN");

  let mut pooling_seen: BTreeSet<String> = BTreeSet::new();
  for op in &all_ops {
    match op.op_name.as_str() {
      "AVERAGE_POOL_2D" | "MAX_POOL_2D" | "CONV_2D" | "DEPTHWISE_CONV_2D" | "SPACE_TO_DEPTH" => {
        pooling_seen.insert(op.op_name.clone());
      }
      "MEAN" if !has_unfused_norm => {
        pooling_seen.insert("MEAN".to_owned());
      }
      _ => {}
    }
  }

  let activation = detect_adapter_activation(&all_ops);
  let norms = detect_adapter_norms(&all_ops);
  let quant_aux = collect_quant_aux_tensors(sg);
  let projections = collect_named_fc_projections(sg, &all_ops, &quant_aux, "adapter_proj");
  let metrics = summarize_model_weights(model);

  Some(MultimodalAdapterArch {
    role,
    section_index: model.section_index,
    canonical_signature: sig_key,
    canonical_subgraph: sg_idx,
    input_shape,
    output_shape,
    input_dim,
    output_dim,
    pooling_ops: pooling_seen.into_iter().collect(),
    activation,
    norms,
    projections,
    weight_bytes: metrics.total_bytes,
    estimated_params: metrics.total_params,
  })
}

fn detect_adapter_activation(ops: &[&OperatorNode]) -> Option<String> {
  for op in ops {
    if let Some(comp) = &op.composite {
      if comp.name == "odml.swiglu" {
        return Some("swiglu".to_owned());
      }
      if comp.name == "odml.geglu" {
        return Some("geglu".to_owned());
      }
    }
  }
  if let Some(gelu_op) = ops.iter().find(|o| o.op_name == "GELU") {
    let label = match gelu_op
      .builtin_options
      .as_ref()
      .and_then(|v| v.get("approximate"))
      .and_then(serde_json::Value::as_bool)
    {
      Some(true) => "gelu(approx)",
      Some(false) => "gelu(exact)",
      None => "gelu",
    };
    return Some(label.to_owned());
  }
  if ops.iter().any(|o| o.op_name == "LOGISTIC") {
    return Some("silu".to_owned());
  }
  if ops.iter().any(|o| o.op_name == "RELU") {
    return Some("relu".to_owned());
  }
  None
}

fn detect_adapter_norms(ops: &[&OperatorNode]) -> Vec<NormInfo> {
  let first_fc = ops
    .iter()
    .find(|o| o.op_name == "FULLY_CONNECTED")
    .map(|o| o.index);
  let mut norms = Vec::new();
  for op in ops {
    if let Some(comp) = &op.composite
      && comp.name == "odml.rms_norm"
    {
      let placement = if first_fc.is_none_or(|fc| op.index < fc) {
        NormPlacement::Pre
      } else {
        NormPlacement::Post
      };
      norms.push(NormInfo {
        kind: NormKind::RmsNorm,
        epsilon: attr_f64(comp.attributes.as_ref(), "epsilon"),
        placement,
      });
    }
  }
  if norms.is_empty()
    && let Some(kind) = detect_vit_norm_kind(ops)
  {
    norms.push(NormInfo {
      kind,
      epsilon: None,
      placement: NormPlacement::Pre,
    });
  }
  norms
}

fn collect_named_fc_projections(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  quant_aux: &HashSet<usize>,
  prefix: &str,
) -> Vec<ProjectionInfo> {
  let fc_ops: Vec<&OperatorNode> = ops
    .iter()
    .copied()
    .filter(|o| o.op_name == "FULLY_CONNECTED")
    .collect();
  let mut projs = Vec::new();
  for (idx, op) in fc_ops.iter().enumerate() {
    let Some(Some(w_idx)) = op.inputs.get(1) else {
      continue;
    };
    let Some(w) = sg.tensors.get(*w_idx) else {
      continue;
    };
    if w.shape.len() != 2 {
      continue;
    }
    let role = if fc_ops.len() > 1 && idx + 1 == fc_ops.len() {
      "out_proj".to_owned()
    } else {
      format!("{prefix}_{idx}")
    };
    projs.push(ProjectionInfo {
      role,
      weight_shape: w.shape.clone(),
      quant: format_tensor_quant(w, quant_aux.contains(&w.index)),
      weight_bytes: w.storage.size_bytes(),
    });
  }
  projs
}

fn collect_signature_port_shapes(
  model: &ModelDag,
  sg: &SubgraphDag,
  inputs: bool,
) -> BTreeMap<String, Vec<i32>> {
  let Some(sig) = model.signatures.first() else {
    return BTreeMap::new();
  };
  let ports = if inputs { &sig.inputs } else { &sig.outputs };
  ports
    .iter()
    .filter_map(|p| {
      sg.tensors
        .get(p.tensor_index)
        .map(|t| (p.name.clone(), t.shape.clone()))
    })
    .collect()
}
