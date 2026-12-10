use crate::dag::{ModelDag, OperatorNode, SubgraphDag};

use super::lm::{find_longest_residual_seed, infer_unfused_mlp_intermediate, trace_residual_spine};
use super::pipeline::primary_output_port;
use super::quant::summarize_model_weights;
use super::{NormKind, PerLayerEmbedderArch, VisionEncoderArch, VisionLayerArch};

// ---------------------------------------------------------------------------
// Vision Encoder & Per-Layer Embedder Recovery
// ---------------------------------------------------------------------------

pub(super) fn analyze_vision_encoder(
  model: &ModelDag,
  adapter: Option<&ModelDag>,
) -> Option<VisionEncoderArch> {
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
  let seed = find_longest_residual_seed(sg, true)?;
  let stream_shape = sg.tensors.get(seed)?.shape.clone();
  let spine = trace_residual_spine(sg, seed, &stream_shape);
  if spine.is_empty() {
    return None;
  }

  let hidden_size = stream_shape
    .last()
    .copied()
    .and_then(|d| usize::try_from(d).ok());
  let patch_count = if stream_shape.len() == 2 {
    usize::try_from(stream_shape[0]).ok()
  } else if stream_shape.len() == 3 {
    usize::try_from(stream_shape[1]).ok()
  } else {
    None
  };

  // Pair ViT Transformer (Attention, MLP) residual segments, skipping stem patch/pos-embed ADDs.
  let mut layers = Vec::new();
  let mut num_heads = None;
  let mut head_dim = None;
  let mut mlp_dim = None;
  let mut mlp_activation = None;
  let mut norm_kind = None;

  let is_vit_attn = |ops: &[&OperatorNode]| {
    (ops.iter().any(|o| o.op_name == "BATCH_MATMUL") && ops.iter().any(|o| o.op_name == "SOFTMAX"))
      || ops.iter().any(|o| {
        o.composite.as_ref().is_some_and(|c| {
          c.name == "odml.sdpa_transposed" || c.name == "odml.scaled_dot_product_attention"
        })
      })
  };
  let is_vit_mlp = |ops: &[&OperatorNode]| {
    ops.iter().any(|o| {
      o.op_name == "GELU"
        || o.op_name == "LOGISTIC"
        || o
          .composite
          .as_ref()
          .is_some_and(|c| c.name == "odml.swiglu" || c.name == "odml.geglu")
    }) && ops.iter().any(|o| o.op_name == "FULLY_CONNECTED")
  };

  let mut idx = 0;
  while idx < spine.len() {
    let seg_a = &spine[idx];
    let ops_a: Vec<&OperatorNode> = seg_a
      .op_indices
      .iter()
      .filter_map(|&i| sg.operators.get(i))
      .collect();
    if !is_vit_attn(&ops_a) {
      idx += 1;
      continue;
    }

    if norm_kind.is_none() {
      norm_kind = detect_vit_norm_kind(&ops_a);
    }
    if num_heads.is_none() || head_dim.is_none() {
      let (nh, hd) = infer_vit_heads(sg, &ops_a, hidden_size);
      if num_heads.is_none() {
        num_heads = nh;
      }
      if head_dim.is_none() {
        head_dim = hd;
      }
    }

    let (mlp_range, layer_end) = if let Some(seg_b) = spine.get(idx + 1) {
      let ops_b: Vec<&OperatorNode> = seg_b
        .op_indices
        .iter()
        .filter_map(|&i| sg.operators.get(i))
        .collect();
      if is_vit_mlp(&ops_b) {
        if mlp_dim.is_none() {
          mlp_dim = infer_unfused_mlp_intermediate(sg, &ops_b);
        }
        if mlp_activation.is_none() {
          if let Some(gelu_op) = ops_b.iter().find(|o| o.op_name == "GELU") {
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
            mlp_activation = Some(label.to_owned());
          } else if ops_b.iter().any(|o| o.op_name == "LOGISTIC") {
            mlp_activation = Some("silu".to_owned());
          }
        }
        idx += 2;
        (Some(seg_b.op_range), seg_b.op_range.1)
      } else {
        idx += 1;
        (None, seg_a.op_range.1)
      }
    } else {
      idx += 1;
      (None, seg_a.op_range.1)
    };

    let layer_idx = layers.len();
    layers.push(VisionLayerArch {
      layer_index: layer_idx,
      op_range: (seg_a.op_range.0, layer_end),
      attn_op_range: seg_a.op_range,
      mlp_op_range: mlp_range,
    });
  }

  let has_2d_rope = sg.operators.iter().any(|o| o.op_name == "COS")
    && sg.operators.iter().any(|o| o.op_name == "SIN");
  let input_shapes = model
    .signatures
    .first()
    .map(|sig| {
      sig
        .inputs
        .iter()
        .filter_map(|p| {
          sg.tensors
            .get(p.tensor_index)
            .map(|t| (p.name.clone(), t.shape.clone()))
        })
        .collect()
    })
    .unwrap_or_default();
  let output_shape = primary_output_port(model).map(|(_, _, shape)| shape);
  let adapter_section_index = adapter.and_then(|a| a.section_index);
  let adapter_output_shape = adapter.and_then(primary_output_port).map(|(_, _, s)| s);

  let metrics = summarize_model_weights(model);

  Some(VisionEncoderArch {
    section_index: model.section_index,
    canonical_signature: sig_key,
    canonical_subgraph: sg_idx,
    num_layers: layers.len(),
    hidden_size,
    num_heads,
    head_dim,
    mlp_dim,
    mlp_activation,
    norm_kind,
    has_2d_rope,
    patch_count,
    input_shapes,
    output_shape,
    adapter_section_index,
    adapter_output_shape,
    layers,
    weight_bytes: metrics.total_bytes,
    estimated_params: metrics.total_params,
  })
}

pub(super) fn detect_vit_norm_kind(ops: &[&OperatorNode]) -> Option<NormKind> {
  if ops.iter().any(|o| {
    o.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.rms_norm")
  }) {
    return Some(NormKind::RmsNorm);
  }
  let has_mean = ops.iter().any(|o| o.op_name == "MEAN");
  let has_sub = ops.iter().any(|o| o.op_name == "SUB");
  let has_rsqrt = ops.iter().any(|o| o.op_name == "RSQRT");
  if has_mean && has_sub && has_rsqrt {
    Some(NormKind::LayerNorm)
  } else if has_mean && has_rsqrt {
    Some(NormKind::RmsNorm)
  } else {
    None
  }
}

pub(super) fn infer_vit_heads(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  hidden_size: Option<usize>,
) -> (Option<usize>, Option<usize>) {
  let mut fallback = (None, None);
  for op in ops {
    if op.op_name == "RESHAPE"
      && let Some(Some(out_t)) = op.outputs.first()
      && let Some(t) = sg.tensors.get(*out_t)
      && t.shape.len() == 4
      && t.shape[0] == 1
    {
      let d2 = usize::try_from(t.shape[2]).ok();
      let d3 = usize::try_from(t.shape[3]).ok();
      if let (Some(h), Some(hd)) = (d2, d3)
        && (4..=64).contains(&h)
        && (32..=256).contains(&hd)
      {
        if hidden_size.is_some_and(|hs| h * hd == hs) {
          return (Some(h), Some(hd));
        }
        if fallback.0.is_none() {
          fallback = (Some(h), Some(hd));
        }
      }
    }
  }
  fallback
}

pub(super) fn analyze_per_layer_embedder(model: &ModelDag) -> PerLayerEmbedderArch {
  let (signature, sg_idx) = match model.signatures.first() {
    Some(sig) => (sig.signature_key.clone(), sig.subgraph_index),
    None => ("main".to_owned(), 0),
  };
  let sg = model.subgraphs.get(sg_idx);
  let input_shape = model
    .signatures
    .first()
    .and_then(|sig| sig.inputs.first())
    .and_then(|p| sg.and_then(|s| s.tensors.get(p.tensor_index)))
    .map(|t| t.shape.clone());
  let output_shape = primary_output_port(model).map(|(_, _, s)| s);
  let ngram_window = input_shape
    .as_ref()
    .and_then(|s| s.last().copied())
    .and_then(|d| usize::try_from(d).ok())
    .filter(|&n| n > 1);
  let num_lookup_tables = sg.map_or(0, |s| {
    s.operators
      .iter()
      .filter(|o| o.op_name == "EMBEDDING_LOOKUP" || o.op_name == "GATHER")
      .count()
  });
  let metrics = summarize_model_weights(model);

  PerLayerEmbedderArch {
    section_index: model.section_index,
    signature,
    input_shape,
    output_shape,
    ngram_window,
    num_lookup_tables,
    weight_bytes: metrics.total_bytes,
    estimated_params: metrics.total_params,
  }
}
