use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::dag::{
  DecodedCustomOptions, ModelDag, OperatorNode, SmallConstantValue, SubgraphDag, TensorRole,
};
use crate::proto::{AttentionMaskSettingsInfo, StateBufferType};

use super::pipeline::select_canonical_lm_signature;
use super::quant::{
  collect_quant_aux_tensors, compute_ops_weight_metrics, format_tensor_quant, physical_weight_key,
};
use super::{
  EmbeddingSource, FfnBlock, FfnKind, GatedDeltaInfo, InterLayerBlock, InterLayerKind, KvCacheInfo,
  LanguageModelArch, LayerScheduleRun, LmHeadInfo, MixerBlock, MixerKind, ModelDimensions, MoeInfo,
  NormInfo, NormKind, NormPlacement, ProjectionInfo, QsaIndexerInfo, ResidualStreamInfo,
  ResidualStreamKind, RopeInfo, SharedExpertInfo, SpecialOperatorSummary, StemInfo,
  TransformerLayerArch, attr_bool, attr_f64, attr_i64, attr_string, attr_usize,
  collect_unique_sorted, shape_numel,
};

// ---------------------------------------------------------------------------
// Language Model Residual Spine Recovery
// ---------------------------------------------------------------------------

pub(super) struct SpineSegment {
  pub(super) input_tensor: usize,
  pub(super) output_tensor: usize,
  pub(super) add_op_index: usize,
  pub(super) op_indices: Vec<usize>,
  pub(super) op_range: (usize, usize),
}

pub(super) fn analyze_language_model(
  model: &ModelDag,
  attention_mask: Option<&AttentionMaskSettingsInfo>,
) -> Option<LanguageModelArch> {
  let (canonical_sig_key, canonical_sg_idx) = match select_canonical_lm_signature(model) {
    Some(sig) => (sig.signature_key.clone(), sig.subgraph_index),
    None => {
      let sg = model.subgraphs.first()?;
      (
        sg.name.clone().unwrap_or_else(|| "subgraph_0".to_owned()),
        sg.index,
      )
    }
  };
  let sg = model.subgraphs.get(canonical_sg_idx)?;
  let quant_aux = collect_quant_aux_tensors(sg);

  // Map tensor_index -> signature port name for authoritative naming.
  let mut port_names: HashMap<usize, String> = HashMap::new();
  if let Some(sig) = model
    .signatures
    .iter()
    .find(|s| s.subgraph_index == canonical_sg_idx && s.signature_key == canonical_sig_key)
  {
    for p in sig.inputs.iter().chain(&sig.outputs) {
      port_names.insert(p.tensor_index, p.name.clone());
    }
  }

  let special_operators = collect_special_operators(model, sg);

  // Locate embedding entry tensor and detect optional multi-stream expansion.
  let (embed_seed, embed_source, embed_weight_tensor) = find_lm_embedding_seed(sg, &port_names);
  let (stream_seed, mut residual_stream) = match embed_seed {
    Some(seed) => detect_residual_stream_seed(sg, seed),
    None => match find_longest_residual_seed(sg, false) {
      Some(seed) => (
        seed,
        ResidualStreamInfo {
          kind: ResidualStreamKind::Standard,
          num_streams: 1,
          stream_shape: sg
            .tensors
            .get(seed)
            .map_or_else(Vec::new, |t| t.shape.clone()),
          bottleneck_dim: None,
          uses_stream_write_scaling: false,
        },
      ),
      None => {
        // Fallback for NPU AOT opaque graphs (`CUSTOM:DISPATCH_OP`) with no ADD spine.
        return build_opaque_lm_fallback(
          model,
          sg,
          canonical_sig_key,
          attention_mask,
          special_operators,
        );
      }
    },
  };

  let spine_segments = trace_residual_spine(sg, stream_seed, &residual_stream.stream_shape);

  // Detect hyper-connection bottleneck dim and write scaling from the first segment.
  if residual_stream.kind == ResidualStreamKind::MultiStreamHyperConnection
    && let Some(first_seg) = spine_segments.first()
  {
    let (bottleneck, write_scaling) =
      detect_hyper_connection_params(sg, first_seg, residual_stream.num_streams);
    residual_stream.bottleneck_dim = bottleneck;
    residual_stream.uses_stream_write_scaling = write_scaling;
  }

  // Stem covers ops strictly before the first residual sub-block.
  let first_layer_op = spine_segments
    .first()
    .map_or(sg.operators.len(), |s| s.op_range.0);
  let embed_shape = embed_weight_tensor
    .and_then(|idx| sg.tensors.get(idx))
    .map(|t| t.shape.clone())
    .or_else(|| {
      embed_seed
        .and_then(|idx| sg.tensors.get(idx))
        .map(|t| t.shape.clone())
    });
  let embed_quant = embed_weight_tensor
    .and_then(|idx| sg.tensors.get(idx))
    .map(|t| format_tensor_quant(t, quant_aux.contains(&t.index)));
  let stem = Some(StemInfo {
    embedding_source: embed_source,
    embedding_shape: embed_shape.clone(),
    embedding_quant: embed_quant,
    op_range: (0, first_layer_op),
  });

  // Classify every residual segment and assemble layers.
  let mut layers: Vec<TransformerLayerArch> = Vec::new();
  let mut kv_tensor_owner: HashMap<usize, usize> = HashMap::new();
  let mut pending_mixer: Option<(MixerBlock, Vec<usize>)> = None;

  for seg in &spine_segments {
    let classified = classify_lm_segment(
      model,
      sg,
      seg,
      &quant_aux,
      &port_names,
      attention_mask,
      &kv_tensor_owner,
    );

    match classified {
      ClassifiedSegment::Mixer(mixer, produced_kv_tensors) => {
        if let Some((prev_mixer, prev_ops)) = pending_mixer.take() {
          let layer_idx = layers.len();
          let layer = finalize_layer(
            model, sg, layer_idx, prev_mixer, None, &prev_ops, &quant_aux,
          );
          layers.push(layer);
        }
        let next_layer_idx = layers.len();
        for t_idx in produced_kv_tensors {
          kv_tensor_owner.insert(t_idx, next_layer_idx);
        }
        pending_mixer = Some((*mixer, seg.op_indices.clone()));
      }
      ClassifiedSegment::Ffn(ffn) => {
        if let Some((prev_mixer, mut combined_ops)) = pending_mixer.take() {
          combined_ops.extend_from_slice(&seg.op_indices);
          let layer_idx = layers.len();
          let layer = finalize_layer(
            model,
            sg,
            layer_idx,
            prev_mixer,
            Some(*ffn),
            &combined_ops,
            &quant_aux,
          );
          layers.push(layer);
        } else {
          // FFN-only layer (rare, e.g., standalone residual MLP).
          let layer_idx = layers.len();
          let placeholder_mixer = MixerBlock {
            kind: MixerKind::Unknown,
            op_range: (seg.op_range.0, seg.op_range.0),
            num_heads: None,
            num_kv_heads: None,
            head_dim: None,
            qk_norm: false,
            v_norm: false,
            output_gate: false,
            attention_scale: None,
            norms: Vec::new(),
            rope: None,
            kv_cache: None,
            sparse_indexer: None,
            gated_delta: None,
            projections: Vec::new(),
            composite_ops: Vec::new(),
          };
          let layer = finalize_layer(
            model,
            sg,
            layer_idx,
            placeholder_mixer,
            Some(*ffn),
            &seg.op_indices,
            &quant_aux,
          );
          layers.push(layer);
        }
      }
      ClassifiedSegment::ParallelMixerAndFfn(mixer, ffn, produced_kv_tensors) => {
        if let Some((prev_mixer, prev_ops)) = pending_mixer.take() {
          let layer_idx = layers.len();
          layers.push(finalize_layer(
            model, sg, layer_idx, prev_mixer, None, &prev_ops, &quant_aux,
          ));
        }
        let layer_idx = layers.len();
        for t_idx in produced_kv_tensors {
          kv_tensor_owner.insert(t_idx, layer_idx);
        }
        layers.push(finalize_layer(
          model,
          sg,
          layer_idx,
          *mixer,
          Some(*ffn),
          &seg.op_indices,
          &quant_aux,
        ));
      }
      ClassifiedSegment::InterLayer(injection) => {
        if let Some((prev_mixer, prev_ops)) = pending_mixer.take() {
          let layer_idx = layers.len();
          layers.push(finalize_layer(
            model, sg, layer_idx, prev_mixer, None, &prev_ops, &quant_aux,
          ));
        }
        if let Some(last_layer) = layers.last_mut() {
          last_layer.post_layer_injections.push(*injection);
        }
      }
    }
  }

  if let Some((prev_mixer, prev_ops)) = pending_mixer.take() {
    let layer_idx = layers.len();
    layers.push(finalize_layer(
      model, sg, layer_idx, prev_mixer, None, &prev_ops, &quant_aux,
    ));
  }

  // Analyze final LM head after the last spine ADD.
  let last_spine_end = spine_segments
    .last()
    .map_or(0, |s| s.add_op_index.saturating_add(1));
  let head = analyze_lm_head(
    sg,
    last_spine_end,
    &quant_aux,
    residual_stream.kind == ResidualStreamKind::MultiStreamHyperConnection,
  );

  // Derive top-level dimensions from recovered evidence.
  let hidden_size = residual_stream
    .stream_shape
    .last()
    .copied()
    .and_then(|d| usize::try_from(d).ok());
  let vocab_size = head
    .as_ref()
    .and_then(|h| h.vocab_size)
    .or_else(|| {
      embed_weight_tensor
        .and_then(|idx| sg.tensors.get(idx))
        .and_then(|t| t.shape.first().copied())
        .and_then(|d| usize::try_from(d).ok())
    })
    .or_else(|| {
      sg.outputs
        .iter()
        .filter_map(|&idx| sg.tensors.get(idx))
        .find(|t| t.role != TensorRole::State)
        .and_then(|t| t.shape.last().copied())
        .and_then(|d| usize::try_from(d).ok())
    });

  let max_context_length = infer_max_context_length(model, sg, &layers);
  let attention_heads = collect_unique_sorted(layers.iter().filter_map(|l| l.mixer.num_heads));
  let kv_heads = collect_unique_sorted(layers.iter().filter_map(|l| l.mixer.num_kv_heads));
  let head_dims = collect_unique_sorted(layers.iter().filter_map(|l| {
    l.mixer
      .head_dim
      .or_else(|| l.mixer.gated_delta.as_ref().and_then(|g| g.head_dim))
  }));
  let intermediate_sizes = collect_unique_sorted(layers.iter().filter_map(|l| {
    l.ffn.as_ref().and_then(|f| {
      f.intermediate_size
        .or_else(|| f.moe.as_ref().and_then(|m| m.expert_intermediate_size))
    })
  }));

  // Check weight tying: if inline embedding weight tensor shares physical buffer with lm_head weight.
  let tie_word_embeddings_detected =
    detect_tied_embeddings(model.section_index, sg, embed_weight_tensor, last_spine_end);

  let layer_schedule = build_layer_schedule(&layers);

  Some(LanguageModelArch {
    section_index: model.section_index,
    canonical_signature: canonical_sig_key,
    canonical_subgraph: canonical_sg_idx,
    dimensions: ModelDimensions {
      vocab_size,
      hidden_size,
      num_layers: layers.len(),
      max_context_length,
      attention_heads,
      kv_heads,
      head_dims,
      intermediate_sizes,
      tie_word_embeddings_detected,
    },
    residual_stream,
    attention_mask: attention_mask.cloned(),
    stem,
    layer_schedule,
    layers,
    head,
    special_operators,
  })
}

fn build_opaque_lm_fallback(
  model: &ModelDag,
  sg: &SubgraphDag,
  canonical_signature: String,
  attention_mask: Option<&AttentionMaskSettingsInfo>,
  special_operators: Vec<SpecialOperatorSummary>,
) -> Option<LanguageModelArch> {
  let dispatch_ops: Vec<&OperatorNode> = sg
    .operators
    .iter()
    .filter(|op| {
      op.custom_code
        .as_deref()
        .is_some_and(|c| c.contains("DISPATCH"))
    })
    .collect();
  if dispatch_ops.is_empty() {
    return None;
  }
  let layers: Vec<TransformerLayerArch> = dispatch_ops
    .iter()
    .enumerate()
    .map(|(i, op)| TransformerLayerArch {
      layer_index: i,
      op_range: (op.index, op.index + 1),
      pattern_tag: "NpuDispatchOpaque".to_owned(),
      mixer: MixerBlock {
        kind: MixerKind::NpuDispatchOpaque,
        op_range: (op.index, op.index + 1),
        num_heads: None,
        num_kv_heads: None,
        head_dim: None,
        qk_norm: false,
        v_norm: false,
        output_gate: false,
        attention_scale: None,
        norms: Vec::new(),
        rope: None,
        kv_cache: None,
        sparse_indexer: None,
        gated_delta: None,
        projections: Vec::new(),
        composite_ops: vec![op.display_name.clone()],
      },
      ffn: None,
      post_layer_injections: Vec::new(),
      weight_bytes: 0,
      estimated_params: 0,
      weight_quant_schemes: Vec::new(),
    })
    .collect();
  let schedule = build_layer_schedule(&layers);
  Some(LanguageModelArch {
    section_index: model.section_index,
    canonical_signature,
    canonical_subgraph: sg.index,
    dimensions: ModelDimensions {
      num_layers: layers.len(),
      ..ModelDimensions::default()
    },
    residual_stream: ResidualStreamInfo {
      kind: ResidualStreamKind::Standard,
      num_streams: 1,
      stream_shape: Vec::new(),
      bottleneck_dim: None,
      uses_stream_write_scaling: false,
    },
    attention_mask: attention_mask.cloned(),
    stem: None,
    layer_schedule: schedule,
    layers,
    head: None,
    special_operators,
  })
}

fn find_lm_embedding_seed(
  sg: &SubgraphDag,
  port_names: &HashMap<usize, String>,
) -> (Option<usize>, EmbeddingSource, Option<usize>) {
  // 1. External embedder input port (`embeddings` / `decode_embeddings`, excluding `per_layer`).
  for (&t_idx, name) in port_names {
    if name.contains("embedding")
      && !name.contains("per_layer")
      && let Some(t) = sg.tensors.get(t_idx)
      && t.is_graph_input
    {
      return (Some(t_idx), EmbeddingSource::ExternalEmbedder, None);
    }
  }
  for t in &sg.tensors {
    if t.is_graph_input
      && let Some(name) = &t.name
      && name.contains("embedding")
      && !name.contains("per_layer")
    {
      return (Some(t.index), EmbeddingSource::ExternalEmbedder, None);
    }
  }

  // 2. Inline `EMBEDDING_LOOKUP` (or `GATHER` on a vocab-sized 2D table).
  for op in &sg.operators {
    if op.op_name == "EMBEDDING_LOOKUP"
      && let Some(Some(out_t)) = op.outputs.first()
    {
      let weight_t = op.inputs.get(1).copied().flatten();
      let seed = follow_single_reshape(sg, *out_t);
      return (Some(seed), EmbeddingSource::Inline, weight_t);
    }
  }

  (None, EmbeddingSource::Unknown, None)
}

fn follow_single_reshape(sg: &SubgraphDag, mut tensor_idx: usize) -> usize {
  for _ in 0..4 {
    let Some(t) = sg.tensors.get(tensor_idx) else {
      break;
    };
    if t.consumer_ops.len() != 1 {
      break;
    }
    let Some(op) = sg.operators.get(t.consumer_ops[0]) else {
      break;
    };
    if op.op_name == "RESHAPE"
      && let Some(Some(next_t)) = op.outputs.first()
    {
      tensor_idx = *next_t;
    } else {
      break;
    }
  }
  tensor_idx
}

fn detect_residual_stream_seed(sg: &SubgraphDag, embed_seed: usize) -> (usize, ResidualStreamInfo) {
  let embed_shape = sg
    .tensors
    .get(embed_seed)
    .map_or_else(Vec::new, |t| t.shape.clone());

  // Check if `embed_seed` feeds directly into a multi-stream broadcast CONCATENATION
  // (e.g., Qwen4 `[t0, t0, t0, t0] -> [1, 4, 2048]`).
  if let Some(t) = sg.tensors.get(embed_seed) {
    let unique_consumers: BTreeSet<usize> = t.consumer_ops.iter().copied().collect();
    if unique_consumers.len() == 1
      && let Some(&only_cid) = unique_consumers.iter().next()
      && let Some(op) = sg.operators.get(only_cid)
      && op.op_name == "CONCATENATION"
      && op.inputs.len() >= 2
      && op.inputs.iter().all(|inp| *inp == Some(embed_seed))
      && let Some(Some(out_t)) = op.outputs.first()
      && let Some(out_tensor) = sg.tensors.get(*out_t)
    {
      return (
        *out_t,
        ResidualStreamInfo {
          kind: ResidualStreamKind::MultiStreamHyperConnection,
          num_streams: op.inputs.len(),
          stream_shape: out_tensor.shape.clone(),
          bottleneck_dim: None,
          uses_stream_write_scaling: false,
        },
      );
    }
  }

  (
    embed_seed,
    ResidualStreamInfo {
      kind: ResidualStreamKind::Standard,
      num_streams: 1,
      stream_shape: embed_shape,
      bottleneck_dim: None,
      uses_stream_write_scaling: false,
    },
  )
}

fn detect_hyper_connection_params(
  sg: &SubgraphDag,
  seg: &SpineSegment,
  num_streams: usize,
) -> (Option<usize>, bool) {
  let mut bottleneck_dim = None;
  let mut uses_write_scaling = false;
  for &op_idx in &seg.op_indices {
    let Some(op) = sg.operators.get(op_idx) else {
      continue;
    };
    // Pattern: FC([bottleneck + num_streams, num_streams * hidden]) followed by SLICE into [bottleneck] and [num_streams].
    if op.op_name == "FULLY_CONNECTED"
      && let Some(Some(w_idx)) = op.inputs.get(1)
      && let Some(w) = sg.tensors.get(*w_idx)
      && w.shape.len() == 2
    {
      let out_dim = usize::try_from(w.shape[0]).ok();
      let in_dim = usize::try_from(w.shape[1]).ok();
      if let (Some(od), Some(id)) = (out_dim, in_dim)
        && od > num_streams
        && od < id
        && let Some(Some(out_t)) = op.outputs.first()
        && let Some(out_tensor) = sg.tensors.get(*out_t)
      {
        let slices: Vec<usize> = out_tensor
          .consumer_ops
          .iter()
          .filter_map(|&cid| sg.operators.get(cid))
          .filter(|cop| cop.op_name == "SLICE")
          .filter_map(|cop| cop.outputs.first().copied().flatten())
          .filter_map(|tidx| sg.tensors.get(tidx))
          .filter_map(|t| t.shape.last().copied())
          .filter_map(|d| usize::try_from(d).ok())
          .collect();
        if slices.contains(&num_streams) {
          bottleneck_dim = slices.into_iter().find(|&d| d != num_streams);
          uses_write_scaling = true;
          break;
        }
      }
    }
  }
  (bottleneck_dim, uses_write_scaling)
}

pub(super) fn trace_residual_spine(
  sg: &SubgraphDag,
  seed_tensor: usize,
  stream_shape: &[i32],
) -> Vec<SpineSegment> {
  if stream_shape.is_empty() {
    return Vec::new();
  }
  let mut segments = Vec::new();
  let mut cur = seed_tensor;
  let mut visited_tensors: HashSet<usize> = HashSet::new();
  visited_tensors.insert(cur);

  while let Some((add_op_idx, other_input, next_stream)) =
    find_next_residual_join(sg, cur, stream_shape)
  {
    if !visited_tensors.insert(next_stream) {
      break;
    }
    let prev_end = segments
      .last()
      .map_or(0, |s: &SpineSegment| s.add_op_index + 1);
    let op_indices = collect_segment_ops(sg, cur, other_input, add_op_idx, prev_end);
    let start_op = op_indices.first().copied().unwrap_or(add_op_idx);
    let end_op = op_indices
      .last()
      .copied()
      .unwrap_or(add_op_idx)
      .max(add_op_idx)
      + 1;

    segments.push(SpineSegment {
      input_tensor: cur,
      output_tensor: next_stream,
      add_op_index: add_op_idx,
      op_indices,
      op_range: (start_op, end_op),
    });
    cur = next_stream;
  }

  segments
}

/// Finds the next residual `ADD` consuming `cur` (directly or through a 1-hop reshape)
/// and returns `(add_op_index, non_residual_input_tensor, next_stream_tensor)`.
fn find_next_residual_join(
  sg: &SubgraphDag,
  cur: usize,
  stream_shape: &[i32],
) -> Option<(usize, usize, usize)> {
  let cur_tensor = sg.tensors.get(cur)?;
  let cur_prod = cur_tensor.producer_op;

  // Case A: direct `ADD(cur, branch_out) -> next_stream` with matching `stream_shape`.
  let mut direct_candidates: Vec<(usize, usize, usize)> = Vec::new();
  for &cid in &cur_tensor.consumer_ops {
    let Some(cop) = sg.operators.get(cid) else {
      continue;
    };
    if cop.op_name != "ADD" || cop.inputs.len() < 2 {
      continue;
    }
    let Some(Some(out_t)) = cop.outputs.first() else {
      continue;
    };
    let Some(out_tensor) = sg.tensors.get(*out_t) else {
      continue;
    };
    if out_tensor.shape != stream_shape {
      continue;
    }
    let other = if cop.inputs[0] == Some(cur) {
      cop.inputs[1]
    } else {
      cop.inputs[0]
    };
    let Some(other_idx) = other else {
      continue;
    };
    let Some(other_tensor) = sg.tensors.get(other_idx) else {
      continue;
    };
    // Exclude trivial bias adds where the other operand is a constant.
    if other_tensor.storage.is_constant() {
      continue;
    }
    if cur_prod.is_none_or(|p| cid > p) {
      direct_candidates.push((cid, other_idx, *out_t));
    }
  }
  if let Some(best) = direct_candidates.into_iter().min_by_key(|c| c.0) {
    return Some(best);
  }

  // Case B: 1-hop RESHAPE -> ADD -> RESHAPE back to `stream_shape` (e.g., Qwen4 PLE injection).
  let stream_numel = shape_numel(stream_shape);
  let mut reshape_candidates: Vec<(usize, usize, usize)> = Vec::new();
  for &cid in &cur_tensor.consumer_ops {
    let Some(cop) = sg.operators.get(cid) else {
      continue;
    };
    if cop.op_name != "RESHAPE" {
      continue;
    }
    let Some(Some(rt_idx)) = cop.outputs.first() else {
      continue;
    };
    let Some(rt) = sg.tensors.get(*rt_idx) else {
      continue;
    };
    if shape_numel(&rt.shape) != stream_numel {
      continue;
    }
    for &cid2 in &rt.consumer_ops {
      let Some(cop2) = sg.operators.get(cid2) else {
        continue;
      };
      if cop2.op_name != "ADD" || cop2.inputs.len() < 2 {
        continue;
      }
      let other = if cop2.inputs[0] == Some(*rt_idx) {
        cop2.inputs[1]
      } else {
        cop2.inputs[0]
      };
      let Some(other_idx) = other else {
        continue;
      };
      if sg
        .tensors
        .get(other_idx)
        .is_none_or(|t| t.storage.is_constant())
      {
        continue;
      }
      let Some(Some(at_idx)) = cop2.outputs.first() else {
        continue;
      };
      let Some(at) = sg.tensors.get(*at_idx) else {
        continue;
      };
      if at.shape == stream_shape {
        reshape_candidates.push((cid2, other_idx, *at_idx));
      } else {
        for &cid3 in &at.consumer_ops {
          let Some(cop3) = sg.operators.get(cid3) else {
            continue;
          };
          if cop3.op_name == "RESHAPE"
            && let Some(Some(out3)) = cop3.outputs.first()
            && sg
              .tensors
              .get(*out3)
              .is_some_and(|t| t.shape == stream_shape)
          {
            reshape_candidates.push((cid2, other_idx, *out3));
          }
        }
      }
    }
  }
  reshape_candidates.into_iter().min_by_key(|c| c.0)
}

/// Collects the exact set of operators belonging to the residual branch between `cur` and `add_op_idx`,
/// excluding shared stem precomputations (e.g. shared RoPE cos/sin tables) consumed by later layers.
pub(super) fn collect_segment_ops(
  sg: &SubgraphDag,
  cur: usize,
  other_input: usize,
  add_op_idx: usize,
  prev_end: usize,
) -> Vec<usize> {
  // 1. Backward walk from `other_input` stopping at `cur`, constants, graph inputs, and ops before `prev_end`.
  let mut back_ops: BTreeSet<usize> = BTreeSet::new();
  let mut queue: VecDeque<usize> = VecDeque::new();
  let mut visited_t: HashSet<usize> = HashSet::new();
  queue.push_back(other_input);
  visited_t.insert(other_input);

  while let Some(t_idx) = queue.pop_front() {
    if t_idx == cur {
      continue;
    }
    let Some(t) = sg.tensors.get(t_idx) else {
      continue;
    };
    if t.storage.is_constant() || (t.is_graph_input && t.producer_op.is_none()) {
      continue;
    }
    let Some(prod_idx) = t.producer_op else {
      continue;
    };
    if prod_idx < prev_end || prod_idx > add_op_idx {
      continue;
    }
    // Exclude ops whose non-state output is shared with ops strictly AFTER `add_op_idx`
    // unless the op depends on `cur` (shared stem precomputations like RoPE cos/sin).
    let is_shared_with_later = sg.operators.get(prod_idx).is_some_and(|op| {
      op.outputs.iter().flatten().any(|&out_idx| {
        sg.tensors.get(out_idx).is_some_and(|out_node| {
          out_node.role != TensorRole::State
            && !out_node.is_graph_output
            && out_node.consumer_ops.iter().any(|&c| c > add_op_idx + 1)
        })
      })
    });
    if is_shared_with_later && !depends_on_tensor_within(sg, prod_idx, cur, prev_end) {
      continue;
    }
    if back_ops.insert(prod_idx)
      && let Some(op) = sg.operators.get(prod_idx)
    {
      for &inp in op.inputs.iter().flatten() {
        if visited_t.insert(inp) {
          queue.push_back(inp);
        }
      }
    }
  }

  back_ops.insert(add_op_idx);
  // Also include the 1-hop reshape on `cur` or after `add_op_idx` if present.
  if let Some(add_op) = sg.operators.get(add_op_idx) {
    for &inp in add_op.inputs.iter().flatten() {
      if inp != other_input
        && inp != cur
        && let Some(prod) = sg.tensors.get(inp).and_then(|t| t.producer_op)
        && prod >= prev_end
        && prod < add_op_idx
      {
        back_ops.insert(prod);
      }
    }
  }

  back_ops.into_iter().collect()
}

fn depends_on_tensor_within(
  sg: &SubgraphDag,
  start_op: usize,
  target_tensor: usize,
  min_op: usize,
) -> bool {
  let mut visited: HashSet<usize> = HashSet::new();
  let mut stack: Vec<usize> = vec![start_op];
  while let Some(op_idx) = stack.pop() {
    if !visited.insert(op_idx) {
      continue;
    }
    let Some(op) = sg.operators.get(op_idx) else {
      continue;
    };
    for &inp in op.inputs.iter().flatten() {
      if inp == target_tensor {
        return true;
      }
      if let Some(prod) = sg.tensors.get(inp).and_then(|t| t.producer_op)
        && prod >= min_op
        && prod < op_idx
      {
        stack.push(prod);
      }
    }
  }
  false
}

/// Finds the tensor that seeds the longest residual `ADD` spine in a subgraph (used for ViT and fallback).
pub(super) fn find_longest_residual_seed(
  sg: &SubgraphDag,
  require_2d_or_3d: bool,
) -> Option<usize> {
  let mut best_seed: Option<usize> = None;
  let mut best_len: usize = 0;

  // Consider graph inputs and outputs of ADD/RESHAPE/FC ops that feed into at least one residual ADD.
  let mut candidates: Vec<usize> = Vec::new();
  for t in &sg.tensors {
    if t.storage.is_constant() || t.role == TensorRole::State {
      continue;
    }
    if require_2d_or_3d && !(t.shape.len() == 2 || t.shape.len() == 3) {
      continue;
    }
    if t.shape.last().copied().unwrap_or(0) < 64 {
      continue;
    }
    let feeds_res_add = t.consumer_ops.iter().any(|&cid| {
      sg.operators.get(cid).is_some_and(|op| {
        op.op_name == "ADD"
          && op.inputs.len() >= 2
          && op
            .outputs
            .first()
            .copied()
            .flatten()
            .is_some_and(|out_idx| {
              sg.tensors
                .get(out_idx)
                .is_some_and(|out_node| out_node.shape == t.shape)
            })
          && op.inputs.iter().flatten().all(|&inp| {
            sg.tensors
              .get(inp)
              .is_some_and(|in_n| !in_n.storage.is_constant())
          })
      })
    });
    if feeds_res_add {
      candidates.push(t.index);
    }
  }

  let mut skip: HashSet<usize> = HashSet::new();
  for seed in candidates {
    if skip.contains(&seed) {
      continue;
    }
    let Some(shape) = sg.tensors.get(seed).map(|t| t.shape.as_slice()) else {
      continue;
    };
    let segs = trace_residual_spine(sg, seed, shape);
    for seg in &segs {
      skip.insert(seg.output_tensor);
    }
    if segs.len() > best_len {
      best_len = segs.len();
      best_seed = Some(seed);
    }
  }

  if best_len >= 2 { best_seed } else { None }
}

// ---------------------------------------------------------------------------
// Segment Classification (Attention / QSA / GatedDeltaNet / MoE / MLP / PLE)
// ---------------------------------------------------------------------------

enum ClassifiedSegment {
  Mixer(Box<MixerBlock>, Vec<usize>),
  Ffn(Box<FfnBlock>),
  ParallelMixerAndFfn(Box<MixerBlock>, Box<FfnBlock>, Vec<usize>),
  InterLayer(Box<InterLayerBlock>),
}

fn classify_lm_segment(
  model: &ModelDag,
  sg: &SubgraphDag,
  seg: &SpineSegment,
  quant_aux: &HashSet<usize>,
  port_names: &HashMap<usize, String>,
  attention_mask: Option<&AttentionMaskSettingsInfo>,
  kv_tensor_owner: &HashMap<usize, usize>,
) -> ClassifiedSegment {
  let ops: Vec<&OperatorNode> = seg
    .op_indices
    .iter()
    .filter_map(|&idx| sg.operators.get(idx))
    .collect();

  let composite_names: Vec<String> = ops
    .iter()
    .filter_map(|op| {
      if let Some(comp) = &op.composite {
        Some(comp.name.clone())
      } else {
        op.custom_code.as_ref().map(|code| format!("CUSTOM:{code}"))
      }
    })
    .collect();

  let has_comp = |name: &str| composite_names.iter().any(|c| c == name);
  let has_custom = |code: &str| ops.iter().any(|op| op.custom_code.as_deref() == Some(code));

  // 1. Inter-layer PLE injection (consumes `per_layer_embeddings` or chained `short_conv_step` without `gated_delta_block`).
  let reads_ple = ops.iter().any(|op| {
    op.inputs.iter().flatten().any(|&t_idx| {
      port_names
        .get(&t_idx)
        .is_some_and(|n| n.contains("per_layer"))
        || sg
          .tensors
          .get(t_idx)
          .and_then(|t| t.name.as_deref())
          .is_some_and(|n| n.contains("per_layer"))
    })
  });
  let is_ple_injection =
    reads_ple || (has_comp("odml.short_conv_step") && !has_comp("odml.gated_delta_block"));
  if is_ple_injection {
    return ClassifiedSegment::InterLayer(Box::new(extract_ple_injection(
      model,
      sg,
      seg,
      &ops,
      quant_aux,
      port_names,
      composite_names,
    )));
  }

  let is_gdn = has_comp("odml.gated_delta_block") || has_custom("gated_delta_update");
  let is_qsa = has_comp("odml.sparse_sdpa_transposed") || has_comp("odml.qsa_indexer_update");
  let is_std_attn = has_comp("odml.sdpa_transposed")
    || has_comp("odml.scaled_dot_product_attention")
    || has_comp("odml.runtime_bmm")
    || has_comp("odml.cache_update")
    || (ops.iter().any(|o| o.op_name == "SOFTMAX")
      && ops.iter().any(|o| o.op_name == "BATCH_MATMUL"));
  let is_mixer = is_gdn || is_qsa || is_std_attn;

  let is_moe = has_custom("moe");
  let is_fused_ffn = has_comp("odml.swiglu") || has_comp("odml.geglu");
  // When a block already contains an explicit token mixer (GDN/QSA/Attention), do NOT trigger
  // unfused MLP heuristics on internal gating ops (e.g., hyper-connection SiLU bottlenecks or
  // gated attention output gates).
  let is_swiglu = has_comp("odml.swiglu") || (!is_mixer && is_unfused_swiglu(sg, &ops));
  let is_geglu = has_comp("odml.geglu") || (!is_mixer && is_unfused_geglu(sg, &ops));
  let is_gelu_mlp = !is_mixer
    && !is_geglu
    && ops.iter().any(|o| o.op_name == "GELU")
    && count_non_hc_fc(sg, &ops) >= 2;
  let is_ffn = is_moe || is_fused_ffn || is_swiglu || is_geglu || is_gelu_mlp;

  // Handle combined parallel Attention + FFN in a single residual block (rare).
  if is_mixer && is_ffn {
    let (mixer, produced_kv) = extract_mixer_block(
      model,
      sg,
      seg,
      &ops,
      quant_aux,
      port_names,
      attention_mask,
      kv_tensor_owner,
      composite_names.clone(),
    );
    let ffn = extract_ffn_block(sg, seg, &ops, quant_aux, composite_names);
    return ClassifiedSegment::ParallelMixerAndFfn(Box::new(mixer), Box::new(ffn), produced_kv);
  }

  if is_mixer {
    let (mixer, produced_kv) = extract_mixer_block(
      model,
      sg,
      seg,
      &ops,
      quant_aux,
      port_names,
      attention_mask,
      kv_tensor_owner,
      composite_names,
    );
    return ClassifiedSegment::Mixer(Box::new(mixer), produced_kv);
  }

  if is_ffn {
    let ffn = extract_ffn_block(sg, seg, &ops, quant_aux, composite_names);
    return ClassifiedSegment::Ffn(Box::new(ffn));
  }

  // Fallback: opaque NPU dispatch or unknown sub-block.
  if ops.iter().any(|o| {
    o.custom_code
      .as_deref()
      .is_some_and(|c| c.contains("DISPATCH"))
  }) {
    return ClassifiedSegment::Mixer(
      Box::new(MixerBlock {
        kind: MixerKind::NpuDispatchOpaque,
        op_range: seg.op_range,
        num_heads: None,
        num_kv_heads: None,
        head_dim: None,
        qk_norm: false,
        v_norm: false,
        output_gate: false,
        attention_scale: None,
        norms: Vec::new(),
        rope: None,
        kv_cache: None,
        sparse_indexer: None,
        gated_delta: None,
        projections: Vec::new(),
        composite_ops: composite_names,
      }),
      Vec::new(),
    );
  }

  ClassifiedSegment::Ffn(Box::new(FfnBlock {
    kind: FfnKind::Unknown,
    op_range: seg.op_range,
    fused: false,
    intermediate_size: None,
    gelu_approximate: None,
    norms: extract_subblock_norms(sg, seg, &ops),
    moe: None,
    projections: collect_projections(sg, &ops, quant_aux, false),
    composite_ops: composite_names,
  }))
}

fn extract_ple_injection(
  model: &ModelDag,
  sg: &SubgraphDag,
  seg: &SpineSegment,
  ops: &[&OperatorNode],
  quant_aux: &HashSet<usize>,
  port_names: &HashMap<usize, String>,
  composite_ops: Vec<String>,
) -> InterLayerBlock {
  let ple_input_shape = ops
    .iter()
    .flat_map(|op| op.inputs.iter().flatten())
    .find(|&&t_idx| {
      port_names
        .get(&t_idx)
        .is_some_and(|n| n.contains("per_layer"))
        || sg
          .tensors
          .get(t_idx)
          .and_then(|t| t.name.as_deref())
          .is_some_and(|n| n.contains("per_layer"))
    })
    .and_then(|&t_idx| sg.tensors.get(t_idx))
    .map(|t| t.shape.clone());

  let mut conv_steps = 0usize;
  let mut conv_kernel = None;
  let mut state_names = Vec::new();
  for op in ops {
    if let Some(comp) = &op.composite
      && comp.name == "odml.short_conv_step"
    {
      conv_steps += 1;
      if conv_kernel.is_none() {
        conv_kernel = attr_i64(comp.attributes.as_ref(), "conv_L_cache");
      }
      for &t_idx in op.inputs.iter().flatten() {
        if let Some(t) = sg.tensors.get(t_idx)
          && t.role == TensorRole::State
        {
          let name = port_names
            .get(&t_idx)
            .cloned()
            .or_else(|| t.name.clone())
            .unwrap_or_else(|| format!("t{t_idx}"));
          state_names.push(name);
        }
      }
    }
  }

  let (weight_bytes, estimated_params, _) =
    compute_ops_weight_metrics(model.section_index, sg, &seg.op_indices, quant_aux);

  InterLayerBlock {
    kind: InterLayerKind::PleInjection,
    op_range: seg.op_range,
    ple_input_shape,
    conv_steps,
    conv_kernel,
    state_names,
    composite_ops,
    weight_bytes,
    estimated_params,
  }
}

#[allow(clippy::too_many_arguments)]
fn extract_mixer_block(
  model: &ModelDag,
  sg: &SubgraphDag,
  seg: &SpineSegment,
  ops: &[&OperatorNode],
  quant_aux: &HashSet<usize>,
  port_names: &HashMap<usize, String>,
  attention_mask: Option<&AttentionMaskSettingsInfo>,
  kv_tensor_owner: &HashMap<usize, usize>,
  composite_ops: Vec<String>,
) -> (MixerBlock, Vec<usize>) {
  let norms = extract_subblock_norms(sg, seg, ops);
  let projections = collect_projections(sg, ops, quant_aux, true);

  // Check Gated DeltaNet first.
  if let Some(gdn_op) = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.gated_delta_block")
      || op.custom_code.as_deref() == Some("gated_delta_update")
  }) {
    let gdn = extract_gated_delta_info(model, sg, ops, gdn_op, port_names);
    let head_dim = gdn.head_dim;
    let num_heads = gdn.num_v_heads;
    return (
      MixerBlock {
        kind: MixerKind::GatedDeltaNet,
        op_range: seg.op_range,
        num_heads,
        num_kv_heads: None,
        head_dim,
        qk_norm: false,
        v_norm: false,
        output_gate: gdn.output_gate_type.is_some(),
        attention_scale: None,
        norms,
        rope: None,
        kv_cache: None,
        sparse_indexer: None,
        gated_delta: Some(gdn),
        projections,
        composite_ops,
      },
      Vec::new(),
    );
  }

  // Extract QKV / RoPE / QK-Norm parameters from `odml.qkv_norm_rope` or `odml.rope` or unfused shapes.
  let qkv_op = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.qkv_norm_rope")
  });
  let rope_op = ops
    .iter()
    .find(|op| op.composite.as_ref().is_some_and(|c| c.name == "odml.rope"));

  let mut num_heads = qkv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_usize(c.attributes.as_ref(), "num_heads"));
  let mut num_kv_heads = qkv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_usize(c.attributes.as_ref(), "num_kv_heads"));
  let mut head_dim = qkv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_usize(c.attributes.as_ref(), "head_dim"));
  let mut qk_norm = qkv_op.is_some_and(|o| {
    // `qkv_norm_rope` takes Q/K norm weight tensors at inputs[2], inputs[3].
    o.inputs.len() >= 4 && o.inputs[2].is_some() && o.inputs[3].is_some()
  });
  let v_norm = qkv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_bool(c.attributes.as_ref(), "has_v_norm"))
    .unwrap_or(false);

  let mut rope = qkv_op
    .or(rope_op)
    .and_then(|o| o.composite.as_ref())
    .map(|c| RopeInfo {
      fused: true,
      max_timescale: attr_f64(c.attributes.as_ref(), "max_timescale"),
      min_timescale: attr_f64(c.attributes.as_ref(), "min_timescale"),
      proportion: attr_f64(c.attributes.as_ref(), "proportion"),
    });

  // Fallback for unfused QKV/RoPE (e.g. Nanbeige4.1-3B / standard Llama exports).
  if num_heads.is_none() || num_kv_heads.is_none() || head_dim.is_none() {
    let (inf_q, inf_kv, inf_hd) = infer_unfused_attention_heads(sg, ops);
    if num_heads.is_none() {
      num_heads = inf_q;
    }
    if num_kv_heads.is_none() {
      num_kv_heads = inf_kv;
    }
    if head_dim.is_none() {
      head_dim = inf_hd;
    }
  }
  if rope.is_none() && has_unfused_rope(sg, ops) {
    rope = Some(RopeInfo {
      fused: false,
      max_timescale: None,
      min_timescale: None,
      proportion: None,
    });
  }
  // Check for unfused QK-Norm (RMSNorm on 4D head tensor `[1, heads, seq, head_dim]`).
  if !qk_norm {
    qk_norm = ops.iter().any(|op| {
      op.composite
        .as_ref()
        .is_some_and(|c| c.name == "odml.rms_norm")
        && op
          .inputs
          .first()
          .copied()
          .flatten()
          .and_then(|ti| sg.tensors.get(ti))
          .is_some_and(|t| {
            t.shape.len() == 4 && head_dim.is_some_and(|hd| t.shape[3] as usize == hd)
          })
    });
  }

  // Extract KV cache update & detect KV-shared layers (Gemma 3n/4).
  let (kv_cache, produced_kv_tensors) =
    extract_kv_cache_info(sg, ops, port_names, attention_mask, kv_tensor_owner);

  // Extract QSA sparse indexer if present.
  let sparse_indexer = extract_qsa_indexer_info(sg, ops, port_names);

  // Detect Gated Attention output gate: `LOGISTIC -> MUL` applied to attention output before `o_proj`.
  let output_gate = detect_attention_output_gate(sg, ops);
  let attention_scale = detect_attention_scale(sg, ops);

  // Classify attention kind.
  let kind = if sparse_indexer.is_some()
    || ops.iter().any(|op| {
      op.composite
        .as_ref()
        .is_some_and(|c| c.name == "odml.sparse_sdpa_transposed")
    }) {
    MixerKind::SparseAttention
  } else if kv_cache.as_ref().is_some_and(|kv| {
    matches!(
      kv.state_type,
      StateBufferType::LocalKeyCache | StateBufferType::LocalValueCache
    ) || kv.is_ring_buffer == Some(true)
  }) {
    MixerKind::SlidingWindowAttention
  } else {
    MixerKind::FullAttention
  };

  (
    MixerBlock {
      kind,
      op_range: seg.op_range,
      num_heads,
      num_kv_heads,
      head_dim,
      qk_norm,
      v_norm,
      output_gate,
      attention_scale,
      norms,
      rope,
      kv_cache,
      sparse_indexer,
      gated_delta: None,
      projections,
      composite_ops,
    },
    produced_kv_tensors,
  )
}

fn detect_attention_scale(sg: &SubgraphDag, ops: &[&OperatorNode]) -> Option<f64> {
  // 1. Check composite attributes (`odml.sdpa*` / `odml.scaled_dot_product_attention`).
  for op in ops {
    if let Some(comp) = &op.composite
      && (comp.name.contains("sdpa") || comp.name.contains("attention"))
      && let Some(s) = attr_f64(comp.attributes.as_ref(), "scale")
    {
      return Some(s);
    }
  }
  // 2. Check scalar MUL feeding or consuming a `BATCH_MATMUL` (unfused attention scaling `1/sqrt(d)`).
  for op in ops {
    if op.op_name != "MUL" {
      continue;
    }
    let scalar_val = op.inputs.iter().flatten().find_map(|&ti| {
      let t = sg.tensors.get(ti)?;
      match t.inline_value.as_ref()? {
        SmallConstantValue::Float32(v) | SmallConstantValue::Float16(v) if v.len() == 1 => {
          let x = f64::from(v[0]);
          (x > 0.01 && x < 0.5).then_some(x)
        }
        _ => None,
      }
    });
    let Some(scale) = scalar_val else {
      continue;
    };
    let is_attn_matmul_or_softmax = |op_ref: &OperatorNode| {
      op_ref.op_name == "BATCH_MATMUL"
        || op_ref.op_name == "SOFTMAX"
        || op_ref.composite.as_ref().is_some_and(|c| {
          c.name.contains("bmm") || c.name.contains("sdpa") || c.name.contains("attention")
        })
    };
    let touches_bmm = op.inputs.iter().flatten().any(|&ti| {
      sg.tensors
        .get(ti)
        .and_then(|t| t.producer_op)
        .and_then(|pi| sg.operators.get(pi))
        .is_some_and(is_attn_matmul_or_softmax)
    }) || op.outputs.iter().flatten().any(|&ti| {
      let next_t = follow_single_reshape(sg, ti);
      [ti, next_t].into_iter().any(|t_check| {
        sg.tensors.get(t_check).is_some_and(|t| {
          t.consumer_ops
            .iter()
            .filter_map(|&ci| sg.operators.get(ci))
            .any(is_attn_matmul_or_softmax)
        })
      })
    });
    if touches_bmm {
      return Some(scale);
    }
  }
  None
}

fn extract_gated_delta_info(
  model: &ModelDag,
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  gdn_op: &OperatorNode,
  port_names: &HashMap<usize, String>,
) -> GatedDeltaInfo {
  let conv_op = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.short_conv_step")
  });
  let conv_kernel = conv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_i64(c.attributes.as_ref(), "conv_L_cache"));
  let conv_use_silu = conv_op
    .and_then(|o| o.composite.as_ref())
    .and_then(|c| attr_bool(c.attributes.as_ref(), "use_silu"));
  let conv_dim = conv_op
    .and_then(|o| o.outputs.first().copied().flatten())
    .and_then(|ti| sg.tensors.get(ti))
    .and_then(|t| t.shape.last().copied())
    .and_then(|d| usize::try_from(d).ok());

  let output_gate_type = gdn_op
    .composite
    .as_ref()
    .and_then(|c| attr_string(c.attributes.as_ref(), "output_gate_type"));

  // Inspect decomposition subgraph of `odml.gated_delta_block` for inner `CUSTOM:gated_delta_update` attrs.
  let state_dtype = gdn_op
    .composite
    .as_ref()
    .and_then(|c| c.decomposition_subgraph_index)
    .and_then(|decomp_idx| model.subgraphs.get(decomp_idx))
    .and_then(|decomp_sg| {
      decomp_sg
        .operators
        .iter()
        .find(|o| o.custom_code.as_deref() == Some("gated_delta_update"))
        .and_then(|o| attr_string(o.custom_options.as_ref(), "state_dtype"))
    })
    .or_else(|| attr_string(gdn_op.custom_options.as_ref(), "state_dtype"));

  // Recurrent state output shape on `odml.gated_delta_block` is `[batch, num_v_heads, head_dim, head_dim]`.
  let state_shape = gdn_op
    .outputs
    .get(1)
    .copied()
    .flatten()
    .and_then(|ti| sg.tensors.get(ti))
    .map_or_else(Vec::new, |t| t.shape.clone());
  let num_v_heads = state_shape
    .get(1)
    .copied()
    .and_then(|d| usize::try_from(d).ok());
  let head_dim = state_shape
    .last()
    .copied()
    .and_then(|d| usize::try_from(d).ok());

  let mut state_names = Vec::new();
  for op in [conv_op.copied(), Some(gdn_op)].into_iter().flatten() {
    for &t_idx in op.inputs.iter().flatten() {
      if let Some(t) = sg.tensors.get(t_idx)
        && t.role == TensorRole::State
      {
        let name = port_names
          .get(&t_idx)
          .cloned()
          .or_else(|| t.name.clone())
          .unwrap_or_else(|| format!("t{t_idx}"));
        if !state_names.contains(&name) {
          state_names.push(name);
        }
      }
    }
  }

  GatedDeltaInfo {
    conv_kernel,
    conv_dim,
    conv_use_silu,
    num_v_heads,
    head_dim,
    state_shape,
    output_gate_type,
    state_dtype,
    state_names,
  }
}

fn extract_qsa_indexer_info(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  port_names: &HashMap<usize, String>,
) -> Option<QsaIndexerInfo> {
  let idx_op = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.qsa_indexer_update")
  })?;
  let comp = idx_op.composite.as_ref()?;
  let q_idx_shape = idx_op
    .inputs
    .first()
    .copied()
    .flatten()
    .and_then(|ti| sg.tensors.get(ti))
    .map(|t| t.shape.as_slice());

  let num_heads = q_idx_shape
    .and_then(|s| (s.len() >= 4).then_some(s[2]))
    .and_then(|d| usize::try_from(d).ok());
  let head_dim = q_idx_shape
    .and_then(|s| s.last().copied())
    .and_then(|d| usize::try_from(d).ok());

  // Infer indexer RoPE proportion from the partial slice preceding `qsa_indexer_update` if present.
  let rope_proportion = head_dim.and_then(|hd| {
    ops
      .iter()
      .take_while(|o| o.index < idx_op.index)
      .find(|o| o.op_name == "SLICE")
      .and_then(|o| o.outputs.first().copied().flatten())
      .and_then(|ti| sg.tensors.get(ti))
      .and_then(|t| {
        if t.shape.len() == 4 && num_heads.is_some_and(|nh| t.shape[2] as usize == nh) {
          let sliced = usize::try_from(t.shape[3]).ok()?;
          if sliced > 0 && sliced <= hd {
            return Some(sliced as f64 / hd as f64);
          }
        }
        None
      })
  });

  let mut ring_state_names = Vec::new();
  for &t_idx in idx_op.inputs.iter().flatten() {
    if let Some(t) = sg.tensors.get(t_idx)
      && t.role == TensorRole::State
    {
      let name = port_names
        .get(&t_idx)
        .cloned()
        .or_else(|| t.name.clone())
        .unwrap_or_else(|| format!("t{t_idx}"));
      ring_state_names.push(name);
    }
  }

  Some(QsaIndexerInfo {
    num_heads,
    head_dim,
    rope_proportion,
    block_topk: attr_i64(comp.attributes.as_ref(), "block_topk"),
    compress_ratio: attr_i64(comp.attributes.as_ref(), "compress_ratio"),
    scale: attr_f64(comp.attributes.as_ref(), "scale"),
    ring_state_names,
  })
}

fn extract_kv_cache_info(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  port_names: &HashMap<usize, String>,
  attention_mask: Option<&AttentionMaskSettingsInfo>,
  kv_tensor_owner: &HashMap<usize, usize>,
) -> (Option<KvCacheInfo>, Vec<usize>) {
  if let Some(cache_op) = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.cache_update" || c.name == "odml.update_kv_cache")
  }) {
    let comp = cache_op.composite.as_ref();
    let cache_size = comp.and_then(|c| attr_i64(c.attributes.as_ref(), "cache_size"));
    let head_size = comp.and_then(|c| attr_i64(c.attributes.as_ref(), "head_size"));
    let kv_cache_batch_size =
      comp.and_then(|c| attr_i64(c.attributes.as_ref(), "kv_cache_batch_size"));
    let is_ring_buffer = comp.and_then(|c| attr_bool(c.attributes.as_ref(), "is_ring_buffer"));

    let mut state_type = StateBufferType::GlobalKeyCache;
    let mut key_name = None;
    let mut val_name = None;
    for &t_idx in cache_op.inputs.iter().flatten() {
      if let Some(t) = sg.tensors.get(t_idx)
        && t.role == TensorRole::State
      {
        if let Some(st) = t.state_type {
          if matches!(
            st,
            StateBufferType::LocalKeyCache | StateBufferType::LocalValueCache
          ) {
            state_type = StateBufferType::LocalKeyCache;
          } else if matches!(
            st,
            StateBufferType::GlobalKeyCache | StateBufferType::GlobalValueCache
          ) && state_type != StateBufferType::LocalKeyCache
          {
            state_type = StateBufferType::GlobalKeyCache;
          }
        }
        let name = port_names
          .get(&t_idx)
          .cloned()
          .or_else(|| t.name.clone())
          .unwrap_or_else(|| format!("t{t_idx}"));
        if key_name.is_none() {
          key_name = Some(name);
        } else if val_name.is_none() {
          val_name = Some(name);
        }
      }
    }
    if is_ring_buffer == Some(true) && state_type == StateBufferType::GlobalKeyCache {
      state_type = StateBufferType::LocalKeyCache;
    }

    let sliding_window_size = if state_type == StateBufferType::LocalKeyCache {
      attention_mask
        .and_then(|m| m.sliding_window_size)
        .or_else(|| cache_size.and_then(|c| i32::try_from(c).ok()))
    } else {
      None
    };

    let produced: Vec<usize> = cache_op.outputs.iter().flatten().copied().collect();
    return (
      Some(KvCacheInfo {
        state_type,
        cache_size,
        head_size,
        kv_cache_batch_size,
        is_ring_buffer,
        sliding_window_size,
        key_state_name: key_name,
        value_state_name: val_name,
        shared_from_layer: None,
      }),
      produced,
    );
  }

  // No `cache_update` op in this sub-block: check if attention consumes KV tensors owned by an earlier layer
  // (Gemma 3n / Gemma 4 KV-shared layers!).
  for op in ops {
    for &t_idx in op.inputs.iter().flatten() {
      if let Some(&owner_layer) = kv_tensor_owner.get(&t_idx) {
        let state_type = sg
          .tensors
          .get(t_idx)
          .and_then(|t| t.state_type)
          .unwrap_or(StateBufferType::GlobalKeyCache);
        return (
          Some(KvCacheInfo {
            state_type,
            cache_size: None,
            head_size: None,
            kv_cache_batch_size: None,
            is_ring_buffer: None,
            sliding_window_size: None,
            key_state_name: None,
            value_state_name: None,
            shared_from_layer: Some(owner_layer),
          }),
          Vec::new(),
        );
      }
    }
  }

  (None, Vec::new())
}

fn infer_unfused_attention_heads(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
) -> (Option<usize>, Option<usize>, Option<usize>) {
  // Look for `RESHAPE` outputs of shape `[1, heads, 1, head_dim]` (or `[1, 1, heads, head_dim]`).
  let mut head_counts: Vec<(usize, usize)> = Vec::new();
  for op in ops {
    if op.op_name == "RESHAPE"
      && let Some(Some(out_t)) = op.outputs.first()
      && let Some(t) = sg.tensors.get(*out_t)
      && t.shape.len() == 4
      && t.shape[0] == 1
    {
      let d1 = usize::try_from(t.shape[1]).ok();
      let d2 = usize::try_from(t.shape[2]).ok();
      let d3 = usize::try_from(t.shape[3]).ok();
      if let (Some(h), Some(1), Some(hd)) = (d1, d2, d3)
        && (32..=512).contains(&hd)
        && h <= 256
      {
        head_counts.push((h, hd));
      } else if let (Some(1), Some(h), Some(hd)) = (d1, d2, d3)
        && (32..=512).contains(&hd)
        && h <= 256
      {
        head_counts.push((h, hd));
      }
    }
  }
  if head_counts.is_empty() {
    return (None, None, None);
  }
  let head_dim = head_counts[0].1;
  let max_h = head_counts.iter().map(|&(h, _)| h).max();
  let min_h = head_counts.iter().map(|&(h, _)| h).min();
  (max_h, min_h, Some(head_dim))
}

fn has_unfused_rope(sg: &SubgraphDag, ops: &[&OperatorNode]) -> bool {
  // Either `COS`/`SIN` inside the sub-block or a `MUL` consuming a `COS`/`SIN` tensor from the stem.
  ops.iter().any(|op| {
    op.op_name == "COS"
      || op.op_name == "SIN"
      || (op.op_name == "MUL"
        && op.inputs.iter().flatten().any(|&ti| {
          sg.tensors
            .get(ti)
            .and_then(|t| t.producer_op)
            .and_then(|pi| sg.operators.get(pi))
            .is_some_and(|p| p.op_name == "COS" || p.op_name == "SIN")
        }))
  })
}

fn detect_attention_output_gate(sg: &SubgraphDag, ops: &[&OperatorNode]) -> bool {
  // Pattern (Qwen4 QSA): SDPA output -> RESHAPE -> (CAST) -> MUL(_, LOGISTIC(gate)) -> o_proj.
  let Some(sdpa_pos) = ops.iter().position(|op| {
    op.composite.as_ref().is_some_and(|c| {
      c.name == "odml.sparse_sdpa_transposed"
        || c.name == "odml.sdpa_transposed"
        || c.name == "odml.scaled_dot_product_attention"
    })
  }) else {
    return false;
  };
  let Some(o_proj_pos) = ops.iter().rposition(|op| op.op_name == "FULLY_CONNECTED") else {
    return false;
  };
  if o_proj_pos <= sdpa_pos {
    return false;
  }
  let between = &ops[sdpa_pos + 1..o_proj_pos];
  let has_logistic = between.iter().any(|o| o.op_name == "LOGISTIC");
  let has_mul_with_logistic = between.iter().any(|o| {
    o.op_name == "MUL"
      && o.inputs.iter().flatten().any(|&ti| {
        sg.tensors
          .get(ti)
          .and_then(|t| t.producer_op)
          .and_then(|pi| sg.operators.get(pi))
          .is_some_and(|p| p.op_name == "LOGISTIC")
      })
  });
  has_logistic && has_mul_with_logistic
}

fn extract_ffn_block(
  sg: &SubgraphDag,
  seg: &SpineSegment,
  ops: &[&OperatorNode],
  quant_aux: &HashSet<usize>,
  composite_ops: Vec<String>,
) -> FfnBlock {
  let norms = extract_subblock_norms(sg, seg, ops);
  let projections = collect_projections(sg, ops, quant_aux, false);

  if let Some(moe_op) = ops
    .iter()
    .find(|op| op.custom_code.as_deref() == Some("moe"))
  {
    let opts = moe_op.custom_options.as_ref();
    let shared_swiglu = ops.iter().find(|op| {
      op.composite
        .as_ref()
        .is_some_and(|c| c.name == "odml.swiglu")
    });
    let shared_expert = shared_swiglu.map(|so| {
      let inter = so
        .composite
        .as_ref()
        .and_then(|c| attr_usize(c.attributes.as_ref(), "gate_size"))
        .or_else(|| {
          so.outputs
            .first()
            .copied()
            .flatten()
            .and_then(|ti| sg.tensors.get(ti))
            .and_then(|t| t.shape.last().copied())
            .and_then(|d| usize::try_from(d).ok())
        });
      // Scalar sigmoid gate after `CUSTOM:moe`: `MUL -> SUM -> LOGISTIC -> RESHAPE([1,1,1]) -> MUL(shared_out)`.
      let has_scalar_sigmoid_gate = ops
        .iter()
        .any(|o| o.index > moe_op.index && o.op_name == "LOGISTIC");
      SharedExpertInfo {
        intermediate_size: inter,
        has_scalar_sigmoid_gate,
      }
    });

    let expert_inter = attr_usize(opts, "hidden_dim");
    let moe = MoeInfo {
      num_experts: attr_usize(opts, "num_experts"),
      num_active_experts: attr_usize(opts, "num_active_experts"),
      expert_intermediate_size: expert_inter,
      model_dim: attr_usize(opts, "model_dim"),
      activation: attr_string(opts, "activation"),
      weight_type: attr_string(opts, "weight_type"),
      renormalized_top_weights: attr_bool(opts, "renormalized_top_weights"),
      shared_expert,
    };

    return FfnBlock {
      kind: FfnKind::MoE,
      op_range: seg.op_range,
      fused: true,
      intermediate_size: expert_inter,
      gelu_approximate: None,
      norms,
      moe: Some(moe),
      projections,
      composite_ops,
    };
  }

  if let Some(swiglu_op) = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.swiglu")
  }) {
    let inter = swiglu_op
      .composite
      .as_ref()
      .and_then(|c| attr_usize(c.attributes.as_ref(), "gate_size"))
      .or_else(|| {
        swiglu_op
          .outputs
          .first()
          .copied()
          .flatten()
          .and_then(|ti| sg.tensors.get(ti))
          .and_then(|t| t.shape.last().copied())
          .and_then(|d| usize::try_from(d).ok())
      });
    return FfnBlock {
      kind: FfnKind::SwiGlu,
      op_range: seg.op_range,
      fused: true,
      intermediate_size: inter,
      gelu_approximate: None,
      norms,
      moe: None,
      projections,
      composite_ops,
    };
  }

  if let Some(geglu_op) = ops.iter().find(|op| {
    op.composite
      .as_ref()
      .is_some_and(|c| c.name == "odml.geglu")
  }) {
    let inter = geglu_op
      .outputs
      .first()
      .copied()
      .flatten()
      .and_then(|ti| sg.tensors.get(ti))
      .and_then(|t| t.shape.last().copied())
      .and_then(|d| usize::try_from(d).ok());
    return FfnBlock {
      kind: FfnKind::GeGlu,
      op_range: seg.op_range,
      fused: true,
      intermediate_size: inter,
      gelu_approximate: None,
      norms,
      moe: None,
      projections,
      composite_ops,
    };
  }

  // Unfused SwiGLU / GeGLU / GELU MLP.
  let gelu_approximate = ops
    .iter()
    .find(|o| o.op_name == "GELU")
    .and_then(|o| o.builtin_options.as_ref())
    .and_then(|v| v.get("approximate"))
    .and_then(serde_json::Value::as_bool);
  let (kind, inter) = if is_unfused_swiglu(sg, ops) {
    (FfnKind::SwiGlu, infer_unfused_mlp_intermediate(sg, ops))
  } else if is_unfused_geglu(sg, ops) {
    (FfnKind::GeGlu, infer_unfused_mlp_intermediate(sg, ops))
  } else if ops.iter().any(|o| o.op_name == "GELU") {
    (FfnKind::GeluMlp, infer_unfused_mlp_intermediate(sg, ops))
  } else {
    (FfnKind::Unknown, None)
  };

  FfnBlock {
    kind,
    op_range: seg.op_range,
    fused: false,
    intermediate_size: inter,
    gelu_approximate,
    norms,
    moe: None,
    projections,
    composite_ops,
  }
}

/// Recognizes unfused SwiGLU (`down_proj(silu(gate_proj(x)) * up_proj(x))`):
/// requires two sibling `FULLY_CONNECTED` projections sharing the same input tensor (gate & up)
/// with matching output width, a `LOGISTIC` + `MUL` SiLU gate, and a `down_proj` `FULLY_CONNECTED`.
fn is_unfused_swiglu(sg: &SubgraphDag, ops: &[&OperatorNode]) -> bool {
  let has_logistic = ops.iter().any(|o| o.op_name == "LOGISTIC");
  let mul_count = ops.iter().filter(|o| o.op_name == "MUL").count();
  has_logistic && mul_count >= 2 && has_sibling_gate_up_fc(sg, ops)
}

/// Recognizes unfused GeGLU (`down_proj(gelu(gate_proj(x)) * up_proj(x))`).
fn is_unfused_geglu(sg: &SubgraphDag, ops: &[&OperatorNode]) -> bool {
  let has_gelu = ops.iter().any(|o| o.op_name == "GELU");
  let mul_count = ops.iter().filter(|o| o.op_name == "MUL").count();
  has_gelu && mul_count >= 1 && has_sibling_gate_up_fc(sg, ops)
}

fn has_sibling_gate_up_fc(sg: &SubgraphDag, ops: &[&OperatorNode]) -> bool {
  let fcs: Vec<&OperatorNode> = ops
    .iter()
    .copied()
    .filter(|o| o.op_name == "FULLY_CONNECTED")
    .collect();
  if fcs.len() < 3 {
    return false;
  }
  for i in 0..fcs.len() {
    let Some(Some(in_i)) = fcs[i].inputs.first() else {
      continue;
    };
    let out_dim_i = fcs[i]
      .outputs
      .first()
      .copied()
      .flatten()
      .and_then(|ti| sg.tensors.get(ti))
      .and_then(|t| t.shape.last().copied());
    for fc_j in &fcs[i + 1..] {
      if fc_j.inputs.first().copied().flatten() == Some(*in_i) {
        let out_dim_j = fc_j
          .outputs
          .first()
          .copied()
          .flatten()
          .and_then(|ti| sg.tensors.get(ti))
          .and_then(|t| t.shape.last().copied());
        if out_dim_i.is_some() && out_dim_i == out_dim_j {
          return true;
        }
      }
    }
  }
  false
}

fn count_non_hc_fc(sg: &SubgraphDag, ops: &[&OperatorNode]) -> usize {
  ops
    .iter()
    .filter(|o| {
      o.op_name == "FULLY_CONNECTED"
        && o
          .inputs
          .get(1)
          .copied()
          .flatten()
          .and_then(|w| sg.tensors.get(w))
          .is_some_and(|wt| wt.shape.len() == 2)
    })
    .count()
}

pub(super) fn infer_unfused_mlp_intermediate(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
) -> Option<usize> {
  // The down projection is the final `FULLY_CONNECTED` with weight `[hidden, intermediate]`.
  let down_fc = ops.iter().rev().find(|o| o.op_name == "FULLY_CONNECTED")?;
  let w_idx = down_fc.inputs.get(1).copied().flatten()?;
  let w = sg.tensors.get(w_idx)?;
  if w.shape.len() == 2 {
    usize::try_from(w.shape[1]).ok()
  } else {
    None
  }
}

pub(super) fn extract_subblock_norms(
  sg: &SubgraphDag,
  seg: &SpineSegment,
  ops: &[&OperatorNode],
) -> Vec<NormInfo> {
  let mut norms = Vec::new();
  let first_fc_idx = ops
    .iter()
    .find(|o| o.op_name == "FULLY_CONNECTED")
    .map(|o| o.index);
  let last_fc_idx = ops
    .iter()
    .rev()
    .find(|o| o.op_name == "FULLY_CONNECTED")
    .map(|o| o.index);

  for op in ops {
    if let Some(comp) = &op.composite
      && comp.name == "odml.rms_norm"
    {
      let eps = attr_f64(comp.attributes.as_ref(), "epsilon");
      let input_is_residual = op.inputs.first().copied().flatten() == Some(seg.input_tensor);
      let input_is_stream = op
        .inputs
        .first()
        .copied()
        .flatten()
        .and_then(|ti| sg.tensors.get(ti))
        .is_some_and(|t| t.shape.len() == 3 && t.shape[1] > 1);
      let placement = if input_is_residual && input_is_stream {
        NormPlacement::Stream
      } else if input_is_residual || first_fc_idx.is_some_and(|fc| op.index < fc) {
        NormPlacement::Pre
      } else if last_fc_idx.is_some_and(|fc| op.index > fc) {
        NormPlacement::Post
      } else {
        NormPlacement::Qk
      };
      norms.push(NormInfo {
        kind: NormKind::RmsNorm,
        epsilon: eps,
        placement,
      });
    }
  }
  norms
}

pub(super) fn collect_projections(
  sg: &SubgraphDag,
  ops: &[&OperatorNode],
  quant_aux: &HashSet<usize>,
  is_mixer: bool,
) -> Vec<ProjectionInfo> {
  let mut projs = Vec::new();
  let fc_ops: Vec<&OperatorNode> = ops
    .iter()
    .copied()
    .filter(|o| o.op_name == "FULLY_CONNECTED")
    .collect();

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
    let role = if is_mixer {
      if idx + 1 == fc_ops.len() {
        "o_proj".to_owned()
      } else {
        format!("proj_{idx}")
      }
    } else if idx + 1 == fc_ops.len() {
      "down_proj".to_owned()
    } else {
      format!("ffn_proj_{idx}")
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

fn finalize_layer(
  model: &ModelDag,
  sg: &SubgraphDag,
  layer_index: usize,
  mixer: MixerBlock,
  ffn: Option<FfnBlock>,
  combined_ops: &[usize],
  quant_aux: &HashSet<usize>,
) -> TransformerLayerArch {
  let start = mixer
    .op_range
    .0
    .min(ffn.as_ref().map_or(usize::MAX, |f| f.op_range.0));
  let end = mixer
    .op_range
    .1
    .max(ffn.as_ref().map_or(0, |f| f.op_range.1));
  let (weight_bytes, estimated_params, weight_quant_schemes) =
    compute_ops_weight_metrics(model.section_index, sg, combined_ops, quant_aux);
  let pattern_tag = format_layer_pattern_tag(&mixer, ffn.as_ref());

  TransformerLayerArch {
    layer_index,
    op_range: (start, end),
    pattern_tag,
    mixer,
    ffn,
    post_layer_injections: Vec::new(),
    weight_bytes,
    estimated_params,
    weight_quant_schemes,
  }
}

fn format_layer_pattern_tag(mixer: &MixerBlock, ffn: Option<&FfnBlock>) -> String {
  let mixer_tag = match mixer.kind {
    MixerKind::FullAttention => {
      if mixer
        .kv_cache
        .as_ref()
        .is_some_and(|kv| kv.shared_from_layer.is_some())
      {
        "GQA(KVShared)".to_owned()
      } else if mixer.output_gate {
        "GQA(Gated)".to_owned()
      } else {
        "GQA(Global)".to_owned()
      }
    }
    MixerKind::SlidingWindowAttention => {
      if let Some(win) = mixer
        .kv_cache
        .as_ref()
        .and_then(|kv| kv.sliding_window_size)
      {
        format!("SWA({win})")
      } else {
        "SWA".to_owned()
      }
    }
    MixerKind::SparseAttention => {
      if mixer.output_gate {
        "QSA(Gated)".to_owned()
      } else {
        "QSA".to_owned()
      }
    }
    MixerKind::GatedDeltaNet => "GatedDeltaNet".to_owned(),
    MixerKind::NpuDispatchOpaque => "NpuDispatchOpaque".to_owned(),
    MixerKind::Unknown => "UnknownMixer".to_owned(),
  };

  let Some(ffn) = ffn else {
    return mixer_tag;
  };
  let ffn_tag = match ffn.kind {
    FfnKind::SwiGlu => "SwiGLU",
    FfnKind::GeGlu => "GeGLU",
    FfnKind::GeluMlp => "GELU",
    FfnKind::MoE => {
      if ffn.moe.as_ref().is_some_and(|m| m.shared_expert.is_some()) {
        "MoE+Shared"
      } else {
        "MoE"
      }
    }
    FfnKind::NpuDispatchOpaque => "NpuDispatch",
    FfnKind::Unknown => "UnknownFFN",
  };
  format!("{mixer_tag}+{ffn_tag}")
}

fn build_layer_schedule(layers: &[TransformerLayerArch]) -> Vec<LayerScheduleRun> {
  let mut runs: Vec<LayerScheduleRun> = Vec::new();
  for layer in layers {
    if let Some(last) = runs.last_mut()
      && last.pattern_tag == layer.pattern_tag
    {
      last.count += 1;
      last.end_layer_inclusive = layer.layer_index;
    } else {
      runs.push(LayerScheduleRun {
        count: 1,
        pattern_tag: layer.pattern_tag.clone(),
        start_layer: layer.layer_index,
        end_layer_inclusive: layer.layer_index,
      });
    }
  }
  runs
}

fn analyze_lm_head(
  sg: &SubgraphDag,
  start_op: usize,
  quant_aux: &HashSet<usize>,
  is_multi_stream: bool,
) -> Option<LmHeadInfo> {
  if start_op >= sg.operators.len() {
    return None;
  }
  let tail_ops = &sg.operators[start_op..];
  let final_norm = tail_ops.iter().find_map(|op| {
    op.composite
      .as_ref()
      .filter(|c| c.name == "odml.rms_norm")
      .map(|c| NormInfo {
        kind: NormKind::RmsNorm,
        epsilon: attr_f64(c.attributes.as_ref(), "epsilon"),
        placement: NormPlacement::Final,
      })
  });

  // Final LM head projection is the last `FULLY_CONNECTED` in the tail.
  let lm_fc = tail_ops
    .iter()
    .rev()
    .find(|o| o.op_name == "FULLY_CONNECTED");
  let (lm_head_shape, lm_head_quant, vocab_size) = match lm_fc
    .and_then(|o| o.inputs.get(1).copied().flatten())
    .and_then(|w_idx| sg.tensors.get(w_idx))
  {
    Some(w) => {
      let vocab = w
        .shape
        .first()
        .copied()
        .and_then(|d| usize::try_from(d).ok());
      (
        Some(w.shape.clone()),
        Some(format_tensor_quant(w, quant_aux.contains(&w.index))),
        vocab,
      )
    }
    None => (None, None, None),
  };

  let uses_hyper_connection_collapse =
    is_multi_stream && tail_ops.iter().any(|o| o.op_name == "MEAN");

  Some(LmHeadInfo {
    op_range: (start_op, sg.operators.len()),
    final_norm,
    lm_head_shape,
    lm_head_quant,
    vocab_size,
    uses_hyper_connection_collapse,
  })
}

fn infer_max_context_length(
  model: &ModelDag,
  sg: &SubgraphDag,
  layers: &[TransformerLayerArch],
) -> Option<usize> {
  // 1. Prefer authoritative `StateFeedbackEdge.maximum_sequence_length`.
  if let Some(max_len) = model
    .state_feedback_edges
    .iter()
    .filter_map(|e| e.maximum_sequence_length)
    .filter(|&v| v > 0)
    .max()
    .and_then(|v| usize::try_from(v).ok())
  {
    return Some(max_len);
  }
  // 2. Next check `odml.cache_update` `cache_size` attribute.
  if let Some(max_len) = layers
    .iter()
    .filter_map(|l| l.mixer.kv_cache.as_ref().and_then(|kv| kv.cache_size))
    .filter(|&v| v > 0)
    .max()
    .and_then(|v| usize::try_from(v).ok())
  {
    return Some(max_len);
  }
  // 3. Fallback: mask tensor last dimension.
  sg.tensors
    .iter()
    .find(|t| t.is_graph_input && t.name.as_deref().is_some_and(|n| n.contains("mask")))
    .and_then(|t| t.shape.last().copied())
    .and_then(|v| usize::try_from(v).ok())
}

fn detect_tied_embeddings(
  section_index: Option<usize>,
  sg: &SubgraphDag,
  embed_weight_tensor: Option<usize>,
  head_start_op: usize,
) -> Option<bool> {
  let emb_idx = embed_weight_tensor?;
  let emb_key = physical_weight_key(section_index, &sg.tensors.get(emb_idx)?.storage)?;
  let head_fc = sg
    .operators
    .get(head_start_op..)?
    .iter()
    .rev()
    .find(|o| o.op_name == "FULLY_CONNECTED")?;
  let head_w_idx = head_fc.inputs.get(1).copied().flatten()?;
  let head_key = physical_weight_key(section_index, &sg.tensors.get(head_w_idx)?.storage)?;
  Some(emb_key == head_key)
}

fn collect_special_operators(
  model: &ModelDag,
  canonical_sg: &SubgraphDag,
) -> Vec<SpecialOperatorSummary> {
  struct Acc {
    kind: &'static str,
    count_in_model: usize,
    count_in_canonical: usize,
    sample_attributes: Option<serde_json::Value>,
    sample_decomp: Option<usize>,
  }

  let mut map: BTreeMap<String, Acc> = BTreeMap::new();
  for sg in &model.subgraphs {
    let is_canon = sg.index == canonical_sg.index;
    for op in &sg.operators {
      if let Some(comp) = &op.composite {
        let entry = map.entry(comp.name.clone()).or_insert(Acc {
          kind: "composite",
          count_in_model: 0,
          count_in_canonical: 0,
          sample_attributes: None,
          sample_decomp: None,
        });
        entry.count_in_model += 1;
        if is_canon {
          entry.count_in_canonical += 1;
        }
        if entry.sample_attributes.is_none()
          && let Some(DecodedCustomOptions::Flexbuffers { value }) = &comp.attributes
        {
          entry.sample_attributes = Some(value.clone());
        }
        if entry.sample_decomp.is_none() {
          entry.sample_decomp = comp.decomposition_subgraph_index;
        }
      } else if let Some(code) = &op.custom_code {
        let entry = map.entry(format!("CUSTOM:{code}")).or_insert(Acc {
          kind: "custom",
          count_in_model: 0,
          count_in_canonical: 0,
          sample_attributes: None,
          sample_decomp: None,
        });
        entry.count_in_model += 1;
        if is_canon {
          entry.count_in_canonical += 1;
        }
        if entry.sample_attributes.is_none()
          && let Some(DecodedCustomOptions::Flexbuffers { value }) = &op.custom_options
        {
          entry.sample_attributes = Some(value.clone());
        }
      }
    }
  }

  map
    .into_iter()
    .map(|(name, acc)| SpecialOperatorSummary {
      name,
      kind: acc.kind.to_owned(),
      count_in_model: acc.count_in_model,
      count_in_canonical_subgraph: acc.count_in_canonical,
      sample_attributes: acc.sample_attributes,
      sample_decomposition_subgraph: acc.sample_decomp,
    })
    .collect()
}
