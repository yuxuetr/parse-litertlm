use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::dag::{ModelDag, OperatorNode, SubgraphDag, TensorNode, TensorRole};
use crate::proto::{ExecutorMetadataInfo, StateBufferType};

use super::{
  ActivationPeakEstimate, ArchLlmMetadataSummary, ComponentMemoryEntry, ComponentSummary,
  ContextMemoryPoint, LanguageModelArch, MemoryFootprintEstimate, MixerKind, QuantizationSummary,
  StateMemorySummary,
};

// ---------------------------------------------------------------------------
// Static On-Device Memory Footprint Estimation
// ---------------------------------------------------------------------------

pub(super) fn dtype_bits(dtype: &str) -> Option<u64> {
  match dtype {
    "INT2" => Some(2),
    "INT4" | "UINT4" => Some(4),
    "INT8" | "UINT8" | "BOOL" | "FLOAT8_E4M3FN" | "FLOAT8_E5M2" => Some(8),
    "FLOAT16" | "BFLOAT16" | "INT16" | "UINT16" => Some(16),
    "FLOAT32" | "INT32" | "UINT32" => Some(32),
    "FLOAT64" | "INT64" | "UINT64" | "COMPLEX64" => Some(64),
    "COMPLEX128" => Some(128),
    _ => None,
  }
}

fn tensor_static_bytes(tensor: &TensorNode) -> Option<u64> {
  let bits = dtype_bits(&tensor.dtype)?;
  if tensor.shape.is_empty() {
    return tensor.has_rank.then(|| bits.div_ceil(8));
  }
  let mut elems: u64 = 1;
  for &d in &tensor.shape {
    if d <= 0 {
      return None;
    }
    elems = elems.saturating_mul(d as u64);
  }
  Some(elems.saturating_mul(bits).div_ceil(8))
}

fn tensor_bits_per_token_along_axis(tensor: &TensorNode, axis: usize) -> Option<u64> {
  let bits = dtype_bits(&tensor.dtype)?;
  if axis >= tensor.shape.len() {
    return None;
  }
  let mut elems_per_tok: u64 = 1;
  for (i, &d) in tensor.shape.iter().enumerate() {
    if i == axis {
      continue;
    }
    if d <= 0 {
      return None;
    }
    elems_per_tok = elems_per_tok.saturating_mul(d as u64);
  }
  Some(elems_per_tok.saturating_mul(bits))
}

fn resolve_axis_index(rank: usize, raw_axis: i32) -> Option<usize> {
  if rank == 0 {
    return None;
  }
  if raw_axis >= 0 {
    let ax = usize::try_from(raw_axis).ok()?;
    (ax < rank).then_some(ax)
  } else {
    let neg = usize::try_from(raw_axis.unsigned_abs()).ok()?;
    rank.checked_sub(neg)
  }
}

fn infer_kv_sequence_axis(tensor: &TensorNode, max_ctx_hint: Option<usize>) -> Option<usize> {
  if tensor.shape.len() < 2 {
    return None;
  }
  if let Some(hint) = max_ctx_hint
    && let Ok(hint_i32) = i32::try_from(hint)
    && let Some((ax, _)) = tensor
      .shape
      .iter()
      .enumerate()
      .skip(1)
      .find(|&(_, &d)| d == hint_i32)
  {
    return Some(ax);
  }
  // Standard 4D KV cache layouts: [B, H, T, D] or [B, H, D, T] where T is larger than D.
  if tensor.shape.len() == 4 {
    let d2 = tensor.shape[2];
    let d3 = tensor.shape[3];
    if d2 > 0 && d3 > 0 && d2 != d3 {
      return Some(if d2 > d3 { 2 } else { 3 });
    }
  }
  // Fallback: largest positive dimension after batch axis 0.
  tensor
    .shape
    .iter()
    .enumerate()
    .skip(1)
    .filter(|&(_, &d)| d > 1)
    .max_by_key(|&(_, &d)| d)
    .map(|(ax, _)| ax)
}

fn classify_untyped_state_tensor(
  tensor: &TensorNode,
  port_name: Option<&str>,
  known_recurrent_names: &HashSet<&str>,
  known_local_names: &HashSet<&str>,
  known_global_names: &HashSet<&str>,
) -> StateBufferType {
  for candidate in port_name.into_iter().chain(tensor.name.as_deref()) {
    if known_recurrent_names.contains(candidate) {
      return StateBufferType::LinearAttention;
    }
    if known_local_names.contains(candidate) {
      return StateBufferType::LocalKeyCache;
    }
    if known_global_names.contains(candidate) {
      return StateBufferType::GlobalKeyCache;
    }
    let lower = candidate.to_ascii_lowercase();
    if lower.contains("conv")
      || lower.contains("gdn")
      || lower.contains("delta")
      || lower.contains("ple_")
      || lower.contains("recurrent")
      || lower.contains("linear_attn")
    {
      return StateBufferType::LinearAttention;
    }
    if lower.contains("local") || lower.contains("swa") || lower.contains("sliding") {
      return StateBufferType::LocalKeyCache;
    }
    if lower.contains("kv_cache_k") || lower.contains("k_cache") {
      return StateBufferType::GlobalKeyCache;
    }
    if lower.contains("kv_cache_v") || lower.contains("v_cache") {
      return StateBufferType::GlobalValueCache;
    }
  }
  StateBufferType::Unspecified
}

fn resolve_context_lengths(
  lm: &LanguageModelArch,
  llm_metadata: Option<&ArchLlmMetadataSummary>,
  executor_metadata: Option<&ExecutorMetadataInfo>,
) -> Vec<(usize, Vec<String>)> {
  let default_ctx = llm_metadata
    .and_then(|m| m.max_num_tokens)
    .and_then(|v| usize::try_from(v).ok())
    .filter(|&v| v > 0);
  let max_ctx = lm
    .dimensions
    .max_context_length
    .filter(|&v| v > 0)
    .or_else(|| {
      executor_metadata
        .and_then(|e| e.llm_executor.as_ref())
        .and_then(|le| le.max_history_size)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
    });

  let mut points: BTreeMap<usize, Vec<String>> = BTreeMap::new();
  for standard_ctx in [4_096usize, 32_768usize] {
    if max_ctx.is_none_or(|cap| standard_ctx <= cap) {
      points.entry(standard_ctx).or_default();
    }
  }
  if let Some(d) = default_ctx {
    points.entry(d).or_default().push("default_ctx".to_owned());
  }
  if let Some(m) = max_ctx {
    points.entry(m).or_default().push("max_ctx".to_owned());
  }
  if points.is_empty() {
    points.insert(4_096, Vec::new());
    points.insert(32_768, Vec::new());
  }
  points.into_iter().collect()
}

pub(super) fn estimate_memory_footprint(
  components: &[ComponentSummary],
  quantization_summary: &QuantizationSummary,
  lm_model: Option<&ModelDag>,
  language_model: Option<&LanguageModelArch>,
  llm_metadata: Option<&ArchLlmMetadataSummary>,
  executor_metadata: Option<&ExecutorMetadataInfo>,
) -> Option<MemoryFootprintEstimate> {
  if components.is_empty() && language_model.is_none() {
    return None;
  }

  let weights_total_bytes = quantization_summary.total_unique_weight_bytes;
  let component_weights: Vec<ComponentMemoryEntry> = components
    .iter()
    .map(|c| ComponentMemoryEntry {
      section_index: c.section_index,
      model_type: c.model_type.clone(),
      role: c.role,
      backend_constraint: c.backend_constraint.clone(),
      weight_bytes: c.weight_bytes,
    })
    .collect();

  let Some((model, lm)) = lm_model.zip(language_model) else {
    return Some(MemoryFootprintEstimate {
      weights_total_bytes,
      component_weights,
      state_summary: None,
      context_estimates: Vec::new(),
      decode_activation_peak: None,
    });
  };

  let Some(sg) = model.subgraphs.get(lm.canonical_subgraph) else {
    return Some(MemoryFootprintEstimate {
      weights_total_bytes,
      component_weights,
      state_summary: None,
      context_estimates: Vec::new(),
      decode_activation_peak: None,
    });
  };

  let decode_activation_peak = estimate_decode_activation_peak(sg, &lm.canonical_signature);
  let peak_act_bytes = decode_activation_peak.peak_bytes;

  let (state_summary, context_estimates) = estimate_decode_state_memory(
    model,
    sg,
    lm,
    llm_metadata,
    executor_metadata,
    weights_total_bytes,
    peak_act_bytes,
  );

  Some(MemoryFootprintEstimate {
    weights_total_bytes,
    component_weights,
    state_summary,
    context_estimates,
    decode_activation_peak: Some(decode_activation_peak),
  })
}

fn estimate_decode_state_memory(
  model: &ModelDag,
  sg: &SubgraphDag,
  lm: &LanguageModelArch,
  llm_metadata: Option<&ArchLlmMetadataSummary>,
  executor_metadata: Option<&ExecutorMetadataInfo>,
  weights_total_bytes: u64,
  peak_act_bytes: u64,
) -> (Option<StateMemorySummary>, Vec<ContextMemoryPoint>) {
  let kv_shared_layers = lm
    .layers
    .iter()
    .filter(|l| {
      l.mixer
        .kv_cache
        .as_ref()
        .and_then(|k| k.shared_from_layer)
        .is_some()
    })
    .count();

  let mut port_names: HashMap<usize, &str> = HashMap::new();
  if let Some(sig) = model
    .signatures
    .iter()
    .find(|s| s.subgraph_index == sg.index && s.signature_key == lm.canonical_signature)
  {
    for p in sig.inputs.iter().chain(&sig.outputs) {
      port_names.entry(p.tensor_index).or_insert(p.name.as_str());
    }
  }

  let mut known_recurrent_names: HashSet<&str> = HashSet::new();
  let mut known_local_names: HashSet<&str> = HashSet::new();
  let mut known_global_names: HashSet<&str> = HashSet::new();
  for layer in &lm.layers {
    if let Some(gdn) = &layer.mixer.gated_delta {
      for name in &gdn.state_names {
        known_recurrent_names.insert(name.as_str());
      }
    }
    for inj in &layer.post_layer_injections {
      for name in &inj.state_names {
        known_recurrent_names.insert(name.as_str());
      }
    }
    if let Some(kv) = &layer.mixer.kv_cache
      && kv.shared_from_layer.is_none()
    {
      let is_local = matches!(
        kv.state_type,
        StateBufferType::LocalKeyCache | StateBufferType::LocalValueCache
      ) || kv.is_ring_buffer == Some(true)
        || layer.mixer.kind == MixerKind::SlidingWindowAttention;
      let target = if is_local {
        &mut known_local_names
      } else {
        &mut known_global_names
      };
      if let Some(k) = kv.key_state_name.as_deref() {
        target.insert(k);
      }
      if let Some(v) = kv.value_state_name.as_deref() {
        target.insert(v);
      }
    }
  }

  let max_ctx_hint = lm.dimensions.max_context_length.or_else(|| {
    executor_metadata
      .and_then(|e| e.llm_executor.as_ref())
      .and_then(|le| le.max_history_size)
      .and_then(|v| usize::try_from(v).ok())
  });

  // Collect resident state tensors without double-counting paired input/output buffers.
  let mut covered_tensors: HashSet<usize> = HashSet::new();
  let mut resident_entries: Vec<(&TensorNode, StateBufferType, Option<i32>)> = Vec::new();

  for edge in &model.state_feedback_edges {
    let binding = edge
      .decode_bindings
      .iter()
      .find(|b| b.subgraph_index == sg.index && b.signature_key == lm.canonical_signature)
      .or_else(|| {
        edge
          .decode_bindings
          .iter()
          .find(|b| b.subgraph_index == sg.index)
      });
    let Some(b) = binding else {
      continue;
    };
    let Some(t_idx) = b.input_tensor.or(b.output_tensor) else {
      continue;
    };
    if let Some(out_idx) = b.output_tensor {
      covered_tensors.insert(out_idx);
    }
    if covered_tensors.insert(t_idx)
      && let Some(tensor) = sg.tensors.get(t_idx)
    {
      resident_entries.push((tensor, edge.state_type, edge.sequence_axis));
    }
  }

  for tensor in &sg.tensors {
    if tensor.role != TensorRole::State
      || !tensor.is_graph_input
      || tensor.producer_op.is_some()
      || !covered_tensors.insert(tensor.index)
    {
      continue;
    }
    let st = tensor.state_type.unwrap_or_else(|| {
      classify_untyped_state_tensor(
        tensor,
        port_names.get(&tensor.index).copied(),
        &known_recurrent_names,
        &known_local_names,
        &known_global_names,
      )
    });
    resident_entries.push((tensor, st, None));
  }

  if resident_entries.is_empty() && kv_shared_layers == 0 {
    return (None, Vec::new());
  }

  let mut global_kv_buffers: usize = 0;
  let mut global_kv_bits_per_token: u64 = 0;
  let mut global_kv_fixed_fallback_bytes: u64 = 0;
  let mut swa_kv_buffers: usize = 0;
  let mut swa_fixed_cap_bytes: u64 = 0;
  let mut recurrent_state_buffers: usize = 0;
  let mut recurrent_state_bytes: u64 = 0;
  let mut other_state_buffers: usize = 0;
  let mut other_state_constant_bytes: u64 = 0;
  let mut other_state_bits_per_token: u64 = 0;
  let mut state_dtypes: BTreeSet<String> = BTreeSet::new();

  for (tensor, state_type, seq_axis_raw) in resident_entries {
    state_dtypes.insert(tensor.dtype.clone());
    match state_type {
      StateBufferType::GlobalKeyCache | StateBufferType::GlobalValueCache => {
        global_kv_buffers += 1;
        let axis = seq_axis_raw
          .and_then(|raw| resolve_axis_index(tensor.shape.len(), raw))
          .or_else(|| infer_kv_sequence_axis(tensor, max_ctx_hint));
        if let Some(ax) = axis
          && let Some(bits_per_tok) = tensor_bits_per_token_along_axis(tensor, ax)
        {
          global_kv_bits_per_token = global_kv_bits_per_token.saturating_add(bits_per_tok);
        } else if let Some(static_bytes) = tensor_static_bytes(tensor) {
          global_kv_fixed_fallback_bytes =
            global_kv_fixed_fallback_bytes.saturating_add(static_bytes);
        }
      }
      StateBufferType::LocalKeyCache | StateBufferType::LocalValueCache => {
        swa_kv_buffers += 1;
        if let Some(static_bytes) = tensor_static_bytes(tensor) {
          swa_fixed_cap_bytes = swa_fixed_cap_bytes.saturating_add(static_bytes);
        }
      }
      StateBufferType::LinearAttention => {
        recurrent_state_buffers += 1;
        if let Some(static_bytes) = tensor_static_bytes(tensor) {
          recurrent_state_bytes = recurrent_state_bytes.saturating_add(static_bytes);
        }
      }
      StateBufferType::Unspecified | StateBufferType::Unknown(_) => {
        other_state_buffers += 1;
        if let Some(raw) = seq_axis_raw
          && let Some(ax) = resolve_axis_index(tensor.shape.len(), raw)
          && let Some(bits_per_tok) = tensor_bits_per_token_along_axis(tensor, ax)
        {
          other_state_bits_per_token = other_state_bits_per_token.saturating_add(bits_per_tok);
        } else if let Some(static_bytes) = tensor_static_bytes(tensor) {
          other_state_constant_bytes = other_state_constant_bytes.saturating_add(static_bytes);
        }
      }
    }
  }

  let summary = StateMemorySummary {
    global_kv_buffers,
    global_kv_bytes_per_token: global_kv_bits_per_token.div_ceil(8),
    swa_kv_buffers,
    swa_fixed_cap_bytes,
    kv_shared_layers,
    recurrent_state_buffers,
    recurrent_state_bytes,
    other_state_buffers,
    other_state_constant_bytes,
    other_state_bytes_per_token: other_state_bits_per_token.div_ceil(8),
    state_dtypes: state_dtypes.into_iter().collect(),
  };

  let contexts = resolve_context_lengths(lm, llm_metadata, executor_metadata);
  let mut context_estimates = Vec::with_capacity(contexts.len());
  for (ctx, labels) in contexts {
    let global_kv_bytes = global_kv_bits_per_token
      .saturating_mul(ctx as u64)
      .div_ceil(8)
      .saturating_add(global_kv_fixed_fallback_bytes);
    let swa_kv_bytes = swa_fixed_cap_bytes;
    let other_state_bytes = other_state_bits_per_token
      .saturating_mul(ctx as u64)
      .div_ceil(8)
      .saturating_add(other_state_constant_bytes);
    let total_state_bytes = global_kv_bytes
      .saturating_add(swa_kv_bytes)
      .saturating_add(recurrent_state_bytes)
      .saturating_add(other_state_bytes);
    let total_estimated_bytes = weights_total_bytes
      .saturating_add(total_state_bytes)
      .saturating_add(peak_act_bytes);

    context_estimates.push(ContextMemoryPoint {
      context_length: ctx,
      labels,
      global_kv_bytes,
      swa_kv_bytes,
      recurrent_state_bytes,
      other_state_bytes,
      total_state_bytes,
      total_estimated_bytes,
    });
  }

  (Some(summary), context_estimates)
}

fn is_in_place_state_update_op(op: &OperatorNode) -> bool {
  if let Some(comp) = &op.composite
    && matches!(
      comp.name.as_str(),
      "odml.cache_update" | "odml.update_kv_cache"
    )
  {
    return true;
  }
  if let Some(custom) = op.custom_code.as_deref() {
    let lower = custom.to_ascii_lowercase();
    if lower.contains("cache_update") || lower.contains("gated_delta_update") {
      return true;
    }
  }
  false
}

pub(super) fn estimate_decode_activation_peak(
  sg: &SubgraphDag,
  signature: &str,
) -> ActivationPeakEstimate {
  // Exclude in-place state update outputs whose (shape, dtype) alias a TensorRole::State input
  // even when not bound directly as a SignatureDef state output.
  let mut state_alias_tensors: HashSet<usize> = HashSet::new();
  for op in &sg.operators {
    if !is_in_place_state_update_op(op) {
      continue;
    }
    let state_in_sigs: Vec<(&[i32], &str)> = op
      .inputs
      .iter()
      .flatten()
      .filter_map(|&ti| sg.tensors.get(ti))
      .filter(|t| t.role == TensorRole::State)
      .map(|t| (t.shape.as_slice(), t.dtype.as_str()))
      .collect();
    if state_in_sigs.is_empty() {
      continue;
    }
    for &out_idx in op.outputs.iter().flatten() {
      if let Some(out_t) = sg.tensors.get(out_idx)
        && state_in_sigs
          .iter()
          .any(|&(shape, dtype)| shape == out_t.shape.as_slice() && dtype == out_t.dtype.as_str())
      {
        state_alias_tensors.insert(out_idx);
      }
    }
  }

  let op_count = sg.operators.len();
  let mut births: Vec<Vec<u64>> = vec![Vec::new(); op_count];
  let mut deaths: Vec<Vec<u64>> = vec![Vec::new(); op_count];
  let mut dynamic_tensors_skipped: usize = 0;

  let mut largest_tensor_bytes: u64 = 0;
  let mut largest_tensor_name: Option<String> = None;
  let mut largest_tensor_shape: Vec<i32> = Vec::new();
  let mut largest_tensor_dtype: Option<String> = None;
  let mut no_op_total_bytes: u64 = 0;
  let mut no_op_live_tensors: usize = 0;

  for tensor in &sg.tensors {
    if tensor.storage.is_constant()
      || tensor.role == TensorRole::State
      || state_alias_tensors.contains(&tensor.index)
    {
      continue;
    }
    if !tensor.is_graph_input
      && !tensor.is_graph_output
      && tensor.producer_op.is_none()
      && tensor.consumer_ops.is_empty()
    {
      continue;
    }
    let Some(size_bytes) = tensor_static_bytes(tensor) else {
      dynamic_tensors_skipped += 1;
      continue;
    };

    if size_bytes > largest_tensor_bytes {
      largest_tensor_bytes = size_bytes;
      largest_tensor_name = tensor.name.clone();
      largest_tensor_shape = tensor.shape.clone();
      largest_tensor_dtype = Some(tensor.dtype.clone());
    }

    if op_count == 0 {
      no_op_total_bytes = no_op_total_bytes.saturating_add(size_bytes);
      no_op_live_tensors += 1;
      continue;
    }

    let birth_op = tensor
      .producer_op
      .map_or(0, |p| p.min(op_count.saturating_sub(1)));
    births[birth_op].push(size_bytes);

    if !tensor.is_graph_output {
      let last_consumer = tensor
        .consumer_ops
        .iter()
        .copied()
        .filter(|&c| c < op_count)
        .max()
        .unwrap_or(birth_op);
      let death_op = last_consumer.max(birth_op);
      deaths[death_op].push(size_bytes);
    }
  }

  if op_count == 0 {
    return ActivationPeakEstimate {
      subgraph_index: sg.index,
      signature: signature.to_owned(),
      peak_bytes: no_op_total_bytes,
      peak_live_tensors: no_op_live_tensors,
      peak_op_index: None,
      peak_op_name: None,
      largest_tensor_name,
      largest_tensor_shape,
      largest_tensor_dtype,
      largest_tensor_bytes,
      dynamic_tensors_skipped,
    };
  }

  let mut live_bytes: u64 = 0;
  let mut live_tensors: usize = 0;
  let mut peak_bytes: u64 = 0;
  let mut peak_live_tensors: usize = 0;
  let mut peak_op_index: Option<usize> = None;
  let mut peak_op_name: Option<String> = None;

  for op_idx in 0..op_count {
    for &sz in &births[op_idx] {
      live_bytes = live_bytes.saturating_add(sz);
      live_tensors += 1;
    }
    if live_bytes > peak_bytes {
      peak_bytes = live_bytes;
      peak_live_tensors = live_tensors;
      peak_op_index = Some(op_idx);
      peak_op_name = sg.operators.get(op_idx).map(|op| op.display_name.clone());
    }
    for &sz in &deaths[op_idx] {
      live_bytes = live_bytes.saturating_sub(sz);
      live_tensors = live_tensors.saturating_sub(1);
    }
  }

  ActivationPeakEstimate {
    subgraph_index: sg.index,
    signature: signature.to_owned(),
    peak_bytes,
    peak_live_tensors,
    peak_op_index,
    peak_op_name,
    largest_tensor_name,
    largest_tensor_shape,
    largest_tensor_dtype,
    largest_tensor_bytes,
    dynamic_tensors_skipped,
  }
}
