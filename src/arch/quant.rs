use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::container::SectionInfo;
use crate::dag::{ModelDag, QuantizationDetailsInfo, SubgraphDag, TensorNode, TensorStorage};

use super::{ComponentRole, ComponentSummary, QuantBucket, QuantizationSummary};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum PhysicalWeightKey {
  Inline(Option<usize>, u32),
  Appended(Option<usize>, u64, u64),
  External(Option<usize>, u32, u64, u64),
}

pub(super) fn physical_weight_key(
  section_index: Option<usize>,
  storage: &TensorStorage,
) -> Option<PhysicalWeightKey> {
  match storage {
    TensorStorage::None => None,
    TensorStorage::Inline { buffer_index, .. } => {
      Some(PhysicalWeightKey::Inline(section_index, *buffer_index))
    }
    TensorStorage::AppendedOffset {
      offset, size_bytes, ..
    } => Some(PhysicalWeightKey::Appended(
      section_index,
      *offset,
      *size_bytes,
    )),
    TensorStorage::ExternalBuffer {
      group_index,
      offset,
      length,
      ..
    } => Some(PhysicalWeightKey::External(
      section_index,
      *group_index,
      *offset,
      *length,
    )),
  }
}

/// Identifies tensor indices in `sg` that serve as blockwise/multi-axis quantization scale/zero-point metadata.
pub(super) fn collect_quant_aux_tensors(sg: &SubgraphDag) -> HashSet<usize> {
  let mut aux = HashSet::new();
  for t in &sg.tensors {
    if let Some(q) = &t.quantization
      && let Some(details) = &q.details
    {
      match details {
        QuantizationDetailsInfo::Blockwise {
          scales_tensor,
          zero_points_tensor,
          ..
        }
        | QuantizationDetailsInfo::MultiAxis {
          scales_tensor,
          zero_points_tensor,
          ..
        } => {
          if let Ok(idx) = usize::try_from(*scales_tensor) {
            aux.insert(idx);
          }
          if let Ok(idx) = usize::try_from(*zero_points_tensor) {
            aux.insert(idx);
          }
        }
        QuantizationDetailsInfo::Custom { .. } => {}
      }
    }
  }
  aux
}

pub(super) fn quant_scheme_label(tensor: &TensorNode, is_quant_aux: bool) -> String {
  if is_quant_aux {
    return "quant_scale".to_owned();
  }
  let Some(q) = &tensor.quantization else {
    return "unquantized".to_owned();
  };
  if let Some(details) = &q.details {
    return match details {
      QuantizationDetailsInfo::Blockwise { block_size, .. } => {
        format!("blockwise({block_size})")
      }
      QuantizationDetailsInfo::MultiAxis { block_size, .. } => {
        format!("multi_axis({block_size})")
      }
      QuantizationDetailsInfo::Custom { .. } => "custom".to_owned(),
    };
  }
  if q.scale_count > 1 {
    "per_channel".to_owned()
  } else if q.scale_count == 1 {
    "per_tensor".to_owned()
  } else {
    "unquantized".to_owned()
  }
}

pub(super) fn format_tensor_quant(tensor: &TensorNode, is_quant_aux: bool) -> String {
  let scheme = quant_scheme_label(tensor, is_quant_aux);
  if scheme == "unquantized" {
    tensor.dtype.clone()
  } else {
    format!("{} {scheme}", tensor.dtype)
  }
}

pub(super) fn tensor_logical_elements(tensor: &TensorNode) -> u64 {
  if tensor.shape.is_empty() {
    return if tensor.storage.is_constant() { 1 } else { 0 };
  }
  let mut prod: u64 = 1;
  for &d in &tensor.shape {
    if d <= 0 {
      return 0;
    }
    prod = prod.saturating_mul(d as u64);
  }
  prod
}

pub(super) fn is_parameter_tensor(tensor: &TensorNode, is_quant_aux: bool) -> bool {
  if is_quant_aux || !tensor.storage.is_constant() {
    return false;
  }
  // Exclude integer shape/index/LUT constants (INT32/INT64/BOOL/STRING) and tiny scalar constants.
  if matches!(
    tensor.dtype.as_str(),
    "INT32" | "INT64" | "UINT32" | "UINT64" | "BOOL" | "STRING" | "INT16"
  ) {
    return false;
  }
  let elems = tensor_logical_elements(tensor);
  // Count 2D+ weight matrices, 1D norm/bias vectors (>= 16 elems), and quantized weights.
  tensor.shape.len() >= 2 || elems >= 16
}

pub(super) struct ModelWeightMetrics {
  pub(super) total_bytes: u64,
  pub(super) total_params: u64,
  scale_bytes: u64,
  sparse_tensors: usize,
  quantized_bias_types: BTreeSet<String>,
  buckets: Vec<QuantBucket>,
}

pub(super) fn summarize_model_weights(model: &ModelDag) -> ModelWeightMetrics {
  let mut seen: HashSet<PhysicalWeightKey> = HashSet::new();
  let mut buckets: BTreeMap<(String, String), (usize, u64, u64)> = BTreeMap::new();
  let mut total_bytes: u64 = 0;
  let mut total_params: u64 = 0;
  let mut scale_bytes: u64 = 0;
  let mut sparse_tensors: usize = 0;
  let mut quantized_bias_types: BTreeSet<String> = BTreeSet::new();

  for sg in &model.subgraphs {
    let quant_aux = collect_quant_aux_tensors(sg);
    for t in &sg.tensors {
      let Some(key) = physical_weight_key(model.section_index, &t.storage) else {
        continue;
      };
      if !seen.insert(key) {
        continue;
      }
      if t.sparsity.is_some() {
        sparse_tensors += 1;
      }
      let bytes = t.storage.size_bytes();
      let is_aux = quant_aux.contains(&t.index);
      let scheme = quant_scheme_label(t, is_aux);
      let elems = tensor_logical_elements(t);
      total_bytes = total_bytes.saturating_add(bytes);
      if is_aux {
        scale_bytes = scale_bytes.saturating_add(bytes);
      } else if is_parameter_tensor(t, false) {
        total_params = total_params.saturating_add(elems);
      }
      let entry = buckets
        .entry((t.dtype.clone(), scheme))
        .or_insert((0, 0, 0));
      entry.0 += 1;
      entry.1 = entry.1.saturating_add(bytes);
      entry.2 = entry.2.saturating_add(elems);
    }

    for op in &sg.operators {
      if let Some(qbt) = op
        .builtin_options
        .as_ref()
        .and_then(|v| v.get("quantized_bias_type"))
        .and_then(serde_json::Value::as_str)
      {
        let has_quant_weight = op
          .inputs
          .get(1)
          .copied()
          .flatten()
          .and_then(|ti| sg.tensors.get(ti))
          .is_some_and(|w| w.quantization.is_some() || w.dtype.starts_with("INT"));
        if has_quant_weight {
          quantized_bias_types.insert(qbt.to_owned());
        }
      }
    }
  }

  let mut list: Vec<QuantBucket> = buckets
    .into_iter()
    .map(
      |((dtype, scheme), (unique_tensors, total_bytes, logical_elements))| QuantBucket {
        dtype,
        scheme,
        unique_tensors,
        total_bytes,
        logical_elements,
      },
    )
    .collect();
  list.sort_by_key(|a| std::cmp::Reverse(a.total_bytes));
  ModelWeightMetrics {
    total_bytes,
    total_params,
    scale_bytes,
    sparse_tensors,
    quantized_bias_types,
    buckets: list,
  }
}

pub(super) fn build_components_and_quant_summary(
  models: &[&ModelDag],
  sections: &[SectionInfo],
) -> (Vec<ComponentSummary>, QuantizationSummary) {
  let mut components = Vec::with_capacity(models.len());
  let mut global_buckets: BTreeMap<(String, String), (usize, u64, u64)> = BTreeMap::new();
  let mut total_bytes: u64 = 0;
  let mut total_params: u64 = 0;
  let mut scale_bytes: u64 = 0;
  let mut sparse_tensors: usize = 0;
  let mut quantized_bias_types: BTreeSet<String> = BTreeSet::new();

  for model in models {
    let m = summarize_model_weights(model);
    total_bytes = total_bytes.saturating_add(m.total_bytes);
    total_params = total_params.saturating_add(m.total_params);
    scale_bytes = scale_bytes.saturating_add(m.scale_bytes);
    sparse_tensors += m.sparse_tensors;
    quantized_bias_types.extend(m.quantized_bias_types);
    for b in &m.buckets {
      let entry = global_buckets
        .entry((b.dtype.clone(), b.scheme.clone()))
        .or_insert((0, 0, 0));
      entry.0 += b.unique_tensors;
      entry.1 = entry.1.saturating_add(b.total_bytes);
      entry.2 = entry.2.saturating_add(b.logical_elements);
    }

    let section_attributes = model
      .section_index
      .and_then(|idx| sections.iter().find(|s| s.index == idx))
      .map_or_else(BTreeMap::new, SectionInfo::extra_attributes);

    components.push(ComponentSummary {
      section_index: model.section_index,
      model_type: model.model_type.clone(),
      role: ComponentRole::from_model_type(model.model_type.as_deref()),
      backend_constraint: model.backend_constraint.clone(),
      signatures: model
        .signatures
        .iter()
        .map(|s| s.signature_key.clone())
        .collect(),
      weight_bytes: m.total_bytes,
      estimated_params: m.total_params,
      quantization_buckets: m.buckets,
      section_attributes,
      metadata: model.metadata.clone(),
    });
  }

  let mut buckets: Vec<QuantBucket> = global_buckets
    .into_iter()
    .map(
      |((dtype, scheme), (unique_tensors, total_bytes, logical_elements))| QuantBucket {
        dtype,
        scheme,
        unique_tensors,
        total_bytes,
        logical_elements,
      },
    )
    .collect();
  buckets.sort_by_key(|a| std::cmp::Reverse(a.total_bytes));

  (
    components,
    QuantizationSummary {
      total_unique_weight_bytes: total_bytes,
      total_estimated_params: total_params,
      quant_scale_bytes: scale_bytes,
      sparse_tensors,
      quantized_bias_types: quantized_bias_types.into_iter().collect(),
      buckets,
    },
  )
}

pub(super) fn compute_ops_weight_metrics(
  section_index: Option<usize>,
  sg: &SubgraphDag,
  op_indices: &[usize],
  quant_aux: &HashSet<usize>,
) -> (u64, u64, Vec<String>) {
  let mut seen: HashSet<PhysicalWeightKey> = HashSet::new();
  let mut bytes: u64 = 0;
  let mut params: u64 = 0;
  let mut schemes: BTreeSet<String> = BTreeSet::new();

  for &op_idx in op_indices {
    let Some(op) = sg.operators.get(op_idx) else {
      continue;
    };
    for &t_idx in op.inputs.iter().flatten() {
      let Some(t) = sg.tensors.get(t_idx) else {
        continue;
      };
      let Some(key) = physical_weight_key(section_index, &t.storage) else {
        continue;
      };
      if !seen.insert(key) {
        continue;
      }
      let is_aux = quant_aux.contains(&t.index);
      bytes = bytes.saturating_add(t.storage.size_bytes());
      if is_parameter_tensor(t, is_aux) {
        params = params.saturating_add(tensor_logical_elements(t));
        if t.shape.len() >= 2 {
          schemes.insert(format_tensor_quant(t, false));
        }
      }
    }
  }
  (bytes, params, schemes.into_iter().collect())
}
