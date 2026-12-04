use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use flatbuffers::VerifierOptions;
use serde_json::{Map, Number, Value, json};

use crate::dag::{
  CompositeInfo, DataflowEdge, DecodedCustomOptions, EdgeEndpoint, ExternalBufferGroupInfo,
  ModelDag, OperatorNode, ParseOptions, QuantizationDetailsInfo, QuantizationInfo, SignatureInfo,
  SignaturePort, StateFeedbackEdge, StateSignatureBinding, SubgraphCallEdge, SubgraphCallKind,
  SubgraphDag, SubgraphRef, TensorNode, TensorRole, TensorStorage, WeightSummary,
};
use crate::error::ParseError;
use crate::proto::{StateBufferSpec, StateBufferType};
use crate::schema::tflite;

const FLEXBUFFER_MAX_DEPTH: usize = 32;
const RAW_HEX_PREVIEW_BYTES: usize = 64;

/// Context describing where a `.tflite` payload came from inside a `.litertlm` container.
#[derive(Debug, Clone, Default)]
pub struct ModelContext {
  pub section_index: Option<usize>,
  pub model_type: Option<String>,
  pub backend_constraint: Option<String>,
  /// Optional authoritative state buffer declarations from `ExecutorMetadataProto`.
  pub state_buffers: Vec<StateBufferSpec>,
}

/// Zero-copy parses a `.tflite` byte slice into a complete hierarchical [`ModelDag`].
pub fn parse_tflite_bytes(
  bytes: &[u8],
  context: ModelContext,
  options: &ParseOptions,
) -> Result<ModelDag, ParseError> {
  let verifier_opts = VerifierOptions {
    max_depth: 128,
    max_tables: 10_000_000,
    max_apparent_size: usize::MAX / 2,
    ..VerifierOptions::default()
  };
  let ctx_label = context
    .section_index
    .map_or_else(String::new, |idx| format!(" in section {idx}"));

  let model = tflite::root_as_model_with_opts(&verifier_opts, bytes).map_err(|err| {
    ParseError::InvalidTfliteFlatbuffer {
      context: ctx_label.clone(),
      message: err.to_string(),
    }
  })?;

  let external_buffer_groups = parse_external_buffer_groups(&model);
  let external_buffers = build_external_buffer_map(&model, &external_buffer_groups);
  let signatures = parse_signatures(&model);
  let authoritative_state_ports = build_authoritative_state_map(&context.state_buffers);
  let state_feedback_edges = build_state_feedback_edges(&context.state_buffers, &signatures);

  let mut signature_keys_by_subgraph: HashMap<usize, Vec<String>> = HashMap::new();
  let mut signature_aliases_by_subgraph: HashMap<usize, HashMap<usize, Vec<String>>> =
    HashMap::new();
  for sig in &signatures {
    signature_keys_by_subgraph
      .entry(sig.subgraph_index)
      .or_default()
      .push(sig.signature_key.clone());
    let alias_map = signature_aliases_by_subgraph
      .entry(sig.subgraph_index)
      .or_default();
    for port in sig.inputs.iter().chain(&sig.outputs) {
      alias_map
        .entry(port.tensor_index)
        .or_default()
        .push(port.name.clone());
    }
  }

  let opcodes = model.operator_codes();
  let buffers = model.buffers();
  let mut operator_histogram: BTreeMap<String, usize> = BTreeMap::new();
  let mut weight_tracker = WeightTracker::default();
  let mut subgraph_call_edges = Vec::new();
  let mut subgraphs = Vec::new();

  if let Some(raw_subgraphs) = model.subgraphs() {
    for (sg_idx, raw_sg) in raw_subgraphs.iter().enumerate() {
      let sig_keys = signature_keys_by_subgraph
        .remove(&sg_idx)
        .unwrap_or_default();
      let alias_map = signature_aliases_by_subgraph.get(&sg_idx);

      let sg_dag = parse_subgraph(
        sg_idx,
        raw_sg,
        bytes,
        opcodes,
        buffers,
        &external_buffers,
        sig_keys,
        alias_map,
        &authoritative_state_ports,
        options,
        &mut operator_histogram,
        &mut weight_tracker,
        &mut subgraph_call_edges,
      )?;
      subgraphs.push(sg_dag);
    }
  }

  let weight_summary = weight_tracker.into_summary();

  Ok(ModelDag {
    section_index: context.section_index,
    model_type: context.model_type,
    backend_constraint: context.backend_constraint,
    tflite_version: model.version(),
    description: model
      .description()
      .filter(|s| !s.is_empty())
      .map(str::to_owned),
    signatures,
    external_buffer_groups,
    operator_histogram,
    weight_summary,
    state_feedback_edges,
    subgraph_call_edges,
    subgraphs,
  })
}

struct ExternalBufferRecord {
  id: u32,
  group_index: u32,
  group_name: Option<String>,
  offset: u64,
  length: u64,
  packing: Option<String>,
}

fn parse_external_buffer_groups(model: &tflite::Model<'_>) -> Vec<ExternalBufferGroupInfo> {
  model
    .external_buffer_groups()
    .map_or_else(Vec::new, |groups| {
      groups
        .iter()
        .enumerate()
        .map(|(index, g)| ExternalBufferGroupInfo {
          index,
          name: g.name().unwrap_or_default().to_owned(),
        })
        .collect()
    })
}

fn build_external_buffer_map(
  model: &tflite::Model<'_>,
  groups: &[ExternalBufferGroupInfo],
) -> HashMap<u32, ExternalBufferRecord> {
  let mut map = HashMap::new();
  if let Some(ebs) = model.external_buffers() {
    for eb in ebs {
      let group_index = eb.group();
      let group_name = usize::try_from(group_index)
        .ok()
        .and_then(|idx| groups.get(idx))
        .map(|g| g.name.clone());
      map.insert(
        eb.id(),
        ExternalBufferRecord {
          id: eb.id(),
          group_index,
          group_name,
          offset: eb.offset(),
          length: eb.length(),
          packing: eb.packing().filter(|s| !s.is_empty()).map(str::to_owned),
        },
      );
    }
  }
  map
}

fn parse_signatures(model: &tflite::Model<'_>) -> Vec<SignatureInfo> {
  model.signature_defs().map_or_else(Vec::new, |sigs| {
    sigs
      .iter()
      .map(|sig| {
        let inputs = sig.inputs().map_or_else(Vec::new, |v| {
          v.iter()
            .map(|tm| SignaturePort {
              name: tm.name().unwrap_or_default().to_owned(),
              tensor_index: tm.tensor_index() as usize,
            })
            .collect()
        });
        let outputs = sig.outputs().map_or_else(Vec::new, |v| {
          v.iter()
            .map(|tm| SignaturePort {
              name: tm.name().unwrap_or_default().to_owned(),
              tensor_index: tm.tensor_index() as usize,
            })
            .collect()
        });
        SignatureInfo {
          signature_key: sig.signature_key().unwrap_or_default().to_owned(),
          subgraph_index: sig.subgraph_index() as usize,
          inputs,
          outputs,
        }
      })
      .collect()
  })
}

#[allow(clippy::too_many_arguments)]
fn parse_subgraph<'a>(
  sg_idx: usize,
  raw_sg: tflite::SubGraph<'a>,
  model_bytes: &[u8],
  opcodes: Option<flatbuffers::Vector<'a, flatbuffers::ForwardsUOffset<tflite::OperatorCode<'a>>>>,
  buffers: Option<flatbuffers::Vector<'a, flatbuffers::ForwardsUOffset<tflite::Buffer<'a>>>>,
  external_buffers: &HashMap<u32, ExternalBufferRecord>,
  signature_keys: Vec<String>,
  signature_aliases: Option<&HashMap<usize, Vec<String>>>,
  authoritative_state_ports: &HashMap<&str, StateBufferType>,
  options: &ParseOptions,
  operator_histogram: &mut BTreeMap<String, usize>,
  weight_tracker: &mut WeightTracker,
  subgraph_call_edges: &mut Vec<SubgraphCallEdge>,
) -> Result<SubgraphDag, ParseError> {
  let inputs: Vec<usize> = raw_sg.inputs().map_or_else(Vec::new, |v| {
    v.iter().filter_map(|i| usize::try_from(i).ok()).collect()
  });
  let outputs: Vec<usize> = raw_sg.outputs().map_or_else(Vec::new, |v| {
    v.iter().filter_map(|i| usize::try_from(i).ok()).collect()
  });
  let input_set: HashSet<usize> = inputs.iter().copied().collect();
  let output_set: HashSet<usize> = outputs.iter().copied().collect();

  // First pass: parse operators so we know mutated variables, producers, and consumers.
  let mut operators = Vec::new();
  let mut mutated_tensors: HashSet<usize> = HashSet::new();
  let mut producer_by_tensor: HashMap<usize, (usize, usize)> = HashMap::new();
  let mut consumers_by_tensor: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();

  if let Some(raw_ops) = raw_sg.operators() {
    operators.reserve(raw_ops.len());
    for (op_idx, raw_op) in raw_ops.iter().enumerate() {
      let op_node = parse_operator(op_idx, raw_op, model_bytes, opcodes);

      *operator_histogram
        .entry(op_node.display_name.clone())
        .or_insert(0) += 1;

      for sg_ref in &op_node.subgraph_refs {
        subgraph_call_edges.push(SubgraphCallEdge {
          caller_subgraph: sg_idx,
          caller_op_index: op_idx,
          caller_op_name: op_node.display_name.clone(),
          call_kind: sg_ref.kind,
          target_subgraph: sg_ref.subgraph_index,
          composite_name: op_node.composite.as_ref().map(|c| c.name.clone()),
        });
      }

      for (slot, maybe_t) in op_node.inputs.iter().enumerate() {
        if let Some(t_idx) = *maybe_t {
          consumers_by_tensor
            .entry(t_idx)
            .or_default()
            .push((op_idx, slot));
          if op_node
            .mutating_variable_inputs
            .get(slot)
            .copied()
            .unwrap_or(false)
          {
            mutated_tensors.insert(t_idx);
          }
        }
      }
      for (slot, maybe_t) in op_node.outputs.iter().enumerate() {
        if let Some(t_idx) = *maybe_t {
          producer_by_tensor.entry(t_idx).or_insert((op_idx, slot));
        }
      }

      operators.push(op_node);
    }
  }

  // Second pass: parse tensors with full storage, quantization, role, and connectivity.
  let mut tensors = Vec::new();
  if let Some(raw_tensors) = raw_sg.tensors() {
    tensors.reserve(raw_tensors.len());
    for (t_idx, raw_t) in raw_tensors.iter().enumerate() {
      let storage = resolve_tensor_storage(t_idx, raw_t, buffers, external_buffers)?;
      weight_tracker.record(&storage);

      let is_graph_input = input_set.contains(&t_idx);
      let is_graph_output = output_set.contains(&t_idx);
      let is_variable = raw_t.is_variable();
      let name = raw_t.name().filter(|s| !s.is_empty()).map(str::to_owned);
      let aliases = signature_aliases.and_then(|m| m.get(&t_idx));

      let (role, state_type) = classify_tensor_role(
        &storage,
        is_variable,
        mutated_tensors.contains(&t_idx),
        is_graph_input,
        is_graph_output,
        name.as_deref(),
        aliases,
        authoritative_state_ports,
      );

      let shape = raw_t.shape().map_or_else(Vec::new, |v| v.iter().collect());
      let shape_signature = raw_t.shape_signature().map(|v| v.iter().collect());
      let quantization = raw_t
        .quantization()
        .and_then(|q| parse_quantization(q, options.include_quant_arrays));

      let producer_op = producer_by_tensor.get(&t_idx).map(|&(op_idx, _)| op_idx);
      let consumer_ops = consumers_by_tensor
        .get(&t_idx)
        .map_or_else(Vec::new, |list| {
          let mut ops: Vec<usize> = list.iter().map(|&(op_idx, _)| op_idx).collect();
          ops.dedup();
          ops
        });

      tensors.push(TensorNode {
        index: t_idx,
        name,
        dtype: tensor_type_name(raw_t.type_()),
        shape,
        shape_signature,
        has_rank: raw_t.has_rank(),
        is_variable,
        is_graph_input,
        is_graph_output,
        role,
        state_type,
        storage,
        quantization,
        producer_op,
        consumer_ops,
      });
    }
  }

  // Third pass: materialize explicit directed dataflow edges.
  let mut edges = Vec::new();
  for tensor in &tensors {
    let t_idx = tensor.index;
    let is_constant = tensor.storage.is_constant();
    let is_state = tensor.role == TensorRole::State;

    let source = if let Some(&(op_idx, slot)) = producer_by_tensor.get(&t_idx) {
      Some(EdgeEndpoint::Operator {
        op_index: op_idx,
        slot,
      })
    } else if tensor.is_graph_input {
      Some(EdgeEndpoint::GraphInput)
    } else if is_constant {
      Some(EdgeEndpoint::Constant)
    } else {
      None
    };

    if let Some(from) = source {
      if let Some(consumers) = consumers_by_tensor.get(&t_idx) {
        for &(op_idx, slot) in consumers {
          edges.push(DataflowEdge {
            tensor_index: t_idx,
            from: from.clone(),
            to: EdgeEndpoint::Operator {
              op_index: op_idx,
              slot,
            },
            is_constant,
            is_state,
          });
        }
      }
      if tensor.is_graph_output {
        edges.push(DataflowEdge {
          tensor_index: t_idx,
          from,
          to: EdgeEndpoint::GraphOutput,
          is_constant,
          is_state,
        });
      }
    }
  }

  Ok(SubgraphDag {
    index: sg_idx,
    name: raw_sg.name().filter(|s| !s.is_empty()).map(str::to_owned),
    signature_keys,
    inputs,
    outputs,
    tensors,
    operators,
    edges,
  })
}

fn resolve_tensor_storage(
  tensor_index: usize,
  raw_t: tflite::Tensor<'_>,
  buffers: Option<flatbuffers::Vector<'_, flatbuffers::ForwardsUOffset<tflite::Buffer<'_>>>>,
  external_buffers: &HashMap<u32, ExternalBufferRecord>,
) -> Result<TensorStorage, ParseError> {
  // Priority 1: TFLite v3d ExternalBuffer (e.g. TFLiteWeights section in .litertlm).
  let ext_id = raw_t.external_buffer();
  if ext_id != 0
    && let Some(eb) = external_buffers.get(&ext_id)
  {
    if eb.offset.checked_add(eb.length).is_none() {
      return Err(ParseError::BufferRangeOverflow {
        tensor_index,
        offset: eb.offset,
        size: eb.length,
      });
    }
    return Ok(TensorStorage::ExternalBuffer {
      id: eb.id,
      group_index: eb.group_index,
      group_name: eb.group_name.clone(),
      offset: eb.offset,
      length: eb.length,
      packing: eb.packing.clone(),
    });
  }

  // Priority 2 & 3: traditional Buffers table (v3c appended offset/size or inline data).
  let buf_idx = raw_t.buffer();
  if buf_idx == 0 {
    return Ok(TensorStorage::None);
  }
  let Some(buf) = buffers.and_then(|v| {
    let idx = usize::try_from(buf_idx).ok()?;
    if idx < v.len() {
      Some(v.get(idx))
    } else {
      None
    }
  }) else {
    return Ok(TensorStorage::None);
  };

  let offset = buf.offset();
  let size = buf.size();
  // Per schema.fbs: offset is only valid if > 1.
  if offset > 1 && size > 0 {
    if offset.checked_add(size).is_none() {
      return Err(ParseError::BufferRangeOverflow {
        tensor_index,
        offset,
        size,
      });
    }
    return Ok(TensorStorage::AppendedOffset {
      buffer_index: buf_idx,
      offset,
      size_bytes: size,
    });
  }

  if let Some(data) = buf.data()
    && !data.is_empty()
  {
    let size_bytes = u64::try_from(data.len()).unwrap_or(u64::MAX);
    return Ok(TensorStorage::Inline {
      buffer_index: buf_idx,
      size_bytes,
    });
  }

  Ok(TensorStorage::None)
}

#[derive(Default)]
struct WeightTracker {
  inline_buffers: HashSet<u32>,
  appended_spans: HashSet<(u64, u64)>,
  external_spans: HashSet<(u32, u64, u64)>,
  summary: WeightSummary,
}

impl WeightTracker {
  fn record(&mut self, storage: &TensorStorage) {
    match storage {
      TensorStorage::None => {}
      TensorStorage::Inline {
        buffer_index,
        size_bytes,
      } => {
        self.summary.inline_tensor_refs += 1;
        if self.inline_buffers.insert(*buffer_index) {
          self.summary.inline_unique_buffers += 1;
          self.summary.inline_bytes = self.summary.inline_bytes.saturating_add(*size_bytes);
          self.summary.total_unique_weight_bytes = self
            .summary
            .total_unique_weight_bytes
            .saturating_add(*size_bytes);
        }
      }
      TensorStorage::AppendedOffset {
        offset, size_bytes, ..
      } => {
        self.summary.appended_tensor_refs += 1;
        if self.appended_spans.insert((*offset, *size_bytes)) {
          self.summary.appended_unique_buffers += 1;
          self.summary.appended_bytes = self.summary.appended_bytes.saturating_add(*size_bytes);
          self.summary.total_unique_weight_bytes = self
            .summary
            .total_unique_weight_bytes
            .saturating_add(*size_bytes);
        }
      }
      TensorStorage::ExternalBuffer {
        group_index,
        offset,
        length,
        ..
      } => {
        self.summary.external_tensor_refs += 1;
        if self.external_spans.insert((*group_index, *offset, *length)) {
          self.summary.external_unique_spans += 1;
          self.summary.external_bytes = self.summary.external_bytes.saturating_add(*length);
          self.summary.total_unique_weight_bytes = self
            .summary
            .total_unique_weight_bytes
            .saturating_add(*length);
        }
      }
    }
  }

  fn into_summary(self) -> WeightSummary {
    self.summary
  }
}

fn build_authoritative_state_map(
  state_buffers: &[StateBufferSpec],
) -> HashMap<&str, StateBufferType> {
  let mut map = HashMap::new();
  for sb in state_buffers {
    for port in [
      sb.prefill_input_name.as_str(),
      sb.prefill_output_name.as_str(),
      sb.decode_input_name.as_str(),
      sb.decode_output_name.as_str(),
    ] {
      if !port.is_empty() {
        map.insert(port, sb.state_type);
      }
    }
  }
  map
}

fn build_state_feedback_edges(
  state_buffers: &[StateBufferSpec],
  signatures: &[SignatureInfo],
) -> Vec<StateFeedbackEdge> {
  if state_buffers.is_empty() || signatures.is_empty() {
    return Vec::new();
  }

  let mut edges = Vec::new();
  for sb in state_buffers {
    let mut prefill_bindings = Vec::new();
    let mut decode_bindings = Vec::new();

    for sig in signatures {
      let key_lower = sig.signature_key.to_ascii_lowercase();
      if key_lower.starts_with("prefill") {
        let input_tensor = find_port_tensor(&sig.inputs, &sb.prefill_input_name);
        let output_tensor = find_port_tensor(&sig.outputs, &sb.prefill_output_name);
        if input_tensor.is_some() || output_tensor.is_some() {
          prefill_bindings.push(StateSignatureBinding {
            signature_key: sig.signature_key.clone(),
            subgraph_index: sig.subgraph_index,
            input_tensor,
            output_tensor,
          });
        }
      } else if key_lower.starts_with("decode") {
        let input_tensor = find_port_tensor(&sig.inputs, &sb.decode_input_name);
        let output_tensor = find_port_tensor(&sig.outputs, &sb.decode_output_name);
        if input_tensor.is_some() || output_tensor.is_some() {
          decode_bindings.push(StateSignatureBinding {
            signature_key: sig.signature_key.clone(),
            subgraph_index: sig.subgraph_index,
            input_tensor,
            output_tensor,
          });
        }
      }
    }

    if !prefill_bindings.is_empty() || !decode_bindings.is_empty() {
      let canonical_name = if !sb.decode_input_name.is_empty() {
        sb.decode_input_name.clone()
      } else if !sb.prefill_input_name.is_empty() {
        sb.prefill_input_name.clone()
      } else {
        sb.decode_output_name.clone()
      };
      edges.push(StateFeedbackEdge {
        name: canonical_name,
        state_type: sb.state_type,
        sequence_axis: sb.sequence_axis,
        minimum_sequence_length: sb.minimum_sequence_length,
        maximum_sequence_length: sb.maximum_sequence_length,
        prefill_bindings,
        decode_bindings,
      });
    }
  }

  edges
}

fn find_port_tensor(ports: &[SignaturePort], port_name: &str) -> Option<usize> {
  if port_name.is_empty() {
    return None;
  }
  ports
    .iter()
    .find(|p| p.name == port_name)
    .map(|p| p.tensor_index)
}

#[allow(clippy::too_many_arguments)]
fn classify_tensor_role(
  storage: &TensorStorage,
  is_variable: bool,
  is_mutated: bool,
  is_graph_input: bool,
  is_graph_output: bool,
  name: Option<&str>,
  aliases: Option<&Vec<String>>,
  authoritative_state_ports: &HashMap<&str, StateBufferType>,
) -> (TensorRole, Option<StateBufferType>) {
  if storage.is_constant() {
    return (TensorRole::Constant, None);
  }
  if let Some(alias_list) = aliases {
    for alias in alias_list {
      if let Some(&state_ty) = authoritative_state_ports.get(alias.as_str()) {
        return (TensorRole::State, Some(state_ty));
      }
    }
  }
  if let Some(tensor_name) = name
    && let Some(&state_ty) = authoritative_state_ports.get(tensor_name)
  {
    return (TensorRole::State, Some(state_ty));
  }
  if is_variable || is_mutated || looks_like_state_tensor(name, aliases) {
    return (TensorRole::State, None);
  }
  let role = match (is_graph_input, is_graph_output) {
    (true, true) => TensorRole::GraphIo,
    (true, false) => TensorRole::GraphInput,
    (false, true) => TensorRole::GraphOutput,
    (false, false) => TensorRole::Activation,
  };
  (role, None)
}

fn looks_like_state_tensor(name: Option<&str>, aliases: Option<&Vec<String>>) -> bool {
  let matches_pattern = |s: &str| {
    let lower = s.to_ascii_lowercase();
    lower.contains("kv_cache")
      || lower.contains("k_cache")
      || lower.contains("v_cache")
      || lower.contains("cache_k")
      || lower.contains("cache_v")
      || lower.contains("recurrent_state")
      || lower.contains("conv_state")
      || lower.contains("ssm_state")
      || lower.contains("deltanet_state")
      || lower.starts_with("state_")
  };

  if name.is_some_and(matches_pattern) {
    return true;
  }
  aliases.is_some_and(|list| list.iter().any(|a| matches_pattern(a)))
}

fn parse_quantization(
  q: tflite::QuantizationParameters<'_>,
  include_arrays: bool,
) -> Option<QuantizationInfo> {
  let scale_count = q.scale().map_or(0, |v| v.len());
  let zero_point_count = q.zero_point().map_or(0, |v| v.len());
  let details = match q.details_type() {
    tflite::QuantizationDetails::BlockwiseQuantization => q
      .details_as_blockwise_quantization()
      .map(|bw| QuantizationDetailsInfo::Blockwise {
        scales_tensor: bw.scales(),
        zero_points_tensor: bw.zero_points(),
        block_size: bw.block_size(),
        block_shape: bw
          .block_shape()
          .map_or_else(Vec::new, |v| v.iter().collect()),
      }),
    tflite::QuantizationDetails::MultiAxisQuantization => q
      .details_as_multi_axis_quantization()
      .map(|ma| QuantizationDetailsInfo::MultiAxis {
        scales_tensor: ma.scales(),
        zero_points_tensor: ma.zero_points(),
        block_size: ma.block_size(),
        quantized_dimensions: ma
          .quantized_dimensions()
          .map_or_else(Vec::new, |v| v.iter().collect()),
      }),
    tflite::QuantizationDetails::CustomQuantization => {
      q.details_as_custom_quantization()
        .map(|cq| QuantizationDetailsInfo::Custom {
          custom_bytes_len: cq.custom().map_or(0, |v| v.len()),
        })
    }
    _ => None,
  };

  if scale_count == 0 && zero_point_count == 0 && details.is_none() {
    return None;
  }

  let scalar_scale = if scale_count == 1 {
    q.scale().map(|v| v.get(0))
  } else {
    None
  };
  let scalar_zero_point = if zero_point_count == 1 {
    q.zero_point().map(|v| v.get(0))
  } else {
    None
  };

  let scales = if include_arrays && scale_count > 0 {
    q.scale().map(|v| v.iter().collect())
  } else {
    None
  };
  let zero_points = if include_arrays && zero_point_count > 0 {
    q.zero_point().map(|v| v.iter().collect())
  } else {
    None
  };

  Some(QuantizationInfo {
    quantized_dimension: q.quantized_dimension(),
    scale_count,
    zero_point_count,
    scalar_scale,
    scalar_zero_point,
    scales,
    zero_points,
    details,
  })
}

fn parse_operator<'a>(
  op_idx: usize,
  raw_op: tflite::Operator<'a>,
  model_bytes: &[u8],
  opcodes: Option<flatbuffers::Vector<'a, flatbuffers::ForwardsUOffset<tflite::OperatorCode<'a>>>>,
) -> OperatorNode {
  let opcode_index = raw_op.opcode_index();
  let (builtin_code, op_name, custom_code, version) = resolve_opcode(opcode_index, opcodes);

  let inputs = raw_op.inputs().map_or_else(Vec::new, |v| {
    v.iter().map(|idx| usize::try_from(idx).ok()).collect()
  });
  let outputs = raw_op.outputs().map_or_else(Vec::new, |v| {
    v.iter().map(|idx| usize::try_from(idx).ok()).collect()
  });
  let intermediates = raw_op.intermediates().map_or_else(Vec::new, |v| {
    v.iter()
      .filter_map(|idx| usize::try_from(idx).ok())
      .collect()
  });
  let mutating_variable_inputs = raw_op
    .mutating_variable_inputs()
    .map_or_else(Vec::new, |v| v.iter().collect());

  let mut subgraph_refs = Vec::new();
  let mut composite = None;
  let (builtin_options_type, builtin_options) =
    extract_builtin_options(raw_op, &mut subgraph_refs, &mut composite);

  let custom_options = extract_custom_options(raw_op, model_bytes);

  let display_name = if let Some(comp) = &composite {
    format!("{op_name}:{}", comp.name)
  } else if let Some(custom) = &custom_code {
    format!("{op_name}:{custom}")
  } else {
    op_name.clone()
  };

  OperatorNode {
    index: op_idx,
    opcode_index,
    op_name,
    display_name,
    builtin_code,
    custom_code,
    version,
    inputs,
    outputs,
    intermediates,
    mutating_variable_inputs,
    composite,
    builtin_options_type,
    builtin_options,
    custom_options,
    subgraph_refs,
  }
}

fn resolve_opcode(
  opcode_index: u32,
  opcodes: Option<flatbuffers::Vector<'_, flatbuffers::ForwardsUOffset<tflite::OperatorCode<'_>>>>,
) -> (i32, String, Option<String>, i32) {
  let Some(oc) = opcodes.and_then(|v| {
    let idx = usize::try_from(opcode_index).ok()?;
    if idx < v.len() {
      Some(v.get(idx))
    } else {
      None
    }
  }) else {
    return (-1, format!("UNKNOWN_OPCODE_{opcode_index}"), None, 1);
  };

  let ext = oc.builtin_code();
  let dep = oc.deprecated_builtin_code();
  // TFLite dual-track rule: use extended `builtin_code` whenever it is non-zero or
  // `deprecated_builtin_code` holds the placeholder sentinel (127).
  let resolved = if ext != tflite::BuiltinOperator::ADD
    || i32::from(dep) == tflite::BuiltinOperator::PLACEHOLDER_FOR_GREATER_OP_CODES.0
  {
    ext
  } else {
    tflite::BuiltinOperator(i32::from(dep))
  };

  let op_name = resolved
    .variant_name()
    .map_or_else(|| format!("BUILTIN_{}", resolved.0), str::to_owned);
  let custom_code = oc
    .custom_code()
    .filter(|s| !s.is_empty())
    .map(str::to_owned);
  (resolved.0, op_name, custom_code, oc.version())
}

fn extract_builtin_options(
  raw_op: tflite::Operator<'_>,
  subgraph_refs: &mut Vec<SubgraphRef>,
  composite: &mut Option<CompositeInfo>,
) -> (Option<String>, Option<Value>) {
  // Check BuiltinOptions2 first when present (carries StableHLO & Composite ops).
  let opts2_ty = raw_op.builtin_options_2_type();
  if opts2_ty != tflite::BuiltinOptions2::NONE {
    let type_name = opts2_ty
      .variant_name()
      .map_or_else(|| format!("BuiltinOptions2({})", opts2_ty.0), str::to_owned);
    let value = extract_builtin_options_2(raw_op, opts2_ty, subgraph_refs, composite);
    return (Some(type_name), value);
  }

  let opts1_ty = raw_op.builtin_options_type();
  if opts1_ty != tflite::BuiltinOptions::NONE {
    let type_name = opts1_ty
      .variant_name()
      .map_or_else(|| format!("BuiltinOptions({})", opts1_ty.0), str::to_owned);
    let value = extract_builtin_options_1(raw_op, opts1_ty, subgraph_refs);
    return (Some(type_name), value);
  }

  (None, None)
}

fn push_sg_ref(refs: &mut Vec<SubgraphRef>, kind: SubgraphCallKind, raw_idx: i32) {
  if let Ok(idx) = usize::try_from(raw_idx) {
    refs.push(SubgraphRef {
      kind,
      subgraph_index: idx,
    });
  }
}

fn extract_builtin_options_1(
  raw_op: tflite::Operator<'_>,
  ty: tflite::BuiltinOptions,
  subgraph_refs: &mut Vec<SubgraphRef>,
) -> Option<Value> {
  match ty {
    tflite::BuiltinOptions::CallOnceOptions => {
      let o = raw_op.builtin_options_as_call_once_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::CallOnceInit,
        o.init_subgraph_index(),
      );
      Some(json!({ "init_subgraph_index": o.init_subgraph_index() }))
    }
    tflite::BuiltinOptions::IfOptions => {
      let o = raw_op.builtin_options_as_if_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::IfThen,
        o.then_subgraph_index(),
      );
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::IfElse,
        o.else_subgraph_index(),
      );
      Some(json!({
        "then_subgraph_index": o.then_subgraph_index(),
        "else_subgraph_index": o.else_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions::WhileOptions => {
      let o = raw_op.builtin_options_as_while_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::WhileCond,
        o.cond_subgraph_index(),
      );
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::WhileBody,
        o.body_subgraph_index(),
      );
      Some(json!({
        "cond_subgraph_index": o.cond_subgraph_index(),
        "body_subgraph_index": o.body_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions::FullyConnectedOptions => {
      let o = raw_op.builtin_options_as_fully_connected_options()?;
      Some(json!({
        "fused_activation_function": o.fused_activation_function().variant_name(),
        "weights_format": o.weights_format().variant_name(),
        "keep_num_dims": o.keep_num_dims(),
        "asymmetric_quantize_inputs": o.asymmetric_quantize_inputs(),
      }))
    }
    tflite::BuiltinOptions::BatchMatMulOptions => {
      let o = raw_op.builtin_options_as_batch_mat_mul_options()?;
      Some(json!({
        "adj_x": o.adj_x(),
        "adj_y": o.adj_y(),
        "asymmetric_quantize_inputs": o.asymmetric_quantize_inputs(),
      }))
    }
    tflite::BuiltinOptions::Conv2DOptions => {
      let o = raw_op.builtin_options_as_conv_2_doptions()?;
      Some(json!({
        "padding": o.padding().variant_name(),
        "stride_w": o.stride_w(),
        "stride_h": o.stride_h(),
        "dilation_w_factor": o.dilation_w_factor(),
        "dilation_h_factor": o.dilation_h_factor(),
        "fused_activation_function": o.fused_activation_function().variant_name(),
      }))
    }
    tflite::BuiltinOptions::SoftmaxOptions => {
      let o = raw_op.builtin_options_as_softmax_options()?;
      Some(json!({ "beta": o.beta() }))
    }
    tflite::BuiltinOptions::ReshapeOptions => {
      let o = raw_op.builtin_options_as_reshape_options()?;
      let new_shape: Vec<i32> = o.new_shape().map_or_else(Vec::new, |v| v.iter().collect());
      Some(json!({ "new_shape": new_shape }))
    }
    tflite::BuiltinOptions::GatherOptions => {
      let o = raw_op.builtin_options_as_gather_options()?;
      Some(json!({ "axis": o.axis(), "batch_dims": o.batch_dims() }))
    }
    tflite::BuiltinOptions::ConcatenationOptions => {
      let o = raw_op.builtin_options_as_concatenation_options()?;
      Some(json!({
        "axis": o.axis(),
        "fused_activation_function": o.fused_activation_function().variant_name(),
      }))
    }
    tflite::BuiltinOptions::PackOptions => {
      let o = raw_op.builtin_options_as_pack_options()?;
      Some(json!({ "values_count": o.values_count(), "axis": o.axis() }))
    }
    tflite::BuiltinOptions::SplitOptions => {
      let o = raw_op.builtin_options_as_split_options()?;
      Some(json!({ "num_splits": o.num_splits() }))
    }
    tflite::BuiltinOptions::StridedSliceOptions => {
      let o = raw_op.builtin_options_as_strided_slice_options()?;
      Some(json!({
        "begin_mask": o.begin_mask(),
        "end_mask": o.end_mask(),
        "ellipsis_mask": o.ellipsis_mask(),
        "new_axis_mask": o.new_axis_mask(),
        "shrink_axis_mask": o.shrink_axis_mask(),
      }))
    }
    _ => None,
  }
}

fn extract_builtin_options_2(
  raw_op: tflite::Operator<'_>,
  ty: tflite::BuiltinOptions2,
  subgraph_refs: &mut Vec<SubgraphRef>,
  composite: &mut Option<CompositeInfo>,
) -> Option<Value> {
  match ty {
    tflite::BuiltinOptions2::StableHLOCompositeOptions => {
      let o = raw_op.builtin_options_2_as_stable_hlocomposite_options()?;
      let name = o.name().unwrap_or_default().to_owned();
      let raw_decomp = o.decomposition_subgraph_index();
      let decomp = usize::try_from(raw_decomp).ok();
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::CompositeDecomposition,
        raw_decomp,
      );
      let attributes = o
        .composite_attributes()
        .filter(|v| !v.is_empty())
        .map(|v| decode_custom_options_bytes(v.bytes()));

      let info = CompositeInfo {
        name: name.clone(),
        version: o.version(),
        decomposition_subgraph_index: decomp,
        attributes: attributes.clone(),
      };
      *composite = Some(info);

      Some(json!({
        "name": name,
        "version": o.version(),
        "decomposition_subgraph_index": raw_decomp,
      }))
    }
    tflite::BuiltinOptions2::StablehloWhileOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_while_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::WhileCond,
        o.cond_subgraph_index(),
      );
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::WhileBody,
        o.body_subgraph_index(),
      );
      Some(json!({
        "cond_subgraph_index": o.cond_subgraph_index(),
        "body_subgraph_index": o.body_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions2::StablehloCustomCallOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_custom_call_options()?;
      let mut called = Vec::new();
      if let Some(comps) = o.called_computations() {
        for idx in comps {
          called.push(idx);
          push_sg_ref(subgraph_refs, SubgraphCallKind::CustomCall, idx);
        }
      }
      let attrs = o
        .custom_attributes()
        .filter(|v| !v.is_empty())
        .map(|v| decode_custom_options_bytes(v.bytes()));
      Some(json!({
        "call_target_name": o.call_target_name(),
        "has_side_effect": o.has_side_effect(),
        "backend_config": o.backend_config(),
        "called_computations": called,
        "custom_attributes": attrs,
      }))
    }
    tflite::BuiltinOptions2::StablehloReduceOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_reduce_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::ReduceBody,
        o.body_subgraph_index(),
      );
      let dims: Vec<i64> = o.dimensions().map_or_else(Vec::new, |v| v.iter().collect());
      Some(json!({
        "dimensions": dims,
        "body_subgraph_index": o.body_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions2::StablehloReduceWindowOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_reduce_window_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::ReduceWindowBody,
        o.body_subgraph_index(),
      );
      Some(json!({
        "body_subgraph_index": o.body_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions2::StablehloScatterOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_scatter_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::ScatterUpdate,
        o.update_computation_subgraph_index(),
      );
      Some(json!({
        "update_computation_subgraph_index": o.update_computation_subgraph_index(),
        "indices_are_sorted": o.indices_are_sorted(),
        "unique_indices": o.unique_indices(),
      }))
    }
    tflite::BuiltinOptions2::StablehloSortOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_sort_options()?;
      push_sg_ref(
        subgraph_refs,
        SubgraphCallKind::SortComparator,
        o.comparator_subgraph_index(),
      );
      Some(json!({
        "dimension": o.dimension(),
        "is_stable": o.is_stable(),
        "comparator_subgraph_index": o.comparator_subgraph_index(),
      }))
    }
    tflite::BuiltinOptions2::StablehloCaseOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_case_options()?;
      let mut branches = Vec::new();
      if let Some(indices) = o.branch_subgraph_indices() {
        for idx in indices {
          branches.push(idx);
          push_sg_ref(subgraph_refs, SubgraphCallKind::CaseBranch, idx);
        }
      }
      Some(json!({ "branch_subgraph_indices": branches }))
    }
    tflite::BuiltinOptions2::StablehloDotGeneralOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_dot_general_options()?;
      Some(json!({
        "lhs_batching_dimensions": o.lhs_batching_dimensions().map_or_else(Vec::new, |v| v.iter().collect()),
        "rhs_batching_dimensions": o.rhs_batching_dimensions().map_or_else(Vec::new, |v| v.iter().collect()),
        "lhs_contracting_dimensions": o.lhs_contracting_dimensions().map_or_else(Vec::new, |v| v.iter().collect()),
        "rhs_contracting_dimensions": o.rhs_contracting_dimensions().map_or_else(Vec::new, |v| v.iter().collect()),
      }))
    }
    tflite::BuiltinOptions2::StablehloTransposeOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_transpose_options()?;
      let perm: Vec<i64> = o
        .permutation()
        .map_or_else(Vec::new, |v| v.iter().collect());
      Some(json!({ "permutation": perm }))
    }
    tflite::BuiltinOptions2::StablehloBroadcastInDimOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_broadcast_in_dim_options()?;
      let dims: Vec<i64> = o
        .broadcast_dimensions()
        .map_or_else(Vec::new, |v| v.iter().collect());
      Some(json!({ "broadcast_dimensions": dims }))
    }
    tflite::BuiltinOptions2::StablehloConcatenateOptions => {
      let o = raw_op.builtin_options_2_as_stablehlo_concatenate_options()?;
      Some(json!({ "dimension": o.dimension() }))
    }
    _ => None,
  }
}

fn extract_custom_options(
  raw_op: tflite::Operator<'_>,
  model_bytes: &[u8],
) -> Option<DecodedCustomOptions> {
  if let Some(opts) = raw_op.custom_options()
    && !opts.is_empty()
  {
    return Some(decode_custom_options_bytes(opts.bytes()));
  }

  let large_offset = raw_op.large_custom_options_offset();
  let large_size = raw_op.large_custom_options_size();
  // Per schema.fbs: large_custom_options_offset is only valid if > 1.
  if large_offset > 1 && large_size > 0 {
    let end = large_offset.checked_add(large_size)?;
    let start_usize = usize::try_from(large_offset).ok()?;
    let end_usize = usize::try_from(end).ok()?;
    if let Some(slice) = model_bytes.get(start_usize..end_usize) {
      return Some(decode_custom_options_bytes(slice));
    }
  }

  None
}

/// Decodes FlexBuffers custom/composite options into JSON, falling back to hex preview
/// for non-FlexBuffers binary payloads (such as NPU AOT dispatch blobs).
pub fn decode_custom_options_bytes(bytes: &[u8]) -> DecodedCustomOptions {
  match flexbuffers::Reader::get_root(bytes).and_then(|root| flexbuffer_to_json(root, 0)) {
    Ok(value) => DecodedCustomOptions::Flexbuffers { value },
    Err(_) => DecodedCustomOptions::RawHex {
      len: bytes.len(),
      preview_hex: hex_preview(bytes, RAW_HEX_PREVIEW_BYTES),
    },
  }
}

fn flexbuffer_to_json(
  reader: flexbuffers::Reader<&[u8]>,
  depth: usize,
) -> Result<Value, flexbuffers::ReaderError> {
  use flexbuffers::FlexBufferType;

  if depth > FLEXBUFFER_MAX_DEPTH {
    return Ok(Value::String("<flexbuffer max depth exceeded>".to_owned()));
  }

  #[allow(deprecated)]
  match reader.flexbuffer_type() {
    FlexBufferType::Null => Ok(Value::Null),
    FlexBufferType::Bool => Ok(Value::Bool(reader.get_bool()?)),
    FlexBufferType::Int | FlexBufferType::IndirectInt => {
      Ok(Value::Number(Number::from(reader.get_i64()?)))
    }
    FlexBufferType::UInt | FlexBufferType::IndirectUInt => {
      Ok(Value::Number(Number::from(reader.get_u64()?)))
    }
    FlexBufferType::Float | FlexBufferType::IndirectFloat => {
      let f = reader.get_f64()?;
      Ok(
        Number::from_f64(f)
          .map(Value::Number)
          .unwrap_or_else(|| Value::String(f.to_string())),
      )
    }
    FlexBufferType::String | FlexBufferType::Key => Ok(Value::String(reader.get_str()?.to_owned())),
    FlexBufferType::Blob => {
      let blob = reader.get_blob()?;
      Ok(json!({
        "blob_len": blob.0.len(),
        "hex_preview": hex_preview(blob.0, 32),
      }))
    }
    FlexBufferType::Map => {
      let map_reader = reader.get_map()?;
      let mut out = Map::new();
      for (key, val_reader) in map_reader.iter_keys().zip(map_reader.iter_values()) {
        out.insert(key.to_owned(), flexbuffer_to_json(val_reader, depth + 1)?);
      }
      Ok(Value::Object(out))
    }
    FlexBufferType::Vector
    | FlexBufferType::VectorInt
    | FlexBufferType::VectorUInt
    | FlexBufferType::VectorFloat
    | FlexBufferType::VectorKey
    | FlexBufferType::VectorString
    | FlexBufferType::VectorBool
    | FlexBufferType::VectorInt2
    | FlexBufferType::VectorUInt2
    | FlexBufferType::VectorFloat2
    | FlexBufferType::VectorInt3
    | FlexBufferType::VectorUInt3
    | FlexBufferType::VectorFloat3
    | FlexBufferType::VectorInt4
    | FlexBufferType::VectorUInt4
    | FlexBufferType::VectorFloat4 => {
      let vec_reader = reader.get_vector()?;
      let mut out = Vec::with_capacity(vec_reader.len());
      for item in vec_reader.iter() {
        out.push(flexbuffer_to_json(item, depth + 1)?);
      }
      Ok(Value::Array(out))
    }
  }
}

fn hex_preview(bytes: &[u8], max_bytes: usize) -> String {
  let shown = bytes.len().min(max_bytes);
  let mut out = String::with_capacity(shown * 2 + 3);
  for b in &bytes[..shown] {
    let _ = write!(&mut out, "{b:02x}");
  }
  if bytes.len() > max_bytes {
    out.push_str("...");
  }
  out
}

fn tensor_type_name(ty: tflite::TensorType) -> String {
  ty.variant_name()
    .map_or_else(|| format!("UNKNOWN_DTYPE({})", ty.0), str::to_owned)
}

#[cfg(test)]
mod tests {
  use super::*;
  use flatbuffers::FlatBufferBuilder;

  /// Builds a rich synthetic TFLite v3d model mimicking modern Qwen4/Gemma4 patterns:
  /// - Subgraph 0 (`decode`):
  ///   - Signature `decode` with `input_ids`, `kv_cache_k_0` (State) -> `logits`, `kv_cache_k_0_out`
  ///   - Op 0: `STABLEHLO_COMPOSITE` (`odml.sdpa`) -> decomposition subgraph 1 + FlexBuffers attrs
  ///   - Op 1: `CUSTOM` (`gated_delta_update`) with FlexBuffers custom_options and optional `-1` slot
  ///   - Op 2: `CUSTOM` (`moe`) with external INT4 blockwise weight (v3d ExternalBuffer -> `tflite_weights`)
  ///   - Op 3: `CUSTOM` (`npu_dispatch`) with opaque non-FlexBuffers raw binary payload
  ///   - Op 4: `FULLY_CONNECTED` with v3c appended weight (`Buffer.offset > 1`)
  /// - Subgraph 1 (`sdpa_decomp`):
  ///   - Op 0: `BATCH_MATMUL` with inline constant buffer
  fn build_synthetic_tflite_model() -> Vec<u8> {
    let mut fbb = FlatBufferBuilder::new();

    // Operator codes:
    // 0: STABLEHLO_COMPOSITE (tests dual-track PLACEHOLDER_FOR_GREATER_OP_CODES = 127)
    // 1: CUSTOM ("gated_delta_update")
    // 2: CUSTOM ("moe")
    // 3: CUSTOM ("npu_dispatch")
    // 4: FULLY_CONNECTED (legacy deprecated_builtin_code = 9)
    // 5: BATCH_MATMUL (builtin_code = 126)
    let oc_composite = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 127,
        custom_code: None,
        version: 1,
        builtin_code: tflite::BuiltinOperator::STABLEHLO_COMPOSITE,
      },
    );
    let gdn_name = fbb.create_string("gated_delta_update");
    let oc_gdn = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 32,
        custom_code: Some(gdn_name),
        version: 1,
        builtin_code: tflite::BuiltinOperator::CUSTOM,
      },
    );
    let moe_name = fbb.create_string("moe");
    let oc_moe = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 32,
        custom_code: Some(moe_name),
        version: 1,
        builtin_code: tflite::BuiltinOperator::CUSTOM,
      },
    );
    let npu_name = fbb.create_string("npu_dispatch");
    let oc_npu = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 32,
        custom_code: Some(npu_name),
        version: 1,
        builtin_code: tflite::BuiltinOperator::CUSTOM,
      },
    );
    let oc_fc = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 9,
        custom_code: None,
        version: 4,
        builtin_code: tflite::BuiltinOperator::ADD, // 0 -> tests fallback to deprecated_builtin_code!
      },
    );
    let oc_bmm = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 126,
        custom_code: None,
        version: 1,
        builtin_code: tflite::BuiltinOperator::BATCH_MATMUL,
      },
    );
    let opcodes = fbb.create_vector(&[oc_composite, oc_gdn, oc_moe, oc_npu, oc_fc, oc_bmm]);

    // Buffers:
    // 0: empty sentinel
    // 1: inline constant (16 bytes)
    // 2: v3c appended weight (offset=4096, size=1024)
    let buf0 = tflite::Buffer::create(&mut fbb, &tflite::BufferArgs::default());
    let inline_data = fbb.create_vector(&[1u8; 16]);
    let buf1 = tflite::Buffer::create(
      &mut fbb,
      &tflite::BufferArgs {
        data: Some(inline_data),
        offset: 0,
        size: 0,
      },
    );
    let buf2 = tflite::Buffer::create(
      &mut fbb,
      &tflite::BufferArgs {
        data: None,
        offset: 4096,
        size: 1024,
      },
    );
    let buffers = fbb.create_vector(&[buf0, buf1, buf2]);

    // ExternalBufferGroups & ExternalBuffers (v3d):
    let grp_name = fbb.create_string("tflite_weights");
    let grp0 = tflite::ExternalBufferGroup::create(
      &mut fbb,
      &tflite::ExternalBufferGroupArgs {
        name: Some(grp_name),
      },
    );
    let ext_groups = fbb.create_vector(&[grp0]);

    let packing = fbb.create_string("int4_packed");
    let eb1 = tflite::ExternalBuffer::create(
      &mut fbb,
      &tflite::ExternalBufferArgs {
        id: 7,
        group: 0,
        offset: 65536,
        length: 8_388_608,
        packing: Some(packing),
      },
    );
    let ext_buffers = fbb.create_vector(&[eb1]);

    // Subgraph 0 tensors:
    // 0: input_ids [1, 1] INT32 (GraphInput)
    // 1: kv_cache_k_0 [1, 32, 2048, 128] FLOAT16 (State, GraphInput)
    // 2: sdpa_out [1, 1, 4096] FLOAT16 (Activation)
    // 3: gdn_out [1, 1, 4096] FLOAT16 (Activation)
    // 4: moe_experts_w [256, 512, 4096] INT4 (Constant, v3d ExternalBuffer id=7, BlockwiseQuantization -> scale tensor 5)
    // 5: moe_experts_scales [256, 512, 128] FLOAT16 (Constant, inline buf 1)
    // 6: moe_out [1, 1, 4096] FLOAT16 (Activation)
    // 7: npu_out [1, 1, 4096] FLOAT16 (Activation)
    // 8: lm_head_w [248320, 4096] INT8 (Constant, v3c appended buf 2)
    // 9: logits [1, 1, 248320] FLOAT32 (GraphOutput)
    #[allow(clippy::too_many_arguments)]
    fn make_tensor<'a>(
      fbb: &mut FlatBufferBuilder<'a>,
      name: &str,
      shape: &[i32],
      shape_sig: Option<&[i32]>,
      ty: tflite::TensorType,
      buffer: u32,
      ext_buf: u32,
      quant: Option<flatbuffers::WIPOffset<tflite::QuantizationParameters<'a>>>,
    ) -> flatbuffers::WIPOffset<tflite::Tensor<'a>> {
      let n = fbb.create_string(name);
      let s = fbb.create_vector(shape);
      let ss = shape_sig.map(|v| fbb.create_vector(v));
      tflite::Tensor::create(
        fbb,
        &tflite::TensorArgs {
          shape: Some(s),
          type_: ty,
          buffer,
          name: Some(n),
          quantization: quant,
          is_variable: false,
          sparsity: None,
          shape_signature: ss,
          has_rank: true,
          variant_tensors: None,
          external_buffer: ext_buf,
        },
      )
    }

    let bw_shape = fbb.create_vector(&[1i32, 1, 32]);
    let bw = tflite::BlockwiseQuantization::create(
      &mut fbb,
      &tflite::BlockwiseQuantizationArgs {
        scales: 5,
        zero_points: -1,
        block_size: 32,
        block_shape: Some(bw_shape),
      },
    );
    let moe_quant = tflite::QuantizationParameters::create(
      &mut fbb,
      &tflite::QuantizationParametersArgs {
        details_type: tflite::QuantizationDetails::BlockwiseQuantization,
        details: Some(bw.as_union_value()),
        ..Default::default()
      },
    );

    let sg0_tensors_vec = vec![
      make_tensor(
        &mut fbb,
        "input_ids",
        &[1, 1],
        Some(&[1, -1]),
        tflite::TensorType::INT32,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "kv_cache_k_0",
        &[1, 32, 2048, 128],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "sdpa_out",
        &[1, 1, 4096],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "gdn_out",
        &[1, 1, 4096],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "moe_experts_w",
        &[256, 512, 4096],
        None,
        tflite::TensorType::INT4,
        0,
        7,
        Some(moe_quant),
      ),
      make_tensor(
        &mut fbb,
        "moe_experts_scales",
        &[256, 512, 128],
        None,
        tflite::TensorType::FLOAT16,
        1,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "moe_out",
        &[1, 1, 4096],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "npu_out",
        &[1, 1, 4096],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "lm_head_w",
        &[248320, 4096],
        None,
        tflite::TensorType::INT8,
        2,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "logits",
        &[1, 1, 248320],
        None,
        tflite::TensorType::FLOAT32,
        0,
        0,
        None,
      ),
    ];
    let sg0_tensors = fbb.create_vector(&sg0_tensors_vec);

    // FlexBuffers for composite attributes
    let mut comp_flex = flexbuffers::Builder::default();
    {
      let mut m = comp_flex.start_map();
      m.push("head_dim", 128i64);
      m.push("scale", 0.088388f64);
    }
    let comp_attrs = fbb.create_vector(comp_flex.view());
    let comp_name = fbb.create_string("odml.sdpa");
    let comp_opts = tflite::StableHLOCompositeOptions::create(
      &mut fbb,
      &tflite::StableHLOCompositeOptionsArgs {
        name: Some(comp_name),
        decomposition_subgraph_index: 1,
        composite_attributes: Some(comp_attrs),
        composite_attributes_format: tflite::CustomOptionsFormat::FLEXBUFFERS,
        version: 1,
      },
    );

    let op0_in = fbb.create_vector(&[0i32, 1]);
    let op0_out = fbb.create_vector(&[2i32]);
    let op0 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 0,
        inputs: Some(op0_in),
        outputs: Some(op0_out),
        builtin_options_2_type: tflite::BuiltinOptions2::StableHLOCompositeOptions,
        builtin_options_2: Some(comp_opts.as_union_value()),
        ..Default::default()
      },
    );

    // FlexBuffers for gated_delta_update custom_options + optional -1 input slot
    let mut gdn_flex = flexbuffers::Builder::default();
    {
      let mut m = gdn_flex.start_map();
      m.push("num_heads", 32i64);
      m.push("conv_kernel", 4i64);
    }
    let gdn_opts = fbb.create_vector(gdn_flex.view());
    let op1_in = fbb.create_vector(&[2i32, -1]);
    let op1_out = fbb.create_vector(&[3i32]);
    let op1 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 1,
        inputs: Some(op1_in),
        outputs: Some(op1_out),
        custom_options: Some(gdn_opts),
        custom_options_format: tflite::CustomOptionsFormat::FLEXBUFFERS,
        ..Default::default()
      },
    );

    // MoE op with FlexBuffers custom_options
    let mut moe_flex = flexbuffers::Builder::default();
    {
      let mut m = moe_flex.start_map();
      m.push("num_experts", 256i64);
      m.push("top_k", 8i64);
      m.push("activation", "silu");
    }
    let moe_opts = fbb.create_vector(moe_flex.view());
    let op2_in = fbb.create_vector(&[3i32, 4, 5]);
    let op2_out = fbb.create_vector(&[6i32]);
    let op2 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 2,
        inputs: Some(op2_in),
        outputs: Some(op2_out),
        custom_options: Some(moe_opts),
        custom_options_format: tflite::CustomOptionsFormat::FLEXBUFFERS,
        ..Default::default()
      },
    );

    // Opaque non-FlexBuffers custom_options (simulates NPU AOT dispatch blob)
    let raw_npu_blob = fbb.create_vector(&[0xDEu8, 0xAD, 0xBE, 0xEF, 0xFF, 0xFF]);
    let op3_in = fbb.create_vector(&[6i32]);
    let op3_out = fbb.create_vector(&[7i32]);
    let op3 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 3,
        inputs: Some(op3_in),
        outputs: Some(op3_out),
        custom_options: Some(raw_npu_blob),
        ..Default::default()
      },
    );

    // FULLY_CONNECTED with v3c appended weight
    let fc_opts = tflite::FullyConnectedOptions::create(
      &mut fbb,
      &tflite::FullyConnectedOptionsArgs {
        keep_num_dims: true,
        ..Default::default()
      },
    );
    let op4_in = fbb.create_vector(&[7i32, 8, -1]);
    let op4_out = fbb.create_vector(&[9i32]);
    let op4 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 4,
        inputs: Some(op4_in),
        outputs: Some(op4_out),
        builtin_options_type: tflite::BuiltinOptions::FullyConnectedOptions,
        builtin_options: Some(fc_opts.as_union_value()),
        ..Default::default()
      },
    );

    let sg0_ops = fbb.create_vector(&[op0, op1, op2, op3, op4]);
    let sg0_inputs = fbb.create_vector(&[0i32, 1]);
    let sg0_outputs = fbb.create_vector(&[9i32]);
    let sg0_name = fbb.create_string("decode");
    let sg0 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg0_tensors),
        inputs: Some(sg0_inputs),
        outputs: Some(sg0_outputs),
        operators: Some(sg0_ops),
        name: Some(sg0_name),
        debug_metadata_index: -1,
      },
    );

    // Subgraph 1 (`sdpa_decomp`): 1 BATCH_MATMUL op
    let sg1_tensors_vec = vec![
      make_tensor(
        &mut fbb,
        "q",
        &[1, 32, 1, 128],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "k",
        &[1, 32, 2048, 128],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
      make_tensor(
        &mut fbb,
        "scores",
        &[1, 32, 1, 2048],
        None,
        tflite::TensorType::FLOAT16,
        0,
        0,
        None,
      ),
    ];
    let sg1_tensors = fbb.create_vector(&sg1_tensors_vec);
    let bmm_opts = tflite::BatchMatMulOptions::create(
      &mut fbb,
      &tflite::BatchMatMulOptionsArgs {
        adj_x: false,
        adj_y: true,
        asymmetric_quantize_inputs: false,
      },
    );
    let sg1_op0_in = fbb.create_vector(&[0i32, 1]);
    let sg1_op0_out = fbb.create_vector(&[2i32]);
    let sg1_op0 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 5,
        inputs: Some(sg1_op0_in),
        outputs: Some(sg1_op0_out),
        builtin_options_type: tflite::BuiltinOptions::BatchMatMulOptions,
        builtin_options: Some(bmm_opts.as_union_value()),
        ..Default::default()
      },
    );
    let sg1_ops = fbb.create_vector(&[sg1_op0]);
    let sg1_inputs = fbb.create_vector(&[0i32, 1]);
    let sg1_outputs = fbb.create_vector(&[2i32]);
    let sg1_name = fbb.create_string("sdpa_decomp");
    let sg1 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg1_tensors),
        inputs: Some(sg1_inputs),
        outputs: Some(sg1_outputs),
        operators: Some(sg1_ops),
        name: Some(sg1_name),
        debug_metadata_index: -1,
      },
    );
    let subgraphs = fbb.create_vector(&[sg0, sg1]);

    // SignatureDef for `decode` -> subgraph 0
    let sig_in_k = fbb.create_string("tokens");
    let sig_in0 = tflite::TensorMap::create(
      &mut fbb,
      &tflite::TensorMapArgs {
        name: Some(sig_in_k),
        tensor_index: 0,
      },
    );
    let sig_in_kv_k = fbb.create_string("kv_cache_k_0");
    let sig_in1 = tflite::TensorMap::create(
      &mut fbb,
      &tflite::TensorMapArgs {
        name: Some(sig_in_kv_k),
        tensor_index: 1,
      },
    );
    let sig_out_k = fbb.create_string("logits");
    let sig_out0 = tflite::TensorMap::create(
      &mut fbb,
      &tflite::TensorMapArgs {
        name: Some(sig_out_k),
        tensor_index: 9,
      },
    );
    let sig_inputs = fbb.create_vector(&[sig_in0, sig_in1]);
    let sig_outputs = fbb.create_vector(&[sig_out0]);
    let sig_key = fbb.create_string("decode");
    let sig_def = tflite::SignatureDef::create(
      &mut fbb,
      &tflite::SignatureDefArgs {
        inputs: Some(sig_inputs),
        outputs: Some(sig_outputs),
        signature_key: Some(sig_key),
        subgraph_index: 0,
      },
    );
    let signatures = fbb.create_vector(&[sig_def]);

    let desc = fbb.create_string("Synthetic Qwen4-like hybrid MoE test model");
    let root = tflite::Model::create(
      &mut fbb,
      &tflite::ModelArgs {
        version: 3,
        operator_codes: Some(opcodes),
        subgraphs: Some(subgraphs),
        description: Some(desc),
        buffers: Some(buffers),
        signature_defs: Some(signatures),
        external_buffer_groups: Some(ext_groups),
        external_buffers: Some(ext_buffers),
        ..Default::default()
      },
    );
    fbb.finish(root, Some("TFL3"));
    fbb.finished_data().to_vec()
  }

  #[test]
  fn parses_hierarchical_dag_composites_flexbuffers_and_v3c_v3d_weights() {
    let bytes = build_synthetic_tflite_model();
    let dag = parse_tflite_bytes(
      &bytes,
      ModelContext {
        section_index: Some(0),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
        state_buffers: vec![StateBufferSpec {
          prefill_input_name: "kv_cache_k_0".to_owned(),
          prefill_output_name: "kv_cache_k_0".to_owned(),
          decode_input_name: "kv_cache_k_0".to_owned(),
          decode_output_name: "kv_cache_k_0".to_owned(),
          policy: "POLICY_DEFAULT".to_owned(),
          state_type: StateBufferType::GlobalKeyCache,
          sequence_axis: Some(2),
          minimum_sequence_length: None,
          maximum_sequence_length: Some(2048),
        }],
      },
      &ParseOptions::default(),
    )
    .expect("synthetic tflite should parse");

    assert_eq!(dag.state_feedback_edges.len(), 1);
    assert_eq!(dag.state_feedback_edges[0].name, "kv_cache_k_0");
    assert_eq!(
      dag.state_feedback_edges[0].state_type,
      StateBufferType::GlobalKeyCache
    );
    assert_eq!(dag.state_feedback_edges[0].decode_bindings.len(), 1);
    assert_eq!(
      dag.state_feedback_edges[0].decode_bindings[0].input_tensor,
      Some(1)
    );
    assert_eq!(
      dag.subgraphs[0].tensors[1].state_type,
      Some(StateBufferType::GlobalKeyCache)
    );

    assert_eq!(dag.tflite_version, 3);
    assert_eq!(dag.signatures.len(), 1);
    assert_eq!(dag.signatures[0].signature_key, "decode");
    assert_eq!(dag.external_buffer_groups.len(), 1);
    assert_eq!(dag.external_buffer_groups[0].name, "tflite_weights");

    // Verify weight summary across inline (16B) + v3c appended (1024B) + v3d external (8MiB).
    assert_eq!(dag.weight_summary.inline_unique_buffers, 1);
    assert_eq!(dag.weight_summary.inline_tensor_refs, 1);
    assert_eq!(dag.weight_summary.inline_bytes, 16);
    assert_eq!(dag.weight_summary.appended_unique_buffers, 1);
    assert_eq!(dag.weight_summary.appended_tensor_refs, 1);
    assert_eq!(dag.weight_summary.appended_bytes, 1024);
    assert_eq!(dag.weight_summary.external_unique_spans, 1);
    assert_eq!(dag.weight_summary.external_tensor_refs, 1);
    assert_eq!(dag.weight_summary.external_bytes, 8_388_608);
    assert_eq!(
      dag.weight_summary.total_unique_weight_bytes,
      16 + 1024 + 8_388_608
    );

    // Verify cross-subgraph call edge from STABLEHLO_COMPOSITE -> subgraph 1.
    assert_eq!(dag.subgraph_call_edges.len(), 1);
    let edge = &dag.subgraph_call_edges[0];
    assert_eq!(edge.caller_subgraph, 0);
    assert_eq!(edge.caller_op_index, 0);
    assert_eq!(edge.call_kind, SubgraphCallKind::CompositeDecomposition);
    assert_eq!(edge.target_subgraph, 1);
    assert_eq!(edge.composite_name.as_deref(), Some("odml.sdpa"));

    // Verify operators in subgraph 0.
    let sg0 = &dag.subgraphs[0];
    assert_eq!(sg0.signature_keys, vec!["decode"]);
    assert_eq!(sg0.operators.len(), 5);

    // Op 0: STABLEHLO_COMPOSITE with FlexBuffers attributes
    assert_eq!(sg0.operators[0].op_name, "STABLEHLO_COMPOSITE");
    assert_eq!(
      sg0.operators[0].display_name,
      "STABLEHLO_COMPOSITE:odml.sdpa"
    );
    let comp = sg0.operators[0].composite.as_ref().expect("composite info");
    assert_eq!(comp.decomposition_subgraph_index, Some(1));
    match comp.attributes.as_ref().expect("composite attrs") {
      DecodedCustomOptions::Flexbuffers { value } => {
        assert_eq!(value["head_dim"], json!(128));
      }
      other => panic!("expected Flexbuffers, got {other:?}"),
    }

    // Op 1: CUSTOM gated_delta_update with optional -1 input slot preserved as None
    assert_eq!(sg0.operators[1].display_name, "CUSTOM:gated_delta_update");
    assert_eq!(sg0.operators[1].inputs, vec![Some(2), None]);
    match sg0.operators[1].custom_options.as_ref().expect("gdn opts") {
      DecodedCustomOptions::Flexbuffers { value } => {
        assert_eq!(value["num_heads"], json!(32));
        assert_eq!(value["conv_kernel"], json!(4));
      }
      other => panic!("expected Flexbuffers, got {other:?}"),
    }

    // Op 2: CUSTOM moe
    assert_eq!(sg0.operators[2].display_name, "CUSTOM:moe");
    match sg0.operators[2].custom_options.as_ref().expect("moe opts") {
      DecodedCustomOptions::Flexbuffers { value } => {
        assert_eq!(value["num_experts"], json!(256));
        assert_eq!(value["top_k"], json!(8));
        assert_eq!(value["activation"], json!("silu"));
      }
      other => panic!("expected Flexbuffers, got {other:?}"),
    }

    // Op 3: Opaque binary blob falls back gracefully to RawHex
    assert!(matches!(
      sg0.operators[3].custom_options,
      Some(DecodedCustomOptions::RawHex { len: 6, .. })
    ));

    // Op 4: Dual-track legacy opcode fallback (deprecated_builtin_code = 9 -> FULLY_CONNECTED)
    assert_eq!(sg0.operators[4].op_name, "FULLY_CONNECTED");
    assert_eq!(sg0.operators[4].inputs, vec![Some(7), Some(8), None]);

    // Tensor classifications & quantization
    assert_eq!(sg0.tensors[0].role, TensorRole::GraphInput);
    assert_eq!(sg0.tensors[0].shape_signature, Some(vec![1, -1]));
    assert_eq!(sg0.tensors[1].role, TensorRole::State);
    assert_eq!(sg0.tensors[4].role, TensorRole::Constant);
    assert_eq!(sg0.tensors[4].dtype, "INT4");
    assert!(matches!(
      sg0.tensors[4].storage,
      TensorStorage::ExternalBuffer {
        id: 7,
        group_index: 0,
        length: 8_388_608,
        ..
      }
    ));
    assert!(matches!(
      sg0.tensors[4]
        .quantization
        .as_ref()
        .and_then(|q| q.details.as_ref()),
      Some(QuantizationDetailsInfo::Blockwise {
        scales_tensor: 5,
        zero_points_tensor: -1,
        block_size: 32,
        ..
      })
    ));
    assert_eq!(sg0.tensors[9].role, TensorRole::GraphOutput);

    // Verify subgraph 1
    assert_eq!(dag.subgraphs[1].operators[0].op_name, "BATCH_MATMUL");
  }

  #[test]
  fn rejects_overflowing_v3c_buffer_offset_and_size() {
    let mut fbb = FlatBufferBuilder::new();
    let buf0 = tflite::Buffer::create(&mut fbb, &tflite::BufferArgs::default());
    let buf1 = tflite::Buffer::create(
      &mut fbb,
      &tflite::BufferArgs {
        data: None,
        offset: u64::MAX - 4,
        size: 16,
      },
    );
    let buffers = fbb.create_vector(&[buf0, buf1]);
    let t_name = fbb.create_string("overflow_w");
    let t0 = tflite::Tensor::create(
      &mut fbb,
      &tflite::TensorArgs {
        name: Some(t_name),
        buffer: 1,
        ..Default::default()
      },
    );
    let tensors = fbb.create_vector(&[t0]);
    let sg0 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(tensors),
        ..Default::default()
      },
    );
    let subgraphs = fbb.create_vector(&[sg0]);
    let root = tflite::Model::create(
      &mut fbb,
      &tflite::ModelArgs {
        version: 3,
        subgraphs: Some(subgraphs),
        buffers: Some(buffers),
        ..Default::default()
      },
    );
    fbb.finish(root, Some("TFL3"));

    let res = parse_tflite_bytes(
      fbb.finished_data(),
      ModelContext::default(),
      &ParseOptions::default(),
    );
    assert!(matches!(
      res,
      Err(ParseError::BufferRangeOverflow {
        tensor_index: 0,
        ..
      })
    ));
  }

  #[test]
  fn extracts_control_flow_subgraph_call_edges() {
    let mut fbb = FlatBufferBuilder::new();
    let oc_if = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 118,
        builtin_code: tflite::BuiltinOperator::IF,
        ..Default::default()
      },
    );
    let oc_while = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 119,
        builtin_code: tflite::BuiltinOperator::WHILE,
        ..Default::default()
      },
    );
    let oc_case = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 127,
        builtin_code: tflite::BuiltinOperator::STABLEHLO_CASE,
        ..Default::default()
      },
    );
    let opcodes = fbb.create_vector(&[oc_if, oc_while, oc_case]);

    let if_opts = tflite::IfOptions::create(
      &mut fbb,
      &tflite::IfOptionsArgs {
        then_subgraph_index: 1,
        else_subgraph_index: 2,
      },
    );
    let op_if = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 0,
        builtin_options_type: tflite::BuiltinOptions::IfOptions,
        builtin_options: Some(if_opts.as_union_value()),
        ..Default::default()
      },
    );

    let while_opts = tflite::WhileOptions::create(
      &mut fbb,
      &tflite::WhileOptionsArgs {
        cond_subgraph_index: 1,
        body_subgraph_index: 2,
      },
    );
    let op_while = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 1,
        builtin_options_type: tflite::BuiltinOptions::WhileOptions,
        builtin_options: Some(while_opts.as_union_value()),
        ..Default::default()
      },
    );

    let branches = fbb.create_vector(&[1i32, 2]);
    let case_opts = tflite::StablehloCaseOptions::create(
      &mut fbb,
      &tflite::StablehloCaseOptionsArgs {
        branch_subgraph_indices: Some(branches),
      },
    );
    let op_case = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 2,
        builtin_options_2_type: tflite::BuiltinOptions2::StablehloCaseOptions,
        builtin_options_2: Some(case_opts.as_union_value()),
        ..Default::default()
      },
    );

    let sg0_ops = fbb.create_vector(&[op_if, op_while, op_case]);
    let sg0 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        operators: Some(sg0_ops),
        ..Default::default()
      },
    );
    let sg1 = tflite::SubGraph::create(&mut fbb, &tflite::SubGraphArgs::default());
    let sg2 = tflite::SubGraph::create(&mut fbb, &tflite::SubGraphArgs::default());
    let subgraphs = fbb.create_vector(&[sg0, sg1, sg2]);

    let root = tflite::Model::create(
      &mut fbb,
      &tflite::ModelArgs {
        version: 3,
        operator_codes: Some(opcodes),
        subgraphs: Some(subgraphs),
        ..Default::default()
      },
    );
    fbb.finish(root, Some("TFL3"));

    let dag = parse_tflite_bytes(
      fbb.finished_data(),
      ModelContext::default(),
      &ParseOptions::default(),
    )
    .expect("control flow model");

    assert_eq!(dag.subgraph_call_edges.len(), 6);
    assert_eq!(
      dag.subgraph_call_edges[0].call_kind,
      SubgraphCallKind::IfThen
    );
    assert_eq!(
      dag.subgraph_call_edges[1].call_kind,
      SubgraphCallKind::IfElse
    );
    assert_eq!(
      dag.subgraph_call_edges[2].call_kind,
      SubgraphCallKind::WhileCond
    );
    assert_eq!(
      dag.subgraph_call_edges[3].call_kind,
      SubgraphCallKind::WhileBody
    );
    assert_eq!(
      dag.subgraph_call_edges[4].call_kind,
      SubgraphCallKind::CaseBranch
    );
    assert_eq!(
      dag.subgraph_call_edges[5].call_kind,
      SubgraphCallKind::CaseBranch
    );
  }

  #[test]
  fn deduplicates_shared_inline_and_external_weight_spans_across_subgraphs() {
    let mut fbb = FlatBufferBuilder::new();
    let buf0 = tflite::Buffer::create(&mut fbb, &tflite::BufferArgs::default());
    let inline_bytes = fbb.create_vector(&[7u8; 64]);
    let buf1 = tflite::Buffer::create(
      &mut fbb,
      &tflite::BufferArgs {
        data: Some(inline_bytes),
        offset: 0,
        size: 0,
      },
    );
    let buffers = fbb.create_vector(&[buf0, buf1]);

    let empty_g = fbb.create_string("");
    let g0 = tflite::ExternalBufferGroup::create(
      &mut fbb,
      &tflite::ExternalBufferGroupArgs {
        name: Some(empty_g),
      },
    );
    let w_name = fbb.create_string("tflite_weights");
    let g1 = tflite::ExternalBufferGroup::create(
      &mut fbb,
      &tflite::ExternalBufferGroupArgs { name: Some(w_name) },
    );
    let groups = fbb.create_vector(&[g0, g1]);

    // Two distinct ExternalBuffer IDs pointing to the exact same physical span (1, 0, 4096)
    // as LiteRT-LM emits for prefill/decode subgraphs sharing deduplicated external weights.
    let eb1 = tflite::ExternalBuffer::create(
      &mut fbb,
      &tflite::ExternalBufferArgs {
        id: 101,
        group: 1,
        offset: 0,
        length: 4096,
        packing: None,
      },
    );
    let eb2 = tflite::ExternalBuffer::create(
      &mut fbb,
      &tflite::ExternalBufferArgs {
        id: 102,
        group: 1,
        offset: 0,
        length: 4096,
        packing: None,
      },
    );
    let ext_buffers = fbb.create_vector(&[eb1, eb2]);

    let sg0_t0 = tflite::Tensor::create(
      &mut fbb,
      &tflite::TensorArgs {
        buffer: 1,
        ..Default::default()
      },
    );
    let sg0_t1 = tflite::Tensor::create(
      &mut fbb,
      &tflite::TensorArgs {
        external_buffer: 101,
        ..Default::default()
      },
    );
    let sg0_tensors = fbb.create_vector(&[sg0_t0, sg0_t1]);
    let sg0 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg0_tensors),
        ..Default::default()
      },
    );

    let sg1_t0 = tflite::Tensor::create(
      &mut fbb,
      &tflite::TensorArgs {
        buffer: 1,
        ..Default::default()
      },
    );
    let sg1_t1 = tflite::Tensor::create(
      &mut fbb,
      &tflite::TensorArgs {
        external_buffer: 102,
        ..Default::default()
      },
    );
    let sg1_tensors = fbb.create_vector(&[sg1_t0, sg1_t1]);
    let sg1 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg1_tensors),
        ..Default::default()
      },
    );
    let subgraphs = fbb.create_vector(&[sg0, sg1]);

    let root = tflite::Model::create(
      &mut fbb,
      &tflite::ModelArgs {
        version: 3,
        subgraphs: Some(subgraphs),
        buffers: Some(buffers),
        external_buffer_groups: Some(groups),
        external_buffers: Some(ext_buffers),
        ..Default::default()
      },
    );
    fbb.finish(root, Some("TFL3"));

    let dag = parse_tflite_bytes(
      fbb.finished_data(),
      ModelContext::default(),
      &ParseOptions::default(),
    )
    .expect("dedup test model");

    assert_eq!(dag.weight_summary.inline_unique_buffers, 1);
    assert_eq!(dag.weight_summary.inline_tensor_refs, 2);
    assert_eq!(dag.weight_summary.inline_bytes, 64);
    assert_eq!(dag.weight_summary.external_unique_spans, 1);
    assert_eq!(dag.weight_summary.external_tensor_refs, 2);
    assert_eq!(dag.weight_summary.external_bytes, 4096);
    assert_eq!(dag.weight_summary.total_unique_weight_bytes, 4160);
  }
}
