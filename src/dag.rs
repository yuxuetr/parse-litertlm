use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::container::{FormatVersion, MetadataValue, SectionInfo, SectionSha256Check};
use crate::proto::{ExecutorMetadataInfo, LlmMetadataInfo, StateBufferType};
use crate::tokenizer::TokenizerInfo;

/// Configuration controlling optional parsing work and JSON verbosity.
#[derive(Debug, Clone, Default)]
pub struct ParseOptions {
  /// Include full `scale` / `zero_point` arrays for per-channel quantized tensors.
  /// Defaults to `false` to keep large-model JSON outputs compact.
  pub include_quant_arrays: bool,
  /// Verify SHA-256 digests recorded in section attributes.
  /// Defaults to `false` so multi-GB external weight sections are not paged from disk.
  pub verify_sha256: bool,
  /// When set, parse only the `TFLiteModel` at this container section index.
  pub section_filter: Option<usize>,
}

/// Top-level 3-layer hierarchical DAG representation of a `.litertlm` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContainerDag {
  pub format_version: FormatVersion,
  pub file_size: u64,
  pub header_end_offset: u64,
  pub system_metadata: BTreeMap<String, MetadataValue>,
  pub sections: Vec<SectionInfo>,
  pub weight_sections: Vec<WeightSectionRef>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_metadata: Option<LlmMetadataInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub executor_metadata: Option<ExecutorMetadataInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tokenizer: Option<TokenizerInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sha256_checks: Option<Vec<SectionSha256Check>>,
  pub models: Vec<ModelDag>,
}

/// Container-level reference to a `TFLiteWeights` external weight section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSectionRef {
  pub section_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
  pub begin_offset: u64,
  pub end_offset: u64,
  pub size_bytes: u64,
}

/// Decoded payload of a TFLite `Model.metadata` entry (e.g., `min_runtime_version`, MLIR/NPU metadata).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum ModelMetadataValue {
  Text { value: String },
  Flexbuffers { value: serde_json::Value },
  Binary { len: usize, preview_hex: String },
}

/// Entry from TFLite `Model.metadata` table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadataEntry {
  pub name: String,
  pub buffer_index: u32,
  pub size_bytes: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub value: Option<ModelMetadataValue>,
}

/// Layer-2 DAG representation of a single `TFLiteModel` section (or standalone `.tflite`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDag {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
  pub tflite_version: u32,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub description: Option<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub metadata: Vec<ModelMetadataEntry>,
  pub signatures: Vec<SignatureInfo>,
  pub external_buffer_groups: Vec<ExternalBufferGroupInfo>,
  pub operator_histogram: BTreeMap<String, usize>,
  pub weight_summary: WeightSummary,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_feedback_edges: Vec<StateFeedbackEdge>,
  pub subgraph_call_edges: Vec<SubgraphCallEdge>,
  pub subgraphs: Vec<SubgraphDag>,
}

/// Binding of a stateful buffer to input/output tensor indices of a specific `SignatureDef`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSignatureBinding {
  pub signature_key: String,
  pub subgraph_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input_tensor: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_tensor: Option<usize>,
  /// `true` only when both `input_tensor` and `output_tensor` are resolved in this signature.
  pub complete: bool,
}

/// Authoritative cross-step state feedback loop derived from `ExecutorMetadataProto` + `SignatureDef`.
///
/// Captures how recurrent/KV-cache state tensors flow from `prefill` output into `decode` input
/// and loop across autoregressive decode steps (`decode` output -> next `decode` input).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateFeedbackEdge {
  pub name: String,
  pub state_type: StateBufferType,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sequence_axis: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub minimum_sequence_length: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub maximum_sequence_length: Option<i32>,
  /// `true` only when every bound signature entry resolves both input and output endpoints.
  pub complete: bool,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub prefill_bindings: Vec<StateSignatureBinding>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub decode_bindings: Vec<StateSignatureBinding>,
}

/// Named entry point exposed by a TFLite `SignatureDef`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureInfo {
  pub signature_key: String,
  pub subgraph_index: usize,
  pub inputs: Vec<SignaturePort>,
  pub outputs: Vec<SignaturePort>,
}

/// Alias-to-tensor mapping inside a `SignatureDef`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignaturePort {
  pub name: String,
  pub tensor_index: usize,
}

/// External weight group entry from TFLite v3d `Model.external_buffer_groups`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalBufferGroupInfo {
  pub index: usize,
  pub name: String,
}

/// Aggregated constant weight statistics across all subgraphs of a model.
///
/// Byte counts are deduplicated by physical storage identity (`buffer_index` for inline,
/// `(offset, size)` for v3c appended, `(group_index, offset, length)` for v3d external)
/// so shared buffers referenced by multiple signatures (e.g. `prefill_128` / `prefill_1024` / `decode`)
/// are not double-counted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSummary {
  pub inline_unique_buffers: usize,
  pub inline_tensor_refs: usize,
  pub inline_bytes: u64,
  pub appended_unique_buffers: usize,
  pub appended_tensor_refs: usize,
  pub appended_bytes: u64,
  pub external_unique_spans: usize,
  pub external_tensor_refs: usize,
  pub external_bytes: u64,
  pub total_unique_weight_bytes: u64,
}

/// Cross-subgraph call relationship (composite decomposition or control flow).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubgraphCallEdge {
  pub caller_subgraph: usize,
  pub caller_op_index: usize,
  pub caller_op_name: String,
  pub call_kind: SubgraphCallKind,
  pub target_subgraph: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub composite_name: Option<String>,
}

/// Semantic kind of a cross-subgraph reference on an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubgraphCallKind {
  CompositeDecomposition,
  Call,
  CallOnceInit,
  IfThen,
  IfElse,
  WhileCond,
  WhileBody,
  CustomCall,
  ReduceBody,
  ReduceWindowBody,
  ScatterUpdate,
  SortComparator,
  CaseBranch,
}

/// Reference from an operator to another subgraph within the same model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubgraphRef {
  pub kind: SubgraphCallKind,
  pub subgraph_index: usize,
}

/// Layer-3 tensor/operator dataflow DAG for a single TFLite `SubGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubgraphDag {
  pub index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub name: Option<String>,
  pub signature_keys: Vec<String>,
  pub inputs: Vec<usize>,
  pub outputs: Vec<usize>,
  pub tensors: Vec<TensorNode>,
  pub operators: Vec<OperatorNode>,
  pub edges: Vec<DataflowEdge>,
}

/// High-level semantic classification of a tensor inside a subgraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
  GraphInput,
  GraphOutput,
  GraphIo,
  State,
  Constant,
  Activation,
}

/// Where a constant tensor's raw bytes reside.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TensorStorage {
  None,
  Inline {
    buffer_index: u32,
    size_bytes: u64,
  },
  AppendedOffset {
    buffer_index: u32,
    offset: u64,
    size_bytes: u64,
  },
  ExternalBuffer {
    id: u32,
    group_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    group_name: Option<String>,
    offset: u64,
    length: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    packing: Option<String>,
  },
}

impl TensorStorage {
  pub fn is_constant(&self) -> bool {
    !matches!(self, Self::None)
  }

  pub fn size_bytes(&self) -> u64 {
    match self {
      Self::None => 0,
      Self::Inline { size_bytes, .. } | Self::AppendedOffset { size_bytes, .. } => *size_bytes,
      Self::ExternalBuffer { length, .. } => *length,
    }
  }
}

/// Quantization metadata attached to a tensor (affine, min/max, blockwise, multi-axis, or custom).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationInfo {
  pub quantized_dimension: i32,
  pub scale_count: usize,
  pub zero_point_count: usize,
  #[serde(default, skip_serializing_if = "is_zero_usize")]
  pub min_count: usize,
  #[serde(default, skip_serializing_if = "is_zero_usize")]
  pub max_count: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scalar_scale: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scalar_zero_point: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scalar_min: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scalar_max: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scales: Option<Vec<f32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub zero_points: Option<Vec<i64>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mins: Option<Vec<f32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub maxes: Option<Vec<f32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub details: Option<QuantizationDetailsInfo>,
}

fn is_zero_usize(v: &usize) -> bool {
  *v == 0
}

/// Per-dimension format metadata inside TFLite `SparsityParameters`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimensionMetadataInfo {
  pub format: String,
  pub dense_size: i32,
  pub array_segments_type: String,
  pub array_indices_type: String,
}

/// Sparse tensor storage parameters from TFLite `Tensor.sparsity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparsityInfo {
  pub traversal_order: Vec<i32>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub block_map: Vec<i32>,
  pub dim_metadata: Vec<DimensionMetadataInfo>,
}

/// Nested element type descriptor from TFLite `Tensor.variant_tensors`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantSubTypeInfo {
  pub shape: Vec<i32>,
  pub dtype: String,
  pub has_rank: bool,
}

/// Decoded value of a tiny inline control/shape/scalar constant (`<= 16` elements, `<= 64` bytes).
/// Large model weights are never decoded into this field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dtype", content = "values", rename_all = "snake_case")]
pub enum SmallConstantValue {
  Int32(Vec<i32>),
  Int64(Vec<i64>),
  Float32(Vec<f32>),
  Float16(Vec<f32>),
  Bool(Vec<bool>),
  Int8(Vec<i8>),
  UInt8(Vec<u8>),
}

/// Extended quantization details union (`BlockwiseQuantization`, `MultiAxisQuantization`, custom).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QuantizationDetailsInfo {
  Blockwise {
    scales_tensor: i32,
    zero_points_tensor: i32,
    block_size: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    block_shape: Vec<i32>,
  },
  MultiAxis {
    scales_tensor: i32,
    zero_points_tensor: i32,
    block_size: i32,
    quantized_dimensions: Vec<i32>,
  },
  Custom {
    custom_bytes_len: usize,
  },
}

/// A tensor node inside a `SubGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorNode {
  pub index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub name: Option<String>,
  pub dtype: String,
  pub shape: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub shape_signature: Option<Vec<i32>>,
  pub has_rank: bool,
  pub is_variable: bool,
  pub is_graph_input: bool,
  pub is_graph_output: bool,
  pub role: TensorRole,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub state_type: Option<StateBufferType>,
  pub storage: TensorStorage,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub quantization: Option<QuantizationInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sparsity: Option<SparsityInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub variant_tensors: Vec<VariantSubTypeInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub inline_value: Option<SmallConstantValue>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub producer_op: Option<usize>,
  pub consumer_ops: Vec<usize>,
}

/// Metadata extracted from `StableHLOCompositeOptions` (`builtin_options_2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeInfo {
  pub name: String,
  pub version: i32,
  pub decomposition_subgraph_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attributes: Option<DecodedCustomOptions>,
}

/// Decoded custom/composite options payload (FlexBuffers JSON or raw hex preview fallback).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum DecodedCustomOptions {
  Flexbuffers { value: serde_json::Value },
  RawHex { len: usize, preview_hex: String },
}

/// An operator node inside a `SubGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatorNode {
  pub index: usize,
  pub opcode_index: u32,
  pub op_name: String,
  pub display_name: String,
  pub builtin_code: i32,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub custom_code: Option<String>,
  pub version: i32,
  /// Positional input tensor indices; `None` represents TFLite's `-1` optional slot.
  pub inputs: Vec<Option<usize>>,
  /// Positional output tensor indices; `None` represents `-1`.
  pub outputs: Vec<Option<usize>>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub intermediates: Vec<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub mutating_variable_inputs: Vec<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub composite: Option<CompositeInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub builtin_options_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub builtin_options: Option<serde_json::Value>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub custom_options: Option<DecodedCustomOptions>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub subgraph_refs: Vec<SubgraphRef>,
}

/// Endpoint of a directed dataflow edge inside a subgraph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EdgeEndpoint {
  GraphInput,
  Constant,
  Operator { op_index: usize, slot: usize },
  GraphOutput,
}

/// Directed tensor edge connecting producer to consumer inside a subgraph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataflowEdge {
  pub tensor_index: usize,
  pub from: EdgeEndpoint,
  pub to: EdgeEndpoint,
  pub is_constant: bool,
  pub is_state: bool,
}
