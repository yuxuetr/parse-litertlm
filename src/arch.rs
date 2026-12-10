use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::container::{FormatVersion, MetadataValue, SectionDataType, SectionInfo};
use crate::dag::{
  ContainerDag, DecodedCustomOptions, ModelDag, ModelMetadataEntry, OperatorNode,
  QuantizationDetailsInfo, SmallConstantValue, SubgraphDag, TensorNode, TensorRole, TensorStorage,
};
use crate::error::ParseError;
use crate::hf_config::ConfigReconciliation;
use crate::proto::{
  AttentionMaskSettingsInfo, ChannelInfo, ExecutorMetadataInfo, LegacyToolCallInfo,
  MultimodalPreprocessorInfo, PromptTemplatesInfo, SamplerParamsInfo, StateBufferType, TokenSpec,
  ToolCallConfigInfo,
};
use crate::tokenizer::TokenizerInfo;

/// Selection filters for [`analyze_architecture_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArchOptions {
  /// Restrict analysis to a specific `TFLiteModel` container section index.
  pub section_index: Option<usize>,
  /// Select `TFLiteModel` variants matching this backend constraint (case-insensitive, e.g. `gpu`, `npu`, `cpu`).
  pub backend: Option<String>,
}

/// A `TFLiteModel` section in the container that was not selected for deep architecture recovery
/// (for example, an additional backend variant sharing the same [`ComponentRole`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnselectedComponentVariant {
  pub role: ComponentRole,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
}

/// Top-level Level-4 semantic architecture report recovered from a `.litertlm` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchitectureReport {
  pub format_version: FormatVersion,
  pub file_size: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_metadata: Option<ArchLlmMetadataSummary>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tokenizer: Option<TokenizerInfo>,
  pub pipeline: SystemPipeline,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub unselected_variants: Vec<UnselectedComponentVariant>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub language_model: Option<LanguageModelArch>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub vision_encoder: Option<VisionEncoderArch>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub per_layer_embedder: Option<PerLayerEmbedderArch>,
  pub quantization_summary: QuantizationSummary,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub memory_estimate: Option<MemoryFootprintEstimate>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub config_reconciliation: Option<ConfigReconciliation>,
}

/// Concise LLM metadata excerpt relevant to architecture visualization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchLlmMetadataSummary {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_num_tokens: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub start_token: Option<TokenSpec>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub stop_tokens: Vec<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pad_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sampler_params: Option<SamplerParamsInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub supports_thinking: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub supports_function_calling: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub min_runtime_version: Option<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub channels: Vec<ChannelInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub prompt_templates: Option<PromptTemplatesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tool_call_config: Option<ToolCallConfigInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub legacy_tool_call: Option<LegacyToolCallInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub multimodal: Option<MultimodalPreprocessorInfo>,
}

/// Level-1 multi-model system pipeline inside a `.litertlm` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemPipeline {
  pub components: Vec<ComponentSummary>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub edges: Vec<PipelineEdge>,
}

/// Semantic role of a `TFLiteModel` section within the container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
  LanguageModel,
  Embedder,
  PerLayerEmbedder,
  VisionEncoder,
  VisionAdapter,
  EndOfVision,
  AudioFrontend,
  AudioEncoder,
  AudioAdapter,
  EndOfAudio,
  MtpDrafter,
  Auxiliary,
  Unknown,
}

impl ComponentRole {
  fn from_model_type(model_type: Option<&str>) -> Self {
    match model_type {
      Some("tf_lite_prefill_decode") => Self::LanguageModel,
      Some("tf_lite_embedder") => Self::Embedder,
      Some("tf_lite_per_layer_embedder") => Self::PerLayerEmbedder,
      Some("tf_lite_vision_encoder") => Self::VisionEncoder,
      Some("tf_lite_vision_adapter") => Self::VisionAdapter,
      Some("tf_lite_end_of_vision") => Self::EndOfVision,
      Some("tf_lite_audio_frontend") => Self::AudioFrontend,
      Some("tf_lite_audio_encoder_hw") => Self::AudioEncoder,
      Some("tf_lite_audio_adapter") => Self::AudioAdapter,
      Some("tf_lite_end_of_audio") => Self::EndOfAudio,
      Some("tf_lite_mtp_drafter" | "tf_lite_mtp_aux") => Self::MtpDrafter,
      Some("tf_lite_aux") => Self::Auxiliary,
      _ => Self::Unknown,
    }
  }
}

/// Summary of a single `TFLiteModel` component in the Level-1 system pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentSummary {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  pub role: ComponentRole,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
  pub signatures: Vec<String>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
  pub quantization_buckets: Vec<QuantBucket>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub section_attributes: BTreeMap<String, MetadataValue>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub metadata: Vec<ModelMetadataEntry>,
}

/// Inferred dataflow connection between two container model components.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineEdge {
  pub from_component: String,
  pub to_component: String,
  pub from_port: String,
  pub to_port: String,
  pub dtype: String,
  pub shape: Vec<i32>,
}

/// Aggregated physical storage and logical parameter count for one `(dtype, scheme)` bucket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantBucket {
  pub dtype: String,
  pub scheme: String,
  pub unique_tensors: usize,
  pub total_bytes: u64,
  pub logical_elements: u64,
}

/// Model-wide deduplicated quantization and parameter accounting.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationSummary {
  pub total_unique_weight_bytes: u64,
  pub total_estimated_params: u64,
  pub quant_scale_bytes: u64,
  #[serde(default, skip_serializing_if = "is_zero_usize")]
  pub sparse_tensors: usize,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub quantized_bias_types: Vec<String>,
  pub buckets: Vec<QuantBucket>,
}

fn is_zero_usize(v: &usize) -> bool {
  *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
  *v == 0
}

/// Per-component static weight residency entry in [`MemoryFootprintEstimate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentMemoryEntry {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  pub role: ComponentRole,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
  pub weight_bytes: u64,
}

/// Breakdown of persistent stateful cache and recurrent buffers on the canonical `decode` subgraph.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateMemorySummary {
  pub global_kv_buffers: usize,
  pub global_kv_bytes_per_token: u64,
  pub swa_kv_buffers: usize,
  pub swa_fixed_cap_bytes: u64,
  pub kv_shared_layers: usize,
  pub recurrent_state_buffers: usize,
  pub recurrent_state_bytes: u64,
  #[serde(default, skip_serializing_if = "is_zero_usize")]
  pub other_state_buffers: usize,
  #[serde(default, skip_serializing_if = "is_zero_u64")]
  pub other_state_constant_bytes: u64,
  #[serde(default, skip_serializing_if = "is_zero_u64")]
  pub other_state_bytes_per_token: u64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_dtypes: Vec<String>,
}

/// Context-parameterized static memory footprint point (weights + state + decode activation peak).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextMemoryPoint {
  pub context_length: usize,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub labels: Vec<String>,
  pub global_kv_bytes: u64,
  pub swa_kv_bytes: u64,
  pub recurrent_state_bytes: u64,
  #[serde(default, skip_serializing_if = "is_zero_u64")]
  pub other_state_bytes: u64,
  pub total_state_bytes: u64,
  pub total_estimated_bytes: u64,
}

/// Top-level liveness-based peak ephemeral activation estimate on the canonical `decode` subgraph.
///
/// Assumes fused execution of `STABLEHLO_COMPOSITE` / `CUSTOM` operators and excludes persistent
/// weight tensors, persistent state buffers, and in-place state update aliases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivationPeakEstimate {
  pub subgraph_index: usize,
  pub signature: String,
  pub peak_bytes: u64,
  pub peak_live_tensors: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub peak_op_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub peak_op_name: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub largest_tensor_name: Option<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub largest_tensor_shape: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub largest_tensor_dtype: Option<String>,
  pub largest_tensor_bytes: u64,
  #[serde(default, skip_serializing_if = "is_zero_usize")]
  pub dynamic_tensors_skipped: usize,
}

/// Static on-device memory footprint estimate (weights + context-parameterized state + decode activation peak).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryFootprintEstimate {
  pub weights_total_bytes: u64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub component_weights: Vec<ComponentMemoryEntry>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub state_summary: Option<StateMemorySummary>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub context_estimates: Vec<ContextMemoryPoint>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub decode_activation_peak: Option<ActivationPeakEstimate>,
}

/// Recovered backbone architecture of the primary language model (`tf_lite_prefill_decode`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageModelArch {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub canonical_signature: String,
  pub canonical_subgraph: usize,
  pub dimensions: ModelDimensions,
  pub residual_stream: ResidualStreamInfo,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_mask: Option<AttentionMaskSettingsInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub stem: Option<StemInfo>,
  pub layer_schedule: Vec<LayerScheduleRun>,
  pub layers: Vec<TransformerLayerArch>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head: Option<LmHeadInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub special_operators: Vec<SpecialOperatorSummary>,
}

/// Core architectural dimensions derived directly from binary tensor shapes and op attributes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDimensions {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub vocab_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub hidden_size: Option<usize>,
  pub num_layers: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_context_length: Option<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub attention_heads: Vec<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub kv_heads: Vec<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub head_dims: Vec<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub intermediate_sizes: Vec<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tie_word_embeddings_detected: Option<bool>,
}

/// Topology of the main residual highway running through the decoder layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualStreamKind {
  Standard,
  MultiStreamHyperConnection,
}

/// Recovered residual stream metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualStreamInfo {
  pub kind: ResidualStreamKind,
  pub num_streams: usize,
  pub stream_shape: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub bottleneck_dim: Option<usize>,
  pub uses_stream_write_scaling: bool,
}

/// Where token embeddings are looked up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingSource {
  Inline,
  ExternalEmbedder,
  Unknown,
}

/// Input stem before the first decoder layer (embedding lookup, RoPE precompute, stream expansion).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemInfo {
  pub embedding_source: EmbeddingSource,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub embedding_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub embedding_quant: Option<String>,
  pub op_range: (usize, usize),
}

/// Compact run-length summary of contiguous layers sharing the same structural signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerScheduleRun {
  pub count: usize,
  pub pattern_tag: String,
  pub start_layer: usize,
  pub end_layer_inclusive: usize,
}

/// Recovered structure of one Transformer decoder layer (plus any inter-layer injection after it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerLayerArch {
  pub layer_index: usize,
  /// Half-open operator index range `[start, end)` on `canonical_subgraph`.
  pub op_range: (usize, usize),
  pub pattern_tag: String,
  pub mixer: MixerBlock,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ffn: Option<FfnBlock>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub post_layer_injections: Vec<InterLayerBlock>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub weight_quant_schemes: Vec<String>,
}

/// Normalization primitive family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
  RmsNorm,
  LayerNorm,
}

/// Position of a normalization op relative to its sub-block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormPlacement {
  Pre,
  Post,
  Qk,
  Stream,
  Final,
}

/// Recovered normalization op detail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormInfo {
  pub kind: NormKind,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub epsilon: Option<f64>,
  pub placement: NormPlacement,
}

/// Linear projection weight summary inside a sub-block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionInfo {
  pub role: String,
  pub weight_shape: Vec<i32>,
  pub quant: String,
  pub weight_bytes: u64,
}

/// Rotary position embedding details recovered from composites or unfused ops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeInfo {
  pub fused: bool,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_timescale: Option<f64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub min_timescale: Option<f64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub proportion: Option<f64>,
}

/// KV cache metadata for an attention mixer block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheInfo {
  pub state_type: StateBufferType,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub cache_size: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_size: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub kv_cache_batch_size: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub is_ring_buffer: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sliding_window_size: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub key_state_name: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub value_state_name: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub shared_from_layer: Option<usize>,
}

/// Sparse-attention block indexer details (e.g., Qwen4 QSA `odml.qsa_indexer_update`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QsaIndexerInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub rope_proportion: Option<f64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub block_topk: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub compress_ratio: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub scale: Option<f64>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub ring_state_names: Vec<String>,
}

/// Gated DeltaNet linear-attention block details (e.g., Qwen4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatedDeltaInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_kernel: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_use_silu: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_v_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_dim: Option<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_shape: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_gate_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub state_dtype: Option<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_names: Vec<String>,
}

/// Semantic family of a layer's token mixer sub-block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MixerKind {
  FullAttention,
  SlidingWindowAttention,
  SparseAttention,
  GatedDeltaNet,
  NpuDispatchOpaque,
  Unknown,
}

/// Recovered token mixer sub-block inside a Transformer layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixerBlock {
  pub kind: MixerKind,
  pub op_range: (usize, usize),
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_kv_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_dim: Option<usize>,
  pub qk_norm: bool,
  pub v_norm: bool,
  pub output_gate: bool,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_scale: Option<f64>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub norms: Vec<NormInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub rope: Option<RopeInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub kv_cache: Option<KvCacheInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sparse_indexer: Option<QsaIndexerInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub gated_delta: Option<GatedDeltaInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub projections: Vec<ProjectionInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub composite_ops: Vec<String>,
}

/// Semantic family of a layer's channel mixer (FFN / MoE) sub-block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FfnKind {
  SwiGlu,
  GeGlu,
  GeluMlp,
  MoE,
  NpuDispatchOpaque,
  Unknown,
}

/// Shared expert branch attached alongside routed MoE experts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedExpertInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub intermediate_size: Option<usize>,
  pub has_scalar_sigmoid_gate: bool,
}

/// Mixture-of-Experts configuration recovered from `CUSTOM:moe` and surrounding routing ops.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_experts: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_active_experts: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub expert_intermediate_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub activation: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub weight_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub renormalized_top_weights: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub shared_expert: Option<SharedExpertInfo>,
}

/// Recovered FFN / MoE sub-block inside a Transformer layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FfnBlock {
  pub kind: FfnKind,
  pub op_range: (usize, usize),
  pub fused: bool,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub intermediate_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub gelu_approximate: Option<bool>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub norms: Vec<NormInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub moe: Option<MoeInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub projections: Vec<ProjectionInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub composite_ops: Vec<String>,
}

/// Kind of special residual injection block placed between Transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterLayerKind {
  PleInjection,
  Other,
}

/// Recovered inter-layer residual block (e.g., Qwen4 PLE 3-conv injection after Layer 0).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterLayerBlock {
  pub kind: InterLayerKind,
  pub op_range: (usize, usize),
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ple_input_shape: Option<Vec<i32>>,
  pub conv_steps: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_kernel: Option<i64>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_names: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub composite_ops: Vec<String>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}

/// Final normalization + LM output projection head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmHeadInfo {
  pub op_range: (usize, usize),
  #[serde(skip_serializing_if = "Option::is_none")]
  pub final_norm: Option<NormInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub lm_head_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub lm_head_quant: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub vocab_size: Option<usize>,
  pub uses_hyper_connection_collapse: bool,
}

/// Summary of each distinct `STABLEHLO_COMPOSITE` or `CUSTOM` operator family in the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecialOperatorSummary {
  pub name: String,
  pub kind: String,
  pub count_in_model: usize,
  pub count_in_canonical_subgraph: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sample_attributes: Option<serde_json::Value>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sample_decomposition_subgraph: Option<usize>,
}

/// Recovered structure of a bundled Vision Encoder (`tf_lite_vision_encoder` + optional adapter).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionEncoderArch {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub canonical_signature: String,
  pub canonical_subgraph: usize,
  pub num_layers: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub hidden_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mlp_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mlp_activation: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub norm_kind: Option<NormKind>,
  pub has_2d_rope: bool,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub patch_count: Option<usize>,
  pub input_shapes: Vec<(String, Vec<i32>)>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub adapter_section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub adapter_output_shape: Option<Vec<i32>>,
  pub layers: Vec<VisionLayerArch>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}

/// Recovered single layer inside a Vision Transformer encoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionLayerArch {
  pub layer_index: usize,
  pub op_range: (usize, usize),
  pub attn_op_range: (usize, usize),
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mlp_op_range: Option<(usize, usize)>,
}

/// Recovered structure of a bundled Per-Layer Embedder (`tf_lite_per_layer_embedder`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerLayerEmbedderArch {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub signature: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ngram_window: Option<usize>,
  pub num_lookup_tables: usize,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}

/// Analyzes a parsed [`ContainerDag`] and recovers its Level-4 [`ArchitectureReport`].
///
/// When multiple `TFLiteModel` sections share the same [`ComponentRole`] (e.g., GPU and NPU
/// variants), the first section is deeply analyzed and all additional same-role variants are
/// recorded in [`ArchitectureReport::unselected_variants`]. Use
/// [`analyze_architecture_with_options`] to target a specific `--section` or `--backend`.
pub fn analyze_architecture(dag: &ContainerDag) -> ArchitectureReport {
  let active_models: Vec<&ModelDag> = dag.models.iter().collect();
  let unselected_variants = collect_default_unselected_variants(dag);
  build_architecture_report(dag, &active_models, unselected_variants)
}

/// Analyzes a parsed [`ContainerDag`] with optional section or backend selection filters.
pub fn analyze_architecture_with_options(
  dag: &ContainerDag,
  options: &ArchOptions,
) -> Result<ArchitectureReport, ParseError> {
  if let Some(target_idx) = options.section_index {
    let selected = dag
      .models
      .iter()
      .find(|m| m.section_index == Some(target_idx))
      .ok_or_else(|| {
        let avail: Vec<String> = dag
          .models
          .iter()
          .filter_map(|m| m.section_index.map(|i| format!("#{i}")))
          .collect();
        ParseError::Selection(format!(
          "TFLiteModel section #{target_idx} not found (available sections: {})",
          if avail.is_empty() {
            "none".to_owned()
          } else {
            avail.join(", ")
          }
        ))
      })?;

    if let Some(want_backend) = options.backend.as_deref()
      && !backend_matches(selected.backend_constraint.as_deref(), want_backend)
    {
      return Err(ParseError::Selection(format!(
        "section #{target_idx} has backend '{}', which does not match requested --backend '{want_backend}'",
        selected.backend_constraint.as_deref().unwrap_or("none"),
      )));
    }

    let selected_role = ComponentRole::from_model_type(selected.model_type.as_deref());
    let unselected_variants = collect_same_role_siblings(dag, Some(target_idx), selected_role);
    return Ok(build_architecture_report(
      dag,
      &[selected],
      unselected_variants,
    ));
  }

  if let Some(want_backend) = options.backend.as_deref() {
    let any_match = dag
      .models
      .iter()
      .any(|m| backend_matches(m.backend_constraint.as_deref(), want_backend));
    if !any_match {
      let available: BTreeSet<&str> = dag
        .models
        .iter()
        .filter_map(|m| m.backend_constraint.as_deref())
        .collect();
      let avail_str = if available.is_empty() {
        "none".to_owned()
      } else {
        available.into_iter().collect::<Vec<_>>().join(", ")
      };
      return Err(ParseError::Selection(format!(
        "no TFLiteModel section matches backend '{want_backend}' (available backends: {avail_str})"
      )));
    }

    // Group named roles so each role prefers a matching backend, falling back only to
    // backend-agnostic shared sections (`backend_constraint == None`).
    let mut role_winner: HashMap<ComponentRole, usize> = HashMap::new();
    for (idx, model) in dag.models.iter().enumerate() {
      let role = ComponentRole::from_model_type(model.model_type.as_deref());
      if role == ComponentRole::Unknown {
        continue;
      }
      let is_match = backend_matches(model.backend_constraint.as_deref(), want_backend);
      let is_shared = model.backend_constraint.is_none();
      match role_winner.get(&role).copied() {
        None => {
          if is_match || is_shared {
            role_winner.insert(role, idx);
          }
        }
        Some(prev_idx) => {
          let prev_matched = dag
            .models
            .get(prev_idx)
            .is_some_and(|p| backend_matches(p.backend_constraint.as_deref(), want_backend));
          if is_match && !prev_matched {
            role_winner.insert(role, idx);
          }
        }
      }
    }

    let selected_indices: HashSet<usize> = role_winner.values().copied().collect();
    let mut active_models = Vec::new();
    let mut unselected_variants = Vec::new();
    for (idx, model) in dag.models.iter().enumerate() {
      let role = ComponentRole::from_model_type(model.model_type.as_deref());
      let keep = if role == ComponentRole::Unknown {
        backend_matches(model.backend_constraint.as_deref(), want_backend)
          || model.backend_constraint.is_none()
      } else {
        selected_indices.contains(&idx)
      };
      if keep {
        active_models.push(model);
      } else {
        unselected_variants.push(UnselectedComponentVariant {
          role,
          section_index: model.section_index,
          model_type: model.model_type.clone(),
          backend_constraint: model.backend_constraint.clone(),
        });
      }
    }

    return Ok(build_architecture_report(
      dag,
      &active_models,
      unselected_variants,
    ));
  }

  Ok(analyze_architecture(dag))
}

fn backend_matches(actual: Option<&str>, expected: &str) -> bool {
  actual.is_some_and(|b| b.eq_ignore_ascii_case(expected))
}

fn collect_default_unselected_variants(dag: &ContainerDag) -> Vec<UnselectedComponentVariant> {
  let mut seen_roles: HashSet<ComponentRole> = HashSet::new();
  let mut covered_sections: HashSet<usize> = HashSet::new();
  let mut unselected = Vec::new();

  for model in &dag.models {
    if let Some(idx) = model.section_index {
      covered_sections.insert(idx);
    }
    let role = ComponentRole::from_model_type(model.model_type.as_deref());
    if role == ComponentRole::Unknown {
      continue;
    }
    if !seen_roles.insert(role) {
      unselected.push(UnselectedComponentVariant {
        role,
        section_index: model.section_index,
        model_type: model.model_type.clone(),
        backend_constraint: model.backend_constraint.clone(),
      });
    }
  }

  // Also surface any unparsed TFLiteModel sections from the container header sharing a selected role
  // (e.g. if the caller parsed the ContainerDag with ParseOptions::section_filter).
  for sec in &dag.sections {
    if sec.data_type != SectionDataType::TFLiteModel || covered_sections.contains(&sec.index) {
      continue;
    }
    let role = ComponentRole::from_model_type(sec.model_type.as_deref());
    if role != ComponentRole::Unknown && seen_roles.contains(&role) {
      unselected.push(UnselectedComponentVariant {
        role,
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
      });
    }
  }

  unselected
}

fn collect_same_role_siblings(
  dag: &ContainerDag,
  selected_section: Option<usize>,
  selected_role: ComponentRole,
) -> Vec<UnselectedComponentVariant> {
  if selected_role == ComponentRole::Unknown {
    return Vec::new();
  }
  let mut covered_sections: HashSet<usize> = HashSet::new();
  if let Some(idx) = selected_section {
    covered_sections.insert(idx);
  }
  let mut siblings = Vec::new();

  for sec in &dag.sections {
    if sec.data_type != SectionDataType::TFLiteModel || covered_sections.contains(&sec.index) {
      continue;
    }
    if ComponentRole::from_model_type(sec.model_type.as_deref()) == selected_role {
      covered_sections.insert(sec.index);
      siblings.push(UnselectedComponentVariant {
        role: selected_role,
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
      });
    }
  }

  for model in &dag.models {
    if let Some(idx) = model.section_index
      && covered_sections.contains(&idx)
    {
      continue;
    }
    if model.section_index == selected_section {
      continue;
    }
    if ComponentRole::from_model_type(model.model_type.as_deref()) == selected_role {
      if let Some(idx) = model.section_index {
        covered_sections.insert(idx);
      }
      siblings.push(UnselectedComponentVariant {
        role: selected_role,
        section_index: model.section_index,
        model_type: model.model_type.clone(),
        backend_constraint: model.backend_constraint.clone(),
      });
    }
  }

  siblings
}

fn build_architecture_report(
  dag: &ContainerDag,
  active_models: &[&ModelDag],
  unselected_variants: Vec<UnselectedComponentVariant>,
) -> ArchitectureReport {
  let llm_metadata = dag.llm_metadata.as_ref().map(|m| ArchLlmMetadataSummary {
    model_type: m.model_type.clone(),
    max_num_tokens: m.max_num_tokens,
    start_token: m.start_token.clone(),
    stop_tokens: m.stop_tokens.clone(),
    pad_token: m.pad_token.clone(),
    sampler_params: m.sampler_params.clone(),
    supports_thinking: m.supports_thinking,
    supports_function_calling: m.supports_function_calling,
    min_runtime_version: m.min_runtime_version.clone(),
    channels: m.channels.clone(),
    prompt_templates: m.prompt_templates.clone(),
    tool_call_config: m.tool_call_config.clone(),
    legacy_tool_call: m.legacy_tool_call.clone(),
    multimodal: m.multimodal.clone(),
  });

  let (components, quantization_summary) =
    build_components_and_quant_summary(active_models, &dag.sections);
  let pipeline_edges = infer_pipeline_edges(active_models);
  let pipeline = SystemPipeline {
    components,
    edges: pipeline_edges,
  };

  let attention_mask = dag
    .executor_metadata
    .as_ref()
    .and_then(|em| em.llm_executor.as_ref())
    .and_then(|le| le.attention_mask_settings.clone());

  let lm_model = find_model_by_role(active_models, ComponentRole::LanguageModel).or_else(|| {
    if let [only] = active_models
      && ComponentRole::from_model_type(only.model_type.as_deref()) == ComponentRole::Unknown
    {
      Some(*only)
    } else {
      None
    }
  });
  let language_model = lm_model.and_then(|m| analyze_language_model(m, attention_mask.as_ref()));

  let vision_adapter = find_model_by_role(active_models, ComponentRole::VisionAdapter);
  let vision_encoder = find_model_by_role(active_models, ComponentRole::VisionEncoder)
    .and_then(|m| analyze_vision_encoder(m, vision_adapter));

  let per_layer_embedder = find_model_by_role(active_models, ComponentRole::PerLayerEmbedder)
    .map(analyze_per_layer_embedder);

  let memory_estimate = estimate_memory_footprint(
    &pipeline.components,
    &quantization_summary,
    lm_model,
    language_model.as_ref(),
    llm_metadata.as_ref(),
    dag.executor_metadata.as_ref(),
  );

  ArchitectureReport {
    format_version: dag.format_version,
    file_size: dag.file_size,
    llm_metadata,
    tokenizer: dag.tokenizer.clone(),
    pipeline,
    unselected_variants,
    language_model,
    vision_encoder,
    per_layer_embedder,
    quantization_summary,
    memory_estimate,
    config_reconciliation: None,
  }
}

/// Analyzes a standalone TFLite [`ModelDag`] (without an outer `.litertlm` container).
pub fn analyze_standalone_model(model: &ModelDag) -> ArchitectureReport {
  let (components, quantization_summary) = build_components_and_quant_summary(&[model], &[]);
  let is_explicit_vision = ComponentRole::from_model_type(model.model_type.as_deref())
    == ComponentRole::VisionEncoder
    || model.signatures.iter().any(|s| {
      s.signature_key.to_ascii_lowercase().contains("vision")
        || s
          .inputs
          .iter()
          .any(|p| matches!(p.name.as_str(), "images" | "pixel_values"))
    });
  let (language_model, vision_encoder) = if is_explicit_vision {
    (None, analyze_vision_encoder(model, None))
  } else {
    let lm = analyze_language_model(model, None);
    let vis = if lm.as_ref().is_none_or(|m| m.layers.is_empty()) {
      analyze_vision_encoder(model, None)
    } else {
      None
    };
    (lm, vis)
  };

  let memory_estimate = estimate_memory_footprint(
    &components,
    &quantization_summary,
    language_model.as_ref().map(|_| model),
    language_model.as_ref(),
    None,
    None,
  );

  ArchitectureReport {
    format_version: FormatVersion {
      major: 0,
      minor: 0,
      patch: 0,
    },
    file_size: 0,
    llm_metadata: None,
    tokenizer: None,
    pipeline: SystemPipeline {
      components,
      edges: Vec::new(),
    },
    unselected_variants: Vec::new(),
    language_model,
    vision_encoder,
    per_layer_embedder: None,
    quantization_summary,
    memory_estimate,
    config_reconciliation: None,
  }
}

fn find_model_by_role<'a>(models: &[&'a ModelDag], role: ComponentRole) -> Option<&'a ModelDag> {
  models
    .iter()
    .copied()
    .find(|m| ComponentRole::from_model_type(m.model_type.as_deref()) == role)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PhysicalWeightKey {
  Inline(Option<usize>, u32),
  Appended(Option<usize>, u64, u64),
  External(Option<usize>, u32, u64, u64),
}

fn physical_weight_key(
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
fn collect_quant_aux_tensors(sg: &SubgraphDag) -> HashSet<usize> {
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

fn quant_scheme_label(tensor: &TensorNode, is_quant_aux: bool) -> String {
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

fn format_tensor_quant(tensor: &TensorNode, is_quant_aux: bool) -> String {
  let scheme = quant_scheme_label(tensor, is_quant_aux);
  if scheme == "unquantized" {
    tensor.dtype.clone()
  } else {
    format!("{} {scheme}", tensor.dtype)
  }
}

fn tensor_logical_elements(tensor: &TensorNode) -> u64 {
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

fn is_parameter_tensor(tensor: &TensorNode, is_quant_aux: bool) -> bool {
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

struct ModelWeightMetrics {
  total_bytes: u64,
  total_params: u64,
  scale_bytes: u64,
  sparse_tensors: usize,
  quantized_bias_types: BTreeSet<String>,
  buckets: Vec<QuantBucket>,
}

fn summarize_model_weights(model: &ModelDag) -> ModelWeightMetrics {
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

fn build_components_and_quant_summary(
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

fn infer_pipeline_edges(models: &[&ModelDag]) -> Vec<PipelineEdge> {
  let mut edges = Vec::new();
  let lm = find_model_by_role(models, ComponentRole::LanguageModel);
  let embedder = find_model_by_role(models, ComponentRole::Embedder);
  let ple = find_model_by_role(models, ComponentRole::PerLayerEmbedder);
  let vision_enc = find_model_by_role(models, ComponentRole::VisionEncoder);
  let vision_adp = find_model_by_role(models, ComponentRole::VisionAdapter);
  let audio_front = find_model_by_role(models, ComponentRole::AudioFrontend);
  let audio_enc = find_model_by_role(models, ComponentRole::AudioEncoder);
  let audio_adp = find_model_by_role(models, ComponentRole::AudioAdapter);

  let lm_label = lm.map(component_label);
  if let (Some(emb), Some(lm_m), Some(lm_name)) = (embedder, lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(emb)
    && let Some(to_port) = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
  {
    edges.push(PipelineEdge {
      from_component: component_label(emb),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(ple_m), Some(lm_m), Some(lm_name)) = (ple, lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(ple_m)
    && let Some(to_port) = find_input_port_matching(lm_m, |n| n.contains("per_layer"))
  {
    edges.push(PipelineEdge {
      from_component: component_label(ple_m),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(venc), Some(vadp)) = (vision_enc, vision_adp)
    && let Some((from_port, dtype, shape)) = primary_output_port(venc)
    && let Some(to_port) = primary_input_port_name(vadp)
  {
    edges.push(PipelineEdge {
      from_component: component_label(venc),
      to_component: component_label(vadp),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(v_src), Some(lm_m), Some(lm_name)) =
    (vision_adp.or(vision_enc), lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(v_src)
  {
    let to_port = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
    .unwrap_or_else(|| "vision_embeddings".to_owned());
    edges.push(PipelineEdge {
      from_component: component_label(v_src),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(af), Some(ae)) = (audio_front, audio_enc)
    && let Some((from_port, dtype, shape)) = primary_output_port(af)
    && let Some(to_port) = primary_input_port_name(ae)
  {
    edges.push(PipelineEdge {
      from_component: component_label(af),
      to_component: component_label(ae),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(ae), Some(aa)) = (audio_enc, audio_adp)
    && let Some((from_port, dtype, shape)) = primary_output_port(ae)
    && let Some(to_port) = primary_input_port_name(aa)
  {
    edges.push(PipelineEdge {
      from_component: component_label(ae),
      to_component: component_label(aa),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(a_src), Some(lm_m), Some(lm_name)) =
    (audio_adp.or(audio_enc), lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(a_src)
  {
    let to_port = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
    .unwrap_or_else(|| "audio_embeddings".to_owned());
    edges.push(PipelineEdge {
      from_component: component_label(a_src),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  edges
}

fn component_label(model: &ModelDag) -> String {
  match (model.section_index, model.model_type.as_deref()) {
    (Some(idx), Some(mt)) => format!("{mt} (#{idx})"),
    (Some(idx), None) => format!("model (#{idx})"),
    (None, Some(mt)) => mt.to_owned(),
    (None, None) => "standalone".to_owned(),
  }
}

fn primary_output_port(model: &ModelDag) -> Option<(String, String, Vec<i32>)> {
  let sig = model
    .signatures
    .iter()
    .find(|s| s.signature_key.contains("decode"))
    .or_else(|| model.signatures.first())?;
  let sg = model.subgraphs.get(sig.subgraph_index)?;
  let port = sig.outputs.first()?;
  let t = sg.tensors.get(port.tensor_index)?;
  Some((port.name.clone(), t.dtype.clone(), t.shape.clone()))
}

fn primary_input_port_name(model: &ModelDag) -> Option<String> {
  let sig = model
    .signatures
    .iter()
    .find(|s| s.signature_key.contains("decode"))
    .or_else(|| model.signatures.first())?;
  sig.inputs.first().map(|p| p.name.clone())
}

fn find_input_port_matching(model: &ModelDag, pred: impl Fn(&str) -> bool) -> Option<String> {
  let sig = select_canonical_lm_signature(model)?;
  sig
    .inputs
    .iter()
    .find(|p| pred(&p.name))
    .map(|p| p.name.clone())
}

fn select_canonical_lm_signature(model: &ModelDag) -> Option<&crate::dag::SignatureInfo> {
  model
    .signatures
    .iter()
    .find(|s| s.signature_key == "decode")
    .or_else(|| {
      model
        .signatures
        .iter()
        .find(|s| s.signature_key.contains("decode"))
    })
    .or_else(|| model.signatures.first())
}

// ---------------------------------------------------------------------------
// Language Model Residual Spine Recovery
// ---------------------------------------------------------------------------

struct SpineSegment {
  input_tensor: usize,
  output_tensor: usize,
  add_op_index: usize,
  op_indices: Vec<usize>,
  op_range: (usize, usize),
}

fn analyze_language_model(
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

fn trace_residual_spine(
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

fn shape_numel(shape: &[i32]) -> u64 {
  if shape.is_empty() {
    return 0;
  }
  let mut p: u64 = 1;
  for &d in shape {
    if d <= 0 {
      return 0;
    }
    p = p.saturating_mul(d as u64);
  }
  p
}

/// Collects the exact set of operators belonging to the residual branch between `cur` and `add_op_idx`,
/// excluding shared stem precomputations (e.g. shared RoPE cos/sin tables) consumed by later layers.
fn collect_segment_ops(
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
fn find_longest_residual_seed(sg: &SubgraphDag, require_2d_or_3d: bool) -> Option<usize> {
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

fn infer_unfused_mlp_intermediate(sg: &SubgraphDag, ops: &[&OperatorNode]) -> Option<usize> {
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

fn extract_subblock_norms(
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

fn collect_projections(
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

fn compute_ops_weight_metrics(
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

// ---------------------------------------------------------------------------
// Vision Encoder & Per-Layer Embedder Recovery
// ---------------------------------------------------------------------------

fn analyze_vision_encoder(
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

fn detect_vit_norm_kind(ops: &[&OperatorNode]) -> Option<NormKind> {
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

fn infer_vit_heads(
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

fn analyze_per_layer_embedder(model: &ModelDag) -> PerLayerEmbedderArch {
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

// ---------------------------------------------------------------------------
// FlexBuffers Attribute Helpers
// ---------------------------------------------------------------------------

fn flex_map(
  opts: Option<&DecodedCustomOptions>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
  match opts? {
    DecodedCustomOptions::Flexbuffers {
      value: serde_json::Value::Object(map),
    } => Some(map),
    _ => None,
  }
}

fn attr_i64(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<i64> {
  flex_map(opts)?.get(key)?.as_i64()
}

fn attr_usize(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<usize> {
  attr_i64(opts, key).and_then(|v| usize::try_from(v).ok())
}

fn attr_f64(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<f64> {
  flex_map(opts)?.get(key)?.as_f64()
}

fn attr_bool(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<bool> {
  flex_map(opts)?.get(key)?.as_bool()
}

fn attr_string(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<String> {
  flex_map(opts)?.get(key)?.as_str().map(ToOwned::to_owned)
}

fn collect_unique_sorted(iter: impl Iterator<Item = usize>) -> Vec<usize> {
  let set: BTreeSet<usize> = iter.collect();
  set.into_iter().collect()
}

// ---------------------------------------------------------------------------
// Static On-Device Memory Footprint Estimation
// ---------------------------------------------------------------------------

fn dtype_bits(dtype: &str) -> Option<u64> {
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

fn estimate_memory_footprint(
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

fn estimate_decode_activation_peak(sg: &SubgraphDag, signature: &str) -> ActivationPeakEstimate {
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

// ---------------------------------------------------------------------------
// Unit Tests (Synthetic Gemma 4-Norm/Local-Global/KV-Shared + Qwen4 4-Stream + NPU)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
  use super::*;
  use crate::dag::{
    CompositeInfo, ExternalBufferGroupInfo, QuantizationInfo, SignatureInfo, SignaturePort,
    WeightSummary,
  };
  use crate::proto::LlmMetadataInfo;

  #[allow(clippy::too_many_arguments)]
  fn mk_tensor(
    index: usize,
    name: &str,
    dtype: &str,
    shape: Vec<i32>,
    role: TensorRole,
    state_type: Option<StateBufferType>,
    storage: TensorStorage,
    quantization: Option<QuantizationInfo>,
  ) -> TensorNode {
    TensorNode {
      index,
      name: Some(name.to_owned()),
      dtype: dtype.to_owned(),
      shape,
      shape_signature: None,
      has_rank: true,
      is_variable: false,
      is_graph_input: role == TensorRole::GraphInput || role == TensorRole::State,
      is_graph_output: role == TensorRole::GraphOutput,
      role,
      state_type,
      storage,
      quantization,
      sparsity: None,
      variant_tensors: Vec::new(),
      inline_value: None,
      producer_op: None,
      consumer_ops: Vec::new(),
    }
  }

  fn mk_op(
    index: usize,
    op_name: &str,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    composite: Option<CompositeInfo>,
    custom_code: Option<&str>,
    custom_options: Option<DecodedCustomOptions>,
  ) -> OperatorNode {
    let display_name = if let Some(c) = &composite {
      format!("STABLEHLO_COMPOSITE:{}", c.name)
    } else if let Some(cc) = custom_code {
      format!("CUSTOM:{cc}")
    } else {
      op_name.to_owned()
    };
    OperatorNode {
      index,
      opcode_index: 0,
      op_name: op_name.to_owned(),
      display_name,
      builtin_code: 0,
      custom_code: custom_code.map(ToOwned::to_owned),
      version: 1,
      inputs: inputs.into_iter().map(Some).collect(),
      outputs: outputs.into_iter().map(Some).collect(),
      intermediates: Vec::new(),
      mutating_variable_inputs: Vec::new(),
      composite,
      builtin_options_type: None,
      builtin_options: None,
      custom_options,
      subgraph_refs: Vec::new(),
    }
  }

  fn wire_producers_and_consumers(tensors: &mut [TensorNode], ops: &[OperatorNode]) {
    for op in ops {
      for &out_t in op.outputs.iter().flatten() {
        tensors[out_t].producer_op = Some(op.index);
        tensors[out_t].is_graph_input = false;
      }
      for &in_t in op.inputs.iter().flatten() {
        if !tensors[in_t].consumer_ops.contains(&op.index) {
          tensors[in_t].consumer_ops.push(op.index);
        }
      }
    }
  }

  fn comp(name: &str, attrs: serde_json::Value) -> Option<CompositeInfo> {
    Some(CompositeInfo {
      name: name.to_owned(),
      version: 1,
      decomposition_subgraph_index: None,
      attributes: Some(DecodedCustomOptions::Flexbuffers { value: attrs }),
    })
  }

  /// Synthetic Gemma 3n/4-style 3-layer decoder:
  /// - Layer 0: Local Sliding Window (512, ring buffer) + 4-Norm (Pre+Post) + GeGLU
  /// - Layer 1: Global Attention + 4-Norm + GeGLU
  /// - Layer 2: KV-Shared Attention reusing Layer 1's global KV cache + GeGLU
  #[test]
  fn recovers_gemma_local_global_kv_shared_4norm_and_geglu() {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();

    // Helper closures using explicit push.
    let mut add_t = |name: &str,
                     dtype: &str,
                     shape: Vec<i32>,
                     role: TensorRole,
                     st: Option<StateBufferType>,
                     storage: TensorStorage,
                     quant: Option<QuantizationInfo>|
     -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, quant));
      idx
    };

    let t_emb = add_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    );
    let t_pos = add_t(
      "input_pos",
      "INT32",
      vec![1],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    );
    let t_mask = add_t(
      "mask",
      "BOOL",
      vec![1, 1, 1, 8192],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    );
    let t_k0_in = add_t(
      "kv_cache_k_0",
      "FLOAT32",
      vec![1, 2, 512, 64],
      TensorRole::State,
      Some(StateBufferType::LocalKeyCache),
      TensorStorage::None,
      None,
    );
    let t_v0_in = add_t(
      "kv_cache_v_0",
      "FLOAT32",
      vec![1, 2, 64, 512],
      TensorRole::State,
      Some(StateBufferType::LocalValueCache),
      TensorStorage::None,
      None,
    );
    let t_k1_in = add_t(
      "kv_cache_k_1",
      "FLOAT32",
      vec![1, 2, 8192, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
      None,
    );
    let t_v1_in = add_t(
      "kv_cache_v_1",
      "FLOAT32",
      vec![1, 2, 64, 8192],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
      None,
    );
    let t_norm_w = add_t(
      "norm_w",
      "FLOAT32",
      vec![256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 1024,
      },
      None,
    );
    let t_q_norm = add_t(
      "q_norm",
      "FLOAT32",
      vec![64],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 256,
      },
      None,
    );
    let t_k_norm = add_t(
      "k_norm",
      "FLOAT32",
      vec![64],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 3,
        size_bytes: 256,
      },
      None,
    );

    let mut cur = t_emb;
    let mut layer1_kv_out = (0usize, 0usize);
    let mut buf_id = 10u32;

    for layer in 0..3usize {
      // Pre-Attn RMSNorm
      let t_an = add_t(
        &format!("l{layer}_an"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![cur, t_norm_w],
        vec![t_an],
        comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
        None,
        None,
      ));

      // QKV proj (INT4 blockwise 32 + F16 scale tensor)
      let t_scales = add_t(
        &format!("l{layer}_qkv_s"),
        "FLOAT16",
        vec![512, 8],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: 8192,
        },
        None,
      );
      buf_id += 1;
      let t_qkv_w = add_t(
        &format!("l{layer}_qkv_w"),
        "INT4",
        vec![512, 256],
        TensorRole::Constant,
        None,
        TensorStorage::ExternalBuffer {
          id: buf_id,
          group_index: 1,
          group_name: Some("tflite_weights".to_owned()),
          offset: u64::from(buf_id) * 65536,
          length: 65536,
          packing: None,
        },
        Some(QuantizationInfo {
          quantized_dimension: 0,
          scale_count: 0,
          zero_point_count: 0,
          min_count: 0,
          max_count: 0,
          scalar_scale: None,
          scalar_zero_point: None,
          scalar_min: None,
          scalar_max: None,
          scales: None,
          zero_points: None,
          mins: None,
          maxes: None,
          details: Some(QuantizationDetailsInfo::Blockwise {
            scales_tensor: t_scales as i32,
            zero_points_tensor: -1,
            block_size: 32,
            block_shape: Vec::new(),
          }),
        }),
      );
      buf_id += 1;

      let t_qkv = add_t(
        &format!("l{layer}_qkv"),
        "FLOAT32",
        vec![1, 1, 512],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_an, t_qkv_w],
        vec![t_qkv],
        None,
        None,
        None,
      ));

      let t_q = add_t(
        &format!("l{layer}_q"),
        "FLOAT32",
        vec![1, 4, 1, 64],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_k = add_t(
        &format!("l{layer}_k"),
        "FLOAT32",
        vec![1, 2, 1, 64],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_v = add_t(
        &format!("l{layer}_v"),
        "FLOAT32",
        vec![1, 2, 1, 64],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_qkv, t_pos, t_q_norm, t_k_norm],
        vec![t_q, t_k, t_v],
        comp(
          "odml.qkv_norm_rope",
          serde_json::json!({
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 64,
            "max_timescale": if layer == 0 { 10000.0 } else { 1000000.0 },
            "proportion": 1.0
          }),
        ),
        None,
        None,
      ));

      let (k_used, v_used) = if layer == 0 {
        let ko = add_t(
          "k0_out",
          "FLOAT32",
          vec![1, 2, 512, 64],
          TensorRole::State,
          Some(StateBufferType::LocalKeyCache),
          TensorStorage::None,
          None,
        );
        let vo = add_t(
          "v0_out",
          "FLOAT32",
          vec![1, 2, 64, 512],
          TensorRole::State,
          Some(StateBufferType::LocalValueCache),
          TensorStorage::None,
          None,
        );
        ops.push(mk_op(
          ops.len(),
          "STABLEHLO_COMPOSITE",
          vec![t_k, t_v, t_k0_in, t_v0_in],
          vec![ko, vo],
          comp(
            "odml.cache_update",
            serde_json::json!({
              "cache_size": 512,
              "head_size": 64,
              "is_ring_buffer": true,
              "kv_cache_batch_size": 2
            }),
          ),
          None,
          None,
        ));
        (ko, vo)
      } else if layer == 1 {
        let ko = add_t(
          "k1_out",
          "FLOAT32",
          vec![1, 2, 8192, 64],
          TensorRole::State,
          Some(StateBufferType::GlobalKeyCache),
          TensorStorage::None,
          None,
        );
        let vo = add_t(
          "v1_out",
          "FLOAT32",
          vec![1, 2, 64, 8192],
          TensorRole::State,
          Some(StateBufferType::GlobalValueCache),
          TensorStorage::None,
          None,
        );
        ops.push(mk_op(
          ops.len(),
          "STABLEHLO_COMPOSITE",
          vec![t_k, t_v, t_k1_in, t_v1_in],
          vec![ko, vo],
          comp(
            "odml.cache_update",
            serde_json::json!({
              "cache_size": 8192,
              "head_size": 64,
              "is_ring_buffer": false,
              "kv_cache_batch_size": 2
            }),
          ),
          None,
          None,
        ));
        layer1_kv_out = (ko, vo);
        (ko, vo)
      } else {
        // Layer 2: KV-shared directly consumes Layer 1's global KV cache without cache_update!
        layer1_kv_out
      };

      let t_sdpa = add_t(
        &format!("l{layer}_sdpa"),
        "FLOAT32",
        vec![1, 4, 1, 64],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_q, k_used, v_used, t_mask],
        vec![t_sdpa],
        comp(
          "odml.sdpa_transposed",
          serde_json::json!({"is_causal": true}),
        ),
        None,
        None,
      ));

      let t_o_w = add_t(
        &format!("l{layer}_o_w"),
        "INT8",
        vec![256, 256],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: 65536,
        },
        None,
      );
      buf_id += 1;
      let t_o = add_t(
        &format!("l{layer}_o"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_sdpa, t_o_w],
        vec![t_o],
        None,
        None,
        None,
      ));

      // Post-Attn RMSNorm (Gemma 4-Norm!)
      let t_o_post = add_t(
        &format!("l{layer}_o_post"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_o, t_norm_w],
        vec![t_o_post],
        comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
        None,
        None,
      ));

      let t_res1 = add_t(
        &format!("l{layer}_res1"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![cur, t_o_post],
        vec![t_res1],
        None,
        None,
        None,
      ));

      // Pre-FFN RMSNorm + GeGLU MLP + Post-FFN RMSNorm
      let t_fn = add_t(
        &format!("l{layer}_fn"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_res1, t_norm_w],
        vec![t_fn],
        comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
        None,
        None,
      ));
      let t_gate_w = add_t(
        &format!("l{layer}_gate_w"),
        "INT8",
        vec![1024, 256],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: 262144,
        },
        None,
      );
      buf_id += 1;
      let t_up_w = add_t(
        &format!("l{layer}_up_w"),
        "INT8",
        vec![1024, 256],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: 262144,
        },
        None,
      );
      buf_id += 1;
      let t_down_w = add_t(
        &format!("l{layer}_down_w"),
        "INT8",
        vec![256, 1024],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: 262144,
        },
        None,
      );
      buf_id += 1;

      let t_gate = add_t(
        &format!("l{layer}_gate"),
        "FLOAT32",
        vec![1, 1, 1024],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_gelu = add_t(
        &format!("l{layer}_gelu"),
        "FLOAT32",
        vec![1, 1, 1024],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_up = add_t(
        &format!("l{layer}_up"),
        "FLOAT32",
        vec![1, 1, 1024],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_act = add_t(
        &format!("l{layer}_act"),
        "FLOAT32",
        vec![1, 1, 1024],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_down = add_t(
        &format!("l{layer}_down"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_down_post = add_t(
        &format!("l{layer}_down_post"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_res2 = add_t(
        &format!("l{layer}_res2"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );

      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_fn, t_gate_w],
        vec![t_gate],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "GELU",
        vec![t_gate],
        vec![t_gelu],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_fn, t_up_w],
        vec![t_up],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "MUL",
        vec![t_gelu, t_up],
        vec![t_act],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_act, t_down_w],
        vec![t_down],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_down, t_norm_w],
        vec![t_down_post],
        comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![t_res1, t_down_post],
        vec![t_res2],
        None,
        None,
        None,
      ));
      cur = t_res2;
    }

    // Final norm + LM head
    let t_final_n = add_t(
      "final_n",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_lm_w = add_t(
      "lm_head_w",
      "INT8",
      vec![32000, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 8_192_000,
      },
      None,
    );
    let t_logits = add_t(
      "logits",
      "FLOAT32",
      vec![1, 1, 32000],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![cur, t_norm_w],
      vec![t_final_n],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_final_n, t_lm_w],
      vec![t_logits],
      None,
      None,
      None,
    ));

    wire_producers_and_consumers(&mut tensors, &ops);

    let model = ModelDag {
      section_index: Some(2),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![
          SignaturePort {
            name: "embeddings".to_owned(),
            tensor_index: t_emb,
          },
          SignaturePort {
            name: "input_pos".to_owned(),
            tensor_index: t_pos,
          },
          SignaturePort {
            name: "mask".to_owned(),
            tensor_index: t_mask,
          },
          SignaturePort {
            name: "kv_cache_k_0".to_owned(),
            tensor_index: t_k0_in,
          },
          SignaturePort {
            name: "kv_cache_v_0".to_owned(),
            tensor_index: t_v0_in,
          },
          SignaturePort {
            name: "kv_cache_k_1".to_owned(),
            tensor_index: t_k1_in,
          },
          SignaturePort {
            name: "kv_cache_v_1".to_owned(),
            tensor_index: t_v1_in,
          },
        ],
        outputs: vec![SignaturePort {
          name: "logits".to_owned(),
          tensor_index: t_logits,
        }],
      }],
      external_buffer_groups: vec![ExternalBufferGroupInfo {
        index: 1,
        name: "tflite_weights".to_owned(),
      }],
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("decode".to_owned()),
        signature_keys: vec!["decode".to_owned()],
        inputs: vec![t_emb, t_pos, t_mask, t_k0_in, t_v0_in, t_k1_in, t_v1_in],
        outputs: vec![t_logits],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    };

    let dag = ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 10_000_000,
      header_end_offset: 512,
      system_metadata: BTreeMap::new(),
      sections: Vec::new(),
      weight_sections: Vec::new(),
      llm_metadata: Some(LlmMetadataInfo {
        section_index: 0,
        model_type: Some("gemma4".to_owned()),
        multimodal: None,
        max_num_tokens: Some(8192),
        start_token: None,
        stop_tokens: Vec::new(),
        pad_token: None,
        suppress_tokens: Vec::new(),
        sampler_params: None,
        channels: Vec::new(),
        prompt_templates: None,
        jinja_prompt_template: None,
        supports_thinking: None,
        supports_function_calling: None,
        kv_cache_init_value: None,
        min_runtime_version: None,
        tool_call_config: None,
        legacy_tool_call: None,
      }),
      executor_metadata: None,
      tokenizer: None,
      sha256_checks: None,
      models: vec![model],
    };

    let report = analyze_architecture(&dag);
    let lm = report.language_model.as_ref().expect("language model");
    assert_eq!(lm.dimensions.num_layers, 3);
    assert_eq!(lm.dimensions.hidden_size, Some(256));
    assert_eq!(lm.dimensions.vocab_size, Some(32000));
    assert_eq!(lm.dimensions.attention_heads, vec![4]);
    assert_eq!(lm.dimensions.kv_heads, vec![2]);
    assert_eq!(lm.dimensions.head_dims, vec![64]);
    assert_eq!(lm.dimensions.intermediate_sizes, vec![1024]);
    assert_eq!(lm.dimensions.max_context_length, Some(8192));

    // Layer 0: Local Sliding Window + 4-Norm + GeGLU
    assert_eq!(lm.layers[0].mixer.kind, MixerKind::SlidingWindowAttention);
    assert!(lm.layers[0].mixer.qk_norm);
    assert_eq!(
      lm.layers[0]
        .mixer
        .norms
        .iter()
        .map(|n| n.placement)
        .collect::<Vec<_>>(),
      vec![NormPlacement::Pre, NormPlacement::Post]
    );
    assert_eq!(
      lm.layers[0]
        .mixer
        .kv_cache
        .as_ref()
        .and_then(|k| k.sliding_window_size),
      Some(512)
    );
    let ffn0 = lm.layers[0].ffn.as_ref().expect("ffn0");
    assert_eq!(ffn0.kind, FfnKind::GeGlu);
    assert_eq!(ffn0.intermediate_size, Some(1024));
    assert_eq!(
      ffn0.norms.iter().map(|n| n.placement).collect::<Vec<_>>(),
      vec![NormPlacement::Pre, NormPlacement::Post]
    );

    // Layer 1: Global Attention
    assert_eq!(lm.layers[1].mixer.kind, MixerKind::FullAttention);
    assert_eq!(
      lm.layers[1]
        .mixer
        .kv_cache
        .as_ref()
        .and_then(|k| k.shared_from_layer),
      None
    );

    // Layer 2: KV-Shared reusing Layer 1
    assert_eq!(lm.layers[2].mixer.kind, MixerKind::FullAttention);
    assert_eq!(
      lm.layers[2]
        .mixer
        .kv_cache
        .as_ref()
        .and_then(|k| k.shared_from_layer),
      Some(1)
    );
    assert_eq!(lm.layers[2].pattern_tag, "GQA(KVShared)+GeGLU");

    // Verify blockwise scale tensors were accounted under `quant_scale_bytes` and NOT double-counted as params.
    assert_eq!(report.quantization_summary.quant_scale_bytes, 3 * 8192);
    // Verify static on-device memory footprint on Gemma Local + Global + KV-Shared layers.
    let mem = report
      .memory_estimate
      .as_ref()
      .expect("gemma memory estimate");
    let st = mem.state_summary.as_ref().expect("gemma state summary");
    assert_eq!(st.global_kv_buffers, 2);
    assert_eq!(st.global_kv_bytes_per_token, 2 * 2 * 64 * 4);
    assert_eq!(st.swa_kv_buffers, 2);
    assert_eq!(st.swa_fixed_cap_bytes, 2 * 2 * 512 * 64 * 4);
    assert_eq!(st.kv_shared_layers, 1);
    assert!(
      mem
        .decode_activation_peak
        .as_ref()
        .is_some_and(|p| p.peak_bytes > 0)
    );
    let json = serde_json::to_string(&report).expect("serialize gemma report");
    let decoded: ArchitectureReport =
      serde_json::from_str(&json).expect("deserialize gemma report");
    assert_eq!(decoded, report);
  }

  /// Synthetic Qwen4-style multi-stream hyper-connection (4 streams) + GatedDeltaNet + MoE + PLE
  /// + QSA (with output gate) + NPU opaque dispatch fallback test.
  #[test]
  fn recovers_multistream_gdn_qsa_moe_ple_and_npu_opaque() {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    let mut add_t = |name: &str,
                     dtype: &str,
                     shape: Vec<i32>,
                     role: TensorRole,
                     st: Option<StateBufferType>,
                     storage: TensorStorage|
     -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
      idx
    };

    let t_emb = add_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_ple = add_t(
      "per_layer_embeddings",
      "FLOAT32",
      vec![1, 1, 1, 128],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_c0 = add_t(
      "kv_cache_c_0",
      "FLOAT32",
      vec![1, 3, 256],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_r0 = add_t(
      "kv_cache_r_0",
      "FLOAT32",
      vec![1, 8, 64, 64],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_ple_c = add_t(
      "kv_cache_ple_c_1_0",
      "FLOAT32",
      vec![1, 3, 512],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_k1 = add_t(
      "kv_cache_k_1",
      "FLOAT32",
      vec![1, 2, 1048588, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_v1 = add_t(
      "kv_cache_v_1",
      "FLOAT32",
      vec![1, 2, 64, 1048588],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );
    let t_idx_ring = add_t(
      "kv_cache_idx_ring_k_1",
      "FLOAT32",
      vec![1, 4, 64],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_mask = add_t(
      "mask",
      "BOOL",
      vec![1, 1, 1, 1048588],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_pos = add_t(
      "input_pos",
      "INT32",
      vec![1],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_norm_w = add_t(
      "norm_w",
      "FLOAT32",
      vec![128],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 512,
      },
    );

    // Multi-stream expansion [1, 1, 128] -> [1, 4, 128]
    let t_s0 = add_t(
      "s0",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    ops.push(mk_op(
      ops.len(),
      "CONCATENATION",
      vec![t_emb, t_emb, t_emb, t_emb],
      vec![t_s0],
      None,
      None,
      None,
    ));

    // Layer 0 Mixer: GatedDeltaNet + 4-stream bottleneck gate
    let t_hc_w = add_t(
      "hc_w",
      "INT8",
      vec![36, 512],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 18432,
      },
    );
    let t_hc_out = add_t(
      "hc_out",
      "FLOAT32",
      vec![1, 1, 36],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_hc_b = add_t(
      "hc_b",
      "FLOAT32",
      vec![1, 1, 32],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_hc_beta = add_t(
      "hc_beta",
      "FLOAT32",
      vec![1, 1, 4],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_in0 = add_t(
      "in0",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_conv_o = add_t(
      "conv_o",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_conv_s = add_t(
      "conv_s",
      "FLOAT32",
      vec![1, 3, 256],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_gdn_o = add_t(
      "gdn_o",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_gdn_scaled = add_t(
      "gdn_scaled",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_gdn_r = add_t(
      "gdn_r",
      "FLOAT32",
      vec![1, 8, 64, 64],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_s1 = add_t(
      "s1",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_s0, t_norm_w],
      vec![t_in0],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_in0, t_hc_w],
      vec![t_hc_out],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "SLICE",
      vec![t_hc_out],
      vec![t_hc_b],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "SLICE",
      vec![t_hc_out],
      vec![t_hc_beta],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_in0, t_c0, t_hc_b],
      vec![t_conv_o, t_conv_s],
      comp(
        "odml.short_conv_step",
        serde_json::json!({"conv_L_cache": 4, "use_silu": true}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_conv_o, t_r0],
      vec![t_gdn_o, t_gdn_r],
      comp(
        "odml.gated_delta_block",
        serde_json::json!({"output_gate_type": "sigmoid"}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "MUL",
      vec![t_gdn_o, t_hc_beta],
      vec![t_gdn_scaled],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_s0, t_gdn_scaled],
      vec![t_s1],
      None,
      None,
      None,
    ));

    // Layer 0 FFN: MoE + scalar-sigmoid-gated Shared SwiGLU Expert
    let t_sw = add_t(
      "sw",
      "FLOAT32",
      vec![1, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_moe_o = add_t(
      "moe_o",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_gate_sig = add_t(
      "gate_sig",
      "FLOAT32",
      vec![1, 1],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_sw_gated = add_t(
      "sw_gated",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_moe_sum = add_t(
      "moe_sum",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_s2 = add_t(
      "s2",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_s1],
      vec![t_sw],
      comp("odml.swiglu", serde_json::json!({"gate_size": 64})),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "CUSTOM",
      vec![t_s1],
      vec![t_moe_o],
      None,
      Some("moe"),
      Some(DecodedCustomOptions::Flexbuffers {
        value: serde_json::json!({
          "activation": "silu",
          "hidden_dim": 64,
          "model_dim": 128,
          "num_active_experts": 8,
          "num_experts": 256,
          "renormalized_top_weights": true,
          "weight_type": "int4"
        }),
      }),
    ));
    ops.push(mk_op(
      ops.len(),
      "LOGISTIC",
      vec![t_s1],
      vec![t_gate_sig],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "MUL",
      vec![t_sw, t_gate_sig],
      vec![t_sw_gated],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_moe_o, t_sw_gated],
      vec![t_moe_sum],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_s1, t_moe_sum],
      vec![t_s2],
      None,
      None,
      None,
    ));

    // Inter-layer PLE injection via 1-hop reshape + short_conv_step
    let t_s2_flat = add_t(
      "s2_flat",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_ple_conv = add_t(
      "ple_conv",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_ple_cs = add_t(
      "ple_cs",
      "FLOAT32",
      vec![1, 3, 512],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_s3_flat = add_t(
      "s3_flat",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_s3 = add_t(
      "s3",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "RESHAPE",
      vec![t_s2],
      vec![t_s2_flat],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_ple, t_ple_c],
      vec![t_ple_conv, t_ple_cs],
      comp(
        "odml.short_conv_step",
        serde_json::json!({"conv_L_cache": 4}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_s2_flat, t_ple_conv],
      vec![t_s3_flat],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "RESHAPE",
      vec![t_s3_flat],
      vec![t_s3],
      None,
      None,
      None,
    ));

    // Layer 1 Mixer: QSA Sparse Attention with sigmoid output gate
    let t_idx_q = add_t(
      "idx_q",
      "FLOAT32",
      vec![1, 1, 4, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_idx_o = add_t(
      "idx_o",
      "INT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_q1 = add_t(
      "q1",
      "FLOAT32",
      vec![1, 16, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_k1_new = add_t(
      "k1_new",
      "FLOAT32",
      vec![1, 2, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_v1_new = add_t(
      "v1_new",
      "FLOAT32",
      vec![1, 2, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_k1_o = add_t(
      "k1_o",
      "FLOAT32",
      vec![1, 2, 1048588, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_v1_o = add_t(
      "v1_o",
      "FLOAT32",
      vec![1, 2, 64, 1048588],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );
    let t_qsa_o = add_t(
      "qsa_o",
      "FLOAT32",
      vec![1, 1, 16, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_og = add_t(
      "og",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_og_mul = add_t(
      "og_mul",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_ow = add_t(
      "ow",
      "INT8",
      vec![128, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 3,
        size_bytes: 131072,
      },
    );
    let t_o_out = add_t(
      "o_out",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_s4 = add_t(
      "s4",
      "FLOAT32",
      vec![1, 4, 128],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "RESHAPE",
      vec![t_s3],
      vec![t_idx_q],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_idx_q, t_idx_ring],
      vec![t_idx_o],
      comp(
        "odml.qsa_indexer_update",
        serde_json::json!({"block_topk": 512, "compress_ratio": 4, "scale": 0.088}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_s3, t_pos, t_norm_w, t_norm_w],
      vec![t_q1, t_k1_new, t_v1_new],
      comp(
        "odml.qkv_norm_rope",
        serde_json::json!({"num_heads": 16, "num_kv_heads": 2, "head_dim": 64, "proportion": 0.25}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_k1_new, t_v1_new, t_k1, t_v1],
      vec![t_k1_o, t_v1_o],
      comp(
        "odml.cache_update",
        serde_json::json!({"cache_size": 1048588, "head_size": 64, "is_ring_buffer": false}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_q1, t_k1_o, t_v1_o, t_idx_o, t_mask],
      vec![t_qsa_o],
      comp(
        "odml.sparse_sdpa_transposed",
        serde_json::json!({"block_topk": 512, "compress_ratio": 4}),
      ),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "LOGISTIC",
      vec![t_s3],
      vec![t_og],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "MUL",
      vec![t_qsa_o, t_og],
      vec![t_og_mul],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_og_mul, t_ow],
      vec![t_o_out],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_s3, t_o_out],
      vec![t_s4],
      None,
      None,
      None,
    ));

    wire_producers_and_consumers(&mut tensors, &ops);

    let model = ModelDag {
      section_index: Some(3),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![
          SignaturePort {
            name: "embeddings".to_owned(),
            tensor_index: t_emb,
          },
          SignaturePort {
            name: "per_layer_embeddings".to_owned(),
            tensor_index: t_ple,
          },
          SignaturePort {
            name: "input_pos".to_owned(),
            tensor_index: t_pos,
          },
          SignaturePort {
            name: "mask".to_owned(),
            tensor_index: t_mask,
          },
        ],
        outputs: Vec::new(),
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("decode".to_owned()),
        signature_keys: vec!["decode".to_owned()],
        inputs: vec![t_emb, t_ple, t_pos, t_mask],
        outputs: Vec::new(),
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    };

    let report = analyze_standalone_model(&model);
    let lm = report.language_model.as_ref().expect("lm");
    assert_eq!(
      lm.residual_stream.kind,
      ResidualStreamKind::MultiStreamHyperConnection
    );
    assert_eq!(lm.residual_stream.num_streams, 4);
    assert_eq!(lm.residual_stream.bottleneck_dim, Some(32));
    assert!(lm.residual_stream.uses_stream_write_scaling);
    assert_eq!(lm.dimensions.num_layers, 2);
    assert_eq!(lm.layers[0].mixer.kind, MixerKind::GatedDeltaNet);
    assert_eq!(
      lm.layers[0]
        .post_layer_injections
        .iter()
        .filter(|i| i.kind == InterLayerKind::PleInjection)
        .count(),
      1
    );
    assert_eq!(lm.layers[0].ffn.as_ref().expect("moe").kind, FfnKind::MoE);
    let moe = lm.layers[0]
      .ffn
      .as_ref()
      .expect("moe")
      .moe
      .as_ref()
      .expect("moe info");
    assert_eq!(moe.num_experts, Some(256));
    assert_eq!(moe.num_active_experts, Some(8));
    assert!(
      moe
        .shared_expert
        .as_ref()
        .expect("shared")
        .has_scalar_sigmoid_gate
    );
    assert_eq!(lm.layers[1].mixer.kind, MixerKind::SparseAttention);
    assert!(lm.layers[1].mixer.output_gate);
    assert_eq!(
      lm.layers[1]
        .mixer
        .sparse_indexer
        .as_ref()
        .and_then(|i| i.block_topk),
      Some(512)
    );
    let json = serde_json::to_string(&report).expect("serialize multistream report");
    let decoded: ArchitectureReport =
      serde_json::from_str(&json).expect("deserialize multistream report");
    assert_eq!(decoded, report);
  }

  /// Helper to build a synthetic 2-layer Vision Transformer `ModelDag` for testing
  /// `analyze_vision_encoder`, `gelu(approx)`/`gelu(exact)`, 2D RoPE, and pipeline edges.
  fn build_synthetic_vit_model(section_index: Option<usize>, gelu_approx: bool) -> ModelDag {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    let mut add_t = |name: &str,
                     dtype: &str,
                     shape: Vec<i32>,
                     role: TensorRole,
                     storage: TensorStorage|
     -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };

    let t_img0 = add_t(
      "images",
      "FLOAT32",
      vec![1, 16, 768],
      TensorRole::GraphInput,
      TensorStorage::None,
    );
    let t_img1 = add_t(
      "images_t1",
      "FLOAT32",
      vec![1, 16, 768],
      TensorRole::GraphInput,
      TensorStorage::None,
    );
    let t_pos = add_t(
      "positions_xy",
      "INT32",
      vec![1, 16, 2],
      TensorRole::GraphInput,
      TensorStorage::None,
    );
    let t_cos = add_t(
      "rope_cos",
      "FLOAT32",
      vec![1, 16, 64],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_sin = add_t(
      "rope_sin",
      "FLOAT32",
      vec![1, 16, 64],
      TensorRole::Activation,
      TensorStorage::None,
    );
    ops.push(mk_op(
      ops.len(),
      "COS",
      vec![t_pos],
      vec![t_cos],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "SIN",
      vec![t_pos],
      vec![t_sin],
      None,
      None,
      None,
    ));

    // Patch projection stem -> [1, 16, 256] residual spine seed.
    let w_patch = add_t(
      "patch_w",
      "FLOAT32",
      vec![256, 768],
      TensorRole::Constant,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 256 * 768 * 4,
      },
    );
    let mut cur = add_t(
      "patch_emb",
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_img0, w_patch],
      vec![cur],
      None,
      None,
      None,
    ));

    let mut next_buf = 2u32;
    for l in 0..2usize {
      // Attention residual segment: LayerNorm (MEAN+SUB+RSQRT) + RESHAPE [1,16,4,64] + BMM + SOFTMAX + ADD.
      let t_mean = add_t(
        &format!("l{l}_mean"),
        "FLOAT32",
        vec![1, 16, 1],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_sub = add_t(
        &format!("l{l}_sub"),
        "FLOAT32",
        vec![1, 16, 256],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_rsqrt = add_t(
        &format!("l{l}_rsqrt"),
        "FLOAT32",
        vec![1, 16, 256],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_heads = add_t(
        &format!("l{l}_q"),
        "FLOAT32",
        vec![1, 16, 4, 64],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_bmm = add_t(
        &format!("l{l}_bmm"),
        "FLOAT32",
        vec![1, 4, 16, 16],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_sm = add_t(
        &format!("l{l}_sm"),
        "FLOAT32",
        vec![1, 4, 16, 16],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_attn_out = add_t(
        &format!("l{l}_attn_out"),
        "FLOAT32",
        vec![1, 16, 256],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_after_attn = add_t(
        &format!("l{l}_res1"),
        "FLOAT32",
        vec![1, 16, 256],
        TensorRole::Activation,
        TensorStorage::None,
      );

      ops.push(mk_op(
        ops.len(),
        "MEAN",
        vec![cur],
        vec![t_mean],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "SUB",
        vec![cur, t_mean],
        vec![t_sub],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "RSQRT",
        vec![t_sub],
        vec![t_rsqrt],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "RESHAPE",
        vec![t_rsqrt],
        vec![t_heads],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "BATCH_MATMUL",
        vec![t_heads, t_cos],
        vec![t_bmm],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "SOFTMAX",
        vec![t_bmm],
        vec![t_sm],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "RESHAPE",
        vec![t_sm],
        vec![t_attn_out],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![cur, t_attn_out],
        vec![t_after_attn],
        None,
        None,
        None,
      ));

      // MLP residual segment: FC(up) + GELU(approximate=gelu_approx) + FC(down [256, 1024]) + ADD.
      let w_up = add_t(
        &format!("l{l}_up_w"),
        "FLOAT32",
        vec![1024, 256],
        TensorRole::Constant,
        TensorStorage::Inline {
          buffer_index: next_buf,
          size_bytes: 1024 * 256 * 4,
        },
      );
      next_buf += 1;
      let w_down = add_t(
        &format!("l{l}_down_w"),
        "FLOAT32",
        vec![256, 1024],
        TensorRole::Constant,
        TensorStorage::Inline {
          buffer_index: next_buf,
          size_bytes: 256 * 1024 * 4,
        },
      );
      next_buf += 1;
      let t_up = add_t(
        &format!("l{l}_up"),
        "FLOAT32",
        vec![1, 16, 1024],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_act = add_t(
        &format!("l{l}_gelu"),
        "FLOAT32",
        vec![1, 16, 1024],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_down = add_t(
        &format!("l{l}_down"),
        "FLOAT32",
        vec![1, 16, 256],
        TensorRole::Activation,
        TensorStorage::None,
      );
      let t_after_mlp = add_t(
        &format!("l{l}_res2"),
        "FLOAT32",
        vec![1, 16, 256],
        if l == 1 {
          TensorRole::GraphOutput
        } else {
          TensorRole::Activation
        },
        TensorStorage::None,
      );

      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_after_attn, w_up],
        vec![t_up],
        None,
        None,
        None,
      ));
      let mut gelu_op = mk_op(ops.len(), "GELU", vec![t_up], vec![t_act], None, None, None);
      gelu_op.builtin_options_type = Some("GeluOptions".to_owned());
      gelu_op.builtin_options = Some(serde_json::json!({"approximate": gelu_approx}));
      ops.push(gelu_op);
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_act, w_down],
        vec![t_down],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![t_after_attn, t_down],
        vec![t_after_mlp],
        None,
        None,
        None,
      ));
      cur = t_after_mlp;
    }

    wire_producers_and_consumers(&mut tensors, &ops);
    ModelDag {
      section_index,
      model_type: section_index.map(|_| "tf_lite_vision_encoder".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "vision_768".to_owned(),
        subgraph_index: 0,
        inputs: vec![
          SignaturePort {
            name: "images".to_owned(),
            tensor_index: t_img0,
          },
          SignaturePort {
            name: "images_t1".to_owned(),
            tensor_index: t_img1,
          },
          SignaturePort {
            name: "positions_xy".to_owned(),
            tensor_index: t_pos,
          },
        ],
        outputs: vec![SignaturePort {
          name: "features".to_owned(),
          tensor_index: cur,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("vision_768".to_owned()),
        signature_keys: vec!["vision_768".to_owned()],
        inputs: vec![t_img0, t_img1, t_pos],
        outputs: vec![cur],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    }
  }

  /// Multi-component container regression test covering:
  /// - Unfused `odml.runtime_bmm` GQA + 1-hop `RESHAPE` `attention_scale` (Nanbeige4.1-3B pattern)
  /// - Unfused GELU FFN with `gelu_approximate = Some(false)`
  /// - 2-layer Vision Encoder (`analyze_vision_encoder` + `gelu(approx)` + 2D RoPE + LayerNorm)
  /// - Per-Layer Embedder (`analyze_per_layer_embedder` with 3-gram window + 2 lookups)
  /// - Cross-component `infer_pipeline_edges` across Embedder, PLE, VisionEncoder, VisionAdapter, LM
  #[test]
  fn recovers_vision_encoder_ple_pipeline_edges_and_unfused_bmm_attention_scale() {
    // 1) Primary Language Model with unfused `odml.runtime_bmm` + 1-hop RESHAPE attention_scale + GELU(exact) FFN.
    let mut lm_tensors = Vec::new();
    let mut lm_ops = Vec::new();
    let mut add_lm_t = |name: &str,
                        dtype: &str,
                        shape: Vec<i32>,
                        role: TensorRole,
                        st: Option<StateBufferType>,
                        storage: TensorStorage|
     -> usize {
      let idx = lm_tensors.len();
      lm_tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
      idx
    };

    let t_emb = add_lm_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_ple_in = add_lm_t(
      "per_layer_embeddings",
      "FLOAT32",
      vec![1, 1, 1, 256],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_k_in = add_lm_t(
      "kv_cache_k_0",
      "FLOAT32",
      vec![1, 2, 4096, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_v_in = add_lm_t(
      "kv_cache_v_0",
      "FLOAT32",
      vec![1, 2, 64, 4096],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );

    let t_scale = add_lm_t(
      "attn_scale",
      "FLOAT32",
      vec![],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 4,
      },
    );

    let t_norm1 = add_lm_t(
      "l0_norm1",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let w_q = add_lm_t(
      "l0_wq",
      "FLOAT32",
      vec![256, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 256 * 256 * 4,
      },
    );
    let w_k = add_lm_t(
      "l0_wk",
      "FLOAT32",
      vec![128, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 3,
        size_bytes: 128 * 256 * 4,
      },
    );
    let w_v = add_lm_t(
      "l0_wv",
      "FLOAT32",
      vec![128, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 4,
        size_bytes: 128 * 256 * 4,
      },
    );
    let w_o = add_lm_t(
      "l0_wo",
      "FLOAT32",
      vec![256, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 5,
        size_bytes: 256 * 256 * 4,
      },
    );
    let t_q = add_lm_t(
      "l0_q",
      "FLOAT32",
      vec![1, 1, 4, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_k = add_lm_t(
      "l0_k",
      "FLOAT32",
      vec![1, 1, 2, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_v = add_lm_t(
      "l0_v",
      "FLOAT32",
      vec![1, 1, 2, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_k_upd = add_lm_t(
      "kv_cache_k_0_out",
      "FLOAT32",
      vec![1, 2, 4096, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_v_upd = add_lm_t(
      "kv_cache_v_0_out",
      "FLOAT32",
      vec![1, 2, 64, 4096],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );
    let t_q_scaled = add_lm_t(
      "l0_q_scaled",
      "FLOAT32",
      vec![1, 1, 4, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_q_reshaped = add_lm_t(
      "l0_q_reshaped",
      "FLOAT32",
      vec![1, 4, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_scores = add_lm_t(
      "l0_scores",
      "FLOAT32",
      vec![1, 4, 1, 4096],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_probs = add_lm_t(
      "l0_probs",
      "FLOAT32",
      vec![1, 4, 1, 4096],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_ctx = add_lm_t(
      "l0_ctx",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_o = add_lm_t(
      "l0_o",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_res1 = add_lm_t(
      "l0_res1",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );

    lm_ops.push(mk_op(
      lm_ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_emb],
      vec![t_norm1],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-5})),
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_norm1, w_q],
      vec![t_q],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_norm1, w_k],
      vec![t_k],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_norm1, w_v],
      vec![t_v],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_k_in, t_v_in, t_k, t_v],
      vec![t_k_upd, t_v_upd],
      comp(
        "odml.cache_update",
        serde_json::json!({"cache_size": 4096, "head_size": 64, "kv_cache_batch_size": 2}),
      ),
      None,
      None,
    ));
    // Unfused attention scaling: MUL(q, 0.08838835) -> RESHAPE -> odml.runtime_bmm!
    lm_ops.push(mk_op(
      lm_ops.len(),
      "MUL",
      vec![t_q, t_scale],
      vec![t_q_scaled],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "RESHAPE",
      vec![t_q_scaled],
      vec![t_q_reshaped],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_q_reshaped, t_k_upd],
      vec![t_scores],
      comp(
        "odml.runtime_bmm",
        serde_json::json!({"is_global": true, "rhs_cache_update": true}),
      ),
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "SOFTMAX",
      vec![t_scores],
      vec![t_probs],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_probs, t_v_upd],
      vec![t_ctx],
      comp("odml.runtime_bmm", serde_json::json!({"is_global": true})),
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_ctx, w_o],
      vec![t_o],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "ADD",
      vec![t_emb, t_o],
      vec![t_res1],
      None,
      None,
      None,
    ));

    // Unfused GELU(exact) FFN residual segment.
    let t_norm2 = add_lm_t(
      "l0_norm2",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let w_up = add_lm_t(
      "l0_up",
      "FLOAT32",
      vec![1024, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 6,
        size_bytes: 1024 * 256 * 4,
      },
    );
    let w_down = add_lm_t(
      "l0_down",
      "FLOAT32",
      vec![256, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 7,
        size_bytes: 256 * 1024 * 4,
      },
    );
    let t_up = add_lm_t(
      "l0_up_out",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_gelu = add_lm_t(
      "l0_gelu_out",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_down = add_lm_t(
      "l0_down_out",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
    );
    let t_res2 = add_lm_t(
      "l0_res2",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
    );

    lm_ops.push(mk_op(
      lm_ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_res1],
      vec![t_norm2],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-5})),
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_norm2, w_up],
      vec![t_up],
      None,
      None,
      None,
    ));
    let mut ffn_gelu = mk_op(
      lm_ops.len(),
      "GELU",
      vec![t_up],
      vec![t_gelu],
      None,
      None,
      None,
    );
    ffn_gelu.builtin_options_type = Some("GeluOptions".to_owned());
    ffn_gelu.builtin_options = Some(serde_json::json!({"approximate": false}));
    lm_ops.push(ffn_gelu);
    lm_ops.push(mk_op(
      lm_ops.len(),
      "FULLY_CONNECTED",
      vec![t_gelu, w_down],
      vec![t_down],
      None,
      None,
      None,
    ));
    lm_ops.push(mk_op(
      lm_ops.len(),
      "ADD",
      vec![t_res1, t_down],
      vec![t_res2],
      None,
      None,
      None,
    ));

    lm_tensors[t_scale].inline_value = Some(SmallConstantValue::Float32(vec![0.088_388_35]));
    wire_producers_and_consumers(&mut lm_tensors, &lm_ops);
    let lm_model = ModelDag {
      section_index: Some(3),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![
          SignaturePort {
            name: "embeddings".to_owned(),
            tensor_index: t_emb,
          },
          SignaturePort {
            name: "per_layer_embeddings".to_owned(),
            tensor_index: t_ple_in,
          },
          SignaturePort {
            name: "kv_cache_k_0".to_owned(),
            tensor_index: t_k_in,
          },
          SignaturePort {
            name: "kv_cache_v_0".to_owned(),
            tensor_index: t_v_in,
          },
        ],
        outputs: vec![SignaturePort {
          name: "hidden".to_owned(),
          tensor_index: t_res2,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("decode".to_owned()),
        signature_keys: vec!["decode".to_owned()],
        inputs: vec![t_emb, t_ple_in, t_k_in, t_v_in],
        outputs: vec![t_res2],
        tensors: lm_tensors,
        operators: lm_ops,
        edges: Vec::new(),
      }],
    };

    // 2) External Embedder (`tf_lite_embedder`).
    let emb_model = ModelDag {
      section_index: Some(4),
      model_type: Some("tf_lite_embedder".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "embedder".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "token_ids".to_owned(),
          tensor_index: 0,
        }],
        outputs: vec![SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: 1,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("embedder".to_owned()),
        signature_keys: vec!["embedder".to_owned()],
        inputs: vec![0],
        outputs: vec![1],
        tensors: vec![
          mk_tensor(
            0,
            "token_ids",
            "INT32",
            vec![1, 1],
            TensorRole::GraphInput,
            None,
            TensorStorage::None,
            None,
          ),
          mk_tensor(
            1,
            "embeddings",
            "FLOAT32",
            vec![1, 1, 256],
            TensorRole::GraphOutput,
            None,
            TensorStorage::None,
            None,
          ),
        ],
        operators: Vec::new(),
        edges: Vec::new(),
      }],
    };

    // 3) Per-Layer Embedder (`tf_lite_per_layer_embedder`) with 3-gram window + 2 lookup ops.
    let ple_tensors = vec![
      mk_tensor(
        0,
        "ngram_ids",
        "INT32",
        vec![1, 1, 3],
        TensorRole::GraphInput,
        None,
        TensorStorage::None,
        None,
      ),
      mk_tensor(
        1,
        "ple_tbl0",
        "INT8",
        vec![1024, 256],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: 1,
          size_bytes: 1024 * 256,
        },
        None,
      ),
      mk_tensor(
        2,
        "ple_tbl1",
        "INT8",
        vec![1024, 256],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: 2,
          size_bytes: 1024 * 256,
        },
        None,
      ),
      mk_tensor(
        3,
        "ple_out0",
        "FLOAT32",
        vec![1, 1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      ),
      mk_tensor(
        4,
        "embeddings",
        "FLOAT32",
        vec![1, 1, 1, 256],
        TensorRole::GraphOutput,
        None,
        TensorStorage::None,
        None,
      ),
    ];
    let ple_ops = vec![
      mk_op(0, "EMBEDDING_LOOKUP", vec![0, 1], vec![3], None, None, None),
      mk_op(1, "GATHER", vec![2, 0], vec![4], None, None, None),
    ];
    let ple_model = ModelDag {
      section_index: Some(5),
      model_type: Some("tf_lite_per_layer_embedder".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "per_layer_embedder".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "ngram_ids".to_owned(),
          tensor_index: 0,
        }],
        outputs: vec![SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: 4,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("per_layer_embedder".to_owned()),
        signature_keys: vec!["per_layer_embedder".to_owned()],
        inputs: vec![0],
        outputs: vec![4],
        tensors: ple_tensors,
        operators: ple_ops,
        edges: Vec::new(),
      }],
    };

    // 4) Vision Encoder (`tf_lite_vision_encoder`) + 5) Vision Adapter (`tf_lite_vision_adapter`).
    let vit_model = build_synthetic_vit_model(Some(6), true);
    let adapter_model = ModelDag {
      section_index: Some(7),
      model_type: Some("tf_lite_vision_adapter".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "vision_adapter".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "soft_tokens".to_owned(),
          tensor_index: 0,
        }],
        outputs: vec![SignaturePort {
          name: "mm_embedding".to_owned(),
          tensor_index: 1,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("vision_adapter".to_owned()),
        signature_keys: vec!["vision_adapter".to_owned()],
        inputs: vec![0],
        outputs: vec![1],
        tensors: vec![
          mk_tensor(
            0,
            "soft_tokens",
            "FLOAT32",
            vec![1, 16, 256],
            TensorRole::GraphInput,
            None,
            TensorStorage::None,
            None,
          ),
          mk_tensor(
            1,
            "mm_embedding",
            "FLOAT32",
            vec![1, 16, 256],
            TensorRole::GraphOutput,
            None,
            TensorStorage::None,
            None,
          ),
        ],
        operators: Vec::new(),
        edges: Vec::new(),
      }],
    };

    let dag = ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 100_000,
      header_end_offset: 512,
      system_metadata: BTreeMap::new(),
      sections: Vec::new(),
      weight_sections: Vec::new(),
      llm_metadata: None,
      executor_metadata: None,
      tokenizer: None,
      sha256_checks: None,
      models: vec![lm_model, emb_model, ple_model, vit_model, adapter_model],
    };

    let report = analyze_architecture(&dag);

    // Verify 4 cross-component pipeline edges inferred accurately.
    assert_eq!(report.pipeline.edges.len(), 4);
    let edge_pairs: Vec<(&str, &str)> = report
      .pipeline
      .edges
      .iter()
      .map(|e| (e.from_port.as_str(), e.to_port.as_str()))
      .collect();
    assert!(edge_pairs.contains(&("embeddings", "embeddings")));
    assert!(edge_pairs.contains(&("embeddings", "per_layer_embeddings")));
    assert!(edge_pairs.contains(&("features", "soft_tokens")));
    assert!(edge_pairs.contains(&("mm_embedding", "embeddings")));

    // Verify unfused `odml.runtime_bmm` + 1-hop RESHAPE attention_scale + GELU(exact) FFN.
    let lm = report.language_model.expect("language model");
    assert_eq!(lm.dimensions.num_layers, 1);
    let scale = lm.layers[0]
      .mixer
      .attention_scale
      .expect("1-hop RESHAPE attention_scale into odml.runtime_bmm");
    assert!((scale - 0.088_388_35).abs() < 1e-6);
    assert_eq!(
      lm.layers[0].ffn.as_ref().and_then(|f| f.gelu_approximate),
      Some(false)
    );

    // Verify Per-Layer Embedder recovery.
    let ple = report.per_layer_embedder.expect("per_layer_embedder");
    assert_eq!(ple.section_index, Some(5));
    assert_eq!(ple.ngram_window, Some(3));
    assert_eq!(ple.num_lookup_tables, 2);
    assert_eq!(ple.output_shape, Some(vec![1, 1, 1, 256]));

    // Verify Vision Encoder recovery with adapter linkage.
    let vis = report.vision_encoder.expect("vision_encoder");
    assert_eq!(vis.section_index, Some(6));
    assert_eq!(vis.num_layers, 2);
    assert_eq!(vis.hidden_size, Some(256));
    assert_eq!(vis.num_heads, Some(4));
    assert_eq!(vis.head_dim, Some(64));
    assert_eq!(vis.mlp_dim, Some(1024));
    assert_eq!(vis.mlp_activation.as_deref(), Some("gelu(approx)"));
    assert_eq!(vis.norm_kind, Some(NormKind::LayerNorm));
    assert!(vis.has_2d_rope);
    assert_eq!(vis.patch_count, Some(16));
    assert_eq!(vis.input_shapes.len(), 3);
    assert_eq!(vis.adapter_section_index, Some(7));
    assert_eq!(vis.adapter_output_shape, Some(vec![1, 16, 256]));

    // Verify standalone Vision Encoder fallback with exact GELU.
    let standalone_vit = build_synthetic_vit_model(None, false);
    let standalone_report = analyze_standalone_model(&standalone_vit);
    let s_vis = standalone_report
      .vision_encoder
      .as_ref()
      .expect("standalone vision encoder");
    assert_eq!(s_vis.num_layers, 2);
    assert_eq!(s_vis.mlp_activation.as_deref(), Some("gelu(exact)"));
    let json = serde_json::to_string(&standalone_report).expect("serialize vit report");
    let decoded: ArchitectureReport = serde_json::from_str(&json).expect("deserialize vit report");
    assert_eq!(decoded, standalone_report);
  }

  fn build_minimal_lm_variant(
    section_index: usize,
    backend: Option<&str>,
    hidden: i32,
  ) -> ModelDag {
    let mut tensors = Vec::new();
    let mut add_t =
      |name: &str, dtype: &str, shape: Vec<i32>, role: TensorRole, storage: TensorStorage| {
        let idx = tensors.len();
        tensors.push(mk_tensor(
          idx, name, dtype, shape, role, None, storage, None,
        ));
        idx
      };
    let t_in = add_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, hidden],
      TensorRole::GraphInput,
      TensorStorage::None,
    );
    let t_out = add_t(
      "logits",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::GraphOutput,
      TensorStorage::None,
    );
    let w_head = add_t(
      "lm_head",
      "FLOAT32",
      vec![1024, hidden],
      TensorRole::Constant,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: (1024 * hidden * 4) as u64,
      },
    );
    let ops = vec![mk_op(
      0,
      "FULLY_CONNECTED",
      vec![t_in, w_head],
      vec![t_out],
      None,
      None,
      None,
    )];
    wire_producers_and_consumers(&mut tensors, &ops);
    ModelDag {
      section_index: Some(section_index),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: backend.map(str::to_owned),
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: crate::dag::WeightSummary::default(),
      external_buffer_groups: Vec::new(),
      signatures: vec![crate::dag::SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![crate::dag::SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: t_in,
        }],
        outputs: vec![crate::dag::SignaturePort {
          name: "logits".to_owned(),
          tensor_index: t_out,
        }],
      }],
      subgraph_call_edges: Vec::new(),
      state_feedback_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("decode".to_owned()),
        signature_keys: vec!["decode".to_owned()],
        inputs: vec![t_in],
        outputs: vec![t_out],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    }
  }

  #[test]
  fn selects_multi_backend_variants_and_surfaces_unselected_sections() {
    let lm_gpu = build_minimal_lm_variant(2, Some("gpu"), 256);
    let lm_npu = build_minimal_lm_variant(3, Some("npu"), 512);
    let shared_embedder = ModelDag {
      section_index: Some(4),
      model_type: Some("tf_lite_embedder".to_owned()),
      backend_constraint: None,
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: crate::dag::WeightSummary::default(),
      external_buffer_groups: Vec::new(),
      signatures: vec![crate::dag::SignatureInfo {
        signature_key: "embedder".to_owned(),
        subgraph_index: 0,
        inputs: Vec::new(),
        outputs: vec![crate::dag::SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: 0,
        }],
      }],
      subgraph_call_edges: Vec::new(),
      state_feedback_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("embedder".to_owned()),
        signature_keys: vec!["embedder".to_owned()],
        inputs: Vec::new(),
        outputs: vec![0],
        tensors: vec![mk_tensor(
          0,
          "embeddings",
          "FLOAT32",
          vec![1, 1, 512],
          TensorRole::GraphOutput,
          None,
          TensorStorage::None,
          None,
        )],
        operators: Vec::new(),
        edges: Vec::new(),
      }],
    };
    let mut vit_gpu = build_synthetic_vit_model(Some(5), true);
    vit_gpu.backend_constraint = Some("gpu".to_owned());

    let mk_sec_info = |idx: usize, mt: &str, backend: Option<&str>| SectionInfo {
      index: idx,
      data_type: SectionDataType::TFLiteModel,
      data_type_code: 3,
      begin_offset: 0,
      end_offset: 64,
      size_bytes: 64,
      model_type: Some(mt.to_owned()),
      backend_constraint: backend.map(str::to_owned),
      sha256: None,
      attributes: BTreeMap::new(),
    };
    let sections = vec![
      mk_sec_info(2, "tf_lite_prefill_decode", Some("gpu")),
      mk_sec_info(3, "tf_lite_prefill_decode", Some("npu")),
      mk_sec_info(4, "tf_lite_embedder", None),
      mk_sec_info(5, "tf_lite_vision_encoder", Some("gpu")),
    ];

    let dag = ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 200_000,
      header_end_offset: 512,
      system_metadata: BTreeMap::new(),
      sections: sections.clone(),
      weight_sections: Vec::new(),
      llm_metadata: None,
      executor_metadata: None,
      tokenizer: None,
      sha256_checks: None,
      models: vec![lm_gpu, lm_npu.clone(), shared_embedder, vit_gpu],
    };

    // 1. Default analysis keeps all container components, picks #2 (gpu) for LM,
    // and surfaces #3 (npu) in unselected_variants instead of silently dropping it.
    let default_report = analyze_architecture(&dag);
    assert_eq!(default_report.pipeline.components.len(), 4);
    assert_eq!(
      default_report
        .language_model
        .as_ref()
        .and_then(|lm| lm.section_index),
      Some(2)
    );
    assert_eq!(default_report.unselected_variants.len(), 1);
    assert_eq!(default_report.unselected_variants[0].section_index, Some(3));
    assert_eq!(
      default_report.unselected_variants[0]
        .backend_constraint
        .as_deref(),
      Some("npu")
    );

    // 2. --backend NPU (case-insensitive) selects #3 (npu) + shared #4 (embedder),
    // excludes GPU-only #2 (LM) and #5 (ViT), and records both in unselected_variants.
    let npu_report = analyze_architecture_with_options(
      &dag,
      &ArchOptions {
        section_index: None,
        backend: Some("NPU".to_owned()),
      },
    )
    .expect("npu selection");
    assert_eq!(npu_report.pipeline.components.len(), 2);
    assert_eq!(
      npu_report
        .language_model
        .as_ref()
        .and_then(|lm| lm.section_index),
      Some(3)
    );
    assert!(npu_report.vision_encoder.is_none());
    let unselected_secs: Vec<Option<usize>> = npu_report
      .unselected_variants
      .iter()
      .map(|v| v.section_index)
      .collect();
    assert_eq!(unselected_secs, vec![Some(2), Some(5)]);
    // Quant summary for NPU slice must exclude GPU LM weights (1024*256*4) and ViT weights.
    assert_eq!(
      npu_report.quantization_summary.total_unique_weight_bytes,
      1024 * 512 * 4
    );

    // 3. --section 3 on a pre-filtered ContainerDag (only #3 parsed) still surfaces #2 from header sections.
    let filtered_dag = ContainerDag {
      models: vec![lm_npu],
      sections,
      ..dag.clone()
    };
    let sec3_report = analyze_architecture_with_options(
      &filtered_dag,
      &ArchOptions {
        section_index: Some(3),
        backend: None,
      },
    )
    .expect("section #3 selection");
    assert_eq!(
      sec3_report
        .language_model
        .as_ref()
        .and_then(|lm| lm.section_index),
      Some(3)
    );
    assert_eq!(sec3_report.unselected_variants.len(), 1);
    assert_eq!(sec3_report.unselected_variants[0].section_index, Some(2));
    assert_eq!(
      sec3_report.unselected_variants[0]
        .backend_constraint
        .as_deref(),
      Some("gpu")
    );

    // 4. --section 5 (VisionEncoder) recovers vision_encoder without falling back to language_model.
    let sec5_report = analyze_architecture_with_options(
      &dag,
      &ArchOptions {
        section_index: Some(5),
        backend: None,
      },
    )
    .expect("section #5 selection");
    assert!(sec5_report.language_model.is_none());
    assert_eq!(
      sec5_report
        .vision_encoder
        .as_ref()
        .and_then(|v| v.section_index),
      Some(5)
    );

    // 5. Validation errors for unknown backend, unknown section, or section/backend mismatch.
    assert!(
      analyze_architecture_with_options(
        &dag,
        &ArchOptions {
          section_index: None,
          backend: Some("tpu".to_owned()),
        },
      )
      .is_err()
    );
    assert!(
      analyze_architecture_with_options(
        &dag,
        &ArchOptions {
          section_index: Some(99),
          backend: None,
        },
      )
      .is_err()
    );
    assert!(
      analyze_architecture_with_options(
        &dag,
        &ArchOptions {
          section_index: Some(3),
          backend: Some("gpu".to_owned()),
        },
      )
      .is_err()
    );
  }

  #[test]
  fn estimates_context_parameterized_state_memory_for_global_swa_kv_shared_and_gdn() {
    use crate::dag::{StateFeedbackEdge, StateSignatureBinding};
    use crate::proto::LlmExecutorMetadataInfo;

    let mut tensors = Vec::new();
    let mut add_t = |name: &str,
                     dtype: &str,
                     shape: Vec<i32>,
                     role: TensorRole,
                     st: Option<StateBufferType>,
                     storage: TensorStorage|
     -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
      idx
    };

    let t_emb = add_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
    );
    let t_k_g_in = add_t(
      "kv_cache_k_0",
      "FLOAT16",
      vec![1, 2, 32_768, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_k_g_out = add_t(
      "kv_cache_k_0_out",
      "FLOAT16",
      vec![1, 2, 32_768, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
    );
    let t_v_g_in = add_t(
      "kv_cache_v_0",
      "FLOAT16",
      vec![1, 2, 64, 32_768],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );
    let t_v_g_out = add_t(
      "kv_cache_v_0_out",
      "FLOAT16",
      vec![1, 2, 64, 32_768],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
    );
    let t_k_l_in = add_t(
      "kv_cache_k_1",
      "FLOAT16",
      vec![1, 2, 512, 64],
      TensorRole::State,
      Some(StateBufferType::LocalKeyCache),
      TensorStorage::None,
    );
    let t_v_l_in = add_t(
      "kv_cache_v_1",
      "FLOAT16",
      vec![1, 2, 64, 512],
      TensorRole::State,
      Some(StateBufferType::LocalValueCache),
      TensorStorage::None,
    );
    let t_gdn_in = add_t(
      "gdn_state_0",
      "FLOAT32",
      vec![1, 8, 64, 64],
      TensorRole::State,
      Some(StateBufferType::LinearAttention),
      TensorStorage::None,
    );
    let t_out = add_t(
      "logits",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
    );
    tensors[t_k_g_out].is_graph_input = false;
    tensors[t_k_g_out].is_graph_output = true;
    tensors[t_v_g_out].is_graph_input = false;
    tensors[t_v_g_out].is_graph_output = true;

    let sg = SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_emb, t_k_g_in, t_v_g_in, t_k_l_in, t_v_l_in, t_gdn_in],
      outputs: vec![t_out, t_k_g_out, t_v_g_out],
      tensors,
      operators: Vec::new(),
      edges: Vec::new(),
    };

    let model = ModelDag {
      section_index: Some(0),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: Some("gpu".to_owned()),
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: t_emb,
        }],
        outputs: vec![SignaturePort {
          name: "logits".to_owned(),
          tensor_index: t_out,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: vec![
        StateFeedbackEdge {
          name: "kv_cache_k_0".to_owned(),
          state_type: StateBufferType::GlobalKeyCache,
          sequence_axis: Some(2),
          minimum_sequence_length: None,
          maximum_sequence_length: Some(32_768),
          complete: true,
          prefill_bindings: Vec::new(),
          decode_bindings: vec![StateSignatureBinding {
            signature_key: "decode".to_owned(),
            subgraph_index: 0,
            input_tensor: Some(t_k_g_in),
            output_tensor: Some(t_k_g_out),
            complete: true,
          }],
        },
        StateFeedbackEdge {
          name: "kv_cache_v_0".to_owned(),
          state_type: StateBufferType::GlobalValueCache,
          sequence_axis: Some(3),
          minimum_sequence_length: None,
          maximum_sequence_length: Some(32_768),
          complete: true,
          prefill_bindings: Vec::new(),
          decode_bindings: vec![StateSignatureBinding {
            signature_key: "decode".to_owned(),
            subgraph_index: 0,
            input_tensor: Some(t_v_g_in),
            output_tensor: Some(t_v_g_out),
            complete: true,
          }],
        },
      ],
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![sg],
    };

    let lm = LanguageModelArch {
      section_index: Some(0),
      canonical_signature: "decode".to_owned(),
      canonical_subgraph: 0,
      dimensions: ModelDimensions {
        num_layers: 3,
        max_context_length: Some(32_768),
        ..Default::default()
      },
      residual_stream: ResidualStreamInfo {
        kind: ResidualStreamKind::Standard,
        num_streams: 1,
        stream_shape: vec![1, 1, 128],
        bottleneck_dim: None,
        uses_stream_write_scaling: false,
      },
      attention_mask: None,
      stem: None,
      layer_schedule: Vec::new(),
      layers: vec![TransformerLayerArch {
        layer_index: 2,
        op_range: (0, 0),
        pattern_tag: "GQA(KV-Shared)".to_owned(),
        mixer: MixerBlock {
          kind: MixerKind::FullAttention,
          op_range: (0, 0),
          num_heads: Some(4),
          num_kv_heads: Some(2),
          head_dim: Some(64),
          qk_norm: false,
          v_norm: false,
          output_gate: false,
          attention_scale: None,
          norms: Vec::new(),
          rope: None,
          kv_cache: Some(KvCacheInfo {
            state_type: StateBufferType::GlobalKeyCache,
            cache_size: Some(32_768),
            head_size: Some(64),
            kv_cache_batch_size: Some(1),
            is_ring_buffer: Some(false),
            sliding_window_size: None,
            key_state_name: None,
            value_state_name: None,
            shared_from_layer: Some(0),
          }),
          sparse_indexer: None,
          gated_delta: None,
          projections: Vec::new(),
          composite_ops: Vec::new(),
        },
        ffn: None,
        post_layer_injections: Vec::new(),
        weight_bytes: 0,
        estimated_params: 0,
        weight_quant_schemes: Vec::new(),
      }],
      head: None,
      special_operators: Vec::new(),
    };

    let llm_meta = ArchLlmMetadataSummary {
      model_type: Some("gemma4".to_owned()),
      max_num_tokens: Some(16_384),
      start_token: None,
      stop_tokens: Vec::new(),
      pad_token: None,
      sampler_params: None,
      supports_thinking: None,
      supports_function_calling: None,
      min_runtime_version: None,
      channels: Vec::new(),
      prompt_templates: None,
      tool_call_config: None,
      legacy_tool_call: None,
      multimodal: None,
    };
    let exec_meta = ExecutorMetadataInfo {
      section_index: 1,
      llm_executor: Some(LlmExecutorMetadataInfo {
        max_history_size: Some(32_768),
        state_buffers: Vec::new(),
        attention_mask_settings: None,
      }),
      llm_npu_executor: None,
    };

    let comp = ComponentSummary {
      section_index: Some(0),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      role: ComponentRole::LanguageModel,
      backend_constraint: Some("gpu".to_owned()),
      signatures: vec!["decode".to_owned()],
      weight_bytes: 1_000_000,
      estimated_params: 2_000_000,
      quantization_buckets: Vec::new(),
      section_attributes: BTreeMap::new(),
      metadata: Vec::new(),
    };
    let qs = QuantizationSummary {
      total_unique_weight_bytes: 1_000_000,
      total_estimated_params: 2_000_000,
      ..Default::default()
    };

    let est = estimate_memory_footprint(
      &[comp],
      &qs,
      Some(&model),
      Some(&lm),
      Some(&llm_meta),
      Some(&exec_meta),
    )
    .expect("memory estimate");

    let st = est.state_summary.as_ref().expect("state summary");
    // Global K + V (paired output tensors must NOT be double-counted):
    // each = 1 * 2 * 64 * 2 B = 256 B/tok -> combined = 512 B/tok.
    assert_eq!(st.global_kv_buffers, 2);
    assert_eq!(st.global_kv_bytes_per_token, 512);
    // SWA K + V fixed ring buffer: 2 * (1 * 2 * 512 * 64 * 2) = 262,144 B.
    assert_eq!(st.swa_kv_buffers, 2);
    assert_eq!(st.swa_fixed_cap_bytes, 262_144);
    // KV-Shared layer tracked explicitly with zero extra state bytes.
    assert_eq!(st.kv_shared_layers, 1);
    // GDN recurrent state: 1 * 8 * 64 * 64 * 4 = 131,072 B (constant).
    assert_eq!(st.recurrent_state_buffers, 1);
    assert_eq!(st.recurrent_state_bytes, 131_072);

    // Context points: 4096, 16384 (default_ctx), 32768 (max_ctx).
    let ctxs: Vec<usize> = est
      .context_estimates
      .iter()
      .map(|p| p.context_length)
      .collect();
    assert_eq!(ctxs, vec![4_096, 16_384, 32_768]);
    assert_eq!(est.context_estimates[0].global_kv_bytes, 4_096 * 512);
    assert_eq!(est.context_estimates[1].global_kv_bytes, 16_384 * 512);
    assert_eq!(est.context_estimates[1].labels, vec!["default_ctx"]);
    assert_eq!(est.context_estimates[2].global_kv_bytes, 32_768 * 512);
    assert_eq!(est.context_estimates[2].labels, vec!["max_ctx"]);
    for pt in &est.context_estimates {
      assert_eq!(pt.swa_kv_bytes, 262_144);
      assert_eq!(pt.recurrent_state_bytes, 131_072);
      assert_eq!(
        pt.total_state_bytes,
        pt.global_kv_bytes + pt.swa_kv_bytes + pt.recurrent_state_bytes
      );
      assert_eq!(
        pt.total_estimated_bytes,
        1_000_000
          + pt.total_state_bytes
          + est
            .decode_activation_peak
            .as_ref()
            .map_or(0, |a| a.peak_bytes)
      );
    }

    let json = serde_json::to_string(&est).expect("serialize memory estimate");
    let roundtrip: MemoryFootprintEstimate =
      serde_json::from_str(&json).expect("deserialize memory estimate");
    assert_eq!(roundtrip, est);
  }

  #[test]
  fn estimates_decode_activation_peak_via_liveness_excluding_weights_and_state_aliases() {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    let mut push_t = |name: &str,
                      dtype: &str,
                      shape: Vec<i32>,
                      role: TensorRole,
                      storage: TensorStorage|
     -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };

    // Graph input: 64 * 4 = 256 B (born op 0, dies op 0)
    let t_x = push_t(
      "x",
      "FLOAT32",
      vec![1, 1, 64],
      TensorRole::GraphInput,
      TensorStorage::None,
    );
    // Constant weight: 32 KiB (excluded)
    let t_w = push_t(
      "w",
      "FLOAT32",
      vec![64, 128],
      TensorRole::Constant,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 32_768,
      },
    );
    // Persistent state buffer: 1 MiB (excluded)
    let t_kv_in = push_t(
      "kv_in",
      "FLOAT16",
      vec![1, 2, 4096, 64],
      TensorRole::State,
      TensorStorage::None,
    );
    // h1: 256 * 4 = 1024 B (born op 0, consumed op 1 & op 2 -> dies op 2)
    let t_h1 = push_t(
      "h1",
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    // kv_alias: output of odml.cache_update matching kv_in (shape, dtype) -> excluded as in-place alias!
    let t_kv_alias = push_t(
      "kv_alias",
      "FLOAT16",
      vec![1, 2, 4096, 64],
      TensorRole::Activation,
      TensorStorage::None,
    );
    // h2: 512 * 4 = 2048 B (born op 2, consumed op 3 -> dies op 3)
    let t_h2 = push_t(
      "h2",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      TensorStorage::None,
    );
    // logits: 128 * 4 = 512 B (born op 3, graph output -> stays live)
    let t_logits = push_t(
      "logits",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::GraphOutput,
      TensorStorage::None,
    );
    // Dynamic tensor with -1 dim (skipped and counted)
    let t_dyn = push_t(
      "dyn_mask",
      "FLOAT32",
      vec![1, -1, 64],
      TensorRole::GraphInput,
      TensorStorage::None,
    );

    // Op 0: x, w -> h1 (live during op 0: x 256 + h1 1024 = 1280 B; x dies after op 0)
    ops.push(mk_op(
      0,
      "FULLY_CONNECTED",
      vec![t_x, t_w, t_dyn],
      vec![t_h1],
      None,
      None,
      None,
    ));
    // Op 1: odml.cache_update(h1, kv_in) -> kv_alias (live during op 1: h1 1024 B)
    ops.push(mk_op(
      1,
      "STABLEHLO_COMPOSITE",
      vec![t_h1, t_kv_in],
      vec![t_kv_alias],
      Some(CompositeInfo {
        name: "odml.cache_update".to_owned(),
        version: 1,
        decomposition_subgraph_index: None,
        attributes: None,
      }),
      None,
      None,
    ));
    // Op 2: h1, w -> h2 (live during op 2: h1 1024 + h2 2048 = 3072 B -> PEAK!)
    ops.push(mk_op(
      2,
      "FULLY_CONNECTED",
      vec![t_h1, t_w],
      vec![t_h2],
      None,
      None,
      None,
    ));
    // Op 3: h2, w -> logits (live during op 3: h2 2048 + logits 512 = 2560 B)
    ops.push(mk_op(
      3,
      "FULLY_CONNECTED",
      vec![t_h2, t_w],
      vec![t_logits],
      None,
      None,
      None,
    ));

    for op in &ops {
      for &ti in op.inputs.iter().flatten() {
        tensors[ti].consumer_ops.push(op.index);
      }
      for &ti in op.outputs.iter().flatten() {
        tensors[ti].producer_op = Some(op.index);
      }
    }

    let sg = SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_x, t_kv_in, t_dyn],
      outputs: vec![t_logits],
      tensors,
      operators: ops,
      edges: Vec::new(),
    };

    let peak = estimate_decode_activation_peak(&sg, "decode");
    assert_eq!(peak.subgraph_index, 0);
    assert_eq!(peak.signature, "decode");
    assert_eq!(peak.peak_bytes, 3072);
    assert_eq!(peak.peak_live_tensors, 2);
    assert_eq!(peak.peak_op_index, Some(2));
    assert_eq!(peak.peak_op_name.as_deref(), Some("FULLY_CONNECTED"));
    assert_eq!(peak.largest_tensor_name.as_deref(), Some("h2"));
    assert_eq!(peak.largest_tensor_shape, vec![1, 1, 512]);
    assert_eq!(peak.largest_tensor_dtype.as_deref(), Some("FLOAT32"));
    assert_eq!(peak.largest_tensor_bytes, 2048);
    assert_eq!(peak.dynamic_tensors_skipped, 1);
  }
}
