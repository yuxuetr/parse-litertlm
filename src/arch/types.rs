use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::container::{FormatVersion, MetadataValue};
use crate::dag::ModelMetadataEntry;
use crate::hf_config::ConfigReconciliation;
use crate::proto::{
  AttentionMaskSettingsInfo, ChannelInfo, LegacyToolCallInfo, MultimodalPreprocessorInfo,
  PromptTemplatesInfo, SamplerParamsInfo, StateBufferType, TokenSpec, ToolCallConfigInfo,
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
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub audio_encoder: Option<AudioEncoderArch>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub per_layer_embedder: Option<PerLayerEmbedderArch>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub mtp_drafter: Option<MtpDrafterArch>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub adapters: Vec<MultimodalAdapterArch>,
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
  pub(crate) fn from_model_type(model_type: Option<&str>) -> Self {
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

/// High-level neural architecture family of an audio encoder component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioEncoderKind {
  Conformer,
  Transformer,
  Unknown,
}

/// Recovered single layer inside an audio encoder (Conformer or Transformer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioLayerArch {
  pub layer_index: usize,
  pub op_range: (usize, usize),
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ffn1_op_range: Option<(usize, usize)>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attn_op_range: Option<(usize, usize)>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_op_range: Option<(usize, usize)>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ffn2_op_range: Option<(usize, usize)>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_kernel: Option<usize>,
}

/// Recovered structure of a bundled Audio Encoder (`tf_lite_audio_encoder_hw`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioEncoderArch {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub canonical_signature: String,
  pub canonical_subgraph: usize,
  pub kind: AudioEncoderKind,
  pub num_layers: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub hidden_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_heads: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub ffn_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub conv_kernel_size: Option<usize>,
  pub subsampling_conv_layers: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub norm_kind: Option<NormKind>,
  pub has_relative_or_rotary_pos: bool,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub input_shapes: BTreeMap<String, Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub frontend_section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub adapter_section_index: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub adapter_output_shape: Option<Vec<i32>>,
  pub layers: Vec<AudioLayerArch>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}

/// Recovered structure of a Multi-Token Prediction speculative drafter (`tf_lite_mtp_drafter`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MtpDrafterArch {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub canonical_signature: String,
  pub canonical_subgraph: usize,
  pub num_layers: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub hidden_size: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub vocab_size: Option<usize>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub input_shapes: BTreeMap<String, Vec<i32>>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub output_shapes: BTreeMap<String, Vec<i32>>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub fusion_projections: Vec<ProjectionInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub layers: Vec<TransformerLayerArch>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub head: Option<LmHeadInfo>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}

/// Recovered projection/pooling block structure for a multimodal adapter (`VisionAdapter` / `AudioAdapter`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultimodalAdapterArch {
  pub role: ComponentRole,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_index: Option<usize>,
  pub canonical_signature: String,
  pub canonical_subgraph: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_shape: Option<Vec<i32>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input_dim: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub output_dim: Option<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub pooling_ops: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub activation: Option<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub norms: Vec<NormInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub projections: Vec<ProjectionInfo>,
  pub weight_bytes: u64,
  pub estimated_params: u64,
}
