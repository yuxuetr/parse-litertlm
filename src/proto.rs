use std::fmt;

use prost::Message as _;
use serde::{Deserialize, Serialize};

use crate::error::ParseError;

/// Semantic kind of a stateful buffer declared in `ExecutorMetadataProto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateBufferType {
  Unspecified,
  GlobalKeyCache,
  GlobalValueCache,
  LocalKeyCache,
  LocalValueCache,
  LinearAttention,
  Unknown(i32),
}

impl StateBufferType {
  fn from_raw(raw: i32) -> Self {
    match raw {
      0 => Self::Unspecified,
      1 => Self::GlobalKeyCache,
      2 => Self::GlobalValueCache,
      3 => Self::LocalKeyCache,
      4 => Self::LocalValueCache,
      5 => Self::LinearAttention,
      other => Self::Unknown(other),
    }
  }
}

impl fmt::Display for StateBufferType {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Unspecified => f.write_str("TYPE_UNSPECIFIED"),
      Self::GlobalKeyCache => f.write_str("TYPE_GLOBAL_KEY_CACHE"),
      Self::GlobalValueCache => f.write_str("TYPE_GLOBAL_VALUE_CACHE"),
      Self::LocalKeyCache => f.write_str("TYPE_LOCAL_KEY_CACHE"),
      Self::LocalValueCache => f.write_str("TYPE_LOCAL_VALUE_CACHE"),
      Self::LinearAttention => f.write_str("TYPE_LINEAR_ATTENTION"),
      Self::Unknown(code) => write!(f, "TYPE_UNKNOWN({code})"),
    }
  }
}

/// Authoritative stateful buffer specification from `ExecutorMetadata.llm_executor_metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateBufferSpec {
  pub prefill_input_name: String,
  pub prefill_output_name: String,
  pub decode_input_name: String,
  pub decode_output_name: String,
  pub policy: String,
  pub state_type: StateBufferType,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sequence_axis: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub minimum_sequence_length: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub maximum_sequence_length: Option<i32>,
}

/// Attention mask configuration from `ExecutorMetadata.llm_executor_metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionMaskSettingsInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_mask_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub local_attention_mask_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sliding_window_size: Option<i32>,
}

/// Decoded `LlmExecutorMetadata` message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmExecutorMetadataInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_history_size: Option<i32>,
  pub state_buffers: Vec<StateBufferSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_mask_settings: Option<AttentionMaskSettingsInfo>,
}

/// Decoded `LlmNpuExecutorMetadata` message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmNpuExecutorMetadataInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub enable_neon_for_npu_greedy_sampling: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub use_hw_masking_for_npu: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub use_hw_cache_update_for_npu: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub use_hw_ple_for_npu: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub enable_npu_non_greedy_sampling: Option<bool>,
}

/// Decoded `ExecutorMetadataProto` section payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutorMetadataInfo {
  pub section_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_executor: Option<LlmExecutorMetadataInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_npu_executor: Option<LlmNpuExecutorMetadataInfo>,
}

/// Token represented either as token ID sequence or literal string (`TokenUnion`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum TokenSpec {
  Ids(Vec<i32>),
  Str(String),
}

impl fmt::Display for TokenSpec {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Ids(ids) => write!(f, "{ids:?}"),
      Self::Str(s) => write!(f, "{s:?}"),
    }
  }
}

/// Prefix/suffix affixes for non-Jinja prompt templates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptAffixesInfo {
  pub prefix: String,
  pub suffix: String,
}

/// Role-based prompt templates (`PromptTemplates`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTemplatesInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub user: Option<PromptAffixesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model: Option<PromptAffixesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub system: Option<PromptAffixesInfo>,
}

/// Default sampling parameters (`SamplerParameters`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplerParamsInfo {
  pub sampler_type: String,
  pub k: i32,
  pub p: f32,
  pub temperature: f32,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub seed: Option<i32>,
  pub backend: String,
  pub compute_exact_log_probs: bool,
}

/// Named response channel such as `<think>...</think>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelInfo {
  pub channel_name: String,
  pub start: String,
  pub end: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub is_reasoning_channel: Option<bool>,
}

/// Tool/function call syntax configuration (`ToolCallConfig`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallConfigInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub fence_start: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub fence_end: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub syntax_kind: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tool_call_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub argument_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub escape_tag: Option<String>,
}

/// Legacy tool-calling configuration embedded inside `LlmModelType` variants
/// (`FunctionGemma`, `Gemma4`, `Qwen3`, `Qwen2p5`, `Lfm2`, `MiniCPM5`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyToolCallInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub code_fence_start: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub code_fence_end: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub syntax_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub escape_fence_strings: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tool_code_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub open_quote: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub close_quote: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub function_response_start: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub use_template_for_fc_format: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub constraint_mode: Option<String>,
}

impl LegacyToolCallInfo {
  fn is_empty(&self) -> bool {
    self.code_fence_start.is_none()
      && self.code_fence_end.is_none()
      && self.syntax_type.is_none()
      && self.escape_fence_strings.is_none()
      && self.tool_code_regex.is_none()
      && self.open_quote.is_none()
      && self.close_quote.is_none()
      && self.function_response_start.is_none()
      && self.use_template_for_fc_format.is_none()
      && self.constraint_mode.is_none()
  }

  fn into_option(self) -> Option<Self> {
    (!self.is_empty()).then_some(self)
  }
}

/// Vision preprocessor parameters extracted from `LlmModelType` (Gemma 3/3n/4, Qwen4, LFM2, FastVLM, GenericModel).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VisionPreprocessorInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub image_tensor_height: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub image_tensor_width: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub patch_width: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub patch_height: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_num_patches: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pooling_kernel_size: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub temporal_patch_size: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub merge_patches: Option<bool>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub normalization_mean: Vec<f32>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub normalization_std: Vec<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub normalization_rescale_factor: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub start_of_image_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub end_of_image_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub image_token_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub image_prefix: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub image_suffix: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub add_image_end: Option<bool>,
}

impl VisionPreprocessorInfo {
  fn is_empty(&self) -> bool {
    self.image_tensor_height.is_none()
      && self.image_tensor_width.is_none()
      && self.patch_width.is_none()
      && self.patch_height.is_none()
      && self.max_num_patches.is_none()
      && self.pooling_kernel_size.is_none()
      && self.temporal_patch_size.is_none()
      && self.merge_patches.is_none()
      && self.normalization_mean.is_empty()
      && self.normalization_std.is_empty()
      && self.normalization_rescale_factor.is_none()
      && self.start_of_image_token.is_none()
      && self.end_of_image_token.is_none()
      && self.image_token_regex.is_none()
      && self.image_prefix.is_none()
      && self.image_suffix.is_none()
      && self.add_image_end.is_none()
  }
}

/// Audio preprocessor parameters extracted from `LlmModelType` (Gemma 3n/4, GenericModel).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioPreprocessorInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub skip_mel_spectrogram_extraction: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sample_rate_hz: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_channels: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub frame_length: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub hop_length: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub fft_length: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub input_scale: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pre_emphasis_factor: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub num_mel_bins: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mel_low_hz: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mel_high_hz: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub mel_floor: Option<f32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub normalize_mel: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub add_floor_to_mel_before_log: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub semicausal_padding: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub non_zero_hanning: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub periodic_hanning: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub fft_padding_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub start_of_audio_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub end_of_audio_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub audio_token_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub audio_prefix: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub audio_suffix: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub add_audio_end: Option<bool>,
}

impl AudioPreprocessorInfo {
  fn is_empty(&self) -> bool {
    self.skip_mel_spectrogram_extraction.is_none()
      && self.sample_rate_hz.is_none()
      && self.num_channels.is_none()
      && self.frame_length.is_none()
      && self.hop_length.is_none()
      && self.fft_length.is_none()
      && self.input_scale.is_none()
      && self.pre_emphasis_factor.is_none()
      && self.num_mel_bins.is_none()
      && self.mel_low_hz.is_none()
      && self.mel_high_hz.is_none()
      && self.mel_floor.is_none()
      && self.normalize_mel.is_none()
      && self.add_floor_to_mel_before_log.is_none()
      && self.semicausal_padding.is_none()
      && self.non_zero_hanning.is_none()
      && self.periodic_hanning.is_none()
      && self.fft_padding_type.is_none()
      && self.start_of_audio_token.is_none()
      && self.end_of_audio_token.is_none()
      && self.audio_token_regex.is_none()
      && self.audio_prefix.is_none()
      && self.audio_suffix.is_none()
      && self.add_audio_end.is_none()
  }
}

/// Multimodal preprocessor configuration declared inside `LlmModelType`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultimodalPreprocessorInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub delimiter_regex: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub vision: Option<VisionPreprocessorInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub audio: Option<AudioPreprocessorInfo>,
}

/// Decoded `LlmMetadataProto` section payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmMetadataInfo {
  pub section_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub multimodal: Option<MultimodalPreprocessorInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_num_tokens: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub start_token: Option<TokenSpec>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub stop_tokens: Vec<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pad_token: Option<TokenSpec>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub suppress_tokens: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sampler_params: Option<SamplerParamsInfo>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub channels: Vec<ChannelInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub prompt_templates: Option<PromptTemplatesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub jinja_prompt_template: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub supports_thinking: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub supports_function_calling: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub kv_cache_init_value: Option<i64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub min_runtime_version: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub tool_call_config: Option<ToolCallConfigInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub legacy_tool_call: Option<LegacyToolCallInfo>,
}

/// Decodes a `litert.lm.proto.ExecutorMetadata` protobuf payload.
pub fn decode_executor_metadata(
  section_index: usize,
  bytes: &[u8],
) -> Result<ExecutorMetadataInfo, ParseError> {
  let raw =
    wire::ExecutorMetadata::decode(bytes).map_err(|err| ParseError::InvalidMetadataProto {
      section_index,
      proto_type: "ExecutorMetadata",
      message: err.to_string(),
    })?;

  let llm_executor = raw.llm_executor_metadata.map(|exec| {
    let state_buffers = exec
      .state_buffers
      .into_iter()
      .map(|sb| StateBufferSpec {
        prefill_input_name: sb.prefill_input_name,
        prefill_output_name: sb.prefill_output_name,
        decode_input_name: sb.decode_input_name,
        decode_output_name: sb.decode_output_name,
        policy: state_policy_name(sb.policy),
        state_type: StateBufferType::from_raw(sb.r#type),
        sequence_axis: sb.sequence_axis,
        minimum_sequence_length: sb.minimum_sequence_length,
        maximum_sequence_length: sb.maximum_sequence_length,
      })
      .collect();

    let attention_mask_settings =
      exec
        .attention_mask_settings
        .map(|ams| AttentionMaskSettingsInfo {
          attention_mask_type: ams.attention_mask_type.map(attention_mask_type_name),
          local_attention_mask_type: ams.local_attention_mask_type.map(attention_mask_type_name),
          sliding_window_size: ams.sliding_window_size,
        });

    LlmExecutorMetadataInfo {
      max_history_size: exec.max_history_size,
      state_buffers,
      attention_mask_settings,
    }
  });

  let llm_npu_executor = raw
    .llm_npu_executor_metadata
    .map(|npu| LlmNpuExecutorMetadataInfo {
      enable_neon_for_npu_greedy_sampling: npu.enable_neon_for_npu_greedy_sampling,
      use_hw_masking_for_npu: npu.use_hw_masking_for_npu,
      use_hw_cache_update_for_npu: npu.use_hw_cache_update_for_npu,
      use_hw_ple_for_npu: npu.use_hw_ple_for_npu,
      enable_npu_non_greedy_sampling: npu.enable_npu_non_greedy_sampling,
    });

  Ok(ExecutorMetadataInfo {
    section_index,
    llm_executor,
    llm_npu_executor,
  })
}

/// Decodes a `litert.lm.proto.LlmMetadata` protobuf payload.
pub fn decode_llm_metadata(
  section_index: usize,
  bytes: &[u8],
) -> Result<LlmMetadataInfo, ParseError> {
  let raw = wire::LlmMetadata::decode(bytes).map_err(|err| ParseError::InvalidMetadataProto {
    section_index,
    proto_type: "LlmMetadata",
    message: err.to_string(),
  })?;

  let has_llm_model_type_msg = raw.llm_model_type.is_some();
  let (mut model_type, multimodal, legacy_tool_call) =
    match raw.llm_model_type.and_then(|mt| mt.model_type) {
      Some(variant) => decode_model_type_variant(variant),
      None => (None, None, None),
    };
  if model_type.is_none()
    && has_llm_model_type_msg
    && let Some(tag) = find_unknown_model_type_tag(bytes)
  {
    model_type = Some(format!("unknown(tag={tag})"));
  }

  let start_token = raw.start_token.and_then(convert_token_union);
  let stop_tokens = raw
    .stop_tokens
    .into_iter()
    .filter_map(convert_token_union)
    .collect();
  let pad_token = raw.pad_token.and_then(convert_token_union);
  let suppress_tokens = raw.suppress_tokens.map_or_else(Vec::new, |t| t.ids);

  let sampler_params = raw.sampler_params.map(|s| SamplerParamsInfo {
    sampler_type: sampler_type_name(s.r#type),
    k: s.k,
    p: s.p,
    temperature: s.temperature,
    seed: s.seed,
    backend: sampler_backend_name(s.backend),
    compute_exact_log_probs: s.compute_exact_log_probs,
  });

  let channels = raw
    .channels
    .into_iter()
    .map(|c| ChannelInfo {
      channel_name: c.channel_name,
      start: c.start,
      end: c.end,
      is_reasoning_channel: c.is_reasoning_channel,
    })
    .collect();

  let prompt_templates = raw.prompt_templates.map(|pt| PromptTemplatesInfo {
    user: pt.user.map(|a| PromptAffixesInfo {
      prefix: a.prefix,
      suffix: a.suffix,
    }),
    model: pt.model.map(|a| PromptAffixesInfo {
      prefix: a.prefix,
      suffix: a.suffix,
    }),
    system: pt.system.map(|a| PromptAffixesInfo {
      prefix: a.prefix,
      suffix: a.suffix,
    }),
  });

  let tool_call_config = raw.tool_call_config.map(|tc| {
    let (syntax_kind, tool_call_regex, argument_regex, escape_tag) = match tc.syntax_config {
      Some(wire::tool_call_config::SyntaxConfig::RegexSyntax(r)) => (
        Some("regex_syntax".to_owned()),
        r.tool_call_regex,
        r.argument_regex,
        None,
      ),
      Some(wire::tool_call_config::SyntaxConfig::FcSyntax(fc)) => {
        (Some("fc_syntax".to_owned()), None, None, fc.escape_tag)
      }
      None => (None, None, None, None),
    };
    ToolCallConfigInfo {
      fence_start: tc.fence_start,
      fence_end: tc.fence_end,
      syntax_kind,
      tool_call_regex,
      argument_regex,
      escape_tag,
    }
  });

  Ok(LlmMetadataInfo {
    section_index,
    model_type,
    multimodal,
    max_num_tokens: (raw.max_num_tokens > 0).then_some(raw.max_num_tokens),
    start_token,
    stop_tokens,
    pad_token,
    suppress_tokens,
    sampler_params,
    channels,
    prompt_templates,
    jinja_prompt_template: raw.jinja_prompt_template,
    supports_thinking: raw.supports_thinking,
    supports_function_calling: raw.supports_function_calling,
    kv_cache_init_value: raw.kv_cache_init_value,
    min_runtime_version: raw.min_runtime_version,
    tool_call_config,
    legacy_tool_call,
  })
}

fn nonzero_i32(v: i32) -> Option<i32> {
  (v > 0).then_some(v)
}

fn nonempty_str(s: String) -> Option<String> {
  (!s.is_empty()).then_some(s)
}

fn nonempty_opt_str(s: Option<String>) -> Option<String> {
  s.filter(|v| !v.is_empty())
}

fn pack_multimodal(
  delimiter_regex: Option<String>,
  vision: Option<VisionPreprocessorInfo>,
  audio: Option<AudioPreprocessorInfo>,
) -> Option<MultimodalPreprocessorInfo> {
  let delimiter_regex = nonempty_opt_str(delimiter_regex);
  let vision = vision.filter(|v| !v.is_empty());
  let audio = audio.filter(|a| !a.is_empty());
  if delimiter_regex.is_none() && vision.is_none() && audio.is_none() {
    None
  } else {
    Some(MultimodalPreprocessorInfo {
      delimiter_regex,
      vision,
      audio,
    })
  }
}

fn decode_model_type_variant(
  variant: wire::llm_model_type::ModelType,
) -> (
  Option<String>,
  Option<MultimodalPreprocessorInfo>,
  Option<LegacyToolCallInfo>,
) {
  match variant {
    wire::llm_model_type::ModelType::GenericModel(g) => {
      let mut tags = Vec::new();
      if g.image_enabled == Some(true) {
        tags.push("image");
      }
      if g.audio_enabled == Some(true) {
        tags.push("audio");
      }
      let name = if tags.is_empty() {
        "generic_model".to_owned()
      } else {
        format!("generic_model({})", tags.join("+"))
      };
      let vision = VisionPreprocessorInfo {
        image_tensor_height: g.image_tensor_height.and_then(nonzero_i32),
        image_tensor_width: g.image_tensor_width.and_then(nonzero_i32),
        patch_width: g.patch_width.and_then(nonzero_i32),
        patch_height: g.patch_height.and_then(nonzero_i32),
        max_num_patches: g.max_num_patches.and_then(nonzero_i32),
        pooling_kernel_size: g.pooling_kernel_size.and_then(nonzero_i32),
        start_of_image_token: g.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: g.end_of_image_token.and_then(convert_token_union),
        image_token_regex: nonempty_opt_str(g.image_token_regex),
        image_prefix: nonempty_opt_str(g.image_prefix),
        image_suffix: nonempty_opt_str(g.image_suffix),
        add_image_end: g.add_image_end,
        ..VisionPreprocessorInfo::default()
      };
      let audio = AudioPreprocessorInfo {
        skip_mel_spectrogram_extraction: g.skip_mel_spectrogram_extraction,
        sample_rate_hz: g.audio_sample_rate_hz.and_then(nonzero_i32),
        num_channels: g.audio_num_channels.and_then(nonzero_i32),
        frame_length: g.audio_frame_length.and_then(nonzero_i32),
        hop_length: g.audio_hop_length.and_then(nonzero_i32),
        fft_length: g.audio_fft_length.and_then(nonzero_i32),
        input_scale: g.audio_input_scale,
        pre_emphasis_factor: g.audio_pre_emphasis_factor,
        num_mel_bins: g.audio_num_mel_bins.and_then(nonzero_i32),
        mel_low_hz: g.audio_mel_low_hz,
        mel_high_hz: g.audio_mel_high_hz,
        mel_floor: g.audio_mel_floor,
        normalize_mel: g.audio_normalize_mel,
        add_floor_to_mel_before_log: g.audio_add_floor_to_mel_before_log,
        semicausal_padding: g.audio_semicausal_padding,
        non_zero_hanning: g.audio_non_zero_hanning,
        periodic_hanning: g.audio_periodic_hanning,
        fft_padding_type: g.audio_fft_padding_type.map(fft_padding_type_name),
        start_of_audio_token: g.start_of_audio_token.and_then(convert_token_union),
        end_of_audio_token: g.end_of_audio_token.and_then(convert_token_union),
        audio_token_regex: nonempty_opt_str(g.audio_token_regex),
        audio_prefix: nonempty_opt_str(g.audio_prefix),
        audio_suffix: nonempty_opt_str(g.audio_suffix),
        add_audio_end: g.add_audio_end,
      };
      (
        Some(name),
        pack_multimodal(g.delimiter_regex, Some(vision), Some(audio)),
        None,
      )
    }
    wire::llm_model_type::ModelType::Gemma3n(g) => {
      let vision = VisionPreprocessorInfo {
        image_tensor_height: nonzero_i32(g.image_tensor_height),
        image_tensor_width: nonzero_i32(g.image_tensor_width),
        start_of_image_token: g.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: g.end_of_image_token.and_then(convert_token_union),
        ..VisionPreprocessorInfo::default()
      };
      let audio = AudioPreprocessorInfo {
        start_of_audio_token: g.start_of_audio_token.and_then(convert_token_union),
        end_of_audio_token: g.end_of_audio_token.and_then(convert_token_union),
        ..AudioPreprocessorInfo::default()
      };
      (
        Some("gemma3n".to_owned()),
        pack_multimodal(None, Some(vision), Some(audio)),
        None,
      )
    }
    wire::llm_model_type::ModelType::Gemma3(g) => {
      let vision = VisionPreprocessorInfo {
        image_tensor_height: nonzero_i32(g.image_tensor_height),
        image_tensor_width: nonzero_i32(g.image_tensor_width),
        start_of_image_token: g.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: g.end_of_image_token.and_then(convert_token_union),
        ..VisionPreprocessorInfo::default()
      };
      (
        Some("gemma3".to_owned()),
        pack_multimodal(None, Some(vision), None),
        None,
      )
    }
    wire::llm_model_type::ModelType::Gemma4(g) => {
      let vision = VisionPreprocessorInfo {
        patch_width: nonzero_i32(g.patch_width),
        patch_height: nonzero_i32(g.patch_height),
        max_num_patches: nonzero_i32(g.max_num_patches),
        pooling_kernel_size: nonzero_i32(g.pooling_kernel_size),
        merge_patches: g.merge_patches.then_some(true),
        start_of_image_token: g.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: g.end_of_image_token.and_then(convert_token_union),
        ..VisionPreprocessorInfo::default()
      };
      let audio = AudioPreprocessorInfo {
        skip_mel_spectrogram_extraction: g.skip_mel_spectrogram_extraction.then_some(true),
        start_of_audio_token: g.start_of_audio_token.and_then(convert_token_union),
        end_of_audio_token: g.end_of_audio_token.and_then(convert_token_union),
        ..AudioPreprocessorInfo::default()
      };
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_str(g.code_fence_start),
        code_fence_end: nonempty_str(g.code_fence_end),
        syntax_type: nonempty_str(g.syntax_type),
        escape_fence_strings: g.escape_fence_strings.then_some(true),
        tool_code_regex: nonempty_str(g.tool_code_regex),
        open_quote: nonempty_str(g.open_quote),
        close_quote: nonempty_str(g.close_quote),
        function_response_start: nonempty_str(g.function_response_start),
        use_template_for_fc_format: None,
        constraint_mode: (g.constraint_mode != 0).then(|| constraint_mode_name(g.constraint_mode)),
      }
      .into_option();
      (
        Some("gemma4".to_owned()),
        pack_multimodal(None, Some(vision), Some(audio)),
        legacy_tc,
      )
    }
    wire::llm_model_type::ModelType::FastVlm(g) => {
      let vision = VisionPreprocessorInfo {
        image_tensor_height: nonzero_i32(g.image_tensor_height),
        image_tensor_width: nonzero_i32(g.image_tensor_width),
        ..VisionPreprocessorInfo::default()
      };
      (
        Some("fast_vlm".to_owned()),
        pack_multimodal(None, Some(vision), None),
        None,
      )
    }
    wire::llm_model_type::ModelType::Lfm2(g) => {
      let vision = VisionPreprocessorInfo {
        image_tensor_height: nonzero_i32(g.image_tensor_height),
        image_tensor_width: nonzero_i32(g.image_tensor_width),
        patch_width: nonzero_i32(g.patch_width),
        patch_height: nonzero_i32(g.patch_height),
        max_num_patches: nonzero_i32(g.max_num_patches),
        pooling_kernel_size: nonzero_i32(g.pooling_kernel_size),
        normalization_mean: g.normalization_mean,
        normalization_std: g.normalization_std,
        normalization_rescale_factor: (g.normalization_rescale_factor != 0.0)
          .then_some(g.normalization_rescale_factor),
        start_of_image_token: g.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: g.end_of_image_token.and_then(convert_token_union),
        ..VisionPreprocessorInfo::default()
      };
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_opt_str(g.code_fence_start),
        code_fence_end: nonempty_opt_str(g.code_fence_end),
        escape_fence_strings: g.escape_fence_strings,
        ..LegacyToolCallInfo::default()
      }
      .into_option();
      (
        Some("lfm2".to_owned()),
        pack_multimodal(None, Some(vision), None),
        legacy_tc,
      )
    }
    wire::llm_model_type::ModelType::FunctionGemma(fg) => {
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_str(fg.code_fence_start),
        code_fence_end: nonempty_str(fg.code_fence_end),
        syntax_type: nonempty_str(fg.syntax_type),
        escape_fence_strings: fg.escape_fence_strings.then_some(true),
        tool_code_regex: nonempty_str(fg.tool_code_regex),
        open_quote: nonempty_str(fg.open_quote),
        close_quote: nonempty_str(fg.close_quote),
        function_response_start: nonempty_str(fg.function_response_start),
        use_template_for_fc_format: fg.use_template_for_fc_format.then_some(true),
        constraint_mode: (fg.constraint_mode != 0)
          .then(|| constraint_mode_name(fg.constraint_mode)),
      }
      .into_option();
      (Some("function_gemma".to_owned()), None, legacy_tc)
    }
    wire::llm_model_type::ModelType::Qwen3(q) => {
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_opt_str(q.code_fence_start),
        code_fence_end: nonempty_opt_str(q.code_fence_end),
        escape_fence_strings: q.escape_fence_strings,
        tool_code_regex: nonempty_opt_str(q.tool_code_regex),
        ..LegacyToolCallInfo::default()
      }
      .into_option();
      (Some("qwen3".to_owned()), None, legacy_tc)
    }
    wire::llm_model_type::ModelType::Qwen2p5(q) => {
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_opt_str(q.code_fence_start),
        code_fence_end: nonempty_opt_str(q.code_fence_end),
        escape_fence_strings: q.escape_fence_strings,
        tool_code_regex: nonempty_opt_str(q.tool_code_regex),
        ..LegacyToolCallInfo::default()
      }
      .into_option();
      (Some("qwen2p5".to_owned()), None, legacy_tc)
    }
    wire::llm_model_type::ModelType::Minicpm5(m) => {
      let legacy_tc = LegacyToolCallInfo {
        code_fence_start: nonempty_opt_str(m.code_fence_start),
        code_fence_end: nonempty_opt_str(m.code_fence_end),
        escape_fence_strings: m.escape_fence_strings,
        tool_code_regex: nonempty_opt_str(m.tool_code_regex),
        ..LegacyToolCallInfo::default()
      }
      .into_option();
      (Some("minicpm5".to_owned()), None, legacy_tc)
    }
    wire::llm_model_type::ModelType::Minicpmv4(_) => (Some("minicpmv4".to_owned()), None, None),
    wire::llm_model_type::ModelType::Qwen4(q) => {
      let vision = VisionPreprocessorInfo {
        patch_width: nonzero_i32(q.patch_width),
        patch_height: nonzero_i32(q.patch_height),
        max_num_patches: nonzero_i32(q.max_num_patches),
        pooling_kernel_size: nonzero_i32(q.pooling_kernel_size),
        temporal_patch_size: nonzero_i32(q.temporal_patch_size),
        start_of_image_token: q.start_of_image_token.and_then(convert_token_union),
        end_of_image_token: q.end_of_image_token.and_then(convert_token_union),
        ..VisionPreprocessorInfo::default()
      };
      (
        Some("qwen4".to_owned()),
        pack_multimodal(None, Some(vision), None),
        None,
      )
    }
  }
}

/// Inspects raw `LlmMetadata` protobuf bytes for an unrecognized `LlmModelType` oneof tag
/// inside field 6 so future upstream variants surface as `unknown(tag=N)` instead of `None`.
fn find_unknown_model_type_tag(bytes: &[u8]) -> Option<u32> {
  const LLM_MODEL_TYPE_FIELD_TAG: u32 = 6;
  let mut pos = 0usize;
  while pos < bytes.len() {
    let key = read_proto_varint(bytes, &mut pos)?;
    let field_num = u32::try_from(key >> 3).ok()?;
    let wire_type = key & 0x7;
    if field_num == LLM_MODEL_TYPE_FIELD_TAG && wire_type == 2 {
      let len = usize::try_from(read_proto_varint(bytes, &mut pos)?).ok()?;
      let end = pos.checked_add(len)?;
      let sub = bytes.get(pos..end)?;
      let mut sub_pos = 0usize;
      if sub_pos < sub.len() {
        let sub_key = read_proto_varint(sub, &mut sub_pos)?;
        let inner_tag = u32::try_from(sub_key >> 3).ok()?;
        if inner_tag > 0 {
          return Some(inner_tag);
        }
      }
      pos = end;
    } else {
      skip_proto_field(bytes, &mut pos, wire_type)?;
    }
  }
  None
}

fn read_proto_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
  let mut val = 0u64;
  let mut shift = 0u32;
  while *pos < bytes.len() && shift < 64 {
    let b = bytes[*pos];
    *pos += 1;
    val |= u64::from(b & 0x7F) << shift;
    if (b & 0x80) == 0 {
      return Some(val);
    }
    shift += 7;
  }
  None
}

fn skip_proto_field(bytes: &[u8], pos: &mut usize, wire_type: u64) -> Option<()> {
  match wire_type {
    0 => {
      read_proto_varint(bytes, pos)?;
      Some(())
    }
    1 => {
      let next = pos.checked_add(8)?;
      if next <= bytes.len() {
        *pos = next;
        Some(())
      } else {
        None
      }
    }
    2 => {
      let len = usize::try_from(read_proto_varint(bytes, pos)?).ok()?;
      let next = pos.checked_add(len)?;
      if next <= bytes.len() {
        *pos = next;
        Some(())
      } else {
        None
      }
    }
    5 => {
      let next = pos.checked_add(4)?;
      if next <= bytes.len() {
        *pos = next;
        Some(())
      } else {
        None
      }
    }
    _ => None,
  }
}

fn constraint_mode_name(raw: i32) -> String {
  match raw {
    0 => "CONSTRAINT_MODE_UNSPECIFIED".to_owned(),
    1 => "CONSTRAINT_MODE_TEXT_AND_OR".to_owned(),
    2 => "CONSTRAINT_MODE_FUNCTION_CALL_ONLY".to_owned(),
    other => format!("CONSTRAINT_MODE_UNKNOWN({other})"),
  }
}

fn fft_padding_type_name(raw: i32) -> String {
  match raw {
    0 => "FFT_PADDING_TYPE_UNSPECIFIED".to_owned(),
    1 => "FFT_PADDING_TYPE_RIGHT".to_owned(),
    2 => "FFT_PADDING_TYPE_CENTER".to_owned(),
    other => format!("FFT_PADDING_TYPE_UNKNOWN({other})"),
  }
}

fn convert_token_union(tu: wire::TokenUnion) -> Option<TokenSpec> {
  match tu.token_union? {
    wire::token_union::TokenUnion::TokenIds(t) => Some(TokenSpec::Ids(t.ids)),
    wire::token_union::TokenUnion::TokenStr(s) => Some(TokenSpec::Str(s)),
  }
}

fn state_policy_name(raw: i32) -> String {
  match raw {
    0 => "POLICY_DEFAULT".to_owned(),
    other => format!("POLICY_UNKNOWN({other})"),
  }
}

fn attention_mask_type_name(raw: i32) -> String {
  match raw {
    0 => "ATTENTION_MASK_TYPE_UNSPECIFIED".to_owned(),
    1 => "ATTENTION_MASK_TYPE_CAUSAL".to_owned(),
    2 => "ATTENTION_MASK_TYPE_BIDIRECTIONAL".to_owned(),
    3 => "ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL".to_owned(),
    other => format!("ATTENTION_MASK_TYPE_UNKNOWN({other})"),
  }
}

fn sampler_type_name(raw: i32) -> String {
  match raw {
    0 => "TYPE_UNSPECIFIED".to_owned(),
    1 => "TOP_K".to_owned(),
    2 => "TOP_P".to_owned(),
    3 => "GREEDY".to_owned(),
    other => format!("TYPE_UNKNOWN({other})"),
  }
}

fn sampler_backend_name(raw: i32) -> String {
  match raw {
    0 => "UNSPECIFIED".to_owned(),
    1 => "CPU".to_owned(),
    2 => "GPU".to_owned(),
    other => format!("UNKNOWN({other})"),
  }
}

/// Wire-level `prost` message definitions matching `schemas/proto/*.proto` field tags exactly.
/// Kept internal so public IR types remain decoupled from protobuf wire details and require no `protoc`.
mod wire {
  use prost::Message;

  #[derive(Clone, PartialEq, Message)]
  pub struct StateBuffer {
    #[prost(string, tag = "1")]
    pub prefill_input_name: String,
    #[prost(string, tag = "2")]
    pub prefill_output_name: String,
    #[prost(string, tag = "3")]
    pub decode_input_name: String,
    #[prost(string, tag = "4")]
    pub decode_output_name: String,
    #[prost(int32, tag = "5")]
    pub policy: i32,
    #[prost(int32, tag = "6")]
    pub r#type: i32,
    #[prost(int32, optional, tag = "7")]
    pub sequence_axis: Option<i32>,
    #[prost(int32, optional, tag = "8")]
    pub minimum_sequence_length: Option<i32>,
    #[prost(int32, optional, tag = "9")]
    pub maximum_sequence_length: Option<i32>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct AttentionMaskSettings {
    #[prost(int32, optional, tag = "1")]
    pub attention_mask_type: Option<i32>,
    #[prost(int32, optional, tag = "2")]
    pub local_attention_mask_type: Option<i32>,
    #[prost(int32, optional, tag = "3")]
    pub sliding_window_size: Option<i32>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct LlmExecutorMetadata {
    #[prost(int32, optional, tag = "1")]
    pub max_history_size: Option<i32>,
    #[prost(message, repeated, tag = "2")]
    pub state_buffers: Vec<StateBuffer>,
    #[prost(message, optional, tag = "3")]
    pub attention_mask_settings: Option<AttentionMaskSettings>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct LlmNpuExecutorMetadata {
    #[prost(bool, optional, tag = "1")]
    pub enable_neon_for_npu_greedy_sampling: Option<bool>,
    #[prost(bool, optional, tag = "2")]
    pub use_hw_masking_for_npu: Option<bool>,
    #[prost(bool, optional, tag = "3")]
    pub use_hw_cache_update_for_npu: Option<bool>,
    #[prost(bool, optional, tag = "4")]
    pub use_hw_ple_for_npu: Option<bool>,
    #[prost(bool, optional, tag = "5")]
    pub enable_npu_non_greedy_sampling: Option<bool>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct ExecutorMetadata {
    #[prost(message, optional, tag = "1")]
    pub llm_executor_metadata: Option<LlmExecutorMetadata>,
    #[prost(message, optional, tag = "2")]
    pub llm_npu_executor_metadata: Option<LlmNpuExecutorMetadata>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct TokenIds {
    #[prost(int32, repeated, tag = "1")]
    pub ids: Vec<i32>,
  }

  pub mod token_union {
    use super::TokenIds;
    use prost::Oneof;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum TokenUnion {
      #[prost(message, tag = "1")]
      TokenIds(TokenIds),
      #[prost(string, tag = "2")]
      TokenStr(String),
    }
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct TokenUnion {
    #[prost(oneof = "token_union::TokenUnion", tags = "1, 2")]
    pub token_union: Option<token_union::TokenUnion>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct PromptAffixes {
    #[prost(string, tag = "1")]
    pub prefix: String,
    #[prost(string, tag = "2")]
    pub suffix: String,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct PromptTemplates {
    #[prost(message, optional, tag = "1")]
    pub user: Option<PromptAffixes>,
    #[prost(message, optional, tag = "2")]
    pub model: Option<PromptAffixes>,
    #[prost(message, optional, tag = "3")]
    pub system: Option<PromptAffixes>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct SamplerParameters {
    #[prost(int32, tag = "1")]
    pub r#type: i32,
    #[prost(int32, tag = "2")]
    pub k: i32,
    #[prost(float, tag = "3")]
    pub p: f32,
    #[prost(float, tag = "4")]
    pub temperature: f32,
    #[prost(int32, optional, tag = "5")]
    pub seed: Option<i32>,
    #[prost(int32, tag = "6")]
    pub backend: i32,
    #[prost(bool, tag = "7")]
    pub compute_exact_log_probs: bool,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct Channel {
    #[prost(string, tag = "1")]
    pub channel_name: String,
    #[prost(string, tag = "2")]
    pub start: String,
    #[prost(string, tag = "3")]
    pub end: String,
    #[prost(bool, optional, tag = "4")]
    pub is_reasoning_channel: Option<bool>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct GenericModel {
    #[prost(bool, optional, tag = "3")]
    pub image_enabled: Option<bool>,
    #[prost(bool, optional, tag = "4")]
    pub audio_enabled: Option<bool>,
    #[prost(string, optional, tag = "5")]
    pub delimiter_regex: Option<String>,
    #[prost(string, optional, tag = "6")]
    pub image_token_regex: Option<String>,
    #[prost(string, optional, tag = "7")]
    pub audio_token_regex: Option<String>,
    #[prost(int32, optional, tag = "8")]
    pub image_tensor_height: Option<i32>,
    #[prost(int32, optional, tag = "9")]
    pub image_tensor_width: Option<i32>,
    #[prost(int32, optional, tag = "10")]
    pub patch_width: Option<i32>,
    #[prost(int32, optional, tag = "11")]
    pub patch_height: Option<i32>,
    #[prost(int32, optional, tag = "12")]
    pub max_num_patches: Option<i32>,
    #[prost(int32, optional, tag = "13")]
    pub pooling_kernel_size: Option<i32>,
    #[prost(message, optional, tag = "14")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "15")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(string, optional, tag = "16")]
    pub image_prefix: Option<String>,
    #[prost(string, optional, tag = "17")]
    pub image_suffix: Option<String>,
    #[prost(bool, optional, tag = "18")]
    pub add_image_end: Option<bool>,
    #[prost(bool, optional, tag = "19")]
    pub skip_mel_spectrogram_extraction: Option<bool>,
    #[prost(int32, optional, tag = "20")]
    pub audio_sample_rate_hz: Option<i32>,
    #[prost(int32, optional, tag = "21")]
    pub audio_num_channels: Option<i32>,
    #[prost(int32, optional, tag = "22")]
    pub audio_frame_length: Option<i32>,
    #[prost(int32, optional, tag = "23")]
    pub audio_hop_length: Option<i32>,
    #[prost(int32, optional, tag = "24")]
    pub audio_fft_length: Option<i32>,
    #[prost(float, optional, tag = "25")]
    pub audio_input_scale: Option<f32>,
    #[prost(float, optional, tag = "26")]
    pub audio_pre_emphasis_factor: Option<f32>,
    #[prost(int32, optional, tag = "27")]
    pub audio_num_mel_bins: Option<i32>,
    #[prost(float, optional, tag = "28")]
    pub audio_mel_low_hz: Option<f32>,
    #[prost(float, optional, tag = "29")]
    pub audio_mel_high_hz: Option<f32>,
    #[prost(float, optional, tag = "30")]
    pub audio_mel_floor: Option<f32>,
    #[prost(bool, optional, tag = "31")]
    pub audio_normalize_mel: Option<bool>,
    #[prost(bool, optional, tag = "32")]
    pub audio_add_floor_to_mel_before_log: Option<bool>,
    #[prost(bool, optional, tag = "33")]
    pub audio_semicausal_padding: Option<bool>,
    #[prost(bool, optional, tag = "34")]
    pub audio_non_zero_hanning: Option<bool>,
    #[prost(bool, optional, tag = "35")]
    pub audio_periodic_hanning: Option<bool>,
    #[prost(int32, optional, tag = "36")]
    pub audio_fft_padding_type: Option<i32>,
    #[prost(message, optional, tag = "37")]
    pub start_of_audio_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "38")]
    pub end_of_audio_token: Option<TokenUnion>,
    #[prost(string, optional, tag = "39")]
    pub audio_prefix: Option<String>,
    #[prost(string, optional, tag = "40")]
    pub audio_suffix: Option<String>,
    #[prost(bool, optional, tag = "41")]
    pub add_audio_end: Option<bool>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct Gemma3N {
    #[prost(message, optional, tag = "1")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "2")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(int32, tag = "3")]
    pub image_tensor_height: i32,
    #[prost(int32, tag = "4")]
    pub image_tensor_width: i32,
    #[prost(message, optional, tag = "5")]
    pub start_of_audio_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "6")]
    pub end_of_audio_token: Option<TokenUnion>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct FunctionGemma {
    #[prost(string, tag = "5")]
    pub code_fence_start: String,
    #[prost(string, tag = "6")]
    pub code_fence_end: String,
    #[prost(string, tag = "7")]
    pub syntax_type: String,
    #[prost(bool, tag = "8")]
    pub escape_fence_strings: bool,
    #[prost(string, tag = "9")]
    pub tool_code_regex: String,
    #[prost(string, tag = "10")]
    pub open_quote: String,
    #[prost(string, tag = "11")]
    pub close_quote: String,
    #[prost(string, tag = "12")]
    pub function_response_start: String,
    #[prost(bool, tag = "13")]
    pub use_template_for_fc_format: bool,
    #[prost(int32, tag = "14")]
    pub constraint_mode: i32,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct Gemma3 {
    #[prost(message, optional, tag = "1")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "2")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(int32, tag = "3")]
    pub image_tensor_height: i32,
    #[prost(int32, tag = "4")]
    pub image_tensor_width: i32,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct QwenToolOptions {
    #[prost(string, optional, tag = "1")]
    pub code_fence_start: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub code_fence_end: Option<String>,
    #[prost(bool, optional, tag = "3")]
    pub escape_fence_strings: Option<bool>,
    #[prost(string, optional, tag = "4")]
    pub tool_code_regex: Option<String>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct Gemma4 {
    #[prost(message, optional, tag = "1")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "2")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "3")]
    pub start_of_audio_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "4")]
    pub end_of_audio_token: Option<TokenUnion>,
    #[prost(string, tag = "5")]
    pub code_fence_start: String,
    #[prost(string, tag = "6")]
    pub code_fence_end: String,
    #[prost(string, tag = "7")]
    pub syntax_type: String,
    #[prost(bool, tag = "8")]
    pub escape_fence_strings: bool,
    #[prost(string, tag = "9")]
    pub tool_code_regex: String,
    #[prost(string, tag = "10")]
    pub open_quote: String,
    #[prost(string, tag = "11")]
    pub close_quote: String,
    #[prost(string, tag = "12")]
    pub function_response_start: String,
    #[prost(int32, tag = "14")]
    pub constraint_mode: i32,
    #[prost(int32, tag = "15")]
    pub patch_width: i32,
    #[prost(int32, tag = "16")]
    pub patch_height: i32,
    #[prost(int32, tag = "17")]
    pub max_num_patches: i32,
    #[prost(int32, tag = "18")]
    pub pooling_kernel_size: i32,
    #[prost(bool, tag = "19")]
    pub skip_mel_spectrogram_extraction: bool,
    #[prost(bool, tag = "20")]
    pub merge_patches: bool,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct FastVlm {
    #[prost(int32, tag = "3")]
    pub image_tensor_height: i32,
    #[prost(int32, tag = "4")]
    pub image_tensor_width: i32,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct Lfm2 {
    #[prost(message, optional, tag = "1")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "2")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(int32, tag = "3")]
    pub patch_width: i32,
    #[prost(int32, tag = "4")]
    pub patch_height: i32,
    #[prost(int32, tag = "5")]
    pub max_num_patches: i32,
    #[prost(int32, tag = "6")]
    pub pooling_kernel_size: i32,
    #[prost(int32, tag = "7")]
    pub image_tensor_height: i32,
    #[prost(int32, tag = "8")]
    pub image_tensor_width: i32,
    #[prost(float, repeated, tag = "9")]
    pub normalization_mean: Vec<f32>,
    #[prost(float, repeated, tag = "10")]
    pub normalization_std: Vec<f32>,
    #[prost(float, tag = "11")]
    pub normalization_rescale_factor: f32,
    #[prost(string, optional, tag = "12")]
    pub code_fence_start: Option<String>,
    #[prost(string, optional, tag = "13")]
    pub code_fence_end: Option<String>,
    #[prost(bool, optional, tag = "14")]
    pub escape_fence_strings: Option<bool>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct EmptyMarker {}

  #[derive(Clone, PartialEq, Message)]
  pub struct Qwen4 {
    #[prost(message, optional, tag = "1")]
    pub start_of_image_token: Option<TokenUnion>,
    #[prost(message, optional, tag = "2")]
    pub end_of_image_token: Option<TokenUnion>,
    #[prost(int32, tag = "3")]
    pub patch_width: i32,
    #[prost(int32, tag = "4")]
    pub patch_height: i32,
    #[prost(int32, tag = "5")]
    pub max_num_patches: i32,
    #[prost(int32, tag = "6")]
    pub pooling_kernel_size: i32,
    #[prost(int32, tag = "7")]
    pub temporal_patch_size: i32,
  }

  pub mod llm_model_type {
    use super::{
      EmptyMarker, FastVlm, FunctionGemma, Gemma3, Gemma3N, Gemma4, GenericModel, Lfm2, Qwen4,
      QwenToolOptions,
    };
    use prost::Oneof;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum ModelType {
      #[prost(message, tag = "1")]
      GenericModel(GenericModel),
      #[prost(message, tag = "2")]
      Gemma3n(Gemma3N),
      #[prost(message, tag = "3")]
      FunctionGemma(FunctionGemma),
      #[prost(message, tag = "4")]
      Gemma3(Gemma3),
      #[prost(message, tag = "5")]
      Qwen3(QwenToolOptions),
      #[prost(message, tag = "7")]
      Qwen2p5(QwenToolOptions),
      #[prost(message, tag = "8")]
      Gemma4(Gemma4),
      #[prost(message, tag = "9")]
      FastVlm(FastVlm),
      #[prost(message, tag = "11")]
      Lfm2(Lfm2),
      #[prost(message, tag = "12")]
      Minicpm5(QwenToolOptions),
      #[prost(message, tag = "13")]
      Minicpmv4(EmptyMarker),
      #[prost(message, tag = "14")]
      Qwen4(Qwen4),
    }
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct LlmModelType {
    #[prost(
      oneof = "llm_model_type::ModelType",
      tags = "1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14"
    )]
    pub model_type: Option<llm_model_type::ModelType>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct RegexSyntax {
    #[prost(string, optional, tag = "1")]
    pub tool_call_regex: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub argument_regex: Option<String>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct FcSyntax {
    #[prost(string, optional, tag = "1")]
    pub escape_tag: Option<String>,
  }

  pub mod tool_call_config {
    use super::{FcSyntax, RegexSyntax};
    use prost::Oneof;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum SyntaxConfig {
      #[prost(message, tag = "3")]
      RegexSyntax(RegexSyntax),
      #[prost(message, tag = "4")]
      FcSyntax(FcSyntax),
    }
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct ToolCallConfig {
    #[prost(string, optional, tag = "1")]
    pub fence_start: Option<String>,
    #[prost(string, optional, tag = "2")]
    pub fence_end: Option<String>,
    #[prost(oneof = "tool_call_config::SyntaxConfig", tags = "3, 4")]
    pub syntax_config: Option<tool_call_config::SyntaxConfig>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct LlmMetadata {
    #[prost(message, optional, tag = "1")]
    pub start_token: Option<TokenUnion>,
    #[prost(message, repeated, tag = "2")]
    pub stop_tokens: Vec<TokenUnion>,
    #[prost(message, optional, tag = "3")]
    pub prompt_templates: Option<PromptTemplates>,
    #[prost(message, optional, tag = "4")]
    pub sampler_params: Option<SamplerParameters>,
    #[prost(int32, tag = "5")]
    pub max_num_tokens: i32,
    #[prost(message, optional, tag = "6")]
    pub llm_model_type: Option<LlmModelType>,
    #[prost(string, optional, tag = "7")]
    pub jinja_prompt_template: Option<String>,
    #[prost(message, repeated, tag = "8")]
    pub channels: Vec<Channel>,
    #[prost(message, optional, tag = "9")]
    pub suppress_tokens: Option<TokenIds>,
    #[prost(int64, optional, tag = "10")]
    pub kv_cache_init_value: Option<i64>,
    #[prost(bool, optional, tag = "11")]
    pub supports_thinking: Option<bool>,
    #[prost(bool, optional, tag = "12")]
    pub supports_function_calling: Option<bool>,
    #[prost(message, optional, tag = "13")]
    pub pad_token: Option<TokenUnion>,
    #[prost(string, optional, tag = "14")]
    pub min_runtime_version: Option<String>,
    #[prost(message, optional, tag = "15")]
    pub tool_call_config: Option<ToolCallConfig>,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn decodes_executor_metadata_with_kv_and_linear_attention_state_buffers() {
    let raw = wire::ExecutorMetadata {
      llm_executor_metadata: Some(wire::LlmExecutorMetadata {
        max_history_size: Some(32771),
        state_buffers: vec![
          wire::StateBuffer {
            prefill_input_name: "kv_cache_k_0".to_owned(),
            prefill_output_name: "kv_cache_k_0".to_owned(),
            decode_input_name: "kv_cache_k_0".to_owned(),
            decode_output_name: "kv_cache_k_0".to_owned(),
            policy: 0,
            r#type: 1,
            sequence_axis: Some(2),
            minimum_sequence_length: None,
            maximum_sequence_length: Some(32771),
          },
          wire::StateBuffer {
            prefill_input_name: "gdn_state_0".to_owned(),
            prefill_output_name: "gdn_state_0".to_owned(),
            decode_input_name: "gdn_state_0".to_owned(),
            decode_output_name: "gdn_state_0".to_owned(),
            policy: 0,
            r#type: 5,
            sequence_axis: None,
            minimum_sequence_length: None,
            maximum_sequence_length: None,
          },
        ],
        attention_mask_settings: Some(wire::AttentionMaskSettings {
          attention_mask_type: Some(1),
          local_attention_mask_type: None,
          sliding_window_size: Some(4096),
        }),
      }),
      llm_npu_executor_metadata: Some(wire::LlmNpuExecutorMetadata {
        enable_neon_for_npu_greedy_sampling: Some(true),
        use_hw_masking_for_npu: Some(false),
        use_hw_cache_update_for_npu: None,
        use_hw_ple_for_npu: None,
        enable_npu_non_greedy_sampling: None,
      }),
    };

    let bytes = raw.encode_to_vec();
    let decoded = decode_executor_metadata(1, &bytes).expect("decode executor metadata");
    let exec = decoded.llm_executor.expect("llm_executor");
    assert_eq!(exec.max_history_size, Some(32771));
    assert_eq!(exec.state_buffers.len(), 2);
    assert_eq!(
      exec.state_buffers[0].state_type,
      StateBufferType::GlobalKeyCache
    );
    assert_eq!(exec.state_buffers[0].sequence_axis, Some(2));
    assert_eq!(
      exec.state_buffers[1].state_type,
      StateBufferType::LinearAttention
    );
    assert_eq!(exec.state_buffers[1].sequence_axis, None);
    assert_eq!(
      exec
        .attention_mask_settings
        .as_ref()
        .and_then(|a| a.sliding_window_size),
      Some(4096)
    );
    assert_eq!(
      decoded
        .llm_npu_executor
        .and_then(|n| n.enable_neon_for_npu_greedy_sampling),
      Some(true)
    );
  }

  #[test]
  fn decodes_llm_metadata_roundtrip() {
    let raw = wire::LlmMetadata {
      start_token: Some(wire::TokenUnion {
        token_union: Some(wire::token_union::TokenUnion::TokenIds(wire::TokenIds {
          ids: vec![2],
        })),
      }),
      stop_tokens: vec![wire::TokenUnion {
        token_union: Some(wire::token_union::TokenUnion::TokenStr(
          "<|im_end|>".to_owned(),
        )),
      }],
      prompt_templates: None,
      sampler_params: Some(wire::SamplerParameters {
        r#type: 2,
        k: 20,
        p: 0.95,
        temperature: 0.6,
        seed: Some(42),
        backend: 2,
        compute_exact_log_probs: false,
      }),
      max_num_tokens: 4096,
      llm_model_type: Some(wire::LlmModelType {
        model_type: Some(wire::llm_model_type::ModelType::Qwen3(
          wire::QwenToolOptions {
            code_fence_start: Some("<tool_call>".to_owned()),
            code_fence_end: Some("</tool_call>".to_owned()),
            escape_fence_strings: Some(true),
            tool_code_regex: None,
          },
        )),
      }),
      jinja_prompt_template: Some("{% for m in messages %}{{ m }}{% endfor %}".to_owned()),
      channels: vec![wire::Channel {
        channel_name: "thought".to_owned(),
        start: "<think>\n".to_owned(),
        end: "\n</think>".to_owned(),
        is_reasoning_channel: Some(true),
      }],
      suppress_tokens: None,
      kv_cache_init_value: None,
      supports_thinking: Some(true),
      supports_function_calling: Some(true),
      pad_token: None,
      min_runtime_version: Some("0.18.0".to_owned()),
      tool_call_config: None,
    };

    let bytes = raw.encode_to_vec();
    let decoded = decode_llm_metadata(0, &bytes).expect("decode llm metadata");
    assert_eq!(decoded.model_type.as_deref(), Some("qwen3"));
    assert_eq!(decoded.max_num_tokens, Some(4096));
    assert_eq!(decoded.start_token, Some(TokenSpec::Ids(vec![2])));
    assert_eq!(
      decoded.stop_tokens,
      vec![TokenSpec::Str("<|im_end|>".to_owned())]
    );
    assert_eq!(
      decoded
        .sampler_params
        .as_ref()
        .map(|s| s.sampler_type.as_str()),
      Some("TOP_P")
    );
    assert_eq!(decoded.channels.len(), 1);
    assert_eq!(decoded.channels[0].channel_name, "thought");
    assert_eq!(decoded.supports_thinking, Some(true));
    assert_eq!(decoded.min_runtime_version.as_deref(), Some("0.18.0"));
    let ltc = decoded.legacy_tool_call.expect("qwen3 legacy tool call");
    assert_eq!(ltc.code_fence_start.as_deref(), Some("<tool_call>"));
    assert_eq!(ltc.code_fence_end.as_deref(), Some("</tool_call>"));
    assert_eq!(ltc.escape_fence_strings, Some(true));
  }

  #[test]
  fn decodes_gemma4_and_generic_multimodal_preprocessors() {
    let gemma4_raw = wire::LlmMetadata {
      max_num_tokens: 32768,
      llm_model_type: Some(wire::LlmModelType {
        model_type: Some(wire::llm_model_type::ModelType::Gemma4(wire::Gemma4 {
          start_of_image_token: Some(wire::TokenUnion {
            token_union: Some(wire::token_union::TokenUnion::TokenStr(
              "<start_of_image>".to_owned(),
            )),
          }),
          end_of_image_token: Some(wire::TokenUnion {
            token_union: Some(wire::token_union::TokenUnion::TokenStr(
              "<end_of_image>".to_owned(),
            )),
          }),
          start_of_audio_token: Some(wire::TokenUnion {
            token_union: Some(wire::token_union::TokenUnion::TokenIds(wire::TokenIds {
              ids: vec![256000],
            })),
          }),
          end_of_audio_token: None,
          code_fence_start: "<|call|>".to_owned(),
          code_fence_end: "<|/call|>".to_owned(),
          syntax_type: "fc".to_owned(),
          escape_fence_strings: false,
          tool_code_regex: String::new(),
          open_quote: "<|\"|>".to_owned(),
          close_quote: "<|\"|>".to_owned(),
          function_response_start: "<|resp|>".to_owned(),
          constraint_mode: 2,
          patch_width: 16,
          patch_height: 16,
          max_num_patches: 1120,
          pooling_kernel_size: 3,
          skip_mel_spectrogram_extraction: true,
          merge_patches: true,
        })),
      }),
      ..Default::default()
    };

    let decoded = decode_llm_metadata(0, &gemma4_raw.encode_to_vec()).expect("decode gemma4");
    assert_eq!(decoded.model_type.as_deref(), Some("gemma4"));
    let mm = decoded.multimodal.expect("multimodal");
    let vis = mm.vision.expect("vision");
    assert_eq!(vis.patch_width, Some(16));
    assert_eq!(vis.patch_height, Some(16));
    assert_eq!(vis.max_num_patches, Some(1120));
    assert_eq!(vis.pooling_kernel_size, Some(3));
    assert_eq!(vis.merge_patches, Some(true));
    assert_eq!(
      vis.start_of_image_token,
      Some(TokenSpec::Str("<start_of_image>".to_owned()))
    );
    let aud = mm.audio.expect("audio");
    assert_eq!(aud.skip_mel_spectrogram_extraction, Some(true));
    assert_eq!(aud.start_of_audio_token, Some(TokenSpec::Ids(vec![256000])));
    let g4_tc = decoded.legacy_tool_call.expect("gemma4 legacy tool call");
    assert_eq!(g4_tc.code_fence_start.as_deref(), Some("<|call|>"));
    assert_eq!(g4_tc.syntax_type.as_deref(), Some("fc"));
    assert_eq!(g4_tc.open_quote.as_deref(), Some("<|\"|>"));
    assert_eq!(
      g4_tc.constraint_mode.as_deref(),
      Some("CONSTRAINT_MODE_FUNCTION_CALL_ONLY")
    );

    let generic_raw = wire::LlmMetadata {
      llm_model_type: Some(wire::LlmModelType {
        model_type: Some(wire::llm_model_type::ModelType::GenericModel(
          wire::GenericModel {
            image_enabled: Some(true),
            audio_enabled: Some(true),
            delimiter_regex: Some("(<image>|<audio>)".to_owned()),
            image_token_regex: Some("<image>".to_owned()),
            audio_token_regex: Some("<audio>".to_owned()),
            image_tensor_height: Some(384),
            image_tensor_width: Some(384),
            image_prefix: Some("\n\n".to_owned()),
            image_suffix: Some("\n\n".to_owned()),
            add_image_end: Some(true),
            audio_sample_rate_hz: Some(16000),
            audio_input_scale: Some(1.0),
            audio_pre_emphasis_factor: Some(0.97),
            audio_num_mel_bins: Some(128),
            audio_mel_floor: Some(1e-5),
            audio_normalize_mel: Some(true),
            audio_add_floor_to_mel_before_log: Some(true),
            audio_semicausal_padding: Some(true),
            audio_non_zero_hanning: Some(false),
            audio_periodic_hanning: Some(true),
            audio_fft_padding_type: Some(2),
            audio_prefix: Some("<aud>".to_owned()),
            audio_suffix: Some("</aud>".to_owned()),
            add_audio_end: Some(true),
            ..Default::default()
          },
        )),
      }),
      ..Default::default()
    };
    let generic = decode_llm_metadata(0, &generic_raw.encode_to_vec()).expect("decode generic");
    assert_eq!(
      generic.model_type.as_deref(),
      Some("generic_model(image+audio)")
    );
    let gmm = generic.multimodal.expect("generic multimodal");
    assert_eq!(gmm.delimiter_regex.as_deref(), Some("(<image>|<audio>)"));
    let gv = gmm.vision.as_ref().expect("generic vision");
    assert_eq!(gv.image_tensor_height, Some(384));
    assert_eq!(gv.image_token_regex.as_deref(), Some("<image>"));
    assert_eq!(gv.image_prefix.as_deref(), Some("\n\n"));
    assert_eq!(gv.add_image_end, Some(true));
    let ga = gmm.audio.as_ref().expect("generic audio");
    assert_eq!(ga.sample_rate_hz, Some(16000));
    assert_eq!(ga.num_mel_bins, Some(128));
    assert_eq!(ga.pre_emphasis_factor, Some(0.97));
    assert_eq!(ga.normalize_mel, Some(true));
    assert_eq!(
      ga.fft_padding_type.as_deref(),
      Some("FFT_PADDING_TYPE_CENTER")
    );
    assert_eq!(ga.audio_token_regex.as_deref(), Some("<audio>"));
    assert_eq!(ga.add_audio_end, Some(true));
  }

  #[test]
  fn decodes_qwen4_model_type_and_falls_back_on_unknown_oneof_tag() {
    // Exact wire bytes observed in Qwen4-35B-A3B LlmMetadataProto field 6 (tag 14).
    let raw_qwen4_wire: &[u8] = &[
      0x32, 0x0d, // LlmMetadata field 6 (llm_model_type), len 13
      0x72, 0x0b, // LlmModelType field 14 (qwen4), len 11
      0x18, 0x10, // field 3: patch_width = 16
      0x20, 0x10, // field 4: patch_height = 16
      0x28, 0x80, 0x12, // field 5: max_num_patches = 2304
      0x30, 0x02, // field 6: pooling_kernel_size = 2
      0x38, 0x02, // field 7: temporal_patch_size = 2
    ];
    let decoded = decode_llm_metadata(0, raw_qwen4_wire).expect("decode raw qwen4");
    assert_eq!(decoded.model_type.as_deref(), Some("qwen4"));
    let vis = decoded
      .multimodal
      .and_then(|mm| mm.vision)
      .expect("qwen4 vision preprocessor");
    assert_eq!(vis.patch_width, Some(16));
    assert_eq!(vis.patch_height, Some(16));
    assert_eq!(vis.max_num_patches, Some(2304));
    assert_eq!(vis.pooling_kernel_size, Some(2));
    assert_eq!(vis.temporal_patch_size, Some(2));

    // Roundtrip with start/end_of_image_token populated.
    let qwen4_full = wire::LlmMetadata {
      llm_model_type: Some(wire::LlmModelType {
        model_type: Some(wire::llm_model_type::ModelType::Qwen4(wire::Qwen4 {
          start_of_image_token: Some(wire::TokenUnion {
            token_union: Some(wire::token_union::TokenUnion::TokenIds(wire::TokenIds {
              ids: vec![248_053],
            })),
          }),
          end_of_image_token: Some(wire::TokenUnion {
            token_union: Some(wire::token_union::TokenUnion::TokenIds(wire::TokenIds {
              ids: vec![248_054],
            })),
          }),
          patch_width: 16,
          patch_height: 16,
          max_num_patches: 2304,
          pooling_kernel_size: 2,
          temporal_patch_size: 2,
        })),
      }),
      ..Default::default()
    };
    let roundtrip = decode_llm_metadata(0, &qwen4_full.encode_to_vec()).expect("qwen4 roundtrip");
    let rt_vis = roundtrip
      .multimodal
      .and_then(|mm| mm.vision)
      .expect("rt vision");
    assert_eq!(
      rt_vis.start_of_image_token,
      Some(TokenSpec::Ids(vec![248_053]))
    );
    assert_eq!(
      rt_vis.end_of_image_token,
      Some(TokenSpec::Ids(vec![248_054]))
    );
    assert_eq!(rt_vis.temporal_patch_size, Some(2));

    // Unknown oneof tag 99 inside field 6: key = (99 << 3) | 2 = 794 = [0x9a, 0x06], empty submsg [0x00].
    let raw_unknown_tag: &[u8] = &[0x32, 0x03, 0x9a, 0x06, 0x00];
    let unknown = decode_llm_metadata(0, raw_unknown_tag).expect("decode unknown tag");
    assert_eq!(unknown.model_type.as_deref(), Some("unknown(tag=99)"));

    // Empty field 6 submessage stays None (no fake unknown tag).
    let raw_empty_mt: &[u8] = &[0x32, 0x00];
    let empty = decode_llm_metadata(0, raw_empty_mt).expect("decode empty model_type");
    assert_eq!(empty.model_type, None);
  }
}
