use std::fmt;

use prost::Message as _;
use serde::Serialize;

use crate::error::ParseError;

/// Semantic kind of a stateful buffer declared in `ExecutorMetadataProto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AttentionMaskSettingsInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_mask_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub local_attention_mask_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sliding_window_size: Option<i32>,
}

/// Decoded `LlmExecutorMetadata` message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LlmExecutorMetadataInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_history_size: Option<i32>,
  pub state_buffers: Vec<StateBufferSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attention_mask_settings: Option<AttentionMaskSettingsInfo>,
}

/// Decoded `LlmNpuExecutorMetadata` message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExecutorMetadataInfo {
  pub section_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_executor: Option<LlmExecutorMetadataInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub llm_npu_executor: Option<LlmNpuExecutorMetadataInfo>,
}

/// Token represented either as token ID sequence or literal string (`TokenUnion`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PromptAffixesInfo {
  pub prefix: String,
  pub suffix: String,
}

/// Role-based prompt templates (`PromptTemplates`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PromptTemplatesInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub user: Option<PromptAffixesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model: Option<PromptAffixesInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub system: Option<PromptAffixesInfo>,
}

/// Default sampling parameters (`SamplerParameters`).
#[derive(Debug, Clone, PartialEq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChannelInfo {
  pub channel_name: String,
  pub start: String,
  pub end: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub is_reasoning_channel: Option<bool>,
}

/// Tool/function call syntax configuration (`ToolCallConfig`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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

/// Decoded `LlmMetadataProto` section payload.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlmMetadataInfo {
  pub section_index: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_num_tokens: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub start_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Vec::is_empty")]
  pub stop_tokens: Vec<TokenSpec>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pad_token: Option<TokenSpec>,
  #[serde(skip_serializing_if = "Vec::is_empty")]
  pub suppress_tokens: Vec<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sampler_params: Option<SamplerParamsInfo>,
  #[serde(skip_serializing_if = "Vec::is_empty")]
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

  let model_type = raw
    .llm_model_type
    .and_then(|mt| mt.model_type)
    .map(|variant| match variant {
      wire::llm_model_type::ModelType::GenericModel(g) => {
        let mut tags = Vec::new();
        if g.image_enabled == Some(true) {
          tags.push("image");
        }
        if g.audio_enabled == Some(true) {
          tags.push("audio");
        }
        if tags.is_empty() {
          "generic_model".to_owned()
        } else {
          format!("generic_model({})", tags.join("+"))
        }
      }
      wire::llm_model_type::ModelType::Gemma3n(_) => "gemma3n".to_owned(),
      wire::llm_model_type::ModelType::FunctionGemma(_) => "function_gemma".to_owned(),
      wire::llm_model_type::ModelType::Gemma3(_) => "gemma3".to_owned(),
      wire::llm_model_type::ModelType::Qwen3(_) => "qwen3".to_owned(),
      wire::llm_model_type::ModelType::Qwen2p5(_) => "qwen2p5".to_owned(),
      wire::llm_model_type::ModelType::Gemma4(_) => "gemma4".to_owned(),
      wire::llm_model_type::ModelType::FastVlm(_) => "fast_vlm".to_owned(),
      wire::llm_model_type::ModelType::Lfm2(_) => "lfm2".to_owned(),
      wire::llm_model_type::ModelType::Minicpm5(_) => "minicpm5".to_owned(),
      wire::llm_model_type::ModelType::Minicpmv4(_) => "minicpmv4".to_owned(),
    });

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
  })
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
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct EmptyMarker {}

  pub mod llm_model_type {
    use super::{EmptyMarker, GenericModel};
    use prost::Oneof;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum ModelType {
      #[prost(message, tag = "1")]
      GenericModel(GenericModel),
      #[prost(message, tag = "2")]
      Gemma3n(EmptyMarker),
      #[prost(message, tag = "3")]
      FunctionGemma(EmptyMarker),
      #[prost(message, tag = "4")]
      Gemma3(EmptyMarker),
      #[prost(message, tag = "5")]
      Qwen3(EmptyMarker),
      #[prost(message, tag = "7")]
      Qwen2p5(EmptyMarker),
      #[prost(message, tag = "8")]
      Gemma4(EmptyMarker),
      #[prost(message, tag = "9")]
      FastVlm(EmptyMarker),
      #[prost(message, tag = "11")]
      Lfm2(EmptyMarker),
      #[prost(message, tag = "12")]
      Minicpm5(EmptyMarker),
      #[prost(message, tag = "13")]
      Minicpmv4(EmptyMarker),
    }
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct LlmModelType {
    #[prost(
      oneof = "llm_model_type::ModelType",
      tags = "1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13"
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
        model_type: Some(wire::llm_model_type::ModelType::Qwen3(wire::EmptyMarker {})),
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
  }
}
