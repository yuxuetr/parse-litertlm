use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::arch::{ArchitectureReport, FfnKind, LanguageModelArch, MixerKind, ResidualStreamKind};
use crate::error::ParseError;

/// Tri-state (plus binary-only discovery) verification outcome for one architectural field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationStatus {
  Match,
  Divergence,
  ConfigOnly,
  BinaryOnly,
}

/// One field-level comparison between the `.litertlm` binary DAG and an external HF `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationItem {
  pub field: String,
  pub status: ReconciliationStatus,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub binary_value: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub config_value: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub note: Option<String>,
}

/// Summary and full field-level reconciliation against a local HuggingFace `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigReconciliation {
  pub config_path: String,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub architectures: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  pub matches: usize,
  pub divergences: usize,
  pub config_only: usize,
  pub binary_only: usize,
  pub items: Vec<ReconciliationItem>,
}

/// Normalized subset of a HuggingFace `config.json` (flat or multimodal nested).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HfModelConfig {
  pub source_path: PathBuf,
  pub architectures: Vec<String>,
  pub model_type: Option<String>,
  pub text: HfTextConfig,
  pub vision: Option<HfVisionConfig>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub audio: Option<HfAudioConfig>,
}

/// Normalized text/backbone configuration fields.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HfTextConfig {
  pub vocab_size: Option<usize>,
  pub hidden_size: Option<usize>,
  pub num_hidden_layers: Option<usize>,
  pub num_attention_heads: Option<usize>,
  pub num_key_value_heads: Option<usize>,
  pub head_dim: Option<usize>,
  pub intermediate_size: Option<usize>,
  pub moe_intermediate_size: Option<usize>,
  pub shared_expert_intermediate_size: Option<usize>,
  pub num_experts: Option<usize>,
  pub num_experts_per_tok: Option<usize>,
  pub max_position_embeddings: Option<usize>,
  pub rms_norm_eps: Option<f64>,
  pub rope_theta: Option<f64>,
  pub partial_rotary_factor: Option<f64>,
  pub sliding_window: Option<i32>,
  pub num_kv_shared_layers: Option<usize>,
  pub layer_types: Vec<String>,
  pub tie_word_embeddings: Option<bool>,
  pub hidden_act: Option<String>,
  pub linear_conv_kernel_dim: Option<i64>,
  pub linear_num_value_heads: Option<usize>,
  pub linear_value_head_dim: Option<usize>,
  pub rope_scaling_type: Option<String>,
}

/// Normalized vision encoder configuration fields (when `vision_config` is present).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfVisionConfig {
  pub num_layers: Option<usize>,
  pub hidden_size: Option<usize>,
  pub num_heads: Option<usize>,
  pub intermediate_size: Option<usize>,
  pub patch_size: Option<usize>,
  pub spatial_merge_size: Option<usize>,
  pub temporal_patch_size: Option<usize>,
  pub out_hidden_size: Option<usize>,
}

/// Normalized audio encoder configuration fields (when `audio_config` is present).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfAudioConfig {
  pub num_layers: Option<usize>,
  pub hidden_size: Option<usize>,
  pub num_heads: Option<usize>,
  pub conv_kernel_size: Option<usize>,
  pub intermediate_size: Option<usize>,
  pub input_feat_size: Option<usize>,
  pub out_hidden_size: Option<usize>,
}

/// Resolves a local HuggingFace `config.json` file (either direct file or directory containing `config.json`)
/// and parses it into a normalized [`HfModelConfig`].
pub fn load_hf_config(path: impl AsRef<Path>) -> Result<HfModelConfig, ParseError> {
  let path_ref = path.as_ref();
  let resolved = if path_ref.is_dir() {
    path_ref.join("config.json")
  } else {
    path_ref.to_path_buf()
  };

  let raw_str = fs::read_to_string(&resolved).map_err(|source| ParseError::Io {
    path: resolved.clone(),
    source,
  })?;
  parse_hf_config_str(&raw_str, resolved)
}

/// Parses a HuggingFace `config.json` string into a normalized [`HfModelConfig`].
pub fn parse_hf_config_str(raw: &str, source_path: PathBuf) -> Result<HfModelConfig, ParseError> {
  let root: Value = serde_json::from_str(raw).map_err(|err| ParseError::InvalidConfigJson {
    path: source_path.clone(),
    message: err.to_string(),
  })?;
  let Some(root_obj) = root.as_object() else {
    return Err(ParseError::InvalidConfigJson {
      path: source_path,
      message: "expected top-level JSON object".to_owned(),
    });
  };

  let architectures = json_string_array(root_obj.get("architectures"));
  let model_type = json_str(root_obj.get("model_type"));

  // Multimodal models (Qwen3.5/4, Gemma 3/3n/4, etc.) nest LLM fields inside `text_config`.
  let text_obj = root_obj
    .get("text_config")
    .and_then(Value::as_object)
    .unwrap_or(root_obj);

  let rope_params = text_obj
    .get("rope_parameters")
    .and_then(Value::as_object)
    .or_else(|| root_obj.get("rope_parameters").and_then(Value::as_object));
  let rope_scaling = text_obj
    .get("rope_scaling")
    .and_then(Value::as_object)
    .or_else(|| root_obj.get("rope_scaling").and_then(Value::as_object));

  let rope_theta = json_f64(text_obj.get("rope_theta"))
    .or_else(|| rope_params.and_then(|rp| json_f64(rp.get("rope_theta"))))
    .or_else(|| {
      rope_params
        .and_then(|rp| rp.get("full_attention"))
        .and_then(Value::as_object)
        .and_then(|fa| json_f64(fa.get("rope_theta")))
    });

  let partial_rotary_factor = json_f64(text_obj.get("partial_rotary_factor"))
    .or_else(|| rope_params.and_then(|rp| json_f64(rp.get("partial_rotary_factor"))))
    .or_else(|| {
      rope_params
        .and_then(|rp| rp.get("full_attention"))
        .and_then(Value::as_object)
        .and_then(|fa| json_f64(fa.get("partial_rotary_factor")))
    });

  let rope_scaling_type = rope_scaling
    .and_then(|rs| json_str(rs.get("rope_type")).or_else(|| json_str(rs.get("type"))))
    .or_else(|| {
      rope_params.and_then(|rp| json_str(rp.get("rope_type")).or_else(|| json_str(rp.get("type"))))
    });

  let num_experts = json_usize(text_obj.get("num_experts"))
    .or_else(|| json_usize(text_obj.get("num_local_experts")))
    .or_else(|| json_usize(text_obj.get("n_routed_experts")));
  let num_experts_per_tok = json_usize(text_obj.get("num_experts_per_tok"))
    .or_else(|| json_usize(text_obj.get("top_k_experts")));

  let text = HfTextConfig {
    vocab_size: json_usize(text_obj.get("vocab_size"))
      .or_else(|| json_usize(root_obj.get("vocab_size"))),
    hidden_size: json_usize(text_obj.get("hidden_size")),
    num_hidden_layers: json_usize(text_obj.get("num_hidden_layers")),
    num_attention_heads: json_usize(text_obj.get("num_attention_heads")),
    num_key_value_heads: json_usize(text_obj.get("num_key_value_heads")),
    head_dim: json_usize(text_obj.get("head_dim")),
    intermediate_size: json_usize(text_obj.get("intermediate_size")),
    moe_intermediate_size: json_usize(text_obj.get("moe_intermediate_size")),
    shared_expert_intermediate_size: json_usize(text_obj.get("shared_expert_intermediate_size")),
    num_experts,
    num_experts_per_tok,
    max_position_embeddings: json_usize(text_obj.get("max_position_embeddings"))
      .or_else(|| json_usize(root_obj.get("max_position_embeddings"))),
    rms_norm_eps: json_f64(text_obj.get("rms_norm_eps"))
      .or_else(|| json_f64(text_obj.get("layer_norm_eps"))),
    rope_theta,
    partial_rotary_factor,
    sliding_window: json_i32(text_obj.get("sliding_window")),
    num_kv_shared_layers: json_usize(text_obj.get("num_kv_shared_layers")),
    layer_types: json_string_array(text_obj.get("layer_types")),
    tie_word_embeddings: json_bool(text_obj.get("tie_word_embeddings"))
      .or_else(|| json_bool(root_obj.get("tie_word_embeddings"))),
    hidden_act: json_str(text_obj.get("hidden_act"))
      .or_else(|| json_str(text_obj.get("hidden_activation"))),
    linear_conv_kernel_dim: json_i64(text_obj.get("linear_conv_kernel_dim")),
    linear_num_value_heads: json_usize(text_obj.get("linear_num_value_heads")),
    linear_value_head_dim: json_usize(text_obj.get("linear_value_head_dim")),
    rope_scaling_type,
  };

  let vision = root_obj
    .get("vision_config")
    .and_then(Value::as_object)
    .map(|v| HfVisionConfig {
      num_layers: json_usize(v.get("depth")).or_else(|| json_usize(v.get("num_hidden_layers"))),
      hidden_size: json_usize(v.get("hidden_size")),
      num_heads: json_usize(v.get("num_heads"))
        .or_else(|| json_usize(v.get("num_attention_heads"))),
      intermediate_size: json_usize(v.get("intermediate_size")),
      patch_size: json_usize(v.get("patch_size")),
      spatial_merge_size: json_usize(v.get("spatial_merge_size")),
      temporal_patch_size: json_usize(v.get("temporal_patch_size")),
      out_hidden_size: json_usize(v.get("out_hidden_size"))
        .or_else(|| json_usize(v.get("projection_dim"))),
    });

  let audio = root_obj
    .get("audio_config")
    .and_then(Value::as_object)
    .map(|a| HfAudioConfig {
      num_layers: json_usize(a.get("conf_num_hidden_layers"))
        .or_else(|| json_usize(a.get("encoder_layers")))
        .or_else(|| json_usize(a.get("num_hidden_layers")))
        .or_else(|| json_usize(a.get("num_layers")))
        .or_else(|| json_usize(a.get("depth"))),
      hidden_size: json_usize(a.get("hidden_size"))
        .or_else(|| json_usize(a.get("d_model")))
        .or_else(|| json_usize(a.get("conf_hidden_size"))),
      num_heads: json_usize(a.get("conf_num_attention_heads"))
        .or_else(|| json_usize(a.get("encoder_attention_heads")))
        .or_else(|| json_usize(a.get("num_attention_heads")))
        .or_else(|| json_usize(a.get("num_heads"))),
      conv_kernel_size: json_usize(a.get("conf_conv_kernel_size"))
        .or_else(|| json_usize(a.get("conv_kernel_size"))),
      intermediate_size: json_usize(a.get("conf_ffn_dim"))
        .or_else(|| json_usize(a.get("encoder_ffn_dim")))
        .or_else(|| json_usize(a.get("intermediate_size"))),
      input_feat_size: json_usize(a.get("input_feat_size"))
        .or_else(|| json_usize(a.get("num_mel_bins"))),
      out_hidden_size: json_usize(a.get("output_proj_dims"))
        .or_else(|| json_usize(a.get("out_hidden_size")))
        .or_else(|| json_usize(a.get("projection_dim"))),
    });

  Ok(HfModelConfig {
    source_path,
    architectures,
    model_type,
    text,
    vision,
    audio,
  })
}

/// Reconciles an [`ArchitectureReport`] (binary deployment truth) against an [`HfModelConfig`]
/// (upstream model repo definition) without overwriting binary facts.
pub fn reconcile_config(report: &ArchitectureReport, cfg: &HfModelConfig) -> ConfigReconciliation {
  let mut items = Vec::new();

  if !cfg.architectures.is_empty() {
    items.push(ReconciliationItem {
      field: "architectures".to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(cfg.architectures.join(", ")),
      note: Some("upstream HuggingFace model class name".to_owned()),
    });
  }
  if let Some(mt) = &cfg.model_type {
    let bin_mt = report
      .llm_metadata
      .as_ref()
      .and_then(|m| m.model_type.clone());
    items.push(ReconciliationItem {
      field: "model_type".to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: bin_mt,
      config_value: Some(mt.clone()),
      note: Some("upstream HF model_type (LiteRT-LM LlmModelType uses separate enum)".to_owned()),
    });
  }

  if let Some(lm) = &report.language_model {
    let deploy_max_tokens = report
      .llm_metadata
      .as_ref()
      .and_then(|m| m.max_num_tokens)
      .and_then(|v| usize::try_from(v).ok());
    reconcile_text_backbone(lm, &cfg.text, deploy_max_tokens, &mut items);
  }

  if let Some(tok) = &report.tokenizer {
    let emb_vocab = report
      .language_model
      .as_ref()
      .and_then(|lm| lm.dimensions.vocab_size);
    let (val, note) = match emb_vocab {
      Some(ev) if ev > tok.total_vocab_size => (
        format!(
          "{} (embedding={}, +{} padded slots)",
          tok.total_vocab_size,
          ev,
          ev - tok.total_vocab_size
        ),
        "bundled tokenizer vocabulary is padded to hardware-aligned embedding/lm_head size",
      ),
      Some(ev) if ev < tok.total_vocab_size => (
        format!("{} (embedding={})", tok.total_vocab_size, ev),
        "bundled tokenizer vocabulary exceeds model embedding matrix rows",
      ),
      _ => (
        format!(
          "{} (base={}, added={}, special={})",
          tok.total_vocab_size,
          tok.base_vocab_size,
          tok.added_tokens_count,
          tok.special_tokens_count
        ),
        "bundled tokenizer vocabulary decoded from container",
      ),
    };
    items.push(ReconciliationItem {
      field: "binary.tokenizer_vocab".to_owned(),
      status: ReconciliationStatus::BinaryOnly,
      binary_value: Some(val),
      config_value: None,
      note: Some(note.to_owned()),
    });
  }

  if let (Some(vis_bin), Some(vis_cfg)) = (&report.vision_encoder, &cfg.vision) {
    compare_opt_usize(
      &mut items,
      "vision.num_layers",
      Some(vis_bin.num_layers),
      vis_cfg.num_layers,
      None,
    );
    compare_opt_usize(
      &mut items,
      "vision.hidden_size",
      vis_bin.hidden_size,
      vis_cfg.hidden_size,
      None,
    );
    compare_opt_usize(
      &mut items,
      "vision.num_heads",
      vis_bin.num_heads,
      vis_cfg.num_heads,
      None,
    );
    compare_opt_usize(
      &mut items,
      "vision.intermediate_size",
      vis_bin.mlp_dim,
      vis_cfg.intermediate_size,
      None,
    );
    let vis_pre = report
      .llm_metadata
      .as_ref()
      .and_then(|m| m.multimodal.as_ref())
      .and_then(|mm| mm.vision.as_ref());
    let bin_patch_size = vis_pre.and_then(|vp| match (vp.patch_width, vp.patch_height) {
      (Some(w), Some(h)) if w == h => usize::try_from(w).ok(),
      (Some(w), None) => usize::try_from(w).ok(),
      (None, Some(h)) => usize::try_from(h).ok(),
      _ => None,
    });
    compare_opt_usize(
      &mut items,
      "vision.patch_size",
      bin_patch_size,
      vis_cfg.patch_size,
      None,
    );
    let bin_merge = vis_pre
      .and_then(|vp| vp.pooling_kernel_size)
      .and_then(|v| usize::try_from(v).ok());
    compare_opt_usize(
      &mut items,
      "vision.spatial_merge_size",
      bin_merge,
      vis_cfg.spatial_merge_size,
      None,
    );
    let bin_temporal = vis_pre
      .and_then(|vp| vp.temporal_patch_size)
      .and_then(|v| usize::try_from(v).ok());
    compare_opt_usize(
      &mut items,
      "vision.temporal_patch_size",
      bin_temporal,
      vis_cfg.temporal_patch_size,
      None,
    );
    if let Some(out_h) = vis_cfg.out_hidden_size {
      let bin_out = vis_bin
        .adapter_output_shape
        .as_ref()
        .and_then(|s| s.last().copied())
        .and_then(|d| usize::try_from(d).ok());
      compare_opt_usize(
        &mut items,
        "vision.out_hidden_size",
        bin_out,
        Some(out_h),
        None,
      );
    }
  } else if let Some(vis_cfg) = &cfg.vision {
    items.push(ReconciliationItem {
      field: "vision_encoder".to_owned(),
      status: ReconciliationStatus::Divergence,
      binary_value: Some("absent".to_owned()),
      config_value: Some(format!(
        "present (layers={:?}, hidden={:?})",
        vis_cfg.num_layers, vis_cfg.hidden_size
      )),
      note: Some(
        "config declares vision_config but .litertlm has no vision_encoder section".to_owned(),
      ),
    });
  }

  if let (Some(aud_bin), Some(aud_cfg)) = (&report.audio_encoder, &cfg.audio) {
    compare_opt_usize(
      &mut items,
      "audio.num_layers",
      Some(aud_bin.num_layers),
      aud_cfg.num_layers,
      None,
    );
    compare_opt_usize(
      &mut items,
      "audio.hidden_size",
      aud_bin.hidden_size,
      aud_cfg.hidden_size,
      None,
    );
    compare_opt_usize(
      &mut items,
      "audio.num_heads",
      aud_bin.num_heads,
      aud_cfg.num_heads,
      None,
    );
    compare_opt_usize(
      &mut items,
      "audio.conv_kernel_size",
      aud_bin.conv_kernel_size,
      aud_cfg.conv_kernel_size,
      None,
    );
    compare_opt_usize(
      &mut items,
      "audio.intermediate_size",
      aud_bin.ffn_dim,
      aud_cfg.intermediate_size,
      None,
    );
    let bin_mel_bins = report
      .llm_metadata
      .as_ref()
      .and_then(|m| m.multimodal.as_ref())
      .and_then(|mm| mm.audio.as_ref())
      .and_then(|a| a.num_mel_bins)
      .and_then(|v| usize::try_from(v).ok())
      .or_else(|| {
        aud_bin
          .input_shapes
          .values()
          .find_map(|s| s.last().copied().and_then(|d| usize::try_from(d).ok()))
      });
    compare_opt_usize(
      &mut items,
      "audio.input_feat_size",
      bin_mel_bins,
      aud_cfg.input_feat_size,
      None,
    );
    if let Some(out_h) = aud_cfg.out_hidden_size {
      let bin_out = aud_bin
        .adapter_output_shape
        .as_ref()
        .or(aud_bin.output_shape.as_ref())
        .and_then(|s| s.last().copied())
        .and_then(|d| usize::try_from(d).ok());
      compare_opt_usize(
        &mut items,
        "audio.out_hidden_size",
        bin_out,
        Some(out_h),
        None,
      );
    }
  } else if let Some(aud_cfg) = &cfg.audio {
    items.push(ReconciliationItem {
      field: "audio_encoder".to_owned(),
      status: ReconciliationStatus::Divergence,
      binary_value: Some("absent".to_owned()),
      config_value: Some(format!(
        "present (layers={:?}, hidden={:?})",
        aud_cfg.num_layers, aud_cfg.hidden_size
      )),
      note: Some(
        "config declares audio_config but .litertlm has no audio_encoder section".to_owned(),
      ),
    });
  }

  let mut matches = 0;
  let mut divergences = 0;
  let mut config_only = 0;
  let mut binary_only = 0;
  for item in &items {
    match item.status {
      ReconciliationStatus::Match => matches += 1,
      ReconciliationStatus::Divergence => divergences += 1,
      ReconciliationStatus::ConfigOnly => config_only += 1,
      ReconciliationStatus::BinaryOnly => binary_only += 1,
    }
  }

  ConfigReconciliation {
    config_path: cfg.source_path.display().to_string(),
    architectures: cfg.architectures.clone(),
    model_type: cfg.model_type.clone(),
    matches,
    divergences,
    config_only,
    binary_only,
    items,
  }
}

fn reconcile_text_backbone(
  lm: &LanguageModelArch,
  cfg: &HfTextConfig,
  deploy_max_num_tokens: Option<usize>,
  items: &mut Vec<ReconciliationItem>,
) {
  compare_opt_usize(
    items,
    "text.num_hidden_layers",
    Some(lm.dimensions.num_layers),
    cfg.num_hidden_layers,
    None,
  );
  compare_opt_usize(
    items,
    "text.hidden_size",
    lm.dimensions.hidden_size,
    cfg.hidden_size,
    None,
  );
  compare_opt_usize(
    items,
    "text.vocab_size",
    lm.dimensions.vocab_size,
    cfg.vocab_size,
    None,
  );

  // Attention head counts (filter out GatedDeltaNet value heads when comparing softmax attention heads).
  let attn_heads: Vec<usize> = lm
    .layers
    .iter()
    .filter(|l| {
      matches!(
        l.mixer.kind,
        MixerKind::FullAttention | MixerKind::SlidingWindowAttention | MixerKind::SparseAttention
      )
    })
    .filter_map(|l| l.mixer.num_heads)
    .collect::<BTreeSet<_>>()
    .into_iter()
    .collect();
  compare_single_or_set_usize(
    items,
    "text.num_attention_heads",
    &attn_heads,
    cfg.num_attention_heads,
  );
  compare_single_or_set_usize(
    items,
    "text.num_key_value_heads",
    &lm.dimensions.kv_heads,
    cfg.num_key_value_heads,
  );

  let attn_head_dims: Vec<usize> = lm
    .layers
    .iter()
    .filter(|l| {
      matches!(
        l.mixer.kind,
        MixerKind::FullAttention | MixerKind::SlidingWindowAttention | MixerKind::SparseAttention
      )
    })
    .filter_map(|l| l.mixer.head_dim)
    .collect::<BTreeSet<_>>()
    .into_iter()
    .collect();
  compare_single_or_set_usize(items, "text.head_dim", &attn_head_dims, cfg.head_dim);

  // Dense MLP intermediate size vs MoE expert intermediate size.
  let dense_inter: Vec<usize> = lm
    .layers
    .iter()
    .filter_map(|l| l.ffn.as_ref())
    .filter(|f| f.kind != FfnKind::MoE)
    .filter_map(|f| f.intermediate_size)
    .collect::<BTreeSet<_>>()
    .into_iter()
    .collect();
  if cfg.moe_intermediate_size.is_none() {
    compare_single_or_set_usize(
      items,
      "text.intermediate_size",
      &dense_inter,
      cfg.intermediate_size,
    );
  }

  let moe_info = lm
    .layers
    .iter()
    .find_map(|l| l.ffn.as_ref().and_then(|f| f.moe.as_ref()));
  if moe_info.is_some() || cfg.num_experts.is_some() {
    compare_opt_usize(
      items,
      "text.num_experts",
      moe_info.and_then(|m| m.num_experts),
      cfg.num_experts,
      None,
    );
    compare_opt_usize(
      items,
      "text.num_experts_per_tok",
      moe_info.and_then(|m| m.num_active_experts),
      cfg.num_experts_per_tok,
      None,
    );
    compare_opt_usize(
      items,
      "text.moe_intermediate_size",
      moe_info.and_then(|m| m.expert_intermediate_size),
      cfg.moe_intermediate_size,
      None,
    );
    compare_opt_usize(
      items,
      "text.shared_expert_intermediate_size",
      moe_info.and_then(|m| m.shared_expert.as_ref().and_then(|s| s.intermediate_size)),
      cfg.shared_expert_intermediate_size,
      None,
    );
  }

  // Linear attention (Gated DeltaNet) dimensions when present.
  let gdn_info = lm.layers.iter().find_map(|l| l.mixer.gated_delta.as_ref());
  if gdn_info.is_some() || cfg.linear_conv_kernel_dim.is_some() {
    compare_opt_i64(
      items,
      "text.linear_conv_kernel_dim",
      gdn_info.and_then(|g| g.conv_kernel),
      cfg.linear_conv_kernel_dim,
    );
    compare_opt_usize(
      items,
      "text.linear_num_value_heads",
      gdn_info.and_then(|g| g.num_v_heads),
      cfg.linear_num_value_heads,
      None,
    );
    compare_opt_usize(
      items,
      "text.linear_value_head_dim",
      gdn_info.and_then(|g| g.head_dim),
      cfg.linear_value_head_dim,
      None,
    );
  }

  // Distinctly label all three context-length quantities:
  // 1) HF config max_position_embeddings, 2) physical KV cache allocated slots,
  // 3) deployment runtime limit (LlmMetadataProto.max_num_tokens).
  const KV_SLOT_PADDING_MAX: usize = 64;
  if let (Some(bin_ctx), Some(cfg_ctx)) = (
    lm.dimensions.max_context_length,
    cfg.max_position_embeddings,
  ) {
    let (status, bin_val, note) = if bin_ctx == cfg_ctx {
      (
        ReconciliationStatus::Match,
        bin_ctx.to_string(),
        Some("allocated KV cache capacity equals config max_position_embeddings".to_owned()),
      )
    } else if bin_ctx > cfg_ctx && bin_ctx - cfg_ctx <= KV_SLOT_PADDING_MAX {
      let pad = bin_ctx - cfg_ctx;
      (
        ReconciliationStatus::Match,
        format!("{bin_ctx} (+{pad} alignment/padding slots)"),
        Some(format!(
          "allocated KV cache capacity ({bin_ctx}) exceeds config max_position_embeddings ({cfg_ctx}) by +{pad} padding slots"
        )),
      )
    } else if bin_ctx > cfg_ctx {
      (
        ReconciliationStatus::Divergence,
        bin_ctx.to_string(),
        Some("allocated KV cache capacity exceeds config max_position_embeddings".to_owned()),
      )
    } else {
      (
        ReconciliationStatus::Divergence,
        bin_ctx.to_string(),
        Some(
          "allocated KV cache capacity is smaller than config max_position_embeddings".to_owned(),
        ),
      )
    };
    items.push(ReconciliationItem {
      field: "text.max_position_embeddings".to_owned(),
      status,
      binary_value: Some(bin_val),
      config_value: Some(cfg_ctx.to_string()),
      note,
    });
  } else if let Some(bin_ctx) = lm.dimensions.max_context_length {
    items.push(ReconciliationItem {
      field: "binary.kv_cache_allocated_capacity".to_owned(),
      status: ReconciliationStatus::BinaryOnly,
      binary_value: Some(bin_ctx.to_string()),
      config_value: None,
      note: Some("physical KV cache buffer capacity in binary executor state".to_owned()),
    });
  }
  if let Some(deploy_ctx) = deploy_max_num_tokens {
    items.push(ReconciliationItem {
      field: "binary.deploy_max_num_tokens".to_owned(),
      status: ReconciliationStatus::BinaryOnly,
      binary_value: Some(deploy_ctx.to_string()),
      config_value: None,
      note: Some(
        "deployment runtime token budget from LlmMetadataProto.max_num_tokens (distinct from config max_position_embeddings and allocated KV cache capacity)".to_owned(),
      ),
    });
  }

  // RMSNorm epsilon (f32 tolerance).
  let bin_eps = lm
    .layers
    .iter()
    .flat_map(|l| l.mixer.norms.iter())
    .find_map(|n| n.epsilon);
  compare_opt_f64(items, "text.rms_norm_eps", bin_eps, cfg.rms_norm_eps, 1e-4);

  // RoPE theta and partial rotary factor.
  // LiteRT exports partial-RoPE max_timescale either directly (= theta) or scaled into the full
  // head_dim exponent space (= theta^(1 / partial_rotary_factor), e.g. 1e7^4 = 1e28 for p=0.25).
  let bin_rope = lm.layers.iter().find_map(|l| l.mixer.rope.as_ref());
  reconcile_rope_theta(items, bin_rope, cfg.rope_theta, cfg.partial_rotary_factor);
  compare_opt_f64(
    items,
    "text.partial_rotary_factor",
    bin_rope.and_then(|r| r.proportion),
    cfg.partial_rotary_factor,
    1e-4,
  );

  // Sliding window size & KV-shared layer count (Gemma 3/3n/4).
  let bin_sw = lm.layers.iter().find_map(|l| {
    l.mixer
      .kv_cache
      .as_ref()
      .and_then(|k| k.sliding_window_size)
  });
  if bin_sw.is_some() || cfg.sliding_window.is_some() {
    compare_opt_i64(
      items,
      "text.sliding_window",
      bin_sw.map(i64::from),
      cfg.sliding_window.map(i64::from),
    );
  }
  let bin_kv_shared = lm
    .layers
    .iter()
    .filter(|l| {
      l.mixer
        .kv_cache
        .as_ref()
        .is_some_and(|k| k.shared_from_layer.is_some())
    })
    .count();
  if bin_kv_shared > 0 || cfg.num_kv_shared_layers.is_some() {
    compare_opt_usize(
      items,
      "text.num_kv_shared_layers",
      Some(bin_kv_shared),
      cfg.num_kv_shared_layers,
      None,
    );
  }

  // Layer-by-layer hybrid schedule (`layer_types`).
  if !cfg.layer_types.is_empty() {
    reconcile_layer_types(lm, &cfg.layer_types, items);
  }

  // Tied embeddings check.
  if let Some(cfg_tie) = cfg.tie_word_embeddings {
    match lm.dimensions.tie_word_embeddings_detected {
      Some(bin_tie) => {
        let status = if bin_tie == cfg_tie {
          ReconciliationStatus::Match
        } else {
          ReconciliationStatus::Divergence
        };
        items.push(ReconciliationItem {
          field: "text.tie_word_embeddings".to_owned(),
          status,
          binary_value: Some(bin_tie.to_string()),
          config_value: Some(cfg_tie.to_string()),
          note: (bin_tie != cfg_tie).then(|| {
            "deployment split or untied embedder and lm_head buffers compared to config".to_owned()
          }),
        });
      }
      None => {
        items.push(ReconciliationItem {
          field: "text.tie_word_embeddings".to_owned(),
          status: ReconciliationStatus::ConfigOnly,
          binary_value: Some("external_embedder".to_owned()),
          config_value: Some(cfg_tie.to_string()),
          note: Some("embedder is exported in a separate TFLiteModel section".to_owned()),
        });
      }
    }
  }

  if let Some(act) = &cfg.hidden_act {
    items.push(ReconciliationItem {
      field: "text.hidden_act".to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: lm
        .layers
        .first()
        .and_then(|l| l.ffn.as_ref())
        .map(|f| format!("{:?}", f.kind)),
      config_value: Some(act.clone()),
      note: None,
    });
  }
  if let Some(rs) = &cfg.rope_scaling_type {
    items.push(ReconciliationItem {
      field: "text.rope_scaling".to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(rs.clone()),
      note: None,
    });
  }

  // Binary-only deployment/architectural discoveries not expressed in standard HF config fields.
  if lm.residual_stream.kind == ResidualStreamKind::MultiStreamHyperConnection {
    items.push(ReconciliationItem {
      field: "binary.residual_streams".to_owned(),
      status: ReconciliationStatus::BinaryOnly,
      binary_value: Some(format!(
        "{} streams (bottleneck={:?})",
        lm.residual_stream.num_streams, lm.residual_stream.bottleneck_dim
      )),
      config_value: None,
      note: Some(
        "multi-stream hyper-connection highway recovered directly from binary DAG".to_owned(),
      ),
    });
  }
  let ple_layers: Vec<usize> = lm
    .layers
    .iter()
    .filter(|l| !l.post_layer_injections.is_empty())
    .map(|l| l.layer_index)
    .collect();
  if !ple_layers.is_empty() {
    items.push(ReconciliationItem {
      field: "binary.ple_injections".to_owned(),
      status: ReconciliationStatus::BinaryOnly,
      binary_value: Some(format!("after layers {ple_layers:?}")),
      config_value: None,
      note: Some(
        "per-layer embedding residual injection recovered directly from binary DAG".to_owned(),
      ),
    });
  }
}

fn reconcile_layer_types(
  lm: &LanguageModelArch,
  cfg_types: &[String],
  items: &mut Vec<ReconciliationItem>,
) {
  if cfg_types.len() != lm.layers.len() {
    items.push(ReconciliationItem {
      field: "text.layer_types".to_owned(),
      status: ReconciliationStatus::Divergence,
      binary_value: Some(format!("{} layers", lm.layers.len())),
      config_value: Some(format!("{} layer_types", cfg_types.len())),
      note: Some("layer count differs between binary DAG and config layer_types".to_owned()),
    });
    return;
  }

  let mut mismatches = Vec::new();
  for (idx, (layer, cfg_ty)) in lm.layers.iter().zip(cfg_types).enumerate() {
    let ok = match layer.mixer.kind {
      MixerKind::GatedDeltaNet => {
        cfg_ty.contains("linear") || cfg_ty.contains("delta") || cfg_ty.contains("mamba")
      }
      MixerKind::SlidingWindowAttention => cfg_ty.contains("sliding") || cfg_ty.contains("local"),
      MixerKind::SparseAttention => {
        cfg_ty.contains("sparse") || cfg_ty.contains("full") || cfg_ty.contains("global")
      }
      MixerKind::FullAttention => {
        cfg_ty.contains("full") || cfg_ty.contains("global") || cfg_ty == "attention"
      }
      MixerKind::NpuDispatchOpaque | MixerKind::Unknown => false,
    };
    if !ok {
      mismatches.push(format!("L{idx}({:?} vs {cfg_ty})", layer.mixer.kind));
    }
  }

  if mismatches.is_empty() {
    items.push(ReconciliationItem {
      field: "text.layer_types".to_owned(),
      status: ReconciliationStatus::Match,
      binary_value: Some(format!(
        "{}/{} layers matched",
        lm.layers.len(),
        cfg_types.len()
      )),
      config_value: Some(format!("{} entries", cfg_types.len())),
      note: None,
    });
  } else {
    items.push(ReconciliationItem {
      field: "text.layer_types".to_owned(),
      status: ReconciliationStatus::Divergence,
      binary_value: Some(format!(
        "{}/{} layers diverged: {}",
        mismatches.len(),
        cfg_types.len(),
        mismatches
          .iter()
          .take(6)
          .cloned()
          .collect::<Vec<_>>()
          .join(", ")
      )),
      config_value: Some(format!("{} entries", cfg_types.len())),
      note: None,
    });
  }
}

fn compare_opt_usize(
  items: &mut Vec<ReconciliationItem>,
  field: &str,
  bin: Option<usize>,
  cfg: Option<usize>,
  note: Option<String>,
) {
  match (bin, cfg) {
    (Some(b), Some(c)) => items.push(ReconciliationItem {
      field: field.to_owned(),
      status: if b == c {
        ReconciliationStatus::Match
      } else {
        ReconciliationStatus::Divergence
      },
      binary_value: Some(b.to_string()),
      config_value: Some(c.to_string()),
      note,
    }),
    (None, Some(c)) => items.push(ReconciliationItem {
      field: field.to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(c.to_string()),
      note,
    }),
    _ => {}
  }
}

fn compare_single_or_set_usize(
  items: &mut Vec<ReconciliationItem>,
  field: &str,
  bin_set: &[usize],
  cfg: Option<usize>,
) {
  let Some(c) = cfg else {
    return;
  };
  if bin_set.is_empty() {
    items.push(ReconciliationItem {
      field: field.to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(c.to_string()),
      note: None,
    });
  } else if bin_set.len() == 1 {
    compare_opt_usize(items, field, Some(bin_set[0]), Some(c), None);
  } else {
    let status = if bin_set.contains(&c) {
      ReconciliationStatus::Match
    } else {
      ReconciliationStatus::Divergence
    };
    items.push(ReconciliationItem {
      field: field.to_owned(),
      status,
      binary_value: Some(format!("{bin_set:?}")),
      config_value: Some(c.to_string()),
      note: Some("heterogeneous across layers in binary DAG".to_owned()),
    });
  }
}

fn compare_opt_i64(
  items: &mut Vec<ReconciliationItem>,
  field: &str,
  bin: Option<i64>,
  cfg: Option<i64>,
) {
  match (bin, cfg) {
    (Some(b), Some(c)) => items.push(ReconciliationItem {
      field: field.to_owned(),
      status: if b == c {
        ReconciliationStatus::Match
      } else {
        ReconciliationStatus::Divergence
      },
      binary_value: Some(b.to_string()),
      config_value: Some(c.to_string()),
      note: None,
    }),
    (None, Some(c)) => items.push(ReconciliationItem {
      field: field.to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(c.to_string()),
      note: None,
    }),
    _ => {}
  }
}

fn reconcile_rope_theta(
  items: &mut Vec<ReconciliationItem>,
  bin_rope: Option<&crate::arch::RopeInfo>,
  cfg_theta: Option<f64>,
  cfg_partial_factor: Option<f64>,
) {
  const REL_TOL: f64 = 1e-4;
  let bin_max_ts = bin_rope.and_then(|r| r.max_timescale);
  let partial = bin_rope
    .and_then(|r| r.proportion)
    .or(cfg_partial_factor)
    .filter(|&p| p > 0.0 && p < 1.0);
  match (bin_max_ts, cfg_theta, partial) {
    (Some(ts), Some(c), Some(p)) if ts > 0.0 => {
      let direct_denom = ts.abs().max(c.abs()).max(1e-12);
      if (ts - c).abs() / direct_denom <= REL_TOL {
        items.push(ReconciliationItem {
          field: "text.rope_theta".to_owned(),
          status: ReconciliationStatus::Match,
          binary_value: Some(format!("{ts:.6e}")),
          config_value: Some(format!("{c:.6e}")),
          note: None,
        });
        return;
      }
      let eff = ts.powf(p);
      let eff_denom = eff.abs().max(c.abs()).max(1e-12);
      if (eff - c).abs() / eff_denom <= REL_TOL {
        items.push(ReconciliationItem {
          field: "text.rope_theta".to_owned(),
          status: ReconciliationStatus::Match,
          binary_value: Some(format!("{eff:.6e} (raw max_timescale={ts:.6e})")),
          config_value: Some(format!("{c:.6e}")),
          note: Some(format!(
            "scaled via partial_rotary_factor={p} (effective theta = max_timescale^p)"
          )),
        });
      } else {
        items.push(ReconciliationItem {
          field: "text.rope_theta".to_owned(),
          status: ReconciliationStatus::Divergence,
          binary_value: Some(format!("{ts:.6e} (max_timescale^p={eff:.6e})")),
          config_value: Some(format!("{c:.6e}")),
          note: Some(format!(
            "differs both directly and after partial_rotary_factor={p} scaling"
          )),
        });
      }
    }
    _ => compare_opt_f64(items, "text.rope_theta", bin_max_ts, cfg_theta, REL_TOL),
  }
}

fn compare_opt_f64(
  items: &mut Vec<ReconciliationItem>,
  field: &str,
  bin: Option<f64>,
  cfg: Option<f64>,
  rel_tol: f64,
) {
  match (bin, cfg) {
    (Some(b), Some(c)) => {
      let denom = b.abs().max(c.abs()).max(1e-12);
      let is_match = (b - c).abs() / denom <= rel_tol;
      items.push(ReconciliationItem {
        field: field.to_owned(),
        status: if is_match {
          ReconciliationStatus::Match
        } else {
          ReconciliationStatus::Divergence
        },
        binary_value: Some(format!("{b:.6e}")),
        config_value: Some(format!("{c:.6e}")),
        note: None,
      });
    }
    (None, Some(c)) => items.push(ReconciliationItem {
      field: field.to_owned(),
      status: ReconciliationStatus::ConfigOnly,
      binary_value: None,
      config_value: Some(format!("{c:.6e}")),
      note: None,
    }),
    _ => {}
  }
}

fn json_str(v: Option<&Value>) -> Option<String> {
  v?.as_str().map(ToOwned::to_owned)
}

fn json_usize(v: Option<&Value>) -> Option<usize> {
  v?.as_u64().and_then(|n| usize::try_from(n).ok())
}

fn json_i64(v: Option<&Value>) -> Option<i64> {
  v?.as_i64()
}

fn json_i32(v: Option<&Value>) -> Option<i32> {
  v?.as_i64().and_then(|n| i32::try_from(n).ok())
}

fn json_f64(v: Option<&Value>) -> Option<f64> {
  v?.as_f64()
}

fn json_bool(v: Option<&Value>) -> Option<bool> {
  v?.as_bool()
}

fn json_string_array(v: Option<&Value>) -> Vec<String> {
  v.and_then(Value::as_array)
    .map(|arr| {
      arr
        .iter()
        .filter_map(|e| e.as_str().map(ToOwned::to_owned))
        .collect()
    })
    .unwrap_or_default()
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::arch::{
    FfnBlock, GatedDeltaInfo, KvCacheInfo, LayerScheduleRun, MixerBlock, ModelDimensions, NormInfo,
    NormKind, NormPlacement, QuantizationSummary, ResidualStreamInfo, RopeInfo, SystemPipeline,
    TransformerLayerArch,
  };
  use crate::container::FormatVersion;
  use crate::proto::StateBufferType;

  #[test]
  fn parses_nested_multimodal_and_flat_hf_configs_and_reconciles() {
    let raw = r#"{
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "text_config": {
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
          "rope_theta": 10000000.0,
          "partial_rotary_factor": 0.25
        },
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128
      },
      "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "patch_size": 16,
        "spatial_merge_size": 2
      }
    }"#;

    let cfg = parse_hf_config_str(raw, PathBuf::from("config.json")).expect("parse config");
    assert_eq!(cfg.text.num_hidden_layers, Some(2));
    assert_eq!(cfg.text.num_experts, Some(256));
    assert_eq!(cfg.text.partial_rotary_factor, Some(0.25));
    assert_eq!(cfg.vision.as_ref().and_then(|v| v.num_layers), Some(27));

    let report = ArchitectureReport {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 1000,
      llm_metadata: None,
      tokenizer: Some(crate::tokenizer::TokenizerInfo {
        section_index: 0,
        format: crate::tokenizer::TokenizerFormat::HfTokenizerZlib,
        raw_section_bytes: 1024,
        uncompressed_bytes: Some(4096),
        model_type: Some("BPE".to_owned()),
        base_vocab_size: 248_044,
        added_tokens_count: 33,
        special_tokens_count: 27,
        byte_tokens_count: 0,
        total_vocab_size: 248_077,
        byte_fallback: None,
        unk_token: None,
        bos_token: None,
        eos_token: None,
        pad_token: None,
        pipeline: None,
        special_tokens: Vec::new(),
        resolved_metadata_tokens: std::collections::BTreeMap::new(),
      }),
      pipeline: SystemPipeline {
        components: Vec::new(),
        edges: Vec::new(),
      },
      language_model: Some(LanguageModelArch {
        section_index: Some(3),
        canonical_signature: "decode".to_owned(),
        canonical_subgraph: 0,
        dimensions: ModelDimensions {
          vocab_size: Some(248320),
          hidden_size: Some(2048),
          num_layers: 2,
          max_context_length: Some(1_048_588),
          attention_heads: vec![16],
          kv_heads: vec![2],
          head_dims: vec![128, 256],
          intermediate_sizes: vec![512],
          tie_word_embeddings_detected: None,
        },
        residual_stream: ResidualStreamInfo {
          kind: ResidualStreamKind::MultiStreamHyperConnection,
          num_streams: 4,
          stream_shape: vec![1, 4, 2048],
          bottleneck_dim: Some(256),
          uses_stream_write_scaling: true,
        },
        attention_mask: None,
        stem: None,
        layer_schedule: vec![LayerScheduleRun {
          count: 1,
          pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
          start_layer: 0,
          end_layer_inclusive: 0,
        }],
        layers: vec![
          TransformerLayerArch {
            layer_index: 0,
            op_range: (0, 10),
            pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
            mixer: MixerBlock {
              kind: MixerKind::GatedDeltaNet,
              op_range: (0, 5),
              num_heads: Some(32),
              num_kv_heads: None,
              head_dim: Some(128),
              qk_norm: false,
              v_norm: false,
              output_gate: true,
              attention_scale: None,
              norms: vec![NormInfo {
                kind: NormKind::RmsNorm,
                epsilon: Some(9.999_999_974_752_427e-7),
                placement: NormPlacement::Stream,
              }],
              rope: None,
              kv_cache: None,
              sparse_indexer: None,
              gated_delta: Some(GatedDeltaInfo {
                conv_kernel: Some(4),
                conv_dim: Some(8192),
                conv_use_silu: Some(true),
                num_v_heads: Some(32),
                head_dim: Some(128),
                state_shape: vec![1, 32, 128, 128],
                output_gate_type: Some("sigmoid".to_owned()),
                state_dtype: Some("float32".to_owned()),
                state_names: Vec::new(),
              }),
              projections: Vec::new(),
              composite_ops: Vec::new(),
            },
            ffn: Some(FfnBlock {
              kind: FfnKind::MoE,
              op_range: (5, 10),
              fused: true,
              intermediate_size: Some(512),
              gelu_approximate: None,
              norms: Vec::new(),
              moe: Some(crate::arch::MoeInfo {
                num_experts: Some(256),
                num_active_experts: Some(8),
                expert_intermediate_size: Some(512),
                model_dim: Some(2048),
                activation: Some("silu".to_owned()),
                weight_type: Some("int4".to_owned()),
                renormalized_top_weights: Some(true),
                shared_expert: Some(crate::arch::SharedExpertInfo {
                  intermediate_size: Some(512),
                  has_scalar_sigmoid_gate: true,
                }),
              }),
              projections: Vec::new(),
              composite_ops: Vec::new(),
            }),
            post_layer_injections: Vec::new(),
            weight_bytes: 0,
            estimated_params: 0,
            weight_quant_schemes: Vec::new(),
          },
          TransformerLayerArch {
            layer_index: 1,
            op_range: (10, 20),
            pattern_tag: "QSA(Gated)+MoE+Shared".to_owned(),
            mixer: MixerBlock {
              kind: MixerKind::SparseAttention,
              op_range: (10, 15),
              num_heads: Some(16),
              num_kv_heads: Some(2),
              head_dim: Some(256),
              qk_norm: true,
              v_norm: false,
              output_gate: true,
              attention_scale: None,
              norms: Vec::new(),
              rope: Some(RopeInfo {
                fused: true,
                max_timescale: Some(10_000_000.0),
                min_timescale: Some(1.0),
                proportion: Some(0.25),
              }),
              kv_cache: Some(KvCacheInfo {
                state_type: StateBufferType::GlobalKeyCache,
                cache_size: Some(1_048_588),
                head_size: Some(256),
                kv_cache_batch_size: Some(2),
                is_ring_buffer: Some(false),
                sliding_window_size: None,
                key_state_name: None,
                value_state_name: None,
                shared_from_layer: None,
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
          },
        ],
        head: None,
        special_operators: Vec::new(),
      }),
      vision_encoder: None,
      audio_encoder: None,
      per_layer_embedder: None,
      mtp_drafter: None,
      adapters: Vec::new(),
      unselected_variants: Vec::new(),
      quantization_summary: QuantizationSummary::default(),
      memory_estimate: None,
      config_reconciliation: None,
    };

    let rec = reconcile_config(&report, &cfg);
    // f32 epsilon (9.99999997e-7) must reconcile as Match against 1e-6.
    assert_eq!(
      rec
        .items
        .iter()
        .find(|i| i.field == "text.rms_norm_eps")
        .map(|i| i.status),
      Some(ReconciliationStatus::Match)
    );
    // 1M binary cache vs 256K config max_position_embeddings must be flagged as Divergence with note.
    let ctx_item = rec
      .items
      .iter()
      .find(|i| i.field == "text.max_position_embeddings")
      .expect("ctx item");
    assert_eq!(ctx_item.status, ReconciliationStatus::Divergence);
    assert!(
      ctx_item
        .note
        .as_deref()
        .is_some_and(|n| n.contains("exceeds"))
    );
    // layer_types 2/2 matched!
    assert_eq!(
      rec
        .items
        .iter()
        .find(|i| i.field == "text.layer_types")
        .map(|i| i.status),
      Some(ReconciliationStatus::Match)
    );
    // Missing vision encoder vs present vision_config must be flagged as Divergence.
    assert_eq!(
      rec
        .items
        .iter()
        .find(|i| i.field == "vision_encoder")
        .map(|i| i.status),
      Some(ReconciliationStatus::Divergence)
    );
    // Binary-only 4-stream hyper-connection discovery and tokenizer vocab padding must be surfaced.
    assert_eq!(
      rec
        .items
        .iter()
        .find(|i| i.field == "binary.residual_streams")
        .map(|i| i.status),
      Some(ReconciliationStatus::BinaryOnly)
    );
    let tok_item = rec
      .items
      .iter()
      .find(|i| i.field == "binary.tokenizer_vocab")
      .expect("tokenizer vocab item");
    assert_eq!(tok_item.status, ReconciliationStatus::BinaryOnly);
    assert!(
      tok_item
        .binary_value
        .as_deref()
        .is_some_and(|v| v.contains("+243 padded slots"))
    );
  }

  #[test]
  fn reconciles_vision_encoder_and_multimodal_preprocessor_fields() {
    let raw = r#"{
      "model_type": "qwen4_moe",
      "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "intermediate_size": 4304,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 1,
        "out_hidden_size": 2048
      }
    }"#;
    let cfg = parse_hf_config_str(raw, PathBuf::from("vision_config.json")).expect("parse config");
    assert_eq!(
      cfg.vision.as_ref().and_then(|v| v.temporal_patch_size),
      Some(1)
    );

    let report = ArchitectureReport {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 2048,
      llm_metadata: Some(crate::arch::ArchLlmMetadataSummary {
        model_type: Some("qwen4".to_owned()),
        max_num_tokens: Some(262_144),
        start_token: None,
        stop_tokens: Vec::new(),
        pad_token: None,
        sampler_params: None,
        supports_thinking: Some(true),
        supports_function_calling: Some(true),
        min_runtime_version: Some("0.21.0".to_owned()),
        channels: Vec::new(),
        prompt_templates: None,
        tool_call_config: None,
        legacy_tool_call: None,
        multimodal: Some(crate::proto::MultimodalPreprocessorInfo {
          delimiter_regex: None,
          vision: Some(crate::proto::VisionPreprocessorInfo {
            patch_width: Some(16),
            patch_height: Some(16),
            max_num_patches: Some(2304),
            pooling_kernel_size: Some(2),
            temporal_patch_size: Some(2),
            ..Default::default()
          }),
          audio: None,
        }),
      }),
      tokenizer: None,
      pipeline: SystemPipeline {
        components: Vec::new(),
        edges: Vec::new(),
      },
      language_model: None,
      vision_encoder: Some(crate::arch::VisionEncoderArch {
        section_index: Some(6),
        canonical_signature: "vision_768".to_owned(),
        canonical_subgraph: 0,
        num_layers: 27,
        hidden_size: Some(1152),
        num_heads: Some(16),
        head_dim: Some(72),
        mlp_dim: Some(4096), // Intentional mismatch vs 4304 in config
        mlp_activation: Some("gelu(approx)".to_owned()),
        norm_kind: Some(NormKind::LayerNorm),
        has_2d_rope: true,
        patch_count: Some(2304),
        input_shapes: Vec::new(),
        output_shape: Some(vec![1, 576, 4608]),
        adapter_section_index: Some(7),
        adapter_output_shape: Some(vec![1, 576, 2048]),
        layers: Vec::new(),
        weight_bytes: 0,
        estimated_params: 0,
      }),
      audio_encoder: None,
      per_layer_embedder: None,
      mtp_drafter: None,
      adapters: Vec::new(),
      unselected_variants: Vec::new(),
      quantization_summary: QuantizationSummary::default(),
      memory_estimate: None,
      config_reconciliation: None,
    };

    let rec = reconcile_config(&report, &cfg);
    let status_of = |field: &str| {
      rec
        .items
        .iter()
        .find(|i| i.field == field)
        .map(|i| i.status)
    };
    assert_eq!(
      status_of("vision.num_layers"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("vision.hidden_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("vision.num_heads"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("vision.intermediate_size"),
      Some(ReconciliationStatus::Divergence)
    );
    assert_eq!(
      status_of("vision.patch_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("vision.spatial_merge_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("vision.temporal_patch_size"),
      Some(ReconciliationStatus::Divergence)
    );
    assert_eq!(
      status_of("vision.out_hidden_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(rec.matches, 6);
    assert_eq!(rec.divergences, 2);
  }

  #[test]
  fn reconciles_partial_rope_timescale_and_three_context_quantities() {
    // Verify all 32 Qwen4 frequency bins (head_dim=256, p=0.25 -> rotary_dim=64) match HF theta=1e7.
    let bin_max_ts = 9.999_999e27_f64;
    let hf_theta = 1.0e7_f64;
    let partial = 0.25_f64;
    let head_dim = 256.0_f64;
    let rotary_dim = head_dim * partial;
    let mut max_rel_err = 0.0_f64;
    for i in 0..32 {
      let two_i = f64::from(i * 2);
      let bin_freq = bin_max_ts.powf(-two_i / head_dim);
      let hf_freq = hf_theta.powf(-two_i / rotary_dim);
      let rel = (bin_freq - hf_freq).abs() / hf_freq;
      if rel > max_rel_err {
        max_rel_err = rel;
      }
    }
    assert!(
      max_rel_err < 1e-6,
      "expected 32 Qwen4 partial RoPE frequencies within 1e-6, got {max_rel_err}"
    );

    let rope = RopeInfo {
      fused: true,
      max_timescale: Some(bin_max_ts),
      min_timescale: Some(1.0),
      proportion: Some(partial),
    };
    let mut ok_items = Vec::new();
    reconcile_rope_theta(&mut ok_items, Some(&rope), Some(hf_theta), Some(partial));
    assert_eq!(ok_items.len(), 1);
    assert_eq!(ok_items[0].status, ReconciliationStatus::Match);
    assert!(
      ok_items[0]
        .note
        .as_deref()
        .is_some_and(|n| n.contains("partial_rotary_factor=0.25"))
    );

    // Reverse guard: mismatched theta must still report Divergence.
    let mut bad_items = Vec::new();
    reconcile_rope_theta(&mut bad_items, Some(&rope), Some(1.0e6), Some(partial));
    assert_eq!(bad_items[0].status, ReconciliationStatus::Divergence);

    // Three distinct context quantities: config=1,048,576, KV cache=1,048,588 (+12 padding slots),
    // deployment runtime metadata max_num_tokens=262,144.
    let cfg = parse_hf_config_str(
      r#"{
        "model_type": "qwen4_moe",
        "text_config": {
          "hidden_size": 2048,
          "num_hidden_layers": 1,
          "vocab_size": 248320,
          "max_position_embeddings": 1048576,
          "rope_theta": 10000000.0,
          "partial_rotary_factor": 0.25
        }
      }"#,
      PathBuf::from("qwen4_config.json"),
    )
    .expect("parse qwen4 config");
    let lm = LanguageModelArch {
      section_index: Some(3),
      canonical_signature: "decode".to_owned(),
      canonical_subgraph: 0,
      dimensions: ModelDimensions {
        vocab_size: Some(248_320),
        hidden_size: Some(2048),
        num_layers: 1,
        max_context_length: Some(1_048_588),
        attention_heads: vec![16],
        kv_heads: vec![2],
        head_dims: vec![128, 256],
        intermediate_sizes: vec![512],
        tie_word_embeddings_detected: None,
      },
      residual_stream: ResidualStreamInfo {
        kind: ResidualStreamKind::MultiStreamHyperConnection,
        num_streams: 4,
        stream_shape: vec![1, 4, 2048],
        bottleneck_dim: Some(256),
        uses_stream_write_scaling: true,
      },
      attention_mask: None,
      stem: None,
      layer_schedule: Vec::new(),
      layers: Vec::new(),
      head: None,
      special_operators: Vec::new(),
    };
    let mut ctx_items = Vec::new();
    reconcile_text_backbone(&lm, &cfg.text, Some(262_144), &mut ctx_items);
    let max_pos = ctx_items
      .iter()
      .find(|i| i.field == "text.max_position_embeddings")
      .expect("max_position_embeddings");
    assert_eq!(max_pos.status, ReconciliationStatus::Match);
    assert!(
      max_pos
        .binary_value
        .as_deref()
        .is_some_and(|v| v.contains("+12"))
    );
    assert!(
      !max_pos
        .note
        .as_deref()
        .unwrap_or_default()
        .contains("dynamic context extension")
    );
    let deploy = ctx_items
      .iter()
      .find(|i| i.field == "binary.deploy_max_num_tokens")
      .expect("deploy_max_num_tokens");
    assert_eq!(deploy.status, ReconciliationStatus::BinaryOnly);
    assert_eq!(deploy.binary_value.as_deref(), Some("262144"));
  }

  #[test]
  fn reconciles_audio_encoder_and_audio_config_fields() {
    let raw = r#"{
      "model_type": "gemma3n",
      "audio_config": {
        "conf_num_hidden_layers": 12,
        "hidden_size": 1536,
        "conf_num_attention_heads": 8,
        "conf_conv_kernel_size": 5,
        "conf_ffn_dim": 6144,
        "input_feat_size": 128,
        "output_proj_dims": 2048
      }
    }"#;
    let cfg = parse_hf_config_str(raw, PathBuf::from("gemma3n/config.json")).expect("parse audio");
    let aud_cfg = cfg.audio.as_ref().expect("audio_config parsed");
    assert_eq!(aud_cfg.num_layers, Some(12));
    assert_eq!(aud_cfg.hidden_size, Some(1536));
    assert_eq!(aud_cfg.num_heads, Some(8));
    assert_eq!(aud_cfg.conv_kernel_size, Some(5));
    assert_eq!(aud_cfg.intermediate_size, Some(6144));
    assert_eq!(aud_cfg.input_feat_size, Some(128));
    assert_eq!(aud_cfg.out_hidden_size, Some(2048));

    let mut report = ArchitectureReport {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 4096,
      llm_metadata: Some(crate::arch::ArchLlmMetadataSummary {
        model_type: Some("gemma3n".to_owned()),
        max_num_tokens: None,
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
        multimodal: Some(crate::proto::MultimodalPreprocessorInfo {
          delimiter_regex: None,
          vision: None,
          audio: Some(crate::proto::AudioPreprocessorInfo {
            num_mel_bins: Some(128),
            ..Default::default()
          }),
        }),
      }),
      tokenizer: None,
      pipeline: SystemPipeline {
        components: Vec::new(),
        edges: Vec::new(),
      },
      unselected_variants: Vec::new(),
      language_model: None,
      vision_encoder: None,
      audio_encoder: Some(crate::arch::AudioEncoderArch {
        section_index: Some(4),
        canonical_signature: "encode_audio".to_owned(),
        canonical_subgraph: 0,
        kind: crate::arch::AudioEncoderKind::Conformer,
        num_layers: 12,
        hidden_size: Some(1536),
        num_heads: Some(8),
        head_dim: Some(192),
        ffn_dim: Some(4096), // intentional divergence vs 6144
        conv_kernel_size: Some(5),
        subsampling_conv_layers: 2,
        norm_kind: Some(NormKind::RmsNorm),
        has_relative_or_rotary_pos: true,
        input_shapes: std::collections::BTreeMap::new(),
        output_shape: Some(vec![1, 50, 1536]),
        frontend_section_index: Some(3),
        adapter_section_index: Some(5),
        adapter_output_shape: Some(vec![1, 50, 2048]),
        layers: Vec::new(),
        weight_bytes: 0,
        estimated_params: 0,
      }),
      per_layer_embedder: None,
      mtp_drafter: None,
      adapters: Vec::new(),
      quantization_summary: QuantizationSummary::default(),
      memory_estimate: None,
      config_reconciliation: None,
    };

    let rec = reconcile_config(&report, &cfg);
    let status_of = |field: &str| {
      rec
        .items
        .iter()
        .find(|i| i.field == field)
        .map(|i| i.status)
    };
    assert_eq!(
      status_of("audio.num_layers"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("audio.hidden_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("audio.num_heads"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("audio.conv_kernel_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("audio.intermediate_size"),
      Some(ReconciliationStatus::Divergence)
    );
    assert_eq!(
      status_of("audio.input_feat_size"),
      Some(ReconciliationStatus::Match)
    );
    assert_eq!(
      status_of("audio.out_hidden_size"),
      Some(ReconciliationStatus::Match)
    );

    // When binary has no audio_encoder section, audio_config must flag Divergence.
    report.audio_encoder = None;
    let rec_missing = reconcile_config(&report, &cfg);
    assert_eq!(
      rec_missing
        .items
        .iter()
        .find(|i| i.field == "audio_encoder")
        .map(|i| i.status),
      Some(ReconciliationStatus::Divergence)
    );
  }
}
