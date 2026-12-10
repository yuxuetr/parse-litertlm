mod lm;
mod memory;
mod multimodal;
mod pipeline;
mod quant;
mod types;
mod vision;

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::container::FormatVersion;
use crate::dag::{ContainerDag, DecodedCustomOptions, ModelDag};
use crate::error::ParseError;

pub use types::*;

use lm::analyze_language_model;
use memory::estimate_memory_footprint;
use multimodal::{analyze_audio_encoder, analyze_mtp_drafter, analyze_multimodal_adapter};
use pipeline::{
  backend_matches, collect_default_unselected_variants, collect_same_role_siblings,
  find_model_by_role, infer_pipeline_edges,
};
use quant::build_components_and_quant_summary;
use vision::{analyze_per_layer_embedder, analyze_vision_encoder};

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

  let audio_frontend = find_model_by_role(active_models, ComponentRole::AudioFrontend);
  let audio_adapter = find_model_by_role(active_models, ComponentRole::AudioAdapter);
  let audio_encoder = find_model_by_role(active_models, ComponentRole::AudioEncoder)
    .and_then(|m| analyze_audio_encoder(m, audio_frontend, audio_adapter));

  let per_layer_embedder = find_model_by_role(active_models, ComponentRole::PerLayerEmbedder)
    .map(analyze_per_layer_embedder);

  let mtp_drafter =
    find_model_by_role(active_models, ComponentRole::MtpDrafter).and_then(analyze_mtp_drafter);

  let mut adapters = Vec::new();
  if let Some(va) = vision_adapter
    && let Some(parsed) = analyze_multimodal_adapter(va, ComponentRole::VisionAdapter)
  {
    adapters.push(parsed);
  }
  if let Some(aa) = audio_adapter
    && let Some(parsed) = analyze_multimodal_adapter(aa, ComponentRole::AudioAdapter)
  {
    adapters.push(parsed);
  }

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
    audio_encoder,
    per_layer_embedder,
    mtp_drafter,
    adapters,
    quantization_summary,
    memory_estimate,
    config_reconciliation: None,
  }
}

/// Analyzes a standalone TFLite [`ModelDag`] (without an outer `.litertlm` container).
pub fn analyze_standalone_model(model: &ModelDag) -> ArchitectureReport {
  let (components, quantization_summary) = build_components_and_quant_summary(&[model], &[]);
  let role = ComponentRole::from_model_type(model.model_type.as_deref());
  let is_explicit_vision = role == ComponentRole::VisionEncoder
    || model.signatures.iter().any(|s| {
      s.signature_key.to_ascii_lowercase().contains("vision")
        || s
          .inputs
          .iter()
          .any(|p| matches!(p.name.as_str(), "images" | "pixel_values"))
    });
  let is_explicit_audio = role == ComponentRole::AudioEncoder
    || model.signatures.iter().any(|s| {
      let k = s.signature_key.to_ascii_lowercase();
      k.contains("audio")
        || s.inputs.iter().any(|p| {
          matches!(
            p.name.as_str(),
            "audio_mel" | "mel_spectrogram" | "input_features"
          )
        })
    });

  let (language_model, vision_encoder, audio_encoder, mtp_drafter, adapters) = match role {
    ComponentRole::MtpDrafter => (None, None, None, analyze_mtp_drafter(model), Vec::new()),
    ComponentRole::VisionAdapter | ComponentRole::AudioAdapter => (
      None,
      None,
      None,
      None,
      analyze_multimodal_adapter(model, role)
        .into_iter()
        .collect(),
    ),
    _ if is_explicit_audio => (
      None,
      None,
      analyze_audio_encoder(model, None, None),
      None,
      Vec::new(),
    ),
    _ if is_explicit_vision => (
      None,
      analyze_vision_encoder(model, None),
      None,
      None,
      Vec::new(),
    ),
    _ => {
      let lm = analyze_language_model(model, None);
      let vis = if lm.as_ref().is_none_or(|m| m.layers.is_empty()) {
        analyze_vision_encoder(model, None)
      } else {
        None
      };
      (lm, vis, None, None, Vec::new())
    }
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
    audio_encoder,
    per_layer_embedder: None,
    mtp_drafter,
    adapters,
    quantization_summary,
    memory_estimate,
    config_reconciliation: None,
  }
}

// ---------------------------------------------------------------------------
// FlexBuffers Attribute Helpers
// ---------------------------------------------------------------------------

pub(super) fn flex_map(
  opts: Option<&DecodedCustomOptions>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
  match opts? {
    DecodedCustomOptions::Flexbuffers {
      value: serde_json::Value::Object(map),
    } => Some(map),
    _ => None,
  }
}

pub(super) fn attr_i64(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<i64> {
  flex_map(opts)?.get(key)?.as_i64()
}

pub(super) fn attr_usize(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<usize> {
  attr_i64(opts, key).and_then(|v| usize::try_from(v).ok())
}

pub(super) fn attr_f64(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<f64> {
  flex_map(opts)?.get(key)?.as_f64()
}

pub(super) fn attr_bool(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<bool> {
  flex_map(opts)?.get(key)?.as_bool()
}

pub(super) fn attr_string(opts: Option<&DecodedCustomOptions>, key: &str) -> Option<String> {
  flex_map(opts)?.get(key)?.as_str().map(ToOwned::to_owned)
}

pub(super) fn collect_unique_sorted(iter: impl Iterator<Item = usize>) -> Vec<usize> {
  let set: BTreeSet<usize> = iter.collect();
  set.into_iter().collect()
}

pub(super) fn shape_numel(shape: &[i32]) -> u64 {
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

#[cfg(test)]
mod tests;
