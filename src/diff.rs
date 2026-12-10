use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::arch::{
  ArchOptions, ArchitectureReport, ComponentRole, ComponentSummary, FfnBlock, LanguageModelArch,
  LayerScheduleRun, MixerBlock, MixerKind, PerLayerEmbedderArch, QuantBucket, QuantizationSummary,
  TransformerLayerArch, VisionEncoderArch, analyze_architecture_with_options,
  analyze_standalone_model,
};
use crate::dag::{ContainerDag, ModelDag, ModelMetadataEntry, ModelMetadataValue};
use crate::error::ParseError;
use crate::export::{format_bytes, format_params};
use crate::proto::{
  AttentionMaskSettingsInfo, ExecutorMetadataInfo, LlmMetadataInfo, SamplerParamsInfo,
  StateBufferSpec, StateBufferType,
};
use crate::tokenizer::{TokenizerInfo, TokenizerSpecialToken};

/// Input target for [`diff_models`] — either a `.litertlm` container or a standalone `.tflite` model.
#[derive(Debug, Clone, Copy)]
pub enum DiffInput<'a> {
  Container(&'a ContainerDag),
  Standalone(&'a ModelDag),
}

/// Selection and labeling options for model comparison.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiffOptions {
  /// Display label for side A (e.g. file path). Defaults to `"A"`.
  pub label_a: Option<String>,
  /// Display label for side B (e.g. file path). Defaults to `"B"`.
  pub label_b: Option<String>,
  /// Restrict container A to a specific `TFLiteModel` section index.
  pub section_a: Option<usize>,
  /// Restrict container B to a specific `TFLiteModel` section index.
  pub section_b: Option<usize>,
  /// Select container A variants matching this backend constraint (e.g. `gpu`, `npu`, `cpu`).
  pub backend_a: Option<String>,
  /// Select container B variants matching this backend constraint (e.g. `gpu`, `npu`, `cpu`).
  pub backend_b: Option<String>,
}

/// Classification of an item in a diff report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffStatus {
  Unchanged,
  Modified,
  Added,
  Removed,
}

/// Before/after record for a changed scalar or structured field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldChange {
  pub field: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub before: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub after: Option<String>,
}

/// Top-level container format/size delta.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerDiff {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub format_version: Option<FieldChange>,
  pub file_size_a: u64,
  pub file_size_b: u64,
  pub file_size_delta: i64,
  pub section_count_a: usize,
  pub section_count_b: usize,
}

/// Diff for one matched (or added/removed) `TFLiteModel` component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentDiff {
  pub key: String,
  pub role: ComponentRole,
  pub status: DiffStatus,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_a: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub section_b: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_a: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_b: Option<String>,
  pub weight_bytes_a: u64,
  pub weight_bytes_b: u64,
  pub weight_bytes_delta: i64,
  pub estimated_params_a: u64,
  pub estimated_params_b: u64,
  pub estimated_params_delta: i64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub signatures_added: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub signatures_removed: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub attribute_changes: Vec<FieldChange>,
}

/// Delta for one `(dtype, scheme)` quantization bucket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantBucketDiff {
  pub dtype: String,
  pub scheme: String,
  pub status: DiffStatus,
  pub tensors_a: usize,
  pub tensors_b: usize,
  pub tensors_delta: i64,
  pub bytes_a: u64,
  pub bytes_b: u64,
  pub bytes_delta: i64,
  pub logical_elements_a: u64,
  pub logical_elements_b: u64,
  pub logical_elements_delta: i64,
}

/// Aggregated quantization, weight storage, and scale-table delta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationDiff {
  pub total_unique_weight_bytes_a: u64,
  pub total_unique_weight_bytes_b: u64,
  pub weight_bytes_delta: i64,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub weight_bytes_delta_pct: Option<f64>,
  pub total_estimated_params_a: u64,
  pub total_estimated_params_b: u64,
  pub params_delta: i64,
  pub quant_scale_bytes_a: u64,
  pub quant_scale_bytes_b: u64,
  pub quant_scale_bytes_delta: i64,
  pub sparse_tensors_a: usize,
  pub sparse_tensors_b: usize,
  pub sparse_tensors_delta: i64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub quantized_bias_types_added: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub quantized_bias_types_removed: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub bucket_diffs: Vec<QuantBucketDiff>,
}

/// Count delta for a single operator opcode/display name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpCountDelta {
  pub op_name: String,
  pub count_a: usize,
  pub count_b: usize,
  pub delta: i64,
}

/// Operator histogram and NPU `DISPATCH_OP` offload ratio delta across active components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatorHistogramDiff {
  pub total_ops_a: usize,
  pub total_ops_b: usize,
  pub total_ops_delta: i64,
  pub dispatch_ops_a: usize,
  pub dispatch_ops_b: usize,
  pub dispatch_ops_delta: i64,
  pub dispatch_ratio_a: f64,
  pub dispatch_ratio_b: f64,
  pub dispatch_ratio_delta: f64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub op_deltas: Vec<OpCountDelta>,
}

/// Per-layer architecture and weight/quantization delta.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDiff {
  pub layer_index: usize,
  pub status: DiffStatus,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pattern_a: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pattern_b: Option<String>,
  pub weight_bytes_a: u64,
  pub weight_bytes_b: u64,
  pub weight_bytes_delta: i64,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub quant_schemes_a: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub quant_schemes_b: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub details: Vec<FieldChange>,
}

/// KV cache and stateful recurrent capacity delta.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheDiff {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub default_ctx_a: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub default_ctx_b: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_ctx_a: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub max_ctx_b: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sliding_window_a: Option<i32>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sliding_window_b: Option<i32>,
  pub global_kv_layers_a: usize,
  pub global_kv_layers_b: usize,
  pub swa_kv_layers_a: usize,
  pub swa_kv_layers_b: usize,
  pub kv_shared_layers_a: usize,
  pub kv_shared_layers_b: usize,
  pub gdn_layers_a: usize,
  pub gdn_layers_b: usize,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub state_buffer_changes: Vec<FieldChange>,
}

impl KvCacheDiff {
  fn has_changes(&self) -> bool {
    self.default_ctx_a != self.default_ctx_b
      || self.max_ctx_a != self.max_ctx_b
      || self.sliding_window_a != self.sliding_window_b
      || self.global_kv_layers_a != self.global_kv_layers_b
      || self.swa_kv_layers_a != self.swa_kv_layers_b
      || self.kv_shared_layers_a != self.kv_shared_layers_b
      || self.gdn_layers_a != self.gdn_layers_b
      || !self.state_buffer_changes.is_empty()
  }
}

/// Level-4 recovered neural architecture delta (dimensions, schedules, layers, KV, vision, PLE).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchitectureDiff {
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub dimension_changes: Vec<FieldChange>,
  pub schedule_changed: bool,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub schedule_a: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub schedule_b: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub layer_diffs: Vec<LayerDiff>,
  pub kv_cache: KvCacheDiff,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub vision_changes: Vec<FieldChange>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub ple_changes: Vec<FieldChange>,
}

impl ArchitectureDiff {
  fn has_changes(&self) -> bool {
    !self.dimension_changes.is_empty()
      || self.schedule_changed
      || !self.layer_diffs.is_empty()
      || self.kv_cache.has_changes()
      || !self.vision_changes.is_empty()
      || !self.ple_changes.is_empty()
  }
}

/// Metadata drift across system metadata, `LlmMetadataProto`, `ExecutorMetadataProto`, and TFLite `Model.metadata`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataDiff {
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub system_metadata: Vec<FieldChange>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub llm_metadata: Vec<FieldChange>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub executor_metadata: Vec<FieldChange>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub model_metadata: Vec<FieldChange>,
}

impl MetadataDiff {
  fn has_changes(&self) -> bool {
    !self.system_metadata.is_empty()
      || !self.llm_metadata.is_empty()
      || !self.executor_metadata.is_empty()
      || !self.model_metadata.is_empty()
  }
}

/// Tokenizer format, vocabulary, special-token, and pipeline drift.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerDiff {
  pub present_a: bool,
  pub present_b: bool,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub changes: Vec<FieldChange>,
}

impl TokenizerDiff {
  fn has_changes(&self) -> bool {
    self.present_a != self.present_b || !self.changes.is_empty()
  }
}

/// Complete structured comparison report between two `.litertlm` containers or `.tflite` models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelDiffReport {
  pub label_a: String,
  pub label_b: String,
  pub has_changes: bool,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub changed_categories: Vec<String>,
  pub container: ContainerDiff,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub components: Vec<ComponentDiff>,
  pub quantization: QuantizationDiff,
  pub operators: OperatorHistogramDiff,
  pub architecture: ArchitectureDiff,
  pub metadata: MetadataDiff,
  pub tokenizer: TokenizerDiff,
}

/// Compares two parsed `.litertlm` [`ContainerDag`]s with optional section/backend filters.
pub fn diff_containers(
  a: &ContainerDag,
  b: &ContainerDag,
  options: &DiffOptions,
) -> Result<ModelDiffReport, ParseError> {
  diff_models(DiffInput::Container(a), DiffInput::Container(b), options)
}

/// Compares two standalone `.tflite` [`ModelDag`]s.
pub fn diff_standalone_models(
  a: &ModelDag,
  b: &ModelDag,
  options: &DiffOptions,
) -> Result<ModelDiffReport, ParseError> {
  diff_models(DiffInput::Standalone(a), DiffInput::Standalone(b), options)
}

struct PreparedSide<'a> {
  container: Option<&'a ContainerDag>,
  active_models: Vec<&'a ModelDag>,
  report: ArchitectureReport,
}

fn prepare_side<'a>(
  input: DiffInput<'a>,
  section: Option<usize>,
  backend: Option<&str>,
  side_name: &str,
) -> Result<PreparedSide<'a>, ParseError> {
  match input {
    DiffInput::Container(dag) => {
      let arch_opts = ArchOptions {
        section_index: section,
        backend: backend.map(str::to_owned),
      };
      let report = analyze_architecture_with_options(dag, &arch_opts)?;
      let selected_sections: BTreeSet<Option<usize>> = report
        .pipeline
        .components
        .iter()
        .map(|c| c.section_index)
        .collect();
      let active_models: Vec<&ModelDag> = dag
        .models
        .iter()
        .filter(|m| selected_sections.contains(&m.section_index))
        .collect();
      Ok(PreparedSide {
        container: Some(dag),
        active_models,
        report,
      })
    }
    DiffInput::Standalone(model) => {
      if section.is_some() || backend.is_some() {
        return Err(ParseError::Selection(format!(
          "--section-{side_name} and --backend-{side_name} are only supported for .litertlm containers"
        )));
      }
      let report = analyze_standalone_model(model);
      Ok(PreparedSide {
        container: None,
        active_models: vec![model],
        report,
      })
    }
  }
}

/// Compares any combination of `.litertlm` containers and standalone `.tflite` models.
pub fn diff_models(
  a: DiffInput<'_>,
  b: DiffInput<'_>,
  options: &DiffOptions,
) -> Result<ModelDiffReport, ParseError> {
  let side_a = prepare_side(a, options.section_a, options.backend_a.as_deref(), "a")?;
  let side_b = prepare_side(b, options.section_b, options.backend_b.as_deref(), "b")?;

  let label_a = options.label_a.clone().unwrap_or_else(|| "A".to_owned());
  let label_b = options.label_b.clone().unwrap_or_else(|| "B".to_owned());

  let container = build_container_diff(side_a.container, side_b.container);
  let components = build_component_diffs(
    &side_a.report.pipeline.components,
    &side_b.report.pipeline.components,
  );
  let quantization = build_quantization_diff(
    &side_a.report.quantization_summary,
    &side_b.report.quantization_summary,
  );
  let operators = build_operator_diff(&side_a.active_models, &side_b.active_models);
  let architecture = build_architecture_diff(&side_a, &side_b);
  let metadata = build_metadata_diff(&side_a, &side_b);
  let tokenizer = build_tokenizer_diff(
    side_a.report.tokenizer.as_ref(),
    side_b.report.tokenizer.as_ref(),
  );

  let mut changed_categories = Vec::new();
  if container.format_version.is_some()
    || container.file_size_delta != 0
    || container.section_count_a != container.section_count_b
  {
    changed_categories.push("container".to_owned());
  }
  if components.iter().any(|c| c.status != DiffStatus::Unchanged) {
    changed_categories.push("components".to_owned());
  }
  if quantization.weight_bytes_delta != 0
    || quantization.params_delta != 0
    || quantization.quant_scale_bytes_delta != 0
    || quantization.sparse_tensors_delta != 0
    || !quantization.quantized_bias_types_added.is_empty()
    || !quantization.quantized_bias_types_removed.is_empty()
    || !quantization.bucket_diffs.is_empty()
  {
    changed_categories.push("quantization".to_owned());
  }
  if operators.total_ops_delta != 0
    || operators.dispatch_ops_delta != 0
    || !operators.op_deltas.is_empty()
  {
    changed_categories.push("operators".to_owned());
  }
  if architecture.has_changes() {
    changed_categories.push("architecture".to_owned());
  }
  if metadata.has_changes() {
    changed_categories.push("metadata".to_owned());
  }
  if tokenizer.has_changes() {
    changed_categories.push("tokenizer".to_owned());
  }

  let has_changes = !changed_categories.is_empty();

  Ok(ModelDiffReport {
    label_a,
    label_b,
    has_changes,
    changed_categories,
    container,
    components,
    quantization,
    operators,
    architecture,
    metadata,
    tokenizer,
  })
}

fn build_container_diff(a: Option<&ContainerDag>, b: Option<&ContainerDag>) -> ContainerDiff {
  let ver_a = a.map(|d| d.format_version.to_string());
  let ver_b = b.map(|d| d.format_version.to_string());
  let format_version = if ver_a != ver_b {
    Some(FieldChange {
      field: "format_version".to_owned(),
      before: ver_a,
      after: ver_b,
    })
  } else {
    None
  };
  let file_size_a = a.map_or(0, |d| d.file_size);
  let file_size_b = b.map_or(0, |d| d.file_size);
  ContainerDiff {
    format_version,
    file_size_a,
    file_size_b,
    file_size_delta: signed_delta_u64(file_size_a, file_size_b),
    section_count_a: a.map_or(0, |d| d.sections.len()),
    section_count_b: b.map_or(0, |d| d.sections.len()),
  }
}

fn component_key(comp: &ComponentSummary) -> String {
  comp
    .model_type
    .clone()
    .unwrap_or_else(|| format!("{:?}", comp.role))
}

fn build_component_diffs(a: &[ComponentSummary], b: &[ComponentSummary]) -> Vec<ComponentDiff> {
  let mut matched_b = vec![false; b.len()];
  let mut paired: Vec<(Option<usize>, Option<usize>)> = Vec::new();
  let mut unmatched_a: Vec<usize> = Vec::new();

  // Pass 1: exact match on (role, model_type, backend_constraint).
  for (ia, ca) in a.iter().enumerate() {
    if let Some((ib, _)) = b.iter().enumerate().find(|(ib, cb)| {
      !matched_b[*ib]
        && cb.role == ca.role
        && cb.model_type == ca.model_type
        && cb.backend_constraint == ca.backend_constraint
    }) {
      matched_b[ib] = true;
      paired.push((Some(ia), Some(ib)));
    } else {
      unmatched_a.push(ia);
    }
  }

  // Pass 2: match remaining components by (role, model_type) to capture backend swaps cleanly.
  let mut still_unmatched_a: Vec<usize> = Vec::new();
  for ia in unmatched_a {
    let ca = &a[ia];
    if let Some((ib, _)) = b
      .iter()
      .enumerate()
      .find(|(ib, cb)| !matched_b[*ib] && cb.role == ca.role && cb.model_type == ca.model_type)
    {
      matched_b[ib] = true;
      paired.push((Some(ia), Some(ib)));
    } else {
      still_unmatched_a.push(ia);
    }
  }

  // Pass 3: match remaining named roles (e.g. model_type renamed while keeping the same role).
  for ia in still_unmatched_a {
    let ca = &a[ia];
    if ca.role != ComponentRole::Unknown
      && let Some((ib, _)) = b
        .iter()
        .enumerate()
        .find(|(ib, cb)| !matched_b[*ib] && cb.role == ca.role)
    {
      matched_b[ib] = true;
      paired.push((Some(ia), Some(ib)));
    } else {
      paired.push((Some(ia), None));
    }
  }

  for (ib, &is_matched) in matched_b.iter().enumerate() {
    if !is_matched {
      paired.push((None, Some(ib)));
    }
  }

  let mut diffs = Vec::with_capacity(paired.len());
  for (ia_opt, ib_opt) in paired {
    match (ia_opt, ib_opt) {
      (Some(ia), Some(ib)) => {
        let ca = &a[ia];
        let cb = &b[ib];
        let sigs_a: BTreeSet<&str> = ca.signatures.iter().map(String::as_str).collect();
        let sigs_b: BTreeSet<&str> = cb.signatures.iter().map(String::as_str).collect();
        let signatures_added: Vec<String> = sigs_b
          .difference(&sigs_a)
          .map(|s| (*s).to_owned())
          .collect();
        let signatures_removed: Vec<String> = sigs_a
          .difference(&sigs_b)
          .map(|s| (*s).to_owned())
          .collect();

        let mut attribute_changes = Vec::new();
        let all_attr_keys: BTreeSet<&str> = ca
          .section_attributes
          .keys()
          .chain(cb.section_attributes.keys())
          .map(String::as_str)
          .collect();
        for key in all_attr_keys {
          let va = ca.section_attributes.get(key).map(ToString::to_string);
          let vb = cb.section_attributes.get(key).map(ToString::to_string);
          if va != vb {
            attribute_changes.push(FieldChange {
              field: key.to_owned(),
              before: va,
              after: vb,
            });
          }
        }
        if ca.model_type != cb.model_type {
          attribute_changes.push(FieldChange {
            field: "model_type".to_owned(),
            before: ca.model_type.clone(),
            after: cb.model_type.clone(),
          });
        }

        let modified = ca.backend_constraint != cb.backend_constraint
          || ca.weight_bytes != cb.weight_bytes
          || ca.estimated_params != cb.estimated_params
          || !signatures_added.is_empty()
          || !signatures_removed.is_empty()
          || !attribute_changes.is_empty();

        diffs.push(ComponentDiff {
          key: component_key(cb),
          role: cb.role,
          status: if modified {
            DiffStatus::Modified
          } else {
            DiffStatus::Unchanged
          },
          section_a: ca.section_index,
          section_b: cb.section_index,
          backend_a: ca.backend_constraint.clone(),
          backend_b: cb.backend_constraint.clone(),
          weight_bytes_a: ca.weight_bytes,
          weight_bytes_b: cb.weight_bytes,
          weight_bytes_delta: signed_delta_u64(ca.weight_bytes, cb.weight_bytes),
          estimated_params_a: ca.estimated_params,
          estimated_params_b: cb.estimated_params,
          estimated_params_delta: signed_delta_u64(ca.estimated_params, cb.estimated_params),
          signatures_added,
          signatures_removed,
          attribute_changes,
        });
      }
      (Some(ia), None) => {
        let ca = &a[ia];
        diffs.push(ComponentDiff {
          key: component_key(ca),
          role: ca.role,
          status: DiffStatus::Removed,
          section_a: ca.section_index,
          section_b: None,
          backend_a: ca.backend_constraint.clone(),
          backend_b: None,
          weight_bytes_a: ca.weight_bytes,
          weight_bytes_b: 0,
          weight_bytes_delta: signed_delta_u64(ca.weight_bytes, 0),
          estimated_params_a: ca.estimated_params,
          estimated_params_b: 0,
          estimated_params_delta: signed_delta_u64(ca.estimated_params, 0),
          signatures_added: Vec::new(),
          signatures_removed: ca.signatures.clone(),
          attribute_changes: Vec::new(),
        });
      }
      (None, Some(ib)) => {
        let cb = &b[ib];
        diffs.push(ComponentDiff {
          key: component_key(cb),
          role: cb.role,
          status: DiffStatus::Added,
          section_a: None,
          section_b: cb.section_index,
          backend_a: None,
          backend_b: cb.backend_constraint.clone(),
          weight_bytes_a: 0,
          weight_bytes_b: cb.weight_bytes,
          weight_bytes_delta: signed_delta_u64(0, cb.weight_bytes),
          estimated_params_a: 0,
          estimated_params_b: cb.estimated_params,
          estimated_params_delta: signed_delta_u64(0, cb.estimated_params),
          signatures_added: cb.signatures.clone(),
          signatures_removed: Vec::new(),
          attribute_changes: Vec::new(),
        });
      }
      (None, None) => {}
    }
  }

  diffs
}

fn build_quantization_diff(a: &QuantizationSummary, b: &QuantizationSummary) -> QuantizationDiff {
  let weight_bytes_delta =
    signed_delta_u64(a.total_unique_weight_bytes, b.total_unique_weight_bytes);
  let weight_bytes_delta_pct = if a.total_unique_weight_bytes > 0 {
    Some((weight_bytes_delta as f64 / a.total_unique_weight_bytes as f64) * 100.0)
  } else {
    None
  };

  let bias_a: BTreeSet<&str> = a.quantized_bias_types.iter().map(String::as_str).collect();
  let bias_b: BTreeSet<&str> = b.quantized_bias_types.iter().map(String::as_str).collect();
  let quantized_bias_types_added: Vec<String> = bias_b
    .difference(&bias_a)
    .map(|s| (*s).to_owned())
    .collect();
  let quantized_bias_types_removed: Vec<String> = bias_a
    .difference(&bias_b)
    .map(|s| (*s).to_owned())
    .collect();

  let map_a: BTreeMap<(&str, &str), &QuantBucket> = a
    .buckets
    .iter()
    .map(|bucket| ((bucket.dtype.as_str(), bucket.scheme.as_str()), bucket))
    .collect();
  let map_b: BTreeMap<(&str, &str), &QuantBucket> = b
    .buckets
    .iter()
    .map(|bucket| ((bucket.dtype.as_str(), bucket.scheme.as_str()), bucket))
    .collect();

  let all_keys: BTreeSet<(&str, &str)> = map_a.keys().chain(map_b.keys()).copied().collect();
  let mut bucket_diffs = Vec::new();
  for key in all_keys {
    let bucket_a = map_a.get(&key).copied();
    let bucket_b = map_b.get(&key).copied();
    let (ta, bytes_a, elems_a) = bucket_a.map_or((0, 0, 0), |x| {
      (x.unique_tensors, x.total_bytes, x.logical_elements)
    });
    let (tb, bytes_b, elems_b) = bucket_b.map_or((0, 0, 0), |x| {
      (x.unique_tensors, x.total_bytes, x.logical_elements)
    });
    let status = match (bucket_a, bucket_b) {
      (None, Some(_)) => DiffStatus::Added,
      (Some(_), None) => DiffStatus::Removed,
      (Some(_), Some(_)) if ta != tb || bytes_a != bytes_b || elems_a != elems_b => {
        DiffStatus::Modified
      }
      _ => continue,
    };
    bucket_diffs.push(QuantBucketDiff {
      dtype: key.0.to_owned(),
      scheme: key.1.to_owned(),
      status,
      tensors_a: ta,
      tensors_b: tb,
      tensors_delta: signed_delta_usize(ta, tb),
      bytes_a,
      bytes_b,
      bytes_delta: signed_delta_u64(bytes_a, bytes_b),
      logical_elements_a: elems_a,
      logical_elements_b: elems_b,
      logical_elements_delta: signed_delta_u64(elems_a, elems_b),
    });
  }
  bucket_diffs.sort_by(|x, y| {
    y.bytes_delta
      .unsigned_abs()
      .cmp(&x.bytes_delta.unsigned_abs())
      .then_with(|| x.dtype.cmp(&y.dtype))
      .then_with(|| x.scheme.cmp(&y.scheme))
  });

  QuantizationDiff {
    total_unique_weight_bytes_a: a.total_unique_weight_bytes,
    total_unique_weight_bytes_b: b.total_unique_weight_bytes,
    weight_bytes_delta,
    weight_bytes_delta_pct,
    total_estimated_params_a: a.total_estimated_params,
    total_estimated_params_b: b.total_estimated_params,
    params_delta: signed_delta_u64(a.total_estimated_params, b.total_estimated_params),
    quant_scale_bytes_a: a.quant_scale_bytes,
    quant_scale_bytes_b: b.quant_scale_bytes,
    quant_scale_bytes_delta: signed_delta_u64(a.quant_scale_bytes, b.quant_scale_bytes),
    sparse_tensors_a: a.sparse_tensors,
    sparse_tensors_b: b.sparse_tensors,
    sparse_tensors_delta: signed_delta_usize(a.sparse_tensors, b.sparse_tensors),
    quantized_bias_types_added,
    quantized_bias_types_removed,
    bucket_diffs,
  }
}

fn is_dispatch_op_name(name: &str) -> bool {
  name.contains("DISPATCH_OP") || (name.starts_with("CUSTOM:") && name.contains("DISPATCH"))
}

fn aggregate_op_histogram(models: &[&ModelDag]) -> BTreeMap<String, usize> {
  let mut hist = BTreeMap::new();
  for model in models {
    if !model.operator_histogram.is_empty() {
      for (op, &count) in &model.operator_histogram {
        *hist.entry(op.clone()).or_insert(0) += count;
      }
    } else {
      for sg in &model.subgraphs {
        for op in &sg.operators {
          *hist.entry(op.display_name.clone()).or_insert(0) += 1;
        }
      }
    }
  }
  hist
}

fn build_operator_diff(models_a: &[&ModelDag], models_b: &[&ModelDag]) -> OperatorHistogramDiff {
  let hist_a = aggregate_op_histogram(models_a);
  let hist_b = aggregate_op_histogram(models_b);

  let total_ops_a: usize = hist_a.values().sum();
  let total_ops_b: usize = hist_b.values().sum();
  let dispatch_ops_a: usize = hist_a
    .iter()
    .filter(|(k, _)| is_dispatch_op_name(k))
    .map(|(_, &v)| v)
    .sum();
  let dispatch_ops_b: usize = hist_b
    .iter()
    .filter(|(k, _)| is_dispatch_op_name(k))
    .map(|(_, &v)| v)
    .sum();

  let dispatch_ratio_a = if total_ops_a > 0 {
    dispatch_ops_a as f64 / total_ops_a as f64
  } else {
    0.0
  };
  let dispatch_ratio_b = if total_ops_b > 0 {
    dispatch_ops_b as f64 / total_ops_b as f64
  } else {
    0.0
  };

  let all_ops: BTreeSet<&str> = hist_a
    .keys()
    .chain(hist_b.keys())
    .map(String::as_str)
    .collect();
  let mut op_deltas = Vec::new();
  for op in all_ops {
    let ca = hist_a.get(op).copied().unwrap_or(0);
    let cb = hist_b.get(op).copied().unwrap_or(0);
    if ca != cb {
      op_deltas.push(OpCountDelta {
        op_name: op.to_owned(),
        count_a: ca,
        count_b: cb,
        delta: signed_delta_usize(ca, cb),
      });
    }
  }
  op_deltas.sort_by(|x, y| {
    y.delta
      .unsigned_abs()
      .cmp(&x.delta.unsigned_abs())
      .then_with(|| x.op_name.cmp(&y.op_name))
  });

  OperatorHistogramDiff {
    total_ops_a,
    total_ops_b,
    total_ops_delta: signed_delta_usize(total_ops_a, total_ops_b),
    dispatch_ops_a,
    dispatch_ops_b,
    dispatch_ops_delta: signed_delta_usize(dispatch_ops_a, dispatch_ops_b),
    dispatch_ratio_a,
    dispatch_ratio_b,
    dispatch_ratio_delta: dispatch_ratio_b - dispatch_ratio_a,
    op_deltas,
  }
}

fn build_architecture_diff(
  side_a: &PreparedSide<'_>,
  side_b: &PreparedSide<'_>,
) -> ArchitectureDiff {
  let lm_a = side_a.report.language_model.as_ref();
  let lm_b = side_b.report.language_model.as_ref();

  let mut dimension_changes = Vec::new();
  match (lm_a, lm_b) {
    (Some(la), Some(lb)) => {
      diff_lm_dimensions(&mut dimension_changes, la, lb);
    }
    (Some(_), None) => dimension_changes.push(FieldChange {
      field: "language_model".to_owned(),
      before: Some("present".to_owned()),
      after: None,
    }),
    (None, Some(_)) => dimension_changes.push(FieldChange {
      field: "language_model".to_owned(),
      before: None,
      after: Some("present".to_owned()),
    }),
    (None, None) => {}
  }

  let schedule_a = lm_a.map_or_else(Vec::new, |l| format_schedule_runs(&l.layer_schedule));
  let schedule_b = lm_b.map_or_else(Vec::new, |l| format_schedule_runs(&l.layer_schedule));
  let schedule_changed = schedule_a != schedule_b;

  let layer_diffs = build_layer_diffs(
    lm_a.map_or(&[], |l| l.layers.as_slice()),
    lm_b.map_or(&[], |l| l.layers.as_slice()),
  );

  let kv_cache = build_kv_cache_diff(side_a, side_b);
  let vision_changes = build_vision_diff(
    side_a.report.vision_encoder.as_ref(),
    side_b.report.vision_encoder.as_ref(),
  );
  let ple_changes = build_ple_diff(
    side_a.report.per_layer_embedder.as_ref(),
    side_b.report.per_layer_embedder.as_ref(),
  );

  ArchitectureDiff {
    dimension_changes,
    schedule_changed,
    schedule_a,
    schedule_b,
    layer_diffs,
    kv_cache,
    vision_changes,
    ple_changes,
  }
}

fn diff_lm_dimensions(out: &mut Vec<FieldChange>, a: &LanguageModelArch, b: &LanguageModelArch) {
  let da = &a.dimensions;
  let db = &b.dimensions;
  push_opt_diff(out, "hidden_size", da.hidden_size, db.hidden_size);
  push_opt_diff(out, "vocab_size", da.vocab_size, db.vocab_size);
  push_val_diff(out, "num_layers", da.num_layers, db.num_layers);
  push_opt_diff(
    out,
    "max_context_length",
    da.max_context_length,
    db.max_context_length,
  );
  push_debug_diff(
    out,
    "attention_heads",
    &da.attention_heads,
    &db.attention_heads,
  );
  push_debug_diff(out, "kv_heads", &da.kv_heads, &db.kv_heads);
  push_debug_diff(out, "head_dims", &da.head_dims, &db.head_dims);
  push_debug_diff(
    out,
    "intermediate_sizes",
    &da.intermediate_sizes,
    &db.intermediate_sizes,
  );
  push_opt_diff(
    out,
    "tie_word_embeddings_detected",
    da.tie_word_embeddings_detected,
    db.tie_word_embeddings_detected,
  );
  if a.residual_stream != b.residual_stream {
    out.push(FieldChange {
      field: "residual_stream".to_owned(),
      before: Some(format!(
        "{:?} (streams={}, shape={:?})",
        a.residual_stream.kind, a.residual_stream.num_streams, a.residual_stream.stream_shape
      )),
      after: Some(format!(
        "{:?} (streams={}, shape={:?})",
        b.residual_stream.kind, b.residual_stream.num_streams, b.residual_stream.stream_shape
      )),
    });
  }
  let stem_a = a.stem.as_ref().map(|s| {
    format!(
      "{:?} shape={:?} quant={}",
      s.embedding_source,
      s.embedding_shape.as_deref().unwrap_or(&[]),
      s.embedding_quant.as_deref().unwrap_or("-")
    )
  });
  let stem_b = b.stem.as_ref().map(|s| {
    format!(
      "{:?} shape={:?} quant={}",
      s.embedding_source,
      s.embedding_shape.as_deref().unwrap_or(&[]),
      s.embedding_quant.as_deref().unwrap_or("-")
    )
  });
  push_opt_str_diff(out, "stem", stem_a, stem_b);

  let head_a = a.head.as_ref().map(|h| {
    format!(
      "shape={:?} quant={} norm={:?}",
      h.lm_head_shape.as_deref().unwrap_or(&[]),
      h.lm_head_quant.as_deref().unwrap_or("-"),
      h.final_norm.as_ref().map(|n| n.kind)
    )
  });
  let head_b = b.head.as_ref().map(|h| {
    format!(
      "shape={:?} quant={} norm={:?}",
      h.lm_head_shape.as_deref().unwrap_or(&[]),
      h.lm_head_quant.as_deref().unwrap_or("-"),
      h.final_norm.as_ref().map(|n| n.kind)
    )
  });
  push_opt_str_diff(out, "lm_head", head_a, head_b);
}

fn format_schedule_runs(runs: &[LayerScheduleRun]) -> Vec<String> {
  runs
    .iter()
    .map(|r| {
      if r.start_layer == r.end_layer_inclusive {
        format!("L{} x1 {}", r.start_layer, r.pattern_tag)
      } else {
        format!(
          "L{}..L{} x{} {}",
          r.start_layer, r.end_layer_inclusive, r.count, r.pattern_tag
        )
      }
    })
    .collect()
}

fn build_layer_diffs(
  layers_a: &[TransformerLayerArch],
  layers_b: &[TransformerLayerArch],
) -> Vec<LayerDiff> {
  let max_len = layers_a.len().max(layers_b.len());
  let mut diffs = Vec::new();
  for idx in 0..max_len {
    match (layers_a.get(idx), layers_b.get(idx)) {
      (Some(la), Some(lb)) => {
        let mut details = Vec::new();
        diff_mixer(&mut details, &la.mixer, &lb.mixer);
        diff_ffn(&mut details, la.ffn.as_ref(), lb.ffn.as_ref());
        let modified = la.pattern_tag != lb.pattern_tag
          || la.weight_bytes != lb.weight_bytes
          || la.weight_quant_schemes != lb.weight_quant_schemes
          || !details.is_empty();
        if modified {
          diffs.push(LayerDiff {
            layer_index: idx,
            status: DiffStatus::Modified,
            pattern_a: Some(la.pattern_tag.clone()),
            pattern_b: Some(lb.pattern_tag.clone()),
            weight_bytes_a: la.weight_bytes,
            weight_bytes_b: lb.weight_bytes,
            weight_bytes_delta: signed_delta_u64(la.weight_bytes, lb.weight_bytes),
            quant_schemes_a: la.weight_quant_schemes.clone(),
            quant_schemes_b: lb.weight_quant_schemes.clone(),
            details,
          });
        }
      }
      (Some(la), None) => {
        diffs.push(LayerDiff {
          layer_index: idx,
          status: DiffStatus::Removed,
          pattern_a: Some(la.pattern_tag.clone()),
          pattern_b: None,
          weight_bytes_a: la.weight_bytes,
          weight_bytes_b: 0,
          weight_bytes_delta: signed_delta_u64(la.weight_bytes, 0),
          quant_schemes_a: la.weight_quant_schemes.clone(),
          quant_schemes_b: Vec::new(),
          details: Vec::new(),
        });
      }
      (None, Some(lb)) => {
        diffs.push(LayerDiff {
          layer_index: idx,
          status: DiffStatus::Added,
          pattern_a: None,
          pattern_b: Some(lb.pattern_tag.clone()),
          weight_bytes_a: 0,
          weight_bytes_b: lb.weight_bytes,
          weight_bytes_delta: signed_delta_u64(0, lb.weight_bytes),
          quant_schemes_a: Vec::new(),
          quant_schemes_b: lb.weight_quant_schemes.clone(),
          details: Vec::new(),
        });
      }
      (None, None) => {}
    }
  }
  diffs
}

fn diff_mixer(out: &mut Vec<FieldChange>, a: &MixerBlock, b: &MixerBlock) {
  if a.kind != b.kind {
    out.push(FieldChange {
      field: "mixer.kind".to_owned(),
      before: Some(format!("{:?}", a.kind)),
      after: Some(format!("{:?}", b.kind)),
    });
  }
  push_opt_diff(out, "mixer.num_heads", a.num_heads, b.num_heads);
  push_opt_diff(out, "mixer.num_kv_heads", a.num_kv_heads, b.num_kv_heads);
  push_opt_diff(out, "mixer.head_dim", a.head_dim, b.head_dim);
  push_val_diff(out, "mixer.qk_norm", a.qk_norm, b.qk_norm);
  push_val_diff(out, "mixer.output_gate", a.output_gate, b.output_gate);
  let kv_a = a.kv_cache.as_ref().map(|k| {
    (
      k.state_type,
      k.cache_size,
      k.sliding_window_size,
      k.shared_from_layer,
    )
  });
  let kv_b = b.kv_cache.as_ref().map(|k| {
    (
      k.state_type,
      k.cache_size,
      k.sliding_window_size,
      k.shared_from_layer,
    )
  });
  if kv_a != kv_b {
    out.push(FieldChange {
      field: "mixer.kv_cache".to_owned(),
      before: kv_a.map(|v| format!("{v:?}")),
      after: kv_b.map(|v| format!("{v:?}")),
    });
  }
}

fn diff_ffn(out: &mut Vec<FieldChange>, a: Option<&FfnBlock>, b: Option<&FfnBlock>) {
  match (a, b) {
    (Some(fa), Some(fb)) => {
      if fa.kind != fb.kind {
        out.push(FieldChange {
          field: "ffn.kind".to_owned(),
          before: Some(format!("{:?}", fa.kind)),
          after: Some(format!("{:?}", fb.kind)),
        });
      }
      push_opt_diff(
        out,
        "ffn.intermediate_size",
        fa.intermediate_size,
        fb.intermediate_size,
      );
      if fa.moe != fb.moe {
        out.push(FieldChange {
          field: "ffn.moe".to_owned(),
          before: fa.moe.as_ref().map(|m| {
            format!(
              "experts={:?}/{:?} inter={:?}",
              m.num_active_experts, m.num_experts, m.expert_intermediate_size
            )
          }),
          after: fb.moe.as_ref().map(|m| {
            format!(
              "experts={:?}/{:?} inter={:?}",
              m.num_active_experts, m.num_experts, m.expert_intermediate_size
            )
          }),
        });
      }
    }
    (Some(fa), None) => out.push(FieldChange {
      field: "ffn".to_owned(),
      before: Some(format!("{:?}", fa.kind)),
      after: None,
    }),
    (None, Some(fb)) => out.push(FieldChange {
      field: "ffn".to_owned(),
      before: None,
      after: Some(format!("{:?}", fb.kind)),
    }),
    (None, None) => {}
  }
}

fn count_layer_state_roles(lm: Option<&LanguageModelArch>) -> (usize, usize, usize, usize) {
  let Some(lm) = lm else {
    return (0, 0, 0, 0);
  };
  let mut global_kv = 0usize;
  let mut swa_kv = 0usize;
  let mut kv_shared = 0usize;
  let mut gdn = 0usize;
  for layer in &lm.layers {
    match layer.mixer.kind {
      MixerKind::GatedDeltaNet => gdn += 1,
      MixerKind::SlidingWindowAttention => {
        if layer
          .mixer
          .kv_cache
          .as_ref()
          .and_then(|k| k.shared_from_layer)
          .is_some()
        {
          kv_shared += 1;
        } else {
          swa_kv += 1;
        }
      }
      MixerKind::FullAttention | MixerKind::SparseAttention => {
        if layer
          .mixer
          .kv_cache
          .as_ref()
          .and_then(|k| k.shared_from_layer)
          .is_some()
        {
          kv_shared += 1;
        } else if layer.mixer.kv_cache.is_some() {
          global_kv += 1;
        }
      }
      MixerKind::NpuDispatchOpaque | MixerKind::Unknown => {}
    }
  }
  (global_kv, swa_kv, kv_shared, gdn)
}

fn summarize_state_buffers(specs: &[StateBufferSpec]) -> BTreeMap<StateBufferType, String> {
  let mut grouped: BTreeMap<StateBufferType, (usize, Option<i32>, Option<i32>)> = BTreeMap::new();
  for sb in specs {
    let entry = grouped.entry(sb.state_type).or_insert((0, None, None));
    entry.0 += 1;
    if let Some(min_len) = sb.minimum_sequence_length {
      entry.1 = Some(entry.1.map_or(min_len, |cur| cur.min(min_len)));
    }
    if let Some(max_len) = sb.maximum_sequence_length {
      entry.2 = Some(entry.2.map_or(max_len, |cur| cur.max(max_len)));
    }
  }
  grouped
    .into_iter()
    .map(|(ty, (count, min_l, max_l))| {
      let mut desc = format!("x{count}");
      if let Some(lo) = min_l {
        let _ = write!(&mut desc, " min_len={lo}");
      }
      if let Some(hi) = max_l {
        let _ = write!(&mut desc, " max_len={hi}");
      }
      (ty, desc)
    })
    .collect()
}

fn build_kv_cache_diff(side_a: &PreparedSide<'_>, side_b: &PreparedSide<'_>) -> KvCacheDiff {
  let default_ctx_a = side_a
    .report
    .llm_metadata
    .as_ref()
    .and_then(|m| m.max_num_tokens);
  let default_ctx_b = side_b
    .report
    .llm_metadata
    .as_ref()
    .and_then(|m| m.max_num_tokens);
  let max_ctx_a = side_a
    .report
    .language_model
    .as_ref()
    .and_then(|lm| lm.dimensions.max_context_length);
  let max_ctx_b = side_b
    .report
    .language_model
    .as_ref()
    .and_then(|lm| lm.dimensions.max_context_length);
  let sliding_window_a = side_a
    .report
    .language_model
    .as_ref()
    .and_then(|lm| lm.attention_mask.as_ref())
    .and_then(|am| am.sliding_window_size);
  let sliding_window_b = side_b
    .report
    .language_model
    .as_ref()
    .and_then(|lm| lm.attention_mask.as_ref())
    .and_then(|am| am.sliding_window_size);

  let (global_kv_layers_a, swa_kv_layers_a, kv_shared_layers_a, gdn_layers_a) =
    count_layer_state_roles(side_a.report.language_model.as_ref());
  let (global_kv_layers_b, swa_kv_layers_b, kv_shared_layers_b, gdn_layers_b) =
    count_layer_state_roles(side_b.report.language_model.as_ref());

  let sb_a = side_a
    .container
    .and_then(|c| c.executor_metadata.as_ref())
    .and_then(|e| e.llm_executor.as_ref())
    .map_or_else(BTreeMap::new, |le| {
      summarize_state_buffers(&le.state_buffers)
    });
  let sb_b = side_b
    .container
    .and_then(|c| c.executor_metadata.as_ref())
    .and_then(|e| e.llm_executor.as_ref())
    .map_or_else(BTreeMap::new, |le| {
      summarize_state_buffers(&le.state_buffers)
    });

  let mut state_buffer_changes = Vec::new();
  let all_types: BTreeSet<StateBufferType> = sb_a.keys().chain(sb_b.keys()).copied().collect();
  for ty in all_types {
    let va = sb_a.get(&ty).cloned();
    let vb = sb_b.get(&ty).cloned();
    if va != vb {
      state_buffer_changes.push(FieldChange {
        field: ty.to_string(),
        before: va,
        after: vb,
      });
    }
  }

  KvCacheDiff {
    default_ctx_a,
    default_ctx_b,
    max_ctx_a,
    max_ctx_b,
    sliding_window_a,
    sliding_window_b,
    global_kv_layers_a,
    global_kv_layers_b,
    swa_kv_layers_a,
    swa_kv_layers_b,
    kv_shared_layers_a,
    kv_shared_layers_b,
    gdn_layers_a,
    gdn_layers_b,
    state_buffer_changes,
  }
}

fn build_vision_diff(
  a: Option<&VisionEncoderArch>,
  b: Option<&VisionEncoderArch>,
) -> Vec<FieldChange> {
  let mut out = Vec::new();
  match (a, b) {
    (Some(va), Some(vb)) => {
      push_val_diff(&mut out, "vision.num_layers", va.num_layers, vb.num_layers);
      push_opt_diff(
        &mut out,
        "vision.hidden_size",
        va.hidden_size,
        vb.hidden_size,
      );
      push_opt_diff(&mut out, "vision.num_heads", va.num_heads, vb.num_heads);
      push_opt_diff(&mut out, "vision.head_dim", va.head_dim, vb.head_dim);
      push_opt_diff(&mut out, "vision.mlp_dim", va.mlp_dim, vb.mlp_dim);
      push_opt_str_diff(
        &mut out,
        "vision.mlp_activation",
        va.mlp_activation.clone(),
        vb.mlp_activation.clone(),
      );
      push_val_diff(
        &mut out,
        "vision.has_2d_rope",
        va.has_2d_rope,
        vb.has_2d_rope,
      );
      push_opt_diff(
        &mut out,
        "vision.patch_count",
        va.patch_count,
        vb.patch_count,
      );
      push_debug_diff(
        &mut out,
        "vision.output_shape",
        &va.output_shape,
        &vb.output_shape,
      );
      push_debug_diff(
        &mut out,
        "vision.adapter_output_shape",
        &va.adapter_output_shape,
        &vb.adapter_output_shape,
      );
      if va.weight_bytes != vb.weight_bytes {
        out.push(FieldChange {
          field: "vision.weight_bytes".to_owned(),
          before: Some(format_bytes(va.weight_bytes)),
          after: Some(format_bytes(vb.weight_bytes)),
        });
      }
    }
    (Some(va), None) => out.push(FieldChange {
      field: "vision_encoder".to_owned(),
      before: Some(format!(
        "{} layers ({})",
        va.num_layers,
        format_bytes(va.weight_bytes)
      )),
      after: None,
    }),
    (None, Some(vb)) => out.push(FieldChange {
      field: "vision_encoder".to_owned(),
      before: None,
      after: Some(format!(
        "{} layers ({})",
        vb.num_layers,
        format_bytes(vb.weight_bytes)
      )),
    }),
    (None, None) => {}
  }
  out
}

fn build_ple_diff(
  a: Option<&PerLayerEmbedderArch>,
  b: Option<&PerLayerEmbedderArch>,
) -> Vec<FieldChange> {
  let mut out = Vec::new();
  match (a, b) {
    (Some(pa), Some(pb)) => {
      push_debug_diff(
        &mut out,
        "ple.input_shape",
        &pa.input_shape,
        &pb.input_shape,
      );
      push_debug_diff(
        &mut out,
        "ple.output_shape",
        &pa.output_shape,
        &pb.output_shape,
      );
      push_opt_diff(
        &mut out,
        "ple.ngram_window",
        pa.ngram_window,
        pb.ngram_window,
      );
      push_val_diff(
        &mut out,
        "ple.num_lookup_tables",
        pa.num_lookup_tables,
        pb.num_lookup_tables,
      );
      if pa.weight_bytes != pb.weight_bytes {
        out.push(FieldChange {
          field: "ple.weight_bytes".to_owned(),
          before: Some(format_bytes(pa.weight_bytes)),
          after: Some(format_bytes(pb.weight_bytes)),
        });
      }
    }
    (Some(pa), None) => out.push(FieldChange {
      field: "per_layer_embedder".to_owned(),
      before: Some(format_bytes(pa.weight_bytes)),
      after: None,
    }),
    (None, Some(pb)) => out.push(FieldChange {
      field: "per_layer_embedder".to_owned(),
      before: None,
      after: Some(format_bytes(pb.weight_bytes)),
    }),
    (None, None) => {}
  }
  out
}

fn build_metadata_diff(side_a: &PreparedSide<'_>, side_b: &PreparedSide<'_>) -> MetadataDiff {
  let mut system_metadata = Vec::new();
  let empty_sys = BTreeMap::new();
  let sys_a = side_a.container.map_or(&empty_sys, |c| &c.system_metadata);
  let sys_b = side_b.container.map_or(&empty_sys, |c| &c.system_metadata);
  let all_sys_keys: BTreeSet<&str> = sys_a
    .keys()
    .chain(sys_b.keys())
    .map(String::as_str)
    .collect();
  for key in all_sys_keys {
    let va = sys_a.get(key).map(ToString::to_string);
    let vb = sys_b.get(key).map(ToString::to_string);
    if va != vb {
      system_metadata.push(FieldChange {
        field: key.to_owned(),
        before: va,
        after: vb,
      });
    }
  }

  let llm_metadata = diff_llm_metadata(
    side_a.container.and_then(|c| c.llm_metadata.as_ref()),
    side_b.container.and_then(|c| c.llm_metadata.as_ref()),
  );
  let executor_metadata = diff_executor_metadata(
    side_a.container.and_then(|c| c.executor_metadata.as_ref()),
    side_b.container.and_then(|c| c.executor_metadata.as_ref()),
  );
  let model_metadata = diff_model_metadata(&side_a.active_models, &side_b.active_models);

  MetadataDiff {
    system_metadata,
    llm_metadata,
    executor_metadata,
    model_metadata,
  }
}

fn format_sampler_summary(s: &SamplerParamsInfo) -> String {
  let mut parts = vec![
    s.sampler_type.clone(),
    format!("k={}", s.k),
    format!("p={:.3}", s.p),
    format!("temp={:.3}", s.temperature),
    format!("backend={}", s.backend),
  ];
  if let Some(seed) = s.seed {
    parts.push(format!("seed={seed}"));
  }
  if s.compute_exact_log_probs {
    parts.push("exact_log_probs=true".to_owned());
  }
  parts.join(", ")
}

fn template_fingerprint(tpl: &str) -> String {
  let digest = Sha256::digest(tpl.as_bytes());
  let mut hex = String::with_capacity(12);
  for b in &digest[..6] {
    let _ = write!(&mut hex, "{b:02x}");
  }
  format!(
    "{} bytes / {} lines (sha256:{hex})",
    tpl.len(),
    tpl.lines().count()
  )
}

fn diff_llm_metadata(a: Option<&LlmMetadataInfo>, b: Option<&LlmMetadataInfo>) -> Vec<FieldChange> {
  let mut out = Vec::new();
  match (a, b) {
    (Some(ma), Some(mb)) => {
      push_opt_str_diff(
        &mut out,
        "model_type",
        ma.model_type.clone(),
        mb.model_type.clone(),
      );
      push_opt_diff(
        &mut out,
        "max_num_tokens",
        ma.max_num_tokens,
        mb.max_num_tokens,
      );
      push_opt_str_diff(
        &mut out,
        "start_token",
        ma.start_token.as_ref().map(ToString::to_string),
        mb.start_token.as_ref().map(ToString::to_string),
      );
      if ma.stop_tokens != mb.stop_tokens {
        out.push(FieldChange {
          field: "stop_tokens".to_owned(),
          before: Some(format!(
            "[{}]",
            ma.stop_tokens
              .iter()
              .map(ToString::to_string)
              .collect::<Vec<_>>()
              .join(", ")
          )),
          after: Some(format!(
            "[{}]",
            mb.stop_tokens
              .iter()
              .map(ToString::to_string)
              .collect::<Vec<_>>()
              .join(", ")
          )),
        });
      }
      push_opt_str_diff(
        &mut out,
        "pad_token",
        ma.pad_token.as_ref().map(ToString::to_string),
        mb.pad_token.as_ref().map(ToString::to_string),
      );
      push_debug_diff(
        &mut out,
        "suppress_tokens",
        &ma.suppress_tokens,
        &mb.suppress_tokens,
      );
      push_opt_str_diff(
        &mut out,
        "sampler_params",
        ma.sampler_params.as_ref().map(format_sampler_summary),
        mb.sampler_params.as_ref().map(format_sampler_summary),
      );
      push_opt_diff(
        &mut out,
        "supports_thinking",
        ma.supports_thinking,
        mb.supports_thinking,
      );
      push_opt_diff(
        &mut out,
        "supports_function_calling",
        ma.supports_function_calling,
        mb.supports_function_calling,
      );
      push_opt_str_diff(
        &mut out,
        "min_runtime_version",
        ma.min_runtime_version.clone(),
        mb.min_runtime_version.clone(),
      );
      push_opt_diff(
        &mut out,
        "kv_cache_init_value",
        ma.kv_cache_init_value,
        mb.kv_cache_init_value,
      );
      push_debug_diff(&mut out, "channels", &ma.channels, &mb.channels);
      push_debug_diff(
        &mut out,
        "prompt_templates",
        &ma.prompt_templates,
        &mb.prompt_templates,
      );
      if ma.jinja_prompt_template != mb.jinja_prompt_template {
        out.push(FieldChange {
          field: "jinja_prompt_template".to_owned(),
          before: ma
            .jinja_prompt_template
            .as_deref()
            .map(template_fingerprint),
          after: mb
            .jinja_prompt_template
            .as_deref()
            .map(template_fingerprint),
        });
      }
      push_debug_diff(
        &mut out,
        "tool_call_config",
        &ma.tool_call_config,
        &mb.tool_call_config,
      );
      push_debug_diff(
        &mut out,
        "legacy_tool_call",
        &ma.legacy_tool_call,
        &mb.legacy_tool_call,
      );
      if ma.multimodal != mb.multimodal {
        out.push(FieldChange {
          field: "multimodal".to_owned(),
          before: ma.multimodal.as_ref().map(|m| format!("{m:?}")),
          after: mb.multimodal.as_ref().map(|m| format!("{m:?}")),
        });
      }
    }
    (Some(ma), None) => out.push(FieldChange {
      field: "llm_metadata".to_owned(),
      before: Some(
        ma.model_type
          .clone()
          .unwrap_or_else(|| "present".to_owned()),
      ),
      after: None,
    }),
    (None, Some(mb)) => out.push(FieldChange {
      field: "llm_metadata".to_owned(),
      before: None,
      after: Some(
        mb.model_type
          .clone()
          .unwrap_or_else(|| "present".to_owned()),
      ),
    }),
    (None, None) => {}
  }
  out
}

fn format_attention_mask(ams: &AttentionMaskSettingsInfo) -> String {
  format!(
    "global={}, local={}, sliding_window={}",
    ams.attention_mask_type.as_deref().unwrap_or("-"),
    ams.local_attention_mask_type.as_deref().unwrap_or("-"),
    ams
      .sliding_window_size
      .map_or_else(|| "-".to_owned(), |v| v.to_string()),
  )
}

fn diff_executor_metadata(
  a: Option<&ExecutorMetadataInfo>,
  b: Option<&ExecutorMetadataInfo>,
) -> Vec<FieldChange> {
  let mut out = Vec::new();
  match (a, b) {
    (Some(ea), Some(eb)) => {
      let la = ea.llm_executor.as_ref();
      let lb = eb.llm_executor.as_ref();
      push_opt_diff(
        &mut out,
        "max_history_size",
        la.and_then(|x| x.max_history_size),
        lb.and_then(|x| x.max_history_size),
      );
      push_opt_str_diff(
        &mut out,
        "attention_mask_settings",
        la.and_then(|x| x.attention_mask_settings.as_ref())
          .map(format_attention_mask),
        lb.and_then(|x| x.attention_mask_settings.as_ref())
          .map(format_attention_mask),
      );
      let count_a = la.map_or(0, |x| x.state_buffers.len());
      let count_b = lb.map_or(0, |x| x.state_buffers.len());
      push_val_diff(&mut out, "state_buffers.count", count_a, count_b);
      if ea.llm_npu_executor != eb.llm_npu_executor {
        out.push(FieldChange {
          field: "llm_npu_executor".to_owned(),
          before: ea.llm_npu_executor.as_ref().map(|n| format!("{n:?}")),
          after: eb.llm_npu_executor.as_ref().map(|n| format!("{n:?}")),
        });
      }
    }
    (Some(_), None) => out.push(FieldChange {
      field: "executor_metadata".to_owned(),
      before: Some("present".to_owned()),
      after: None,
    }),
    (None, Some(_)) => out.push(FieldChange {
      field: "executor_metadata".to_owned(),
      before: None,
      after: Some("present".to_owned()),
    }),
    (None, None) => {}
  }
  out
}

fn format_model_meta_val(entry: &ModelMetadataEntry) -> String {
  match &entry.value {
    Some(ModelMetadataValue::Text { value }) => value.clone(),
    Some(ModelMetadataValue::Flexbuffers { value }) => value.to_string(),
    Some(ModelMetadataValue::Binary { len, preview_hex }) => {
      format!("binary({len}B, 0x{preview_hex})")
    }
    None => format!("{}B", entry.size_bytes),
  }
}

fn collect_model_metadata(models: &[&ModelDag]) -> BTreeMap<String, String> {
  let mut map = BTreeMap::new();
  for model in models {
    let prefix = model.model_type.as_deref().unwrap_or("standalone");
    for entry in &model.metadata {
      map.insert(
        format!("{prefix}.{}", entry.name),
        format_model_meta_val(entry),
      );
    }
  }
  map
}

fn diff_model_metadata(models_a: &[&ModelDag], models_b: &[&ModelDag]) -> Vec<FieldChange> {
  let map_a = collect_model_metadata(models_a);
  let map_b = collect_model_metadata(models_b);
  let all_keys: BTreeSet<&str> = map_a
    .keys()
    .chain(map_b.keys())
    .map(String::as_str)
    .collect();
  let mut out = Vec::new();
  for key in all_keys {
    let va = map_a.get(key).cloned();
    let vb = map_b.get(key).cloned();
    if va != vb {
      out.push(FieldChange {
        field: key.to_owned(),
        before: va,
        after: vb,
      });
    }
  }
  out
}

fn format_tok_special(tok: &TokenizerSpecialToken) -> String {
  format!("{} ({:?})", tok.id, tok.content)
}

fn build_tokenizer_diff(a: Option<&TokenizerInfo>, b: Option<&TokenizerInfo>) -> TokenizerDiff {
  let mut changes = Vec::new();
  if let (Some(ta), Some(tb)) = (a, b) {
    if ta.format != tb.format {
      changes.push(FieldChange {
        field: "format".to_owned(),
        before: Some(format!("{:?}", ta.format)),
        after: Some(format!("{:?}", tb.format)),
      });
    }
    push_opt_str_diff(
      &mut changes,
      "model_type",
      ta.model_type.clone(),
      tb.model_type.clone(),
    );
    push_val_diff(
      &mut changes,
      "base_vocab_size",
      ta.base_vocab_size,
      tb.base_vocab_size,
    );
    push_val_diff(
      &mut changes,
      "added_tokens_count",
      ta.added_tokens_count,
      tb.added_tokens_count,
    );
    push_val_diff(
      &mut changes,
      "special_tokens_count",
      ta.special_tokens_count,
      tb.special_tokens_count,
    );
    push_val_diff(
      &mut changes,
      "byte_tokens_count",
      ta.byte_tokens_count,
      tb.byte_tokens_count,
    );
    push_val_diff(
      &mut changes,
      "total_vocab_size",
      ta.total_vocab_size,
      tb.total_vocab_size,
    );
    push_opt_diff(
      &mut changes,
      "byte_fallback",
      ta.byte_fallback,
      tb.byte_fallback,
    );
    push_opt_str_diff(
      &mut changes,
      "unk_token",
      ta.unk_token.as_ref().map(format_tok_special),
      tb.unk_token.as_ref().map(format_tok_special),
    );
    push_opt_str_diff(
      &mut changes,
      "bos_token",
      ta.bos_token.as_ref().map(format_tok_special),
      tb.bos_token.as_ref().map(format_tok_special),
    );
    push_opt_str_diff(
      &mut changes,
      "eos_token",
      ta.eos_token.as_ref().map(format_tok_special),
      tb.eos_token.as_ref().map(format_tok_special),
    );
    push_opt_str_diff(
      &mut changes,
      "pad_token",
      ta.pad_token.as_ref().map(format_tok_special),
      tb.pad_token.as_ref().map(format_tok_special),
    );
    if ta.raw_section_bytes != tb.raw_section_bytes {
      changes.push(FieldChange {
        field: "raw_section_bytes".to_owned(),
        before: Some(format_bytes(ta.raw_section_bytes)),
        after: Some(format_bytes(tb.raw_section_bytes)),
      });
    }
    if ta.uncompressed_bytes != tb.uncompressed_bytes {
      changes.push(FieldChange {
        field: "uncompressed_bytes".to_owned(),
        before: ta.uncompressed_bytes.map(format_bytes),
        after: tb.uncompressed_bytes.map(format_bytes),
      });
    }
    if ta.pipeline != tb.pipeline {
      changes.push(FieldChange {
        field: "pipeline".to_owned(),
        before: ta.pipeline.as_ref().map(|p| format!("{p:?}")),
        after: tb.pipeline.as_ref().map(|p| format!("{p:?}")),
      });
    }
  }
  TokenizerDiff {
    present_a: a.is_some(),
    present_b: b.is_some(),
    changes,
  }
}

fn push_val_diff<T: PartialEq + ToString>(out: &mut Vec<FieldChange>, field: &str, a: T, b: T) {
  if a != b {
    out.push(FieldChange {
      field: field.to_owned(),
      before: Some(a.to_string()),
      after: Some(b.to_string()),
    });
  }
}

fn push_opt_diff<T: PartialEq + ToString>(
  out: &mut Vec<FieldChange>,
  field: &str,
  a: Option<T>,
  b: Option<T>,
) {
  if a != b {
    out.push(FieldChange {
      field: field.to_owned(),
      before: a.map(|v| v.to_string()),
      after: b.map(|v| v.to_string()),
    });
  }
}

fn push_opt_str_diff(
  out: &mut Vec<FieldChange>,
  field: &str,
  a: Option<String>,
  b: Option<String>,
) {
  if a != b {
    out.push(FieldChange {
      field: field.to_owned(),
      before: a,
      after: b,
    });
  }
}

fn push_debug_diff<T: PartialEq + std::fmt::Debug>(
  out: &mut Vec<FieldChange>,
  field: &str,
  a: &T,
  b: &T,
) {
  if a != b {
    out.push(FieldChange {
      field: field.to_owned(),
      before: Some(format!("{a:?}")),
      after: Some(format!("{b:?}")),
    });
  }
}

fn signed_delta_u64(a: u64, b: u64) -> i64 {
  if b >= a {
    i64::try_from(b - a).unwrap_or(i64::MAX)
  } else {
    i64::try_from(a - b).map_or(i64::MIN, |d| -d)
  }
}

fn signed_delta_usize(a: usize, b: usize) -> i64 {
  signed_delta_u64(a as u64, b as u64)
}

fn format_signed_bytes(delta: i64) -> String {
  if delta == 0 {
    "0 B".to_owned()
  } else if delta > 0 {
    format!("+{}", format_bytes(delta.unsigned_abs()))
  } else {
    format!("-{}", format_bytes(delta.unsigned_abs()))
  }
}

fn format_signed_params(delta: i64) -> String {
  if delta == 0 {
    "0".to_owned()
  } else if delta > 0 {
    format!("+{}", format_params(delta.unsigned_abs()))
  } else {
    format!("-{}", format_params(delta.unsigned_abs()))
  }
}

fn format_signed_i64(delta: i64) -> String {
  if delta > 0 {
    format!("+{delta}")
  } else {
    delta.to_string()
  }
}

fn status_badge(status: DiffStatus) -> &'static str {
  match status {
    DiffStatus::Unchanged => "=",
    DiffStatus::Modified => "~",
    DiffStatus::Added => "+",
    DiffStatus::Removed => "-",
  }
}

/// Formats a [`ModelDiffReport`] as a concise, human-readable terminal diff report.
pub fn format_diff_report(report: &ModelDiffReport) -> String {
  let mut out = String::new();
  let _ = writeln!(
    &mut out,
    "LiteRT-LM Model Diff | A: {} -> B: {}",
    report.label_a, report.label_b
  );
  if !report.has_changes {
    let _ = writeln!(&mut out, "Status: IDENTICAL (no differences detected)");
    return out;
  }
  let _ = writeln!(
    &mut out,
    "Status: CHANGED ({})",
    report.changed_categories.join(", ")
  );

  // Container overview
  let c = &report.container;
  if c.format_version.is_some() || c.file_size_delta != 0 || c.section_count_a != c.section_count_b
  {
    let _ = writeln!(&mut out, "\nContainer:");
    if let Some(fv) = &c.format_version {
      let _ = writeln!(
        &mut out,
        "  format_version: {} -> {}",
        fv.before.as_deref().unwrap_or("-"),
        fv.after.as_deref().unwrap_or("-")
      );
    }
    if c.file_size_delta != 0 {
      let _ = writeln!(
        &mut out,
        "  file_size: {} -> {} ({})",
        format_bytes(c.file_size_a),
        format_bytes(c.file_size_b),
        format_signed_bytes(c.file_size_delta),
      );
    }
    if c.section_count_a != c.section_count_b {
      let _ = writeln!(
        &mut out,
        "  sections: {} -> {} ({})",
        c.section_count_a,
        c.section_count_b,
        format_signed_i64(signed_delta_usize(c.section_count_a, c.section_count_b)),
      );
    }
  }

  // Components
  if !report.components.is_empty() {
    let _ = writeln!(&mut out, "\nComponents ({}):", report.components.len());
    let _ = writeln!(
      &mut out,
      "  {:<3} {:<26} {:<16} {:<14} {:>11} -> {:>11} ({:>12})",
      "St", "Model Type", "Role", "Backend", "Weights A", "Weights B", "Delta"
    );
    for comp in &report.components {
      let backend_str = match (&comp.backend_a, &comp.backend_b) {
        (a, b) if a == b => a.as_deref().unwrap_or("-").to_owned(),
        (a, b) => format!(
          "{}->{}",
          a.as_deref().unwrap_or("-"),
          b.as_deref().unwrap_or("-")
        ),
      };
      let _ = writeln!(
        &mut out,
        "  [{}] {:<26} {:<16} {:<14} {:>11} -> {:>11} ({:>12})",
        status_badge(comp.status),
        comp.key,
        format!("{:?}", comp.role),
        backend_str,
        format_bytes(comp.weight_bytes_a),
        format_bytes(comp.weight_bytes_b),
        format_signed_bytes(comp.weight_bytes_delta),
      );
      if comp.estimated_params_delta != 0 {
        let _ = writeln!(
          &mut out,
          "      est_params: {} -> {} ({})",
          format_params(comp.estimated_params_a),
          format_params(comp.estimated_params_b),
          format_signed_params(comp.estimated_params_delta),
        );
      }
      if !comp.signatures_added.is_empty() {
        let _ = writeln!(
          &mut out,
          "      + signatures: [{}]",
          comp.signatures_added.join(", ")
        );
      }
      if !comp.signatures_removed.is_empty() {
        let _ = writeln!(
          &mut out,
          "      - signatures: [{}]",
          comp.signatures_removed.join(", ")
        );
      }
      for attr in &comp.attribute_changes {
        let _ = writeln!(
          &mut out,
          "      attr {}: {} -> {}",
          attr.field,
          attr.before.as_deref().unwrap_or("-"),
          attr.after.as_deref().unwrap_or("-"),
        );
      }
    }
  }

  // Quantization & Scale Tables
  let q = &report.quantization;
  if q.weight_bytes_delta != 0
    || q.params_delta != 0
    || q.quant_scale_bytes_delta != 0
    || q.sparse_tensors_delta != 0
    || !q.quantized_bias_types_added.is_empty()
    || !q.quantized_bias_types_removed.is_empty()
    || !q.bucket_diffs.is_empty()
  {
    let _ = writeln!(&mut out, "\nQuantization & Weights:");
    let pct = q
      .weight_bytes_delta_pct
      .map(|p| format!(", {p:+.1}%"))
      .unwrap_or_default();
    let _ = writeln!(
      &mut out,
      "  Unique Weights: {} -> {} ({}{pct})",
      format_bytes(q.total_unique_weight_bytes_a),
      format_bytes(q.total_unique_weight_bytes_b),
      format_signed_bytes(q.weight_bytes_delta),
    );
    if q.params_delta != 0 {
      let _ = writeln!(
        &mut out,
        "  Est. Params:    {} -> {} ({})",
        format_params(q.total_estimated_params_a),
        format_params(q.total_estimated_params_b),
        format_signed_params(q.params_delta),
      );
    }
    if q.quant_scale_bytes_delta != 0 {
      let _ = writeln!(
        &mut out,
        "  Scale Tables:   {} -> {} ({})",
        format_bytes(q.quant_scale_bytes_a),
        format_bytes(q.quant_scale_bytes_b),
        format_signed_bytes(q.quant_scale_bytes_delta),
      );
    }
    if q.sparse_tensors_delta != 0 {
      let _ = writeln!(
        &mut out,
        "  Sparse Tensors: {} -> {} ({})",
        q.sparse_tensors_a,
        q.sparse_tensors_b,
        format_signed_i64(q.sparse_tensors_delta),
      );
    }
    if !q.quantized_bias_types_added.is_empty() {
      let _ = writeln!(
        &mut out,
        "  + Quant Bias Types: [{}]",
        q.quantized_bias_types_added.join(", ")
      );
    }
    if !q.quantized_bias_types_removed.is_empty() {
      let _ = writeln!(
        &mut out,
        "  - Quant Bias Types: [{}]",
        q.quantized_bias_types_removed.join(", ")
      );
    }
    for b in q.bucket_diffs.iter().take(16) {
      let _ = writeln!(
        &mut out,
        "  [{}] {:<8} {:<18} tensors {:>4}->{:<4}  bytes {:>10}->{:<10} ({})",
        status_badge(b.status),
        b.dtype,
        b.scheme,
        b.tensors_a,
        b.tensors_b,
        format_bytes(b.bytes_a),
        format_bytes(b.bytes_b),
        format_signed_bytes(b.bytes_delta),
      );
    }
    if q.bucket_diffs.len() > 16 {
      let _ = writeln!(
        &mut out,
        "  ... and {} more bucket changes",
        q.bucket_diffs.len() - 16
      );
    }
  }

  // Operator Histogram & DISPATCH_OP Ratio
  let op = &report.operators;
  if op.total_ops_delta != 0 || op.dispatch_ops_delta != 0 || !op.op_deltas.is_empty() {
    let _ = writeln!(&mut out, "\nOperator Histogram:");
    let _ = writeln!(
      &mut out,
      "  Total Ops:   {} -> {} ({})",
      op.total_ops_a,
      op.total_ops_b,
      format_signed_i64(op.total_ops_delta),
    );
    let _ = writeln!(
      &mut out,
      "  DISPATCH_OP: {} ({:.1}%) -> {} ({:.1}%) ({}, {:+.1} pp)",
      op.dispatch_ops_a,
      op.dispatch_ratio_a * 100.0,
      op.dispatch_ops_b,
      op.dispatch_ratio_b * 100.0,
      format_signed_i64(op.dispatch_ops_delta),
      op.dispatch_ratio_delta * 100.0,
    );
    for d in op.op_deltas.iter().take(15) {
      let _ = writeln!(
        &mut out,
        "    {:<36} {:>6} -> {:<6} ({})",
        d.op_name,
        d.count_a,
        d.count_b,
        format_signed_i64(d.delta),
      );
    }
    if op.op_deltas.len() > 15 {
      let _ = writeln!(
        &mut out,
        "    ... and {} more operator changes",
        op.op_deltas.len() - 15
      );
    }
  }

  // Architecture, Layer Schedules, and KV Cache
  let arch = &report.architecture;
  if arch.has_changes() {
    let _ = writeln!(&mut out, "\nArchitecture & Layer Schedule:");
    for ch in &arch.dimension_changes {
      let _ = writeln!(
        &mut out,
        "  {}: {} -> {}",
        ch.field,
        ch.before.as_deref().unwrap_or("-"),
        ch.after.as_deref().unwrap_or("-"),
      );
    }
    if arch.schedule_changed {
      let _ = writeln!(
        &mut out,
        "  Layer Schedule A: {}",
        arch.schedule_a.join(" | ")
      );
      let _ = writeln!(
        &mut out,
        "  Layer Schedule B: {}",
        arch.schedule_b.join(" | ")
      );
    }
    if !arch.layer_diffs.is_empty() {
      let _ = writeln!(&mut out, "  Changed Layers ({}):", arch.layer_diffs.len());
      for l in arch.layer_diffs.iter().take(12) {
        let _ = writeln!(
          &mut out,
          "    [{}] L{:<3} {} -> {} | weights {} -> {} ({}) | quant [{}] -> [{}]",
          status_badge(l.status),
          l.layer_index,
          l.pattern_a.as_deref().unwrap_or("-"),
          l.pattern_b.as_deref().unwrap_or("-"),
          format_bytes(l.weight_bytes_a),
          format_bytes(l.weight_bytes_b),
          format_signed_bytes(l.weight_bytes_delta),
          l.quant_schemes_a.join(", "),
          l.quant_schemes_b.join(", "),
        );
      }
      if arch.layer_diffs.len() > 12 {
        let _ = writeln!(
          &mut out,
          "    ... and {} more changed layers",
          arch.layer_diffs.len() - 12
        );
      }
    }
    let kv = &arch.kv_cache;
    if kv.has_changes() {
      let _ = writeln!(&mut out, "  KV Cache & State Capacity:");
      if kv.default_ctx_a != kv.default_ctx_b {
        let _ = writeln!(
          &mut out,
          "    default_ctx: {:?} -> {:?}",
          kv.default_ctx_a, kv.default_ctx_b
        );
      }
      if kv.max_ctx_a != kv.max_ctx_b {
        let _ = writeln!(
          &mut out,
          "    max_ctx: {:?} -> {:?}",
          kv.max_ctx_a, kv.max_ctx_b
        );
      }
      if kv.sliding_window_a != kv.sliding_window_b {
        let _ = writeln!(
          &mut out,
          "    sliding_window: {:?} -> {:?}",
          kv.sliding_window_a, kv.sliding_window_b
        );
      }
      if kv.global_kv_layers_a != kv.global_kv_layers_b
        || kv.swa_kv_layers_a != kv.swa_kv_layers_b
        || kv.kv_shared_layers_a != kv.kv_shared_layers_b
        || kv.gdn_layers_a != kv.gdn_layers_b
      {
        let _ = writeln!(
          &mut out,
          "    state_layers: global {}->{}, swa {}->{}, shared {}->{}, gdn {}->{}",
          kv.global_kv_layers_a,
          kv.global_kv_layers_b,
          kv.swa_kv_layers_a,
          kv.swa_kv_layers_b,
          kv.kv_shared_layers_a,
          kv.kv_shared_layers_b,
          kv.gdn_layers_a,
          kv.gdn_layers_b,
        );
      }
      for sb in &kv.state_buffer_changes {
        let _ = writeln!(
          &mut out,
          "    state_buffer {}: {} -> {}",
          sb.field,
          sb.before.as_deref().unwrap_or("-"),
          sb.after.as_deref().unwrap_or("-"),
        );
      }
    }
    for ch in &arch.vision_changes {
      let _ = writeln!(
        &mut out,
        "  {}: {} -> {}",
        ch.field,
        ch.before.as_deref().unwrap_or("-"),
        ch.after.as_deref().unwrap_or("-"),
      );
    }
    for ch in &arch.ple_changes {
      let _ = writeln!(
        &mut out,
        "  {}: {} -> {}",
        ch.field,
        ch.before.as_deref().unwrap_or("-"),
        ch.after.as_deref().unwrap_or("-"),
      );
    }
  }

  // Metadata Drift
  let meta = &report.metadata;
  if meta.has_changes() {
    let _ = writeln!(&mut out, "\nMetadata Drift:");
    write_field_change_group(&mut out, "System Metadata", &meta.system_metadata);
    write_field_change_group(&mut out, "LLM Metadata", &meta.llm_metadata);
    write_field_change_group(&mut out, "Executor Metadata", &meta.executor_metadata);
    write_field_change_group(&mut out, "TFLite Model.metadata", &meta.model_metadata);
  }

  // Tokenizer Drift
  let tok = &report.tokenizer;
  if tok.has_changes() {
    let _ = writeln!(&mut out, "\nTokenizer:");
    if tok.present_a != tok.present_b {
      let _ = writeln!(
        &mut out,
        "  presence: {} -> {}",
        if tok.present_a { "present" } else { "absent" },
        if tok.present_b { "present" } else { "absent" },
      );
    }
    for ch in &tok.changes {
      let _ = writeln!(
        &mut out,
        "  {}: {} -> {}",
        ch.field,
        ch.before.as_deref().unwrap_or("-"),
        ch.after.as_deref().unwrap_or("-"),
      );
    }
  }

  out
}

fn write_field_change_group(out: &mut String, title: &str, changes: &[FieldChange]) {
  if changes.is_empty() {
    return;
  }
  let _ = writeln!(out, "  {title}:");
  for ch in changes {
    let _ = writeln!(
      out,
      "    {}: {} -> {}",
      ch.field,
      ch.before.as_deref().unwrap_or("-"),
      ch.after.as_deref().unwrap_or("-"),
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::container::{FormatVersion, MetadataValue, SectionDataType, SectionInfo};
  use crate::dag::{
    DataflowEdge, EdgeEndpoint, OperatorNode, QuantizationDetailsInfo, QuantizationInfo,
    SignatureInfo, SignaturePort, SubgraphDag, TensorNode, TensorRole, TensorStorage,
    WeightSummary,
  };
  use crate::proto::{LlmExecutorMetadataInfo, TokenSpec};
  use crate::tokenizer::TokenizerFormat;

  fn mk_weight_tensor(
    idx: usize,
    name: &str,
    dtype: &str,
    shape: Vec<i32>,
    bytes: u64,
    quant: Option<QuantizationInfo>,
  ) -> TensorNode {
    TensorNode {
      index: idx,
      name: Some(name.to_owned()),
      dtype: dtype.to_owned(),
      shape,
      shape_signature: None,
      has_rank: true,
      is_variable: false,
      is_graph_input: false,
      is_graph_output: false,
      role: TensorRole::Constant,
      state_type: None,
      storage: TensorStorage::Inline {
        buffer_index: idx as u32 + 1,
        size_bytes: bytes,
      },
      quantization: quant,
      sparsity: None,
      variant_tensors: Vec::new(),
      inline_value: None,
      producer_op: None,
      consumer_ops: vec![0],
    }
  }

  fn mk_act_tensor(
    idx: usize,
    name: &str,
    shape: Vec<i32>,
    is_in: bool,
    is_out: bool,
  ) -> TensorNode {
    TensorNode {
      index: idx,
      name: Some(name.to_owned()),
      dtype: "FLOAT32".to_owned(),
      shape,
      shape_signature: None,
      has_rank: true,
      is_variable: false,
      is_graph_input: is_in,
      is_graph_output: is_out,
      role: if is_in {
        TensorRole::GraphInput
      } else if is_out {
        TensorRole::GraphOutput
      } else {
        TensorRole::Activation
      },
      state_type: None,
      storage: TensorStorage::None,
      quantization: None,
      sparsity: None,
      variant_tensors: Vec::new(),
      inline_value: None,
      producer_op: if is_in { None } else { Some(0) },
      consumer_ops: if is_in { vec![0] } else { Vec::new() },
    }
  }

  fn mk_simple_container(
    backend: &str,
    weight_dtype: &str,
    weight_bytes: u64,
    with_blockwise_scale: bool,
    dispatch_ops: usize,
    max_num_tokens: i32,
    vocab_size: usize,
  ) -> ContainerDag {
    let mut tensors = vec![
      mk_act_tensor(0, "tokens", vec![1, 1], true, false),
      mk_act_tensor(1, "logits", vec![1, 1, 16], false, true),
    ];
    let quant = if with_blockwise_scale {
      tensors.push(mk_weight_tensor(
        3,
        "w_scales",
        "FLOAT16",
        vec![16, 2],
        64,
        None,
      ));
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
          scales_tensor: 3,
          zero_points_tensor: -1,
          block_size: 32,
          block_shape: Vec::new(),
        }),
      })
    } else {
      Some(QuantizationInfo {
        quantized_dimension: 0,
        scale_count: 16,
        zero_point_count: 16,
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
        details: None,
      })
    };
    tensors.insert(
      2,
      mk_weight_tensor(2, "w_proj", weight_dtype, vec![16, 64], weight_bytes, quant),
    );

    let mut op_hist = BTreeMap::new();
    let mut operators = Vec::new();
    if dispatch_ops > 0 {
      op_hist.insert("CUSTOM:DISPATCH_OP".to_owned(), dispatch_ops);
      op_hist.insert("FULLY_CONNECTED".to_owned(), 2);
      for i in 0..dispatch_ops {
        operators.push(OperatorNode {
          index: i,
          opcode_index: 0,
          op_name: "CUSTOM".to_owned(),
          display_name: "CUSTOM:DISPATCH_OP".to_owned(),
          builtin_code: 32,
          custom_code: Some("DISPATCH_OP".to_owned()),
          version: 1,
          inputs: vec![Some(0), Some(2)],
          outputs: vec![Some(1)],
          intermediates: Vec::new(),
          mutating_variable_inputs: Vec::new(),
          composite: None,
          builtin_options_type: None,
          builtin_options: None,
          custom_options: None,
          subgraph_refs: Vec::new(),
        });
      }
    } else {
      op_hist.insert("FULLY_CONNECTED".to_owned(), 10);
      op_hist.insert("ADD".to_owned(), 6);
      operators.push(OperatorNode {
        index: 0,
        opcode_index: 0,
        op_name: "FULLY_CONNECTED".to_owned(),
        display_name: "FULLY_CONNECTED".to_owned(),
        builtin_code: 9,
        custom_code: None,
        version: 1,
        inputs: vec![Some(0), Some(2)],
        outputs: vec![Some(1)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: None,
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });
    }

    let mut sec_attrs = BTreeMap::new();
    sec_attrs.insert(
      "model_type".to_owned(),
      MetadataValue::String("tf_lite_prefill_decode".to_owned()),
    );
    sec_attrs.insert(
      "backend_constraint".to_owned(),
      MetadataValue::String(backend.to_owned()),
    );
    sec_attrs.insert(
      "prefer_activation_type".to_owned(),
      MetadataValue::String(if backend == "npu" { "int16" } else { "float16" }.to_owned()),
    );

    let mut sys_meta = BTreeMap::new();
    sys_meta.insert(
      "author".to_owned(),
      MetadataValue::String("test-suite".to_owned()),
    );

    ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 4096 + weight_bytes,
      header_end_offset: 256,
      system_metadata: sys_meta,
      sections: vec![SectionInfo {
        index: 0,
        data_type: SectionDataType::TFLiteModel,
        data_type_code: 3,
        begin_offset: 256,
        end_offset: 4096 + weight_bytes,
        size_bytes: 3840 + weight_bytes,
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some(backend.to_owned()),
        sha256: None,
        attributes: sec_attrs,
      }],
      weight_sections: Vec::new(),
      llm_metadata: Some(LlmMetadataInfo {
        section_index: 1,
        model_type: Some("qwen3".to_owned()),
        multimodal: None,
        max_num_tokens: Some(max_num_tokens),
        start_token: Some(TokenSpec::Ids(vec![1])),
        stop_tokens: vec![TokenSpec::Ids(vec![2])],
        pad_token: None,
        suppress_tokens: Vec::new(),
        sampler_params: Some(SamplerParamsInfo {
          sampler_type: "TOP_P".to_owned(),
          k: 40,
          p: 0.95,
          temperature: 0.8,
          seed: None,
          backend: "CPU".to_owned(),
          compute_exact_log_probs: false,
        }),
        channels: Vec::new(),
        prompt_templates: None,
        jinja_prompt_template: Some(
          "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}".to_owned(),
        ),
        supports_thinking: Some(false),
        supports_function_calling: Some(true),
        kv_cache_init_value: None,
        min_runtime_version: Some("0.20.0".to_owned()),
        tool_call_config: None,
        legacy_tool_call: None,
      }),
      executor_metadata: Some(ExecutorMetadataInfo {
        section_index: 2,
        llm_executor: Some(LlmExecutorMetadataInfo {
          max_history_size: Some(max_num_tokens),
          state_buffers: vec![StateBufferSpec {
            prefill_input_name: "kv_k_0".to_owned(),
            prefill_output_name: "kv_k_0".to_owned(),
            decode_input_name: "kv_k_0".to_owned(),
            decode_output_name: "kv_k_0".to_owned(),
            policy: "UPDATE_IN_PLACE".to_owned(),
            state_type: StateBufferType::GlobalKeyCache,
            sequence_axis: Some(1),
            minimum_sequence_length: None,
            maximum_sequence_length: Some(max_num_tokens),
          }],
          attention_mask_settings: Some(AttentionMaskSettingsInfo {
            attention_mask_type: Some("CAUSAL".to_owned()),
            local_attention_mask_type: None,
            sliding_window_size: None,
          }),
        }),
        llm_npu_executor: None,
      }),
      tokenizer: Some(TokenizerInfo {
        section_index: 3,
        format: TokenizerFormat::HfTokenizerZlib,
        raw_section_bytes: 1024,
        uncompressed_bytes: Some(4096),
        model_type: Some("BPE".to_owned()),
        base_vocab_size: vocab_size,
        added_tokens_count: 10,
        special_tokens_count: 8,
        byte_tokens_count: 0,
        total_vocab_size: vocab_size + 10,
        byte_fallback: Some(false),
        unk_token: None,
        bos_token: None,
        eos_token: None,
        pad_token: None,
        pipeline: None,
        special_tokens: Vec::new(),
        resolved_metadata_tokens: BTreeMap::new(),
      }),
      sha256_checks: None,
      models: vec![ModelDag {
        section_index: Some(0),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some(backend.to_owned()),
        tflite_version: 3,
        description: None,
        metadata: vec![ModelMetadataEntry {
          name: "min_runtime_version".to_owned(),
          buffer_index: 0,
          size_bytes: 6,
          value: Some(ModelMetadataValue::Text {
            value: "1.14.0".to_owned(),
          }),
        }],
        signatures: vec![SignatureInfo {
          signature_key: "decode".to_owned(),
          subgraph_index: 0,
          inputs: vec![SignaturePort {
            name: "tokens".to_owned(),
            tensor_index: 0,
          }],
          outputs: vec![SignaturePort {
            name: "logits".to_owned(),
            tensor_index: 1,
          }],
        }],
        external_buffer_groups: Vec::new(),
        operator_histogram: op_hist,
        weight_summary: WeightSummary {
          inline_unique_buffers: 1,
          inline_tensor_refs: 1,
          inline_bytes: weight_bytes,
          total_unique_weight_bytes: weight_bytes,
          ..WeightSummary::default()
        },
        state_feedback_edges: Vec::new(),
        subgraph_call_edges: Vec::new(),
        subgraphs: vec![SubgraphDag {
          index: 0,
          name: Some("decode".to_owned()),
          signature_keys: vec!["decode".to_owned()],
          inputs: vec![0],
          outputs: vec![1],
          tensors,
          operators,
          edges: vec![DataflowEdge {
            tensor_index: 0,
            from: EdgeEndpoint::GraphInput,
            to: EdgeEndpoint::Operator {
              op_index: 0,
              slot: 0,
            },
            is_constant: false,
            is_state: false,
          }],
        }],
      }],
    }
  }

  #[test]
  fn identical_containers_report_no_changes_and_roundtrip_json() {
    let a = mk_simple_container("gpu", "INT8", 1024, false, 0, 4096, 32_000);
    let b = a.clone();

    let report = diff_containers(
      &a,
      &b,
      &DiffOptions {
        label_a: Some("v1.litertlm".to_owned()),
        label_b: Some("v1-copy.litertlm".to_owned()),
        ..DiffOptions::default()
      },
    )
    .expect("diff identical");

    assert!(!report.has_changes);
    assert!(report.changed_categories.is_empty());
    assert_eq!(report.components.len(), 1);
    assert_eq!(report.components[0].status, DiffStatus::Unchanged);
    assert!(report.quantization.bucket_diffs.is_empty());
    assert!(report.operators.op_deltas.is_empty());
    assert!(!report.architecture.has_changes());
    assert!(!report.metadata.has_changes());
    assert!(!report.tokenizer.has_changes());

    let text = format_diff_report(&report);
    assert!(text.contains("Status: IDENTICAL"));

    let json = serde_json::to_string(&report).expect("serialize diff");
    let roundtrip: ModelDiffReport = serde_json::from_str(&json).expect("deserialize diff");
    assert_eq!(roundtrip, report);
  }

  #[test]
  fn detects_quantization_backend_swap_dispatch_ratio_and_metadata_drift() {
    let a = mk_simple_container("gpu", "INT8", 1024, false, 0, 4096, 32_000);
    let mut b = mk_simple_container("npu", "INT4", 512, true, 8, 8192, 32_128);
    b.system_metadata.insert(
      "build_id".to_owned(),
      MetadataValue::String("rc-2".to_owned()),
    );
    if let Some(llm) = b.llm_metadata.as_mut() {
      llm.supports_thinking = Some(true);
      llm.jinja_prompt_template = Some("{{ bos_token }}v2-template".to_owned());
      if let Some(sp) = llm.sampler_params.as_mut() {
        sp.temperature = 0.6;
      }
    }
    b.models[0].metadata[0].value = Some(ModelMetadataValue::Text {
      value: "1.16.0".to_owned(),
    });

    let report = diff_containers(&a, &b, &DiffOptions::default()).expect("diff models");
    assert!(report.has_changes);
    for expected in [
      "container",
      "components",
      "quantization",
      "operators",
      "architecture",
      "metadata",
      "tokenizer",
    ] {
      assert!(
        report.changed_categories.iter().any(|c| c == expected),
        "missing changed category {expected}: {:?}",
        report.changed_categories
      );
    }

    // Component matched across backend swap instead of Remove + Add.
    assert_eq!(report.components.len(), 1);
    let comp = &report.components[0];
    assert_eq!(comp.status, DiffStatus::Modified);
    assert_eq!(comp.backend_a.as_deref(), Some("gpu"));
    assert_eq!(comp.backend_b.as_deref(), Some("npu"));
    assert!(
      comp
        .attribute_changes
        .iter()
        .any(|c| c.field == "prefer_activation_type"
          && c.before.as_deref() == Some("float16")
          && c.after.as_deref() == Some("int16"))
    );

    // Quantization buckets & blockwise scale table increase detected.
    assert_eq!(report.quantization.total_unique_weight_bytes_a, 1024);
    assert_eq!(report.quantization.total_unique_weight_bytes_b, 576); // 512 INT4 + 64 FLOAT16 scales
    assert_eq!(report.quantization.quant_scale_bytes_a, 0);
    assert_eq!(report.quantization.quant_scale_bytes_b, 64);
    assert_eq!(report.quantization.quant_scale_bytes_delta, 64);
    assert!(
      report
        .quantization
        .bucket_diffs
        .iter()
        .any(|bd| bd.dtype == "INT4" && bd.status == DiffStatus::Added)
    );
    assert!(
      report
        .quantization
        .bucket_diffs
        .iter()
        .any(|bd| bd.dtype == "INT8" && bd.status == DiffStatus::Removed)
    );

    // Operator histogram & DISPATCH_OP ratio delta detected.
    assert_eq!(report.operators.dispatch_ops_a, 0);
    assert_eq!(report.operators.dispatch_ops_b, 8);
    assert_eq!(report.operators.total_ops_b, 10);
    assert!((report.operators.dispatch_ratio_b - 0.8).abs() < 1e-6);

    // KV cache capacity + state buffer max_len drift detected.
    assert_eq!(report.architecture.kv_cache.default_ctx_a, Some(4096));
    assert_eq!(report.architecture.kv_cache.default_ctx_b, Some(8192));
    assert!(
      report
        .architecture
        .kv_cache
        .state_buffer_changes
        .iter()
        .any(|c| c.field == "TYPE_GLOBAL_KEY_CACHE")
    );

    // Metadata & tokenizer drift detected.
    assert!(
      report
        .metadata
        .system_metadata
        .iter()
        .any(|c| c.field == "build_id")
    );
    assert!(
      report
        .metadata
        .llm_metadata
        .iter()
        .any(|c| c.field == "jinja_prompt_template")
    );
    assert!(
      report
        .metadata
        .llm_metadata
        .iter()
        .any(|c| c.field == "sampler_params")
    );
    assert!(
      report
        .metadata
        .model_metadata
        .iter()
        .any(|c| c.field == "tf_lite_prefill_decode.min_runtime_version")
    );
    assert!(
      report
        .tokenizer
        .changes
        .iter()
        .any(|c| c.field == "total_vocab_size"
          && c.before.as_deref() == Some("32010")
          && c.after.as_deref() == Some("32138"))
    );

    let text = format_diff_report(&report);
    assert!(text.contains("Status: CHANGED"));
    assert!(text.contains("gpu->npu"));
    assert!(text.contains("DISPATCH_OP: 0 (0.0%) -> 8 (80.0%)"));
    assert!(text.contains("Scale Tables:"));
    assert!(text.contains("Metadata Drift:"));
    assert!(text.contains("Tokenizer:"));

    let json = serde_json::to_string(&report).expect("serialize changed diff");
    let roundtrip: ModelDiffReport = serde_json::from_str(&json).expect("deserialize changed diff");
    assert_eq!(roundtrip, report);
  }

  #[test]
  fn diffs_two_backends_inside_same_container_and_standalone_models() {
    let mut multi = mk_simple_container("gpu", "INT8", 1024, false, 0, 4096, 32_000);
    let npu_single = mk_simple_container("npu", "INT4", 512, true, 4, 4096, 32_000);
    let mut npu_sec = npu_single.sections[0].clone();
    npu_sec.index = 4;
    let mut npu_model = npu_single.models[0].clone();
    npu_model.section_index = Some(4);
    multi.sections.push(npu_sec);
    multi.models.push(npu_model);

    let report = diff_containers(
      &multi,
      &multi,
      &DiffOptions {
        label_a: Some("multi.litertlm [gpu]".to_owned()),
        label_b: Some("multi.litertlm [npu]".to_owned()),
        backend_a: Some("gpu".to_owned()),
        backend_b: Some("npu".to_owned()),
        ..DiffOptions::default()
      },
    )
    .expect("diff backends in single container");

    assert!(report.has_changes);
    assert_eq!(report.components.len(), 1);
    assert_eq!(report.components[0].backend_a.as_deref(), Some("gpu"));
    assert_eq!(report.components[0].backend_b.as_deref(), Some("npu"));
    assert_eq!(report.operators.dispatch_ops_a, 0);
    assert_eq!(report.operators.dispatch_ops_b, 4);

    // Standalone .tflite comparison works and rejects --backend-a cleanly.
    let standalone_ok =
      diff_standalone_models(&multi.models[0], &multi.models[1], &DiffOptions::default())
        .expect("standalone diff");
    assert!(standalone_ok.has_changes);
    assert_eq!(standalone_ok.operators.dispatch_ops_b, 4);

    let standalone_err = diff_standalone_models(
      &multi.models[0],
      &multi.models[1],
      &DiffOptions {
        backend_a: Some("gpu".to_owned()),
        ..DiffOptions::default()
      },
    );
    assert!(standalone_err.is_err());
  }

  fn mk_two_layer_lm_container(second_layer_swa: bool, second_layer_int4: bool) -> ContainerDag {
    use crate::dag::{CompositeInfo, DecodedCustomOptions};

    let mut tensors = Vec::new();
    let mut ops = Vec::new();

    let mut push_t = |name: &str,
                      dtype: &str,
                      shape: Vec<i32>,
                      role: TensorRole,
                      state_type: Option<StateBufferType>,
                      storage: TensorStorage,
                      quant: Option<QuantizationInfo>|
     -> usize {
      let idx = tensors.len();
      tensors.push(TensorNode {
        index: idx,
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
        quantization: quant,
        sparsity: None,
        variant_tensors: Vec::new(),
        inline_value: None,
        producer_op: None,
        consumer_ops: Vec::new(),
      });
      idx
    };

    let t_emb = push_t(
      "embeddings",
      "FLOAT32",
      vec![1, 1, 128],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    );
    let t_k0 = push_t(
      "kv_cache_k_0",
      "FLOAT32",
      vec![1, 2, 4096, 64],
      TensorRole::State,
      Some(StateBufferType::GlobalKeyCache),
      TensorStorage::None,
      None,
    );
    let t_v0 = push_t(
      "kv_cache_v_0",
      "FLOAT32",
      vec![1, 2, 64, 4096],
      TensorRole::State,
      Some(StateBufferType::GlobalValueCache),
      TensorStorage::None,
      None,
    );
    let t_k1 = push_t(
      "kv_cache_k_1",
      "FLOAT32",
      vec![1, 2, if second_layer_swa { 512 } else { 4096 }, 64],
      TensorRole::State,
      Some(if second_layer_swa {
        StateBufferType::LocalKeyCache
      } else {
        StateBufferType::GlobalKeyCache
      }),
      TensorStorage::None,
      None,
    );
    let t_v1 = push_t(
      "kv_cache_v_1",
      "FLOAT32",
      vec![1, 2, 64, if second_layer_swa { 512 } else { 4096 }],
      TensorRole::State,
      Some(if second_layer_swa {
        StateBufferType::LocalValueCache
      } else {
        StateBufferType::GlobalValueCache
      }),
      TensorStorage::None,
      None,
    );

    let mut cur = t_emb;
    let mut buf_id = 1u32;
    for layer in 0..2usize {
      let is_swa = layer == 1 && second_layer_swa;
      let is_int4 = layer == 1 && second_layer_int4;
      let (t_k, t_v) = if layer == 0 {
        (t_k0, t_v0)
      } else {
        (t_k1, t_v1)
      };
      let w_dtype = if is_int4 { "INT4" } else { "INT8" };
      let w_bytes = if is_int4 { 8192 } else { 16384 };

      let t_q_w = push_t(
        &format!("l{layer}_q_w"),
        w_dtype,
        vec![256, 128],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: w_bytes,
        },
        None,
      );
      buf_id += 1;
      let t_q = push_t(
        &format!("l{layer}_q"),
        "FLOAT32",
        vec![1, 1, 256],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let q_op = ops.len();
      ops.push(OperatorNode {
        index: q_op,
        opcode_index: 0,
        op_name: "FULLY_CONNECTED".to_owned(),
        display_name: "FULLY_CONNECTED".to_owned(),
        builtin_code: 9,
        custom_code: None,
        version: 1,
        inputs: vec![Some(cur), Some(t_q_w)],
        outputs: vec![Some(t_q)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: None,
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });

      let t_k_upd = push_t(
        &format!("l{layer}_k_upd"),
        "FLOAT32",
        vec![1, 2, if is_swa { 512 } else { 4096 }, 64],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let t_v_upd = push_t(
        &format!("l{layer}_v_upd"),
        "FLOAT32",
        vec![1, 2, 64, if is_swa { 512 } else { 4096 }],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let cache_op = ops.len();
      ops.push(OperatorNode {
        index: cache_op,
        opcode_index: 3,
        op_name: "STABLEHLO_COMPOSITE".to_owned(),
        display_name: "STABLEHLO_COMPOSITE:odml.cache_update".to_owned(),
        builtin_code: 206,
        custom_code: None,
        version: 1,
        inputs: vec![Some(t_q), Some(t_k), Some(t_v)],
        outputs: vec![Some(t_k_upd), Some(t_v_upd)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: Some(CompositeInfo {
          name: "odml.cache_update".to_owned(),
          version: 1,
          decomposition_subgraph_index: None,
          attributes: Some(DecodedCustomOptions::Flexbuffers {
            value: serde_json::json!({
              "cache_size": if is_swa { 512 } else { 4096 },
              "head_size": 64,
              "kv_cache_batch_size": 1,
              "is_ring_buffer": is_swa,
            }),
          }),
        }),
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });

      let t_sdpa = push_t(
        &format!("l{layer}_sdpa"),
        "FLOAT32",
        vec![1, 1, 128],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let sdpa_op = ops.len();
      ops.push(OperatorNode {
        index: sdpa_op,
        opcode_index: 1,
        op_name: "STABLEHLO_COMPOSITE".to_owned(),
        display_name: "STABLEHLO_COMPOSITE:odml.scaled_dot_product_attention".to_owned(),
        builtin_code: 206,
        custom_code: None,
        version: 1,
        inputs: vec![Some(t_q), Some(t_k_upd), Some(t_v_upd)],
        outputs: vec![Some(t_sdpa)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: Some(CompositeInfo {
          name: "odml.scaled_dot_product_attention".to_owned(),
          version: 1,
          decomposition_subgraph_index: None,
          attributes: Some(DecodedCustomOptions::Flexbuffers {
            value: serde_json::json!({
              "num_heads": 4,
              "num_kv_heads": 2,
              "head_dim": 64,
            }),
          }),
        }),
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });

      let t_res1 = push_t(
        &format!("l{layer}_res1"),
        "FLOAT32",
        vec![1, 1, 128],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let add1_op = ops.len();
      ops.push(OperatorNode {
        index: add1_op,
        opcode_index: 2,
        op_name: "ADD".to_owned(),
        display_name: "ADD".to_owned(),
        builtin_code: 0,
        custom_code: None,
        version: 1,
        inputs: vec![Some(cur), Some(t_sdpa)],
        outputs: vec![Some(t_res1)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: None,
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });

      let t_ffn_w = push_t(
        &format!("l{layer}_ffn_w"),
        w_dtype,
        vec![512, 128],
        TensorRole::Constant,
        None,
        TensorStorage::Inline {
          buffer_index: buf_id,
          size_bytes: w_bytes * 2,
        },
        None,
      );
      buf_id += 1;
      let t_ffn = push_t(
        &format!("l{layer}_ffn"),
        "FLOAT32",
        vec![1, 1, 128],
        TensorRole::Activation,
        None,
        TensorStorage::None,
        None,
      );
      let ffn_op = ops.len();
      ops.push(OperatorNode {
        index: ffn_op,
        opcode_index: 0,
        op_name: "FULLY_CONNECTED".to_owned(),
        display_name: "FULLY_CONNECTED".to_owned(),
        builtin_code: 9,
        custom_code: None,
        version: 1,
        inputs: vec![Some(t_res1), Some(t_ffn_w)],
        outputs: vec![Some(t_ffn)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: None,
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });

      let t_res2 = push_t(
        &format!("l{layer}_res2"),
        "FLOAT32",
        vec![1, 1, 128],
        if layer == 1 {
          TensorRole::GraphOutput
        } else {
          TensorRole::Activation
        },
        None,
        TensorStorage::None,
        None,
      );
      let add2_op = ops.len();
      ops.push(OperatorNode {
        index: add2_op,
        opcode_index: 2,
        op_name: "ADD".to_owned(),
        display_name: "ADD".to_owned(),
        builtin_code: 0,
        custom_code: None,
        version: 1,
        inputs: vec![Some(t_res1), Some(t_ffn)],
        outputs: vec![Some(t_res2)],
        intermediates: Vec::new(),
        mutating_variable_inputs: Vec::new(),
        composite: None,
        builtin_options_type: None,
        builtin_options: None,
        custom_options: None,
        subgraph_refs: Vec::new(),
      });
      cur = t_res2;
    }

    drop(push_t);
    for op in &ops {
      for &t_idx in op.inputs.iter().flatten() {
        tensors[t_idx].consumer_ops.push(op.index);
      }
      for &t_idx in op.outputs.iter().flatten() {
        tensors[t_idx].producer_op = Some(op.index);
      }
    }

    let mut op_hist = BTreeMap::new();
    for op in &ops {
      *op_hist.entry(op.display_name.clone()).or_insert(0) += 1;
    }

    ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 131_072,
      header_end_offset: 256,
      system_metadata: BTreeMap::new(),
      sections: vec![SectionInfo {
        index: 0,
        data_type: SectionDataType::TFLiteModel,
        data_type_code: 3,
        begin_offset: 256,
        end_offset: 131_072,
        size_bytes: 130_816,
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
        sha256: None,
        attributes: BTreeMap::new(),
      }],
      weight_sections: Vec::new(),
      llm_metadata: None,
      executor_metadata: Some(ExecutorMetadataInfo {
        section_index: 1,
        llm_executor: Some(LlmExecutorMetadataInfo {
          max_history_size: Some(4096),
          state_buffers: Vec::new(),
          attention_mask_settings: Some(AttentionMaskSettingsInfo {
            attention_mask_type: Some("CAUSAL".to_owned()),
            local_attention_mask_type: second_layer_swa.then(|| "SLIDING_WINDOW".to_owned()),
            sliding_window_size: second_layer_swa.then_some(512),
          }),
        }),
        llm_npu_executor: None,
      }),
      tokenizer: None,
      sha256_checks: None,
      models: vec![ModelDag {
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
            name: "hidden".to_owned(),
            tensor_index: cur,
          }],
        }],
        external_buffer_groups: Vec::new(),
        operator_histogram: op_hist,
        weight_summary: WeightSummary::default(),
        state_feedback_edges: Vec::new(),
        subgraph_call_edges: Vec::new(),
        subgraphs: vec![SubgraphDag {
          index: 0,
          name: Some("decode".to_owned()),
          signature_keys: vec!["decode".to_owned()],
          inputs: vec![t_emb, t_k0, t_v0, t_k1, t_v1],
          outputs: vec![cur],
          tensors,
          operators: ops,
          edges: Vec::new(),
        }],
      }],
    }
  }

  #[test]
  fn detects_layer_schedule_kv_role_and_per_layer_quant_changes() {
    let all_global_int8 = mk_two_layer_lm_container(false, false);
    let hybrid_swa_int4 = mk_two_layer_lm_container(true, true);

    let report = diff_containers(&all_global_int8, &hybrid_swa_int4, &DiffOptions::default())
      .expect("diff two-layer LMs");

    assert!(report.has_changes);
    assert!(report.architecture.schedule_changed);
    assert_eq!(report.architecture.layer_diffs.len(), 1);
    let l1 = &report.architecture.layer_diffs[0];
    assert_eq!(l1.layer_index, 1);
    assert_eq!(l1.status, DiffStatus::Modified);
    assert!(l1.weight_bytes_delta < 0);
    assert!(
      l1.details.iter().any(|d| d.field == "mixer.kind"),
      "expected mixer.kind diff, got {:?}",
      l1.details
    );

    assert_eq!(report.architecture.kv_cache.global_kv_layers_a, 2);
    assert_eq!(report.architecture.kv_cache.global_kv_layers_b, 1);
    assert_eq!(report.architecture.kv_cache.swa_kv_layers_a, 0);
    assert_eq!(report.architecture.kv_cache.swa_kv_layers_b, 1);
    assert_eq!(report.architecture.kv_cache.sliding_window_a, None);
    assert_eq!(report.architecture.kv_cache.sliding_window_b, Some(512));

    let text = format_diff_report(&report);
    assert!(text.contains("Layer Schedule A:"));
    assert!(text.contains("Layer Schedule B:"));
    assert!(text.contains("Changed Layers (1):"));
    assert!(text.contains("state_layers: global 2->1, swa 0->1"));
  }
}
