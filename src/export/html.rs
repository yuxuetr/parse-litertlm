use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::arch::{ArchitectureReport, ComponentRole};
use crate::dag::{
  DecodedCustomOptions, ModelDag, OperatorNode, QuantizationDetailsInfo, SubgraphDag, TensorNode,
  TensorStorage,
};
use crate::error::ParseError;

use super::format_small_const;

const EXPLORER_TEMPLATE: &str = include_str!("explorer_template.html");

/// Options controlling zero-dependency single-file HTML architecture explorer generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HtmlExplorerOptions {
  /// Document and header title (defaults to `"LiteRT-LM Architecture Explorer"`).
  pub title: Option<String>,
  /// Maximum number of operators embedded per auxiliary/composite decomposition subgraph.
  pub max_aux_subgraph_ops: usize,
}

impl Default for HtmlExplorerOptions {
  fn default() -> Self {
    Self {
      title: None,
      max_aux_subgraph_ops: 2048,
    }
  }
}

/// Key-value attribute pair in Google AI Edge Model Explorer custom JSON graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelExplorerKeyValue {
  pub key: String,
  pub value: String,
}

/// Directed incoming edge in Google AI Edge Model Explorer custom JSON graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelExplorerEdge {
  pub source_node_id: String,
  pub source_node_output_id: String,
  pub target_node_input_id: String,
}

/// Input/output tensor metadata entry in Google AI Edge Model Explorer custom JSON graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelExplorerTensorMeta {
  pub id: String,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub attrs: Vec<ModelExplorerKeyValue>,
}

/// Operator or port node in Google AI Edge Model Explorer custom JSON graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelExplorerNode {
  pub id: String,
  pub label: String,
  #[serde(default, skip_serializing_if = "String::is_empty")]
  pub namespace: String,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub subgraph_ids: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub attrs: Vec<ModelExplorerKeyValue>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub incoming_edges: Vec<ModelExplorerEdge>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub inputs_metadata: Vec<ModelExplorerTensorMeta>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub outputs_metadata: Vec<ModelExplorerTensorMeta>,
}

/// Single graph inside a Google AI Edge Model Explorer [`ModelExplorerCollection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelExplorerGraph {
  pub id: String,
  pub nodes: Vec<ModelExplorerNode>,
}

/// Top-level Google AI Edge Model Explorer custom JSON graph collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelExplorerCollection {
  pub label: String,
  pub graphs: Vec<ModelExplorerGraph>,
}

#[derive(Serialize)]
struct HtmlExplorerPayload<'a> {
  title: String,
  generator_version: &'static str,
  report: &'a ArchitectureReport,
  graphs: Vec<EmbeddedModelGraph>,
}

#[derive(Serialize)]
struct EmbeddedModelGraph {
  section_index: Option<usize>,
  model_type: Option<String>,
  role: ComponentRole,
  backend_constraint: Option<String>,
  total_subgraphs: usize,
  total_ops: usize,
  canonical_subgraph: usize,
  subgraphs: Vec<EmbeddedSubgraph>,
}

#[derive(Serialize)]
struct EmbeddedSubgraph {
  index: usize,
  name: Option<String>,
  inputs: Vec<usize>,
  outputs: Vec<usize>,
  truncated: bool,
  tensors: Vec<EmbeddedTensor>,
  operators: Vec<EmbeddedOp>,
}

#[derive(Serialize)]
struct EmbeddedTensor {
  i: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  name: Option<String>,
  dtype: String,
  shape: Vec<i32>,
  role: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  quant: Option<String>,
  storage_kind: &'static str,
  storage_bytes: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  inline_value: Option<String>,
}

#[derive(Serialize)]
struct EmbeddedOp {
  i: usize,
  op: String,
  name: String,
  inputs: Vec<Option<usize>>,
  outputs: Vec<Option<usize>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  composite_name: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  decomp_sg: Option<usize>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  subgraph_refs: Vec<usize>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  attrs: BTreeMap<String, Value>,
}

/// Renders an offline, zero-dependency single-file interactive HTML architecture explorer.
///
/// The emitted HTML embeds the Level-4 [`ArchitectureReport`] alongside compact operator/tensor
/// topology metadata from `models` (excluding raw weight payloads) to support Level 1 (System
/// Pipeline) -> Level 2 (Layer Schedule) -> Level 3 (Subgraph Op DAG + composite drill-in)
/// interactive exploration and client-side Model Explorer JSON export.
pub fn render_architecture_html(
  report: &ArchitectureReport,
  models: &[&ModelDag],
  options: &HtmlExplorerOptions,
) -> Result<String, ParseError> {
  let title = options
    .title
    .clone()
    .unwrap_or_else(|| default_report_title(report));

  let graphs: Vec<EmbeddedModelGraph> = models
    .iter()
    .filter(|m| !m.subgraphs.is_empty())
    .map(|m| embed_model_graph(report, m, options.max_aux_subgraph_ops))
    .collect();

  let payload = HtmlExplorerPayload {
    title: title.clone(),
    generator_version: env!("CARGO_PKG_VERSION"),
    report,
    graphs,
  };

  let raw_json =
    serde_json::to_string(&payload).map_err(|err| ParseError::Export(err.to_string()))?;
  let safe_json = escape_json_for_script_tag(&raw_json);
  let safe_title = escape_html(&title);

  Ok(
    EXPLORER_TEMPLATE
      .replace("__TITLE__", &safe_title)
      .replace("__PAYLOAD_JSON__", &safe_json),
  )
}

/// Exports recovered hierarchical layer namespaces and canonical operator DAGs in Google AI Edge
/// Model Explorer compatible custom JSON graph format.
pub fn export_model_explorer_json(
  report: &ArchitectureReport,
  models: &[&ModelDag],
  label: Option<&str>,
) -> ModelExplorerCollection {
  let collection_label = label
    .map(ToOwned::to_owned)
    .unwrap_or_else(|| default_report_title(report));
  let mut graphs = Vec::new();

  for model in models {
    let Some(canonical_sg_idx) = resolve_canonical_subgraph_index(report, model) else {
      continue;
    };
    let Some(sg) = model.subgraphs.get(canonical_sg_idx) else {
      continue;
    };

    let role = ComponentRole::from_model_type(model.model_type.as_deref());
    let graph_id = match (model.model_type.as_deref(), model.section_index) {
      (Some(mt), Some(sec)) => format!("{mt}_sec{sec}"),
      (Some(mt), None) => mt.to_owned(),
      (None, Some(sec)) => format!("model_sec{sec}"),
      (None, None) => format!("{role:?}_sg{canonical_sg_idx}"),
    };

    let mut producer_by_tensor: HashMap<usize, (String, String)> = HashMap::new();
    for (slot, &t_idx) in sg.inputs.iter().enumerate() {
      producer_by_tensor.insert(t_idx, ("GraphInputs".to_owned(), slot.to_string()));
    }
    for op in &sg.operators {
      for (slot, out_opt) in op.outputs.iter().enumerate() {
        if let Some(t_idx) = out_opt {
          producer_by_tensor.insert(*t_idx, (format!("op_{}", op.index), slot.to_string()));
        }
      }
    }

    let mut nodes = Vec::with_capacity(sg.operators.len() + 2);

    if !sg.inputs.is_empty() {
      let outputs_metadata = sg
        .inputs
        .iter()
        .enumerate()
        .filter_map(|(slot, &t_idx)| {
          let t = sg.tensors.get(t_idx)?;
          Some(ModelExplorerTensorMeta {
            id: slot.to_string(),
            attrs: tensor_meta_attrs(t),
          })
        })
        .collect();
      nodes.push(ModelExplorerNode {
        id: "GraphInputs".to_owned(),
        label: "GraphInputs".to_owned(),
        namespace: String::new(),
        subgraph_ids: Vec::new(),
        attrs: Vec::new(),
        incoming_edges: Vec::new(),
        inputs_metadata: Vec::new(),
        outputs_metadata,
      });
    }

    for op in &sg.operators {
      let mut incoming_edges = Vec::new();
      let mut inputs_metadata = Vec::new();
      for (slot, in_opt) in op.inputs.iter().enumerate() {
        let Some(t_idx) = in_opt else {
          continue;
        };
        if let Some((src_id, src_out)) = producer_by_tensor.get(t_idx) {
          incoming_edges.push(ModelExplorerEdge {
            source_node_id: src_id.clone(),
            source_node_output_id: src_out.clone(),
            target_node_input_id: slot.to_string(),
          });
        }
        if let Some(t) = sg.tensors.get(*t_idx) {
          inputs_metadata.push(ModelExplorerTensorMeta {
            id: slot.to_string(),
            attrs: tensor_meta_attrs(t),
          });
        }
      }

      let mut outputs_metadata = Vec::new();
      for (slot, out_opt) in op.outputs.iter().enumerate() {
        let Some(t_idx) = out_opt else {
          continue;
        };
        if let Some(t) = sg.tensors.get(*t_idx) {
          outputs_metadata.push(ModelExplorerTensorMeta {
            id: slot.to_string(),
            attrs: tensor_meta_attrs(t),
          });
        }
      }

      let attrs: Vec<ModelExplorerKeyValue> = collect_op_attrs(op)
        .into_iter()
        .map(|(k, v)| ModelExplorerKeyValue {
          key: k,
          value: match v {
            Value::String(s) => s,
            other => other.to_string(),
          },
        })
        .collect();

      let subgraph_ids: Vec<String> = op
        .composite
        .as_ref()
        .and_then(|c| c.decomposition_subgraph_index)
        .map(|idx| vec![format!("{graph_id}_sg{idx}")])
        .unwrap_or_default();

      nodes.push(ModelExplorerNode {
        id: format!("op_{}", op.index),
        label: op
          .composite
          .as_ref()
          .map_or_else(|| op.display_name.clone(), |c| c.name.clone()),
        namespace: resolve_op_namespace(report, model, canonical_sg_idx, op.index, role),
        subgraph_ids,
        attrs,
        incoming_edges,
        inputs_metadata,
        outputs_metadata,
      });
    }

    if !sg.outputs.is_empty() {
      let mut incoming_edges = Vec::new();
      let mut inputs_metadata = Vec::new();
      for (slot, &t_idx) in sg.outputs.iter().enumerate() {
        if let Some((src_id, src_out)) = producer_by_tensor.get(&t_idx) {
          incoming_edges.push(ModelExplorerEdge {
            source_node_id: src_id.clone(),
            source_node_output_id: src_out.clone(),
            target_node_input_id: slot.to_string(),
          });
        }
        if let Some(t) = sg.tensors.get(t_idx) {
          inputs_metadata.push(ModelExplorerTensorMeta {
            id: slot.to_string(),
            attrs: tensor_meta_attrs(t),
          });
        }
      }
      nodes.push(ModelExplorerNode {
        id: "GraphOutputs".to_owned(),
        label: "GraphOutputs".to_owned(),
        namespace: String::new(),
        subgraph_ids: Vec::new(),
        attrs: Vec::new(),
        incoming_edges,
        inputs_metadata,
        outputs_metadata: Vec::new(),
      });
    }

    graphs.push(ModelExplorerGraph {
      id: graph_id,
      nodes,
    });
  }

  ModelExplorerCollection {
    label: collection_label,
    graphs,
  }
}

fn default_report_title(report: &ArchitectureReport) -> String {
  if let Some(mt) = report
    .llm_metadata
    .as_ref()
    .and_then(|m| m.model_type.as_deref())
  {
    format!("LiteRT-LM Architecture Explorer — {mt}")
  } else {
    "LiteRT-LM Architecture Explorer".to_owned()
  }
}

fn resolve_canonical_subgraph_index(
  report: &ArchitectureReport,
  model: &ModelDag,
) -> Option<usize> {
  if let Some(lm) = &report.language_model
    && lm.section_index == model.section_index
    && lm.canonical_subgraph < model.subgraphs.len()
  {
    return Some(lm.canonical_subgraph);
  }
  if let Some(vis) = &report.vision_encoder
    && vis.section_index == model.section_index
    && vis.canonical_subgraph < model.subgraphs.len()
  {
    return Some(vis.canonical_subgraph);
  }
  if let Some(aud) = &report.audio_encoder
    && aud.section_index == model.section_index
    && aud.canonical_subgraph < model.subgraphs.len()
  {
    return Some(aud.canonical_subgraph);
  }
  if let Some(mtp) = &report.mtp_drafter
    && mtp.section_index == model.section_index
    && mtp.canonical_subgraph < model.subgraphs.len()
  {
    return Some(mtp.canonical_subgraph);
  }
  if let Some(sig) = model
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
    && sig.subgraph_index < model.subgraphs.len()
  {
    return Some(sig.subgraph_index);
  }
  (!model.subgraphs.is_empty()).then_some(0)
}

fn embed_model_graph(
  report: &ArchitectureReport,
  model: &ModelDag,
  max_aux_subgraph_ops: usize,
) -> EmbeddedModelGraph {
  let canonical_sg = resolve_canonical_subgraph_index(report, model).unwrap_or(0);
  let mut included_sgs: BTreeSet<usize> = BTreeSet::new();
  included_sgs.insert(canonical_sg);

  if let Some(sg) = model.subgraphs.get(canonical_sg) {
    for op in &sg.operators {
      if let Some(decomp_idx) = op
        .composite
        .as_ref()
        .and_then(|c| c.decomposition_subgraph_index)
        && decomp_idx < model.subgraphs.len()
      {
        included_sgs.insert(decomp_idx);
      }
      for r in &op.subgraph_refs {
        if r.subgraph_index < model.subgraphs.len() {
          included_sgs.insert(r.subgraph_index);
        }
      }
    }
  }

  let subgraphs: Vec<EmbeddedSubgraph> = included_sgs
    .into_iter()
    .filter_map(|sg_idx| {
      let sg = model.subgraphs.get(sg_idx)?;
      let op_limit = if sg_idx == canonical_sg {
        None
      } else {
        Some(max_aux_subgraph_ops)
      };
      Some(embed_subgraph(sg, op_limit))
    })
    .collect();

  let role = ComponentRole::from_model_type(model.model_type.as_deref());
  let total_ops: usize = model.subgraphs.iter().map(|s| s.operators.len()).sum();

  EmbeddedModelGraph {
    section_index: model.section_index,
    model_type: model.model_type.clone(),
    role,
    backend_constraint: model.backend_constraint.clone(),
    total_subgraphs: model.subgraphs.len(),
    total_ops,
    canonical_subgraph: canonical_sg,
    subgraphs,
  }
}

fn embed_subgraph(sg: &SubgraphDag, op_limit: Option<usize>) -> EmbeddedSubgraph {
  let (ops_slice, truncated) = match op_limit {
    Some(limit) if sg.operators.len() > limit => (&sg.operators[..limit], true),
    _ => (sg.operators.as_slice(), false),
  };

  let mut referenced_tensors: BTreeSet<usize> = BTreeSet::new();
  referenced_tensors.extend(sg.inputs.iter().copied());
  referenced_tensors.extend(sg.outputs.iter().copied());
  for op in ops_slice {
    referenced_tensors.extend(op.inputs.iter().flatten().copied());
    referenced_tensors.extend(op.outputs.iter().flatten().copied());
  }

  let tensors: Vec<EmbeddedTensor> = referenced_tensors
    .into_iter()
    .filter_map(|idx| sg.tensors.get(idx).map(embed_tensor))
    .collect();

  let operators: Vec<EmbeddedOp> = ops_slice.iter().map(embed_op).collect();

  EmbeddedSubgraph {
    index: sg.index,
    name: sg.name.clone(),
    inputs: sg.inputs.clone(),
    outputs: sg.outputs.clone(),
    truncated,
    tensors,
    operators,
  }
}

fn embed_tensor(t: &TensorNode) -> EmbeddedTensor {
  let (storage_kind, storage_bytes) = match &t.storage {
    TensorStorage::None => ("none", 0),
    TensorStorage::Inline { size_bytes, .. } => ("inline", *size_bytes),
    TensorStorage::AppendedOffset { size_bytes, .. } => ("appended", *size_bytes),
    TensorStorage::ExternalBuffer { length, .. } => ("external", *length),
  };

  let quant = t.quantization.as_ref().map(|q| match &q.details {
    Some(QuantizationDetailsInfo::Blockwise { block_size, .. }) => {
      format!("blockwise({block_size})")
    }
    Some(QuantizationDetailsInfo::MultiAxis { .. }) => "multi_axis".to_owned(),
    Some(QuantizationDetailsInfo::Custom { .. }) => "custom_quant".to_owned(),
    None if q.scale_count > 1 => format!("per_ch(dim={})", q.quantized_dimension),
    None if q.scale_count == 1 => "per_tensor".to_owned(),
    None => "quant".to_owned(),
  });

  EmbeddedTensor {
    i: t.index,
    name: t.name.clone(),
    dtype: t.dtype.clone(),
    shape: t.shape.clone(),
    role: format!("{:?}", t.role),
    quant,
    storage_kind,
    storage_bytes,
    inline_value: t.inline_value.as_ref().map(format_small_const),
  }
}

fn embed_op(op: &OperatorNode) -> EmbeddedOp {
  let composite_name = op.composite.as_ref().map(|c| c.name.clone());
  let decomp_sg = op
    .composite
    .as_ref()
    .and_then(|c| c.decomposition_subgraph_index);
  let subgraph_refs: Vec<usize> = op.subgraph_refs.iter().map(|r| r.subgraph_index).collect();

  EmbeddedOp {
    i: op.index,
    op: op.op_name.clone(),
    name: op.display_name.clone(),
    inputs: op.inputs.clone(),
    outputs: op.outputs.clone(),
    composite_name,
    decomp_sg,
    subgraph_refs,
    attrs: collect_op_attrs(op),
  }
}

fn collect_op_attrs(op: &OperatorNode) -> BTreeMap<String, Value> {
  let mut attrs = BTreeMap::new();
  if let Some(Value::Object(map)) = &op.builtin_options {
    for (k, v) in map {
      attrs.insert(k.clone(), v.clone());
    }
  }
  if let Some(DecodedCustomOptions::Flexbuffers {
    value: Value::Object(map),
  }) = &op.custom_options
  {
    for (k, v) in map {
      attrs.insert(k.clone(), v.clone());
    }
  }
  if let Some(comp) = &op.composite
    && let Some(DecodedCustomOptions::Flexbuffers {
      value: Value::Object(map),
    }) = &comp.attributes
  {
    for (k, v) in map {
      attrs.insert(k.clone(), v.clone());
    }
  }
  attrs
}

fn tensor_meta_attrs(t: &TensorNode) -> Vec<ModelExplorerKeyValue> {
  let shape_str = format!("{}{:?}", t.dtype, t.shape);
  let mut attrs = vec![ModelExplorerKeyValue {
    key: "tensor_shape".to_owned(),
    value: shape_str,
  }];
  if let Some(name) = &t.name {
    attrs.push(ModelExplorerKeyValue {
      key: "tensor_name".to_owned(),
      value: name.clone(),
    });
  }
  attrs
}

fn resolve_op_namespace(
  report: &ArchitectureReport,
  model: &ModelDag,
  sg_idx: usize,
  op_idx: usize,
  role: ComponentRole,
) -> String {
  if let Some(lm) = &report.language_model
    && lm.section_index == model.section_index
    && lm.canonical_subgraph == sg_idx
  {
    for layer in &lm.layers {
      if op_idx >= layer.op_range.0 && op_idx < layer.op_range.1 {
        let prefix = format!("language_model/layer_{:02}", layer.layer_index);
        if op_idx >= layer.mixer.op_range.0 && op_idx < layer.mixer.op_range.1 {
          return format!("{prefix}/mixer");
        }
        if let Some(ffn) = &layer.ffn
          && op_idx >= ffn.op_range.0
          && op_idx < ffn.op_range.1
        {
          return format!("{prefix}/ffn");
        }
        if layer
          .post_layer_injections
          .iter()
          .any(|inj| op_idx >= inj.op_range.0 && op_idx < inj.op_range.1)
        {
          return format!("{prefix}/inter_layer");
        }
        return prefix;
      }
    }
    if let Some(first) = lm.layers.first()
      && op_idx < first.op_range.0
    {
      return "language_model/stem".to_owned();
    }
    if let Some(last) = lm.layers.last()
      && op_idx >= last.op_range.1
    {
      return "language_model/lm_head".to_owned();
    }
    return "language_model".to_owned();
  }

  if let Some(vis) = &report.vision_encoder
    && vis.section_index == model.section_index
    && vis.canonical_subgraph == sg_idx
  {
    for layer in &vis.layers {
      if op_idx >= layer.op_range.0 && op_idx < layer.op_range.1 {
        let prefix = format!("vision_encoder/layer_{:02}", layer.layer_index);
        if op_idx >= layer.attn_op_range.0 && op_idx < layer.attn_op_range.1 {
          return format!("{prefix}/attn");
        }
        if let Some(mlp) = layer.mlp_op_range
          && op_idx >= mlp.0
          && op_idx < mlp.1
        {
          return format!("{prefix}/mlp");
        }
        return prefix;
      }
    }
    return "vision_encoder/stem_or_head".to_owned();
  }

  if let Some(aud) = &report.audio_encoder
    && aud.section_index == model.section_index
    && aud.canonical_subgraph == sg_idx
  {
    for layer in &aud.layers {
      if op_idx >= layer.op_range.0 && op_idx < layer.op_range.1 {
        let prefix = format!("audio_encoder/layer_{:02}", layer.layer_index);
        if let Some(r) = layer.ffn1_op_range
          && op_idx >= r.0
          && op_idx < r.1
        {
          return format!("{prefix}/ffn1");
        }
        if let Some(r) = layer.attn_op_range
          && op_idx >= r.0
          && op_idx < r.1
        {
          return format!("{prefix}/attn");
        }
        if let Some(r) = layer.conv_op_range
          && op_idx >= r.0
          && op_idx < r.1
        {
          return format!("{prefix}/conv");
        }
        if let Some(r) = layer.ffn2_op_range
          && op_idx >= r.0
          && op_idx < r.1
        {
          return format!("{prefix}/ffn2");
        }
        return prefix;
      }
    }
    return "audio_encoder/subsampling_or_head".to_owned();
  }

  if let Some(mtp) = &report.mtp_drafter
    && mtp.section_index == model.section_index
    && mtp.canonical_subgraph == sg_idx
  {
    for layer in &mtp.layers {
      if op_idx >= layer.op_range.0 && op_idx < layer.op_range.1 {
        let prefix = format!("mtp_drafter/layer_{:02}", layer.layer_index);
        if op_idx >= layer.mixer.op_range.0 && op_idx < layer.mixer.op_range.1 {
          return format!("{prefix}/mixer");
        }
        if let Some(ffn) = &layer.ffn
          && op_idx >= ffn.op_range.0
          && op_idx < ffn.op_range.1
        {
          return format!("{prefix}/ffn");
        }
        return prefix;
      }
    }
    return "mtp_drafter/fusion_or_head".to_owned();
  }

  format!("{role:?}")
}

fn escape_html(input: &str) -> String {
  let mut out = String::with_capacity(input.len());
  for ch in input.chars() {
    match ch {
      '&' => out.push_str("&amp;"),
      '<' => out.push_str("&lt;"),
      '>' => out.push_str("&gt;"),
      '"' => out.push_str("&quot;"),
      '\'' => out.push_str("&#39;"),
      _ => out.push(ch),
    }
  }
  out
}

/// Escapes JSON for safe embedding inside `<script type="application/json">...</script>`,
/// neutralizing `</script>`, HTML comments (`<!--`), and JS line separators.
fn escape_json_for_script_tag(json: &str) -> String {
  let mut out = String::with_capacity(json.len());
  for ch in json.chars() {
    match ch {
      '<' => out.push_str("\\u003c"),
      '>' => out.push_str("\\u003e"),
      '&' => out.push_str("\\u0026"),
      '\u{2028}' => out.push_str("\\u2028"),
      '\u{2029}' => out.push_str("\\u2029"),
      _ => out.push(ch),
    }
  }
  out
}
