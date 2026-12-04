use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::container::Sha256CheckStatus;
use crate::dag::{
  ContainerDag, EdgeEndpoint, ModelDag, OperatorNode, SubgraphCallKind, SubgraphDag, TensorNode,
  TensorRole, TensorStorage,
};
use crate::error::ParseError;

/// Options controlling terminal summary verbosity.
#[derive(Debug, Clone, Default)]
pub struct SummaryOptions {
  /// When `true`, list every composite decomposition subgraph and every individual call edge
  /// instead of grouping composite families.
  pub show_all_subgraphs: bool,
  /// When `true`, print the full `jinja_prompt_template` from `LlmMetadataProto`.
  pub show_template: bool,
}

/// Selects a target subgraph by index, subgraph name, or `SignatureDef` key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubgraphSelector {
  Index(usize),
  NameOrSignature(String),
}

/// Configuration for Graphviz `.dot` rendering.
#[derive(Debug, Clone, Default)]
pub struct DotOptions {
  /// Target root subgraph (defaults to subgraph 0).
  pub subgraph: Option<SubgraphSelector>,
  /// Expand `STABLEHLO_COMPOSITE` and control-flow target subgraphs into nested clusters.
  pub expand_composites: bool,
  /// Render constant weights as explicit nodes instead of folding them into operator labels.
  pub include_weights: bool,
  /// Optional half-open operator index range `[start, end)` on the root subgraph.
  pub op_range: Option<(usize, usize)>,
}

/// Formats a concise human-readable terminal summary of a `.litertlm` container and its DAGs.
pub fn format_summary(dag: &ContainerDag) -> String {
  format_summary_with_options(dag, &SummaryOptions::default())
}

/// Formats a terminal summary of a `.litertlm` container with configurable verbosity.
pub fn format_summary_with_options(dag: &ContainerDag, options: &SummaryOptions) -> String {
  let mut out = String::new();
  let _ = writeln!(
    &mut out,
    "LiteRT-LM Container v{} | File: {} ({} bytes) | Header end: {}",
    dag.format_version,
    format_bytes(dag.file_size),
    dag.file_size,
    dag.header_end_offset,
  );

  if !dag.system_metadata.is_empty() {
    let _ = writeln!(&mut out, "\nSystem Metadata:");
    for (key, val) in &dag.system_metadata {
      let _ = writeln!(&mut out, "  {key}: {val}");
    }
  }

  let _ = writeln!(&mut out, "\nSections ({}):", dag.sections.len());
  let _ = writeln!(
    &mut out,
    "  {:<4} {:<24} {:<26} {:<10} {:>12}  Offset Range",
    "Idx", "Type", "Model Type", "Backend", "Size"
  );
  for sec in &dag.sections {
    let model_type = sec.model_type.as_deref().unwrap_or("-");
    let backend = sec.backend_constraint.as_deref().unwrap_or("-");
    let _ = writeln!(
      &mut out,
      "  {:<4} {:<24} {:<26} {:<10} {:>12}  [{}..{})",
      sec.index,
      sec.data_type.to_string(),
      model_type,
      backend,
      format_bytes(sec.size_bytes),
      sec.begin_offset,
      sec.end_offset,
    );
  }

  if let Some(checks) = &dag.sha256_checks {
    let _ = writeln!(&mut out, "\nSHA-256 Verification:");
    for check in checks {
      let status = match &check.result {
        Sha256CheckStatus::Verified => "OK".to_owned(),
        Sha256CheckStatus::Placeholder => "PLACEHOLDER (unset)".to_owned(),
        Sha256CheckStatus::NotRecorded => "NOT RECORDED".to_owned(),
        Sha256CheckStatus::Mismatch { expected, actual } => {
          format!("MISMATCH (expected {expected}, got {actual})")
        }
      };
      let _ = writeln!(
        &mut out,
        "  Section #{:<3} {:<24} {}",
        check.section_index,
        check.data_type.to_string(),
        status,
      );
    }
  }

  if !dag.weight_sections.is_empty() {
    let total_ext: u64 = dag.weight_sections.iter().map(|w| w.size_bytes).sum();
    let _ = writeln!(
      &mut out,
      "\nExternal Weight Sections ({}, total {}):",
      dag.weight_sections.len(),
      format_bytes(total_ext),
    );
    for w in &dag.weight_sections {
      let _ = writeln!(
        &mut out,
        "  Section #{:<3} model_type={} size={} [{}..{})",
        w.section_index,
        w.model_type.as_deref().unwrap_or("-"),
        format_bytes(w.size_bytes),
        w.begin_offset,
        w.end_offset,
      );
    }
  }

  if let Some(llm) = &dag.llm_metadata {
    let _ = writeln!(&mut out, "\nLLM Metadata (Section #{}):", llm.section_index);
    if let Some(mt) = &llm.model_type {
      let _ = writeln!(&mut out, "  model_type: {mt}");
    }
    if let Some(max_tok) = llm.max_num_tokens {
      let _ = writeln!(&mut out, "  max_num_tokens: {max_tok}");
    }
    if let Some(start) = &llm.start_token {
      let _ = writeln!(&mut out, "  start_token: {start}");
    }
    if !llm.stop_tokens.is_empty() {
      let stops: Vec<String> = llm.stop_tokens.iter().map(ToString::to_string).collect();
      let _ = writeln!(&mut out, "  stop_tokens: [{}]", stops.join(", "));
    }
    if let Some(pad) = &llm.pad_token {
      let _ = writeln!(&mut out, "  pad_token: {pad}");
    }
    if let Some(sp) = &llm.sampler_params {
      let _ = writeln!(
        &mut out,
        "  sampler_params: type={}, k={}, p={}, temperature={}, backend={}",
        sp.sampler_type, sp.k, sp.p, sp.temperature, sp.backend,
      );
    }
    if !llm.channels.is_empty() {
      let chans: Vec<String> = llm
        .channels
        .iter()
        .map(|c| format!("{} ({:?} .. {:?})", c.channel_name, c.start, c.end))
        .collect();
      let _ = writeln!(&mut out, "  channels: {}", chans.join(", "));
    }
    if let Some(v) = llm.supports_thinking {
      let _ = writeln!(&mut out, "  supports_thinking: {v}");
    }
    if let Some(v) = llm.supports_function_calling {
      let _ = writeln!(&mut out, "  supports_function_calling: {v}");
    }
    if let Some(ver) = &llm.min_runtime_version {
      let _ = writeln!(&mut out, "  min_runtime_version: {ver}");
    }
    if let Some(tc) = &llm.tool_call_config {
      let _ = writeln!(
        &mut out,
        "  tool_call_config: fence={:?}..{:?}, syntax={}",
        tc.fence_start.as_deref().unwrap_or(""),
        tc.fence_end.as_deref().unwrap_or(""),
        tc.syntax_kind.as_deref().unwrap_or("none"),
      );
    }
    if let Some(tpl) = &llm.jinja_prompt_template {
      let lines = tpl.lines().count();
      if options.show_template {
        let _ = writeln!(
          &mut out,
          "  jinja_prompt_template ({} bytes, {lines} lines):",
          tpl.len()
        );
        for line in tpl.lines() {
          let _ = writeln!(&mut out, "    {line}");
        }
      } else {
        let _ = writeln!(
          &mut out,
          "  jinja_prompt_template: {} bytes, {lines} lines (use --show-template to print)",
          tpl.len(),
        );
      }
    }
  }

  if let Some(exec_meta) = &dag.executor_metadata {
    let _ = writeln!(
      &mut out,
      "\nExecutor Metadata (Section #{}):",
      exec_meta.section_index
    );
    if let Some(llm_exec) = &exec_meta.llm_executor {
      if let Some(max_hist) = llm_exec.max_history_size {
        let _ = writeln!(&mut out, "  max_history_size: {max_hist}");
      }
      if let Some(ams) = &llm_exec.attention_mask_settings {
        let _ = writeln!(
          &mut out,
          "  attention_mask: type={}, local={}, sliding_window={}",
          ams.attention_mask_type.as_deref().unwrap_or("-"),
          ams.local_attention_mask_type.as_deref().unwrap_or("-"),
          ams
            .sliding_window_size
            .map_or_else(|| "-".to_owned(), |v| v.to_string()),
        );
      }
      if !llm_exec.state_buffers.is_empty() {
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct StateGroupKey {
          state_type: String,
          sequence_axis: Option<i32>,
          min_len: Option<i32>,
          max_len: Option<i32>,
        }
        let mut grouped: BTreeMap<StateGroupKey, usize> = BTreeMap::new();
        for sb in &llm_exec.state_buffers {
          *grouped
            .entry(StateGroupKey {
              state_type: sb.state_type.to_string(),
              sequence_axis: sb.sequence_axis,
              min_len: sb.minimum_sequence_length,
              max_len: sb.maximum_sequence_length,
            })
            .or_insert(0) += 1;
        }
        let _ = writeln!(
          &mut out,
          "  state_buffers ({} total):",
          llm_exec.state_buffers.len()
        );
        for (key, count) in grouped {
          let mut details = Vec::new();
          if let Some(a) = key.sequence_axis {
            details.push(format!("seq_axis={a}"));
          }
          if let Some(lo) = key.min_len {
            details.push(format!("min_len={lo}"));
          }
          if let Some(hi) = key.max_len {
            details.push(format!("max_len={hi}"));
          }
          if details.is_empty() {
            let _ = writeln!(&mut out, "    {:<26} x{count}", key.state_type);
          } else {
            let _ = writeln!(
              &mut out,
              "    {:<26} x{count:<4} ({})",
              key.state_type,
              details.join(", ")
            );
          }
        }
      }
    }
    if let Some(npu) = &exec_meta.llm_npu_executor {
      let _ = writeln!(
        &mut out,
        "  npu_executor: neon_greedy={:?}, hw_masking={:?}, hw_cache_update={:?}, hw_ple={:?}, non_greedy={:?}",
        npu.enable_neon_for_npu_greedy_sampling,
        npu.use_hw_masking_for_npu,
        npu.use_hw_cache_update_for_npu,
        npu.use_hw_ple_for_npu,
        npu.enable_npu_non_greedy_sampling,
      );
    }
  }

  for model in &dag.models {
    let _ = writeln!(&mut out);
    out.push_str(&format_model_summary_with_options(model, options));
  }

  out
}

/// Formats a concise human-readable terminal summary of a single TFLite [`ModelDag`].
pub fn format_model_summary(model: &ModelDag) -> String {
  format_model_summary_with_options(model, &SummaryOptions::default())
}

/// Formats a terminal summary of a single TFLite [`ModelDag`] with configurable verbosity.
pub fn format_model_summary_with_options(model: &ModelDag, options: &SummaryOptions) -> String {
  let mut out = String::new();
  let sec_label = model
    .section_index
    .map_or_else(|| "standalone".to_owned(), |i| format!("Section #{i}"));
  let _ = writeln!(
    &mut out,
    "=== TFLite Model ({sec_label} | model_type={} | backend={}) v{} ===",
    model.model_type.as_deref().unwrap_or("-"),
    model.backend_constraint.as_deref().unwrap_or("-"),
    model.tflite_version,
  );
  if let Some(desc) = &model.description {
    let _ = writeln!(&mut out, "Description: {desc}");
  }

  let ws = &model.weight_summary;
  let _ = writeln!(
    &mut out,
    "Weights (deduplicated): total {} (inline: {} bufs / {} refs / {}, v3c appended: {} bufs / {} refs / {}, v3d external: {} spans / {} refs / {})",
    format_bytes(ws.total_unique_weight_bytes),
    ws.inline_unique_buffers,
    ws.inline_tensor_refs,
    format_bytes(ws.inline_bytes),
    ws.appended_unique_buffers,
    ws.appended_tensor_refs,
    format_bytes(ws.appended_bytes),
    ws.external_unique_spans,
    ws.external_tensor_refs,
    format_bytes(ws.external_bytes),
  );

  let non_empty_groups: Vec<String> = model
    .external_buffer_groups
    .iter()
    .filter(|g| !g.name.is_empty())
    .map(|g| format!("#{}: {}", g.index, g.name))
    .collect();
  if !non_empty_groups.is_empty() {
    let _ = writeln!(
      &mut out,
      "External Buffer Groups: {}",
      non_empty_groups.join(", ")
    );
  }

  if !model.signatures.is_empty() {
    let _ = writeln!(&mut out, "Signatures ({}):", model.signatures.len());
    for sig in &model.signatures {
      let _ = writeln!(
        &mut out,
        "  {:<24} -> subgraph #{:<3} (inputs: {}, outputs: {})",
        sig.signature_key,
        sig.subgraph_index,
        sig.inputs.len(),
        sig.outputs.len(),
      );
    }
  }

  if !model.state_feedback_edges.is_empty() {
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut prefill_sigs: BTreeSet<&str> = BTreeSet::new();
    let mut decode_sigs: BTreeSet<&str> = BTreeSet::new();
    for edge in &model.state_feedback_edges {
      *by_type.entry(edge.state_type.to_string()).or_insert(0) += 1;
      for b in &edge.prefill_bindings {
        prefill_sigs.insert(b.signature_key.as_str());
      }
      for b in &edge.decode_bindings {
        decode_sigs.insert(b.signature_key.as_str());
      }
    }
    let parts: Vec<String> = by_type
      .into_iter()
      .map(|(ty, n)| format!("{ty} x{n}"))
      .collect();
    let _ = writeln!(
      &mut out,
      "State Feedback Loops: {} bound ({}) | prefill=[{}] -> decode=[{}]",
      model.state_feedback_edges.len(),
      parts.join(", "),
      prefill_sigs.into_iter().collect::<Vec<_>>().join(", "),
      decode_sigs.into_iter().collect::<Vec<_>>().join(", "),
    );
  }

  // Map composite decomposition subgraphs -> composite family name for concise grouping.
  let mut comp_target_family: BTreeMap<usize, String> = BTreeMap::new();
  for edge in &model.subgraph_call_edges {
    if edge.call_kind == SubgraphCallKind::CompositeDecomposition
      && let Some(name) = &edge.composite_name
    {
      comp_target_family
        .entry(edge.target_subgraph)
        .or_insert_with(|| name.clone());
    }
  }

  let primary_subgraphs: Vec<&SubgraphDag> = if options.show_all_subgraphs {
    model.subgraphs.iter().collect()
  } else {
    model
      .subgraphs
      .iter()
      .filter(|sg| !sg.signature_keys.is_empty() || !comp_target_family.contains_key(&sg.index))
      .collect()
  };

  let _ = writeln!(&mut out, "Subgraphs ({}):", model.subgraphs.len());
  let _ = writeln!(
    &mut out,
    "  {:<4} {:<24} {:>7} {:>8} {:>6} {:>6} {:>7} {:>8}",
    "Idx", "Name", "Ops", "Tensors", "In", "Out", "States", "Edges"
  );
  for sg in &primary_subgraphs {
    let state_count = sg
      .tensors
      .iter()
      .filter(|t| t.role == TensorRole::State)
      .count();
    let name = sg.name.as_deref().unwrap_or("<unnamed>");
    let _ = writeln!(
      &mut out,
      "  {:<4} {:<24} {:>7} {:>8} {:>6} {:>6} {:>7} {:>8}",
      sg.index,
      name,
      sg.operators.len(),
      sg.tensors.len(),
      sg.inputs.len(),
      sg.outputs.len(),
      state_count,
      sg.edges.len(),
    );
  }

  if !options.show_all_subgraphs {
    let folded_count = model
      .subgraphs
      .len()
      .saturating_sub(primary_subgraphs.len());
    if folded_count > 0 {
      let mut families: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
      for sg in &model.subgraphs {
        if sg.signature_keys.is_empty()
          && let Some(family) = comp_target_family.get(&sg.index)
        {
          let entry = families.entry(family.as_str()).or_insert((0, 0, 0));
          entry.0 += 1;
          entry.1 += sg.operators.len();
          entry.2 += sg.tensors.len();
        }
      }
      let _ = writeln!(
        &mut out,
        "Composite Decomposition Subgraphs ({folded_count} across {} families; use --all-subgraphs to list all):",
        families.len(),
      );
      for (family, (count, total_ops, total_tensors)) in families {
        let avg_ops = total_ops / count.max(1);
        let avg_tensors = total_tensors / count.max(1);
        let _ = writeln!(
          &mut out,
          "  {:<28} {:>4} subgraphs (~{avg_ops} ops, ~{avg_tensors} tensors each)",
          family, count,
        );
      }
    }
  }

  if !model.subgraph_call_edges.is_empty() {
    if options.show_all_subgraphs {
      let mut grouped: BTreeMap<(usize, usize, String), usize> = BTreeMap::new();
      for edge in &model.subgraph_call_edges {
        let label = match &edge.composite_name {
          Some(name) => format!("{:?} ({name})", edge.call_kind),
          None => format!("{:?}", edge.call_kind),
        };
        *grouped
          .entry((edge.caller_subgraph, edge.target_subgraph, label))
          .or_insert(0) += 1;
      }
      let _ = writeln!(
        &mut out,
        "Subgraph Call Graph ({} total calls, {} distinct edges):",
        model.subgraph_call_edges.len(),
        grouped.len(),
      );
      for ((from, to, label), count) in grouped {
        let _ = writeln!(&mut out, "  sg#{from} -> sg#{to} [{label}] x{count}");
      }
    } else {
      let mut grouped: BTreeMap<(usize, String), usize> = BTreeMap::new();
      for edge in &model.subgraph_call_edges {
        let label = match &edge.composite_name {
          Some(name) => format!("{:?} ({name})", edge.call_kind),
          None => format!("{:?} -> sg#{}", edge.call_kind, edge.target_subgraph),
        };
        *grouped.entry((edge.caller_subgraph, label)).or_insert(0) += 1;
      }
      let _ = writeln!(
        &mut out,
        "Subgraph Call Graph ({} total calls, grouped by caller & target family):",
        model.subgraph_call_edges.len(),
      );
      for ((from, label), count) in grouped {
        let from_name = model
          .subgraphs
          .get(from)
          .and_then(|sg| sg.name.as_deref())
          .unwrap_or("<unnamed>");
        let _ = writeln!(&mut out, "  sg#{from} ({from_name}) -> [{label}] x{count}");
      }
    }
  }

  if !model.operator_histogram.is_empty() {
    let mut sorted: Vec<(&String, &usize)> = model.operator_histogram.iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    let total_ops: usize = sorted.iter().map(|(_, c)| **c).sum();
    let _ = writeln!(
      &mut out,
      "Top Operators ({} total across {} distinct ops):",
      total_ops,
      sorted.len(),
    );
    for (op_name, count) in sorted.into_iter().take(15) {
      let _ = writeln!(&mut out, "  {count:>6}  {op_name}");
    }
  }

  out
}

/// Resolves a [`SubgraphSelector`] against a [`ModelDag`].
pub fn resolve_subgraph_index(
  model: &ModelDag,
  selector: Option<&SubgraphSelector>,
) -> Result<usize, ParseError> {
  if model.subgraphs.is_empty() {
    return Err(ParseError::Selection(
      "model contains no subgraphs".to_owned(),
    ));
  }

  let Some(sel) = selector else {
    return Ok(0);
  };

  match sel {
    SubgraphSelector::Index(idx) => {
      if *idx < model.subgraphs.len() {
        Ok(*idx)
      } else {
        Err(ParseError::Selection(format!(
          "subgraph index {idx} out of bounds (model has {} subgraphs)",
          model.subgraphs.len()
        )))
      }
    }
    SubgraphSelector::NameOrSignature(name) => {
      if let Some(sig) = model.signatures.iter().find(|s| s.signature_key == *name) {
        return Ok(sig.subgraph_index);
      }
      if let Some(sg) = model
        .subgraphs
        .iter()
        .find(|sg| sg.name.as_deref() == Some(name.as_str()))
      {
        return Ok(sg.index);
      }
      let available: Vec<String> = model
        .subgraphs
        .iter()
        .map(|sg| {
          let label = sg.name.as_deref().unwrap_or("<unnamed>");
          if sg.signature_keys.is_empty() {
            format!("#{}:{label}", sg.index)
          } else {
            format!(
              "#{}:{label} [sig={}]",
              sg.index,
              sg.signature_keys.join(",")
            )
          }
        })
        .collect();
      Err(ParseError::Selection(format!(
        "subgraph '{name}' not found; available: {}",
        available.join(", ")
      )))
    }
  }
}

/// Exports a model subgraph (optionally with expanded composite/control-flow clusters) as Graphviz DOT.
pub fn to_dot(model: &ModelDag, options: &DotOptions) -> Result<String, ParseError> {
  let root_idx = resolve_subgraph_index(model, options.subgraph.as_ref())?;
  let mut out = String::new();
  let _ = writeln!(&mut out, "digraph litertlm_dag {{");
  let _ = writeln!(&mut out, "  rankdir=TB;");
  let _ = writeln!(
    &mut out,
    "  node [fontname=\"Helvetica\", fontsize=10, style=\"filled,rounded\", shape=box];"
  );
  let _ = writeln!(&mut out, "  edge [fontname=\"Helvetica\", fontsize=9];");

  if !options.expand_composites {
    let sg = &model.subgraphs[root_idx];
    emit_subgraph_dot(
      &mut out,
      sg,
      options.include_weights,
      options.op_range,
      false,
    );
  } else {
    // BFS over cross-subgraph call edges reachable from root_idx (filtered by op_range on root).
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root_idx);
    queue.push_back(root_idx);

    while let Some(sg_idx) = queue.pop_front() {
      let range = if sg_idx == root_idx {
        options.op_range
      } else {
        None
      };
      if let Some(sg) = model.subgraphs.get(sg_idx) {
        emit_subgraph_dot(&mut out, sg, options.include_weights, range, true);
        for op in filtered_ops(sg, range) {
          for sg_ref in &op.subgraph_refs {
            if sg_ref.subgraph_index < model.subgraphs.len()
              && visited.insert(sg_ref.subgraph_index)
            {
              queue.push_back(sg_ref.subgraph_index);
            }
          }
        }
      }
    }

    // Emit dashed call edges between operator nodes and target subgraph entry anchors.
    for &sg_idx in &visited {
      let range = if sg_idx == root_idx {
        options.op_range
      } else {
        None
      };
      if let Some(sg) = model.subgraphs.get(sg_idx) {
        for op in filtered_ops(sg, range) {
          for sg_ref in &op.subgraph_refs {
            if visited.contains(&sg_ref.subgraph_index) {
              let label = match &op.composite {
                Some(comp) => format!("{:?}: {}", sg_ref.kind, comp.name),
                None => format!("{:?}", sg_ref.kind),
              };
              let _ = writeln!(
                &mut out,
                "  sg{}_op{} -> sg{}_entry [style=dashed, color=\"#7C3AED\", label=\"{}\"];",
                sg_idx,
                op.index,
                sg_ref.subgraph_index,
                escape_dot(&label),
              );
            }
          }
        }
      }
    }
  }

  let _ = writeln!(&mut out, "}}");
  Ok(out)
}

fn filtered_ops(sg: &SubgraphDag, op_range: Option<(usize, usize)>) -> Vec<&OperatorNode> {
  match op_range {
    Some((start, end)) => sg
      .operators
      .iter()
      .filter(|op| op.index >= start && op.index < end)
      .collect(),
    None => sg.operators.iter().collect(),
  }
}

fn emit_subgraph_dot(
  out: &mut String,
  sg: &SubgraphDag,
  include_weights: bool,
  op_range: Option<(usize, usize)>,
  clustered: bool,
) {
  let indent = if clustered { "    " } else { "  " };
  let sg_title = sg.name.as_deref().unwrap_or("<unnamed>");

  if clustered {
    let _ = writeln!(out, "  subgraph cluster_sg_{} {{", sg.index);
    let _ = writeln!(
      out,
      "    label=\"Subgraph #{}: {}\";",
      sg.index,
      escape_dot(sg_title)
    );
    let _ = writeln!(out, "    style=rounded;");
    let _ = writeln!(out, "    color=\"#CBD5E1\";");
    let _ = writeln!(
      out,
      "    sg{}_entry [label=\"entry sg#{}\", shape=point, width=0.12];",
      sg.index, sg.index
    );
  }

  let selected_ops = filtered_ops(sg, op_range);
  let selected_op_ids: BTreeSet<usize> = selected_ops.iter().map(|op| op.index).collect();

  // Track which tensors touch the selected operators.
  let mut active_tensors: BTreeSet<usize> = BTreeSet::new();
  for op in &selected_ops {
    for t in op.inputs.iter().chain(&op.outputs).flatten() {
      active_tensors.insert(*t);
    }
  }

  // Emit operator nodes.
  for op in &selected_ops {
    let fill = if op.composite.is_some() {
      "#EDE9FE"
    } else if op.custom_code.is_some() {
      "#FFEDD5"
    } else {
      "#F8FAFC"
    };
    let border = if op.composite.is_some() {
      "#7C3AED"
    } else if op.custom_code.is_some() {
      "#EA580C"
    } else {
      "#64748B"
    };

    let mut label_lines = vec![format!("#{} {}", op.index, op.display_name)];
    if let Some(comp) = &op.composite
      && let Some(decomp) = comp.decomposition_subgraph_index
    {
      label_lines.push(format!("decomp -> sg#{decomp}"));
    }

    if !include_weights {
      let const_summaries: Vec<String> = op
        .inputs
        .iter()
        .flatten()
        .filter_map(|&t_idx| sg.tensors.get(t_idx))
        .filter(|t| t.storage.is_constant())
        .take(3)
        .map(compact_weight_tag)
        .collect();
      if !const_summaries.is_empty() {
        label_lines.push(format!("weights: {}", const_summaries.join(", ")));
      }
    }

    let _ = writeln!(
      out,
      "{indent}sg{}_op{} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
      sg.index,
      op.index,
      escape_dot(&label_lines.join("\n")),
    );
  }

  // Emit external port / state / optional constant tensor nodes that participate in selected ops.
  let mut emitted_inputs = BTreeSet::new();
  let mut emitted_outputs = BTreeSet::new();
  let mut emitted_constants = BTreeSet::new();

  for &t_idx in &active_tensors {
    let Some(tensor) = sg.tensors.get(t_idx) else {
      continue;
    };
    if tensor.is_graph_input && tensor.producer_op.is_none() {
      emit_port_node(out, indent, sg.index, tensor, "in");
      emitted_inputs.insert(t_idx);
    } else if include_weights && tensor.storage.is_constant() {
      let label = format!(
        "t{} {}\n{} {}",
        tensor.index,
        tensor.name.as_deref().unwrap_or("const"),
        format_shape(tensor),
        tensor.dtype,
      );
      let _ = writeln!(
        out,
        "{indent}sg{}_const{} [label=\"{}\", shape=note, fillcolor=\"#F1F5F9\", color=\"#94A3B8\"];",
        sg.index,
        tensor.index,
        escape_dot(&label),
      );
      emitted_constants.insert(t_idx);
    }
    if tensor.is_graph_output {
      emit_port_node(out, indent, sg.index, tensor, "out");
      emitted_outputs.insert(t_idx);
    }
  }

  // Emit dataflow edges restricted to selected ops and ports.
  for edge in &sg.edges {
    if !include_weights && edge.is_constant {
      continue;
    }
    let Some(tensor) = sg.tensors.get(edge.tensor_index) else {
      continue;
    };

    let from_id = match edge.from {
      EdgeEndpoint::Operator { op_index, .. } if selected_op_ids.contains(&op_index) => {
        format!("sg{}_op{op_index}", sg.index)
      }
      EdgeEndpoint::GraphInput if emitted_inputs.contains(&edge.tensor_index) => {
        format!("sg{}_in{}", sg.index, edge.tensor_index)
      }
      EdgeEndpoint::Constant if emitted_constants.contains(&edge.tensor_index) => {
        format!("sg{}_const{}", sg.index, edge.tensor_index)
      }
      _ => continue,
    };

    let to_id = match edge.to {
      EdgeEndpoint::Operator { op_index, .. } if selected_op_ids.contains(&op_index) => {
        format!("sg{}_op{op_index}", sg.index)
      }
      EdgeEndpoint::GraphOutput if emitted_outputs.contains(&edge.tensor_index) => {
        format!("sg{}_out{}", sg.index, edge.tensor_index)
      }
      _ => continue,
    };

    let edge_label = format!(
      "t{} {} {}",
      tensor.index,
      format_shape(tensor),
      tensor.dtype
    );
    let color = if edge.is_state {
      "#D97706"
    } else if edge.is_constant {
      "#94A3B8"
    } else {
      "#334155"
    };
    let _ = writeln!(
      out,
      "{indent}{from_id} -> {to_id} [label=\"{}\", color=\"{color}\"];",
      escape_dot(&edge_label),
    );
  }

  if clustered {
    let _ = writeln!(out, "  }}");
  }
}

fn emit_port_node(out: &mut String, indent: &str, sg_idx: usize, tensor: &TensorNode, kind: &str) {
  let (shape, fill, border) = if tensor.role == TensorRole::State {
    ("cylinder", "#FEF3C7", "#D97706")
  } else if kind == "in" {
    ("ellipse", "#E8F1FA", "#2563EB")
  } else {
    ("ellipse", "#DCFCE7", "#16A34A")
  };
  let name = tensor.name.as_deref().unwrap_or(kind);
  let label = format!(
    "t{} {name}\n{} {}",
    tensor.index,
    format_shape(tensor),
    tensor.dtype
  );
  let _ = writeln!(
    out,
    "{indent}sg{sg_idx}_{kind}{} [label=\"{}\", shape={shape}, fillcolor=\"{fill}\", color=\"{border}\"];",
    tensor.index,
    escape_dot(&label),
  );
}

fn format_shape(tensor: &TensorNode) -> String {
  let dims = tensor.shape_signature.as_ref().unwrap_or(&tensor.shape);
  let parts: Vec<String> = dims
    .iter()
    .map(|d| {
      if *d < 0 {
        "?".to_owned()
      } else {
        d.to_string()
      }
    })
    .collect();
  format!("[{}]", parts.join(","))
}

fn compact_weight_tag(tensor: &TensorNode) -> String {
  let loc = match &tensor.storage {
    TensorStorage::ExternalBuffer { length, .. } => format!("ext {}", format_bytes(*length)),
    TensorStorage::AppendedOffset { size_bytes, .. } => {
      format!("v3c {}", format_bytes(*size_bytes))
    }
    TensorStorage::Inline { size_bytes, .. } => format!("in {}", format_bytes(*size_bytes)),
    TensorStorage::None => String::new(),
  };
  format!("{} {} ({loc})", format_shape(tensor), tensor.dtype)
}

fn escape_dot(input: &str) -> String {
  input
    .replace('\\', "\\\\")
    .replace('"', "\\\"")
    .replace('\n', "\\n")
}

/// Formats a byte count into human-readable binary units (B / KiB / MiB / GiB).
pub fn format_bytes(bytes: u64) -> String {
  const KIB: f64 = 1024.0;
  const MIB: f64 = KIB * 1024.0;
  const GIB: f64 = MIB * 1024.0;
  let b = bytes as f64;
  if b >= GIB {
    format!("{:.2} GiB", b / GIB)
  } else if b >= MIB {
    format!("{:.2} MiB", b / MIB)
  } else if b >= KIB {
    format!("{:.1} KiB", b / KIB)
  } else {
    format!("{bytes} B")
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::container::{HEADER_BEGIN_OFFSET, LITERTLM_MAGIC, sha256_hex};
  use crate::dag::ParseOptions;
  use crate::schema::{litertlm, tflite};
  use crate::{parse_litertlm_bytes, parse_litertlm_file};
  use flatbuffers::FlatBufferBuilder;

  fn build_sample_tflite() -> Vec<u8> {
    let mut fbb = FlatBufferBuilder::new();

    let oc_comp = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 127,
        builtin_code: tflite::BuiltinOperator::STABLEHLO_COMPOSITE,
        version: 1,
        custom_code: None,
      },
    );
    let moe_code = fbb.create_string("moe");
    let oc_moe = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 32,
        builtin_code: tflite::BuiltinOperator::CUSTOM,
        version: 1,
        custom_code: Some(moe_code),
      },
    );
    let oc_add = tflite::OperatorCode::create(
      &mut fbb,
      &tflite::OperatorCodeArgs {
        deprecated_builtin_code: 0,
        builtin_code: tflite::BuiltinOperator::ADD,
        version: 1,
        custom_code: None,
      },
    );
    let opcodes = fbb.create_vector(&[oc_comp, oc_moe, oc_add]);

    let buf0 = tflite::Buffer::create(&mut fbb, &tflite::BufferArgs::default());
    let buffers = fbb.create_vector(&[buf0]);

    let g_name = fbb.create_string("tflite_weights");
    let g0 = tflite::ExternalBufferGroup::create(
      &mut fbb,
      &tflite::ExternalBufferGroupArgs { name: Some(g_name) },
    );
    let groups = fbb.create_vector(&[g0]);
    let eb1 = tflite::ExternalBuffer::create(
      &mut fbb,
      &tflite::ExternalBufferArgs {
        id: 1,
        group: 0,
        offset: 0,
        length: 4096,
        packing: None,
      },
    );
    let ebs = fbb.create_vector(&[eb1]);

    fn mk_tensor<'a>(
      fbb: &mut FlatBufferBuilder<'a>,
      name: &str,
      shape: &[i32],
      ty: tflite::TensorType,
      ext: u32,
    ) -> flatbuffers::WIPOffset<tflite::Tensor<'a>> {
      let n = fbb.create_string(name);
      let s = fbb.create_vector(shape);
      tflite::Tensor::create(
        fbb,
        &tflite::TensorArgs {
          name: Some(n),
          shape: Some(s),
          type_: ty,
          external_buffer: ext,
          has_rank: true,
          ..Default::default()
        },
      )
    }

    // Subgraph 0: input_ids + kv_cache_k_0 -> STABLEHLO_COMPOSITE(odml.sdpa -> sg1) -> CUSTOM(moe) -> logits
    let t0 = mk_tensor(&mut fbb, "input_ids", &[1, 1], tflite::TensorType::INT32, 0);
    let t1 = mk_tensor(
      &mut fbb,
      "kv_cache_k_0",
      &[1, 8, 256, 64],
      tflite::TensorType::FLOAT16,
      0,
    );
    let t2 = mk_tensor(
      &mut fbb,
      "attn_out",
      &[1, 1, 512],
      tflite::TensorType::FLOAT16,
      0,
    );
    let t3 = mk_tensor(
      &mut fbb,
      "moe_weights",
      &[64, 512, 512],
      tflite::TensorType::INT4,
      1,
    );
    let t4 = mk_tensor(
      &mut fbb,
      "logits",
      &[1, 1, 32000],
      tflite::TensorType::FLOAT32,
      0,
    );
    let sg0_tensors = fbb.create_vector(&[t0, t1, t2, t3, t4]);

    let comp_name = fbb.create_string("odml.sdpa");
    let comp_opts = tflite::StableHLOCompositeOptions::create(
      &mut fbb,
      &tflite::StableHLOCompositeOptionsArgs {
        name: Some(comp_name),
        decomposition_subgraph_index: 1,
        version: 1,
        ..Default::default()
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

    let mut moe_fb = flexbuffers::Builder::default();
    {
      let mut m = moe_fb.start_map();
      m.push("top_k", 8i64);
    }
    let moe_opts = fbb.create_vector(moe_fb.view());
    let op1_in = fbb.create_vector(&[2i32, 3]);
    let op1_out = fbb.create_vector(&[4i32]);
    let op1 = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 1,
        inputs: Some(op1_in),
        outputs: Some(op1_out),
        custom_options: Some(moe_opts),
        ..Default::default()
      },
    );

    let sg0_ops = fbb.create_vector(&[op0, op1]);
    let sg0_in = fbb.create_vector(&[0i32, 1]);
    let sg0_out = fbb.create_vector(&[4i32]);
    let sg0_name = fbb.create_string("decode");
    let sg0 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg0_tensors),
        inputs: Some(sg0_in),
        outputs: Some(sg0_out),
        operators: Some(sg0_ops),
        name: Some(sg0_name),
        debug_metadata_index: -1,
      },
    );

    // Subgraph 1: composite decomposition body
    let d0 = mk_tensor(&mut fbb, "x", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
    let d1 = mk_tensor(&mut fbb, "y", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
    let d2 = mk_tensor(&mut fbb, "z", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
    let sg1_tensors = fbb.create_vector(&[d0, d1, d2]);
    let dop_in = fbb.create_vector(&[0i32, 1]);
    let dop_out = fbb.create_vector(&[2i32]);
    let dop = tflite::Operator::create(
      &mut fbb,
      &tflite::OperatorArgs {
        opcode_index: 2,
        inputs: Some(dop_in),
        outputs: Some(dop_out),
        ..Default::default()
      },
    );
    let sg1_ops = fbb.create_vector(&[dop]);
    let sg1_in = fbb.create_vector(&[0i32, 1]);
    let sg1_out = fbb.create_vector(&[2i32]);
    let sg1_name = fbb.create_string("sdpa_body");
    let sg1 = tflite::SubGraph::create(
      &mut fbb,
      &tflite::SubGraphArgs {
        tensors: Some(sg1_tensors),
        inputs: Some(sg1_in),
        outputs: Some(sg1_out),
        operators: Some(sg1_ops),
        name: Some(sg1_name),
        debug_metadata_index: -1,
      },
    );

    let subgraphs = fbb.create_vector(&[sg0, sg1]);
    let sig_k = fbb.create_string("decode_sig");
    let sig_in_k = fbb.create_string("tokens");
    let sig_in0 = tflite::TensorMap::create(
      &mut fbb,
      &tflite::TensorMapArgs {
        name: Some(sig_in_k),
        tensor_index: 0,
      },
    );
    let sig_in = fbb.create_vector(&[sig_in0]);
    let sig_out_k = fbb.create_string("logits");
    let sig_out0 = tflite::TensorMap::create(
      &mut fbb,
      &tflite::TensorMapArgs {
        name: Some(sig_out_k),
        tensor_index: 4,
      },
    );
    let sig_out = fbb.create_vector(&[sig_out0]);
    let sig = tflite::SignatureDef::create(
      &mut fbb,
      &tflite::SignatureDefArgs {
        inputs: Some(sig_in),
        outputs: Some(sig_out),
        signature_key: Some(sig_k),
        subgraph_index: 0,
      },
    );
    let sigs = fbb.create_vector(&[sig]);

    let root = tflite::Model::create(
      &mut fbb,
      &tflite::ModelArgs {
        version: 3,
        operator_codes: Some(opcodes),
        subgraphs: Some(subgraphs),
        buffers: Some(buffers),
        signature_defs: Some(sigs),
        external_buffer_groups: Some(groups),
        external_buffers: Some(ebs),
        ..Default::default()
      },
    );
    fbb.finish(root, Some("TFL3"));
    fbb.finished_data().to_vec()
  }

  fn build_sample_litertlm() -> Vec<u8> {
    let tflite_bytes = build_sample_tflite();
    let weights_bytes = vec![0xABu8; 4096];
    let model_hash = sha256_hex(&tflite_bytes);
    let weights_hash = sha256_hex(&weights_bytes);

    let sec0_begin = 16 * 1024usize;
    let sec0_end = sec0_begin + tflite_bytes.len();
    let sec1_begin = 32 * 1024usize;
    let sec1_end = sec1_begin + weights_bytes.len();

    let mut fbb = FlatBufferBuilder::new();
    fn kv<'a>(
      fbb: &mut FlatBufferBuilder<'a>,
      k: &str,
      v: &str,
    ) -> flatbuffers::WIPOffset<litertlm::KeyValuePair<'a>> {
      let key = fbb.create_string(k);
      let s = fbb.create_string(v);
      let sv = litertlm::StringValue::create(fbb, &litertlm::StringValueArgs { value: Some(s) });
      litertlm::KeyValuePair::create(
        fbb,
        &litertlm::KeyValuePairArgs {
          key: Some(key),
          value_type: litertlm::VData::StringValue,
          value: Some(sv.as_union_value()),
        },
      )
    }

    let sys_entries = vec![kv(&mut fbb, "Authors", "E2E")];
    let sys_vec = fbb.create_vector(&sys_entries);
    let sys_meta = litertlm::SystemMetadata::create(
      &mut fbb,
      &litertlm::SystemMetadataArgs {
        entries: Some(sys_vec),
      },
    );

    let s0_items = vec![
      kv(&mut fbb, "model_type", "tf_lite_prefill_decode"),
      kv(&mut fbb, "backend_constraint", "gpu"),
      kv(&mut fbb, "sha256", &model_hash),
    ];
    let s0_items_vec = fbb.create_vector(&s0_items);
    let s0 = litertlm::SectionObject::create(
      &mut fbb,
      &litertlm::SectionObjectArgs {
        items: Some(s0_items_vec),
        begin_offset: sec0_begin as u64,
        end_offset: sec0_end as u64,
        data_type: litertlm::AnySectionDataType::TFLiteModel,
      },
    );

    let s1_items = vec![
      kv(&mut fbb, "model_type", "tf_lite_prefill_decode"),
      kv(&mut fbb, "sha256", &weights_hash),
    ];
    let s1_items_vec = fbb.create_vector(&s1_items);
    let s1 = litertlm::SectionObject::create(
      &mut fbb,
      &litertlm::SectionObjectArgs {
        items: Some(s1_items_vec),
        begin_offset: sec1_begin as u64,
        end_offset: sec1_end as u64,
        data_type: litertlm::AnySectionDataType::TFLiteWeights,
      },
    );

    let sec_vec = fbb.create_vector(&[s0, s1]);
    let sec_meta = litertlm::SectionMetadata::create(
      &mut fbb,
      &litertlm::SectionMetadataArgs {
        objects: Some(sec_vec),
      },
    );
    let root = litertlm::LiteRTLMMetaData::create(
      &mut fbb,
      &litertlm::LiteRTLMMetaDataArgs {
        system_metadata: Some(sys_meta),
        section_metadata: Some(sec_meta),
      },
    );
    fbb.finish(root, None);
    let fb = fbb.finished_data();
    let header_end = (HEADER_BEGIN_OFFSET + fb.len()) as u64;

    let mut out = vec![0u8; sec1_end];
    out[0..8].copy_from_slice(LITERTLM_MAGIC);
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&9u32.to_le_bytes());
    out[16..20].copy_from_slice(&0u32.to_le_bytes());
    out[24..32].copy_from_slice(&header_end.to_le_bytes());
    out[HEADER_BEGIN_OFFSET..header_end as usize].copy_from_slice(fb);
    out[sec0_begin..sec0_end].copy_from_slice(&tflite_bytes);
    out[sec1_begin..sec1_end].copy_from_slice(&weights_bytes);
    out
  }

  #[test]
  fn end_to_end_parse_summary_json_and_dot_export() {
    let bytes = build_sample_litertlm();
    let opts = ParseOptions {
      verify_sha256: true,
      ..ParseOptions::default()
    };
    let dag = parse_litertlm_bytes(&bytes, &opts).expect("e2e parse");

    assert_eq!(dag.sections.len(), 2);
    assert_eq!(dag.weight_sections.len(), 1);
    assert_eq!(dag.models.len(), 1);
    assert!(
      dag
        .sha256_checks
        .as_ref()
        .expect("sha256 checks")
        .iter()
        .all(|c| c.result == Sha256CheckStatus::Verified)
    );

    // JSON round-trip validity check.
    let json_str = serde_json::to_string_pretty(&dag).expect("serialize json");
    let parsed_json: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
    assert_eq!(
      parsed_json["models"][0]["signatures"][0]["signature_key"],
      "decode_sig"
    );
    assert_eq!(
      parsed_json["models"][0]["subgraphs"][0]["operators"][1]["custom_options"]["value"]["top_k"],
      8
    );

    // Summary check (grouped default + verbose --all-subgraphs mode).
    let summary = format_summary(&dag);
    assert!(summary.contains("LiteRT-LM Container v1.9.0"));
    assert!(summary.contains("TFLiteWeights"));
    assert!(summary.contains("STABLEHLO_COMPOSITE:odml.sdpa"));
    assert!(summary.contains("CUSTOM:moe"));
    assert!(summary.contains("sg#0 (decode) -> [CompositeDecomposition (odml.sdpa)] x1"));
    assert!(summary.contains("Composite Decomposition Subgraphs"));

    let verbose = format_summary_with_options(
      &dag,
      &SummaryOptions {
        show_all_subgraphs: true,
        show_template: false,
      },
    );
    assert!(verbose.contains("sg#0 -> sg#1"));

    // DOT folded view (resolving by SignatureDef key!).
    let model = &dag.models[0];
    let dot_folded = to_dot(
      model,
      &DotOptions {
        subgraph: Some(SubgraphSelector::NameOrSignature("decode_sig".to_owned())),
        expand_composites: false,
        include_weights: false,
        op_range: None,
      },
    )
    .expect("dot folded");
    assert!(dot_folded.contains("STABLEHLO_COMPOSITE:odml.sdpa"));
    assert!(dot_folded.contains("decomp -> sg#1"));
    assert!(dot_folded.contains("weights: [64,512,512] INT4 (ext 4.0 KiB)"));
    assert!(!dot_folded.contains("cluster_sg_1"));

    // DOT expanded view with explicit weights and op slicing.
    let dot_expanded = to_dot(
      model,
      &DotOptions {
        subgraph: Some(SubgraphSelector::Index(0)),
        expand_composites: true,
        include_weights: true,
        op_range: Some((0, 2)),
      },
    )
    .expect("dot expanded");
    assert!(dot_expanded.contains("subgraph cluster_sg_0"));
    assert!(dot_expanded.contains("subgraph cluster_sg_1"));
    assert!(dot_expanded.contains("sg0_op0 -> sg1_entry"));
    assert!(dot_expanded.contains("sg0_const3"));

    // File-backed mmap E2E path.
    let tmp = std::env::temp_dir().join(format!(
      "parse_litertlm_e2e_{}.litertlm",
      std::process::id()
    ));
    std::fs::write(&tmp, &bytes).expect("write temp file");
    let file_dag = parse_litertlm_file(&tmp, &opts).expect("mmap e2e parse");
    assert_eq!(file_dag, dag);
    let _ = std::fs::remove_file(&tmp);
  }

  #[test]
  fn rejects_non_tflite_section_filter() {
    let bytes = build_sample_litertlm();
    let res = parse_litertlm_bytes(
      &bytes,
      &ParseOptions {
        section_filter: Some(1), // Section 1 is TFLiteWeights, not TFLiteModel
        ..ParseOptions::default()
      },
    );
    assert!(matches!(res, Err(ParseError::Selection(_))));
  }
}
