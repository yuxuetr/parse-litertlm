use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::arch::{
  ArchitectureReport, FfnBlock, FfnKind, InterLayerKind, MemoryFootprintEstimate, MixerBlock,
  MixerKind, NormPlacement, ResidualStreamKind, TransformerLayerArch,
};
use crate::container::{MetadataValue, Sha256CheckStatus};
use crate::dag::{
  ContainerDag, EdgeEndpoint, ModelDag, ModelMetadataEntry, ModelMetadataValue, OperatorNode,
  SmallConstantValue, SubgraphCallKind, SubgraphDag, TensorNode, TensorRole, TensorStorage,
};
use crate::error::ParseError;
use crate::hf_config::ReconciliationStatus;
use crate::proto::{
  LegacyToolCallInfo, MultimodalPreprocessorInfo, PromptTemplatesInfo, SamplerParamsInfo, TokenSpec,
};
use crate::tokenizer::{TokenizerFormat, TokenizerInfo};

/// Options controlling terminal architecture report verbosity.
#[derive(Debug, Clone, Default)]
pub struct ArchSummaryOptions {
  /// When `true`, print every individual Transformer layer row instead of representative pattern rows.
  pub show_all_layers: bool,
}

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
  let section_extras: Vec<String> = dag
    .sections
    .iter()
    .map(|sec| format_extra_attrs(&sec.extra_attributes()))
    .collect();
  let any_section_extras = section_extras.iter().any(|s| !s.is_empty());
  let range_strings: Vec<String> = dag
    .sections
    .iter()
    .map(|sec| format!("[{}..{})", sec.begin_offset, sec.end_offset))
    .collect();
  let range_width = range_strings
    .iter()
    .map(String::len)
    .max()
    .unwrap_or(12)
    .max("Offset Range".len());
  if any_section_extras {
    let _ = writeln!(
      &mut out,
      "  {:<4} {:<24} {:<26} {:<10} {:>12}  {:<range_width$}  Attributes",
      "Idx", "Type", "Model Type", "Backend", "Size", "Offset Range",
    );
  } else {
    let _ = writeln!(
      &mut out,
      "  {:<4} {:<24} {:<26} {:<10} {:>12}  Offset Range",
      "Idx", "Type", "Model Type", "Backend", "Size"
    );
  }
  for ((sec, range), extra) in dag.sections.iter().zip(&range_strings).zip(&section_extras) {
    let model_type = sec.model_type.as_deref().unwrap_or("-");
    let backend = sec.backend_constraint.as_deref().unwrap_or("-");
    if extra.is_empty() {
      let _ = writeln!(
        &mut out,
        "  {:<4} {:<24} {:<26} {:<10} {:>12}  {range}",
        sec.index,
        sec.data_type.to_string(),
        model_type,
        backend,
        format_bytes(sec.size_bytes),
      );
    } else {
      let _ = writeln!(
        &mut out,
        "  {:<4} {:<24} {:<26} {:<10} {:>12}  {:<range_width$}  {extra}",
        sec.index,
        sec.data_type.to_string(),
        model_type,
        backend,
        format_bytes(sec.size_bytes),
        range,
      );
    }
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

  let resolved_tokens = dag.tokenizer.as_ref().map(|t| &t.resolved_metadata_tokens);

  if let Some(tok) = &dag.tokenizer {
    let _ = writeln!(&mut out);
    format_tokenizer_block(&mut out, tok, None);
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
      let _ = writeln!(
        &mut out,
        "  start_token: {}",
        format_token_spec_resolved(start, resolved_tokens)
      );
    }
    if !llm.stop_tokens.is_empty() {
      let stops: Vec<String> = llm
        .stop_tokens
        .iter()
        .map(|s| format_token_spec_resolved(s, resolved_tokens))
        .collect();
      let _ = writeln!(&mut out, "  stop_tokens: [{}]", stops.join(", "));
    }
    if let Some(pad) = &llm.pad_token {
      let _ = writeln!(
        &mut out,
        "  pad_token: {}",
        format_token_spec_resolved(pad, resolved_tokens)
      );
    }
    if !llm.suppress_tokens.is_empty() {
      let sup: Vec<String> = llm
        .suppress_tokens
        .iter()
        .map(|id| match resolved_tokens.and_then(|m| m.get(id)) {
          Some(txt) => format!("{id} ({txt:?})"),
          None => id.to_string(),
        })
        .collect();
      let _ = writeln!(&mut out, "  suppress_tokens: [{}]", sup.join(", "));
    }
    if let Some(init_v) = llm.kv_cache_init_value {
      let _ = writeln!(&mut out, "  kv_cache_init_value: {init_v}");
    }
    if let Some(sp) = &llm.sampler_params {
      let _ = writeln!(&mut out, "  sampler_params: {}", format_sampler_params(sp));
    }
    if !llm.channels.is_empty() {
      let chans: Vec<String> = llm
        .channels
        .iter()
        .map(|c| format!("{} ({:?} .. {:?})", c.channel_name, c.start, c.end))
        .collect();
      let _ = writeln!(&mut out, "  channels: {}", chans.join(", "));
    }
    if let Some(pt) = &llm.prompt_templates {
      format_prompt_templates_block(&mut out, "  ", pt);
    }
    if let Some(mm) = &llm.multimodal {
      format_multimodal_block(&mut out, "  ", mm, resolved_tokens);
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
    if let Some(ltc) = &llm.legacy_tool_call {
      format_legacy_tool_call_line(&mut out, "  ", ltc);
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
  if !model.metadata.is_empty() {
    let entries: Vec<String> = model
      .metadata
      .iter()
      .map(format_model_metadata_entry)
      .collect();
    let _ = writeln!(
      &mut out,
      "Model Metadata ({}): {}",
      model.metadata.len(),
      entries.join(" | "),
    );
  }
  let sparse_count: usize = model
    .subgraphs
    .iter()
    .flat_map(|sg| sg.tensors.iter())
    .filter(|t| t.sparsity.is_some())
    .count();
  if sparse_count > 0 {
    let _ = writeln!(&mut out, "Sparse Tensors: {sparse_count}");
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
    let complete_edges = model
      .state_feedback_edges
      .iter()
      .filter(|e| e.complete)
      .count();
    let total_bindings: usize = model
      .state_feedback_edges
      .iter()
      .map(|e| e.prefill_bindings.len() + e.decode_bindings.len())
      .sum();
    let complete_bindings: usize = model
      .state_feedback_edges
      .iter()
      .flat_map(|e| e.prefill_bindings.iter().chain(e.decode_bindings.iter()))
      .filter(|b| b.complete)
      .count();
    let incomplete_edges = model.state_feedback_edges.len() - complete_edges;
    let status_note = if incomplete_edges == 0 {
      format!("{complete_edges} complete ({complete_bindings}/{total_bindings} pairs bound)")
    } else {
      format!(
        "{complete_edges} complete, {incomplete_edges} incomplete ({complete_bindings}/{total_bindings} pairs bound)"
      )
    };
    let _ = writeln!(
      &mut out,
      "State Feedback Loops: {status_note} ({}) | prefill=[{}] -> decode=[{}]",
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
      let mut weight_summaries = Vec::new();
      let mut const_summaries = Vec::new();
      for &t_idx in op.inputs.iter().flatten() {
        let Some(t) = sg.tensors.get(t_idx) else {
          continue;
        };
        if !t.storage.is_constant() {
          continue;
        }
        if let Some(val) = &t.inline_value {
          if const_summaries.len() < 3 {
            const_summaries.push(format_small_const(val));
          }
        } else if weight_summaries.len() < 3 {
          weight_summaries.push(compact_weight_tag(t));
        }
      }
      if !weight_summaries.is_empty() {
        label_lines.push(format!("weights: {}", weight_summaries.join(", ")));
      }
      if !const_summaries.is_empty() {
        label_lines.push(format!("consts: {}", const_summaries.join(", ")));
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
      let val_line = tensor
        .inline_value
        .as_ref()
        .map(|v| format!("\nval={}", format_small_const(v)))
        .unwrap_or_default();
      let label = format!(
        "t{} {}\n{} {}{val_line}",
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

/// Formats a parameter count into human-readable decimal units (K / M / B).
pub fn format_params(params: u64) -> String {
  const K: f64 = 1_000.0;
  const M: f64 = 1_000_000.0;
  const B: f64 = 1_000_000_000.0;
  let p = params as f64;
  if p >= B {
    format!("{:.2}B", p / B)
  } else if p >= M {
    format!("{:.2}M", p / M)
  } else if p >= K {
    format!("{:.1}K", p / K)
  } else {
    format!("{params}")
  }
}

/// Formats a human-readable Layer-4 architecture report for terminal inspection.
pub fn format_architecture_report(
  report: &ArchitectureReport,
  options: &ArchSummaryOptions,
) -> String {
  let mut out = String::new();
  if report.file_size > 0 {
    let _ = writeln!(
      &mut out,
      "LiteRT-LM Architecture Report | Container v{} | File: {}",
      report.format_version,
      format_bytes(report.file_size),
    );
  } else {
    let _ = writeln!(&mut out, "TFLite Standalone Architecture Report");
  }

  let resolved_tokens = report
    .tokenizer
    .as_ref()
    .map(|t| &t.resolved_metadata_tokens);
  let embedding_vocab = report
    .language_model
    .as_ref()
    .and_then(|lm| lm.dimensions.vocab_size);

  if let Some(meta) = &report.llm_metadata {
    let mut parts = Vec::new();
    if let Some(mt) = &meta.model_type {
      parts.push(format!("model_type={mt}"));
    }
    if let Some(ctx) = meta.max_num_tokens {
      parts.push(format!("default_ctx={ctx}"));
    }
    if meta.supports_thinking == Some(true) {
      parts.push("thinking=yes".to_owned());
    }
    if meta.supports_function_calling == Some(true) {
      parts.push("tools=yes".to_owned());
    }
    if let Some(ver) = &meta.min_runtime_version {
      parts.push(format!("min_runtime={ver}"));
    }
    if !parts.is_empty() {
      let _ = writeln!(&mut out, "Metadata: {}", parts.join(" | "));
    }
    let mut tok_parts = Vec::new();
    if let Some(start) = &meta.start_token {
      tok_parts.push(format!(
        "start={}",
        format_token_spec_resolved(start, resolved_tokens)
      ));
    }
    if !meta.stop_tokens.is_empty() {
      let stops: Vec<String> = meta
        .stop_tokens
        .iter()
        .map(|s| format_token_spec_resolved(s, resolved_tokens))
        .collect();
      tok_parts.push(format!("stop=[{}]", stops.join(", ")));
    }
    if let Some(pad) = &meta.pad_token {
      tok_parts.push(format!(
        "pad={}",
        format_token_spec_resolved(pad, resolved_tokens)
      ));
    }
    if !tok_parts.is_empty() {
      let _ = writeln!(&mut out, "Control Tokens: {}", tok_parts.join(" | "));
    }
    if let Some(sp) = &meta.sampler_params {
      let _ = writeln!(&mut out, "Sampler: {}", format_sampler_params(sp));
    }
    if let Some(pt) = &meta.prompt_templates {
      format_prompt_templates_block(&mut out, "", pt);
    }
    if let Some(tc) = &meta.tool_call_config {
      let _ = writeln!(
        &mut out,
        "Tool Call Config: fence={:?}..{:?}, syntax={}",
        tc.fence_start.as_deref().unwrap_or(""),
        tc.fence_end.as_deref().unwrap_or(""),
        tc.syntax_kind.as_deref().unwrap_or("none"),
      );
    }
    if let Some(ltc) = &meta.legacy_tool_call {
      format_legacy_tool_call_line(&mut out, "", ltc);
    }
    if let Some(mm) = &meta.multimodal {
      format_multimodal_block(&mut out, "", mm, resolved_tokens);
    }
  }

  if let Some(tok) = &report.tokenizer {
    let _ = writeln!(&mut out);
    format_tokenizer_block(&mut out, tok, embedding_vocab);
  }

  // System Pipeline
  let _ = writeln!(
    &mut out,
    "\nSystem Pipeline ({} components):",
    report.pipeline.components.len()
  );
  let comp_sigs: Vec<String> = report
    .pipeline
    .components
    .iter()
    .map(|c| c.signatures.join(", "))
    .collect();
  let comp_extras: Vec<String> = report
    .pipeline
    .components
    .iter()
    .map(|c| format_extra_attrs(&c.section_attributes))
    .collect();
  let any_comp_extras = comp_extras.iter().any(|s| !s.is_empty());
  let sig_width = comp_sigs
    .iter()
    .map(String::len)
    .max()
    .unwrap_or(10)
    .max("Signatures".len());
  if any_comp_extras {
    let _ = writeln!(
      &mut out,
      "  {:<5} {:<26} {:<18} {:<8} {:>11} {:>10}  {:<sig_width$}  Attributes",
      "Sec", "Model Type", "Role", "Backend", "Weights", "Est.Param", "Signatures",
    );
  } else {
    let _ = writeln!(
      &mut out,
      "  {:<5} {:<26} {:<18} {:<8} {:>11} {:>10}  Signatures",
      "Sec", "Model Type", "Role", "Backend", "Weights", "Est.Param"
    );
  }
  for ((comp, sigs), extra) in report
    .pipeline
    .components
    .iter()
    .zip(&comp_sigs)
    .zip(&comp_extras)
  {
    let sec = comp
      .section_index
      .map_or_else(|| "-".to_owned(), |i| format!("#{i}"));
    if extra.is_empty() {
      let _ = writeln!(
        &mut out,
        "  {:<5} {:<26} {:<18} {:<8} {:>11} {:>10}  {sigs}",
        sec,
        comp.model_type.as_deref().unwrap_or("standalone"),
        format!("{:?}", comp.role),
        comp.backend_constraint.as_deref().unwrap_or("-"),
        format_bytes(comp.weight_bytes),
        format_params(comp.estimated_params),
      );
    } else {
      let _ = writeln!(
        &mut out,
        "  {:<5} {:<26} {:<18} {:<8} {:>11} {:>10}  {:<sig_width$}  {extra}",
        sec,
        comp.model_type.as_deref().unwrap_or("standalone"),
        format!("{:?}", comp.role),
        comp.backend_constraint.as_deref().unwrap_or("-"),
        format_bytes(comp.weight_bytes),
        format_params(comp.estimated_params),
        sigs,
      );
    }
  }
  if !report.pipeline.edges.is_empty() {
    let _ = writeln!(
      &mut out,
      "  Host-Orchestrated Cross-Section Dataflow (inferred from signature ports, not intra-subgraph edges):"
    );
    for e in &report.pipeline.edges {
      let _ = writeln!(
        &mut out,
        "    {}.{} -> {}.{}  {} {:?}",
        e.from_component, e.from_port, e.to_component, e.to_port, e.dtype, e.shape,
      );
    }
  }
  if !report.unselected_variants.is_empty() {
    let _ = writeln!(
      &mut out,
      "  Unselected Variants (use --section <N> or --backend <B> to inspect):"
    );
    for v in &report.unselected_variants {
      let sec = v
        .section_index
        .map_or_else(|| "-".to_owned(), |i| format!("#{i}"));
      let _ = writeln!(
        &mut out,
        "    {:<5} {:<26} {:<18} backend={}",
        sec,
        v.model_type.as_deref().unwrap_or("unknown"),
        format!("{:?}", v.role),
        v.backend_constraint.as_deref().unwrap_or("-"),
      );
    }
  }
  let meta_rows: Vec<String> = report
    .pipeline
    .components
    .iter()
    .filter(|c| !c.metadata.is_empty())
    .map(|c| {
      let sec = c
        .section_index
        .map_or_else(|| "standalone".to_owned(), |i| format!("#{i}"));
      let items: Vec<String> = c.metadata.iter().map(format_model_metadata_entry).collect();
      format!(
        "    {sec} ({}): {}",
        c.model_type.as_deref().unwrap_or("model"),
        items.join(" | ")
      )
    })
    .collect();
  if !meta_rows.is_empty() {
    let _ = writeln!(&mut out, "  Component Model.metadata:");
    for row in meta_rows {
      let _ = writeln!(&mut out, "{row}");
    }
  }

  // Language Model Backbone
  if let Some(lm) = &report.language_model {
    let mut lm_header_parts = Vec::new();
    if let Some(sec_idx) = lm.section_index {
      lm_header_parts.push(format!("Section #{sec_idx}"));
      if let Some(backend) = component_backend(&report.pipeline.components, sec_idx) {
        lm_header_parts.push(format!("backend={backend}"));
      }
    }
    lm_header_parts.push(format!(
      "sig='{}' -> sg#{}, {} layers",
      lm.canonical_signature, lm.canonical_subgraph, lm.dimensions.num_layers
    ));
    let _ = writeln!(
      &mut out,
      "\nLanguage Model Backbone ({}):",
      lm_header_parts.join(" | "),
    );
    let d = &lm.dimensions;
    let _ = writeln!(
      &mut out,
      "  Dimensions: hidden={} | vocab={} | layers={} | max_ctx={} | heads={:?} | kv_heads={:?} | head_dims={:?} | ffn_dim={:?}",
      opt_usize_str(d.hidden_size),
      opt_usize_str(d.vocab_size),
      d.num_layers,
      opt_usize_str(d.max_context_length),
      d.attention_heads,
      d.kv_heads,
      d.head_dims,
      d.intermediate_sizes,
    );
    let rs = &lm.residual_stream;
    let _ = writeln!(
      &mut out,
      "  Residual Stream: {:?} | streams={} | shape={:?}{}{}",
      rs.kind,
      rs.num_streams,
      rs.stream_shape,
      rs.bottleneck_dim
        .map_or_else(String::new, |b| format!(" | bottleneck={b}")),
      if rs.uses_stream_write_scaling {
        " | write_scaling=true"
      } else {
        ""
      },
    );
    if let Some(ams) = &lm.attention_mask {
      let _ = writeln!(
        &mut out,
        "  Attention Mask: global={}, local={}, sliding_window={:?}",
        ams.attention_mask_type.as_deref().unwrap_or("-"),
        ams.local_attention_mask_type.as_deref().unwrap_or("-"),
        ams.sliding_window_size,
      );
    }
    if let Some(stem) = &lm.stem {
      let _ = writeln!(
        &mut out,
        "  Stem: {:?} | ops=[{}..{}) | embed_shape={} | quant={}",
        stem.embedding_source,
        stem.op_range.0,
        stem.op_range.1,
        opt_shape_str(stem.embedding_shape.as_deref()),
        stem.embedding_quant.as_deref().unwrap_or("-"),
      );
    }
    if let Some(head) = &lm.head {
      let _ = writeln!(
        &mut out,
        "  LM Head: ops=[{}..{}) | shape={} | quant={} | final_norm={} | hc_collapse={}",
        head.op_range.0,
        head.op_range.1,
        opt_shape_str(head.lm_head_shape.as_deref()),
        head.lm_head_quant.as_deref().unwrap_or("-"),
        head
          .final_norm
          .as_ref()
          .map_or_else(|| "none".to_owned(), |n| format!("{:?}", n.kind)),
        head.uses_hyper_connection_collapse,
      );
    }

    if !lm.layer_schedule.is_empty() {
      if let Some((repeats, cycle_desc)) = detect_repeating_schedule(&lm.layer_schedule) {
        let _ = writeln!(
          &mut out,
          "  Layer Schedule: {repeats}x [ {cycle_desc} ] ({} runs total)",
          lm.layer_schedule.len()
        );
      } else {
        let _ = writeln!(
          &mut out,
          "  Layer Schedule ({} contiguous runs):",
          lm.layer_schedule.len()
        );
      }
      if options.show_all_layers || lm.layer_schedule.len() <= 8 {
        for run in &lm.layer_schedule {
          if run.start_layer == run.end_layer_inclusive {
            let _ = writeln!(
              &mut out,
              "    L{:<3}        x1   {}",
              run.start_layer, run.pattern_tag
            );
          } else {
            let _ = writeln!(
              &mut out,
              "    L{:<3}..L{:<3}   x{:<3} {}",
              run.start_layer, run.end_layer_inclusive, run.count, run.pattern_tag
            );
          }
        }
      }
    }

    if !lm.layers.is_empty() {
      if options.show_all_layers {
        let _ = writeln!(&mut out, "  All Layers ({}):", lm.layers.len());
        for layer in &lm.layers {
          write_layer_detail_line(&mut out, layer);
        }
      } else {
        let _ = writeln!(
          &mut out,
          "  Representative Layer Details (use --all-layers to list all {} layers):",
          lm.layers.len()
        );
        let mut seen_patterns: BTreeSet<&str> = BTreeSet::new();
        for layer in &lm.layers {
          let is_new_pattern = seen_patterns.insert(layer.pattern_tag.as_str());
          if is_new_pattern || !layer.post_layer_injections.is_empty() {
            write_layer_detail_line(&mut out, layer);
          }
        }
      }
    }

    if !lm.special_operators.is_empty() {
      let _ = writeln!(
        &mut out,
        "  Special Operators ({} families):",
        lm.special_operators.len()
      );
      for sop in &lm.special_operators {
        let attrs = sop
          .sample_attributes
          .as_ref()
          .map(|v| format!(" attrs={v}"))
          .unwrap_or_default();
        let _ = writeln!(
          &mut out,
          "    {:<34} [{}] canon={:<4} total={:<5}{attrs}",
          sop.name, sop.kind, sop.count_in_canonical_subgraph, sop.count_in_model,
        );
      }
    }
  }

  // Vision Encoder
  if let Some(vis) = &report.vision_encoder {
    let backend_suffix = vis
      .section_index
      .and_then(|sec| component_backend(&report.pipeline.components, sec))
      .map_or_else(String::new, |b| format!(" | backend={b}"));
    let _ = writeln!(
      &mut out,
      "\nVision Encoder (Section #{}{backend_suffix} | sig='{}' -> sg#{}):",
      vis.section_index.unwrap_or(0),
      vis.canonical_signature,
      vis.canonical_subgraph,
    );
    let _ = writeln!(
      &mut out,
      "  layers={} | hidden={} | heads={} | head_dim={} | mlp={} ({}) | norm={} | 2d_rope={} | patches={}",
      vis.num_layers,
      opt_usize_str(vis.hidden_size),
      opt_usize_str(vis.num_heads),
      opt_usize_str(vis.head_dim),
      opt_usize_str(vis.mlp_dim),
      vis.mlp_activation.as_deref().unwrap_or("-"),
      vis
        .norm_kind
        .map_or_else(|| "-".to_owned(), |n| format!("{n:?}")),
      vis.has_2d_rope,
      opt_usize_str(vis.patch_count),
    );
    let _ = writeln!(
      &mut out,
      "  weights={} | est_params={} | out={} | adapter_sec={} adapter_out={}",
      format_bytes(vis.weight_bytes),
      format_params(vis.estimated_params),
      opt_shape_str(vis.output_shape.as_deref()),
      opt_usize_str(vis.adapter_section_index),
      opt_shape_str(vis.adapter_output_shape.as_deref()),
    );
  }

  // Per-Layer Embedder
  if let Some(ple) = &report.per_layer_embedder {
    let backend_suffix = ple
      .section_index
      .and_then(|sec| component_backend(&report.pipeline.components, sec))
      .map_or_else(String::new, |b| format!(" | backend={b}"));
    let _ = writeln!(
      &mut out,
      "\nPer-Layer Embedder (Section #{}{backend_suffix} | sig='{}'):",
      ple.section_index.unwrap_or(0),
      ple.signature,
    );
    let _ = writeln!(
      &mut out,
      "  input={} | output={} | ngram_window={} | lookup_ops={} | weights={} | est_params={}",
      opt_shape_str(ple.input_shape.as_deref()),
      opt_shape_str(ple.output_shape.as_deref()),
      opt_usize_str(ple.ngram_window),
      ple.num_lookup_tables,
      format_bytes(ple.weight_bytes),
      format_params(ple.estimated_params),
    );
  }

  // Quantization & Parameter Accounting
  let qs = &report.quantization_summary;
  let _ = writeln!(
    &mut out,
    "\nQuantization & Parameter Accounting (deduplicated across all components):"
  );
  let _ = writeln!(
    &mut out,
    "  Total Unique Weights: {} | Est. Logical Params: {} | Quant Scale Tables: {}{}{}",
    format_bytes(qs.total_unique_weight_bytes),
    format_params(qs.total_estimated_params),
    format_bytes(qs.quant_scale_bytes),
    if qs.sparse_tensors > 0 {
      format!(" | Sparse Tensors: {}", qs.sparse_tensors)
    } else {
      String::new()
    },
    if !qs.quantized_bias_types.is_empty() {
      format!(
        " | Quant Bias Types: [{}]",
        qs.quantized_bias_types.join(", ")
      )
    } else {
      String::new()
    },
  );
  for b in qs.buckets.iter().take(12) {
    let _ = writeln!(
      &mut out,
      "    {:<8} {:<18} {:>5} tensors  {:>11}  ({} elems)",
      b.dtype,
      b.scheme,
      b.unique_tensors,
      format_bytes(b.total_bytes),
      format_params(b.logical_elements),
    );
  }

  // Static On-Device Memory Footprint Estimate
  if let Some(mem) = &report.memory_estimate {
    format_memory_footprint_block(&mut out, mem);
  }

  // HF Config Reconciliation
  if let Some(rec) = &report.config_reconciliation {
    let _ = writeln!(
      &mut out,
      "\nHuggingFace Config Reconciliation ({}):",
      rec.config_path
    );
    let _ = writeln!(
      &mut out,
      "  Summary: {} match | {} divergence | {} config_only | {} binary_only",
      rec.matches, rec.divergences, rec.config_only, rec.binary_only,
    );
    for item in &rec.items {
      let badge = match item.status {
        ReconciliationStatus::Match => "MATCH     ",
        ReconciliationStatus::Divergence => "DIVERGENCE",
        ReconciliationStatus::ConfigOnly => "CFG_ONLY  ",
        ReconciliationStatus::BinaryOnly => "BIN_ONLY  ",
      };
      let note = item
        .note
        .as_deref()
        .map(|n| format!("  // {n}"))
        .unwrap_or_default();
      let _ = writeln!(
        &mut out,
        "  [{badge}] {:<34} bin={:<20} cfg={}{note}",
        item.field,
        item.binary_value.as_deref().unwrap_or("-"),
        item.config_value.as_deref().unwrap_or("-"),
      );
    }
  }

  out
}

fn format_memory_footprint_block(out: &mut String, mem: &MemoryFootprintEstimate) {
  let _ = writeln!(
    out,
    "\nStatic On-Device Memory Footprint Estimate (weights + state + decode activation peak):"
  );
  if mem.component_weights.len() > 1 {
    let breakdown: Vec<String> = mem
      .component_weights
      .iter()
      .map(|c| {
        format!(
          "{}: {}",
          c.model_type.as_deref().unwrap_or("model"),
          format_bytes(c.weight_bytes)
        )
      })
      .collect();
    let _ = writeln!(
      out,
      "  Weights Residency: {} ({})",
      format_bytes(mem.weights_total_bytes),
      breakdown.join(", "),
    );
  } else {
    let _ = writeln!(
      out,
      "  Weights Residency: {}",
      format_bytes(mem.weights_total_bytes),
    );
  }

  if let Some(st) = &mem.state_summary {
    let dtype_label = if st.state_dtypes.is_empty() {
      String::new()
    } else {
      format!(" ({})", st.state_dtypes.join(", "))
    };
    let mut parts = Vec::new();
    if st.global_kv_buffers > 0 {
      parts.push(format!(
        "Global KV: {} bufs ({}/tok)",
        st.global_kv_buffers,
        format_bytes(st.global_kv_bytes_per_token),
      ));
    }
    if st.swa_kv_buffers > 0 {
      parts.push(format!(
        "SWA Ring (fixed-cap): {} bufs ({})",
        st.swa_kv_buffers,
        format_bytes(st.swa_fixed_cap_bytes),
      ));
    }
    if st.kv_shared_layers > 0 {
      parts.push(format!(
        "KV-Shared: {} layers (0 B extra)",
        st.kv_shared_layers
      ));
    }
    if st.recurrent_state_buffers > 0 {
      parts.push(format!(
        "Recurrent/GDN (constant): {} bufs ({})",
        st.recurrent_state_buffers,
        format_bytes(st.recurrent_state_bytes),
      ));
    }
    if st.other_state_buffers > 0 {
      let mut desc = format!("Other State: {} bufs", st.other_state_buffers);
      if st.other_state_constant_bytes > 0 {
        let _ = write!(
          &mut desc,
          " ({})",
          format_bytes(st.other_state_constant_bytes)
        );
      }
      if st.other_state_bytes_per_token > 0 {
        let _ = write!(
          &mut desc,
          " (+{}/tok)",
          format_bytes(st.other_state_bytes_per_token)
        );
      }
      parts.push(desc);
    }
    if !parts.is_empty() {
      let _ = writeln!(out, "  State Buffers{dtype_label}: {}", parts.join(" | "));
    }
  }

  if let Some(peak) = &mem.decode_activation_peak {
    let op_note = match (peak.peak_op_index, peak.peak_op_name.as_deref()) {
      (Some(idx), Some(name)) => format!(" at op #{idx} {name}"),
      _ => String::new(),
    };
    let largest_note = if peak.largest_tensor_bytes > 0 {
      format!(
        "; largest: {} {:?} {} = {}",
        peak.largest_tensor_name.as_deref().unwrap_or("tensor"),
        peak.largest_tensor_shape,
        peak.largest_tensor_dtype.as_deref().unwrap_or("-"),
        format_bytes(peak.largest_tensor_bytes),
      )
    } else {
      String::new()
    };
    let dyn_note = if peak.dynamic_tensors_skipped > 0 {
      format!("; {} dynamic tensors skipped", peak.dynamic_tensors_skipped)
    } else {
      String::new()
    };
    let _ = writeln!(
      out,
      "  Decode Activation Peak (sig='{}' -> sg#{}, top-level liveness): {} ({} live tensors{op_note}{largest_note}{dyn_note})",
      peak.signature,
      peak.subgraph_index,
      format_bytes(peak.peak_bytes),
      peak.peak_live_tensors,
    );
  }

  if !mem.context_estimates.is_empty() {
    let show_swa = mem.context_estimates.iter().any(|p| p.swa_kv_bytes > 0);
    let show_rec = mem
      .context_estimates
      .iter()
      .any(|p| p.recurrent_state_bytes > 0);
    let show_other = mem
      .context_estimates
      .iter()
      .any(|p| p.other_state_bytes > 0);
    let _ = writeln!(out, "  Context-Parameterized Total Footprint:");
    let mut header = format!("    {:<14} {:<18} {:>11}", "Context", "Labels", "Global KV");
    if show_swa {
      let _ = write!(&mut header, " {:>11}", "SWA Ring");
    }
    if show_rec {
      let _ = write!(&mut header, " {:>11}", "Recurrent");
    }
    if show_other {
      let _ = write!(&mut header, " {:>11}", "Other");
    }
    let _ = write!(&mut header, " {:>12} {:>12}", "Total State", "Total Est.");
    let _ = writeln!(out, "{header}");

    for pt in &mem.context_estimates {
      let ctx_str = format_ctx_tokens(pt.context_length);
      let labels = if pt.labels.is_empty() {
        "-".to_owned()
      } else {
        pt.labels.join(",")
      };
      let mut row = format!(
        "    {:<14} {:<18} {:>11}",
        ctx_str,
        labels,
        format_bytes(pt.global_kv_bytes),
      );
      if show_swa {
        let _ = write!(&mut row, " {:>11}", format_bytes(pt.swa_kv_bytes));
      }
      if show_rec {
        let _ = write!(&mut row, " {:>11}", format_bytes(pt.recurrent_state_bytes));
      }
      if show_other {
        let _ = write!(&mut row, " {:>11}", format_bytes(pt.other_state_bytes));
      }
      let _ = write!(
        &mut row,
        " {:>12} {:>12}",
        format_bytes(pt.total_state_bytes),
        format_bytes(pt.total_estimated_bytes),
      );
      let _ = writeln!(out, "{row}");
    }
  }
  let _ = writeln!(
    out,
    "  Note: Static lower-bound estimate (excludes runtime/driver scratchpad and internal unfused composite temporaries)."
  );
}

fn format_ctx_tokens(ctx: usize) -> String {
  if ctx >= 1024 && ctx.is_multiple_of(1024) {
    format!("{}K ({ctx})", ctx / 1024)
  } else {
    ctx.to_string()
  }
}

fn write_layer_detail_line(out: &mut String, layer: &TransformerLayerArch) {
  let mixer_desc = format_mixer_short(&layer.mixer);
  let ffn_desc = layer
    .ffn
    .as_ref()
    .map_or_else(|| "-".to_owned(), format_ffn_short);
  let _ = writeln!(
    out,
    "    L{:<3} ops=[{:>4}..{:<4}) {:<26} | {} | {} | {} ({})",
    layer.layer_index,
    layer.op_range.0,
    layer.op_range.1,
    layer.pattern_tag,
    mixer_desc,
    ffn_desc,
    format_bytes(layer.weight_bytes),
    layer.weight_quant_schemes.join(", "),
  );
  for inj in &layer.post_layer_injections {
    let _ = writeln!(
      out,
      "      + post-L{} {:?} ops=[{}..{}) conv_steps={} kernel={} ple_shape={} states={:?} ({})",
      layer.layer_index,
      inj.kind,
      inj.op_range.0,
      inj.op_range.1,
      inj.conv_steps,
      opt_i64_str(inj.conv_kernel),
      opt_shape_str(inj.ple_input_shape.as_deref()),
      inj.state_names,
      format_bytes(inj.weight_bytes),
    );
  }
}

fn component_backend(
  components: &[crate::arch::ComponentSummary],
  section_index: usize,
) -> Option<&str> {
  components
    .iter()
    .find(|c| c.section_index == Some(section_index))
    .and_then(|c| c.backend_constraint.as_deref())
}

fn format_mixer_short(m: &MixerBlock) -> String {
  let mut parts = Vec::new();
  match m.kind {
    MixerKind::GatedDeltaNet => {
      if let Some(g) = &m.gated_delta {
        parts.push(format!(
          "GDN(conv_k={}, state={:?}, gate={})",
          opt_i64_str(g.conv_kernel),
          g.state_shape,
          g.output_gate_type.as_deref().unwrap_or("-")
        ));
      } else {
        parts.push("GDN".to_owned());
      }
    }
    MixerKind::SparseAttention => {
      parts.push(format!(
        "QSA({}Q/{}KV d={})",
        opt_usize_str(m.num_heads),
        opt_usize_str(m.num_kv_heads),
        opt_usize_str(m.head_dim)
      ));
      if let Some(idx) = &m.sparse_indexer {
        parts.push(format!(
          "idx(topk={}, x{})",
          opt_i64_str(idx.block_topk),
          opt_i64_str(idx.compress_ratio)
        ));
      }
    }
    MixerKind::SlidingWindowAttention => {
      parts.push(format!(
        "SWA({}Q/{}KV d={}, win={})",
        opt_usize_str(m.num_heads),
        opt_usize_str(m.num_kv_heads),
        opt_usize_str(m.head_dim),
        opt_i32_str(m.kv_cache.as_ref().and_then(|k| k.sliding_window_size))
      ));
    }
    MixerKind::FullAttention => {
      parts.push(format!(
        "GQA({}Q/{}KV d={})",
        opt_usize_str(m.num_heads),
        opt_usize_str(m.num_kv_heads),
        opt_usize_str(m.head_dim)
      ));
      if let Some(shared) = m.kv_cache.as_ref().and_then(|k| k.shared_from_layer) {
        parts.push(format!("kv_shared_from=L{shared}"));
      }
    }
    MixerKind::NpuDispatchOpaque => parts.push("NPU_DISPATCH".to_owned()),
    MixerKind::Unknown => parts.push("Unknown".to_owned()),
  }
  if m.qk_norm {
    parts.push("qk_norm".to_owned());
  }
  if m.output_gate {
    parts.push("out_gate".to_owned());
  }
  if m.norms.iter().any(|n| n.placement == NormPlacement::Post) {
    parts.push("post_norm".to_owned());
  }
  if let Some(r) = &m.rope
    && let Some(p) = r.proportion
    && (p - 1.0).abs() > 1e-3
  {
    parts.push(format!("rope={:.0}%", p * 100.0));
  }
  parts.join(" ")
}

fn format_ffn_short(f: &FfnBlock) -> String {
  match f.kind {
    FfnKind::MoE => {
      if let Some(m) = &f.moe {
        let shared = m
          .shared_expert
          .as_ref()
          .map(|s| {
            format!(
              "+Shared({}{})",
              opt_usize_str(s.intermediate_size),
              if s.has_scalar_sigmoid_gate {
                ",sig_gate"
              } else {
                ""
              }
            )
          })
          .unwrap_or_default();
        format!(
          "MoE({}E/top{} h={} {}){shared}",
          opt_usize_str(m.num_experts),
          opt_usize_str(m.num_active_experts),
          opt_usize_str(m.expert_intermediate_size),
          m.weight_type.as_deref().unwrap_or("-")
        )
      } else {
        "MoE".to_owned()
      }
    }
    _ => format!(
      "{:?}({}{})",
      f.kind,
      opt_usize_str(f.intermediate_size),
      if f.norms.iter().any(|n| n.placement == NormPlacement::Post) {
        ",post_norm"
      } else {
        ""
      }
    ),
  }
}

fn format_token_spec_resolved(
  spec: &TokenSpec,
  resolved: Option<&BTreeMap<i32, String>>,
) -> String {
  match spec {
    TokenSpec::Str(s) => format!("{s:?}"),
    TokenSpec::Ids(ids) => {
      let Some(map) = resolved else {
        return format!("{ids:?}");
      };
      let texts: Vec<String> = ids
        .iter()
        .filter_map(|id| map.get(id).map(|t| format!("{t:?}")))
        .collect();
      if texts.is_empty() {
        format!("{ids:?}")
      } else {
        format!("{ids:?} ({})", texts.join(" + "))
      }
    }
  }
}

fn format_tokenizer_block(out: &mut String, tok: &TokenizerInfo, embedding_vocab: Option<usize>) {
  let fmt_label = match tok.format {
    TokenizerFormat::HfTokenizerZlib => "HF_Tokenizer_Zlib",
    TokenizerFormat::SpTokenizer => "SP_Tokenizer",
  };
  let model_suffix = tok
    .model_type
    .as_deref()
    .map(|m| format!(" | model={m}"))
    .unwrap_or_default();
  let _ = writeln!(
    out,
    "Tokenizer (Section #{} | {fmt_label}{model_suffix}):",
    tok.section_index,
  );
  let size_str = match tok.uncompressed_bytes {
    Some(uncomp) => format!(
      "{} compressed -> {} uncompressed",
      format_bytes(tok.raw_section_bytes),
      format_bytes(uncomp)
    ),
    None => format_bytes(tok.raw_section_bytes),
  };
  let pad_suffix = match embedding_vocab {
    Some(ev) if ev > tok.total_vocab_size => {
      format!(" | embedding={ev} (+{} padded)", ev - tok.total_vocab_size)
    }
    Some(ev) if ev < tok.total_vocab_size => format!(" | embedding={ev}"),
    _ => String::new(),
  };
  let byte_suffix = if tok.byte_tokens_count > 0 {
    format!(", byte={}", tok.byte_tokens_count)
  } else {
    String::new()
  };
  let _ = writeln!(
    out,
    "  size: {size_str} | vocab: base={}, added={}, special={}{byte_suffix}, total={}{pad_suffix}",
    tok.base_vocab_size, tok.added_tokens_count, tok.special_tokens_count, tok.total_vocab_size,
  );

  let mut named = Vec::new();
  if let Some(t) = &tok.bos_token {
    named.push(format!("bos={} ({:?})", t.id, t.content));
  }
  if let Some(t) = &tok.eos_token {
    named.push(format!("eos={} ({:?})", t.id, t.content));
  }
  if let Some(t) = &tok.unk_token {
    named.push(format!("unk={} ({:?})", t.id, t.content));
  }
  if let Some(t) = &tok.pad_token {
    named.push(format!("pad={} ({:?})", t.id, t.content));
  }
  if let Some(bf) = tok.byte_fallback {
    named.push(format!("byte_fallback={bf}"));
  }
  if !named.is_empty() {
    let _ = writeln!(out, "  markers: {}", named.join(", "));
  }

  if let Some(p) = &tok.pipeline {
    let mut stages = Vec::new();
    if let Some(n) = &p.normalizer {
      stages.push(format!("normalizer={n}"));
    }
    if let Some(pt) = &p.pre_tokenizer {
      stages.push(format!("pre={pt}"));
    }
    if let Some(pp) = &p.post_processor {
      stages.push(format!("post={pp}"));
    }
    if let Some(d) = &p.decoder {
      stages.push(format!("decoder={d}"));
    }
    if let Some(adp) = p.add_dummy_prefix {
      stages.push(format!("add_dummy_prefix={adp}"));
    }
    if let Some(rew) = p.remove_extra_whitespaces {
      stages.push(format!("remove_extra_ws={rew}"));
    }
    if !stages.is_empty() {
      let _ = writeln!(out, "  pipeline: {}", stages.join(" -> "));
    }
  }

  if !tok.special_tokens.is_empty() {
    const PREVIEW_LIMIT: usize = 12;
    let total = tok.special_tokens.len();
    let heading = match tok.format {
      TokenizerFormat::HfTokenizerZlib => {
        let special_n = tok
          .special_tokens
          .iter()
          .filter(|t| t.kind == "special")
          .count();
        let non_special_n = total.saturating_sub(special_n);
        if non_special_n == 0 {
          format!("special_tokens ({total})")
        } else {
          format!("added_tokens ({total}: {special_n} special, {non_special_n} non-special)")
        }
      }
      TokenizerFormat::SpTokenizer => {
        let user_defined_n = tok
          .special_tokens
          .iter()
          .filter(|t| t.kind == "user_defined")
          .count();
        let special_n = total.saturating_sub(user_defined_n);
        if user_defined_n == 0 {
          format!("special_tokens ({total})")
        } else {
          format!(
            "special/user_defined_tokens ({total}: {special_n} special, {user_defined_n} user_defined)"
          )
        }
      }
    };
    let shown: Vec<String> = tok
      .special_tokens
      .iter()
      .take(PREVIEW_LIMIT)
      .map(|t| format!("{}:{:?}", t.id, t.content))
      .collect();
    let tail = if total > PREVIEW_LIMIT {
      format!(", ... (+{} more)", total - PREVIEW_LIMIT)
    } else {
      String::new()
    };
    let _ = writeln!(out, "  {heading}: [{}{tail}]", shown.join(", "));
  }
}

fn format_sampler_params(sp: &SamplerParamsInfo) -> String {
  let mut parts = vec![
    format!("type={}", sp.sampler_type),
    format!("k={}", sp.k),
    format!("p={}", sp.p),
    format!("temperature={}", sp.temperature),
  ];
  if let Some(seed) = sp.seed {
    parts.push(format!("seed={seed}"));
  }
  if sp.backend != "UNSPECIFIED" {
    parts.push(format!("backend={}", sp.backend));
  }
  if sp.compute_exact_log_probs {
    parts.push("exact_log_probs=true".to_owned());
  }
  parts.join(", ")
}

fn format_prompt_templates_block(out: &mut String, indent: &str, pt: &PromptTemplatesInfo) {
  let mut parts = Vec::new();
  if let Some(u) = &pt.user {
    parts.push(format!("user={:?}..{:?}", u.prefix, u.suffix));
  }
  if let Some(m) = &pt.model {
    parts.push(format!("model={:?}..{:?}", m.prefix, m.suffix));
  }
  if let Some(s) = &pt.system {
    parts.push(format!("system={:?}..{:?}", s.prefix, s.suffix));
  }
  if !parts.is_empty() {
    let _ = writeln!(out, "{indent}prompt_templates: {}", parts.join(" | "));
  }
}

fn format_legacy_tool_call_line(out: &mut String, indent: &str, ltc: &LegacyToolCallInfo) {
  let mut parts = Vec::new();
  if ltc.code_fence_start.is_some() || ltc.code_fence_end.is_some() {
    parts.push(format!(
      "fence={:?}..{:?}",
      ltc.code_fence_start.as_deref().unwrap_or(""),
      ltc.code_fence_end.as_deref().unwrap_or("")
    ));
  }
  if let Some(s) = &ltc.syntax_type {
    parts.push(format!("syntax={s}"));
  }
  if let Some(e) = ltc.escape_fence_strings {
    parts.push(format!("escape={e}"));
  }
  if let Some(r) = &ltc.tool_code_regex {
    parts.push(format!("regex={r:?}"));
  }
  if ltc.open_quote.is_some() || ltc.close_quote.is_some() {
    parts.push(format!(
      "quotes={:?}..{:?}",
      ltc.open_quote.as_deref().unwrap_or(""),
      ltc.close_quote.as_deref().unwrap_or("")
    ));
  }
  if let Some(r) = &ltc.function_response_start {
    parts.push(format!("resp_start={r:?}"));
  }
  if let Some(cm) = &ltc.constraint_mode {
    parts.push(format!("constraint={cm}"));
  }
  if !parts.is_empty() {
    let _ = writeln!(out, "{indent}legacy_tool_call: {}", parts.join(", "));
  }
}

fn format_multimodal_block(
  out: &mut String,
  indent: &str,
  mm: &MultimodalPreprocessorInfo,
  resolved: Option<&BTreeMap<i32, String>>,
) {
  if let Some(dr) = &mm.delimiter_regex {
    let _ = writeln!(out, "{indent}multimodal_delimiter_regex: {dr:?}");
  }
  if let Some(v) = &mm.vision {
    let mut parts = Vec::new();
    if let (Some(w), Some(h)) = (v.image_tensor_width, v.image_tensor_height) {
      parts.push(format!("size={w}x{h}"));
    }
    if let (Some(pw), Some(ph)) = (v.patch_width, v.patch_height) {
      parts.push(format!("patch={pw}x{ph}"));
    }
    if let Some(mp) = v.max_num_patches {
      parts.push(format!("max_patches={mp}"));
    }
    if let Some(pk) = v.pooling_kernel_size {
      parts.push(format!("pool={pk}"));
    }
    if let Some(tp) = v.temporal_patch_size {
      if tp > 1 {
        parts.push(format!("temporal_patch={tp} (video)"));
      } else {
        parts.push(format!("temporal_patch={tp}"));
      }
    }
    if let Some(mp) = v.merge_patches {
      parts.push(format!("merge_patches={mp}"));
    }
    if !v.normalization_mean.is_empty() {
      parts.push(format!("mean={:?}", v.normalization_mean));
    }
    if !v.normalization_std.is_empty() {
      parts.push(format!("std={:?}", v.normalization_std));
    }
    if let Some(rs) = v.normalization_rescale_factor {
      parts.push(format!("rescale={rs}"));
    }
    if let Some(t) = &v.start_of_image_token {
      parts.push(format!("start={}", format_token_spec_resolved(t, resolved)));
    }
    if let Some(t) = &v.end_of_image_token {
      parts.push(format!("end={}", format_token_spec_resolved(t, resolved)));
    }
    if let Some(r) = &v.image_token_regex {
      parts.push(format!("regex={r:?}"));
    }
    if let Some(p) = &v.image_prefix {
      parts.push(format!("prefix={p:?}"));
    }
    if let Some(s) = &v.image_suffix {
      parts.push(format!("suffix={s:?}"));
    }
    if let Some(ae) = v.add_image_end {
      parts.push(format!("add_end={ae}"));
    }
    if !parts.is_empty() {
      let _ = writeln!(out, "{indent}vision_preprocessor: {}", parts.join(", "));
    }
  }
  if let Some(a) = &mm.audio {
    let mut parts = Vec::new();
    if let Some(sr) = a.sample_rate_hz {
      parts.push(format!("sample_rate={sr}Hz"));
    }
    if let Some(ch) = a.num_channels {
      parts.push(format!("ch={ch}"));
    }
    if let Some(fl) = a.frame_length {
      parts.push(format!("frame={fl}"));
    }
    if let Some(hl) = a.hop_length {
      parts.push(format!("hop={hl}"));
    }
    if let Some(fft) = a.fft_length {
      parts.push(format!("fft={fft}"));
    }
    if let Some(mb) = a.num_mel_bins {
      parts.push(format!("mel_bins={mb}"));
    }
    if a.mel_low_hz.is_some() || a.mel_high_hz.is_some() {
      parts.push(format!(
        "mel_hz=[{:?}..{:?}]",
        a.mel_low_hz.unwrap_or(0.0),
        a.mel_high_hz.unwrap_or(0.0)
      ));
    }
    if let Some(sm) = a.skip_mel_spectrogram_extraction {
      parts.push(format!("skip_mel={sm}"));
    }
    if let Some(fp) = &a.fft_padding_type {
      parts.push(format!("fft_pad={fp}"));
    }
    if let Some(t) = &a.start_of_audio_token {
      parts.push(format!("start={}", format_token_spec_resolved(t, resolved)));
    }
    if let Some(t) = &a.end_of_audio_token {
      parts.push(format!("end={}", format_token_spec_resolved(t, resolved)));
    }
    if let Some(r) = &a.audio_token_regex {
      parts.push(format!("regex={r:?}"));
    }
    if let Some(ae) = a.add_audio_end {
      parts.push(format!("add_end={ae}"));
    }
    if !parts.is_empty() {
      let _ = writeln!(out, "{indent}audio_preprocessor: {}", parts.join(", "));
    }
  }
}

fn format_extra_attrs(attrs: &BTreeMap<String, MetadataValue>) -> String {
  attrs
    .iter()
    .map(|(k, v)| format!("{k}={v}"))
    .collect::<Vec<_>>()
    .join(", ")
}

fn format_model_metadata_entry(entry: &ModelMetadataEntry) -> String {
  match &entry.value {
    Some(ModelMetadataValue::Text { value }) => format!("{}={value:?}", entry.name),
    Some(ModelMetadataValue::Flexbuffers { value }) => format!("{}={value}", entry.name),
    Some(ModelMetadataValue::Binary { len, preview_hex }) => {
      format!("{}=<{len} B, 0x{preview_hex}>", entry.name)
    }
    None => format!(
      "{}=<buf #{}, {} B>",
      entry.name, entry.buffer_index, entry.size_bytes
    ),
  }
}

fn format_small_const(val: &SmallConstantValue) -> String {
  const MAX_SHOW: usize = 6;
  fn join_slice<T: std::fmt::Display>(items: &[T]) -> String {
    if items.len() == 1 {
      return items[0].to_string();
    }
    let head: Vec<String> = items
      .iter()
      .take(MAX_SHOW)
      .map(ToString::to_string)
      .collect();
    if items.len() > MAX_SHOW {
      format!("[{},..({})]", head.join(","), items.len())
    } else {
      format!("[{}]", head.join(","))
    }
  }
  fn fmt_f32(x: f32) -> String {
    if x.fract() == 0.0 && x.abs() < 1e7 {
      format!("{x:.1}")
    } else {
      format!("{x:.4}")
    }
  }
  match val {
    SmallConstantValue::Int32(v) => join_slice(v),
    SmallConstantValue::Int64(v) => join_slice(v),
    SmallConstantValue::Int8(v) => join_slice(v),
    SmallConstantValue::UInt8(v) => join_slice(v),
    SmallConstantValue::Bool(v) => join_slice(v),
    SmallConstantValue::Float32(v) | SmallConstantValue::Float16(v) => {
      if v.len() == 1 {
        fmt_f32(v[0])
      } else {
        let head: Vec<String> = v.iter().take(MAX_SHOW).map(|&x| fmt_f32(x)).collect();
        if v.len() > MAX_SHOW {
          format!("[{},..({})]", head.join(","), v.len())
        } else {
          format!("[{}]", head.join(","))
        }
      }
    }
  }
}

fn opt_usize_str(v: Option<usize>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

fn opt_i64_str(v: Option<i64>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

fn opt_i32_str(v: Option<i32>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

fn opt_shape_str(v: Option<&[i32]>) -> String {
  v.map_or_else(|| "-".to_owned(), |s| format!("{s:?}"))
}

/// Detects an exact repeating cycle in `LayerScheduleRun` (e.g., `10x [3x GDN + 1x QSA]`).
fn detect_repeating_schedule(runs: &[crate::arch::LayerScheduleRun]) -> Option<(usize, String)> {
  if runs.len() < 4 {
    return None;
  }
  for period in 2..=(runs.len() / 2) {
    if !runs.len().is_multiple_of(period) {
      continue;
    }
    let repeats = runs.len() / period;
    let first = &runs[..period];
    let matches_all = (1..repeats).all(|r| {
      let slice = &runs[r * period..(r + 1) * period];
      slice
        .iter()
        .zip(first)
        .all(|(a, b)| a.count == b.count && a.pattern_tag == b.pattern_tag)
    });
    if matches_all {
      let desc = first
        .iter()
        .map(|run| format!("{}x {}", run.count, run.pattern_tag))
        .collect::<Vec<_>>()
        .join(" + ");
      return Some((repeats, desc));
    }
  }
  None
}

/// Exports a high-level Level-1 + Level-2 architecture diagram as Graphviz DOT.
pub fn architecture_to_dot(report: &ArchitectureReport) -> String {
  let mut out = String::new();
  let _ = writeln!(&mut out, "digraph litertlm_arch {{");
  let _ = writeln!(&mut out, "  rankdir=TB;");
  let _ = writeln!(
    &mut out,
    "  node [fontname=\"Helvetica\", fontsize=10, style=\"filled,rounded\", shape=box];"
  );
  let _ = writeln!(&mut out, "  edge [fontname=\"Helvetica\", fontsize=9];");

  // Level-1 System Pipeline cluster
  let _ = writeln!(&mut out, "  subgraph cluster_pipeline {{");
  let _ = writeln!(&mut out, "    label=\"Level 1: System Pipeline\";");
  let _ = writeln!(&mut out, "    style=rounded; color=\"#94A3B8\";");
  for (idx, comp) in report.pipeline.components.iter().enumerate() {
    let label = format!(
      "{}\n{:?} | {} ({})",
      comp.model_type.as_deref().unwrap_or("standalone"),
      comp.role,
      format_bytes(comp.weight_bytes),
      format_params(comp.estimated_params),
    );
    let (fill, border) = match comp.role {
      crate::arch::ComponentRole::LanguageModel => ("#EDE9FE", "#7C3AED"),
      crate::arch::ComponentRole::VisionEncoder | crate::arch::ComponentRole::VisionAdapter => {
        ("#E0F2FE", "#0284C7")
      }
      crate::arch::ComponentRole::PerLayerEmbedder => ("#FEF3C7", "#D97706"),
      crate::arch::ComponentRole::Embedder => ("#DCFCE7", "#16A34A"),
      _ => ("#F1F5F9", "#64748B"),
    };
    let _ = writeln!(
      &mut out,
      "    comp_{idx} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
      escape_dot(&label),
    );
  }
  for e in &report.pipeline.edges {
    let from_idx = report.pipeline.components.iter().position(|c| {
      let lbl = match (c.section_index, c.model_type.as_deref()) {
        (Some(i), Some(mt)) => format!("{mt} (#{i})"),
        (Some(i), None) => format!("model (#{i})"),
        (None, Some(mt)) => mt.to_owned(),
        (None, None) => "standalone".to_owned(),
      };
      lbl == e.from_component
    });
    let to_idx = report.pipeline.components.iter().position(|c| {
      let lbl = match (c.section_index, c.model_type.as_deref()) {
        (Some(i), Some(mt)) => format!("{mt} (#{i})"),
        (Some(i), None) => format!("model (#{i})"),
        (None, Some(mt)) => mt.to_owned(),
        (None, None) => "standalone".to_owned(),
      };
      lbl == e.to_component
    });
    if let (Some(fi), Some(ti)) = (from_idx, to_idx) {
      let elabel = format!(
        "[host-orchestrated]\n{} -> {}\n{} {:?}",
        e.from_port, e.to_port, e.dtype, e.shape
      );
      let _ = writeln!(
        &mut out,
        "    comp_{fi} -> comp_{ti} [label=\"{}\", style=dashed, color=\"#475569\"];",
        escape_dot(&elabel),
      );
    }
  }
  let _ = writeln!(&mut out, "  }}");

  // Level-2 Language Model Backbone cluster
  if let Some(lm) = &report.language_model {
    let _ = writeln!(&mut out, "  subgraph cluster_lm {{");
    let _ = writeln!(
      &mut out,
      "    label=\"Level 2: Language Model Backbone ({} layers, hidden={}, vocab={})\";",
      lm.dimensions.num_layers,
      opt_usize_str(lm.dimensions.hidden_size),
      opt_usize_str(lm.dimensions.vocab_size),
    );
    let _ = writeln!(&mut out, "    style=rounded; color=\"#7C3AED\";");

    let mut prev_node: Option<String> = None;
    if let Some(stem) = &lm.stem {
      let lbl = format!(
        "Stem ({:?})\nops [{}..{}) | shape {:?}",
        stem.embedding_source, stem.op_range.0, stem.op_range.1, stem.embedding_shape
      );
      let _ = writeln!(
        &mut out,
        "    lm_stem [label=\"{}\", fillcolor=\"#DCFCE7\", color=\"#16A34A\"];",
        escape_dot(&lbl),
      );
      prev_node = Some("lm_stem".to_owned());
    }

    if lm.residual_stream.kind == ResidualStreamKind::MultiStreamHyperConnection {
      let lbl = format!(
        "Multi-Stream Residual Highway\n{} streams | shape {:?} | bottleneck {:?}",
        lm.residual_stream.num_streams,
        lm.residual_stream.stream_shape,
        lm.residual_stream.bottleneck_dim,
      );
      let _ = writeln!(
        &mut out,
        "    lm_stream [label=\"{}\", shape=hexagon, fillcolor=\"#FCE7F3\", color=\"#DB2777\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> lm_stream;");
      }
      prev_node = Some("lm_stream".to_owned());
    }

    for (run_idx, run) in lm.layer_schedule.iter().enumerate() {
      let rep = lm.layers.get(run.start_layer);
      let op_start = rep.map_or(0, |l| l.op_range.0);
      let op_end = lm
        .layers
        .get(run.end_layer_inclusive)
        .map_or(op_start, |l| l.op_range.1);
      let detail = rep.map_or_else(String::new, |l| {
        format!(
          "\n{} | {}",
          format_mixer_short(&l.mixer),
          l.ffn
            .as_ref()
            .map_or_else(|| "-".to_owned(), format_ffn_short)
        )
      });
      let range_lbl = if run.start_layer == run.end_layer_inclusive {
        format!("L{}", run.start_layer)
      } else {
        format!(
          "L{}..L{} (x{})",
          run.start_layer, run.end_layer_inclusive, run.count
        )
      };
      let lbl = format!(
        "{range_lbl}: {}\nops [{op_start}..{op_end}){detail}",
        run.pattern_tag
      );
      let (fill, border) = if run.pattern_tag.contains("GatedDeltaNet") {
        ("#FEF3C7", "#D97706")
      } else if run.pattern_tag.contains("QSA") {
        ("#EDE9FE", "#7C3AED")
      } else if run.pattern_tag.contains("SWA") {
        ("#E0F2FE", "#0284C7")
      } else {
        ("#F8FAFC", "#475569")
      };
      let node_id = format!("lm_run_{run_idx}");
      let _ = writeln!(
        &mut out,
        "    {node_id} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> {node_id};");
      }
      prev_node = Some(node_id);

      // Emit any inter-layer PLE injection inside this run.
      for layer_i in run.start_layer..=run.end_layer_inclusive {
        if let Some(layer) = lm.layers.get(layer_i) {
          for (inj_idx, inj) in layer.post_layer_injections.iter().enumerate() {
            let inj_id = format!("lm_inj_{layer_i}_{inj_idx}");
            let ilbl = format!(
              "Post-L{layer_i} {:?}\nops [{}..{}) | {}x short_conv (k={:?})",
              inj.kind, inj.op_range.0, inj.op_range.1, inj.conv_steps, inj.conv_kernel
            );
            let _ = writeln!(
              &mut out,
              "    {inj_id} [label=\"{}\", shape=component, fillcolor=\"#FFEDD5\", color=\"#EA580C\"];",
              escape_dot(&ilbl),
            );
            if let Some(prev) = &prev_node {
              let _ = writeln!(
                &mut out,
                "    {prev} -> {inj_id} [style=dashed, color=\"#EA580C\"];"
              );
            }
            if inj.kind == InterLayerKind::PleInjection {
              prev_node = Some(inj_id);
            }
          }
        }
      }
    }

    if let Some(head) = &lm.head {
      let lbl = format!(
        "LM Head\nops [{}..{}) | shape {:?} | {}",
        head.op_range.0,
        head.op_range.1,
        head.lm_head_shape,
        head.lm_head_quant.as_deref().unwrap_or("-"),
      );
      let _ = writeln!(
        &mut out,
        "    lm_head [label=\"{}\", fillcolor=\"#DCFCE7\", color=\"#16A34A\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> lm_head;");
      }
    }

    let _ = writeln!(&mut out, "  }}");
  }

  let _ = writeln!(&mut out, "}}");
  out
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
      kv(&mut fbb, "prefer_activation_type", "float16"),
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
    assert!(summary.contains("prefer_activation_type=float16"));
    assert!(summary.contains("TFLiteWeights"));

    let arch_report = crate::arch::analyze_architecture(&dag);
    assert_eq!(
      arch_report.pipeline.components[0]
        .section_attributes
        .get("prefer_activation_type")
        .and_then(MetadataValue::as_str),
      Some("float16")
    );
    let arch_text = format_architecture_report(&arch_report, &ArchSummaryOptions::default());
    assert!(arch_text.contains("prefer_activation_type=float16"));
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

  #[test]
  fn formats_tokenizer_resolved_tokens_metadata_and_dot_inline_constants() {
    let mut resolved = BTreeMap::new();
    resolved.insert(248_046, "<|im_end|>".to_owned());
    let tok = TokenizerInfo {
      section_index: 0,
      format: TokenizerFormat::HfTokenizerZlib,
      raw_section_bytes: 4_000_000,
      uncompressed_bytes: Some(20_000_000),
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
      special_tokens: vec![
        crate::tokenizer::TokenizerSpecialToken {
          id: 248_046,
          content: "<|im_end|>".to_owned(),
          kind: "special".to_owned(),
        },
        crate::tokenizer::TokenizerSpecialToken {
          id: 248_060,
          content: "<|fim_prefix|>".to_owned(),
          kind: "added".to_owned(),
        },
      ],
      resolved_metadata_tokens: resolved.clone(),
    };
    assert_eq!(
      format_token_spec_resolved(&TokenSpec::Ids(vec![248_046]), Some(&resolved)),
      "[248046] (\"<|im_end|>\")"
    );

    let mut tok_out = String::new();
    format_tokenizer_block(&mut tok_out, &tok, Some(248_320));
    assert!(tok_out.contains("HF_Tokenizer_Zlib | model=BPE"));
    assert!(tok_out.contains("total=248077 | embedding=248320 (+243 padded)"));
    assert!(tok_out.contains("added_tokens (2: 1 special, 1 non-special):"));
    assert!(tok_out.contains("248046:\"<|im_end|>\""));

    let sp_tok = TokenizerInfo {
      section_index: 1,
      format: TokenizerFormat::SpTokenizer,
      raw_section_bytes: 2_000_000,
      uncompressed_bytes: None,
      model_type: Some("BPE".to_owned()),
      base_vocab_size: 165_841,
      added_tokens_count: 1,
      special_tokens_count: 2,
      byte_tokens_count: 256,
      total_vocab_size: 166_144,
      byte_fallback: Some(true),
      unk_token: None,
      bos_token: None,
      eos_token: None,
      pad_token: None,
      pipeline: None,
      special_tokens: vec![
        crate::tokenizer::TokenizerSpecialToken {
          id: 0,
          content: "<unk>".to_owned(),
          kind: "unknown".to_owned(),
        },
        crate::tokenizer::TokenizerSpecialToken {
          id: 1,
          content: "<s>".to_owned(),
          kind: "control".to_owned(),
        },
        crate::tokenizer::TokenizerSpecialToken {
          id: 166_100,
          content: "<|im_start|>".to_owned(),
          kind: "user_defined".to_owned(),
        },
      ],
      resolved_metadata_tokens: BTreeMap::new(),
    };
    let mut sp_out = String::new();
    format_tokenizer_block(&mut sp_out, &sp_tok, None);
    assert!(sp_out.contains("special/user_defined_tokens (3: 2 special, 1 user_defined):"));

    assert_eq!(
      format_small_const(&SmallConstantValue::Int32(vec![1, 16, 1, 128])),
      "[1,16,1,128]"
    );
    assert_eq!(
      format_small_const(&SmallConstantValue::Float32(vec![0.088_388_35])),
      "0.0884"
    );

    let sp = SamplerParamsInfo {
      sampler_type: "TOP_P".to_owned(),
      k: 20,
      p: 0.95,
      temperature: 1.0,
      seed: Some(42),
      backend: "GPU".to_owned(),
      compute_exact_log_probs: true,
    };
    assert_eq!(
      format_sampler_params(&sp),
      "type=TOP_P, k=20, p=0.95, temperature=1, seed=42, backend=GPU, exact_log_probs=true"
    );
    let sp_default = SamplerParamsInfo {
      sampler_type: "TOP_P".to_owned(),
      k: 20,
      p: 0.95,
      temperature: 1.0,
      seed: None,
      backend: "UNSPECIFIED".to_owned(),
      compute_exact_log_probs: false,
    };
    assert_eq!(
      format_sampler_params(&sp_default),
      "type=TOP_P, k=20, p=0.95, temperature=1"
    );

    let arch_with_sampler = ArchitectureReport {
      format_version: crate::container::FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 1024,
      llm_metadata: Some(crate::arch::ArchLlmMetadataSummary {
        model_type: Some("qwen4".to_owned()),
        max_num_tokens: Some(262_144),
        start_token: None,
        stop_tokens: Vec::new(),
        pad_token: None,
        sampler_params: Some(sp_default),
        supports_thinking: Some(true),
        supports_function_calling: Some(true),
        min_runtime_version: Some("0.21.0".to_owned()),
        channels: Vec::new(),
        prompt_templates: None,
        tool_call_config: None,
        legacy_tool_call: None,
        multimodal: None,
      }),
      tokenizer: None,
      pipeline: crate::arch::SystemPipeline {
        components: Vec::new(),
        edges: Vec::new(),
      },
      unselected_variants: Vec::new(),
      language_model: None,
      vision_encoder: None,
      per_layer_embedder: None,
      quantization_summary: crate::arch::QuantizationSummary::default(),
      memory_estimate: None,
      config_reconciliation: None,
    };
    let arch_txt = format_architecture_report(&arch_with_sampler, &ArchSummaryOptions::default());
    assert!(arch_txt.contains("Sampler: type=TOP_P, k=20, p=0.95, temperature=1"));
    let arch_json: serde_json::Value =
      serde_json::to_value(&arch_with_sampler).expect("arch report json");
    assert_eq!(arch_json["llm_metadata"]["sampler_params"]["k"], 20);
    assert_eq!(
      arch_json["llm_metadata"]["sampler_params"]["sampler_type"],
      "TOP_P"
    );
  }

  #[test]
  fn exports_level1_level2_architecture_dot_with_pipeline_multistream_and_ple() {
    let report = ArchitectureReport {
      format_version: crate::container::FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 4096,
      llm_metadata: None,
      tokenizer: None,
      pipeline: crate::arch::SystemPipeline {
        components: vec![
          crate::arch::ComponentSummary {
            section_index: Some(4),
            model_type: Some("tf_lite_embedder".to_owned()),
            role: crate::arch::ComponentRole::Embedder,
            backend_constraint: None,
            signatures: vec!["embedder".to_owned()],
            weight_bytes: 1024,
            estimated_params: 256,
            quantization_buckets: Vec::new(),
            section_attributes: BTreeMap::new(),
            metadata: Vec::new(),
          },
          crate::arch::ComponentSummary {
            section_index: Some(3),
            model_type: Some("tf_lite_prefill_decode".to_owned()),
            role: crate::arch::ComponentRole::LanguageModel,
            backend_constraint: None,
            signatures: vec!["decode".to_owned()],
            weight_bytes: 8192,
            estimated_params: 2048,
            quantization_buckets: Vec::new(),
            section_attributes: BTreeMap::new(),
            metadata: Vec::new(),
          },
          crate::arch::ComponentSummary {
            section_index: Some(6),
            model_type: Some("tf_lite_vision_encoder".to_owned()),
            role: crate::arch::ComponentRole::VisionEncoder,
            backend_constraint: None,
            signatures: vec!["vision_768".to_owned()],
            weight_bytes: 2048,
            estimated_params: 512,
            quantization_buckets: Vec::new(),
            section_attributes: BTreeMap::new(),
            metadata: Vec::new(),
          },
        ],
        edges: vec![crate::arch::PipelineEdge {
          from_component: "tf_lite_embedder (#4)".to_owned(),
          to_component: "tf_lite_prefill_decode (#3)".to_owned(),
          from_port: "embeddings".to_owned(),
          to_port: "embeddings".to_owned(),
          dtype: "FLOAT32".to_owned(),
          shape: vec![1, 1, 2048],
        }],
      },
      language_model: Some(crate::arch::LanguageModelArch {
        section_index: Some(3),
        canonical_signature: "decode".to_owned(),
        canonical_subgraph: 0,
        dimensions: crate::arch::ModelDimensions {
          vocab_size: Some(248_320),
          hidden_size: Some(2048),
          num_layers: 2,
          max_context_length: Some(262_144),
          attention_heads: vec![16],
          kv_heads: vec![2],
          head_dims: vec![128, 256],
          intermediate_sizes: vec![512],
          tie_word_embeddings_detected: None,
        },
        residual_stream: crate::arch::ResidualStreamInfo {
          kind: ResidualStreamKind::MultiStreamHyperConnection,
          num_streams: 4,
          stream_shape: vec![1, 4, 2048],
          bottleneck_dim: Some(256),
          uses_stream_write_scaling: true,
        },
        attention_mask: None,
        stem: Some(crate::arch::StemInfo {
          embedding_source: crate::arch::EmbeddingSource::ExternalEmbedder,
          embedding_shape: Some(vec![1, 1, 2048]),
          embedding_quant: None,
          op_range: (0, 10),
        }),
        layer_schedule: vec![
          crate::arch::LayerScheduleRun {
            count: 1,
            pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
            start_layer: 0,
            end_layer_inclusive: 0,
          },
          crate::arch::LayerScheduleRun {
            count: 1,
            pattern_tag: "QSA(Gated)+MoE+Shared".to_owned(),
            start_layer: 1,
            end_layer_inclusive: 1,
          },
        ],
        layers: vec![
          TransformerLayerArch {
            layer_index: 0,
            op_range: (10, 40),
            pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
            mixer: MixerBlock {
              kind: MixerKind::GatedDeltaNet,
              op_range: (10, 25),
              num_heads: Some(32),
              num_kv_heads: None,
              head_dim: Some(128),
              qk_norm: false,
              v_norm: false,
              output_gate: true,
              attention_scale: None,
              norms: Vec::new(),
              rope: None,
              kv_cache: None,
              sparse_indexer: None,
              gated_delta: Some(crate::arch::GatedDeltaInfo {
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
            ffn: None,
            post_layer_injections: vec![crate::arch::InterLayerBlock {
              kind: InterLayerKind::PleInjection,
              op_range: (40, 55),
              ple_input_shape: Some(vec![1, 1, 1, 2048]),
              conv_steps: 3,
              conv_kernel: Some(4),
              state_names: vec!["kv_cache_ple_c_1_0".to_owned()],
              composite_ops: Vec::new(),
              weight_bytes: 512,
              estimated_params: 128,
            }],
            weight_bytes: 1024,
            estimated_params: 256,
            weight_quant_schemes: Vec::new(),
          },
          TransformerLayerArch {
            layer_index: 1,
            op_range: (55, 85),
            pattern_tag: "QSA(Gated)+MoE+Shared".to_owned(),
            mixer: MixerBlock {
              kind: MixerKind::SparseAttention,
              op_range: (55, 70),
              num_heads: Some(16),
              num_kv_heads: Some(2),
              head_dim: Some(256),
              qk_norm: true,
              v_norm: false,
              output_gate: true,
              attention_scale: None,
              norms: Vec::new(),
              rope: None,
              kv_cache: None,
              sparse_indexer: None,
              gated_delta: None,
              projections: Vec::new(),
              composite_ops: Vec::new(),
            },
            ffn: None,
            post_layer_injections: Vec::new(),
            weight_bytes: 1024,
            estimated_params: 256,
            weight_quant_schemes: Vec::new(),
          },
        ],
        head: Some(crate::arch::LmHeadInfo {
          op_range: (85, 90),
          final_norm: None,
          lm_head_shape: Some(vec![248_320, 2048]),
          lm_head_quant: Some("INT8 per_channel".to_owned()),
          vocab_size: Some(248_320),
          uses_hyper_connection_collapse: true,
        }),
        special_operators: Vec::new(),
      }),
      vision_encoder: None,
      per_layer_embedder: None,
      unselected_variants: Vec::new(),
      quantization_summary: crate::arch::QuantizationSummary::default(),
      memory_estimate: None,
      config_reconciliation: None,
    };

    let dot = architecture_to_dot(&report);
    assert!(dot.starts_with("digraph litertlm_arch {"));
    assert!(dot.contains("subgraph cluster_pipeline"));
    assert!(dot.contains("comp_0 -> comp_1"));
    assert!(dot.contains("subgraph cluster_lm"));
    assert!(dot.contains("lm_stem -> lm_stream;"));
    assert!(dot.contains("Multi-Stream Residual Highway"));
    assert!(dot.contains("lm_stream -> lm_run_0;"));
    assert!(dot.contains("lm_inj_0_0"));
    assert!(dot.contains("Post-L0 PleInjection"));
    assert!(dot.contains("lm_inj_0_0 -> lm_run_1;"));
    assert!(dot.contains("lm_run_1 -> lm_head;"));
    assert!(dot.trim_end().ends_with('}'));
  }

  #[test]
  fn formats_unselected_variants_and_backend_annotated_backbone_heading() {
    let report = ArchitectureReport {
      format_version: crate::container::FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 4096,
      llm_metadata: None,
      tokenizer: None,
      pipeline: crate::arch::SystemPipeline {
        components: vec![crate::arch::ComponentSummary {
          section_index: Some(3),
          model_type: Some("tf_lite_prefill_decode".to_owned()),
          role: crate::arch::ComponentRole::LanguageModel,
          backend_constraint: Some("npu".to_owned()),
          signatures: vec!["decode".to_owned()],
          weight_bytes: 2048,
          estimated_params: 1024,
          quantization_buckets: Vec::new(),
          section_attributes: BTreeMap::new(),
          metadata: Vec::new(),
        }],
        edges: Vec::new(),
      },
      unselected_variants: vec![crate::arch::UnselectedComponentVariant {
        role: crate::arch::ComponentRole::LanguageModel,
        section_index: Some(2),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
      }],
      language_model: Some(crate::arch::LanguageModelArch {
        section_index: Some(3),
        canonical_signature: "decode".to_owned(),
        canonical_subgraph: 0,
        dimensions: crate::arch::ModelDimensions {
          num_layers: 2,
          hidden_size: Some(256),
          ..Default::default()
        },
        residual_stream: crate::arch::ResidualStreamInfo {
          kind: crate::arch::ResidualStreamKind::Standard,
          num_streams: 1,
          stream_shape: vec![1, 1, 256],
          bottleneck_dim: None,
          uses_stream_write_scaling: false,
        },
        attention_mask: None,
        stem: None,
        layer_schedule: Vec::new(),
        layers: Vec::new(),
        head: None,
        special_operators: Vec::new(),
      }),
      vision_encoder: None,
      per_layer_embedder: None,
      quantization_summary: crate::arch::QuantizationSummary::default(),
      memory_estimate: Some(MemoryFootprintEstimate {
        weights_total_bytes: 2 * 1024 * 1024,
        component_weights: vec![crate::arch::ComponentMemoryEntry {
          section_index: Some(3),
          model_type: Some("tf_lite_prefill_decode".to_owned()),
          role: crate::arch::ComponentRole::LanguageModel,
          backend_constraint: Some("npu".to_owned()),
          weight_bytes: 2 * 1024 * 1024,
        }],
        state_summary: Some(crate::arch::StateMemorySummary {
          global_kv_buffers: 2,
          global_kv_bytes_per_token: 1024,
          swa_kv_buffers: 2,
          swa_fixed_cap_bytes: 512 * 1024,
          kv_shared_layers: 4,
          recurrent_state_buffers: 1,
          recurrent_state_bytes: 256 * 1024,
          other_state_buffers: 0,
          other_state_constant_bytes: 0,
          other_state_bytes_per_token: 0,
          state_dtypes: vec!["FLOAT16".to_owned()],
        }),
        context_estimates: vec![
          crate::arch::ContextMemoryPoint {
            context_length: 4096,
            labels: vec!["default_ctx".to_owned()],
            global_kv_bytes: 4 * 1024 * 1024,
            swa_kv_bytes: 512 * 1024,
            recurrent_state_bytes: 256 * 1024,
            other_state_bytes: 0,
            total_state_bytes: 4 * 1024 * 1024 + 768 * 1024,
            total_estimated_bytes: 6 * 1024 * 1024 + 768 * 1024 + 128 * 1024,
          },
          crate::arch::ContextMemoryPoint {
            context_length: 32_768,
            labels: vec!["max_ctx".to_owned()],
            global_kv_bytes: 32 * 1024 * 1024,
            swa_kv_bytes: 512 * 1024,
            recurrent_state_bytes: 256 * 1024,
            other_state_bytes: 0,
            total_state_bytes: 32 * 1024 * 1024 + 768 * 1024,
            total_estimated_bytes: 34 * 1024 * 1024 + 768 * 1024 + 128 * 1024,
          },
        ],
        decode_activation_peak: Some(crate::arch::ActivationPeakEstimate {
          subgraph_index: 0,
          signature: "decode".to_owned(),
          peak_bytes: 128 * 1024,
          peak_live_tensors: 4,
          peak_op_index: Some(12),
          peak_op_name: Some("FULLY_CONNECTED".to_owned()),
          largest_tensor_name: Some("logits".to_owned()),
          largest_tensor_shape: vec![1, 1, 16_384],
          largest_tensor_dtype: Some("FLOAT32".to_owned()),
          largest_tensor_bytes: 64 * 1024,
          dynamic_tensors_skipped: 0,
        }),
      }),
      config_reconciliation: None,
    };

    let txt = format_architecture_report(&report, &ArchSummaryOptions::default());
    assert!(txt.contains("Unselected Variants (use --section <N> or --backend <B> to inspect):"));
    assert!(txt.contains("#2    tf_lite_prefill_decode     LanguageModel      backend=gpu"));
    assert!(txt.contains(
      "Language Model Backbone (Section #3 | backend=npu | sig='decode' -> sg#0, 2 layers):"
    ));
    assert!(txt.contains("Static On-Device Memory Footprint Estimate"));
    assert!(txt.contains("Global KV: 2 bufs (1.0 KiB/tok)"));
    assert!(txt.contains("SWA Ring (fixed-cap): 2 bufs (512.0 KiB)"));
    assert!(txt.contains("KV-Shared: 4 layers (0 B extra)"));
    assert!(txt.contains("Recurrent/GDN (constant): 1 bufs (256.0 KiB)"));
    assert!(
      txt.contains("Decode Activation Peak (sig='decode' -> sg#0, top-level liveness): 128.0 KiB")
    );
    assert!(txt.contains("4K (4096)"));
    assert!(txt.contains("32K (32768)"));

    let json_val: serde_json::Value = serde_json::to_value(&report).expect("arch json");
    assert_eq!(
      json_val["unselected_variants"].as_array().map(Vec::len),
      Some(1)
    );
    assert_eq!(json_val["unselected_variants"][0]["section_index"], 2);
    assert_eq!(
      json_val["unselected_variants"][0]["backend_constraint"],
      "gpu"
    );
  }
}
