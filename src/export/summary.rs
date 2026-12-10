use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::container::Sha256CheckStatus;
use crate::dag::{ContainerDag, ModelDag, SubgraphCallKind, SubgraphDag, TensorRole};

use super::{
  SummaryOptions, format_bytes, format_extra_attrs, format_legacy_tool_call_line,
  format_model_metadata_entry, format_multimodal_block, format_prompt_templates_block,
  format_sampler_params, format_token_spec_resolved, format_tokenizer_block,
};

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
