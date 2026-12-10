use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::arch::{
  ArchitectureReport, FfnBlock, FfnKind, MemoryFootprintEstimate, MixerBlock, MixerKind,
  NormPlacement, TransformerLayerArch,
};
use crate::hf_config::ReconciliationStatus;

use super::{
  ArchSummaryOptions, format_bytes, format_extra_attrs, format_legacy_tool_call_line,
  format_model_metadata_entry, format_multimodal_block, format_params,
  format_prompt_templates_block, format_sampler_params, format_token_spec_resolved,
  format_tokenizer_block, opt_i32_str, opt_i64_str, opt_shape_str, opt_usize_str,
};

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

  // Audio Encoder
  if let Some(aud) = &report.audio_encoder {
    let backend_suffix = aud
      .section_index
      .and_then(|sec| component_backend(&report.pipeline.components, sec))
      .map_or_else(String::new, |b| format!(" | backend={b}"));
    let _ = writeln!(
      &mut out,
      "\nAudio Encoder (Section #{}{backend_suffix} | {:?} | sig='{}' -> sg#{}):",
      aud.section_index.unwrap_or(0),
      aud.kind,
      aud.canonical_signature,
      aud.canonical_subgraph,
    );
    let _ = writeln!(
      &mut out,
      "  layers={} | hidden={} | heads={} | head_dim={} | ffn={} | conv_kernel={} | subsampling_convs={} | norm={} | rel_or_rope={}",
      aud.num_layers,
      opt_usize_str(aud.hidden_size),
      opt_usize_str(aud.num_heads),
      opt_usize_str(aud.head_dim),
      opt_usize_str(aud.ffn_dim),
      opt_usize_str(aud.conv_kernel_size),
      aud.subsampling_conv_layers,
      aud
        .norm_kind
        .map_or_else(|| "-".to_owned(), |n| format!("{n:?}")),
      aud.has_relative_or_rotary_pos,
    );
    let _ = writeln!(
      &mut out,
      "  weights={} | est_params={} | out={} | frontend_sec={} | adapter_sec={} adapter_out={}",
      format_bytes(aud.weight_bytes),
      format_params(aud.estimated_params),
      opt_shape_str(aud.output_shape.as_deref()),
      opt_usize_str(aud.frontend_section_index),
      opt_usize_str(aud.adapter_section_index),
      opt_shape_str(aud.adapter_output_shape.as_deref()),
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

  // MTP Speculative Drafter
  if let Some(mtp) = &report.mtp_drafter {
    let backend_suffix = mtp
      .section_index
      .and_then(|sec| component_backend(&report.pipeline.components, sec))
      .map_or_else(String::new, |b| format!(" | backend={b}"));
    let _ = writeln!(
      &mut out,
      "\nMTP Speculative Drafter (Section #{}{backend_suffix} | sig='{}' -> sg#{}):",
      mtp.section_index.unwrap_or(0),
      mtp.canonical_signature,
      mtp.canonical_subgraph,
    );
    let _ = writeln!(
      &mut out,
      "  layers={} | hidden={} | vocab={} | fusion_projs={} | has_head={} | weights={} | est_params={}",
      mtp.num_layers,
      opt_usize_str(mtp.hidden_size),
      opt_usize_str(mtp.vocab_size),
      mtp.fusion_projections.len(),
      mtp.head.is_some(),
      format_bytes(mtp.weight_bytes),
      format_params(mtp.estimated_params),
    );
    for proj in &mtp.fusion_projections {
      let _ = writeln!(
        &mut out,
        "  fusion {}: shape={:?} quant={} ({})",
        proj.role,
        proj.weight_shape,
        proj.quant,
        format_bytes(proj.weight_bytes),
      );
    }
    for layer in &mtp.layers {
      write_layer_detail_line(&mut out, layer);
    }
  }

  // Multimodal Adapters (VisionAdapter / AudioAdapter)
  if !report.adapters.is_empty() {
    let _ = writeln!(&mut out, "\nMultimodal Adapters:");
    for adp in &report.adapters {
      let backend_suffix = adp
        .section_index
        .and_then(|sec| component_backend(&report.pipeline.components, sec))
        .map_or_else(String::new, |b| format!(" | backend={b}"));
      let _ = writeln!(
        &mut out,
        "  {:?} (Section #{}{backend_suffix} | sig='{}'): {} -> {} | dims={}->{} | act={} | pooling=[{}] | norms={} | projs={} | weights={} | est_params={}",
        adp.role,
        adp.section_index.unwrap_or(0),
        adp.canonical_signature,
        opt_shape_str(adp.input_shape.as_deref()),
        opt_shape_str(adp.output_shape.as_deref()),
        opt_usize_str(adp.input_dim),
        opt_usize_str(adp.output_dim),
        adp.activation.as_deref().unwrap_or("-"),
        adp.pooling_ops.join(", "),
        adp.norms.len(),
        adp.projections.len(),
        format_bytes(adp.weight_bytes),
        format_params(adp.estimated_params),
      );
      for proj in &adp.projections {
        let _ = writeln!(
          &mut out,
          "    {}: shape={:?} quant={} ({})",
          proj.role,
          proj.weight_shape,
          proj.quant,
          format_bytes(proj.weight_bytes),
        );
      }
    }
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

pub(super) fn format_mixer_short(m: &MixerBlock) -> String {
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

pub(super) fn format_ffn_short(f: &FfnBlock) -> String {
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
