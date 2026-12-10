mod arch_text;
mod dot;
mod html;
mod summary;

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::container::MetadataValue;
use crate::dag::{ModelMetadataEntry, ModelMetadataValue, SmallConstantValue};
use crate::proto::{
  LegacyToolCallInfo, MultimodalPreprocessorInfo, PromptTemplatesInfo, SamplerParamsInfo, TokenSpec,
};
use crate::tokenizer::{TokenizerFormat, TokenizerInfo};

pub use arch_text::format_architecture_report;
pub use dot::{architecture_to_dot, resolve_subgraph_index, to_dot};
pub use html::{
  HtmlExplorerOptions, ModelExplorerCollection, ModelExplorerEdge, ModelExplorerGraph,
  ModelExplorerKeyValue, ModelExplorerNode, ModelExplorerTensorMeta, export_model_explorer_json,
  render_architecture_html,
};
pub use summary::{
  format_model_summary, format_model_summary_with_options, format_summary,
  format_summary_with_options,
};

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

pub(super) fn format_token_spec_resolved(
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

pub(super) fn format_tokenizer_block(
  out: &mut String,
  tok: &TokenizerInfo,
  embedding_vocab: Option<usize>,
) {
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

pub(super) fn format_sampler_params(sp: &SamplerParamsInfo) -> String {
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

pub(super) fn format_prompt_templates_block(
  out: &mut String,
  indent: &str,
  pt: &PromptTemplatesInfo,
) {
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

pub(super) fn format_legacy_tool_call_line(
  out: &mut String,
  indent: &str,
  ltc: &LegacyToolCallInfo,
) {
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

pub(super) fn format_multimodal_block(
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

pub(super) fn format_extra_attrs(attrs: &BTreeMap<String, MetadataValue>) -> String {
  attrs
    .iter()
    .map(|(k, v)| format!("{k}={v}"))
    .collect::<Vec<_>>()
    .join(", ")
}

pub(super) fn format_model_metadata_entry(entry: &ModelMetadataEntry) -> String {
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

pub(super) fn format_small_const(val: &SmallConstantValue) -> String {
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

pub(super) fn opt_usize_str(v: Option<usize>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

pub(super) fn opt_i64_str(v: Option<i64>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

pub(super) fn opt_i32_str(v: Option<i32>) -> String {
  v.map_or_else(|| "-".to_owned(), |n| n.to_string())
}

pub(super) fn opt_shape_str(v: Option<&[i32]>) -> String {
  v.map_or_else(|| "-".to_owned(), |s| format!("{s:?}"))
}

#[cfg(test)]
mod tests;
