use std::fs::{self, File};
use std::io::{self, BufWriter, Read as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use parse_litertlm::arch::{
  ArchOptions, analyze_architecture, analyze_architecture_with_options, analyze_standalone_model,
};
use parse_litertlm::diff::{DiffInput, DiffOptions, diff_models, format_diff_report};
use parse_litertlm::export::{
  self, ArchSummaryOptions, DotOptions, HtmlExplorerOptions, SubgraphSelector, SummaryOptions,
};
use parse_litertlm::hf_config::{load_hf_config, reconcile_config};
use parse_litertlm::{
  ParseError, ParseOptions, Sha256CheckStatus, parse_litertlm_file, parse_tflite_file,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DotLevel {
  Op,
  Arch,
}

#[derive(Debug, Parser)]
#[command(
  name = "parse-litertlm",
  version,
  about = "Zero-copy Rust parser and hierarchical DAG extractor for .litertlm (and .tflite) models"
)]
struct Cli {
  #[command(subcommand)]
  command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
  /// Print a concise terminal summary of container sections, metadata, signatures, subgraphs, and op stats.
  Inspect {
    /// Path to a .litertlm (or standalone .tflite) file.
    file: PathBuf,
    /// Only inspect the TFLiteModel at this container section index.
    #[arg(long)]
    section: Option<usize>,
    /// Verify recorded SHA-256 digests across all container sections (reads full section bytes).
    #[arg(long)]
    verify_sha256: bool,
    /// List every composite decomposition subgraph and every individual call edge.
    #[arg(long)]
    all_subgraphs: bool,
    /// Print the full Jinja chat template from LlmMetadataProto.
    #[arg(long)]
    show_template: bool,
  },

  /// Export the complete lossless 3-layer hierarchical DAG as JSON.
  Dag {
    /// Path to a .litertlm (or standalone .tflite) file.
    file: PathBuf,
    /// Write JSON to this file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Emit compact single-line JSON instead of pretty-printed JSON.
    #[arg(long)]
    compact: bool,
    /// Only parse the TFLiteModel at this container section index.
    #[arg(long)]
    section: Option<usize>,
    /// Include full per-channel quantization scale/zero_point arrays in JSON output.
    #[arg(long)]
    include_quant_values: bool,
    /// Verify recorded SHA-256 digests across all container sections.
    #[arg(long)]
    verify_sha256: bool,
  },

  /// Recover high-level neural architecture (system pipeline, layers, quant, optional HF config reconciliation).
  Arch {
    /// Path to a .litertlm (or standalone .tflite) file.
    file: PathBuf,
    /// Only analyze the TFLiteModel at this container section index.
    #[arg(long)]
    section: Option<usize>,
    /// Select TFLiteModel variants matching this backend constraint (e.g. gpu, npu, cpu).
    #[arg(long)]
    backend: Option<String>,
    /// Optional local HuggingFace config.json file or model repo directory for cross-verification.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Emit structured ArchitectureReport JSON instead of human-readable terminal text.
    #[arg(long)]
    json: bool,
    /// Emit compact single-line JSON (implies --json).
    #[arg(long)]
    compact: bool,
    /// Write output to this file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Write a zero-dependency single-file interactive HTML architecture explorer to this path.
    #[arg(long)]
    html: Option<PathBuf>,
    /// Write a Google AI Edge Model Explorer compatible hierarchical JSON graph to this path.
    #[arg(long)]
    model_explorer_json: Option<PathBuf>,
    /// List every individual Transformer layer row in terminal output.
    #[arg(long)]
    all_layers: bool,
  },

  /// Export a subgraph or high-level architecture diagram as Graphviz DOT.
  Dot {
    /// Path to a .litertlm (or standalone .tflite) file.
    file: PathBuf,
    /// Write DOT graph to this file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Graph abstraction level: op-level DAG (default) or high-level architecture blocks.
    #[arg(long, value_enum, default_value_t = DotLevel::Op)]
    level: DotLevel,
    /// Select a specific TFLiteModel section index (defaults to the first TFLiteModel section).
    #[arg(long)]
    section: Option<usize>,
    /// Subgraph index, subgraph name, or SignatureDef key (defaults to subgraph 0, or canonical decode with --layer).
    #[arg(long)]
    subgraph: Option<String>,
    /// Slice op-level DOT directly to recovered Transformer layer N on the canonical decode subgraph.
    #[arg(long)]
    layer: Option<usize>,
    /// Expand STABLEHLO_COMPOSITE and control-flow target subgraphs into nested clusters.
    #[arg(long)]
    expand_composites: bool,
    /// Render constant weight tensors as separate nodes instead of folding into operator labels.
    #[arg(long)]
    include_weights: bool,
    /// Restrict root subgraph operators to half-open range START..END (e.g. 0..64).
    #[arg(long)]
    op_range: Option<String>,
  },

  /// Compare two .litertlm (or standalone .tflite) models across components, quantization, ops, architecture, and metadata.
  Diff {
    /// Baseline model path (side A).
    file_a: PathBuf,
    /// Target model path (side B).
    file_b: PathBuf,
    /// Restrict side A to a specific TFLiteModel section index (.litertlm only).
    #[arg(long)]
    section_a: Option<usize>,
    /// Restrict side B to a specific TFLiteModel section index (.litertlm only).
    #[arg(long)]
    section_b: Option<usize>,
    /// Select side A variants matching this backend constraint (e.g. gpu, npu, cpu).
    #[arg(long)]
    backend_a: Option<String>,
    /// Select side B variants matching this backend constraint (e.g. gpu, npu, cpu).
    #[arg(long)]
    backend_b: Option<String>,
    /// Emit structured ModelDiffReport JSON instead of human-readable terminal text.
    #[arg(long)]
    json: bool,
    /// Emit compact single-line JSON (implies --json).
    #[arg(long)]
    compact: bool,
    /// Write output to this file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Exit with code 2 when any difference is detected (useful for CI regression gates).
    #[arg(long)]
    fail_on_change: bool,
  },
}

fn main() -> ExitCode {
  let cli = Cli::parse();
  match run(cli) {
    Ok(code) => code,
    Err(err) => {
      eprintln!("error: {err}");
      ExitCode::FAILURE
    }
  }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
  match cli.command {
    Command::Inspect {
      file,
      section,
      verify_sha256,
      all_subgraphs,
      show_template,
    } => {
      let opts = ParseOptions {
        include_quant_arrays: false,
        verify_sha256,
        section_filter: section,
      };
      let summary_opts = SummaryOptions {
        show_all_subgraphs: all_subgraphs,
        show_template,
      };
      if detect_standalone_tflite(&file)? {
        let model = parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?;
        print!(
          "{}",
          export::format_model_summary_with_options(&model, &summary_opts)
        );
        return Ok(ExitCode::SUCCESS);
      }

      let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
      print!(
        "{}",
        export::format_summary_with_options(&dag, &summary_opts)
      );
      if has_sha256_mismatch(dag.sha256_checks.as_deref()) {
        return Ok(ExitCode::from(2));
      }
      Ok(ExitCode::SUCCESS)
    }

    Command::Dag {
      file,
      output,
      compact,
      section,
      include_quant_values,
      verify_sha256,
    } => {
      let opts = ParseOptions {
        include_quant_arrays: include_quant_values,
        verify_sha256,
        section_filter: section,
      };
      let has_mismatch = if detect_standalone_tflite(&file)? {
        let model = parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?;
        write_json_output(output.as_deref(), &model, compact)?;
        false
      } else {
        let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
        let mismatch = has_sha256_mismatch(dag.sha256_checks.as_deref());
        write_json_output(output.as_deref(), &dag, compact)?;
        mismatch
      };
      if has_mismatch {
        return Ok(ExitCode::from(2));
      }
      Ok(ExitCode::SUCCESS)
    }

    Command::Arch {
      file,
      section,
      backend,
      config,
      json,
      compact,
      output,
      html,
      model_explorer_json,
      all_layers,
    } => {
      let (mut report, active_models_owned): (
        parse_litertlm::ArchitectureReport,
        Vec<parse_litertlm::ModelDag>,
      ) = if detect_standalone_tflite(&file)? {
        if section.is_some() || backend.is_some() {
          return Err(
            "--section and --backend are only supported for .litertlm containers".to_owned(),
          );
        }
        let model =
          parse_tflite_file(&file, &ParseOptions::default()).map_err(|e| e.to_string())?;
        let report = analyze_standalone_model(&model);
        (report, vec![model])
      } else {
        let opts = ParseOptions {
          section_filter: section,
          ..ParseOptions::default()
        };
        let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
        let arch_opts = ArchOptions {
          section_index: section,
          backend,
        };
        let report =
          analyze_architecture_with_options(&dag, &arch_opts).map_err(|e| e.to_string())?;
        let selected_sections: std::collections::HashSet<Option<usize>> = report
          .pipeline
          .components
          .iter()
          .map(|c| c.section_index)
          .collect();
        let active_models = dag
          .models
          .into_iter()
          .filter(|m| selected_sections.contains(&m.section_index))
          .collect();
        (report, active_models)
      };

      if let Some(cfg_path) = config.as_deref() {
        let hf_cfg = load_hf_config(cfg_path).map_err(|e| e.to_string())?;
        report.config_reconciliation = Some(reconcile_config(&report, &hf_cfg));
      }

      let model_refs: Vec<&parse_litertlm::ModelDag> = active_models_owned.iter().collect();
      let title_hint = file.file_name().map(|s| s.to_string_lossy().into_owned());

      if let Some(html_path) = html.as_deref() {
        let html_doc = export::render_architecture_html(
          &report,
          &model_refs,
          &HtmlExplorerOptions {
            title: title_hint.clone(),
            ..HtmlExplorerOptions::default()
          },
        )
        .map_err(|e| e.to_string())?;
        write_output(Some(html_path), &html_doc)?;
      }

      if let Some(me_path) = model_explorer_json.as_deref() {
        let collection =
          export::export_model_explorer_json(&report, &model_refs, title_hint.as_deref());
        write_json_output(Some(me_path), &collection, compact)?;
      }

      let has_artifact_flag = html.is_some() || model_explorer_json.is_some();
      if json || compact {
        write_json_output(output.as_deref(), &report, compact)?;
      } else if !has_artifact_flag || output.is_some() {
        let rendered = export::format_architecture_report(
          &report,
          &ArchSummaryOptions {
            show_all_layers: all_layers,
          },
        );
        write_output(output.as_deref(), &rendered)?;
      }
      Ok(ExitCode::SUCCESS)
    }

    Command::Dot {
      file,
      output,
      level,
      section,
      subgraph,
      layer,
      expand_composites,
      include_weights,
      op_range,
    } => {
      if level == DotLevel::Arch {
        if layer.is_some() || op_range.is_some() {
          return Err("--level arch cannot be combined with --layer or --op-range".to_owned());
        }
        let opts = ParseOptions {
          section_filter: section,
          ..ParseOptions::default()
        };
        let report = if detect_standalone_tflite(&file)? {
          let model = parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?;
          analyze_standalone_model(&model)
        } else {
          let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
          let arch_opts = ArchOptions {
            section_index: section,
            backend: None,
          };
          analyze_architecture_with_options(&dag, &arch_opts).map_err(|e| e.to_string())?
        };
        let dot = export::architecture_to_dot(&report);
        write_output(output.as_deref(), &dot)?;
        return Ok(ExitCode::SUCCESS);
      }

      if layer.is_some() && op_range.is_some() {
        return Err("--layer and --op-range are mutually exclusive".to_owned());
      }

      let parsed_range = op_range.as_deref().map(parse_op_range).transpose()?;
      let mut selector = subgraph.map(parse_subgraph_selector);
      let opts = ParseOptions {
        section_filter: section,
        ..ParseOptions::default()
      };

      let (model, resolved_range) = if detect_standalone_tflite(&file)? {
        let model = parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?;
        let range = if let Some(layer_idx) = layer {
          let report = analyze_standalone_model(&model);
          let (sg_idx, r) = resolve_layer_range(&report, layer_idx)?;
          if selector.is_none() {
            selector = Some(SubgraphSelector::Index(sg_idx));
          }
          Some(r)
        } else {
          parsed_range
        };
        (model, range)
      } else {
        let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
        let (target_section, range) = if let Some(layer_idx) = layer {
          let report = analyze_architecture(&dag);
          let (sg_idx, r) = resolve_layer_range(&report, layer_idx)?;
          if selector.is_none() {
            selector = Some(SubgraphSelector::Index(sg_idx));
          }
          let lm_sec = report.language_model.and_then(|lm| lm.section_index);
          (lm_sec, Some(r))
        } else {
          (section, parsed_range)
        };
        let model = if let Some(sec) = target_section {
          dag
            .models
            .into_iter()
            .find(|m| m.section_index == Some(sec))
            .ok_or_else(|| format!("TFLiteModel section #{sec} not found"))?
        } else {
          dag
            .models
            .into_iter()
            .next()
            .ok_or_else(|| "container does not contain any TFLiteModel section".to_owned())?
        };
        (model, range)
      };

      let dot_opts = DotOptions {
        subgraph: selector,
        expand_composites,
        include_weights,
        op_range: resolved_range,
      };
      let dot = export::to_dot(&model, &dot_opts).map_err(|e| e.to_string())?;
      write_output(output.as_deref(), &dot)?;
      Ok(ExitCode::SUCCESS)
    }

    Command::Diff {
      file_a,
      file_b,
      section_a,
      section_b,
      backend_a,
      backend_b,
      json,
      compact,
      output,
      fail_on_change,
    } => {
      let parsed_a = load_diff_target(&file_a, section_a, backend_a.as_deref(), "a")?;
      let parsed_b = load_diff_target(&file_b, section_b, backend_b.as_deref(), "b")?;
      let diff_opts = DiffOptions {
        label_a: Some(format_diff_label(&file_a, section_a, backend_a.as_deref())),
        label_b: Some(format_diff_label(&file_b, section_b, backend_b.as_deref())),
        section_a,
        section_b,
        backend_a,
        backend_b,
      };
      let report = diff_models(parsed_a.as_input(), parsed_b.as_input(), &diff_opts)
        .map_err(|e| e.to_string())?;

      if json || compact {
        write_json_output(output.as_deref(), &report, compact)?;
      } else {
        let rendered = format_diff_report(&report);
        write_output(output.as_deref(), &rendered)?;
      }

      Ok(diff_exit_code(fail_on_change, report.has_changes))
    }
  }
}

fn diff_exit_code(fail_on_change: bool, has_changes: bool) -> ExitCode {
  if fail_on_change && has_changes {
    ExitCode::from(2)
  } else {
    ExitCode::SUCCESS
  }
}

enum LoadedDiffTarget {
  Container(Box<parse_litertlm::ContainerDag>),
  Standalone(Box<parse_litertlm::ModelDag>),
}

impl LoadedDiffTarget {
  fn as_input(&self) -> DiffInput<'_> {
    match self {
      Self::Container(dag) => DiffInput::Container(dag),
      Self::Standalone(model) => DiffInput::Standalone(model),
    }
  }
}

fn load_diff_target(
  path: &Path,
  section: Option<usize>,
  backend: Option<&str>,
  side: &str,
) -> Result<LoadedDiffTarget, String> {
  if detect_standalone_tflite(path)? {
    if section.is_some() || backend.is_some() {
      return Err(format!(
        "--section-{side} and --backend-{side} are only supported for .litertlm containers"
      ));
    }
    let model = parse_tflite_file(path, &ParseOptions::default()).map_err(|e| e.to_string())?;
    Ok(LoadedDiffTarget::Standalone(Box::new(model)))
  } else {
    let opts = ParseOptions {
      section_filter: section,
      ..ParseOptions::default()
    };
    let dag = parse_litertlm_file(path, &opts).map_err(|e| e.to_string())?;
    Ok(LoadedDiffTarget::Container(Box::new(dag)))
  }
}

fn format_diff_label(path: &Path, section: Option<usize>, backend: Option<&str>) -> String {
  let mut suffixes = Vec::new();
  if let Some(sec) = section {
    suffixes.push(format!("sec#{sec}"));
  }
  if let Some(b) = backend {
    suffixes.push(format!("backend={b}"));
  }
  if suffixes.is_empty() {
    path.display().to_string()
  } else {
    format!("{} [{}]", path.display(), suffixes.join(", "))
  }
}

fn detect_standalone_tflite(path: &Path) -> Result<bool, String> {
  let mut file = File::open(path).map_err(|source| {
    ParseError::Io {
      path: path.to_path_buf(),
      source,
    }
    .to_string()
  })?;
  let mut head = [0u8; 8];
  let n = file.read(&mut head).map_err(|source| {
    ParseError::Io {
      path: path.to_path_buf(),
      source,
    }
    .to_string()
  })?;
  Ok(n >= 8 && parse_litertlm::is_standalone_tflite(&head[..n]))
}

#[derive(Debug)]
enum JsonWriteError {
  Serialize(serde_json::Error),
  Io(io::Error),
}

impl From<serde_json::Error> for JsonWriteError {
  fn from(err: serde_json::Error) -> Self {
    Self::Serialize(err)
  }
}

impl From<io::Error> for JsonWriteError {
  fn from(err: io::Error) -> Self {
    Self::Io(err)
  }
}

fn format_json_write_error(output: Option<&Path>, err: JsonWriteError) -> String {
  match err {
    JsonWriteError::Serialize(e) => format!("failed to serialize JSON: {e}"),
    JsonWriteError::Io(source) => match output {
      Some(path) => ParseError::Io {
        path: path.to_path_buf(),
        source,
      }
      .to_string(),
      None => format!("failed to write JSON to stdout: {source}"),
    },
  }
}

fn write_json_to<W: io::Write, T: serde::Serialize>(
  writer: &mut W,
  value: &T,
  compact: bool,
) -> Result<(), JsonWriteError> {
  if compact {
    serde_json::to_writer(&mut *writer, value)?;
  } else {
    serde_json::to_writer_pretty(&mut *writer, value)?;
  }
  writer.write_all(b"\n")?;
  writer.flush()?;
  Ok(())
}

fn write_json_output<T: serde::Serialize>(
  output: Option<&Path>,
  value: &T,
  compact: bool,
) -> Result<(), String> {
  const BUF_CAPACITY: usize = 64 * 1024;
  match output {
    Some(path) => {
      let file = File::create(path).map_err(|source| {
        ParseError::Io {
          path: path.to_path_buf(),
          source,
        }
        .to_string()
      })?;
      let mut writer = BufWriter::with_capacity(BUF_CAPACITY, file);
      write_json_to(&mut writer, value, compact)
        .map_err(|err| format_json_write_error(Some(path), err))
    }
    None => {
      let stdout = io::stdout();
      let mut writer = BufWriter::with_capacity(BUF_CAPACITY, stdout.lock());
      write_json_to(&mut writer, value, compact).map_err(|err| format_json_write_error(None, err))
    }
  }
}

fn write_output(output: Option<&Path>, content: &str) -> Result<(), String> {
  match output {
    Some(path) => fs::write(path, content).map_err(|source| {
      ParseError::Io {
        path: path.to_path_buf(),
        source,
      }
      .to_string()
    }),
    None => {
      print!("{content}");
      Ok(())
    }
  }
}

fn parse_subgraph_selector(raw: String) -> SubgraphSelector {
  if let Ok(idx) = raw.parse::<usize>() {
    SubgraphSelector::Index(idx)
  } else {
    SubgraphSelector::NameOrSignature(raw)
  }
}

fn resolve_layer_range(
  report: &parse_litertlm::ArchitectureReport,
  layer_idx: usize,
) -> Result<(usize, (usize, usize)), String> {
  let lm = report
    .language_model
    .as_ref()
    .ok_or_else(|| "no language model backbone recovered for --layer".to_owned())?;
  let layer = lm.layers.get(layer_idx).ok_or_else(|| {
    format!(
      "layer index {layer_idx} out of bounds (model has {} recovered layers)",
      lm.layers.len()
    )
  })?;
  Ok((lm.canonical_subgraph, layer.op_range))
}

fn has_sha256_mismatch(checks: Option<&[parse_litertlm::SectionSha256Check]>) -> bool {
  checks.is_some_and(|list| {
    list
      .iter()
      .any(|c| matches!(c.result, Sha256CheckStatus::Mismatch { .. }))
  })
}

fn parse_op_range(raw: &str) -> Result<(usize, usize), String> {
  let (start_str, end_str) = raw
    .split_once("..")
    .ok_or_else(|| format!("invalid --op-range '{raw}': expected START..END (e.g. 0..64)"))?;
  let start: usize = start_str
    .parse()
    .map_err(|_| format!("invalid --op-range start '{start_str}'"))?;
  let end: usize = end_str
    .parse()
    .map_err(|_| format!("invalid --op-range end '{end_str}'"))?;
  if start >= end {
    return Err(format!(
      "invalid --op-range '{raw}': start ({start}) must be less than end ({end})"
    ));
  }
  Ok((start, end))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn parses_cli_subcommands_and_op_ranges() {
    let cli = Cli::try_parse_from([
      "parse-litertlm",
      "dot",
      "model.litertlm",
      "--section",
      "3",
      "--subgraph",
      "decode",
      "--expand-composites",
      "--include-weights",
      "--op-range",
      "10..40",
    ])
    .expect("cli parse");

    match cli.command {
      Command::Dot {
        section,
        subgraph,
        expand_composites,
        include_weights,
        op_range,
        ..
      } => {
        assert_eq!(section, Some(3));
        assert_eq!(subgraph.as_deref(), Some("decode"));
        assert!(expand_composites);
        assert!(include_weights);
        assert_eq!(
          op_range
            .as_deref()
            .map(parse_op_range)
            .transpose()
            .expect("range"),
          Some((10, 40))
        );
      }
      other => panic!("unexpected command: {other:?}"),
    }

    assert!(parse_op_range("5..5").is_err());
    assert!(parse_op_range("bad").is_err());
    assert_eq!(
      parse_subgraph_selector("2".to_owned()),
      SubgraphSelector::Index(2)
    );
    assert_eq!(
      parse_subgraph_selector("prefill_128".to_owned()),
      SubgraphSelector::NameOrSignature("prefill_128".to_owned())
    );

    let arch_cli = Cli::try_parse_from([
      "parse-litertlm",
      "arch",
      "model.litertlm",
      "--section",
      "3",
      "--backend",
      "npu",
      "--config",
      "/tmp/hf-repo",
      "--html",
      "/tmp/explorer.html",
      "--model-explorer-json",
      "/tmp/me.json",
      "--json",
      "--compact",
    ])
    .expect("arch cli parse");
    match arch_cli.command {
      Command::Arch {
        section,
        backend,
        config,
        html,
        model_explorer_json,
        json,
        compact,
        ..
      } => {
        assert_eq!(section, Some(3));
        assert_eq!(backend.as_deref(), Some("npu"));
        assert_eq!(config.as_deref(), Some(Path::new("/tmp/hf-repo")));
        assert_eq!(html.as_deref(), Some(Path::new("/tmp/explorer.html")));
        assert_eq!(
          model_explorer_json.as_deref(),
          Some(Path::new("/tmp/me.json"))
        );
        assert!(json);
        assert!(compact);
      }
      other => panic!("unexpected command: {other:?}"),
    }

    let dot_arch =
      Cli::try_parse_from(["parse-litertlm", "dot", "model.litertlm", "--level", "arch"])
        .expect("dot arch parse");
    assert!(matches!(
      dot_arch.command,
      Command::Dot {
        level: DotLevel::Arch,
        ..
      }
    ));

    let dot_layer =
      Cli::try_parse_from(["parse-litertlm", "dot", "model.litertlm", "--layer", "3"])
        .expect("dot layer parse");
    assert!(matches!(
      dot_layer.command,
      Command::Dot { layer: Some(3), .. }
    ));

    let diff_cli = Cli::try_parse_from([
      "parse-litertlm",
      "diff",
      "a.litertlm",
      "b.litertlm",
      "--section-a",
      "3",
      "--backend-b",
      "npu",
      "--json",
      "--compact",
      "--fail-on-change",
    ])
    .expect("diff cli parse");
    match diff_cli.command {
      Command::Diff {
        file_a,
        file_b,
        section_a,
        section_b,
        backend_a,
        backend_b,
        json,
        compact,
        fail_on_change,
        ..
      } => {
        assert_eq!(file_a, Path::new("a.litertlm"));
        assert_eq!(file_b, Path::new("b.litertlm"));
        assert_eq!(section_a, Some(3));
        assert_eq!(section_b, None);
        assert_eq!(backend_a, None);
        assert_eq!(backend_b.as_deref(), Some("npu"));
        assert!(json);
        assert!(compact);
        assert!(fail_on_change);
      }
      other => panic!("unexpected command: {other:?}"),
    }

    let ok_check = parse_litertlm::SectionSha256Check {
      section_index: 0,
      data_type: parse_litertlm::SectionDataType::TFLiteModel,
      result: Sha256CheckStatus::Verified,
    };
    let bad_check = parse_litertlm::SectionSha256Check {
      section_index: 1,
      data_type: parse_litertlm::SectionDataType::TFLiteWeights,
      result: Sha256CheckStatus::Mismatch {
        expected: "abc".to_owned(),
        actual: "def".to_owned(),
      },
    };
    assert!(!has_sha256_mismatch(None));
    assert!(!has_sha256_mismatch(Some(std::slice::from_ref(&ok_check))));
    assert!(has_sha256_mismatch(Some(&[ok_check, bad_check])));

    let sample = serde_json::json!({"a": 1, "b": ["x", "y"]});
    let mut compact_buf = Vec::new();
    write_json_to(&mut compact_buf, &sample, true).expect("compact stream");
    let compact_str = String::from_utf8(compact_buf).expect("utf8");
    assert_eq!(compact_str, "{\"a\":1,\"b\":[\"x\",\"y\"]}\n");

    let mut pretty_buf = Vec::new();
    write_json_to(&mut pretty_buf, &sample, false).expect("pretty stream");
    let pretty_str = String::from_utf8(pretty_buf).expect("utf8");
    assert!(pretty_str.ends_with('\n'));
    assert!(pretty_str.contains('\n'));
    assert_eq!(
      serde_json::from_str::<serde_json::Value>(&pretty_str).expect("parse pretty"),
      sample
    );

    assert_eq!(diff_exit_code(false, false), ExitCode::SUCCESS);
    assert_eq!(diff_exit_code(false, true), ExitCode::SUCCESS);
    assert_eq!(diff_exit_code(true, false), ExitCode::SUCCESS);
    assert_eq!(diff_exit_code(true, true), ExitCode::from(2));
  }
}
