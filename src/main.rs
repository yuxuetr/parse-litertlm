use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use parse_litertlm::export::{self, DotOptions, SubgraphSelector, SummaryOptions};
use parse_litertlm::{
  ParseError, ParseOptions, Sha256CheckStatus, parse_litertlm_file, parse_tflite_file,
};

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

  /// Export a subgraph (with optional composite expansion and op slicing) as Graphviz DOT.
  Dot {
    /// Path to a .litertlm (or standalone .tflite) file.
    file: PathBuf,
    /// Write DOT graph to this file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Select a specific TFLiteModel section index (defaults to the first TFLiteModel section).
    #[arg(long)]
    section: Option<usize>,
    /// Subgraph index, subgraph name, or SignatureDef key (defaults to subgraph 0).
    #[arg(long)]
    subgraph: Option<String>,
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
      if let Some(checks) = &dag.sha256_checks
        && checks
          .iter()
          .any(|c| matches!(c.result, Sha256CheckStatus::Mismatch { .. }))
      {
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
      let json = if detect_standalone_tflite(&file)? {
        let model = parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?;
        serialize_json(&model, compact)?
      } else {
        let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
        serialize_json(&dag, compact)?
      };
      write_output(output.as_deref(), &json)?;
      Ok(ExitCode::SUCCESS)
    }

    Command::Dot {
      file,
      output,
      section,
      subgraph,
      expand_composites,
      include_weights,
      op_range,
    } => {
      let parsed_range = op_range.as_deref().map(parse_op_range).transpose()?;
      let selector = subgraph.map(parse_subgraph_selector);
      let opts = ParseOptions {
        section_filter: section,
        ..ParseOptions::default()
      };

      let model = if detect_standalone_tflite(&file)? {
        parse_tflite_file(&file, &opts).map_err(|e| e.to_string())?
      } else {
        let dag = parse_litertlm_file(&file, &opts).map_err(|e| e.to_string())?;
        dag
          .models
          .into_iter()
          .next()
          .ok_or_else(|| "container does not contain any TFLiteModel section".to_owned())?
      };

      let dot_opts = DotOptions {
        subgraph: selector,
        expand_composites,
        include_weights,
        op_range: parsed_range,
      };
      let dot = export::to_dot(&model, &dot_opts).map_err(|e| e.to_string())?;
      write_output(output.as_deref(), &dot)?;
      Ok(ExitCode::SUCCESS)
    }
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

fn serialize_json<T: serde::Serialize>(value: &T, compact: bool) -> Result<String, String> {
  let serialized = if compact {
    serde_json::to_string(value)
  } else {
    serde_json::to_string_pretty(value)
  };
  serialized
    .map(|mut s| {
      s.push('\n');
      s
    })
    .map_err(|e| format!("failed to serialize JSON: {e}"))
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
  }
}
