pub mod arch;
pub mod container;
pub mod dag;
pub mod error;
pub mod export;
pub mod hf_config;
pub mod proto;
pub(crate) mod schema;
pub mod tflite;
pub mod tokenizer;

use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use memmap2::MmapOptions;

pub use crate::arch::{
  ArchLlmMetadataSummary, ArchOptions, ArchitectureReport, ComponentRole, ComponentSummary,
  EmbeddingSource, FfnBlock, FfnKind, GatedDeltaInfo, InterLayerBlock, InterLayerKind, KvCacheInfo,
  LanguageModelArch, LayerScheduleRun, LmHeadInfo, MixerBlock, MixerKind, ModelDimensions, MoeInfo,
  NormInfo, NormKind, NormPlacement, PerLayerEmbedderArch, PipelineEdge, ProjectionInfo,
  QsaIndexerInfo, QuantBucket, QuantizationSummary, ResidualStreamInfo, ResidualStreamKind,
  RopeInfo, SharedExpertInfo, SpecialOperatorSummary, StemInfo, SystemPipeline,
  TransformerLayerArch, UnselectedComponentVariant, VisionEncoderArch, VisionLayerArch,
  analyze_architecture, analyze_architecture_with_options, analyze_standalone_model,
};
pub use crate::container::{
  ContainerHeader, FormatVersion, LiteRtLmArchive, LiteRtLmFile, MetadataValue, SectionDataType,
  SectionInfo, SectionSha256Check, Sha256CheckStatus,
};
pub use crate::dag::{
  CompositeInfo, ContainerDag, DataflowEdge, DecodedCustomOptions, DimensionMetadataInfo,
  EdgeEndpoint, ExternalBufferGroupInfo, ModelDag, ModelMetadataEntry, ModelMetadataValue,
  OperatorNode, ParseOptions, QuantizationDetailsInfo, QuantizationInfo, SignatureInfo,
  SignaturePort, SmallConstantValue, SparsityInfo, StateFeedbackEdge, StateSignatureBinding,
  SubgraphCallEdge, SubgraphCallKind, SubgraphDag, SubgraphRef, TensorNode, TensorRole,
  TensorStorage, VariantSubTypeInfo, WeightSectionRef, WeightSummary,
};
pub use crate::error::ParseError;
pub use crate::export::{
  ArchSummaryOptions, DotOptions, SubgraphSelector, SummaryOptions, architecture_to_dot,
  format_architecture_report,
};
pub use crate::hf_config::{
  ConfigReconciliation, HfModelConfig, HfTextConfig, HfVisionConfig, ReconciliationItem,
  ReconciliationStatus, load_hf_config, parse_hf_config_str, reconcile_config,
};
pub use crate::proto::{
  AttentionMaskSettingsInfo, AudioPreprocessorInfo, ChannelInfo, ExecutorMetadataInfo,
  LegacyToolCallInfo, LlmExecutorMetadataInfo, LlmMetadataInfo, LlmNpuExecutorMetadataInfo,
  MultimodalPreprocessorInfo, PromptAffixesInfo, PromptTemplatesInfo, SamplerParamsInfo,
  StateBufferSpec, StateBufferType, TokenSpec, ToolCallConfigInfo, VisionPreprocessorInfo,
};
pub use crate::tflite::ModelContext;
pub use crate::tokenizer::{
  TokenizerFormat, TokenizerInfo, TokenizerPipelineInfo, TokenizerSpecialToken,
  decode_hf_tokenizer_zlib, decode_sp_tokenizer,
};

/// Opens a `.litertlm` file via read-only memory mapping and parses its full 3-layer DAG.
pub fn parse_litertlm_file(
  path: impl AsRef<Path>,
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let file = LiteRtLmFile::open(path)?;
  let archive = file.archive();
  parse_litertlm_archive(&archive, options)
}

/// Parses an in-memory `.litertlm` byte slice into a complete 3-layer [`ContainerDag`].
pub fn parse_litertlm_bytes(
  bytes: &[u8],
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let archive = LiteRtLmArchive::parse(bytes)?;
  parse_litertlm_archive(&archive, options)
}

/// Parses an already-opened [`LiteRtLmArchive`] into a complete 3-layer [`ContainerDag`].
pub fn parse_litertlm_archive(
  archive: &LiteRtLmArchive<'_>,
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let header = archive.header();
  let weight_sections: Vec<WeightSectionRef> = header
    .sections
    .iter()
    .filter(|sec| sec.data_type == SectionDataType::TFLiteWeights)
    .map(|sec| WeightSectionRef {
      section_index: sec.index,
      model_type: sec.model_type.clone(),
      backend_constraint: sec.backend_constraint.clone(),
      begin_offset: sec.begin_offset,
      end_offset: sec.end_offset,
      size_bytes: sec.size_bytes,
    })
    .collect();

  let sha256_checks = if options.verify_sha256 {
    Some(archive.verify_all_sha256()?)
  } else {
    None
  };

  let llm_metadata = match header
    .sections
    .iter()
    .find(|sec| sec.data_type == SectionDataType::LlmMetadataProto)
  {
    Some(sec) => Some(proto::decode_llm_metadata(
      sec.index,
      archive.section_bytes(sec.index)?,
    )?),
    None => None,
  };

  let executor_metadata = match header
    .sections
    .iter()
    .find(|sec| sec.data_type == SectionDataType::ExecutorMetadataProto)
  {
    Some(sec) => Some(proto::decode_executor_metadata(
      sec.index,
      archive.section_bytes(sec.index)?,
    )?),
    None => None,
  };

  let metadata_token_ids = collect_metadata_token_ids(llm_metadata.as_ref());
  let tokenizer = match header.sections.iter().find(|sec| {
    matches!(
      sec.data_type,
      SectionDataType::HfTokenizerZlib | SectionDataType::SpTokenizer
    )
  }) {
    Some(sec) => {
      let raw = archive.section_bytes(sec.index)?;
      let info = match sec.data_type {
        SectionDataType::HfTokenizerZlib => {
          tokenizer::decode_hf_tokenizer_zlib(sec.index, raw, &metadata_token_ids)?
        }
        SectionDataType::SpTokenizer => {
          tokenizer::decode_sp_tokenizer(sec.index, raw, &metadata_token_ids)?
        }
        _ => unreachable!("matched only HfTokenizerZlib or SpTokenizer"),
      };
      Some(info)
    }
    None => None,
  };

  let state_buffers: Vec<StateBufferSpec> = executor_metadata
    .as_ref()
    .and_then(|em| em.llm_executor.as_ref())
    .map_or_else(Vec::new, |exec| exec.state_buffers.clone());

  let matched_weight_size = |model_type: Option<&str>, backend: Option<&str>| -> Option<u64> {
    let exact = weight_sections.iter().find(|w| {
      w.model_type.as_deref() == model_type && w.backend_constraint.as_deref() == backend
    });
    if let Some(w) = exact {
      return Some(w.size_bytes);
    }
    let mut by_type = weight_sections
      .iter()
      .filter(|w| w.model_type.as_deref() == model_type);
    let first = by_type.next()?;
    by_type.next().is_none().then_some(first.size_bytes)
  };

  let mut models = Vec::new();
  if let Some(target_idx) = options.section_filter {
    let sec = header
      .sections
      .get(target_idx)
      .ok_or(ParseError::SectionIndexOutOfBounds {
        index: target_idx,
        count: header.sections.len(),
      })?;
    if sec.data_type != SectionDataType::TFLiteModel {
      let valid: Vec<String> = header
        .sections
        .iter()
        .filter(|s| s.data_type == SectionDataType::TFLiteModel)
        .map(|s| format!("#{}", s.index))
        .collect();
      return Err(ParseError::Selection(format!(
        "section #{target_idx} has type {}, expected TFLiteModel (available TFLiteModel sections: {})",
        sec.data_type,
        if valid.is_empty() {
          "none".to_owned()
        } else {
          valid.join(", ")
        }
      )));
    }
    let slice = archive.section_bytes(sec.index)?;
    let ctx = ModelContext {
      section_index: Some(sec.index),
      model_type: sec.model_type.clone(),
      backend_constraint: sec.backend_constraint.clone(),
      state_buffers,
      external_weight_section_size: matched_weight_size(
        sec.model_type.as_deref(),
        sec.backend_constraint.as_deref(),
      ),
    };
    models.push(tflite::parse_tflite_bytes(slice, ctx, options)?);
  } else {
    for sec in &header.sections {
      if sec.data_type != SectionDataType::TFLiteModel {
        continue;
      }
      let slice = archive.section_bytes(sec.index)?;
      let ctx = ModelContext {
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
        state_buffers: state_buffers.clone(),
        external_weight_section_size: matched_weight_size(
          sec.model_type.as_deref(),
          sec.backend_constraint.as_deref(),
        ),
      };
      models.push(tflite::parse_tflite_bytes(slice, ctx, options)?);
    }
  }

  Ok(ContainerDag {
    format_version: header.format_version,
    file_size: header.file_size,
    header_end_offset: header.header_end_offset,
    system_metadata: header.system_metadata.clone(),
    sections: header.sections.clone(),
    weight_sections,
    llm_metadata,
    executor_metadata,
    tokenizer,
    sha256_checks,
    models,
  })
}

fn collect_metadata_token_ids(llm: Option<&LlmMetadataInfo>) -> HashSet<i32> {
  let mut ids = HashSet::new();
  let Some(m) = llm else {
    return ids;
  };
  ids.extend(m.suppress_tokens.iter().copied());
  let mut push_spec = |spec: Option<&TokenSpec>| {
    if let Some(TokenSpec::Ids(list)) = spec {
      ids.extend(list.iter().copied());
    }
  };
  push_spec(m.start_token.as_ref());
  for stop in &m.stop_tokens {
    push_spec(Some(stop));
  }
  push_spec(m.pad_token.as_ref());
  if let Some(mm) = &m.multimodal {
    if let Some(v) = &mm.vision {
      push_spec(v.start_of_image_token.as_ref());
      push_spec(v.end_of_image_token.as_ref());
    }
    if let Some(a) = &mm.audio {
      push_spec(a.start_of_audio_token.as_ref());
      push_spec(a.end_of_audio_token.as_ref());
    }
  }
  ids
}

/// Opens a standalone `.tflite` file via read-only memory mapping and parses its [`ModelDag`].
pub fn parse_tflite_file(
  path: impl AsRef<Path>,
  options: &ParseOptions,
) -> Result<ModelDag, ParseError> {
  let path_ref = path.as_ref();
  let file = File::open(path_ref).map_err(|source| ParseError::Io {
    path: path_ref.to_path_buf(),
    source,
  })?;
  // SAFETY: Read-only mapping of an immutable model file for inspection.
  let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|source| ParseError::Io {
    path: path_ref.to_path_buf(),
    source,
  })?;
  tflite::parse_tflite_bytes(&mmap, ModelContext::default(), options)
}

/// Opens a `.litertlm` file, parses its full DAG, recovers its Level-4 [`ArchitectureReport`],
/// and optionally reconciles against a local HuggingFace `config.json` file or directory.
pub fn analyze_litertlm_file(
  path: impl AsRef<Path>,
  config_path: Option<&Path>,
) -> Result<ArchitectureReport, ParseError> {
  let dag = parse_litertlm_file(path, &ParseOptions::default())?;
  let mut report = arch::analyze_architecture(&dag);
  if let Some(cfg_path) = config_path {
    let hf_cfg = hf_config::load_hf_config(cfg_path)?;
    report.config_reconciliation = Some(hf_config::reconcile_config(&report, &hf_cfg));
  }
  Ok(report)
}

/// Returns `true` if the byte slice begins with the `"TFL3"` FlatBuffer file identifier at `[4, 8)`.
pub fn is_standalone_tflite(bytes: &[u8]) -> bool {
  bytes.get(4..8) == Some(b"TFL3")
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn detects_standalone_tflite_magic_and_rejects_litertlm_or_short_slices() {
    assert!(is_standalone_tflite(b"\x1c\x00\x00\x00TFL3\x00\x00"));
    assert!(!is_standalone_tflite(b"LITERTLM\x01\x00\x00\x00"));
    assert!(!is_standalone_tflite(b"TFL3"));
    assert!(!is_standalone_tflite(b""));
  }
}
