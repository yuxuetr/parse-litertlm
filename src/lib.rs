pub mod container;
pub mod dag;
pub mod error;
pub mod export;
pub(crate) mod schema;
pub mod tflite;

use std::fs::File;
use std::path::Path;

use memmap2::MmapOptions;

pub use crate::container::{
  ContainerHeader, FormatVersion, LiteRtLmArchive, LiteRtLmFile, MetadataValue, SectionDataType,
  SectionInfo, SectionSha256Check, Sha256CheckStatus,
};
pub use crate::dag::{
  CompositeInfo, ContainerDag, DataflowEdge, DecodedCustomOptions, EdgeEndpoint,
  ExternalBufferGroupInfo, ModelDag, OperatorNode, ParseOptions, QuantizationDetailsInfo,
  QuantizationInfo, SignatureInfo, SignaturePort, SubgraphCallEdge, SubgraphCallKind, SubgraphDag,
  SubgraphRef, TensorNode, TensorRole, TensorStorage, WeightSectionRef, WeightSummary,
};
pub use crate::error::ParseError;
pub use crate::export::{DotOptions, SubgraphSelector, SummaryOptions};
pub use crate::tflite::ModelContext;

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
    sha256_checks,
    models,
  })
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

/// Returns `true` if the byte slice begins with the `"TFL3"` FlatBuffer file identifier at `[4, 8)`.
pub fn is_standalone_tflite(bytes: &[u8]) -> bool {
  bytes.get(4..8) == Some(b"TFL3")
}
