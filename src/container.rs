use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::ParseError;
use crate::schema::litertlm;

/// 8-byte ASCII magic number at offset `[0, 8)` of every `.litertlm` file.
pub const LITERTLM_MAGIC: &[u8; 8] = b"LITERTLM";

/// Supported major format version (`LITERTLM_MAJOR_VERSION` in upstream `litertlm_header.h`).
pub const SUPPORTED_MAJOR_VERSION: u32 = 1;

/// Byte offset where the 64-bit `header_end_offset` field starts.
pub const HEADER_END_OFFSET_LOC: usize = 24;

/// Byte offset where the `LiteRTLMMetaData` FlatBuffer begins (immediately after the 32B prefix).
pub const HEADER_BEGIN_OFFSET: usize = 32;

/// Key in `SectionObject.items` carrying the lowercase hex SHA-256 digest of the section bytes.
pub const SECTION_SHA256_KEY: &str = "sha256";

/// 64-zero placeholder indicating that no SHA-256 digest was recorded for a section.
pub const SHA256_PLACEHOLDER: &str =
  "0000000000000000000000000000000000000000000000000000000000000000";

/// Semantic version stored in the `.litertlm` 32-byte header prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatVersion {
  pub major: u32,
  pub minor: u32,
  pub patch: u32,
}

impl fmt::Display for FormatVersion {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
  }
}

/// Typed value decoded from a FlatBuffers `KeyValuePair` (`VData` union).
///
/// Variant order places `Bool`, `String`, 64-bit integer, and `Double` ahead of narrower numeric
/// types so untagged JSON deserialization preserves full 64-bit integer and `f64` precision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetadataValue {
  Bool(bool),
  String(String),
  UInt64(u64),
  Int64(i64),
  Double(f64),
  UInt8(u8),
  Int8(i8),
  UInt16(u16),
  Int16(i16),
  UInt32(u32),
  Int32(i32),
  Float32(f32),
  Unknown { type_tag: u8 },
}

impl MetadataValue {
  /// Returns the inner string slice if this value is [`MetadataValue::String`].
  pub fn as_str(&self) -> Option<&str> {
    match self {
      Self::String(s) => Some(s.as_str()),
      _ => None,
    }
  }
}

impl fmt::Display for MetadataValue {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::UInt8(v) => write!(f, "{v}"),
      Self::Int8(v) => write!(f, "{v}"),
      Self::UInt16(v) => write!(f, "{v}"),
      Self::Int16(v) => write!(f, "{v}"),
      Self::UInt32(v) => write!(f, "{v}"),
      Self::Int32(v) => write!(f, "{v}"),
      Self::Float32(v) => write!(f, "{v}"),
      Self::Bool(v) => write!(f, "{v}"),
      Self::String(v) => f.write_str(v),
      Self::UInt64(v) => write!(f, "{v}"),
      Self::Int64(v) => write!(f, "{v}"),
      Self::Double(v) => write!(f, "{v}"),
      Self::Unknown { type_tag } => write!(f, "<unknown VData({type_tag})>"),
    }
  }
}

/// Known section payload types from `AnySectionDataType` with a forward-compatible fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SectionDataType {
  None,
  GenericBinaryData,
  Deprecated,
  TFLiteModel,
  SpTokenizer,
  LlmMetadataProto,
  HfTokenizerZlib,
  TFLiteWeights,
  EmbeddingMetadataProto,
  ExecutorMetadataProto,
  Text2SpeechMetadataProto,
  Speech2TextMetadataProto,
  Text2ImageMetadataProto,
  Any2AnyMetadataProto,
  Unknown(u8),
}

impl SectionDataType {
  pub fn from_raw(raw: litertlm::AnySectionDataType) -> Self {
    match raw {
      litertlm::AnySectionDataType::NONE => Self::None,
      litertlm::AnySectionDataType::GenericBinaryData => Self::GenericBinaryData,
      litertlm::AnySectionDataType::Deprecated => Self::Deprecated,
      litertlm::AnySectionDataType::TFLiteModel => Self::TFLiteModel,
      litertlm::AnySectionDataType::SP_Tokenizer => Self::SpTokenizer,
      litertlm::AnySectionDataType::LlmMetadataProto => Self::LlmMetadataProto,
      litertlm::AnySectionDataType::HF_Tokenizer_Zlib => Self::HfTokenizerZlib,
      litertlm::AnySectionDataType::TFLiteWeights => Self::TFLiteWeights,
      litertlm::AnySectionDataType::EmbeddingMetadataProto => Self::EmbeddingMetadataProto,
      litertlm::AnySectionDataType::ExecutorMetadataProto => Self::ExecutorMetadataProto,
      litertlm::AnySectionDataType::Text2SpeechMetadataProto => Self::Text2SpeechMetadataProto,
      litertlm::AnySectionDataType::Speech2TextMetadataProto => Self::Speech2TextMetadataProto,
      litertlm::AnySectionDataType::Text2ImageMetadataProto => Self::Text2ImageMetadataProto,
      litertlm::AnySectionDataType::Any2AnyMetadataProto => Self::Any2AnyMetadataProto,
      other => Self::Unknown(other.0),
    }
  }

  pub fn raw_code(self) -> u8 {
    match self {
      Self::None => 0,
      Self::GenericBinaryData => 1,
      Self::Deprecated => 2,
      Self::TFLiteModel => 3,
      Self::SpTokenizer => 4,
      Self::LlmMetadataProto => 5,
      Self::HfTokenizerZlib => 6,
      Self::TFLiteWeights => 7,
      Self::EmbeddingMetadataProto => 8,
      Self::ExecutorMetadataProto => 9,
      Self::Text2SpeechMetadataProto => 10,
      Self::Speech2TextMetadataProto => 11,
      Self::Text2ImageMetadataProto => 12,
      Self::Any2AnyMetadataProto => 13,
      Self::Unknown(code) => code,
    }
  }
}

impl fmt::Display for SectionDataType {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::None => f.write_str("NONE"),
      Self::GenericBinaryData => f.write_str("GenericBinaryData"),
      Self::Deprecated => f.write_str("Deprecated"),
      Self::TFLiteModel => f.write_str("TFLiteModel"),
      Self::SpTokenizer => f.write_str("SP_Tokenizer"),
      Self::LlmMetadataProto => f.write_str("LlmMetadataProto"),
      Self::HfTokenizerZlib => f.write_str("HF_Tokenizer_Zlib"),
      Self::TFLiteWeights => f.write_str("TFLiteWeights"),
      Self::EmbeddingMetadataProto => f.write_str("EmbeddingMetadataProto"),
      Self::ExecutorMetadataProto => f.write_str("ExecutorMetadataProto"),
      Self::Text2SpeechMetadataProto => f.write_str("Text2SpeechMetadataProto"),
      Self::Speech2TextMetadataProto => f.write_str("Speech2TextMetadataProto"),
      Self::Text2ImageMetadataProto => f.write_str("Text2ImageMetadataProto"),
      Self::Any2AnyMetadataProto => f.write_str("Any2AnyMetadataProto"),
      Self::Unknown(code) => write!(f, "Unknown({code})"),
    }
  }
}

/// Directory entry for a single section inside a `.litertlm` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectionInfo {
  pub index: usize,
  pub data_type: SectionDataType,
  pub data_type_code: u8,
  pub begin_offset: u64,
  pub end_offset: u64,
  pub size_bytes: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub backend_constraint: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub sha256: Option<String>,
  pub attributes: BTreeMap<String, MetadataValue>,
}

impl SectionInfo {
  /// Returns non-standard section attributes (excluding `model_type`, `backend_constraint`, and `sha256`).
  pub fn extra_attributes(&self) -> BTreeMap<String, MetadataValue> {
    self
      .attributes
      .iter()
      .filter(|(k, _)| {
        !matches!(
          k.as_str(),
          "model_type" | "backend_constraint" | SECTION_SHA256_KEY
        )
      })
      .map(|(k, v)| (k.clone(), v.clone()))
      .collect()
  }
}

/// Parsed outer header and section directory of a `.litertlm` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContainerHeader {
  pub format_version: FormatVersion,
  pub file_size: u64,
  pub header_end_offset: u64,
  pub system_metadata: BTreeMap<String, MetadataValue>,
  pub sections: Vec<SectionInfo>,
}

/// Result of checking a section's recorded SHA-256 digest against its payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Sha256CheckStatus {
  Verified,
  Placeholder,
  NotRecorded,
  Mismatch { expected: String, actual: String },
}

/// Per-section SHA-256 verification summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionSha256Check {
  pub section_index: usize,
  pub data_type: SectionDataType,
  pub result: Sha256CheckStatus,
}

/// Zero-copy view over an in-memory or memory-mapped `.litertlm` byte slice.
#[derive(Debug, Clone)]
pub struct LiteRtLmArchive<'a> {
  bytes: &'a [u8],
  header: ContainerHeader,
}

impl<'a> LiteRtLmArchive<'a> {
  /// Parses and validates the 32-byte prefix, FlatBuffers header, and section bounds.
  pub fn parse(bytes: &'a [u8]) -> Result<Self, ParseError> {
    let header = parse_container_header(bytes)?;
    Ok(Self { bytes, header })
  }

  /// Returns the parsed container header metadata and section directory.
  pub fn header(&self) -> &ContainerHeader {
    &self.header
  }

  /// Returns a zero-copy byte slice for the given section index.
  pub fn section_bytes(&self, index: usize) -> Result<&'a [u8], ParseError> {
    let section = self
      .header
      .sections
      .get(index)
      .ok_or(ParseError::SectionIndexOutOfBounds {
        index,
        count: self.header.sections.len(),
      })?;
    slice_section_bytes(self.bytes, section)
  }

  /// Computes and verifies the SHA-256 digest of a single section if recorded.
  pub fn verify_section_sha256(&self, index: usize) -> Result<Sha256CheckStatus, ParseError> {
    let section = self
      .header
      .sections
      .get(index)
      .ok_or(ParseError::SectionIndexOutOfBounds {
        index,
        count: self.header.sections.len(),
      })?;
    let Some(expected) = section.sha256.as_deref() else {
      return Ok(Sha256CheckStatus::NotRecorded);
    };
    if expected == SHA256_PLACEHOLDER {
      return Ok(Sha256CheckStatus::Placeholder);
    }
    let bytes = slice_section_bytes(self.bytes, section)?;
    let actual = sha256_hex(bytes);
    if actual.eq_ignore_ascii_case(expected) {
      Ok(Sha256CheckStatus::Verified)
    } else {
      Ok(Sha256CheckStatus::Mismatch {
        expected: expected.to_owned(),
        actual,
      })
    }
  }

  /// Verifies recorded SHA-256 digests across all sections.
  pub fn verify_all_sha256(&self) -> Result<Vec<SectionSha256Check>, ParseError> {
    let mut results = Vec::with_capacity(self.header.sections.len());
    for section in &self.header.sections {
      let result = self.verify_section_sha256(section.index)?;
      results.push(SectionSha256Check {
        section_index: section.index,
        data_type: section.data_type,
        result,
      });
    }
    Ok(results)
  }
}

/// Memory-mapped owner for a `.litertlm` file on disk.
///
/// Only the header and accessed sections are faulted into physical RAM, so
/// multi-gigabyte `TFLiteWeights` sections remain untouched during DAG inspection.
pub struct LiteRtLmFile {
  mmap: Mmap,
  header: ContainerHeader,
}

impl LiteRtLmFile {
  /// Opens and memory-maps a `.litertlm` file, validating its header immediately.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, ParseError> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref).map_err(|source| ParseError::Io {
      path: path_ref.to_path_buf(),
      source,
    })?;
    // SAFETY: The file is opened read-only for model inspection. Callers must not
    // concurrently truncate the underlying `.litertlm` file while the mapping is live.
    let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|source| ParseError::Io {
      path: path_ref.to_path_buf(),
      source,
    })?;
    let header = parse_container_header(&mmap)?;
    Ok(Self { mmap, header })
  }

  /// Returns a borrowed zero-copy [`LiteRtLmArchive`] view backed by the memory map.
  pub fn archive(&self) -> LiteRtLmArchive<'_> {
    LiteRtLmArchive {
      bytes: &self.mmap,
      header: self.header.clone(),
    }
  }

  /// Returns the parsed container header.
  pub fn header(&self) -> &ContainerHeader {
    &self.header
  }

  /// Returns the raw byte slice of a section without copying.
  pub fn section_bytes(&self, index: usize) -> Result<&[u8], ParseError> {
    let section = self
      .header
      .sections
      .get(index)
      .ok_or(ParseError::SectionIndexOutOfBounds {
        index,
        count: self.header.sections.len(),
      })?;
    slice_section_bytes(&self.mmap, section)
  }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
  let slice = bytes.get(offset..offset.checked_add(4)?)?;
  let arr: [u8; 4] = slice.try_into().ok()?;
  Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
  let slice = bytes.get(offset..offset.checked_add(8)?)?;
  let arr: [u8; 8] = slice.try_into().ok()?;
  Some(u64::from_le_bytes(arr))
}

fn parse_container_header(bytes: &[u8]) -> Result<ContainerHeader, ParseError> {
  if bytes.len() < HEADER_BEGIN_OFFSET {
    return Err(ParseError::TruncatedHeaderPrefix {
      actual: bytes.len(),
    });
  }

  let magic_slice = &bytes[0..8];
  if magic_slice != LITERTLM_MAGIC {
    let mut actual = [0u8; 8];
    actual.copy_from_slice(magic_slice);
    return Err(ParseError::InvalidMagic { actual });
  }

  let major = read_u32_le(bytes, 8).ok_or(ParseError::TruncatedHeaderPrefix {
    actual: bytes.len(),
  })?;
  let minor = read_u32_le(bytes, 12).ok_or(ParseError::TruncatedHeaderPrefix {
    actual: bytes.len(),
  })?;
  let patch = read_u32_le(bytes, 16).ok_or(ParseError::TruncatedHeaderPrefix {
    actual: bytes.len(),
  })?;

  if major != SUPPORTED_MAJOR_VERSION {
    return Err(ParseError::UnsupportedMajorVersion {
      actual: major,
      supported: SUPPORTED_MAJOR_VERSION,
    });
  }

  let file_len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
  let header_end_offset =
    read_u64_le(bytes, HEADER_END_OFFSET_LOC).ok_or(ParseError::TruncatedHeaderPrefix {
      actual: bytes.len(),
    })?;

  let header_end_usize =
    usize::try_from(header_end_offset).map_err(|_| ParseError::InvalidHeaderEndOffset {
      header_end_offset,
      file_len: file_len_u64,
    })?;

  if header_end_usize < HEADER_BEGIN_OFFSET || header_end_usize > bytes.len() {
    return Err(ParseError::InvalidHeaderEndOffset {
      header_end_offset,
      file_len: file_len_u64,
    });
  }

  let header_fb = &bytes[HEADER_BEGIN_OFFSET..header_end_usize];
  let metadata = litertlm::root_as_lite_rtlmmeta_data(header_fb)
    .map_err(|err| ParseError::InvalidHeaderFlatbuffer(err.to_string()))?;

  let mut system_metadata = BTreeMap::new();
  if let Some(sys) = metadata.system_metadata() {
    for kv in sys.entries() {
      system_metadata.insert(kv.key().to_owned(), decode_kv_value(kv));
    }
  }

  let mut sections = Vec::new();
  if let Some(sec_meta) = metadata.section_metadata() {
    for (index, obj) in sec_meta.objects().iter().enumerate() {
      let begin_offset = obj.begin_offset();
      let end_offset = obj.end_offset();
      let size_bytes =
        end_offset
          .checked_sub(begin_offset)
          .ok_or(ParseError::InvalidSectionRange {
            section_index: index,
            begin_offset,
            end_offset,
            file_len: file_len_u64,
          })?;

      if end_offset > file_len_u64 {
        return Err(ParseError::InvalidSectionRange {
          section_index: index,
          begin_offset,
          end_offset,
          file_len: file_len_u64,
        });
      }

      let mut attributes = BTreeMap::new();
      if let Some(items) = obj.items() {
        for kv in items {
          attributes.insert(kv.key().to_owned(), decode_kv_value(kv));
        }
      }

      let model_type = attributes
        .get("model_type")
        .and_then(MetadataValue::as_str)
        .map(str::to_owned);
      let backend_constraint = attributes
        .get("backend_constraint")
        .and_then(MetadataValue::as_str)
        .map(str::to_owned);
      let sha256 = attributes
        .get(SECTION_SHA256_KEY)
        .and_then(MetadataValue::as_str)
        .map(str::to_owned);

      let raw_type = obj.data_type();
      let data_type = SectionDataType::from_raw(raw_type);

      sections.push(SectionInfo {
        index,
        data_type,
        data_type_code: raw_type.0,
        begin_offset,
        end_offset,
        size_bytes,
        model_type,
        backend_constraint,
        sha256,
        attributes,
      });
    }
  }

  Ok(ContainerHeader {
    format_version: FormatVersion {
      major,
      minor,
      patch,
    },
    file_size: file_len_u64,
    header_end_offset,
    system_metadata,
    sections,
  })
}

fn slice_section_bytes<'a>(bytes: &'a [u8], section: &SectionInfo) -> Result<&'a [u8], ParseError> {
  let file_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
  let start =
    usize::try_from(section.begin_offset).map_err(|_| ParseError::InvalidSectionRange {
      section_index: section.index,
      begin_offset: section.begin_offset,
      end_offset: section.end_offset,
      file_len,
    })?;
  let end = usize::try_from(section.end_offset).map_err(|_| ParseError::InvalidSectionRange {
    section_index: section.index,
    begin_offset: section.begin_offset,
    end_offset: section.end_offset,
    file_len,
  })?;
  bytes
    .get(start..end)
    .ok_or(ParseError::InvalidSectionRange {
      section_index: section.index,
      begin_offset: section.begin_offset,
      end_offset: section.end_offset,
      file_len,
    })
}

fn decode_kv_value(kv: litertlm::KeyValuePair<'_>) -> MetadataValue {
  match kv.value_type() {
    litertlm::VData::UInt8 => kv
      .value_as_uint_8()
      .map_or(MetadataValue::Unknown { type_tag: 1 }, |v| {
        MetadataValue::UInt8(v.value())
      }),
    litertlm::VData::Int8 => kv
      .value_as_int_8()
      .map_or(MetadataValue::Unknown { type_tag: 2 }, |v| {
        MetadataValue::Int8(v.value())
      }),
    litertlm::VData::UInt16 => kv
      .value_as_uint_16()
      .map_or(MetadataValue::Unknown { type_tag: 3 }, |v| {
        MetadataValue::UInt16(v.value())
      }),
    litertlm::VData::Int16 => kv
      .value_as_int_16()
      .map_or(MetadataValue::Unknown { type_tag: 4 }, |v| {
        MetadataValue::Int16(v.value())
      }),
    litertlm::VData::UInt32 => kv
      .value_as_uint_32()
      .map_or(MetadataValue::Unknown { type_tag: 5 }, |v| {
        MetadataValue::UInt32(v.value())
      }),
    litertlm::VData::Int32 => kv
      .value_as_int_32()
      .map_or(MetadataValue::Unknown { type_tag: 6 }, |v| {
        MetadataValue::Int32(v.value())
      }),
    litertlm::VData::Float32 => kv
      .value_as_float_32()
      .map_or(MetadataValue::Unknown { type_tag: 7 }, |v| {
        MetadataValue::Float32(v.value())
      }),
    litertlm::VData::Bool => kv
      .value_as_bool()
      .map_or(MetadataValue::Unknown { type_tag: 8 }, |v| {
        MetadataValue::Bool(v.value())
      }),
    litertlm::VData::StringValue => kv
      .value_as_string_value()
      .and_then(|v| v.value())
      .map_or(MetadataValue::String(String::new()), |s| {
        MetadataValue::String(s.to_owned())
      }),
    litertlm::VData::UInt64 => kv
      .value_as_uint_64()
      .map_or(MetadataValue::Unknown { type_tag: 10 }, |v| {
        MetadataValue::UInt64(v.value())
      }),
    litertlm::VData::Int64 => kv
      .value_as_int_64()
      .map_or(MetadataValue::Unknown { type_tag: 11 }, |v| {
        MetadataValue::Int64(v.value())
      }),
    litertlm::VData::Double => kv
      .value_as_double()
      .map_or(MetadataValue::Unknown { type_tag: 12 }, |v| {
        MetadataValue::Double(v.value())
      }),
    other => MetadataValue::Unknown { type_tag: other.0 },
  }
}

/// Computes lowercase hex SHA-256 over a byte slice.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
  let digest = Sha256::digest(bytes);
  let mut out = String::with_capacity(64);
  for byte in digest {
    use fmt::Write as _;
    let _ = write!(&mut out, "{byte:02x}");
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use flatbuffers::FlatBufferBuilder;

  struct TestSectionSpec<'a> {
    data_type: litertlm::AnySectionDataType,
    items: Vec<(&'a str, &'a str)>,
    payload: &'a [u8],
  }

  fn kv_string<'a>(
    fbb: &mut FlatBufferBuilder<'a>,
    key: &str,
    val: &str,
  ) -> flatbuffers::WIPOffset<litertlm::KeyValuePair<'a>> {
    let k = fbb.create_string(key);
    let s = fbb.create_string(val);
    let sv = litertlm::StringValue::create(fbb, &litertlm::StringValueArgs { value: Some(s) });
    litertlm::KeyValuePair::create(
      fbb,
      &litertlm::KeyValuePairArgs {
        key: Some(k),
        value_type: litertlm::VData::StringValue,
        value: Some(sv.as_union_value()),
      },
    )
  }

  fn kv_u64<'a>(
    fbb: &mut FlatBufferBuilder<'a>,
    key: &str,
    val: u64,
  ) -> flatbuffers::WIPOffset<litertlm::KeyValuePair<'a>> {
    let k = fbb.create_string(key);
    let u = litertlm::UInt64::create(fbb, &litertlm::UInt64Args { value: val });
    litertlm::KeyValuePair::create(
      fbb,
      &litertlm::KeyValuePairArgs {
        key: Some(k),
        value_type: litertlm::VData::UInt64,
        value: Some(u.as_union_value()),
      },
    )
  }

  fn kv_bool<'a>(
    fbb: &mut FlatBufferBuilder<'a>,
    key: &str,
    val: bool,
  ) -> flatbuffers::WIPOffset<litertlm::KeyValuePair<'a>> {
    let k = fbb.create_string(key);
    let b = litertlm::Bool::create(fbb, &litertlm::BoolArgs { value: val });
    litertlm::KeyValuePair::create(
      fbb,
      &litertlm::KeyValuePairArgs {
        key: Some(k),
        value_type: litertlm::VData::Bool,
        value: Some(b.as_union_value()),
      },
    )
  }

  fn build_synthetic_container(version: FormatVersion, specs: &[TestSectionSpec<'_>]) -> Vec<u8> {
    const BLOCK_SIZE: usize = 16 * 1024;
    let align_up = |pos: usize| -> usize {
      let rem = pos % BLOCK_SIZE;
      if rem == 0 {
        pos
      } else {
        pos + (BLOCK_SIZE - rem)
      }
    };

    // Place payloads starting at 16 KiB so the header fits comfortably in block 0.
    let mut offsets = Vec::with_capacity(specs.len());
    let mut cursor = BLOCK_SIZE;
    for spec in specs {
      let begin = cursor;
      let end = begin + spec.payload.len();
      offsets.push((begin as u64, end as u64));
      cursor = align_up(end.max(begin + 1));
    }
    let total_len = offsets.last().map_or(BLOCK_SIZE, |&(_, end)| end as usize);

    let mut fbb = FlatBufferBuilder::new();
    let sys_entries = vec![
      kv_string(&mut fbb, "Authors", "UnitTest"),
      kv_u64(&mut fbb, "creation_timestamp", 1_767_225_600),
      kv_bool(&mut fbb, "reproducible", true),
    ];
    let sys_vec = fbb.create_vector(&sys_entries);
    let sys_meta = litertlm::SystemMetadata::create(
      &mut fbb,
      &litertlm::SystemMetadataArgs {
        entries: Some(sys_vec),
      },
    );

    let mut sec_offsets = Vec::with_capacity(specs.len());
    for (spec, &(begin_offset, end_offset)) in specs.iter().zip(&offsets) {
      let item_offsets: Vec<_> = spec
        .items
        .iter()
        .map(|(k, v)| kv_string(&mut fbb, k, v))
        .collect();
      let items_vec = if item_offsets.is_empty() {
        None
      } else {
        Some(fbb.create_vector(&item_offsets))
      };
      let sec = litertlm::SectionObject::create(
        &mut fbb,
        &litertlm::SectionObjectArgs {
          items: items_vec,
          begin_offset,
          end_offset,
          data_type: spec.data_type,
        },
      );
      sec_offsets.push(sec);
    }
    let sec_vec = fbb.create_vector(&sec_offsets);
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
    let fb_bytes = fbb.finished_data();

    let header_end_offset = (HEADER_BEGIN_OFFSET + fb_bytes.len()) as u64;
    let mut out = vec![0u8; total_len.max(header_end_offset as usize)];
    out[0..8].copy_from_slice(LITERTLM_MAGIC);
    out[8..12].copy_from_slice(&version.major.to_le_bytes());
    out[12..16].copy_from_slice(&version.minor.to_le_bytes());
    out[16..20].copy_from_slice(&version.patch.to_le_bytes());
    // Bytes [20..24) remain 0 padding.
    out[24..32].copy_from_slice(&header_end_offset.to_le_bytes());
    out[HEADER_BEGIN_OFFSET..header_end_offset as usize].copy_from_slice(fb_bytes);

    for (spec, &(begin, end)) in specs.iter().zip(&offsets) {
      out[begin as usize..end as usize].copy_from_slice(spec.payload);
    }
    out
  }

  #[test]
  fn parses_valid_container_header_sections_and_sha256() {
    let model_payload = b"dummy-tflite-payload";
    let weights_payload = b"dummy-external-weights-bytes";
    let model_hash = sha256_hex(model_payload);
    let specs = vec![
      TestSectionSpec {
        data_type: litertlm::AnySectionDataType::TFLiteModel,
        items: vec![
          ("model_type", "tf_lite_prefill_decode"),
          ("backend_constraint", "gpu"),
          ("sha256", &model_hash),
        ],
        payload: model_payload,
      },
      TestSectionSpec {
        data_type: litertlm::AnySectionDataType::TFLiteWeights,
        items: vec![
          ("model_type", "tf_lite_prefill_decode"),
          ("sha256", SHA256_PLACEHOLDER),
        ],
        payload: weights_payload,
      },
      TestSectionSpec {
        data_type: litertlm::AnySectionDataType(99),
        items: vec![],
        payload: b"future-section",
      },
    ];

    let bytes = build_synthetic_container(
      FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      &specs,
    );

    let archive = LiteRtLmArchive::parse(&bytes).expect("valid container should parse");
    let header = archive.header();
    assert_eq!(header.format_version.to_string(), "1.9.0");
    assert_eq!(
      header.system_metadata.get("Authors"),
      Some(&MetadataValue::String("UnitTest".to_owned()))
    );
    assert_eq!(
      header.system_metadata.get("creation_timestamp"),
      Some(&MetadataValue::UInt64(1_767_225_600))
    );
    assert_eq!(
      header.system_metadata.get("reproducible"),
      Some(&MetadataValue::Bool(true))
    );
    assert_eq!(header.sections.len(), 3);

    assert_eq!(header.sections[0].data_type, SectionDataType::TFLiteModel);
    assert_eq!(
      header.sections[0].model_type.as_deref(),
      Some("tf_lite_prefill_decode")
    );
    assert_eq!(
      header.sections[0].backend_constraint.as_deref(),
      Some("gpu")
    );
    assert_eq!(archive.section_bytes(0).expect("sec 0"), model_payload);

    assert_eq!(header.sections[1].data_type, SectionDataType::TFLiteWeights);
    assert_eq!(archive.section_bytes(1).expect("sec 1"), weights_payload);

    assert_eq!(header.sections[2].data_type, SectionDataType::Unknown(99));
    assert_eq!(archive.section_bytes(2).expect("sec 2"), b"future-section");

    let checks = archive.verify_all_sha256().expect("sha256 checks");
    assert_eq!(checks[0].result, Sha256CheckStatus::Verified);
    assert_eq!(checks[1].result, Sha256CheckStatus::Placeholder);
    assert_eq!(checks[2].result, Sha256CheckStatus::NotRecorded);
  }

  #[test]
  fn detects_sha256_mismatch() {
    let bad_hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let specs = vec![TestSectionSpec {
      data_type: litertlm::AnySectionDataType::LlmMetadataProto,
      items: vec![("sha256", bad_hash)],
      payload: b"proto-bytes",
    }];
    let bytes = build_synthetic_container(
      FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      &specs,
    );
    let archive = LiteRtLmArchive::parse(&bytes).expect("parse");
    let status = archive.verify_section_sha256(0).expect("verify");
    assert!(matches!(status, Sha256CheckStatus::Mismatch { .. }));
  }

  #[test]
  fn rejects_malformed_headers_without_panicking() {
    assert!(matches!(
      LiteRtLmArchive::parse(&[0u8; 16]),
      Err(ParseError::TruncatedHeaderPrefix { actual: 16 })
    ));

    let mut bad_magic = [0u8; 64];
    bad_magic[0..8].copy_from_slice(b"NOTVALID");
    assert!(matches!(
      LiteRtLmArchive::parse(&bad_magic),
      Err(ParseError::InvalidMagic { .. })
    ));

    let mut bad_major = [0u8; 64];
    bad_major[0..8].copy_from_slice(LITERTLM_MAGIC);
    bad_major[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
      LiteRtLmArchive::parse(&bad_major),
      Err(ParseError::UnsupportedMajorVersion {
        actual: 2,
        supported: 1
      })
    ));

    let mut bad_end = [0u8; 64];
    bad_end[0..8].copy_from_slice(LITERTLM_MAGIC);
    bad_end[8..12].copy_from_slice(&1u32.to_le_bytes());
    bad_end[24..32].copy_from_slice(&16u64.to_le_bytes());
    assert!(matches!(
      LiteRtLmArchive::parse(&bad_end),
      Err(ParseError::InvalidHeaderEndOffset {
        header_end_offset: 16,
        file_len: 64
      })
    ));

    let mut bad_fb = [0u8; 64];
    bad_fb[0..8].copy_from_slice(LITERTLM_MAGIC);
    bad_fb[8..12].copy_from_slice(&1u32.to_le_bytes());
    bad_fb[24..32].copy_from_slice(&64u64.to_le_bytes());
    bad_fb[32..64].fill(0xFF);
    assert!(matches!(
      LiteRtLmArchive::parse(&bad_fb),
      Err(ParseError::InvalidHeaderFlatbuffer(_))
    ));
  }

  #[test]
  fn rejects_inverted_or_out_of_bounds_section_ranges() {
    let mut fbb = FlatBufferBuilder::new();
    let bad_sec = litertlm::SectionObject::create(
      &mut fbb,
      &litertlm::SectionObjectArgs {
        items: None,
        begin_offset: 512,
        end_offset: 256,
        data_type: litertlm::AnySectionDataType::TFLiteModel,
      },
    );
    let secs = fbb.create_vector(&[bad_sec]);
    let sec_meta = litertlm::SectionMetadata::create(
      &mut fbb,
      &litertlm::SectionMetadataArgs {
        objects: Some(secs),
      },
    );
    let root = litertlm::LiteRTLMMetaData::create(
      &mut fbb,
      &litertlm::LiteRTLMMetaDataArgs {
        system_metadata: None,
        section_metadata: Some(sec_meta),
      },
    );
    fbb.finish(root, None);
    let fb = fbb.finished_data();

    let header_end = (HEADER_BEGIN_OFFSET + fb.len()) as u64;
    let mut buf = vec![0u8; 1024];
    buf[0..8].copy_from_slice(LITERTLM_MAGIC);
    buf[8..12].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&header_end.to_le_bytes());
    buf[HEADER_BEGIN_OFFSET..header_end as usize].copy_from_slice(fb);

    assert!(matches!(
      LiteRtLmArchive::parse(&buf),
      Err(ParseError::InvalidSectionRange {
        section_index: 0,
        begin_offset: 512,
        end_offset: 256,
        ..
      })
    ));
  }

  #[test]
  fn opens_and_mmaps_file_from_disk() {
    let payload = b"mmap-section-bytes";
    let bytes = build_synthetic_container(
      FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      &[TestSectionSpec {
        data_type: litertlm::AnySectionDataType::GenericBinaryData,
        items: vec![],
        payload,
      }],
    );

    let tmp_path = std::env::temp_dir().join(format!(
      "parse_litertlm_container_test_{}.litertlm",
      std::process::id()
    ));
    std::fs::write(&tmp_path, &bytes).expect("write temp file");
    let opened = LiteRtLmFile::open(&tmp_path).expect("open mmap");
    assert_eq!(opened.header().sections.len(), 1);
    assert_eq!(opened.section_bytes(0).expect("slice"), payload);
    let _ = std::fs::remove_file(&tmp_path);
  }
}
