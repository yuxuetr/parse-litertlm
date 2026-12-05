use std::path::PathBuf;

use thiserror::Error;

/// Errors produced while reading or parsing `.litertlm` containers and inner `.tflite` DAGs.
#[derive(Debug, Error)]
pub enum ParseError {
  #[error("I/O error accessing {path}: {source}")]
  Io {
    path: PathBuf,
    #[source]
    source: std::io::Error,
  },

  #[error("file is too small ({actual} bytes) to contain the 32-byte .litertlm header prefix")]
  TruncatedHeaderPrefix { actual: usize },

  #[error("invalid .litertlm magic bytes: expected \"LITERTLM\", got {actual:?}")]
  InvalidMagic { actual: [u8; 8] },

  #[error("unsupported .litertlm major format version {actual} (supported: {supported})")]
  UnsupportedMajorVersion { actual: u32, supported: u32 },

  #[error("invalid header_end_offset {header_end_offset} for file of length {file_len}")]
  InvalidHeaderEndOffset {
    header_end_offset: u64,
    file_len: u64,
  },

  #[error("invalid .litertlm header FlatBuffer: {0}")]
  InvalidHeaderFlatbuffer(String),

  #[error(
    "section {section_index} has invalid byte range [{begin_offset}, {end_offset}) for file length {file_len}"
  )]
  InvalidSectionRange {
    section_index: usize,
    begin_offset: u64,
    end_offset: u64,
    file_len: u64,
  },

  #[error("section index {index} out of bounds (total sections: {count})")]
  SectionIndexOutOfBounds { index: usize, count: usize },

  #[error("section {section_index} SHA-256 mismatch: expected {expected}, actual {actual}")]
  SectionSha256Mismatch {
    section_index: usize,
    expected: String,
    actual: String,
  },

  #[error("invalid TFLite FlatBuffer{context}: {message}")]
  InvalidTfliteFlatbuffer { context: String, message: String },

  #[error(
    "invalid TFLite external buffer offset/size overflow in tensor {tensor_index} (offset={offset}, size={size})"
  )]
  BufferRangeOverflow {
    tensor_index: usize,
    offset: u64,
    size: u64,
  },

  #[error(
    "TFLite {storage_kind} buffer out of section bounds in tensor {tensor_index} (range [{offset}..{end}), section size={section_size})"
  )]
  BufferRangeOutOfBounds {
    tensor_index: usize,
    storage_kind: &'static str,
    offset: u64,
    end: u64,
    section_size: u64,
  },

  #[error("invalid {proto_type} protobuf in section {section_index}: {message}")]
  InvalidMetadataProto {
    section_index: usize,
    proto_type: &'static str,
    message: String,
  },

  #[error("invalid {format} tokenizer in section {section_index}: {message}")]
  InvalidTokenizer {
    section_index: usize,
    format: &'static str,
    message: String,
  },

  #[error("invalid HuggingFace config JSON at {path}: {message}")]
  InvalidConfigJson { path: PathBuf, message: String },

  #[error("model selector error: {0}")]
  Selection(String),
}
