use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::Read as _;

use flate2::read::ZlibDecoder;
use prost::Message as _;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ParseError;

/// Safety cap when inflating `HF_Tokenizer_Zlib` payloads (128 MiB; Qwen4 248K vocab is ~20 MiB).
const MAX_TOKENIZER_JSON_BYTES: u64 = 128 * 1024 * 1024;

/// Format of the bundled tokenizer section in a `.litertlm` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerFormat {
  HfTokenizerZlib,
  SpTokenizer,
}

/// One special, control, or added token entry extracted from a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerSpecialToken {
  pub id: usize,
  pub content: String,
  pub kind: String,
}

/// High-level pipeline stage types from a HuggingFace `tokenizer.json` or SentencePiece normalizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerPipelineInfo {
  #[serde(skip_serializing_if = "Option::is_none")]
  pub normalizer: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pre_tokenizer: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub post_processor: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub decoder: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub add_dummy_prefix: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub remove_extra_whitespaces: Option<bool>,
}

impl TokenizerPipelineInfo {
  fn is_empty(&self) -> bool {
    self.normalizer.is_none()
      && self.pre_tokenizer.is_none()
      && self.post_processor.is_none()
      && self.decoder.is_none()
      && self.add_dummy_prefix.is_none()
      && self.remove_extra_whitespaces.is_none()
  }
}

/// Structured summary decoded from `HF_Tokenizer_Zlib` or `SP_Tokenizer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerInfo {
  pub section_index: usize,
  pub format: TokenizerFormat,
  pub raw_section_bytes: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub uncompressed_bytes: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub model_type: Option<String>,
  pub base_vocab_size: usize,
  pub added_tokens_count: usize,
  pub special_tokens_count: usize,
  #[serde(default, skip_serializing_if = "is_zero")]
  pub byte_tokens_count: usize,
  pub total_vocab_size: usize,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub byte_fallback: Option<bool>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub unk_token: Option<TokenizerSpecialToken>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub bos_token: Option<TokenizerSpecialToken>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub eos_token: Option<TokenizerSpecialToken>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pad_token: Option<TokenizerSpecialToken>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pub pipeline: Option<TokenizerPipelineInfo>,
  /// Special, control, and added/user-defined token entries (distinguished by `kind`).
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub special_tokens: Vec<TokenizerSpecialToken>,
  /// Readable text resolved for numeric token IDs referenced in `LlmMetadataProto`
  /// (e.g., `start_token`, `stop_tokens`, `pad_token`, multimodal markers).
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub resolved_metadata_tokens: BTreeMap<i32, String>,
}

fn is_zero(v: &usize) -> bool {
  *v == 0
}

/// Decompresses and decodes a `HF_Tokenizer_Zlib` section payload.
///
/// Per `LiteRT-LM` (`litertlm_read.cc`), the section begins with an 8-byte little-endian `u64`
/// uncompressed byte length followed by a standard zlib stream. Raw zlib streams without the
/// 8-byte length prefix are also accepted as a fallback.
pub fn decode_hf_tokenizer_zlib(
  section_index: usize,
  bytes: &[u8],
  lookup_ids: &HashSet<i32>,
) -> Result<TokenizerInfo, ParseError> {
  let (expected_len, compressed_slice) = if bytes.len() >= 10 && bytes[8] == 0x78 {
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(&bytes[0..8]);
    (Some(u64::from_le_bytes(len_arr)), &bytes[8..])
  } else if !bytes.is_empty() && bytes[0] == 0x78 {
    (None, bytes)
  } else if bytes.len() > 8 {
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(&bytes[0..8]);
    (Some(u64::from_le_bytes(len_arr)), &bytes[8..])
  } else {
    return Err(ParseError::InvalidTokenizer {
      section_index,
      format: "HF_Tokenizer_Zlib",
      message: format!("section too short ({} bytes)", bytes.len()),
    });
  };

  if let Some(exp) = expected_len
    && exp > MAX_TOKENIZER_JSON_BYTES
  {
    return Err(ParseError::InvalidTokenizer {
      section_index,
      format: "HF_Tokenizer_Zlib",
      message: format!(
        "declared uncompressed size {exp} exceeds safety limit {MAX_TOKENIZER_JSON_BYTES}"
      ),
    });
  }

  let mut decoder = ZlibDecoder::new(compressed_slice).take(MAX_TOKENIZER_JSON_BYTES + 1);
  // Scale initial reservation with compressed input length to defeat pre-allocation bombs
  // crafted via a tiny corrupt payload with a huge declared uncompressed header length.
  let max_initial_reserve = compressed_slice
    .len()
    .saturating_mul(8)
    .clamp(4 * 1024, 8 * 1024 * 1024);
  let initial_cap = expected_len
    .and_then(|v| usize::try_from(v).ok())
    .map_or(max_initial_reserve, |exp| exp.min(max_initial_reserve));
  let mut inflated = Vec::with_capacity(initial_cap);
  decoder
    .read_to_end(&mut inflated)
    .map_err(|err| ParseError::InvalidTokenizer {
      section_index,
      format: "HF_Tokenizer_Zlib",
      message: format!("zlib inflate failed: {err}"),
    })?;
  if (inflated.len() as u64) > MAX_TOKENIZER_JSON_BYTES {
    return Err(ParseError::InvalidTokenizer {
      section_index,
      format: "HF_Tokenizer_Zlib",
      message: format!("inflated payload exceeds safety limit {MAX_TOKENIZER_JSON_BYTES}"),
    });
  }

  let mut de = serde_json::Deserializer::from_slice(&inflated);
  let mut parsed = HfTokenizerRootSeed {
    lookup_ids,
    forced_unk_token_name: None,
  }
  .deserialize(&mut de)
  .map_err(|err| ParseError::InvalidTokenizer {
    section_index,
    format: "HF_Tokenizer_Zlib",
    message: format!("invalid tokenizer.json: {err}"),
  })?;
  de.end().map_err(|err| ParseError::InvalidTokenizer {
    section_index,
    format: "HF_Tokenizer_Zlib",
    message: format!("invalid tokenizer.json: {err}"),
  })?;

  // Rare out-of-order case where `model.vocab` preceded `model.unk_token` in JSON.
  if parsed.model.saw_vocab_before_unk
    && parsed.model.unk_token.is_none()
    && let Some(unk_name) = parsed.model.unk_token_name.as_deref()
  {
    let mut de2 = serde_json::Deserializer::from_slice(&inflated);
    if let Ok(resolved_unk) = (HfUnkOnlyRootSeed {
      unk_token_name: unk_name,
    })
    .deserialize(&mut de2)
    {
      parsed.model.unk_token = resolved_unk;
    }
  }

  let mut resolved_metadata_tokens = parsed.model.vocab_resolved;
  resolved_metadata_tokens.extend(parsed.added.added_resolved);

  let mut special_tokens = parsed.added.special_tokens;
  special_tokens.sort_by_key(|t| t.id);

  let max_id = match (parsed.model.max_id, parsed.added.max_id) {
    (Some(a), Some(b)) => Some(a.max(b)),
    (Some(a), None) => Some(a),
    (None, Some(b)) => Some(b),
    (None, None) => None,
  };
  let base_vocab_size = parsed.model.base_vocab_size;
  let total_vocab_size = max_id.map_or(base_vocab_size, |m| {
    m.saturating_add(1).max(base_vocab_size)
  });

  let pipeline_raw = TokenizerPipelineInfo {
    normalizer: extract_hf_stage_type(parsed.normalizer.as_ref()),
    pre_tokenizer: extract_hf_stage_type(parsed.pre_tokenizer.as_ref()),
    post_processor: extract_hf_stage_type(parsed.post_processor.as_ref()),
    decoder: extract_hf_stage_type(parsed.decoder.as_ref()),
    add_dummy_prefix: None,
    remove_extra_whitespaces: None,
  };
  let pipeline = (!pipeline_raw.is_empty()).then_some(pipeline_raw);

  Ok(TokenizerInfo {
    section_index,
    format: TokenizerFormat::HfTokenizerZlib,
    raw_section_bytes: bytes.len() as u64,
    uncompressed_bytes: Some(inflated.len() as u64),
    model_type: parsed.model.model_type,
    base_vocab_size,
    added_tokens_count: parsed.added.added_tokens_count,
    special_tokens_count: parsed.added.special_tokens_count,
    byte_tokens_count: 0,
    total_vocab_size,
    byte_fallback: parsed.model.byte_fallback,
    unk_token: parsed.model.unk_token,
    bos_token: None,
    eos_token: None,
    pad_token: None,
    pipeline,
    special_tokens,
    resolved_metadata_tokens,
  })
}

/// Decodes a `SP_Tokenizer` (SentencePiece `ModelProto`) section payload using pure-Rust `prost`.
pub fn decode_sp_tokenizer(
  section_index: usize,
  bytes: &[u8],
  lookup_ids: &HashSet<i32>,
) -> Result<TokenizerInfo, ParseError> {
  let raw = sp_wire::ModelProto::decode(bytes).map_err(|err| ParseError::InvalidTokenizer {
    section_index,
    format: "SP_Tokenizer",
    message: err.to_string(),
  })?;

  let total_vocab_size = raw.pieces.len();
  let mut resolved_metadata_tokens: BTreeMap<i32, String> = BTreeMap::new();
  let mut special_tokens = Vec::new();
  let mut special_tokens_count = 0usize;
  let mut added_tokens_count = 0usize;
  let mut byte_tokens_count = 0usize;
  let mut base_vocab_size = 0usize;

  for (id, piece) in raw.pieces.iter().enumerate() {
    let text = piece.piece.as_deref().unwrap_or_default();
    if let Ok(id_i32) = i32::try_from(id)
      && lookup_ids.contains(&id_i32)
    {
      resolved_metadata_tokens.insert(id_i32, text.to_owned());
    }
    match piece.r#type.unwrap_or(1) {
      1 => base_vocab_size += 1, // NORMAL
      2 => {
        // UNKNOWN
        special_tokens_count += 1;
        special_tokens.push(TokenizerSpecialToken {
          id,
          content: text.to_owned(),
          kind: "unknown".to_owned(),
        });
      }
      3 => {
        // CONTROL
        special_tokens_count += 1;
        special_tokens.push(TokenizerSpecialToken {
          id,
          content: text.to_owned(),
          kind: "control".to_owned(),
        });
      }
      4 => {
        // USER_DEFINED
        added_tokens_count += 1;
        special_tokens.push(TokenizerSpecialToken {
          id,
          content: text.to_owned(),
          kind: "user_defined".to_owned(),
        });
      }
      6 => byte_tokens_count += 1, // BYTE
      _ => {}
    }
  }

  let trainer = raw.trainer_spec.as_ref();
  let model_type = trainer.and_then(|t| t.model_type).map(|mt| match mt {
    1 => "UNIGRAM".to_owned(),
    2 => "BPE".to_owned(),
    3 => "WORD".to_owned(),
    4 => "CHAR".to_owned(),
    other => format!("SP_TYPE({other})"),
  });
  let byte_fallback = trainer.and_then(|t| t.byte_fallback);

  let resolve_sp_special = |opt_id: Option<i32>, opt_piece: Option<&str>, kind: &str| {
    let id = opt_id.and_then(|v| usize::try_from(v).ok())?;
    let content = raw
      .pieces
      .get(id)
      .and_then(|p| p.piece.clone())
      .or_else(|| opt_piece.map(ToOwned::to_owned))?;
    Some(TokenizerSpecialToken {
      id,
      content,
      kind: kind.to_owned(),
    })
  };

  let unk_token = resolve_sp_special(
    trainer.and_then(|t| t.unk_id),
    trainer.and_then(|t| t.unk_piece.as_deref()),
    "unknown",
  );
  let bos_token = resolve_sp_special(
    trainer.and_then(|t| t.bos_id),
    trainer.and_then(|t| t.bos_piece.as_deref()),
    "bos",
  );
  let eos_token = resolve_sp_special(
    trainer.and_then(|t| t.eos_id),
    trainer.and_then(|t| t.eos_piece.as_deref()),
    "eos",
  );
  let pad_token = resolve_sp_special(
    trainer.and_then(|t| t.pad_id),
    trainer.and_then(|t| t.pad_piece.as_deref()),
    "pad",
  );

  let pipeline = raw.normalizer_spec.as_ref().and_then(|ns| {
    let info = TokenizerPipelineInfo {
      normalizer: ns.name.clone().filter(|s| !s.is_empty()),
      pre_tokenizer: None,
      post_processor: None,
      decoder: None,
      add_dummy_prefix: ns.add_dummy_prefix,
      remove_extra_whitespaces: ns.remove_extra_whitespaces,
    };
    (!info.is_empty()).then_some(info)
  });

  Ok(TokenizerInfo {
    section_index,
    format: TokenizerFormat::SpTokenizer,
    raw_section_bytes: bytes.len() as u64,
    uncompressed_bytes: None,
    model_type,
    base_vocab_size,
    added_tokens_count,
    special_tokens_count,
    byte_tokens_count,
    total_vocab_size,
    byte_fallback,
    unk_token,
    bos_token,
    eos_token,
    pad_token,
    pipeline,
    special_tokens,
    resolved_metadata_tokens,
  })
}

fn extract_hf_stage_type(v: Option<&Value>) -> Option<String> {
  let obj = v?.as_object()?;
  let ty = obj.get("type")?.as_str()?;
  if ty == "Sequence" {
    let children: Vec<&str> = obj
      .get("normalizers")
      .or_else(|| obj.get("pretokenizers"))
      .or_else(|| obj.get("processors"))
      .or_else(|| obj.get("decoders"))
      .and_then(Value::as_array)
      .map(|arr| {
        arr
          .iter()
          .filter_map(|item| item.get("type").and_then(Value::as_str))
          .collect()
      })
      .unwrap_or_default();
    if !children.is_empty() {
      return Some(format!("Sequence({})", children.join(" -> ")));
    }
  }
  Some(ty.to_owned())
}

/// Zero-copy string wrapper that borrows directly from the JSON slice when unescaped.
struct BorrowedStr<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for BorrowedStr<'de> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    struct StrVisitor;
    impl<'de> Visitor<'de> for StrVisitor {
      type Value = BorrowedStr<'de>;
      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON string")
      }
      fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(BorrowedStr(Cow::Borrowed(v)))
      }
      fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(BorrowedStr(Cow::Owned(v.to_owned())))
      }
      fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(BorrowedStr(Cow::Owned(v)))
      }
    }
    deserializer.deserialize_str(StrVisitor)
  }
}

/// Fault-tolerant JSON string extractor (borrows when unescaped; ignores non-string values).
struct OptStr<'de>(Option<Cow<'de, str>>);

impl<'de> Deserialize<'de> for OptStr<'de> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    struct OptStrVisitor;
    impl<'de> Visitor<'de> for OptStrVisitor {
      type Value = OptStr<'de>;
      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
      }
      fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(OptStr(Some(Cow::Borrowed(v))))
      }
      fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(OptStr(Some(Cow::Owned(v.to_owned()))))
      }
      fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(OptStr(Some(Cow::Owned(v))))
      }
      fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptStr(None))
      }
      fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(OptStr(None))
      }
      fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(OptStr(None))
      }
    }
    deserializer.deserialize_any(OptStrVisitor)
  }
}

/// Fault-tolerant JSON `u64` extractor (ignores non-unsigned-integer values without allocation).
struct OptU64(Option<u64>);

impl<'de> Deserialize<'de> for OptU64 {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    struct OptU64Visitor;
    impl<'de> Visitor<'de> for OptU64Visitor {
      type Value = OptU64;
      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
      }
      fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(OptU64(Some(v)))
      }
      fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(OptU64(u64::try_from(v).ok()))
      }
      fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(OptU64(None))
      }
      fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(OptU64(None))
      }
      fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(OptU64(None))
      }
      fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptU64(None))
      }
      fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptU64(None))
      }
      fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(OptU64(None))
      }
      fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(OptU64(None))
      }
    }
    deserializer.deserialize_any(OptU64Visitor)
  }
}

/// Fault-tolerant JSON `bool` extractor (ignores non-bool values without allocation).
struct OptBool(Option<bool>);

impl<'de> Deserialize<'de> for OptBool {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    struct OptBoolVisitor;
    impl<'de> Visitor<'de> for OptBoolVisitor {
      type Value = OptBool;
      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
      }
      fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(OptBool(Some(v)))
      }
      fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(OptBool(None))
      }
      fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(OptBool(None))
      }
      fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(OptBool(None))
      }
    }
    deserializer.deserialize_any(OptBoolVisitor)
  }
}

#[derive(Default)]
struct HfVocabParsed {
  base_vocab_size: usize,
  max_id: Option<usize>,
  unk_token: Option<TokenizerSpecialToken>,
  vocab_resolved: BTreeMap<i32, String>,
}

struct HfVocabSeed<'a> {
  lookup_ids: &'a HashSet<i32>,
  unk_token_name: Option<&'a str>,
}

impl<'de> DeserializeSeed<'de> for HfVocabSeed<'_> {
  type Value = HfVocabParsed;

  fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
    deserializer.deserialize_any(self)
  }
}

impl<'de> Visitor<'de> for HfVocabSeed<'_> {
  type Value = HfVocabParsed;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("a vocab object or Unigram vocab array")
  }

  fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
    let mut out = HfVocabParsed::default();
    while let Some((BorrowedStr(tok_str), OptU64(id_opt))) =
      map.next_entry::<BorrowedStr<'de>, OptU64>()?
    {
      out.base_vocab_size += 1;
      if let Some(id_u64) = id_opt
        && let Ok(id) = usize::try_from(id_u64)
      {
        out.max_id = Some(out.max_id.map_or(id, |cur| cur.max(id)));
        if let Ok(id_i32) = i32::try_from(id)
          && self.lookup_ids.contains(&id_i32)
        {
          out
            .vocab_resolved
            .insert(id_i32, tok_str.as_ref().to_owned());
        }
        if self.unk_token_name == Some(tok_str.as_ref()) {
          out.unk_token = Some(TokenizerSpecialToken {
            id,
            content: tok_str.into_owned(),
            kind: "unknown".to_owned(),
          });
        }
      }
    }
    Ok(out)
  }

  fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
    struct UnigramPairFirst<'de>(Option<Cow<'de, str>>);
    impl<'de> Deserialize<'de> for UnigramPairFirst<'de> {
      fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PairVisitor;
        impl<'de> Visitor<'de> for PairVisitor {
          type Value = UnigramPairFirst<'de>;
          fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a Unigram [token, score] entry")
          }
          fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let first = match seq.next_element::<OptStr<'de>>()? {
              Some(OptStr(s)) => s,
              None => None,
            };
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(UnigramPairFirst(first))
          }
          fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(UnigramPairFirst(None))
          }
          fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
            Ok(UnigramPairFirst(None))
          }
        }
        deserializer.deserialize_any(PairVisitor)
      }
    }

    let mut out = HfVocabParsed::default();
    let mut id = 0usize;
    while let Some(UnigramPairFirst(tok_opt)) = seq.next_element::<UnigramPairFirst<'de>>()? {
      out.base_vocab_size += 1;
      out.max_id = Some(out.max_id.map_or(id, |cur| cur.max(id)));
      if let Some(tok_str) = tok_opt {
        if let Ok(id_i32) = i32::try_from(id)
          && self.lookup_ids.contains(&id_i32)
        {
          out
            .vocab_resolved
            .insert(id_i32, tok_str.as_ref().to_owned());
        }
        if self.unk_token_name == Some(tok_str.as_ref()) {
          out.unk_token = Some(TokenizerSpecialToken {
            id,
            content: tok_str.into_owned(),
            kind: "unknown".to_owned(),
          });
        }
      }
      id += 1;
    }
    Ok(out)
  }

  fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
  fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfVocabParsed::default())
  }
}

#[derive(Default)]
struct HfModelParsed {
  model_type: Option<String>,
  byte_fallback: Option<bool>,
  unk_token_name: Option<String>,
  saw_vocab_before_unk: bool,
  base_vocab_size: usize,
  max_id: Option<usize>,
  unk_token: Option<TokenizerSpecialToken>,
  vocab_resolved: BTreeMap<i32, String>,
}

struct HfModelSeed<'a> {
  lookup_ids: &'a HashSet<i32>,
  forced_unk_token_name: Option<&'a str>,
}

impl<'de> DeserializeSeed<'de> for HfModelSeed<'_> {
  type Value = HfModelParsed;

  fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
    deserializer.deserialize_any(self)
  }
}

impl<'de> Visitor<'de> for HfModelSeed<'_> {
  type Value = HfModelParsed;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("a tokenizer model object")
  }

  fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
    let mut out = HfModelParsed::default();
    let mut saw_vocab = false;

    while let Some(BorrowedStr(key)) = map.next_key::<BorrowedStr<'de>>()? {
      match key.as_ref() {
        "type" => {
          out.model_type = map.next_value::<OptStr<'de>>()?.0.map(Cow::into_owned);
        }
        "byte_fallback" => {
          out.byte_fallback = map.next_value::<OptBool>()?.0;
        }
        "unk_token" => {
          out.unk_token_name = map.next_value::<OptStr<'de>>()?.0.map(Cow::into_owned);
          if saw_vocab {
            out.saw_vocab_before_unk = true;
          }
        }
        "vocab" => {
          saw_vocab = true;
          let unk_name = self.forced_unk_token_name.or(out.unk_token_name.as_deref());
          let vocab = map.next_value_seed(HfVocabSeed {
            lookup_ids: self.lookup_ids,
            unk_token_name: unk_name,
          })?;
          out.base_vocab_size = vocab.base_vocab_size;
          out.max_id = vocab.max_id;
          out.unk_token = vocab.unk_token;
          out.vocab_resolved = vocab.vocab_resolved;
        }
        // Skip large `merges` arrays and all unused model properties with zero heap allocations.
        _ => {
          let _ = map.next_value::<IgnoredAny>()?;
        }
      }
    }
    Ok(out)
  }

  fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfModelParsed::default())
  }
  fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
    while seq.next_element::<IgnoredAny>()?.is_some() {}
    Ok(HfModelParsed::default())
  }
}

#[derive(Default)]
struct HfAddedTokensParsed {
  added_tokens_count: usize,
  special_tokens_count: usize,
  max_id: Option<usize>,
  special_tokens: Vec<TokenizerSpecialToken>,
  added_resolved: BTreeMap<i32, String>,
}

struct HfAddedTokensSeed<'a> {
  lookup_ids: &'a HashSet<i32>,
}

impl<'de> DeserializeSeed<'de> for HfAddedTokensSeed<'_> {
  type Value = HfAddedTokensParsed;

  fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
    deserializer.deserialize_any(self)
  }
}

impl<'de> Visitor<'de> for HfAddedTokensSeed<'_> {
  type Value = HfAddedTokensParsed;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("an added_tokens array")
  }

  fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
    struct AddedEntry(Option<(usize, String, bool)>);
    impl<'de> Deserialize<'de> for AddedEntry {
      fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EntryVisitor;
        impl<'de> Visitor<'de> for EntryVisitor {
          type Value = AddedEntry;
          fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an added token entry")
          }
          fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut id: Option<usize> = None;
            let mut content: Option<String> = None;
            let mut is_special = false;
            while let Some(BorrowedStr(key)) = map.next_key::<BorrowedStr<'de>>()? {
              match key.as_ref() {
                "id" => {
                  id = map
                    .next_value::<OptU64>()?
                    .0
                    .and_then(|v| usize::try_from(v).ok());
                }
                "content" => {
                  content = map.next_value::<OptStr<'de>>()?.0.map(Cow::into_owned);
                }
                "special" => {
                  is_special = map.next_value::<OptBool>()?.0.unwrap_or(false);
                }
                _ => {
                  let _ = map.next_value::<IgnoredAny>()?;
                }
              }
            }
            Ok(AddedEntry(id.zip(content).map(|(i, c)| (i, c, is_special))))
          }
          fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(AddedEntry(None))
          }
          fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            Ok(AddedEntry(None))
          }
        }
        deserializer.deserialize_any(EntryVisitor)
      }
    }

    let mut out = HfAddedTokensParsed::default();
    while let Some(AddedEntry(entry)) = seq.next_element::<AddedEntry>()? {
      out.added_tokens_count += 1;
      let Some((id, content, is_special)) = entry else {
        continue;
      };
      out.max_id = Some(out.max_id.map_or(id, |cur| cur.max(id)));
      if let Ok(id_i32) = i32::try_from(id)
        && self.lookup_ids.contains(&id_i32)
      {
        out.added_resolved.insert(id_i32, content.clone());
      }
      if is_special {
        out.special_tokens_count += 1;
      }
      out.special_tokens.push(TokenizerSpecialToken {
        id,
        content,
        kind: if is_special {
          "special".to_owned()
        } else {
          "added".to_owned()
        },
      });
    }
    Ok(out)
  }

  fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
    Ok(HfAddedTokensParsed::default())
  }
  fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
    while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
    Ok(HfAddedTokensParsed::default())
  }
}

#[derive(Default)]
struct HfTokenizerRootParsed {
  model: HfModelParsed,
  added: HfAddedTokensParsed,
  normalizer: Option<Value>,
  pre_tokenizer: Option<Value>,
  post_processor: Option<Value>,
  decoder: Option<Value>,
}

struct HfTokenizerRootSeed<'a> {
  lookup_ids: &'a HashSet<i32>,
  forced_unk_token_name: Option<&'a str>,
}

impl<'de> DeserializeSeed<'de> for HfTokenizerRootSeed<'_> {
  type Value = HfTokenizerRootParsed;

  fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
    deserializer.deserialize_map(self)
  }
}

impl<'de> Visitor<'de> for HfTokenizerRootSeed<'_> {
  type Value = HfTokenizerRootParsed;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("top-level JSON object")
  }

  fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
    let mut out = HfTokenizerRootParsed::default();
    while let Some(BorrowedStr(key)) = map.next_key::<BorrowedStr<'de>>()? {
      match key.as_ref() {
        "model" => {
          out.model = map.next_value_seed(HfModelSeed {
            lookup_ids: self.lookup_ids,
            forced_unk_token_name: self.forced_unk_token_name,
          })?;
        }
        "added_tokens" => {
          out.added = map.next_value_seed(HfAddedTokensSeed {
            lookup_ids: self.lookup_ids,
          })?;
        }
        "normalizer" => {
          out.normalizer = Some(map.next_value::<Value>()?);
        }
        "pre_tokenizer" => {
          out.pre_tokenizer = Some(map.next_value::<Value>()?);
        }
        "post_processor" => {
          out.post_processor = Some(map.next_value::<Value>()?);
        }
        "decoder" => {
          out.decoder = Some(map.next_value::<Value>()?);
        }
        _ => {
          let _ = map.next_value::<IgnoredAny>()?;
        }
      }
    }
    Ok(out)
  }
}

/// Minimal second pass invoked only if `model.vocab` preceded `model.unk_token` in JSON.
struct HfUnkOnlyRootSeed<'a> {
  unk_token_name: &'a str,
}

impl<'de> DeserializeSeed<'de> for HfUnkOnlyRootSeed<'_> {
  type Value = Option<TokenizerSpecialToken>;

  fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
    deserializer.deserialize_map(self)
  }
}

impl<'de> Visitor<'de> for HfUnkOnlyRootSeed<'_> {
  type Value = Option<TokenizerSpecialToken>;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("top-level JSON object")
  }

  fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
    let empty_lookup = HashSet::new();
    let mut unk = None;
    while let Some(BorrowedStr(key)) = map.next_key::<BorrowedStr<'de>>()? {
      if key.as_ref() == "model" {
        let model = map.next_value_seed(HfModelSeed {
          lookup_ids: &empty_lookup,
          forced_unk_token_name: Some(self.unk_token_name),
        })?;
        unk = model.unk_token;
      } else {
        let _ = map.next_value::<IgnoredAny>()?;
      }
    }
    Ok(unk)
  }
}

/// Wire-level `prost` definitions for Google SentencePiece `sentencepiece_model.proto`.
mod sp_wire {
  use prost::Message;

  #[derive(Clone, PartialEq, Message)]
  pub struct SentencePiece {
    #[prost(string, optional, tag = "1")]
    pub piece: Option<String>,
    #[prost(float, optional, tag = "2")]
    pub score: Option<f32>,
    #[prost(int32, optional, tag = "3")]
    pub r#type: Option<i32>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct TrainerSpec {
    #[prost(int32, optional, tag = "3")]
    pub model_type: Option<i32>,
    #[prost(int32, optional, tag = "4")]
    pub vocab_size: Option<i32>,
    #[prost(bool, optional, tag = "35")]
    pub byte_fallback: Option<bool>,
    #[prost(int32, optional, tag = "40")]
    pub unk_id: Option<i32>,
    #[prost(int32, optional, tag = "41")]
    pub bos_id: Option<i32>,
    #[prost(int32, optional, tag = "42")]
    pub eos_id: Option<i32>,
    #[prost(int32, optional, tag = "43")]
    pub pad_id: Option<i32>,
    #[prost(string, optional, tag = "45")]
    pub unk_piece: Option<String>,
    #[prost(string, optional, tag = "46")]
    pub bos_piece: Option<String>,
    #[prost(string, optional, tag = "47")]
    pub eos_piece: Option<String>,
    #[prost(string, optional, tag = "48")]
    pub pad_piece: Option<String>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct NormalizerSpec {
    #[prost(string, optional, tag = "1")]
    pub name: Option<String>,
    #[prost(bool, optional, tag = "3")]
    pub add_dummy_prefix: Option<bool>,
    #[prost(bool, optional, tag = "4")]
    pub remove_extra_whitespaces: Option<bool>,
  }

  #[derive(Clone, PartialEq, Message)]
  pub struct ModelProto {
    #[prost(message, repeated, tag = "1")]
    pub pieces: Vec<SentencePiece>,
    #[prost(message, optional, tag = "2")]
    pub trainer_spec: Option<TrainerSpec>,
    #[prost(message, optional, tag = "3")]
    pub normalizer_spec: Option<NormalizerSpec>,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use flate2::Compression;
  use flate2::write::ZlibEncoder;
  use std::io::Write as _;

  #[test]
  fn decodes_hf_tokenizer_zlib_with_length_prefix_and_resolves_ids() {
    let json_payload = r#"{
      "model": {
        "type": "BPE",
        "unk_token": "<unk>",
        "vocab": { "<unk>": 0, "hello": 1, "world": 2 }
      },
      "added_tokens": [
        { "id": 3, "content": "<|im_start|>", "special": true },
        { "id": 4, "content": "<|im_end|>", "special": true },
        { "id": 5, "content": "<tool_call>", "special": false }
      ],
      "normalizer": { "type": "NFC" },
      "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [
          { "type": "Split" },
          { "type": "ByteLevel" }
        ]
      },
      "decoder": { "type": "ByteLevel" }
    }"#;

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(json_payload.as_bytes()).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut prefixed = (json_payload.len() as u64).to_le_bytes().to_vec();
    prefixed.extend_from_slice(&compressed);

    let lookup: HashSet<i32> = [1, 4].into_iter().collect();
    let info = decode_hf_tokenizer_zlib(2, &prefixed, &lookup).expect("decode hf");
    assert_eq!(info.format, TokenizerFormat::HfTokenizerZlib);
    assert_eq!(info.model_type.as_deref(), Some("BPE"));
    assert_eq!(info.base_vocab_size, 3);
    assert_eq!(info.added_tokens_count, 3);
    assert_eq!(info.special_tokens_count, 2);
    assert_eq!(info.total_vocab_size, 6);
    assert_eq!(
      info.unk_token.as_ref().map(|t| (t.id, t.content.as_str())),
      Some((0, "<unk>"))
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&1).map(String::as_str),
      Some("hello")
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&4).map(String::as_str),
      Some("<|im_end|>")
    );
    let pipe = info.pipeline.expect("pipeline");
    assert_eq!(pipe.normalizer.as_deref(), Some("NFC"));
    assert_eq!(
      pipe.pre_tokenizer.as_deref(),
      Some("Sequence(Split -> ByteLevel)")
    );
    assert_eq!(pipe.decoder.as_deref(), Some("ByteLevel"));
  }

  #[test]
  fn decodes_sp_tokenizer_model_proto_roundtrip() {
    let raw = sp_wire::ModelProto {
      pieces: vec![
        sp_wire::SentencePiece {
          piece: Some("<unk>".to_owned()),
          score: Some(0.0),
          r#type: Some(2),
        },
        sp_wire::SentencePiece {
          piece: Some("<s>".to_owned()),
          score: Some(0.0),
          r#type: Some(3),
        },
        sp_wire::SentencePiece {
          piece: Some("</s>".to_owned()),
          score: Some(0.0),
          r#type: Some(3),
        },
        sp_wire::SentencePiece {
          piece: Some("<0x0A>".to_owned()),
          score: Some(0.0),
          r#type: Some(6),
        },
        sp_wire::SentencePiece {
          piece: Some("▁hello".to_owned()),
          score: Some(-1.5),
          r#type: Some(1),
        },
      ],
      trainer_spec: Some(sp_wire::TrainerSpec {
        model_type: Some(2), // BPE
        vocab_size: Some(5),
        byte_fallback: Some(true),
        unk_id: Some(0),
        bos_id: Some(1),
        eos_id: Some(2),
        pad_id: Some(-1),
        unk_piece: Some("<unk>".to_owned()),
        bos_piece: Some("<s>".to_owned()),
        eos_piece: Some("</s>".to_owned()),
        pad_piece: None,
      }),
      normalizer_spec: Some(sp_wire::NormalizerSpec {
        name: Some("identity".to_owned()),
        add_dummy_prefix: Some(false),
        remove_extra_whitespaces: Some(false),
      }),
    };

    let lookup: HashSet<i32> = [2, 4].into_iter().collect();
    let info = decode_sp_tokenizer(1, &raw.encode_to_vec(), &lookup).expect("decode sp");
    assert_eq!(info.format, TokenizerFormat::SpTokenizer);
    assert_eq!(info.model_type.as_deref(), Some("BPE"));
    assert_eq!(info.total_vocab_size, 5);
    assert_eq!(info.base_vocab_size, 1);
    assert_eq!(info.special_tokens_count, 3);
    assert_eq!(info.byte_tokens_count, 1);
    assert_eq!(info.byte_fallback, Some(true));
    assert_eq!(
      info.bos_token.as_ref().map(|t| t.content.as_str()),
      Some("<s>")
    );
    assert_eq!(
      info.eos_token.as_ref().map(|t| t.content.as_str()),
      Some("</s>")
    );
    assert_eq!(info.pad_token, None);
    assert_eq!(
      info.resolved_metadata_tokens.get(&2).map(String::as_str),
      Some("</s>")
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&4).map(String::as_str),
      Some("▁hello")
    );
  }

  #[test]
  fn decodes_raw_zlib_stream_and_unigram_array_vocab() {
    let json_payload = r#"{
      "model": {
        "type": "Unigram",
        "unk_token": "<unk>",
        "vocab": [["<unk>", 0.0], ["▁hello", -1.2], ["▁world", -2.5]]
      }
    }"#;
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(json_payload.as_bytes()).expect("zlib write");
    let raw_zlib = enc.finish().expect("zlib finish");
    assert_eq!(raw_zlib[0], 0x78);

    let lookup: HashSet<i32> = [0, 2].into_iter().collect();
    let info = decode_hf_tokenizer_zlib(3, &raw_zlib, &lookup).expect("decode raw zlib");
    assert_eq!(info.model_type.as_deref(), Some("Unigram"));
    assert_eq!(info.base_vocab_size, 3);
    assert_eq!(info.total_vocab_size, 3);
    assert_eq!(
      info.unk_token.as_ref().map(|t| (t.id, t.content.as_str())),
      Some((0, "<unk>"))
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&2).map(String::as_str),
      Some("▁world")
    );
  }

  #[test]
  fn rejects_oversized_truncated_and_corrupted_tokenizer_payloads() {
    let empty_lookup = HashSet::new();

    // 1) Section too short (< 8 bytes, not starting with zlib 0x78).
    let short_err = decode_hf_tokenizer_zlib(0, &[0x01, 0x02, 0x03], &empty_lookup)
      .expect_err("short section should fail");
    assert!(matches!(
      short_err,
      ParseError::InvalidTokenizer {
        format: "HF_Tokenizer_Zlib",
        ..
      }
    ));

    // 2) Declared uncompressed length exceeds MAX_TOKENIZER_JSON_BYTES (zip-bomb guard).
    let mut oversized = (MAX_TOKENIZER_JSON_BYTES + 1).to_le_bytes().to_vec();
    oversized.extend_from_slice(&[0x78, 0x9c, 0x03, 0x00]);
    let bomb_err = decode_hf_tokenizer_zlib(1, &oversized, &empty_lookup)
      .expect_err("oversized header should fail");
    assert!(bomb_err.to_string().contains("exceeds safety limit"));

    // 3) Corrupted zlib payload after valid 8-byte header.
    let mut bad_zlib = 32u64.to_le_bytes().to_vec();
    bad_zlib.extend_from_slice(&[0x78, 0x9c, 0xff, 0xff, 0xff]);
    let zlib_err = decode_hf_tokenizer_zlib(2, &bad_zlib, &empty_lookup)
      .expect_err("corrupted zlib should fail");
    assert!(zlib_err.to_string().contains("zlib inflate failed"));

    // 4) Valid zlib containing non-object JSON (`[]`).
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(b"[]").expect("write");
    let non_obj = enc.finish().expect("finish");
    let json_err = decode_hf_tokenizer_zlib(3, &non_obj, &empty_lookup)
      .expect_err("non-object json should fail");
    assert!(json_err.to_string().contains("top-level JSON object"));

    // 5) Corrupted SentencePiece protobuf wire bytes.
    let sp_err = decode_sp_tokenizer(
      4,
      &[
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      ],
      &empty_lookup,
    )
    .expect_err("corrupted sp proto should fail");
    assert!(matches!(
      sp_err,
      ParseError::InvalidTokenizer {
        format: "SP_Tokenizer",
        ..
      }
    ));
  }

  #[test]
  fn streams_hf_tokenizer_with_merges_skipped_out_of_order_unk_and_escaped_keys() {
    // Exercises: (1) `added_tokens` appearing before `model` with ID collision precedence,
    // (2) `model.vocab` appearing BEFORE `model.unk_token`, (3) JSON-escaped vocab keys (`\u0120`),
    // and (4) `model.merges` skipped via IgnoredAny (both string and pair-array forms).
    let json_payload = r#"{
      "added_tokens": [
        { "id": 1, "content": "<override>", "special": true, "lstrip": false },
        { "id": 10, "content": "<|eot|>", "special": true }
      ],
      "model": {
        "type": "BPE",
        "vocab": { "\u0120hello": 1, "world": 2, "<unk>": 5 },
        "merges": ["a b", ["c", "d"], "e f"],
        "unk_token": "<unk>",
        "byte_fallback": true
      }
    }"#;

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(json_payload.as_bytes()).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut prefixed = (json_payload.len() as u64).to_le_bytes().to_vec();
    prefixed.extend_from_slice(&compressed);

    let lookup: HashSet<i32> = [1, 2, 5, 10].into_iter().collect();
    let info = decode_hf_tokenizer_zlib(0, &prefixed, &lookup).expect("decode hf");
    assert_eq!(info.base_vocab_size, 3);
    assert_eq!(info.added_tokens_count, 2);
    assert_eq!(info.special_tokens_count, 2);
    assert_eq!(info.total_vocab_size, 11);
    assert_eq!(info.byte_fallback, Some(true));
    assert_eq!(
      info.unk_token.as_ref().map(|t| (t.id, t.content.as_str())),
      Some((5, "<unk>"))
    );
    // `added_tokens` must win over `model.vocab` on colliding token ID 1.
    assert_eq!(
      info.resolved_metadata_tokens.get(&1).map(String::as_str),
      Some("<override>")
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&2).map(String::as_str),
      Some("world")
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&5).map(String::as_str),
      Some("<unk>")
    );
    assert_eq!(
      info.resolved_metadata_tokens.get(&10).map(String::as_str),
      Some("<|eot|>")
    );
  }
}
