use std::collections::HashSet;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::ZlibEncoder;

use parse_litertlm::tflite::{ModelContext, decode_custom_options_bytes, parse_tflite_bytes};
use parse_litertlm::{
  DecodedCustomOptions, ParseError, ParseOptions, analyze_architecture, analyze_standalone_model,
  decode_hf_tokenizer_zlib, decode_sp_tokenizer, parse_litertlm_bytes,
};

fn corpus_files(subdir: &str) -> Vec<(PathBuf, Vec<u8>)> {
  let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
  let dir = manifest_dir.join("fuzz").join("corpus").join(subdir);
  if !dir.is_dir() {
    // When unpacked from a published crates.io tarball (`fuzz/` is excluded), fall back to
    // compact inline seed buffers so mutation and bomb tests still run cleanly.
    assert!(
      !manifest_dir.join("fuzz").join("Cargo.toml").is_file(),
      "fuzz workspace present but corpus dir {} is missing",
      dir.display()
    );
    return vec![(
      PathBuf::from("inline_seed.bin"),
      b"LITERTLM\x01\x00\x00\x00TFL3\x78\x9c\x00\x00".to_vec(),
    )];
  }
  let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
    .expect("read fuzz corpus dir")
    .filter_map(|e| e.ok().map(|entry| entry.path()))
    .filter(|p| p.is_file())
    .collect();
  entries.sort();
  assert!(
    !entries.is_empty(),
    "expected at least one seed in {}",
    dir.display()
  );
  entries
    .into_iter()
    .map(|p| {
      let bytes = fs::read(&p).expect("read seed file");
      (p, bytes)
    })
    .collect()
}

/// Deterministic LCG mutation helper so adversarial fuzz regressions stay reproducible in CI.
fn mutate_bytes(seed: &[u8], iter: u64) -> Vec<u8> {
  let mut state = iter.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
  let mut next = || -> u64 {
    state = state
      .wrapping_mul(6_364_136_223_846_793_005)
      .wrapping_add(1_442_695_040_888_963_407);
    state
  };

  let mut out = seed.to_vec();
  if out.is_empty() {
    let len = (next() % 64) as usize;
    out.resize(len, 0);
  }
  match next() % 4 {
    0 => {
      // Flip random bytes
      let flips = ((next() % 6) + 1) as usize;
      for _ in 0..flips {
        let idx = (next() as usize) % out.len();
        out[idx] ^= (next() & 0xff) as u8;
      }
    }
    1 => {
      // Truncate
      let new_len = (next() as usize) % out.len().max(1);
      out.truncate(new_len);
    }
    2 => {
      // Overwrite 4-8 byte integer with boundary values (0, i32::MAX, u32::MAX, u64::MAX)
      let boundary: [u8; 8] = match next() % 4 {
        0 => 0u64.to_le_bytes(),
        1 => (i32::MAX as u64).to_le_bytes(),
        2 => (u32::MAX as u64).to_le_bytes(),
        _ => u64::MAX.to_le_bytes(),
      };
      let start = (next() as usize) % out.len();
      let take = (out.len() - start).min(boundary.len());
      out[start..start + take].copy_from_slice(&boundary[..take]);
    }
    _ => {
      // Append adversarial bytes
      let extra = ((next() % 32) + 1) as usize;
      for _ in 0..extra {
        out.push((next() & 0xff) as u8);
      }
    }
  }
  out
}

#[test]
fn adversarial_litertlm_corpus_and_mutations_never_panic() {
  let seeds = corpus_files("parse_litertlm");
  let opts = ParseOptions::default();
  for (_, bytes) in &seeds {
    if let Ok(dag) = parse_litertlm_bytes(bytes, &opts) {
      let _ = analyze_architecture(&dag);
    }
  }
  for iter in 0..128u64 {
    let (_, seed) = &seeds[(iter as usize) % seeds.len()];
    let mutated = mutate_bytes(seed, iter);
    if let Ok(dag) = parse_litertlm_bytes(&mutated, &opts) {
      let _ = analyze_architecture(&dag);
    }
  }
}

#[test]
fn adversarial_tflite_and_flexbuffer_corpus_never_panic_or_blow_up() {
  let seeds = corpus_files("parse_tflite");
  let opts = ParseOptions::default();
  for (_, bytes) in &seeds {
    let _ = decode_custom_options_bytes(bytes);
    if let Ok(model) = parse_tflite_bytes(bytes, ModelContext::default(), &opts) {
      let _ = analyze_standalone_model(&model);
    }
  }
  for iter in 0..128u64 {
    let (_, seed) = &seeds[(iter as usize) % seeds.len()];
    let mutated = mutate_bytes(seed, iter + 1000);
    let _ = decode_custom_options_bytes(&mutated);
    if let Ok(model) = parse_tflite_bytes(&mutated, ModelContext::default(), &opts) {
      let _ = analyze_standalone_model(&model);
    }
  }

  // Build an oversized FlexBuffer vector (> 4096 nodes) and verify node budget caps it cleanly.
  let mut fb = flexbuffers::Builder::default();
  {
    let mut vec = fb.start_vector();
    for i in 0..5_000i32 {
      vec.push(i);
    }
    vec.end_vector();
  }
  match decode_custom_options_bytes(fb.view()) {
    DecodedCustomOptions::Flexbuffers {
      value: serde_json::Value::Array(items),
    } => {
      assert!(items.len() <= 4_097);
      assert_eq!(
        items.last().and_then(serde_json::Value::as_str),
        Some("<flexbuffer node budget exceeded>")
      );
    }
    other => panic!("expected capped flexbuffer array, got {other:?}"),
  }
}

#[test]
fn adversarial_hf_tokenizer_corpus_blocks_bombs_and_integer_overflow() {
  let seeds = corpus_files("decode_hf_tokenizer");
  let lookup = HashSet::from([0, 1, 2, 151_644]);

  for (path, bytes) in &seeds {
    let res = decode_hf_tokenizer_zlib(0, bytes, &lookup);
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    match name {
      "valid_minimal_prefixed.bin" => {
        let info = res.expect("valid minimal tokenizer seed");
        assert_eq!(info.total_vocab_size, 3);
      }
      "usize_max_vocab_id.bin" => {
        // Must saturate instead of panicking with arithmetic overflow on `m + 1`.
        let info = res.expect("usize::MAX vocab id must not panic");
        assert_eq!(info.total_vocab_size, usize::MAX);
      }
      "prealloc_bomb_header.bin" | "oversized_header.bin" => {
        assert!(matches!(res, Err(ParseError::InvalidTokenizer { .. })));
      }
      _ => {}
    }
  }

  // Real >128 MiB zlib decompression bomb (compresses 129 MiB of zeros to ~130 KiB).
  let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
  let chunk = vec![b' '; 1024 * 1024];
  for _ in 0..129 {
    enc.write_all(&chunk).expect("write bomb chunk");
  }
  let compressed = enc.finish().expect("finish zlib bomb");
  let bomb_res = decode_hf_tokenizer_zlib(0, &compressed, &lookup);
  assert!(
    matches!(
      bomb_res,
      Err(ParseError::InvalidTokenizer { ref message, .. })
        if message.contains("safety limit")
    ),
    "expected safety limit rejection on zlib bomb, got {bomb_res:?}"
  );

  for iter in 0..128u64 {
    let (_, seed) = &seeds[(iter as usize) % seeds.len()];
    let mutated = mutate_bytes(seed, iter + 2000);
    let _ = decode_hf_tokenizer_zlib(0, &mutated, &lookup);
  }
}

#[test]
fn adversarial_sp_tokenizer_corpus_and_mutations_never_panic() {
  let seeds = corpus_files("decode_sp_tokenizer");
  let lookup = HashSet::from([0, 1, 2, 151_644]);

  for (_, bytes) in &seeds {
    let _ = decode_sp_tokenizer(0, bytes, &lookup);
  }
  for iter in 0..128u64 {
    let (_, seed) = &seeds[(iter as usize) % seeds.len()];
    let mutated = mutate_bytes(seed, iter + 3000);
    let _ = decode_sp_tokenizer(0, &mutated, &lookup);
  }
}
