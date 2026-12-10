# Fuzzing `parse-litertlm`

This directory contains `cargo-fuzz` (`libFuzzer`) harnesses and seed/adversarial corpora for the four primary binary parser entrypoints:

| Target | Entrypoint(s) | Hardening Focus |
| --- | --- | --- |
| `parse_litertlm` | `parse_litertlm_bytes` + `analyze_architecture` | 32B header prefix, section bounds, FlatBuffer vtables, protobuf/tokenizer dispatch |
| `parse_tflite` | `parse_tflite_bytes` + `decode_custom_options_bytes` + `analyze_standalone_model` | FlatBuffer DAG bombs, FlexBuffers node/depth budgets, v3c/v3d buffer range overflow |
| `decode_hf_tokenizer` | `decode_hf_tokenizer_zlib` | Zlib decompression bombs, pre-allocation header lies, `usize::MAX` vocab IDs, malformed JSON |
| `decode_sp_tokenizer` | `decode_sp_tokenizer` | Corrupted protobuf varints, huge declared wire lengths, invalid UTF-8 pieces |

## Running

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run parse_litertlm fuzz/corpus/parse_litertlm -- -max_total_time=60
cargo +nightly fuzz run parse_tflite fuzz/corpus/parse_tflite -- -max_total_time=60
cargo +nightly fuzz run decode_hf_tokenizer fuzz/corpus/decode_hf_tokenizer -- -max_total_time=60
cargo +nightly fuzz run decode_sp_tokenizer fuzz/corpus/decode_sp_tokenizer -- -max_total_time=60
```

All checked-in corpus seeds and deterministic mutation regressions are also executed on stable Rust via `cargo test --test adversarial_corpus` (or `cargo nextest run`).
