# TODOs: parse-litertlm

## v0.1 (Completed)

- [x] **Task 1** *(DONE)*: Initialize Git baseline on `main` and create `feat/parse-litertlm-dag` branch
- [x] **Task 2** *(DONE)*: Write design specification (`docs/design.md`) and `TODOs.md`
- [x] **Task 3** *(DONE)*: Fetch upstream `.fbs` schemas (`LiteRT-LM` + `LiteRT`), install matching `flatc`, generate Rust bindings in `src/schema/`, and configure `Cargo.toml`
- [x] **Task 4** *(DONE)*: Implement `error.rs` and `.litertlm` container parser (`container.rs`) with unit tests covering 32B prefix, sections, metadata, bounds checks, and SHA-256
- [x] **Task 5** *(DONE)*: Implement 3-layer DAG IR (`dag.rs`) and zero-copy TFLite hierarchical DAG parser (`tflite.rs`) with FlexBuffers decoding, composite/control-flow call graphs, and v3c/v3d weight storage tests
- [x] **Task 6** *(DONE)*: Implement terminal summary + Graphviz `.dot` exporters (`export.rs`), library facade (`lib.rs`), and CLI binary (`main.rs`) with end-to-end tests
- [x] **Task 7** *(DONE)*: Run full quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`) and update `README.md`
- [x] **Task 8** *(DONE)*: Add pure-Rust `ExecutorMetadataProto` & `LlmMetadataProto` decoders (`proto.rs`), authoritative state buffer binding (`state_feedback_edges`), and verify against `litert-lm-peek` on `Qwen3-0.6B`

## v0.2: Semantic Architecture Recovery & Config Reconciliation

- [x] **Task 9** *(DONE)*: Update `docs/design.md` and `TODOs.md` with v0.2 architecture recovery and HF config reconciliation design
- [x] **Task 10** *(DONE)*: Extend `src/proto.rs` to decode multimodal vision/audio preprocessor parameters across `LlmModelType` variants with unit tests
- [x] **Task 11** *(DONE)*: Implement residual-spine architecture recovery engine (`src/arch.rs`) covering standard, multi-stream hyper-connection, hybrid GDN/QSA/MoE, PLE, ViT, Gemma 4-Norm/Local-Global/KV-Shared, and quantization/parameter accounting with unit tests
- [x] **Task 12** *(DONE)*: Implement offline HuggingFace `config.json` parser and tri-state field reconciliation (`src/hf_config.rs`) with unit tests
- [x] **Task 13** *(DONE)*: Add `parse-litertlm arch` subcommand, architecture text/DOT exporters (`dot --level arch` and `dot --layer <N>`), and update `README.md`
- [x] **Task 14** *(DONE)*: Verify end-to-end against `Qwen3-0.6B`, `Nanbeige4.1-3B`, `Qwen4-35B-A3B` (and synthetic Gemma + `config.json` fixtures) and pass all quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`, 0 `unwrap`/`expect`)

## v0.3: 100% Non-Weight Metadata, Op Topology & Quantization Completeness

- [x] **Task 15** *(DONE)*: Update `docs/design.md` and `TODOs.md` for v0.3 completeness scope
- [x] **Task 16** *(DONE)*: Implement pure-Rust `HF_Tokenizer_Zlib` (`flate2` `rust_backend`) and `SP_Tokenizer` (`prost` SentencePiece `ModelProto`) decoders (`src/tokenizer.rs`) with unit tests
- [x] **Task 17** *(DONE)*: Decode all 80 non-empty TFLite `BuiltinOptions`/`BuiltinOptions2` tables, `Model.metadata`, `QuantizationParameters` min/max, `Tensor.sparsity`, `Tensor.variant_tensors`, and tiny inline control constants (`<= 16` elems / `<= 64B`) in `src/dag.rs` and `src/tflite.rs` with unit tests
- [x] **Task 18** *(DONE)*: Decode remaining `LlmModelType` audio/delimiter and legacy tool-call fields in `src/proto.rs` with unit tests
- [x] **Task 19** *(DONE)*: Integrate tokenizer summary, resolved token text, `Model.metadata`, prompt templates, multimodal preprocessors, and inline control constants into `arch`, `inspect`, `dot`, `hf_config`, and `README.md`
- [x] **Task 20** *(DONE)*: Verify 100% coverage on `Qwen3-0.6B`, `Nanbeige4.1-3B`, and `Qwen4-35B-A3B`, pass all quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`, 0 `unwrap`/`expect`), and reinstall `parse-litertlm` binary

## v0.4 (Planned — Qwen4-35B-A3B Audit Follow-ups)

Verified against `litert-lm-peek`, `litert-lm describe`, and raw protobuf bytes (`protoc --decode_raw`) on `qwen4-35b-a3b.litertlm`:

- [x] **Task 21** *(DONE)*: Add `LlmModelType::Qwen4` (oneof tag `14`, fields `start/end_of_image_token`, `patch_width`, `patch_height`, `max_num_patches`, `pooling_kernel_size`, `temporal_patch_size`) in `src/proto.rs` and expose `temporal_patch_size` / video modality in `VisionPreprocessorInfo`, `inspect`, `arch`, and `dag` JSON
- [x] **Task 22** *(DONE)*: Display non-standard section attributes (especially `prefer_activation_type`, e.g., `float16` on `tf_lite_prefill_decode`) in `parse-litertlm inspect` and `parse-litertlm arch` terminal tables
- [x] **Task 23** *(DONE)*: Clarify tokenizer token-list heading in `src/export.rs` (currently prints `special_tokens (33)` while summary says `added=33, special=27`, because 6 FIM/repo tokens have `special=false`)
- [x] **Task 24** *(DONE)*: Surface `sampler_params` (`TOP_P`/`k`/`p`/`temperature`) in `parse-litertlm arch` report and `arch --json` output for parity with `inspect`, `litert-lm-peek`, and `litert-lm describe`

## v0.5: Engineering Hardening, Multi-Backend Support & Performance

- [x] **Task 25** *(DONE)*: Fix CI workflow gates and tag-triggered release automation in `.github/workflows/build.yml`
  - Add `tags: ['v*']` trigger so `git-cliff` changelog generation and `softprops/action-gh-release` actually execute on releases
  - Remove unused `cargo-llvm-cov` installation (or wire an actual coverage step), add `typos` and `cargo deny check` gates, and add macOS/Windows build+test matrix coverage for `memmap2`
- [x] **Task 26** *(DONE)*: Support multi-backend section selection in `arch` (`--section` / `--backend`) and surface unselected same-role variants
  - Add `--section` and `--backend` filters to `parse-litertlm arch` in `src/main.rs` (matching `inspect`, `dag`, and `dot`)
  - Prevent `find_model_by_role` in `src/arch.rs` from silently dropping additional GPU/NPU/CPU variants of the same `ComponentRole`, surfacing unselected variants in terminal and JSON output with unit tests
- [x] **Task 27** *(DONE)*: Clean up unused `ParseError::SectionSha256Mismatch` and derive `serde::Deserialize` on public IR types
  - Remove the unconstructed `SectionSha256Mismatch` variant from `src/error.rs`
  - Derive `Deserialize` across `ContainerDag`, `ModelDag`, `SubgraphDag`, `ArchitectureReport`, and nested public IR structs (`src/dag.rs`, `src/arch.rs`, `src/container.rs`, `src/proto.rs`, `src/tokenizer.rs`, `src/hf_config.rs`) with JSON round-trip tests
- [x] **Task 28** *(DONE)*: Stream CLI JSON output via `BufWriter` and eliminate full-DOM `serde_json::Value` allocation in `HF_Tokenizer_Zlib` decoding
  - Profile real `.litertlm` parse breakdown first to establish a measured baseline before and after optimization
  - Replace `serde_json::to_string(_pretty)` buffering in `src/main.rs` with streaming `BufWriter` + `serde_json::to_writer(_pretty)`
  - Replace dynamic `serde_json::Value` DOM parsing in `src/tokenizer.rs` with a minimal typed `Deserialize` structure using `serde::de::IgnoredAny` to skip `model.merges` while preserving exact output and regression tests
- [x] **Task 29** *(DONE)*: Sync `README.md`, `README_CN.md`, and `docs/design.md` with v0.4–v0.5 changes, bump version, and validate release readiness
  - Update bilingual README capability bullets and `arch` example output (`Qwen4`, `Sampler:`, `Attributes` column, partial RoPE scaling, split context metrics, SHA-256 exit code `2`, `arch --section`)
  - Document v0.4–v0.5 changes in `docs/design.md`, bump `Cargo.toml` version, run all quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`), and reinstall local `parse-litertlm` binary

## v0.6: Model Comparison & On-Device Memory Auditing

- [x] **Task 30** *(DONE)*: Implement `parse-litertlm diff <A> <B>` for cross-version, cross-quantization, and cross-backend regression auditing
  - Add `src/diff.rs` and `diff` CLI subcommand (terminal diff summary, `--json`, and optional `--fail-on-change` CI exit code) comparing components, weight sizes, quantization buckets and scale tables, operator histograms (`DISPATCH_OP` ratio), layer schedules, KV cache capacity, metadata, and tokenizer stats
  - Add synthetic dual-model regression tests covering quantization changes, backend swaps, and metadata drift
- [x] **Task 31** *(DONE)*: Add static on-device memory footprint estimator (weights, KV/recurrent state by context length, and decode activation peak)
  - Compute component weight residency, context-parameterized state memory (Global KV, fixed-cap SWA ring buffer, zero-overhead KV-Shared layers, constant GatedDeltaNet recurrent state at e.g. 4K / 32K / `default_ctx`), and canonical `decode` subgraph liveness-based peak activation bytes in `src/arch.rs`
  - Expose structured estimates in `ArchitectureReport` JSON and `parse-litertlm arch` terminal tables with unit tests

## v0.7: Interactive Visualization, Multimodal Recovery & Robustness

- [x] **Task 32** *(DONE)*: Modularize `src/arch.rs` and `src/export.rs` along real responsibility boundaries ahead of v0.7 feature additions
  - Split `src/arch.rs` into `src/arch/{mod,types,pipeline,lm,vision,quant,memory,tests}.rs` and `src/export.rs` into `src/export/{mod,summary,arch_text,dot,tests}.rs` while preserving 100% public crate API compatibility
- [x] **Task 33** *(DONE)*: Add zero-dependency single-file interactive HTML architecture explorer (`arch --html <FILE>`) with Level 1->2->3 click-to-zoom
  - Leverage recovered `[start_op, end_op)` layer/block anchors and `ModelDag` subgraphs to emit an offline self-contained HTML report (System Pipeline -> Layer Schedule -> Subgraph Op DAG drill-down + quantization breakdown)
  - Optionally support exporting Google AI Edge Model Explorer compatible JSON graphs (`arch --model-explorer-json <FILE>`)
- [x] **Task 34** *(DONE)*: Recover deep block structure for `AudioEncoder`, `MtpDrafter`, and multimodal adapters plus `audio_config` HF reconciliation
  - Extend `ArchitectureReport` to recover layer/projection structures for Audio Encoders (e.g. Gemma 3n/4 Conformer), MTP Drafters, and Vision/Audio Adapters
  - Add `audio_config` parsing and tri-state reconciliation in `src/hf_config.rs` with synthetic regression tests
- [x] **Task 35** *(DONE)*: Add `cargo-fuzz` targets and adversarial binary corpus for parser hardening
  - Fuzz `parse_litertlm_bytes`, `parse_tflite_bytes`, `decode_hf_tokenizer_zlib`, and `decode_sp_tokenizer` to guard against panics, integer overflows, and memory-amplification bombs on untrusted inputs
- [x] **Task 36** *(DONE)*: Publish cross-platform prebuilt release artifacts and verify `crates.io` packaging
  - Build and attach macOS (arm64/x64), Linux (x64/arm64), and Windows (x64) release archives with SHA-256 checksums in `.github/workflows/build.yml`
  - Verify `cargo package --list` excludes unnecessary large assets and passes clean dry-run packaging

## Deferred / Non-Goals (Current Version)

Items intentionally excluded from active milestones, with concrete re-evaluation gates:

- **Container writing / repacking / TFLite graph surgery**: Out of scope for a read-only zero-copy parser and auditor; re-evaluate as a separate subcommand/crate only when offline metadata patching or section pruning without Python becomes a concrete requirement.
- **Multi-threaded (`rayon`) section parsing**: Single-threaded parsing already completes 27.38 GiB Qwen4-35B-A3B in `0.36s`; re-evaluate only if real-model profiling shows single-file parse latency `> 1.0s` with `> 50%` spent in multi-section or multi-subgraph loops.
- **Plugin / trait-registry abstraction for `arch.rs`**: Only one IR frontend (LiteRT-LM / TFLite) exists today; re-evaluate only when adding a second real IR frontend (e.g., GGUF or ONNX) targeting the same Level-4 `ArchitectureReport`.
- **Non-LLM metadata proto sections (`EmbeddingMetadataProto`, `Text2SpeechMetadataProto`, `Speech2TextMetadataProto`, `Text2ImageMetadataProto`, `Any2AnyMetadataProto`)**: Currently preserved as typed section directory entries; add `prost` payload decoders on demand once real `.litertlm` specimens carrying those sections are available for verification.
