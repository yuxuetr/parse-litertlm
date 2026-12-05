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
- [ ] **Task 22** *(TODO)*: Display non-standard section attributes (especially `prefer_activation_type`, e.g., `float16` on `tf_lite_prefill_decode`) in `parse-litertlm inspect` and `parse-litertlm arch` terminal tables
- [ ] **Task 23** *(TODO)*: Clarify tokenizer token-list heading in `src/export.rs` (currently prints `special_tokens (33)` while summary says `added=33, special=27`, because 6 FIM/repo tokens have `special=false`)
- [ ] **Task 24** *(TODO)*: Surface `sampler_params` (`TOP_P`/`k`/`p`/`temperature`) in `parse-litertlm arch` report and `arch --json` output for parity with `inspect`, `litert-lm-peek`, and `litert-lm describe`
