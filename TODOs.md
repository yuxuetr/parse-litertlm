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
- [ ] **Task 12** *(TODO)*: Implement offline HuggingFace `config.json` parser and tri-state field reconciliation (`src/hf_config.rs`) with unit tests
- [ ] **Task 13** *(TODO)*: Add `parse-litertlm arch` subcommand, architecture text/DOT exporters (`dot --level arch` and `dot --layer <N>`), and update `README.md`
- [ ] **Task 14** *(TODO)*: Verify end-to-end against `Qwen3-0.6B`, `Nanbeige4.1-3B`, `Qwen4-35B-A3B` (and synthetic Gemma + `config.json` fixtures) and pass all quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`, 0 `unwrap`/`expect`)
