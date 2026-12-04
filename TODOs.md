# TODOs: parse-litertlm v0.1

## Tasks

- [x] **Task 1** *(DONE)*: Initialize Git baseline on `main` and create `feat/parse-litertlm-dag` branch
- [x] **Task 2** *(DONE)*: Write design specification (`docs/design.md`) and `TODOs.md`
- [x] **Task 3** *(DONE)*: Fetch upstream `.fbs` schemas (`LiteRT-LM` + `LiteRT`), install matching `flatc`, generate Rust bindings in `src/schema/`, and configure `Cargo.toml`
- [x] **Task 4** *(DONE)*: Implement `error.rs` and `.litertlm` container parser (`container.rs`) with unit tests covering 32B prefix, sections, metadata, bounds checks, and SHA-256
- [x] **Task 5** *(DONE)*: Implement 3-layer DAG IR (`dag.rs`) and zero-copy TFLite hierarchical DAG parser (`tflite.rs`) with FlexBuffers decoding, composite/control-flow call graphs, and v3c/v3d weight storage tests
- [x] **Task 6** *(DONE)*: Implement terminal summary + Graphviz `.dot` exporters (`export.rs`), library facade (`lib.rs`), and CLI binary (`main.rs`) with end-to-end tests
- [x] **Task 7** *(DONE)*: Run full quality gates (`fmt`, `clippy`, `nextest`, `typos`, `deny`) and update `README.md`
- [x] **Task 8** *(DONE)*: Add pure-Rust `ExecutorMetadataProto` & `LlmMetadataProto` decoders (`proto.rs`), authoritative state buffer binding (`state_feedback_edges`), and verify against `litert-lm-peek` on `Qwen3-0.6B`
