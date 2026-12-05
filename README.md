# `parse-litertlm`

Pure-Rust, zero-copy binary parser and **3-layer hierarchical DAG extractor** for `.litertlm` model containers (and standalone `.tflite` files) — with zero Python and zero C++ runtime dependencies.

Designed to inspect modern LiteRT-LM bundles including multi-section multimodal models (Gemma 3n / Gemma 4) and 35B+ hybrid linear-attention + MoE models (Qwen3.5 / Qwen4-35B-A3B) via read-only `mmap` without paging multi-GB `TFLiteWeights` sections into memory.

## Features

- **Exact `.litertlm` container & metadata parser** (`src/container.rs`, `src/proto.rs`):
  - Validates the 32-byte prefix (`LITERTLM` magic, SemVer `major.minor.patch`, 4-byte padding, `header_end_offset`), FlatBuffers `LiteRTLMMetaData`, all `AnySectionDataType` variants (including `TFLiteWeights` and forward-compatible `Unknown(u8)`), typed `VData` key-value attributes, and optional SHA-256 verification.
  - Pure-Rust protobuf decoding (via `prost`, no `protoc` required) for `LlmMetadataProto` (model type, complete `LlmModelType` multimodal vision/audio preprocessors & legacy tool-call configs, context length, stop/start/pad/suppress tokens, sampler params, thinking channels, role-based `prompt_templates`, Jinja chat template) and `ExecutorMetadataProto` (authoritative `state_buffers` including KV Cache and `TYPE_LINEAR_ATTENTION` states, attention mask settings, and NPU flags).
  - Pure-Rust bundled tokenizer decoding (`src/tokenizer.rs`) for both `HF_Tokenizer_Zlib` (`flate2` `rust_backend` with 8-byte uncompressed length header + BPE/WordPiece/Unigram vocab & pipeline summary) and `SP_Tokenizer` (SentencePiece `ModelProto` via `prost`), resolving numeric stop/start/pad/multimodal token IDs directly to readable token text.
- **Complete 3-layer hierarchical DAG IR** (`src/dag.rs`, `src/tflite.rs`):
  - **Container layer**: sections directory, `TFLiteModel` sections, `TFLiteWeights` references, decoded `LlmMetadata`, `ExecutorMetadata`, and `TokenizerInfo`.
  - **Model layer**: `Model.metadata` entries (auto-decoded UTF-8 text / FlexBuffers / hex preview), `SignatureDef` ports, authoritative cross-step `state_feedback_edges` (`prefill` -> `decode` -> next `decode`), `ExternalBufferGroup`s, operator histogram, physically deduplicated weight breakdown (inline vs v3c appended `Buffer.offset`/`size` vs v3d `ExternalBuffer`), and explicit cross-subgraph call graph (`STABLEHLO_COMPOSITE`, `CALL`, `CALL_ONCE`, `IF`, `WHILE` / `STABLEHLO_WHILE`, `STABLEHLO_CUSTOM_CALL`, `STABLEHLO_REDUCE` / `REDUCE_WINDOW` / `SCATTER` / `SORT` / `CASE`).
  - **Subgraph layer**: tensors (roles including `State` for KV Cache / Gated DeltaNet recurrent & conv states, dynamic `shape_signature`, `INT4` / `INT2` / `FP8`, `QuantizationParameters` scales/zero_points/min/max + `BlockwiseQuantization` / `MultiAxisQuantization`, `Tensor.sparsity`, `Tensor.variant_tensors`, and tiny inline control/shape/scalar constants `<= 16` elems / `<= 64B` without ever reading model weights), operators (dual-track `OperatorCode`, all 80 non-empty TFLite `BuiltinOptions` + `BuiltinOptions2` tables, FlexBuffers decoding for `CUSTOM` and `StableHLOComposite` attributes with raw-hex fallback), and explicit directed dataflow edges.
- **Level-4 semantic architecture recovery & HF config reconciliation** (`src/arch.rs`, `src/hf_config.rs`):
  - Recovers Level-1 multi-model system pipeline (`prefill_decode`, `embedder`, `per_layer_embedder`, `vision_encoder`, `vision_adapter`, `audio_*`, `mtp_drafter`) with inferred inter-component tensor edges and multimodal preprocessor specs (`LlmModelType`).
  - Traces the residual backbone across standard `[1, 1, D]` decoders, multi-stream hyper-connections (e.g., Qwen4 4-stream `[1, 4, 2048]`), 1-hop reshape PLE injections, and 2D ViT spines.
  - Classifies per-layer token mixers (`FullAttention`, `SlidingWindowAttention` + ring buffer, Gemma 3n/4 KV-Shared layers, `SparseAttention` QSA + indexer, `GatedDeltaNet`, NPU `DISPATCH_OP`), FFNs (`SwiGLU`, `GeGLU`, `GELU`, `MoE` + gated shared expert), Gemma 4-Norm (Pre+Post), and deduplicated quantization/parameter accounting (excluding quantization scale tables from parameter counts).
  - Offline `--config <config.json | repo_dir>` reconciliation produces a tri-state audit (`Match` / `Divergence` / `ConfigOnly` / `BinaryOnly`) without ever silently overwriting binary facts.
- **Exporters & CLI** (`src/export.rs`, `src/main.rs`):
  - `inspect`: human-readable terminal summary.
  - `arch`: high-level architecture report (terminal text or visualizer-ready `ArchitectureReport` JSON) with optional `--config` reconciliation.
  - `dag`: lossless JSON export of the full 3-layer DAG.
  - `dot`: Graphviz `.dot` export at op level (with subgraph/signature selection, `--layer <N>`, composite expansion, weight folding/expansion, `--op-range`) or architecture level (`--level arch`).

## Quick Start

```bash
# Build release binary (no external flatc required; bindings are checked in)
cargo build --release

# 1. Inspect container sections, signatures, subgraphs, call graph, and op stats
cargo run --release -- inspect model.litertlm

# List every composite decomposition subgraph instead of grouping by family
cargo run --release -- inspect model.litertlm --all-subgraphs

# Also print the full Jinja prompt template from LlmMetadataProto
cargo run --release -- inspect model.litertlm --show-template

# Optional: verify SHA-256 digests recorded in section attributes
cargo run --release -- inspect model.litertlm --verify-sha256

# 2. Export the complete lossless 3-layer DAG as JSON
cargo run --release -- dag model.litertlm -o model_dag.json

# Filter to a specific TFLiteModel section and emit compact JSON
cargo run --release -- dag model.litertlm --section 3 --compact -o prefill_decode.json

# 3. Export a subgraph as Graphviz DOT (select by subgraph index, name, or SignatureDef key)
cargo run --release -- dot model.litertlm --subgraph decode -o decode.dot

# Expand STABLEHLO_COMPOSITE decomposition subgraphs and slice ops 0..64
cargo run --release -- dot model.litertlm \
  --subgraph decode \
  --expand-composites \
  --op-range 0..64 \
  -o decode_slice.dot
# 4. Recover high-level neural architecture (system pipeline, layers, quant, params)
cargo run --release -- arch model.litertlm

# Reconcile against a local HuggingFace config.json (or model repo directory) and export JSON
cargo run --release -- arch model.litertlm --config /path/to/hf_repo/config.json --json -o arch.json

# 5. Export high-level architecture DOT or zoom straight into Layer 3 op-level DOT
cargo run --release -- dot model.litertlm --level arch -o arch.dot
cargo run --release -- dot model.litertlm --layer 3 -o layer3.dot
```

Standalone `.tflite` files (detected via the `"TFL3"` identifier) are also accepted by `inspect`, `arch`, `dag`, and `dot`.

## Library Usage

```rust
use parse_litertlm::{DotOptions, ParseOptions, export, parse_litertlm_file};

fn inspect_model(path: &str) -> Result<(), parse_litertlm::ParseError> {
  let dag = parse_litertlm_file(path, &ParseOptions::default())?;
  println!("{}", export::format_summary(&dag));

  if let Some(model) = dag.models.first() {
    let dot = export::to_dot(model, &DotOptions::default())?;
    println!("{dot}");
  }
  Ok(())
}
```

## Updating Upstream FlatBuffers Schemas

Generated Rust bindings live in `src/schema/` so standard builds need no `flatc` installation. To refresh from upstream `LiteRT-LM` and `LiteRT` schemas (using `flatc` matching the `flatbuffers` crate version in `Cargo.toml`):

```bash
FETCH=1 ./scripts/gen_schemas.sh
```

## Development & Quality Checks

```bash
cargo fmt -- --check
cargo clippy --all-targets --all-features --tests --benches -- -D warnings
cargo nextest run --all-features
typos
cargo deny check
```
