# `parse-litertlm`

Pure-Rust, zero-copy binary parser and **3-layer hierarchical DAG extractor** for `.litertlm` model containers (and standalone `.tflite` files) — with zero Python and zero C++ runtime dependencies.

Designed to inspect modern LiteRT-LM bundles including multi-section multimodal models (Gemma 3n / Gemma 4) and 35B+ hybrid linear-attention + MoE models (Qwen3.5 / Qwen4-35B-A3B) via read-only `mmap` without paging multi-GB `TFLiteWeights` sections into memory.

## Features

- **Exact `.litertlm` container & metadata parser** (`src/container.rs`, `src/proto.rs`):
  - Validates the 32-byte prefix (`LITERTLM` magic, SemVer `major.minor.patch`, 4-byte padding, `header_end_offset`), FlatBuffers `LiteRTLMMetaData`, all `AnySectionDataType` variants (including `TFLiteWeights` and forward-compatible `Unknown(u8)`), typed `VData` key-value attributes, and optional SHA-256 verification.
  - Pure-Rust protobuf decoding (via `prost`, no `protoc` required) for `LlmMetadataProto` (model type, context length, stop/start tokens, sampler params, thinking channels, Jinja chat template) and `ExecutorMetadataProto` (authoritative `state_buffers` including KV Cache and `TYPE_LINEAR_ATTENTION` states, attention mask settings, and NPU flags).
- **Complete 3-layer hierarchical DAG IR** (`src/dag.rs`, `src/tflite.rs`):
  - **Container layer**: sections directory, `TFLiteModel` sections, `TFLiteWeights` references, decoded `LlmMetadata` and `ExecutorMetadata`.
  - **Model layer**: `SignatureDef` ports, authoritative cross-step `state_feedback_edges` (`prefill` -> `decode` -> next `decode`), `ExternalBufferGroup`s, operator histogram, physically deduplicated weight breakdown (inline vs v3c appended `Buffer.offset`/`size` vs v3d `ExternalBuffer`), and explicit cross-subgraph call graph (`STABLEHLO_COMPOSITE`, `CALL_ONCE`, `IF`, `WHILE` / `STABLEHLO_WHILE`, `STABLEHLO_CUSTOM_CALL`, `STABLEHLO_REDUCE` / `REDUCE_WINDOW` / `SCATTER` / `SORT` / `CASE`).
  - **Subgraph layer**: tensors (roles including `State` for KV Cache / Gated DeltaNet recurrent & conv states, dynamic `shape_signature`, `INT4` / `INT2` / `FP8`, `BlockwiseQuantization` / `MultiAxisQuantization`), operators (dual-track `OperatorCode`, `BuiltinOptions` + `BuiltinOptions2`, FlexBuffers decoding for `CUSTOM` and `StableHLOComposite` attributes with raw-hex fallback), and explicit directed dataflow edges.
- **Exporters & CLI** (`src/export.rs`, `src/main.rs`):
  - `inspect`: human-readable terminal summary.
  - `dag`: lossless JSON export of the full 3-layer DAG.
  - `dot`: Graphviz `.dot` export with subgraph/signature selection, composite cluster expansion, weight folding/expansion, and `--op-range` slicing.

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
```

Standalone `.tflite` files (detected via the `"TFL3"` identifier) are also accepted by `inspect`, `dag`, and `dot`.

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
