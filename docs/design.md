# `parse-litertlm` Design Specification (v0.1 – v0.5)

## 1. Objective & Scope

`parse-litertlm` is a pure-Rust library and CLI tool for zero-copy binary inspection and **complete 3-layer hierarchical DAG extraction** from `.litertlm` model containers (including modern LiteRT-LM models such as Gemma 3n/4 and Qwen3.5/4-35B-A3B MoE + Gated DeltaNet hybrids).

### In Scope (v0.1)
- Pure-Rust, zero Python / zero C++ runtime dependency parser.
- Outer `.litertlm` container parsing (exact 32-byte prefix + `LiteRTLMMetaData` FlatBuffers + `SectionObject` directory + optional SHA-256 verification).
- Inner `.tflite` zero-copy DAG extraction across all `TFLiteModel` sections:
  - `SignatureDef` entry points and named tensor ports.
  - Full `SubGraph` tensor/operator dataflow graphs (handling optional `-1` input slots, `intermediates`, dynamic `shape_signature`, `INT4`/`INT2`, `BlockwiseQuantization`).
  - Dual-track `OperatorCode` resolution (`builtin_code` vs `deprecated_builtin_code`) and dual-track options (`builtin_options` + `builtin_options_2`).
  - Hierarchical cross-subgraph call graph: `STABLEHLO_COMPOSITE` (`decomposition_subgraph_index`), `CALL_ONCE`, `IF`, `WHILE` / `STABLEHLO_WHILE`, `STABLEHLO_CUSTOM_CALL`, `STABLEHLO_REDUCE` / `REDUCE_WINDOW` / `SCATTER`.
  - FlexBuffers decoding for `Operator.custom_options` (e.g. `gated_delta_update`, `moe`) and `StableHLOCompositeOptions.composite_attributes`, with graceful raw-hex fallback for non-FlexBuffers binary payloads (e.g. NPU AOT dispatch blobs).
  - Full weight storage classification: inline `Buffer.data`, v3c appended `Buffer.offset`/`size`, and v3d `ExternalBuffer` -> `ExternalBufferGroup` / `TFLiteWeights` sections (never paging multi-GB external weight data into heap).
- Exporters & CLI:
  - `inspect`: concise human-readable terminal summary (sections, metadata, per-model signatures, subgraphs, call graph, op histogram, weight layout).
  - `dag`: lossless JSON serialization of the complete 3-layer `ContainerDag` IR.
  - `dot`: Graphviz `.dot` exporter with subgraph selection, composite folding/expansion, constant weight folding/expansion, and operator range slicing (`start..end`).

### Out of Scope (v0.1)
- Container writing / repacking / `LlmMetadataProto` patching (deferred to v0.2).
- TFLite graph surgery / FlatBuffers `--gen-object-api` round-tripping.
- Interactive TUI (`ratatui`) and C ABI / inference runtime FFI.

---

## 2. Upstream Binary Specification

### 2.1 Outer `.litertlm` Container
Verified against `google-ai-edge/LiteRT-LM` (`schema/core/litertlm_header.h`, `schema/core/litertlm_read.cc`, `schema/core/litertlm_header_schema.fbs`):

| Byte Range | Type | Description |
| :--- | :--- | :--- |
| `[0, 8)` | `[u8; 8]` | Magic bytes: `"LITERTLM"` (`4c 49 54 45 52 54 4c 4d`) |
| `[8, 12)` | `u32` LE | `major` format version (currently `1`) |
| `[12, 16)` | `u32` LE | `minor` format version (currently up to `9`) |
| `[16, 20)` | `u32` LE | `patch` format version |
| `[20, 24)` | `[u8; 4]` | Reserved padding (4 bytes) |
| `[24, 32)` | `u64` LE | `header_end_offset` (`>= 32`, `<= file_len`) |
| `[32, header_end_offset)` | FlatBuffers | Root table `litert.lm.schema.LiteRTLMMetaData` |
| `[begin_offset, end_offset)` | Raw bytes | Each section in `section_metadata.objects` (16 KiB aligned boundaries) |

- `SectionObject.items` holds `KeyValuePair` entries such as `model_type` (e.g. `tf_lite_prefill_decode`, `tf_lite_vision_encoder`), `backend_constraint`, and `sha256` (64 lowercase hex chars over `[begin_offset, end_offset)`; 64 `'0'` chars means placeholder/unset).
- Unknown `AnySectionDataType` values are preserved as `Unknown(u8)` for forward compatibility with Nightly schemas.

### 2.2 Inner `.tflite` FlatBuffers
Verified against `google-ai-edge/LiteRT` (`tflite/converter/schema/schema.fbs`, v3c / v3d):
- File identifier `"TFL3"` at bytes `[4, 8)` of the `TFLiteModel` section slice.
- `OperatorCode` resolution: if `builtin_code != BuiltinOperator::ADD` (0) or `deprecated_builtin_code == 127` (`PLACEHOLDER_FOR_GREATER_OP_CODES`), use `builtin_code`; otherwise fall back to `deprecated_builtin_code`.
- `Tensor` storage resolution priority:
  1. `tensor.external_buffer() != 0` -> lookup `ExternalBuffer` by `id` in `model.external_buffers()` and resolve group name from `model.external_buffer_groups()`.
  2. `buffer.offset() > 0 && buffer.size() > 0` -> v3c appended weight slice within the `.tflite` section (`offset + size` checked against overflow).
  3. `buffer.data()` present and non-empty -> inline constant bytes inside the FlatBuffer.
  4. Otherwise -> dynamic activation / state tensor (`TensorStorage::None`).

---

## 3. Module Architecture

```text
src/
├── lib.rs            # Public crate API & high-level entrypoints
├── main.rs           # `parse-litertlm` CLI (`inspect`, `arch`, `dag`, `dot`) with streaming JSON
├── error.rs          # `ParseError` (thiserror, zero unwrap in prod code)
├── schema/           # Checked-in `flatc --rust` bindings (no build-time flatc dep)
│   ├── mod.rs
│   ├── litertlm_header_schema_generated.rs
│   └── tflite_schema_generated.rs
├── container.rs      # `.litertlm` 32B prefix + FlatBuffers header + mmap wrapper
├── proto.rs          # Pure-Rust `prost` decoders for `LlmMetadataProto` & `ExecutorMetadataProto`
├── tokenizer.rs      # Streaming `HF_Tokenizer_Zlib` (`flate2`) & `SP_Tokenizer` (`prost`) decoders
├── dag.rs            # Lossless 3-layer DAG IR types (`Serialize` + `Deserialize`)
├── tflite.rs         # Zero-copy TFLite -> ModelDag parser + FlexBuffers + 80 BuiltinOptions
├── arch.rs           # Level-4 semantic architecture recovery + multi-backend selection
├── hf_config.rs      # Offline HuggingFace `config.json` parser & tri-state reconciliation
└── export.rs         # Terminal summary formatters + Graphviz `.dot` exporters (op & arch)
schemas/
├── litertlm_header_schema.fbs
└── tflite_schema.fbs
scripts/
└── gen_schemas.sh    # Reproducible schema regeneration script
```

### Core Library API
- `parse_litertlm_file(path: impl AsRef<Path>, options: &ParseOptions) -> Result<ContainerDag, ParseError>`
- `parse_litertlm_bytes(bytes: &[u8], options: &ParseOptions) -> Result<ContainerDag, ParseError>`
- `parse_tflite_bytes(bytes: &[u8], options: &ParseOptions) -> Result<ModelDag, ParseError>`
- `export::format_summary(dag: &ContainerDag) -> String`
- `export::to_dot(model: &ModelDag, options: &DotOptions) -> Result<String, ParseError>`

---

## 4. v0.2 Architecture Recovery & Config Reconciliation

v0.2 adds a **Layer-4 semantic architecture recovery layer** on top of the lossless 3-layer `ContainerDag`, designed for model visualizers and forensic architecture analysis without hardcoding model-family lookup tables.

### 4.1 Design Principles
- **Evidence-first**: Every recovered field (layer count, mixer type, head counts, MoE routing, residual streams, quantization) is derived directly from binary tensors, operators, FlexBuffers attributes, and `ExecutorMetadataProto` / `LlmMetadataProto`. Unknown sub-blocks are reported explicitly as `Unknown` with their raw op list.
- **Binary truth vs. upstream config truth**: Optional `--config <config.json | repo_dir>` reconciliation never silently overwrites binary facts. Every compared field is classified as `Match`, `Divergence`, `ConfigOnly`, or `BinaryOnly`.
- **Click-to-zoom linkage**: Every recovered layer and sub-block records its exact `[start_op, end_op)` range in the canonical subgraph so visualizers can jump seamlessly from Level 1 (System Pipeline) -> Level 2 (Architecture Blocks) -> Level 3 (TFLite Primitive Ops).

### 4.2 New Modules
- `src/proto.rs` (extended): Decode multimodal preprocessor fields (`vision` resize/patchify/normalization, `audio` sample rate/Mel bins) from `GenericModel`, `Gemma3`, `Gemma3N`, `Gemma4`, `FastVlm`, and `Lfm2`.
- `src/arch.rs`:
  - `analyze_architecture(dag: &ContainerDag) -> ArchitectureReport`
  - **System Pipeline**: Maps all container `TFLiteModel` sections (`prefill_decode`, `embedder`, `per_layer_embedder`, `vision_encoder`, `vision_adapter`, `audio_*`, `mtp_drafter`) and infers inter-component tensor edges.
  - **Residual Spine Segmentation**: Walks the residual `ADD` backbone across standard single-stream `[1, 1, D]`, multi-stream hyper-connections `[1, S, D]` (e.g. Qwen4 4-stream `[1, 4, 2048]`), 1-hop reshape residual injections (e.g. Qwen4 PLE), and 2D ViT spines `[N, D]`.
  - **Block Classification**: Recognizes `FullAttention` / `SlidingWindowAttention` (incl. `TYPE_LOCAL_*`, `is_ring_buffer`, Gemma 3n/4 KV-shared layers, 4-Norm Pre+Post, QK-Norm, output gating), `SparseAttention` (Qwen4 QSA + indexer), `GatedDeltaNet` (short conv + `gated_delta_update`), `DenseMlp` (`SwiGLU`/`GeGLU`/`GELU`, fused & unfused), `MoE` (`CUSTOM:moe` + gated shared expert), `PleInjection`, and `NpuDispatchOpaque` (`CUSTOM:DISPATCH_OP`).
  - **Quantization & Parameter Accounting**: Deduplicated unique weight breakdown by `(dtype, quantization_scheme)` with exact bytes and estimated logical parameter counts.
- `src/hf_config.rs`:
  - Offline parser for HuggingFace `config.json` (flat and nested `text_config`/`vision_config`; `audio_config` planned for v0.7) and field-by-field tri-state reconciliation against `ArchitectureReport`.
- `src/export.rs`, `src/lib.rs`, `src/main.rs`:
  - `parse-litertlm arch <FILE> [--config <PATH>] [--json] [--compact] [--all-layers]`
  - `parse-litertlm dot <FILE> [--level op|arch] [--layer <N>]`

---

## 5. v0.3 100% Non-Weight Metadata, Op Topology & Quantization Completeness

v0.3 closes every remaining metadata/topology/quantization gap in the `.litertlm` and inner `.tflite` binary specifications while preserving zero-copy behavior (never paging large model weight buffers into RAM/JSON):

- **Tokenizer Decoding (`src/tokenizer.rs`)**:
  - `HF_Tokenizer_Zlib`: validates the 8-byte `u64` LE uncompressed size prefix (with fallback to raw zlib), decompresses via pure-Rust `flate2` (`rust_backend`, zero C/zlib dependency) with a strict decompressed size cap, and extracts model type (`BPE`/`WordPiece`/`Unigram`), base/added/special/total vocab counts, special token table, and normalizer/pre-tokenizer/post-processor/decoder pipeline types.
  - `SP_Tokenizer`: pure-Rust `prost` decoder for SentencePiece `ModelProto` extracting model type, vocab size, `byte_fallback`, BOS/EOS/UNK/PAD IDs & strings, normalizer spec, and control/special pieces.
  - Cross-resolves `LlmMetadata.start_token` / `stop_tokens` / `pad_token` numeric IDs to readable token text and surfaces embedding vocab padding deltas (`embedding_vocab - tokenizer_vocab`).
- **100% TFLite Structural & Quantization Coverage (`src/dag.rs`, `src/tflite.rs`)**:
  - Decodes all 80 non-empty `BuiltinOptions` and `BuiltinOptions2` tables in `schemas/tflite_schema.fbs` (including `FullyConnectedOptions.quantized_bias_type`/`quant_spec`, `Conv2DOptions`/`TransposeConvOptions.quantized_bias_type`, `GeluOptions.approximate`, `CastOptions`, `ReducerOptions.keep_dims`, `AddOptions`/`SubOptions.pot_scale_int16`, `FakeQuantOptions`, and all StableHLO op options).
  - Extracts `Model.metadata` entries (name, buffer index, size, UTF-8/FlexBuffers/hex preview), `QuantizationParameters` `min`/`max`, `Tensor.sparsity` (`SparsityParameters`), and `Tensor.variant_tensors`.
  - Extracts tiny inline control constants (`TensorStorage::Inline`, `<= 16` elements, `<= 64` bytes, non-weight) such as `RESHAPE` targets, `SLICE` begin/size, `TOPK_V2` `k`, and scalar attention scales so op topology and DOT diagrams display exact runtime control parameters without touching weights.
- **Complete `LlmModelType` Coverage (`src/proto.rs`)**:
  - Decodes remaining audio/image delimiter & Mel parameters on `GenericModel` plus legacy tool-calling fence/regex/constraint fields across `FunctionGemma`, `Gemma4`, `Qwen3`, `Qwen2p5`, `Lfm2`, and `MiniCPM5`.

---

## 6. v0.4 – v0.5 Engineering Hardening, Multi-Backend Support & Performance

- **Qwen4 Audit & CLI Parity (v0.4)**:
  - Added `LlmModelType::Qwen4` (oneof tag `14`, including `temporal_patch_size` / video modality) and forward-compatible fallback on unknown oneof tags in `src/proto.rs`.
  - Surfaced non-standard section attributes (such as `prefer_activation_type`) in `inspect` and `arch`, clarified added vs. special tokenizer headings, and exposed `sampler_params` in `arch` text and JSON outputs.
- **Reconciliation, Bounds & Digest Integrity**:
  - Scaled partial RoPE comparisons (`effective_theta = max_timescale^partial_rotary_factor`) and separated `config.max_position_embeddings`, physical KV cache capacity (annotating alignment slots within `+64`), and `binary.deploy_max_num_tokens`.
  - Unified `--verify-sha256` mismatch reporting to return exit code `2` across `inspect` and `dag`, added physical section bounds validation (`BufferRangeOutOfBounds`) for v3c appended and paired `TFLiteWeights` v3d external buffers, and marked bidirectional `complete` status on `StateFeedbackEdge`.
- **Multi-Backend Architecture Selection (`src/arch.rs`, `src/main.rs`, `src/export.rs`)**:
  - Added `ArchOptions`, `UnselectedComponentVariant`, and `analyze_architecture_with_options`, wiring `--section` and `--backend` to `parse-litertlm arch` (and `--section` into `dot --level arch`).
  - Prevented duplicate-role backend variants (e.g., GPU + NPU `tf_lite_prefill_decode`) from being silently dropped by surfacing unselected variants in both terminal tables and JSON (`unselected_variants`) and annotating Backbone/Vision/PLE headings with section & backend identifiers.
- **IR Round-Tripping & Error Cleanup (`src/error.rs`, `src/*.rs`)**:
  - Removed unconstructed `ParseError::SectionSha256Mismatch`.
  - Derived `serde::Deserialize` across all public IR structs and enums (`#[serde(default)]` on skipped empty/zero fields and lossless 64-bit integer/float ordering on untagged `MetadataValue`).
- **Performance & Memory Optimizations (`src/main.rs`, `src/tokenizer.rs`)**:
  - Replaced buffered `serde_json::to_string(_pretty)` in CLI `dag`/`arch` with streaming 64 KiB `BufWriter` + `serde_json::to_writer(_pretty)`.
  - Replaced full `serde_json::Value` DOM parsing in `decode_hf_tokenizer_zlib` with a streaming `DeserializeSeed` + zero-copy `BorrowedStr` + `IgnoredAny` (skipping `model.merges` and scanning `model.vocab` without heap map allocation). Measured on a 248K-vocab / 247K-merges (8.81 MB) release benchmark: median decode latency dropped `71.09 ms -> 25.48 ms` (**2.79x faster**), and peak RSS dropped `83.71 MB -> 26.61 MB` (**-68.2%**).
- **CI & Release Automation (`.github/workflows/build.yml`, `cliff.toml`)**:
  - Added `tags: ['v*']` trigger for isolated `release` job (`git-cliff` + `action-gh-release@v2`), added `typos` and `cargo deny check` gates, expanded `test` matrix across `ubuntu-latest`, `macos-latest`, and `windows-latest`, and fixed `cliff.toml` `$REPO` URL.

---

## 7. v0.6 Model Comparison & Static On-Device Memory Auditing

- **Model Diff Engine (`src/diff.rs`, `parse-litertlm diff <A> <B>`)**:
  - Supports comparing `.litertlm` vs `.litertlm`, standalone `.tflite` vs `.tflite`, mixed container/standalone comparisons, and single-container cross-backend self-diffs (`--backend-a gpu --backend-b npu` / `--section-a` / `--section-b`).
  - Matches components across backend swaps (`(role, model_type, backend)` -> `(role, model_type)` -> named `role`) rather than emitting noisy remove+add pairs.
  - Reports deltas across container overview, component weights/signatures/attributes, quantization buckets & scale tables, operator histograms & `CUSTOM:DISPATCH_OP` ratio, LM dimensions/layer schedules/per-layer diffs/KV cache roles, metadata drift (`system`, `llm` with SHA-256 template fingerprinting, `executor`, TFLite `Model.metadata`), and tokenizer stats.
  - Supports `--json`, `--compact`, `-o`, and `--fail-on-change` (returning exit code `2` when differences exist, matching `--verify-sha256` audit semantics).
- **Static On-Device Memory Footprint Estimator (`src/arch.rs`, `src/export.rs`)**:
  - Computes deduplicated per-component and total weight residency (`weights_total_bytes`, `component_weights`).
  - Computes context-parameterized state memory (`StateMemorySummary`, `ContextMemoryPoint`) from canonical `decode` resident state buffers (`state_feedback_edges` + unmatched `TensorRole::State` inputs, avoiding input/output double counting): linear-scaling Global KV (`global_kv_bytes_per_token`), fixed-cap SWA ring buffers (`swa_fixed_cap_bytes`), zero-overhead KV-Shared layers (`kv_shared_layers`), and constant GatedDeltaNet/PLE/conv recurrent states (`recurrent_state_bytes`) evaluated across standard and model-native context points (`4K`, `32K`, `default_ctx`, `max_ctx`).
  - Computes canonical `decode` subgraph top-level liveness-based peak activation bytes (`ActivationPeakEstimate`) by walking operator order and tracking tensor birth/last-consumer lifetimes while excluding constant weights, persistent state buffers, and in-place state update aliases (`odml.cache_update` / `odml.update_kv_cache` / `gated_delta_update`).

---

## 8. v0.7 Interactive Visualization, Multimodal Recovery & Robustness

- **Responsibility-Based Modularization (`src/arch/`, `src/export/`)**:
  - Split `src/arch.rs` into `src/arch/{mod,types,pipeline,quant,lm,vision,multimodal,memory,tests}.rs` and `src/export.rs` into `src/export/{mod,summary,arch_text,dot,html,tests}.rs` while preserving 100% public crate API backward compatibility.
- **Zero-Dependency Single-File Interactive HTML Explorer & Model Explorer JSON (`src/export/html.rs`, `src/export/explorer_template.html`)**:
  - `arch --html <FILE>` emits an offline self-contained HTML workbench (light/dark themes, zero external CDN/network references, strict `<script type="application/json">` escaping, DOM-builder rendering without unsafe `innerHTML`) supporting Level 1 (System Pipeline) -> Level 2 (Layer Schedule & Multimodal Blocks) -> Level 3 (Pan/Zoom Sugiyama-style Op DAG sliced by `[start_op, end_op)` with composite decomposition drill-in).
  - `arch --model-explorer-json <FILE>` (and the browser's built-in download action) exports Google AI Edge Model Explorer compatible `ModelExplorerCollection` JSON graphs with semantic `/` layer and sub-block namespaces (`language_model/layer_XX/{mixer,ffn}`, `vision_encoder/layer_XX/{attn,mlp}`, `audio_encoder/layer_XX/{ffn1,attn,conv,ffn2}`, `mtp_drafter/layer_XX/{mixer,ffn}`).
- **Deep Multimodal & Speculative Drafter Recovery (`src/arch/multimodal.rs`, `src/hf_config.rs`)**:
  - Recovers `AudioEncoderArch` (Conformer Macaron `FFN1 -> Attn -> DepthwiseConv -> FFN2` and Transformer audio encoders, stem subsampling conv count, conv kernel size, heads/FFN/norms), `MtpDrafterArch` (input fusion projections + decoder layers + optional LM head), and `MultimodalAdapterArch` (`VisionAdapter`/`AudioAdapter` dims, pooling ops, activations, norms, projections).
  - Extends `src/hf_config.rs` with `HfAudioConfig` parsing (Gemma 3n/4 Conformer and Whisper/Qwen audio keys) and tri-state `audio.*` reconciliation.
- **Fuzzing, Parser Hardening & Release Automation (`fuzz/`, `tests/adversarial_corpus.rs`, `.github/workflows/build.yml`)**:
  - Hardened binary parsers against FlatBuffer DAG bombs (input-proportional `VerifierOptions`), FlexBuffer node bombs (`FLEXBUFFER_MAX_NODES = 4096`), `usize::MAX` tokenizer vocab ID overflow, and tiny-input huge-header pre-allocation bombs.
  - Added 4 standalone `cargo-fuzz` targets (`parse_litertlm`, `parse_tflite`, `decode_hf_tokenizer`, `decode_sp_tokenizer`), checked-in adversarial seed corpus, and stable-Rust deterministic regression + real 129 MiB zlib bomb tests in `tests/adversarial_corpus.rs`.
  - Added 5-target prebuilt release build matrix (`aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`) with `SHA256SUMS.txt` and `crates.io` `cargo package --locked` CI verification.

---

## 9. Verification & Testing Strategy

- **Unit & Integration Tests (synthetic binary fixtures)**:
  - Programmatically construct genuine FlatBuffers binary `.litertlm` files using `flatbuffers::FlatBufferBuilder` and `flexbuffers::Builder`, covering:
    - Exact 32-byte header prefix, system metadata (multiple `VData` types), multi-section layout (`LlmMetadataProto`, multiple `TFLiteModel` sections, `TFLiteWeights` section, unknown future section type), and SHA-256 verification (valid, placeholder, mismatch).
    - TFLite v3d `ExternalBuffer` + `ExternalBufferGroup`, v3c appended `Buffer.offset`/`size`, and inline `Buffer.data`.
    - `STABLEHLO_COMPOSITE` (`builtin_options_2`) with `decomposition_subgraph_index` and FlexBuffers `composite_attributes`.
    - `CUSTOM` ops (e.g. `gated_delta_update`, `moe`) with both valid FlexBuffers `custom_options` and raw non-FlexBuffers binary payloads.
    - Control flow subgraph calls (`IF`, `WHILE`, `CALL_ONCE`) and optional `-1` inputs.
    - Adversarial / malformed inputs: truncated header, bad magic, unsupported major version, `header_end_offset < 32`, `begin_offset > end_offset`, `u64` overflow in `offset + size`, invalid FlatBuffers verifier failure.
- **Quality Gates**:
  - `cargo fmt -- --check`
  - `cargo clippy --all-targets --all-features --tests --benches -- -D warnings`
  - `cargo nextest run --all-features`
  - `typos`
  - `cargo deny check`
