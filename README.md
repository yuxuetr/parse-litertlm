# `parse-litertlm`

[![CI](https://github.com/yuxuetr/parse-litertlm/actions/workflows/build.yml/badge.svg)](https://github.com/yuxuetr/parse-litertlm/actions/workflows/build.yml)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**English** | [简体中文](README_CN.md)

**Pure-Rust, zero-copy binary parser, 3-layer hierarchical DAG extractor, neural architecture recoverer, and quantization auditor for `.litertlm` (LiteRT-LM) containers and standalone `.tflite` models** — with zero Python and zero C++ runtime dependencies.

Modern on-device `.litertlm` bundles can exceed **27 GiB** across multiple `TFLiteModel` sub-models, external `TFLiteWeights` sections, `LlmMetadataProto`, `ExecutorMetadataProto`, and bundled tokenizers. `parse-litertlm` opens files via read-only `mmap` and extracts **100% of non-weight metadata, operator topology, neural architecture structure, and quantization accounting in milliseconds** without paging model weight bytes into memory.

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch.light.svg">
  <img alt="Rust parse-litertlm 0.7.0 binary parser and neural architecture recovery architecture diagram: read-only mmap inputs (.litertlm bundle skipping bulk weights by default unless --verify-sha256 is set, standalone .tflite via TFL3, and optional local HF config.json) feed Binary Decoders (Container Parser, Protobuf Decoders, Tokenizer Decoders with unidirectional token ID resolution, and TFLite Parser decoding 80 non-deprecated, non-empty option tables) to construct the nested 3-layer structured DAG IR (ContainerDag enclosing ModelDag enclosing SubgraphDag, plus container metadata). Direct DAG outputs serve inspect, dag JSON (ContainerDag or ModelDag), and default dot --level op; Level-4 Semantic Architecture Recovery (src/arch/) consumes ContainerDag or standalone ModelDag to produce ArchitectureReport with quantization audit, static memory_estimate, multimodal Audio/MTP/Adapters, and optional 4-status HF Config Reconciliation (src/hf_config.rs), feeding dot (--level arch/--layer), arch (text/JSON/--html/--model-explorer-json with selected ModelDags), and diff A B (src/diff.rs)." src="docs/assets/arch.light.svg" width="100%">
</picture>

*Figure: `parse-litertlm` 0.7.0 Architecture Diagram (Read-Only `mmap` → Binary Decoders → Nested `ContainerDag`/`ModelDag`/`SubgraphDag` IR → Level-4 Arch, Memory & HF Check → `inspect` / `dag` / `dot` / `arch` / `diff`).*

---

## `.litertlm` & `.tflite` Binary Format

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/litertlm-and-tflite.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/litertlm-and-tflite.light.svg">
  <img alt="Relationship between a model.litertlm container and a standalone model.tflite file: model.litertlm packs a 32-byte fixed prefix, FlatBuffers LiteRTLMMetaData header directory, and sections (TFLiteModel, TFLiteWeights, SP_Tokenizer/HF_Tokenizer_Zlib, LlmMetadataProto, ExecutorMetadataProto, and other optional task metadata); each TFLiteModel section shares the exact same tflite.Model binary format as standalone model.tflite." src="docs/assets/litertlm-and-tflite.light.svg" width="100%">
</picture>

*Figure: Relationship between `.litertlm` containers and standalone `.tflite` models (open any SVG directly to click through to schema definitions).*

<details>
<summary><b>Worked Example 1: Inside <code>model.tflite</code> (Inline Weights &amp; Buffer Indexing)</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/model-tflite-structure.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/model-tflite-structure.light.svg">
  <img alt="model.tflite nested structure worked example: bias-free FULLY_CONNECTED operator in subgraphs[0] reads input tensor [0] (FLOAT32 [1,4], buffer=0) and weight tensor [1] (FLOAT32 [3,4], buffer=1) and writes output tensor [2] (FLOAT32 [1,3], buffer=0); tensor [1] indexes model-level buffers[1] (48 bytes inline Buffer.data), operator [0] selects FULLY_CONNECTED v1 via operator_codes[0], with optional signature_defs, metadata, external_buffers, and appended Buffer.offset/size." src="docs/assets/model-tflite-structure.light.svg" width="100%">
</picture>

*Figure: Nested `tflite.Model` layout for a bias-free `FULLY_CONNECTED` layer (`y = x · Wᵀ`) using inline `Buffer.data` weights.*

</details>

<details>
<summary><b>Worked Example 2: External Weights Resolution (<code>TFLiteModel</code> → <code>TFLiteWeights</code>)</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/litertlm-external-weights.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/litertlm-external-weights.light.svg">
  <img alt="How a TFLiteModel section resolves weight bytes in a paired TFLiteWeights section within the same .litertlm container: section directory pairs #2 TFLiteModel [49152, 53248) and #3 TFLiteWeights [65536, 69632) primarily by model_type; operators[0] input slot 1 references tensors[1] (buffer=0 empty sentinel, external_buffer=17), which looks up external_buffers[0] by ID (id=17, group=0 -> external_buffer_groups[0].name='tflite_weights', offset=128, length=48) to slice [65664, 65712) in the file." src="docs/assets/litertlm-external-weights.light.svg" width="100%">
</picture>

*Figure: End-to-end byte-range resolution from `operators[0]` → `tensors[1].external_buffer` → `external_buffers[]` + `external_buffer_groups[]` → paired `TFLiteWeights` section `[65664, 65712)`.*

</details>

<details>
<summary><b>Complete Blueprint: Full <code>.litertlm</code> Container &amp; Schema Reference (All 14 Section Types)</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/format.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/format.light.svg">
  <img alt="Complete LiteRT-LM (.litertlm) binary container nested layout diagram: 32-byte fixed prefix (LITERTLM magic, 3xu32 SemVer, 4B padding, u64 header_end_offset), FlatBuffers LiteRTLMMetaData header (system_metadata and section_metadata directory), and 16 KiB-aligned sections (TFLiteModel[], TFLiteWeights[], SP_Tokenizer, HF_Tokenizer_Zlib, LlmMetadataProto, ExecutorMetadataProto, EmbeddingMetadataProto, Text2SpeechMetadataProto, Speech2TextMetadataProto, Text2ImageMetadataProto, Any2AnyMetadataProto, and GenericBinaryData)." src="docs/assets/format.light.svg" width="100%">
</picture>

*Figure: Complete `.litertlm` Binary Container Nested Structure (32-Byte Fixed Prefix · `LiteRTLMMetaData` Header · 16 KiB-Aligned `TFLiteModel[]`, `TFLiteWeights[]`, Tokenizer & Protobuf Sections — open the SVG directly to click through to schema definitions).*

</details>

---

## Key Capabilities

### 1. Container, Protobuf & Tokenizer Decoding
- **Exact `.litertlm` binary container parser** (`src/container.rs`): validates the 32-byte prefix (`LITERTLM` magic, SemVer `major.minor.patch`, `header_end_offset`), FlatBuffers `LiteRTLMMetaData`, all `AnySectionDataType` variants (including `TFLiteWeights` and forward-compatible `Unknown(u8)`), typed `VData` attributes (including non-standard section attributes such as `prefer_activation_type`), and optional `--verify-sha256` (returning exit code `2` on any digest mismatch in `inspect` and `dag`).
- **100% `LlmMetadataProto` & `ExecutorMetadataProto` decoding** (`src/proto.rs`, pure-Rust `prost`, no `protoc` required):
  - `LlmMetadata`: model type, all `LlmModelType` multimodal vision/audio preprocessors & legacy tool-calling configs (`GenericModel`, `Gemma3`, `Gemma3N`, `Gemma4`, `FunctionGemma`, `Qwen3`, `Qwen2p5`, `Qwen4` with `temporal_patch_size`/video modality, `FastVlm`, `Lfm2`, `MiniCPM5`, `MiniCpmV4`, plus unknown-tag forward-compatible fallback), `max_num_tokens`, start/stop/pad/suppress tokens, `sampler_params` (`TOP_P`/`k`/`p`/`temperature`), reasoning channels, role-based `prompt_templates`, Jinja chat template, and `tool_call_config`.
  - `ExecutorMetadata`: authoritative `state_buffers` (Global/Local KV Cache, `TYPE_LINEAR_ATTENTION` states with `sequence_axis` and min/max lengths), `attention_mask_settings`, and NPU executor flags.
- **Streaming bundled tokenizer decoding & token ID resolution** (`src/tokenizer.rs`):
  - `HF_Tokenizer_Zlib` (pure-Rust `flate2` `rust_backend`, 8-byte LE uncompressed length prefix + 128 MiB safety cap): uses streaming `DeserializeSeed` + zero-copy borrowed strings + `IgnoredAny` (skipping large `model.merges` arrays without building a full JSON DOM) to extract BPE/WordPiece/Unigram model type, base/added/special vocabulary counts, pipeline stages, and special/added token lists.
  - `SP_Tokenizer` (pure-Rust `prost` SentencePiece `ModelProto`): extracts model type, byte fallback, normalizer flags, `bos/eos/unk/pad`, and control/user-defined tokens.
  - Automatically resolves numeric `start_token` / `stop_tokens` / `pad_token` / multimodal token IDs from `LlmMetadataProto` into human-readable token text (e.g., `[248046] ("<|im_end|>")`) and reports embedding vocabulary padding deltas.

### 2. Lossless 3-Layer TFLite DAG Extraction
- **Complete operator option coverage** (`src/tflite.rs`): decodes **all 80 non-empty `BuiltinOptions` (60) and `BuiltinOptions2` (20)** tables from the upstream LiteRT schema (including `FullyConnectedOptions.quantized_bias_type`/`quant_spec`, `GeluOptions.approximate`, `CallOptions` subgraph refs, and all `Stablehlo*` options), plus FlexBuffers decoding for `CUSTOM` and `STABLEHLO_COMPOSITE` attributes with raw-hex fallback for opaque NPU blobs.
- **Full tensor & model metadata**: extracts `Model.metadata` (auto-decoded UTF-8 text / FlexBuffers / hex preview), `QuantizationParameters` (`scale`, `zero_point`, `min`, `max`, `BlockwiseQuantization`, `MultiAxisQuantization`, `CustomQuantization`), `Tensor.sparsity`, `Tensor.variant_tensors`, dynamic `shape_signature`, and authoritative `state_feedback_edges` (with bidirectional `complete` status) across `prefill` -> `decode`.
- **Tiny inline control constants (never weights)**: decodes tiny inline shape/index/scalar constants (`<= 16` elements and `<= 64` bytes, including pure-Rust IEEE-754 `f16` conversion) so reshape shapes (`[1,20,1,128]`), RoPE slices, and attention scales (`0.0884 = 1/sqrt(128)`) appear directly in JSON and Graphviz DOT without ever touching large weight buffers.
- **Physical weight deduplication & bounds validation**: tracks unique inline buffers, v3c appended `Buffer.offset`/`size` spans, and v3d `ExternalBuffer` spans across shared signatures (`prefill_128`, `prefill_1024`, `decode`), validating every appended and paired external weight range against physical section bounds (`BufferRangeOutOfBounds`).
- **Round-trip typed IR & streaming CLI JSON**: all public IR types derive both `serde::Serialize` and `serde::Deserialize`, and CLI `dag`/`arch --json` streams directly through a buffered `BufWriter` without materializing multi-MB JSON strings in memory.

### 3. Semantic Architecture Recovery & Offline HF Config Reconciliation
- **Level-4 architecture recovery** (`src/arch/`):
  - **System pipeline & multi-backend selection**: classifies `prefill_decode`, `embedder`, `per_layer_embedder`, `vision_encoder`, `vision_adapter`, `audio_*`, and `mtp_drafter` sections, infers host-orchestrated cross-section dataflow edges, supports `--section <N>` and `--backend <gpu|npu|cpu>` selection in `arch`, and explicitly surfaces unselected same-role backend variants (`unselected_variants`) in terminal and JSON reports.
  - **Residual spine tracing**: handles standard `[1, 1, D]` decoders, multi-stream hyper-connection highways (e.g., Qwen4 4-stream `[1, 4, 2048]` + bottleneck gate), 1-hop reshape PLE injections, 2D ViT spines, and Conformer/Transformer audio encoders.
  - **Block & multimodal recovery**: recovers `FullAttention`, `SlidingWindowAttention` (ring buffer), Gemma 3n/4 KV-Shared layers & 4-Norm (Pre+Post), `SparseAttention` (QSA + block indexer), `GatedDeltaNet` (short conv + recurrent state), `SwiGLU`, `GeGLU`, `GELU` (`approx` vs `exact`), `MoE` (+ scalar-sigmoid-gated shared expert), Conformer/Transformer `AudioEncoder` blocks (subsampling convs, Macaron FFN1/Attn/DepthwiseConv/FFN2), `MtpDrafter` fusion projections + decoder layers, `VisionAdapter`/`AudioAdapter` pooling/norms/projections, attention scaling factors, and NPU `DISPATCH_OP` fallbacks.
  - **Quantization & parameter audit**: separates logical model parameters from `BlockwiseQuantization` scale tables (`quant_scale_bytes`), counts sparse tensors, and audits `quantized_bias_type`.
  - **Static on-device memory footprint estimator**: computes per-component weight residency, context-parameterized state memory (linear Global KV, fixed-cap SWA ring buffers, zero-overhead KV-Shared layers, constant GatedDeltaNet/recurrent state across 4K / 32K / `default_ctx` / `max_ctx`), and top-level liveness-based canonical `decode` activation peak bytes (excluding weights, persistent state, and in-place state aliases) in both terminal tables and `arch --json`.
- **Interactive offline HTML explorer & Model Explorer JSON** (`src/export/html.rs`): `parse-litertlm arch --html <FILE>` emits a zero-dependency single-file interactive HTML workbench with light/dark themes and Level 1 (System Pipeline) → Level 2 (Layer Schedule & Multimodal Blocks) → Level 3 (Pan/Zoom Subgraph Op DAG with composite drill-in) navigation; `--model-explorer-json <FILE>` exports Google AI Edge Model Explorer compatible JSON graphs with hierarchical layer/sub-block namespaces.
- **Cross-version / cross-quantization / cross-backend model diff** (`src/diff.rs`): `parse-litertlm diff <A> <B>` compares components (matching across backend swaps like `gpu -> npu`), weight bytes, quantization buckets and scale tables, operator histograms (including NPU `DISPATCH_OP` ratio), layer schedules, KV/state capacity, metadata drift (`system`, `llm`, `executor`, TFLite `Model.metadata`), and tokenizer stats — with `--section-a/b`, `--backend-a/b` (including single-container multi-backend self-diff), `--json`, and CI-friendly `--fail-on-change` (exit code `2`).
- **Offline HuggingFace `config.json` reconciliation** (`src/hf_config.rs`): cross-checks binary facts against local `config.json` (flat or nested multimodal `text_config`/`vision_config`/`audio_config`) with tri-state reporting (`MATCH`, `DIVERGENCE`, `CFG_ONLY`, `BIN_ONLY`), including partial RoPE scaling (`effective_theta = max_timescale^partial_rotary_factor`) and split context reconciliation (`config.max_position_embeddings`, physical KV cache capacity with alignment-slot annotation, and `binary.deploy_max_num_tokens`) — never overwriting binary deployment truth.
- **Adversarial parser hardening & fuzzing** (`fuzz/`, `tests/adversarial_corpus.rs`): proportional FlatBuffer verifier limits, 4,096-node FlexBuffers budget, 128 MiB zlib bomb guard with bounded initial reservation, saturating vocab ID math, 4 `cargo-fuzz` harnesses, and deterministic corpus regression tests.

---

## Verified Real-World Benchmarks

Tested with `parse-litertlm --release` on real multi-GB `.litertlm` bundles (Apple Silicon):

| Model | File Size | `dag --compact` Time | Total Ops (Undecoded Non-Empty Opts) | Recovered Architecture Highlights | Tokenizer & Metadata |
| --- | ---: | ---: | ---: | --- | --- |
| **Qwen3-0.6B** | 327.58 MiB | `0.14s` | 7,878 (**0**) | 28L `GQA(16Q/8KV d=128, QK-Norm) + SwiGLU(3072)`, 596.05M params (`INT4 blockwise(32)` + 35.52 MiB scales), tied embeddings verified | `HF_Tokenizer_Zlib` BPE (`151,669`, +267 pad) · 3 `Model.metadata` |
| **Nanbeige4.1-3B** | 2.25 GiB | `0.05s` | 5,983 (**0**) | 2 components (`embedder` + `prefill_decode`), 32L `GQA(20Q/4KV d=128, scale=0.0884) + SwiGLU(10496)`, 3.93B params | `SP_Tokenizer` BPE (`166,144`, `166101 -> "<\|im_end\|>"`) · `prompt_templates` · 6 `Model.metadata` |
| **Qwen4-35B-A3B** | 27.38 GiB | `0.36s` | 27,036 (**0**) | 5 components, **4-stream Hyper-Connections** (`[1,4,2048]`, bottleneck=256), 40L = `10x [3x GatedDeltaNet + 1x QSA(Gated, topk=512, x4, rope=25%)] + MoE(256E/top8 h=512 int4 + Shared 512 sig_gate)`, post-L0 PLE 3-conv (9.83 GiB 3-gram), 27L ViT (`1152, 16x72, mlp=4304 gelu(approx), 2D RoPE`) | `HF_Tokenizer_Zlib` BPE (`248,077`, +243 pad, `248046 -> "<\|im_end\|>"`, `248044 -> "<\|endoftext\|>"`) · 10 `Model.metadata` |

---

## Installation

No external `flatc` or `protoc` toolchain is required (generated FlatBuffers bindings are checked in under `src/schema/`).

```bash
# Install directly from GitHub
cargo install --git https://github.com/yuxuetr/parse-litertlm

# Or clone and install locally
git clone https://github.com/yuxuetr/parse-litertlm.git
cd parse-litertlm
cargo install --path . --locked
```

### Agent Skill

This repository ships an Agent Skill at [`skills/parse-litertlm/SKILL.md`](skills/parse-litertlm/SKILL.md) teaching AI coding agents how to run `parse-litertlm` commands, interpret JSON outputs, and handle exit codes:

```bash
# Install via skills CLI (works with Antigravity, Claude Code, Codex, Cursor, etc.)
npx skills add yuxuetr/parse-litertlm

# Or copy manually (e.g., Antigravity / Claude Code)
mkdir -p ~/.gemini/skills/parse-litertlm
cp skills/parse-litertlm/SKILL.md ~/.gemini/skills/parse-litertlm/SKILL.md
```

---

## CLI Quick Start

Standalone `.tflite` files (detected via the `"TFL3"` FlatBuffers identifier) are accepted transparently by all subcommands.

```bash
# 1. Inspect container sections, tokenizer, metadata, signatures, subgraphs, and op stats
parse-litertlm inspect model.litertlm
parse-litertlm inspect model.litertlm --all-subgraphs --show-template
parse-litertlm inspect model.litertlm --verify-sha256  # exits with code 2 on any SHA-256 mismatch

# 2. Recover high-level architecture (pipeline, layers, quant, params, tokenizer)
parse-litertlm arch model.litertlm
parse-litertlm arch model.litertlm --all-layers
parse-litertlm arch model.litertlm --section 3
parse-litertlm arch model.litertlm --backend npu

# Reconcile against a local HuggingFace config.json (or repo directory) and export JSON
parse-litertlm arch model.litertlm --config /path/to/hf_repo/config.json --json -o arch.json

# Export a zero-dependency interactive HTML explorer or Google AI Edge Model Explorer JSON graph
parse-litertlm arch model.litertlm --html explorer.html
parse-litertlm arch model.litertlm --model-explorer-json model_explorer.json

# 3. Export the complete lossless 3-layer hierarchical DAG as JSON
parse-litertlm dag model.litertlm -o model_dag.json
parse-litertlm dag model.litertlm --section 3 --compact -o prefill_decode.json
parse-litertlm dag model.litertlm --include-quant-values -o full_quant.json

# 4. Export Graphviz DOT diagrams (architecture overview, layer slice, or raw subgraph)
parse-litertlm dot model.litertlm --level arch -o arch.dot
parse-litertlm dot model.litertlm --layer 0 -o layer0.dot
parse-litertlm dot model.litertlm --subgraph decode --expand-composites --op-range 0..64 -o slice.dot

# Render DOT to SVG with Graphviz
dot -Tsvg arch.dot -o arch.svg

# 5. Diff two .litertlm / .tflite builds (cross-version, cross-quantization, or cross-backend)
parse-litertlm diff model_v1.litertlm model_v2.litertlm
parse-litertlm diff multi.litertlm multi.litertlm --backend-a gpu --backend-b npu
parse-litertlm diff base.litertlm candidate.litertlm --json --fail-on-change -o diff.json  # exits 2 on changes
```

### Example Output (`parse-litertlm arch qwen4-35b-a3b.litertlm`)

```text
LiteRT-LM Architecture Report | Container v1.9.0 | File: 27.38 GiB
Metadata: model_type=qwen4 | default_ctx=262144 | thinking=yes | tools=yes | min_runtime=0.21.0
Control Tokens: stop=[[248046] ("<|im_end|>"), [248044] ("<|endoftext|>")] | pad=[248044] ("<|endoftext|>")
Sampler: type=TOP_P, k=20, p=0.95, temperature=1
Tool Call Config: fence="<tool_call>".."</tool_call>", syntax=regex_syntax
Multimodal Preprocessors:
  vision: patch=16x16 | max_patches=2304 | pool=2 | temporal_patch_size=2 (video)

Tokenizer (Section #2 | HF_Tokenizer_Zlib | model=BPE):
  size: 3.73 MiB compressed -> 19.06 MiB uncompressed | vocab: base=248044, added=33, special=27, total=248077 | embedding=248320 (+243 padded)
  pipeline: pre=Sequence(Split -> ByteLevel) -> post=ByteLevel -> decoder=ByteLevel

System Pipeline (5 components):
  Sec   Model Type                 Role               Backend      Weights  Est.Param  Signatures                       Attributes
  #3    tf_lite_prefill_decode     LanguageModel      -          16.79 GiB     34.53B  decode, prefill_1024, prefill_128  prefer_activation_type=float16
  #4    tf_lite_embedder           Embedder           -         272.81 MiB    508.56M  embedder
  #5    tf_lite_per_layer_embedder PerLayerEmbedder   -           9.83 GiB     20.48B  per_layer_embedder
  #6    tf_lite_vision_encoder     VisionEncoder      -         397.76 MiB    415.89M  vision_768
  #7    tf_lite_vision_adapter     VisionAdapter      -          29.28 MiB     30.68M  vision_adapter

Language Model Backbone (Section #3 | sig='decode' -> sg#0, 40 layers):
  Dimensions: hidden=2048 | vocab=248320 | layers=40 | max_ctx=1048588 | heads=[16, 32] | kv_heads=[2] | head_dims=[128, 256] | ffn_dim=[512]
  Residual Stream: MultiStreamHyperConnection | streams=4 | shape=[1, 4, 2048] | bottleneck=256 | write_scaling=true
  Layer Schedule: 10x [ 3x GatedDeltaNet+MoE+Shared + 1x QSA(Gated)+MoE+Shared ] (20 runs total)

Vision Encoder (Section #6 | sig='vision_768' -> sg#0):
  layers=27 | hidden=1152 | heads=16 | head_dim=72 | mlp=4304 (gelu(approx)) | norm=LayerNorm | 2d_rope=true | patches=2304

Quantization & Parameter Accounting (deduplicated across all components):
  Total Unique Weights: 27.31 GiB | Est. Logical Params: 55.96B | Quant Scale Tables: 555.98 MiB | Quant Bias Types: [FLOAT32]
```

---

## Rust Library Usage

```rust
use parse_litertlm::{
  ArchSummaryOptions, DotOptions, ParseOptions, analyze_architecture, export,
  load_hf_config, parse_litertlm_file, reconcile_config,
};

fn inspect_model(model_path: &str, hf_config_path: Option<&str>) -> Result<(), parse_litertlm::ParseError> {
  // Zero-copy mmap parse into full 3-layer DAG (Container -> Model -> Subgraph)
  let dag = parse_litertlm_file(model_path, &ParseOptions::default())?;
  println!("{}", export::format_summary(&dag));

  // Level-4 semantic architecture recovery + optional offline HF config reconciliation
  let mut report = analyze_architecture(&dag);
  if let Some(cfg_path) = hf_config_path {
    let cfg = load_hf_config(cfg_path)?;
    report.config_reconciliation = Some(reconcile_config(&report, &cfg));
  }
  println!(
    "{}",
    export::format_architecture_report(&report, &ArchSummaryOptions::default())
  );

  // Export high-level architecture DOT or op-level subgraph DOT
  let arch_dot = export::architecture_to_dot(&report);
  println!("{arch_dot}");
  if let Some(model) = dag.models.first() {
    let op_dot = export::to_dot(model, &DotOptions::default())?;
    println!("{op_dot}");
  }
  Ok(())
}
```

---

## Project Structure

| Path | Responsibility |
| --- | --- |
| `src/container.rs` | Zero-copy `.litertlm` binary container parser, section directory, `VData`, and optional SHA-256 verification |
| `src/proto.rs` | Pure-Rust `prost` decoders for `LlmMetadataProto`, `ExecutorMetadataProto`, and all `LlmModelType` variants |
| `src/tokenizer.rs` | Pure-Rust `HF_Tokenizer_Zlib` (`flate2`) and `SP_Tokenizer` (`prost` `ModelProto`) decoders + token ID resolution |
| `src/dag.rs` | Strongly typed 3-layer hierarchical DAG IR (`ContainerDag`, `ModelDag`, `SubgraphDag`, tensors, ops, edges) |
| `src/tflite.rs` | Zero-copy TFLite FlatBuffers parser covering all 80 non-empty `BuiltinOptions`/`BuiltinOptions2`, FlexBuffers, metadata, sparsity, and tiny inline constants |
| `src/arch.rs` | Level-4 semantic architecture recovery engine (pipeline, residual spine, mixers, FFNs/MoE, ViT, PLE, quantization accounting, static memory footprint) |
| `src/diff.rs` | Model comparison engine (`diff_models`, `diff_containers`, `diff_standalone_models`, terminal diff formatter) |
| `src/hf_config.rs` | Offline HuggingFace `config.json` parser and tri-state cross-verification engine |
| `src/export.rs` | Terminal summaries (`inspect`, `arch`) and Graphviz DOT exporters (op-level & architecture-level) |
| `src/main.rs` | `parse-litertlm` CLI (`inspect`, `arch`, `dag`, `dot`, `diff`) |
| `schemas/` & `scripts/gen_schemas.sh` | Vendored upstream LiteRT-LM / LiteRT `.fbs` & `.proto` schemas and FlatBuffers codegen helper |
| `skills/parse-litertlm/SKILL.md` | Agent Skill for AI coding assistants (command mapping, JSON contracts, workflow, and exit codes) |
| `docs/design.md` | Full technical design specification (v0.1 – v0.7) |

---

## Updating Upstream Schemas & Development

To refresh the checked-in Rust FlatBuffers bindings from upstream LiteRT-LM and LiteRT schemas (using `flatc` matching `flatbuffers` in `Cargo.toml`):

```bash
FETCH=1 ./scripts/gen_schemas.sh
```

Run the full quality gate suite locally:

```bash
cargo fmt -- --check
cargo clippy --all-targets --all-features --tests --benches -- -D warnings
cargo nextest run --all-features
typos
cargo deny check
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
