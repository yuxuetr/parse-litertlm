---
name: parse-litertlm
description: >-
  Inspect, analyze, visualize, verify, and diff LiteRT-LM (`.litertlm`) model containers
  and standalone TFLite (`.tflite`) files using the read-only, zero-copy `parse-litertlm` CLI.
  Use whenever the user wants to inspect `.litertlm` sections, metadata, or bundled tokenizers;
  recover neural network architectures (Transformer layers, GQA/SWA/KV-Shared/QSA/GatedDeltaNet,
  MoE, PLE, ViT, Audio Conformer, MTP drafters, multimodal adapters); audit quantization and
  parameter counts; estimate on-device RAM/KV-cache footprint; cross-check a model binary against
  a HuggingFace `config.json`; extract 3-layer hierarchical DAG JSON; export Graphviz DOT,
  offline interactive HTML architecture explorers, or Google AI Edge Model Explorer JSON;
  compare two model builds or GPU/NPU backend variants (`diff`); verify section SHA-256 digests;
  or mentions `parse-litertlm`, `.litertlm`, 分析/解析/对比 LiteRT-LM 或 TFLite 模型结构与量化.
  Do not use for running live model inference or converting PyTorch/Safetensors checkpoints.
---

# `parse-litertlm` CLI Skill

`parse-litertlm` is a strictly **read-only, offline, pure-Rust** binary analyzer for `.litertlm` (LiteRT-LM) containers and standalone `.tflite` (`TFL3`) models. It opens files via read-only `mmap` and skips bulk weight bytes by default, so inspecting even a 27+ GiB multi-component bundle completes in a fraction of a second.

## Prerequisites

Verify the CLI is installed (targeting `v0.7.0`+):

```bash
parse-litertlm --version
```

If missing, install a prebuilt archive from [GitHub Releases](https://github.com/yuxuetr/parse-litertlm/releases) or build from source:

```bash
cargo install --git https://github.com/yuxuetr/parse-litertlm
```

All five subcommands (`inspect`, `arch`, `dag`, `dot`, `diff`) transparently accept both `.litertlm` containers and standalone `.tflite` files.

## 1. Question → Command Mapping

| Goal | Command |
| --- | --- |
| Quick overview of container sections, metadata, tokenizer, signatures, subgraphs, and op counts | `parse-litertlm inspect <MODEL>` |
| Show every composite decomposition subgraph, call edge, and full Jinja chat template | `parse-litertlm inspect <MODEL> --all-subgraphs --show-template` |
| Verify recorded section SHA-256 digests (reads full hashed section bytes) | `parse-litertlm inspect <MODEL> --verify-sha256` |
| Recover high-level neural architecture, quantization audit, and static memory estimate | `parse-litertlm arch <MODEL>` |
| List every individual Transformer layer row (instead of run-length compressed schedule) | `parse-litertlm arch <MODEL> --all-layers` |
| Target a specific backend (`gpu`, `npu`, `cpu`) or container section index in `arch` | `parse-litertlm arch <MODEL> --backend npu` or `--section 3` |
| Reconcile binary facts against a local HuggingFace `config.json` (or repo directory) | `parse-litertlm arch <MODEL> --config <PATH_OR_DIR>` |
| Emit structured `ArchitectureReport` JSON for programmatic inspection | `parse-litertlm arch <MODEL> --json --compact -o arch.json` |
| Generate a zero-dependency interactive offline HTML explorer | `parse-litertlm arch <MODEL> --html explorer.html` |
| Export a Google AI Edge Model Explorer hierarchical JSON graph | `parse-litertlm arch <MODEL> --model-explorer-json explorer.json` |
| Export the structured 3-layer DAG IR as JSON (`ContainerDag` or `ModelDag`) | `parse-litertlm dag <MODEL> --compact -o dag.json` |
| Export DAG JSON for one section, including full per-channel quantization arrays | `parse-litertlm dag <MODEL> --section 3 --include-quant-values -o sec3.json` |
| Export high-level architecture diagram as Graphviz DOT | `parse-litertlm dot <MODEL> --level arch -o arch.dot` |
| Slice op-level DOT to recovered Transformer layer `N` (canonical `decode` subgraph) | `parse-litertlm dot <MODEL> --layer 0 -o layer0.dot` |
| Export op-level DOT for a specific signature/subgraph and op range with expanded composites | `parse-litertlm dot <MODEL> --subgraph decode --expand-composites --op-range 0..64 -o slice.dot` |
| Compare two builds across components, weights, quantization, ops, architecture, metadata, and tokenizer | `parse-litertlm diff <MODEL_A> <MODEL_B>` |
| Self-diff two backend variants inside the same multi-backend `.litertlm` container | `parse-litertlm diff <MODEL> <MODEL> --backend-a gpu --backend-b npu` |
| Machine-readable diff JSON or CI regression gate (exits `2` if any difference exists) | `parse-litertlm diff <A> <B> --json --fail-on-change -o diff.json` |

## 2. Recommended Investigation Workflow

Follow a top-down workflow to keep output small and avoid flooding context with raw graph dumps:

1. **Start with `arch` or `inspect`, never raw `dag` to stdout.**
   A full `dag` JSON for a large LLM can reach tens of megabytes. Run `parse-litertlm arch <MODEL>` (or `inspect`) first to identify section indices, component roles, signatures, layer schedules, quantization buckets, and memory footprint.
2. **Check `unselected_variants` on multi-backend bundles.**
   When a `.litertlm` container holds multiple `TFLiteModel` sections with the same role (for example, GPU and NPU variants of `tf_lite_prefill_decode`), `arch` deeply analyzes the first match per role and lists skipped siblings in `unselected_variants`. Re-run with `--backend <gpu|npu|cpu>` or `--section <N>` to inspect another variant.
3. **Treat the binary as ground truth during HF config reconciliation.**
   `arch --config <path_or_dir>` reports four statuses (`match`, `divergence`, `config_only`, `binary_only`) and never overwrites binary measurements with `config.json`. Always call out `divergence` items explicitly — common legitimate differences include deployment `max_num_tokens` vs training `max_position_embeddings`, padded embedding vocab vs tokenizer vocab, and `effective_theta = max_timescale ^ partial_rotary_factor`.
4. **Drill down surgically into ops or tensors.**
   - For visual inspection of one layer, prefer `dot --layer <N>` or `arch --html <file>` instead of rendering an entire subgraph.
   - For programmatic queries over tensors, op options, or custom attributes, write `dag --section <N> --compact -o /tmp/sec.json` to a temporary file and inspect it with `jq` or a short Python snippet.
5. **Only enable `--verify-sha256` when integrity verification is requested.**
   Default parsing skips bulk weight payloads via `mmap`. Passing `--verify-sha256` hashes every section with a non-zero recorded digest, which reads multi-GB weight payloads from disk.

## 3. Structured JSON Contracts (`v0.7.0`)

All JSON outputs use `snake_case` enum variants and omit absent optional fields.

### `arch --json` → `ArchitectureReport`
Key top-level fields:
- `format_version`, `file_size`, `llm_metadata`, `tokenizer`
- `pipeline`: `{ components[], edges[] }` (multi-component system graph)
- `unselected_variants`: skipped same-role backend variants (`role`, `section_index`, `model_type`, `backend_constraint`)
- Component recoveries (present when detected): `language_model`, `vision_encoder`, `audio_encoder`, `per_layer_embedder`, `mtp_drafter`, `adapters[]`
- `quantization_summary`: deduplicated unique weight bytes, `total_estimated_params`, `quant_scale_bytes` (separated from logical parameter counts), `sparse_tensors`, per-`(dtype, scheme)` buckets
- `memory_estimate`: per-component static weight residency, context-parameterized persistent state memory (Global linear KV, SWA fixed ring buffer, zero-overhead KV-Shared layers, constant GatedDeltaNet recurrent state), and canonical `decode` activation peak bytes
- `config_reconciliation` (when `--config` is passed): `{ matches, divergences, config_only, binary_only, items[] }` where each item's `status` is `"match" | "divergence" | "config_only" | "binary_only"`

### `diff --json` → `ModelDiffReport`
Key top-level fields:
- `label_a`, `label_b`, `has_changes`, `changed_categories[]`
- `container`, `components[]`, `quantization`, `operators`, `architecture`, `metadata`, `tokenizer`

### `dag` → `ContainerDag` (`.litertlm`) or `ModelDag` (standalone `.tflite`)
- `ContainerDag` encloses `sections[]`, `weight_sections[]`, `llm_metadata`, `executor_metadata`, `tokenizer`, optional `sha256_checks[]`, and `models[]` (`ModelDag`).
- Each `ModelDag` encloses `metadata[]`, `signatures[]`, `external_buffer_groups[]`, `operator_histogram`, `weight_summary`, `state_feedback_edges[]`, `subgraph_call_edges[]`, and `subgraphs[]` (`SubgraphDag`).
- By default, per-channel quantization `scale`/`zero_point` arrays are omitted (pass `--include-quant-values` to include them), and undecodable opaque custom options keep their byte length plus up to 64 bytes of hex preview.

## 4. Flag Constraints & Exit Codes

### Exit Codes
| Code | Meaning | Expected Handling |
| --- | --- | --- |
| `0` | Success (no SHA-256 mismatch; no diff changes under `--fail-on-change`) | Parse stdout or the `-o` output file normally. |
| `1` | I/O, malformed binary, invalid CLI flag combination, or selection error | Read `error: ...` from stderr; fix path, `--section`, `--backend`, or mutually exclusive flags. |
| `2` | **Verification / gate condition triggered**: SHA-256 mismatch in `inspect`/`dag --verify-sha256`, or differences found in `diff --fail-on-change` | Report is **still written** to stdout / `-o`; inspect the mismatches or diffs and surface them clearly rather than treating exit `2` as a crash. |

### CLI Constraints to Remember
- **Standalone `.tflite` restrictions**: `--section` / `--backend` (in `arch`) and `--section-a/b` / `--backend-a/b` (in `diff`) only apply to `.litertlm` containers and return exit `1` on standalone `.tflite` inputs.
- **`dot` mutual exclusions**: `--level arch` cannot be combined with `--layer` or `--op-range`; `--layer` and `--op-range` cannot be combined with each other.
- **`arch` artifact silence**: Passing `--html <FILE>` or `--model-explorer-json <FILE>` skips printing the terminal text report to stdout unless `--json`, `--compact`, or `-o <FILE>` is also supplied.
- **NPU `DISPATCH_OP` sections**: Precompiled NPU variants commonly replace standard Transformer ops with opaque `DISPATCH_OP` calls. That is expected for NPU binaries — check `operators` or compare against the GPU/CPU variant (`--backend gpu`) when recovering full layer internals.
