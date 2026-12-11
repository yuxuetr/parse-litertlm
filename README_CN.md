# `parse-litertlm`

[![CI](https://github.com/yuxuetr/parse-litertlm/actions/workflows/build.yml/badge.svg)](https://github.com/yuxuetr/parse-litertlm/actions/workflows/build.yml)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**纯 Rust、零拷贝的 `.litertlm`（LiteRT-LM）与 `.tflite` 模型二进制解析器、三层层级 DAG 提取器、网络架构还原器与量化审计工具** —— 零 Python、零 C++ 运行时依赖。

现代端侧 `.litertlm` 模型包动辄超过 **27 GiB**，内部封装了多个 `TFLiteModel` 子模型、外置 `TFLiteWeights` 权重段、`LlmMetadataProto`、`ExecutorMetadataProto` 与内置分词器。`parse-litertlm` 通过只读 `mmap` 打开文件，**不将模型权重字节读入内存即可在毫秒级提取 100% 非权重元数据、算子拓扑、高层网络结构与量化审计信息**。

---

## 架构总览

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-zh.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-zh.light.svg">
  <img alt="Rust parse-litertlm 0.7.0 二进制解析与网络架构还原架构图：只读 mmap 输入（默认跳过大块权重内容、--verify-sha256 读取已签名段的 .litertlm 模型包，通过 TFL3 直通的独立 .tflite，以及可选本地 HF config.json）进入二进制解析与解码层（容器解析器、Protobuf 解码器、单向 Token ID 反查的内置分词器解码以及覆盖 80 个非废弃非空选项表的 TFLite 解析器），组装为嵌套三层结构化 DAG IR（ContainerDag 包含 ModelDag 与容器元数据，ModelDag 包含 SubgraphDag）。解析结果可直接输出 inspect、dag JSON 与默认 dot --level op；Layer 4 语义架构还原（src/arch/）接收 ContainerDag 或独立 ModelDag，结合量化审计、静态内存估算 memory_estimate、多模态 Audio/MTP/适配器与 4 种状态的离线 HF 配置核对（src/hf_config.rs）产出 ArchitectureReport，驱动 dot（--level arch/--layer）、arch（终端/JSON/--html/--model-explorer-json 双输入导出）与 diff A B（src/diff.rs）。" src="docs/assets/arch-zh.light.svg" width="100%">
</picture>

*图：`parse-litertlm` 0.7.0 架构图（只读 `mmap` 输入 → 二进制解析解码 → 嵌套 `ContainerDag`/`ModelDag`/`SubgraphDag` IR → Level-4 语义架构/内存估算/HF 核对 → `inspect` / `dag` / `dot` / `arch` / `diff`）。*

---

## `.litertlm` 与 `.tflite` 文件结构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/litertlm-and-tflite-zh.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/litertlm-and-tflite-zh.light.svg">
  <img alt="LiteRT-LM 容器与独立 TFLite 模型的关系图：左侧 model.litertlm 包含 32 字节固定前缀、FlatBuffers 头部元数据与按目录组织的数据段（TFLiteModel、TFLiteWeights、分词器、LlmMetadataProto、ExecutorMetadataProto 与其他可选段）；右侧 model.tflite 是采用同一 tflite.Model 格式的独立模型文件。" src="docs/assets/litertlm-and-tflite-zh.light.svg" width="100%">
</picture>

*图：`.litertlm` 容器与独立 `.tflite` 模型文件的关系（直接打开任意 SVG 可点击跳转对应 Schema 与源码定义）。*

<details>
<summary><b>示例图解 1：<code>model.tflite</code> 内部嵌套结构与内联权重索引</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/model-tflite-structure-zh.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/model-tflite-structure-zh.light.svg">
  <img alt="model.tflite 嵌套结构与权重索引示例：subgraphs[0] 中的无偏置全连接算子读取输入张量 [0]（FLOAT32 [1,4]，buffer=0）与权重张量 [1]（FLOAT32 [3,4]，buffer=1）并写入输出张量 [2]（FLOAT32 [1,3]，buffer=0）；张量 [1] 引用模型级 buffers[1]（48 字节内联 Buffer.data），算子通过 opcode_index 引用 operator_codes[0]（FULLY_CONNECTED v1），并展示 signature_defs、metadata、external_buffers 与同文件追加权重。" src="docs/assets/model-tflite-structure-zh.light.svg" width="100%">
</picture>

*图：无偏置全连接层（`y = x · Wᵀ`）在 `tflite.Model` 中的嵌套结构与内联 `Buffer.data` 索引关系。*

</details>

<details>
<summary><b>示例图解 2：外置权重寻址（<code>TFLiteModel</code> → <code>TFLiteWeights</code>）</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/litertlm-external-weights-zh.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/litertlm-external-weights-zh.light.svg">
  <img alt="LiteRT-LM 模型段如何定位独立权重段中的数据：文件头段目录按 model_type 配对 #2 TFLiteModel [49152, 53248) 与 #3 TFLiteWeights [65536, 69632)；operators[0] 第 2 个输入指向 tensors[1]（buffer=0 空哨兵、external_buffer=17），按 id 查到 external_buffers[0]（group=0 对应 external_buffer_groups[0].name='tflite_weights'，段内 offset=128、length=48），最终定位文件区间 [65664, 65712)。" src="docs/assets/litertlm-external-weights-zh.light.svg" width="100%">
</picture>

*图：从 `operators[0]` → `tensors[1].external_buffer` → `external_buffers[]` 与 `external_buffer_groups[]` 定位配对 `TFLiteWeights` 段内区间 `[65664, 65712)` 的完整寻址链路。*

</details>

<details>
<summary><b>完整规范蓝图：<code>.litertlm</code> 容器全字段与 Schema 索引（全部 14 种段类型）</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/format-zh.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/format-zh.light.svg">
  <img alt="LiteRT-LM (.litertlm) 完整二进制容器嵌套结构图：包含 32 字节固定前缀（LITERTLM 魔数、3×u32 版本、4B 填充、u64 header_end_offset）、FlatBuffers LiteRTLMMetaData 头部（system_metadata 与 section_metadata 目录）以及按 16 KiB 对齐的数据段（TFLiteModel[]、TFLiteWeights[]、SP_Tokenizer、HF_Tokenizer_Zlib、LlmMetadataProto、ExecutorMetadataProto、EmbeddingMetadataProto、Text2SpeechMetadataProto、Speech2TextMetadataProto、Text2ImageMetadataProto、Any2AnyMetadataProto 与 GenericBinaryData）。" src="docs/assets/format-zh.light.svg" width="100%">
</picture>

*图：`.litertlm` 完整二进制容器嵌套结构（32 字节固定前缀 · `LiteRTLMMetaData` 头部 · 按 16 KiB 对齐的 `TFLiteModel[]`、`TFLiteWeights[]`、分词器与 Protobuf 数据段；直接打开 SVG 可点击跳转对应 Schema 定义）。*

</details>

---

## 核心能力

### 1. 容器、Protobuf 与内置分词器全量解码
- **`.litertlm` 容器精确解析**（`src/container.rs`）：校验 32 字节文件头（`LITERTLM` 魔数、SemVer 版本号、`header_end_offset`）、FlatBuffers `LiteRTLMMetaData`、全部 `AnySectionDataType` 枚举（含 `TFLiteWeights` 与前向兼容 `Unknown(u8)`）、强类型 `VData` 属性（在 `inspect` / `arch` 表格中展示如 `prefer_activation_type` 等非标准分段属性）以及可选 `--verify-sha256`（在 `inspect` 与 `dag` 中发现摘要不匹配时统一返回退出码 `2`）。
- **`LlmMetadataProto` 与 `ExecutorMetadataProto` 100% 解码**（`src/proto.rs`，纯 Rust `prost`，无需 `protoc`）：
  - `LlmMetadata`：完整解码全部 `LlmModelType` 多模态视觉/音频预处理器与旧版工具调用配置（`GenericModel`、`Gemma3`、`Gemma3N`、`Gemma4`、`FunctionGemma`、`Qwen3`、`Qwen2p5`、`Qwen4` 含 `temporal_patch_size`/视频模态、`FastVlm`、`Lfm2`、`MiniCPM5`、`MiniCpmV4` 及未知 tag 前向兼容回退）、默认上下文长度、控制 token、采样参数（`Sampler:` 在 `inspect`/`arch` 同步呈现）、推理通道（如 `<think>`）、`prompt_templates`、Jinja 聊天模板与 `tool_call_config`。
  - `ExecutorMetadata`：解析权威 `state_buffers`（Global/Local KV Cache、`TYPE_LINEAR_ATTENTION` 线性注意力状态及其 `sequence_axis` 与序列长度上下限）、`attention_mask_settings` 与 NPU 执行器配置。
- **流式内置 Tokenizer 解码与数字 Token 文本反查**（`src/tokenizer.rs`）：
  - `HF_Tokenizer_Zlib`（纯 Rust `flate2` `rust_backend`，兼容 8 字节 LE 解压长度头 + 128 MiB 安全上限）：采用流式 `DeserializeSeed` + 零拷贝借用字符串 + `IgnoredAny` 直接跳过超大 `model.merges` 数组（不构建全量 JSON DOM），解析 BPE/WordPiece/Unigram 类型、基础/新增/特殊词表规模、预处理/解码流水线与特殊/新增 token 列表。
  - `SP_Tokenizer`（纯 Rust `prost` 解析 SentencePiece `ModelProto`）：解析分词类型、`byte_fallback`、normalizer 配置、`bos/eos/unk/pad` 与控制/自定义 token。
  - 自动将 `LlmMetadataProto` 中的数字 token ID 反查为可读文本（例如 `[248046] ("<|im_end|>")`），并在 `arch` 和 `--config` 对账中直接指出词表与 Embedding 矩阵的 padding 差值。

### 2. 无损三层 TFLite DAG 提取
- **全部 80 个非空算子选项 100% 覆盖**（`src/tflite.rs`）：覆盖上游 LiteRT Schema 中全部 60 个非空 `BuiltinOptions` 与 20 个非空 `BuiltinOptions2` 表（含 `FullyConnectedOptions.quantized_bias_type/quant_spec`、`GeluOptions.approximate`、`CallOptions` 子图调用边以及全部 `Stablehlo*` 选项），并自动解码 `CUSTOM` 与 `STABLEHLO_COMPOSITE` 的 FlexBuffers 属性（非 FlexBuffers 的 NPU 二进制载荷安全降级为 Hex 预览）。
- **完整张量与模型元数据**：提取 `Model.metadata`（自动识别 UTF-8 文本 / FlexBuffers / Hex）、`QuantizationParameters`（`scale`、`zero_point`、`min`、`max`、`BlockwiseQuantization`、`MultiAxisQuantization`、`CustomQuantization`）、`Tensor.sparsity`、`Tensor.variant_tensors`、动态 `shape_signature` 以及权威跨步状态反馈边 `state_feedback_edges`（标注双端 `complete` 绑定状态，覆盖 `prefill` -> `decode`）。
- **极小内联控制常量（绝不加载模型权重）**：仅针对 `Inline` 且 `<= 16` 元素、`<= 64 B` 的标量/形状/索引常量解码实际数值（含纯 Rust IEEE-754 `f16` 转换），使 Reshape 目标形状（`[1,20,1,128]`）、RoPE 切片范围和注意力缩放因子（`0.0884 = 1/sqrt(128)`）在 JSON 与 Graphviz DOT 中一目了然。
- **物理权重存储去重与边界校验**：跨 `prefill_128`/`prefill_1024`/`decode` 等多签名共享张量，按物理缓冲标识精确去重统计 inline、v3c appended（`Buffer.offset`/`size`）与 v3d `ExternalBuffer` 字节数，并严格校验 appended 与配对外置权重段物理边界（`BufferRangeOutOfBounds`）。
- **可往返强类型 IR 与流式 CLI JSON**：所有公共 IR 类型同时派生 `serde::Serialize` 与 `serde::Deserialize`；CLI `dag` / `arch --json` 经 `BufWriter` 直接流式输出，避免在内存中构造数十 MB 的中间 JSON 字符串。

### 3. 语义级网络架构还原与离线 HF `config.json` 对账
- **Level-4 语义架构还原**（`src/arch/`）：
  - **系统流水线与多后端选择**：识别 `prefill_decode`、`embedder`、`per_layer_embedder`、`vision_encoder`、`vision_adapter`、`audio_*`、`mtp_drafter` 并推断宿主编排的跨段张量连接边；`arch` 支持 `--section <N>` 与 `--backend <gpu|npu|cpu>` 精准过滤，并在终端和 JSON 中显式汇报未选中的同角色多后端变体（`unselected_variants`）。
  - **残差主干追踪**：支持标准 `[1, 1, D]` 解码器、多流超连接残差高速路（如 Qwen4 4-stream `[1, 4, 2048]` + bottleneck 门控）、1-hop Reshape PLE 注入、2D ViT 主干以及 Conformer/Transformer 音频编码器。
  - **层内子模块与多模态块还原**：精准识别 `FullAttention`、`SlidingWindowAttention`（环形缓存）、Gemma 3n/4 KV-Shared 层与 4-Norm（Pre+Post）、`SparseAttention`（QSA + 块索引器）、`GatedDeltaNet`（短卷积 + 循环状态）、`SwiGLU`、`GeGLU`、`GELU`（`approx`/`exact`）、`MoE`（含标量 Sigmoid 门控共享专家）、Conformer/Transformer `AudioEncoder`（下采样卷积、Macaron FFN1/Attn/DepthwiseConv/FFN2）、`MtpDrafter` 融合投影与解码层、`VisionAdapter`/`AudioAdapter` 池化/归一化/投影、注意力缩放因子与 NPU `DISPATCH_OP`。
  - **量化与参数审计**：将 `BlockwiseQuantization` 的 scale 表与逻辑参数量解耦统计，汇报稀疏张量数与 `quantized_bias_type`。
  - **静态端侧内存占用估算**：在 `arch` 终端报告与 JSON 中估算各组件权重常驻、按上下文长度参数化的状态内存（线性增长的 Global KV、固定容量 SWA 环形缓存、零开销 KV-Shared 层、常量 GatedDeltaNet/循环状态，覆盖 4K / 32K / `default_ctx` / `max_ctx`），以及 canonical `decode` 子图基于活跃期分析的峰值激活字节数（自动排除权重、常驻状态与原地更新别名）。
- **零依赖离线 HTML 架构浏览器与 Model Explorer JSON**（`src/export/html.rs`）：`parse-litertlm arch --html <FILE>` 输出单文件交互式 HTML 架构浏览器（明暗双主题，支持 Level 1 系统流水线 → Level 2 层调度与多模态块 → Level 3 可缩放算子 DAG 与 Composite 子图下钻）；`--model-explorer-json <FILE>` 导出兼容 Google AI Edge Model Explorer 的层级命名空间 JSON 图。
- **跨版本 / 跨量化 / 跨后端模型对比审计**（`src/diff.rs`）：`parse-litertlm diff <A> <B>` 对比组件结构（支持 `gpu -> npu` 等同角色后端切换匹配）、权重体积、量化桶与 scale 表、算子直方图与 `DISPATCH_OP` 卸载占比、层调度与 KV/状态容量、四类元数据漂移以及分词器统计；支持 `--section-a/b`、`--backend-a/b`（含同容器跨后端自对比）、`--json` 及 CI 回归门禁 `--fail-on-change`（存在变更时返回退出码 `2`）。
- **离线 HuggingFace `config.json` 三态对账**（`src/hf_config.rs`）：零联网对比本地 `config.json`（兼容扁平与多模态嵌套 `text_config`/`vision_config`/`audio_config`），逐项输出 `MATCH` / `DIVERGENCE` / `CFG_ONLY` / `BIN_ONLY`，支持 Partial RoPE 有效基数换算（`effective_theta = max_timescale^partial_rotary_factor`）及三类上下文指标分列（`config.max_position_embeddings`、KV Cache 物理分配容量含对齐槽说明、`binary.deploy_max_num_tokens`），绝不静默覆盖二进制部署事实。
- **解析器安全加固与模糊测试**（`fuzz/`、`tests/adversarial_corpus.rs`）：按输入比例收紧 FlatBuffers 验证上限、FlexBuffers 4,096 节点预算、128 MiB zlib 炸弹与预分配防护、饱和词表 ID 运算、4 个 `cargo-fuzz` target 以及稳定版 Rust 可执行的对抗语料回归测试。

---

## 真实模型实测表现

在 3 个真实 `.litertlm` 模型上的实测结果（Apple Silicon，release 构建）：

| 模型 | 文件体积 | `dag --compact` 耗时 | 总算子数（未解码非空选项） | 还原出的核心架构特征 | 分词器与元数据 |
| --- | ---: | ---: | ---: | --- | --- |
| **Qwen3-0.6B** | 327.58 MiB | `0.14s` | 7,878（**0**） | 28 层 `GQA(16Q/8KV d=128, QK-Norm) + SwiGLU(3072)`，596.05M 逻辑参数（`INT4 blockwise(32)` + 35.52 MiB scale 表），共享词嵌入验证通过 | `HF_Tokenizer_Zlib` BPE（`151,669`，+267 pad）· 3 条 `Model.metadata` |
| **Nanbeige4.1-3B** | 2.25 GiB | `0.05s` | 5,983（**0**） | 2 组件（`embedder` + `prefill_decode`），32 层 `GQA(20Q/4KV d=128, scale=0.0884) + SwiGLU(10496)`，3.93B 逻辑参数 | `SP_Tokenizer` BPE（`166,144`，`166101 -> "<\|im_end\|>"`）· `prompt_templates` · 6 条 `Model.metadata` |
| **Qwen4-35B-A3B** | 27.38 GiB | `0.36s` | 27,036（**0**） | 5 组件，**4 流 Hyper-Connections**（`[1,4,2048]`, bottleneck=256），40 层 = `10x [3x GatedDeltaNet + 1x QSA(Gated, topk=512, x4, rope=25%)] + MoE(256E/top8 h=512 int4 + Shared 512 sig_gate)`，L0 后 PLE 3-conv 注入（9.83 GiB 3-gram），27 层 ViT（`1152, 16x72, mlp=4304 gelu(approx), 2D RoPE`） | `HF_Tokenizer_Zlib` BPE（`248,077`，+243 pad，`248046 -> "<\|im_end\|>"`，`248044 -> "<\|endoftext\|>"`）· 10 条 `Model.metadata` |

---

## 安装方式

无需安装外部 `flatc` 或 `protoc`（生成的 FlatBuffers 绑定已内置在 `src/schema/` 中）。

```bash
# 直接从 GitHub 安装
cargo install --git https://github.com/yuxuetr/parse-litertlm

# 或克隆仓库后本地安装
git clone https://github.com/yuxuetr/parse-litertlm.git
cd parse-litertlm
cargo install --path . --locked
```

### Agent Skill

本仓库内置了面向 AI 编程助手的 Agent Skill（[`skills/parse-litertlm/SKILL.md`](skills/parse-litertlm/SKILL.md)），涵盖命令映射、JSON 结构契约、分析流程与退出码处理：

```bash
# 通过 skills CLI 一键安装（兼容 Antigravity、Claude Code、Codex、Cursor 等）
npx skills add yuxuetr/parse-litertlm

# 或手动复制到本机技能目录（例如 Antigravity / Claude Code）
mkdir -p ~/.gemini/skills/parse-litertlm
cp skills/parse-litertlm/SKILL.md ~/.gemini/skills/parse-litertlm/SKILL.md
```

---

## CLI 快速上手

所有子命令同时兼容 `.litertlm` 容器与独立的 `.tflite` 模型文件（自动通过 `"TFL3"` 标识识别）。

```bash
# 1. 查看容器分段、分词器、元数据、签名、子图结构与算子统计
parse-litertlm inspect model.litertlm
parse-litertlm inspect model.litertlm --all-subgraphs --show-template
parse-litertlm inspect model.litertlm --verify-sha256  # 若任一段摘要不匹配将返回退出码 2

# 2. 还原高层网络架构（系统流水线、层级结构、量化与参数审计、分词器）
parse-litertlm arch model.litertlm
parse-litertlm arch model.litertlm --all-layers
parse-litertlm arch model.litertlm --section 3
parse-litertlm arch model.litertlm --backend npu

# 联合本地 HuggingFace config.json（或模型仓库目录）进行三态对账并导出 JSON
parse-litertlm arch model.litertlm --config /path/to/hf_repo/config.json --json -o arch.json

# 导出零外部依赖的单文件交互式 HTML 架构浏览器或 Google AI Edge Model Explorer JSON 图
parse-litertlm arch model.litertlm --html explorer.html
parse-litertlm arch model.litertlm --model-explorer-json model_explorer.json

# 3. 导出完整无损的三层层级 DAG JSON
parse-litertlm dag model.litertlm -o model_dag.json
parse-litertlm dag model.litertlm --section 3 --compact -o prefill_decode.json
parse-litertlm dag model.litertlm --include-quant-values -o full_quant.json

# 4. 导出 Graphviz DOT 图（高层架构图 / 指定 Transformer 层切片 / 原始子图）
parse-litertlm dot model.litertlm --level arch -o arch.dot
parse-litertlm dot model.litertlm --layer 0 -o layer0.dot
parse-litertlm dot model.litertlm --subgraph decode --expand-composites --op-range 0..64 -o slice.dot

# 使用 Graphviz 渲染为 SVG
dot -Tsvg arch.dot -o arch.svg

# 5. 对比两个 .litertlm / .tflite 构建产物（跨版本、跨量化或跨后端回归审计）
parse-litertlm diff model_v1.litertlm model_v2.litertlm
parse-litertlm diff multi.litertlm multi.litertlm --backend-a gpu --backend-b npu
parse-litertlm diff base.litertlm candidate.litertlm --json --fail-on-change -o diff.json  # 有差异时返回退出码 2
```

---

## Rust 库集成示例

```rust
use parse_litertlm::{
  ArchSummaryOptions, DotOptions, ParseOptions, analyze_architecture, export,
  load_hf_config, parse_litertlm_file, reconcile_config,
};

fn inspect_model(model_path: &str, hf_config_path: Option<&str>) -> Result<(), parse_litertlm::ParseError> {
  // 零拷贝 mmap 解析完整三层 DAG（容器 -> 模型 -> 子图）
  let dag = parse_litertlm_file(model_path, &ParseOptions::default())?;
  println!("{}", export::format_summary(&dag));

  // Level-4 语义架构还原 + 可选本地 HF config.json 三态对账
  let mut report = analyze_architecture(&dag);
  if let Some(cfg_path) = hf_config_path {
    let cfg = load_hf_config(cfg_path)?;
    report.config_reconciliation = Some(reconcile_config(&report, &cfg));
  }
  println!(
    "{}",
    export::format_architecture_report(&report, &ArchSummaryOptions::default())
  );

  // 导出架构级 DOT 或算子级子图 DOT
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

## 项目目录说明

| 路径 | 职责 |
| --- | --- |
| `src/container.rs` | 零拷贝 `.litertlm` 容器解析、分段目录、`VData` 解码与可选 SHA-256 校验 |
| `src/proto.rs` | 纯 Rust `prost` 解码 `LlmMetadataProto`、`ExecutorMetadataProto` 与全部 `LlmModelType` 变体 |
| `src/tokenizer.rs` | 纯 Rust 解码 `HF_Tokenizer_Zlib`（`flate2`）与 `SP_Tokenizer`（`prost` `ModelProto`）及 Token ID 反查 |
| `src/dag.rs` | 强类型三层层级 DAG IR（`ContainerDag`、`ModelDag`、`SubgraphDag`、张量、算子与数据流边） |
| `src/tflite.rs` | 零拷贝 TFLite FlatBuffers 解析器，覆盖全部 80 个非空算子选项、FlexBuffers、元数据、稀疏性与极小内联常量 |
| `src/arch.rs` | Level-4 语义网络架构还原引擎（多组件流水线、残差主干、Mixer/FFN/MoE/ViT/PLE、量化参数审计与静态端侧内存估算） |
| `src/diff.rs` | 模型对比审计引擎（`diff_models`、`diff_containers`、`diff_standalone_models` 与终端 Diff 报告格式化） |
| `src/hf_config.rs` | 离线 HuggingFace `config.json` 解析与三态交叉对账引擎 |
| `src/export.rs` | 终端摘要（`inspect`、`arch`）与 Graphviz DOT 导出器（算子级与架构级） |
| `src/main.rs` | `parse-litertlm` 命令行入口（`inspect`、`arch`、`dag`、`dot`、`diff`） |
| `schemas/` 与 `scripts/gen_schemas.sh` | 上游 LiteRT-LM / LiteRT `.fbs` 与 `.proto` 定义及 FlatBuffers 代码生成脚本 |
| `skills/parse-litertlm/SKILL.md` | 面向 AI 编程助手的 Agent Skill（命令映射、JSON 契约、排查流程与退出码规范） |
| `docs/design.md` | 完整技术设计文档（v0.1 – v0.7） |

---

## 开发与质量检查

如需从上游更新 FlatBuffers Rust 绑定（需与 `Cargo.toml` 中 `flatbuffers` 版本匹配的 `flatc`）：

```bash
FETCH=1 ./scripts/gen_schemas.sh
```

本地运行全套质量检查：

```bash
cargo fmt -- --check
cargo clippy --all-targets --all-features --tests --benches -- -D warnings
cargo nextest run --all-features
typos
cargo deny check
```

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。
