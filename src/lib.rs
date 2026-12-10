pub mod arch;
pub mod container;
pub mod dag;
pub mod diff;
pub mod error;
pub mod export;
pub mod hf_config;
pub mod proto;
pub(crate) mod schema;
pub mod tflite;
pub mod tokenizer;

use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use memmap2::MmapOptions;

pub use crate::arch::{
  ActivationPeakEstimate, ArchLlmMetadataSummary, ArchOptions, ArchitectureReport,
  AudioEncoderArch, AudioEncoderKind, AudioLayerArch, ComponentMemoryEntry, ComponentRole,
  ComponentSummary, ContextMemoryPoint, EmbeddingSource, FfnBlock, FfnKind, GatedDeltaInfo,
  InterLayerBlock, InterLayerKind, KvCacheInfo, LanguageModelArch, LayerScheduleRun, LmHeadInfo,
  MemoryFootprintEstimate, MixerBlock, MixerKind, ModelDimensions, MoeInfo, MtpDrafterArch,
  MultimodalAdapterArch, NormInfo, NormKind, NormPlacement, PerLayerEmbedderArch, PipelineEdge,
  ProjectionInfo, QsaIndexerInfo, QuantBucket, QuantizationSummary, ResidualStreamInfo,
  ResidualStreamKind, RopeInfo, SharedExpertInfo, SpecialOperatorSummary, StateMemorySummary,
  StemInfo, SystemPipeline, TransformerLayerArch, UnselectedComponentVariant, VisionEncoderArch,
  VisionLayerArch, analyze_architecture, analyze_architecture_with_options,
  analyze_standalone_model,
};
pub use crate::container::{
  ContainerHeader, FormatVersion, LiteRtLmArchive, LiteRtLmFile, MetadataValue, SectionDataType,
  SectionInfo, SectionSha256Check, Sha256CheckStatus,
};
pub use crate::dag::{
  CompositeInfo, ContainerDag, DataflowEdge, DecodedCustomOptions, DimensionMetadataInfo,
  EdgeEndpoint, ExternalBufferGroupInfo, ModelDag, ModelMetadataEntry, ModelMetadataValue,
  OperatorNode, ParseOptions, QuantizationDetailsInfo, QuantizationInfo, SignatureInfo,
  SignaturePort, SmallConstantValue, SparsityInfo, StateFeedbackEdge, StateSignatureBinding,
  SubgraphCallEdge, SubgraphCallKind, SubgraphDag, SubgraphRef, TensorNode, TensorRole,
  TensorStorage, VariantSubTypeInfo, WeightSectionRef, WeightSummary,
};
pub use crate::diff::{
  ArchitectureDiff, ComponentDiff, ContainerDiff, DiffInput, DiffOptions, DiffStatus, FieldChange,
  KvCacheDiff, LayerDiff, MetadataDiff, ModelDiffReport, OpCountDelta, OperatorHistogramDiff,
  QuantBucketDiff, QuantizationDiff, TokenizerDiff, diff_containers, diff_models,
  diff_standalone_models, format_diff_report,
};
pub use crate::error::ParseError;
pub use crate::export::{
  ArchSummaryOptions, DotOptions, HtmlExplorerOptions, ModelExplorerCollection, ModelExplorerEdge,
  ModelExplorerGraph, ModelExplorerKeyValue, ModelExplorerNode, ModelExplorerTensorMeta,
  SubgraphSelector, SummaryOptions, architecture_to_dot, export_model_explorer_json,
  format_architecture_report, render_architecture_html,
};
pub use crate::hf_config::{
  ConfigReconciliation, HfAudioConfig, HfModelConfig, HfTextConfig, HfVisionConfig,
  ReconciliationItem, ReconciliationStatus, load_hf_config, parse_hf_config_str, reconcile_config,
};
pub use crate::proto::{
  AttentionMaskSettingsInfo, AudioPreprocessorInfo, ChannelInfo, ExecutorMetadataInfo,
  LegacyToolCallInfo, LlmExecutorMetadataInfo, LlmMetadataInfo, LlmNpuExecutorMetadataInfo,
  MultimodalPreprocessorInfo, PromptAffixesInfo, PromptTemplatesInfo, SamplerParamsInfo,
  StateBufferSpec, StateBufferType, TokenSpec, ToolCallConfigInfo, VisionPreprocessorInfo,
};
pub use crate::tflite::ModelContext;
pub use crate::tokenizer::{
  TokenizerFormat, TokenizerInfo, TokenizerPipelineInfo, TokenizerSpecialToken,
  decode_hf_tokenizer_zlib, decode_sp_tokenizer,
};

/// Opens a `.litertlm` file via read-only memory mapping and parses its full 3-layer DAG.
pub fn parse_litertlm_file(
  path: impl AsRef<Path>,
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let file = LiteRtLmFile::open(path)?;
  let archive = file.archive();
  parse_litertlm_archive(&archive, options)
}

/// Parses an in-memory `.litertlm` byte slice into a complete 3-layer [`ContainerDag`].
pub fn parse_litertlm_bytes(
  bytes: &[u8],
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let archive = LiteRtLmArchive::parse(bytes)?;
  parse_litertlm_archive(&archive, options)
}

/// Parses an already-opened [`LiteRtLmArchive`] into a complete 3-layer [`ContainerDag`].
pub fn parse_litertlm_archive(
  archive: &LiteRtLmArchive<'_>,
  options: &ParseOptions,
) -> Result<ContainerDag, ParseError> {
  let header = archive.header();
  let weight_sections: Vec<WeightSectionRef> = header
    .sections
    .iter()
    .filter(|sec| sec.data_type == SectionDataType::TFLiteWeights)
    .map(|sec| WeightSectionRef {
      section_index: sec.index,
      model_type: sec.model_type.clone(),
      backend_constraint: sec.backend_constraint.clone(),
      begin_offset: sec.begin_offset,
      end_offset: sec.end_offset,
      size_bytes: sec.size_bytes,
    })
    .collect();

  let sha256_checks = if options.verify_sha256 {
    Some(archive.verify_all_sha256()?)
  } else {
    None
  };

  let llm_metadata = match header
    .sections
    .iter()
    .find(|sec| sec.data_type == SectionDataType::LlmMetadataProto)
  {
    Some(sec) => Some(proto::decode_llm_metadata(
      sec.index,
      archive.section_bytes(sec.index)?,
    )?),
    None => None,
  };

  let executor_metadata = match header
    .sections
    .iter()
    .find(|sec| sec.data_type == SectionDataType::ExecutorMetadataProto)
  {
    Some(sec) => Some(proto::decode_executor_metadata(
      sec.index,
      archive.section_bytes(sec.index)?,
    )?),
    None => None,
  };

  let metadata_token_ids = collect_metadata_token_ids(llm_metadata.as_ref());
  let tokenizer = match header.sections.iter().find(|sec| {
    matches!(
      sec.data_type,
      SectionDataType::HfTokenizerZlib | SectionDataType::SpTokenizer
    )
  }) {
    Some(sec) => {
      let raw = archive.section_bytes(sec.index)?;
      let info = match sec.data_type {
        SectionDataType::HfTokenizerZlib => {
          tokenizer::decode_hf_tokenizer_zlib(sec.index, raw, &metadata_token_ids)?
        }
        SectionDataType::SpTokenizer => {
          tokenizer::decode_sp_tokenizer(sec.index, raw, &metadata_token_ids)?
        }
        _ => unreachable!("matched only HfTokenizerZlib or SpTokenizer"),
      };
      Some(info)
    }
    None => None,
  };

  let state_buffers: Vec<StateBufferSpec> = executor_metadata
    .as_ref()
    .and_then(|em| em.llm_executor.as_ref())
    .map_or_else(Vec::new, |exec| exec.state_buffers.clone());

  let matched_weight_size = |model_type: Option<&str>, backend: Option<&str>| -> Option<u64> {
    let exact = weight_sections.iter().find(|w| {
      w.model_type.as_deref() == model_type && w.backend_constraint.as_deref() == backend
    });
    if let Some(w) = exact {
      return Some(w.size_bytes);
    }
    let mut by_type = weight_sections
      .iter()
      .filter(|w| w.model_type.as_deref() == model_type);
    let first = by_type.next()?;
    by_type.next().is_none().then_some(first.size_bytes)
  };

  let mut models = Vec::new();
  if let Some(target_idx) = options.section_filter {
    let sec = header
      .sections
      .get(target_idx)
      .ok_or(ParseError::SectionIndexOutOfBounds {
        index: target_idx,
        count: header.sections.len(),
      })?;
    if sec.data_type != SectionDataType::TFLiteModel {
      let valid: Vec<String> = header
        .sections
        .iter()
        .filter(|s| s.data_type == SectionDataType::TFLiteModel)
        .map(|s| format!("#{}", s.index))
        .collect();
      return Err(ParseError::Selection(format!(
        "section #{target_idx} has type {}, expected TFLiteModel (available TFLiteModel sections: {})",
        sec.data_type,
        if valid.is_empty() {
          "none".to_owned()
        } else {
          valid.join(", ")
        }
      )));
    }
    let slice = archive.section_bytes(sec.index)?;
    let ctx = ModelContext {
      section_index: Some(sec.index),
      model_type: sec.model_type.clone(),
      backend_constraint: sec.backend_constraint.clone(),
      state_buffers,
      external_weight_section_size: matched_weight_size(
        sec.model_type.as_deref(),
        sec.backend_constraint.as_deref(),
      ),
    };
    models.push(tflite::parse_tflite_bytes(slice, ctx, options)?);
  } else {
    for sec in &header.sections {
      if sec.data_type != SectionDataType::TFLiteModel {
        continue;
      }
      let slice = archive.section_bytes(sec.index)?;
      let ctx = ModelContext {
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
        state_buffers: state_buffers.clone(),
        external_weight_section_size: matched_weight_size(
          sec.model_type.as_deref(),
          sec.backend_constraint.as_deref(),
        ),
      };
      models.push(tflite::parse_tflite_bytes(slice, ctx, options)?);
    }
  }

  Ok(ContainerDag {
    format_version: header.format_version,
    file_size: header.file_size,
    header_end_offset: header.header_end_offset,
    system_metadata: header.system_metadata.clone(),
    sections: header.sections.clone(),
    weight_sections,
    llm_metadata,
    executor_metadata,
    tokenizer,
    sha256_checks,
    models,
  })
}

fn collect_metadata_token_ids(llm: Option<&LlmMetadataInfo>) -> HashSet<i32> {
  let mut ids = HashSet::new();
  let Some(m) = llm else {
    return ids;
  };
  ids.extend(m.suppress_tokens.iter().copied());
  let mut push_spec = |spec: Option<&TokenSpec>| {
    if let Some(TokenSpec::Ids(list)) = spec {
      ids.extend(list.iter().copied());
    }
  };
  push_spec(m.start_token.as_ref());
  for stop in &m.stop_tokens {
    push_spec(Some(stop));
  }
  push_spec(m.pad_token.as_ref());
  if let Some(mm) = &m.multimodal {
    if let Some(v) = &mm.vision {
      push_spec(v.start_of_image_token.as_ref());
      push_spec(v.end_of_image_token.as_ref());
    }
    if let Some(a) = &mm.audio {
      push_spec(a.start_of_audio_token.as_ref());
      push_spec(a.end_of_audio_token.as_ref());
    }
  }
  ids
}

/// Opens a standalone `.tflite` file via read-only memory mapping and parses its [`ModelDag`].
pub fn parse_tflite_file(
  path: impl AsRef<Path>,
  options: &ParseOptions,
) -> Result<ModelDag, ParseError> {
  let path_ref = path.as_ref();
  let file = File::open(path_ref).map_err(|source| ParseError::Io {
    path: path_ref.to_path_buf(),
    source,
  })?;
  // SAFETY: Read-only mapping of an immutable model file for inspection.
  let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|source| ParseError::Io {
    path: path_ref.to_path_buf(),
    source,
  })?;
  tflite::parse_tflite_bytes(&mmap, ModelContext::default(), options)
}

/// Opens a `.litertlm` file, parses its full DAG, recovers its Level-4 [`ArchitectureReport`],
/// and optionally reconciles against a local HuggingFace `config.json` file or directory.
pub fn analyze_litertlm_file(
  path: impl AsRef<Path>,
  config_path: Option<&Path>,
) -> Result<ArchitectureReport, ParseError> {
  let dag = parse_litertlm_file(path, &ParseOptions::default())?;
  let mut report = arch::analyze_architecture(&dag);
  if let Some(cfg_path) = config_path {
    let hf_cfg = hf_config::load_hf_config(cfg_path)?;
    report.config_reconciliation = Some(hf_config::reconcile_config(&report, &hf_cfg));
  }
  Ok(report)
}

/// Returns `true` if the byte slice begins with the `"TFL3"` FlatBuffer file identifier at `[4, 8)`.
pub fn is_standalone_tflite(bytes: &[u8]) -> bool {
  bytes.get(4..8) == Some(b"TFL3")
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn detects_standalone_tflite_magic_and_rejects_litertlm_or_short_slices() {
    assert!(is_standalone_tflite(b"\x1c\x00\x00\x00TFL3\x00\x00"));
    assert!(!is_standalone_tflite(b"LITERTLM\x01\x00\x00\x00"));
    assert!(!is_standalone_tflite(b"TFL3"));
    assert!(!is_standalone_tflite(b""));
  }

  #[test]
  fn roundtrips_container_dag_and_architecture_report_json() {
    use std::collections::BTreeMap;

    let mut sys_meta = BTreeMap::new();
    sys_meta.insert(
      "author".to_owned(),
      MetadataValue::String("parse-litertlm".to_owned()),
    );
    sys_meta.insert(
      "timestamp".to_owned(),
      MetadataValue::UInt64(10_000_000_000),
    );
    sys_meta.insert("offset".to_owned(), MetadataValue::Int64(-42_000_000_000));
    sys_meta.insert("scale".to_owned(), MetadataValue::Double(0.123_456_789_012));
    sys_meta.insert("verified".to_owned(), MetadataValue::Bool(true));
    sys_meta.insert("custom".to_owned(), MetadataValue::Unknown { type_tag: 99 });

    let dag = ContainerDag {
      format_version: FormatVersion {
        major: 1,
        minor: 9,
        patch: 0,
      },
      file_size: 4096,
      header_end_offset: 256,
      system_metadata: sys_meta,
      sections: vec![SectionInfo {
        index: 0,
        data_type: SectionDataType::TFLiteModel,
        data_type_code: 3,
        begin_offset: 256,
        end_offset: 4096,
        size_bytes: 3840,
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
        sha256: None,
        attributes: BTreeMap::new(),
      }],
      weight_sections: vec![WeightSectionRef {
        section_index: 1,
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
        begin_offset: 4096,
        end_offset: 8192,
        size_bytes: 4096,
      }],
      llm_metadata: Some(LlmMetadataInfo {
        section_index: 2,
        model_type: Some("qwen4".to_owned()),
        multimodal: Some(MultimodalPreprocessorInfo {
          delimiter_regex: None,
          vision: Some(VisionPreprocessorInfo {
            patch_width: Some(16),
            patch_height: Some(16),
            temporal_patch_size: Some(2),
            ..Default::default()
          }),
          audio: None,
        }),
        max_num_tokens: Some(32_768),
        start_token: Some(TokenSpec::Ids(vec![151_644])),
        stop_tokens: Vec::new(),
        pad_token: None,
        suppress_tokens: Vec::new(),
        sampler_params: Some(SamplerParamsInfo {
          sampler_type: "TOP_P".to_owned(),
          k: 20,
          p: 0.95,
          temperature: 1.0,
          seed: None,
          backend: "CPU".to_owned(),
          compute_exact_log_probs: false,
        }),
        channels: Vec::new(),
        prompt_templates: None,
        jinja_prompt_template: None,
        supports_thinking: Some(true),
        supports_function_calling: Some(true),
        kv_cache_init_value: None,
        min_runtime_version: Some("0.21.0".to_owned()),
        tool_call_config: None,
        legacy_tool_call: None,
      }),
      executor_metadata: Some(ExecutorMetadataInfo {
        section_index: 3,
        llm_executor: Some(LlmExecutorMetadataInfo {
          max_history_size: Some(32_768),
          state_buffers: vec![StateBufferSpec {
            prefill_input_name: "kv_cache_k_0".to_owned(),
            prefill_output_name: "kv_cache_k_0".to_owned(),
            decode_input_name: "kv_cache_k_0".to_owned(),
            decode_output_name: "kv_cache_k_0".to_owned(),
            policy: "UPDATE_IN_PLACE".to_owned(),
            state_type: StateBufferType::GlobalKeyCache,
            sequence_axis: Some(1),
            minimum_sequence_length: None,
            maximum_sequence_length: Some(32_768),
          }],
          attention_mask_settings: Some(AttentionMaskSettingsInfo {
            attention_mask_type: Some("CAUSAL".to_owned()),
            local_attention_mask_type: None,
            sliding_window_size: None,
          }),
        }),
        llm_npu_executor: None,
      }),
      tokenizer: Some(TokenizerInfo {
        section_index: 4,
        format: TokenizerFormat::HfTokenizerZlib,
        raw_section_bytes: 512,
        uncompressed_bytes: Some(2048),
        model_type: Some("BPE".to_owned()),
        base_vocab_size: 1000,
        added_tokens_count: 2,
        special_tokens_count: 1,
        byte_tokens_count: 0,
        total_vocab_size: 1002,
        byte_fallback: Some(false),
        unk_token: None,
        bos_token: None,
        eos_token: None,
        pad_token: None,
        pipeline: None,
        special_tokens: Vec::new(),
        resolved_metadata_tokens: BTreeMap::new(),
      }),
      sha256_checks: Some(vec![SectionSha256Check {
        section_index: 0,
        data_type: SectionDataType::TFLiteModel,
        result: Sha256CheckStatus::Verified,
      }]),
      models: vec![ModelDag {
        section_index: Some(0),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        backend_constraint: Some("gpu".to_owned()),
        tflite_version: 3,
        description: None,
        metadata: Vec::new(),
        signatures: Vec::new(),
        external_buffer_groups: Vec::new(),
        operator_histogram: BTreeMap::new(),
        weight_summary: WeightSummary::default(),
        state_feedback_edges: Vec::new(),
        subgraph_call_edges: Vec::new(),
        subgraphs: vec![SubgraphDag {
          index: 0,
          name: Some("decode".to_owned()),
          signature_keys: vec!["decode".to_owned()],
          inputs: vec![0],
          outputs: vec![1],
          tensors: vec![
            TensorNode {
              index: 0,
              name: Some("in".to_owned()),
              dtype: "FLOAT32".to_owned(),
              shape: vec![1, 4],
              shape_signature: None,
              has_rank: true,
              is_variable: false,
              is_graph_input: true,
              is_graph_output: false,
              role: TensorRole::GraphInput,
              state_type: None,
              storage: TensorStorage::None,
              quantization: Some(QuantizationInfo {
                quantized_dimension: 0,
                scale_count: 1,
                zero_point_count: 1,
                min_count: 0,
                max_count: 0,
                scalar_scale: Some(0.5),
                scalar_zero_point: Some(0),
                scalar_min: None,
                scalar_max: None,
                scales: None,
                zero_points: None,
                mins: None,
                maxes: None,
                details: Some(QuantizationDetailsInfo::Blockwise {
                  scales_tensor: 2,
                  zero_points_tensor: -1,
                  block_size: 32,
                  block_shape: Vec::new(),
                }),
              }),
              sparsity: None,
              variant_tensors: Vec::new(),
              inline_value: Some(SmallConstantValue::Float32(vec![1.0, 2.0])),
              producer_op: None,
              consumer_ops: vec![0],
            },
            TensorNode {
              index: 1,
              name: Some("out".to_owned()),
              dtype: "FLOAT32".to_owned(),
              shape: vec![1, 4],
              shape_signature: None,
              has_rank: true,
              is_variable: false,
              is_graph_input: false,
              is_graph_output: true,
              role: TensorRole::GraphOutput,
              state_type: None,
              storage: TensorStorage::ExternalBuffer {
                id: 7,
                group_index: 0,
                group_name: Some("weights".to_owned()),
                offset: 64,
                length: 128,
                packing: None,
              },
              quantization: None,
              sparsity: None,
              variant_tensors: Vec::new(),
              inline_value: None,
              producer_op: Some(0),
              consumer_ops: Vec::new(),
            },
          ],
          operators: vec![OperatorNode {
            index: 0,
            opcode_index: 0,
            op_name: "ADD".to_owned(),
            display_name: "ADD".to_owned(),
            builtin_code: 0,
            custom_code: None,
            version: 1,
            inputs: vec![Some(0), None],
            outputs: vec![Some(1)],
            intermediates: Vec::new(),
            mutating_variable_inputs: Vec::new(),
            composite: None,
            builtin_options_type: None,
            builtin_options: None,
            custom_options: None,
            subgraph_refs: Vec::new(),
          }],
          edges: vec![DataflowEdge {
            tensor_index: 0,
            from: EdgeEndpoint::GraphInput,
            to: EdgeEndpoint::Operator {
              op_index: 0,
              slot: 0,
            },
            is_constant: false,
            is_state: false,
          }],
        }],
      }],
    };

    let dag_json = serde_json::to_string(&dag).expect("serialize ContainerDag");
    let dag_roundtrip: ContainerDag =
      serde_json::from_str(&dag_json).expect("deserialize ContainerDag");
    assert_eq!(dag_roundtrip, dag);

    let mut report = analyze_architecture(&dag);
    report.unselected_variants.push(UnselectedComponentVariant {
      role: ComponentRole::LanguageModel,
      section_index: Some(5),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: Some("npu".to_owned()),
    });
    report.config_reconciliation = Some(ConfigReconciliation {
      config_path: "config.json".to_owned(),
      architectures: Vec::new(),
      model_type: Some("qwen4".to_owned()),
      matches: 1,
      divergences: 0,
      config_only: 0,
      binary_only: 0,
      items: vec![ReconciliationItem {
        field: "text.hidden_size".to_owned(),
        status: ReconciliationStatus::Match,
        binary_value: Some("2048".to_owned()),
        config_value: Some("2048".to_owned()),
        note: None,
      }],
    });

    let report_json = serde_json::to_string(&report).expect("serialize ArchitectureReport");
    let report_roundtrip: ArchitectureReport =
      serde_json::from_str(&report_json).expect("deserialize ArchitectureReport");
    assert_eq!(report_roundtrip, report);
  }
}
