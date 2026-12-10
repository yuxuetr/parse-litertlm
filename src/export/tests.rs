use super::*;
use crate::arch::{
  ArchitectureReport, InterLayerKind, MemoryFootprintEstimate, MixerBlock, MixerKind,
  ResidualStreamKind, TransformerLayerArch,
};
use crate::container::Sha256CheckStatus;
use crate::container::{HEADER_BEGIN_OFFSET, LITERTLM_MAGIC, sha256_hex};
use crate::dag::ParseOptions;
use crate::error::ParseError;
use crate::schema::{litertlm, tflite};
use crate::{parse_litertlm_bytes, parse_litertlm_file};
use flatbuffers::FlatBufferBuilder;

fn build_sample_tflite() -> Vec<u8> {
  let mut fbb = FlatBufferBuilder::new();

  let oc_comp = tflite::OperatorCode::create(
    &mut fbb,
    &tflite::OperatorCodeArgs {
      deprecated_builtin_code: 127,
      builtin_code: tflite::BuiltinOperator::STABLEHLO_COMPOSITE,
      version: 1,
      custom_code: None,
    },
  );
  let moe_code = fbb.create_string("moe");
  let oc_moe = tflite::OperatorCode::create(
    &mut fbb,
    &tflite::OperatorCodeArgs {
      deprecated_builtin_code: 32,
      builtin_code: tflite::BuiltinOperator::CUSTOM,
      version: 1,
      custom_code: Some(moe_code),
    },
  );
  let oc_add = tflite::OperatorCode::create(
    &mut fbb,
    &tflite::OperatorCodeArgs {
      deprecated_builtin_code: 0,
      builtin_code: tflite::BuiltinOperator::ADD,
      version: 1,
      custom_code: None,
    },
  );
  let opcodes = fbb.create_vector(&[oc_comp, oc_moe, oc_add]);

  let buf0 = tflite::Buffer::create(&mut fbb, &tflite::BufferArgs::default());
  let buffers = fbb.create_vector(&[buf0]);

  let g_name = fbb.create_string("tflite_weights");
  let g0 = tflite::ExternalBufferGroup::create(
    &mut fbb,
    &tflite::ExternalBufferGroupArgs { name: Some(g_name) },
  );
  let groups = fbb.create_vector(&[g0]);
  let eb1 = tflite::ExternalBuffer::create(
    &mut fbb,
    &tflite::ExternalBufferArgs {
      id: 1,
      group: 0,
      offset: 0,
      length: 4096,
      packing: None,
    },
  );
  let ebs = fbb.create_vector(&[eb1]);

  fn mk_tensor<'a>(
    fbb: &mut FlatBufferBuilder<'a>,
    name: &str,
    shape: &[i32],
    ty: tflite::TensorType,
    ext: u32,
  ) -> flatbuffers::WIPOffset<tflite::Tensor<'a>> {
    let n = fbb.create_string(name);
    let s = fbb.create_vector(shape);
    tflite::Tensor::create(
      fbb,
      &tflite::TensorArgs {
        name: Some(n),
        shape: Some(s),
        type_: ty,
        external_buffer: ext,
        has_rank: true,
        ..Default::default()
      },
    )
  }

  // Subgraph 0: input_ids + kv_cache_k_0 -> STABLEHLO_COMPOSITE(odml.sdpa -> sg1) -> CUSTOM(moe) -> logits
  let t0 = mk_tensor(&mut fbb, "input_ids", &[1, 1], tflite::TensorType::INT32, 0);
  let t1 = mk_tensor(
    &mut fbb,
    "kv_cache_k_0",
    &[1, 8, 256, 64],
    tflite::TensorType::FLOAT16,
    0,
  );
  let t2 = mk_tensor(
    &mut fbb,
    "attn_out",
    &[1, 1, 512],
    tflite::TensorType::FLOAT16,
    0,
  );
  let t3 = mk_tensor(
    &mut fbb,
    "moe_weights",
    &[64, 512, 512],
    tflite::TensorType::INT4,
    1,
  );
  let t4 = mk_tensor(
    &mut fbb,
    "logits",
    &[1, 1, 32000],
    tflite::TensorType::FLOAT32,
    0,
  );
  let sg0_tensors = fbb.create_vector(&[t0, t1, t2, t3, t4]);

  let comp_name = fbb.create_string("odml.sdpa");
  let comp_opts = tflite::StableHLOCompositeOptions::create(
    &mut fbb,
    &tflite::StableHLOCompositeOptionsArgs {
      name: Some(comp_name),
      decomposition_subgraph_index: 1,
      version: 1,
      ..Default::default()
    },
  );
  let op0_in = fbb.create_vector(&[0i32, 1]);
  let op0_out = fbb.create_vector(&[2i32]);
  let op0 = tflite::Operator::create(
    &mut fbb,
    &tflite::OperatorArgs {
      opcode_index: 0,
      inputs: Some(op0_in),
      outputs: Some(op0_out),
      builtin_options_2_type: tflite::BuiltinOptions2::StableHLOCompositeOptions,
      builtin_options_2: Some(comp_opts.as_union_value()),
      ..Default::default()
    },
  );

  let mut moe_fb = flexbuffers::Builder::default();
  {
    let mut m = moe_fb.start_map();
    m.push("top_k", 8i64);
  }
  let moe_opts = fbb.create_vector(moe_fb.view());
  let op1_in = fbb.create_vector(&[2i32, 3]);
  let op1_out = fbb.create_vector(&[4i32]);
  let op1 = tflite::Operator::create(
    &mut fbb,
    &tflite::OperatorArgs {
      opcode_index: 1,
      inputs: Some(op1_in),
      outputs: Some(op1_out),
      custom_options: Some(moe_opts),
      ..Default::default()
    },
  );

  let sg0_ops = fbb.create_vector(&[op0, op1]);
  let sg0_in = fbb.create_vector(&[0i32, 1]);
  let sg0_out = fbb.create_vector(&[4i32]);
  let sg0_name = fbb.create_string("decode");
  let sg0 = tflite::SubGraph::create(
    &mut fbb,
    &tflite::SubGraphArgs {
      tensors: Some(sg0_tensors),
      inputs: Some(sg0_in),
      outputs: Some(sg0_out),
      operators: Some(sg0_ops),
      name: Some(sg0_name),
      debug_metadata_index: -1,
    },
  );

  // Subgraph 1: composite decomposition body
  let d0 = mk_tensor(&mut fbb, "x", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
  let d1 = mk_tensor(&mut fbb, "y", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
  let d2 = mk_tensor(&mut fbb, "z", &[1, 1, 512], tflite::TensorType::FLOAT16, 0);
  let sg1_tensors = fbb.create_vector(&[d0, d1, d2]);
  let dop_in = fbb.create_vector(&[0i32, 1]);
  let dop_out = fbb.create_vector(&[2i32]);
  let dop = tflite::Operator::create(
    &mut fbb,
    &tflite::OperatorArgs {
      opcode_index: 2,
      inputs: Some(dop_in),
      outputs: Some(dop_out),
      ..Default::default()
    },
  );
  let sg1_ops = fbb.create_vector(&[dop]);
  let sg1_in = fbb.create_vector(&[0i32, 1]);
  let sg1_out = fbb.create_vector(&[2i32]);
  let sg1_name = fbb.create_string("sdpa_body");
  let sg1 = tflite::SubGraph::create(
    &mut fbb,
    &tflite::SubGraphArgs {
      tensors: Some(sg1_tensors),
      inputs: Some(sg1_in),
      outputs: Some(sg1_out),
      operators: Some(sg1_ops),
      name: Some(sg1_name),
      debug_metadata_index: -1,
    },
  );

  let subgraphs = fbb.create_vector(&[sg0, sg1]);
  let sig_k = fbb.create_string("decode_sig");
  let sig_in_k = fbb.create_string("tokens");
  let sig_in0 = tflite::TensorMap::create(
    &mut fbb,
    &tflite::TensorMapArgs {
      name: Some(sig_in_k),
      tensor_index: 0,
    },
  );
  let sig_in = fbb.create_vector(&[sig_in0]);
  let sig_out_k = fbb.create_string("logits");
  let sig_out0 = tflite::TensorMap::create(
    &mut fbb,
    &tflite::TensorMapArgs {
      name: Some(sig_out_k),
      tensor_index: 4,
    },
  );
  let sig_out = fbb.create_vector(&[sig_out0]);
  let sig = tflite::SignatureDef::create(
    &mut fbb,
    &tflite::SignatureDefArgs {
      inputs: Some(sig_in),
      outputs: Some(sig_out),
      signature_key: Some(sig_k),
      subgraph_index: 0,
    },
  );
  let sigs = fbb.create_vector(&[sig]);

  let root = tflite::Model::create(
    &mut fbb,
    &tflite::ModelArgs {
      version: 3,
      operator_codes: Some(opcodes),
      subgraphs: Some(subgraphs),
      buffers: Some(buffers),
      signature_defs: Some(sigs),
      external_buffer_groups: Some(groups),
      external_buffers: Some(ebs),
      ..Default::default()
    },
  );
  fbb.finish(root, Some("TFL3"));
  fbb.finished_data().to_vec()
}

fn build_sample_litertlm() -> Vec<u8> {
  let tflite_bytes = build_sample_tflite();
  let weights_bytes = vec![0xABu8; 4096];
  let model_hash = sha256_hex(&tflite_bytes);
  let weights_hash = sha256_hex(&weights_bytes);

  let sec0_begin = 16 * 1024usize;
  let sec0_end = sec0_begin + tflite_bytes.len();
  let sec1_begin = 32 * 1024usize;
  let sec1_end = sec1_begin + weights_bytes.len();

  let mut fbb = FlatBufferBuilder::new();
  fn kv<'a>(
    fbb: &mut FlatBufferBuilder<'a>,
    k: &str,
    v: &str,
  ) -> flatbuffers::WIPOffset<litertlm::KeyValuePair<'a>> {
    let key = fbb.create_string(k);
    let s = fbb.create_string(v);
    let sv = litertlm::StringValue::create(fbb, &litertlm::StringValueArgs { value: Some(s) });
    litertlm::KeyValuePair::create(
      fbb,
      &litertlm::KeyValuePairArgs {
        key: Some(key),
        value_type: litertlm::VData::StringValue,
        value: Some(sv.as_union_value()),
      },
    )
  }

  let sys_entries = vec![kv(&mut fbb, "Authors", "E2E")];
  let sys_vec = fbb.create_vector(&sys_entries);
  let sys_meta = litertlm::SystemMetadata::create(
    &mut fbb,
    &litertlm::SystemMetadataArgs {
      entries: Some(sys_vec),
    },
  );

  let s0_items = vec![
    kv(&mut fbb, "model_type", "tf_lite_prefill_decode"),
    kv(&mut fbb, "backend_constraint", "gpu"),
    kv(&mut fbb, "prefer_activation_type", "float16"),
    kv(&mut fbb, "sha256", &model_hash),
  ];
  let s0_items_vec = fbb.create_vector(&s0_items);
  let s0 = litertlm::SectionObject::create(
    &mut fbb,
    &litertlm::SectionObjectArgs {
      items: Some(s0_items_vec),
      begin_offset: sec0_begin as u64,
      end_offset: sec0_end as u64,
      data_type: litertlm::AnySectionDataType::TFLiteModel,
    },
  );

  let s1_items = vec![
    kv(&mut fbb, "model_type", "tf_lite_prefill_decode"),
    kv(&mut fbb, "sha256", &weights_hash),
  ];
  let s1_items_vec = fbb.create_vector(&s1_items);
  let s1 = litertlm::SectionObject::create(
    &mut fbb,
    &litertlm::SectionObjectArgs {
      items: Some(s1_items_vec),
      begin_offset: sec1_begin as u64,
      end_offset: sec1_end as u64,
      data_type: litertlm::AnySectionDataType::TFLiteWeights,
    },
  );

  let sec_vec = fbb.create_vector(&[s0, s1]);
  let sec_meta = litertlm::SectionMetadata::create(
    &mut fbb,
    &litertlm::SectionMetadataArgs {
      objects: Some(sec_vec),
    },
  );
  let root = litertlm::LiteRTLMMetaData::create(
    &mut fbb,
    &litertlm::LiteRTLMMetaDataArgs {
      system_metadata: Some(sys_meta),
      section_metadata: Some(sec_meta),
    },
  );
  fbb.finish(root, None);
  let fb = fbb.finished_data();
  let header_end = (HEADER_BEGIN_OFFSET + fb.len()) as u64;

  let mut out = vec![0u8; sec1_end];
  out[0..8].copy_from_slice(LITERTLM_MAGIC);
  out[8..12].copy_from_slice(&1u32.to_le_bytes());
  out[12..16].copy_from_slice(&9u32.to_le_bytes());
  out[16..20].copy_from_slice(&0u32.to_le_bytes());
  out[24..32].copy_from_slice(&header_end.to_le_bytes());
  out[HEADER_BEGIN_OFFSET..header_end as usize].copy_from_slice(fb);
  out[sec0_begin..sec0_end].copy_from_slice(&tflite_bytes);
  out[sec1_begin..sec1_end].copy_from_slice(&weights_bytes);
  out
}

#[test]
fn end_to_end_parse_summary_json_and_dot_export() {
  let bytes = build_sample_litertlm();
  let opts = ParseOptions {
    verify_sha256: true,
    ..ParseOptions::default()
  };
  let dag = parse_litertlm_bytes(&bytes, &opts).expect("e2e parse");

  assert_eq!(dag.sections.len(), 2);
  assert_eq!(dag.weight_sections.len(), 1);
  assert_eq!(dag.models.len(), 1);
  assert!(
    dag
      .sha256_checks
      .as_ref()
      .expect("sha256 checks")
      .iter()
      .all(|c| c.result == Sha256CheckStatus::Verified)
  );

  // JSON round-trip validity check.
  let json_str = serde_json::to_string_pretty(&dag).expect("serialize json");
  let parsed_json: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
  assert_eq!(
    parsed_json["models"][0]["signatures"][0]["signature_key"],
    "decode_sig"
  );
  assert_eq!(
    parsed_json["models"][0]["subgraphs"][0]["operators"][1]["custom_options"]["value"]["top_k"],
    8
  );

  // Summary check (grouped default + verbose --all-subgraphs mode).
  let summary = format_summary(&dag);
  assert!(summary.contains("LiteRT-LM Container v1.9.0"));
  assert!(summary.contains("prefer_activation_type=float16"));
  assert!(summary.contains("TFLiteWeights"));

  let arch_report = crate::arch::analyze_architecture(&dag);
  assert_eq!(
    arch_report.pipeline.components[0]
      .section_attributes
      .get("prefer_activation_type")
      .and_then(MetadataValue::as_str),
    Some("float16")
  );
  let arch_text = format_architecture_report(&arch_report, &ArchSummaryOptions::default());
  assert!(arch_text.contains("prefer_activation_type=float16"));
  assert!(summary.contains("STABLEHLO_COMPOSITE:odml.sdpa"));
  assert!(summary.contains("CUSTOM:moe"));
  assert!(summary.contains("sg#0 (decode) -> [CompositeDecomposition (odml.sdpa)] x1"));
  assert!(summary.contains("Composite Decomposition Subgraphs"));

  let verbose = format_summary_with_options(
    &dag,
    &SummaryOptions {
      show_all_subgraphs: true,
      show_template: false,
    },
  );
  assert!(verbose.contains("sg#0 -> sg#1"));

  // DOT folded view (resolving by SignatureDef key!).
  let model = &dag.models[0];
  let dot_folded = to_dot(
    model,
    &DotOptions {
      subgraph: Some(SubgraphSelector::NameOrSignature("decode_sig".to_owned())),
      expand_composites: false,
      include_weights: false,
      op_range: None,
    },
  )
  .expect("dot folded");
  assert!(dot_folded.contains("STABLEHLO_COMPOSITE:odml.sdpa"));
  assert!(dot_folded.contains("decomp -> sg#1"));
  assert!(dot_folded.contains("weights: [64,512,512] INT4 (ext 4.0 KiB)"));
  assert!(!dot_folded.contains("cluster_sg_1"));

  // DOT expanded view with explicit weights and op slicing.
  let dot_expanded = to_dot(
    model,
    &DotOptions {
      subgraph: Some(SubgraphSelector::Index(0)),
      expand_composites: true,
      include_weights: true,
      op_range: Some((0, 2)),
    },
  )
  .expect("dot expanded");
  assert!(dot_expanded.contains("subgraph cluster_sg_0"));
  assert!(dot_expanded.contains("subgraph cluster_sg_1"));
  assert!(dot_expanded.contains("sg0_op0 -> sg1_entry"));
  assert!(dot_expanded.contains("sg0_const3"));

  // File-backed mmap E2E path.
  let tmp = std::env::temp_dir().join(format!(
    "parse_litertlm_e2e_{}.litertlm",
    std::process::id()
  ));
  std::fs::write(&tmp, &bytes).expect("write temp file");
  let file_dag = parse_litertlm_file(&tmp, &opts).expect("mmap e2e parse");
  assert_eq!(file_dag, dag);
  let _ = std::fs::remove_file(&tmp);
}

#[test]
fn rejects_non_tflite_section_filter() {
  let bytes = build_sample_litertlm();
  let res = parse_litertlm_bytes(
    &bytes,
    &ParseOptions {
      section_filter: Some(1), // Section 1 is TFLiteWeights, not TFLiteModel
      ..ParseOptions::default()
    },
  );
  assert!(matches!(res, Err(ParseError::Selection(_))));
}

#[test]
fn formats_tokenizer_resolved_tokens_metadata_and_dot_inline_constants() {
  let mut resolved = BTreeMap::new();
  resolved.insert(248_046, "<|im_end|>".to_owned());
  let tok = TokenizerInfo {
    section_index: 0,
    format: TokenizerFormat::HfTokenizerZlib,
    raw_section_bytes: 4_000_000,
    uncompressed_bytes: Some(20_000_000),
    model_type: Some("BPE".to_owned()),
    base_vocab_size: 248_044,
    added_tokens_count: 33,
    special_tokens_count: 27,
    byte_tokens_count: 0,
    total_vocab_size: 248_077,
    byte_fallback: None,
    unk_token: None,
    bos_token: None,
    eos_token: None,
    pad_token: None,
    pipeline: None,
    special_tokens: vec![
      crate::tokenizer::TokenizerSpecialToken {
        id: 248_046,
        content: "<|im_end|>".to_owned(),
        kind: "special".to_owned(),
      },
      crate::tokenizer::TokenizerSpecialToken {
        id: 248_060,
        content: "<|fim_prefix|>".to_owned(),
        kind: "added".to_owned(),
      },
    ],
    resolved_metadata_tokens: resolved.clone(),
  };
  assert_eq!(
    format_token_spec_resolved(&TokenSpec::Ids(vec![248_046]), Some(&resolved)),
    "[248046] (\"<|im_end|>\")"
  );

  let mut tok_out = String::new();
  format_tokenizer_block(&mut tok_out, &tok, Some(248_320));
  assert!(tok_out.contains("HF_Tokenizer_Zlib | model=BPE"));
  assert!(tok_out.contains("total=248077 | embedding=248320 (+243 padded)"));
  assert!(tok_out.contains("added_tokens (2: 1 special, 1 non-special):"));
  assert!(tok_out.contains("248046:\"<|im_end|>\""));

  let sp_tok = TokenizerInfo {
    section_index: 1,
    format: TokenizerFormat::SpTokenizer,
    raw_section_bytes: 2_000_000,
    uncompressed_bytes: None,
    model_type: Some("BPE".to_owned()),
    base_vocab_size: 165_841,
    added_tokens_count: 1,
    special_tokens_count: 2,
    byte_tokens_count: 256,
    total_vocab_size: 166_144,
    byte_fallback: Some(true),
    unk_token: None,
    bos_token: None,
    eos_token: None,
    pad_token: None,
    pipeline: None,
    special_tokens: vec![
      crate::tokenizer::TokenizerSpecialToken {
        id: 0,
        content: "<unk>".to_owned(),
        kind: "unknown".to_owned(),
      },
      crate::tokenizer::TokenizerSpecialToken {
        id: 1,
        content: "<s>".to_owned(),
        kind: "control".to_owned(),
      },
      crate::tokenizer::TokenizerSpecialToken {
        id: 166_100,
        content: "<|im_start|>".to_owned(),
        kind: "user_defined".to_owned(),
      },
    ],
    resolved_metadata_tokens: BTreeMap::new(),
  };
  let mut sp_out = String::new();
  format_tokenizer_block(&mut sp_out, &sp_tok, None);
  assert!(sp_out.contains("special/user_defined_tokens (3: 2 special, 1 user_defined):"));

  assert_eq!(
    format_small_const(&SmallConstantValue::Int32(vec![1, 16, 1, 128])),
    "[1,16,1,128]"
  );
  assert_eq!(
    format_small_const(&SmallConstantValue::Float32(vec![0.088_388_35])),
    "0.0884"
  );

  let sp = SamplerParamsInfo {
    sampler_type: "TOP_P".to_owned(),
    k: 20,
    p: 0.95,
    temperature: 1.0,
    seed: Some(42),
    backend: "GPU".to_owned(),
    compute_exact_log_probs: true,
  };
  assert_eq!(
    format_sampler_params(&sp),
    "type=TOP_P, k=20, p=0.95, temperature=1, seed=42, backend=GPU, exact_log_probs=true"
  );
  let sp_default = SamplerParamsInfo {
    sampler_type: "TOP_P".to_owned(),
    k: 20,
    p: 0.95,
    temperature: 1.0,
    seed: None,
    backend: "UNSPECIFIED".to_owned(),
    compute_exact_log_probs: false,
  };
  assert_eq!(
    format_sampler_params(&sp_default),
    "type=TOP_P, k=20, p=0.95, temperature=1"
  );

  let arch_with_sampler = ArchitectureReport {
    format_version: crate::container::FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 1024,
    llm_metadata: Some(crate::arch::ArchLlmMetadataSummary {
      model_type: Some("qwen4".to_owned()),
      max_num_tokens: Some(262_144),
      start_token: None,
      stop_tokens: Vec::new(),
      pad_token: None,
      sampler_params: Some(sp_default),
      supports_thinking: Some(true),
      supports_function_calling: Some(true),
      min_runtime_version: Some("0.21.0".to_owned()),
      channels: Vec::new(),
      prompt_templates: None,
      tool_call_config: None,
      legacy_tool_call: None,
      multimodal: None,
    }),
    tokenizer: None,
    pipeline: crate::arch::SystemPipeline {
      components: Vec::new(),
      edges: Vec::new(),
    },
    unselected_variants: Vec::new(),
    language_model: None,
    vision_encoder: None,
    audio_encoder: None,
    per_layer_embedder: None,
    mtp_drafter: None,
    adapters: Vec::new(),
    quantization_summary: crate::arch::QuantizationSummary::default(),
    memory_estimate: None,
    config_reconciliation: None,
  };
  let arch_txt = format_architecture_report(&arch_with_sampler, &ArchSummaryOptions::default());
  assert!(arch_txt.contains("Sampler: type=TOP_P, k=20, p=0.95, temperature=1"));
  let arch_json: serde_json::Value =
    serde_json::to_value(&arch_with_sampler).expect("arch report json");
  assert_eq!(arch_json["llm_metadata"]["sampler_params"]["k"], 20);
  assert_eq!(
    arch_json["llm_metadata"]["sampler_params"]["sampler_type"],
    "TOP_P"
  );
}

#[test]
fn exports_level1_level2_architecture_dot_with_pipeline_multistream_and_ple() {
  let report = ArchitectureReport {
    format_version: crate::container::FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 4096,
    llm_metadata: None,
    tokenizer: None,
    pipeline: crate::arch::SystemPipeline {
      components: vec![
        crate::arch::ComponentSummary {
          section_index: Some(4),
          model_type: Some("tf_lite_embedder".to_owned()),
          role: crate::arch::ComponentRole::Embedder,
          backend_constraint: None,
          signatures: vec!["embedder".to_owned()],
          weight_bytes: 1024,
          estimated_params: 256,
          quantization_buckets: Vec::new(),
          section_attributes: BTreeMap::new(),
          metadata: Vec::new(),
        },
        crate::arch::ComponentSummary {
          section_index: Some(3),
          model_type: Some("tf_lite_prefill_decode".to_owned()),
          role: crate::arch::ComponentRole::LanguageModel,
          backend_constraint: None,
          signatures: vec!["decode".to_owned()],
          weight_bytes: 8192,
          estimated_params: 2048,
          quantization_buckets: Vec::new(),
          section_attributes: BTreeMap::new(),
          metadata: Vec::new(),
        },
        crate::arch::ComponentSummary {
          section_index: Some(6),
          model_type: Some("tf_lite_vision_encoder".to_owned()),
          role: crate::arch::ComponentRole::VisionEncoder,
          backend_constraint: None,
          signatures: vec!["vision_768".to_owned()],
          weight_bytes: 2048,
          estimated_params: 512,
          quantization_buckets: Vec::new(),
          section_attributes: BTreeMap::new(),
          metadata: Vec::new(),
        },
      ],
      edges: vec![crate::arch::PipelineEdge {
        from_component: "tf_lite_embedder (#4)".to_owned(),
        to_component: "tf_lite_prefill_decode (#3)".to_owned(),
        from_port: "embeddings".to_owned(),
        to_port: "embeddings".to_owned(),
        dtype: "FLOAT32".to_owned(),
        shape: vec![1, 1, 2048],
      }],
    },
    language_model: Some(crate::arch::LanguageModelArch {
      section_index: Some(3),
      canonical_signature: "decode".to_owned(),
      canonical_subgraph: 0,
      dimensions: crate::arch::ModelDimensions {
        vocab_size: Some(248_320),
        hidden_size: Some(2048),
        num_layers: 2,
        max_context_length: Some(262_144),
        attention_heads: vec![16],
        kv_heads: vec![2],
        head_dims: vec![128, 256],
        intermediate_sizes: vec![512],
        tie_word_embeddings_detected: None,
      },
      residual_stream: crate::arch::ResidualStreamInfo {
        kind: ResidualStreamKind::MultiStreamHyperConnection,
        num_streams: 4,
        stream_shape: vec![1, 4, 2048],
        bottleneck_dim: Some(256),
        uses_stream_write_scaling: true,
      },
      attention_mask: None,
      stem: Some(crate::arch::StemInfo {
        embedding_source: crate::arch::EmbeddingSource::ExternalEmbedder,
        embedding_shape: Some(vec![1, 1, 2048]),
        embedding_quant: None,
        op_range: (0, 10),
      }),
      layer_schedule: vec![
        crate::arch::LayerScheduleRun {
          count: 1,
          pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
          start_layer: 0,
          end_layer_inclusive: 0,
        },
        crate::arch::LayerScheduleRun {
          count: 1,
          pattern_tag: "QSA(Gated)+MoE+Shared".to_owned(),
          start_layer: 1,
          end_layer_inclusive: 1,
        },
      ],
      layers: vec![
        TransformerLayerArch {
          layer_index: 0,
          op_range: (10, 40),
          pattern_tag: "GatedDeltaNet+MoE+Shared".to_owned(),
          mixer: MixerBlock {
            kind: MixerKind::GatedDeltaNet,
            op_range: (10, 25),
            num_heads: Some(32),
            num_kv_heads: None,
            head_dim: Some(128),
            qk_norm: false,
            v_norm: false,
            output_gate: true,
            attention_scale: None,
            norms: Vec::new(),
            rope: None,
            kv_cache: None,
            sparse_indexer: None,
            gated_delta: Some(crate::arch::GatedDeltaInfo {
              conv_kernel: Some(4),
              conv_dim: Some(8192),
              conv_use_silu: Some(true),
              num_v_heads: Some(32),
              head_dim: Some(128),
              state_shape: vec![1, 32, 128, 128],
              output_gate_type: Some("sigmoid".to_owned()),
              state_dtype: Some("float32".to_owned()),
              state_names: Vec::new(),
            }),
            projections: Vec::new(),
            composite_ops: Vec::new(),
          },
          ffn: None,
          post_layer_injections: vec![crate::arch::InterLayerBlock {
            kind: InterLayerKind::PleInjection,
            op_range: (40, 55),
            ple_input_shape: Some(vec![1, 1, 1, 2048]),
            conv_steps: 3,
            conv_kernel: Some(4),
            state_names: vec!["kv_cache_ple_c_1_0".to_owned()],
            composite_ops: Vec::new(),
            weight_bytes: 512,
            estimated_params: 128,
          }],
          weight_bytes: 1024,
          estimated_params: 256,
          weight_quant_schemes: Vec::new(),
        },
        TransformerLayerArch {
          layer_index: 1,
          op_range: (55, 85),
          pattern_tag: "QSA(Gated)+MoE+Shared".to_owned(),
          mixer: MixerBlock {
            kind: MixerKind::SparseAttention,
            op_range: (55, 70),
            num_heads: Some(16),
            num_kv_heads: Some(2),
            head_dim: Some(256),
            qk_norm: true,
            v_norm: false,
            output_gate: true,
            attention_scale: None,
            norms: Vec::new(),
            rope: None,
            kv_cache: None,
            sparse_indexer: None,
            gated_delta: None,
            projections: Vec::new(),
            composite_ops: Vec::new(),
          },
          ffn: None,
          post_layer_injections: Vec::new(),
          weight_bytes: 1024,
          estimated_params: 256,
          weight_quant_schemes: Vec::new(),
        },
      ],
      head: Some(crate::arch::LmHeadInfo {
        op_range: (85, 90),
        final_norm: None,
        lm_head_shape: Some(vec![248_320, 2048]),
        lm_head_quant: Some("INT8 per_channel".to_owned()),
        vocab_size: Some(248_320),
        uses_hyper_connection_collapse: true,
      }),
      special_operators: Vec::new(),
    }),
    vision_encoder: None,
    audio_encoder: None,
    per_layer_embedder: None,
    mtp_drafter: None,
    adapters: Vec::new(),
    unselected_variants: Vec::new(),
    quantization_summary: crate::arch::QuantizationSummary::default(),
    memory_estimate: None,
    config_reconciliation: None,
  };

  let dot = architecture_to_dot(&report);
  assert!(dot.starts_with("digraph litertlm_arch {"));
  assert!(dot.contains("subgraph cluster_pipeline"));
  assert!(dot.contains("comp_0 -> comp_1"));
  assert!(dot.contains("subgraph cluster_lm"));
  assert!(dot.contains("lm_stem -> lm_stream;"));
  assert!(dot.contains("Multi-Stream Residual Highway"));
  assert!(dot.contains("lm_stream -> lm_run_0;"));
  assert!(dot.contains("lm_inj_0_0"));
  assert!(dot.contains("Post-L0 PleInjection"));
  assert!(dot.contains("lm_inj_0_0 -> lm_run_1;"));
  assert!(dot.contains("lm_run_1 -> lm_head;"));
  assert!(dot.trim_end().ends_with('}'));
}

#[test]
fn formats_unselected_variants_and_backend_annotated_backbone_heading() {
  let report = ArchitectureReport {
    format_version: crate::container::FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 4096,
    llm_metadata: None,
    tokenizer: None,
    pipeline: crate::arch::SystemPipeline {
      components: vec![crate::arch::ComponentSummary {
        section_index: Some(3),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        role: crate::arch::ComponentRole::LanguageModel,
        backend_constraint: Some("npu".to_owned()),
        signatures: vec!["decode".to_owned()],
        weight_bytes: 2048,
        estimated_params: 1024,
        quantization_buckets: Vec::new(),
        section_attributes: BTreeMap::new(),
        metadata: Vec::new(),
      }],
      edges: Vec::new(),
    },
    unselected_variants: vec![crate::arch::UnselectedComponentVariant {
      role: crate::arch::ComponentRole::LanguageModel,
      section_index: Some(2),
      model_type: Some("tf_lite_prefill_decode".to_owned()),
      backend_constraint: Some("gpu".to_owned()),
    }],
    language_model: Some(crate::arch::LanguageModelArch {
      section_index: Some(3),
      canonical_signature: "decode".to_owned(),
      canonical_subgraph: 0,
      dimensions: crate::arch::ModelDimensions {
        num_layers: 2,
        hidden_size: Some(256),
        ..Default::default()
      },
      residual_stream: crate::arch::ResidualStreamInfo {
        kind: crate::arch::ResidualStreamKind::Standard,
        num_streams: 1,
        stream_shape: vec![1, 1, 256],
        bottleneck_dim: None,
        uses_stream_write_scaling: false,
      },
      attention_mask: None,
      stem: None,
      layer_schedule: Vec::new(),
      layers: Vec::new(),
      head: None,
      special_operators: Vec::new(),
    }),
    vision_encoder: None,
    audio_encoder: None,
    per_layer_embedder: None,
    mtp_drafter: None,
    adapters: Vec::new(),
    quantization_summary: crate::arch::QuantizationSummary::default(),
    memory_estimate: Some(MemoryFootprintEstimate {
      weights_total_bytes: 2 * 1024 * 1024,
      component_weights: vec![crate::arch::ComponentMemoryEntry {
        section_index: Some(3),
        model_type: Some("tf_lite_prefill_decode".to_owned()),
        role: crate::arch::ComponentRole::LanguageModel,
        backend_constraint: Some("npu".to_owned()),
        weight_bytes: 2 * 1024 * 1024,
      }],
      state_summary: Some(crate::arch::StateMemorySummary {
        global_kv_buffers: 2,
        global_kv_bytes_per_token: 1024,
        swa_kv_buffers: 2,
        swa_fixed_cap_bytes: 512 * 1024,
        kv_shared_layers: 4,
        recurrent_state_buffers: 1,
        recurrent_state_bytes: 256 * 1024,
        other_state_buffers: 0,
        other_state_constant_bytes: 0,
        other_state_bytes_per_token: 0,
        state_dtypes: vec!["FLOAT16".to_owned()],
      }),
      context_estimates: vec![
        crate::arch::ContextMemoryPoint {
          context_length: 4096,
          labels: vec!["default_ctx".to_owned()],
          global_kv_bytes: 4 * 1024 * 1024,
          swa_kv_bytes: 512 * 1024,
          recurrent_state_bytes: 256 * 1024,
          other_state_bytes: 0,
          total_state_bytes: 4 * 1024 * 1024 + 768 * 1024,
          total_estimated_bytes: 6 * 1024 * 1024 + 768 * 1024 + 128 * 1024,
        },
        crate::arch::ContextMemoryPoint {
          context_length: 32_768,
          labels: vec!["max_ctx".to_owned()],
          global_kv_bytes: 32 * 1024 * 1024,
          swa_kv_bytes: 512 * 1024,
          recurrent_state_bytes: 256 * 1024,
          other_state_bytes: 0,
          total_state_bytes: 32 * 1024 * 1024 + 768 * 1024,
          total_estimated_bytes: 34 * 1024 * 1024 + 768 * 1024 + 128 * 1024,
        },
      ],
      decode_activation_peak: Some(crate::arch::ActivationPeakEstimate {
        subgraph_index: 0,
        signature: "decode".to_owned(),
        peak_bytes: 128 * 1024,
        peak_live_tensors: 4,
        peak_op_index: Some(12),
        peak_op_name: Some("FULLY_CONNECTED".to_owned()),
        largest_tensor_name: Some("logits".to_owned()),
        largest_tensor_shape: vec![1, 1, 16_384],
        largest_tensor_dtype: Some("FLOAT32".to_owned()),
        largest_tensor_bytes: 64 * 1024,
        dynamic_tensors_skipped: 0,
      }),
    }),
    config_reconciliation: None,
  };

  let txt = format_architecture_report(&report, &ArchSummaryOptions::default());
  assert!(txt.contains("Unselected Variants (use --section <N> or --backend <B> to inspect):"));
  assert!(txt.contains("#2    tf_lite_prefill_decode     LanguageModel      backend=gpu"));
  assert!(txt.contains(
    "Language Model Backbone (Section #3 | backend=npu | sig='decode' -> sg#0, 2 layers):"
  ));
  assert!(txt.contains("Static On-Device Memory Footprint Estimate"));
  assert!(txt.contains("Global KV: 2 bufs (1.0 KiB/tok)"));
  assert!(txt.contains("SWA Ring (fixed-cap): 2 bufs (512.0 KiB)"));
  assert!(txt.contains("KV-Shared: 4 layers (0 B extra)"));
  assert!(txt.contains("Recurrent/GDN (constant): 1 bufs (256.0 KiB)"));
  assert!(
    txt.contains("Decode Activation Peak (sig='decode' -> sg#0, top-level liveness): 128.0 KiB")
  );
  assert!(txt.contains("4K (4096)"));
  assert!(txt.contains("32K (32768)"));

  let json_val: serde_json::Value = serde_json::to_value(&report).expect("arch json");
  assert_eq!(
    json_val["unselected_variants"].as_array().map(Vec::len),
    Some(1)
  );
  assert_eq!(json_val["unselected_variants"][0]["section_index"], 2);
  assert_eq!(
    json_val["unselected_variants"][0]["backend_constraint"],
    "gpu"
  );
}

#[test]
fn renders_offline_html_explorer_with_escaping_and_composite_subgraphs() {
  let bytes = build_sample_litertlm();
  let dag = parse_litertlm_bytes(&bytes, &ParseOptions::default()).expect("parse sample");
  let report = crate::arch::analyze_architecture(&dag);
  let models: Vec<&crate::dag::ModelDag> = dag.models.iter().collect();

  let html = render_architecture_html(
    &report,
    &models,
    &HtmlExplorerOptions {
      title: Some("</script><script>alert(\"xss\")</script>".to_owned()),
      ..HtmlExplorerOptions::default()
    },
  )
  .expect("render html");

  assert!(html.starts_with("<!doctype html>"));
  assert!(
    html.contains(
      "<title>&lt;/script&gt;&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;</title>"
    )
  );
  // Zero external network fetches (only XML SVG namespace URI is permitted).
  assert!(!html.contains("https://"));
  assert!(!html.contains("cdn."));

  let start_marker = "<script id=\"litertlm-data\" type=\"application/json\">";
  let start_idx = html.find(start_marker).expect("payload script tag") + start_marker.len();
  let end_idx = html[start_idx..].find("</script>").expect("closing tag") + start_idx;
  let embedded_json = &html[start_idx..end_idx];
  assert!(!embedded_json.contains("</script>"));
  assert!(embedded_json.contains("\\u003c/script\\u003e"));

  let parsed: serde_json::Value = serde_json::from_str(embedded_json).expect("valid embedded json");
  assert_eq!(
    parsed["title"].as_str(),
    Some("</script><script>alert(\"xss\")</script>")
  );
  let graphs = parsed["graphs"].as_array().expect("embedded graphs");
  assert_eq!(graphs.len(), 1);
  let subgraphs = graphs[0]["subgraphs"].as_array().expect("subgraphs");
  // Main decode subgraph + composite decomposition subgraph.
  assert!(subgraphs.len() >= 2);
}

#[test]
fn exports_model_explorer_json_with_hierarchical_layer_namespaces() {
  let mk_t = |index: usize, name: &str| crate::dag::TensorNode {
    index,
    name: Some(name.to_owned()),
    dtype: "FLOAT32".to_owned(),
    shape: vec![1, 64],
    shape_signature: None,
    has_rank: true,
    is_variable: false,
    is_graph_input: index == 0,
    is_graph_output: index == 6,
    role: if index == 0 {
      crate::dag::TensorRole::GraphInput
    } else if index == 6 {
      crate::dag::TensorRole::GraphOutput
    } else {
      crate::dag::TensorRole::Activation
    },
    state_type: None,
    storage: crate::dag::TensorStorage::None,
    quantization: None,
    sparsity: None,
    variant_tensors: Vec::new(),
    inline_value: None,
    producer_op: if index == 0 { None } else { Some(index - 1) },
    consumer_ops: if index == 6 { Vec::new() } else { vec![index] },
  };
  let mk_op = |index: usize, op_name: &str| crate::dag::OperatorNode {
    index,
    opcode_index: 0,
    op_name: op_name.to_owned(),
    display_name: op_name.to_owned(),
    builtin_code: 0,
    custom_code: None,
    version: 1,
    inputs: vec![Some(index)],
    outputs: vec![Some(index + 1)],
    intermediates: Vec::new(),
    mutating_variable_inputs: Vec::new(),
    composite: None,
    builtin_options_type: None,
    builtin_options: None,
    custom_options: None,
    subgraph_refs: Vec::new(),
  };

  let model = crate::dag::ModelDag {
    section_index: Some(2),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: Some("gpu".to_owned()),
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![crate::dag::SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![crate::dag::SignaturePort {
        name: "tokens".to_owned(),
        tensor_index: 0,
      }],
      outputs: vec![crate::dag::SignaturePort {
        name: "logits".to_owned(),
        tensor_index: 6,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: crate::dag::WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![crate::dag::SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![0],
      outputs: vec![6],
      tensors: (0..=6).map(|i| mk_t(i, &format!("t{i}"))).collect(),
      operators: vec![
        mk_op(0, "GATHER"),
        mk_op(1, "FULLY_CONNECTED"),
        mk_op(2, "ADD"),
        mk_op(3, "FULLY_CONNECTED"),
        mk_op(4, "ADD"),
        mk_op(5, "FULLY_CONNECTED"),
      ],
      edges: Vec::new(),
    }],
  };

  let report = ArchitectureReport {
    format_version: crate::container::FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 1024,
    llm_metadata: None,
    tokenizer: None,
    pipeline: crate::arch::SystemPipeline {
      components: Vec::new(),
      edges: Vec::new(),
    },
    unselected_variants: Vec::new(),
    language_model: Some(crate::arch::LanguageModelArch {
      section_index: Some(2),
      canonical_signature: "decode".to_owned(),
      canonical_subgraph: 0,
      dimensions: crate::arch::ModelDimensions {
        num_layers: 1,
        ..Default::default()
      },
      residual_stream: crate::arch::ResidualStreamInfo {
        kind: ResidualStreamKind::Standard,
        num_streams: 1,
        stream_shape: vec![1, 1, 64],
        bottleneck_dim: None,
        uses_stream_write_scaling: false,
      },
      attention_mask: None,
      stem: None,
      layer_schedule: Vec::new(),
      layers: vec![TransformerLayerArch {
        layer_index: 0,
        op_range: (1, 5),
        pattern_tag: "FullAttn + SwiGLU".to_owned(),
        mixer: MixerBlock {
          kind: MixerKind::FullAttention,
          op_range: (1, 3),
          num_heads: Some(4),
          num_kv_heads: Some(4),
          head_dim: Some(16),
          qk_norm: false,
          v_norm: false,
          output_gate: false,
          attention_scale: None,
          norms: Vec::new(),
          rope: None,
          kv_cache: None,
          sparse_indexer: None,
          gated_delta: None,
          projections: Vec::new(),
          composite_ops: Vec::new(),
        },
        ffn: Some(crate::arch::FfnBlock {
          kind: crate::arch::FfnKind::SwiGlu,
          op_range: (3, 5),
          fused: false,
          intermediate_size: Some(256),
          gelu_approximate: None,
          norms: Vec::new(),
          moe: None,
          projections: Vec::new(),
          composite_ops: Vec::new(),
        }),
        post_layer_injections: Vec::new(),
        weight_bytes: 0,
        estimated_params: 0,
        weight_quant_schemes: Vec::new(),
      }],
      head: None,
      special_operators: Vec::new(),
    }),
    vision_encoder: None,
    audio_encoder: None,
    per_layer_embedder: None,
    mtp_drafter: None,
    adapters: Vec::new(),
    quantization_summary: crate::arch::QuantizationSummary::default(),
    memory_estimate: None,
    config_reconciliation: None,
  };

  let col = export_model_explorer_json(&report, &[&model], Some("demo"));
  assert_eq!(col.label, "demo");
  assert_eq!(col.graphs.len(), 1);
  let g = &col.graphs[0];
  assert_eq!(g.id, "tf_lite_prefill_decode_sec2");
  let ns_of = |id: &str| {
    g.nodes
      .iter()
      .find(|n| n.id == id)
      .map(|n| n.namespace.as_str())
  };
  assert_eq!(ns_of("op_0"), Some("language_model/stem"));
  assert_eq!(ns_of("op_1"), Some("language_model/layer_00/mixer"));
  assert_eq!(ns_of("op_2"), Some("language_model/layer_00/mixer"));
  assert_eq!(ns_of("op_3"), Some("language_model/layer_00/ffn"));
  assert_eq!(ns_of("op_4"), Some("language_model/layer_00/ffn"));
  assert_eq!(ns_of("op_5"), Some("language_model/lm_head"));
  assert!(g.nodes.iter().any(|n| n.id == "GraphInputs"));
  assert!(g.nodes.iter().any(|n| n.id == "GraphOutputs"));

  let json_str = serde_json::to_string(&col).expect("serialize model explorer json");
  let roundtrip: ModelExplorerCollection =
    serde_json::from_str(&json_str).expect("deserialize model explorer json");
  assert_eq!(roundtrip, col);
}
