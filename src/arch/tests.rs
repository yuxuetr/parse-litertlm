use std::collections::BTreeMap;

use super::memory::estimate_decode_activation_peak;
use super::*;
use crate::container::{SectionDataType, SectionInfo};
use crate::dag::{
  CompositeInfo, ExternalBufferGroupInfo, QuantizationInfo, SignatureInfo, SignaturePort,
  WeightSummary,
};
use crate::dag::{
  OperatorNode, QuantizationDetailsInfo, SmallConstantValue, SubgraphDag, TensorNode, TensorRole,
  TensorStorage,
};
use crate::proto::LlmMetadataInfo;
use crate::proto::{ExecutorMetadataInfo, StateBufferType};

#[allow(clippy::too_many_arguments)]
fn mk_tensor(
  index: usize,
  name: &str,
  dtype: &str,
  shape: Vec<i32>,
  role: TensorRole,
  state_type: Option<StateBufferType>,
  storage: TensorStorage,
  quantization: Option<QuantizationInfo>,
) -> TensorNode {
  TensorNode {
    index,
    name: Some(name.to_owned()),
    dtype: dtype.to_owned(),
    shape,
    shape_signature: None,
    has_rank: true,
    is_variable: false,
    is_graph_input: role == TensorRole::GraphInput || role == TensorRole::State,
    is_graph_output: role == TensorRole::GraphOutput,
    role,
    state_type,
    storage,
    quantization,
    sparsity: None,
    variant_tensors: Vec::new(),
    inline_value: None,
    producer_op: None,
    consumer_ops: Vec::new(),
  }
}

fn mk_op(
  index: usize,
  op_name: &str,
  inputs: Vec<usize>,
  outputs: Vec<usize>,
  composite: Option<CompositeInfo>,
  custom_code: Option<&str>,
  custom_options: Option<DecodedCustomOptions>,
) -> OperatorNode {
  let display_name = if let Some(c) = &composite {
    format!("STABLEHLO_COMPOSITE:{}", c.name)
  } else if let Some(cc) = custom_code {
    format!("CUSTOM:{cc}")
  } else {
    op_name.to_owned()
  };
  OperatorNode {
    index,
    opcode_index: 0,
    op_name: op_name.to_owned(),
    display_name,
    builtin_code: 0,
    custom_code: custom_code.map(ToOwned::to_owned),
    version: 1,
    inputs: inputs.into_iter().map(Some).collect(),
    outputs: outputs.into_iter().map(Some).collect(),
    intermediates: Vec::new(),
    mutating_variable_inputs: Vec::new(),
    composite,
    builtin_options_type: None,
    builtin_options: None,
    custom_options,
    subgraph_refs: Vec::new(),
  }
}

fn wire_producers_and_consumers(tensors: &mut [TensorNode], ops: &[OperatorNode]) {
  for op in ops {
    for &out_t in op.outputs.iter().flatten() {
      tensors[out_t].producer_op = Some(op.index);
      tensors[out_t].is_graph_input = false;
    }
    for &in_t in op.inputs.iter().flatten() {
      if !tensors[in_t].consumer_ops.contains(&op.index) {
        tensors[in_t].consumer_ops.push(op.index);
      }
    }
  }
}

fn comp(name: &str, attrs: serde_json::Value) -> Option<CompositeInfo> {
  Some(CompositeInfo {
    name: name.to_owned(),
    version: 1,
    decomposition_subgraph_index: None,
    attributes: Some(DecodedCustomOptions::Flexbuffers { value: attrs }),
  })
}

/// Synthetic Gemma 3n/4-style 3-layer decoder:
/// - Layer 0: Local Sliding Window (512, ring buffer) + 4-Norm (Pre+Post) + GeGLU
/// - Layer 1: Global Attention + 4-Norm + GeGLU
/// - Layer 2: KV-Shared Attention reusing Layer 1's global KV cache + GeGLU
#[test]
fn recovers_gemma_local_global_kv_shared_4norm_and_geglu() {
  let mut tensors = Vec::new();
  let mut ops = Vec::new();

  // Helper closures using explicit push.
  let mut add_t = |name: &str,
                   dtype: &str,
                   shape: Vec<i32>,
                   role: TensorRole,
                   st: Option<StateBufferType>,
                   storage: TensorStorage,
                   quant: Option<QuantizationInfo>|
   -> usize {
    let idx = tensors.len();
    tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, quant));
    idx
  };

  let t_emb = add_t(
    "embeddings",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
    None,
  );
  let t_pos = add_t(
    "input_pos",
    "INT32",
    vec![1],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
    None,
  );
  let t_mask = add_t(
    "mask",
    "BOOL",
    vec![1, 1, 1, 8192],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
    None,
  );
  let t_k0_in = add_t(
    "kv_cache_k_0",
    "FLOAT32",
    vec![1, 2, 512, 64],
    TensorRole::State,
    Some(StateBufferType::LocalKeyCache),
    TensorStorage::None,
    None,
  );
  let t_v0_in = add_t(
    "kv_cache_v_0",
    "FLOAT32",
    vec![1, 2, 64, 512],
    TensorRole::State,
    Some(StateBufferType::LocalValueCache),
    TensorStorage::None,
    None,
  );
  let t_k1_in = add_t(
    "kv_cache_k_1",
    "FLOAT32",
    vec![1, 2, 8192, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
    None,
  );
  let t_v1_in = add_t(
    "kv_cache_v_1",
    "FLOAT32",
    vec![1, 2, 64, 8192],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
    None,
  );
  let t_norm_w = add_t(
    "norm_w",
    "FLOAT32",
    vec![256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: 1024,
    },
    None,
  );
  let t_q_norm = add_t(
    "q_norm",
    "FLOAT32",
    vec![64],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 2,
      size_bytes: 256,
    },
    None,
  );
  let t_k_norm = add_t(
    "k_norm",
    "FLOAT32",
    vec![64],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 3,
      size_bytes: 256,
    },
    None,
  );

  let mut cur = t_emb;
  let mut layer1_kv_out = (0usize, 0usize);
  let mut buf_id = 10u32;

  for layer in 0..3usize {
    // Pre-Attn RMSNorm
    let t_an = add_t(
      &format!("l{layer}_an"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![cur, t_norm_w],
      vec![t_an],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));

    // QKV proj (INT4 blockwise 32 + F16 scale tensor)
    let t_scales = add_t(
      &format!("l{layer}_qkv_s"),
      "FLOAT16",
      vec![512, 8],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 8192,
      },
      None,
    );
    buf_id += 1;
    let t_qkv_w = add_t(
      &format!("l{layer}_qkv_w"),
      "INT4",
      vec![512, 256],
      TensorRole::Constant,
      None,
      TensorStorage::ExternalBuffer {
        id: buf_id,
        group_index: 1,
        group_name: Some("tflite_weights".to_owned()),
        offset: u64::from(buf_id) * 65536,
        length: 65536,
        packing: None,
      },
      Some(QuantizationInfo {
        quantized_dimension: 0,
        scale_count: 0,
        zero_point_count: 0,
        min_count: 0,
        max_count: 0,
        scalar_scale: None,
        scalar_zero_point: None,
        scalar_min: None,
        scalar_max: None,
        scales: None,
        zero_points: None,
        mins: None,
        maxes: None,
        details: Some(QuantizationDetailsInfo::Blockwise {
          scales_tensor: t_scales as i32,
          zero_points_tensor: -1,
          block_size: 32,
          block_shape: Vec::new(),
        }),
      }),
    );
    buf_id += 1;

    let t_qkv = add_t(
      &format!("l{layer}_qkv"),
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_an, t_qkv_w],
      vec![t_qkv],
      None,
      None,
      None,
    ));

    let t_q = add_t(
      &format!("l{layer}_q"),
      "FLOAT32",
      vec![1, 4, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_k = add_t(
      &format!("l{layer}_k"),
      "FLOAT32",
      vec![1, 2, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_v = add_t(
      &format!("l{layer}_v"),
      "FLOAT32",
      vec![1, 2, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_qkv, t_pos, t_q_norm, t_k_norm],
      vec![t_q, t_k, t_v],
      comp(
        "odml.qkv_norm_rope",
        serde_json::json!({
          "num_heads": 4,
          "num_kv_heads": 2,
          "head_dim": 64,
          "max_timescale": if layer == 0 { 10000.0 } else { 1000000.0 },
          "proportion": 1.0
        }),
      ),
      None,
      None,
    ));

    let (k_used, v_used) = if layer == 0 {
      let ko = add_t(
        "k0_out",
        "FLOAT32",
        vec![1, 2, 512, 64],
        TensorRole::State,
        Some(StateBufferType::LocalKeyCache),
        TensorStorage::None,
        None,
      );
      let vo = add_t(
        "v0_out",
        "FLOAT32",
        vec![1, 2, 64, 512],
        TensorRole::State,
        Some(StateBufferType::LocalValueCache),
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_k, t_v, t_k0_in, t_v0_in],
        vec![ko, vo],
        comp(
          "odml.cache_update",
          serde_json::json!({
            "cache_size": 512,
            "head_size": 64,
            "is_ring_buffer": true,
            "kv_cache_batch_size": 2
          }),
        ),
        None,
        None,
      ));
      (ko, vo)
    } else if layer == 1 {
      let ko = add_t(
        "k1_out",
        "FLOAT32",
        vec![1, 2, 8192, 64],
        TensorRole::State,
        Some(StateBufferType::GlobalKeyCache),
        TensorStorage::None,
        None,
      );
      let vo = add_t(
        "v1_out",
        "FLOAT32",
        vec![1, 2, 64, 8192],
        TensorRole::State,
        Some(StateBufferType::GlobalValueCache),
        TensorStorage::None,
        None,
      );
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_k, t_v, t_k1_in, t_v1_in],
        vec![ko, vo],
        comp(
          "odml.cache_update",
          serde_json::json!({
            "cache_size": 8192,
            "head_size": 64,
            "is_ring_buffer": false,
            "kv_cache_batch_size": 2
          }),
        ),
        None,
        None,
      ));
      layer1_kv_out = (ko, vo);
      (ko, vo)
    } else {
      // Layer 2: KV-shared directly consumes Layer 1's global KV cache without cache_update!
      layer1_kv_out
    };

    let t_sdpa = add_t(
      &format!("l{layer}_sdpa"),
      "FLOAT32",
      vec![1, 4, 1, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_q, k_used, v_used, t_mask],
      vec![t_sdpa],
      comp(
        "odml.sdpa_transposed",
        serde_json::json!({"is_causal": true}),
      ),
      None,
      None,
    ));

    let t_o_w = add_t(
      &format!("l{layer}_o_w"),
      "INT8",
      vec![256, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 65536,
      },
      None,
    );
    buf_id += 1;
    let t_o = add_t(
      &format!("l{layer}_o"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_sdpa, t_o_w],
      vec![t_o],
      None,
      None,
      None,
    ));

    // Post-Attn RMSNorm (Gemma 4-Norm!)
    let t_o_post = add_t(
      &format!("l{layer}_o_post"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_o, t_norm_w],
      vec![t_o_post],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));

    let t_res1 = add_t(
      &format!("l{layer}_res1"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![cur, t_o_post],
      vec![t_res1],
      None,
      None,
      None,
    ));

    // Pre-FFN RMSNorm + GeGLU MLP + Post-FFN RMSNorm
    let t_fn = add_t(
      &format!("l{layer}_fn"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_res1, t_norm_w],
      vec![t_fn],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));
    let t_gate_w = add_t(
      &format!("l{layer}_gate_w"),
      "INT8",
      vec![1024, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 262144,
      },
      None,
    );
    buf_id += 1;
    let t_up_w = add_t(
      &format!("l{layer}_up_w"),
      "INT8",
      vec![1024, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 262144,
      },
      None,
    );
    buf_id += 1;
    let t_down_w = add_t(
      &format!("l{layer}_down_w"),
      "INT8",
      vec![256, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: buf_id,
        size_bytes: 262144,
      },
      None,
    );
    buf_id += 1;

    let t_gate = add_t(
      &format!("l{layer}_gate"),
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_gelu = add_t(
      &format!("l{layer}_gelu"),
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_up = add_t(
      &format!("l{layer}_up"),
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_act = add_t(
      &format!("l{layer}_act"),
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_down = add_t(
      &format!("l{layer}_down"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_down_post = add_t(
      &format!("l{layer}_down_post"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );
    let t_res2 = add_t(
      &format!("l{layer}_res2"),
      "FLOAT32",
      vec![1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    );

    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_fn, t_gate_w],
      vec![t_gate],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "GELU",
      vec![t_gate],
      vec![t_gelu],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_fn, t_up_w],
      vec![t_up],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "MUL",
      vec![t_gelu, t_up],
      vec![t_act],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_act, t_down_w],
      vec![t_down],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "STABLEHLO_COMPOSITE",
      vec![t_down, t_norm_w],
      vec![t_down_post],
      comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_res1, t_down_post],
      vec![t_res2],
      None,
      None,
      None,
    ));
    cur = t_res2;
  }

  // Final norm + LM head
  let t_final_n = add_t(
    "final_n",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
    None,
  );
  let t_lm_w = add_t(
    "lm_head_w",
    "INT8",
    vec![32000, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: buf_id,
      size_bytes: 8_192_000,
    },
    None,
  );
  let t_logits = add_t(
    "logits",
    "FLOAT32",
    vec![1, 1, 32000],
    TensorRole::GraphOutput,
    None,
    TensorStorage::None,
    None,
  );
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![cur, t_norm_w],
    vec![t_final_n],
    comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "FULLY_CONNECTED",
    vec![t_final_n, t_lm_w],
    vec![t_logits],
    None,
    None,
    None,
  ));

  wire_producers_and_consumers(&mut tensors, &ops);

  let model = ModelDag {
    section_index: Some(2),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![
        SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: t_emb,
        },
        SignaturePort {
          name: "input_pos".to_owned(),
          tensor_index: t_pos,
        },
        SignaturePort {
          name: "mask".to_owned(),
          tensor_index: t_mask,
        },
        SignaturePort {
          name: "kv_cache_k_0".to_owned(),
          tensor_index: t_k0_in,
        },
        SignaturePort {
          name: "kv_cache_v_0".to_owned(),
          tensor_index: t_v0_in,
        },
        SignaturePort {
          name: "kv_cache_k_1".to_owned(),
          tensor_index: t_k1_in,
        },
        SignaturePort {
          name: "kv_cache_v_1".to_owned(),
          tensor_index: t_v1_in,
        },
      ],
      outputs: vec![SignaturePort {
        name: "logits".to_owned(),
        tensor_index: t_logits,
      }],
    }],
    external_buffer_groups: vec![ExternalBufferGroupInfo {
      index: 1,
      name: "tflite_weights".to_owned(),
    }],
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_emb, t_pos, t_mask, t_k0_in, t_v0_in, t_k1_in, t_v1_in],
      outputs: vec![t_logits],
      tensors,
      operators: ops,
      edges: Vec::new(),
    }],
  };

  let dag = ContainerDag {
    format_version: FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 10_000_000,
    header_end_offset: 512,
    system_metadata: BTreeMap::new(),
    sections: Vec::new(),
    weight_sections: Vec::new(),
    llm_metadata: Some(LlmMetadataInfo {
      section_index: 0,
      model_type: Some("gemma4".to_owned()),
      multimodal: None,
      max_num_tokens: Some(8192),
      start_token: None,
      stop_tokens: Vec::new(),
      pad_token: None,
      suppress_tokens: Vec::new(),
      sampler_params: None,
      channels: Vec::new(),
      prompt_templates: None,
      jinja_prompt_template: None,
      supports_thinking: None,
      supports_function_calling: None,
      kv_cache_init_value: None,
      min_runtime_version: None,
      tool_call_config: None,
      legacy_tool_call: None,
    }),
    executor_metadata: None,
    tokenizer: None,
    sha256_checks: None,
    models: vec![model],
  };

  let report = analyze_architecture(&dag);
  let lm = report.language_model.as_ref().expect("language model");
  assert_eq!(lm.dimensions.num_layers, 3);
  assert_eq!(lm.dimensions.hidden_size, Some(256));
  assert_eq!(lm.dimensions.vocab_size, Some(32000));
  assert_eq!(lm.dimensions.attention_heads, vec![4]);
  assert_eq!(lm.dimensions.kv_heads, vec![2]);
  assert_eq!(lm.dimensions.head_dims, vec![64]);
  assert_eq!(lm.dimensions.intermediate_sizes, vec![1024]);
  assert_eq!(lm.dimensions.max_context_length, Some(8192));

  // Layer 0: Local Sliding Window + 4-Norm + GeGLU
  assert_eq!(lm.layers[0].mixer.kind, MixerKind::SlidingWindowAttention);
  assert!(lm.layers[0].mixer.qk_norm);
  assert_eq!(
    lm.layers[0]
      .mixer
      .norms
      .iter()
      .map(|n| n.placement)
      .collect::<Vec<_>>(),
    vec![NormPlacement::Pre, NormPlacement::Post]
  );
  assert_eq!(
    lm.layers[0]
      .mixer
      .kv_cache
      .as_ref()
      .and_then(|k| k.sliding_window_size),
    Some(512)
  );
  let ffn0 = lm.layers[0].ffn.as_ref().expect("ffn0");
  assert_eq!(ffn0.kind, FfnKind::GeGlu);
  assert_eq!(ffn0.intermediate_size, Some(1024));
  assert_eq!(
    ffn0.norms.iter().map(|n| n.placement).collect::<Vec<_>>(),
    vec![NormPlacement::Pre, NormPlacement::Post]
  );

  // Layer 1: Global Attention
  assert_eq!(lm.layers[1].mixer.kind, MixerKind::FullAttention);
  assert_eq!(
    lm.layers[1]
      .mixer
      .kv_cache
      .as_ref()
      .and_then(|k| k.shared_from_layer),
    None
  );

  // Layer 2: KV-Shared reusing Layer 1
  assert_eq!(lm.layers[2].mixer.kind, MixerKind::FullAttention);
  assert_eq!(
    lm.layers[2]
      .mixer
      .kv_cache
      .as_ref()
      .and_then(|k| k.shared_from_layer),
    Some(1)
  );
  assert_eq!(lm.layers[2].pattern_tag, "GQA(KVShared)+GeGLU");

  // Verify blockwise scale tensors were accounted under `quant_scale_bytes` and NOT double-counted as params.
  assert_eq!(report.quantization_summary.quant_scale_bytes, 3 * 8192);
  // Verify static on-device memory footprint on Gemma Local + Global + KV-Shared layers.
  let mem = report
    .memory_estimate
    .as_ref()
    .expect("gemma memory estimate");
  let st = mem.state_summary.as_ref().expect("gemma state summary");
  assert_eq!(st.global_kv_buffers, 2);
  assert_eq!(st.global_kv_bytes_per_token, 2 * 2 * 64 * 4);
  assert_eq!(st.swa_kv_buffers, 2);
  assert_eq!(st.swa_fixed_cap_bytes, 2 * 2 * 512 * 64 * 4);
  assert_eq!(st.kv_shared_layers, 1);
  assert!(
    mem
      .decode_activation_peak
      .as_ref()
      .is_some_and(|p| p.peak_bytes > 0)
  );
  let json = serde_json::to_string(&report).expect("serialize gemma report");
  let decoded: ArchitectureReport = serde_json::from_str(&json).expect("deserialize gemma report");
  assert_eq!(decoded, report);
}

/// Synthetic Qwen4-style multi-stream hyper-connection (4 streams) + GatedDeltaNet + MoE + PLE
/// + QSA (with output gate) + NPU opaque dispatch fallback test.
#[test]
fn recovers_multistream_gdn_qsa_moe_ple_and_npu_opaque() {
  let mut tensors = Vec::new();
  let mut ops = Vec::new();
  let mut add_t = |name: &str,
                   dtype: &str,
                   shape: Vec<i32>,
                   role: TensorRole,
                   st: Option<StateBufferType>,
                   storage: TensorStorage|
   -> usize {
    let idx = tensors.len();
    tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
    idx
  };

  let t_emb = add_t(
    "embeddings",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_ple = add_t(
    "per_layer_embeddings",
    "FLOAT32",
    vec![1, 1, 1, 128],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_c0 = add_t(
    "kv_cache_c_0",
    "FLOAT32",
    vec![1, 3, 256],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_r0 = add_t(
    "kv_cache_r_0",
    "FLOAT32",
    vec![1, 8, 64, 64],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_ple_c = add_t(
    "kv_cache_ple_c_1_0",
    "FLOAT32",
    vec![1, 3, 512],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_k1 = add_t(
    "kv_cache_k_1",
    "FLOAT32",
    vec![1, 2, 1048588, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_v1 = add_t(
    "kv_cache_v_1",
    "FLOAT32",
    vec![1, 2, 64, 1048588],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );
  let t_idx_ring = add_t(
    "kv_cache_idx_ring_k_1",
    "FLOAT32",
    vec![1, 4, 64],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_mask = add_t(
    "mask",
    "BOOL",
    vec![1, 1, 1, 1048588],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_pos = add_t(
    "input_pos",
    "INT32",
    vec![1],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_norm_w = add_t(
    "norm_w",
    "FLOAT32",
    vec![128],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: 512,
    },
  );

  // Multi-stream expansion [1, 1, 128] -> [1, 4, 128]
  let t_s0 = add_t(
    "s0",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  ops.push(mk_op(
    ops.len(),
    "CONCATENATION",
    vec![t_emb, t_emb, t_emb, t_emb],
    vec![t_s0],
    None,
    None,
    None,
  ));

  // Layer 0 Mixer: GatedDeltaNet + 4-stream bottleneck gate
  let t_hc_w = add_t(
    "hc_w",
    "INT8",
    vec![36, 512],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 2,
      size_bytes: 18432,
    },
  );
  let t_hc_out = add_t(
    "hc_out",
    "FLOAT32",
    vec![1, 1, 36],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_hc_b = add_t(
    "hc_b",
    "FLOAT32",
    vec![1, 1, 32],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_hc_beta = add_t(
    "hc_beta",
    "FLOAT32",
    vec![1, 1, 4],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_in0 = add_t(
    "in0",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_conv_o = add_t(
    "conv_o",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_conv_s = add_t(
    "conv_s",
    "FLOAT32",
    vec![1, 3, 256],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_gdn_o = add_t(
    "gdn_o",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_gdn_scaled = add_t(
    "gdn_scaled",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_gdn_r = add_t(
    "gdn_r",
    "FLOAT32",
    vec![1, 8, 64, 64],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_s1 = add_t(
    "s1",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );

  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_s0, t_norm_w],
    vec![t_in0],
    comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-6})),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "FULLY_CONNECTED",
    vec![t_in0, t_hc_w],
    vec![t_hc_out],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "SLICE",
    vec![t_hc_out],
    vec![t_hc_b],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "SLICE",
    vec![t_hc_out],
    vec![t_hc_beta],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_in0, t_c0, t_hc_b],
    vec![t_conv_o, t_conv_s],
    comp(
      "odml.short_conv_step",
      serde_json::json!({"conv_L_cache": 4, "use_silu": true}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_conv_o, t_r0],
    vec![t_gdn_o, t_gdn_r],
    comp(
      "odml.gated_delta_block",
      serde_json::json!({"output_gate_type": "sigmoid"}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "MUL",
    vec![t_gdn_o, t_hc_beta],
    vec![t_gdn_scaled],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "ADD",
    vec![t_s0, t_gdn_scaled],
    vec![t_s1],
    None,
    None,
    None,
  ));

  // Layer 0 FFN: MoE + scalar-sigmoid-gated Shared SwiGLU Expert
  let t_sw = add_t(
    "sw",
    "FLOAT32",
    vec![1, 1, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_moe_o = add_t(
    "moe_o",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_gate_sig = add_t(
    "gate_sig",
    "FLOAT32",
    vec![1, 1],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_sw_gated = add_t(
    "sw_gated",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_moe_sum = add_t(
    "moe_sum",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_s2 = add_t(
    "s2",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );

  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_s1],
    vec![t_sw],
    comp("odml.swiglu", serde_json::json!({"gate_size": 64})),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "CUSTOM",
    vec![t_s1],
    vec![t_moe_o],
    None,
    Some("moe"),
    Some(DecodedCustomOptions::Flexbuffers {
      value: serde_json::json!({
        "activation": "silu",
        "hidden_dim": 64,
        "model_dim": 128,
        "num_active_experts": 8,
        "num_experts": 256,
        "renormalized_top_weights": true,
        "weight_type": "int4"
      }),
    }),
  ));
  ops.push(mk_op(
    ops.len(),
    "LOGISTIC",
    vec![t_s1],
    vec![t_gate_sig],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "MUL",
    vec![t_sw, t_gate_sig],
    vec![t_sw_gated],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "ADD",
    vec![t_moe_o, t_sw_gated],
    vec![t_moe_sum],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "ADD",
    vec![t_s1, t_moe_sum],
    vec![t_s2],
    None,
    None,
    None,
  ));

  // Inter-layer PLE injection via 1-hop reshape + short_conv_step
  let t_s2_flat = add_t(
    "s2_flat",
    "FLOAT32",
    vec![1, 1, 512],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_ple_conv = add_t(
    "ple_conv",
    "FLOAT32",
    vec![1, 1, 512],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_ple_cs = add_t(
    "ple_cs",
    "FLOAT32",
    vec![1, 3, 512],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_s3_flat = add_t(
    "s3_flat",
    "FLOAT32",
    vec![1, 1, 512],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_s3 = add_t(
    "s3",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );

  ops.push(mk_op(
    ops.len(),
    "RESHAPE",
    vec![t_s2],
    vec![t_s2_flat],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_ple, t_ple_c],
    vec![t_ple_conv, t_ple_cs],
    comp(
      "odml.short_conv_step",
      serde_json::json!({"conv_L_cache": 4}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "ADD",
    vec![t_s2_flat, t_ple_conv],
    vec![t_s3_flat],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "RESHAPE",
    vec![t_s3_flat],
    vec![t_s3],
    None,
    None,
    None,
  ));

  // Layer 1 Mixer: QSA Sparse Attention with sigmoid output gate
  let t_idx_q = add_t(
    "idx_q",
    "FLOAT32",
    vec![1, 1, 4, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_idx_o = add_t(
    "idx_o",
    "INT32",
    vec![1, 1, 512],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_q1 = add_t(
    "q1",
    "FLOAT32",
    vec![1, 16, 1, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_k1_new = add_t(
    "k1_new",
    "FLOAT32",
    vec![1, 2, 1, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_v1_new = add_t(
    "v1_new",
    "FLOAT32",
    vec![1, 2, 1, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_k1_o = add_t(
    "k1_o",
    "FLOAT32",
    vec![1, 2, 1048588, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_v1_o = add_t(
    "v1_o",
    "FLOAT32",
    vec![1, 2, 64, 1048588],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );
  let t_qsa_o = add_t(
    "qsa_o",
    "FLOAT32",
    vec![1, 1, 16, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_og = add_t(
    "og",
    "FLOAT32",
    vec![1, 1, 1024],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_og_mul = add_t(
    "og_mul",
    "FLOAT32",
    vec![1, 1, 1024],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_ow = add_t(
    "ow",
    "INT8",
    vec![128, 1024],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 3,
      size_bytes: 131072,
    },
  );
  let t_o_out = add_t(
    "o_out",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_s4 = add_t(
    "s4",
    "FLOAT32",
    vec![1, 4, 128],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );

  ops.push(mk_op(
    ops.len(),
    "RESHAPE",
    vec![t_s3],
    vec![t_idx_q],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_idx_q, t_idx_ring],
    vec![t_idx_o],
    comp(
      "odml.qsa_indexer_update",
      serde_json::json!({"block_topk": 512, "compress_ratio": 4, "scale": 0.088}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_s3, t_pos, t_norm_w, t_norm_w],
    vec![t_q1, t_k1_new, t_v1_new],
    comp(
      "odml.qkv_norm_rope",
      serde_json::json!({"num_heads": 16, "num_kv_heads": 2, "head_dim": 64, "proportion": 0.25}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_k1_new, t_v1_new, t_k1, t_v1],
    vec![t_k1_o, t_v1_o],
    comp(
      "odml.cache_update",
      serde_json::json!({"cache_size": 1048588, "head_size": 64, "is_ring_buffer": false}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_q1, t_k1_o, t_v1_o, t_idx_o, t_mask],
    vec![t_qsa_o],
    comp(
      "odml.sparse_sdpa_transposed",
      serde_json::json!({"block_topk": 512, "compress_ratio": 4}),
    ),
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "LOGISTIC",
    vec![t_s3],
    vec![t_og],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "MUL",
    vec![t_qsa_o, t_og],
    vec![t_og_mul],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "FULLY_CONNECTED",
    vec![t_og_mul, t_ow],
    vec![t_o_out],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "ADD",
    vec![t_s3, t_o_out],
    vec![t_s4],
    None,
    None,
    None,
  ));

  wire_producers_and_consumers(&mut tensors, &ops);

  let model = ModelDag {
    section_index: Some(3),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![
        SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: t_emb,
        },
        SignaturePort {
          name: "per_layer_embeddings".to_owned(),
          tensor_index: t_ple,
        },
        SignaturePort {
          name: "input_pos".to_owned(),
          tensor_index: t_pos,
        },
        SignaturePort {
          name: "mask".to_owned(),
          tensor_index: t_mask,
        },
      ],
      outputs: Vec::new(),
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_emb, t_ple, t_pos, t_mask],
      outputs: Vec::new(),
      tensors,
      operators: ops,
      edges: Vec::new(),
    }],
  };

  let report = analyze_standalone_model(&model);
  let lm = report.language_model.as_ref().expect("lm");
  assert_eq!(
    lm.residual_stream.kind,
    ResidualStreamKind::MultiStreamHyperConnection
  );
  assert_eq!(lm.residual_stream.num_streams, 4);
  assert_eq!(lm.residual_stream.bottleneck_dim, Some(32));
  assert!(lm.residual_stream.uses_stream_write_scaling);
  assert_eq!(lm.dimensions.num_layers, 2);
  assert_eq!(lm.layers[0].mixer.kind, MixerKind::GatedDeltaNet);
  assert_eq!(
    lm.layers[0]
      .post_layer_injections
      .iter()
      .filter(|i| i.kind == InterLayerKind::PleInjection)
      .count(),
    1
  );
  assert_eq!(lm.layers[0].ffn.as_ref().expect("moe").kind, FfnKind::MoE);
  let moe = lm.layers[0]
    .ffn
    .as_ref()
    .expect("moe")
    .moe
    .as_ref()
    .expect("moe info");
  assert_eq!(moe.num_experts, Some(256));
  assert_eq!(moe.num_active_experts, Some(8));
  assert!(
    moe
      .shared_expert
      .as_ref()
      .expect("shared")
      .has_scalar_sigmoid_gate
  );
  assert_eq!(lm.layers[1].mixer.kind, MixerKind::SparseAttention);
  assert!(lm.layers[1].mixer.output_gate);
  assert_eq!(
    lm.layers[1]
      .mixer
      .sparse_indexer
      .as_ref()
      .and_then(|i| i.block_topk),
    Some(512)
  );
  let json = serde_json::to_string(&report).expect("serialize multistream report");
  let decoded: ArchitectureReport =
    serde_json::from_str(&json).expect("deserialize multistream report");
  assert_eq!(decoded, report);
}

/// Helper to build a synthetic 2-layer Vision Transformer `ModelDag` for testing
/// `analyze_vision_encoder`, `gelu(approx)`/`gelu(exact)`, 2D RoPE, and pipeline edges.
fn build_synthetic_vit_model(section_index: Option<usize>, gelu_approx: bool) -> ModelDag {
  let mut tensors = Vec::new();
  let mut ops = Vec::new();
  let mut add_t =
    |name: &str, dtype: &str, shape: Vec<i32>, role: TensorRole, storage: TensorStorage| -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };

  let t_img0 = add_t(
    "images",
    "FLOAT32",
    vec![1, 16, 768],
    TensorRole::GraphInput,
    TensorStorage::None,
  );
  let t_img1 = add_t(
    "images_t1",
    "FLOAT32",
    vec![1, 16, 768],
    TensorRole::GraphInput,
    TensorStorage::None,
  );
  let t_pos = add_t(
    "positions_xy",
    "INT32",
    vec![1, 16, 2],
    TensorRole::GraphInput,
    TensorStorage::None,
  );
  let t_cos = add_t(
    "rope_cos",
    "FLOAT32",
    vec![1, 16, 64],
    TensorRole::Activation,
    TensorStorage::None,
  );
  let t_sin = add_t(
    "rope_sin",
    "FLOAT32",
    vec![1, 16, 64],
    TensorRole::Activation,
    TensorStorage::None,
  );
  ops.push(mk_op(
    ops.len(),
    "COS",
    vec![t_pos],
    vec![t_cos],
    None,
    None,
    None,
  ));
  ops.push(mk_op(
    ops.len(),
    "SIN",
    vec![t_pos],
    vec![t_sin],
    None,
    None,
    None,
  ));

  // Patch projection stem -> [1, 16, 256] residual spine seed.
  let w_patch = add_t(
    "patch_w",
    "FLOAT32",
    vec![256, 768],
    TensorRole::Constant,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: 256 * 768 * 4,
    },
  );
  let mut cur = add_t(
    "patch_emb",
    "FLOAT32",
    vec![1, 16, 256],
    TensorRole::Activation,
    TensorStorage::None,
  );
  ops.push(mk_op(
    ops.len(),
    "FULLY_CONNECTED",
    vec![t_img0, w_patch],
    vec![cur],
    None,
    None,
    None,
  ));

  let mut next_buf = 2u32;
  for l in 0..2usize {
    // Attention residual segment: LayerNorm (MEAN+SUB+RSQRT) + RESHAPE [1,16,4,64] + BMM + SOFTMAX + ADD.
    let t_mean = add_t(
      &format!("l{l}_mean"),
      "FLOAT32",
      vec![1, 16, 1],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_sub = add_t(
      &format!("l{l}_sub"),
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_rsqrt = add_t(
      &format!("l{l}_rsqrt"),
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_heads = add_t(
      &format!("l{l}_q"),
      "FLOAT32",
      vec![1, 16, 4, 64],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_bmm = add_t(
      &format!("l{l}_bmm"),
      "FLOAT32",
      vec![1, 4, 16, 16],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_sm = add_t(
      &format!("l{l}_sm"),
      "FLOAT32",
      vec![1, 4, 16, 16],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_attn_out = add_t(
      &format!("l{l}_attn_out"),
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_after_attn = add_t(
      &format!("l{l}_res1"),
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "MEAN",
      vec![cur],
      vec![t_mean],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "SUB",
      vec![cur, t_mean],
      vec![t_sub],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "RSQRT",
      vec![t_sub],
      vec![t_rsqrt],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "RESHAPE",
      vec![t_rsqrt],
      vec![t_heads],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "BATCH_MATMUL",
      vec![t_heads, t_cos],
      vec![t_bmm],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "SOFTMAX",
      vec![t_bmm],
      vec![t_sm],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "RESHAPE",
      vec![t_sm],
      vec![t_attn_out],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![cur, t_attn_out],
      vec![t_after_attn],
      None,
      None,
      None,
    ));

    // MLP residual segment: FC(up) + GELU(approximate=gelu_approx) + FC(down [256, 1024]) + ADD.
    let w_up = add_t(
      &format!("l{l}_up_w"),
      "FLOAT32",
      vec![1024, 256],
      TensorRole::Constant,
      TensorStorage::Inline {
        buffer_index: next_buf,
        size_bytes: 1024 * 256 * 4,
      },
    );
    next_buf += 1;
    let w_down = add_t(
      &format!("l{l}_down_w"),
      "FLOAT32",
      vec![256, 1024],
      TensorRole::Constant,
      TensorStorage::Inline {
        buffer_index: next_buf,
        size_bytes: 256 * 1024 * 4,
      },
    );
    next_buf += 1;
    let t_up = add_t(
      &format!("l{l}_up"),
      "FLOAT32",
      vec![1, 16, 1024],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_act = add_t(
      &format!("l{l}_gelu"),
      "FLOAT32",
      vec![1, 16, 1024],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_down = add_t(
      &format!("l{l}_down"),
      "FLOAT32",
      vec![1, 16, 256],
      TensorRole::Activation,
      TensorStorage::None,
    );
    let t_after_mlp = add_t(
      &format!("l{l}_res2"),
      "FLOAT32",
      vec![1, 16, 256],
      if l == 1 {
        TensorRole::GraphOutput
      } else {
        TensorRole::Activation
      },
      TensorStorage::None,
    );

    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_after_attn, w_up],
      vec![t_up],
      None,
      None,
      None,
    ));
    let mut gelu_op = mk_op(ops.len(), "GELU", vec![t_up], vec![t_act], None, None, None);
    gelu_op.builtin_options_type = Some("GeluOptions".to_owned());
    gelu_op.builtin_options = Some(serde_json::json!({"approximate": gelu_approx}));
    ops.push(gelu_op);
    ops.push(mk_op(
      ops.len(),
      "FULLY_CONNECTED",
      vec![t_act, w_down],
      vec![t_down],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "ADD",
      vec![t_after_attn, t_down],
      vec![t_after_mlp],
      None,
      None,
      None,
    ));
    cur = t_after_mlp;
  }

  wire_producers_and_consumers(&mut tensors, &ops);
  ModelDag {
    section_index,
    model_type: section_index.map(|_| "tf_lite_vision_encoder".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "vision_768".to_owned(),
      subgraph_index: 0,
      inputs: vec![
        SignaturePort {
          name: "images".to_owned(),
          tensor_index: t_img0,
        },
        SignaturePort {
          name: "images_t1".to_owned(),
          tensor_index: t_img1,
        },
        SignaturePort {
          name: "positions_xy".to_owned(),
          tensor_index: t_pos,
        },
      ],
      outputs: vec![SignaturePort {
        name: "features".to_owned(),
        tensor_index: cur,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("vision_768".to_owned()),
      signature_keys: vec!["vision_768".to_owned()],
      inputs: vec![t_img0, t_img1, t_pos],
      outputs: vec![cur],
      tensors,
      operators: ops,
      edges: Vec::new(),
    }],
  }
}

/// Multi-component container regression test covering:
/// - Unfused `odml.runtime_bmm` GQA + 1-hop `RESHAPE` `attention_scale` (Nanbeige4.1-3B pattern)
/// - Unfused GELU FFN with `gelu_approximate = Some(false)`
/// - 2-layer Vision Encoder (`analyze_vision_encoder` + `gelu(approx)` + 2D RoPE + LayerNorm)
/// - Per-Layer Embedder (`analyze_per_layer_embedder` with 3-gram window + 2 lookups)
/// - Cross-component `infer_pipeline_edges` across Embedder, PLE, VisionEncoder, VisionAdapter, LM
#[test]
fn recovers_vision_encoder_ple_pipeline_edges_and_unfused_bmm_attention_scale() {
  // 1) Primary Language Model with unfused `odml.runtime_bmm` + 1-hop RESHAPE attention_scale + GELU(exact) FFN.
  let mut lm_tensors = Vec::new();
  let mut lm_ops = Vec::new();
  let mut add_lm_t = |name: &str,
                      dtype: &str,
                      shape: Vec<i32>,
                      role: TensorRole,
                      st: Option<StateBufferType>,
                      storage: TensorStorage|
   -> usize {
    let idx = lm_tensors.len();
    lm_tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
    idx
  };

  let t_emb = add_lm_t(
    "embeddings",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_ple_in = add_lm_t(
    "per_layer_embeddings",
    "FLOAT32",
    vec![1, 1, 1, 256],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_k_in = add_lm_t(
    "kv_cache_k_0",
    "FLOAT32",
    vec![1, 2, 4096, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_v_in = add_lm_t(
    "kv_cache_v_0",
    "FLOAT32",
    vec![1, 2, 64, 4096],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );

  let t_scale = add_lm_t(
    "attn_scale",
    "FLOAT32",
    vec![],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: 4,
    },
  );

  let t_norm1 = add_lm_t(
    "l0_norm1",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let w_q = add_lm_t(
    "l0_wq",
    "FLOAT32",
    vec![256, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 2,
      size_bytes: 256 * 256 * 4,
    },
  );
  let w_k = add_lm_t(
    "l0_wk",
    "FLOAT32",
    vec![128, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 3,
      size_bytes: 128 * 256 * 4,
    },
  );
  let w_v = add_lm_t(
    "l0_wv",
    "FLOAT32",
    vec![128, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 4,
      size_bytes: 128 * 256 * 4,
    },
  );
  let w_o = add_lm_t(
    "l0_wo",
    "FLOAT32",
    vec![256, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 5,
      size_bytes: 256 * 256 * 4,
    },
  );
  let t_q = add_lm_t(
    "l0_q",
    "FLOAT32",
    vec![1, 1, 4, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_k = add_lm_t(
    "l0_k",
    "FLOAT32",
    vec![1, 1, 2, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_v = add_lm_t(
    "l0_v",
    "FLOAT32",
    vec![1, 1, 2, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_k_upd = add_lm_t(
    "kv_cache_k_0_out",
    "FLOAT32",
    vec![1, 2, 4096, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_v_upd = add_lm_t(
    "kv_cache_v_0_out",
    "FLOAT32",
    vec![1, 2, 64, 4096],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );
  let t_q_scaled = add_lm_t(
    "l0_q_scaled",
    "FLOAT32",
    vec![1, 1, 4, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_q_reshaped = add_lm_t(
    "l0_q_reshaped",
    "FLOAT32",
    vec![1, 4, 1, 64],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_scores = add_lm_t(
    "l0_scores",
    "FLOAT32",
    vec![1, 4, 1, 4096],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_probs = add_lm_t(
    "l0_probs",
    "FLOAT32",
    vec![1, 4, 1, 4096],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_ctx = add_lm_t(
    "l0_ctx",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_o = add_lm_t(
    "l0_o",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_res1 = add_lm_t(
    "l0_res1",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );

  lm_ops.push(mk_op(
    lm_ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_emb],
    vec![t_norm1],
    comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-5})),
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_norm1, w_q],
    vec![t_q],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_norm1, w_k],
    vec![t_k],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_norm1, w_v],
    vec![t_v],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_k_in, t_v_in, t_k, t_v],
    vec![t_k_upd, t_v_upd],
    comp(
      "odml.cache_update",
      serde_json::json!({"cache_size": 4096, "head_size": 64, "kv_cache_batch_size": 2}),
    ),
    None,
    None,
  ));
  // Unfused attention scaling: MUL(q, 0.08838835) -> RESHAPE -> odml.runtime_bmm!
  lm_ops.push(mk_op(
    lm_ops.len(),
    "MUL",
    vec![t_q, t_scale],
    vec![t_q_scaled],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "RESHAPE",
    vec![t_q_scaled],
    vec![t_q_reshaped],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_q_reshaped, t_k_upd],
    vec![t_scores],
    comp(
      "odml.runtime_bmm",
      serde_json::json!({"is_global": true, "rhs_cache_update": true}),
    ),
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "SOFTMAX",
    vec![t_scores],
    vec![t_probs],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_probs, t_v_upd],
    vec![t_ctx],
    comp("odml.runtime_bmm", serde_json::json!({"is_global": true})),
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_ctx, w_o],
    vec![t_o],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "ADD",
    vec![t_emb, t_o],
    vec![t_res1],
    None,
    None,
    None,
  ));

  // Unfused GELU(exact) FFN residual segment.
  let t_norm2 = add_lm_t(
    "l0_norm2",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let w_up = add_lm_t(
    "l0_up",
    "FLOAT32",
    vec![1024, 256],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 6,
      size_bytes: 1024 * 256 * 4,
    },
  );
  let w_down = add_lm_t(
    "l0_down",
    "FLOAT32",
    vec![256, 1024],
    TensorRole::Constant,
    None,
    TensorStorage::Inline {
      buffer_index: 7,
      size_bytes: 256 * 1024 * 4,
    },
  );
  let t_up = add_lm_t(
    "l0_up_out",
    "FLOAT32",
    vec![1, 1, 1024],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_gelu = add_lm_t(
    "l0_gelu_out",
    "FLOAT32",
    vec![1, 1, 1024],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_down = add_lm_t(
    "l0_down_out",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    None,
    TensorStorage::None,
  );
  let t_res2 = add_lm_t(
    "l0_res2",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::GraphOutput,
    None,
    TensorStorage::None,
  );

  lm_ops.push(mk_op(
    lm_ops.len(),
    "STABLEHLO_COMPOSITE",
    vec![t_res1],
    vec![t_norm2],
    comp("odml.rms_norm", serde_json::json!({"epsilon": 1e-5})),
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_norm2, w_up],
    vec![t_up],
    None,
    None,
    None,
  ));
  let mut ffn_gelu = mk_op(
    lm_ops.len(),
    "GELU",
    vec![t_up],
    vec![t_gelu],
    None,
    None,
    None,
  );
  ffn_gelu.builtin_options_type = Some("GeluOptions".to_owned());
  ffn_gelu.builtin_options = Some(serde_json::json!({"approximate": false}));
  lm_ops.push(ffn_gelu);
  lm_ops.push(mk_op(
    lm_ops.len(),
    "FULLY_CONNECTED",
    vec![t_gelu, w_down],
    vec![t_down],
    None,
    None,
    None,
  ));
  lm_ops.push(mk_op(
    lm_ops.len(),
    "ADD",
    vec![t_res1, t_down],
    vec![t_res2],
    None,
    None,
    None,
  ));

  lm_tensors[t_scale].inline_value = Some(SmallConstantValue::Float32(vec![0.088_388_35]));
  wire_producers_and_consumers(&mut lm_tensors, &lm_ops);
  let lm_model = ModelDag {
    section_index: Some(3),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![
        SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: t_emb,
        },
        SignaturePort {
          name: "per_layer_embeddings".to_owned(),
          tensor_index: t_ple_in,
        },
        SignaturePort {
          name: "kv_cache_k_0".to_owned(),
          tensor_index: t_k_in,
        },
        SignaturePort {
          name: "kv_cache_v_0".to_owned(),
          tensor_index: t_v_in,
        },
      ],
      outputs: vec![SignaturePort {
        name: "hidden".to_owned(),
        tensor_index: t_res2,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_emb, t_ple_in, t_k_in, t_v_in],
      outputs: vec![t_res2],
      tensors: lm_tensors,
      operators: lm_ops,
      edges: Vec::new(),
    }],
  };

  // 2) External Embedder (`tf_lite_embedder`).
  let emb_model = ModelDag {
    section_index: Some(4),
    model_type: Some("tf_lite_embedder".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "embedder".to_owned(),
      subgraph_index: 0,
      inputs: vec![SignaturePort {
        name: "token_ids".to_owned(),
        tensor_index: 0,
      }],
      outputs: vec![SignaturePort {
        name: "embeddings".to_owned(),
        tensor_index: 1,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("embedder".to_owned()),
      signature_keys: vec!["embedder".to_owned()],
      inputs: vec![0],
      outputs: vec![1],
      tensors: vec![
        mk_tensor(
          0,
          "token_ids",
          "INT32",
          vec![1, 1],
          TensorRole::GraphInput,
          None,
          TensorStorage::None,
          None,
        ),
        mk_tensor(
          1,
          "embeddings",
          "FLOAT32",
          vec![1, 1, 256],
          TensorRole::GraphOutput,
          None,
          TensorStorage::None,
          None,
        ),
      ],
      operators: Vec::new(),
      edges: Vec::new(),
    }],
  };

  // 3) Per-Layer Embedder (`tf_lite_per_layer_embedder`) with 3-gram window + 2 lookup ops.
  let ple_tensors = vec![
    mk_tensor(
      0,
      "ngram_ids",
      "INT32",
      vec![1, 1, 3],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    ),
    mk_tensor(
      1,
      "ple_tbl0",
      "INT8",
      vec![1024, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 1024 * 256,
      },
      None,
    ),
    mk_tensor(
      2,
      "ple_tbl1",
      "INT8",
      vec![1024, 256],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 1024 * 256,
      },
      None,
    ),
    mk_tensor(
      3,
      "ple_out0",
      "FLOAT32",
      vec![1, 1, 1, 256],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ),
    mk_tensor(
      4,
      "embeddings",
      "FLOAT32",
      vec![1, 1, 1, 256],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
      None,
    ),
  ];
  let ple_ops = vec![
    mk_op(0, "EMBEDDING_LOOKUP", vec![0, 1], vec![3], None, None, None),
    mk_op(1, "GATHER", vec![2, 0], vec![4], None, None, None),
  ];
  let ple_model = ModelDag {
    section_index: Some(5),
    model_type: Some("tf_lite_per_layer_embedder".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "per_layer_embedder".to_owned(),
      subgraph_index: 0,
      inputs: vec![SignaturePort {
        name: "ngram_ids".to_owned(),
        tensor_index: 0,
      }],
      outputs: vec![SignaturePort {
        name: "embeddings".to_owned(),
        tensor_index: 4,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("per_layer_embedder".to_owned()),
      signature_keys: vec!["per_layer_embedder".to_owned()],
      inputs: vec![0],
      outputs: vec![4],
      tensors: ple_tensors,
      operators: ple_ops,
      edges: Vec::new(),
    }],
  };

  // 4) Vision Encoder (`tf_lite_vision_encoder`) + 5) Vision Adapter (`tf_lite_vision_adapter`).
  let vit_model = build_synthetic_vit_model(Some(6), true);
  let adapter_model = ModelDag {
    section_index: Some(7),
    model_type: Some("tf_lite_vision_adapter".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "vision_adapter".to_owned(),
      subgraph_index: 0,
      inputs: vec![SignaturePort {
        name: "soft_tokens".to_owned(),
        tensor_index: 0,
      }],
      outputs: vec![SignaturePort {
        name: "mm_embedding".to_owned(),
        tensor_index: 1,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: Vec::new(),
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("vision_adapter".to_owned()),
      signature_keys: vec!["vision_adapter".to_owned()],
      inputs: vec![0],
      outputs: vec![1],
      tensors: vec![
        mk_tensor(
          0,
          "soft_tokens",
          "FLOAT32",
          vec![1, 16, 256],
          TensorRole::GraphInput,
          None,
          TensorStorage::None,
          None,
        ),
        mk_tensor(
          1,
          "mm_embedding",
          "FLOAT32",
          vec![1, 16, 256],
          TensorRole::GraphOutput,
          None,
          TensorStorage::None,
          None,
        ),
      ],
      operators: Vec::new(),
      edges: Vec::new(),
    }],
  };

  let dag = ContainerDag {
    format_version: FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 100_000,
    header_end_offset: 512,
    system_metadata: BTreeMap::new(),
    sections: Vec::new(),
    weight_sections: Vec::new(),
    llm_metadata: None,
    executor_metadata: None,
    tokenizer: None,
    sha256_checks: None,
    models: vec![lm_model, emb_model, ple_model, vit_model, adapter_model],
  };

  let report = analyze_architecture(&dag);

  // Verify 4 cross-component pipeline edges inferred accurately.
  assert_eq!(report.pipeline.edges.len(), 4);
  let edge_pairs: Vec<(&str, &str)> = report
    .pipeline
    .edges
    .iter()
    .map(|e| (e.from_port.as_str(), e.to_port.as_str()))
    .collect();
  assert!(edge_pairs.contains(&("embeddings", "embeddings")));
  assert!(edge_pairs.contains(&("embeddings", "per_layer_embeddings")));
  assert!(edge_pairs.contains(&("features", "soft_tokens")));
  assert!(edge_pairs.contains(&("mm_embedding", "embeddings")));

  // Verify unfused `odml.runtime_bmm` + 1-hop RESHAPE attention_scale + GELU(exact) FFN.
  let lm = report.language_model.expect("language model");
  assert_eq!(lm.dimensions.num_layers, 1);
  let scale = lm.layers[0]
    .mixer
    .attention_scale
    .expect("1-hop RESHAPE attention_scale into odml.runtime_bmm");
  assert!((scale - 0.088_388_35).abs() < 1e-6);
  assert_eq!(
    lm.layers[0].ffn.as_ref().and_then(|f| f.gelu_approximate),
    Some(false)
  );

  // Verify Per-Layer Embedder recovery.
  let ple = report.per_layer_embedder.expect("per_layer_embedder");
  assert_eq!(ple.section_index, Some(5));
  assert_eq!(ple.ngram_window, Some(3));
  assert_eq!(ple.num_lookup_tables, 2);
  assert_eq!(ple.output_shape, Some(vec![1, 1, 1, 256]));

  // Verify Vision Encoder recovery with adapter linkage.
  let vis = report.vision_encoder.expect("vision_encoder");
  assert_eq!(vis.section_index, Some(6));
  assert_eq!(vis.num_layers, 2);
  assert_eq!(vis.hidden_size, Some(256));
  assert_eq!(vis.num_heads, Some(4));
  assert_eq!(vis.head_dim, Some(64));
  assert_eq!(vis.mlp_dim, Some(1024));
  assert_eq!(vis.mlp_activation.as_deref(), Some("gelu(approx)"));
  assert_eq!(vis.norm_kind, Some(NormKind::LayerNorm));
  assert!(vis.has_2d_rope);
  assert_eq!(vis.patch_count, Some(16));
  assert_eq!(vis.input_shapes.len(), 3);
  assert_eq!(vis.adapter_section_index, Some(7));
  assert_eq!(vis.adapter_output_shape, Some(vec![1, 16, 256]));

  // Verify standalone Vision Encoder fallback with exact GELU.
  let standalone_vit = build_synthetic_vit_model(None, false);
  let standalone_report = analyze_standalone_model(&standalone_vit);
  let s_vis = standalone_report
    .vision_encoder
    .as_ref()
    .expect("standalone vision encoder");
  assert_eq!(s_vis.num_layers, 2);
  assert_eq!(s_vis.mlp_activation.as_deref(), Some("gelu(exact)"));
  let json = serde_json::to_string(&standalone_report).expect("serialize vit report");
  let decoded: ArchitectureReport = serde_json::from_str(&json).expect("deserialize vit report");
  assert_eq!(decoded, standalone_report);
}

fn build_minimal_lm_variant(section_index: usize, backend: Option<&str>, hidden: i32) -> ModelDag {
  let mut tensors = Vec::new();
  let mut add_t =
    |name: &str, dtype: &str, shape: Vec<i32>, role: TensorRole, storage: TensorStorage| {
      let idx = tensors.len();
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };
  let t_in = add_t(
    "embeddings",
    "FLOAT32",
    vec![1, 1, hidden],
    TensorRole::GraphInput,
    TensorStorage::None,
  );
  let t_out = add_t(
    "logits",
    "FLOAT32",
    vec![1, 1, 1024],
    TensorRole::GraphOutput,
    TensorStorage::None,
  );
  let w_head = add_t(
    "lm_head",
    "FLOAT32",
    vec![1024, hidden],
    TensorRole::Constant,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: (1024 * hidden * 4) as u64,
    },
  );
  let ops = vec![mk_op(
    0,
    "FULLY_CONNECTED",
    vec![t_in, w_head],
    vec![t_out],
    None,
    None,
    None,
  )];
  wire_producers_and_consumers(&mut tensors, &ops);
  ModelDag {
    section_index: Some(section_index),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: backend.map(str::to_owned),
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: crate::dag::WeightSummary::default(),
    external_buffer_groups: Vec::new(),
    signatures: vec![crate::dag::SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![crate::dag::SignaturePort {
        name: "embeddings".to_owned(),
        tensor_index: t_in,
      }],
      outputs: vec![crate::dag::SignaturePort {
        name: "logits".to_owned(),
        tensor_index: t_out,
      }],
    }],
    subgraph_call_edges: Vec::new(),
    state_feedback_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("decode".to_owned()),
      signature_keys: vec!["decode".to_owned()],
      inputs: vec![t_in],
      outputs: vec![t_out],
      tensors,
      operators: ops,
      edges: Vec::new(),
    }],
  }
}

#[test]
fn selects_multi_backend_variants_and_surfaces_unselected_sections() {
  let lm_gpu = build_minimal_lm_variant(2, Some("gpu"), 256);
  let lm_npu = build_minimal_lm_variant(3, Some("npu"), 512);
  let shared_embedder = ModelDag {
    section_index: Some(4),
    model_type: Some("tf_lite_embedder".to_owned()),
    backend_constraint: None,
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: crate::dag::WeightSummary::default(),
    external_buffer_groups: Vec::new(),
    signatures: vec![crate::dag::SignatureInfo {
      signature_key: "embedder".to_owned(),
      subgraph_index: 0,
      inputs: Vec::new(),
      outputs: vec![crate::dag::SignaturePort {
        name: "embeddings".to_owned(),
        tensor_index: 0,
      }],
    }],
    subgraph_call_edges: Vec::new(),
    state_feedback_edges: Vec::new(),
    subgraphs: vec![SubgraphDag {
      index: 0,
      name: Some("embedder".to_owned()),
      signature_keys: vec!["embedder".to_owned()],
      inputs: Vec::new(),
      outputs: vec![0],
      tensors: vec![mk_tensor(
        0,
        "embeddings",
        "FLOAT32",
        vec![1, 1, 512],
        TensorRole::GraphOutput,
        None,
        TensorStorage::None,
        None,
      )],
      operators: Vec::new(),
      edges: Vec::new(),
    }],
  };
  let mut vit_gpu = build_synthetic_vit_model(Some(5), true);
  vit_gpu.backend_constraint = Some("gpu".to_owned());

  let mk_sec_info = |idx: usize, mt: &str, backend: Option<&str>| SectionInfo {
    index: idx,
    data_type: SectionDataType::TFLiteModel,
    data_type_code: 3,
    begin_offset: 0,
    end_offset: 64,
    size_bytes: 64,
    model_type: Some(mt.to_owned()),
    backend_constraint: backend.map(str::to_owned),
    sha256: None,
    attributes: BTreeMap::new(),
  };
  let sections = vec![
    mk_sec_info(2, "tf_lite_prefill_decode", Some("gpu")),
    mk_sec_info(3, "tf_lite_prefill_decode", Some("npu")),
    mk_sec_info(4, "tf_lite_embedder", None),
    mk_sec_info(5, "tf_lite_vision_encoder", Some("gpu")),
  ];

  let dag = ContainerDag {
    format_version: FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 200_000,
    header_end_offset: 512,
    system_metadata: BTreeMap::new(),
    sections: sections.clone(),
    weight_sections: Vec::new(),
    llm_metadata: None,
    executor_metadata: None,
    tokenizer: None,
    sha256_checks: None,
    models: vec![lm_gpu, lm_npu.clone(), shared_embedder, vit_gpu],
  };

  // 1. Default analysis keeps all container components, picks #2 (gpu) for LM,
  // and surfaces #3 (npu) in unselected_variants instead of silently dropping it.
  let default_report = analyze_architecture(&dag);
  assert_eq!(default_report.pipeline.components.len(), 4);
  assert_eq!(
    default_report
      .language_model
      .as_ref()
      .and_then(|lm| lm.section_index),
    Some(2)
  );
  assert_eq!(default_report.unselected_variants.len(), 1);
  assert_eq!(default_report.unselected_variants[0].section_index, Some(3));
  assert_eq!(
    default_report.unselected_variants[0]
      .backend_constraint
      .as_deref(),
    Some("npu")
  );

  // 2. --backend NPU (case-insensitive) selects #3 (npu) + shared #4 (embedder),
  // excludes GPU-only #2 (LM) and #5 (ViT), and records both in unselected_variants.
  let npu_report = analyze_architecture_with_options(
    &dag,
    &ArchOptions {
      section_index: None,
      backend: Some("NPU".to_owned()),
    },
  )
  .expect("npu selection");
  assert_eq!(npu_report.pipeline.components.len(), 2);
  assert_eq!(
    npu_report
      .language_model
      .as_ref()
      .and_then(|lm| lm.section_index),
    Some(3)
  );
  assert!(npu_report.vision_encoder.is_none());
  let unselected_secs: Vec<Option<usize>> = npu_report
    .unselected_variants
    .iter()
    .map(|v| v.section_index)
    .collect();
  assert_eq!(unselected_secs, vec![Some(2), Some(5)]);
  // Quant summary for NPU slice must exclude GPU LM weights (1024*256*4) and ViT weights.
  assert_eq!(
    npu_report.quantization_summary.total_unique_weight_bytes,
    1024 * 512 * 4
  );

  // 3. --section 3 on a pre-filtered ContainerDag (only #3 parsed) still surfaces #2 from header sections.
  let filtered_dag = ContainerDag {
    models: vec![lm_npu],
    sections,
    ..dag.clone()
  };
  let sec3_report = analyze_architecture_with_options(
    &filtered_dag,
    &ArchOptions {
      section_index: Some(3),
      backend: None,
    },
  )
  .expect("section #3 selection");
  assert_eq!(
    sec3_report
      .language_model
      .as_ref()
      .and_then(|lm| lm.section_index),
    Some(3)
  );
  assert_eq!(sec3_report.unselected_variants.len(), 1);
  assert_eq!(sec3_report.unselected_variants[0].section_index, Some(2));
  assert_eq!(
    sec3_report.unselected_variants[0]
      .backend_constraint
      .as_deref(),
    Some("gpu")
  );

  // 4. --section 5 (VisionEncoder) recovers vision_encoder without falling back to language_model.
  let sec5_report = analyze_architecture_with_options(
    &dag,
    &ArchOptions {
      section_index: Some(5),
      backend: None,
    },
  )
  .expect("section #5 selection");
  assert!(sec5_report.language_model.is_none());
  assert_eq!(
    sec5_report
      .vision_encoder
      .as_ref()
      .and_then(|v| v.section_index),
    Some(5)
  );

  // 5. Validation errors for unknown backend, unknown section, or section/backend mismatch.
  assert!(
    analyze_architecture_with_options(
      &dag,
      &ArchOptions {
        section_index: None,
        backend: Some("tpu".to_owned()),
      },
    )
    .is_err()
  );
  assert!(
    analyze_architecture_with_options(
      &dag,
      &ArchOptions {
        section_index: Some(99),
        backend: None,
      },
    )
    .is_err()
  );
  assert!(
    analyze_architecture_with_options(
      &dag,
      &ArchOptions {
        section_index: Some(3),
        backend: Some("gpu".to_owned()),
      },
    )
    .is_err()
  );
}

#[test]
fn estimates_context_parameterized_state_memory_for_global_swa_kv_shared_and_gdn() {
  use crate::dag::{StateFeedbackEdge, StateSignatureBinding};
  use crate::proto::LlmExecutorMetadataInfo;

  let mut tensors = Vec::new();
  let mut add_t = |name: &str,
                   dtype: &str,
                   shape: Vec<i32>,
                   role: TensorRole,
                   st: Option<StateBufferType>,
                   storage: TensorStorage|
   -> usize {
    let idx = tensors.len();
    tensors.push(mk_tensor(idx, name, dtype, shape, role, st, storage, None));
    idx
  };

  let t_emb = add_t(
    "embeddings",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::GraphInput,
    None,
    TensorStorage::None,
  );
  let t_k_g_in = add_t(
    "kv_cache_k_0",
    "FLOAT16",
    vec![1, 2, 32_768, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_k_g_out = add_t(
    "kv_cache_k_0_out",
    "FLOAT16",
    vec![1, 2, 32_768, 64],
    TensorRole::State,
    Some(StateBufferType::GlobalKeyCache),
    TensorStorage::None,
  );
  let t_v_g_in = add_t(
    "kv_cache_v_0",
    "FLOAT16",
    vec![1, 2, 64, 32_768],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );
  let t_v_g_out = add_t(
    "kv_cache_v_0_out",
    "FLOAT16",
    vec![1, 2, 64, 32_768],
    TensorRole::State,
    Some(StateBufferType::GlobalValueCache),
    TensorStorage::None,
  );
  let t_k_l_in = add_t(
    "kv_cache_k_1",
    "FLOAT16",
    vec![1, 2, 512, 64],
    TensorRole::State,
    Some(StateBufferType::LocalKeyCache),
    TensorStorage::None,
  );
  let t_v_l_in = add_t(
    "kv_cache_v_1",
    "FLOAT16",
    vec![1, 2, 64, 512],
    TensorRole::State,
    Some(StateBufferType::LocalValueCache),
    TensorStorage::None,
  );
  let t_gdn_in = add_t(
    "gdn_state_0",
    "FLOAT32",
    vec![1, 8, 64, 64],
    TensorRole::State,
    Some(StateBufferType::LinearAttention),
    TensorStorage::None,
  );
  let t_out = add_t(
    "logits",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::GraphOutput,
    None,
    TensorStorage::None,
  );
  tensors[t_k_g_out].is_graph_input = false;
  tensors[t_k_g_out].is_graph_output = true;
  tensors[t_v_g_out].is_graph_input = false;
  tensors[t_v_g_out].is_graph_output = true;

  let sg = SubgraphDag {
    index: 0,
    name: Some("decode".to_owned()),
    signature_keys: vec!["decode".to_owned()],
    inputs: vec![t_emb, t_k_g_in, t_v_g_in, t_k_l_in, t_v_l_in, t_gdn_in],
    outputs: vec![t_out, t_k_g_out, t_v_g_out],
    tensors,
    operators: Vec::new(),
    edges: Vec::new(),
  };

  let model = ModelDag {
    section_index: Some(0),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    backend_constraint: Some("gpu".to_owned()),
    tflite_version: 3,
    description: None,
    metadata: Vec::new(),
    signatures: vec![SignatureInfo {
      signature_key: "decode".to_owned(),
      subgraph_index: 0,
      inputs: vec![SignaturePort {
        name: "embeddings".to_owned(),
        tensor_index: t_emb,
      }],
      outputs: vec![SignaturePort {
        name: "logits".to_owned(),
        tensor_index: t_out,
      }],
    }],
    external_buffer_groups: Vec::new(),
    operator_histogram: BTreeMap::new(),
    weight_summary: WeightSummary::default(),
    state_feedback_edges: vec![
      StateFeedbackEdge {
        name: "kv_cache_k_0".to_owned(),
        state_type: StateBufferType::GlobalKeyCache,
        sequence_axis: Some(2),
        minimum_sequence_length: None,
        maximum_sequence_length: Some(32_768),
        complete: true,
        prefill_bindings: Vec::new(),
        decode_bindings: vec![StateSignatureBinding {
          signature_key: "decode".to_owned(),
          subgraph_index: 0,
          input_tensor: Some(t_k_g_in),
          output_tensor: Some(t_k_g_out),
          complete: true,
        }],
      },
      StateFeedbackEdge {
        name: "kv_cache_v_0".to_owned(),
        state_type: StateBufferType::GlobalValueCache,
        sequence_axis: Some(3),
        minimum_sequence_length: None,
        maximum_sequence_length: Some(32_768),
        complete: true,
        prefill_bindings: Vec::new(),
        decode_bindings: vec![StateSignatureBinding {
          signature_key: "decode".to_owned(),
          subgraph_index: 0,
          input_tensor: Some(t_v_g_in),
          output_tensor: Some(t_v_g_out),
          complete: true,
        }],
      },
    ],
    subgraph_call_edges: Vec::new(),
    subgraphs: vec![sg],
  };

  let lm = LanguageModelArch {
    section_index: Some(0),
    canonical_signature: "decode".to_owned(),
    canonical_subgraph: 0,
    dimensions: ModelDimensions {
      num_layers: 3,
      max_context_length: Some(32_768),
      ..Default::default()
    },
    residual_stream: ResidualStreamInfo {
      kind: ResidualStreamKind::Standard,
      num_streams: 1,
      stream_shape: vec![1, 1, 128],
      bottleneck_dim: None,
      uses_stream_write_scaling: false,
    },
    attention_mask: None,
    stem: None,
    layer_schedule: Vec::new(),
    layers: vec![TransformerLayerArch {
      layer_index: 2,
      op_range: (0, 0),
      pattern_tag: "GQA(KV-Shared)".to_owned(),
      mixer: MixerBlock {
        kind: MixerKind::FullAttention,
        op_range: (0, 0),
        num_heads: Some(4),
        num_kv_heads: Some(2),
        head_dim: Some(64),
        qk_norm: false,
        v_norm: false,
        output_gate: false,
        attention_scale: None,
        norms: Vec::new(),
        rope: None,
        kv_cache: Some(KvCacheInfo {
          state_type: StateBufferType::GlobalKeyCache,
          cache_size: Some(32_768),
          head_size: Some(64),
          kv_cache_batch_size: Some(1),
          is_ring_buffer: Some(false),
          sliding_window_size: None,
          key_state_name: None,
          value_state_name: None,
          shared_from_layer: Some(0),
        }),
        sparse_indexer: None,
        gated_delta: None,
        projections: Vec::new(),
        composite_ops: Vec::new(),
      },
      ffn: None,
      post_layer_injections: Vec::new(),
      weight_bytes: 0,
      estimated_params: 0,
      weight_quant_schemes: Vec::new(),
    }],
    head: None,
    special_operators: Vec::new(),
  };

  let llm_meta = ArchLlmMetadataSummary {
    model_type: Some("gemma4".to_owned()),
    max_num_tokens: Some(16_384),
    start_token: None,
    stop_tokens: Vec::new(),
    pad_token: None,
    sampler_params: None,
    supports_thinking: None,
    supports_function_calling: None,
    min_runtime_version: None,
    channels: Vec::new(),
    prompt_templates: None,
    tool_call_config: None,
    legacy_tool_call: None,
    multimodal: None,
  };
  let exec_meta = ExecutorMetadataInfo {
    section_index: 1,
    llm_executor: Some(LlmExecutorMetadataInfo {
      max_history_size: Some(32_768),
      state_buffers: Vec::new(),
      attention_mask_settings: None,
    }),
    llm_npu_executor: None,
  };

  let comp = ComponentSummary {
    section_index: Some(0),
    model_type: Some("tf_lite_prefill_decode".to_owned()),
    role: ComponentRole::LanguageModel,
    backend_constraint: Some("gpu".to_owned()),
    signatures: vec!["decode".to_owned()],
    weight_bytes: 1_000_000,
    estimated_params: 2_000_000,
    quantization_buckets: Vec::new(),
    section_attributes: BTreeMap::new(),
    metadata: Vec::new(),
  };
  let qs = QuantizationSummary {
    total_unique_weight_bytes: 1_000_000,
    total_estimated_params: 2_000_000,
    ..Default::default()
  };

  let est = estimate_memory_footprint(
    &[comp],
    &qs,
    Some(&model),
    Some(&lm),
    Some(&llm_meta),
    Some(&exec_meta),
  )
  .expect("memory estimate");

  let st = est.state_summary.as_ref().expect("state summary");
  // Global K + V (paired output tensors must NOT be double-counted):
  // each = 1 * 2 * 64 * 2 B = 256 B/tok -> combined = 512 B/tok.
  assert_eq!(st.global_kv_buffers, 2);
  assert_eq!(st.global_kv_bytes_per_token, 512);
  // SWA K + V fixed ring buffer: 2 * (1 * 2 * 512 * 64 * 2) = 262,144 B.
  assert_eq!(st.swa_kv_buffers, 2);
  assert_eq!(st.swa_fixed_cap_bytes, 262_144);
  // KV-Shared layer tracked explicitly with zero extra state bytes.
  assert_eq!(st.kv_shared_layers, 1);
  // GDN recurrent state: 1 * 8 * 64 * 64 * 4 = 131,072 B (constant).
  assert_eq!(st.recurrent_state_buffers, 1);
  assert_eq!(st.recurrent_state_bytes, 131_072);

  // Context points: 4096, 16384 (default_ctx), 32768 (max_ctx).
  let ctxs: Vec<usize> = est
    .context_estimates
    .iter()
    .map(|p| p.context_length)
    .collect();
  assert_eq!(ctxs, vec![4_096, 16_384, 32_768]);
  assert_eq!(est.context_estimates[0].global_kv_bytes, 4_096 * 512);
  assert_eq!(est.context_estimates[1].global_kv_bytes, 16_384 * 512);
  assert_eq!(est.context_estimates[1].labels, vec!["default_ctx"]);
  assert_eq!(est.context_estimates[2].global_kv_bytes, 32_768 * 512);
  assert_eq!(est.context_estimates[2].labels, vec!["max_ctx"]);
  for pt in &est.context_estimates {
    assert_eq!(pt.swa_kv_bytes, 262_144);
    assert_eq!(pt.recurrent_state_bytes, 131_072);
    assert_eq!(
      pt.total_state_bytes,
      pt.global_kv_bytes + pt.swa_kv_bytes + pt.recurrent_state_bytes
    );
    assert_eq!(
      pt.total_estimated_bytes,
      1_000_000
        + pt.total_state_bytes
        + est
          .decode_activation_peak
          .as_ref()
          .map_or(0, |a| a.peak_bytes)
    );
  }

  let json = serde_json::to_string(&est).expect("serialize memory estimate");
  let roundtrip: MemoryFootprintEstimate =
    serde_json::from_str(&json).expect("deserialize memory estimate");
  assert_eq!(roundtrip, est);
}

#[test]
fn estimates_decode_activation_peak_via_liveness_excluding_weights_and_state_aliases() {
  let mut tensors = Vec::new();
  let mut ops = Vec::new();
  let mut push_t =
    |name: &str, dtype: &str, shape: Vec<i32>, role: TensorRole, storage: TensorStorage| -> usize {
      let idx = tensors.len();
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };

  // Graph input: 64 * 4 = 256 B (born op 0, dies op 0)
  let t_x = push_t(
    "x",
    "FLOAT32",
    vec![1, 1, 64],
    TensorRole::GraphInput,
    TensorStorage::None,
  );
  // Constant weight: 32 KiB (excluded)
  let t_w = push_t(
    "w",
    "FLOAT32",
    vec![64, 128],
    TensorRole::Constant,
    TensorStorage::Inline {
      buffer_index: 1,
      size_bytes: 32_768,
    },
  );
  // Persistent state buffer: 1 MiB (excluded)
  let t_kv_in = push_t(
    "kv_in",
    "FLOAT16",
    vec![1, 2, 4096, 64],
    TensorRole::State,
    TensorStorage::None,
  );
  // h1: 256 * 4 = 1024 B (born op 0, consumed op 1 & op 2 -> dies op 2)
  let t_h1 = push_t(
    "h1",
    "FLOAT32",
    vec![1, 1, 256],
    TensorRole::Activation,
    TensorStorage::None,
  );
  // kv_alias: output of odml.cache_update matching kv_in (shape, dtype) -> excluded as in-place alias!
  let t_kv_alias = push_t(
    "kv_alias",
    "FLOAT16",
    vec![1, 2, 4096, 64],
    TensorRole::Activation,
    TensorStorage::None,
  );
  // h2: 512 * 4 = 2048 B (born op 2, consumed op 3 -> dies op 3)
  let t_h2 = push_t(
    "h2",
    "FLOAT32",
    vec![1, 1, 512],
    TensorRole::Activation,
    TensorStorage::None,
  );
  // logits: 128 * 4 = 512 B (born op 3, graph output -> stays live)
  let t_logits = push_t(
    "logits",
    "FLOAT32",
    vec![1, 1, 128],
    TensorRole::GraphOutput,
    TensorStorage::None,
  );
  // Dynamic tensor with -1 dim (skipped and counted)
  let t_dyn = push_t(
    "dyn_mask",
    "FLOAT32",
    vec![1, -1, 64],
    TensorRole::GraphInput,
    TensorStorage::None,
  );

  // Op 0: x, w -> h1 (live during op 0: x 256 + h1 1024 = 1280 B; x dies after op 0)
  ops.push(mk_op(
    0,
    "FULLY_CONNECTED",
    vec![t_x, t_w, t_dyn],
    vec![t_h1],
    None,
    None,
    None,
  ));
  // Op 1: odml.cache_update(h1, kv_in) -> kv_alias (live during op 1: h1 1024 B)
  ops.push(mk_op(
    1,
    "STABLEHLO_COMPOSITE",
    vec![t_h1, t_kv_in],
    vec![t_kv_alias],
    Some(CompositeInfo {
      name: "odml.cache_update".to_owned(),
      version: 1,
      decomposition_subgraph_index: None,
      attributes: None,
    }),
    None,
    None,
  ));
  // Op 2: h1, w -> h2 (live during op 2: h1 1024 + h2 2048 = 3072 B -> PEAK!)
  ops.push(mk_op(
    2,
    "FULLY_CONNECTED",
    vec![t_h1, t_w],
    vec![t_h2],
    None,
    None,
    None,
  ));
  // Op 3: h2, w -> logits (live during op 3: h2 2048 + logits 512 = 2560 B)
  ops.push(mk_op(
    3,
    "FULLY_CONNECTED",
    vec![t_h2, t_w],
    vec![t_logits],
    None,
    None,
    None,
  ));

  for op in &ops {
    for &ti in op.inputs.iter().flatten() {
      tensors[ti].consumer_ops.push(op.index);
    }
    for &ti in op.outputs.iter().flatten() {
      tensors[ti].producer_op = Some(op.index);
    }
  }

  let sg = SubgraphDag {
    index: 0,
    name: Some("decode".to_owned()),
    signature_keys: vec!["decode".to_owned()],
    inputs: vec![t_x, t_kv_in, t_dyn],
    outputs: vec![t_logits],
    tensors,
    operators: ops,
    edges: Vec::new(),
  };

  let peak = estimate_decode_activation_peak(&sg, "decode");
  assert_eq!(peak.subgraph_index, 0);
  assert_eq!(peak.signature, "decode");
  assert_eq!(peak.peak_bytes, 3072);
  assert_eq!(peak.peak_live_tensors, 2);
  assert_eq!(peak.peak_op_index, Some(2));
  assert_eq!(peak.peak_op_name.as_deref(), Some("FULLY_CONNECTED"));
  assert_eq!(peak.largest_tensor_name.as_deref(), Some("h2"));
  assert_eq!(peak.largest_tensor_shape, vec![1, 1, 512]);
  assert_eq!(peak.largest_tensor_dtype.as_deref(), Some("FLOAT32"));
  assert_eq!(peak.largest_tensor_bytes, 2048);
  assert_eq!(peak.dynamic_tensors_skipped, 1);
}

#[test]
fn recovers_conformer_audio_encoder_mtp_drafter_and_multimodal_adapters() {
  // 1. Conformer AudioEncoder: 2 subsampling CONV_2D + 2 Macaron Conformer layers
  //    (FFN1 -> Attn -> DepthwiseConv(k=5) -> FFN2) with hidden=512, ffn=2048, 8 heads x 64.
  let audio_model = {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    let mut add_t = |name: &str, dtype: &str, shape: Vec<i32>, role: TensorRole, bytes: u64| {
      let idx = tensors.len();
      let storage = if bytes > 0 {
        TensorStorage::Inline {
          buffer_index: (idx as u32) + 1,
          size_bytes: bytes,
        }
      } else {
        TensorStorage::None
      };
      tensors.push(mk_tensor(
        idx, name, dtype, shape, role, None, storage, None,
      ));
      idx
    };

    let t_mel = add_t(
      "audio_mel",
      "FLOAT32",
      vec![1, 100, 128],
      TensorRole::GraphInput,
      0,
    );
    let t_sub_w1 = add_t(
      "sub_w1",
      "FLOAT16",
      vec![128, 3, 3, 1],
      TensorRole::Constant,
      2304,
    );
    let t_sub1 = add_t(
      "sub1",
      "FLOAT32",
      vec![1, 50, 64, 128],
      TensorRole::Activation,
      0,
    );
    let t_sub_w2 = add_t(
      "sub_w2",
      "FLOAT16",
      vec![512, 3, 3, 128],
      TensorRole::Constant,
      1_179_648,
    );
    let t_sub2 = add_t(
      "sub2",
      "FLOAT32",
      vec![1, 25, 512],
      TensorRole::Activation,
      0,
    );

    ops.push(mk_op(
      ops.len(),
      "CONV_2D",
      vec![t_mel, t_sub_w1],
      vec![t_sub1],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      ops.len(),
      "CONV_2D",
      vec![t_sub1, t_sub_w2],
      vec![t_sub2],
      None,
      None,
      None,
    ));

    let mut cur = t_sub2;
    for l in 0..2 {
      // FFN1 (Macaron half-step)
      let t_n1 = add_t(
        &format!("l{l}_n1"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      let t_up_w = add_t(
        &format!("l{l}_ffn1_up_w"),
        "INT8",
        vec![2048, 512],
        TensorRole::Constant,
        1_048_576,
      );
      let t_up = add_t(
        &format!("l{l}_ffn1_up"),
        "FLOAT32",
        vec![1, 25, 2048],
        TensorRole::Activation,
        0,
      );
      let t_act = add_t(
        &format!("l{l}_ffn1_act"),
        "FLOAT32",
        vec![1, 25, 2048],
        TensorRole::Activation,
        0,
      );
      let t_dn_w = add_t(
        &format!("l{l}_ffn1_dn_w"),
        "INT8",
        vec![512, 2048],
        TensorRole::Constant,
        1_048_576,
      );
      let t_dn = add_t(
        &format!("l{l}_ffn1_dn"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      let t_r1 = add_t(
        &format!("l{l}_r1"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );

      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![cur],
        vec![t_n1],
        Some(CompositeInfo {
          name: "odml.rms_norm".to_owned(),
          decomposition_subgraph_index: None,
          version: 1,
          attributes: None,
        }),
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_n1, t_up_w],
        vec![t_up],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "LOGISTIC",
        vec![t_up],
        vec![t_act],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_act, t_dn_w],
        vec![t_dn],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![cur, t_dn],
        vec![t_r1],
        None,
        None,
        None,
      ));

      // Attention (SDPA composite with Q shape [1, 25, 8, 64])
      let t_q = add_t(
        &format!("l{l}_q"),
        "FLOAT32",
        vec![1, 25, 8, 64],
        TensorRole::Activation,
        0,
      );
      let t_sdpa = add_t(
        &format!("l{l}_sdpa"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      let t_r2 = add_t(
        &format!("l{l}_r2"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      ops.push(mk_op(
        ops.len(),
        "RESHAPE",
        vec![t_r1],
        vec![t_q],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "STABLEHLO_COMPOSITE",
        vec![t_q],
        vec![t_sdpa],
        Some(CompositeInfo {
          name: "odml.scaled_dot_product_attention".to_owned(),
          decomposition_subgraph_index: None,
          version: 1,
          attributes: None,
        }),
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![t_r1, t_sdpa],
        vec![t_r2],
        None,
        None,
        None,
      ));

      // Conformer Depthwise Conv module (kernel = 5)
      let t_dw_w = add_t(
        &format!("l{l}_dw_w"),
        "FLOAT16",
        vec![1, 5, 1, 512],
        TensorRole::Constant,
        5120,
      );
      let t_dw = add_t(
        &format!("l{l}_dw"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      let t_r3 = add_t(
        &format!("l{l}_r3"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      ops.push(mk_op(
        ops.len(),
        "DEPTHWISE_CONV_2D",
        vec![t_r2, t_dw_w],
        vec![t_dw],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![t_r2, t_dw],
        vec![t_r3],
        None,
        None,
        None,
      ));

      // FFN2
      let t_up2 = add_t(
        &format!("l{l}_ffn2_up"),
        "FLOAT32",
        vec![1, 25, 2048],
        TensorRole::Activation,
        0,
      );
      let t_act2 = add_t(
        &format!("l{l}_ffn2_act"),
        "FLOAT32",
        vec![1, 25, 2048],
        TensorRole::Activation,
        0,
      );
      let t_dn2 = add_t(
        &format!("l{l}_ffn2_dn"),
        "FLOAT32",
        vec![1, 25, 512],
        TensorRole::Activation,
        0,
      );
      let t_r4 = add_t(
        &format!("l{l}_r4"),
        "FLOAT32",
        vec![1, 25, 512],
        if l == 1 {
          TensorRole::GraphOutput
        } else {
          TensorRole::Activation
        },
        0,
      );
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_r3, t_up_w],
        vec![t_up2],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "GELU",
        vec![t_up2],
        vec![t_act2],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "FULLY_CONNECTED",
        vec![t_act2, t_dn_w],
        vec![t_dn2],
        None,
        None,
        None,
      ));
      ops.push(mk_op(
        ops.len(),
        "ADD",
        vec![t_r3, t_dn2],
        vec![t_r4],
        None,
        None,
        None,
      ));
      cur = t_r4;
    }

    for op in &ops {
      for &ti in op.inputs.iter().flatten() {
        tensors[ti].consumer_ops.push(op.index);
      }
      for &ti in op.outputs.iter().flatten() {
        tensors[ti].producer_op = Some(op.index);
      }
    }

    ModelDag {
      section_index: Some(1),
      model_type: Some("tf_lite_audio_encoder_hw".to_owned()),
      backend_constraint: Some("gpu".to_owned()),
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "encode_audio".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "audio_mel".to_owned(),
          tensor_index: t_mel,
        }],
        outputs: vec![SignaturePort {
          name: "audio_features".to_owned(),
          tensor_index: cur,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("encode_audio".to_owned()),
        signature_keys: vec!["encode_audio".to_owned()],
        inputs: vec![t_mel],
        outputs: vec![cur],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    }
  };

  // 2. AudioAdapter: AVERAGE_POOL_2D + RMSNorm + 2 FC projections (512 -> 1024 -> 2048) with GELU.
  let audio_adapter = {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    tensors.push(mk_tensor(
      0,
      "in",
      "FLOAT32",
      vec![1, 25, 512],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      1,
      "pooled",
      "FLOAT32",
      vec![1, 12, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      2,
      "normed",
      "FLOAT32",
      vec![1, 12, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      3,
      "w0",
      "INT8",
      vec![1024, 512],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 524_288,
      },
      None,
    ));
    tensors.push(mk_tensor(
      4,
      "h0",
      "FLOAT32",
      vec![1, 12, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      5,
      "act",
      "FLOAT32",
      vec![1, 12, 1024],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      6,
      "w1",
      "INT8",
      vec![2048, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 2_097_152,
      },
      None,
    ));
    tensors.push(mk_tensor(
      7,
      "out",
      "FLOAT32",
      vec![1, 12, 2048],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
      None,
    ));

    ops.push(mk_op(
      0,
      "AVERAGE_POOL_2D",
      vec![0],
      vec![1],
      None,
      None,
      None,
    ));
    ops.push(mk_op(
      1,
      "STABLEHLO_COMPOSITE",
      vec![1],
      vec![2],
      Some(CompositeInfo {
        name: "odml.rms_norm".to_owned(),
        decomposition_subgraph_index: None,
        version: 1,
        attributes: None,
      }),
      None,
      None,
    ));
    ops.push(mk_op(
      2,
      "FULLY_CONNECTED",
      vec![2, 3],
      vec![4],
      None,
      None,
      None,
    ));
    ops.push(mk_op(3, "GELU", vec![4], vec![5], None, None, None));
    ops.push(mk_op(
      4,
      "FULLY_CONNECTED",
      vec![5, 6],
      vec![7],
      None,
      None,
      None,
    ));

    ModelDag {
      section_index: Some(2),
      model_type: Some("tf_lite_audio_adapter".to_owned()),
      backend_constraint: Some("gpu".to_owned()),
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "adapt_audio".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "features".to_owned(),
          tensor_index: 0,
        }],
        outputs: vec![SignaturePort {
          name: "embeddings".to_owned(),
          tensor_index: 7,
        }],
      }],
      external_buffer_groups: Vec::new(),
      operator_histogram: BTreeMap::new(),
      weight_summary: WeightSummary::default(),
      state_feedback_edges: Vec::new(),
      subgraph_call_edges: Vec::new(),
      subgraphs: vec![SubgraphDag {
        index: 0,
        name: Some("adapt_audio".to_owned()),
        signature_keys: vec!["adapt_audio".to_owned()],
        inputs: vec![0],
        outputs: vec![7],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    }
  };

  // 3. MTP Drafter: fusion FC (1024 -> 512) + 1 Transformer layer + LM head (16384 x 512).
  let mtp_model = {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    tensors.push(mk_tensor(
      0,
      "hidden_and_emb",
      "FLOAT32",
      vec![1, 1, 1024],
      TensorRole::GraphInput,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      1,
      "fusion_w",
      "INT8",
      vec![512, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 1,
        size_bytes: 524_288,
      },
      None,
    ));
    tensors.push(mk_tensor(
      2,
      "h0",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      3,
      "q_t",
      "FLOAT32",
      vec![1, 1, 8, 64],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      4,
      "attn_out",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      5,
      "h1",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      6,
      "ffn_w",
      "INT8",
      vec![512, 1024],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 2,
        size_bytes: 524_288,
      },
      None,
    ));
    tensors.push(mk_tensor(
      7,
      "ffn_out",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      8,
      "h2",
      "FLOAT32",
      vec![1, 1, 512],
      TensorRole::Activation,
      None,
      TensorStorage::None,
      None,
    ));
    tensors.push(mk_tensor(
      9,
      "head_w",
      "INT4",
      vec![16_384, 512],
      TensorRole::Constant,
      None,
      TensorStorage::Inline {
        buffer_index: 3,
        size_bytes: 4_194_304,
      },
      None,
    ));
    tensors.push(mk_tensor(
      10,
      "logits",
      "FLOAT32",
      vec![1, 1, 16_384],
      TensorRole::GraphOutput,
      None,
      TensorStorage::None,
      None,
    ));

    ops.push(mk_op(
      0,
      "FULLY_CONNECTED",
      vec![0, 1],
      vec![2],
      None,
      None,
      None,
    ));
    ops.push(mk_op(1, "RESHAPE", vec![2], vec![3], None, None, None));
    ops.push(mk_op(
      2,
      "STABLEHLO_COMPOSITE",
      vec![3],
      vec![4],
      Some(CompositeInfo {
        name: "odml.scaled_dot_product_attention".to_owned(),
        decomposition_subgraph_index: None,
        version: 1,
        attributes: None,
      }),
      None,
      None,
    ));
    ops.push(mk_op(3, "ADD", vec![2, 4], vec![5], None, None, None));
    ops.push(mk_op(
      4,
      "STABLEHLO_COMPOSITE",
      vec![5, 6],
      vec![7],
      Some(CompositeInfo {
        name: "odml.swiglu".to_owned(),
        decomposition_subgraph_index: None,
        version: 1,
        attributes: None,
      }),
      None,
      None,
    ));
    ops.push(mk_op(5, "ADD", vec![5, 7], vec![8], None, None, None));
    ops.push(mk_op(
      6,
      "FULLY_CONNECTED",
      vec![8, 9],
      vec![10],
      None,
      None,
      None,
    ));

    for op in &ops {
      for &ti in op.inputs.iter().flatten() {
        tensors[ti].consumer_ops.push(op.index);
      }
      for &ti in op.outputs.iter().flatten() {
        tensors[ti].producer_op = Some(op.index);
      }
    }

    ModelDag {
      section_index: Some(3),
      model_type: Some("tf_lite_mtp_drafter".to_owned()),
      backend_constraint: Some("gpu".to_owned()),
      tflite_version: 3,
      description: None,
      metadata: Vec::new(),
      signatures: vec![SignatureInfo {
        signature_key: "decode".to_owned(),
        subgraph_index: 0,
        inputs: vec![SignaturePort {
          name: "hidden_and_emb".to_owned(),
          tensor_index: 0,
        }],
        outputs: vec![SignaturePort {
          name: "logits".to_owned(),
          tensor_index: 10,
        }],
      }],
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
        outputs: vec![10],
        tensors,
        operators: ops,
        edges: Vec::new(),
      }],
    }
  };

  let dag = ContainerDag {
    format_version: FormatVersion {
      major: 1,
      minor: 9,
      patch: 0,
    },
    file_size: 16 * 1024 * 1024,
    header_end_offset: 512,
    system_metadata: BTreeMap::new(),
    sections: Vec::new(),
    weight_sections: Vec::new(),
    llm_metadata: None,
    executor_metadata: None,
    tokenizer: None,
    sha256_checks: None,
    models: vec![audio_model, audio_adapter, mtp_model],
  };

  let report = analyze_architecture(&dag);

  let aud = report
    .audio_encoder
    .as_ref()
    .expect("audio_encoder recovered");
  assert_eq!(aud.kind, AudioEncoderKind::Conformer);
  assert_eq!(aud.num_layers, 2);
  assert_eq!(aud.hidden_size, Some(512));
  assert_eq!(aud.num_heads, Some(8));
  assert_eq!(aud.head_dim, Some(64));
  assert_eq!(aud.ffn_dim, Some(2048));
  assert_eq!(aud.conv_kernel_size, Some(5));
  assert_eq!(aud.subsampling_conv_layers, 2);
  assert_eq!(aud.norm_kind, Some(NormKind::RmsNorm));
  assert_eq!(aud.adapter_section_index, Some(2));
  assert_eq!(aud.adapter_output_shape, Some(vec![1, 12, 2048]));
  assert!(aud.layers[0].ffn1_op_range.is_some());
  assert!(aud.layers[0].attn_op_range.is_some());
  assert!(aud.layers[0].conv_op_range.is_some());
  assert!(aud.layers[0].ffn2_op_range.is_some());
  assert_eq!(aud.layers[0].conv_kernel, Some(5));

  let mtp = report.mtp_drafter.as_ref().expect("mtp_drafter recovered");
  assert_eq!(mtp.num_layers, 1);
  assert_eq!(mtp.hidden_size, Some(512));
  assert_eq!(mtp.vocab_size, Some(16_384));
  assert_eq!(mtp.fusion_projections.len(), 1);
  assert_eq!(mtp.fusion_projections[0].weight_shape, vec![512, 1024]);
  assert!(mtp.head.is_some());

  assert_eq!(report.adapters.len(), 1);
  let adp = &report.adapters[0];
  assert_eq!(adp.role, ComponentRole::AudioAdapter);
  assert_eq!(adp.input_dim, Some(512));
  assert_eq!(adp.output_dim, Some(2048));
  assert_eq!(adp.pooling_ops, vec!["AVERAGE_POOL_2D".to_owned()]);
  assert_eq!(adp.activation.as_deref(), Some("gelu"));
  assert_eq!(adp.norms.len(), 1);
  assert_eq!(adp.projections.len(), 2);

  // Verify terminal report and Model Explorer JSON include the new blocks cleanly.
  let txt = crate::export::format_architecture_report(
    &report,
    &crate::export::ArchSummaryOptions::default(),
  );
  assert!(txt.contains("Audio Encoder (Section #1 | backend=gpu | Conformer"));
  assert!(txt.contains("conv_kernel=5 | subsampling_convs=2"));
  assert!(txt.contains("MTP Speculative Drafter (Section #3 | backend=gpu"));
  assert!(txt.contains("Multimodal Adapters:"));
  assert!(txt.contains("AudioAdapter (Section #2 | backend=gpu"));

  let model_refs: Vec<&ModelDag> = dag.models.iter().collect();
  let me = crate::export::export_model_explorer_json(&report, &model_refs, Some("multimodal"));
  let aud_graph = me
    .graphs
    .iter()
    .find(|g| g.id == "tf_lite_audio_encoder_hw_sec1")
    .expect("audio graph");
  assert!(
    aud_graph
      .nodes
      .iter()
      .any(|n| n.namespace == "audio_encoder/layer_00/conv")
  );
  let mtp_graph = me
    .graphs
    .iter()
    .find(|g| g.id == "tf_lite_mtp_drafter_sec3")
    .expect("mtp graph");
  assert!(
    mtp_graph
      .nodes
      .iter()
      .any(|n| n.namespace == "mtp_drafter/layer_00/mixer")
  );
}
