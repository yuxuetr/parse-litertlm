use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;

use crate::arch::{ArchitectureReport, InterLayerKind, ResidualStreamKind};
use crate::dag::{
  EdgeEndpoint, ModelDag, OperatorNode, SubgraphDag, TensorNode, TensorRole, TensorStorage,
};
use crate::error::ParseError;

use super::arch_text::{format_ffn_short, format_mixer_short};
use super::{
  DotOptions, SubgraphSelector, format_bytes, format_params, format_small_const, opt_usize_str,
};

/// Resolves a [`SubgraphSelector`] against a [`ModelDag`].
pub fn resolve_subgraph_index(
  model: &ModelDag,
  selector: Option<&SubgraphSelector>,
) -> Result<usize, ParseError> {
  if model.subgraphs.is_empty() {
    return Err(ParseError::Selection(
      "model contains no subgraphs".to_owned(),
    ));
  }

  let Some(sel) = selector else {
    return Ok(0);
  };

  match sel {
    SubgraphSelector::Index(idx) => {
      if *idx < model.subgraphs.len() {
        Ok(*idx)
      } else {
        Err(ParseError::Selection(format!(
          "subgraph index {idx} out of bounds (model has {} subgraphs)",
          model.subgraphs.len()
        )))
      }
    }
    SubgraphSelector::NameOrSignature(name) => {
      if let Some(sig) = model.signatures.iter().find(|s| s.signature_key == *name) {
        return Ok(sig.subgraph_index);
      }
      if let Some(sg) = model
        .subgraphs
        .iter()
        .find(|sg| sg.name.as_deref() == Some(name.as_str()))
      {
        return Ok(sg.index);
      }
      let available: Vec<String> = model
        .subgraphs
        .iter()
        .map(|sg| {
          let label = sg.name.as_deref().unwrap_or("<unnamed>");
          if sg.signature_keys.is_empty() {
            format!("#{}:{label}", sg.index)
          } else {
            format!(
              "#{}:{label} [sig={}]",
              sg.index,
              sg.signature_keys.join(",")
            )
          }
        })
        .collect();
      Err(ParseError::Selection(format!(
        "subgraph '{name}' not found; available: {}",
        available.join(", ")
      )))
    }
  }
}

/// Exports a model subgraph (optionally with expanded composite/control-flow clusters) as Graphviz DOT.
pub fn to_dot(model: &ModelDag, options: &DotOptions) -> Result<String, ParseError> {
  let root_idx = resolve_subgraph_index(model, options.subgraph.as_ref())?;
  let mut out = String::new();
  let _ = writeln!(&mut out, "digraph litertlm_dag {{");
  let _ = writeln!(&mut out, "  rankdir=TB;");
  let _ = writeln!(
    &mut out,
    "  node [fontname=\"Helvetica\", fontsize=10, style=\"filled,rounded\", shape=box];"
  );
  let _ = writeln!(&mut out, "  edge [fontname=\"Helvetica\", fontsize=9];");

  if !options.expand_composites {
    let sg = &model.subgraphs[root_idx];
    emit_subgraph_dot(
      &mut out,
      sg,
      options.include_weights,
      options.op_range,
      false,
    );
  } else {
    // BFS over cross-subgraph call edges reachable from root_idx (filtered by op_range on root).
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root_idx);
    queue.push_back(root_idx);

    while let Some(sg_idx) = queue.pop_front() {
      let range = if sg_idx == root_idx {
        options.op_range
      } else {
        None
      };
      if let Some(sg) = model.subgraphs.get(sg_idx) {
        emit_subgraph_dot(&mut out, sg, options.include_weights, range, true);
        for op in filtered_ops(sg, range) {
          for sg_ref in &op.subgraph_refs {
            if sg_ref.subgraph_index < model.subgraphs.len()
              && visited.insert(sg_ref.subgraph_index)
            {
              queue.push_back(sg_ref.subgraph_index);
            }
          }
        }
      }
    }

    // Emit dashed call edges between operator nodes and target subgraph entry anchors.
    for &sg_idx in &visited {
      let range = if sg_idx == root_idx {
        options.op_range
      } else {
        None
      };
      if let Some(sg) = model.subgraphs.get(sg_idx) {
        for op in filtered_ops(sg, range) {
          for sg_ref in &op.subgraph_refs {
            if visited.contains(&sg_ref.subgraph_index) {
              let label = match &op.composite {
                Some(comp) => format!("{:?}: {}", sg_ref.kind, comp.name),
                None => format!("{:?}", sg_ref.kind),
              };
              let _ = writeln!(
                &mut out,
                "  sg{}_op{} -> sg{}_entry [style=dashed, color=\"#7C3AED\", label=\"{}\"];",
                sg_idx,
                op.index,
                sg_ref.subgraph_index,
                escape_dot(&label),
              );
            }
          }
        }
      }
    }
  }

  let _ = writeln!(&mut out, "}}");
  Ok(out)
}

fn filtered_ops(sg: &SubgraphDag, op_range: Option<(usize, usize)>) -> Vec<&OperatorNode> {
  match op_range {
    Some((start, end)) => sg
      .operators
      .iter()
      .filter(|op| op.index >= start && op.index < end)
      .collect(),
    None => sg.operators.iter().collect(),
  }
}

fn emit_subgraph_dot(
  out: &mut String,
  sg: &SubgraphDag,
  include_weights: bool,
  op_range: Option<(usize, usize)>,
  clustered: bool,
) {
  let indent = if clustered { "    " } else { "  " };
  let sg_title = sg.name.as_deref().unwrap_or("<unnamed>");

  if clustered {
    let _ = writeln!(out, "  subgraph cluster_sg_{} {{", sg.index);
    let _ = writeln!(
      out,
      "    label=\"Subgraph #{}: {}\";",
      sg.index,
      escape_dot(sg_title)
    );
    let _ = writeln!(out, "    style=rounded;");
    let _ = writeln!(out, "    color=\"#CBD5E1\";");
    let _ = writeln!(
      out,
      "    sg{}_entry [label=\"entry sg#{}\", shape=point, width=0.12];",
      sg.index, sg.index
    );
  }

  let selected_ops = filtered_ops(sg, op_range);
  let selected_op_ids: BTreeSet<usize> = selected_ops.iter().map(|op| op.index).collect();

  // Track which tensors touch the selected operators.
  let mut active_tensors: BTreeSet<usize> = BTreeSet::new();
  for op in &selected_ops {
    for t in op.inputs.iter().chain(&op.outputs).flatten() {
      active_tensors.insert(*t);
    }
  }

  // Emit operator nodes.
  for op in &selected_ops {
    let fill = if op.composite.is_some() {
      "#EDE9FE"
    } else if op.custom_code.is_some() {
      "#FFEDD5"
    } else {
      "#F8FAFC"
    };
    let border = if op.composite.is_some() {
      "#7C3AED"
    } else if op.custom_code.is_some() {
      "#EA580C"
    } else {
      "#64748B"
    };

    let mut label_lines = vec![format!("#{} {}", op.index, op.display_name)];
    if let Some(comp) = &op.composite
      && let Some(decomp) = comp.decomposition_subgraph_index
    {
      label_lines.push(format!("decomp -> sg#{decomp}"));
    }

    if !include_weights {
      let mut weight_summaries = Vec::new();
      let mut const_summaries = Vec::new();
      for &t_idx in op.inputs.iter().flatten() {
        let Some(t) = sg.tensors.get(t_idx) else {
          continue;
        };
        if !t.storage.is_constant() {
          continue;
        }
        if let Some(val) = &t.inline_value {
          if const_summaries.len() < 3 {
            const_summaries.push(format_small_const(val));
          }
        } else if weight_summaries.len() < 3 {
          weight_summaries.push(compact_weight_tag(t));
        }
      }
      if !weight_summaries.is_empty() {
        label_lines.push(format!("weights: {}", weight_summaries.join(", ")));
      }
      if !const_summaries.is_empty() {
        label_lines.push(format!("consts: {}", const_summaries.join(", ")));
      }
    }

    let _ = writeln!(
      out,
      "{indent}sg{}_op{} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
      sg.index,
      op.index,
      escape_dot(&label_lines.join("\n")),
    );
  }

  // Emit external port / state / optional constant tensor nodes that participate in selected ops.
  let mut emitted_inputs = BTreeSet::new();
  let mut emitted_outputs = BTreeSet::new();
  let mut emitted_constants = BTreeSet::new();

  for &t_idx in &active_tensors {
    let Some(tensor) = sg.tensors.get(t_idx) else {
      continue;
    };
    if tensor.is_graph_input && tensor.producer_op.is_none() {
      emit_port_node(out, indent, sg.index, tensor, "in");
      emitted_inputs.insert(t_idx);
    } else if include_weights && tensor.storage.is_constant() {
      let val_line = tensor
        .inline_value
        .as_ref()
        .map(|v| format!("\nval={}", format_small_const(v)))
        .unwrap_or_default();
      let label = format!(
        "t{} {}\n{} {}{val_line}",
        tensor.index,
        tensor.name.as_deref().unwrap_or("const"),
        format_shape(tensor),
        tensor.dtype,
      );
      let _ = writeln!(
        out,
        "{indent}sg{}_const{} [label=\"{}\", shape=note, fillcolor=\"#F1F5F9\", color=\"#94A3B8\"];",
        sg.index,
        tensor.index,
        escape_dot(&label),
      );
      emitted_constants.insert(t_idx);
    }
    if tensor.is_graph_output {
      emit_port_node(out, indent, sg.index, tensor, "out");
      emitted_outputs.insert(t_idx);
    }
  }

  // Emit dataflow edges restricted to selected ops and ports.
  for edge in &sg.edges {
    if !include_weights && edge.is_constant {
      continue;
    }
    let Some(tensor) = sg.tensors.get(edge.tensor_index) else {
      continue;
    };

    let from_id = match edge.from {
      EdgeEndpoint::Operator { op_index, .. } if selected_op_ids.contains(&op_index) => {
        format!("sg{}_op{op_index}", sg.index)
      }
      EdgeEndpoint::GraphInput if emitted_inputs.contains(&edge.tensor_index) => {
        format!("sg{}_in{}", sg.index, edge.tensor_index)
      }
      EdgeEndpoint::Constant if emitted_constants.contains(&edge.tensor_index) => {
        format!("sg{}_const{}", sg.index, edge.tensor_index)
      }
      _ => continue,
    };

    let to_id = match edge.to {
      EdgeEndpoint::Operator { op_index, .. } if selected_op_ids.contains(&op_index) => {
        format!("sg{}_op{op_index}", sg.index)
      }
      EdgeEndpoint::GraphOutput if emitted_outputs.contains(&edge.tensor_index) => {
        format!("sg{}_out{}", sg.index, edge.tensor_index)
      }
      _ => continue,
    };

    let edge_label = format!(
      "t{} {} {}",
      tensor.index,
      format_shape(tensor),
      tensor.dtype
    );
    let color = if edge.is_state {
      "#D97706"
    } else if edge.is_constant {
      "#94A3B8"
    } else {
      "#334155"
    };
    let _ = writeln!(
      out,
      "{indent}{from_id} -> {to_id} [label=\"{}\", color=\"{color}\"];",
      escape_dot(&edge_label),
    );
  }

  if clustered {
    let _ = writeln!(out, "  }}");
  }
}

fn emit_port_node(out: &mut String, indent: &str, sg_idx: usize, tensor: &TensorNode, kind: &str) {
  let (shape, fill, border) = if tensor.role == TensorRole::State {
    ("cylinder", "#FEF3C7", "#D97706")
  } else if kind == "in" {
    ("ellipse", "#E8F1FA", "#2563EB")
  } else {
    ("ellipse", "#DCFCE7", "#16A34A")
  };
  let name = tensor.name.as_deref().unwrap_or(kind);
  let label = format!(
    "t{} {name}\n{} {}",
    tensor.index,
    format_shape(tensor),
    tensor.dtype
  );
  let _ = writeln!(
    out,
    "{indent}sg{sg_idx}_{kind}{} [label=\"{}\", shape={shape}, fillcolor=\"{fill}\", color=\"{border}\"];",
    tensor.index,
    escape_dot(&label),
  );
}

fn format_shape(tensor: &TensorNode) -> String {
  let dims = tensor.shape_signature.as_ref().unwrap_or(&tensor.shape);
  let parts: Vec<String> = dims
    .iter()
    .map(|d| {
      if *d < 0 {
        "?".to_owned()
      } else {
        d.to_string()
      }
    })
    .collect();
  format!("[{}]", parts.join(","))
}

fn compact_weight_tag(tensor: &TensorNode) -> String {
  let loc = match &tensor.storage {
    TensorStorage::ExternalBuffer { length, .. } => format!("ext {}", format_bytes(*length)),
    TensorStorage::AppendedOffset { size_bytes, .. } => {
      format!("v3c {}", format_bytes(*size_bytes))
    }
    TensorStorage::Inline { size_bytes, .. } => format!("in {}", format_bytes(*size_bytes)),
    TensorStorage::None => String::new(),
  };
  format!("{} {} ({loc})", format_shape(tensor), tensor.dtype)
}

fn escape_dot(input: &str) -> String {
  input
    .replace('\\', "\\\\")
    .replace('"', "\\\"")
    .replace('\n', "\\n")
}

/// Exports a high-level Level-1 + Level-2 architecture diagram as Graphviz DOT.
pub fn architecture_to_dot(report: &ArchitectureReport) -> String {
  let mut out = String::new();
  let _ = writeln!(&mut out, "digraph litertlm_arch {{");
  let _ = writeln!(&mut out, "  rankdir=TB;");
  let _ = writeln!(
    &mut out,
    "  node [fontname=\"Helvetica\", fontsize=10, style=\"filled,rounded\", shape=box];"
  );
  let _ = writeln!(&mut out, "  edge [fontname=\"Helvetica\", fontsize=9];");

  // Level-1 System Pipeline cluster
  let _ = writeln!(&mut out, "  subgraph cluster_pipeline {{");
  let _ = writeln!(&mut out, "    label=\"Level 1: System Pipeline\";");
  let _ = writeln!(&mut out, "    style=rounded; color=\"#94A3B8\";");
  for (idx, comp) in report.pipeline.components.iter().enumerate() {
    let label = format!(
      "{}\n{:?} | {} ({})",
      comp.model_type.as_deref().unwrap_or("standalone"),
      comp.role,
      format_bytes(comp.weight_bytes),
      format_params(comp.estimated_params),
    );
    let (fill, border) = match comp.role {
      crate::arch::ComponentRole::LanguageModel => ("#EDE9FE", "#7C3AED"),
      crate::arch::ComponentRole::VisionEncoder | crate::arch::ComponentRole::VisionAdapter => {
        ("#E0F2FE", "#0284C7")
      }
      crate::arch::ComponentRole::PerLayerEmbedder => ("#FEF3C7", "#D97706"),
      crate::arch::ComponentRole::Embedder => ("#DCFCE7", "#16A34A"),
      _ => ("#F1F5F9", "#64748B"),
    };
    let _ = writeln!(
      &mut out,
      "    comp_{idx} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
      escape_dot(&label),
    );
  }
  for e in &report.pipeline.edges {
    let from_idx = report.pipeline.components.iter().position(|c| {
      let lbl = match (c.section_index, c.model_type.as_deref()) {
        (Some(i), Some(mt)) => format!("{mt} (#{i})"),
        (Some(i), None) => format!("model (#{i})"),
        (None, Some(mt)) => mt.to_owned(),
        (None, None) => "standalone".to_owned(),
      };
      lbl == e.from_component
    });
    let to_idx = report.pipeline.components.iter().position(|c| {
      let lbl = match (c.section_index, c.model_type.as_deref()) {
        (Some(i), Some(mt)) => format!("{mt} (#{i})"),
        (Some(i), None) => format!("model (#{i})"),
        (None, Some(mt)) => mt.to_owned(),
        (None, None) => "standalone".to_owned(),
      };
      lbl == e.to_component
    });
    if let (Some(fi), Some(ti)) = (from_idx, to_idx) {
      let elabel = format!(
        "[host-orchestrated]\n{} -> {}\n{} {:?}",
        e.from_port, e.to_port, e.dtype, e.shape
      );
      let _ = writeln!(
        &mut out,
        "    comp_{fi} -> comp_{ti} [label=\"{}\", style=dashed, color=\"#475569\"];",
        escape_dot(&elabel),
      );
    }
  }
  let _ = writeln!(&mut out, "  }}");

  // Level-2 Language Model Backbone cluster
  if let Some(lm) = &report.language_model {
    let _ = writeln!(&mut out, "  subgraph cluster_lm {{");
    let _ = writeln!(
      &mut out,
      "    label=\"Level 2: Language Model Backbone ({} layers, hidden={}, vocab={})\";",
      lm.dimensions.num_layers,
      opt_usize_str(lm.dimensions.hidden_size),
      opt_usize_str(lm.dimensions.vocab_size),
    );
    let _ = writeln!(&mut out, "    style=rounded; color=\"#7C3AED\";");

    let mut prev_node: Option<String> = None;
    if let Some(stem) = &lm.stem {
      let lbl = format!(
        "Stem ({:?})\nops [{}..{}) | shape {:?}",
        stem.embedding_source, stem.op_range.0, stem.op_range.1, stem.embedding_shape
      );
      let _ = writeln!(
        &mut out,
        "    lm_stem [label=\"{}\", fillcolor=\"#DCFCE7\", color=\"#16A34A\"];",
        escape_dot(&lbl),
      );
      prev_node = Some("lm_stem".to_owned());
    }

    if lm.residual_stream.kind == ResidualStreamKind::MultiStreamHyperConnection {
      let lbl = format!(
        "Multi-Stream Residual Highway\n{} streams | shape {:?} | bottleneck {:?}",
        lm.residual_stream.num_streams,
        lm.residual_stream.stream_shape,
        lm.residual_stream.bottleneck_dim,
      );
      let _ = writeln!(
        &mut out,
        "    lm_stream [label=\"{}\", shape=hexagon, fillcolor=\"#FCE7F3\", color=\"#DB2777\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> lm_stream;");
      }
      prev_node = Some("lm_stream".to_owned());
    }

    for (run_idx, run) in lm.layer_schedule.iter().enumerate() {
      let rep = lm.layers.get(run.start_layer);
      let op_start = rep.map_or(0, |l| l.op_range.0);
      let op_end = lm
        .layers
        .get(run.end_layer_inclusive)
        .map_or(op_start, |l| l.op_range.1);
      let detail = rep.map_or_else(String::new, |l| {
        format!(
          "\n{} | {}",
          format_mixer_short(&l.mixer),
          l.ffn
            .as_ref()
            .map_or_else(|| "-".to_owned(), format_ffn_short)
        )
      });
      let range_lbl = if run.start_layer == run.end_layer_inclusive {
        format!("L{}", run.start_layer)
      } else {
        format!(
          "L{}..L{} (x{})",
          run.start_layer, run.end_layer_inclusive, run.count
        )
      };
      let lbl = format!(
        "{range_lbl}: {}\nops [{op_start}..{op_end}){detail}",
        run.pattern_tag
      );
      let (fill, border) = if run.pattern_tag.contains("GatedDeltaNet") {
        ("#FEF3C7", "#D97706")
      } else if run.pattern_tag.contains("QSA") {
        ("#EDE9FE", "#7C3AED")
      } else if run.pattern_tag.contains("SWA") {
        ("#E0F2FE", "#0284C7")
      } else {
        ("#F8FAFC", "#475569")
      };
      let node_id = format!("lm_run_{run_idx}");
      let _ = writeln!(
        &mut out,
        "    {node_id} [label=\"{}\", fillcolor=\"{fill}\", color=\"{border}\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> {node_id};");
      }
      prev_node = Some(node_id);

      // Emit any inter-layer PLE injection inside this run.
      for layer_i in run.start_layer..=run.end_layer_inclusive {
        if let Some(layer) = lm.layers.get(layer_i) {
          for (inj_idx, inj) in layer.post_layer_injections.iter().enumerate() {
            let inj_id = format!("lm_inj_{layer_i}_{inj_idx}");
            let ilbl = format!(
              "Post-L{layer_i} {:?}\nops [{}..{}) | {}x short_conv (k={:?})",
              inj.kind, inj.op_range.0, inj.op_range.1, inj.conv_steps, inj.conv_kernel
            );
            let _ = writeln!(
              &mut out,
              "    {inj_id} [label=\"{}\", shape=component, fillcolor=\"#FFEDD5\", color=\"#EA580C\"];",
              escape_dot(&ilbl),
            );
            if let Some(prev) = &prev_node {
              let _ = writeln!(
                &mut out,
                "    {prev} -> {inj_id} [style=dashed, color=\"#EA580C\"];"
              );
            }
            if inj.kind == InterLayerKind::PleInjection {
              prev_node = Some(inj_id);
            }
          }
        }
      }
    }

    if let Some(head) = &lm.head {
      let lbl = format!(
        "LM Head\nops [{}..{}) | shape {:?} | {}",
        head.op_range.0,
        head.op_range.1,
        head.lm_head_shape,
        head.lm_head_quant.as_deref().unwrap_or("-"),
      );
      let _ = writeln!(
        &mut out,
        "    lm_head [label=\"{}\", fillcolor=\"#DCFCE7\", color=\"#16A34A\"];",
        escape_dot(&lbl),
      );
      if let Some(prev) = &prev_node {
        let _ = writeln!(&mut out, "    {prev} -> lm_head;");
      }
    }

    let _ = writeln!(&mut out, "  }}");
  }

  let _ = writeln!(&mut out, "}}");
  out
}
