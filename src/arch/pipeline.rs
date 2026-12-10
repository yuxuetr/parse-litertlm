use std::collections::HashSet;

use crate::container::SectionDataType;
use crate::dag::{ContainerDag, ModelDag};

use super::{ComponentRole, PipelineEdge, UnselectedComponentVariant};

pub(super) fn backend_matches(actual: Option<&str>, expected: &str) -> bool {
  actual.is_some_and(|b| b.eq_ignore_ascii_case(expected))
}

pub(super) fn collect_default_unselected_variants(
  dag: &ContainerDag,
) -> Vec<UnselectedComponentVariant> {
  let mut seen_roles: HashSet<ComponentRole> = HashSet::new();
  let mut covered_sections: HashSet<usize> = HashSet::new();
  let mut unselected = Vec::new();

  for model in &dag.models {
    if let Some(idx) = model.section_index {
      covered_sections.insert(idx);
    }
    let role = ComponentRole::from_model_type(model.model_type.as_deref());
    if role == ComponentRole::Unknown {
      continue;
    }
    if !seen_roles.insert(role) {
      unselected.push(UnselectedComponentVariant {
        role,
        section_index: model.section_index,
        model_type: model.model_type.clone(),
        backend_constraint: model.backend_constraint.clone(),
      });
    }
  }

  // Also surface any unparsed TFLiteModel sections from the container header sharing a selected role
  // (e.g. if the caller parsed the ContainerDag with ParseOptions::section_filter).
  for sec in &dag.sections {
    if sec.data_type != SectionDataType::TFLiteModel || covered_sections.contains(&sec.index) {
      continue;
    }
    let role = ComponentRole::from_model_type(sec.model_type.as_deref());
    if role != ComponentRole::Unknown && seen_roles.contains(&role) {
      unselected.push(UnselectedComponentVariant {
        role,
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
      });
    }
  }

  unselected
}

pub(super) fn collect_same_role_siblings(
  dag: &ContainerDag,
  selected_section: Option<usize>,
  selected_role: ComponentRole,
) -> Vec<UnselectedComponentVariant> {
  if selected_role == ComponentRole::Unknown {
    return Vec::new();
  }
  let mut covered_sections: HashSet<usize> = HashSet::new();
  if let Some(idx) = selected_section {
    covered_sections.insert(idx);
  }
  let mut siblings = Vec::new();

  for sec in &dag.sections {
    if sec.data_type != SectionDataType::TFLiteModel || covered_sections.contains(&sec.index) {
      continue;
    }
    if ComponentRole::from_model_type(sec.model_type.as_deref()) == selected_role {
      covered_sections.insert(sec.index);
      siblings.push(UnselectedComponentVariant {
        role: selected_role,
        section_index: Some(sec.index),
        model_type: sec.model_type.clone(),
        backend_constraint: sec.backend_constraint.clone(),
      });
    }
  }

  for model in &dag.models {
    if let Some(idx) = model.section_index
      && covered_sections.contains(&idx)
    {
      continue;
    }
    if model.section_index == selected_section {
      continue;
    }
    if ComponentRole::from_model_type(model.model_type.as_deref()) == selected_role {
      if let Some(idx) = model.section_index {
        covered_sections.insert(idx);
      }
      siblings.push(UnselectedComponentVariant {
        role: selected_role,
        section_index: model.section_index,
        model_type: model.model_type.clone(),
        backend_constraint: model.backend_constraint.clone(),
      });
    }
  }

  siblings
}

pub(super) fn find_model_by_role<'a>(
  models: &[&'a ModelDag],
  role: ComponentRole,
) -> Option<&'a ModelDag> {
  models
    .iter()
    .copied()
    .find(|m| ComponentRole::from_model_type(m.model_type.as_deref()) == role)
}

pub(super) fn infer_pipeline_edges(models: &[&ModelDag]) -> Vec<PipelineEdge> {
  let mut edges = Vec::new();
  let lm = find_model_by_role(models, ComponentRole::LanguageModel);
  let embedder = find_model_by_role(models, ComponentRole::Embedder);
  let ple = find_model_by_role(models, ComponentRole::PerLayerEmbedder);
  let vision_enc = find_model_by_role(models, ComponentRole::VisionEncoder);
  let vision_adp = find_model_by_role(models, ComponentRole::VisionAdapter);
  let audio_front = find_model_by_role(models, ComponentRole::AudioFrontend);
  let audio_enc = find_model_by_role(models, ComponentRole::AudioEncoder);
  let audio_adp = find_model_by_role(models, ComponentRole::AudioAdapter);

  let lm_label = lm.map(component_label);
  if let (Some(emb), Some(lm_m), Some(lm_name)) = (embedder, lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(emb)
    && let Some(to_port) = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
  {
    edges.push(PipelineEdge {
      from_component: component_label(emb),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(ple_m), Some(lm_m), Some(lm_name)) = (ple, lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(ple_m)
    && let Some(to_port) = find_input_port_matching(lm_m, |n| n.contains("per_layer"))
  {
    edges.push(PipelineEdge {
      from_component: component_label(ple_m),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(venc), Some(vadp)) = (vision_enc, vision_adp)
    && let Some((from_port, dtype, shape)) = primary_output_port(venc)
    && let Some(to_port) = primary_input_port_name(vadp)
  {
    edges.push(PipelineEdge {
      from_component: component_label(venc),
      to_component: component_label(vadp),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(v_src), Some(lm_m), Some(lm_name)) =
    (vision_adp.or(vision_enc), lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(v_src)
  {
    let to_port = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
    .unwrap_or_else(|| "vision_embeddings".to_owned());
    edges.push(PipelineEdge {
      from_component: component_label(v_src),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(af), Some(ae)) = (audio_front, audio_enc)
    && let Some((from_port, dtype, shape)) = primary_output_port(af)
    && let Some(to_port) = primary_input_port_name(ae)
  {
    edges.push(PipelineEdge {
      from_component: component_label(af),
      to_component: component_label(ae),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(ae), Some(aa)) = (audio_enc, audio_adp)
    && let Some((from_port, dtype, shape)) = primary_output_port(ae)
    && let Some(to_port) = primary_input_port_name(aa)
  {
    edges.push(PipelineEdge {
      from_component: component_label(ae),
      to_component: component_label(aa),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  if let (Some(a_src), Some(lm_m), Some(lm_name)) =
    (audio_adp.or(audio_enc), lm, lm_label.as_deref())
    && let Some((from_port, dtype, shape)) = primary_output_port(a_src)
  {
    let to_port = find_input_port_matching(lm_m, |n| {
      n.contains("embedding") && !n.contains("per_layer")
    })
    .unwrap_or_else(|| "audio_embeddings".to_owned());
    edges.push(PipelineEdge {
      from_component: component_label(a_src),
      to_component: lm_name.to_owned(),
      from_port,
      to_port,
      dtype,
      shape,
    });
  }

  edges
}

fn component_label(model: &ModelDag) -> String {
  match (model.section_index, model.model_type.as_deref()) {
    (Some(idx), Some(mt)) => format!("{mt} (#{idx})"),
    (Some(idx), None) => format!("model (#{idx})"),
    (None, Some(mt)) => mt.to_owned(),
    (None, None) => "standalone".to_owned(),
  }
}

pub(super) fn primary_output_port(model: &ModelDag) -> Option<(String, String, Vec<i32>)> {
  let sig = model
    .signatures
    .iter()
    .find(|s| s.signature_key.contains("decode"))
    .or_else(|| model.signatures.first())?;
  let sg = model.subgraphs.get(sig.subgraph_index)?;
  let port = sig.outputs.first()?;
  let t = sg.tensors.get(port.tensor_index)?;
  Some((port.name.clone(), t.dtype.clone(), t.shape.clone()))
}

fn primary_input_port_name(model: &ModelDag) -> Option<String> {
  let sig = model
    .signatures
    .iter()
    .find(|s| s.signature_key.contains("decode"))
    .or_else(|| model.signatures.first())?;
  sig.inputs.first().map(|p| p.name.clone())
}

fn find_input_port_matching(model: &ModelDag, pred: impl Fn(&str) -> bool) -> Option<String> {
  let sig = select_canonical_lm_signature(model)?;
  sig
    .inputs
    .iter()
    .find(|p| pred(&p.name))
    .map(|p| p.name.clone())
}

pub(super) fn select_canonical_lm_signature(
  model: &ModelDag,
) -> Option<&crate::dag::SignatureInfo> {
  model
    .signatures
    .iter()
    .find(|s| s.signature_key == "decode")
    .or_else(|| {
      model
        .signatures
        .iter()
        .find(|s| s.signature_key.contains("decode"))
    })
    .or_else(|| model.signatures.first())
}
