#![allow(
  clippy::all,
  clippy::pedantic,
  dead_code,
  unused_imports,
  unused_variables,
  unused_parens,
  non_snake_case,
  non_camel_case_types,
  non_upper_case_globals,
  unsafe_op_in_unsafe_fn,
  mismatched_lifetime_syntaxes,
  missing_docs
)]

mod litertlm_header_schema_generated;
mod tflite_schema_generated;

pub use litertlm_header_schema_generated::litert::lm::schema as litertlm;
pub use tflite_schema_generated::tflite;
