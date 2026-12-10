#![no_main]

use libfuzzer_sys::fuzz_target;
use parse_litertlm::tflite::{ModelContext, decode_custom_options_bytes, parse_tflite_bytes};
use parse_litertlm::{ParseOptions, analyze_standalone_model};

fuzz_target!(|data: &[u8]| {
  let _ = decode_custom_options_bytes(data);
  if let Ok(model) = parse_tflite_bytes(data, ModelContext::default(), &ParseOptions::default()) {
    let _ = analyze_standalone_model(&model);
  }
});
