#![no_main]

use libfuzzer_sys::fuzz_target;
use parse_litertlm::{ParseOptions, analyze_architecture, parse_litertlm_bytes};

fuzz_target!(|data: &[u8]| {
  if let Ok(dag) = parse_litertlm_bytes(data, &ParseOptions::default()) {
    let _ = analyze_architecture(&dag);
  }
});
