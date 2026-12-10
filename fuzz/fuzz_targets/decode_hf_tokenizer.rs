#![no_main]

use std::collections::HashSet;

use libfuzzer_sys::fuzz_target;
use parse_litertlm::decode_hf_tokenizer_zlib;

fuzz_target!(|data: &[u8]| {
  let lookup = HashSet::from([0, 1, 2, 151_644]);
  let _ = decode_hf_tokenizer_zlib(0, data, &lookup);
});
