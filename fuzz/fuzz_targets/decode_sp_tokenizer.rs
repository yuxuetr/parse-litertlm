#![no_main]

use std::collections::HashSet;

use libfuzzer_sys::fuzz_target;
use parse_litertlm::decode_sp_tokenizer;

fuzz_target!(|data: &[u8]| {
  let lookup = HashSet::from([0, 1, 2, 151_644]);
  let _ = decode_sp_tokenizer(0, data, &lookup);
});
