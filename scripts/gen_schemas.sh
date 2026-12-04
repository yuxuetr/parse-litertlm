#!/usr/bin/env bash
set -euo pipefail

# Regenerate FlatBuffers Rust bindings from upstream LiteRT-LM and LiteRT schemas.
# Requires `flatc` version matching the `flatbuffers` crate version in Cargo.toml (25.12.19).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

FLATC="${FLATC:-flatc}"

mkdir -p "${ROOT_DIR}/schemas" "${ROOT_DIR}/src/schema"

if [[ "${FETCH:-0}" == "1" ]]; then
  curl -fsSL \
    "https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/schema/core/litertlm_header_schema.fbs" \
    -o "${ROOT_DIR}/schemas/litertlm_header_schema.fbs"
  curl -fsSL \
    "https://raw.githubusercontent.com/google-ai-edge/LiteRT/main/tflite/converter/schema/schema.fbs" \
    -o "${ROOT_DIR}/schemas/tflite_schema.fbs"
fi

"${FLATC}" --rust -o "${ROOT_DIR}/src/schema" \
  "${ROOT_DIR}/schemas/litertlm_header_schema.fbs" \
  "${ROOT_DIR}/schemas/tflite_schema.fbs"

cargo fmt --manifest-path "${ROOT_DIR}/Cargo.toml"
echo "Generated Rust bindings with $(${FLATC} --version)"
