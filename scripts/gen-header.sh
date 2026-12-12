#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/../crates/primejpeg-capi" && pwd)"
cbindgen --config "$DIR/cbindgen.toml" --crate primejpeg-capi --output "$DIR/include/primejpeg.h" "$DIR"
