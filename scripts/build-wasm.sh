#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"
wasm-pack build "$ROOT/crates/primejpeg-wasm" --release --target web --no-pack --out-dir "$ROOT/web/pkg" "$@"
