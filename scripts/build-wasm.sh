#!/usr/bin/env bash
# Builds the npm package into web/pkg: the plain build with stable Rust, the build with threads
# with a nightly one (PRIMEJPEG_NIGHTLY names it), which shared memory needs a standard library
# rebuilt for, and the entry that picks between the two.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CRATE="$ROOT/crates/primejpeg-wasm"
OUT="$ROOT/web/pkg"
FEATURES="-C target-feature=+simd128"
# The most a 32-bit module can address; a shared memory has to say its limit when it is made.
SHARED="-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296"
TLS="-C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"

rm -rf "$OUT"
RUSTFLAGS="${RUSTFLAGS:-} $FEATURES" \
  wasm-pack build "$CRATE" --release --target web --no-pack --out-dir "$OUT/plain"
RUSTFLAGS="${RUSTFLAGS:-} $FEATURES,+atomics,+bulk-memory,+mutable-globals $SHARED $TLS" \
  rustup run "${PRIMEJPEG_NIGHTLY:-nightly}" \
  wasm-pack build "$CRATE" --release --target web --no-pack --out-dir "$OUT/threads" -- -Z build-std=panic_abort,std

rm "$OUT"/*/.gitignore "$OUT"/*/*.d.ts
cp "$CRATE"/npm/* "$CRATE/README.md" "$ROOT/LICENSE-MIT" "$ROOT/LICENSE-APACHE" "$OUT/"
VERSION="$(cargo pkgid --manifest-path "$CRATE/Cargo.toml" | sed 's/.*[#@]//')"
sed -i.bak "s/\"version\": \"0.0.0\"/\"version\": \"$VERSION\"/" "$OUT/package.json" && rm "$OUT/package.json.bak"
