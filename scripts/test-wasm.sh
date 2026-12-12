#!/usr/bin/env bash
# Runs the library's own tests inside WebAssembly, built for its vector unit, under Node:
# the vector kernels against the plain loops they stand in for. Tests that start threads or
# map files cannot run there and are left out. Arguments go to the test binary.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target/wasi}"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
bin=$(cargo test --release --target wasm32-wasip1 -p primejpeg --lib --no-run --message-format=json |
  node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{for(const l of s.split("\n")){try{const m=JSON.parse(l);if(m.executable)console.log(m.executable)}catch{}}})' | tail -1)
node --no-warnings --input-type=module -e '
import { readFileSync, mkdtempSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { WASI } from "node:wasi"
const [file, ...args] = process.argv.slice(1)
const dir = mkdtempSync(join(tmpdir(), "wasi-"))
const wasi = new WASI({ version: "preview1", args: [file, ...args], env: { TMPDIR: "/tmp" }, preopens: { "/tmp": dir } })
const inst = await WebAssembly.instantiate(await WebAssembly.compile(readFileSync(file)), wasi.getImportObject())
process.exit(wasi.start(inst))
' "$bin" --test-threads 1 decode:: encode::front encode::ht::clean floats_match float_rows_quantise one_thread_saves --skip t2::tests "$@"
