#!/usr/bin/env bash
set -euo pipefail
OUT="$(cd "$(dirname "$0")/.." && pwd)/tests/conformance"
if [ ! -s "$OUT/input/conformance/p0_01.j2k" ]; then
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/uclouvain/openjpeg-data "$tmp"
  git -C "$tmp" sparse-checkout set input/conformance baseline/conformance
  for dir in input baseline; do
    mkdir -p "$OUT/$dir"
    cp -R "$tmp/$dir/conformance" "$OUT/$dir/"
  done
  rm -rf "$tmp"
fi
echo "ISO/IEC 15444-4 conformance files in $OUT"
ls "$OUT/input/conformance" | wc -l
