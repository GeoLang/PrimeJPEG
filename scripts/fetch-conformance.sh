#!/usr/bin/env bash
set -euo pipefail
OUT="$(cd "$(dirname "$0")/.." && pwd)/tests/conformance"
BASE=https://raw.githubusercontent.com/uclouvain/openjpeg-data/master
for dir in input/conformance baseline/conformance; do
  mkdir -p "$OUT/$dir"
  names=$(curl -fsSL "https://api.github.com/repos/uclouvain/openjpeg-data/contents/$dir" | python3 -c 'import json,sys; print("\n".join(e["name"] for e in json.load(sys.stdin) if e["type"]=="file"))')
  for n in $names; do
    [ -s "$OUT/$dir/$n" ] || curl -fsSL --retry 3 -o "$OUT/$dir/$n" "$BASE/$dir/$n"
  done
done
echo "ISO/IEC 15444-4 conformance files in $OUT"
ls "$OUT/input/conformance" | wc -l
