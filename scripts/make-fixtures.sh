#!/usr/bin/env bash
set -euo pipefail
OUT="$(cd "$(dirname "$0")/.." && pwd)/tests/fixtures"
mkdir -p "$OUT"
cd "$OUT"
python3 - <<'PY'
import math
w, h = 257, 193
grey = bytes(int(127 + 120 * math.sin(x / 9) * math.cos(y / 13)) & 255 for y in range(h) for x in range(w))
open("grey.pgm", "wb").write(b"P5\n%d %d\n255\n" % (w, h) + grey)
rgb = bytearray()
for y in range(h):
    for x in range(w):
        rgb += bytes([(x * 255 // w), (y * 255 // h), ((x ^ y) & 255)])
open("rgb.ppm", "wb").write(b"P6\n%d %d\n255\n" % (w, h) + rgb)
PY
if command -v opj_compress >/dev/null; then
  opj_compress -i grey.pgm -o opj-grey-lossless.j2k >/dev/null
  opj_compress -i rgb.ppm -o opj-rgb-lossy.jp2 -r 20,10 -I >/dev/null
  opj_compress -i rgb.ppm -o opj-rgb-tiles.j2k -t 64,64 -n 4 -p RPCL -c '[64,64],[32,32]' -SOP -EPH -TP R >/dev/null
  opj_compress -i grey.pgm -o opj-grey-modes.j2k -M 63 -b 32,32 >/dev/null
  opj_compress -i rgb.ppm -o opj-rgb-poc.j2k -POC T1=0,0,1,6,3,CPRL >/dev/null
fi
if command -v ojph_compress >/dev/null; then
  ojph_compress -i grey.pgm -o ojph-grey-lossless.j2c -reversible true >/dev/null 2>&1
  ojph_compress -i rgb.ppm -o ojph-rgb-lossless.jph -reversible true >/dev/null 2>&1
  ojph_compress -i rgb.ppm -o ojph-rgb-lossy.jph -qstep 0.01 -block_size '{32,32}' -prog_order LRCP >/dev/null 2>&1
  ojph_compress -i grey.pgm -o ojph-grey-tiles.j2c -qstep 0.02 -tile_size '{128,96}' -num_decomps 3 -precincts '{32,32},{64,64}' >/dev/null 2>&1
fi
ls -1 "$OUT" | grep -v -E '\.(pgm|ppm)$'
