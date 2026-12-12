#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
C="$ROOT/fuzz/corpus"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
cargo build --release -q -p primejpeg-cli --manifest-path "$ROOT/Cargo.toml"
P="$ROOT/target/release/primejpeg"
targets="parse decode render api io roundtrip capi openjp2"
for t in $targets; do mkdir -p "$C/$t"; done

python3 - "$T" <<'PY'
import sys
t = sys.argv[1]
w, h = 37, 23
open(f"{t}/g.pgm", "wb").write(b"P5\n%d %d\n255\n" % (w, h) + bytes((x * 7 + y * 13) & 255 for y in range(h) for x in range(w)))
open(f"{t}/c.ppm", "wb").write(b"P6\n%d %d\n255\n" % (w, h) + bytes((x * 5 + y * 3 + k * 80) & 255 for y in range(h) for x in range(w) for k in range(3)))
open(f"{t}/d.pgm", "wb").write(b"P5\n%d %d\n4095\n" % (w, h) + b"".join(((x * y * 17) & 4095).to_bytes(2, "big") for y in range(h) for x in range(w)))
PY

n=0
enc() { n=$((n + 1)); "$P" encode "$1" "$T/e$n.$2" "${@:3}" 2>/dev/null && cp "$T/e$n.$2" "$C/decode/" || true; }
enc "$T/g.pgm" j2k
enc "$T/c.ppm" jp2 --rate 1,2 --order RPCL --tiles 16x16 --sop --eph --tlm --plt
enc "$T/d.pgm" j2k --modes BYPASS,RESET,RESTART,CAUSAL,ERTERM,SEGMARK --tile-parts R --ppm
enc "$T/c.ppm" j2k --irreversible --quality 50 --order CPRL --ppt --poc 0,0,1,6,3,PCRL
for d in "$ROOT"/tests/fixtures "$ROOT"/tests/conformance/input/conformance; do
  [ -d "$d" ] && find "$d" -size -40k \( -name '*.j2k' -o -name '*.j2c' -o -name '*.jp2' -o -name '*.jph' -o -name '*.jpx' \) -exec cp {} "$C/decode/" \;
done
for t in parse render; do cp "$C"/decode/* "$C/$t/"; done
for f in "$C"/decode/*; do
  printf '\x00\x00\x01\x01\x08\x08\x01' | cat - "$f" > "$C/api/$(basename "$f")"
done
for t in capi openjp2; do cp "$C"/api/* "$C/$t/"; done

i=0
exts="tif png"
for ext in $exts; do
  "$P" decode "$C/decode/e2.jp2" "$T/o.$ext" 2>/dev/null
  printf "\\x$(printf %02x $i)" | cat - "$T/o.$ext" > "$C/io/$ext"
  i=$((i + 1))
done
python3 - "$T" "$C/io" <<'PY'
import sys
t, out = sys.argv[1:3]
open(f"{out}/jpg", "wb").write(b"\x04\xff\xd8\xff\xdb\x00\x43\x00" + bytes(range(1, 65)) + b"\xff\xc0\x00\x0b\x08\x00\x02\x00\x02\x01\x01\x11\x00\xff\xd9")
open(f"{out}/pnm", "wb").write(b"\x05" + open(f"{t}/c.ppm", "rb").read())
open(f"{out}/pgx", "wb").write(b"\x06PG ML -12 3 2\n" + bytes(12))
open(f"{out}/yuv", "wb").write(b"\x074x2 yuv420p 0\n" + bytes(12))
PY


python3 - "$C/roundtrip" <<'PY'
import os, sys
out = sys.argv[1]
for i, head in enumerate([b"\x07\x05\x00\x07\x00\x00", b"\x20\x11\x02\x0b\x8a\x09", b"\x00\x00\x03\x8f\x25\x23", b"\x2f\x09\x01\x0f\x13\x4c"]):
    open(f"{out}/{i}", "wb").write(head + os.urandom(64))
PY
echo "seeded $(find "$C" -type f | wc -l | tr -d ' ') files"
