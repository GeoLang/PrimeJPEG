#!/usr/bin/env python3
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = pathlib.Path(sys.argv[sys.argv.index("--source") + 1]) if "--source" in sys.argv else pathlib.Path("t814-cxtvlc.txt")
DST = ROOT / "crates" / "primejpeg" / "src" / "decode" / "ht_tables.rs"


def parse():
    tables, cur = {}, None
    for line in SRC.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            cur = tables.setdefault(line.strip("[]"), [])
            continue
        row = [int(v, 0) for v in line.split()]
        c, rho, u, ek, e1, w, lw = row
        assert len(row) == 7 and c < 8 and rho < 16 and u < 2 and ek < 16 and e1 < 16
        assert 1 <= lw <= 7 and w < (1 << lw)
        cur.append(row)
    return tables["CxtVLC_table_0"], tables["CxtVLC_table_1"]


def lookup(table):
    out = {}
    for c, rho, u, ek, e1, w, lw in table:
        for x in range(128):
            if x & ((1 << lw) - 1) == w:
                key = (c, x)
                assert key not in out, f"ambiguous codeword for context {c}, bits {x:07b}"
                out[key] = (rho, u, ek, e1, lw)
    return out


def render(t0, t1):
    out = []
    for name, t in (("VLC0", t0), ("VLC1", t1)):
        if out:
            out.append("")
        out.append(f"pub const {name}: [[u8; 7]; {len(t)}] = [")
        for c, rho, u, ek, e1, w, lw in t:
            out.append(f"    [{c}, 0x{rho:X}, 0x{u:X}, 0x{ek:X}, 0x{e1:X}, 0x{w:02X}, {lw}],")
        out.append("];")
    return "\n".join(out) + "\n"


def main():
    t0, t1 = parse()
    assert len(t0) == 444 and len(t1) == 358
    for t in (t0, t1):
        lookup(t)
    text = render(t0, t1)
    if "--check" in sys.argv:
        if DST.read_text() != text:
            sys.exit(f"{DST} differs from {SRC}")
        print("ht_tables.rs matches the T.814 transcription")
    else:
        DST.write_text(text)


if __name__ == "__main__":
    main()
