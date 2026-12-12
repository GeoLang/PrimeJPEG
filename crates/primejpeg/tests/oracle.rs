use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use primejpeg::Document;
use primejpeg::codestream::QuantStyle;

fn fixtures() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![
        root.join("tests/fixtures"),
        root.join("tests/conformance/input/conformance"),
    ];
    dirs.extend(std::env::var_os("PRIMEJPEG_EXTRA_FIXTURES").map(PathBuf::from));
    let mut out: Vec<PathBuf> = dirs
        .iter()
        .flat_map(|d| std::fs::read_dir(d).into_iter().flatten())
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    out.retain(|p| {
        matches!(
            p.extension().and_then(|e| e.to_str()),
            Some("j2k" | "j2c" | "jp2" | "jph" | "jpx")
        )
    });
    out.sort();
    out
}

fn opj_dump(path: &PathBuf) -> Option<String> {
    let out = Command::new("opj_dump").arg("-i").arg(path).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn hex(v: u8) -> String {
    if v == 0 {
        "0".into()
    } else {
        format!("0x{v:x}")
    }
}

fn first_values(dump: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in dump.lines() {
        for part in line.trim().split(", ") {
            if let Some((k, v)) = part.split_once('=') {
                map.entry(k.trim().to_string())
                    .or_insert_with(|| v.trim().to_string());
            }
        }
    }
    map
}

#[test]
fn every_fixture_parses() {
    let files = fixtures();
    if files.is_empty() {
        eprintln!("no fixtures; run scripts/make-fixtures.sh");
        return;
    }
    for f in files {
        let data = std::fs::read(&f).unwrap();
        Document::parse(&data).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
    }
}

#[test]
fn main_header_matches_openjpeg() {
    let mut checked = 0;
    for f in fixtures() {
        if f.extension().is_some_and(|e| e == "jpx") {
            continue;
        }
        let Some(dump) = opj_dump(&f) else { continue };
        let v = first_values(&dump);
        let doc = Document::parse(&std::fs::read(&f).unwrap()).unwrap();
        let cs = &doc.codestream;
        let s = &cs.siz;
        let name = f.display().to_string();
        let eq = |k: &str, ours: String| {
            assert_eq!(
                v.get(k).map(String::as_str),
                Some(ours.as_str()),
                "{name}: {k}"
            )
        };
        eq("x0", s.x0.to_string());
        eq("y0", s.y0.to_string());
        eq("x1", s.width.to_string());
        eq("y1", s.height.to_string());
        eq("numcomps", s.components.len().to_string());
        eq("prec", s.components[0].precision.to_string());
        eq("tdx", s.tile_width.to_string());
        eq("tdy", s.tile_height.to_string());
        eq("tw", s.tiles_across().to_string());
        eq("th", s.tiles_down().to_string());
        let cod = cs.main.cod.as_ref().unwrap();
        eq("prg", hex(cod.progression as u8));
        eq("numlayers", cod.layers.to_string());
        eq("mct", cod.mct.to_string());
        let cc = cs.coding_for(None, 0);
        eq("numresolutions", (cc.levels + 1).to_string());
        eq("cblkw", format!("2^{}", cc.block_width_exp));
        eq("cblkh", format!("2^{}", cc.block_height_exp));
        eq("cblksty", hex(cc.block_style.0));
        eq("qmfbid", cc.transform.to_string());
        let q = cs
            .main
            .qcc
            .get(&0)
            .map(|q| &q.quantization)
            .unwrap_or(cs.main.qcd.as_ref().unwrap());
        let style = match q.style {
            QuantStyle::None => 0,
            QuantStyle::ScalarDerived => 1,
            QuantStyle::ScalarExpounded => 2,
        };
        eq("qntsty", style.to_string());
        eq("numgbits", q.guard_bits.to_string());
        checked += 1;
    }
    eprintln!("compared {checked} files with opj_dump");
}

#[test]
fn mutated_fixtures_never_panic() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for f in fixtures() {
        let original = std::fs::read(&f).unwrap();
        for _ in 0..500 {
            let mut data = original.clone();
            for _ in 0..1 + next() % 8 {
                let i = (next() % data.len() as u64) as usize;
                data[i] = next() as u8;
            }
            if next() % 4 == 0 {
                data.truncate((next() % data.len() as u64) as usize);
            }
            if let Ok(doc) = Document::parse(&data) {
                let cs = &doc.codestream;
                for t in 0..cs.siz.tile_count().min(4) as u32 {
                    let _ = primejpeg::decode::t2::read_tile(cs, doc.codestream_bytes(&data), t);
                }
            }
        }
    }
}

#[test]
fn packets_consume_every_tile_byte() {
    let mut checked = 0;
    let mut failures = Vec::new();
    for f in fixtures() {
        let data = std::fs::read(&f).unwrap();
        let doc = Document::parse(&data).unwrap();
        let cs = &doc.codestream;
        let bytes = doc.codestream_bytes(&data);
        for t in 0..cs.siz.tile_count() as u32 {
            if !cs.tile_parts.iter().any(|p| p.tile as u32 == t) {
                continue;
            }
            match primejpeg::decode::t2::read_tile(cs, bytes, t) {
                Ok(tile) if tile.bytes_used == tile.bytes_total => checked += 1,
                Ok(tile) => failures.push(format!(
                    "{} tile {t}: used {} of {} bytes in {} packets",
                    f.display(),
                    tile.bytes_used,
                    tile.bytes_total,
                    tile.packets
                )),
                Err(e) if e.to_string().contains("not implemented") => {}
                Err(e) => failures.push(format!("{} tile {t}: {e}", f.display())),
            }
        }
    }
    eprintln!("{checked} tiles fully consumed");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
