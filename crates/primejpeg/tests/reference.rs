use std::path::PathBuf;

use primejpeg::Document;

mod common;
use common::read_pgx;

fn fixtures() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![root.join("tests/fixtures")];
    dirs.extend(std::env::var_os("PRIMEJPEG_EXTRA_FIXTURES").map(PathBuf::from));
    let mut out: Vec<PathBuf> = dirs
        .iter()
        .flat_map(|d| std::fs::read_dir(d).into_iter().flatten())
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("j2k" | "j2c" | "jp2" | "jph" | "jpx")
            )
        })
        .collect();
    out.sort();
    out
}

fn reference(f: &std::path::Path, reduce: u32, c: usize) -> PathBuf {
    let stem = f.file_stem().unwrap().to_string_lossy();
    if reduce == 0 {
        f.with_file_name(format!("{stem}-{c}.pgx"))
    } else {
        f.with_file_name(format!("{stem}-r{reduce}-{c}.pgx"))
    }
}

fn reversible(doc: &Document) -> bool {
    let cs = &doc.codestream;
    (0..cs.siz.components.len()).all(|c| {
        let t = cs.coding_for(None, c as u16).transform;
        t == 1
            || cs
                .main
                .part2
                .atk
                .iter()
                .any(|a| a.index == t && a.reversible)
    })
}

#[test]
fn decodes_match_reference_images() {
    let mut report = Vec::new();
    let mut failures = 0;
    for (f, reduce) in fixtures()
        .into_iter()
        .flat_map(|f| (0..4).map(move |r| (f.clone(), r)))
    {
        if !reference(&f, reduce, 0).exists() {
            continue;
        }
        let mut name = f.file_name().unwrap().to_string_lossy().to_string();
        if reduce > 0 {
            name = format!("{name} reduced {reduce}");
        }
        let data = std::fs::read(&f).unwrap();
        let doc = Document::parse(&data).unwrap();
        let exact = reversible(&doc) && !name.contains("lossy");
        let image = match doc.decode_reduced(&data, reduce) {
            Ok(i) => i,
            Err(e) => {
                report.push(format!("FAIL {name}: not decoded ({e})"));
                failures += 1;
                continue;
            }
        };
        for (c, comp) in image.components.iter().enumerate() {
            let Some((w, h, expected)) = read_pgx(&reference(&f, reduce, c)) else {
                continue;
            };
            if (w, h) != (comp.width, comp.height) {
                report.push(format!(
                    "FAIL {name} c{c}: size {}x{} vs reference {w}x{h}",
                    comp.width, comp.height
                ));
                failures += 1;
                continue;
            }
            let mut peak = 0i64;
            let mut sq = 0f64;
            for (a, b) in comp.data.iter().zip(&expected) {
                let d = (*a as i64 - b).abs();
                peak = peak.max(d);
                sq += (d * d) as f64;
            }
            let mse = sq / expected.len().max(1) as f64;
            let ok = if exact {
                peak == 0
            } else {
                peak <= 2 && mse <= 0.25
            };
            if !ok {
                failures += 1;
            }
            report.push(format!(
                "{} {name} c{c}: peak {peak}, mse {mse:.4}{}",
                if ok { "pass" } else { "FAIL" },
                if exact { " (exact)" } else { "" }
            ));
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(
        failures, 0,
        "{failures} component(s) differ from their references"
    );
}

#[test]
fn mutated_part2_decodes_never_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for f in fixtures() {
        let original = std::fs::read(&f).unwrap();
        let Ok(doc) = Document::parse(&original) else {
            continue;
        };
        if !doc.codestream.siz.is_part2() {
            continue;
        }
        for _ in 0..40 {
            let mut data = original.clone();
            for _ in 0..1 + next() % 6 {
                let i = (next() % data.len() as u64) as usize;
                data[i] = next() as u8;
            }
            if let Ok(doc) = Document::parse(&data) {
                let _ = doc.decode_reduced(&data, (next() % 3) as u32);
            }
        }
    }
}
