use std::path::{Path, PathBuf};
use std::process::Command;

use excalibur::Document;

fn ht_files() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![root.join("tests/fixtures")];
    dirs.extend(std::env::var_os("EXCALIBUR_EXTRA_FIXTURES").map(PathBuf::from));
    let mut out: Vec<PathBuf> = dirs
        .iter()
        .flat_map(|d| std::fs::read_dir(d).into_iter().flatten())
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("j2k" | "j2c" | "jp2" | "jph")
            )
        })
        .filter(|p| {
            let data = std::fs::read(p).unwrap();
            Document::parse(&data).is_ok_and(|d| {
                (0..d.codestream.siz.components.len())
                    .any(|c| d.codestream.coding_for(None, c as u16).block_style.ht())
            })
        })
        .collect();
    out.sort();
    out
}

fn read_pnm(path: &Path) -> Option<(u32, u32, usize, Vec<u8>)> {
    let d = std::fs::read(path).ok()?;
    let mut toks = Vec::new();
    let mut pos = 0;
    while toks.len() < 4 {
        while d.get(pos)?.is_ascii_whitespace() {
            pos += 1;
        }
        if d[pos] == b'#' {
            pos += d[pos..].iter().position(|&b| b == b'\n')? + 1;
            continue;
        }
        let start = pos;
        while !d.get(pos)?.is_ascii_whitespace() {
            pos += 1;
        }
        toks.push(String::from_utf8_lossy(&d[start..pos]).to_string());
    }
    let n = if toks[0] == "P6" { 3 } else { 1 };
    Some((
        toks[1].parse().ok()?,
        toks[2].parse().ok()?,
        n,
        d[pos + 1..].to_vec(),
    ))
}

fn interleaved(image: &excalibur::decode::Image, n: usize) -> Vec<u8> {
    let len = image.components[0].data.len();
    (0..len)
        .flat_map(|i| (0..n).map(move |c| (c, i)))
        .map(|(c, i)| image.components[c].data[i] as u8)
        .collect()
}

#[test]
fn ht_fixtures_decode() {
    let files = ht_files();
    if files.is_empty() {
        eprintln!("no HT fixtures; run scripts/make-fixtures.sh with ojph_compress installed");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("excalibur-ht-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let mut report = Vec::new();
    let mut failures = 0;
    for f in &files {
        let data = std::fs::read(f).unwrap();
        let doc = Document::parse(&data).unwrap();
        let image = doc
            .decode(&data)
            .unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        let n = if image.components.len() >= 3 { 3 } else { 1 };
        let ours = interleaved(&image, n);
        let reversible = (0..doc.codestream.siz.components.len())
            .all(|c| doc.codestream.coding_for(None, c as u16).reversible());
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        if reversible {
            let src = f
                .parent()
                .unwrap()
                .join(if n == 3 { "rgb.ppm" } else { "grey.pgm" });
            let (w, h, sn, pixels) = read_pnm(&src).expect("source image next to fixture");
            let exact = (w, h, sn) == (image.components[0].width, image.components[0].height, n)
                && pixels == ours;
            if !exact {
                failures += 1;
            }
            report.push(format!(
                "{} {name}: lossless {}",
                if exact { "pass" } else { "FAIL" },
                if exact { "bit-exact" } else { "differs" }
            ));
            continue;
        }
        let out = scratch.join(format!("{name}.{}", if n == 3 { "ppm" } else { "pgm" }));
        let ok = Command::new("opj_decompress")
            .arg("-i")
            .arg(f)
            .arg("-o")
            .arg(&out)
            .output()
            .is_ok_and(|o| o.status.success());
        let Some((_, _, _, reference)) = ok.then(|| read_pnm(&out)).flatten() else {
            report.push(format!("skip {name}: no opj_decompress reference"));
            continue;
        };
        let peak = ours
            .iter()
            .zip(&reference)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap_or(0);
        let ok = reference.len() == ours.len() && peak <= 1;
        if !ok {
            failures += 1;
        }
        report.push(format!(
            "{} {name}: peak {peak} against OpenJPEG",
            if ok { "pass" } else { "FAIL" }
        ));
    }
    let _ = std::fs::remove_dir_all(&scratch);
    eprintln!("{}", report.join("\n"));
    assert_eq!(failures, 0, "{failures} HT file(s) decoded wrongly");
}
