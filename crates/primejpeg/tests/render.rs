use std::path::{Path, PathBuf};
use std::process::Command;

use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Options};
use primejpeg::{Document, Rendered, Space};

const PEAK_LIMIT: f64 = 3.0;
const MSE_LIMIT: f64 = 1.0;

const FILES: [(&str, &str); 13] = [
    ("file1", "jp2_1.tif"),
    ("file2", "jp2_2.tif"),
    ("file3", "jp2_3.tif"),
    ("file4", "jp2_4.tif"),
    ("file5", "jp2_5.tif"),
    ("file6", "jp2_6.tif"),
    ("file7", "jp2_7.tif"),
    ("file8", "jp2_8.tif"),
    ("file9", "jp2_9.tif"),
    ("subsampling_1", "subsampling_1.ppm"),
    ("subsampling_2", "subsampling_2.ppm"),
    ("zoo1", "zoo1.ppm"),
    ("zoo2", "zoo2.ppm"),
];

struct Raster {
    width: u32,
    height: u32,
    channels: usize,
    max: f64,
    samples: Vec<u32>,
}

fn dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance")
        .join(sub)
        .join("conformance")
}

fn read_pnm(data: &[u8]) -> Option<Raster> {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while data.get(i)?.is_ascii_whitespace() {
            i += 1;
        }
        if data[i] == b'#' {
            while *data.get(i)? != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while !data.get(i)?.is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8_lossy(&data[start..i]).to_string());
    }
    let body = &data[i + 1..];
    let channels = match fields[0].as_str() {
        "P5" => 1,
        "P6" => 3,
        _ => return None,
    };
    let (width, height, max): (u32, u32, u32) = (
        fields[1].parse().ok()?,
        fields[2].parse().ok()?,
        fields[3].parse().ok()?,
    );
    let n = (width * height) as usize * channels;
    let samples = if max > 255 {
        body.as_chunks::<2>()
            .0
            .iter()
            .take(n)
            .map(|c| u16::from_be_bytes([c[0], c[1]]) as u32)
            .collect()
    } else {
        body.iter().take(n).map(|&b| b as u32).collect()
    };
    Some(Raster {
        width,
        height,
        channels,
        max: max as f64,
        samples,
    })
}

fn lzw(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut table: Vec<Vec<u8>> = Vec::new();
    let reset = |t: &mut Vec<Vec<u8>>| {
        t.clear();
        t.extend((0..256).map(|i| vec![i as u8]));
        t.push(Vec::new());
        t.push(Vec::new());
    };
    reset(&mut table);
    let (mut bitpos, mut width) = (0usize, 9usize);
    let mut prev: Option<Vec<u8>> = None;
    while bitpos + width <= input.len() * 8 {
        let mut code = 0usize;
        for k in 0..width {
            let b = bitpos + k;
            code = (code << 1) | ((input[b / 8] >> (7 - b % 8)) & 1) as usize;
        }
        bitpos += width;
        if code == 256 {
            reset(&mut table);
            width = 9;
            prev = None;
            continue;
        }
        if code == 257 {
            break;
        }
        let entry = match (table.get(code), &prev) {
            (Some(e), _) => e.clone(),
            (None, Some(p)) => {
                let mut e = p.clone();
                e.push(p[0]);
                e
            }
            (None, None) => break,
        };
        out.extend_from_slice(&entry);
        if let Some(mut p) = prev.take() {
            p.push(entry[0]);
            table.push(p);
        }
        prev = Some(entry);
        width = match table.len() + 1 {
            n if n >= 2048 => 12,
            n if n >= 1024 => 11,
            n if n >= 512 => 10,
            _ => 9,
        };
    }
    out
}

fn read_tiff(data: &[u8]) -> Option<Raster> {
    let be = data.get(0..2)? == b"MM";
    let u16_at = |o: usize| -> Option<u32> {
        let b = data.get(o..o + 2)?;
        Some(if be {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        } as u32)
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b = data.get(o..o + 4)?;
        Some(if be {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let ifd = u32_at(4)? as usize;
    let mut tags = std::collections::HashMap::new();
    for e in 0..u16_at(ifd)? as usize {
        let at = ifd + 2 + 12 * e;
        let (tag, kind, count) = (u16_at(at)?, u16_at(at + 2)?, u32_at(at + 4)? as usize);
        if kind != 3 && kind != 4 {
            continue;
        }
        let size = if kind == 3 { 2 } else { 4 };
        let base = if size * count <= 4 {
            at + 8
        } else {
            u32_at(at + 8)? as usize
        };
        let values: Vec<u32> = (0..count)
            .map(|i| {
                if kind == 3 {
                    u16_at(base + 2 * i)
                } else {
                    u32_at(base + 4 * i)
                }
            })
            .collect::<Option<_>>()?;
        tags.insert(tag, values);
    }
    let get = |t: u32| tags.get(&t).and_then(|v| v.first().copied());
    let (width, height) = (get(256)?, get(257)?);
    let channels = get(277).unwrap_or(1) as usize;
    let mut raw = Vec::new();
    for (&off, &len) in tags.get(&273)?.iter().zip(tags.get(&279)?) {
        let strip = data.get(off as usize..(off + len) as usize)?;
        raw.extend(if get(259) == Some(5) {
            lzw(strip)
        } else {
            strip.to_vec()
        });
    }
    if get(317) == Some(2) {
        let row = width as usize * channels;
        for r in raw.chunks_mut(row) {
            for i in channels..r.len() {
                r[i] = r[i].wrapping_add(r[i - channels]);
            }
        }
    }
    raw.truncate((width * height) as usize * channels);
    Some(Raster {
        width,
        height,
        channels,
        max: 255.0,
        samples: raw.into_iter().map(u32::from).collect(),
    })
}

fn read_reference(path: &Path) -> Option<Raster> {
    let data = std::fs::read(path).ok()?;
    if path.extension()? == "tif" {
        read_tiff(&data)
    } else {
        read_pnm(&data)
    }
}

fn compare(ours: &Rendered, theirs: &Raster) -> Result<(f64, f64), String> {
    if (ours.width, ours.height) != (theirs.width, theirs.height) {
        return Err(format!(
            "size {}x{} vs {}x{}",
            ours.width, ours.height, theirs.width, theirs.height
        ));
    }
    let n = (ours.width * ours.height) as usize;
    let comps = &ours.image.components[..ours.colour_channels];
    let mut peak = 0f64;
    let mut sq = 0f64;
    for k in 0..theirs.channels {
        let c = &comps[k.min(comps.len() - 1)];
        let m = ((1u64 << c.precision) - 1) as f64;
        for i in 0..n {
            let a = c.data[i] as f64 * 255.0 / m;
            let b = theirs.samples[i * theirs.channels + k] as f64 * 255.0 / theirs.max;
            let d = (a.round() - b.round()).abs();
            peak = peak.max(d);
            sq += d * d;
        }
    }
    Ok((peak, sq / (n * theirs.channels) as f64))
}

fn render(name: &str, precise: bool) -> Rendered {
    let data = std::fs::read(dir("input").join(format!("{name}.jp2"))).unwrap();
    let mut doc = Document::parse(&data).unwrap();
    doc.codestream.precise = precise;
    doc.render(&data).unwrap()
}

#[test]
fn jp2_files_render_like_the_reference_images() {
    if !dir("input").join("file1.jp2").exists() {
        eprintln!("no conformance files; run scripts/fetch-conformance.sh");
        return;
    }
    let mut failures = Vec::new();
    for (name, reference) in FILES {
        let ours = render(name, false);
        let theirs = read_reference(&dir("baseline").join(reference))
            .unwrap_or_else(|| panic!("cannot read {reference}"));
        match compare(&ours, &theirs) {
            Ok((peak, mse)) => {
                eprintln!("{name}: {:?}, peak {peak}, mse {mse:.3}", ours.space);
                if peak > PEAK_LIMIT || mse > MSE_LIMIT {
                    failures.push(format!("{name}: peak {peak}, mse {mse:.3}"));
                }
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn jp2_files_render_like_openjpeg() {
    if !dir("input").join("file1.jp2").exists() {
        return;
    }
    let out_dir = std::env::temp_dir().join(format!("primejpeg-render-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let mut checked = 0;
    let mut failures = Vec::new();
    for (name, _) in FILES {
        let ours = render(name, true);
        let ext = if ours.colour_channels == 1 {
            "pgm"
        } else {
            "ppm"
        };
        let out = out_dir.join(format!("{name}.{ext}"));
        let ok = Command::new("opj_decompress")
            .arg("-i")
            .arg(dir("input").join(format!("{name}.jp2")))
            .arg("-o")
            .arg(&out)
            .output()
            .is_ok_and(|o| o.status.success());
        let Some(theirs) = ok.then(|| std::fs::read(&out).ok()).flatten() else {
            continue;
        };
        let theirs = read_pnm(&theirs).unwrap();
        match compare(&ours, &theirs) {
            Ok((peak, mse)) if peak <= PEAK_LIMIT && mse <= MSE_LIMIT => checked += 1,
            Ok((peak, mse)) => failures.push(format!("{name}: peak {peak}, mse {mse:.3}")),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    let _ = std::fs::remove_dir_all(&out_dir);
    eprintln!("{checked} files match opj_decompress");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn palette_and_channel_definitions_are_applied() {
    if !dir("input").join("file9.jp2").exists() {
        return;
    }
    let r = render("file9", false);
    assert_eq!((r.space.clone(), r.colour_channels), (Space::Srgb, 3));
    let r = render("file2", false);
    assert_eq!(r.space, Space::Srgb);
}

fn grey_alpha() -> Vec<u8> {
    let plane = |seed: i32| Component {
        width: 16,
        height: 8,
        precision: 8,
        signed: false,
        data: (0..128).map(|i| i * seed % 256).collect(),
    };
    let image = Image {
        components: vec![plane(3), plane(7)],
    };
    let opts = Options {
        alpha: true,
        ..Options::default()
    };
    encode::encode_jp2(&image, &opts).unwrap()
}

#[test]
fn trailing_bytes_and_a_cut_short_codestream_box_still_open() {
    let file = grey_alpha();
    let expected = Document::parse(&file).unwrap().render(&file).unwrap();
    for pad in [1, 7] {
        let mut padded = file.clone();
        padded.resize(file.len() + pad, 0);
        let doc = Document::parse(&padded).unwrap();
        assert_eq!(doc.render(&padded).unwrap(), expected, "{pad} bytes");
    }
    let cut = &file[..file.len() - 1];
    assert!(Document::parse(cut).unwrap().render(cut).is_ok());
}

#[test]
fn grey_colour_channel_falls_back_when_its_association_is_wrong() {
    let file = grey_alpha();
    let asoc = file.windows(4).position(|w| w == b"cdef").unwrap() + 11;
    let expected = Document::parse(&file).unwrap().render(&file).unwrap();
    for (v, ok) in [(0, true), (1, true), (2, true)] {
        let mut f = file.clone();
        f[asoc] = v;
        let got = Document::parse(&f).unwrap().render(&f).ok();
        assert_eq!(got.as_ref(), ok.then_some(&expected), "association {v}");
    }
}
