use std::path::PathBuf;
use std::process::Command;

use excalibur::Document;
use excalibur::api::{Region, View};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use excalibur::io::{self, Metadata, Raster, Samples, Scale, Tag, WriteOptions};
use excalibur::jp2::Resolution;

fn dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("io");
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn has(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool}")])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn plane(w: u32, h: u32, bits: u8, seed: u32, signed: bool) -> Component {
    let max = (1u64 << bits) - 1;
    let data = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as u64, (i / w) as u64);
            let v = (x * 2654435761 + y * 40503 * (seed as u64 + 1) + (x * y) % 97) % (max + 1);
            let v = if signed {
                v as i64 - (max as i64 + 1) / 2
            } else {
                v as i64
            };
            v as i32
        })
        .collect();
    Component {
        width: w,
        height: h,
        precision: bits,
        signed,
        data,
    }
}

fn ints(n: usize, colours: usize, alpha: bool, bits: u8, signed: bool) -> Raster {
    let (w, h) = (37, 23);
    let components = (0..n)
        .map(|c| plane(w, h, bits, c as u32, signed))
        .collect();
    Raster::new(Image { components }, colours, alpha, Samples::Int)
}

fn floats(n: usize, half: bool) -> Raster {
    let (w, h) = (29, 17);
    let components = (0..n)
        .map(|c| Component {
            width: w,
            height: h,
            precision: if half { 16 } else { 32 },
            signed: false,
            data: (0..w * h)
                .map(|i| {
                    let f = (i as f32 * 0.37 + c as f32).sin() * 4.0 - 1.0;
                    if half {
                        io::f32_to_half(f) as i32
                    } else {
                        f.to_bits() as i32
                    }
                })
                .collect(),
        })
        .collect();
    let samples = if half { Samples::Half } else { Samples::Float };
    Raster::new(Image { components }, n.min(3), n == 4, samples)
}

fn jp2_trip(r: &Raster, ext: &str, w: WriteOptions) {
    let path = format!("x.{ext}");
    let original = io::write(&path, r, w).unwrap();
    let back = io::read(&path, &original, None).unwrap();
    let mut o = Options::default();
    let image = io::prepare(&back, None, &mut o).unwrap();
    let jp2 = encode::encode_jp2(&image, &o).unwrap();
    let doc = Document::parse(&jp2).unwrap();
    let rendered = doc.render_native(&jp2).unwrap();
    let decoded = io::from_rendered(&doc, &jp2, rendered).unwrap();
    assert_eq!(decoded, back, "{ext} through JP2");
    let again = io::write(&path, &decoded, w).unwrap();
    assert!(again == original, "{ext} file content after JP2 round trip");
}

fn trip(r: &Raster, ext: &str, w: WriteOptions) -> Vec<u8> {
    let path = format!("x.{ext}");
    let bytes = io::write(&path, r, w).unwrap();
    assert_eq!(
        &io::read(&path, &bytes, None).unwrap(),
        r,
        "{ext} read back"
    );
    jp2_trip(r, ext, w);
    bytes
}

fn ffmpeg_raw(file: &PathBuf, pix: &str) -> Option<Vec<u8>> {
    if !has("ffmpeg") {
        return None;
    }
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(file)
        .args(["-f", "rawvideo", "-pix_fmt", pix, "-"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ffmpeg: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(out.stdout)
}

fn interleaved(r: &Raster, bytes: usize, le: bool) -> Vec<u8> {
    let c = &r.image.components;
    let mut out = Vec::new();
    for i in 0..c[0].data.len() {
        for comp in c {
            let v = comp.data[i] as u32;
            let b = if le { v.to_le_bytes() } else { v.to_be_bytes() };
            if le {
                out.extend_from_slice(&b[..bytes]);
            } else {
                out.extend_from_slice(&b[4 - bytes..]);
            }
        }
    }
    out
}

#[test]
fn tiff_round_trips() {
    let w = WriteOptions::default();
    let z = WriteOptions { deflate: true, ..w };
    for (r, opts) in [
        (ints(1, 1, false, 8, false), w),
        (ints(3, 3, false, 16, false), z),
        (ints(4, 3, true, 8, false), w),
        (ints(2, 1, true, 16, false), z),
        (ints(5, 3, false, 8, false), w),
        (ints(3, 1, false, 16, false), w),
        (ints(1, 1, false, 16, true), w),
        (ints(3, 3, false, 20, false), z),
    ] {
        trip(&r, "tif", opts);
    }
    trip(
        &ints(3, 3, false, 16, false),
        "tif",
        WriteOptions { bigtiff: true, ..w },
    );
    trip(&ints(3, 3, false, 8, false), "btf", z);
    for r in [floats(1, false), floats(3, false), floats(4, true)] {
        let path = "x.tif";
        let bytes = io::write(path, &r, z).unwrap();
        assert_eq!(io::read(path, &bytes, None).unwrap(), r);
    }
    jp2_trip(&floats(4, true), "tif", z);
}

#[test]
fn geotiff_tags_survive_jp2() {
    let mut r = ints(1, 1, false, 16, false);
    let doubles = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    r.geo = vec![
        Tag {
            tag: 33550,
            kind: 12,
            count: 3,
            data: doubles(&[30.0, 30.0, 0.0]),
        },
        Tag {
            tag: 33922,
            kind: 12,
            count: 6,
            data: doubles(&[0.0, 0.0, 0.0, 440720.0, 3751320.0, 0.0]),
        },
        Tag {
            tag: 34735,
            kind: 3,
            count: 16,
            data: [
                1u16, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 26711,
            ]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        },
        Tag {
            tag: 34737,
            kind: 2,
            count: 23,
            data: b"WGS 84 / UTM zone 11N|\0".to_vec(),
        },
    ];
    let bytes = trip(&r, "tif", WriteOptions::default());
    let path = dir().join("geo.tif");
    std::fs::write(&path, &bytes).unwrap();
    if has("tiffdump") {
        let out = Command::new("tiffdump").arg(&path).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        for tag in ["33550", "33922", "34735", "34737"] {
            assert!(text.contains(tag), "tiffdump lacks tag {tag}: {text}");
        }
    }
}

#[test]
fn tiff_variants_from_libtiff() {
    if !has("tiffcp") {
        return;
    }
    let d = dir();
    for (name, r) in [
        ("rgb8", ints(3, 3, false, 8, false)),
        ("rgba16", ints(4, 3, true, 16, false)),
        ("grey16", ints(1, 1, false, 16, false)),
        ("f32", floats(3, false)),
    ] {
        let src = d.join(format!("{name}.tif"));
        std::fs::write(
            &src,
            io::write("x.tif", &r, WriteOptions::default()).unwrap(),
        )
        .unwrap();
        let mut variants: Vec<Vec<&str>> = vec![
            vec!["-c", "lzw"],
            vec!["-c", "packbits"],
            vec!["-c", "zip"],
            vec!["-p", "separate"],
            vec!["-p", "separate", "-c", "lzw"],
            vec!["-t", "-w", "16", "-l", "16"],
            vec!["-t", "-w", "16", "-l", "16", "-p", "separate", "-c", "zip"],
            vec!["-8", "-c", "lzw"],
            vec!["-B"],
            vec!["-B", "-t", "-w", "16", "-l", "16", "-c", "packbits"],
            vec!["-r", "5", "-c", "zip"],
        ];
        if name == "f32" {
            variants.push(vec!["-c", "zip:3"]);
            variants.push(vec!["-c", "lzw:3", "-B"]);
        } else {
            variants.push(vec!["-c", "lzw:2"]);
            variants.push(vec!["-c", "zip:2", "-B", "-p", "separate"]);
        }
        for (k, v) in variants.iter().enumerate() {
            if v.contains(&"separate") && name != "rgb8" {
                continue;
            }
            let dst = d.join(format!("{name}-{k}.tif"));
            let st = Command::new("tiffcp")
                .args(v)
                .arg(&src)
                .arg(&dst)
                .status()
                .unwrap();
            assert!(st.success(), "tiffcp {v:?}");
            let got = io::read("x.tif", &std::fs::read(&dst).unwrap(), None).unwrap();
            assert_eq!(got, r, "{name} with tiffcp {v:?}");
        }
    }
}

#[test]
fn tiff_and_png_match_independent_readers() {
    let d = dir();
    let r = ints(3, 3, false, 8, false);
    for (ext, bytes) in [
        (
            "tif",
            io::write("x.tif", &r, WriteOptions::default()).unwrap(),
        ),
        ("png", io::png::write(&r.image).unwrap()),
    ] {
        let p = d.join(format!("check.{ext}"));
        std::fs::write(&p, bytes).unwrap();
        if has("sips") {
            let out = Command::new("sips")
                .args(["-g", "pixelWidth", "-g", "pixelHeight"])
                .arg(&p)
                .output()
                .unwrap();
            let t = String::from_utf8_lossy(&out.stdout);
            assert!(
                t.contains("pixelWidth: 37") && t.contains("pixelHeight: 23"),
                "{t}"
            );
        }
        if let Some(px) = ffmpeg_raw(&p, "rgb24") {
            assert!(px == interleaved(&r, 1, true), "ffmpeg reads our {ext}");
        }
    }
    if has("tiffinfo") {
        let p = d.join("check.tif");
        let out = Command::new("tiffinfo").arg(&p).output().unwrap();
        assert!(out.status.success());
        let t = String::from_utf8_lossy(&out.stdout);
        assert!(t.contains("Image Width: 37 Image Length: 23"), "{t}");
    }
    let r16 = ints(3, 3, false, 16, false);
    let p = d.join("check16.tif");
    std::fs::write(
        &p,
        io::write("x.tif", &r16, WriteOptions::default()).unwrap(),
    )
    .unwrap();
    if let Some(px) = ffmpeg_raw(&p, "rgb48le") {
        assert!(
            px == interleaved(&r16, 2, true),
            "ffmpeg reads our 16-bit TIFF"
        );
    }
}

#[test]
fn png_round_trips() {
    for r in [
        ints(1, 1, false, 8, false),
        ints(2, 1, true, 8, false),
        ints(3, 3, false, 16, false),
        ints(4, 3, true, 16, false),
        ints(4, 3, true, 8, false),
    ] {
        let bytes = io::png::write(&r.image).unwrap();
        let back = io::png::read(&bytes).unwrap();
        assert_eq!(back, r);
        let mut o = Options::default();
        let image = io::prepare(&back, None, &mut o).unwrap();
        let jp2 = encode::encode_jp2(&image, &o).unwrap();
        let doc = Document::parse(&jp2).unwrap();
        let out = excalibur::output::png(&doc.render(&jp2).unwrap().image).unwrap();
        assert!(out == bytes, "PNG file content after JP2 round trip");
    }
}

#[test]
fn png_palette_from_ffmpeg() {
    if !has("ffmpeg") {
        return;
    }
    let d = dir();
    let r = ints(3, 3, false, 8, false);
    let src = d.join("pal-src.png");
    std::fs::write(&src, io::png::write(&r.image).unwrap()).unwrap();
    let pal = d.join("pal.png");
    let st = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&src)
        .args(["-pix_fmt", "pal8"])
        .arg(&pal)
        .status()
        .unwrap();
    assert!(st.success());
    let got = io::png::read(&std::fs::read(&pal).unwrap()).unwrap();
    let want = ffmpeg_raw(&pal, "rgba").unwrap();
    let mut rgba = interleaved(&got, 1, true);
    if !got.alpha {
        rgba = rgba
            .chunks(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
    }
    assert!(rgba == want);
}

#[test]
fn jpeg_baseline_and_progressive() {
    if !has("cjpeg") || !has("djpeg") {
        return;
    }
    let d = dir();
    let r = ints(3, 3, false, 8, false);
    let ppm = d.join("j.ppm");
    std::fs::write(&ppm, excalibur::output::pnm(&r.image).unwrap()).unwrap();
    for (name, flags) in [("base", vec![]), ("prog", vec!["-progressive"])] {
        let jpg = d.join(format!("{name}.jpg"));
        let st = Command::new("cjpeg")
            .args(&flags)
            .args(["-quality", "90", "-outfile"])
            .arg(&jpg)
            .arg(&ppm)
            .status()
            .unwrap();
        assert!(st.success());
        let got = io::read("x.jpg", &std::fs::read(&jpg).unwrap(), None).unwrap();
        let out = Command::new("djpeg")
            .arg("-pnm")
            .arg(&jpg)
            .output()
            .unwrap();
        let reference = io::pnm::read(&out.stdout).unwrap();
        assert_eq!(got.image.components.len(), 3);
        for (a, b) in got.image.components.iter().zip(&reference.components) {
            let worst = a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).max();
            assert!(worst.unwrap() <= 3, "{name}: {worst:?}");
        }
    }
}

#[test]
fn float_scaling_is_close() {
    let r = floats(3, false);
    let mut o = Options::default();
    let image = io::prepare(&r, None, &mut o).unwrap();
    let jp2 = encode::encode_jp2(&image, &o).unwrap();
    let doc = Document::parse(&jp2).unwrap();
    let back = io::from_rendered(&doc, &jp2, doc.render_native(&jp2).unwrap()).unwrap();
    assert_eq!(back.samples, Samples::Float);
    for c in 0..3 {
        for (a, b) in r.floats(c).iter().zip(back.floats(c)) {
            assert!((a - b).abs() < 1e-3, "{a} {b}");
        }
    }
    let mut o = Options::default();
    let scale = Scale {
        min: -8.0,
        max: 8.0,
        bits: 12,
    };
    let image = io::prepare(&floats(1, true), Some(scale), &mut o).unwrap();
    assert_eq!(image.components[0].precision, 12);
}

#[test]
fn half_conversion_is_exact() {
    for h in 0..=u16::MAX {
        let f = io::half_to_f32(h);
        if f.is_nan() {
            continue;
        }
        assert_eq!(io::f32_to_half(f), h);
    }
    assert_eq!(io::f32_to_half(1.0 + 1.0 / 2048.0), 0x3C00);
    assert_eq!(io::f32_to_half(1.0 + 3.0 / 2048.0), 0x3C02);
    assert_eq!(io::f32_to_half(1e6), 0x7C00);
}

#[test]
fn yuv_round_trips() {
    let d = dir();
    for pix in [
        "yuv420p",
        "yuv422p10le",
        "yuv444p16le",
        "gray10le",
        "yuv420p10le",
    ] {
        let l = io::yuv::Layout::parse("37x23", pix, 0).unwrap();
        let planes: Vec<(u32, u32)> = match l.sub {
            None => vec![(37, 23)],
            Some((dx, dy)) => {
                let c = (37u32.div_ceil(dx as u32), 23u32.div_ceil(dy as u32));
                vec![(37, 23), c, c]
            }
        };
        let components: Vec<Component> = planes
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| plane(w, h, l.bits, i as u32, false))
            .collect();
        let mut r = Raster::new(Image { components }, 3, false, Samples::Int);
        if let Some(s) = l.sub {
            r.subsampling = vec![(1, 1), s, s];
        } else {
            r.colours = 1;
        }
        let (bytes, back) = io::yuv::write(&r).unwrap();
        assert_eq!(back.name(), pix);
        let mut two = bytes.clone();
        two.extend_from_slice(&bytes);
        let l1 = io::yuv::Layout { frame: 1, ..l };
        assert_eq!(io::read("x.yuv", &two, Some(l1)).unwrap(), r);
        let mut o = Options::default();
        let image = io::prepare(&r, None, &mut o).unwrap();
        let jp2 = encode::encode_jp2(&image, &o).unwrap();
        let doc = Document::parse(&jp2).unwrap();
        let raw = Raster::new(doc.decode(&jp2).unwrap(), 3, false, Samples::Int);
        assert!(
            io::yuv::write(&raw).unwrap().0 == bytes,
            "{pix} through JP2"
        );
        if pix == "yuv420p" {
            let p = d.join("check.yuv");
            std::fs::write(&p, &bytes).unwrap();
            if has("ffmpeg") {
                let out = Command::new("ffmpeg")
                    .args([
                        "-v", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", "37x23", "-i",
                    ])
                    .arg(&p)
                    .args(["-f", "rawvideo", "-pix_fmt", pix, "-"])
                    .output()
                    .unwrap();
                assert!(out.stdout == bytes);
            }
        }
    }
}

#[test]
fn raw_output_leaves_out_a_fourth_channel() {
    let planes = [(16, 8), (8, 4), (8, 4), (16, 8)];
    let components: Vec<Component> = planes
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| plane(w, h, 8, i as u32, false))
        .collect();
    let mut three = Raster::new(Image { components }, 3, false, Samples::Int);
    three.subsampling = vec![(1, 1), (2, 2), (2, 2)];
    let mut four = three.clone();
    three.image.components.truncate(3);
    four.subsampling.push((1, 1));
    let (bytes, l) = io::yuv::write(&four).unwrap();
    assert_eq!(l.name(), "yuv420p");
    assert!(bytes == io::yuv::write(&three).unwrap().0);
}

#[test]
fn bmp_and_pam_round_trip() {
    let w = WriteOptions::default();
    for (ext, r) in [
        ("bmp", ints(1, 1, false, 8, false)),
        ("bmp", ints(3, 3, false, 8, false)),
        ("bmp", ints(4, 3, true, 8, false)),
        ("pam", ints(1, 1, false, 8, false)),
        ("pam", ints(2, 1, true, 16, false)),
        ("pam", ints(3, 3, false, 12, false)),
        ("pam", ints(4, 3, true, 8, false)),
    ] {
        trip(&r, ext, w);
    }
}

#[test]
fn pfm_round_trips_in_both_byte_orders() {
    for n in [1, 3] {
        let r = floats(n, false);
        let le = io::write("x.pfm", &r, WriteOptions::default()).unwrap();
        assert_eq!(io::read("x.pfm", &le, None).unwrap(), r);
        let head = le.len() - 29 * 17 * n * 4;
        let mut be = le[..head].to_vec();
        be.splice(head - 5..head - 1, *b"1.00");
        be.extend(le[head..].chunks(4).flat_map(|s| [s[3], s[2], s[1], s[0]]));
        assert_eq!(io::read("x.pfm", &be, None).unwrap(), r);
    }
}

#[test]
fn bmp_variants_match_ffmpeg() {
    if !has("ffmpeg") {
        return;
    }
    let d = dir();
    let src = d.join("src.ppm");
    std::fs::write(
        &src,
        io::pnm::write(&ints(3, 3, false, 8, false).image).unwrap(),
    )
    .unwrap();
    for pix in [
        "bgr24", "bgra", "pal8", "gray", "monob", "rgb555le", "rgb565le",
    ] {
        let p = d.join(format!("{pix}.bmp"));
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"])
            .arg(&src)
            .args(["-pix_fmt", pix])
            .arg(&p)
            .output()
            .unwrap();
        assert!(out.status.success(), "{pix}");
        let r = io::read("x.bmp", &std::fs::read(&p).unwrap(), None).unwrap();
        let want = ffmpeg_raw(&p, "rgb24").unwrap();
        let c = &r.image.components;
        let got: Vec<u8> = (0..c[0].data.len())
            .flat_map(|i| {
                (0..3).map(move |k| {
                    let comp = &c[k.min(c.len() - 1)];
                    let v = comp.data[i] as u32;
                    let p = comp.precision as u32;
                    (v << (8 - p) | v.checked_shr(2 * p - 8).filter(|_| p < 8).unwrap_or(0)) as u8
                })
            })
            .collect();
        assert!(got == want, "{pix}");
    }
}

#[test]
fn bmp_rle_decodes() {
    let rle: &[u8] = &[5, 1, 0, 3, 2, 0, 1, 0, 0, 0, 0, 2, 1, 1, 3, 3, 0, 1];
    let mut f = b"BM".to_vec();
    for v in [0u32, 0, 14 + 40 + 16, 40, 8, 4] {
        f.extend(v.to_le_bytes());
    }
    f.extend(1u16.to_le_bytes());
    f.extend(8u16.to_le_bytes());
    for v in [1u32, rle.len() as u32, 2835, 2835, 4, 0] {
        f.extend(v.to_le_bytes());
    }
    f.extend([0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0]);
    f.extend(rle);
    let r = io::read("x.bmp", &f, None).unwrap();
    let rgb = [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]];
    #[rustfmt::skip]
    let index = [
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 3, 3, 3, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 2, 0, 1,
    ];
    for (k, c) in r.image.components.iter().enumerate() {
        let want: Vec<i32> = index.iter().map(|&i| rgb[i][k]).collect();
        assert_eq!(c.data, want, "channel {k}");
    }
    assert_eq!(
        r.meta.resolution.map(|r| r.per_metre().0.round()),
        Some(2835.0)
    );
}

#[test]
fn raw_layouts_round_trip() {
    for (spec, bits, signed, sampling) in [
        ("37,23,1,8,u", 8, false, vec![(1, 1)]),
        ("37,23,3,12,u,le", 12, false, vec![(1, 1); 3]),
        (
            "37,23,3,10,s,be@1x1,2x2,2x2",
            10,
            true,
            vec![(1, 1), (2, 2), (2, 2)],
        ),
        ("37,23,2,20,u@2x1", 20, false, vec![(2, 1); 2]),
        ("37,23,1,31,s,le", 31, true, vec![(1, 1)]),
    ] {
        let l = io::raw::Layout::parse(spec).unwrap();
        let components: Vec<Component> = sampling
            .iter()
            .enumerate()
            .map(|(i, &(dx, dy))| {
                plane(
                    37u32.div_ceil(dx),
                    23u32.div_ceil(dy),
                    bits,
                    i as u32,
                    signed,
                )
            })
            .collect();
        let n = components.len();
        let mut r = Raster::new(
            Image { components },
            if n >= 3 { 3 } else { 1 },
            false,
            Samples::Int,
        );
        if sampling.iter().any(|&s| s != (1, 1)) {
            r.subsampling = sampling.iter().map(|&(x, y)| (x as u8, y as u8)).collect();
        }
        let bytes = io::raw::write(&r, &l).unwrap();
        let per = (bits as usize).div_ceil(8);
        let samples: usize = r.image.components.iter().map(|c| c.data.len()).sum();
        assert_eq!(bytes.len(), samples * per, "{spec}");
        assert!(io::raw::read(&bytes, &l).unwrap() == r, "{spec}");
        assert!(io::raw::read(&bytes[1..], &l).is_err(), "{spec} short");
    }
    for bad in [
        "",
        "37,23,3,8",
        "37,23,3,8,x",
        "37,23,3,8,u,me",
        "0,23,1,8,u",
        "37,23,1,32,u",
        "37,23,1,0,u",
        "37,23,3,8,u@2x2,1x1",
        "37,23,1,8,u@0x1",
        "37,23,4000000000,8,u",
    ] {
        assert!(io::raw::Layout::parse(bad).is_err(), "{bad}");
    }
    let l = io::raw::Layout::parse("37,23,3,8,u").unwrap();
    assert!(io::raw::write(&ints(1, 1, false, 8, false), &l).is_err());
}

#[test]
fn readers_refuse_sizes_their_data_cannot_hold() {
    let mut bmp = b"BM".to_vec();
    for v in [0u32, 0, 54, 40, 60000, 60000] {
        bmp.extend(v.to_le_bytes());
    }
    bmp.extend(1u16.to_le_bytes());
    bmp.extend(24u16.to_le_bytes());
    bmp.extend([0; 24]);
    for (ext, data) in [
        ("bmp", bmp),
        (
            "pam",
            b"P7\nWIDTH 65535\nHEIGHT 65535\nDEPTH 4\nMAXVAL 65535\nENDHDR\n\0\0".to_vec(),
        ),
        (
            "pam",
            b"P7\nWIDTH 0\nHEIGHT 4\nDEPTH 1\nMAXVAL 255\nENDHDR\n".to_vec(),
        ),
        ("pfm", b"PF\n100000 100000\n-1.0\n\0\0\0\0".to_vec()),
        ("pfm", b"Pf\n2 2\n0\n\0\0\0\0".to_vec()),
    ] {
        assert!(io::read(&format!("x.{ext}"), &data, None).is_err(), "{ext}");
    }
    let l = io::raw::Layout::parse("100000,100000,3,16,u").unwrap();
    assert!(io::raw::read(&[0; 64], &l).is_err());
}

fn tagged(per_metre: (f64, f64)) -> Metadata {
    Metadata {
        icc: Some(b"not a profile the renderer knows".repeat(5)),
        resolution: Some(Resolution::from_per_metre(per_metre.0, per_metre.1)),
        xmp: Some(b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>".to_vec()),
        exif: Some(b"II*\0\x08\0\0\0\0\0\0\0\0\0".to_vec()),
        iptc: Some(vec![0x1C, 2, 5, 0, 3, b'a', b'b', b'c']),
        xml: Vec::new(),
        palette: None,
    }
}

fn through_jp2(r: &Raster) -> (Raster, Document, Vec<u8>) {
    let mut o = Options::default();
    let image = io::prepare(r, None, &mut o).unwrap();
    let jp2 = encode::encode_jp2(&image, &o).unwrap();
    let doc = Document::parse(&jp2).unwrap();
    let rendered = doc.render_native(&jp2).unwrap();
    (io::from_rendered(&doc, &jp2, rendered).unwrap(), doc, jp2)
}

#[test]
fn metadata_survives_files_and_jp2() {
    let inch = 1.0 / 0.0254;
    for (ext, mut want) in [
        ("tif", tagged((300.0 * inch, 72.0 * inch))),
        ("png", tagged((2835.0, 3780.0))),
    ] {
        if ext == "tif" {
            want.exif = None;
        } else {
            want.iptc = None;
        }
        let mut r = ints(3, 3, false, 8, false);
        r.meta = want.clone();
        let path = format!("x.{ext}");
        let bytes = io::write(&path, &r, WriteOptions::default()).unwrap();
        let back = io::read(&path, &bytes, None).unwrap();
        assert_eq!(back.meta, want, "{ext} file");
        let (out, doc, _) = through_jp2(&back);
        assert_eq!(out.meta, want, "{ext} through JP2");
        let layer = &doc.jp2.unwrap().layers[0];
        // Not a profile JP2 allows, so it goes in as any ICC profile of JPX.
        assert!(matches!(
            layer.colours[0],
            excalibur::jp2::Colour::Icc { method: 3, .. }
        ));
        assert_eq!(layer.capture, want.resolution);
    }
}

#[test]
fn a_damaged_resolution_box_is_left_out() {
    let mut r = ints(3, 3, false, 8, false);
    r.meta = tagged((2835.0, 3780.0));
    let (whole, _, mut jp2) = through_jp2(&r);
    // The box says it is two bytes shorter than what it holds.
    let res = jp2.windows(4).position(|w| w == b"res ").unwrap();
    jp2[res - 1] -= 2;
    let doc = Document::parse(&jp2).unwrap();
    assert_eq!(doc.jp2.as_ref().unwrap().layers[0].capture, None);
    let rendered = doc.render_native(&jp2).unwrap();
    let out = io::from_rendered(&doc, &jp2, rendered).unwrap();
    assert_eq!(out.meta.resolution, None);
    assert!(out.image == whole.image);
}

#[test]
fn xml_boxes_survive_jp2() {
    let mut r = ints(1, 1, false, 8, false);
    r.meta.xml = vec!["<a/>".into(), "<b>c</b>".into()];
    assert_eq!(through_jp2(&r).0.meta.xml, r.meta.xml);
}

#[test]
fn jpeg_segments_become_metadata() {
    if !has("ffmpeg") {
        return;
    }
    let d = dir();
    let src = d.join("meta.ppm");
    std::fs::write(
        &src,
        io::pnm::write(&ints(3, 3, false, 8, false).image).unwrap(),
    )
    .unwrap();
    let jpg = d.join("meta.jpg");
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&src)
        .arg(&jpg)
        .output()
        .unwrap();
    assert!(out.status.success());
    let plain = std::fs::read(&jpg).unwrap();
    let want = tagged((300.0 / 0.0254, 300.0 / 0.0254));
    let seg = |marker: u8, body: &[u8]| {
        let mut v = vec![0xFF, marker];
        v.extend((body.len() as u16 + 2).to_be_bytes());
        v.extend(body);
        v
    };
    let icc = want.icc.clone().unwrap();
    let (a, b) = icc.split_at(50);
    let mut iptc = b"Photoshop 3.0\08BIM\x04\x04\0\0".to_vec();
    iptc.extend((want.iptc.as_ref().unwrap().len() as u32).to_be_bytes());
    iptc.extend(want.iptc.as_ref().unwrap());
    let mut file = plain[..2].to_vec();
    file.extend(seg(0xE0, b"JFIF\0\x01\x02\x01\x01\x2C\x01\x2C\0\0"));
    file.extend(seg(
        0xE2,
        &[b"ICC_PROFILE\0\x02\x02".as_slice(), b].concat(),
    ));
    file.extend(seg(
        0xE2,
        &[b"ICC_PROFILE\0\x01\x02".as_slice(), a].concat(),
    ));
    file.extend(seg(
        0xE1,
        &[b"Exif\0\0".as_slice(), want.exif.as_ref().unwrap()].concat(),
    ));
    file.extend(seg(
        0xE1,
        &[
            b"http://ns.adobe.com/xap/1.0/\0".as_slice(),
            want.xmp.as_ref().unwrap(),
        ]
        .concat(),
    ));
    file.extend(seg(0xED, &iptc));
    file.extend(&plain[2..]);
    let r = io::read("x.jpg", &file, None).unwrap();
    assert_eq!(r.meta, want);
    assert_eq!(through_jp2(&r).0.meta, want);
}

#[test]
fn pnm_and_pgx_still_round_trip() {
    let r = ints(3, 3, false, 12, false);
    let bytes = io::pnm::write(&r.image).unwrap();
    assert_eq!(io::read("x.ppm", &bytes, None).unwrap(), r);
    let g = ints(1, 1, false, 12, true);
    let bytes = io::pgx::write(&g.image.components[0]);
    assert_eq!(io::read("x.pgx", &bytes, None).unwrap(), g);
}

#[test]
fn ascii_pnm_and_bitmaps_read() {
    use io::rows::RowSource;
    let grey = |w, bits, data: Vec<i32>| Component {
        width: w,
        height: data.len() as u32 / w,
        precision: bits,
        signed: false,
        data,
    };
    for (file, want) in [
        (
            &b"P1\n# c\n3 2\n1 0 1\n011"[..],
            vec![grey(3, 1, vec![0, 1, 0, 1, 0, 0])],
        ),
        (
            b"P4\n10 2\n\xa5\x40\x00\xc0",
            vec![grey(
                10,
                1,
                vec![0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            )],
        ),
        (b"P2 2 1 1023\n7 1023", vec![grey(2, 10, vec![7, 1023])]),
        (
            b"P3 1 2 255 1 2 3\n# x\n4 5 6",
            (1..4).map(|c| grey(1, 8, vec![c, c + 3])).collect(),
        ),
    ] {
        let image = io::pnm::read(file).unwrap();
        assert_eq!(image.components, want, "{:?}", &file[..2]);
        let mut rows = io::pnm::Rows::new(io::Source::from(file.to_vec())).unwrap();
        for (c, w) in want.iter().enumerate() {
            let mut v = Vec::new();
            rows.read(c, w.height, &mut v).unwrap();
            assert_eq!(v, w.data);
        }
        if file.starts_with(b"P4") {
            assert_eq!(io::pnm::write_pbm(&image).unwrap(), file);
        }
    }
    for bad in [
        &b"P1 2 1 0 2"[..],
        b"P2 2 1 9 3 10",
        b"P3 1 1 255 1 2",
        b"P4 9 2 \xff\xff\xff",
    ] {
        assert!(io::pnm::read(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn unprofiled_cmyk_renders_as_press_inks() {
    // The grey balance of a press: more cyan than magenta and yellow prints neutral.
    let inks = [
        [128, 102, 102, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 255],
        [64, 48, 48, 128],
    ];
    let plane = |k: usize| Component {
        width: 4,
        height: 1,
        precision: 8,
        signed: false,
        data: inks.iter().map(|p| p[k]).collect(),
    };
    let components = (0..4).map(plane).collect();
    let r = Raster::new(Image { components }, 4, false, Samples::Int);
    let (_, doc, jp2) = through_jp2(&r);
    assert!(format!("{:?}", doc.jp2).contains("space: 12,"));
    let rgb = doc.render(&jp2).unwrap().image.components;
    let at = |i: usize| [0, 1, 2].map(|c| rgb[c].data[i]);
    for (i, level) in [(0, 120..180), (1, 250..256), (2, 0..60), (3, 60..140)] {
        let [r, g, b] = at(i);
        assert!(level.contains(&g), "pixel {i}: {:?}", at(i));
        assert!(
            (r - g).abs() <= 6 && (g - b).abs() <= 6,
            "pixel {i}: {:?}",
            at(i)
        );
    }
}

#[test]
fn packed_and_cmyk_tiff_round_trip() {
    let packed = WriteOptions {
        packed: true,
        ..WriteOptions::default()
    };
    let deflate = WriteOptions {
        deflate: true,
        ..packed
    };
    for (n, colours, bits, o, depth) in [
        (1, 1, 1, packed, 1),
        (1, 1, 2, packed, 2),
        (3, 3, 4, deflate, 4),
        (1, 1, 10, packed, 10),
        (3, 3, 12, packed, 12),
        (2, 1, 14, deflate, 14),
        (4, 4, 8, packed, 8),
        (5, 4, 12, deflate, 12),
        (1, 1, 12, WriteOptions::default(), 16),
    ] {
        let r = ints(n, colours, false, bits, false);
        let file = io::write("x.tif", &r, o).unwrap();
        let back = io::read("x.tif", &file, None).unwrap();
        assert_eq!(back.colours, colours, "{n} {bits}");
        assert_eq!(back.image.components[0].precision, depth, "{n} {bits}");
        for (a, b) in back.image.components.iter().zip(&r.image.components) {
            assert_eq!(a.data, b.data, "{n} {bits}");
        }
        let mut rows = io::tiff::Rows::new(io::Source::from(file.clone()))
            .unwrap()
            .unwrap();
        use io::rows::RowSource;
        let mut v = Vec::new();
        rows.read(n - 1, 23, &mut v).unwrap();
        assert_eq!(v, r.image.components[n - 1].data);
        if colours == 4 {
            let (jp2, doc, _) = through_jp2(&back);
            assert_eq!(jp2.image.components.len(), n - 1);
            assert!(format!("{:?}", doc.jp2).contains("space: 12,"));
        }
    }
}

#[test]
fn colour_specifications_from_gamma_numbers_render() {
    use excalibur::jp2::{colour_space_from_name, gamma_profile, restricted_icc};
    let srgb = ([0.64, 0.33, 0.3, 0.6, 0.15, 0.06], [0.3127, 0.329]);
    let image = Image {
        components: (0..3).map(|c| plane(40, 30, 8, c, false)).collect(),
    };
    let render = |opts: &Options| {
        let jp2 = encode::encode_jp2(&image, opts).unwrap();
        let doc = Document::parse(&jp2).unwrap();
        (doc.render(&jp2).unwrap().image.components, jp2)
    };
    let (plain, _) = render(&Options::default());
    let profile = gamma_profile(2.4, 0.055, Some(srgb));
    assert!(restricted_icc(&profile) && restricted_icc(&gamma_profile(2.2, 0.0, None)));
    let (built, _) = render(&Options {
        icc: Some(profile),
        ..Options::default()
    });
    for (a, b) in plain.iter().zip(&built) {
        assert!(a.data.iter().zip(&b.data).all(|(x, y)| (x - y).abs() <= 1));
    }
    let ycc = colour_space_from_name("YCbCr(2)").unwrap();
    assert_eq!(colour_space_from_name("ycbcr2"), Some(ycc));
    assert_eq!(colour_space_from_name("ROMM-RGB"), Some(21));
    let (_, jpx) = render(&Options {
        colour_space: Some(ycc),
        ..Options::default()
    });
    assert_eq!(&jpx[20..24], b"jpx ");
}

#[test]
fn indexed_pictures_keep_their_palette() {
    let (w, h) = (6u32, 3u32);
    let colours = [[200u8, 10, 30], [0, 90, 250], [255, 255, 0]];
    let index = |x: u32, y: u32| ((x + y) % 3) as u8;
    let row = w.next_multiple_of(4);
    let mut bmp = b"BM".to_vec();
    let off = 14 + 40 + 4 * 3;
    for v in [off + row * h, 0, off] {
        bmp.extend(v.to_le_bytes());
    }
    for v in [40, w, h] {
        bmp.extend(v.to_le_bytes());
    }
    bmp.extend([1, 0, 8, 0]);
    for v in [0, row * h, 2835, 2835, 3, 0] {
        bmp.extend(v.to_le_bytes());
    }
    for [r, g, b] in colours {
        bmp.extend([b, g, r, 0]);
    }
    for y in (0..h).rev() {
        bmp.extend((0..row).map(|x| if x < w { index(x, y) } else { 0 }));
    }
    let r = io::read("x.bmp", &bmp, None).unwrap();
    let p = r.meta.palette.clone().unwrap();
    assert_eq!(p.columns.len(), 3);
    assert_eq!(p.indices.data[7], index(1, 1) as i32);
    let opts = Options {
        palette: Some((p.columns, p.bits)),
        ..Options::default()
    };
    let jp2 = encode::encode_jp2(
        &Image {
            components: vec![p.indices],
        },
        &opts,
    )
    .unwrap();
    let doc = Document::parse(&jp2).unwrap();
    assert_eq!(doc.render(&jp2).unwrap().image, r.image);
}

#[test]
fn video_and_extended_colour_spaces_render_back_to_rgb() {
    let rgb: Vec<[f64; 3]> = (0..64)
        .map(|i| {
            [
                (i * 37 % 256) as f64,
                (i * 91 % 256) as f64,
                (i * 53 % 256) as f64,
            ]
        })
        .map(|p| p.map(|v| 16.0 + v * 0.85))
        .collect();
    let image = |planes: [Vec<i32>; 3], bits: u8| Image {
        components: planes
            .into_iter()
            .map(|data| Component {
                width: 8,
                height: 8,
                precision: bits,
                signed: false,
                data,
            })
            .collect(),
    };
    let ycc = |kr: f64, kb: f64, studio: bool| {
        let f = |p: &[f64; 3]| {
            let y = kr * p[0] + (1.0 - kr - kb) * p[1] + kb * p[2];
            let (cb, cr) = (
                (p[2] - y) / (2.0 * (1.0 - kb)),
                (p[0] - y) / (2.0 * (1.0 - kr)),
            );
            match studio {
                false => [y, cb + 128.0, cr + 128.0],
                true => [
                    16.0 + y * 219.0 / 255.0,
                    128.0 + cb * 224.0 / 255.0,
                    128.0 + cr * 224.0 / 255.0,
                ],
            }
        };
        let px: Vec<[f64; 3]> = rgb.iter().map(f).collect();
        [0, 1, 2].map(|k| px.iter().map(|p| p[k].round() as i32).collect())
    };
    let linear = |v: f64| {
        let v = v / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let sc: [Vec<i32>; 3] = [0, 1, 2].map(|k| {
        rgb.iter()
            .map(|p| ((linear(p[k]) + 0.5) * 8192.0).round() as i32)
            .collect()
    });
    let es: [Vec<i32>; 3] = [0, 1, 2].map(|k| {
        rgb.iter()
            .map(|p| (p[k] / 255.0 * 510.0 + 384.0).round() as i32)
            .collect()
    });
    let ey: [Vec<i32>; 3] = {
        let px: Vec<[f64; 3]> = rgb
            .iter()
            .map(|p| {
                let y = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
                [y, (p[2] - y) / 3.544 + 128.0, (p[0] - y) / 2.804 + 128.0]
            })
            .collect();
        [0, 1, 2].map(|k| px.iter().map(|p| p[k].round() as i32).collect())
    };
    for (space, planes, bits) in [
        (1, ycc(0.2126, 0.0722, true), 8),
        (3, ycc(0.299, 0.114, false), 8),
        (4, ycc(0.299, 0.114, true), 8),
        (22, ycc(0.2126, 0.0722, true), 8),
        (23, ycc(0.299, 0.114, true), 8),
        (25, sc, 16),
        (20, es, 10),
        (24, ey, 8),
    ] {
        let opts = Options {
            colour_space: Some(space),
            mct: Some(false),
            ..Options::default()
        };
        let jp2 = encode::encode_jp2(&image(planes, bits), &opts).unwrap();
        let doc = Document::parse(&jp2).unwrap();
        let out = doc.render(&jp2).unwrap();
        assert!(out.warnings.is_empty(), "{space}: {:?}", out.warnings);
        let c = &out.image.components;
        let top = ((1u32 << c[0].precision) - 1) as f64 / 255.0;
        for (i, p) in rgb.iter().enumerate() {
            for k in 0..3 {
                let got = c[k].data[i] as f64 / top;
                assert!(
                    (got - p[k]).abs() <= 2.5,
                    "space {space} pixel {i}: {got} for {}",
                    p[k]
                );
            }
        }
    }
}

#[test]
fn ciejab_neutral_axis_renders_grey_up_to_white() {
    let plane = |data: Vec<i32>| Component {
        width: 8,
        height: 8,
        precision: 8,
        signed: false,
        data,
    };
    let image = Image {
        components: vec![
            plane((0..64).map(|i| i * 255 / 63).collect()),
            plane(vec![128; 64]),
            plane(vec![128; 64]),
        ],
    };
    let opts = Options {
        colour_space: Some(19),
        mct: Some(false),
        ..Options::default()
    };
    let jp2 = encode::encode_jp2(&image, &opts).unwrap();
    let out = Document::parse(&jp2).unwrap().render(&jp2).unwrap();
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    let c = &out.image.components;
    for i in 0..64 {
        let [r, g, b] = [0, 1, 2].map(|k| c[k].data[i]);
        assert!((r - g).abs() <= 1 && (g - b).abs() <= 1, "{i}: {r} {g} {b}");
        assert!(i == 0 || g >= c[1].data[i - 1], "{i}: {g}");
    }
    assert_eq!([0, 1, 2].map(|k| c[k].data[63]), [255; 3]);
    assert_eq!([0, 1, 2].map(|k| c[k].data[0]), [0; 3]);
}

#[test]
fn floats_keep_their_bit_patterns_in_any_float_format() {
    let values: Vec<f32> = (0..96)
        .map(|i| match i % 6 {
            0 => (i as f32 * 0.37).sin() * 1e3,
            1 => -1.0 / (i as f32 + 1.0),
            2 => 1e-40 * i as f32,
            3 => f32::INFINITY,
            4 => -0.0,
            _ => 2.5e30,
        })
        .collect();
    for v in &values {
        assert_eq!(io::float_pattern(*v, 32, 8), v.to_bits(), "{v}");
        assert_eq!(
            io::float_pattern(*v, 16, 5),
            io::f32_to_half(*v) as u32,
            "{v}"
        );
    }
    for (bits, e) in [(24u8, 8u8), (16, 3), (20, 6)] {
        let pattern = |v: f32| io::float_pattern(v, bits as u32, e as u32);
        let c = Component {
            width: 12,
            height: 8,
            precision: 32,
            signed: false,
            data: values.iter().map(|v| v.to_bits() as i32).collect(),
        };
        let r = Raster::new(
            Image {
                components: vec![c],
            },
            1,
            false,
            Samples::Float,
        );
        let mut o = Options {
            float_format: Some((bits, e)),
            ..Options::default()
        };
        let image = io::prepare(&r, None, &mut o).unwrap();
        let jp2 = encode::encode_jp2(&image, &o).unwrap();
        let doc = Document::parse(&jp2).unwrap();
        let back = io::from_rendered(&doc, &jp2, doc.render_native(&jp2).unwrap()).unwrap();
        assert_eq!(back.samples, Samples::Float);
        let got: Vec<u32> = back.floats(0).iter().map(|f| pattern(*f)).collect();
        let want: Vec<u32> = values.iter().map(|v| pattern(*v)).collect();
        assert_eq!(got, want, "{bits},{e}");
    }
}

#[test]
fn a_layer_per_component_shows_each_component() {
    let image = Image {
        components: (0..3).map(|c| plane(20, 10, 8, c + 3, false)).collect(),
    };
    let opts = Options {
        layer_per_component: true,
        ..Options::default()
    };
    let jpx = encode::encode_jp2(&image, &opts).unwrap();
    assert_eq!(&jpx[20..24], b"jpx ");
    for (k, c) in image.components.iter().enumerate() {
        let doc = Document::parse_layer(&jpx, k + 1).unwrap();
        let shown = doc.render(&jpx).unwrap().image.components;
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0].data, c.data, "layer {}", k + 1);
    }
    let whole = Document::parse(&jpx).unwrap();
    assert_eq!(whole.render(&jpx).unwrap().image.components.len(), 3);
}

#[test]
fn authored_metadata_reads_back() {
    use excalibur::jp2::{self, Meta, RegionDesc};
    let region = RegionDesc {
        coded: false,
        kind: 1,
        priority: 9,
        x: 5,
        y: 6,
        width: 7,
        height: 8,
    };
    let mut boxes = jp2::association_box(&[jp2::regions_box(&[region]), jp2::label_box("eye")]);
    boxes.extend(jp2::association_box(&[
        jp2::numbers_box(&[2 << 24 | 1]),
        jp2::label_box("one"),
    ]));
    boxes.extend(jp2::xml_box("<a/>"));
    let opts = Options {
        boxes,
        ..Options::default()
    };
    let image = Image {
        components: vec![plane(8, 8, 8, 1, false)],
    };
    let file = encode::encode_jp2(&image, &opts).unwrap();
    let meta = Document::parse(&file).unwrap().jp2.unwrap().metadata;
    assert_eq!(
        meta,
        [
            Meta::Association(vec![Meta::Regions(vec![region]), Meta::Label("eye".into())]),
            Meta::Association(vec![
                Meta::Numbers(vec![2 << 24 | 1]),
                Meta::Label("one".into())
            ]),
            Meta::Xml("<a/>".into()),
        ]
    );
}

fn many_packet_tiles() -> Vec<u8> {
    let image = Image {
        components: vec![plane(1024, 1024, 8, 3, false)],
    };
    let opts = Options {
        tile_size: Some((512, 512)),
        precincts: vec![(4, 4)],
        layers: (1..=16)
            .map(|n| encode::Layer::Fraction(n as f64 / 16.0))
            .collect(),
        plt: true,
        ..Options::default()
    };
    encode::encode(&image, &opts).unwrap()
}

fn parse_mapped(bytes: &[u8], name: &str) -> excalibur::Codestream {
    let path = dir().join(name);
    std::fs::write(&path, bytes).unwrap();
    let source = io::Source::open(&path).unwrap();
    Document::parse(&source).unwrap().codestream
}

#[test]
fn a_mapped_codestream_parses_as_its_bytes() {
    let bytes = many_packet_tiles();
    let cs = Document::parse(&bytes).unwrap().codestream;
    let plt_bytes: usize = cs.tile_parts[0].plt.iter().map(|(_, r)| r.len()).sum();
    assert!(
        plt_bytes > 8192,
        "tile-part header of {plt_bytes} PLT bytes"
    );
    assert_eq!(cs.tile_parts.len(), 4);
    assert_eq!(parse_mapped(&bytes, "mapped.j2c"), cs);
}

#[test]
fn a_damaged_mapped_codestream_parses_as_its_bytes() {
    let mut bytes = many_packet_tiles();
    let cs = Document::parse(&bytes).unwrap().codestream;
    let second = cs.tile_parts[1].offset;
    bytes[second + 2..second + 4].copy_from_slice(&[0, 7]);
    let damaged = Document::parse(&bytes).unwrap().codestream;
    assert!(!damaged.warnings.is_empty());
    assert_eq!(parse_mapped(&bytes, "damaged.j2c"), damaged);
}

fn tile_zero_view() -> View {
    View {
        reduce: 0,
        layers: None,
        region: Some(Region {
            x: 10,
            y: 20,
            width: 100,
            height: 50,
        }),
    }
}

#[test]
fn a_view_walks_only_the_tile_parts_it_needs() {
    let bytes = many_packet_tiles();
    let path = dir().join("walk.j2c");
    std::fs::write(&path, &bytes).unwrap();
    let source = io::Source::open(&path).unwrap();
    let view = tile_zero_view();
    let mut lazy = Document::parse_main_header(&source).unwrap();
    lazy.walk_view(&source, &view).unwrap();
    assert_eq!(lazy.codestream.tile_parts.len(), 1);
    let eager = Document::parse(&bytes).unwrap();
    assert_eq!(
        lazy.decode_view(&source, &view).unwrap().components[0].data,
        eager.decode_view(&bytes, &view).unwrap().components[0].data
    );
}

fn small_tiles(options: Options) -> Vec<u8> {
    let image = Image {
        components: vec![plane(1024, 768, 8, 5, false)],
    };
    let options = Options {
        tile_size: Some((256, 256)),
        tlm: true,
        ..options
    };
    encode::encode(&image, &options).unwrap()
}

#[test]
fn a_mapped_file_decodes_at_every_size_as_its_bytes() {
    let noise = Component {
        data: (0..1024 * 1024u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as i32)
            .collect(),
        ..plane(1024, 1024, 8, 5, false)
    };
    let image = Image {
        components: vec![noise],
    };
    let by_position = Options {
        progression: excalibur::codestream::Progression::Pcrl,
        ..Options::default()
    };
    let with_packet_lengths = Options {
        plt: true,
        ..Options::default()
    };
    let cases = [
        ("default", Options::default()),
        ("position", by_position),
        ("lengths", with_packet_lengths),
    ];
    for (name, options) in cases {
        let options = Options {
            tile_size: Some((512, 512)),
            ..options
        };
        let bytes = encode::encode(&image, &options).unwrap();
        let doc = Document::parse(&bytes).unwrap();
        let part_bytes = doc.codestream.tile_parts[0].data.len();
        assert!(part_bytes > 128 << 10, "{name}: {part_bytes} bytes");
        let path = dir().join(format!("sizes-{name}.j2c"));
        std::fs::write(&path, &bytes).unwrap();
        let source = io::Source::open(&path).unwrap();
        let doc = Document::parse(&source).unwrap();
        for reduce in [4, 3, 2, 1, 0] {
            let view = View {
                reduce,
                ..View::default()
            };
            assert!(
                doc.decode_view(&source, &view).unwrap() == doc.decode_view(&bytes, &view).unwrap(),
                "{name} {reduce}"
            );
        }
    }
}

fn view_of_tile(doc: &Document, tile: u32) -> View {
    View {
        region: Some(doc.tile_region(tile).unwrap()),
        ..View::default()
    }
}

#[test]
fn a_view_seeks_to_its_tiles_with_tlm() {
    let split_parts = Options {
        tile_part_bytes: Some(2000),
        interleave: true,
        ..Options::default()
    };
    for (options, name) in [
        (Options::default(), "seek.j2c"),
        (split_parts, "seek_parts.j2c"),
    ] {
        let bytes = small_tiles(options);
        let path = dir().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let source = io::Source::open(&path).unwrap();
        let eager = Document::parse(&bytes).unwrap();
        let mut lazy = Document::parse_main_header(&source).unwrap();
        let mut walked = 0;
        for tile in [11, 2] {
            let view = view_of_tile(&eager, tile);
            lazy.walk_view(&source, &view).unwrap();
            walked += eager.codestream.parts(tile).count();
            assert_eq!(lazy.codestream.tile_parts.len(), walked, "{name}");
            assert!(lazy.codestream.parts(tile).eq(eager.codestream.parts(tile)));
            assert_eq!(
                lazy.decode_view(&source, &view).unwrap().components[0].data,
                eager.decode_view(&bytes, &view).unwrap().components[0].data
            );
        }
        lazy.walk_view(&source, &View::default()).unwrap();
        assert_eq!(lazy.codestream, eager.codestream);
    }
}

#[test]
fn a_view_of_a_file_with_wrong_tlm_lengths_decodes() {
    let bytes = small_tiles(Options::default());
    let eager = Document::parse(&bytes).unwrap();
    let mut lazy = Document::parse_main_header(&bytes).unwrap();
    let first = view_of_tile(&eager, 0);
    lazy.walk_view(&bytes, &first).unwrap();
    let entries = &mut lazy.codestream.tlm[0].1;
    entries[4].length += 1;
    entries[5].length -= 1;
    let sixth = view_of_tile(&eager, 5);
    lazy.walk_view(&bytes, &sixth).unwrap();
    assert_eq!(lazy.codestream.warnings.len(), 1);
    for view in [first, sixth] {
        assert_eq!(
            lazy.decode_view(&bytes, &view).unwrap().components[0].data,
            eager.decode_view(&bytes, &view).unwrap().components[0].data
        );
    }
}

#[test]
fn a_view_past_the_walk_fails() {
    let bytes = many_packet_tiles();
    let lazy = Document::parse_main_header(&bytes).unwrap();
    assert!(lazy.decode_view(&bytes, &tile_zero_view()).is_err());
}

#[test]
fn a_view_of_a_huge_tile_grid_walks() {
    let mut bytes = many_packet_tiles();
    let (size, tile_size) = (8..16, 24..32);
    bytes[size].copy_from_slice(&[i32::MAX.to_be_bytes(); 2].concat());
    bytes[tile_size].copy_from_slice(&[1u32.to_be_bytes(); 2].concat());
    let mut lazy = Document::parse_main_header(&bytes).unwrap();
    lazy.walk_view(&bytes, &tile_zero_view()).unwrap();
}

fn region_views(width: u32, height: u32) -> Vec<View> {
    let rects = [
        (0, 0, width.div_ceil(3), height.div_ceil(3)),
        (width / 4, height / 3, width / 2 + 1, height / 3 + 1),
        (
            width * 2 / 3,
            height / 2,
            width - width * 2 / 3,
            height - height / 2,
        ),
    ];
    let mut views = Vec::new();
    for reduce in [0, 1] {
        for (x, y, w, h) in rects {
            if w > 0 && h > 0 {
                views.push(View {
                    reduce,
                    layers: None,
                    region: Some(Region {
                        x,
                        y,
                        width: w,
                        height: h,
                    }),
                });
            }
        }
    }
    views
}

fn fetched_views_match_bytes(bytes: &[u8], name: &str) {
    let path = dir().join(name);
    std::fs::write(&path, bytes).unwrap();
    let source = io::Source::open(&path).unwrap();
    let Ok(eager) = Document::parse(bytes) else {
        return;
    };
    let s = &eager.codestream.siz;
    for view in region_views(s.width - s.x0, s.height - s.y0) {
        let expected = eager.decode_view(bytes, &view);
        let mut lazy = Document::parse_main_header(&source).unwrap();
        lazy.walk_view(&source, &view).unwrap();
        let fetched = lazy.decode_view(&source, &view);
        match (expected, fetched) {
            (Ok(a), Ok(b)) => {
                for (c, (a, b)) in a.components.iter().zip(&b.components).enumerate() {
                    assert!(a.data == b.data, "{name} {view:?} component {c}");
                }
            }
            (Err(_), Err(_)) => {}
            (a, b) => panic!(
                "{name} {view:?}: bytes {:?}, fetched {:?}",
                a.is_ok(),
                b.is_ok()
            ),
        }
    }
}

#[test]
fn fetched_region_decodes_match_decodes_from_bytes() {
    fetched_views_match_bytes(&many_packet_tiles(), "fetch_plt.j2c");
    let image = Image {
        components: vec![plane(1024, 768, 8, 5, false)],
    };
    let no_plt = Options {
        tile_size: Some((256, 256)),
        layers: vec![encode::Layer::Fraction(0.5), encode::Layer::Fraction(1.0)],
        ..Options::default()
    };
    fetched_views_match_bytes(
        &encode::encode(&image, &no_plt).unwrap(),
        "fetch_no_plt.j2c",
    );
    let parts = Options {
        tile_size: Some((256, 256)),
        plt: true,
        tile_parts: Some(encode::TilePartSplit::Resolution),
        ..Options::default()
    };
    fetched_views_match_bytes(&encode::encode(&image, &parts).unwrap(), "fetch_parts.j2c");
    let tlm = small_tiles(Options::default());
    fetched_views_match_bytes(&tlm[..tlm.len() * 2 / 3], "fetch_tlm_cut.j2c");
    let packed = Options {
        packed: Some(encode::Packed::Main),
        ..Options::default()
    };
    fetched_views_match_bytes(&small_tiles(packed), "fetch_tlm_ppm.j2c");
    let plm = Options {
        plm: true,
        precincts: vec![(7, 7)],
        ..Options::default()
    };
    fetched_views_match_bytes(&small_tiles(plm), "fetch_tlm_plm.j2c");
    let conformance = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance");
    let mut files = 0;
    for entry in walk(&conformance) {
        let name = entry.file_name().unwrap().to_string_lossy().to_string();
        let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "j2k" | "j2c" | "jp2" | "jph" | "jhc") {
            continue;
        }
        fetched_views_match_bytes(&std::fs::read(&entry).unwrap(), &format!("fetch_{name}"));
        files += 1;
    }
    assert!(
        files > 0,
        "no conformance files; run scripts/fetch-conformance.sh"
    );
}

fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        match path.is_dir() {
            true => out.extend(walk(&path)),
            false => out.push(path),
        }
    }
    out
}
