use std::path::{Path, PathBuf};
use std::process::Command;

use primejpeg::Document;
use primejpeg::codestream::{BlockStyle, Progression};
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Layer, Options, TilePartSplit, input};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("primejpeg-encode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn plane(w: u32, h: u32, precision: u8, signed: bool, seed: u32) -> Component {
    let max = (1i64 << precision) - 1;
    let mid = 1i64 << (precision - 1);
    let data = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let s = ((x as f64 + seed as f64) / 7.0).sin() * ((y as f64) / 5.0).cos();
                let noise = ((x * 31 + y * 17 + seed * 13) % 23) as i64 - 11;
                let v = (mid as f64 + s * mid as f64 * 0.8) as i64 + noise * (max / 255).max(1);
                let v = v.clamp(0, max);
                (if signed { v - mid } else { v }) as i32
            })
        })
        .collect();
    Component {
        width: w,
        height: h,
        precision,
        signed,
        data,
    }
}

fn decode(bytes: &[u8]) -> Image {
    let doc = Document::parse(bytes).unwrap();
    doc.decode(bytes).unwrap()
}

fn variants() -> Vec<(&'static str, Options)> {
    let base = Options::default();
    let with = |f: &dyn Fn(&mut Options)| {
        let mut o = base.clone();
        f(&mut o);
        o
    };
    vec![
        ("default", base.clone()),
        (
            "rlcp precincts sop eph",
            with(&|o| {
                o.progression = Progression::Rlcp;
                o.precincts = vec![(5, 5), (4, 4)];
                o.sop = true;
                o.eph = true;
            }),
        ),
        (
            "rpcl tiles offsets",
            with(&|o| {
                o.progression = Progression::Rpcl;
                o.tile_size = Some((40, 24));
                o.tile_origin = (2, 1);
                o.origin = (5, 3);
                o.levels = 3;
            }),
        ),
        (
            "pcrl all modes",
            with(&|o| {
                o.progression = Progression::Pcrl;
                o.modes = BlockStyle(0x3F);
                o.block = (4, 5);
            }),
        ),
        (
            "cprl tile-parts tlm plt",
            with(&|o| {
                o.progression = Progression::Cprl;
                o.tile_size = Some((32, 32));
                o.tile_parts = Some(TilePartSplit::Resolution);
                o.tlm = true;
                o.plt = true;
            }),
        ),
        (
            "layers bypass",
            with(&|o| {
                o.layers = vec![Layer::Fraction(0.25), Layer::Fraction(0.5), Layer::All];
                o.modes = BlockStyle(0x01);
                o.tile_parts = Some(TilePartSplit::Layer);
            }),
        ),
        (
            "deep levels small blocks",
            with(&|o| {
                o.levels = 9;
                o.block = (2, 3);
                o.modes = BlockStyle(0x04 | 0x08);
            }),
        ),
        (
            "no wavelet",
            with(&|o| {
                o.levels = 0;
                o.comment = Some("PrimeJPEG test".into());
            }),
        ),
    ]
}

fn images() -> Vec<(&'static str, Image)> {
    vec![
        (
            "grey 8",
            Image {
                components: vec![plane(77, 53, 8, false, 1)],
            },
        ),
        (
            "rgb 8",
            Image {
                components: (0..3).map(|c| plane(77, 53, 8, false, c * 5)).collect(),
            },
        ),
        (
            "grey 16",
            Image {
                components: vec![plane(45, 38, 16, false, 2)],
            },
        ),
        (
            "signed 12 pair",
            Image {
                components: vec![plane(45, 38, 12, true, 3), plane(45, 38, 10, false, 4)],
            },
        ),
    ]
}

#[test]
fn lossless_round_trips_with_primejpeg() {
    for (iname, image) in images() {
        for (vname, opts) in variants() {
            let mut opts = opts;
            if opts.origin != (0, 0) || opts.tile_size.is_some() {
                let w = image.components[0].width;
                let h = image.components[0].height;
                opts.tile_size = opts.tile_size.map(|(tw, th)| (tw.min(w), th.min(h)));
            }
            let bytes =
                encode::encode(&image, &opts).unwrap_or_else(|e| panic!("{iname} / {vname}: {e}"));
            assert_eq!(decode(&bytes), image, "{iname} / {vname}");
        }
    }
}

#[test]
fn rows_encode_like_whole_images() {
    use primejpeg::io::{Samples, rows::Loaded};
    let lossy = Options {
        reversible: false,
        ..Options::default()
    };
    let rated = Options {
        layers: vec![Layer::Bytes(900)],
        ..lossy.clone()
    };
    let strips = Options {
        tile_size: Some((1000, 20)),
        ..Options::default()
    };
    let ht = Options {
        modes: BlockStyle(0x40),
        repeatable: true,
        ..rated.clone()
    };
    let ratio = Options {
        layers: vec![Layer::Ratio(20.0)],
        ..lossy.clone()
    };
    let kept = Options {
        keep_strips: true,
        ..rated.clone()
    };
    let ht_kept = Options {
        keep_strips: true,
        ..ht.clone()
    };
    let extra = [
        ("lossy", lossy),
        ("rated", rated),
        ("rated, kept", kept),
        ("ht rated", ht),
        ("ht rated, kept", ht_kept),
        ("ratio", ratio),
        ("strips", strips),
    ];
    for (iname, image) in images() {
        for (vname, opts) in variants().into_iter().chain(extra.clone()) {
            let whole = encode::encode(&image, &opts);
            let mut src = Loaded::new(image.clone(), Samples::Int);
            let rows = encode::encode_rows(&mut src, &opts);
            match (whole, rows) {
                (Ok(a), Ok(b)) => {
                    assert!(a == b, "{iname} / {vname}");
                    let mut src = Loaded::new(image.clone(), Samples::Int);
                    let mut file = Vec::new();
                    encode::encode_rows_to(&mut src, &opts, Some(&image), &mut file).unwrap();
                    let jp2 = encode::wrap_jp2(&image, &a, &opts).unwrap();
                    assert!(file == jp2, "{iname} / {vname} jp2");
                }
                (a, b) => assert_eq!(a.is_err(), b.is_err(), "{iname} / {vname}"),
            }
        }
    }
}

#[test]
fn step_and_weight_controls_shape_the_steps() {
    use encode::{BandWeight, QualityModel, WeightPreset};
    let image = rgb(64, 48);
    let lossy = Options {
        reversible: false,
        quality: Some(60.0),
        ..Options::default()
    };
    let steps = |o: &Options| -> (Vec<(u8, u16)>, usize) {
        let bytes = encode::encode(&image, o).unwrap();
        assert!(psnr(&image, &decode(&bytes)) > 25.0);
        let cs = primejpeg::Codestream::parse(&bytes).unwrap();
        let qcd = cs.main.qcd.unwrap();
        (
            qcd.steps.iter().map(|s| (s.exponent, s.mantissa)).collect(),
            bytes.len(),
        )
    };
    let (plain, size) = steps(&lossy);
    let gain = |b: usize| match b {
        0 => 0,
        _ => [1, 1, 2][(b - 1) % 3],
    };
    let step =
        |b: usize, (e, m): (u8, u16)| 2f64.powi(8 + gain(b) - e as i32) * (1.0 + m as f64 / 2048.0);

    let (pow2, _) = steps(&Options {
        pow2_steps: true,
        ..lossy.clone()
    });
    assert!(pow2.iter().all(|s| s.1 == 0));

    let (lo, hi) = (1.0 / 64.0, 1.0 / 16.0);
    let (ranged, _) = steps(&Options {
        step_range: Some((lo, hi)),
        ..lossy.clone()
    });
    for (b, &s) in ranged.iter().enumerate() {
        let d = step(b, s) / 256.0;
        assert!((lo * 0.999..=hi * 1.001).contains(&d), "band {b}: {d}");
    }

    let smaller: [(&str, Options); 4] = [
        (
            "fine bands weighted down",
            Options {
                band_weights: vec![BandWeight {
                    component: None,
                    level: Some(1),
                    orientation: None,
                    weight: 0.25,
                }],
                ..lossy.clone()
            },
        ),
        (
            "grey preset",
            Options {
                weight_preset: Some(WeightPreset::Grey),
                ..lossy.clone()
            },
        ),
        (
            "chroma preset without a colour transform",
            Options {
                weight_preset: Some(WeightPreset::Chroma),
                mct: Some(false),
                ..lossy.clone()
            },
        ),
        (
            "steeper quality curve",
            Options {
                quality_model: QualityModel {
                    slope: 0.1,
                    ..QualityModel::default()
                },
                ..lossy.clone()
            },
        ),
    ];
    for (what, opts) in smaller {
        let (_, got) = steps(&opts);
        assert!(got < size, "{what}: {got} vs {size}");
    }
    assert_eq!(
        steps(&Options {
            quality_model: QualityModel::default(),
            ..lossy.clone()
        })
        .0,
        plain
    );
}

#[test]
fn explicit_steps_are_written_as_given() {
    let image = rgb(64, 48);
    let lossy = Options {
        reversible: false,
        ..Options::default()
    };
    let derived = encode::encode(&image, &lossy).unwrap();
    let qcd = primejpeg::Codestream::parse(&derived)
        .unwrap()
        .main
        .qcd
        .unwrap();
    let mut steps: Vec<(u8, u16)> = qcd.steps.iter().map(|s| (s.exponent, s.mantissa)).collect();
    let given = Options {
        steps: Some(steps.clone()),
        ..lossy.clone()
    };
    assert_eq!(encode::encode(&image, &given).unwrap(), derived);
    steps[3].1 ^= 0x155;
    let given = Options {
        steps: Some(steps.clone()),
        ..lossy.clone()
    };
    let out = encode::encode(&image, &given).unwrap();
    let qcd = primejpeg::Codestream::parse(&out)
        .unwrap()
        .main
        .qcd
        .unwrap();
    assert_eq!(qcd.steps[3].mantissa, steps[3].1);
    steps.pop();
    let short = Options {
        steps: Some(steps),
        ..lossy
    };
    assert!(encode::encode(&image, &short).is_err());
}

#[test]
fn a_comment_fills_its_segment() {
    let opts = Options {
        comment: Some(" ".repeat(65531)),
        ..Options::default()
    };
    let bytes = encode::encode(&rgb(16, 16), &opts).unwrap();
    let com = bytes.windows(2).position(|w| w == [0xFF, 0x64]).unwrap();
    assert_eq!(bytes[com + 2..com + 4], [0xFF, 0xFF]);
}

#[test]
fn extents_must_match_the_component_sizes() {
    let image = Image {
        components: vec![plane(10, 7, 8, false, 1), plane(5, 4, 8, false, 2)],
    };
    let at = |extent| Options {
        subsampling: vec![(1, 1), (2, 2)],
        extent,
        ..Options::default()
    };
    for (extent, ok) in [
        (None, true),
        (Some((10, 7)), true),
        (Some((9, 7)), false),
        (Some((11, 7)), false),
    ] {
        let out = encode::encode(&image, &at(extent));
        assert_eq!(out.is_ok(), ok, "{extent:?}");
    }
    let odd = Image {
        components: vec![plane(9, 7, 8, false, 1), plane(5, 4, 8, false, 2)],
    };
    let out = encode::encode(&odd, &at(Some((9, 7)))).unwrap();
    let cs = primejpeg::Codestream::parse(&out).unwrap();
    assert_eq!((cs.siz.width, cs.siz.height), (9, 7));
    assert_eq!(decode(&out), odd);
}

#[test]
fn sub_sampled_components_round_trip() {
    let (x0, y0) = (3u32, 1u32);
    let (w, h) = (x0 + 70, y0 + 45);
    let subs = [(1u8, 1u8), (2, 2), (3, 1), (1, 4)];
    let components = subs
        .iter()
        .enumerate()
        .map(|(c, &(dx, dy))| {
            let cw = w.div_ceil(dx as u32) - x0.div_ceil(dx as u32);
            let ch = h.div_ceil(dy as u32) - y0.div_ceil(dy as u32);
            plane(cw, ch, 8, false, c as u32)
        })
        .collect();
    let image = Image { components };
    for (tiles, order) in [
        (None, Progression::Lrcp),
        (Some((24, 20)), Progression::Rpcl),
        (Some((16, 32)), Progression::Pcrl),
    ] {
        let opts = Options {
            origin: (x0, y0),
            subsampling: subs.to_vec(),
            tile_size: tiles,
            progression: order,
            levels: 3,
            ..Options::default()
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        assert_eq!(decode(&bytes), image);
    }
}

#[test]
fn jp2_files_carry_the_codestream() {
    let image = Image {
        components: (0..3).map(|c| plane(31, 17, 8, false, c)).collect(),
    };
    let bytes = encode::encode_jp2(&image, &Options::default()).unwrap();
    let doc = Document::parse(&bytes).unwrap();
    let jp2 = doc.jp2.as_ref().unwrap();
    let h = jp2.header.as_ref().unwrap();
    assert_eq!((h.width, h.height, h.components, h.bits), (31, 17, 3, 7));
    assert_eq!(doc.decode(&bytes).unwrap(), image);
}

fn opj_decode(file: &Path, image: &Image) -> Option<Image> {
    let out = file.with_extension(if image.components.len() == 1 {
        "pgx"
    } else {
        "ppm"
    });
    let ok = Command::new("opj_decompress")
        .arg("-i")
        .arg(file)
        .arg("-o")
        .arg(&out)
        .output()
        .ok()?
        .status
        .success();
    assert!(ok, "opj_decompress failed on {}", file.display());
    if image.components.len() == 1 {
        let name = out.with_file_name(format!(
            "{}_0.pgx",
            out.file_stem().unwrap().to_string_lossy()
        ));
        let data = std::fs::read(&name)
            .or_else(|_| std::fs::read(&out))
            .unwrap();
        Some(Image {
            components: vec![input::pgx(&data).unwrap()],
        })
    } else {
        Some(input::pnm(&std::fs::read(&out).unwrap()).unwrap())
    }
}

fn has(tool: &str) -> bool {
    Command::new(tool).arg("-h").output().is_ok()
}

#[test]
fn lossless_round_trips_with_openjpeg() {
    if !has("opj_decompress") {
        eprintln!("opj_decompress not installed; skipped");
        return;
    }
    let mut checked = 0;
    for (iname, image) in images() {
        if iname == "signed 12 pair" {
            continue;
        }
        for (vname, mut opts) in variants() {
            if opts.origin != (0, 0) {
                continue;
            }
            opts.tile_size = opts.tile_size.map(|(tw, th)| (tw.min(40), th.min(40)));
            let file = scratch(&format!("opj-{}-{}.j2k", checked, iname.replace(' ', "-")));
            std::fs::write(&file, encode::encode(&image, &opts).unwrap()).unwrap();
            let got = opj_decode(&file, &image).unwrap();
            for (a, b) in got.components.iter().zip(&image.components) {
                assert_eq!(a.data, b.data, "{iname} / {vname}");
            }
            checked += 1;
        }
    }
    eprintln!("{checked} lossless files decoded bit-exact by opj_decompress");
}

fn natural() -> Image {
    let base = root().join("tests/conformance/baseline/conformance");
    let parts: Option<Vec<Component>> = (0..3)
        .map(|c| {
            std::fs::read(base.join(format!("c1p0_04_{c}.pgx")))
                .ok()
                .and_then(|d| input::pgx(&d).ok())
        })
        .collect();
    match parts {
        Some(components) => Image { components },
        None => input::pnm(&std::fs::read(root().join("tests/fixtures/rgb.ppm")).unwrap())
            .unwrap_or_else(|_| Image {
                components: (0..3).map(|c| plane(320, 240, 8, false, c)).collect(),
            }),
    }
}

fn psnr(a: &Image, b: &Image) -> f64 {
    let mut se = 0f64;
    let mut n = 0f64;
    for (x, y) in a.components.iter().zip(&b.components) {
        for (p, q) in x.data.iter().zip(&y.data) {
            se += ((p - q) as f64).powi(2);
        }
        n += x.data.len() as f64;
    }
    10.0 * (255f64 * 255.0 / (se / n).max(1e-12)).log10()
}

fn write_ppm(image: &Image, path: &Path) {
    let c = &image.components;
    let mut out = format!("P6\n{} {}\n255\n", c[0].width, c[0].height).into_bytes();
    for i in 0..c[0].data.len() {
        out.extend(c.iter().map(|p| p.data[i] as u8));
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn lossy_rates_hit_their_sizes() {
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let opj = has("opj_compress") && has("opj_decompress");
    let src = scratch("natural.ppm");
    write_ppm(&image, &src);
    for bpp in [0.25, 0.5, 1.0, 2.0] {
        let target = (bpp * pixels / 8.0) as u64;
        let opts = Options {
            reversible: false,
            layers: vec![Layer::Bytes(target)],
            ..Options::default()
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        let size = bytes.len() as f64;
        assert!(size <= target as f64, "{bpp} bpp: {size} > {target}");
        assert!(
            size >= 0.97 * target as f64,
            "{bpp} bpp: {size} < 97% of {target}"
        );
        let ours = psnr(&image, &decode(&bytes));
        let mut line = format!("{bpp} bpp: {size} of {target} bytes, {ours:.2} dB");
        if opj {
            let file = scratch(&format!("lossy-{bpp}.j2k"));
            std::fs::write(&file, &bytes).unwrap();
            let theirs_decode = psnr(&image, &opj_decode(&file, &image).unwrap());
            assert!((theirs_decode - ours).abs() < 0.05, "decoders disagree");
            let reference = scratch(&format!("opj-{bpp}.j2k"));
            let ok = Command::new("opj_compress")
                .arg("-i")
                .arg(&src)
                .arg("-o")
                .arg(&reference)
                .arg("-r")
                .arg(format!("{}", 24.0 / bpp))
                .output()
                .unwrap()
                .status
                .success();
            assert!(ok);
            let opj_size = std::fs::metadata(&reference).unwrap().len();
            let opj_psnr = psnr(&image, &opj_decode(&reference, &image).unwrap());
            line += &format!(", opj_compress {opj_size} bytes {opj_psnr:.2} dB");
            assert!(ours > opj_psnr - 0.3, "{line}");
        }
        eprintln!("{line}");
    }
}

#[test]
fn layers_grow_in_quality() {
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let opts = Options {
        reversible: false,
        layers: [0.125, 0.5, 1.5]
            .iter()
            .map(|b| Layer::Bytes((b * pixels / 8.0) as u64))
            .collect(),
        progression: Progression::Lrcp,
        ..Options::default()
    };
    let bytes = encode::encode(&image, &opts).unwrap();
    assert!(bytes.len() as f64 <= 1.5 * pixels / 8.0);
    assert!(bytes.len() as f64 >= 0.97 * 1.5 * pixels / 8.0);
    let full = psnr(&image, &decode(&bytes));
    let single = Options {
        reversible: false,
        layers: vec![Layer::Bytes((0.125 * pixels / 8.0) as u64)],
        ..Options::default()
    };
    let low = psnr(&image, &decode(&encode::encode(&image, &single).unwrap()));
    assert!(full > low + 3.0, "{full} vs {low}");
}

#[test]
fn rates_with_code_blocks_over_64_samples_finish() {
    let image = rgb(256, 192);
    let target = (256.0 * 192.0 / 8.0) as u64;
    let blocks = [(7, 5), (10, 2), (4, 8)];
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for block in blocks {
            let opts = Options {
                reversible: false,
                layers: vec![Layer::Bytes(target)],
                block,
                ..Options::default()
            };
            let bytes = encode::encode(&image, &opts).unwrap();
            let db = psnr(&image, &decode(&bytes));
            tx.send((block, bytes.len() as u64, db)).unwrap();
        }
    });
    for _ in blocks {
        let (block, size, db) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("encode finishes");
        assert!(size <= target, "{block:?}: {size} > {target}");
        assert!(db > 20.0, "{block:?}: {db} dB");
    }
}

fn rgb(w: u32, h: u32) -> Image {
    Image {
        components: (0..3).map(|c| plane(w, h, 8, false, c * 3 + 1)).collect(),
    }
}

fn round_trip_everywhere(image: &Image, opts: &Options, what: &str) -> Vec<u8> {
    let bytes = encode::encode(image, opts).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(decode(&bytes), *image, "{what}");
    if has("opj_decompress") && image.components.len() == 3 {
        let file = scratch(&format!("{}.j2k", what.replace(' ', "-")));
        std::fs::write(&file, &bytes).unwrap();
        let got = opj_decode(&file, image).unwrap();
        for (a, b) in got.components.iter().zip(&image.components) {
            assert_eq!(a.data, b.data, "{what} with opj_decompress");
        }
    }
    bytes
}

fn poc(
    rs: u8,
    cs: u16,
    le: u16,
    re: u8,
    ce: u16,
    p: Progression,
) -> primejpeg::codestream::PocEntry {
    primejpeg::codestream::PocEntry {
        resolution_start: rs,
        component_start: cs,
        layer_end: le,
        resolution_end: re,
        component_end: ce,
        progression: p,
    }
}

#[test]
fn regions_of_interest_round_trip_and_come_first() {
    use encode::{Roi, Shape};
    let image = rgb(96, 80);
    let shapes = [
        vec![Shape::Rect {
            x: 20,
            y: 10,
            width: 30,
            height: 25,
        }],
        vec![Shape::Ellipse {
            cx: 60.0,
            cy: 50.0,
            rx: 20.0,
            ry: 12.0,
        }],
    ];
    for (i, s) in shapes.iter().enumerate() {
        for tiles in [None, Some((48, 40))] {
            let opts = Options {
                roi: Some(Roi {
                    shapes: s.clone(),
                    components: Vec::new(),
                    ..Roi::default()
                }),
                tile_size: tiles,
                ..Options::default()
            };
            let bytes = round_trip_everywhere(&image, &opts, &format!("roi {i}"));
            let cs = primejpeg::Codestream::parse(&bytes).unwrap();
            assert_eq!(cs.main.rgn.len(), 3);
        }
    }
    let natural = natural();
    let (w, h) = (natural.components[0].width, natural.components[0].height);
    let region = (w / 4, h / 4, w / 3, h / 3);
    let inside = |a: &Image, b: &Image| {
        let mut se = 0f64;
        for (x, y) in a.components.iter().zip(&b.components) {
            for yy in region.1..region.1 + region.3 {
                for xx in region.0..region.0 + region.2 {
                    let k = (yy * w + xx) as usize;
                    se += ((x.data[k] - y.data[k]) as f64).powi(2);
                }
            }
        }
        se
    };
    let target = (0.3 * w as f64 * h as f64 / 8.0) as u64;
    let lossy = |roi: Option<Roi>| Options {
        reversible: false,
        layers: vec![Layer::Bytes(target)],
        roi,
        ..Options::default()
    };
    let plain = encode::encode(&natural, &lossy(None)).unwrap();
    let a = inside(&natural, &decode(&plain));
    let shaped = |weight, levels| Roi {
        shapes: vec![Shape::Rect {
            x: region.0,
            y: region.1,
            width: region.2,
            height: region.3,
        }],
        weight,
        levels,
        ..Roi::default()
    };
    for (weight, levels, gain) in [(None, 0, 2.0), (Some(16.0), 0, 1.3), (Some(16.0), 2, 1.1)] {
        let bytes = encode::encode(&natural, &lossy(Some(shaped(weight, levels)))).unwrap();
        assert!(bytes.len() as u64 <= target);
        let cs = primejpeg::Codestream::parse(&bytes).unwrap();
        assert_eq!(cs.main.rgn.is_empty(), weight.is_some());
        let b = inside(&natural, &decode(&bytes));
        assert!(
            b * gain < a,
            "{weight:?} {levels}: region error {b} vs {a} without a region"
        );
    }
    let focused = encode::encode(&natural, &lossy(Some(shaped(None, 0)))).unwrap();
    let within = |k: u32| {
        let (x, y) = (k % w, k / w);
        (region.0..region.0 + region.2).contains(&x) && (region.1..region.1 + region.3).contains(&y)
    };
    let mask = encode::Mask {
        width: w,
        height: h,
        values: (0..w * h).map(|k| f32::from(u8::from(within(k)))).collect(),
        threshold: 0.5,
    };
    let masked = Roi {
        masks: vec![mask],
        ..Roi::default()
    };
    assert_eq!(
        encode::encode(&natural, &lossy(Some(masked))).unwrap(),
        focused
    );
    if has("opj_decompress") {
        let file = scratch("roi-lossy.j2k");
        std::fs::write(&file, &focused).unwrap();
        let theirs = opj_decode(&file, &natural).unwrap();
        assert!((psnr(&natural, &theirs) - psnr(&natural, &decode(&focused))).abs() < 0.05);
    }
}

#[test]
fn roi_levels_and_weights_round_trip() {
    use encode::{Roi, Shape};
    let image = rgb(90, 70);
    for (weight, levels) in [(None, 1), (None, 5), (Some(8.0), 0), (Some(8.0), 3)] {
        let opts = Options {
            roi: Some(Roi {
                shapes: vec![Shape::Rect {
                    x: 10,
                    y: 12,
                    width: 30,
                    height: 20,
                }],
                weight,
                levels,
                ..Roi::default()
            }),
            ..Options::default()
        };
        round_trip_everywhere(&image, &opts, &format!("roi {weight:?} {levels}"));
    }
}

#[test]
fn fully_decoded_roi_reconstructs_like_background() {
    use encode::{Roi, Shape};
    let image = natural();
    let opts = |roi: Option<Roi>| Options {
        reversible: false,
        roi,
        ..Options::default()
    };
    let roi = Roi {
        shapes: vec![Shape::Rect {
            x: 8,
            y: 8,
            width: 40,
            height: 30,
        }],
        components: Vec::new(),
        ..Roi::default()
    };
    let decode = |bytes: Vec<u8>| {
        let mut doc = Document::parse(&bytes).unwrap();
        doc.codestream.precise = true;
        doc.decode(&bytes).unwrap()
    };
    let plain = decode(encode::encode(&image, &opts(None)).unwrap());
    let shifted = decode(encode::encode(&image, &opts(Some(roi))).unwrap());
    for (a, b) in plain.components.iter().zip(&shifted.components) {
        assert_eq!(a.data, b.data);
    }
}

#[test]
fn progression_changes_round_trip() {
    let image = rgb(90, 70);
    let layers = vec![Layer::Fraction(0.3), Layer::All];
    let main = Options {
        layers: layers.clone(),
        levels: 3,
        poc: vec![
            poc(0, 0, 1, 2, 3, Progression::Rlcp),
            poc(0, 0, 2, 4, 2, Progression::Cprl),
            poc(0, 2, 2, 4, 3, Progression::Lrcp),
        ],
        tile_parts: Some(TilePartSplit::Component),
        ..Options::default()
    };
    let bytes = round_trip_everywhere(&image, &main, "poc main");
    assert_eq!(
        primejpeg::Codestream::parse(&bytes).unwrap().main.poc.len(),
        3
    );
    let tiled = Options {
        tile_size: Some((48, 40)),
        tile_poc: vec![(
            2,
            vec![
                poc(0, 0, 2, 2, 3, Progression::Pcrl),
                poc(2, 0, 2, 4, 3, Progression::Rpcl),
            ],
        )],
        tile_progression: vec![(1, Progression::Rlcp)],
        poc: Vec::new(),
        ..main.clone()
    };
    round_trip_everywhere(&image, &tiled, "poc tiles");
    let both = Options {
        poc: main.poc.clone(),
        ..tiled
    };
    let bytes = encode::encode(&image, &both).unwrap();
    assert_eq!(decode(&bytes), image);
    let short = Options {
        poc: vec![poc(0, 0, 1, 4, 3, Progression::Lrcp)],
        ..main
    };
    assert!(encode::encode(&image, &short).is_err());
}

#[test]
fn packed_headers_round_trip() {
    use encode::Packed;
    let image = rgb(90, 70);
    for packed in [Packed::Main, Packed::Tile] {
        for (sop, eph) in [(false, false), (true, true)] {
            let opts = Options {
                packed: Some(packed),
                sop,
                eph,
                plt: true,
                tile_size: Some((40, 40)),
                tile_parts: Some(TilePartSplit::Resolution),
                layers: vec![Layer::Fraction(0.25), Layer::Fraction(0.5), Layer::All],
                ..Options::default()
            };
            let bytes = round_trip_everywhere(&image, &opts, &format!("packed {packed:?} {sop}"));
            let cs = primejpeg::Codestream::parse(&bytes).unwrap();
            match packed {
                Packed::Main => assert!(!cs.ppm.is_empty()),
                Packed::Tile => assert!(cs.tile_parts.iter().all(|p| !p.ppt.is_empty())),
            }
        }
    }
}

#[test]
fn plm_holds_the_packet_lengths_plt_holds() {
    use primejpeg::Codestream;
    let image = rgb(90, 70);
    let base = Options {
        tile_size: Some((40, 40)),
        tile_parts: Some(TilePartSplit::Resolution),
        ..Options::default()
    };
    let with = |plt, plm| Options {
        plt,
        plm,
        ..base.clone()
    };
    let in_parts = round_trip_everywhere(&image, &with(true, false), "plt");
    let in_main = round_trip_everywhere(&image, &with(false, true), "plm");
    let both = round_trip_everywhere(&image, &with(true, true), "plt and plm");
    let records = |file: &[u8]| -> Vec<Vec<u8>> {
        let cs = Codestream::parse(file).unwrap();
        let mut all = cs
            .plm
            .iter()
            .flat_map(|(_, r)| file[r.clone()].iter().copied());
        let mut out = Vec::new();
        while let Some(n) = all.next() {
            out.push(all.by_ref().take(n as usize).collect());
        }
        out
    };
    let cs = Codestream::parse(&in_parts).unwrap();
    let want: Vec<Vec<u8>> = cs
        .tile_parts
        .iter()
        .map(|p| {
            p.plt
                .iter()
                .flat_map(|(_, r)| in_parts[r.clone()].to_vec())
                .collect()
        })
        .collect();
    assert!(want.len() > 4 && want.iter().all(|l| !l.is_empty()));
    assert_eq!(records(&in_main), want);
    assert_eq!(records(&both), want);
    let cs = Codestream::parse(&in_main).unwrap();
    assert!(cs.tile_parts.iter().all(|p| p.plt.is_empty()));

    // One tile-part of more packets than a record holds.
    let many = Options {
        plm: true,
        precincts: vec![(16, 16)],
        layers: vec![Layer::Fraction(0.1), Layer::Fraction(0.3), Layer::All],
        ..Options::default()
    };
    assert!(encode::encode(&rgb(256, 256), &many).is_err());
}

#[test]
fn codestream_layout_options_round_trip() {
    use encode::TlmStyle;
    use primejpeg::Codestream;
    let image = rgb(80, 80);
    let base = Options {
        tile_size: Some((40, 40)),
        layers: vec![Layer::Fraction(0.25), Layer::Fraction(0.5), Layer::All],
        ..Options::default()
    };
    let style = |index, length| Options {
        tlm: true,
        tlm_style: TlmStyle { index, length },
        ..base.clone()
    };
    type Check = fn(&Codestream) -> bool;
    let cases: [(&str, Options, Check); 6] = [
        ("tlm without indices", style(Some(0), None), |cs| {
            cs.tlm.iter().flat_map(|t| &t.1).all(|e| e.tile.is_none())
        }),
        ("tlm short lengths", style(Some(2), Some(2)), |cs| {
            let n: usize = cs.tlm.iter().map(|t| t.1.len()).sum();
            n == cs.tile_parts.len()
        }),
        (
            "plt by resolution",
            Options {
                plt: true,
                plt_split: Some(TilePartSplit::Resolution),
                progression: Progression::Rlcp,
                ..base.clone()
            },
            |cs| cs.tile_parts.iter().all(|p| p.plt.len() == 6),
        ),
        (
            "plt by layer",
            Options {
                plt: true,
                plt_split: Some(TilePartSplit::Layer),
                progression: Progression::Lrcp,
                ..base.clone()
            },
            |cs| cs.tile_parts.iter().all(|p| p.plt.len() == 3),
        ),
        (
            "tile-part bytes",
            Options {
                tile_part_bytes: Some(400),
                tlm: true,
                ..base.clone()
            },
            |cs| cs.tile_parts.len() > 4,
        ),
        (
            "interleaved tile-parts",
            Options {
                tile_parts: Some(TilePartSplit::Layer),
                interleave: true,
                ..base.clone()
            },
            |cs| cs.tile_parts.iter().take(4).all(|p| p.part == 0),
        ),
    ];
    for (what, opts, check) in cases {
        let bytes = round_trip_everywhere(&image, &opts, what);
        assert!(check(&Codestream::parse(&bytes).unwrap()), "{what}");
    }
    let refused = [
        (
            image.clone(),
            Options {
                tile_parts: Some(TilePartSplit::Layer),
                ..style(Some(0), None)
            },
        ),
        (
            rgb(300, 300),
            Options {
                tile_size: None,
                ..style(None, Some(2))
            },
        ),
    ];
    for (image, opts) in refused {
        assert!(
            encode::encode(&image, &opts).is_err(),
            "{:?}",
            opts.tlm_style
        );
    }
}

#[test]
fn anchored_partitions_round_trip() {
    let image = rgb(129, 97);
    for anchor in [(true, false), (false, true), (true, true)] {
        for (tile_size, precincts) in [(None, vec![]), (Some((64, 48)), vec![(5, 5), (4, 4)])] {
            let opts = Options {
                anchor,
                block: (4, 4),
                levels: 3,
                tile_size,
                precincts,
                layers: vec![Layer::Fraction(0.3), Layer::All],
                ..Options::default()
            };
            let bytes = encode::encode(&image, &opts).unwrap();
            assert_eq!(decode(&bytes), image, "{anchor:?} {tile_size:?}");
            let cs = primejpeg::Codestream::parse(&bytes).unwrap();
            let cod = cs.main.cod.unwrap();
            assert_eq!(cod.anchor(), (u32::from(anchor.0), u32::from(anchor.1)));
            assert_ne!(cs.siz.rsiz & 0x8000, 0);
        }
    }
}

#[test]
fn masking_moves_bytes_within_the_target() {
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let target = (pixels / 8.0) as u64;
    let opts = |masking| Options {
        reversible: false,
        layers: vec![Layer::Bytes(target)],
        masking,
        ..Options::default()
    };
    let plain = encode::encode(&image, &opts(None)).unwrap();
    let masked = encode::encode(&image, &opts(Some(encode::Masking::default()))).unwrap();
    assert!(masked.len() as u64 <= target && masked.len() as u64 > target * 9 / 10);
    assert_ne!(masked, plain);
    assert!(psnr(&image, &decode(&masked)) > 25.0);
}

#[test]
fn length_caps_hold() {
    let image = natural();
    let full = encode::encode(&image, &Options::default()).unwrap().len() as u64;
    let cap = full / 3;
    let capped = [
        Options::default(),
        Options {
            reversible: false,
            layers: vec![Layer::Bytes(full / 8), Layer::Bytes(full)],
            ..Options::default()
        },
        Options {
            reversible: false,
            quality: Some(95.0),
            ..Options::default()
        },
    ];
    for opts in capped {
        let opts = Options {
            max_bytes: Some(cap),
            ..opts
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        assert!(bytes.len() as u64 <= cap, "{} > {cap}", bytes.len());
        assert!(
            bytes.len() as u64 > cap * 9 / 10,
            "{} of {cap}, {:?}",
            bytes.len(),
            opts.layers
        );
        assert!(psnr(&image, &decode(&bytes)) > 25.0);
    }
    let packets = |caps: Vec<u64>| {
        let opts = Options {
            reversible: false,
            layers: vec![Layer::Bytes(full / 4)],
            progression: Progression::Rlcp,
            plt: true,
            resolution_caps: caps,
            ..Options::default()
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        assert!(psnr(&image, &decode(&bytes)) > 20.0);
        let cs = primejpeg::Codestream::parse(&bytes).unwrap();
        let (_, range) = cs.tile_parts[0].plt[0].clone();
        let mut lengths = Vec::new();
        let mut v = 0u32;
        for &b in &bytes[range] {
            v = v << 7 | (b & 0x7F) as u32;
            if b & 0x80 == 0 {
                lengths.push(v);
                v = 0;
            }
        }
        let low = lengths.iter().take(6).map(|&l| l as u64).sum::<u64>();
        (low, bytes.len() as u64)
    };
    let (open, _) = packets(Vec::new());
    let cap = open / 2;
    let (low, size) = packets(vec![cap / 3, cap]);
    assert!(
        low <= cap + 32 && low < open,
        "{low} vs cap {cap}, {open} uncapped"
    );
    assert!(size * 100 >= full / 4 * 97, "{size} of {}", full / 4);
}

#[test]
fn per_tile_and_per_component_coding_round_trip() {
    use encode::{Coding, Override};
    let image = rgb(100, 72);
    let set = |tile, component, coding| Override {
        tile,
        component,
        coding,
    };
    let opts = Options {
        tile_size: Some((48, 40)),
        mct: Some(false),
        overrides: vec![
            set(
                None,
                Some(1),
                Coding {
                    levels: Some(2),
                    block: Some((4, 5)),
                    ..Coding::default()
                },
            ),
            set(
                None,
                Some(2),
                Coding {
                    precincts: Some(vec![(5, 5), (4, 4)]),
                    modes: Some(BlockStyle(0x05)),
                    guard_bits: Some(3),
                    ..Coding::default()
                },
            ),
            set(
                Some(3),
                None,
                Coding {
                    levels: Some(1),
                    block: Some((3, 3)),
                    ..Coding::default()
                },
            ),
            set(
                Some(4),
                Some(0),
                Coding {
                    levels: Some(4),
                    modes: Some(BlockStyle(0x3F)),
                    ..Coding::default()
                },
            ),
        ],
        tile_progression: vec![(5, Progression::Cprl)],
        ..Options::default()
    };
    let bytes = round_trip_everywhere(&image, &opts, "overrides");
    let cs = primejpeg::Codestream::parse(&bytes).unwrap();
    assert_eq!(cs.main.coc.len(), 2);
    assert!(cs.tile_parts.iter().any(|p| p.header.cod.is_some()));
    assert!(cs.tile_parts.iter().any(|p| !p.header.coc.is_empty()));
    assert!(!cs.main.qcc.is_empty());

    let mixed = Options {
        mct: Some(false),
        overrides: vec![set(
            None,
            Some(1),
            Coding {
                reversible: Some(false),
                step: Some(0.002),
                ..Coding::default()
            },
        )],
        ..Options::default()
    };
    let bytes = encode::encode(&image, &mixed).unwrap();
    let got = decode(&bytes);
    assert_eq!(got.components[0], image.components[0]);
    assert_eq!(got.components[2], image.components[2]);
    let one = |c: &Component| Image {
        components: vec![c.clone()],
    };
    assert!(psnr(&one(&got.components[1]), &one(&image.components[1])) > 40.0);
    let sub = Image {
        components: vec![
            plane(64, 48, 8, false, 1),
            plane(32, 48, 8, false, 2),
            plane(32, 24, 8, false, 3),
        ],
    };
    let opts = Options {
        subsampling: vec![(1, 1), (2, 1), (2, 2)],
        overrides: vec![set(
            None,
            Some(2),
            Coding {
                levels: Some(3),
                ..Coding::default()
            },
        )],
        ..Options::default()
    };
    let bytes = encode::encode(&sub, &opts).unwrap();
    assert_eq!(decode(&bytes), sub);
}

#[test]
fn quality_orders_size_and_fidelity() {
    let image = natural();
    let mut last: Option<(usize, f64)> = None;
    for q in [10.0, 40.0, 70.0, 90.0] {
        let opts = Options {
            reversible: false,
            quality: Some(q),
            ..Options::default()
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        let p = psnr(&image, &decode(&bytes));
        if let Some((size, prev)) = last {
            assert!(
                bytes.len() > size && p > prev,
                "quality {q}: {} bytes {p} dB",
                bytes.len()
            );
        }
        last = Some((bytes.len(), p));
    }
    let both = Options {
        reversible: false,
        quality: Some(50.0),
        step: Some(0.01),
        ..Options::default()
    };
    assert!(encode::encode(&image, &both).is_err());
}

#[test]
fn visual_weights_shift_bits_and_decoders_agree() {
    use primejpeg::decode::geom::Orientation;
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let target = (0.5 * pixels / 8.0) as u64;
    let opts = |visual| Options {
        reversible: false,
        layers: vec![Layer::Bytes(target)],
        visual,
        ..Options::default()
    };
    let plain = encode::encode(&image, &opts(false)).unwrap();
    let weighted = encode::encode(&image, &opts(true)).unwrap();
    assert_ne!(plain, weighted);
    assert!(weighted.len() as u64 <= target && weighted.len() as f64 >= 0.97 * target as f64);
    let (a, b) = (
        psnr(&image, &decode(&plain)),
        psnr(&image, &decode(&weighted)),
    );
    assert!(b < a && b > a - 4.0, "{b} vs {a}");
    assert_eq!(encode::visual_weight(false, Orientation::Ll, 5), 1.0);
    assert!(
        encode::visual_weight(true, Orientation::Hh, 1)
            < encode::visual_weight(false, Orientation::Hh, 1)
    );
    if has("opj_decompress") {
        let file = scratch("visual.j2k");
        std::fs::write(&file, &weighted).unwrap();
        let theirs = psnr(&image, &opj_decode(&file, &image).unwrap());
        assert!((theirs - b).abs() < 0.05);
    }
}

#[test]
fn layers_spaced_in_slope() {
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let bytes = |r: f64| Layer::Bytes((r * pixels / 8.0) as u64);
    let opts = Options {
        reversible: false,
        layers: vec![
            bytes(0.1),
            Layer::Interpolated,
            Layer::Interpolated,
            Layer::Interpolated,
            bytes(2.0),
        ],
        ..Options::default()
    };
    let out = encode::encode(&image, &opts).unwrap();
    assert!(out.len() as f64 <= 2.0 * pixels / 8.0);
    assert!(out.len() as f64 >= 0.97 * 2.0 * pixels / 8.0);
    assert_eq!(decode(&out).components.len(), 3);
    let cs = primejpeg::Codestream::parse(&out).unwrap();
    assert_eq!(cs.main.cod.as_ref().unwrap().layers, 5);
    let bad = Options {
        layers: vec![Layer::Interpolated, Layer::All],
        ..opts
    };
    assert!(encode::encode(&image, &bad).is_err());
}

#[test]
fn output_does_not_depend_on_thread_count() {
    use encode::{Roi, Shape};
    let image = natural();
    let pixels = image.components[0].width as f64 * image.components[0].height as f64;
    let cases = [
        Options {
            reversible: false,
            layers: vec![
                Layer::Bytes((0.2 * pixels / 8.0) as u64),
                Layer::Interpolated,
                Layer::Bytes((1.5 * pixels / 8.0) as u64),
            ],
            visual: true,
            tile_size: Some((128, 96)),
            roi: Some(Roi {
                shapes: vec![Shape::Ellipse {
                    cx: 100.0,
                    cy: 80.0,
                    rx: 40.0,
                    ry: 30.0,
                }],
                components: vec![0],
                ..Roi::default()
            }),
            ..Options::default()
        },
        Options {
            layers: vec![Layer::Fraction(0.25), Layer::All],
            modes: BlockStyle(0x3F),
            ..Options::default()
        },
    ];
    for opts in cases {
        let one = encode::encode(
            &image,
            &Options {
                threads: Some(1),
                ..opts.clone()
            },
        )
        .unwrap();
        let many = encode::encode(
            &image,
            &Options {
                threads: Some(16),
                ..opts
            },
        )
        .unwrap();
        assert_eq!(one, many);
    }
}

/// Byte targets met by a running slope, in one piece and in bands, from rows (one lane a
/// component) and from memory: pictures of more blocks than a running slope waits for, and of
/// more rows than it trails by.
#[test]
fn running_byte_targets_do_not_depend_on_thread_count() {
    let image = Image {
        components: (0..3).map(|c| plane(1024, 768, 8, false, c)).collect(),
    };
    let mut ppm = b"P6\n1024 768\n255\n".to_vec();
    for i in 0..1024 * 768 {
        ppm.extend(image.components.iter().map(|c| c.data[i] as u8));
    }
    let target = Layer::Bytes(1024 * 768 * 3 / 8);
    let lossy = Options {
        reversible: false,
        layers: vec![target],
        ..Options::default()
    };
    let cases = vec![lossy.clone()];
    for opts in cases {
        let save = |threads: usize, from_rows: bool| {
            let opts = Options {
                threads: Some(threads),
                ..opts.clone()
            };
            match from_rows {
                true => {
                    let source = primejpeg::io::Source::from(ppm.clone());
                    let mut src = primejpeg::io::pnm::Rows::new(source).unwrap();
                    let mut out = Vec::new();
                    encode::encode_rows_to(&mut src, &opts, None, &mut out).unwrap();
                    out
                }
                false => encode::encode(&image, &opts).unwrap(),
            }
        };
        for from_rows in [true, false] {
            let one = save(1, from_rows);
            for threads in [2, 8] {
                assert!(one == save(threads, from_rows), "{threads} threads");
            }
        }
    }
}

fn layer_psnr(cs: &[u8], image: &Image, layers: u16) -> f64 {
    let doc = Document::parse(cs).unwrap();
    let view = primejpeg::api::View {
        layers: Some(layers),
        ..Default::default()
    };
    psnr(image, &doc.decode_view(cs, &view).unwrap())
}

#[test]
fn psnr_targets_are_met_within_tolerance() {
    let image = natural();
    let tolerance = 0.03;
    let lossy = Options {
        reversible: false,
        ..Options::default()
    };
    for (name, base) in [
        ("irreversible", lossy.clone()),
        ("reversible", Options::default()),
    ] {
        let targets = [28.0, 34.0, 40.0];
        let opts = Options {
            layers: targets.iter().map(|&db| Layer::Psnr(db)).collect(),
            rate_tolerance: tolerance,
            ..base
        };
        let cs = encode::encode(&image, &opts).unwrap();
        for (l, &db) in targets.iter().enumerate() {
            let got = layer_psnr(&cs, &image, l as u16 + 1);
            assert!(
                got >= db && got <= db * (1.0 + tolerance),
                "{name} layer {l}: {got:.2} dB for {db}"
            );
        }
    }
}

#[test]
fn ratio_targets_are_met_within_tolerance() {
    let image = natural();
    let raw: f64 = image
        .components
        .iter()
        .map(|c| c.data.len() as f64 * c.precision as f64 / 8.0)
        .sum();
    for (ratio, tolerance) in [(8.0, 0.02), (30.0, 0.05), (100.0, 0.0)] {
        let opts = Options {
            reversible: false,
            layers: vec![Layer::Ratio(ratio)],
            rate_tolerance: tolerance,
            ..Options::default()
        };
        let size = encode::encode(&image, &opts).unwrap().len() as f64;
        let target = raw / ratio;
        assert!(
            size <= target && size >= target * (1.0 - tolerance.max(0.02)),
            "ratio {ratio}: {size} bytes for {target}"
        );
    }
}

#[test]
fn target_bits_round_deeper_samples() {
    let image = Image {
        components: vec![
            plane(37, 23, 12, false, 1),
            plane(37, 23, 6, false, 2),
            plane(37, 23, 12, true, 3),
        ],
    };
    let opts = Options {
        target_bits: Some(8),
        ..Options::default()
    };
    let out = decode(&encode::encode(&image, &opts).unwrap());
    for (a, b) in image.components.iter().zip(&out.components) {
        assert_eq!(b.precision, a.precision.min(8));
        let s = a.precision.saturating_sub(8);
        let top = if a.signed { 127 } else { 255 };
        for (&x, &y) in a.data.iter().zip(&b.data) {
            let want = if s == 0 {
                x
            } else {
                ((x + (1 << (s - 1))) >> s).min(top)
            };
            assert_eq!(y, want);
        }
    }
}

#[test]
fn cut_codestreams_decode_like_their_lower_layers() {
    let image = Image {
        components: (0..3).map(|c| plane(160, 120, 8, false, c * 5)).collect(),
    };
    let opts = Options {
        layers: vec![Layer::Bytes(3000), Layer::Bytes(12000), Layer::All],
        ..Options::default()
    };
    let bytes = encode::encode(&image, &opts).unwrap();
    let doc = Document::parse(&bytes).unwrap();
    let whole = doc.decode(&bytes).unwrap();
    let full = doc.truncated(&bytes, bytes.len()).unwrap();
    assert_eq!(full.decode(&bytes).unwrap(), whole);
    let mut last = 0.0;
    for cut in [2000, 6000, 15000] {
        let d = doc.truncated(&bytes, cut).unwrap();
        let q = psnr(&image, &d.decode(&bytes).unwrap());
        assert!(q > last, "{cut}: {q} after {last}");
        last = q;
    }
    assert!(last < psnr(&image, &whole));
}

#[test]
fn fixed_layer_planes_set_each_layer() {
    let image = natural();
    let planes = |v: &[&[u8]]| -> Vec<Vec<[u8; 3]>> {
        v.iter()
            .map(|l| {
                std::iter::once([l[0]; 3])
                    .chain(l[1..].chunks(3).map(|t| [t[0], t[1], t[2]]))
                    .collect()
            })
            .collect()
    };
    for (reversible, rows, exact) in [
        (true, planes(&[&[3], &[5, 4, 4, 3], &[40]]), true),
        (false, planes(&[&[2, 2, 2, 1, 1, 1, 0], &[6]]), false),
    ] {
        let opts = Options {
            reversible,
            layers: vec![Layer::All; rows.len()],
            fixed_planes: rows.clone(),
            ..Options::default()
        };
        let cs = encode::encode(&image, &opts).unwrap();
        let q: Vec<f64> = (1..=rows.len() as u16)
            .map(|l| layer_psnr(&cs, &image, l))
            .collect();
        assert!(q.windows(2).all(|w| w[1] > w[0] + 1.0), "{q:?}");
        if exact {
            assert_eq!(decode(&cs), image);
        }
    }
    for (layers, rows, modes) in [(2, planes(&[&[3]]), 0), (1, planes(&[&[3]]), 0x40)] {
        let bad = Options {
            layers: vec![Layer::All; layers],
            fixed_planes: rows,
            modes: BlockStyle(modes),
            ..Options::default()
        };
        assert!(encode::encode(&image, &bad).is_err(), "{layers} {modes}");
    }
}

/// Lossless saves are pinned byte for byte, so work on the lossy path cannot move them.
#[test]
fn lossless_bytes_stay_pinned() {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut images = images();
    images.push(("rgb 8 large", rgb(301, 203)));
    for (iname, image) in images {
        for (vname, opts) in variants() {
            for opts in [opts.clone()] {
                let bytes = encode::encode(&image, &opts)
                    .unwrap_or_else(|e| panic!("{iname} / {vname}: {e}"));
                for b in bytes {
                    hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    assert_eq!(hash, PINNED);
}

const PINNED: u64 = 0x8650_dd8d_d91a_21b8;

#[test]
fn irreversible_without_wavelet_levels_or_at_full_reduction_keeps_its_scale() {
    let img = Image {
        components: vec![plane(40, 32, 8, false, 3)],
    };
    let src = &img.components[0].data;
    let spread = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    };
    for levels in [0u8, 2] {
        let opts = Options {
            reversible: false,
            levels,
            step: Some(1.0 / 256.0),
            ..Options::default()
        };
        let bytes = encode::encode(&img, &opts).unwrap();
        let doc = Document::parse(&bytes).unwrap();
        // Only the lowest band: no level is lifted, as with no wavelet at all.
        let view = primejpeg::api::View {
            reduce: levels as u32,
            ..Default::default()
        };
        let mut got = Vec::new();
        doc.decode_view_stripes(&bytes, &view, &mut |s| {
            got.extend(s.components[0].data.iter().map(|&v| v as f64));
            Ok(())
        })
        .unwrap();
        // The lowest band of n levels is close to the source averaged over 2^n x 2^n blocks.
        let n = 1usize << levels;
        let means: Vec<f64> = (0..32 / n)
            .flat_map(|by| (0..40 / n).map(move |bx| (bx, by)))
            .map(|(bx, by)| {
                let sum: i32 = (0..n * n)
                    .map(|i| src[(by * n + i / n) * 40 + bx * n + i % n])
                    .sum();
                sum as f64 / (n * n) as f64
            })
            .collect();
        let ratio = spread(&got) / spread(&means);
        assert!(
            (0.9..1.1).contains(&ratio),
            "{levels} levels: contrast ratio {ratio}"
        );
    }
}

#[test]
fn narrow_images_with_more_levels_than_columns_round_trip() {
    // The lowest levels of these are too small for all four bands, down to lines of one
    // sample; at an odd origin the lowest resolutions hold no sample at all.
    for (w, h, levels, origin) in [
        (3, 200, 6, (0, 0)),
        (200, 3, 6, (0, 0)),
        (1, 64, 5, (0, 0)),
        (5, 333, 9, (0, 0)),
        (70, 2, 7, (0, 0)),
        (1, 64, 5, (1, 0)),
        (64, 1, 5, (0, 3)),
        (1, 1, 4, (1, 1)),
        (2, 90, 8, (3, 5)),
    ] {
        let img = Image {
            components: vec![plane(w, h, 8, false, w + h)],
        };
        let lossless = Options {
            levels,
            origin,
            ..Options::default()
        };
        let got = decode(&encode::encode(&img, &lossless).unwrap());
        assert_eq!(
            got.components[0].data, img.components[0].data,
            "{w}x{h} at {origin:?}, {levels} levels"
        );
        let lossy = Options {
            reversible: false,
            levels,
            origin,
            step: Some(1.0 / 512.0),
            ..Options::default()
        };
        let got = decode(&encode::encode(&img, &lossy).unwrap());
        let worst = got.components[0]
            .data
            .iter()
            .zip(&img.components[0].data)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap();
        assert!(
            worst <= 2,
            "{w}x{h} at {origin:?}, {levels} levels: lossy off by {worst}"
        );
    }
}

#[test]
fn absolute_steps_ranges_and_fixed_point_steps() {
    let image = natural();
    let qcd = |opts: Options| {
        let bytes = encode::encode(&image, &opts).unwrap();
        primejpeg::Codestream::parse(&bytes)
            .unwrap()
            .main
            .qcd
            .unwrap()
    };
    let irreversible = |o: Options| Options {
        reversible: false,
        levels: 1,
        ..o
    };
    let q = qcd(irreversible(Options {
        abs_steps: Some(vec![1.0 / 256.0, 1.0 / 128.0, 1.0 / 128.0, 1.0 / 64.0]),
        ..Options::default()
    }));
    let exps: Vec<u8> = q.steps.iter().map(|s| s.exponent).collect();
    assert_eq!(exps, [8, 7, 7, 6]);
    assert!(q.steps.iter().all(|s| s.mantissa == 0));
    let q = qcd(irreversible(Options {
        step: Some(1e-5),
        fix16: true,
        ..Options::default()
    }));
    assert!(q.steps.iter().all(|s| s.mantissa == 0));
    assert!(q.steps.iter().all(|s| q.guard_bits + s.exponent <= 16));
    let q = qcd(Options {
        levels: 1,
        abs_ranges: Some(vec![12, 12, 12, 13]),
        ..Options::default()
    });
    assert_eq!(
        q.steps.iter().map(|s| s.exponent).collect::<Vec<_>>(),
        [12, 12, 12, 13]
    );
    assert!(
        encode::encode(
            &image,
            &irreversible(Options {
                abs_steps: Some(vec![0.01]),
                ..Options::default()
            })
        )
        .is_err()
    );
}

#[test]
fn quality_factor_rises_to_near_lossless() {
    let image = natural();
    let at = |q: f64| {
        let opts = Options {
            reversible: false,
            qfactor: Some(q),
            ..Options::default()
        };
        let bytes = encode::encode(&image, &opts).unwrap();
        (bytes.len(), psnr(&image, &decode(&bytes)))
    };
    let runs: Vec<(usize, f64)> = [20.0, 50.0, 85.0, 97.0, 100.0].map(at).to_vec();
    for w in runs.windows(2) {
        assert!(w[1].0 > w[0].0 && w[1].1 > w[0].1, "{runs:?}");
    }
    assert!(runs[4].1 > 50.0, "{runs:?}");
    let bad = Options {
        qfactor: Some(0.0),
        ..Options::default()
    };
    assert!(encode::encode(&image, &bad).is_err());
}

#[test]
fn a_tile_may_have_fewer_layers() {
    let image = natural();
    let (w, h) = (image.components[0].width, image.components[0].height);
    let target = (w as u64 * h as u64) / 8;
    let opts = |tile_layers: Vec<(u32, u16)>| Options {
        reversible: false,
        tile_size: Some((w.div_ceil(2), h)),
        layers: vec![
            Layer::Bytes(target / 8),
            Layer::Bytes(target / 2),
            Layer::Bytes(target),
        ],
        tile_layers,
        ..Options::default()
    };
    let bytes = encode::encode(&image, &opts(vec![(1, 1)])).unwrap();
    let cs = primejpeg::Codestream::parse(&bytes).unwrap();
    let tile1 = cs.tile_parts.iter().find(|p| p.tile == 1).unwrap();
    assert_eq!(tile1.header.cod.as_ref().map(|c| c.layers), Some(1));
    let first = |b: &[u8]| {
        let view = primejpeg::api::View {
            layers: Some(1),
            ..Default::default()
        };
        Document::parse(b).unwrap().decode_view(b, &view).unwrap()
    };
    let (one, all) = (first(&bytes), decode(&bytes));
    let half = w.div_ceil(2) as usize;
    for (a, b) in one.components.iter().zip(&all.components) {
        for y in 0..h as usize {
            let row = y * w as usize;
            assert_eq!(
                a.data[row + half..row + w as usize],
                b.data[row + half..row + w as usize]
            );
        }
    }
    let plain = encode::encode(&image, &opts(Vec::new())).unwrap();
    assert!(psnr(&image, &first(&plain)) < psnr(&image, &one));
}
