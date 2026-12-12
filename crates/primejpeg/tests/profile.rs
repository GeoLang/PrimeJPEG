use std::path::PathBuf;
use std::process::Command;

use primejpeg::Document;
use primejpeg::codestream::{BlockStyle, Progression};
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Layer, Options, Packed, Roi, Shape, input};
use primejpeg::profile::{self, Profile};

fn plane(w: u32, h: u32, precision: u8, seed: u32) -> Component {
    let max = (1i64 << precision) - 1;
    let mid = 1i64 << (precision - 1);
    let data = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let s = ((x as f64 + seed as f64) / 7.0).sin() * ((y as f64) / 5.0).cos();
                let noise = ((x * 31 + y * 17 + seed * 13) % 23) as i64 - 11;
                ((mid as f64 + s * mid as f64 * 0.8) as i64 + noise * (max / 255).max(1))
                    .clamp(0, max) as i32
            })
        })
        .collect();
    Component {
        width: w,
        height: h,
        precision,
        signed: false,
        data,
    }
}

fn image(w: u32, h: u32, bits: u8, n: u32) -> Image {
    Image {
        components: (0..n).map(|c| plane(w, h, bits, c * 5 + 1)).collect(),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("primejpeg-profile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn options(p: &Profile, image: &Image, change: impl Fn(&mut Options)) -> Options {
    let mut o = Options::default();
    p.apply(&mut o, image);
    change(&mut o);
    p.finish(&mut o);
    o
}

fn opj_matches(bytes: &[u8], image: &Image, name: &str) {
    if Command::new("opj_decompress").arg("-h").output().is_err() {
        return;
    }
    let file = scratch(&format!("{name}.j2k"));
    std::fs::write(&file, bytes).unwrap();
    let out = file.with_extension("pgx");
    let ok = Command::new("opj_decompress")
        .arg("-i")
        .arg(&file)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap()
        .status
        .success();
    assert!(ok, "opj_decompress failed on {name}");
    for (c, comp) in image.components.iter().enumerate() {
        let path = out.with_file_name(format!(
            "{}_{c}.pgx",
            out.file_stem().unwrap().to_string_lossy()
        ));
        let got = input::pgx(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(got.data, comp.data, "{name} component {c}");
    }
}

fn with_fps(name: &str) -> Profile {
    let mut p = Profile::parse(name).unwrap();
    p.fps = p.fps.or(Some(24.0));
    p
}

fn accepted(name: &str, img: &Image, change: impl Fn(&mut Options)) -> Vec<u8> {
    let p = with_fps(name);
    let o = options(&p, img, change);
    let bytes = profile::encode(img, &o, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
    let report = profile::check(&bytes, None).unwrap();
    assert!(
        report.violations.is_empty(),
        "{name}: {:?}",
        report.violations
    );
    assert_eq!(report.profile.map(|r| r.family), Some(p.family));
    let cs = primejpeg::Codestream::parse(&bytes).unwrap();
    assert_eq!(cs.siz.rsiz, p.rsiz(), "{name}");
    if cs.main.cod.as_ref().unwrap().coding.reversible() && o.layers.last() == Some(&Layer::All) {
        let doc = Document::parse(&bytes).unwrap();
        assert_eq!(&doc.decode(&bytes).unwrap(), img, "{name} is not lossless");
        if img
            .components
            .iter()
            .all(|c| c.width == img.components[0].width)
        {
            opj_matches(&bytes, img, &name.replace('@', "-"));
        }
    }
    bytes
}

fn rejected(name: &str, img: &Image, change: impl Fn(&mut Options), rule: &str) {
    let p = with_fps(name);
    let mut o = Options::default();
    p.apply(&mut o, img);
    p.finish(&mut o);
    change(&mut o);
    match profile::encode(img, &o, &p) {
        Ok(_) => panic!("{name}: a stream breaking '{rule}' was written"),
        Err(e) => assert!(
            e.to_string().contains(rule),
            "{name}: expected '{rule}' in: {e}"
        ),
    }
}

fn lossless(o: &mut Options) {
    o.reversible = true;
    o.layers = vec![Layer::All];
}

#[test]
fn every_profile_writes_conforming_streams() {
    let c12 = image(96, 64, 12, 3);
    let rgb8 = image(96, 64, 8, 3);
    let rgb10 = image(96, 64, 10, 3);
    let grey = image(300, 260, 8, 1);
    for name in ["cinema2k", "cinema2k-48", "cinema4k"] {
        accepted(name, &c12, |_| {});
        accepted(name, &c12, lossless);
    }
    for name in ["cinema2k-scalable", "cinema4k-scalable"] {
        accepted(name, &c12, |_| {});
    }
    accepted("cinema-lts", &c12, |_| {});
    accepted("cinema-lts", &c12, |o| {
        o.reversible = false;
        o.layers = vec![Layer::Fraction(0.3), Layer::Fraction(0.6), Layer::All];
    });
    accepted("profile0", &grey, |_| {});
    accepted("profile0", &grey, |o| o.tile_size = Some((128, 128)));
    accepted("profile0", &rgb8, |o| {
        o.modes = BlockStyle(0x34);
        o.tile_parts = Some(encode::TilePartSplit::Resolution);
        o.tile_size = Some((128, 128));
    });
    accepted("profile1", &grey, |o| o.tile_size = Some((64, 64)));
    accepted("profile1", &rgb8, |o| {
        o.origin = (7, 3);
        o.packed = Some(Packed::Tile);
    });
    for name in [
        "broadcast-single",
        "broadcast-single@2",
        "broadcast-multi@5",
        "broadcast-reversible@6",
        "broadcast-reversible@7",
    ] {
        accepted(name, &rgb10, |_| {});
    }
    let rgb10_big = image(128, 96, 10, 3);
    accepted("broadcast-multi", &rgb10_big, |o| {
        o.tile_size = Some((64, 48))
    });
    accepted("broadcast-reversible@6", &rgb10_big, |o| {
        o.tile_size = Some((128, 24));
        o.layers = vec![Layer::All];
    });
    for name in [
        "imf2k",
        "imf4k@6.3",
        "imf8k",
        "imf2k-rev",
        "imf4k-rev@4",
        "imf8k-rev",
    ] {
        accepted(name, &rgb10, |_| {});
    }
    let sub = Image {
        components: vec![
            plane(96, 64, 10, 1),
            plane(48, 64, 10, 2),
            plane(48, 64, 10, 3),
        ],
    };
    accepted("imf2k-rev", &sub, |o| {
        o.subsampling = vec![(1, 1), (2, 1), (2, 1)]
    });
    accepted("broadcast-reversible@6", &sub, |o| {
        o.subsampling = vec![(1, 1), (2, 1), (2, 1)]
    });
}

#[test]
fn byte_budgets_hold() {
    let mut seed = 12345u32;
    let noisy = Image {
        components: (0..3)
            .map(|_| Component {
                width: 512,
                height: 270,
                precision: 12,
                signed: false,
                data: (0..512 * 270)
                    .map(|_| {
                        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                        ((seed >> 16) & 4095) as i32
                    })
                    .collect(),
            })
            .collect(),
    };
    for (name, fps) in [
        ("cinema2k", 60.0),
        ("cinema4k", 30.0),
        ("cinema2k-scalable", 60.0),
    ] {
        let mut p = Profile::parse(name).unwrap();
        p.fps = Some(fps);
        let o = options(&p, &noisy, |_| {});
        let bytes = profile::encode(&noisy, &o, &p).unwrap();
        let cap = p.frame_bytes().unwrap();
        assert!(bytes.len() as f64 <= cap, "{name}");
        let report = profile::check(&bytes, Some(p)).unwrap();
        assert!(report.violations.is_empty(), "{:?}", report.violations);
    }
    let mut p = Profile::parse("cinema2k").unwrap();
    p.fps = Some(48.0);
    let bytes = profile::encode(&noisy, &options(&p, &noisy, |_| {}), &p).unwrap();
    assert!(
        bytes.len() <= 651041 && bytes.len() > 600000,
        "{}",
        bytes.len()
    );
    p.fps = Some(61.0);
    let e = profile::encode(&noisy, &options(&p, &noisy, |_| {}), &p)
        .unwrap_err()
        .to_string();
    assert!(e.contains("frames per second"), "{e}");

    let rgb10 = image(96, 64, 10, 3);
    let mut p = Profile::parse("imf2k@2.1").unwrap();
    p.fps = Some(5000.0);
    let bytes = profile::encode(&rgb10, &options(&p, &rgb10, |_| {}), &p).unwrap();
    assert!(bytes.len() as f64 <= 200e6 / 8.0 / 5000.0);
    p.fps = Some(8000.0);
    let e = profile::encode(&rgb10, &options(&p, &rgb10, |_| {}), &p)
        .unwrap_err()
        .to_string();
    assert!(e.contains("Msamples/s"), "{e}");
    let p = Profile::parse("broadcast-single@3").unwrap();
    let e = profile::encode(&rgb10, &options(&p, &rgb10, |_| {}), &p)
        .unwrap_err()
        .to_string();
    assert!(e.contains("frame rate"), "{e}");
    let mut p = Profile::parse("broadcast-reversible@6").unwrap();
    p.fps = Some(25000.0);
    let e = profile::encode(&rgb10, &options(&p, &rgb10, |_| {}), &p)
        .unwrap_err()
        .to_string();
    assert!(e.contains("bytes"), "{e}");
}

#[test]
fn profiles_refuse_what_they_forbid() {
    let c12 = image(96, 64, 12, 3);
    let rgb8 = image(96, 64, 8, 3);
    let rgb10 = image(96, 64, 10, 3);
    let roi = Some(Roi {
        shapes: vec![Shape::Rect {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        }],
        components: Vec::new(),
        ..Roi::default()
    });
    rejected(
        "cinema2k",
        &c12,
        |o| o.progression = Progression::Lrcp,
        "LRCP",
    );
    rejected("cinema2k", &c12, |o| o.tile_size = Some((48, 32)), "tiling");
    rejected(
        "cinema2k",
        &c12,
        |o| o.layers = vec![Layer::Fraction(0.5), Layer::Bytes(1 << 20)],
        "quality layers",
    );
    rejected("cinema2k", &c12, |o| o.block = (6, 6), "code-blocks");
    rejected("cinema2k", &c12, |o| o.modes = BlockStyle(1), "style");
    rejected("cinema2k", &c12, |o| o.roi = roi.clone(), "RGN");
    rejected("cinema2k", &c12, |o| o.packed = Some(Packed::Main), "PPM");
    rejected("cinema2k", &c12, |o| o.tlm = false, "TLM");
    rejected("cinema2k", &c12, |o| o.tile_parts = None, "tile-parts");
    rejected("cinema2k", &c12, |o| o.levels = 6, "decomposition levels");
    rejected(
        "cinema2k",
        &c12,
        |o| {
            o.poc = vec![primejpeg::codestream::PocEntry {
                resolution_start: 0,
                component_start: 0,
                layer_end: 1,
                resolution_end: 6,
                component_end: 3,
                progression: Progression::Cprl,
            }]
        },
        "POC",
    );
    rejected("cinema2k", &rgb8, |_| {}, "12 bits");
    rejected("cinema2k", &image(96, 64, 12, 1), |_| {}, "components");
    rejected("cinema4k", &c12, |o| o.poc.clear(), "POC");
    rejected("cinema4k", &c12, |o| o.levels = 0, "decomposition levels");
    rejected("cinema2k-scalable", &c12, |o| o.sop = true, "SOP");
    rejected("cinema2k-scalable", &c12, lossless, "wavelet");
    rejected("cinema4k-scalable", &c12, |o| o.plt = false, "PLT");
    rejected("cinema-lts", &c12, |o| o.eph = false, "SOP and EPH");
    rejected("cinema-lts", &c12, |o| o.levels = 0, "lowest resolution");
    rejected("cinema-lts", &c12, |o| o.modes = BlockStyle(0x08), "style");
    rejected(
        "profile0",
        &rgb8,
        |o| o.tile_size = Some((64, 64)),
        "tiling",
    );
    rejected("profile0", &rgb8, |o| o.origin = (4, 0), "origin");
    rejected("profile0", &rgb8, |o| o.block = (5, 6), "code-blocks");
    rejected("profile0", &rgb8, |o| o.modes = BlockStyle(0x01), "style");
    rejected("profile0", &rgb8, |o| o.packed = Some(Packed::Tile), "PPM");
    rejected(
        "profile0",
        &rgb8,
        |o| o.precincts = vec![(4, 4)],
        "precincts",
    );
    rejected(
        "profile0",
        &image(600, 64, 8, 1),
        |o| o.levels = 1,
        "lowest resolution",
    );
    rejected(
        "profile0",
        &rgb8,
        |o| {
            o.tile_size = Some((128, 128));
            o.overrides.push(encode::Override {
                tile: Some(0),
                component: None,
                coding: encode::Coding {
                    levels: Some(3),
                    ..Default::default()
                },
            });
        },
        "main header only",
    );
    rejected("profile1", &rgb8, |o| o.block = (7, 4), "code-blocks");
    rejected(
        "profile1",
        &rgb8,
        |o| o.tile_size = Some((48, 32)),
        "tiling",
    );
    rejected(
        "broadcast-single",
        &rgb10,
        |o| o.tile_size = Some((48, 32)),
        "tiling",
    );
    rejected(
        "broadcast-multi",
        &image(96, 96, 10, 3),
        |o| o.tile_size = Some((32, 32)),
        "tiling",
    );
    rejected("broadcast-single", &rgb10, lossless, "wavelet");
    rejected(
        "broadcast-reversible@6",
        &rgb10,
        |o| {
            o.reversible = false;
            o.layers = vec![Layer::All];
        },
        "wavelet",
    );
    rejected("broadcast-reversible@5", &rgb10, |_| {}, "mainlevel");
    rejected(
        "broadcast-single",
        &rgb10,
        |o| o.levels = 6,
        "decomposition levels",
    );
    rejected(
        "broadcast-single",
        &rgb10,
        |o| o.block = (4, 4),
        "code-blocks",
    );
    rejected("broadcast-single", &image(96, 64, 16, 3), |_| {}, "bits");
    rejected(
        "broadcast-single",
        &image(96, 64, 8, 5),
        |_| {},
        "components",
    );
    rejected("imf2k", &rgb10, lossless, "wavelet");
    rejected("imf2k-rev", &rgb10, |o| o.reversible = false, "wavelet");
    rejected(
        "imf2k-rev",
        &image(96, 96, 10, 3),
        |o| o.tile_size = Some((32, 32)),
        "tiling",
    );
    rejected("imf2k", &rgb10, |o| o.precincts = vec![(8, 8)], "precincts");
    rejected("imf4k", &rgb10, |o| o.levels = 7, "decomposition levels");
    rejected("imf2k", &rgb10, |o| o.roi = roi.clone(), "RGN");
    rejected("imf2k@1.2", &rgb10, |_| {}, "sublevel");
    rejected("imf2k", &image(96, 64, 10, 4), |_| {}, "components");
    rejected("imf2k", &rgb10, |o| o.modes = BlockStyle(0x40), "HT");
}

#[test]
fn the_checker_lists_every_broken_rule() {
    let img = image(96, 64, 8, 3);
    let opts = Options {
        tile_size: Some((48, 32)),
        progression: Progression::Lrcp,
        layers: vec![Layer::Fraction(0.5), Layer::All],
        sop: true,
        ..Options::default()
    };
    let mut bytes = encode::encode(&img, &opts).unwrap();
    bytes[6..8].copy_from_slice(&3u16.to_be_bytes());
    let report = profile::check(&bytes, None).unwrap();
    let text: Vec<String> = report
        .violations
        .iter()
        .map(|v| format!("{} {}", v.rule, v.detail))
        .collect();
    assert_eq!(
        report.profile.map(|p| p.family),
        Some(profile::Family::Cinema2k)
    );
    for want in [
        "tiling",
        "12 bits",
        "quality layers",
        "code-blocks",
        "precincts",
        "LRCP",
        "TLM",
        "tile-parts",
        "Scod",
    ] {
        assert!(
            text.iter().any(|t| t.contains(want)),
            "missing {want}: {text:#?}"
        );
    }
    assert!(text.iter().all(|t| t.starts_with("Table A.46")));
    let wanted = profile::check(&bytes, Some(Profile::parse("imf2k").unwrap())).unwrap();
    assert!(
        wanted
            .violations
            .iter()
            .any(|v| v.detail.contains("Rsiz is 0x0003"))
    );
    let plain = encode::encode(&img, &Options::default()).unwrap();
    assert!(profile::check(&plain, None).unwrap().violations.is_empty());
    let labelled = Options {
        rsiz: 3,
        ..Options::default()
    };
    let e = encode::encode(&img, &labelled).unwrap_err().to_string();
    assert!(e.contains("refusing"), "{e}");
}

#[test]
fn profile_names_round_trip() {
    for name in [
        "profile0",
        "profile1",
        "cinema2k",
        "cinema4k",
        "cinema2k-scalable",
        "cinema4k-scalable",
        "cinema-lts",
        "broadcast-single@3",
        "broadcast-multi@11",
        "broadcast-reversible@7",
        "imf2k@5.3",
        "imf4k-rev@7.4",
        "imf8k-ht@9.6",
    ] {
        let p = Profile::parse(name).unwrap();
        assert_eq!(p.name(), name);
        let q = Profile::from_rsiz(p.rsiz()).unwrap();
        assert_eq!(q.rsiz(), p.rsiz());
        assert_eq!(q.family, p.family);
    }
    assert_eq!(Profile::parse("imf4k-rev@6.2").unwrap().rsiz(), 0x0826);
    assert_eq!(Profile::parse("broadcast-multi@4").unwrap().rsiz(), 0x0204);
    assert!(Profile::parse("cinema3k").is_err());
    assert!(Profile::parse("cinema2k-ht").is_err());
}

#[test]
fn rules_of_ones_own_are_checked() {
    use primejpeg::profile::Rules;
    let rules = Rules::parse("# house\nreversible = yes\nlevels = 2-4\nblock = 32x32\nsop = yes\n")
        .unwrap();
    assert!(Rules::parse("colour = blue").is_err());
    let image = Image {
        components: vec![Component {
            width: 40,
            height: 30,
            precision: 8,
            signed: false,
            data: (0..1200).map(|i| i % 251).collect(),
        }],
    };
    let good = encode::encode(
        &image,
        &Options {
            levels: 3,
            block: (5, 5),
            sop: true,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(rules.check(&good).unwrap(), []);
    let bad = encode::encode(&image, &Options::default()).unwrap();
    let broken: Vec<&str> = rules.check(&bad).unwrap().iter().map(|v| v.rule).collect();
    assert_eq!(broken, ["sop", "levels", "block"]);
}
