use std::path::{Path, PathBuf};

use excalibur::Document;
use excalibur::api::{self, EncodeSettings, Region, View};
use excalibur::codestream::{BlockStyle, ComponentSiz, Progression, Siz};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};

fn files() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let mut v = Vec::new();
    for dir in ["conformance/input/conformance", "fixtures"] {
        if let Ok(rd) = std::fs::read_dir(root.join(dir)) {
            for e in rd.flatten() {
                let p = e.path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                if ["j2k", "j2c", "jp2", "jph", "jpx"].contains(&ext) {
                    v.push(p);
                }
            }
        }
    }
    v.sort();
    v
}

fn cut(c: &Component, x0: u32, y0: u32, x1: u32, y1: u32) -> Vec<i32> {
    (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| c.data[(y * c.width + x) as usize]))
        .collect()
}

fn reduced(v: u32, d: u32, r: u32) -> u32 {
    v.div_ceil(d).div_ceil(1 << r)
}

type Case = (
    &'static str,
    (u32, u32),
    &'static [(u8, u8)],
    Option<(u32, u32)>,
    Progression,
    bool,
    u8,
    &'static [(u8, u8)],
    u8,
);

const CASES: &[Case] = &[
    (
        "rev-sub-tiles-rpcl",
        (3, 1),
        &[(1, 1), (2, 2), (3, 1)],
        Some((48, 40)),
        Progression::Rpcl,
        true,
        0,
        &[(5, 5), (4, 4)],
        4,
    ),
    (
        "irr-origin-lrcp",
        (5, 7),
        &[],
        None,
        Progression::Lrcp,
        false,
        0,
        &[(6, 6)],
        5,
    ),
    (
        "rev-one-level-rlcp",
        (9, 0),
        &[],
        Some((100, 157)),
        Progression::Rlcp,
        true,
        0,
        &[],
        1,
    ),
    (
        "irr-modes-lrcp",
        (0, 3),
        &[],
        None,
        Progression::Lrcp,
        false,
        0x3F,
        &[(6, 5)],
        2,
    ),
];

fn synthetic(
    (name, (x0, y0), subs, tiles, order, reversible, modes, precincts, levels): Case,
) -> (String, Vec<u8>) {
    let (w, h) = (211u32, 157u32);
    let components = (0..3)
        .map(|c| {
            let (dx, dy) = subs.get(c).map_or((1, 1), |&(x, y)| (x as u32, y as u32));
            let cw = (x0 + w).div_ceil(dx) - x0.div_ceil(dx);
            let ch = (y0 + h).div_ceil(dy) - y0.div_ceil(dy);
            Component {
                width: cw,
                height: ch,
                precision: 8,
                signed: false,
                data: (0..cw * ch)
                    .map(|i| {
                        let (x, y) = (i % cw, i / cw);
                        (((x * 7 + y * 3 + c as u32 * 40) ^ (x * y / 9)) & 255) as i32
                    })
                    .collect(),
            }
        })
        .collect();
    let opts = Options {
        reversible,
        levels,
        origin: (x0, y0),
        tile_size: tiles,
        subsampling: subs.to_vec(),
        precincts: precincts.to_vec(),
        progression: order,
        modes: BlockStyle(modes),
        block: (5, 5),
        ..Options::default()
    };
    (
        name.into(),
        encode::encode(&Image { components }, &opts).unwrap(),
    )
}

fn samples() -> Vec<(String, Vec<u8>)> {
    files()
        .into_iter()
        .map(|p| (p.display().to_string(), std::fs::read(&p).unwrap()))
        .chain(CASES.iter().copied().map(synthetic))
        .collect()
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as u32
    }

    fn span(&mut self, n: u32) -> (u32, u32) {
        let at = self.below(n);
        let cap = if self.below(2) == 0 { 48 } else { n - at };
        (at, 1 + self.below(cap.min(n - at)))
    }

    fn region(&mut self, w: u32, h: u32) -> Region {
        let (x, width) = self.span(w);
        let (y, height) = self.span(h);
        Region {
            x,
            y,
            width,
            height,
        }
    }
}

fn window(s: &Siz, (dx, dy): (u32, u32), reduce: u32, r: Region) -> (u32, u32, u32, u32) {
    let (ax0, ay0) = (s.x0 + r.x, s.y0 + r.y);
    let (ax1, ay1) = ((ax0 + r.width).min(s.width), (ay0 + r.height).min(s.height));
    let (ox, oy) = (reduced(s.x0, dx, reduce), reduced(s.y0, dy, reduce));
    (
        reduced(ax0, dx, reduce) - ox,
        reduced(ay0, dy, reduce) - oy,
        reduced(ax1, dx, reduce) - ox,
        reduced(ay1, dy, reduce) - oy,
    )
}

#[test]
fn region_decode_matches_cropped_full_decode() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (name, data) in samples() {
        let Ok(doc) = Document::parse(&data) else {
            continue;
        };
        let info = doc.info();
        let s = &doc.codestream.siz;
        let reduces: &[u32] = match info.width as u64 * info.height as u64 {
            0..=1_000_000 => &[0, 1, 3],
            1_000_001..=4_000_000 => &[1, 2],
            _ => &[2, 4],
        };
        let least =
            |f: fn(&ComponentSiz) -> u8| s.components.iter().map(|c| f(c) as u32).min().unwrap();
        let sampling = (least(|c| c.dx), least(|c| c.dy));
        for &reduce in reduces.iter().filter(|&&r| r <= info.levels as u32) {
            let Ok(full) = doc.decode_reduced(&data, reduce) else {
                continue;
            };
            let rendered = doc.render_reduced(&data, reduce).ok();
            for _ in 0..12 {
                let region = rng.region(info.width, info.height);
                let view = View {
                    reduce,
                    layers: None,
                    region: Some(region),
                };
                let at = format!("{name} reduce {reduce} {region:?}");
                let part = doc
                    .decode_view(&data, &view)
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
                for (j, (f, p)) in full.components.iter().zip(&part.components).enumerate() {
                    let z = &s.components[j.min(s.components.len() - 1)];
                    let (x0, y0, x1, y1) = window(s, (z.dx as u32, z.dy as u32), reduce, region);
                    assert_eq!(
                        (p.width, p.height),
                        (x1 - x0, y1 - y0),
                        "{at} component {j}"
                    );
                    assert_eq!(doc.view_size(&view, Some(j)).unwrap(), (p.width, p.height));
                    assert!(
                        cut(f, x0, y0, x1, y1) == p.data,
                        "{at} component {j} differs"
                    );
                }
                let Some(rf) = &rendered else {
                    continue;
                };
                let rp = doc.render_view(&data, &view).unwrap();
                let (x0, y0, x1, y1) = window(s, sampling, reduce, region);
                assert_eq!((rp.width, rp.height), (x1 - x0, y1 - y0), "{at} render");
                assert_eq!(doc.view_size(&view, None).unwrap(), (rp.width, rp.height));
                for (f, p) in rf.image.components.iter().zip(&rp.image.components) {
                    assert!(cut(f, x0, y0, x1, y1) == p.data, "{at} render differs");
                }
            }
        }
    }
}

fn gradient(w: u32, h: u32) -> Image {
    let comp = |k: u32| Component {
        width: w,
        height: h,
        precision: 8,
        signed: false,
        data: (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                (((x * 7 + y * 3 + k * 40) ^ (x * y / 9)) & 255) as i32
            })
            .collect(),
    };
    Image {
        components: (0..3).map(comp).collect(),
    }
}

fn mse(a: &Image, b: &Image) -> f64 {
    let mut sum = 0.0;
    let mut n = 0.0;
    for (x, y) in a.components.iter().zip(&b.components) {
        for (p, q) in x.data.iter().zip(&y.data) {
            sum += ((p - q) as f64).powi(2);
            n += 1.0;
        }
    }
    sum / n
}

#[test]
fn quality_layers_refine_and_regions_cut_tiles() {
    let image = gradient(200, 150);
    for order in ["LRCP", "RPCL", "CPRL"] {
        let settings = EncodeSettings {
            rates: vec![0.5, 1.5, 4.0],
            tiles: Some((64, 64)),
            order: Some(api::parse_order(order).unwrap()),
            ..Default::default()
        };
        let file = api::encode_image(&image, &settings).unwrap();
        let doc = Document::parse(&file).unwrap();
        assert_eq!(doc.info().layers, 3);
        let full = doc.decode(&file).unwrap();
        let errors: Vec<f64> = (1..=3)
            .map(|l| {
                let v = View {
                    layers: Some(l),
                    ..Default::default()
                };
                mse(&doc.decode_view(&file, &v).unwrap(), &image)
            })
            .collect();
        assert!(
            errors[0] > errors[1] && errors[1] > errors[2],
            "{order}: {errors:?}"
        );
        assert_eq!(errors[2], mse(&full, &image));
        let v = View {
            reduce: 1,
            layers: Some(2),
            region: Some(Region {
                x: 70,
                y: 10,
                width: 60,
                height: 100,
            }),
        };
        let part = doc.decode_view(&file, &v).unwrap();
        let whole = doc
            .decode_view(
                &file,
                &View {
                    region: None,
                    ..v.clone()
                },
            )
            .unwrap();
        assert_eq!(part.components[0].width, 30);
        assert_eq!(
            part.components[0].data,
            cut(&whole.components[0], 35, 5, 65, 55)
        );
    }
}

#[test]
fn layer_limit_matches_openjpeg() {
    let Ok(out) = std::process::Command::new("opj_decompress")
        .arg("-h")
        .output()
    else {
        return;
    };
    let _ = out;
    let image = gradient(160, 120);
    let file = api::encode_image(
        &image,
        &EncodeSettings {
            rates: vec![0.4, 1.0, 3.0],
            order: Some(api::parse_order("RLCP").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    let dir = std::env::temp_dir().join(format!("excalibur-view-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.j2k");
    std::fs::write(&input, &file).unwrap();
    let doc = Document::parse(&file).unwrap();
    for l in 1..=2u16 {
        let out = dir.join(format!("l{l}.pgx"));
        let ok = std::process::Command::new("opj_decompress")
            .args(["-i", input.to_str().unwrap(), "-o", out.to_str().unwrap()])
            .args(["-l", &l.to_string()])
            .output()
            .unwrap()
            .status
            .success();
        assert!(ok);
        let ours = doc
            .decode_view(
                &file,
                &View {
                    layers: Some(l),
                    ..Default::default()
                },
            )
            .unwrap();
        for (c, comp) in ours.components.iter().enumerate() {
            let pgx = dir.join(format!("l{l}_{c}.pgx"));
            let data = std::fs::read(&pgx).unwrap();
            let nl = data.iter().position(|&b| b == b'\n').unwrap();
            let theirs = &data[nl + 1..];
            let worst = comp
                .data
                .iter()
                .zip(theirs)
                .map(|(&a, &b)| (a - b as i32).abs())
                .max()
                .unwrap();
            assert!(worst <= 2, "layer {l} component {c}: off by {worst}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_and_rgba() {
    let image = gradient(5, 4);
    let comps: Vec<&Component> = image.components.iter().collect();
    let mut planar = vec![0u8; api::packed_len(&comps, 8)];
    api::pack(&comps, 8, false, &mut planar).unwrap();
    let mut inter = vec![0u8; planar.len()];
    api::pack(&comps, 8, true, &mut inter).unwrap();
    assert_eq!(inter[3 * 7 + 2], planar[2 * 20 + 7]);
    let mut wide = vec![0u8; api::packed_len(&comps, 16)];
    api::pack(&comps, 16, true, &mut wide).unwrap();
    assert_eq!(u16::from_ne_bytes([wide[2], wide[3]]), inter[1] as u16);
    let back = api::image_from_samples(
        5,
        4,
        3,
        8,
        false,
        true,
        &inter.iter().map(|&b| b as i32).collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(back, image);
}

#[test]
#[ignore = "timing, needs an idle machine"]
fn small_window_of_a_large_tile_decodes_faster_than_the_image() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/input/conformance/zoo1.jp2");
    let (true, Ok(data)) = (cfg!(not(debug_assertions)), std::fs::read(path)) else {
        return;
    };
    let doc = Document::parse(&data).unwrap();
    let view = View {
        region: Some(Region {
            x: 1800,
            y: 1200,
            width: 256,
            height: 256,
        }),
        ..Default::default()
    };
    let best = |run: &dyn Fn()| {
        (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                run();
                t.elapsed()
            })
            .min()
            .unwrap()
    };
    let full = best(&|| drop(doc.decode(&data).unwrap()));
    let part = best(&|| drop(doc.decode_view(&data, &view).unwrap()));
    assert!(part * 4 < full, "window {part:?}, image {full:?}");
}
