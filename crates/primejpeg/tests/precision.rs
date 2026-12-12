//! Reversible coding of components of 30 to 32 bits, which the coefficients outgrow 32-bit
//! integers for.

use primejpeg::Document;
use primejpeg::api::{Region, View};
use primejpeg::codestream::BlockStyle;
use primejpeg::codestream::part2::{Atk, LiftingStep, NltKind};
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Extensions, Options};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The least and greatest sample of `bits` bits.
fn range(bits: u8, signed: bool) -> (i64, i64) {
    match signed {
        true => (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1),
        false => (0, (1i64 << bits) - 1),
    }
}

/// Noise over the whole range, its extremes among it, or a smooth surface over it; a sample
/// is kept as its bit pattern, as an unsigned one of 32 bits has to be.
fn picture(w: u32, h: u32, n: usize, bits: u8, signed: bool, smooth: bool, seed: u64) -> Image {
    let (lo, hi) = range(bits, signed);
    let span = (hi - lo) as f64;
    let mut rng = Rng(seed | 1);
    let components = (0..n)
        .map(|c| {
            let data = (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f64, (i / w) as f64);
                    let v = match smooth {
                        true => {
                            let t = 0.5
                                + 0.3 * ((x + 7.0 * c as f64) / 9.0).sin() * (y / 13.0).cos()
                                + 0.2 * (x - y) / (w + h) as f64;
                            lo + (t.clamp(0.0, 1.0) * span) as i64
                        }
                        false => match rng.next() % 16 {
                            0 => lo,
                            1 => hi,
                            _ => lo + (rng.next() % (hi - lo + 1) as u64) as i64,
                        },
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
        })
        .collect();
    Image { components }
}

fn crop(image: &Image, r: Region) -> Image {
    let components = image
        .components
        .iter()
        .map(|c| Component {
            width: r.width,
            height: r.height,
            data: (r.y..r.y + r.height)
                .flat_map(|y| {
                    let at = (y * c.width + r.x) as usize;
                    c.data[at..at + r.width as usize].iter().copied()
                })
                .collect(),
            ..*c
        })
        .collect();
    Image { components }
}

/// Every component's rows as stripes hand them over, joined.
fn stripes(doc: &Document, cs: &[u8], view: &View) -> Image {
    let mut out: Option<Image> = None;
    doc.decode_view_stripes(cs, view, &mut |s| {
        match &mut out {
            None => out = Some(s.clone()),
            Some(o) => {
                for (o, s) in o.components.iter_mut().zip(&s.components) {
                    o.data.extend_from_slice(&s.data);
                    o.height += s.height;
                }
            }
        }
        Ok(())
    })
    .unwrap();
    out.unwrap()
}

fn with_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

/// Codes `image` losslessly with `opts`, and decodes it whole, in stripes, over a region,
/// on one thread and at reduced sizes, each way agreeing with the others.
fn check(what: &str, image: &Image, opts: &Options) {
    let cs = encode::encode(image, opts).unwrap_or_else(|e| panic!("{what}: {e}"));
    let doc = Document::parse(&cs).unwrap();
    let got = doc.decode(&cs).unwrap();
    assert!(got == *image, "{what}: whole");
    assert!(
        stripes(&doc, &cs, &View::default()) == *image,
        "{what}: stripes"
    );
    let alone = with_threads(1, || doc.decode(&cs).unwrap());
    assert!(alone == *image, "{what}: one thread");
    let (w, h) = (image.components[0].width, image.components[0].height);
    let r = Region {
        x: w / 3,
        y: h / 4,
        width: w / 2,
        height: h / 2,
    };
    let view = View {
        region: Some(r),
        ..View::default()
    };
    assert!(
        doc.decode_view(&cs, &view).unwrap() == crop(image, r),
        "{what}: region"
    );
    assert!(
        stripes(&doc, &cs, &view) == crop(image, r),
        "{what}: region stripes"
    );
    for reduce in 1..=opts.levels.min(2) as u32 {
        let view = View {
            reduce,
            ..View::default()
        };
        let small = doc.decode_view(&cs, &view).unwrap();
        assert!(
            stripes(&doc, &cs, &view) == small,
            "{what}: reduce {reduce} stripes"
        );
        let s = &small.components[0];
        let r = Region {
            x: s.width / 4,
            y: s.height / 3,
            width: s.width / 2,
            height: s.height / 2,
        };
        let part = View {
            reduce,
            region: Some(Region {
                x: r.x << reduce,
                y: r.y << reduce,
                width: r.width << reduce,
                height: r.height << reduce,
            }),
            ..View::default()
        };
        let got = doc.decode_view(&cs, &part).unwrap();
        assert!(got == crop(&small, r), "{what}: reduce {reduce} region");
    }
}

/// The block coders a stream is saved with: classic, and HT in the Plus edition.
fn styles() -> Vec<BlockStyle> {
    vec![BlockStyle(0)]
}

/// The reversible 5/3 kernel as an ATK marker segment gives it.
fn kernel_53() -> Atk {
    let step = |epsilon, beta: f64, c: f64| LiftingStep {
        offset: None,
        epsilon,
        beta,
        coeffs: vec![c],
    };
    Atk {
        index: 2,
        reversible: true,
        whole_sample: true,
        odd_first: false,
        symmetric_extension: true,
        k: 1.0,
        steps: vec![step(2, 2.0, 1.0), step(1, 1.0, -1.0)],
    }
}

#[test]
fn deep_components_round_trip() {
    let mut seed = 1;
    for bits in [30, 31, 32] {
        for signed in [false, true] {
            for smooth in [false, true] {
                for (levels, modes) in [(0, BlockStyle(0)), (3, BlockStyle(0))] {
                    seed += 1;
                    let image = picture(67, 45, 1, bits, signed, smooth, seed);
                    let opts = Options {
                        levels,
                        modes,
                        ..Options::default()
                    };
                    let what = format!(
                        "{bits} bits signed {signed} smooth {smooth} levels {levels} {modes:?}"
                    );
                    check(&what, &image, &opts);
                }
            }
        }
    }
}

#[test]
fn deep_components_round_trip_in_tiles_and_wide_blocks() {
    for (bits, signed) in [(32, false), (31, true), (30, false)] {
        for modes in styles() {
            let image = picture(150, 97, 2, bits, signed, false, bits as u64 + 9);
            let opts = Options {
                levels: 3,
                modes,
                tile_size: Some((64, 48)),
                ..Options::default()
            };
            check(&format!("{bits} {signed} {modes:?} tiles"), &image, &opts);
            let opts = Options {
                levels: 2,
                modes,
                block: (5, 3),
                ..Options::default()
            };
            check(
                &format!("{bits} {signed} {modes:?} 128x32 blocks"),
                &image,
                &opts,
            );
        }
    }
}

#[test]
fn deep_colour_and_kernels_round_trip() {
    for bits in [29, 30, 32] {
        for modes in styles() {
            let image = picture(53, 38, 3, bits, false, false, 77 + bits as u64);
            let opts = Options {
                levels: 4,
                modes,
                ..Options::default()
            };
            check(&format!("{bits} colour {modes:?}"), &image, &opts);
            let opts = Options {
                levels: 3,
                modes,
                mct: Some(false),
                part2: Extensions {
                    kernel: Some(kernel_53()),
                    ..Extensions::default()
                },
                ..Options::default()
            };
            check(&format!("{bits} kernel {modes:?}"), &image, &opts);
        }
    }
}

#[test]
fn float_bits_round_trip_through_the_sign_magnitude_transform() {
    let mut rng = Rng(99);
    let floats: Vec<f32> = (0..71 * 33)
        .map(|i| match i % 9 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::MAX,
            3 => -f32::MIN_POSITIVE,
            4 => f32::from_bits(rng.next() as u32),
            _ => ((i as f32) / 40.0).sin() * 1e3 - (i % 5) as f32,
        })
        .collect();
    let image = Image {
        components: vec![Component {
            width: 71,
            height: 33,
            precision: 32,
            signed: true,
            data: floats.iter().map(|f| f.to_bits() as i32).collect(),
        }],
    };
    for modes in styles() {
        let opts = Options {
            levels: 4,
            modes,
            part2: Extensions {
                nlt: Some(NltKind::SignMagnitude),
                ..Extensions::default()
            },
            ..Options::default()
        };
        check(&format!("floats {modes:?}"), &image, &opts);
    }
}

#[test]
fn deep_and_shallow_routes_agree_at_reduced_sizes() {
    // Samples of 20 bits coded as 32-bit ones lift to the same coefficients, which the 64-bit
    // route must take to the same reduced pictures the 32-bit one does. They keep clear of
    // the 20-bit range, which would clip lowest bands it does not hold.
    let mut small = picture(91, 57, 1, 18, true, false, 5);
    small.components[0].precision = 20;
    let mut deep = small.clone();
    deep.components[0].precision = 32;
    for modes in styles() {
        let opts = Options {
            levels: 4,
            modes,
            ..Options::default()
        };
        let a = encode::encode(&small, &opts).unwrap();
        let b = encode::encode(&deep, &opts).unwrap();
        let (da, db) = (Document::parse(&a).unwrap(), Document::parse(&b).unwrap());
        for reduce in 0..=3 {
            let view = View {
                reduce,
                ..View::default()
            };
            let mut want = da.decode_view(&a, &view).unwrap();
            want.components[0].precision = 32;
            assert!(
                db.decode_view(&b, &view).unwrap() == want,
                "{modes:?} reduce {reduce}"
            );
        }
    }
}

#[test]
fn deep_components_take_layers_and_lossy_coding() {
    use primejpeg::encode::Layer;
    let image = picture(64, 48, 1, 32, false, true, 3);
    for modes in styles() {
        // Layers of a reversible stream: the first a part of it, all of them the picture.
        let opts = Options {
            levels: 3,
            modes,
            layers: vec![Layer::Fraction(0.3), Layer::All],
            ..Options::default()
        };
        let cs = encode::encode(&image, &opts).unwrap();
        let doc = Document::parse(&cs).unwrap();
        assert!(doc.decode(&cs).unwrap() == image, "{modes:?} layers");
        let first = View {
            layers: Some(1),
            ..View::default()
        };
        doc.decode_view(&cs, &first).unwrap();
        // The irreversible wavelet: close in proportion to the range.
        let opts = Options {
            reversible: false,
            levels: 3,
            modes,
            step: Some(1.0 / 4096.0),
            ..Options::default()
        };
        let cs = encode::encode(&image, &opts).unwrap();
        let got = Document::parse(&cs).unwrap().decode(&cs).unwrap();
        let worst = got.components[0]
            .data
            .iter()
            .zip(&image.components[0].data)
            .map(|(&a, &b)| (a as u32 as f64 - b as u32 as f64).abs())
            .fold(0.0, f64::max);
        assert!(worst < 2f64.powi(32) / 256.0, "{modes:?} lossy: {worst}");
    }
}
