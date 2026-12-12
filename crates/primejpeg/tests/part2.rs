use primejpeg::codestream::markers::{ADS, ATK, CBD, DCO, DFS, MCC, MCO, MCT, NLT, VMS};
use primejpeg::codestream::part2::{Atk, Dfs, LiftingStep, NltKind, Part2, Vms};
use primejpeg::codestream::{BlockStyle, Progression};
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, DetailSplits, Extensions, Mct, MctKind, Options};
use primejpeg::{Codestream, Document};

type Case = (&'static str, u16, Vec<u8>, fn(&Part2) -> bool);

fn base() -> Vec<u8> {
    let plane = |k: i32| Component {
        width: 16,
        height: 12,
        precision: 8,
        signed: false,
        data: (0..192).map(|i| (i * 7 + k * 50) & 255).collect(),
    };
    let image = Image {
        components: (0..3).map(plane).collect(),
    };
    encode::encode(&image, &Options::default()).unwrap()
}

fn with_segment(marker: u16, body: &[u8]) -> Vec<u8> {
    let cs = base();
    let sot = cs.windows(2).position(|w| w == [0xFF, 0x90]).unwrap();
    let mut out = cs[..sot].to_vec();
    out.extend(marker.to_be_bytes());
    out.extend((body.len() as u16 + 2).to_be_bytes());
    out.extend(body);
    out.extend(&cs[sot..]);
    out
}

fn fixed(v: f64) -> [u8; 3] {
    let f = (v.fract() * 65536.0) as u16;
    [v as u8, (f >> 8) as u8, f as u8]
}

fn gamma() -> Vec<u8> {
    let mut b = vec![0, 0, 7, 1];
    for v in [2.2, 4.5, 0.018, 1.099, 0.099] {
        b.extend(fixed(v));
    }
    b
}

fn lut() -> Vec<u8> {
    let mut b = vec![0xFF, 0xFF, 7, 2, 0, 3];
    b.extend(0u32.to_be_bytes());
    b.extend(u32::MAX.to_be_bytes());
    b.extend([16, 0, 0, 0x55, 0x55, 0xAA, 0xAA, 0xFF, 0xFF]);
    b
}

#[test]
fn main_header_segments_parse() {
    let cases: Vec<Case> = vec![
        ("DFS", DFS, vec![0, 1, 3, 0b0110_0100], |p| {
            p.dfs
                == [Dfs {
                    index: 1,
                    splits: vec![1, 2, 1],
                }]
        }),
        ("ADS", ADS, vec![2, 2, 0b0110_0000, 1, 0b1100_0000], |p| {
            p.ads.len() == 1 && p.ads[0].sublevels == [1, 2] && p.ads[0].structure == [3]
        }),
        ("CBD", CBD, vec![0x80, 3, 0x87], |p| {
            p.cbd
                .as_ref()
                .is_some_and(|c| c.count == 3 && c.depth(2) == (8, true))
        }),
        ("MCT", MCT, vec![0, 0, 0x01, 0x00, 0, 0, 0, 1, 0, 2], |p| {
            p.mct.len() == 1 && p.mct[0].data == [0, 1, 0, 2]
        }),
        ("MCC", MCC, vec![0, 0, 3, 0, 1, 9], |p| {
            p.mcc.len() == 1 && p.mcc[0].index == 3 && p.mcc[0].data == [9]
        }),
        ("MCO", MCO, vec![2, 1, 3], |p| {
            p.mco.as_deref() == Some(&[1, 3][..])
        }),
        (
            "NLT gamma",
            NLT,
            gamma(),
            |p| matches!(p.nlt[..], [ref n] if n.precision == 8 && matches!(n.kind, NltKind::Gamma { e, .. } if (e - 2.2).abs() < 1e-3)),
        ),
        (
            "NLT table",
            NLT,
            lut(),
            |p| matches!(&p.nlt[0].kind, NltKind::Lut { bits: 16, values, .. } if values == &[0, 0x5555, 0xAAAA, 0xFFFF]),
        ),
        ("NLT sign", NLT, vec![0, 1, 0x87, 3], |p| {
            p.nlt[0].signed && p.nlt[0].kind == NltKind::SignMagnitude
        }),
        ("DCO", DCO, vec![1, 0, 1, 0xFF, 0xFF, 0x80, 0], |p| {
            p.dco.as_deref() == Some(&[1.0, -1.0, -32768.0][..])
        }),
        ("VMS", VMS, vec![0, 2, 0x83, 4, 5, 6, 7], |p| {
            p.vms
                == [Vms {
                    component: 2,
                    min_level: 3,
                    respect_blocks: true,
                    window: 4,
                    bits_retained: 5,
                    alpha: 6,
                    beta: 7,
                }]
        }),
    ];
    for (name, marker, body, check) in cases {
        let cs = with_segment(marker, &body);
        let parsed = Codestream::parse(&cs).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(check(&parsed.main.part2), "{name}: {:?}", parsed.main.part2);
        if let Ok(doc) = Document::parse(&cs) {
            let _ = doc.decode(&cs);
        }
        for cut in 0..body.len() {
            let cs = with_segment(marker, &body[..cut]);
            if let Ok(doc) = Document::parse(&cs) {
                let _ = doc.decode(&cs);
            }
        }
    }
}

#[test]
fn bad_part2_values_are_errors() {
    for (name, marker, body) in [
        ("ATK index below 2", ATK, vec![0x00, 0x01]),
        ("CBD without components", CBD, vec![0, 0]),
        ("NLT type", NLT, vec![0, 0, 7, 9]),
        (
            "NLT table bits",
            NLT,
            vec![0, 0, 7, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 33],
        ),
        ("DCO type", DCO, vec![7, 0, 0, 0]),
    ] {
        assert!(
            Codestream::parse(&with_segment(marker, &body)).is_err(),
            "{name}"
        );
    }
}

fn smooth(w: u32, h: u32, comps: usize, precision: u8, signed: bool) -> Image {
    let max = (1i64 << precision) - 1;
    let mid = 1i64 << (precision - 1);
    let components = (0..comps)
        .map(|c| Component {
            width: w,
            height: h,
            precision,
            signed,
            data: (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f64, (i / w) as f64);
                    let base =
                        (x / 9.0).sin() * (y / 7.0).cos() * 0.6 + (x + y) / (w + h) as f64 * 0.3;
                    let tint = ((x * 0.31 + c as f64) / 5.0).sin() * 0.08;
                    let noise = ((i as i64 * 7919 + c as i64 * 104_729) % 11 - 5) as f64 / 255.0;
                    let v = ((base + tint + noise) * mid as f64 * 0.9 + mid as f64) as i64;
                    (v.clamp(0, max) - if signed { mid } else { 0 }) as i32
                })
                .collect(),
        })
        .collect();
    Image { components }
}

fn psnr(a: &Image, b: &Image) -> f64 {
    let mut se = 0f64;
    let mut n = 0usize;
    for (x, y) in a.components.iter().zip(&b.components) {
        assert_eq!(x.data.len(), y.data.len());
        se += x
            .data
            .iter()
            .zip(&y.data)
            .map(|(&p, &q)| (p as f64 - q as f64).powi(2))
            .sum::<f64>();
        n += x.data.len();
    }
    let peak = ((1u64 << a.components[0].precision) - 1) as f64;
    10.0 * (peak * peak / (se / n as f64).max(1e-12)).log10()
}

fn lossy() -> Options {
    Options {
        reversible: false,
        step: Some(1.0 / 4096.0),
        ..Options::default()
    }
}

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

fn kernel_97() -> Atk {
    let step = |c: f64| LiftingStep {
        offset: None,
        epsilon: 0,
        beta: 0.0,
        coeffs: vec![c],
    };
    Atk {
        index: 3,
        reversible: false,
        whole_sample: true,
        odd_first: false,
        symmetric_extension: true,
        k: 1.230_174_104_914_001,
        steps: vec![
            step(0.443_506_852_043_971),
            step(0.882_911_075_530_934),
            step(-0.052_980_118_572_961),
            step(-1.586_134_342_059_924),
        ],
    }
}

/// The irreversible 5/3 kernel: the reversible one's lifting without its rounding.
fn kernel_irr53() -> Atk {
    let step = |c: f64| LiftingStep {
        offset: None,
        epsilon: 0,
        beta: 0.0,
        coeffs: vec![c],
    };
    Atk {
        index: 4,
        reversible: false,
        whole_sample: true,
        odd_first: false,
        symmetric_extension: true,
        k: 1.0,
        steps: vec![step(0.25), step(-0.5)],
    }
}

type Encoded = (&'static str, Image, Options, Option<f64>);

fn part2_cases() -> Vec<Encoded> {
    let rgb = smooth(61, 47, 3, 8, false);
    let ext = |o: Options, f: &dyn Fn(&mut Extensions)| {
        let mut o = o;
        f(&mut o.part2);
        o
    };
    let mct = |kind: MctKind| Mct {
        kind,
        components: Vec::new(),
    };
    let ycc = vec![
        vec![0.299, 0.587, 0.114],
        vec![-0.168_736, -0.331_264, 0.5],
        vec![0.5, -0.418_688, -0.081_312],
    ];
    let lift = vec![vec![1, -1, 1], vec![0, 2, 1], vec![1, 1, 0], vec![0, 0, -1]];
    let ramp: Vec<u32> = (0..256).rev().collect();
    let mut four = smooth(40, 33, 4, 10, false);
    four.components[3] = smooth(40, 33, 1, 12, true).components.remove(0);
    let base = Options::default();
    vec![
        (
            "matrix",
            rgb.clone(),
            ext(lossy(), &|e| {
                e.mct = Some(mct(MctKind::Matrix(ycc.clone())))
            }),
            Some(45.0),
        ),
        (
            "lifting",
            rgb.clone(),
            ext(base.clone(), &|e| {
                e.mct = Some(mct(MctKind::Lifting(lift.clone())))
            }),
            None,
        ),
        (
            "dependency reversible",
            rgb.clone(),
            ext(base.clone(), &|e| e.mct = Some(mct(MctKind::Dependency))),
            None,
        ),
        (
            "dependency irreversible",
            rgb.clone(),
            ext(lossy(), &|e| e.mct = Some(mct(MctKind::Dependency))),
            Some(45.0),
        ),
        (
            "wavelet reversible",
            rgb.clone(),
            ext(base.clone(), &|e| e.mct = Some(mct(MctKind::Wavelet(2)))),
            None,
        ),
        (
            "wavelet irreversible",
            rgb.clone(),
            ext(lossy(), &|e| e.mct = Some(mct(MctKind::Wavelet(1)))),
            Some(45.0),
        ),
        (
            "stages reversible",
            rgb.clone(),
            ext(base.clone(), &|e| {
                e.mct = Some(mct(MctKind::Lifting(lift.clone())));
                e.mct_stages = vec![mct(MctKind::Wavelet(1)), mct(MctKind::Dependency)];
            }),
            None,
        ),
        (
            "stages ending irreversible",
            rgb.clone(),
            ext(lossy(), &|e| {
                e.mct = Some(mct(MctKind::Lifting(lift.clone())));
                e.mct_stages = vec![mct(MctKind::Matrix(ycc.clone()))];
            }),
            Some(45.0),
        ),
        (
            "detail splits",
            rgb.clone(),
            ext(base.clone(), &|e| {
                e.detail_splits = Some(DetailSplits {
                    depth: vec![2],
                    splits: Vec::new(),
                })
            }),
            None,
        ),
        (
            "detail splits by structure",
            rgb.clone(),
            ext(lossy(), &|e| {
                e.detail_splits = Some(DetailSplits {
                    depth: vec![3, 2, 1],
                    splits: vec![1, 2, 0, 3, 1, 0, 2, 1, 3],
                })
            }),
            Some(40.0),
        ),
        (
            "collection",
            four,
            ext(base.clone(), &|e| {
                e.mct = Some(Mct {
                    kind: MctKind::Dependency,
                    components: vec![2, 0, 1],
                })
            }),
            None,
        ),
        (
            "nlt table",
            rgb.clone(),
            ext(base.clone(), &|e| {
                e.nlt = Some(NltKind::Lut {
                    dmin: 0.0,
                    dmax: 1.0,
                    bits: 8,
                    values: ramp.clone(),
                })
            }),
            None,
        ),
        (
            "nlt gamma",
            rgb.clone(),
            ext(base.clone(), &|e| {
                e.nlt = Some(NltKind::Gamma {
                    e: 1.0 / 2.4,
                    s: 12.92,
                    t: 0.04045,
                    a: 1.055,
                    b: 0.055,
                })
            }),
            Some(30.0),
        ),
        (
            "nlt sign",
            smooth(33, 29, 2, 16, true),
            ext(base.clone(), &|e| e.nlt = Some(NltKind::SignMagnitude)),
            None,
        ),
        (
            "dco",
            rgb.clone(),
            ext(base.clone(), &|e| e.dco = vec![100, -7, 300]),
            None,
        ),
        (
            "kernel reversible",
            rgb.clone(),
            ext(base.clone(), &|e| e.kernel = Some(kernel_53())),
            None,
        ),
        (
            "kernel irreversible",
            rgb.clone(),
            ext(lossy(), &|e| e.kernel = Some(kernel_97())),
            Some(45.0),
        ),
        (
            "splits reversible",
            rgb.clone(),
            ext(
                Options {
                    levels: 4,
                    ..base.clone()
                },
                &|e| e.splits = vec![1, 2, 3, 2],
            ),
            None,
        ),
        (
            "splits irreversible",
            rgb.clone(),
            ext(lossy(), &|e| e.splits = vec![3, 1, 2]),
            Some(45.0),
        ),
        (
            "irreversible 5/3 kernel with splits",
            rgb.clone(),
            ext(lossy(), &|e| {
                e.kernel = Some(kernel_irr53());
                e.splits = vec![3, 1, 2];
            }),
            Some(45.0),
        ),
        (
            "bypass from plane 2",
            rgb.clone(),
            ext(base.clone(), &|e| e.bypass = 1),
            None,
        ),
        (
            "bypass from plane 3",
            rgb.clone(),
            ext(base.clone(), &|e| e.bypass = 2),
            None,
        ),
        (
            "bypass from plane 4",
            rgb.clone(),
            ext(
                Options {
                    modes: BlockStyle(0x15),
                    ..base.clone()
                },
                &|e| e.bypass = 3,
            ),
            None,
        ),
        (
            "single sample overlap reversible",
            rgb.clone(),
            ext(base.clone(), &|e| e.sso = Some((5, 6))),
            None,
        ),
        (
            "single sample overlap irreversible",
            rgb.clone(),
            ext(lossy(), &|e| e.sso = Some((6, 5))),
            Some(40.0),
        ),
        (
            "single sample overlap with tiles and splits",
            rgb.clone(),
            ext(
                Options {
                    tile_size: Some((32, 24)),
                    precincts: vec![(4, 4)],
                    ..base.clone()
                },
                &|e| {
                    e.sso = Some((3, 4));
                    e.splits = vec![2, 1, 3];
                },
            ),
            None,
        ),
        (
            "tiles overlapping right and down",
            rgb.clone(),
            ext(
                Options {
                    tile_size: Some((16, 32)),
                    levels: 3,
                    ..base.clone()
                },
                &|e| e.tile_overlap = Some((true, true)),
            ),
            None,
        ),
        (
            "tiles overlapping left and up with cells",
            rgb.clone(),
            ext(
                Options {
                    tile_size: Some((16, 16)),
                    tile_origin: (1, 1),
                    origin: (1, 0),
                    levels: 2,
                    ..lossy()
                },
                &|e| {
                    e.tile_overlap = Some((false, false));
                    e.sso = Some((3, 3));
                },
            ),
            Some(40.0),
        ),
        (
            "trellis",
            rgb.clone(),
            ext(lossy(), &|e| e.trellis = true),
            Some(45.0),
        ),
        (
            "trellis with derived steps and tiles",
            rgb.clone(),
            ext(
                Options {
                    derived: true,
                    tile_size: Some((32, 32)),
                    ..lossy()
                },
                &|e| e.trellis = true,
            ),
            Some(40.0),
        ),
        (
            "everything at once",
            rgb.clone(),
            ext(
                Options {
                    tile_size: Some((32, 24)),
                    origin: (3, 5),
                    tile_origin: (1, 2),
                    precincts: vec![(4, 4)],
                    progression: Progression::Rpcl,
                    ..base.clone()
                },
                &|e| {
                    e.mct = Some(mct(MctKind::Wavelet(1)));
                    e.kernel = Some(kernel_53());
                    e.splits = vec![2, 1, 3];
                    e.bypass = 2;
                },
            ),
            None,
        ),
    ]
}

#[test]
fn part2_streams_round_trip() {
    for (name, image, opts, floor) in part2_cases() {
        let cs = encode::encode(&image, &opts).unwrap_or_else(|e| panic!("{name}: {e}"));
        let parsed = Codestream::parse(&cs).unwrap();
        assert!(
            parsed.siz.is_part2(),
            "{name}: Rsiz {:04x}",
            parsed.siz.rsiz
        );
        let out = Document::parse(&cs)
            .unwrap()
            .decode(&cs)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for (a, b) in image.components.iter().zip(&out.components) {
            assert_eq!(
                (a.width, a.height, a.precision, a.signed),
                (b.width, b.height, b.precision, b.signed),
                "{name}"
            );
        }
        match floor {
            None => assert!(
                out == image,
                "{name}: not lossless, {:.1} dB",
                psnr(&image, &out)
            ),
            Some(db) => assert!(
                psnr(&image, &out) >= db,
                "{name}: {:.1} dB",
                psnr(&image, &out)
            ),
        }
    }
}

#[test]
fn dc_offsets_go_in_the_offset_array_of_a_transform() {
    let image = smooth(24, 20, 3, 8, false);
    for kind in [MctKind::Dependency, MctKind::Wavelet(1)] {
        let o = Options {
            levels: 2,
            part2: Extensions {
                dco: vec![100, 128, 141],
                mct: Some(Mct {
                    kind,
                    components: Vec::new(),
                }),
                ..Extensions::default()
            },
            ..Options::default()
        };
        let cs = encode::encode(&image, &o).unwrap();
        let header = cs.windows(2).position(|w| w == [0xFF, 0x90]).unwrap();
        assert!(!cs[..header].windows(2).any(|w| w == DCO.to_be_bytes()));
        let back = Document::parse(&cs).unwrap().decode(&cs).unwrap();
        assert!(back == image, "{:?}", o.part2.mct);
    }
}

#[test]
fn part2_rsiz_names_each_extension() {
    let image = smooth(16, 16, 3, 8, false);
    for (bits, f) in [
        (
            0x0001u16,
            (|e: &mut Extensions| e.dco = vec![1, 2, 3]) as fn(&mut Extensions),
        ),
        (0x0020, |e| e.splits = vec![2]),
        (0x00C0, |e| e.kernel = Some(kernel_53())),
        (0x0100, |e| {
            e.mct = Some(Mct {
                kind: MctKind::Dependency,
                components: Vec::new(),
            })
        }),
        (0x0200, |e| e.nlt = Some(NltKind::None)),
        (0x0010, |e| e.sso = Some((1, 1))),
        (0x0010, |e| e.tile_overlap = Some((true, true))),
        (0x0004, |e| e.trellis = true),
    ] {
        let mut o = Options {
            levels: 1,
            ..Options::default()
        };
        f(&mut o.part2);
        o.reversible = !o.part2.trellis;
        let cs = encode::encode(&image, &o).unwrap();
        assert_eq!(Codestream::parse(&cs).unwrap().siz.rsiz, 0x8000 | bits);
    }
}

#[test]
fn dfs_index_goes_in_main_coc_with_levels_in_cod() {
    let image = smooth(33, 29, 3, 8, false);
    let mut o = Options {
        levels: 3,
        ..Options::default()
    };
    o.part2.splits = vec![2, 1, 3];
    let cs = encode::encode(&image, &o).unwrap();
    let parsed = Codestream::parse(&cs).unwrap();
    let cod = &parsed.main.cod.as_ref().unwrap().coding;
    assert_eq!((cod.levels, cod.decomposition_index), (3, None));
    assert_eq!(parsed.main.coc.len(), 3);
    assert!(
        parsed
            .main
            .coc
            .values()
            .all(|c| c.coding.decomposition_index == Some(1))
    );
    let decoded = Document::parse(&cs).unwrap().decode(&cs).unwrap();
    assert!(decoded == image);

    let cod_at = cs.windows(2).position(|w| w == [0xFF, 0x52]).unwrap();
    let mut legacy = cs[..cod_at].to_vec();
    let mut at = cod_at;
    while cs[at..at + 2] != [0xFF, 0x90] {
        let len = u16::from_be_bytes([cs[at + 2], cs[at + 3]]) as usize + 2;
        if cs[at..at + 2] != [0xFF, 0x53] {
            legacy.extend(&cs[at..at + len]);
        }
        at += len;
    }
    legacy.extend(&cs[at..]);
    legacy[cod_at + 9] = 0x81;
    let old = Codestream::parse(&legacy).unwrap();
    assert!(old.main.coc.is_empty());
    assert_eq!(
        old.main.cod.as_ref().unwrap().coding.decomposition_index,
        Some(1)
    );
    assert!(Document::parse(&legacy).unwrap().decode(&legacy).unwrap() == image);

    // The same reference from a codestream that does not flag Part 2, as some writers leave it.
    let mut plain = legacy.clone();
    plain[6] &= 0x7F;
    assert_eq!(Codestream::parse(&plain).unwrap().siz.rsiz & 0x8000, 0);
    assert!(Document::parse(&plain).unwrap().decode(&plain).unwrap() == image);
}

#[test]
fn rejects_inconsistent_part2_options() {
    let image = smooth(16, 16, 3, 8, false);
    let cases: Vec<(&str, Options)> = vec![
        (
            "irreversible kernel in lossless coding",
            Options {
                part2: Extensions {
                    kernel: Some(kernel_97()),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "irreversible stage before another",
            Options {
                part2: Extensions {
                    mct: Some(Mct {
                        kind: MctKind::Dependency,
                        components: Vec::new(),
                    }),
                    mct_stages: vec![Mct {
                        kind: MctKind::Wavelet(1),
                        components: Vec::new(),
                    }],
                    ..Extensions::default()
                },
                ..lossy()
            },
        ),
        (
            "stages without a first transform",
            Options {
                part2: Extensions {
                    mct_stages: vec![Mct {
                        kind: MctKind::Dependency,
                        components: Vec::new(),
                    }],
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "singular matrix",
            Options {
                part2: Extensions {
                    mct: Some(Mct {
                        kind: MctKind::Matrix(vec![vec![1.0; 3]; 3]),
                        components: Vec::new(),
                    }),
                    ..Extensions::default()
                },
                ..lossy()
            },
        ),
        (
            "unsigned sign-magnitude",
            Options {
                part2: Extensions {
                    nlt: Some(NltKind::SignMagnitude),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "an offset short of the components of a transform",
            Options {
                part2: Extensions {
                    dco: vec![0; 2],
                    mct: Some(Mct {
                        kind: MctKind::Dependency,
                        components: Vec::new(),
                    }),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "split code",
            Options {
                part2: Extensions {
                    splits: vec![4],
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "overlap cells too small for the levels",
            Options {
                part2: Extensions {
                    sso: Some((4, 5)),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "overlap with detail splits",
            Options {
                part2: Extensions {
                    sso: Some((6, 6)),
                    detail_splits: Some(DetailSplits {
                        depth: vec![2],
                        splits: Vec::new(),
                    }),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "overlapping tiles off the level grid",
            Options {
                tile_size: Some((10, 16)),
                levels: 2,
                part2: Extensions {
                    tile_overlap: Some((true, true)),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "overlapping tiles reaching right from an origin plus one",
            Options {
                tile_size: Some((8, 8)),
                tile_origin: (1, 0),
                origin: (1, 0),
                levels: 2,
                part2: Extensions {
                    tile_overlap: Some((true, true)),
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "trellis in lossless coding",
            Options {
                part2: Extensions {
                    trellis: true,
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
        (
            "bypass start",
            Options {
                part2: Extensions {
                    bypass: 4,
                    ..Extensions::default()
                },
                ..Options::default()
            },
        ),
    ];
    for (name, o) in cases {
        assert!(encode::encode(&image, &o).is_err(), "{name}");
    }
}

#[test]
fn overlapping_tiles_share_a_column_and_a_row() {
    use primejpeg::decode::geom::{Rect, tile_owned, tile_rect};
    use primejpeg::decode::image;
    let picture = smooth(61, 47, 3, 8, false);
    let span = |r: Rect| (r.x0, r.x1, r.y0, r.y1);
    for (after, origin, owned) in [(true, 0, (16, 32)), (false, 1, (17, 33))] {
        let opts = Options {
            tile_size: Some((16, 16)),
            tile_origin: (origin, origin),
            levels: 3,
            part2: Extensions {
                tile_overlap: Some((after, after)),
                ..Extensions::default()
            },
            ..lossy()
        };
        let cs = encode::encode(&picture, &opts).unwrap();
        let parsed = Codestream::parse(&cs).unwrap();
        let siz = &parsed.siz;
        assert_eq!(siz.overlap, Some((after, after)));
        let across = siz.tiles_across();
        assert_eq!(span(tile_rect(siz, across + 1)), (16, 33, 16, 33));
        let (a, b) = owned;
        assert_eq!(span(tile_owned(siz, across + 1)), (a, b, a, b));
        assert_eq!(span(tile_owned(siz, 0)), (0, a, 0, a));
        let crop = |img: &Image, x0: u32, y0: u32, w: u32, h: u32| Image {
            components: img
                .components
                .iter()
                .map(|c| Component {
                    width: w,
                    height: h,
                    data: (y0..y0 + h)
                        .flat_map(|y| (x0..x0 + w).map(move |x| (x, y)))
                        .map(|(x, y)| c.data[(y * c.width + x) as usize])
                        .collect(),
                    ..*c
                })
                .collect(),
        };
        for reduce in 0..3 {
            let whole = Rect {
                x0: 0,
                y0: 0,
                x1: 61,
                y1: 47,
            };
            let (all, _) = image::decode(&parsed, &cs, reduce, whole).unwrap();
            let area = Rect {
                x0: 8,
                y0: 12,
                x1: 52,
                y1: 41,
            };
            let (part, _) = image::decode(&parsed, &cs, reduce, area).unwrap();
            let (x0, y0) = (area.x0.div_ceil(1 << reduce), area.y0.div_ceil(1 << reduce));
            let (w, h) = (part.components[0].width, part.components[0].height);
            assert!(part == crop(&all, x0, y0, w, h), "{after} less {reduce}");
        }
    }
}
