use excalibur::Document;
use excalibur::api::{self, EncodeSettings, Output, Region, View};
use excalibur::codestream::Progression;
use excalibur::decode::Image;

fn samples(n: usize, precision: u8, signed: bool) -> Vec<i32> {
    let half = if signed { 1 << (precision - 1) } else { 0 };
    (0..n)
        .map(|i| ((i * 37 + i / 7) % (1 << precision)) as i32 - half)
        .collect()
}

fn image(w: u32, h: u32, comps: usize, precision: u8, signed: bool) -> Image {
    let v = samples((w * h) as usize * comps, precision, signed);
    api::image_from_samples(w, h, comps, precision, signed, true, &v).unwrap()
}

fn lossless() -> EncodeSettings {
    EncodeSettings {
        lossless: true,
        ..EncodeSettings::default()
    }
}

fn raw(bits: u8) -> Output {
    Output {
        components: None,
        bits,
        interleaved: true,
        colour: false,
    }
}

#[test]
fn lossless_settings_round_trip_bit_exact() {
    let cases: &[(u32, u32, usize, u8, bool, EncodeSettings)] = &[
        (1, 1, 1, 8, false, lossless()),
        (17, 9, 3, 8, false, lossless()),
        (33, 20, 1, 12, true, lossless()),
        (16, 16, 4, 16, false, lossless()),
        (
            40,
            24,
            3,
            8,
            false,
            EncodeSettings {
                jp2: true,
                ..lossless()
            },
        ),
        (
            40,
            24,
            1,
            10,
            false,
            EncodeSettings {
                tiles: Some((16, 8)),
                order: Some(Progression::Cprl),
                levels: Some(2),
                layers: 3,
                comment: Some("x".into()),
                ..lossless()
            },
        ),
        (
            9,
            7,
            2,
            8,
            true,
            EncodeSettings {
                levels: Some(0),
                threads: Some(2),
                ..lossless()
            },
        ),
    ];
    for (w, h, comps, precision, signed, s) in cases {
        let img = image(*w, *h, *comps, *precision, *signed);
        let cs = api::encode_image(&img, s).unwrap();
        let doc = Document::parse(&cs).unwrap();
        assert_eq!(doc.decode(&cs).unwrap(), img, "{w}x{h}x{comps} {s:?}");
        let info = doc.info();
        assert_eq!((info.width, info.height), (*w, *h));
        assert_eq!(info.components.len(), *comps);
        assert_eq!(info.ht, s.ht);
        assert_eq!(info.format, if s.jp2 { "jp2" } else { "j2k" });
    }
}

#[test]
fn bytes_match_decoded_planes() {
    let lossy = EncodeSettings {
        rates: vec![2.0],
        ..EncodeSettings::default()
    };
    let cases: &[(u32, u32, usize, u8, EncodeSettings, bool, View)] = &[
        (70, 45, 1, 8, lossless(), true, View::default()),
        (70, 45, 1, 16, lossless(), false, View::default()),
        (
            90,
            61,
            3,
            10,
            EncodeSettings {
                tiles: Some((32, 16)),
                ..lossy
            },
            true,
            View {
                reduce: 1,
                region: Some(Region {
                    x: 7,
                    y: 3,
                    width: 50,
                    height: 40,
                }),
                ..View::default()
            },
        ),
        (40, 24, 4, 8, lossless(), true, View::default()),
    ];
    for (w, h, comps, precision, s, big, view) in cases {
        let cs = api::encode_image(&image(*w, *h, *comps, *precision, false), s).unwrap();
        let doc = Document::parse(&cs).unwrap();
        let mut got = Vec::new();
        let done = doc
            .decode_view_bytes(&cs, view, *big, &mut |rows| {
                got.extend_from_slice(rows);
                Ok(())
            })
            .unwrap();
        let layout = doc.bytes_layout(&cs, view).unwrap();
        assert_eq!(done.is_some(), layout.is_some(), "{comps} {precision}");
        if done.is_none() {
            assert_eq!(*comps, 4);
            continue;
        }
        let mut planes = Image {
            components: Vec::new(),
        };
        doc.decode_view_stripes(&cs, view, &mut |s| {
            if planes.components.is_empty() {
                planes.components = s.components.clone();
            } else {
                for (a, b) in planes.components.iter_mut().zip(&s.components) {
                    a.data.extend_from_slice(&b.data);
                    a.height += b.height;
                }
            }
            Ok(())
        })
        .unwrap();
        let c = &planes.components;
        assert_eq!(layout, Some((c[0].width, c[0].height, *comps, *precision)));
        let want: Vec<u8> = (0..c[0].data.len())
            .flat_map(|i| c.iter().map(move |c| c.data[i] as u16))
            .flat_map(|v| match (*precision > 8, *big) {
                (false, _) => vec![v as u8],
                (true, true) => v.to_be_bytes().to_vec(),
                (true, false) => v.to_le_bytes().to_vec(),
            })
            .collect();
        assert!(
            got == want,
            "{w}x{h}x{comps} {precision} bits {s:?} {view:?}"
        );
    }
}

#[test]
fn lossy_settings_encode_within_budget() {
    let img = image(64, 64, 3, 8, false);
    for s in [
        EncodeSettings {
            rates: vec![1.0],
            ..EncodeSettings::default()
        },
        EncodeSettings {
            rates: vec![0.5, 2.0],
            ..EncodeSettings::default()
        },
        EncodeSettings {
            rates: vec![2.0],
            layers: 4,
            ..EncodeSettings::default()
        },
        EncodeSettings {
            quality: Some(40.0),
            ..EncodeSettings::default()
        },
        EncodeSettings {
            profile: Some("profile1".into()),
            ..EncodeSettings::default()
        },
    ] {
        let cs = api::encode_image(&img, &s).unwrap();
        if let [.., top] = s.rates[..] {
            assert!(cs.len() as f64 <= top * 64.0 * 64.0 / 8.0 * 1.05, "{s:?}");
        }
        let doc = Document::parse(&cs).unwrap();
        assert!(s.profile.is_some() || !doc.info().reversible, "{s:?}");
        doc.decode(&cs).unwrap();
    }
}

#[test]
fn bad_settings_are_errors() {
    let img = image(8, 8, 1, 8, false);
    for s in [
        EncodeSettings {
            levels: Some(33),
            ..lossless()
        },
        EncodeSettings {
            levels: Some(255),
            ..lossless()
        },
        EncodeSettings {
            layers: u32::MAX,
            ..lossless()
        },
        EncodeSettings {
            quality: Some(500.0),
            ..EncodeSettings::default()
        },
        EncodeSettings {
            tiles: Some((0, 0)),
            ..lossless()
        },
        EncodeSettings {
            profile: Some("nonsense".into()),
            ..lossless()
        },
    ] {
        assert!(api::encode_image(&img, &s).is_err(), "{s:?}");
    }
    assert!(api::encode_image(&Image { components: vec![] }, &lossless()).is_err());
}

#[test]
fn image_from_samples_rejects_bad_shapes() {
    let cases: &[(u32, u32, usize, u8, usize)] = &[
        (0, 4, 1, 8, 16),
        (4, 0, 1, 8, 16),
        (4, 4, 0, 8, 16),
        (4, 4, 1, 0, 16),
        (4, 4, 1, 32, 16),
        (4, 4, 2, 8, 31),
        (u32::MAX, u32::MAX, 1, 8, 0),
        (u32::MAX, u32::MAX, usize::MAX, 8, 0),
    ];
    for &(w, h, comps, precision, len) in cases {
        let v = vec![0; len];
        for interleaved in [true, false] {
            assert!(
                api::image_from_samples(w, h, comps, precision, false, interleaved, &v).is_err(),
                "{w}x{h}x{comps} p{precision} len {len}"
            );
        }
    }
}

#[test]
fn planar_and_interleaved_samples_agree() {
    let v = samples(4 * 3 * 2, 8, false);
    let planar: Vec<i32> = (0..2)
        .flat_map(|k| v.iter().skip(k).step_by(2).copied())
        .collect();
    let a = api::image_from_samples(4, 3, 2, 8, false, true, &v).unwrap();
    let b = api::image_from_samples(4, 3, 2, 8, false, false, &planar).unwrap();
    assert_eq!(a, b);
}

#[test]
fn pixels_pack_every_layout() {
    let img = image(10, 6, 3, 12, true);
    let cs = api::encode_image(&img, &lossless()).unwrap();
    let doc = Document::parse(&cs).unwrap();
    let all = View::default();
    for (bits, interleaved, components, colour, channels) in [
        (8, true, None, false, 3),
        (16, true, None, false, 3),
        (16, false, Some(vec![2, 0]), false, 2),
        (8, false, Some(vec![1]), false, 1),
        (8, true, None, true, 4),
        (16, false, None, true, 4),
    ] {
        let out = Output {
            components,
            bits,
            interleaved,
            colour,
        };
        let p = doc.pixels(&cs, &all, &out).unwrap();
        assert_eq!(
            (p.width, p.height, p.channels, p.bits),
            (10, 6, channels, bits)
        );
        assert_eq!(p.data.len(), 60 * channels as usize * bits as usize / 8);
    }
    let p = doc.pixels(&cs, &all, &raw(16)).unwrap();
    let first = img.components[0].data[0] + (1 << 11);
    assert_eq!(u16::from_ne_bytes([p.data[0], p.data[1]]) as i32, first);
}

#[test]
fn pixels_reject_bad_requests() {
    let img = image(10, 6, 1, 8, false);
    let cs = api::encode_image(&img, &lossless()).unwrap();
    let doc = Document::parse(&cs).unwrap();
    let outside = View {
        region: Some(Region {
            x: 10,
            y: 0,
            width: 4,
            height: 4,
        }),
        ..View::default()
    };
    let cases = [
        (View::default(), raw(12)),
        (View::default(), raw(0)),
        (
            View::default(),
            Output {
                components: Some(vec![1]),
                ..raw(8)
            },
        ),
        (outside.clone(), raw(8)),
    ];
    for (view, out) in cases {
        assert!(doc.pixels(&cs, &view, &out).is_err(), "{view:?} {out:?}");
    }
    assert!(doc.view_size(&View::default(), Some(1)).is_err());
    assert!(doc.view_size(&outside, None).is_err());
}

#[test]
fn extreme_views_never_panic() {
    let img = image(30, 20, 3, 8, false);
    let cs = api::encode_image(
        &api::image_from_samples(30, 20, 3, 8, false, true, &samples(1800, 8, false)).unwrap(),
        &EncodeSettings {
            tiles: Some((8, 8)),
            layers: 3,
            ..lossless()
        },
    )
    .unwrap();
    let doc = Document::parse(&cs).unwrap();
    for reduce in [0, 1, 5, 31, 32, 1000, u32::MAX] {
        for layers in [None, Some(1), Some(2), Some(u16::MAX)] {
            for region in [
                None,
                Some(Region {
                    x: 3,
                    y: 5,
                    width: 7,
                    height: 9,
                }),
                Some(Region {
                    x: 29,
                    y: 19,
                    width: u32::MAX,
                    height: u32::MAX,
                }),
            ] {
                let view = View {
                    reduce,
                    layers,
                    region,
                };
                let size = doc.view_size(&view, Some(0));
                if let Ok(p) = doc.pixels(&cs, &view, &raw(8)) {
                    assert_eq!(Ok((p.width, p.height)), size.map_err(|_| ()));
                }
                let _ = doc.pixels(
                    &cs,
                    &view,
                    &Output {
                        colour: true,
                        ..raw(8)
                    },
                );
            }
        }
    }
    let full = doc.pixels(&cs, &View::default(), &raw(8)).unwrap();
    assert_eq!(full.data.len(), img.components.len() * 600);
}

#[test]
fn truncated_and_flipped_streams_never_panic() {
    let cs = api::encode_image(
        &image(24, 16, 3, 8, false),
        &EncodeSettings {
            tiles: Some((8, 8)),
            layers: 2,
            jp2: true,
            ..lossless()
        },
    )
    .unwrap();
    let view = View {
        layers: Some(1),
        region: Some(Region {
            x: 4,
            y: 4,
            width: 8,
            height: 8,
        }),
        ..View::default()
    };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for n in 0..cs.len() * 2 {
        let mut f = cs.clone();
        if n < cs.len() {
            f.truncate(n);
        } else {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let i = seed as usize % f.len();
            f[i] ^= (seed >> 56) as u8 | 1;
        }
        if let Ok(doc) = Document::parse(&f) {
            let _ = doc.info();
            let _ = doc.pixels(&f, &view, &raw(8));
            let _ = doc.pixels(
                &f,
                &View::default(),
                &Output {
                    colour: true,
                    ..raw(16)
                },
            );
        }
    }
}

#[test]
fn orders_parse_by_name() {
    for p in [
        Progression::Lrcp,
        Progression::Rlcp,
        Progression::Rpcl,
        Progression::Pcrl,
        Progression::Cprl,
    ] {
        let name = api::order_name(p);
        assert_eq!(api::parse_order(name).unwrap(), p);
        assert_eq!(api::parse_order(&name.to_lowercase()).unwrap(), p);
    }
    for bad in ["", "LRC", "LRCPX", "é"] {
        assert!(api::parse_order(bad).is_err(), "{bad}");
    }
}

#[test]
fn pack_checks_its_buffer() {
    let img = image(4, 4, 2, 8, false);
    let comps: Vec<_> = img.components.iter().collect();
    let need = api::packed_len(&comps, 16);
    assert_eq!(need, 64);
    let mut short = vec![0; need - 1];
    assert!(api::pack(&comps, 16, true, &mut short).is_err());
    let mut buf = vec![0; need];
    assert!(api::pack(&comps, 7, true, &mut buf).is_err());
    api::pack(&comps, 16, false, &mut buf).unwrap();
    api::pack(&[], 8, true, &mut []).unwrap();
}

#[test]
fn sinks_running_parallel_work_get_every_row_of_tiles() {
    use rayon::prelude::*;
    let s = EncodeSettings {
        tiles: Some((16, 16)),
        ..lossless()
    };
    let cs = api::encode_image(&image(256, 256, 3, 8, false), &s).unwrap();
    let doc = Document::parse(&cs).unwrap();
    let want = doc.decode(&cs).unwrap().components[0].data.len() * 3;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    for _ in 0..300 {
        let mut got = 0;
        pool.install(|| {
            doc.decode_view_bytes(&cs, &View::default(), false, &mut |rows| {
                // A writer that encodes its rows in parallel, as the TIFF writer does.
                let sum: u64 = rows.par_chunks(64).map(|c| c.len() as u64).sum();
                got += sum as usize;
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(got, want);
    }
}
