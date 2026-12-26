use std::path::PathBuf;

use excalibur::api::{Region, View};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use excalibur::{Document, Threads, with_threads};

fn fixtures() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let mut out = Vec::new();
    for dir in [
        root.join("fixtures"),
        root.join("conformance/input/conformance"),
    ] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            let small = e.metadata().is_ok_and(|m| m.len() < 400_000);
            if small && matches!(ext, "j2k" | "j2c" | "jp2" | "jph" | "jpx" | "jhc") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn check_planes_match(doc: &Document, data: &[u8], view: &View) {
    let want = doc.decode_view(data, view).unwrap();
    let mut bufs: Vec<Vec<i32>> = (0..want.components.len())
        .map(|i| {
            let (w, h) = doc.view_size(view, Some(i)).unwrap();
            vec![i32::MIN; w as usize * h as usize]
        })
        .collect();
    let mut slices: Vec<&mut [i32]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    doc.decode_view_planes(data, view, &mut slices).unwrap();
    for (c, (w_comp, got)) in want.components.iter().zip(&bufs).enumerate() {
        assert_eq!(got, &w_comp.data, "component {c} mismatch for {view:?}");
    }
}

#[test]
fn decode_view_planes_matches_decode_view_across_fixtures() {
    for path in fixtures() {
        let data = std::fs::read(&path).unwrap();
        let Ok(doc) = Document::parse(&data) else {
            continue;
        };
        if doc.decode(&data).is_err() {
            continue;
        }
        check_planes_match(&doc, &data, &View::default());
        let levels = (0..doc.codestream.siz.components.len())
            .map(|c| doc.codestream.coding_for(None, c as u16).levels)
            .min()
            .unwrap_or(0);
        if levels >= 1 {
            check_planes_match(
                &doc,
                &data,
                &View {
                    reduce: 1,
                    ..View::default()
                },
            );
        }
    }
}

#[test]
fn decode_view_planes_covers_tiled_lossless_lossy_and_regions() {
    let (w, h) = (320u32, 240u32);
    let image = Image {
        components: (0..3)
            .map(|c| Component {
                width: w,
                height: h,
                precision: 8,
                signed: false,
                data: (0..w * h)
                    .map(|i| ((i % w * (c + 1) + i / w * 7) % 256) as i32)
                    .collect(),
            })
            .collect(),
    };
    for (reversible, tiles) in [
        (true, Some((64, 64))),
        (false, Some((64, 64))),
        (true, None),
        (false, None),
    ] {
        let opts = Options {
            reversible,
            tile_size: tiles,
            levels: 3,
            ..Options::default()
        };
        let cs = encode::encode(&image, &opts).unwrap();
        let doc = Document::parse(&cs).unwrap();
        for threads in [Threads::Serial, Threads::Count(4)] {
            with_threads(threads, || {
                check_planes_match(&doc, &cs, &View::default());
                check_planes_match(
                    &doc,
                    &cs,
                    &View {
                        region: Some(Region {
                            x: 33,
                            y: 41,
                            width: 170,
                            height: 111,
                        }),
                        ..View::default()
                    },
                );
                check_planes_match(
                    &doc,
                    &cs,
                    &View {
                        reduce: 1,
                        ..View::default()
                    },
                );
            });
        }
    }
}
