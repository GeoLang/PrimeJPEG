use std::path::PathBuf;

use primejpeg::Document;

fn with_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

fn files() -> Vec<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let mut dirs = vec![
        root.join("fixtures"),
        root.join("conformance/input/conformance"),
    ];
    if let Ok(extra) = std::env::var("PRIMEJPEG_EXTRA_FIXTURES") {
        dirs.push(PathBuf::from(extra));
    }
    let mut out = Vec::new();
    for d in dirs {
        let Ok(entries) = std::fs::read_dir(d) else {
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

#[test]
fn decoding_does_not_depend_on_thread_count() {
    for path in files() {
        let data = std::fs::read(&path).unwrap();
        let Ok(doc) = Document::parse(&data) else {
            continue;
        };
        let one = with_threads(1, || doc.decode(&data).ok());
        let many = with_threads(7, || doc.decode(&data).ok());
        assert_eq!(one, many, "{}", path.display());
    }
}

/// Rows of tiles are decoded several at a time and handed on in order. Every tile carries
/// its own number, so a row handed on early, late or twice shows.
#[test]
fn rows_of_many_small_tiles_come_out_in_order_on_every_run() {
    use primejpeg::decode::{Component, Image};
    let tiles = 400u32;
    let image = Image {
        components: vec![Component {
            width: 8,
            height: 8 * tiles,
            precision: 16,
            signed: false,
            data: (0..64 * tiles).map(|i| (i / 64) as i32).collect(),
        }],
    };
    let opts = primejpeg::encode::Options {
        tile_size: Some((8, 8)),
        levels: 1,
        ..Default::default()
    };
    let cs = primejpeg::encode::encode(&image, &opts).unwrap();
    for run in 0..600 {
        let got = Document::parse(&cs).unwrap().decode(&cs).unwrap();
        let wrong = (0..tiles as usize).find(|&t| got.components[0].data[64 * t] != t as i32);
        assert_eq!(wrong, None, "run {run}");
        assert!(got == image, "run {run}");
    }
}
