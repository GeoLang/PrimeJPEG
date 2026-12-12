#[path = "common/rng.rs"]
mod rng;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use primejpeg::Document;
use primejpeg::encode::{self, Options};
use primejpeg::io::{self, Raster, Samples, WriteOptions};
use rng::Rng;

type Reader = fn(&[u8]);
type Sample = (&'static str, Vec<u8>, Box<dyn Fn(&[u8])>);

fn decode(data: &[u8]) {
    if let Ok(doc) = Document::parse(data) {
        let siz = &doc.codestream.siz;
        if siz.width as u64 * siz.height as u64 <= 1 << 22 {
            let _ = doc.decode(data);
            let _ = doc.render(data);
        }
    }
}

fn raster(read: fn(&[u8]) -> primejpeg::Result<Raster>) -> impl Fn(&[u8]) {
    move |data| {
        if let Ok(r) = read(data) {
            let _ = io::prepare(&r, None, &mut Options::default());
        }
    }
}

fn raw_layout() -> io::raw::Layout {
    io::raw::Layout::parse("19,13,3,8,u").unwrap()
}

fn bmp_rle() -> Vec<u8> {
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
    f.extend([0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0]);
    f.extend(rle);
    f
}

fn samples() -> Vec<Sample> {
    let mut rng = Rng::new(0xB17F);
    let rgb = rng.image(19, 13, 3, 8, false);
    let deep = rng.image(11, 7, 1, 16, false);
    let classic = encode::encode(
        &rgb,
        &Options {
            levels: 2,
            tile_size: Some((8, 8)),
            sop: true,
            eph: true,
            tlm: true,
            plt: true,
            ..Options::default()
        },
    )
    .unwrap();
    let ht = include_bytes!("cases/ht-deep.j2c").to_vec();
    let jp2 = encode::encode_jp2(&rgb, &Options::default()).unwrap();
    let r = Raster::new(rgb.clone(), 3, false, Samples::Int);
    let file = |ext: &str, o: WriteOptions| io::write(&format!("x.{ext}"), &r, o).unwrap();
    let plain = WriteOptions::default();
    let packed = WriteOptions {
        deflate: true,
        bigtiff: true,
        ..WriteOptions::default()
    };
    let all: Vec<Sample> = vec![
        ("classic j2k", classic.clone(), Box::new(decode)),
        ("ht j2k", ht, Box::new(decode)),
        ("jp2", jp2, Box::new(decode)),
        ("tiff", file("tif", plain), Box::new(raster(io::tiff::read))),
        (
            "bigtiff",
            file("tif", packed),
            Box::new(raster(io::tiff::read)),
        ),
        (
            "png",
            io::png::write(&rgb).unwrap(),
            Box::new(raster(io::png::read)),
        ),
        ("bmp", file("bmp", plain), Box::new(raster(io::bmp::read))),
        ("bmp rle", bmp_rle(), Box::new(raster(io::bmp::read))),
        ("tga", file("tga", plain), Box::new(raster(io::tga::read))),
        (
            "pam",
            file("pam", plain),
            Box::new(raster(io::pnm::read_pam)),
        ),
        ("pfm", file("pfm", plain), Box::new(raster(io::pfm::read))),
        (
            "raw",
            io::raw::write(&r, &raw_layout()).unwrap(),
            Box::new(|d: &[u8]| drop(io::raw::read(d, &raw_layout()))),
        ),
        (
            "ppm",
            io::pnm::write(&rgb).unwrap(),
            Box::new(|d: &[u8]| drop(io::pnm::read(d))),
        ),
        (
            "pgx",
            io::pgx::write(&deep.components[0]),
            Box::new(|d: &[u8]| drop(io::pgx::read(d))),
        ),
    ];
    all
}

fn timed(name: &str, what: &str, read: &dyn Fn(&[u8]), data: &[u8]) {
    let start = Instant::now();
    read(data);
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "{name} {what} took {:?}",
        start.elapsed()
    );
}

#[test]
fn truncated_inputs_never_panic_or_hang() {
    for (name, data, read) in samples() {
        timed(name, "whole", &*read, &data);
        let step = (data.len() / 400).max(1);
        for n in (0..data.len()).step_by(step) {
            timed(name, &format!("cut at {n}"), &*read, &data[..n]);
        }
    }
}

#[test]
fn flipped_bytes_never_panic_or_hang() {
    let mut rng = Rng::new(0xF11B);
    for (name, original, read) in samples() {
        for round in 0..300 {
            let mut data = original.clone();
            for _ in 0..rng.range(1, 6) {
                let i = rng.below(data.len() as u64) as usize;
                data[i] ^= 1 << rng.below(8);
            }
            timed(name, &format!("flip round {round}"), &*read, &data);
        }
    }
}

#[test]
fn fuzz_findings_stay_fixed() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/crashes");
    let readers: Vec<(&str, Reader)> =
        vec![("parse-", decode), ("tiff-", |d| drop(io::tiff::read(d)))];
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(&path).unwrap();
        // Findings in formats of the Plus edition have no reader here.
        let Some((_, read)) = readers.iter().find(|(p, _)| name.starts_with(p)) else {
            continue;
        };
        timed(&name, "replay", &|d: &[u8]| read(d), &data);
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn raw_layouts_reject_bad_names() {
    for (size, pix) in [
        ("4x2", "y\u{e3}v420p"),
        ("4x2", "gray\u{e3}"),
        ("4x2", "yuv420p7"),
        ("4x2", "yuv420p17le"),
        ("0x2", "gray"),
        ("4", "gray"),
        ("4x-2", "gray"),
        ("", ""),
    ] {
        assert!(
            io::yuv::Layout::parse(size, pix, 0).is_err(),
            "{size} {pix}"
        );
    }
}

#[test]
fn oversized_png_header_is_refused() {
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13];
    png.extend(b"IHDR");
    png.extend([0xFF; 8]);
    png.extend([16, 6, 0, 0, 0, 0, 0, 0, 0]);
    png.extend(b"IEND");
    assert!(io::png::read(&png).is_err());
}

fn rgb_jp2() -> (primejpeg::decode::Image, Vec<u8>) {
    let image = primejpeg::decode::Image {
        components: (0..3)
            .map(|c| primejpeg::decode::Component {
                width: 40,
                height: 30,
                precision: 8,
                signed: false,
                data: (0..1200).map(|i| (i * (c + 3)) % 256).collect(),
            })
            .collect(),
    };
    let opts = Options::default();
    let jp2 = encode::wrap_jp2(&image, &encode::encode(&image, &opts).unwrap(), &opts).unwrap();
    (image, jp2)
}

fn with_box(jp2: &[u8], kind: &[u8; 4], body: &[u8], len: u32) -> Vec<u8> {
    let mut out = jp2.to_vec();
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    out
}

#[test]
fn files_with_broken_tails_still_open() {
    let (image, jp2) = rgb_jp2();
    let whole = Document::parse(&jp2).unwrap().decode(&jp2).unwrap();
    assert_eq!(whole, image);
    let cases: [(&str, Vec<u8>); 2] = [
        (
            "trailing box longer than the file",
            with_box(&jp2, b"dstr", &[0; 16], 0x0d0a_0000),
        ),
        ("codestream box cut short", jp2[..jp2.len() - 5].to_vec()),
    ];
    for (name, data) in cases {
        let doc = Document::parse(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = doc.decode(&data).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got.components.len(), 3, "{name}");
    }
}
