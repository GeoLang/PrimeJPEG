#[path = "common/boxes.rs"]
mod boxes;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use boxes::{boxed, jpx, repeated};
use primejpeg::api::View;
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Options};
use primejpeg::{Document, Jp2};

struct Counted;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static TOP: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator with the caller's own arguments; this one only
// counts.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller's contract is the system allocator's.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            TOP.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Relaxed);
    }
}

#[global_allocator]
static A: Counted = Counted;

/// One measurement at a time: the counts are the whole process's.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn peak(w: u32, h: u32, reversible: bool) -> usize {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let image = Image {
        components: (0..3)
            .map(|c| Component {
                width: w,
                height: h,
                precision: 8,
                signed: false,
                data: (0..w * h)
                    .map(|i| {
                        (i % w * (c + 1) + i / w * 3 + (i.wrapping_mul(2_654_435_761) >> 28)) as i32
                            & 255
                    })
                    .collect(),
            })
            .collect(),
    };
    let opts = Options {
        reversible,
        ..Options::default()
    };
    let file = encode::encode(&image, &opts).unwrap();
    let doc = Document::parse(&file).unwrap();
    let base = LIVE.load(Relaxed);
    TOP.store(base, Relaxed);
    let mut rows = 0;
    doc.decode_view_stripes(&file, &View::default(), &mut |s| {
        rows += s.components[0].height;
        Ok(())
    })
    .unwrap();
    assert_eq!(rows, h);
    TOP.load(Relaxed) - base
}

#[test]
fn stripe_decode_peak_does_not_grow_with_height() {
    primejpeg::set_threads(1);
    for reversible in [true, false] {
        let (short, tall) = (peak(512, 512, reversible), peak(512, 2048, reversible));
        assert!(
            tall < short + short / 4,
            "reversible {reversible}: {short} bytes at 512 rows, {tall} at 2048"
        );
    }
}

#[test]
fn stripe_decode_holds_one_block_row_of_each_band() {
    primejpeg::set_threads(1);
    // Two block rows of every band at once, as when the next is decoded before the last
    // rows of the one before it are read, take over 2800 bytes a column of this picture.
    for reversible in [true, false] {
        let got = peak(2048, 1024, reversible);
        assert!(got < 2400 * 2048, "reversible {reversible}: {got} bytes");
    }
}

/// A codestream of under a hundred bytes that declares `w` by `h` samples, a component
/// sub-sampled 238 to 1 across, 32 levels and a tile without a packet.
fn hollow(w: u32, h: u32) -> Vec<u8> {
    let mut file = vec![0xFF, 0x4F, 0xFF, 0x51, 0, 41, 0, 0];
    for v in [w, h, 0, 0, w, h, 0, 0] {
        file.extend(v.to_be_bytes());
    }
    file.extend([0, 1, 7, 238, 1]);
    file.extend([0xFF, 0x52, 0, 12, 0, 0, 0, 1, 0, 32, 4, 4, 0, 0]);
    file.extend([0xFF, 0x5C, 0, 5, 0x41, 0x48, 0]);
    file.extend([
        0xFF, 0x90, 0, 10, 0, 0, 0, 0, 0, 0, 0, 1, 0xFF, 0x93, 0xFF, 0xD9,
    ]);
    file
}

#[test]
fn many_levels_of_a_hollow_picture_cost_no_memory() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    primejpeg::set_threads(1);
    let file = hollow(4_000_000, 2_000);
    let doc = Document::parse(&file).unwrap();
    let base = LIVE.load(Relaxed);
    TOP.store(base, Relaxed);
    let mut rows = 0;
    doc.decode_view_stripes(&file, &View::default(), &mut |s| {
        rows += s.components[0].height;
        Ok(())
    })
    .unwrap();
    assert_eq!(rows, 2_000);
    let got = TOP.load(Relaxed) - base;
    assert!(got < 16 << 20, "{got} bytes");
}

/// Fails if parsing the file `make` returns takes more than a small multiple of its size.
fn parse_stays_near_file_size(make: impl FnOnce() -> Vec<u8>) {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let file = make();
    let base = LIVE.load(Relaxed);
    TOP.store(base, Relaxed);
    let parsed = Jp2::parse(&file).unwrap();
    let got = TOP.load(Relaxed) - base;
    drop(parsed);
    let size = file.len();
    assert!(got < 16 * size, "{got} bytes for a file of {size}");
}

const HEADERS: usize = 1000;

/// A file of [`HEADERS`] codestreams that all take `header` from the JP2 header box.
fn many_codestreams(header: &[u8]) -> Vec<u8> {
    let mut rest = boxed(b"jp2c", &hollow(8, 8));
    rest.extend(boxed(b"jp2c", &[]).repeat(HEADERS - 1));
    jpx(header, &rest)
}

/// A file of [`HEADERS`] compositing layers that all take `header` from the JP2 header box.
fn many_layers(header: &[u8]) -> Vec<u8> {
    let mut rest = boxed(b"jp2c", &hollow(8, 8));
    rest.extend(boxed(b"jplh", &[]).repeat(HEADERS));
    jpx(header, &rest)
}

/// A palette box of 255 columns of 256 entries.
fn wide_palette() -> Vec<u8> {
    let mut body = vec![1, 0, 255];
    body.extend([7; 255]);
    body.extend([9; 255 * 256]);
    boxed(b"pclr", &body)
}

/// A box of `kind` that counts its `entry`s first, with as many as it can have.
fn full_box(kind: &[u8; 4], entry: &[u8]) -> Vec<u8> {
    let mut body = u16::MAX.to_be_bytes().to_vec();
    body.extend(entry.repeat(u16::MAX as usize));
    boxed(kind, &body)
}

/// A registration box of 10,000 entries for codestream 0.
fn long_registration() -> Vec<u8> {
    let mut body = vec![0, 1, 0, 1];
    body.extend([0, 0, 1, 1, 0, 0].repeat(10_000));
    boxed(b"creg", &body)
}

#[test]
fn codestreams_share_one_palette() {
    parse_stays_near_file_size(|| many_codestreams(&wide_palette()));
}

#[test]
fn codestreams_share_component_depths() {
    parse_stays_near_file_size(|| many_codestreams(&boxed(b"bpcc", &[7; 1 << 16])));
}

#[test]
fn codestreams_share_one_component_mapping() {
    parse_stays_near_file_size(|| many_codestreams(&boxed(b"cmap", &[0; 1 << 16])));
}

#[test]
fn codestream_header_boxes_share_one_palette() {
    parse_stays_near_file_size(|| {
        let mut rest = boxed(b"jp2c", &hollow(8, 8));
        rest.extend(boxed(b"jpch", &[]).repeat(HEADERS));
        jpx(&wide_palette(), &rest)
    });
}

#[test]
fn layers_share_colour_specifications() {
    parse_stays_near_file_size(|| {
        many_layers(&boxed(b"colr", &[1, 0, 0, 0, 0, 0, 16]).repeat(4096))
    });
}

#[test]
fn layers_share_channel_definitions() {
    parse_stays_near_file_size(|| many_layers(&full_box(b"cdef", &[0; 6])));
}

#[test]
fn layers_share_pixel_formats() {
    parse_stays_near_file_size(|| many_layers(&full_box(b"pxfm", &[0; 4])));
}

#[test]
fn layers_share_one_registration() {
    parse_stays_near_file_size(|| many_layers(&long_registration()));
}

#[test]
fn repeated_codestream_headers_share_one_palette() {
    parse_stays_near_file_size(|| {
        let mut rest = boxed(b"jp2c", &hollow(8, 8));
        rest.extend(repeated(HEADERS as u32, &boxed(b"jpch", &wide_palette())));
        jpx(&[], &rest)
    });
}

#[test]
fn repeated_layers_share_one_registration() {
    parse_stays_near_file_size(|| {
        let mut children = boxed(b"jpch", &[]);
        children.extend(boxed(b"jplh", &long_registration()));
        let mut rest = boxed(b"jp2c", &hollow(8, 8));
        rest.extend(repeated(HEADERS as u32, &children));
        jpx(&[], &rest)
    });
}

#[test]
fn fragments_share_the_url_they_link_to() {
    parse_stays_near_file_size(|| {
        let mut url = vec![0; 4];
        url.extend([b'a'; 1 << 16]);
        let mut links = vec![0, 1];
        links.extend(boxed(b"url ", &url));
        let mut list = (HEADERS as u16).to_be_bytes().to_vec();
        list.extend([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1].repeat(HEADERS));
        let mut rest = boxed(b"dtbl", &links);
        rest.extend(boxed(b"ftbl", &boxed(b"flst", &list)));
        jpx(&[], &rest)
    });
}
