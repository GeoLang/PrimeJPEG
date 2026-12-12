#![no_main]
use libfuzzer_sys::fuzz_target;
use primejpeg::encode::Options;
use primejpeg::io::{self, yuv};

fn yuv(data: &[u8]) -> primejpeg::Result<io::Raster> {
    let nl = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let head = String::from_utf8_lossy(&data[..nl]);
    let mut f = head.split(' ');
    let (size, pix) = (f.next().unwrap_or(""), f.next().unwrap_or(""));
    let frame = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    yuv::read(
        &data[nl.min(data.len())..],
        yuv::Layout::parse(size, pix, frame)?,
    )
}

fn raw(data: &[u8]) -> primejpeg::Result<io::Raster> {
    let nl = data.iter().position(|&b| b == b'\n').unwrap_or(data.len());
    let layout = io::raw::Layout::parse(&String::from_utf8_lossy(&data[..nl]))?;
    io::raw::read(&data[nl.min(data.len())..], &layout)
}

fuzz_target!(|data: &[u8]| {
    let Some((&kind, body)) = data.split_first() else {
        return;
    };
    let raster = match kind % 14 {
        0 => io::tiff::read(body),
        1 => io::png::read(body),
        4 => io::jpeg::read(body),
        8 => io::bmp::read(body),
        9 => io::tga::read(body),
        10 => io::pfm::read(body),
        11 => io::pnm::read_pam(body),
        12 => raw(body),
        5 => {
            let _ = io::pnm::read(body);
            return;
        }
        6 => {
            let _ = io::pgx::read(body);
            return;
        }
        _ => yuv(body),
    };
    if let Ok(r) = raster {
        let _ = io::prepare(&r, None, &mut Options::default());
    }
});
