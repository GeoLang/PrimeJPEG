//! Timing helper for the j2k crate, with the same arguments as the C helpers:
//!   j2k_h IN OUTSTEM|--engine [--reduce N] [--region X,Y,W,H]
//!   j2k_h IN.raw W H C BITS SIGNED OUT RATIO [ht]      (saving; RATIO 0 is lossless)
//! THREADS sets the thread count. Opening with --engine decodes into a buffer in memory and keeps
//! nothing; with OUTSTEM each component is written as OUTSTEM_N.pgx at its own depth.

use j2k::{
    encode_j2k_lossless, encode_j2k_lossy, J2kBlockCodingMode, J2kDecoder, J2kEncodeValidation,
    J2kLosslessEncodeOptions, J2kLosslessSamples, J2kLossyEncodeOptions, J2kLossySamples,
    J2kRateTarget, J2kScratchPool, PixelFormat, Rect,
};
use std::io::Write;
use std::process::ExitCode;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn format(components: u16, depth: u8, signed: bool) -> Option<PixelFormat> {
    if depth > 16 {
        return None;
    }
    let wide = depth > 8;
    Some(match (components, wide, signed) {
        (1, false, false) => PixelFormat::Gray8,
        (1, true, false) => PixelFormat::Gray16,
        (1, _, true) => PixelFormat::GrayI16,
        (3, false, false) => PixelFormat::Rgb8,
        (3, true, false) => PixelFormat::Rgb16,
        (3, _, true) => PixelFormat::RgbI16,
        (4, false, false) => PixelFormat::Rgba8,
        (4, true, false) => PixelFormat::Rgba16,
        (4, _, true) => PixelFormat::RgbaI16,
        _ => return None,
    })
}

fn open(input: &str, stem: Option<&str>, reduce: u8, region: Option<Rect>) -> Res<()> {
    let bytes = std::fs::read(input)?;
    let mut dec = J2kDecoder::new(&bytes)?;
    let info = dec.info().clone();
    let (w, h) = info.dimensions;
    if let Some(stem) = stem {
        // Components as coded, for comparing with the other decoders.
        let comps = dec.decode_native_components()?;
        for (i, p) in comps.planes().iter().enumerate() {
            let (pw, ph) = p.dimensions();
            let n = p.bytes_per_sample() as usize;
            let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{stem}_{i}.pgx"))?);
            let depth = p.bit_depth();
            writeln!(f, "PG ML {} {} {} {}", if p.signed() { '-' } else { '+' }, depth, pw, ph)?;
            let out = if depth <= 8 { 1 } else if depth <= 16 { 2 } else { 4 };
            for s in p.data().chunks_exact(n) {
                let mut v = [0u8; 8];
                v[..n].copy_from_slice(s);
                let x = i64::from_le_bytes(v);
                let x = if p.signed() && n < 8 { (x << (64 - 8 * n)) >> (64 - 8 * n) } else { x };
                f.write_all(&(x as u32).to_be_bytes()[4 - out..])?;
            }
        }
        return Ok(());
    }
    let Some(fmt) = format(info.components, info.bit_depth, false) else {
        dec.decode_native_components()?;
        return Ok(());
    };
    let area = region.unwrap_or(Rect { x: 0, y: 0, w, h });
    let plan = match dec.region_decode_plan(fmt, area, reduce) {
        Ok(p) => p,
        // A colour space the crate has no packed layout for (sYCC, CMYK, ICC...): its sRGB route.
        Err(_) => {
            let img = if reduce == 0 && region.is_none() {
                dec.decode_srgb8()?
            } else {
                dec.decode_region_srgb8_at_reduction(area, reduce)?
            };
            std::hint::black_box(&img);
            return Ok(());
        }
    };
    let mut out = vec![0u8; plan.buffer_bytes];
    if reduce == 0 && region.is_none() {
        dec.decode_into(&mut out, plan.row_bytes, fmt)?;
    } else {
        let mut pool = J2kScratchPool::new();
        dec.decode_region_scaled_pow2_into(&mut pool, &mut out, plan.row_bytes, fmt, area, reduce)?;
    }
    std::hint::black_box(&out);
    Ok(())
}

fn save(a: &[String]) -> Res<()> {
    let (w, h, c, bits) = (a[1].parse::<u32>()?, a[2].parse::<u32>()?, a[3].parse::<u16>()?, a[4].parse::<u8>()?);
    let signed = a[5] == "1";
    let ratio: f64 = a[7].parse()?;
    let ht = a.get(8).map(String::as_str) == Some("ht");
    let planar = std::fs::read(&a[0])?;
    let n = if bits <= 8 { 1 } else { 2 };
    let plane = w as usize * h as usize;
    // Planar in, interleaved for the encoder.
    let mut px = vec![0u8; planar.len()];
    for k in 0..c as usize {
        for i in 0..plane {
            let from = (k * plane + i) * n;
            let to = (i * c as usize + k) * n;
            px[to..to + n].copy_from_slice(&planar[from..from + n]);
        }
    }
    let mode = if ht { J2kBlockCodingMode::HighThroughput } else { J2kBlockCodingMode::Classic };
    let cs = if ratio == 0.0 {
        // The 512 MiB default cap is raised, as its documentation offers for large pictures (the
        // lossy options have no such setting).
        let opts = J2kLosslessEncodeOptions::default()
            .with_block_coding_mode(mode)
            .with_max_decomposition_levels(Some(5))
            .with_validation(J2kEncodeValidation::External)
            .with_max_host_allocation_bytes(Some(1 << 40));
        encode_j2k_lossless(J2kLosslessSamples::new(&px, w, h, c, bits, signed)?, &opts)?.codestream
    } else {
        let bytes = (plane as f64 * c as f64 * bits as f64 / 8.0 / ratio) as u64;
        let opts = J2kLossyEncodeOptions::default()
            .with_block_coding_mode(mode)
            .with_max_decomposition_levels(Some(5))
            .with_rate_target(Some(J2kRateTarget::Bytes(bytes)))
            .with_validation(J2kEncodeValidation::External);
        encode_j2k_lossy(J2kLossySamples::new(&px, w, h, c, bits, signed)?, &opts)?.codestream
    };
    std::fs::write(&a[6], cs)?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads = std::env::var("THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or(1usize);
    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    let r = if args.len() == 8 || args.len() == 9 {
        save(&args)
    } else if args.len() >= 2 && args.len() % 2 == 0 {
        let mut reduce = 0u8;
        let mut region = None;
        for p in args[2..].chunks(2) {
            match p[0].as_str() {
                "--reduce" => reduce = p[1].parse().unwrap_or(0),
                "--region" => {
                    let v: Vec<u32> = p[1].split(',').filter_map(|s| s.parse().ok()).collect();
                    if v.len() == 4 {
                        region = Some(Rect { x: v[0], y: v[1], w: v[2], h: v[3] });
                    }
                }
                _ => {}
            }
        }
        let stem = (args[1] != "--engine").then(|| args[1].as_str());
        open(&args[0], stem, reduce, region)
    } else {
        eprintln!("usage: j2k_h IN OUTSTEM|--engine [--reduce N] [--region X,Y,W,H] | IN.raw W H C BITS SIGNED OUT RATIO [ht]");
        return ExitCode::from(64);
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("j2k_h: {e}");
            ExitCode::from(1)
        }
    }
}
