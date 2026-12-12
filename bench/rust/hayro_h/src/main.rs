//! Timing helper for hayro-jpeg2000, with the same arguments as the C helpers:
//!   hayro_h IN OUTSTEM|--engine
//! hayro decodes on one thread and always hands back 8-bit samples. With --engine the picture is
//! decoded and turned into its 8-bit interleaved bitmap (the crate's documented output) and
//! dropped; with OUTSTEM each channel of that bitmap is written as OUTSTEM_N.pgx.

use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};
use std::io::Write;
use std::process::ExitCode;

fn run(input: &str, stem: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(input)?;
    let image = Image::new(&data, &DecodeSettings::default()).map_err(|e| format!("{e:?}"))?;
    let (w, h) = (image.width() as usize, image.height() as usize);
    let mut ctx = DecoderContext::default();
    let decoded = image.decode(&mut ctx).map_err(|e| format!("{e:?}"))?;
    let bitmap = decoded.data_u8();
    let Some(stem) = stem else {
        std::hint::black_box(&bitmap);
        return Ok(());
    };
    let n = if w * h == 0 { 0 } else { bitmap.len() / (w * h) };
    for c in 0..n {
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{stem}_{c}.pgx"))?);
        writeln!(f, "PG ML + 8 {w} {h}")?;
        let plane: Vec<u8> = bitmap.iter().skip(c).step_by(n).copied().collect();
        f.write_all(&plane)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: hayro_h IN OUTSTEM|--engine");
        return ExitCode::from(64);
    }
    let stem = (args[1] != "--engine").then(|| args[1].as_str());
    match run(&args[0], stem) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hayro_h: {e}");
            ExitCode::from(1)
        }
    }
}
