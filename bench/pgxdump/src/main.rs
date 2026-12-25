use primejpeg::api::{Region, View};
use primejpeg::io::pgx::Writer;
use primejpeg::Document;
use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

/// FNV-1a, a byte at a time.
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn eat(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn run(
    input: &str,
    stem: Option<&str>,
    planes: bool,
    sum: bool,
    precise: bool,
    view: View,
) -> Result<(), Box<dyn std::error::Error>> {
    let data = primejpeg::io::Source::open(input)?;
    let mut doc = Document::parse_main_header(&data)?;
    doc.walk_view(&data, &view)?;
    doc.codestream.precise = precise;
    let Some(stem) = stem else {
        if !sum {
            // The engine alone: what it hands on is dropped.
            if planes
                || doc
                    .decode_view_bytes(&data, &view, false, &mut |_| Ok(()))?
                    .is_none()
            {
                doc.decode_view_stripes(&data, &view, &mut |_| Ok(()))?;
            }
            return Ok(());
        }
        // One sum of the bytes handed on, or of each component's samples: the same whatever
        // the heights of the stripes they come in.
        let mut all = Fnv::default();
        let mut each: Vec<Fnv> = Vec::new();
        if planes
            || doc
                .decode_view_bytes(&data, &view, false, &mut |b| {
                    all.eat(b);
                    Ok(())
                })?
                .is_none()
        {
            doc.decode_view_stripes(&data, &view, &mut |s| {
                each.resize_with(s.components.len(), Fnv::default);
                for (h, c) in each.iter_mut().zip(&s.components) {
                    c.data.iter().for_each(|v| h.eat(&v.to_le_bytes()));
                }
                Ok(())
            })?;
        }
        each.iter().for_each(|h| all.eat(&h.0.to_le_bytes()));
        println!("{:016x}", all.0);
        return Ok(());
    };
    let n = doc.codestream.siz.components.len();
    let heights = (0..n)
        .map(|c| doc.view_size(&view, Some(c)).map(|s| s.1))
        .collect::<primejpeg::Result<Vec<u32>>>()?;
    let mut out: Vec<Writer<BufWriter<File>>> = Vec::new();
    doc.decode_view_stripes(&data, &view, &mut |s| {
        if out.is_empty() {
            for (i, (c, &h)) in s.components.iter().zip(&heights).enumerate() {
                let f = File::create(format!("{stem}_{i}.pgx"))?;
                out.push(Writer::new(BufWriter::new(f), c, h)?);
            }
        }
        for (w, c) in out.iter_mut().zip(&s.components) {
            w.rows(c)?;
        }
        Ok(())
    })?;
    for w in out {
        w.finish()?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cap_arenas() {
    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }
    const M_ARENA_MAX: i32 = -8;
    const M_TOP_PAD: i32 = -2;
    // The heap then grows 64 MB at a time, in ranges wide enough for the kernel to back
    // with huge pages, instead of a page fault for every 4 KB the decoder first touches.
    unsafe {
        mallopt(M_ARENA_MAX, 4);
        mallopt(M_TOP_PAD, 64 << 20);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn cap_arenas() {}

fn main() -> ExitCode {
    cap_arenas();
    let mut args: Vec<String> = std::env::args().collect();
    let mut precise = false;
    let mut view = View::default();
    // Trailing options, in any order: --precise, --reduce N, --region X,Y,W,H.
    while args.len() > 3 {
        let last = args.pop().unwrap_or_default();
        if last == "--precise" {
            precise = true;
            continue;
        }
        let nums: Vec<u32> = last.split(',').filter_map(|v| v.parse().ok()).collect();
        match (args.pop().as_deref(), nums.as_slice()) {
            (Some("--reduce"), &[n]) => view.reduce = n,
            (Some("--region"), &[x, y, width, height]) => {
                view.region = Some(Region {
                    x,
                    y,
                    width,
                    height,
                });
            }
            _ => {
                args.clear();
                break;
            }
        }
    }
    let (input, stem, planes, sum) = match args.as_slice() {
        [_, input, flag] if flag == "--engine" => (input, None, false, false),
        [_, input, flag] if flag == "--planes" => (input, None, true, false),
        [_, input, flag] if flag == "--sum" => (input, None, false, true),
        [_, input, stem] => (input, Some(stem.as_str()), false, false),
        _ => {
            eprintln!(
                "usage: pgxdump <codestream> <output stem | --engine | --planes | --sum> [--precise] [--reduce N] [--region X,Y,W,H]"
            );
            return ExitCode::from(64);
        }
    };
    match run(input, stem, planes, sum, precise, view) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pgxdump: {input}: {e}");
            ExitCode::from(1)
        }
    }
}
