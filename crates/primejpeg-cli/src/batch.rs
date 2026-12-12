//! Folder runs: every file of a directory through one command, several at a time within a budget of
//! memory.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use primejpeg::Document;

type Res<T> = Result<T, Box<dyn std::error::Error>>;
type Job = fn(&str, &str, &[&str]) -> Res<()>;

/// The memory files in work may take together, by estimate: a file waits until there is room for
/// it, and one larger than the whole budget runs alone.
struct Budget {
    used: Mutex<u64>,
    freed: Condvar,
    limit: u64,
}

impl Budget {
    fn take(&self, n: u64) {
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        while *used > 0 && *used + n > self.limit {
            used = self
                .freed
                .wait(used)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *used += n;
    }

    fn give(&self, n: u64) {
        *self.used.lock().unwrap_or_else(PoisonError::into_inner) -= n;
        self.freed.notify_all();
    }
}

/// A file's estimated need: for a decode, its samples at eight bytes each and the file; else
/// sixteen times the file's size.
fn cost(cmd: &str, path: &Path) -> u64 {
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    if cmd != "decode" {
        return size * 16;
    }
    primejpeg::io::Source::open(path)
        .ok()
        .and_then(|d| Document::parse(&d).ok())
        .map_or(size * 16, |doc| {
            let s = &doc.codestream.siz;
            let comps = s.components.len() as u64;
            (s.width - s.x0) as u64 * (s.height - s.y0) as u64 * comps * 8 + size
        })
}

/// Runs `cmd` on every file of `--in-dir`, writing `--out-dir/<stem>.<--format>`; returns
/// whether every file succeeded.
pub fn run(cmd: &str, args: &[&str]) -> Res<bool> {
    let (mut input, mut output, mut format, mut memory) = (None, None, None, 2048u64);
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(&a) = it.next() {
        let mut value = || {
            it.next()
                .copied()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a {
            "--in-dir" => input = Some(value()?),
            "--out-dir" => output = Some(value()?),
            "--format" => format = Some(value()?.trim_start_matches('.')),
            "--memory" => memory = value()?.parse()?,
            _ => rest.push(a),
        }
    }
    let input = input.ok_or("--in-dir needs a directory")?;
    let output = output.ok_or("batch mode needs --out-dir")?;
    let format = format.ok_or("batch mode needs --format")?;
    std::fs::create_dir_all(output)?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(input)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let job: Job = match cmd {
        "encode" => crate::encode,
        _ => crate::decode,
    };
    let budget = Budget {
        used: Mutex::new(0),
        freed: Condvar::new(),
        limit: memory << 20,
    };
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(files.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let name = path.to_string_lossy();
                    let stem = path
                        .file_stem()
                        .map_or(name.clone(), |s| s.to_string_lossy());
                    let out = Path::new(output).join(format!("{stem}.{format}"));
                    let n = cost(cmd, path);
                    budget.take(n);
                    let done = job(&name, &out.to_string_lossy(), &rest);
                    budget.give(n);
                    if let Err(e) = done {
                        eprintln!("primejpeg: {name}: {e}");
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let failed = failed.into_inner();
    if failed > 0 {
        eprintln!("primejpeg: {failed} of {} files failed", files.len());
    }
    Ok(failed == 0)
}
