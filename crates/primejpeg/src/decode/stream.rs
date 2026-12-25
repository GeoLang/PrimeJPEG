//! Stripe-by-stripe decoding of tile rows.

use super::dwt::{self, Chain, Plans, Rows, level_reach};
use super::fixed::{Fix, Fix53};
use super::geom::{self, Rect};
use super::image::{
    Coding, Component, Image, OutputSpec, Prep, band_blocks, block_decode, fixed_point, limit,
    output_specs,
};
use super::out::{Coef, Dst, Slim, interleave, store};
use super::region;
use super::t2::{self, Tile, TileComponent};
use super::xfer::{Feed, Job, Lower, Part, Seen, Strip, Upper, Window, fit};
use crate::codestream::Codestream;
use crate::error::{Error, Result};
use crate::io::source;
use crate::sched::{self, Scope};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};

const STRIPE: u32 = 16;

/// How much taller stripes are with several threads.
const TALL: u32 = 1;

/// Stripes a panel may be ahead of the sink with several threads, each with its own rows
/// of output.
const SLOTS: usize = 4;

/// Stripes a tile row is cut into at most.
const MOST: u64 = 1 << 16;

/// Samples a thread should find in a cut of tiles that have no wavelet level, at least.
const FLAT: u64 = 1 << 16;

/// Samples of a tile that one thread decodes whole, at most.
const SMALL: u64 = 1 << 16;

/// The cuts of `band` to decode one after another when none of its tiles has a wavelet level
/// to undo; else the band itself. Such a tile's rows of code-blocks stand alone, so a cut of
/// whole rows of them is finished and handed on before the next is begun, and the band is
/// never held whole.
fn flat_cuts(preps: &[Prep], odd: &[Prep], band: Rect, threads: usize) -> Vec<Rect> {
    let mut codings = preps.iter().chain(odd).flat_map(|p| &p.codings);
    let mut rows = 0u64;
    let flat = codings.all(|k| {
        let top = &k.tc.resolutions[k.keep - 1];
        let high = (1u64 << k.tc.coding.block_height_exp) << top.vshift.min(16);
        rows = rows.max(high * k.tc.dy as u64);
        k.keep == 1
    });
    // Several threads have two cuts in hand at a time, each half the size.
    let share = if threads > 1 {
        FLAT / OPEN as u64
    } else {
        FLAT
    };
    let want = (threads as u64 * share).div_ceil(band.width().max(1) as u64);
    let step = rows.saturating_mul(want.div_ceil(rows.max(1)).max(1));
    if !flat || step == 0 || step >= band.height() as u64 {
        return vec![band];
    }
    let mut cuts = Vec::new();
    let mut y0 = band.y0;
    while y0 < band.y1 {
        let y1 = ((y0 as u64 / step + 1) * step).min(band.y1 as u64) as u32;
        cuts.push(Rect { y0, y1, ..band });
        y0 = y1;
    }
    cuts
}

/// Cuts being decoded at a time when several threads decode them.
const OPEN: usize = 2;

#[derive(Clone, Copy)]
struct Planes<'a> {
    specs: &'a [OutputSpec],
    rows: &'a [Rows<i32>],
}

fn zero_rect(cs: &Codestream, reduce: u32, pl: Planes<'_>, rect: Rect) {
    if rect.is_empty() {
        return;
    }
    let sub = output_specs(cs, reduce, rect);
    for ((s, base), dst) in sub.iter().zip(pl.specs).zip(pl.rows) {
        let (w, h) = (s.width as usize, s.height as usize);
        if w == 0 || h == 0 {
            continue;
        }
        let dx = (s.ox - base.ox) as usize;
        let dy = (s.oy - base.oy) as usize;
        for y in 0..h {
            dst.segment(dx, dy + y, w).fill(0);
        }
    }
}

/// The cuts of a row of tiles without wavelet levels, decoded [`OPEN`] at a time and handed on
/// in order: while one cut is finished and taken by the sink, the threads have the
/// code-blocks of the next to decode, so none waits at the end of a cut.
struct Cuts<'r, 's> {
    cs: &'r Codestream,
    preps: &'r [Prep<'r>],
    odd: &'r [Prep<'r>],
    cuts: &'r [Rect],
    reduce: u32,
    planes: Option<Planes<'r>>,
    /// The rows of the open cuts, by cut round a ring (unused when writing directly to `planes`).
    lanes: Vec<Mutex<Out>>,
    done: Vec<AtomicBool>,
    hand: Mutex<Hand<'s>>,
    handing: AtomicBool,
    handed: AtomicUsize,
    stop: AtomicBool,
    failed: Mutex<Option<Error>>,
}

impl Cuts<'_, '_> {
    fn start<'x>(&'x self, s: &rayon::Scope<'x>, k: usize) {
        s.spawn(move |s| {
            if !self.stop.load(SeqCst)
                && let Err(e) = self.cut(k)
            {
                sched::lock(&self.failed).get_or_insert(e);
                self.stop.store(true, SeqCst);
            }
            self.done[k].store(true, SeqCst);
            self.hand(s);
        });
    }

    fn cut(&self, k: usize) -> Result<()> {
        let part = self.cuts[k];
        if let Some(pl) = self.planes {
            return self
                .preps
                .par_iter()
                .chain(self.odd)
                .map(|p| p.finish(self.cs, part, pl.specs, pl.rows))
                .collect::<Result<Vec<()>>>()
                .map(|_| ());
        }
        let specs = output_specs(self.cs, self.reduce, part);
        // The cut that had these rows before has been handed on, so no one else holds them.
        let mut lane = sched::lock(&self.lanes[k % OPEN]);
        reset(&mut lane.image, &specs, true)?;
        let rows = views(&mut lane.image);
        self.preps
            .par_iter()
            .chain(self.odd)
            .map(|p| p.finish(self.cs, part, &specs, &rows))
            .collect::<Result<Vec<()>>>()?;
        lane.pack();
        Ok(())
    }

    /// Hands on the cuts that are done, in order, and starts the cut after each. A thread
    /// that finds another handing on leaves; that one looks again once it is done.
    fn hand<'x>(&'x self, s: &rayon::Scope<'x>) {
        let n = self.cuts.len();
        let ready = || {
            let k = self.handed.load(SeqCst);
            k < n && self.done[k].load(SeqCst)
        };
        while ready() {
            if self.handing.swap(true, SeqCst) {
                return;
            }
            let mut h = sched::lock(&self.hand);
            while h.next < n && self.done[h.next].load(SeqCst) {
                let k = h.next;
                if self.planes.is_none() && h.sent.is_ok() && !self.stop.load(SeqCst) {
                    h.sent = (h.sink)(&mut sched::lock(&self.lanes[k % OPEN]));
                }
                if h.sent.is_err() {
                    self.stop.store(true, SeqCst);
                }
                h.next += 1;
                self.handed.store(h.next, SeqCst);
                if k + OPEN < n {
                    self.start(s, k + OPEN);
                }
            }
            drop(h);
            self.handing.store(false, SeqCst);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn overlapped(
    cs: &Codestream,
    preps: &[Prep],
    odd: &[Prep],
    cuts: &[Rect],
    reduce: u32,
    planes: Option<Planes<'_>>,
    out: &mut Out,
    sink: Sink,
) -> Result<()> {
    let big = out.big;
    let first = std::mem::replace(out, Out::new(big));
    let lanes = if planes.is_some() {
        Vec::new()
    } else {
        std::iter::once(first)
            .chain((1..OPEN).map(|_| Out::new(big)))
            .map(Mutex::new)
            .collect()
    };
    let run = Cuts {
        cs,
        preps,
        odd,
        cuts,
        reduce,
        planes,
        lanes,
        done: cuts.iter().map(|_| AtomicBool::new(false)).collect(),
        hand: Mutex::new(Hand {
            next: 0,
            sink,
            sent: Ok(()),
        }),
        handing: AtomicBool::new(false),
        handed: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
        failed: Mutex::new(None),
    };
    rayon::scope(|s| (0..OPEN.min(cuts.len())).for_each(|k| run.start(s, k)));
    let Cuts {
        mut lanes,
        hand,
        failed,
        ..
    } = run;
    if !lanes.is_empty() {
        *out = lanes
            .swap_remove(0)
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
    }
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    hand.into_inner().unwrap_or_else(|e| e.into_inner()).sent
}

fn stripes(k: &Coding, area: Rect, threads: usize) -> Vec<Rect> {
    let top = &k.tc.resolutions[k.keep - 1];
    let tall = if threads > 1 { TALL } else { 0 };
    let rows = ((STRIPE << tall) << top.vshift.min(16)).saturating_mul(k.tc.dy) as u64;
    // Taller ones for a picture of more rows than any real one has: what is planned and kept
    // for each stripe then stays small beside the picture. So many rows leave few columns.
    let rows = rows
        * (area.height() as u64)
            .div_ceil(rows.saturating_mul(MOST))
            .max(1);
    let mut y = area.y0;
    let mut out = Vec::new();
    while y < area.y1 {
        let y1 = ((y as u64 / rows + 1) * rows).min(area.y1 as u64) as u32;
        out.push(Rect { y0: y, y1, ..area });
        y = y1;
    }
    out
}

/// Rows handed to a sink: `i32` planes, or interleaved samples in `bytes` when `big` is set
/// (big-endian two-byte samples when it is true).
pub(super) struct Out {
    pub(super) image: Image,
    pub(super) bytes: Vec<u8>,
    pub(super) big: Option<bool>,
}

impl Out {
    pub(super) fn new(big: Option<bool>) -> Out {
        Out {
            image: Image {
                components: Vec::new(),
            },
            bytes: Vec::new(),
            big,
        }
    }

    fn two(&self) -> bool {
        self.image
            .components
            .first()
            .is_some_and(|c| c.precision > 8)
    }

    fn reset(&mut self, specs: &[OutputSpec], zero: bool) -> Result<()> {
        if self.big.is_none() {
            return reset(&mut self.image, specs, zero);
        }
        let total = limit(specs)?;
        self.image.components = specs.iter().map(|s| s.component(Vec::new())).collect();
        let n = total as usize * (1 + self.two() as usize);
        if n > self.bytes.capacity() {
            crate::reserve(n as u64)?;
        }
        if zero {
            self.bytes.clear();
        }
        fit(&mut self.bytes, n);
        Ok(())
    }

    fn dst(&mut self) -> Dst {
        let Some(big) = self.big else {
            return Dst::Planes(views(&mut self.image));
        };
        let (two, comps) = (self.two(), &self.image.components);
        let w = comps.first().map_or(0, |c| c.width as usize) * comps.len() * (1 + two as usize);
        Dst::Bytes(Rows::new(&mut self.bytes, w), two, big)
    }

    fn pack(&mut self) {
        if let Some(big) = self.big {
            interleave(&self.image, self.two(), big, &mut self.bytes);
        }
    }

    /// Copies in the rows this stripe covers of the tiles decoded whole beside it; `at` counts
    /// the rows of each component handed on so far.
    fn patch(&mut self, sides: &[Side], at: &mut [usize]) {
        let two = self.two();
        let Out { image, bytes, big } = self;
        let n = image.components.len();
        let px = n * (1 + two as usize);
        for (j, c) in image.components.iter_mut().enumerate() {
            let (w, h) = (c.width as usize, c.height as usize);
            for s in sides {
                let (src, x) = (&s.image.components[j], s.xs[j]);
                let sw = src.width as usize;
                if sw == 0 || x + sw > w {
                    continue;
                }
                for (y, row) in src.data.chunks_exact(sw).skip(at[j]).take(h).enumerate() {
                    match *big {
                        None => c.data[y * w + x..][..sw].copy_from_slice(row),
                        Some(big) => {
                            let out = &mut bytes[(y * w + x) * px..][..sw * px];
                            for (o, &v) in out.chunks_exact_mut(px).zip(row) {
                                store(o, j, v, two, big);
                            }
                        }
                    }
                }
            }
            at[j] += h;
        }
    }
}

/// A tile decoded whole beside a row of stripes: its planes, and where each starts across.
struct Side {
    image: Image,
    xs: Vec<usize>,
}

pub(super) type Sink<'a> = &'a mut (dyn FnMut(&mut Out) -> Result<()> + Send);

struct Fetched {
    file: source::Fetch,
    plans: TilePlans,
}

#[derive(Default)]
struct TilePlans(BTreeMap<u32, Mutex<Option<t2::TilePlan>>>);

impl TilePlans {
    fn take(&self, tile: u32) -> Option<t2::TilePlan> {
        self.0.get(&tile).and_then(|p| sched::lock(p).take())
    }
}

fn fetch_region(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    bands: &[Rect],
    needed: &[(u32, u32)],
) -> Result<Option<Fetched>> {
    let Some(mut file) = source::Fetch::over(data)? else {
        return Ok(None);
    };
    let tile_part_headers = needed
        .iter()
        .flat_map(|&(_, t)| cs.parts(t).map(|p| p.offset..p.data.start));
    file.fill(
        std::iter::once(0..cs.main_header_end)
            .chain(tile_part_headers)
            .collect(),
    )?;
    let (spans, plans): (Vec<_>, Vec<_>) = needed
        .par_iter()
        .map(|&(q, t)| {
            let band = bands[q as usize];
            t2::wanted_spans(cs, file.bytes(), t, &|tile| wanted(cs, tile, reduce, band))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    file.fill(spans.into_iter().flatten().collect())?;
    let tiles = needed.iter().map(|&(_, t)| t);
    let plans = TilePlans(tiles.zip(plans.into_iter().map(Mutex::new)).collect());
    Ok(Some(Fetched { file, plans }))
}

pub(super) fn stream(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    big: Option<bool>,
    sink: Sink,
) -> Result<Vec<Error>> {
    stream_with(cs, data, reduce, area, big, None, sink)
}

/// Decodes `area` at `reduce` straight into caller-owned `i32` `planes` matching [`output_specs`],
/// skipping intermediate row buffers and copies.
pub(super) fn stream_planes(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    specs: &[OutputSpec],
    planes: &mut [&mut [i32]],
) -> Result<Vec<Error>> {
    let rows: Vec<Rows<i32>> = specs
        .iter()
        .zip(planes.iter_mut())
        .map(|(s, p)| Rows::new(p, s.width as usize))
        .collect();
    let pl = Planes { specs, rows: &rows };
    let mut noop = |_: &mut Out| Ok(());
    stream_with(cs, data, reduce, area, None, Some(pl), &mut noop)
}

fn stream_with(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    big: Option<bool>,
    planes: Option<Planes<'_>>,
    sink: Sink,
) -> Result<Vec<Error>> {
    let siz = &cs.siz;
    limit(&output_specs(cs, reduce, area))?;
    if let Some(tile) = geom::tiles_over(siz, area)
        .into_iter()
        .find(|&t| !cs.tile_walked(t))
    {
        return Err(Error::invalid(
            "tile",
            format!("tile {tile} lies past the tile-parts walked so far"),
        ));
    }
    let across = siz.tiles_across();
    let mut out = Out::new(big);
    let mut warnings = Vec::new();
    let bands: Vec<Rect> = (0..siz.tiles_down())
        .map(|q| {
            let row = geom::tile_owned(siz, q * across);
            Rect {
                y0: row.y0.max(area.y0),
                y1: row.y1.min(area.y1),
                ..area
            }
        })
        .collect();
    // Rows of short tiles are decoded whole, several rows together: stripes would be set up
    // for every tile to carry a few rows each, at any number of threads.
    let many = siz.tiles_down() >= 8 && siz.tile_height < SHORT;
    let short = if many { SHORT } else { 0 };
    let mut rows: Vec<Vec<u32>> = Vec::new();
    for q in (0..siz.tiles_down()).filter(|&q| !bands[q as usize].is_empty()) {
        if let Some(pl) = planes {
            for t in q * across..(q + 1) * across {
                let owned = geom::tile_owned(siz, t).intersect(&bands[q as usize]);
                if !owned.is_empty() && cs.parts(t).next().is_none() {
                    zero_rect(cs, reduce, pl, owned);
                }
            }
        }
        match rows.last_mut() {
            Some(g) if bands[g[g.len() - 1] as usize].y1 - bands[g[0] as usize].y0 < short => {
                g.push(q)
            }
            _ => rows.push(vec![q]),
        }
    }
    let tiles = |g: &[u32]| -> Vec<(u32, u32)> {
        g.iter()
            .flat_map(|&q| {
                (q * across..(q + 1) * across)
                    .filter(|&t| {
                        !geom::tile_owned(siz, t).intersect(&area).is_empty()
                            && cs.parts(t).next().is_some()
                    })
                    .map(move |t| (q, t))
            })
            .collect()
    };
    let needed: Vec<(u32, u32)> = rows.iter().flat_map(|g| tiles(g)).collect();
    let has_packet_lengths = needed
        .iter()
        .any(|&(_, t)| cs.parts(t).any(|p| !p.plt.is_empty()));
    let fetches_bytes = reduce == 0 || has_packet_lengths || !cs.plm.is_empty();
    let fetched = match area != geom::image_rect(siz) && fetches_bytes {
        true => fetch_region(cs, data, reduce, &bands, &needed)?,
        false => None,
    };
    let no_plans = TilePlans::default();
    let (data, plans) = fetched
        .as_ref()
        .map_or((data, &no_plans), |f| (f.file.bytes(), &f.plans));
    let read = |(q, t): (u32, u32)| {
        let band = bands[q as usize];
        let owned = geom::tile_owned(siz, t).intersect(&band);
        (
            owned,
            t2::read_tile_lazy(
                cs,
                data,
                t,
                reduce,
                &|tile| wanted(cs, tile, reduce, band),
                plans.take(t),
            ),
        )
    };
    // A lone thread gains nothing from reading the next row of tiles while this one is
    // decoded, and would hold the tables and the bytes of both.
    let lone = rayon::current_num_threads() == 1;
    // Finding the tile-parts has read its way through a mapped file; none of that is
    // needed again before the tiles are read.
    source::discard(data, 0..data.len());
    let threads = rayon::current_num_threads();
    let count = needed.len();
    let widest_row = needed
        .chunk_by(|a, b| a.0 == b.0)
        .map(<[_]>::len)
        .max()
        .unwrap_or(1);
    let comps = siz.components.len() as u64;
    let reduced = |v: u32| geom::ceil_shift(v, reduce) as u64;
    let px = reduced(siz.tile_width) * reduced(siz.tile_height);
    let whole = siz.tile_height < SHORT;
    let fits = match whole {
        true => threads as u64 * px * comps * WHOLE <= TILES,
        false => px <= ONE_TILE,
    };
    // A row of tiles is held until its last tile is decoded: rows of whole tiles as 4-byte
    // samples and as handed on, others as handed on. Direct plane writes hold no row ring.
    let open = threads.div_ceil(widest_row) as u64 + 1;
    let deep = siz.components.iter().any(|c| c.precision > 8);
    // Planes of rows of tiles decoded stripe by stripe are held at the samples' own size.
    let slim = planes.is_none() && big.is_none() && !whole && slim(cs, reduce, area);
    let held = match (whole, big) {
        (true, Some(_)) => 5 + deep as u64,
        (false, None) if slim => 1 + deep as u64,
        (_, None) => 4,
        (false, Some(_)) => 1 + deep as u64,
    };
    let row_bytes = reduced(siz.tile_height) * reduced(area.width()) * comps * held;
    let open = match planes {
        Some(_) => open,
        None => open.min(LANES / row_bytes.max(1)),
    };
    // Tiles too small to share out are worth a thread each as soon as there are two of them;
    // larger ones only when there are enough to keep every thread in tiles.
    let enough = count >= 2 * threads || count >= 2 && px <= SMALL;
    // Overlapping tiles share a column and a row, which only one of them writes: they are
    // decoded each over the part it owns.
    let overlap = siz.overlap.is_some();
    if !lone && enough && fits && open >= 2 && !overlap {
        let rows: Vec<Row> = (0..siz.tiles_down())
            .filter(|&q| !bands[q as usize].is_empty())
            .map(|q| Row {
                band: bands[q as usize],
                tiles: tiles(&[q]).into_iter().map(|(_, t)| t).collect(),
                left: AtomicUsize::new(0),
            })
            .collect();
        return by_tiles(
            cs,
            data,
            plans,
            reduce,
            big,
            planes,
            sink,
            &rows,
            open as usize,
            whole,
            slim,
        );
    }
    let mut next: Vec<(Rect, Result<Tile>)> = Vec::new();
    for (n, g) in rows.iter().enumerate() {
        if n == 0 || lone {
            next = tiles(g).into_par_iter().map(read).collect();
        }
        let band = Rect {
            y1: bands[g[g.len() - 1] as usize].y1,
            ..bands[g[0] as usize]
        };
        let mut kept = Vec::new();
        for (owned, r) in std::mem::take(&mut next) {
            match r {
                Ok(mut t) => {
                    warnings.append(&mut t.warnings);
                    kept.push(t);
                }
                Err(e)
                    if cs.strict
                        || matches!(e, Error::Unsupported { .. } | Error::Memory { .. }) =>
                {
                    return Err(e);
                }
                Err(e) => {
                    if let Some(pl) = planes {
                        zero_rect(cs, reduce, pl, owned);
                    }
                    warnings.push(e);
                }
            }
        }
        let ahead: Vec<(u32, u32)> = match rows.get(n + 1) {
            Some(g) if !lone => tiles(g),
            _ => Vec::new(),
        };
        let slots: Vec<OnceLock<(Rect, Result<Tile>)>> =
            ahead.iter().map(|_| OnceLock::new()).collect();
        let reads: Vec<sched::Job> = ahead
            .iter()
            .zip(&slots)
            .map(|(&t, s)| {
                let read = &read;
                Box::new(move || {
                    let _ = s.set(read(t));
                }) as sched::Job
            })
            .collect();
        let specs = output_specs(cs, reduce, band);
        let preps = kept
            .iter()
            .map(|t| Prep::new(cs, data, t, reduce, &specs))
            .collect::<Result<Vec<_>>>()?;
        // A tile whose window has no stripe layout, as a cut through its levels can leave it,
        // is decoded whole beside the rest of its row.
        let (preps, odd): (Vec<Prep>, Vec<Prep>) = preps
            .into_iter()
            .partition(|p| g.len() > 1 || p.layout(p.tile.rect.intersect(&band)).is_some());
        let streamed = match g.len() {
            1 if !overlap => stream_band(
                cs, &preps, &odd, reduce, band, planes, &mut out, sink, reads, threads, true,
            )?,
            _ => {
                drop(reads);
                false
            }
        };
        let (rest, done) = rayon::join(
            || {
                ahead
                    .par_iter()
                    .zip(&slots)
                    .filter(|(_, s)| s.get().is_none())
                    .for_each(|(&t, s)| {
                        let _ = s.set(read(t));
                    })
            },
            || -> Result<()> {
                if !streamed {
                    let cuts = match g.len() {
                        1 if !overlap => flat_cuts(&preps, &odd, band, threads),
                        _ => vec![band],
                    };
                    if cuts.len() > 1 && threads > 1 {
                        return overlapped(cs, &preps, &odd, &cuts, reduce, planes, &mut out, sink);
                    }
                    // Tiles with a last level to undo pack 8-bit pixels as they undo it.
                    let mut codings = preps.iter().chain(&odd).flat_map(|p| &p.codings);
                    let levels = codings.all(|k| k.keep > 1);
                    for part in cuts {
                        if let Some(pl) = planes {
                            preps
                                .par_iter()
                                .chain(&odd)
                                .map(|p| {
                                    let own = part.intersect(&geom::tile_owned(siz, p.tile.index));
                                    p.finish(cs, own, pl.specs, pl.rows)
                                })
                                .collect::<Result<Vec<()>>>()?;
                            continue;
                        }
                        let specs = output_specs(cs, reduce, part);
                        let shallow = specs.first().is_some_and(|s| s.precision <= 8);
                        if out.big.is_some() && shallow && levels {
                            out.reset(&specs, true)?;
                            let dst = out.dst();
                            preps
                                .par_iter()
                                .chain(&odd)
                                .map(|p| {
                                    let own = part.intersect(&geom::tile_owned(siz, p.tile.index));
                                    whole_tile(cs, reduce, p, own, &specs, &dst)
                                })
                                .collect::<Result<Vec<()>>>()?;
                            sink(&mut out)?;
                            continue;
                        }
                        reset(&mut out.image, &specs, true)?;
                        let rows = views(&mut out.image);
                        preps
                            .par_iter()
                            .chain(&odd)
                            .map(|p| {
                                let own = part.intersect(&geom::tile_owned(siz, p.tile.index));
                                p.finish(cs, own, &specs, &rows)
                            })
                            .collect::<Result<Vec<()>>>()?;
                        out.pack();
                        sink(&mut out)?;
                    }
                }
                Ok(())
            },
        );
        let () = rest;
        done?;
        next = slots.into_iter().filter_map(OnceLock::into_inner).collect();
        // These tiles are done with: a mapped file can let all of their bytes go.
        for part in kept.iter().flat_map(|t| cs.parts(t.index)) {
            source::discard(data, part.data.clone());
        }
        drop(preps);
        drop(odd);
        // No tile is read after the last row: its tables are let go behind the caller's back
        // by a thread with nothing else to do, not while the caller waits.
        match n + 1 == rows.len() && !lone {
            true => rayon::spawn(move || drop(kept)),
            false => drop(kept),
        }
    }
    let sent = !rows.is_empty();
    if !sent {
        if let Some(pl) = planes {
            zero_rect(cs, reduce, pl, area);
        } else {
            reset(&mut out.image, &output_specs(cs, reduce, area), true)?;
            out.pack();
            sink(&mut out)?;
        }
    }
    Ok(warnings)
}

/// Decodes tile `p` whole over `part` into `dst`: straight into its rows of 8-bit pixels
/// where the tile's last level packs into them, else through planes of the tile's own.
fn whole_tile(
    cs: &Codestream,
    reduce: u32,
    p: &Prep,
    part: Rect,
    specs: &[OutputSpec],
    dst: &Dst,
) -> Result<()> {
    let lazy = match dst {
        Dst::Planes(rows) => return p.finish(cs, part, specs, rows),
        Dst::Bytes(rows, false, _) => match p.finish_bytes(cs, part, specs, rows)? {
            None => return Ok(()),
            lazy => lazy,
        },
        Dst::Bytes(..) | Dst::Slim(_) => None,
    };
    let area = p.tile.rect.intersect(&part);
    let own = output_specs(cs, reduce, area);
    let mut o = Out::new(None);
    reset(&mut o.image, &own, true)?;
    let rows = views(&mut o.image);
    match lazy {
        Some(lazy) => p.put(cs, lazy, &own, &rows)?,
        None => p.finish(cs, area, &own, &rows)?,
    }
    let from = |f: fn(&OutputSpec) -> u32| -> Vec<usize> {
        let each = own.iter().zip(specs);
        each.map(|(s, b)| (f(s) - f(b)) as usize).collect()
    };
    put(&o, &from(|s| s.ox), &mut from(|s| s.oy), dst);
    Ok(())
}

/// Bytes a whole tile takes to decode, per sample of each component: bands, then each
/// level's interleaved and lifted copies, in 8-byte samples.
const WHOLE: u64 = 24;

/// Bytes the short tiles that threads decode whole at once may take in all.
const TILES: u64 = 16 << 20;

/// Samples of a tile a thread decodes stripe by stripe on its own, at most; larger ones
/// are better shared by threads.
const ONE_TILE: u64 = 1 << 18;

/// Bytes the open rows of tiles may hold, interleaved: two rows of 256-row tiles 10k samples
/// wide in three components. Past it a row of tiles is decoded as one stripe pipeline, which
/// ramps up and down at every row: many-tile pictures run 2.5x slower that way at 8 threads.
const LANES: u64 = 16 << 20;

/// A row of tiles decoded as jobs of their own.
struct Row {
    band: Rect,
    tiles: Vec<u32>,
    /// Tiles yet to be decoded.
    left: AtomicUsize,
}

/// Decodes a picture of many small tiles with each tile on one thread, as a job of its own,
/// and hands the rows of tiles on in order. As many rows are open at a time as keep the
/// threads busy; a row's tiles write their columns of the row's own rows. Short tiles are
/// decoded whole, others stripe by stripe.
#[allow(clippy::too_many_arguments)]
fn by_tiles(
    cs: &Codestream,
    data: &[u8],
    plans: &TilePlans,
    reduce: u32,
    big: Option<bool>,
    planes: Option<Planes<'_>>,
    sink: Sink,
    rows: &[Row],
    open: usize,
    whole: bool,
    slim: bool,
) -> Result<Vec<Error>> {
    let open = open.min(rows.len());
    let job = Tiles {
        cs,
        data,
        plans,
        reduce,
        rows,
        whole,
        slim,
        planes,
        lanes: (0..open)
            .map(|_| {
                Mutex::new(Lane {
                    out: Out::new(big),
                    view: Arc::new((Vec::new(), Dst::Planes(Vec::new()))),
                    planes: Vec::new(),
                })
            })
            .collect(),
        hand: Mutex::new(Hand {
            next: 0,
            sink,
            sent: Ok(()),
        }),
        handing: AtomicBool::new(false),
        handed: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
        failed: Mutex::new(None),
        warned: Mutex::new(Vec::new()),
        unstarted: AtomicUsize::new(rows.iter().map(|row| row.tiles.len()).sum()),
    };
    // Counted before any row starts: a row that finishes while the first ones are still
    // being started hands on from its own thread, and must not take one not yet started
    // for one that is done.
    for row in rows {
        row.left.store(row.tiles.len(), SeqCst);
    }
    rayon::scope(|s| {
        (0..open).for_each(|r| job.start(s, r));
        job.hand(s);
    });
    let Tiles {
        hand,
        failed,
        warned,
        ..
    } = job;
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    hand.into_inner().unwrap_or_else(|e| e.into_inner()).sent?;
    let mut warned = warned.into_inner().unwrap_or_else(|e| e.into_inner());
    warned.sort_by_key(|w| w.0);
    Ok(warned.into_iter().flat_map(|w| w.1).collect())
}

/// Copies rows a tile's decode hands on, in `o`, into the rows of its row of tiles: at
/// columns `x` and below `at` rows already copied, of each component.
fn put(o: &Out, x: &[usize], at: &mut [usize], out: &Dst) {
    let comps = &o.image.components;
    match out {
        Dst::Planes(rows) => {
            for (j, (c, rows)) in comps.iter().zip(rows).enumerate() {
                let (w, h) = (c.width as usize, c.height as usize);
                if w > 0 {
                    for (y, row) in c.data.chunks_exact(w).take(h).enumerate() {
                        rows.segment(x[j], at[j] + y, w).copy_from_slice(row);
                    }
                }
                at[j] += h;
            }
        }
        Dst::Slim(rows) => {
            for (j, (c, rows)) in comps.iter().zip(rows).enumerate() {
                let (w, h) = (c.width as usize, c.height as usize);
                if w > 0 {
                    for (y, row) in c.data.chunks_exact(w).take(h).enumerate() {
                        // Samples are within their precision: their low bits hold them.
                        match rows {
                            Slim::B(r) => {
                                let o = r.segment(x[j], at[j] + y, w);
                                o.iter_mut().zip(row).for_each(|(o, &v)| *o = v as u8);
                            }
                            Slim::H(r) => {
                                let o = r.segment(x[j], at[j] + y, w);
                                o.iter_mut().zip(row).for_each(|(o, &v)| *o = v as u16);
                            }
                        }
                    }
                }
                at[j] += h;
            }
        }
        Dst::Bytes(rows, two, big) => {
            let px = comps.len() * (1 + *two as usize);
            let (w, h) = comps
                .first()
                .map_or((0, 0), |c| (c.width as usize, c.height as usize));
            for y in 0..h {
                let dst = rows.segment(x[0] * px, at[0] + y, w * px);
                match o.bytes.is_empty() {
                    false => dst.copy_from_slice(&o.bytes[y * w * px..][..w * px]),
                    true => {
                        for (i, d) in dst.chunks_exact_mut(px).enumerate() {
                            for (j, c) in comps.iter().enumerate() {
                                store(d, j, c.data[y * w + i], *two, *big);
                            }
                        }
                    }
                }
            }
            at.iter_mut().for_each(|a| *a += h);
        }
    }
}

/// Whether every output component of `area` has samples of 16 bits or fewer.
fn slim(cs: &Codestream, reduce: u32, area: Rect) -> bool {
    output_specs(cs, reduce, area)
        .iter()
        .all(|s| s.precision <= 16)
}

/// A plane of samples at their own size: a byte each up to 8 bits, else two.
#[derive(Default)]
struct Plane {
    bytes: Vec<u8>,
    words: Vec<u16>,
}

/// Rows a sink takes at a time from planes held at the samples' own size.
const HANDED: usize = 32;

/// The rows of tiles of a [`Row`] being decoded, and where its tiles write them.
struct Lane {
    out: Out,
    view: Arc<(Vec<OutputSpec>, Dst)>,
    /// The row's planes when they are held at the samples' own size.
    planes: Vec<Plane>,
}

impl Lane {
    /// Planes for `specs` at the samples' own size, cleared, and where tiles write them.
    fn slim(&mut self, specs: &[OutputSpec]) -> Result<Dst> {
        crate::reserve(limit(specs)? * 2)?;
        self.planes.resize_with(specs.len(), Plane::default);
        let rows = self.planes.iter_mut().zip(specs).map(|(p, s)| {
            let (w, n) = (s.width as usize, s.width as usize * s.height as usize);
            if s.precision <= 8 {
                p.bytes.clear();
                fit(&mut p.bytes, n);
                Slim::B(Rows::new(&mut p.bytes, w))
            } else {
                p.words.clear();
                fit(&mut p.words, n);
                Slim::H(Rows::new(&mut p.words, w))
            }
        });
        Ok(Dst::Slim(rows.collect()))
    }

    /// Hands the row's planes held at the samples' own size to `sink`, widened, [`HANDED`]
    /// rows at a time where the components are all of one size, else whole.
    fn hand_slim(&mut self, specs: &[OutputSpec], sink: Sink) -> Result<()> {
        let even = specs
            .windows(2)
            .all(|s| (s[0].width, s[0].height) == (s[1].width, s[1].height));
        let h = specs.iter().map(|s| s.height as usize).max().unwrap_or(0);
        let step = if even { HANDED } else { h.max(1) };
        let Lane { out, planes, .. } = self;
        for y0 in (0..h.max(1)).step_by(step) {
            out.image
                .components
                .resize_with(specs.len(), || specs[0].component(Vec::new()));
            for ((c, s), p) in out.image.components.iter_mut().zip(specs).zip(&*planes) {
                let (w, sh) = (s.width as usize, s.height as usize);
                let rows = sh.min(y0 + step).saturating_sub(y0.min(sh));
                let mut data = std::mem::take(&mut c.data);
                data.clear();
                let at = y0.min(sh) * w..(y0.min(sh) + rows) * w;
                let (b, h) = (&p.bytes, &p.words);
                match (s.precision <= 8, s.signed) {
                    (true, false) => data.extend(b[at].iter().map(|&v| v as i32)),
                    (true, true) => data.extend(b[at].iter().map(|&v| v as i8 as i32)),
                    (false, false) => data.extend(h[at].iter().map(|&v| v as i32)),
                    (false, true) => data.extend(h[at].iter().map(|&v| v as i16 as i32)),
                }
                *c = s.component(data);
                c.height = rows as u32;
            }
            sink(out)?;
        }
        Ok(())
    }
}

struct Tiles<'r, 's> {
    cs: &'r Codestream,
    data: &'r [u8],
    plans: &'r TilePlans,
    reduce: u32,
    rows: &'r [Row],
    /// Whether the tiles are decoded whole, into 4-byte samples, rather than stripe by
    /// stripe into the samples handed on.
    whole: bool,
    /// Whether the rows of tiles are held at the samples' own size.
    slim: bool,
    /// Caller-owned target planes, when decoding directly without intermediate row rings.
    planes: Option<Planes<'r>>,
    /// The open rows, by row round a ring (only slot bookkeeping when `planes` is set).
    lanes: Vec<Mutex<Lane>>,
    hand: Mutex<Hand<'s>>,
    /// Whether a thread is handing rows on, and the first row not yet handed.
    handing: AtomicBool,
    handed: AtomicUsize,
    stop: AtomicBool,
    failed: Mutex<Option<Error>>,
    /// The warnings of each tile that had any.
    warned: Mutex<Vec<(u32, Vec<Error>)>>,
    unstarted: AtomicUsize,
}

impl<'r> Tiles<'r, '_> {
    fn fail(&self, e: Error) {
        sched::lock(&self.failed).get_or_insert(e);
        self.stop.store(true, SeqCst);
    }

    /// Readies the rows of row `r` and queues its tiles.
    fn start<'x>(&'x self, s: &rayon::Scope<'x>, r: usize) {
        let row = &self.rows[r];
        if self.planes.is_none() {
            let mut lane = sched::lock(&self.lanes[r % self.lanes.len()]);
            let specs = output_specs(self.cs, self.reduce, row.band);
            let made = match (self.whole, self.slim) {
                (true, _) => reset(&mut lane.out.image, &specs, true).map(|()| None),
                (false, true) => lane.slim(&specs).map(Some),
                (false, false) => lane.out.reset(&specs, true).map(|()| None),
            };
            let slim = match made {
                Ok(slim) => slim,
                Err(e) => return self.fail(e),
            };
            let dst = match (self.whole, slim) {
                (true, _) => Dst::Planes(views(&mut lane.out.image)),
                (false, Some(slim)) => slim,
                (false, None) => lane.out.dst(),
            };
            lane.view = Arc::new((specs, dst));
        }
        for &t in &row.tiles {
            s.spawn(move |s| {
                if !self.stop.load(SeqCst) {
                    self.tile(r, t);
                }
                if row.left.fetch_sub(1, SeqCst) == 1 {
                    self.hand(s);
                }
            });
        }
    }

    /// Decodes tile `t` of row `r` into the row's rows.
    fn tile(&self, r: usize, t: u32) {
        let (cs, row) = (self.cs, &self.rows[r]);
        let threads = rayon::current_num_threads();
        let is_among_last = self.unstarted.fetch_sub(1, SeqCst) <= threads;
        let tile_threads = if is_among_last { threads } else { 1 };
        let read = t2::read_tile_lazy(
            cs,
            self.data,
            t,
            self.reduce,
            &|tile| wanted(cs, tile, self.reduce, row.band),
            self.plans.take(t),
        );
        let mut tile = match read {
            Ok(tile) => tile,
            Err(e)
                if cs.strict || matches!(e, Error::Unsupported { .. } | Error::Memory { .. }) =>
            {
                return self.fail(e);
            }
            Err(e) => {
                if let Some(pl) = self.planes {
                    let owned = geom::tile_owned(&cs.siz, t).intersect(&row.band);
                    zero_rect(cs, self.reduce, pl, owned);
                }
                return sched::lock(&self.warned).push((t, vec![e]));
            }
        };
        if !tile.warnings.is_empty() {
            sched::lock(&self.warned).push((t, std::mem::take(&mut tile.warnings)));
        }
        if let Some(pl) = self.planes {
            let done = Prep::new(cs, self.data, &tile, self.reduce, pl.specs).and_then(|p| {
                let area = tile.rect.intersect(&row.band);
                if self.whole {
                    return p.finish(cs, row.band, pl.specs, pl.rows);
                }
                let mut o = Out::new(None);
                let mut noop = |_: &mut Out| Ok(());
                let one = std::slice::from_ref(&p);
                if stream_band(
                    cs,
                    one,
                    &[],
                    self.reduce,
                    area,
                    Some(pl),
                    &mut o,
                    &mut noop,
                    Vec::new(),
                    tile_threads,
                    true,
                )? {
                    return Ok(());
                }
                p.finish(cs, row.band, pl.specs, pl.rows)
            });
            if let Err(e) = done {
                self.fail(e);
            }
            drop(tile);
            return;
        }
        let view = sched::lock(&self.lanes[r % self.lanes.len()]).view.clone();
        let (specs, out) = &*view;
        let done = Prep::new(cs, self.data, &tile, self.reduce, specs).and_then(|p| {
            let area = tile.rect.intersect(&row.band);
            if let Dst::Planes(rows) = out
                && self.whole
            {
                return p.finish(cs, row.band, specs, rows);
            }
            let own = output_specs(cs, self.reduce, area);
            let x: Vec<usize> = own
                .iter()
                .zip(specs)
                .map(|(s, b)| (s.ox - b.ox) as usize)
                .collect();
            let mut at: Vec<usize> = own
                .iter()
                .zip(specs)
                .map(|(s, b)| (s.oy - b.oy) as usize)
                .collect();
            let mut put = |o: &mut Out| {
                put(o, &x, &mut at, out);
                Ok(())
            };
            let mut o = Out::new(match out {
                Dst::Planes(_) | Dst::Slim(_) => None,
                Dst::Bytes(_, _, big) => Some(*big),
            });
            let one = std::slice::from_ref(&p);
            if stream_band(
                cs,
                one,
                &[],
                self.reduce,
                area,
                None,
                &mut o,
                &mut put,
                Vec::new(),
                tile_threads,
                // Decoded whole, a tile would need planes of 4-byte samples of its own.
                !self.slim,
            )? {
                return Ok(());
            }
            // A tile with no stripe layout, or too small to be worth one, is decoded whole.
            whole_tile(cs, self.reduce, &p, row.band, specs, out)
        });
        if let Err(e) = done {
            self.fail(e);
        }
        drop(tile);
    }

    /// Hands on the rows that are done, in order, and opens the rows after them.
    ///
    /// Never waits for another thread that is handing on: the sink may run parallel work,
    /// and a thread helping with it can take a tile of this run and come here. Such a thread
    /// leaves; the one handing on looks again once it is done.
    fn hand<'x>(&'x self, s: &rayon::Scope<'x>) {
        let ready = || {
            let r = self.handed.load(SeqCst);
            r < self.rows.len() && self.rows[r].left.load(SeqCst) == 0
        };
        while ready() {
            if self.handing.swap(true, SeqCst) {
                return;
            }
            self.hand_rows(s, &mut sched::lock(&self.hand));
            self.handing.store(false, SeqCst);
        }
    }

    fn hand_rows<'x>(&'x self, s: &rayon::Scope<'x>, h: &mut Hand<'_>) {
        let open = self.lanes.len();
        while h.next < self.rows.len() && self.rows[h.next].left.load(SeqCst) == 0 {
            let r = h.next;
            if self.planes.is_none() {
                let mut lane = sched::lock(&self.lanes[r % open]);
                if h.sent.is_ok() && !self.stop.load(SeqCst) {
                    if self.whole {
                        lane.out.pack();
                    }
                    h.sent = match self.slim && !self.whole {
                        true => {
                            let view = lane.view.clone();
                            lane.hand_slim(&view.0, &mut *h.sink)
                        }
                        false => (h.sink)(&mut lane.out),
                    };
                }
            }
            if h.sent.is_err() {
                self.stop.store(true, SeqCst);
            }
            // These tiles are done with: a mapped file can let all of their bytes go.
            for part in self.rows[r].tiles.iter().flat_map(|&t| self.cs.parts(t)) {
                source::discard(self.data, part.data.clone());
            }
            h.next += 1;
            self.handed.store(h.next, SeqCst);
            if r + open < self.rows.len() && !self.stop.load(SeqCst) {
                self.start(s, r + open);
            }
        }
    }
}

/// [`needed`], or `None` where `area` takes in every tile-component of `tile` whole.
fn wanted(cs: &Codestream, tile: &Tile, reduce: u32, area: Rect) -> Option<Vec<Vec<Vec<bool>>>> {
    let whole = |tc: &TileComponent| {
        let top = &tc.resolutions[tc.resolutions.len() - 1];
        reduce == 0 && region::need(top, (tc.dx, tc.dy), area) == top.rect
    };
    match tile.components.iter().all(whole) {
        true => None,
        false => Some(needed(cs, tile, reduce, area)),
    }
}

pub(crate) fn needed(cs: &Codestream, tile: &Tile, reduce: u32, area: Rect) -> Vec<Vec<Vec<bool>>> {
    tile.components
        .iter()
        .map(|tc| {
            let keep = tc.resolutions.len().saturating_sub(reduce as usize).max(1);
            let top = &tc.resolutions[keep - 1];
            // A window over the whole tile-component narrows nothing.
            let whole = region::need(top, (tc.dx, tc.dy), area) == top.rect;
            let plan = match whole {
                true => None,
                false => region::margin(cs, tile.index, tc.coding.transform)
                    .ok()
                    .map(|m| region::plan(&tc.resolutions, keep, (tc.dx, tc.dy), area, m)),
            };
            let cut = match &plan {
                Some(Some((_, cut))) => Some(Some(&cut[..])),
                Some(None) => Some(None),
                None if whole => Some(Some(&tc.resolutions[..])),
                None => None,
            };
            tc.resolutions
                .iter()
                .enumerate()
                .map(|(r, res)| {
                    (0..res.precinct_count())
                        .map(|p| match cut {
                            None => true,
                            Some(None) => false,
                            Some(Some(cut)) => r < keep && region::precinct_needed(res, &cut[r], p),
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn reset(out: &mut Image, specs: &[OutputSpec], zero: bool) -> Result<()> {
    let total = limit(specs)?;
    let held: usize = out.components.iter().map(|c| c.data.capacity()).sum();
    if total > held as u64 {
        crate::reserve(total * 4)?;
    }
    out.components.resize_with(specs.len(), || Component {
        width: 0,
        height: 0,
        precision: 0,
        signed: false,
        data: Vec::new(),
    });
    for (c, s) in out.components.iter_mut().zip(specs) {
        let data = std::mem::take(&mut c.data);
        *c = s.component(data);
        if zero {
            c.data.clear();
        }
        fit(&mut c.data, s.width as usize * s.height as usize);
    }
    Ok(())
}

fn views(out: &mut Image) -> Vec<Rows<i32>> {
    out.components
        .iter_mut()
        .map(|c| Rows::new(&mut c.data, c.width as usize))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn stream_band<'a>(
    cs: &'a Codestream,
    preps: &'a [Prep<'a>],
    odd: &[Prep],
    reduce: u32,
    band: Rect,
    planes: Option<Planes<'_>>,
    out: &mut Out,
    sink: Sink,
    reads: Vec<sched::Job<'a>>,
    threads: usize,
    small: bool,
) -> Result<bool> {
    let Some(first) = preps.first() else {
        return Ok(false);
    };
    let reversible = first.codings[0].kernel.reversible();
    // One thread is done sooner with a small tile decoded whole, where `small` allows it:
    // stripes are set up for every tile, to carry a few rows each. Irreversible tiles whose
    // last levels do not run in 16-bit fixed point keep their stripes.
    let short = || {
        let mut codings = preps.iter().flat_map(|p| &p.codings);
        reversible || codings.all(|k| fixed_point(cs, k))
    };
    let px = cs.siz.tile_width as u64 * cs.siz.tile_height as u64;
    if small && threads == 1 && px <= SMALL && short() {
        return Ok(false);
    }
    if preps.iter().any(|p| {
        p.sinks.len() != p.codings.len()
            || p.codings
                .iter()
                .any(|k| k.roi != 0 || k.q.trellis && !reversible)
            || p.sinks.iter().any(Option::is_none)
            || p.codings
                .iter()
                .any(|k| k.kernel.reversible() != reversible)
    }) {
        return Ok(false);
    }
    let specs = output_specs(cs, reduce, band);
    let shape = |s: &OutputSpec| (s.width, s.height, s.ox, s.oy);
    if first.mct3
        && specs.len() >= 3
        && (shape(&specs[1]) != shape(&specs[0]) || shape(&specs[2]) != shape(&specs[0]))
    {
        return Ok(false);
    }
    let cuts = stripes(&first.codings[0], band, threads);
    let areas: Vec<Rect> = preps.iter().map(|p| p.tile.rect.intersect(&band)).collect();
    let job = TileRow {
        cs,
        reduce,
        preps,
        cuts: &cuts,
        areas: &areas,
        threads,
    };
    let irr53 = |p: &Prep| p.codings.iter().all(|k| k.kernel.irr53());
    let irr53 = match preps.iter().filter(|p| irr53(p)).count() {
        0 => false,
        n if n == preps.len() => true,
        _ => return Ok(false),
    };
    let mut full = Vec::with_capacity(preps.len());
    for (i, (p, area)) in preps.iter().zip(&areas).enumerate() {
        let Some(w) = p.layout(*area) else {
            return Ok(false);
        };
        full.push(w);
        if (0..cuts.len()).any(|c| p.codings.iter().any(|k| job.need(i, k, c).is_empty())) {
            return Ok(false);
        }
    }
    let mut sides = Vec::with_capacity(if planes.is_some() { 0 } else { odd.len() });
    if let Some(pl) = planes {
        for p in odd {
            let a = p.tile.rect.intersect(&band);
            p.finish(cs, a, pl.specs, pl.rows)?;
        }
    } else {
        for p in odd {
            let a = p.tile.rect.intersect(&band);
            let own = output_specs(cs, reduce, a);
            let mut image = Image {
                components: Vec::new(),
            };
            reset(&mut image, &own, true)?;
            p.finish(cs, a, &own, &views(&mut image))?;
            let xs = own.iter().zip(&specs).map(|(s, b)| (s.ox - b.ox) as usize);
            sides.push(Side {
                xs: xs.collect(),
                image,
            });
        }
    }
    let mut at = vec![0; specs.len()];
    let mut patched = |o: &mut Out| -> Result<()> {
        o.patch(&sides, &mut at);
        sink(o)
    };
    let sink: Sink = &mut patched;
    // Samples of 10 bits or fewer mostly fit 16-bit lanes when the bound says they may not, and
    // are tried in them first; 12-bit ones mostly do not, and a try that fails decodes twice.
    let shallow = preps
        .iter()
        .all(|p| p.codings.iter().all(|k| k.precision <= 10));
    let fits = preps.iter().zip(&full).all(|(p, ws)| {
        let r: Vec<u64> = p
            .codings
            .iter()
            .zip(ws)
            .map(|(k, w)| reach(k, &w.res, &w.plan))
            .collect();
        <i16 as Coef>::narrow(&r, p.mct3)
    });
    let fixed = preps
        .iter()
        .all(|p| p.codings.iter().all(|k| fixed_point(cs, k)));
    let fixed53 = irr53
        && preps
            .iter()
            .all(|p| p.codings.iter().all(|k| super::image::fixed_53(cs, k)));
    let long = preps.iter().any(|p| p.codings.iter().any(|k| k.long));
    if reversible && long {
        job.run::<i64>(&full, planes, out, sink, reads, 0, false)?;
    } else if reversible && (fits || shallow) {
        if let Some(sent) = job.run::<i16>(&full, planes, out, sink, reads, 0, false)? {
            job.run::<i32>(&full, planes, out, sink, Vec::new(), sent, false)?;
        }
    } else if reversible {
        job.run::<i32>(&full, planes, out, sink, reads, 0, false)?;
    } else if fixed {
        job.run::<Fix>(&full, planes, out, sink, reads, 0, true)?;
    } else if fixed53 {
        job.run::<Fix53>(&full, planes, out, sink, reads, 0, false)?;
    } else if irr53 {
        job.run::<dwt::Irr53s>(&full, planes, out, sink, reads, 0, false)?;
    } else if first.codings[0].single {
        #[cfg(target_arch = "x86_64")]
        if dwt::soft() {
            job.run::<dwt::Soft>(&full, planes, out, sink, reads, 0, false)?;
            return Ok(true);
        }
        job.run::<f32>(&full, planes, out, sink, reads, 0, false)?;
    } else {
        job.run::<f64>(&full, planes, out, sink, reads, 0, false)?;
    }
    Ok(true)
}

/// Largest magnitude, sums of two neighbours included, that reversible synthesis of the
/// resolutions `res` by `plan` can reach given the bit-planes the code-blocks of each band
/// carry.
pub(super) fn reach(k: &Coding, res: &[geom::Resolution], plan: &super::image::Plan) -> u64 {
    let ht = k.tc.coding.block_style.ht();
    let mb = |r: usize, bi: usize| {
        let Some(band) = res[r].bands.get(bi) else {
            return 0;
        };
        let top = block_decode(&k.band(band)).mb;
        let mut most = 0;
        for cb in band_blocks(k.tc, r, bi, band.rect) {
            most = most.max(match cb.ht.unwrap_or(ht) {
                // HT cleanup magnitudes are not held to the signalled bit-planes.
                true => 1 << 40,
                false => 1u64 << top.saturating_sub(cb.zero_bitplanes).min(40),
            });
            // Nothing reaches further: the rest of the band's blocks need not be looked at.
            if most == 1 << 40 {
                break;
            }
        }
        most
    };
    // Under levels whose low halves are empty, the lowest band is empty too.
    let f = plan.first;
    let mut bands = vec![if f == 0 { mb(0, 0) } else { 0 }];
    for (q, quad) in plan.quads.iter().enumerate() {
        bands.extend(quad.iter().map(|&bi| mb(f + q + 1, bi)));
    }
    lifted(&bands)
}

/// Largest magnitude, sums of two neighbours included, that reversible synthesis reaches from
/// bands bounded by `bands`: the lowest band, then three per level in synthesis order.
fn lifted(bands: &[u64]) -> u64 {
    let mut top = 0;
    let mut ll = bands[0];
    for b in bands[1..].as_chunks::<3>().0 {
        let (most, out) = level_reach(ll, *b);
        top = top.max(most);
        ll = out;
    }
    top.max(ll)
}

pub(super) struct TileRow<'a> {
    pub(super) cs: &'a Codestream,
    pub(super) reduce: u32,
    pub(super) preps: &'a [Prep<'a>],
    pub(super) cuts: &'a [Rect],
    pub(super) areas: &'a [Rect],
    /// Threads the row is decoded with.
    pub(super) threads: usize,
}

/// Stripes whose code-blocks are decoded ahead of the one being lifted, at least.
const AHEAD: usize = 1;

const SHORT: u32 = 64;

/// Block rows of the finest bands of HT code-blocks decoded ahead of the one being lifted:
/// with one, a band holds the block row its lines are read from and the next, which threads
/// are decoding.
const BLOCK_ROWS: u64 = 1;

const PANEL: u64 = 64;

/// Columns a panel has at least however many threads there are: a narrower one lifts its
/// rows at a cost the threads it would feed never win back.
const WIDE: u64 = 512;

/// Columns of each panel of a row `width` wide whose `tasks` tiles and components share
/// `threads` threads, in whole [`PANEL`]s.
fn panel_step(width: u64, threads: usize, tasks: usize) -> u64 {
    let want = (threads.div_ceil(tasks) as u64).min(width.div_ceil(WIDE).max(1));
    (width / PANEL).div_ceil(want).max(1) * PANEL
}

const SHARE: u64 = 1 << 15;

const CODED: u64 = 1 << 14;

/// Samples a job of block rows holds at least, where its lane has that many to decode.
const SMALL_JOB: usize = 4096;

type Reads = Vec<Vec<Vec<u32>>>;

/// The levels of one component of a panel.
struct Lifts<T> {
    up: Chain<T>,
    /// The floating-point levels under a chain of fixed ones, where there are any.
    low: Option<Chain<f32>>,
}

struct Panel<T> {
    p: usize,
    areas: Vec<Rect>,
    ws: Vec<Window>,
    at: Vec<Vec<usize>>,
    /// Each component's levels; components are lifted apart, on different threads.
    chains: Vec<Mutex<Lifts<T>>>,
    /// The lane of the first component; the others have the lanes after it.
    lane: usize,
}

impl<'a> TileRow<'a> {
    pub(super) fn need(&self, p: usize, k: &Coding, i: usize) -> Rect {
        let top = &k.tc.resolutions[k.keep - 1];
        region::need(
            top,
            (k.tc.dx, k.tc.dy),
            self.cuts[i].intersect(&self.areas[p]),
        )
    }

    fn ahead(&self) -> usize {
        let k = &self.preps[0].codings[0];
        let top = &k.tc.resolutions[k.keep - 1];
        let rows = (2u64 << k.tc.coding.block_height_exp) << top.vshift.min(16);
        let stripe = self.cuts[0].height().max(1) as u64;
        let want = (self.block_rows() * rows * k.tc.dy as u64).div_ceil(stripe) as usize;
        want.min(self.cuts.len() / 8).max(AHEAD)
    }

    /// Block rows of the finest bands decoded ahead of the one being lifted: classic
    /// code-blocks take several times as long to decode as HT ones, so more of them.
    fn block_rows(&self) -> u64 {
        let ht = self.preps[0].codings[0].tc.coding.block_style.ht();
        BLOCK_ROWS << !ht as u32
    }

    fn split(&self, p: usize, threads: usize, more: usize) -> Vec<Rect> {
        let a = self.areas[p];
        let k = &self.preps[p].codings[0];
        let top = &k.tc.resolutions[k.keep - 1];
        let unit = (1u64 << top.hshift.min(16)) * k.tc.dx as u64;
        // A panel's components are lifted apart, so a thread each needs fewer and wider
        // panels: what a row costs beyond its samples is paid once a panel.
        let tasks = self.preps.len() * self.preps[p].codings.len();
        let step = panel_step(a.width() as u64 / unit, more * threads, tasks) * unit;
        let mut xs = vec![a.x0];
        let mut x = a.x0 as u64;
        while x < a.x1 as u64 {
            x = ((x / step + 1) * step).min(a.x1 as u64);
            xs.push(x as u32);
        }
        if xs.len() > 2 && ((xs[1] - xs[0]) as u64) < step / 2 {
            xs.remove(1);
        }
        let n = xs.len();
        if n > 2 && ((xs[n - 1] - xs[n - 2]) as u64) < step / 2 {
            xs.remove(n - 2);
        }
        xs.windows(2)
            .map(|x| Rect {
                x0: x[0],
                x1: x[1],
                ..a
            })
            .collect()
    }

    fn panel<T: Coef>(
        &self,
        p: usize,
        area: Rect,
        strips: &[Strip<T>],
        plans: &mut Plans,
    ) -> Option<Panel<T>> {
        let mut areas = self.areas.to_vec();
        areas[p] = area;
        let row = TileRow {
            areas: &areas,
            ..*self
        };
        let prep = &self.preps[p];
        let ws = prep.layout(area)?;
        // A narrower panel may have empty lowest resolutions where the whole width has none;
        // its levels must be those of the strips it reads.
        if ws.iter().zip(strips).any(|(w, s)| w.plan.first != s.first) {
            return None;
        }
        let mut chains = Vec::with_capacity(ws.len());
        for ((k, w), s) in prep.codings.iter().zip(&ws).zip(strips) {
            let top = w.res[k.keep - 1].rect.y0;
            let mut ys = Vec::with_capacity(self.cuts.len());
            for i in 0..self.cuts.len() {
                let need = row.need(p, k, i);
                if need.is_empty() {
                    return None;
                }
                ys.push((need.y1 - top) as usize);
            }
            let (levels, crops) = (&w.plan.levels, &w.plan.crops);
            let Some(d) = s.depth().filter(|d| d.base > 0) else {
                let up = Chain::new(plans, levels, crops, &ys);
                chains.push(Mutex::new(Lifts { up, low: None }));
                continue;
            };
            let up = Chain::new(plans, &levels[d.base..], &crops[d.base..], &ys);
            let rows: Vec<usize> = (0..ys.len())
                .map(|i| (crops[d.base].1 + up.reads(i, 0)[0]).min(levels[d.base - 1].h))
                .collect();
            let low = Some(Chain::new(
                plans,
                &levels[..d.base],
                &crops[..d.base],
                &rows,
            ));
            chains.push(Mutex::new(Lifts { up, low }));
        }
        let at = strips.iter().zip(&ws).map(|(s, w)| s.offsets(w)).collect();
        Some(Panel {
            p,
            areas,
            ws,
            at,
            chains,
            lane: 0,
        })
    }

    fn panels<T: Coef>(&self, p: usize, strips: &[Strip<T>], threads: usize) -> Vec<Panel<T>> {
        let mut plans = Plans::default();
        let whole = || {
            vec![
                self.panel(p, self.areas[p], strips, &mut Plans::default())
                    .expect("checked layout"),
            ]
        };
        if threads < 2 {
            return whole();
        }
        let split: Option<Vec<Panel<T>>> = self
            .split(p, threads, T::PANELS)
            .into_iter()
            .map(|a| self.panel(p, a, strips, &mut plans))
            .collect();
        match split {
            Some(v)
                if (0..self.cuts.len())
                    .all(|i| v.iter().all(|q| reads(q, i) == reads(&v[0], i))) =>
            {
                v
            }
            _ => whole(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run<T: Coef>(
        &self,
        full: &[Vec<Window>],
        planes: Option<Planes<'_>>,
        out: &mut Out,
        sink: Sink,
        later: Vec<sched::Job<'a>>,
        skip: usize,
        fixed: bool,
    ) -> Result<Option<usize>> {
        let strips: Vec<Vec<Strip<T>>> = self
            .preps
            .iter()
            .zip(full)
            .map(|(p, w)| {
                p.codings
                    .iter()
                    .zip(w)
                    .map(|(k, w)| Strip::new(k, w, fixed))
                    .collect()
            })
            .collect();
        let threads = self.threads;
        let mut panels: Vec<Panel<T>> = Vec::new();
        let mut first = Vec::with_capacity(self.preps.len());
        for (p, s) in strips.iter().enumerate() {
            first.push(panels.len());
            panels.extend(self.panels(p, s, threads));
        }
        let mut units = Vec::new();
        for (p, pan) in panels.iter_mut().enumerate() {
            pan.lane = units.len();
            units.extend((0..pan.chains.len()).map(|j| (p, j)));
        }
        // The threads that fill the band rows and the rings of the levels make them as they
        // go: what would not fit is refused here, not left to fail inside an allocation.
        let rings = |c: &Mutex<Lifts<T>>| {
            let c = sched::lock(c);
            c.up.bytes() + c.low.as_ref().map_or(0, Chain::bytes)
        };
        let rings: u64 = panels.iter().flat_map(|p| &p.chains).map(rings).sum();
        let ahead = if threads > 1 { self.ahead() } else { 0 };
        // One thread holds a block row of each band and the rows left of the one before;
        // several hold those decoded ahead and a spare as well.
        let halves = if threads > 1 {
            2 * (2 + self.block_rows())
        } else {
            3
        };
        let rows: u64 = strips.iter().flatten().map(|s| s.bytes(halves)).sum();
        crate::reserve_later(rings + rows)?;
        let n = self.cuts.len();
        let reads: Vec<Reads> = (0..n)
            .map(|i| first.iter().map(|&q| reads(&panels[q], i)).collect())
            .collect();
        let slots = if threads > 1 { SLOTS.min(n) } else { 1 };
        let covered: u64 = self.areas.iter().map(|a| a.width() as u64).sum();
        let gap = covered < self.cuts[0].width() as u64;
        let direct = planes.is_some();
        let (outs, stages) = if let Some(pl) = planes {
            // Direct plane writes go straight to the caller's slice without per-slot `Out` rings.
            let stage = Arc::new(Stage {
                dst: Dst::Planes(pl.rows.to_vec()),
                specs: pl.specs.to_vec(),
            });
            let stages = (0..slots).map(|_| Mutex::new(stage.clone())).collect();
            (Vec::new(), stages)
        } else {
            let big = out.big;
            let mut outs = vec![std::mem::replace(out, Out::new(big))];
            outs.resize_with(slots, || Out::new(big));
            let mut stages = Vec::with_capacity(slots);
            for (s, o) in outs.iter_mut().enumerate() {
                let specs = output_specs(self.cs, self.reduce, self.cuts[s]);
                o.reset(&specs, gap)?;
                stages.push(Mutex::new(Arc::new(Stage {
                    dst: o.dst(),
                    specs,
                })));
            }
            (outs, stages)
        };
        let ring = slots + ahead + 1;
        let roll = Roll {
            row: self,
            strips: &strips,
            panels: &panels,
            first: &first,
            reads: &reads,
            n,
            slots,
            ahead,
            threads,
            skip,
            gap,
            direct,
            handed: AtomicUsize::new(0),
            planned: AtomicUsize::new(0),
            planning: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            retry: AtomicBool::new(false),
            jobs: Mutex::new(Vec::new()),
            seen: (0..ring).map(|_| Mutex::new(None)).collect(),
            spare: Mutex::new(Vec::new()),
            due: (0..n).map(|_| AtomicUsize::new(0)).collect(),
            outs: outs.into_iter().map(Mutex::new).collect(),
            stages,
            left: (0..slots).map(|_| AtomicUsize::new(panels.len())).collect(),
            hand: Mutex::new(Hand {
                next: 0,
                sink,
                sent: Ok(()),
            }),
            lifted: panels
                .iter()
                .flat_map(|pan| (0..slots).map(|_| AtomicUsize::new(pan.chains.len())))
                .collect(),
            packed: (0..panels.len()).map(|_| AtomicUsize::new(0)).collect(),
            next: (0..units.len()).map(|_| AtomicUsize::new(0)).collect(),
            state: (0..units.len()).map(|_| AtomicU8::new(IDLE)).collect(),
            units,
        };
        let area: u64 = self
            .preps
            .iter()
            .zip(self.areas)
            .map(|(p, a)| a.width() as u64 * a.height() as u64 * p.codings.len() as u64)
            .sum();
        let bytes: u64 = self.preps.iter().map(|p| p.tile.bytes_used as u64).sum();
        let workers = match threads {
            1 => 0,
            _ => (area / SHARE).max(bytes / CODED) as usize,
        };
        sched::run(workers, |pool| {
            for r in later {
                pool.spawn(u64::MAX, r);
            }
            pool.scope(|sc| {
                roll.plan(sc);
                roll.kick_all(sc);
                pool.wait(|| roll.handed.load(SeqCst) == n || roll.stop.load(SeqCst));
            })
        });
        let Roll {
            hand, outs, retry, ..
        } = roll;
        let h = hand.into_inner().unwrap_or_else(|e| e.into_inner());
        h.sent?;
        if retry.into_inner() {
            return Ok(Some(h.next.max(skip)));
        }
        let mut outs = outs;
        if !outs.is_empty() {
            *out = outs
                .swap_remove(0)
                .into_inner()
                .unwrap_or_else(|e| e.into_inner());
        }
        Ok(None)
    }

    /// Lifts stripe `i` of component `j` of `pan`, from the band rows `seen` holds.
    fn lift<T: Coef>(&self, i: usize, pan: &Panel<T>, j: usize, strip: &Strip<T>, seen: &Seen<T>) {
        let (full, at) = (&pan.ws[j], &pan.at[j][..]);
        let mut c = sched::lock(&pan.chains[j]);
        let Lifts { up, low } = &mut *c;
        let (Some(low), Some(depth)) = (low.as_mut(), strip.depth()) else {
            return up.run(
                i,
                &Feed {
                    strip,
                    seen,
                    full,
                    at,
                },
            );
        };
        low.run(
            i,
            &Lower {
                strip,
                seen,
                full,
                at,
            },
        );
        let src = Upper {
            strip,
            seen,
            full,
            at,
            depth,
            low,
        };
        up.run(i, &src);
    }

    /// Writes the rows of stripe `i` of `pan`, whose components are all lifted, where the
    /// sink takes them from; not if 16-bit samples might have overflowed in one. Whether
    /// they were written, and if so whether 16-bit samples still hold the next stripe.
    fn pack<T: Coef>(
        &self,
        i: usize,
        pan: &Panel<T>,
        specs: &[OutputSpec],
        dst: &Dst,
    ) -> Option<bool> {
        let held: Vec<_> = pan.chains.iter().map(sched::lock).collect();
        let chains: Vec<&Chain<T>> = held.iter().map(|c| &c.up).collect();
        if chains.iter().any(|c| c.wide()) {
            return None;
        }
        let row = TileRow {
            areas: &pan.areas,
            ..*self
        };
        row.output(pan.p, i, &chains, &pan.ws, specs, dst);
        if size_of::<T>() != 2 {
            return Some(true);
        }
        let r: Vec<u64> = chains.iter().map(|c| c.reach()).collect();
        Some(T::narrow(&r, self.preps[pan.p].mct3))
    }
}

/// What a planned stripe reads, by tile and component.
type Snapshot<T> = Arc<Vec<Vec<Seen<T>>>>;

/// Where the panels of a stripe write its rows.
struct Stage {
    specs: Vec<OutputSpec>,
    dst: Dst,
}

/// A component of a panel with nothing to lift.
const IDLE: u8 = 0;
/// One whose job is queued.
const QUEUED: u8 = 1;
const RUNNING: u8 = 2;
/// A running one that may have been given a stripe it has not looked at.
const KICKED: u8 = 3;

/// A tile row lifted with no thread waiting on another. A component of a panel lifts
/// stripe `s` once its band rows are decoded, the panel's stripe `s - 1` is written out and
/// the sink has had stripe `s - slots`, whose output slot the panel takes. The component
/// lifted last writes the panel's rows; whoever finishes a stripe last hands it on, readies
/// the slot for the stripe after and plans the stripes that may then be decoded. A job lifts
/// while it can and leaves; finished block rows, written panels, hand-offs and planning
/// queue it again.
struct Roll<'r, 'a, T> {
    row: &'r TileRow<'a>,
    strips: &'r [Vec<Strip<'a, T>>],
    panels: &'r [Panel<T>],
    first: &'r [usize],
    reads: &'r [Reads],
    n: usize,
    slots: usize,
    ahead: usize,
    threads: usize,
    skip: usize,
    gap: bool,
    direct: bool,
    /// Stripes the sink has had, or passed over.
    handed: AtomicUsize,
    planned: AtomicUsize,
    planning: AtomicBool,
    stop: AtomicBool,
    /// Whether 16-bit samples overflowed, or might in the next stripe.
    retry: AtomicBool,
    jobs: Mutex<Vec<Job<'a, T>>>,
    /// What each planned stripe reads, by stripe round a ring.
    seen: Vec<Mutex<Option<Snapshot<T>>>>,
    /// Snapshots no stripe holds any more, for the next to fill.
    spare: Mutex<Vec<Snapshot<T>>>,
    /// Block-row jobs of each planned stripe still to run; a job may finish after the
    /// stripe has gone to the sink, so these are not reused.
    due: Vec<AtomicUsize>,
    /// By output slot: the rows, where panels write them, and the panels yet to.
    outs: Vec<Mutex<Out>>,
    stages: Vec<Mutex<Arc<Stage>>>,
    left: Vec<AtomicUsize>,
    hand: Mutex<Hand<'r>>,
    /// By panel and output slot: components yet to be lifted.
    lifted: Vec<AtomicUsize>,
    /// By panel: stripes written out.
    packed: Vec<AtomicUsize>,
    /// Panel and component of each unit of lifting.
    units: Vec<(usize, usize)>,
    /// By unit: the next stripe, and the state of its job.
    next: Vec<AtomicUsize>,
    state: Vec<AtomicU8>,
}

impl<'r, 'a, T: Coef> Roll<'r, 'a, T> {
    /// Sees to it that unit `u` looks for a stripe to lift.
    fn kick<'s>(&'s self, sc: &Scope<'_, 's, 'a>, u: usize) {
        let st = &self.state[u];
        let mut cur = st.load(SeqCst);
        loop {
            let to = match cur {
                IDLE => QUEUED,
                RUNNING => KICKED,
                _ => return,
            };
            match st.compare_exchange(cur, to, SeqCst, SeqCst) {
                Ok(_) => break,
                Err(now) => cur = now,
            }
        }
        if cur == IDLE {
            let at = self.next[u].load(SeqCst) as u64;
            sc.spawn(at, Some(u), move |sc| self.drive(sc, u));
        }
    }

    fn kick_all<'s>(&'s self, sc: &Scope<'_, 's, 'a>) {
        (0..self.units.len()).for_each(|u| self.kick(sc, u));
    }

    fn drive<'s>(&'s self, sc: &Scope<'_, 's, 'a>, u: usize) {
        let st = &self.state[u];
        st.store(RUNNING, SeqCst);
        loop {
            while self.step(sc, u) {}
            if st.compare_exchange(RUNNING, IDLE, SeqCst, SeqCst).is_ok() {
                return;
            }
            st.store(RUNNING, SeqCst);
        }
    }

    /// Lifts the next stripe of unit `u` if it can; whether it did.
    fn step<'s>(&'s self, sc: &Scope<'_, 's, 'a>, u: usize) -> bool {
        let s = self.next[u].load(SeqCst);
        let (p, j) = self.units[u];
        if s >= self.n
            || self.stop.load(SeqCst)
            || s >= self.handed.load(SeqCst) + self.slots
            || s >= self.planned.load(SeqCst)
            || self.packed[p].load(SeqCst) < s
        {
            return false;
        }
        let pan = &self.panels[p];
        let seen = sched::lock(&self.seen[s % self.seen.len()]).clone();
        let Some(seen) = seen.filter(|v| v[pan.p][j].ready()) else {
            return false;
        };
        self.row
            .lift(s, pan, j, &self.strips[pan.p][j], &seen[pan.p][j]);
        drop(seen);
        self.next[u].store(s + 1, SeqCst);
        let k = s % self.slots;
        let lifted = &self.lifted[p * self.slots + k];
        if lifted.fetch_sub(1, SeqCst) != 1 {
            return true;
        }
        // The last component lifted writes the panel's rows.
        lifted.store(pan.chains.len(), SeqCst);
        let stage = sched::lock(&self.stages[k]).clone();
        let packed = self.row.pack(s, pan, &stage.specs, &stage.dst);
        drop(stage);
        if packed != Some(true) {
            self.retry.store(true, SeqCst);
            self.stop.store(true, SeqCst);
        }
        if packed.is_none() {
            return false;
        }
        self.packed[p].store(s + 1, SeqCst);
        (pan.lane..pan.lane + pan.chains.len())
            .filter(|&v| v != u)
            .for_each(|v| self.kick(sc, v));
        if self.left[k].fetch_sub(1, SeqCst) == 1 {
            self.hand(sc);
        }
        true
    }

    /// Hands the stripes that are done to the sink, in order.
    fn hand<'s>(&'s self, sc: &Scope<'_, 's, 'a>) {
        let mut h = sched::lock(&self.hand);
        loop {
            let s = h.next;
            let k = s % self.slots;
            if s >= self.n || self.left[k].load(SeqCst) != 0 {
                break;
            }
            if self.direct {
                let seen = sched::lock(&self.seen[s % self.seen.len()]).take();
                if let Some(mut seen) = seen
                    && let Some(held) = Arc::get_mut(&mut seen)
                {
                    held.iter_mut().flatten().for_each(Seen::clear);
                    sched::lock(&self.spare).push(seen);
                }
                for (st, r) in self.strips.iter().zip(&self.reads[s]) {
                    for (st, r) in st.iter().zip(r) {
                        st.release(r);
                    }
                }
                let then = s + self.slots;
                if then < self.n {
                    self.left[k].store(self.panels.len(), SeqCst);
                }
                h.next = s + 1;
                self.handed.store(s + 1, SeqCst);
                continue;
            }
            let mut o = sched::lock(&self.outs[k]);
            if s >= self.skip && h.sent.is_ok() {
                h.sent = (h.sink)(&mut o);
            }
            // The snapshot lets its chunks go before the rows are released, and is kept.
            let seen = sched::lock(&self.seen[s % self.seen.len()]).take();
            if let Some(mut seen) = seen
                && let Some(held) = Arc::get_mut(&mut seen)
            {
                held.iter_mut().flatten().for_each(Seen::clear);
                sched::lock(&self.spare).push(seen);
            }
            for (st, r) in self.strips.iter().zip(&self.reads[s]) {
                for (st, r) in st.iter().zip(r) {
                    st.release(r);
                }
            }
            let then = s + self.slots;
            if then < self.n && h.sent.is_ok() {
                let row = self.row;
                let specs = output_specs(row.cs, row.reduce, row.cuts[then]);
                h.sent = o.reset(&specs, self.gap);
                if h.sent.is_ok() {
                    *sched::lock(&self.stages[k]) = Arc::new(Stage {
                        dst: o.dst(),
                        specs,
                    });
                    self.left[k].store(self.panels.len(), SeqCst);
                }
            }
            if h.sent.is_err() {
                self.stop.store(true, SeqCst);
            }
            h.next = s + 1;
            self.handed.store(s + 1, SeqCst);
        }
        drop(h);
        self.plan(sc);
        self.kick_all(sc);
    }

    /// The next stripe to plan, if the sink is near enough to it.
    fn due(&self) -> Option<usize> {
        let t = self.planned.load(SeqCst);
        let near = self.handed.load(SeqCst) + self.slots + self.ahead;
        (t < self.n && t < near && !self.stop.load(SeqCst)).then_some(t)
    }

    /// Plans the stripes that are due, unless another thread is planning: that one looks
    /// again once it is done.
    fn plan<'s>(&'s self, sc: &Scope<'_, 's, 'a>) {
        while self.due().is_some() {
            if self.planning.swap(true, SeqCst) {
                return;
            }
            while let Some(t) = self.due() {
                self.plan_one(sc, t);
            }
            self.planning.store(false, SeqCst);
        }
    }

    /// Queues the block rows stripe `t` reads that are not yet decoding.
    fn plan_one<'s>(&'s self, sc: &Scope<'_, 's, 'a>, t: usize) {
        let mut jobs = sched::lock(&self.jobs);
        let mut parts = Vec::new();
        for (p, (s, r)) in self.strips.iter().zip(&self.reads[t]).enumerate() {
            let end = self.first.get(p + 1).map_or(self.panels.len(), |&q| q);
            let pans = &self.panels[self.first[p]..end];
            for (j, (s, r)) in s.iter().zip(r).enumerate() {
                s.prepare(r, &mut jobs);
                // A part goes to the lane of its component in the panel over its columns,
                // whose thread then lifts what it has just decoded.
                for job in jobs.drain(..) {
                    let (n, split) = job.split(self.threads);
                    parts.extend(
                        split
                            .enumerate()
                            .map(|(q, part)| (pans[q * pans.len() / n].lane + j, part)),
                    );
                }
            }
        }
        drop(jobs);
        let above = t.checked_sub(1).map(|u| &self.reads[u]);
        let mut seen = sched::lock(&self.spare).pop().unwrap_or_default();
        let held = Arc::get_mut(&mut seen).expect("a spare snapshot is not shared");
        held.resize_with(self.strips.len(), Vec::new);
        for (p, (s, held)) in self.strips.iter().zip(held).enumerate() {
            held.resize_with(s.len(), Seen::default);
            for (j, (s, held)) in s.iter().zip(held).enumerate() {
                s.seen(above.map(|a| &a[p][j][..]), &self.reads[t][p][j], held);
            }
        }
        let ring = self.seen.len();
        *sched::lock(&self.seen[t % ring]) = Some(seen);
        // Parts of a few samples, as thin precincts make them, go to their lane several to a
        // job: queued one by one they cost more to hand out than to decode.
        let mut jobs: Vec<(usize, Vec<Part<'a, T>>)> = Vec::new();
        // By lane: its job that still takes parts, and the samples that job holds.
        let mut open: Vec<(usize, usize, usize)> = Vec::new();
        for (lane, part) in parts {
            let i = open.iter().position(|o| o.0 == lane).unwrap_or_else(|| {
                open.push((lane, jobs.len(), 0));
                jobs.push((lane, Vec::new()));
                open.len() - 1
            });
            open[i].2 += part.area();
            jobs[open[i].1].1.push(part);
            if open[i].2 >= SMALL_JOB {
                open.swap_remove(i);
            }
        }
        self.due[t].store(jobs.len(), SeqCst);
        self.planned.store(t + 1, SeqCst);
        for (lane, parts) in jobs {
            sc.spawn(t as u64, Some(lane), move |sc| {
                parts.into_iter().for_each(Part::run);
                if self.due[t].fetch_sub(1, SeqCst) == 1 {
                    self.kick_all(sc);
                }
            });
        }
    }
}

/// The sink, and how far the stripes of a tile row have been handed to it.
struct Hand<'s> {
    /// The first stripe the sink has yet to take.
    next: usize,
    sink: Sink<'s>,
    sent: Result<()>,
}

fn reads<T: Coef>(pan: &Panel<T>, i: usize) -> Vec<Vec<u32>> {
    pan.chains
        .iter()
        .zip(&pan.ws)
        .map(|(c, w)| {
            let c = sched::lock(c);
            Strip::<T>::reads(c.low.as_ref(), &c.up, w, i)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panels_stop_narrowing_as_threads_grow() {
        for width in [300, 1616, 3840, 7900, 40000] {
            let mut last = u64::MAX;
            for threads in [1, 2, 8, 16, 32, 64, 128, 256] {
                for tasks in [1, 3, 15] {
                    let step = panel_step(width, threads, tasks);
                    assert!(
                        step.min(width) >= WIDE.min(width) / 2,
                        "{width} {threads} {tasks}"
                    );
                }
                let step = panel_step(width, threads, 1);
                assert!(step <= last, "{width} {threads}");
                last = step;
            }
        }
    }

    #[test]
    fn a_region_fetch_reads_no_other_tile() {
        let component = Component {
            width: 1024,
            height: 512,
            precision: 8,
            signed: false,
            data: (0..1024 * 512u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as i32)
                .collect(),
        };
        let image = Image {
            components: vec![component],
        };
        let options = crate::encode::Options {
            tile_size: Some((512, 512)),
            tlm: true,
            ..Default::default()
        };
        let bytes = crate::encode::encode(&image, &options).unwrap();
        let path = std::env::temp_dir().join(format!("primejpeg-fetch-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let file = source::Source::open(&path).unwrap();
        let mut cs = Codestream::parse_main_header(&file, false).unwrap();
        cs.walk_through(&file, &[1]).unwrap();
        let area = geom::tile_owned(&cs.siz, 1);
        let fetch = fetch_region(&cs, &file, 0, &[area], &[(0, 1)])
            .unwrap()
            .unwrap()
            .file;
        let (header, tile) = (cs.main_header_end, cs.tile_parts[0].data.clone());
        assert_eq!(fetch.bytes()[..header], bytes[..header]);
        assert_eq!(fetch.bytes()[tile.clone()], bytes[tile.clone()]);
        let first_tile = &fetch.bytes()[header..cs.tile_parts[0].offset];
        assert!(!first_tile.is_empty() && first_tile.iter().all(|&b| b == 0));
        drop(file);
        std::fs::remove_file(&path).unwrap();
    }
}
