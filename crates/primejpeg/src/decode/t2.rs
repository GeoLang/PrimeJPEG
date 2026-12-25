//! Packet header and tile-part parsing (Annex B).

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use rayon::prelude::*;

use super::bits::BitReader;
pub use super::carve::Carved;
use super::carve::Carver;
use super::geom::{self, Level, Rect, Resolution};
use super::tagtree::{Node, TagTree};
use crate::codestream::{
    BlockStyle, Cod, Codestream, ComponentCoding, HeaderParams, Progression, TilePart, markers,
};
use crate::error::{Error, Result};
use crate::io::source;

/// A list that holds its first `N` items in place and moves them all to the heap when one
/// more comes. A code-block seldom has more than a segment or two, and a tile has too many
/// code-blocks to give each a heap block of its own.
#[derive(Debug, Clone)]
pub struct Few<T, const N: usize> {
    held: [T; N],
    /// Every item once there are more than `N`. Boxed, so that a list that never outgrows
    /// `held` costs one pointer more than its items.
    #[allow(clippy::box_collection)]
    more: Option<Box<Vec<T>>>,
    /// Items in `held` while `more` is `None`.
    len: u32,
}

impl<T: Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few {
            held: std::array::from_fn(|_| T::default()),
            more: None,
            len: 0,
        }
    }
}

impl<T: Default, const N: usize> Few<T, N> {
    /// Appends `item`.
    pub fn push(&mut self, item: T) {
        let n = self.len as usize;
        match &mut self.more {
            Some(more) => more.push(item),
            None if n < N => {
                self.held[n] = item;
                self.len += 1;
            }
            None => {
                let mut more = Vec::with_capacity(n + 1);
                more.extend(self.held.iter_mut().map(std::mem::take));
                more.push(item);
                self.more = Some(Box::new(more));
            }
        }
    }

    /// Appends default items until there are `n`.
    pub fn grow(&mut self, n: usize) {
        while self.len() < n {
            self.push(T::default());
        }
    }

    /// Drops the items after the first `n`.
    pub fn truncate(&mut self, n: usize) {
        match &mut self.more {
            Some(more) => more.truncate(n),
            None => self.len = self.len.min(n as u32),
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match &self.more {
            Some(more) => more,
            None => &self.held[..self.len as usize],
        }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.more {
            Some(more) => more,
            None => &mut self.held[..self.len as usize],
        }
    }
}

impl<T, const N: usize> IntoIterator for Few<T, N> {
    type Item = T;
    type IntoIter =
        std::iter::Chain<std::iter::Take<std::array::IntoIter<T, N>>, std::vec::IntoIter<T>>;

    fn into_iter(self) -> Self::IntoIter {
        let held = if self.more.is_none() {
            self.len as usize
        } else {
            0
        };
        let more = self.more.map_or_else(Vec::new, |m| *m);
        self.held.into_iter().take(held).chain(more)
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a Few<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// One codeword segment of a code-block.
#[derive(Debug, Clone, Default)]
pub struct Segment {
    /// Coding passes in the segment.
    pub passes: u32,
    /// Segment bytes, joined across layers.
    pub data: Vec<u8>,
}

/// Bytes of a codeword segment where they lie in the file, for a tile whose packets are
/// read without copying them: one run of them, and the coding passes that came with it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Span {
    pub(crate) at: usize,
    pub(crate) len: u32,
    /// The segment.
    pub(crate) seg: u16,
    pub(crate) passes: u16,
}

impl Span {
    pub(crate) fn range(&self) -> Range<usize> {
        self.at..self.at + self.len as usize
    }
}

/// Code-block state accumulated from packet headers.
#[derive(Debug, Clone)]
pub struct CodeBlock {
    /// Code-block rectangle in subband coordinates.
    pub rect: Rect,
    /// Included in some packet so far.
    pub included: bool,
    /// Missing most significant bit-planes.
    pub zero_bitplanes: u32,
    /// Length indicator state (Lblock).
    pub lblock: u32,
    /// Coding passes read so far.
    pub passes: u32,
    /// HT or classic block coding, once known.
    pub ht: Option<bool>,
    /// Some segment has nonzero length.
    pub coded: bool,
    /// Codeword segments, of a tile whose packets were copied out of the file.
    pub segments: Few<Segment, 0>,
    /// The segments of a tile read without copying, in place of `segments`.
    pub(crate) spans: Few<Span, 1>,
}

impl Default for CodeBlock {
    fn default() -> Self {
        CodeBlock {
            rect: Rect::default(),
            included: false,
            zero_bitplanes: 0,
            lblock: 3,
            passes: 0,
            ht: None,
            coded: false,
            segments: Few::default(),
            spans: Few::default(),
        }
    }
}

/// Code-blocks of one subband within a precinct.
#[derive(Debug, Clone, Default)]
pub struct PrecinctBand {
    /// Code-blocks per row.
    pub blocks_wide: usize,
    /// Code-blocks in raster order.
    pub blocks: Carved<CodeBlock>,
    trees: TagTree,
}

/// A precinct of one resolution.
#[derive(Debug, Clone, Default)]
pub struct Precinct {
    /// Subbands of the resolution, in band order.
    pub bands: Carved<PrecinctBand>,
}

/// Packet data of one tile-component.
#[derive(Debug, Clone)]
pub struct TileComponent {
    /// Tile-component rectangle.
    pub rect: Rect,
    /// Horizontal sub-sampling.
    pub dx: u32,
    /// Vertical sub-sampling.
    pub dy: u32,
    /// Effective coding parameters.
    pub coding: ComponentCoding,
    /// Decomposition levels in decomposition order.
    pub levels: Vec<Level>,
    /// Resolutions, lowest first.
    pub resolutions: Vec<Resolution>,
    /// Precincts per resolution.
    pub precincts: Vec<Vec<Precinct>>,
}

/// Headers of every tile-part of `tile`.
pub fn tile_headers(cs: &Codestream, tile: u32) -> Vec<&HeaderParams> {
    cs.parts(tile).map(|p| &p.header).collect()
}

/// Effective coding and decomposition of component `c` in `tile` after COD, COC, DFS and ADS.
pub fn tile_coding(cs: &Codestream, tile: u32, c: u16) -> Result<(ComponentCoding, Vec<Level>)> {
    let headers = tile_headers(cs, tile);
    let tile_winner = headers
        .iter()
        .find_map(|h| h.coc.get(&c).map(|x| &x.coding))
        .or_else(|| {
            headers
                .iter()
                .find_map(|h| h.cod.as_ref().map(|x| &x.coding))
        });
    let main_cod = &cs
        .main
        .cod
        .as_ref()
        .expect("COD checked during parse")
        .coding;
    let main_winner = cs.main.coc.get(&c).map_or(main_cod, |x| &x.coding);
    let mut coding = tile_winner.unwrap_or(main_winner).clone();
    let dfs = match main_winner.decomposition_index {
        Some(i) => Some(
            cs.main
                .part2
                .dfs
                .iter()
                .find(|d| d.index == i as u16)
                .ok_or_else(|| Error::invalid("COD", format!("refers to missing DFS {i}")))?,
        ),
        None => None,
    };
    let ads = match tile_winner.and_then(|t| t.decomposition_index) {
        Some(i) => Some(
            headers
                .iter()
                .flat_map(|h| h.part2.ads.iter())
                .chain(cs.main.part2.ads.iter())
                .find(|a| a.index == i)
                .ok_or_else(|| Error::invalid("COD", format!("refers to missing ADS {i}")))?,
        ),
        None => None,
    };
    let levels = [tile_winner, Some(main_winner), Some(main_cod)]
        .into_iter()
        .flatten()
        .find(|x| x.decomposition_index.is_none())
        .map_or_else(|| dfs.map_or(0, |d| d.splits.len()), |x| x.levels as usize)
        .min(32);
    coding.levels = levels as u8;
    let last = coding.precincts.last().copied().unwrap_or((15, 15));
    coding.precincts.resize(levels + 1, last);
    let empty: &[u8] = &[];
    let tree = geom::decomposition(
        levels as u32,
        dfs.map_or(empty, |d| &d.splits),
        ads.map_or(empty, |a| &a.sublevels),
        ads.map_or(empty, |a| &a.structure),
    );
    Ok((coding, tree))
}

/// A tile with its packets read.
#[derive(Debug, Clone)]
pub struct Tile {
    /// Tile index.
    pub index: u32,
    /// Tile rectangle on the reference grid.
    pub rect: Rect,
    /// Tile-components.
    pub components: Vec<TileComponent>,
    /// Quality layers.
    pub layers: u16,
    /// Packets read.
    pub packets: usize,
    /// Body bytes consumed by those packets.
    pub bytes_used: usize,
    /// Body bytes in the tile's tile-parts.
    pub bytes_total: usize,
    /// Damaged packets skipped when the codestream is not strict.
    pub warnings: Vec<Error>,
}

impl TileComponent {
    fn build(&mut self, r: usize, p: usize) {
        let style = self.coding.block_style;
        let (Some(res), Some(prec)) = (
            self.resolutions.get(r),
            self.precincts.get_mut(r).and_then(|v| v.get_mut(p)),
        ) else {
            return;
        };
        if prec.bands.is_empty() {
            *prec = build_precinct(res, p as u32, style);
        }
    }
}

/// Code-blocks precinct `p` of `res` holds across its bands, counted without building it.
fn precinct_blocks(res: &Resolution, p: u32) -> u64 {
    res.bands
        .iter()
        .map(|band| {
            let pr = res.precinct_in_band(p, band);
            if pr.is_empty() {
                return 0;
            }
            let (ax, ay) = (band.ax as i64, band.ay as i64);
            let w = -((ax - pr.x1 as i64) >> band.cb_w) - ((pr.x0 as i64 - ax) >> band.cb_w);
            let h = -((ay - pr.y1 as i64) >> band.cb_h) - ((pr.y0 as i64 - ay) >> band.cb_h);
            w.max(0) as u64 * h.max(0) as u64
        })
        .sum()
}

/// Checks that the code-blocks of the precincts not built yet would fit in memory, so that
/// a header declaring a vast grid is refused rather than failing in an allocation.
fn reserve_precincts(tile: &Tile) -> Result<()> {
    let mut blocks = 0u64;
    for tc in &tile.components {
        for (r, row) in tc.precincts.iter().enumerate() {
            for (p, prec) in row.iter().enumerate() {
                if prec.bands.is_empty() {
                    blocks += precinct_blocks(&tc.resolutions[r], p as u32);
                }
            }
        }
    }
    // A block with its tag tree leaves takes about twice its own size.
    crate::reserve_bounded(blocks.saturating_mul(2 * size_of::<CodeBlock>() as u64 + 48))
}

/// Where this thread carves the tables of the precincts it builds from.
#[derive(Default)]
struct Carvers {
    bands: Carver<PrecinctBand>,
    blocks: Carver<CodeBlock>,
    nodes: Carver<Node>,
}

thread_local! {
    static CARVERS: std::cell::RefCell<Carvers> = std::cell::RefCell::default();
}

fn build_precinct(res: &Resolution, p: u32, style: BlockStyle) -> Precinct {
    CARVERS.with_borrow_mut(|c| build_precinct_from(c, res, p, style))
}

fn build_precinct_from(c: &mut Carvers, res: &Resolution, p: u32, style: BlockStyle) -> Precinct {
    let Carvers {
        bands,
        blocks,
        nodes,
    } = c;
    let bands = bands.carve(res.bands.len(), |bi| {
        let band = &res.bands[bi];
        let pr = res.precinct_in_band(p, band);
        if pr.is_empty() {
            return PrecinctBand::default();
        }
        let (ax, ay) = (band.ax as i64, band.ay as i64);
        let bx0 = (pr.x0 as i64 - ax) >> band.cb_w;
        let by0 = (pr.y0 as i64 - ay) >> band.cb_h;
        let bx1 = -((ax - pr.x1 as i64) >> band.cb_w);
        let by1 = -((ay - pr.y1 as i64) >> band.cb_h);
        let (w, h) = ((bx1 - bx0) as usize, (by1 - by0) as usize);
        let ht = (!style.ht_mixed()).then_some(style.ht());
        let blocks = blocks.carve(w * h, |k| {
            let (i, j) = (bx0 + (k % w) as i64, by0 + (k / w) as i64);
            CodeBlock {
                rect: Rect {
                    x0: ((i << band.cb_w) + ax).max(pr.x0 as i64) as u32,
                    y0: ((j << band.cb_h) + ay).max(pr.y0 as i64) as u32,
                    x1: (((i + 1) << band.cb_w) + ax).min(pr.x1 as i64) as u32,
                    y1: (((j + 1) << band.cb_h) + ay).min(pr.y1 as i64) as u32,
                },
                ht,
                ..CodeBlock::default()
            }
        });
        PrecinctBand {
            blocks_wide: w,
            blocks,
            trees: TagTree::carved(|n, node| nodes.carve(n, |_| node), w, h),
        }
    });
    Precinct { bands }
}

fn segment_capacity(style: BlockStyle, first: u32, index: usize) -> u32 {
    if style.terminate_all() {
        1
    } else if style.bypass() {
        if index == 0 {
            first
        } else if index % 2 == 1 {
            2
        } else {
            1
        }
    } else {
        u32::MAX
    }
}

fn read_passes(bits: &mut BitReader) -> Result<u32> {
    if !bits.bit()? {
        return Ok(1);
    }
    if !bits.bit()? {
        return Ok(2);
    }
    let v = bits.bits(2)?;
    if v != 3 {
        return Ok(3 + v);
    }
    let v = bits.bits(5)?;
    if v != 31 {
        return Ok(6 + v);
    }
    Ok(37 + bits.bits(7)?)
}

fn sort_key(fields: [u32; 4]) -> u128 {
    fields.iter().fold(0, |key, &f| key << 32 | f as u128)
}

#[derive(Clone, Copy)]
pub(crate) struct PacketId {
    pub(crate) layer: u16,
    pub(crate) r: u32,
    pub(crate) c: usize,
    pub(crate) p: u32,
}

pub(crate) struct OrderComponent<'a> {
    pub(crate) resolutions: &'a [Resolution],
    pub(crate) dx: u32,
    pub(crate) dy: u32,
}

pub(crate) type OrderEntry = (Progression, u32, u32, usize, usize, u16);

fn order(tile: &Tile, entries: &[OrderEntry], limit: usize) -> Vec<PacketId> {
    let comps: Vec<OrderComponent> = tile
        .components
        .iter()
        .map(|tc| OrderComponent {
            resolutions: &tc.resolutions,
            dx: tc.dx,
            dy: tc.dy,
        })
        .collect();
    packet_order(tile.rect, &comps, entries, limit)
}

/// The first `limit` packets in the order of `entries`. A reader passes the bytes it has,
/// each packet taking one at least, so that layers and precincts declared by the million
/// over a few bytes cost those bytes' worth.
pub(crate) fn packet_order(
    rect: Rect,
    comps: &[OrderComponent],
    entries: &[OrderEntry],
    limit: usize,
) -> Vec<PacketId> {
    let mut seen: HashSet<(u16, u32, usize, u32)> = HashSet::new();
    let mut out = Vec::new();
    for &(prog, rs, re, cs, ce, le) in entries {
        let count = comps
            .iter()
            .take(ce)
            .skip(cs)
            .flat_map(|tc| tc.resolutions.iter());
        let count: usize = count
            .filter(|res| res.r >= rs && res.r < re)
            .map(|res| res.precinct_count() as usize)
            .sum();
        let mut cells: Vec<(u128, PacketId)> = Vec::with_capacity(count.min(1 << 20));
        for (c, tc) in comps.iter().enumerate().take(ce).skip(cs) {
            for res in tc
                .resolutions
                .iter()
                .filter(|res| res.r >= rs && res.r < re)
            {
                for p in 0..res.precinct_count() {
                    let (m, n) = res.precinct_cell(p);
                    let ux = (m << res.ppx) + res.ax as i64;
                    let uy = (n << res.ppy) + res.ay as i64;
                    let x = if ux < res.rect.x0 as i64 {
                        rect.x0 as u64
                    } else {
                        ((m.max(0) as u64) << (res.ppx + res.hshift).min(63))
                            .saturating_mul(tc.dx as u64)
                            .saturating_add(res.ax as u64)
                    };
                    let y = if uy < res.rect.y0 as i64 {
                        rect.y0 as u64
                    } else {
                        ((n.max(0) as u64) << (res.ppy + res.vshift).min(63))
                            .saturating_mul(tc.dy as u64)
                            .saturating_add(res.ay as u64)
                    };
                    let on_grid = |v: u64| v.min(u32::MAX as u64) as u32;
                    let (x, y, r, component) = (on_grid(x), on_grid(y), res.r, c as u32);
                    let key = sort_key(match prog {
                        Progression::Lrcp | Progression::Rlcp => [r, component, p, 0],
                        Progression::Rpcl => [r, y, x, component],
                        Progression::Pcrl => [y, x, component, r],
                        Progression::Cprl => [component, y, x, r],
                    });
                    let layer = 0;
                    cells.push((key, PacketId { layer, r, c, p }));
                }
            }
        }
        cells.sort_by_key(|(k, _)| *k);
        let share_layers = |a: &(u128, PacketId), b: &(u128, PacketId)| match prog {
            Progression::Lrcp => true,
            Progression::Rlcp => a.1.r == b.1.r,
            Progression::Rpcl | Progression::Pcrl | Progression::Cprl => a.0 == b.0,
        };
        for group in cells.chunk_by(share_layers) {
            for layer in 0..le {
                for &(_, id) in group {
                    if entries.len() == 1 || seen.insert((layer, id.r, id.c, id.p)) {
                        out.push(PacketId { layer, ..id });
                    }
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Reads every packet of tile `tile_index`.
pub fn read_tile(cs: &Codestream, data: &[u8], tile_index: u32) -> Result<Tile> {
    read_tile_spans(cs, data, tile_index, None, None, false, None)
}

/// Packets a decode reads, per component, resolution and precinct; `None` for every one.
pub(crate) type Need<'a> = &'a (dyn Fn(&Tile) -> Option<Vec<Vec<Vec<bool>>>> + Sync);

/// Reads tile `tile_index` keeping segments as ranges of `data`; with PLT, packets that `need`
/// leaves out are stepped over unread. For a decode without its `reduce` highest levels,
/// which then leaves code-blocks the passes the codestream's tolerance asks for.
pub(crate) fn read_tile_lazy(
    cs: &Codestream,
    data: &[u8],
    tile_index: u32,
    reduce: u32,
    need: Need,
    plan: Option<TilePlan>,
) -> Result<Tile> {
    let mut tile = read_tile_spans(cs, data, tile_index, None, Some(need), false, plan)?;
    super::image::tolerate(cs, &mut tile, reduce);
    Ok(tile)
}

impl CodeBlock {
    /// Leaves the block its first `keep` coding passes. A codeword segment cut short keeps
    /// its bytes: a decoder stops where its passes end.
    pub(super) fn cut(&mut self, keep: u32) {
        if self.passes <= keep {
            return;
        }
        let (mut left, mut n) = (keep, 0);
        for s in self.segments.iter_mut() {
            if left == 0 {
                break;
            }
            s.passes = s.passes.min(left);
            left -= s.passes;
            n += 1;
        }
        self.segments.truncate(n);
        let (mut left, mut n) = (keep, 0);
        for s in self.spans.iter_mut() {
            if left == 0 {
                break;
            }
            s.passes = (s.passes as u32).min(left) as u16;
            left -= s.passes as u32;
            n += 1;
        }
        self.spans.truncate(n);
        self.passes = keep;
    }

    /// Leaves an HT block, of `coded` bit-planes, the fewest passes that bring every sample
    /// down to bit-plane `spare` or under. Its passes come in sets, each one plane finer: a
    /// cleanup pass that codes every plane down to its own, in a segment by itself, then two
    /// passes that refine the plane below (T.814 clause 7.1). A cleanup pass cannot be
    /// decoded in part, so what can go is a set's refinement, and the sets after it.
    pub(super) fn cut_ht(&mut self, coded: u32, spare: u32) {
        // Passes and bytes of each segment: cleanup and refinement in turn.
        let mut parts: Vec<(u32, u64)> = Vec::new();
        let mut add = |seg: usize, passes: u32, len: u64| {
            if parts.len() <= seg {
                parts.resize(seg + 1, (0, 0));
            }
            parts[seg].0 += passes;
            parts[seg].1 += len;
        };
        for s in self.spans.iter() {
            add(s.seg as usize, s.passes as u32, s.len as u64);
        }
        for (i, s) in self.segments.iter().enumerate() {
            add(i, s.passes, s.data.len() as u64);
        }
        let mut kept = 0;
        for (set, part) in parts.chunks(2).enumerate() {
            let Some(low) = coded.checked_sub(1 + set as u32) else {
                return;
            };
            let cleanup = part[0];
            kept += cleanup.0;
            if cleanup.1 > 0 && low <= spare {
                return self.cut(kept);
            }
            let Some(&(passes, bytes)) = part.get(1) else {
                return;
            };
            kept += passes;
            if cleanup.1 > 0 && bytes > 0 && passes == 2 && low > 0 && low - 1 <= spare {
                return self.cut(kept);
            }
        }
    }
}

fn plm_records(cs: &Codestream, data: &[u8]) -> Vec<Vec<u8>> {
    let mut plm = cs.plm.clone();
    plm.sort_by_key(|(z, _)| *z);
    let mut all = plm
        .iter()
        .flat_map(|(_, r)| data[r.clone()].iter().copied());
    let mut out = Vec::new();
    while let Some(n) = all.next() {
        out.push(all.by_ref().take(n as usize).collect());
    }
    out
}

fn plt_lengths(cs: &Codestream, data: &[u8], parts: &[&TilePart]) -> Option<Vec<usize>> {
    let plm = plm_records(cs, data);
    let mut out = Vec::new();
    for p in parts {
        let mut plt = p.plt.clone();
        plt.sort_by_key(|(z, _)| *z);
        let bytes: Vec<u8> = if plt.is_empty() {
            let i = cs.tile_parts.iter().position(|q| q.offset == p.offset)?;
            plm.get(i)?.clone()
        } else {
            plt.iter()
                .flat_map(|(_, r)| data[r.clone()].iter().copied())
                .collect()
        };
        let start = out.len();
        let mut v = 0usize;
        for b in bytes {
            v = v.checked_mul(128)? | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                out.push(v);
                v = 0;
            }
        }
        if out.len() == start || v != 0 || out[start..].iter().sum::<usize>() != p.data.len() {
            return None;
        }
    }
    Some(out)
}

/// Position of one packet in the tile body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketSpan {
    /// Quality layer.
    pub layer: u16,
    /// Resolution.
    pub resolution: u32,
    /// Component.
    pub component: usize,
    /// Precinct.
    pub precinct: u32,
    /// Body offset just past the packet.
    pub end: usize,
}

/// Packets of a tile in codestream order.
pub fn packet_spans(cs: &Codestream, data: &[u8], tile_index: u32) -> Result<Vec<PacketSpan>> {
    let mut spans = Vec::new();
    read_tile_spans(cs, data, tile_index, Some(&mut spans), None, false, None)?;
    Ok(spans.into_iter().map(|(s, _)| s).collect())
}

/// Reads a tile and returns each packet with the segment lengths of its header.
pub fn packet_lengths(
    cs: &Codestream,
    data: &[u8],
    tile_index: u32,
) -> Result<(Tile, Vec<(PacketSpan, Lengths)>)> {
    let mut spans = Vec::new();
    let tile = read_tile_spans(cs, data, tile_index, Some(&mut spans), None, false, None)?;
    Ok((tile, spans))
}

/// Packet data of a tile where it starts in the tile's packets, and its place in the file when
/// the tile is read a part at a time.
type Piece<'a> = (usize, &'a [u8], Option<Range<usize>>);

pub(crate) struct TilePlan {
    tile: Tile,
    wanted: Vec<Vec<Vec<bool>>>,
    lengths: Vec<usize>,
    packets: Vec<PacketId>,
}

pub(crate) fn wanted_spans(
    cs: &Codestream,
    data: &[u8],
    tile_index: u32,
    need: Need,
) -> Result<(Vec<Range<usize>>, Option<TilePlan>)> {
    let parts: Vec<_> = cs.parts(tile_index).collect();
    let whole: Vec<Range<usize>> = parts.iter().map(|p| p.data.clone()).collect();
    if !cs.ppm.is_empty() || parts.iter().any(|p| !p.ppt.is_empty()) {
        return Ok((whole, None));
    }
    if cs.plm.is_empty() && parts.iter().all(|p| p.plt.is_empty()) {
        return Ok((whole, None));
    }
    let tile = tile_shell(cs, tile_index, &parts)?;
    let Some(wanted) = need(&tile) else {
        return Ok((whole, None));
    };
    let total: usize = whole.iter().map(Range::len).sum();
    let layers = tile_cod(cs, &parts)
        .layers
        .min(total.min(u16::MAX as usize) as u16);
    let (lengths, packets) = rayon::join(
        || plt_lengths(cs, data, &parts),
        || tile_packets(cs, &tile, &parts, layers, data.len()),
    );
    let Some(lengths) = lengths else {
        return Ok((whole, None));
    };
    let mut spans = Vec::new();
    let mut pos = 0;
    for (k, id) in packets.iter().enumerate() {
        let Some(&len) = lengths.get(k) else {
            spans.extend(file_spans(&whole, pos..total));
            break;
        };
        let want = wanted[id.c]
            .get(id.r as usize)
            .and_then(|r| r.get(id.p as usize));
        if want != Some(&false) {
            spans.extend(file_spans(&whole, pos..pos + len));
        }
        pos += len;
        if pos >= total {
            break;
        }
    }
    let plan = TilePlan {
        tile,
        wanted,
        lengths,
        packets,
    };
    Ok((spans, Some(plan)))
}

fn file_spans(parts: &[Range<usize>], packet_bytes: Range<usize>) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut base = 0;
    for part in parts {
        let from = packet_bytes.start.max(base);
        let to = packet_bytes.end.min(base + part.len());
        if from < to {
            out.push(part.start + from - base..part.start + to - base);
        }
        base += part.len();
    }
    out
}

fn tile_cod<'a>(cs: &'a Codestream, parts: &[&'a TilePart]) -> &'a Cod {
    parts
        .iter()
        .find_map(|p| p.header.cod.as_ref())
        .or(cs.main.cod.as_ref())
        .expect("COD checked during parse")
}

fn tile_shell(cs: &Codestream, tile_index: u32, parts: &[&TilePart]) -> Result<Tile> {
    let siz = &cs.siz;
    let rect = geom::tile_rect(siz, tile_index);
    let cod = tile_cod(cs, parts);
    let mut components = Vec::with_capacity(siz.components.len());
    for (c, comp) in siz.components.iter().enumerate() {
        let (coding, levels) = tile_coding(cs, tile_index, c as u16)?;
        let tcr = geom::tile_component_rect(rect, comp.dx, comp.dy);
        if tcr.width() as u64 * tcr.height() as u64 > super::MAX_SAMPLES {
            return Err(Error::Unsupported {
                what: "tile",
                detail: format!(
                    "{}x{} samples exceed the decoder limit",
                    tcr.width(),
                    tcr.height()
                ),
            });
        }
        let resolutions = geom::shaped_resolutions(
            tcr,
            &geom::CodingShape {
                anchor: if cs.siz.is_part2() {
                    cod.anchor()
                } else {
                    (0, 0)
                },
                levels: &levels,
                precincts: &coding.precincts,
                xcb: coding.block_width_exp as u32,
                ycb: coding.block_height_exp as u32,
            },
        );
        let count: u64 = resolutions.iter().map(|r| r.precinct_count() as u64).sum();
        crate::reserve(count * size_of::<Precinct>() as u64)?;
        let precincts = resolutions
            .iter()
            .map(|res| {
                (0..res.precinct_count())
                    .map(|_| Precinct::default())
                    .collect()
            })
            .collect();
        components.push(TileComponent {
            rect: tcr,
            dx: comp.dx as u32,
            dy: comp.dy as u32,
            coding,
            levels,
            resolutions,
            precincts,
        });
    }
    Ok(Tile {
        index: tile_index,
        rect,
        components,
        layers: cod.layers,
        packets: 0,
        bytes_used: 0,
        bytes_total: 0,
        warnings: Vec::new(),
    })
}

fn tile_packets(
    cs: &Codestream,
    tile: &Tile,
    parts: &[&TilePart],
    layers: u16,
    limit: usize,
) -> Vec<PacketId> {
    let cod = tile_cod(cs, parts);
    let poc: Vec<_> = {
        let tile_poc: Vec<_> = parts.iter().flat_map(|p| p.header.poc.iter()).collect();
        if !tile_poc.is_empty() {
            tile_poc
        } else {
            cs.main.poc.iter().collect()
        }
    };
    let max_r = tile
        .components
        .iter()
        .map(|c| c.coding.levels as u32 + 1)
        .max()
        .unwrap_or(1);
    let entries: Vec<_> = if poc.is_empty() {
        vec![(cod.progression, 0, max_r, 0, tile.components.len(), layers)]
    } else {
        poc.iter()
            .map(|e| {
                (
                    e.progression,
                    e.resolution_start as u32,
                    e.resolution_end as u32,
                    e.component_start as usize,
                    e.component_end as usize,
                    e.layer_end.min(layers),
                )
            })
            .collect()
    };
    // A packet takes a byte at least: of the tile's data, of headers packed apart, or of a
    // length in a PLT.
    order(tile, &entries, limit)
}

fn read_tile_spans(
    cs: &Codestream,
    data: &[u8],
    tile_index: u32,
    mut spans: Option<&mut Vec<(PacketSpan, Lengths)>>,
    need: Option<Need>,
    joined: bool,
    plan: Option<TilePlan>,
) -> Result<Tile> {
    let parts: Vec<_> = cs.parts(tile_index).collect();
    let (mut tile, planned) = match plan {
        Some(p) => (p.tile, Some((p.wanted, p.lengths, p.packets))),
        None => (tile_shell(cs, tile_index, &parts)?, None),
    };

    // A tile in parts that a decode reads where it lies is read a part at a time, each
    // holding whole packets, rather than joined in a copy as large as the tile; a packet
    // that runs past the end of its part has the tile read again joined.
    let apart = !joined
        && need.is_some()
        && spans.is_none()
        && parts.len() > 1
        && cs.ppm.is_empty()
        && parts.iter().all(|p| p.ppt.is_empty());
    let body: std::borrow::Cow<[u8]> = match parts.as_slice() {
        [p] => data[p.data.clone()].into(),
        _ if apart => std::borrow::Cow::Borrowed(&[]),
        _ => {
            // Joined a part at a time: a tile in parts is megabytes more often than not.
            let mut all = Vec::with_capacity(parts.iter().map(|p| p.data.len()).sum());
            for p in &parts {
                all.extend_from_slice(&data[p.data.clone()]);
            }
            all.into()
        }
    };
    let src = need.map(|_| parts.iter().map(|p| p.data.clone()).collect::<Vec<_>>());
    let total = match apart {
        true => parts.iter().map(|p| p.data.len()).sum(),
        false => body.len(),
    };
    // Where packets lie: each part of a tile read apart, from where it starts in the tile's
    // packet data, with its place in the file; otherwise the one body.
    let pieces: Vec<Piece> = match apart {
        true => parts
            .iter()
            .scan(0, |base, p| {
                let at = *base;
                *base += p.data.len();
                Some((at, &data[p.data.clone()], Some(p.data.clone())))
            })
            .collect(),
        false => vec![(0, &body[..], None)],
    };
    tile.bytes_total = total;

    let mut headers: Option<Vec<u8>> = None;
    let ppt: Vec<_> = parts.iter().flat_map(|p| p.ppt.iter()).collect();
    if !ppt.is_empty() {
        let mut sorted = ppt.clone();
        sorted.sort_by_key(|(z, _)| *z);
        headers = Some(
            sorted
                .iter()
                .flat_map(|(_, r)| data[r.clone()].iter().copied())
                .collect(),
        );
    } else if !cs.ppm.is_empty() {
        headers = Some(ppm_headers(cs, data, tile_index)?);
    }

    let cod = tile_cod(cs, &parts);
    let available = total + headers.as_ref().map_or(0, Vec::len);
    let layers = cod.layers.min(available.min(u16::MAX as usize) as u16);
    // A decode that needs every packet is told so by no list at all.
    let lazy = need.is_some();
    let (packets, wanted, planned_lengths) = match planned {
        Some((wanted, lengths, packets)) => (packets, Some(wanted), Some(lengths)),
        None => {
            let packets = tile_packets(cs, &tile, &parts, layers, data.len());
            (packets, need.and_then(|need| need(&tile)), None)
        }
    };
    let mut skip = match &wanted {
        _ if headers.is_some() => None,
        Some(w) => planned_lengths
            .or_else(|| plt_lengths(cs, data, &parts))
            .map(|l| (l, w.clone())),
        None if lazy && body.len() >= SPLIT => {
            let every = |tc: &TileComponent| {
                let res = tc.resolutions.iter();
                res.map(|r| vec![true; r.precinct_count() as usize])
                    .collect()
            };
            let every = tile.components.iter().map(every).collect();
            plt_lengths(cs, data, &parts).map(|l| (l, every))
        }
        None => None,
    };

    let sop = cod.sop();
    let eph = cod.eph();
    let mut pos = 0usize;
    let mut hpos = 0usize;
    let mut segs = Vec::new();
    let mut behind = source::Behind::default();
    let built = AtomicU64::new(0);
    let split = match (&skip, &spans) {
        (Some((lens, need)), None) if !apart && body.len() >= SPLIT => {
            let marks = (sop, eph);
            by_precinct(
                tile.clone(),
                &packets,
                lens,
                need,
                &body,
                src.as_deref(),
                marks,
            )
        }
        _ => None,
    };
    let rest = if let Some(t) = split {
        tile = t;
        pos = tile.bytes_used;
        0
    } else {
        packets.len()
    };
    let mut piece = 0;
    // A tile of many packets in a picture of fewer tiles than threads, which leaves threads
    // idle while it is read, has its precincts' tables built ahead of the walk through its
    // headers, on a thread of their own.
    let threads = rayon::current_num_threads();
    let helped = rest >= AHEAD_FROM && threads > 1 && cs.siz.tile_count() < threads as u64;
    let (tx, rx) = std::sync::mpsc::channel();
    let mut ahead = helped.then(|| Ahead {
        rx,
        held: Default::default(),
        k: 0,
    });
    let (walked, over) = (AtomicUsize::new(0), AtomicBool::new(false));
    let build = || {
        let res: Vec<&[Resolution]> = tile.components.iter().map(|c| &c.resolutions[..]).collect();
        let res: Vec<Vec<Resolution>> = res.iter().map(|r| r.to_vec()).collect();
        let styles: Vec<BlockStyle> = tile
            .components
            .iter()
            .map(|c| c.coding.block_style)
            .collect();
        (res, styles)
    };
    let (res, styles) = match helped {
        true => build(),
        false => Default::default(),
    };
    let mut walk = || -> Result<bool> {
        for (k, id) in packets.iter().copied().enumerate().take(rest) {
            if let Some(a) = ahead.as_mut() {
                a.k = k;
                walked.store(k, Ordering::Relaxed);
            }
            let start = pos;
            while piece + 1 < pieces.len() && pos >= pieces[piece].0 + pieces[piece].1.len() {
                piece += 1;
                behind = source::Behind::default();
            }
            let (base, body, ref file) = pieces[piece];
            let src = match file {
                Some(f) => Some(std::slice::from_ref(f)),
                None => src.as_deref(),
            };
            let mut at = pos - base;
            if let Some((lens, need)) = &skip {
                let wanted = need[id.c]
                    .get(id.r as usize)
                    .and_then(|r| r.get(id.p as usize));
                if let (Some(&len), Some(false)) = (lens.get(k), wanted) {
                    pos += len;
                    tile.packets += 1;
                    if pos >= total {
                        break;
                    }
                    continue;
                }
            }
            let unwanted = wanted.as_ref().is_some_and(|w| {
                w[id.c]
                    .get(id.r as usize)
                    .and_then(|r| r.get(id.p as usize))
                    == Some(&false)
            });
            if sop && body.get(at..at + 2) == Some(&[0xFF, 0x91]) {
                at += 6;
            }
            let packet = (|| match &headers {
                Some(h) => {
                    let mut bits = BitReader::new(h, hpos);
                    read_header(&mut tile, &id, &mut bits, &mut segs, &built, ahead.as_mut())?;
                    hpos = bits.align()?;
                    if eph && h.get(hpos..hpos + 2) == Some(&[0xFF, markers::EPH as u8]) {
                        hpos += 2;
                    }
                    read_body(&mut tile, &id, &segs, body, src, (at, unwanted))
                }
                None => {
                    let mut bits = BitReader::new(body, at);
                    read_header(&mut tile, &id, &mut bits, &mut segs, &built, ahead.as_mut())?;
                    at = bits.align()?;
                    if eph && body.get(at..at + 2) == Some(&[0xFF, markers::EPH as u8]) {
                        at += 2;
                    }
                    read_body(&mut tile, &id, &segs, body, src, (at, unwanted))
                }
            })();
            let used = match packet {
                Ok(p) => p,
                Err(_) if apart => return Ok(true),
                Err(e) if cs.strict || matches!(e, Error::Memory { .. }) => return Err(e),
                Err(e) => {
                    tile.warnings.push(e);
                    break;
                }
            };
            at += used;
            if apart && at > body.len() {
                return Ok(true);
            }
            pos = base + at;
            if skip
                .as_ref()
                .is_some_and(|(l, _)| l.get(k) != Some(&(pos - start)))
            {
                skip = None;
            }
            if unwanted
                && id.layer + 1 >= layers
                && let Some(p) = tile.components[id.c]
                    .precincts
                    .get_mut(id.r as usize)
                    .and_then(|r| r.get_mut(id.p as usize))
            {
                p.bands = Carved::default();
            }
            if let Some(spans) = spans.as_deref_mut() {
                spans.push((
                    PacketSpan {
                        layer: id.layer,
                        resolution: id.r,
                        component: id.c,
                        precinct: id.p,
                        end: pos,
                    },
                    lengths(&segs),
                ));
            }
            tile.packets += 1;
            behind.reach(body, pos - base);
            if pos >= total {
                break;
            }
        }
        Ok(false)
    };
    let joined = match helped {
        false => walk()?,
        true => std::thread::scope(|sc| {
            let (packets, wanted, at, over) = (&packets, wanted.as_ref(), &walked, &over);
            sc.spawn(move || build_ahead(packets, &res, &styles, wanted, at, over, tx));
            let joined = walk();
            over.store(true, Ordering::Relaxed);
            joined
        })?,
    };
    if joined {
        return read_tile_spans(cs, data, tile_index, None, need, true, None);
    }
    tile.bytes_used = pos;
    // A tile read in full has the tables of every precinct, for those who go through them
    // all. A decode asks for code-blocks with data, and its tile has tables only where a
    // packet brought some: a few bytes declaring a vast grid then cost a few bytes' worth.
    if !lazy {
        reserve_precincts(&tile)?;
        for tc in &mut tile.components {
            for r in 0..tc.precincts.len() {
                for p in 0..tc.precincts[r].len() {
                    tc.build(r, p);
                }
            }
        }
    }
    Ok(tile)
}

const SPLIT: usize = 1 << 20;

fn by_precinct(
    mut tile: Tile,
    packets: &[PacketId],
    lens: &[usize],
    need: &[Vec<Vec<bool>>],
    body: &[u8],
    src: Option<&[Range<usize>]>,
    (sop, eph): (bool, bool),
) -> Option<Tile> {
    let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut at = 0usize;
    for (id, &len) in packets.iter().zip(lens) {
        let (r, p) = (id.r as usize, id.p as usize);
        match need[id.c].get(r).and_then(|v| v.get(p)) {
            Some(false) => {}
            Some(true) => groups
                .entry((id.c, r, p))
                .or_default()
                .push((id.layer, at, len)),
            None => return None,
        }
        at += len;
        tile.packets += 1;
        if at >= body.len() {
            break;
        }
    }
    tile.bytes_used = at;
    let styles: Vec<(BlockStyle, u32)> = tile
        .components
        .iter()
        .map(|tc| (tc.coding.block_style, tc.coding.bypass_start()))
        .collect();
    let built = AtomicU64::new(0);
    let mut slots = Vec::with_capacity(groups.len());
    for (c, tc) in tile.components.iter_mut().enumerate() {
        let TileComponent {
            resolutions,
            precincts,
            ..
        } = tc;
        for (r, row) in precincts.iter_mut().enumerate() {
            for (p, prec) in row.iter_mut().enumerate() {
                if let Some(g) = groups.remove(&(c, r, p)) {
                    slots.push((prec, (&resolutions[r], p as u32), styles[c], g));
                }
            }
        }
    }
    let read = |prec: &mut Precinct,
                at: (&Resolution, u32),
                style: (BlockStyle, u32),
                (layer, start, len): (u16, usize, usize),
                segs: &mut Vec<Seg>| {
        let mut pos = start;
        if sop && body.get(pos..pos + 2) == Some(&[0xFF, 0x91]) {
            pos += 6;
        }
        let mut bits = BitReader::new(body, pos);
        precinct_header(prec, at, style, layer, &mut bits, segs, &built, None)?;
        pos = bits.align()?;
        if eph && body.get(pos..pos + 2) == Some(&[0xFF, markers::EPH as u8]) {
            pos += 2;
        }
        let used = precinct_body(prec, segs, body, src, (pos, false))?;
        source::release(body, std::iter::once(start..start + len));
        Ok::<_, Error>(pos + used == start + len)
    };
    // In the order of the file, so that a mapped one lets go of each stretch of it as the
    // packets there have been read, where the code-blocks only note where their bytes are.
    slots.sort_by_key(|(_, _, _, g)| g.first().map(|&(_, start, _)| start));
    let packets = || slots.iter().flat_map(|(_, _, _, g)| g.iter());
    source::retain(body, packets().map(|&(_, start, len)| start..start + len));
    type Packets = Vec<(u16, usize, usize)>;
    type Slot<'p> = (
        &'p mut Precinct,
        (&'p Resolution, u32),
        (BlockStyle, u32),
        Packets,
    );
    let whole = |(prec, at, style, g): &mut Slot| {
        let mut segs = Vec::new();
        g.iter()
            .all(|&packet| read(prec, *at, *style, packet, &mut segs).unwrap_or(false))
    };
    // A tile read as a job of a pool stays on its thread; see `sched`.
    let ok = groups.is_empty()
        && match crate::sched::inside() {
            true => slots.iter_mut().all(whole),
            false => slots.par_iter_mut().all(whole),
        };
    ok.then_some(tile)
}

fn ppm_headers(cs: &Codestream, data: &[u8], tile_index: u32) -> Result<Vec<u8>> {
    let mut sorted = cs.ppm.clone();
    sorted.sort_by_key(|(z, _)| *z);
    let all: Vec<u8> = sorted
        .iter()
        .flat_map(|(_, r)| data[r.clone()].iter().copied())
        .collect();
    let mut pos = 0usize;
    let mut out = Vec::new();
    for part in &cs.tile_parts {
        let n = all.get(pos..pos + 4).ok_or(Error::Truncated {
            what: "PPM",
            offset: pos,
        })?;
        let n = u32::from_be_bytes([n[0], n[1], n[2], n[3]]) as usize;
        pos += 4;
        let chunk = all.get(pos..pos + n).ok_or(Error::Truncated {
            what: "PPM",
            offset: pos,
        })?;
        if part.tile as u32 == tile_index {
            out.extend_from_slice(chunk);
        }
        pos += n;
    }
    Ok(out)
}

/// Segment lengths of one packet header: band, block and (segment, passes, bytes).
pub type Lengths = Vec<(usize, usize, Vec<(usize, u32, usize)>)>;

#[derive(Debug, Clone, Copy)]
struct Seg {
    band: usize,
    block: usize,
    index: usize,
    passes: u32,
    len: usize,
}

fn lengths(segs: &[Seg]) -> Lengths {
    let mut out: Lengths = Vec::new();
    for s in segs {
        match out.last_mut() {
            Some((b, k, v)) if (*b, *k) == (s.band, s.block) => v.push((s.index, s.passes, s.len)),
            _ => out.push((s.band, s.block, vec![(s.index, s.passes, s.len)])),
        }
    }
    out
}

fn read_header(
    tile: &mut Tile,
    id: &PacketId,
    bits: &mut BitReader,
    out: &mut Vec<Seg>,
    built: &AtomicU64,
    ahead: Option<&mut Ahead>,
) -> Result<()> {
    out.clear();
    let TileComponent {
        coding,
        resolutions,
        precincts,
        ..
    } = &mut tile.components[id.c];
    let style = (coding.block_style, coding.bypass_start());
    let prec = precincts
        .get_mut(id.r as usize)
        .and_then(|v| v.get_mut(id.p as usize));
    match (prec, resolutions.get(id.r as usize)) {
        (Some(prec), Some(res)) => {
            precinct_header(prec, (res, id.p), style, id.layer, bits, out, built, ahead)
        }
        _ => Ok(()),
    }
}

/// Builds the tables of a precinct for the first packet that brings it anything, if the
/// code-blocks of all the precincts built so far, `built`, fit in memory.
fn open(
    prec: &mut Precinct,
    (res, p): (&Resolution, u32),
    style: BlockStyle,
    built: &AtomicU64,
    ahead: Option<&mut Ahead>,
) -> Result<()> {
    if !prec.bands.is_empty() {
        return Ok(());
    }
    let blocks = precinct_blocks(res, p);
    let before = built.fetch_add(blocks, Ordering::Relaxed);
    // Asked each time the count doubles, not for every precinct. A block with its tag tree
    // leaves takes about twice its own size.
    if (before + blocks).leading_zeros() < before.leading_zeros() {
        let each = 2 * size_of::<CodeBlock>() as u64 + 48;
        crate::reserve_later((before + blocks).saturating_mul(each))?;
    }
    *prec = match ahead.and_then(Ahead::take) {
        Some(built) => built,
        None => build_precinct(res, p, style),
    };
    Ok(())
}

/// Packets a tile has at least for its tables to be built ahead of its header walk.
const AHEAD_FROM: usize = 2048;

/// Packets the tables built ahead go beyond the walk, at most, and code-blocks a precinct
/// built ahead has, at most: what the walk may never open costs little.
const AHEAD: usize = 512;
const AHEAD_BLOCKS: u64 = 64;

/// Precincts built ahead of the header walk, each with the packet that first brings it,
/// in packet order.
struct Ahead {
    rx: std::sync::mpsc::Receiver<Vec<(usize, Precinct)>>,
    held: std::collections::VecDeque<(usize, Precinct)>,
    /// The packet the walk is reading.
    k: usize,
}

impl Ahead {
    /// The precinct built for the packet being read, if one was; those built for packets
    /// before it, whose precincts they did not open, go.
    fn take(&mut self) -> Option<Precinct> {
        loop {
            while let Some(&(k, _)) = self.held.front() {
                if k > self.k {
                    return None;
                }
                let (k, p) = self.held.pop_front().expect("a front");
                if k == self.k {
                    return Some(p);
                }
            }
            self.held.extend(self.rx.try_recv().ok()?);
        }
    }
}

/// Builds the tables of the precincts of `packets` in the order of their first packets, a
/// stretch ahead of the packet the walk is at, `at`, until the walk is `over`.
fn build_ahead(
    packets: &[PacketId],
    res: &[Vec<Resolution>],
    styles: &[BlockStyle],
    wanted: Option<&Vec<Vec<Vec<bool>>>>,
    at: &AtomicUsize,
    over: &AtomicBool,
    tx: std::sync::mpsc::Sender<Vec<(usize, Precinct)>>,
) {
    let mut seen: Vec<Vec<Vec<bool>>> = res
        .iter()
        .map(|r| {
            r.iter()
                .map(|r| vec![false; r.precinct_count() as usize])
                .collect()
        })
        .collect();
    let mut chunk = Vec::new();
    'packets: for (k, id) in packets.iter().enumerate() {
        let (c, r, p) = (id.c, id.r as usize, id.p as usize);
        let Some(s) = seen
            .get_mut(c)
            .and_then(|v| v.get_mut(r))
            .and_then(|v| v.get_mut(p))
        else {
            continue;
        };
        let unwanted = wanted.is_some_and(|w| w[c].get(r).and_then(|v| v.get(p)) == Some(&false));
        if std::mem::replace(s, true) || unwanted {
            continue;
        }
        loop {
            if over.load(Ordering::Relaxed) {
                return;
            }
            let walk = at.load(Ordering::Relaxed);
            if k <= walk {
                continue 'packets;
            }
            if k < walk + AHEAD {
                break;
            }
            if !chunk.is_empty() && tx.send(std::mem::take(&mut chunk)).is_err() {
                return;
            }
            std::thread::yield_now();
        }
        if precinct_blocks(&res[c][r], p as u32) > AHEAD_BLOCKS {
            continue;
        }
        chunk.push((k, build_precinct(&res[c][r], p as u32, styles[c])));
        if chunk.len() == 16 && tx.send(std::mem::take(&mut chunk)).is_err() {
            return;
        }
    }
    let _ = tx.send(chunk);
}

/// Reads the header of a packet of `prec`, precinct `at.1` of resolution `at.0`. An empty
/// packet leaves the precinct as it is: one that no packet brings anything has no tables.
#[allow(clippy::too_many_arguments)]
fn precinct_header(
    prec: &mut Precinct,
    at: (&Resolution, u32),
    (style, first): (BlockStyle, u32),
    layer: u16,
    bits: &mut BitReader,
    out: &mut Vec<Seg>,
    built: &AtomicU64,
    ahead: Option<&mut Ahead>,
) -> Result<()> {
    out.clear();
    if !bits.bit()? {
        return Ok(());
    }
    open(prec, at, style, built, ahead)?;
    for (bi, band) in prec.bands.iter_mut().enumerate() {
        let (mut x, mut y) = (0, 0);
        for k in 0..band.blocks.len() {
            let at = (x, y);
            x += 1;
            if x == band.blocks_wide {
                (x, y) = (0, y + 1);
            }
            let (x, y) = at;
            let included = if band.blocks[k].included {
                bits.bit()?
            } else {
                band.trees.decode(0, bits, x, y, layer as u32 + 1)?
            };
            if !included {
                continue;
            }
            if !band.blocks[k].included {
                if !band.trees.decode(1, bits, x, y, 64)? {
                    return Err(Error::invalid(
                        "packet header",
                        "zero bit-plane count runs past 64",
                    ));
                }
                band.blocks[k].zero_bitplanes = band.trees.value(1, x, y);
                band.blocks[k].included = true;
            }
            let new_passes = read_passes(bits)?;
            let block = &mut band.blocks[k];
            while bits.bit()? {
                block.lblock += 1;
                if block.lblock > 32 {
                    return Err(Error::invalid("packet header", "Lblock exceeds 32"));
                }
            }
            let ht = match block.ht {
                Some(ht) => ht,
                None => block.lblock > 3 && !bits.clone().bit()?,
            };
            let width = |n: u32| block.lblock + (31 - n.leading_zeros());
            let from = out.len();
            let mut seg = |index: usize, passes: u32, len: usize| {
                out.push(Seg {
                    band: bi,
                    block: k,
                    index,
                    passes,
                    len,
                })
            };
            let mut remaining = new_passes;
            let mut passes = block.passes;
            if ht && !block.coded {
                let last = passes + remaining - 1;
                let cleanup = last - last % 3;
                let n = if cleanup < passes
                    || bits.clone().bits(width(remaining)).is_ok_and(|v| v == 0)
                {
                    remaining
                } else {
                    cleanup + 1 - passes
                };
                let len = bits.bits(width(n))? as usize;
                passes += n;
                remaining -= n;
                seg(2 * ((passes - 1) as usize / 3), n, len);
            }
            while remaining > 0 {
                if ht {
                    let k = passes % 3;
                    let n = remaining.min(if k == 0 { 1 } else { 3 - k });
                    let len = bits.bits(width(n))? as usize;
                    seg(2 * (passes as usize / 3) + usize::from(k != 0), n, len);
                    passes += n;
                    remaining -= n;
                    continue;
                }
                let seg_index = segment_index_from(style, first, passes);
                let start_of_seg = segment_start(style, first, seg_index);
                let cap = segment_capacity(style, first, seg_index);
                let room = cap.saturating_sub(passes - start_of_seg);
                let n = remaining.min(room.max(1));
                let len = bits.bits(width(n))? as usize;
                seg(seg_index, n, len);
                passes += n;
                remaining -= n;
            }
            block.passes = passes;
            if out[from..].iter().any(|s| s.len > 0) {
                block.ht.get_or_insert(ht);
                block.coded = true;
            }
        }
    }
    Ok(())
}

fn segment_start(style: BlockStyle, first: u32, index: usize) -> u32 {
    if style.terminate_all() {
        index as u32
    } else if style.bypass() {
        if index == 0 {
            0
        } else {
            first + 3 * ((index as u32 - 1) / 2) + if index.is_multiple_of(2) { 2 } else { 0 }
        }
    } else {
        0
    }
}

pub(crate) fn segment_index_from(style: BlockStyle, first: u32, passes: u32) -> usize {
    if style.terminate_all() {
        passes as usize
    } else if style.bypass() {
        if passes < first {
            0
        } else {
            let k = passes - first;
            1 + 2 * (k / 3) as usize + usize::from(k % 3 == 2)
        }
    } else {
        0
    }
}

/// Adds to `out` the bytes `at` of the tile body made of `parts` of the file, as a piece of
/// segment `seg` that brings `passes` coding passes.
fn locate(
    parts: &[Range<usize>],
    seg: usize,
    passes: u32,
    mut at: Range<usize>,
    out: &mut Few<Span, 1>,
) {
    let seg = seg as u16;
    // The passes go with the first run; a piece with no bytes still brings them.
    let mut passes = Some(passes as u16);
    let mut put = |r: Range<usize>| {
        let len = r.len().min(u32::MAX as usize) as u32;
        let passes = passes.take().unwrap_or(0);
        // A run that carries on where the last one of the segment ended is one with it.
        let joined = out.last_mut().and_then(|s| {
            let on = s.seg == seg && s.range().end == r.start;
            let sums = s.len.checked_add(len).zip(s.passes.checked_add(passes));
            sums.filter(|_| on).map(|sums| (s.len, s.passes) = sums)
        });
        if joined.is_none() {
            out.push(Span {
                at: r.start,
                len,
                seg,
                passes,
            });
        }
    };
    let mut base = 0;
    let mut any = false;
    for p in parts {
        let len = p.len();
        if at.start < base + len && !at.is_empty() {
            let end = at.end.min(base + len);
            put(p.start + at.start - base..p.start + end - base);
            at.start = end;
            any = true;
        }
        base += len;
    }
    if !any {
        put(0..0);
    }
}

fn read_body(
    tile: &mut Tile,
    id: &PacketId,
    segs: &[Seg],
    body: &[u8],
    src: Option<&[Range<usize>]>,
    (pos, skip): (usize, bool),
) -> Result<usize> {
    match tile.components[id.c]
        .precincts
        .get_mut(id.r as usize)
        .and_then(|v| v.get_mut(id.p as usize))
    {
        Some(prec) => precinct_body(prec, segs, body, src, (pos, skip)),
        None => Ok(0),
    }
}

fn precinct_body(
    prec: &mut Precinct,
    segs: &[Seg],
    body: &[u8],
    src: Option<&[Range<usize>]>,
    (pos, skip): (usize, bool),
) -> Result<usize> {
    let mut used = 0usize;
    for s in segs {
        let (seg_index, n, len) = (s.index, s.passes, s.len);
        let start = (pos + used).min(body.len());
        let chunk = &body[start..(pos + used + len).min(body.len())];
        if skip && chunk.len() == len {
            used += len;
            continue;
        }
        let block = &mut prec.bands[s.band].blocks[s.block];
        match src {
            Some(parts) => {
                let at = start..start + chunk.len();
                locate(parts, seg_index, n, at, &mut block.spans)
            }
            None => {
                block.segments.grow(seg_index + 1);
                let seg = &mut block.segments[seg_index];
                seg.passes += n;
                seg.data.extend_from_slice(chunk);
            }
        }
        if chunk.len() < len {
            return Err(Error::Truncated {
                what: "packet body",
                offset: start + chunk.len(),
            });
        }
        used += len;
    }
    Ok(used)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{self, Options};

    #[test]
    fn tables_built_ahead_decode_as_built_in_turn() {
        let (w, h) = (512u32, 384u32);
        let image = crate::decode::Image {
            components: vec![crate::decode::Component {
                width: w,
                height: h,
                precision: 8,
                signed: false,
                data: (0..w * h)
                    .map(|i| ((i % w) ^ (i / w * 7) ^ (i >> 5)) as i32 & 255)
                    .collect(),
            }],
        };
        let opts = Options {
            precincts: vec![(4, 4)],
            layers: vec![
                encode::Layer::Fraction(0.2),
                encode::Layer::Fraction(0.5),
                encode::Layer::All,
            ],
            ..Options::default()
        };
        let file = encode::encode(&image, &opts).unwrap();
        let doc = crate::Document::parse(&file).unwrap();
        let tile = read_tile(&doc.codestream, &file, 0).unwrap();
        assert!(tile.packets >= AHEAD_FROM, "{} packets", tile.packets);
        let one = crate::with_threads(crate::Threads::Serial, || doc.decode(&file).unwrap());
        let four = crate::with_threads(crate::Threads::Count(4), || doc.decode(&file).unwrap());
        assert!(one == four);
    }

    #[test]
    fn an_ht_block_keeps_the_fewest_passes_that_reach_the_plane() {
        // Segments as (passes, bytes), the block's bit-planes, the lowest plane that must be
        // reached, and the passes left.
        type Case = (&'static [(u32, usize)], u32, u32, u32);
        let cases: [Case; 8] = [
            // One set down to plane 7 and its refinement of plane 6: nothing is fine enough to go.
            (&[(1, 9), (2, 4)], 8, 0, 3),
            (&[(1, 9), (2, 4)], 8, 6, 3),
            // The refinement goes once plane 7 will do.
            (&[(1, 9), (2, 4)], 8, 7, 1),
            (&[(1, 9), (2, 4)], 2, 1, 1),
            (&[(1, 9), (2, 4)], 2, 0, 3),
            // Two sets: the second goes where the first with its refinement reaches as far.
            (&[(1, 9), (2, 4), (1, 9), (2, 4)], 5, 3, 3),
            (&[(1, 9), (2, 4), (1, 9), (2, 4)], 5, 4, 1),
            // A set of no bytes stands for skipped planes and cannot be the last one decoded.
            (&[(1, 0), (2, 0), (1, 9), (2, 4)], 5, 4, 4),
        ];
        for (segments, coded, spare, want) in cases {
            let mut cb = CodeBlock {
                rect: Rect::default(),
                included: true,
                zero_bitplanes: 0,
                lblock: 3,
                passes: segments.iter().map(|s| s.0).sum(),
                ht: Some(true),
                coded: true,
                segments: Few::default(),
                spans: Few::default(),
            };
            for &(passes, bytes) in segments {
                cb.segments.push(Segment {
                    passes,
                    data: vec![0; bytes],
                });
            }
            cb.cut_ht(coded, spare);
            assert_eq!(
                cb.passes, want,
                "{segments:?} of {coded} planes to plane {spare}"
            );
        }
    }

    #[test]
    fn a_code_block_stays_small() {
        // A tile holds one of these for every code-block it has.
        assert!(size_of::<CodeBlock>() <= 80, "{}", size_of::<CodeBlock>());
        let mut few = Few::<u32, 1>::default();
        for i in 0..5 {
            few.push(i);
            assert_eq!(few.to_vec(), (0..=i).collect::<Vec<_>>());
        }
        assert_eq!(few.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
    }

    fn plt_to_plm(cs: &[u8]) -> Vec<u8> {
        let parsed = Codestream::parse(cs).unwrap();
        let p = &parsed.tile_parts[0];
        let (_, r) = &p.plt[0];
        let iplt = &cs[r.clone()];
        let n = iplt.len() as u8;
        let mut out = cs[..p.offset].to_vec();
        out.extend([0xFF, 0x57, 0, 4 + n, 0, n]);
        out.extend_from_slice(iplt);
        let mut tp = cs[p.offset..r.start - 5].to_vec();
        tp.extend_from_slice(&cs[r.end..]);
        let psot = u32::from_be_bytes(tp[6..10].try_into().unwrap());
        if psot != 0 {
            let cut = (r.end - (r.start - 5)) as u32;
            tp[6..10].copy_from_slice(&(psot - cut).to_be_bytes());
        }
        out.extend(tp);
        out
    }

    #[test]
    fn few_keeps_order_in_place_and_on_the_heap() {
        for n in 0..6usize {
            let mut few: Few<usize, 2> = Few::default();
            (0..n).for_each(|i| few.push(i));
            assert_eq!(*few, (0..n).collect::<Vec<_>>()[..], "{n} pushed");
            few.grow(4);
            let want: Vec<usize> = (0..n)
                .chain(std::iter::repeat_n(0, 4usize.saturating_sub(n)))
                .collect();
            assert_eq!(*few, want[..], "{n} grown");
            if let Some(last) = few.last_mut() {
                *last = 9;
            }
            let got: Vec<usize> = few.into_iter().collect();
            assert_eq!(got[..got.len() - 1], want[..want.len() - 1]);
            assert_eq!(got[got.len() - 1], 9);
        }
    }

    #[test]
    fn plm_gives_the_packet_lengths_plt_gives() {
        let v: Vec<i32> = (0..64 * 48).map(|i| (i * 37 + i / 5) % 256).collect();
        let image = crate::api::image_from_samples(64, 48, 1, 8, false, true, &v).unwrap();
        let opts = Options {
            plt: true,
            levels: 2,
            ..Options::default()
        };
        let with_plt = encode::encode(&image, &opts).unwrap();
        let with_plm = plt_to_plm(&with_plt);
        let lengths = |data: &[u8]| {
            let cs = Codestream::parse(data).unwrap();
            let parts: Vec<&TilePart> = cs.tile_parts.iter().collect();
            plt_lengths(&cs, data, &parts)
        };
        let plm = Codestream::parse(&with_plm).unwrap();
        assert!(!plm.plm.is_empty() && plm.tile_parts[0].plt.is_empty());
        assert!(lengths(&with_plt).is_some());
        assert_eq!(lengths(&with_plm), lengths(&with_plt));
        let decode = |d: &[u8]| crate::Document::parse(d).unwrap().decode(d).unwrap();
        assert_eq!(decode(&with_plm), decode(&with_plt));
    }
}
