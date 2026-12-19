//! The encoder's codestream writer: main and tile-part headers, packets in progression order with
//! the code-blocks' bytes borrowed until the last copy, pointer and packed-header marker segments,
//! and the JP2 wrapper.

use super::t2::{self, BandBlocks, BandState};
use super::{Options, Packed, Plan, Quant, Tile, TilePartSplit};
use crate::codestream::{ComponentCoding, PocEntry, Progression, markers};
use crate::decode::Image;
use crate::decode::t2::{OrderComponent, packet_order};
use crate::error::{Error, Result};
use rayon::prelude::*;
use std::io::Write;

/// Bytes of packet headers a PPM or PPT segment holds beside its index byte.
const SEGMENT_DATA: usize = 65532;

/// Appends a marker segment; its length field counts itself.
pub(super) fn segment(out: &mut Vec<u8>, marker: u16, body: &[u8]) {
    out.extend_from_slice(&marker.to_be_bytes());
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
}

/// A component's number as marker segments hold it: a byte below 257 components, else two.
fn component_index(body: &mut Vec<u8>, c: usize, count: usize) {
    if count < 257 {
        body.push(c as u8);
    } else {
        body.extend_from_slice(&(c as u16).to_be_bytes());
    }
}

/// Sqcd and the step sizes after it (T.800 Tables A.28 to A.30).
fn quant_body(body: &mut Vec<u8>, q: &Quant) {
    body.push((q.guard << 5) | q.style);
    for &(eps, mu) in &q.steps {
        if q.style == 0 {
            body.push(eps << 3);
        } else {
            body.extend_from_slice(&(((eps as u16) << 11) | mu).to_be_bytes());
        }
    }
}

/// The SPcod or SPcoc parameters (T.800 Table A.15); with `dfs` the levels byte names the
/// component's Part 2 decomposition instead.
fn coding_body(body: &mut Vec<u8>, cc: &ComponentCoding, defined: bool, dfs: bool) {
    let levels = match cc.decomposition_index {
        Some(i) if dfs => 0x80 | i,
        _ => cc.levels,
    };
    body.extend_from_slice(&[
        levels,
        cc.block_width_exp - 2,
        cc.block_height_exp - 2,
        cc.block_style.0,
        cc.transform,
    ]);
    if cc.sso != 0 {
        body.extend_from_slice(&cc.sso.to_be_bytes());
    }
    if defined {
        body.extend(cc.precincts.iter().map(|&(x, y)| x | (y << 4)));
    }
    if cc.sxcod != 0 {
        body.extend_from_slice(&cc.sxcod.to_be_bytes());
    }
}

fn style_byte(cc: &ComponentCoding, defined: bool) -> u8 {
    u8::from(defined) | u8::from(cc.sxcod != 0) << 5
}

/// A packet length as PLT holds it: seven bits a byte, the top bit set on all but the last (T.800
/// Table A.36).
fn varlen(out: &mut Vec<u8>, v: u32) {
    let groups = (32 - v.leading_zeros()).div_ceil(7).max(1);
    for g in (0..groups).rev() {
        let b = ((v >> (7 * g)) & 0x7F) as u8;
        out.push(if g > 0 { b | 0x80 } else { b });
    }
}

/// Spreads `tokens` over as many PPM or PPT segments as they need, numbered from `z` on.
fn packed_segments(out: &mut Vec<u8>, marker: u16, tokens: &[Vec<u8>], z: &mut u32) -> Result<()> {
    let mut body: Vec<u8> = Vec::new();
    let mut flush = |body: &mut Vec<u8>, z: &mut u32| -> Result<()> {
        if *z > 255 {
            return Err(Error::invalid(
                "encoder options",
                format!(
                    "packed headers need more than 256 {} segments",
                    markers::name(marker)
                ),
            ));
        }
        let mut b = vec![*z as u8];
        b.append(body);
        segment(out, marker, &b);
        *z += 1;
        Ok(())
    };
    for t in tokens {
        if t.len() > SEGMENT_DATA {
            return Err(Error::invalid(
                "encoder options",
                "a packet header is too long for a packed header segment",
            ));
        }
        if body.len() + t.len() > SEGMENT_DATA {
            flush(&mut body, z)?;
        }
        body.extend_from_slice(t);
    }
    if !body.is_empty() {
        flush(&mut body, z)?;
    }
    Ok(())
}

/// Progression order changes (T.800 Table A.32).
fn poc_body(body: &mut Vec<u8>, entries: &[PocEntry], count: usize) {
    for e in entries {
        body.push(e.resolution_start);
        component_index(body, e.component_start as usize, count);
        body.extend_from_slice(&e.layer_end.to_be_bytes());
        body.push(e.resolution_end);
        if count < 257 {
            body.push(if e.component_end >= 256 {
                0
            } else {
                e.component_end as u8
            });
        } else {
            body.extend_from_slice(&e.component_end.to_be_bytes());
        }
        body.push(e.progression as u8);
    }
}

/// A tile-part's packets before they are copied out: the bytes made for it in `own`, the order they
/// and the borrowed block bytes go in, the length of each packet for PLT, and the packet headers
/// apart where they are packed.
struct TilePart<'a> {
    tile: u16,
    part: usize,
    heads: Vec<Vec<u8>>,
    own: Vec<u8>,
    pieces: Vec<Piece<'a>>,
    len: usize,
    lengths: Vec<u32>,
    cuts: Vec<bool>,
}

/// Cut lists of a tile's blocks by component, resolution, precinct, band and block.
type TileCuts = Vec<Vec<Vec<Vec<Vec<Vec<u32>>>>>>;

/// Every tile-part with its header up to SOD.
type Parts<'a> = Vec<(Vec<u8>, TilePart<'a>)>;

/// The codestream's length: main header, tile-parts and EOC.
fn length(head: &[u8], parts: &Parts) -> usize {
    head.len() + parts.iter().map(|(h, p)| h.len() + p.len).sum::<usize>() + 2
}

/// Tile-part bytes in order: a run of the part's own bytes, or block data borrowed from the plan.
enum Piece<'a> {
    Own(usize),
    Body(&'a [u8]),
}

impl<'a> TilePart<'a> {
    fn own(&mut self, bytes: &[u8]) {
        self.own.extend_from_slice(bytes);
        self.len += bytes.len();
        match self.pieces.last_mut() {
            Some(Piece::Own(n)) => *n += bytes.len(),
            _ => self.pieces.push(Piece::Own(bytes.len())),
        }
    }

    fn body(&mut self, bytes: &'a [u8]) {
        self.len += bytes.len();
        self.pieces.push(Piece::Body(bytes));
    }

    fn copy(&self, out: &mut (impl Write + ?Sized)) -> std::io::Result<()> {
        let mut at = 0;
        for p in &self.pieces {
            match *p {
                Piece::Own(n) => {
                    out.write_all(&self.own[at..at + n])?;
                    at += n;
                }
                Piece::Body(b) => out.write_all(b)?,
            }
        }
        Ok(())
    }
}

impl Plan {
    fn cod(
        &self,
        out: &mut Vec<u8>,
        opts: &Options,
        (progression, layers): (Progression, usize),
        cc: &ComponentCoding,
        defined: bool,
    ) {
        let mut body = vec![
            style_byte(cc, defined)
                | (u8::from(opts.sop) << 1)
                | (u8::from(opts.eph) << 2)
                | (u8::from(opts.anchor.0) << 3)
                | (u8::from(opts.anchor.1) << 4),
            progression as u8,
        ];
        body.extend_from_slice(&(layers as u16).to_be_bytes());
        body.push(match &self.part2 {
            Some((_, true)) => 2,
            _ => u8::from(self.mct),
        });
        coding_body(&mut body, cc, defined, false);
        segment(out, markers::COD, &body);
    }

    fn coc(&self, out: &mut Vec<u8>, c: usize, cc: &ComponentCoding, defined: bool, dfs: bool) {
        let mut body = Vec::new();
        component_index(&mut body, c, self.siz.components.len());
        body.push(style_byte(cc, defined));
        coding_body(&mut body, cc, defined, dfs);
        segment(out, markers::COC, &body);
    }

    fn qcc(&self, out: &mut Vec<u8>, c: usize, q: &Quant) {
        let mut body = Vec::new();
        component_index(&mut body, c, self.siz.components.len());
        quant_body(&mut body, q);
        segment(out, markers::QCC, &body);
    }

    fn poc(&self, out: &mut Vec<u8>, entries: &[PocEntry]) {
        let mut body = Vec::new();
        poc_body(&mut body, entries, self.siz.components.len());
        segment(out, markers::POC, &body);
    }

    fn main_header(&self, opts: &Options) -> Vec<u8> {
        let siz = &self.siz;
        let mut out = markers::SOC.to_be_bytes().to_vec();
        let mut body = Vec::new();
        body.extend_from_slice(&siz.rsiz.to_be_bytes());
        for v in [
            siz.width,
            siz.height,
            siz.x0,
            siz.y0,
            siz.tile_width,
            siz.tile_height,
            siz.tile_x0,
            siz.tile_y0,
        ] {
            body.extend_from_slice(&v.to_be_bytes());
        }
        body.extend_from_slice(&(siz.components.len() as u16).to_be_bytes());
        for c in &siz.components {
            body.extend_from_slice(&[(c.precision - 1) | ((c.signed as u8) << 7), c.dx, c.dy]);
        }
        segment(&mut out, markers::SIZ, &body);
        if siz.rsiz & 0x4000 != 0 {
            let mut body = 0x0002_0000u32.to_be_bytes().to_vec();
            body.extend_from_slice(&self.ht_capabilities(opts).to_be_bytes());
            segment(&mut out, markers::CAP, &body);
        }
        let (cc, defined) = &self.main_cod;
        self.cod(
            &mut out,
            opts,
            (opts.progression, opts.layers.len()),
            cc,
            *defined,
        );
        for (c, mc) in self.main_comp.iter().enumerate() {
            if mc != &self.main_cod || mc.0.decomposition_index.is_some() {
                self.coc(&mut out, c, &mc.0, mc.1, true);
            }
        }
        let mut body = Vec::new();
        quant_body(&mut body, &self.main_quant[0]);
        segment(&mut out, markers::QCD, &body);
        for (c, q) in self.main_quant.iter().enumerate().skip(1) {
            if *q != self.main_quant[0] {
                self.qcc(&mut out, c, q);
            }
        }
        for (c, &shift) in self.roi.iter().enumerate() {
            if shift > 0 {
                let mut body = Vec::new();
                component_index(&mut body, c, self.siz.components.len());
                body.extend_from_slice(&[0, shift]);
                segment(&mut out, markers::RGN, &body);
            }
        }
        if !opts.poc.is_empty() {
            self.poc(&mut out, &opts.poc);
        }
        if let Some((segments, _)) = &self.part2 {
            out.extend_from_slice(segments);
        }

        if let Some(text) = &opts.comment {
            let mut body = vec![0, 1];
            // A segment's length is 16 bits and counts itself and Rcom.
            body.extend(text.bytes().take(65531));
            segment(&mut out, markers::COM, &body);
        }
        out
    }

    /// Ccap15 of the CAP marker segment (T.814 A.3): the sets of T.814 clause 8 the codestream
    /// belongs to, and in its low bits the bound on magnitudes.
    pub(super) fn ht_capabilities(&self, opts: &Options) -> u16 {
        let mut ccap = 0u16;
        let mut bound = 0u32;
        for tile in &self.tiles {
            for (c, tc) in tile.components.iter().enumerate() {
                if !tc.coding.block_style.ht() {
                    ccap |= 0x8000;
                    continue;
                }
                let irv = tc.coding.transform == 0;
                if irv {
                    ccap |= 0x0020;
                }
                let levels = tc.resolutions.len() as u32 - 1;
                let derived = tc.quant.steps.len() == 1;
                for b in 0..3 * levels as usize + 1 {
                    let n = levels - (b as u32).saturating_sub(1) / 3;
                    let eps = if derived {
                        (tc.quant.steps[0].0 as u32 + n).saturating_sub(levels)
                    } else {
                        tc.quant.steps.get(b).map_or(0, |s| s.0 as u32)
                    };
                    let mb = (tc.quant.guard as u32 + eps + self.roi[c] as u32).saturating_sub(1);
                    bound = bound.max(if irv && mb <= 31 {
                        (mb + 1).saturating_sub(n)
                    } else {
                        mb
                    });
                }
            }
        }
        if self.roi.iter().any(|&r| r > 0) {
            ccap |= 0x1000;
        }
        if opts.packed == Some(Packed::Tile)
            || self
                .tiles
                .iter()
                .any(|t| !self.tile_header(t, opts).is_empty())
        {
            ccap |= 0x0800;
        }
        let p = match bound {
            0..=8 => 0,
            9..=27 => bound - 8,
            28..=71 => 19 + (bound - 27).div_ceil(4),
            _ => 31,
        };
        let p = p as u16;
        ccap | p
    }

    /// The marker segments of a tile's first tile-part: what differs from the main header.
    fn tile_header(&self, tile: &Tile, opts: &Options) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(cod) = &tile.cod {
            let layers = tile.layers.min(opts.layers.len());
            self.cod(
                &mut out,
                opts,
                (tile.progression, layers),
                &cod.coding,
                cod.defined,
            );
        }
        for (c, tc) in tile.components.iter().enumerate() {
            let derived = match &tile.cod {
                Some(cod) => (&cod.coding, cod.defined),
                None => (&self.main_comp[c].0, self.main_comp[c].1),
            };
            if self.detail {
                let cc = ComponentCoding {
                    decomposition_index: Some(1),
                    ..tc.coding.clone()
                };
                self.coc(&mut out, c, &cc, tc.defined, true);
            } else if (&tc.coding, tc.defined) != derived {
                self.coc(&mut out, c, &tc.coding, tc.defined, false);
            }
        }
        if let Some(cod) = &tile.cod {
            let mut body = Vec::new();
            quant_body(&mut body, &cod.quant);
            segment(&mut out, markers::QCD, &body);
        }
        for (c, tc) in tile.components.iter().enumerate() {
            let derived = tile
                .cod
                .as_ref()
                .map_or(&self.main_quant[c], |cod| &cod.quant);
            if &tc.quant != derived {
                self.qcc(&mut out, c, &tc.quant);
            }
        }
        if let Some(poc) = &tile.poc {
            self.poc(&mut out, poc);
        }
        out
    }

    /// The packets of a tile in order, cut into tile-parts where the options ask. The headers of a
    /// precinct's packets depend on one another, those of different precincts do not: each
    /// precinct's are made on a thread of its own.
    fn tile_parts<'a>(
        &'a self,
        index: u16,
        tile: &'a Tile,
        opts: &Options,
    ) -> Result<Vec<TilePart<'a>>> {
        let all = opts.layers.len();
        let layers = tile.layers.min(all);
        // A tile of fewer layers keeps the image's first ones and ends on its last.
        let remap = |cuts: &[u32]| -> Vec<u32> {
            let mut v = cuts[..layers - 1].to_vec();
            v.push(cuts[all - 1]);
            v
        };
        let remapped: TileCuts = if layers < all {
            tile.components
                .iter()
                .map(|tc| {
                    tc.precincts
                        .iter()
                        .map(|res| {
                            res.iter()
                                .map(|prec| {
                                    prec.iter()
                                        .map(|pb| {
                                            pb.blocks.iter().map(|b| remap(&b.cuts)).collect()
                                        })
                                        .collect()
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let comps: Vec<OrderComponent> = tile
            .components
            .iter()
            .map(|tc| OrderComponent {
                resolutions: &tc.resolutions,
                dx: tc.dx,
                dy: tc.dy,
            })
            .collect();
        let max_r = tile
            .components
            .iter()
            .map(|tc| tc.coding.levels as u32 + 1)
            .max()
            .unwrap_or(1);
        let poc = tile
            .poc
            .as_deref()
            .or((!opts.poc.is_empty()).then_some(opts.poc.as_slice()));
        let entries: Vec<_> = match poc {
            Some(p) => p
                .iter()
                .map(|e| {
                    (
                        e.progression,
                        e.resolution_start as u32,
                        e.resolution_end as u32,
                        e.component_start as usize,
                        (e.component_end as usize).min(comps.len()),
                        e.layer_end.min(layers as u16),
                    )
                })
                .collect(),
            None => vec![(
                tile.progression,
                0,
                max_r,
                0,
                tile.components.len(),
                layers as u16,
            )],
        };
        let total: usize = tile
            .components
            .iter()
            .map(|tc| {
                tc.resolutions
                    .iter()
                    .map(|r| r.precinct_count() as usize)
                    .sum::<usize>()
            })
            .sum::<usize>()
            * layers;
        let made = || {
            let order = packet_order(tile.rect, &comps, &entries, usize::MAX);
            if order.len() != total {
                return Err(Error::invalid(
                    "encoder options",
                    format!(
                        "the progression changes of tile {index} cover {} of its {total} packets",
                        order.len()
                    ),
                ));
            }
            Ok(order)
        };
        let order = made()?;
        let bands: Vec<Vec<Vec<Vec<BandBlocks>>>> = tile
            .components
            .iter()
            .enumerate()
            .map(|(c, tc)| {
                let ht = tc.coding.block_style.ht();
                tc.precincts
                    .iter()
                    .enumerate()
                    .map(|(r, res)| {
                        res.iter()
                            .enumerate()
                            .map(|(p, prec)| {
                                prec.iter()
                                    .enumerate()
                                    .map(|(k, pb)| BandBlocks {
                                        wide: pb.wide,
                                        high: pb.high,
                                        blocks: pb
                                            .blocks
                                            .iter()
                                            .enumerate()
                                            .map(|(i, b)| {
                                                let z = if ht { t2::ht_set(&b.cuts) } else { 0 };
                                                let cuts = match remapped.is_empty() {
                                                    true => b.cuts.as_slice(),
                                                    false => remapped[c][r][p][k][i].as_slice(),
                                                };
                                                (&b.coded, b.zero + z, cuts)
                                            })
                                            .collect(),
                                    })
                                    .collect()
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        // A precinct's packets depend on each other alone, layer after layer: every
        // precinct's are made on all threads, and taken below in the order they are written.
        let precincts: Vec<(usize, usize, usize)> = bands
            .iter()
            .enumerate()
            .flat_map(|(c, res)| {
                let of = move |(r, p): (usize, &Vec<Vec<BandBlocks>>)| {
                    (0..p.len()).map(move |p| (c, r, p))
                };
                res.iter().enumerate().flat_map(of)
            })
            .collect();
        type Packet<'a> = (Vec<u8>, Vec<&'a [u8]>);
        let made: Vec<Vec<Packet>> = precincts
            .par_iter()
            .map(|&(c, r, p)| {
                let bands = &bands[c][r][p];
                let mut states: Vec<BandState> = bands.iter().map(BandState::new).collect();
                let coding = &tile.components[c].coding;
                let packet = |layer: usize| {
                    let (mut head, mut body) = (Vec::new(), Vec::new());
                    t2::packet(
                        layer,
                        bands,
                        &mut states,
                        coding,
                        opts.eph,
                        &mut head,
                        &mut body,
                    );
                    (head, body)
                };
                (0..layers).map(packet).collect()
            })
            .collect();
        // Where each precinct's packets are in `made`.
        let mut at: Vec<Vec<Vec<usize>>> = bands
            .iter()
            .map(|res| res.iter().map(|p| vec![usize::MAX; p.len()]).collect())
            .collect();
        for (k, &(c, r, p)) in precincts.iter().enumerate() {
            at[c][r][p] = k;
        }
        let mut made: Vec<Vec<Option<Packet>>> = made
            .into_iter()
            .map(|p| p.into_iter().map(Some).collect())
            .collect();
        let mut parts: Vec<TilePart> = Vec::new();
        let mut key = None;
        let new_part = |n: usize| TilePart {
            tile: index,
            part: n,
            heads: Vec::new(),
            own: Vec::new(),
            pieces: Vec::new(),
            len: 0,
            lengths: Vec::new(),
            cuts: Vec::new(),
        };
        let mut group = None;
        let mut entry = 0usize;
        let mut seen_in_entry = 0usize;
        let entry_sizes: Vec<usize> = if entries.len() == 1 {
            vec![usize::MAX]
        } else {
            entries
                .iter()
                .scan(
                    std::collections::HashSet::new(),
                    |seen, &(p, rs, re, cs, ce, le)| {
                        let n =
                            packet_order(tile.rect, &comps, &[(p, rs, re, cs, ce, le)], usize::MAX)
                                .into_iter()
                                .filter(|id| seen.insert((id.layer, id.r, id.c, id.p)))
                                .count();
                        Some(n)
                    },
                )
                .collect()
        };
        for (seq, id) in order.iter().enumerate() {
            while seen_in_entry >= entry_sizes[entry] {
                entry += 1;
                seen_in_entry = 0;
            }
            seen_in_entry += 1;
            let k = match opts.tile_parts {
                None => (0, 0),
                Some(TilePartSplit::Resolution) => (entry, id.r as usize),
                Some(TilePartSplit::Layer) => (entry, id.layer as usize),
                Some(TilePartSplit::Component) => (entry, id.c),
            };
            let at = at[id.c][id.r as usize][id.p as usize];
            let (head, body) = made[at][id.layer as usize]
                .take()
                .expect("a packet is written once");
            let size = if opts.sop { 6 } else { 0 }
                + if opts.packed.is_some() { 0 } else { head.len() }
                + body.iter().map(|b| b.len()).sum::<usize>();
            let full = opts.tile_part_bytes.is_some_and(|m| {
                parts
                    .last()
                    .is_some_and(|p| p.len > 0 && p.len + size > m as usize)
            });
            if key != Some(k) || full {
                key = Some(k);
                parts.push(new_part(parts.len()));
                group = None;
            }
            let part = parts.last_mut().expect("part started");
            let g = match opts.plt_split {
                None => None,
                Some(TilePartSplit::Resolution) => Some(id.r as usize),
                Some(TilePartSplit::Layer) => Some(id.layer as usize),
                Some(TilePartSplit::Component) => Some(id.c),
            };
            part.cuts.push(group.is_some() && group != g);
            group = g;
            let start = part.len;
            if opts.sop {
                part.own(&[0xFF, 0x91, 0x00, 0x04]);
                part.own(&((seq % 65536) as u16).to_be_bytes());
            }
            if opts.packed.is_some() {
                part.heads.push(head);
            } else {
                part.own(&head);
            }
            for b in body {
                part.body(b);
            }
            part.lengths.push((part.len - start) as u32);
        }
        if parts.is_empty() {
            parts.push(new_part(0));
        }
        Ok(parts)
    }

    pub(crate) fn write(&self, opts: &Options) -> Result<Vec<u8>> {
        let (head, parts) = self.emit(opts)?;
        let mut out = vec![0u8; length(&head, &parts)];
        // A codestream is megabytes of fresh memory: every piece gets its place, and the
        // places are filled on all threads.
        let mut rest = &mut out[..];
        let mut room = |n: usize| {
            let (at, after) = std::mem::take(&mut rest).split_at_mut(n);
            rest = after;
            at
        };
        let end = markers::EOC.to_be_bytes();
        let mut pieces: Vec<(&mut [u8], &[u8])> = vec![(room(head.len()), &head[..])];
        for (h, p) in &parts {
            pieces.push((room(h.len()), h));
            let mut at = 0;
            for piece in &p.pieces {
                match *piece {
                    Piece::Own(n) => {
                        pieces.push((room(n), &p.own[at..at + n]));
                        at += n;
                    }
                    Piece::Body(b) => pieces.push((room(b.len()), b)),
                }
            }
        }
        pieces.push((room(end.len()), &end));
        pieces
            .into_par_iter()
            .with_min_len(64)
            .for_each(|(to, from)| to.copy_from_slice(from));
        Ok(out)
    }

    /// Writes the codestream to `out`, after `start` is given its length.
    pub(crate) fn write_to<W: Write + ?Sized>(
        &self,
        opts: &Options,
        out: &mut W,
        start: impl FnOnce(usize, &mut W) -> std::io::Result<()>,
    ) -> Result<()> {
        let (head, parts) = self.emit(opts)?;
        start(length(&head, &parts), out)?;
        out.write_all(&head)?;
        for (h, p) in &parts {
            out.write_all(h)?;
            p.copy(out)?;
        }
        out.write_all(&markers::EOC.to_be_bytes())?;
        Ok(())
    }

    /// Codestream length without copying packet bodies.
    pub(crate) fn size(&self, opts: &Options) -> Result<usize> {
        let (head, parts) = self.emit(opts)?;
        Ok(length(&head, &parts))
    }

    /// Main header, then each tile-part's header up to SOD with the tile-part.
    fn emit(&self, opts: &Options) -> Result<(Vec<u8>, Parts<'_>)> {
        let tiles: Vec<Vec<TilePart>> = self
            .tiles
            .par_iter()
            .enumerate()
            .map(|(t, tile)| self.tile_parts(t as u16, tile, opts))
            .collect::<Result<_>>()?;
        let mut all: Vec<TilePart> = Vec::new();
        for (t, parts) in tiles.into_iter().enumerate() {
            if parts.len() > 255 {
                return Err(Error::invalid(
                    "encoder options",
                    format!("tile {t} would need {} tile-parts", parts.len()),
                ));
            }
            all.extend(parts);
        }
        let mut counts = vec![0u8; self.tiles.len()];
        for p in &all {
            counts[p.tile as usize] += 1;
        }
        if opts.rsiz == 1 || opts.interleave {
            all.sort_by_key(|p| (p.part, p.tile));
        }
        let mut chunks: Vec<(Vec<u8>, Vec<u8>, TilePart)> = Vec::new();
        let index = opts
            .tlm_style
            .index
            .unwrap_or(if self.tiles.len() > 255 { 2 } else { 1 });
        let long = opts.tlm_style.length != Some(2);
        let mut ppm = Vec::new();
        let mut ppt_z = vec![0u32; self.tiles.len()];
        for part in all {
            let mut header = Vec::new();
            let (number, count) = (part.part as u8, counts[part.tile as usize]);
            if number == 0 {
                header = self.tile_header(&self.tiles[part.tile as usize], opts);
            }
            match opts.packed {
                Some(Packed::Main) => {
                    let n: usize = part.heads.iter().map(Vec::len).sum();
                    let mut first = (n as u32).to_be_bytes().to_vec();
                    let mut heads = part.heads.iter();
                    if let Some(h) = heads.next() {
                        first.extend_from_slice(h);
                    }
                    ppm.push(first);
                    ppm.extend(heads.cloned());
                }
                Some(Packed::Tile) => {
                    packed_segments(
                        &mut header,
                        markers::PPT,
                        &part.heads,
                        &mut ppt_z[part.tile as usize],
                    )?;
                }
                None => {}
            }
            if opts.plt {
                let mut body = vec![0u8];
                let mut entry = Vec::new();
                for (&l, &cut) in part.lengths.iter().zip(&part.cuts) {
                    entry.clear();
                    varlen(&mut entry, l);
                    if body.len() > 1 && (cut || body.len() - 1 + entry.len() > 65000) {
                        segment(&mut header, markers::PLT, &body);
                        body = vec![body[0].wrapping_add(1)];
                    }
                    body.extend_from_slice(&entry);
                }
                if body.len() > 1 {
                    segment(&mut header, markers::PLT, &body);
                }
            }
            header.extend_from_slice(&markers::SOD.to_be_bytes());
            let psot = 12 + header.len() + part.len;
            if psot > u32::MAX as usize {
                return Err(Error::invalid("encoder", "tile-part longer than 4 GiB"));
            }
            let mut sot = Vec::with_capacity(12 + header.len());
            let mut body = (part.tile + self.first_tile).to_be_bytes().to_vec();
            body.extend_from_slice(&(psot as u32).to_be_bytes());
            body.extend_from_slice(&[number, count]);
            segment(&mut sot, markers::SOT, &body);
            sot.extend_from_slice(&header);
            let mut tlm = match index {
                0 => Vec::new(),
                1 => vec![part.tile as u8],
                _ => part.tile.to_be_bytes().to_vec(),
            };
            if long {
                tlm.extend_from_slice(&(psot as u32).to_be_bytes());
            } else if opts.tlm {
                let psot = u16::try_from(psot).map_err(|_| {
                    Error::invalid(
                        "encoder options",
                        "a tile-part is too long for 2-byte TLM lengths",
                    )
                })?;
                tlm.extend_from_slice(&psot.to_be_bytes());
            }
            chunks.push((sot, tlm, part));
        }
        let mut out = self.main_header(opts);
        if opts.tlm {
            if chunks.len() > 256 * 10_000 {
                return Err(Error::invalid("encoder", "too many tile-parts for TLM"));
            }
            let ordered = chunks.len() == self.tiles.len()
                && chunks
                    .iter()
                    .enumerate()
                    .all(|(t, c)| c.2.tile as usize == t);
            if index == 0 && !ordered {
                return Err(Error::invalid(
                    "encoder options",
                    "TLM without tile indices needs one tile-part per tile, in tile order",
                ));
            }
            if index == 1 && self.tiles.len() > 256 {
                return Err(Error::invalid(
                    "encoder options",
                    "1-byte TLM tile indices need at most 256 tiles",
                ));
            }
            for (z, group) in chunks.chunks(10_000).enumerate() {
                let st = (index << 4) | if long { 0x40 } else { 0 };
                let mut body = vec![z as u8, st];
                for (_, entry, _) in group {
                    body.extend_from_slice(entry);
                }
                segment(&mut out, markers::TLM, &body);
            }
        }
        if opts.plm {
            // A record a tile-part, in codestream order: a count of bytes, then its packets'
            // lengths (T.800 A.7.2). Segments end between records, so none ends inside a
            // length.
            let mut body = vec![0u8];
            let mut record = Vec::new();
            for (_, _, part) in &chunks {
                record.clear();
                record.push(0);
                for &l in &part.lengths {
                    varlen(&mut record, l);
                }
                let Ok(n) = u8::try_from(record.len() - 1) else {
                    return Err(Error::invalid(
                        "encoder options",
                        format!(
                            "the packet lengths of a tile-part of tile {} take {} bytes; PLM holds 255",
                            part.tile,
                            record.len() - 1
                        ),
                    ));
                };
                record[0] = n;
                if body.len() + record.len() > 65_533 {
                    segment(&mut out, markers::PLM, &body);
                    let z = body[0].checked_add(1).ok_or_else(|| {
                        Error::invalid("encoder options", "too many tile-parts for PLM")
                    })?;
                    body = vec![z];
                }
                body.extend_from_slice(&record);
            }
            if body.len() > 1 {
                segment(&mut out, markers::PLM, &body);
            }
        }
        if opts.packed == Some(Packed::Main) {
            packed_segments(&mut out, markers::PPM, &ppm, &mut 0)?;
        }
        Ok((out, chunks.into_iter().map(|(h, _, p)| (h, p)).collect()))
    }
}

/// Appends a box: its length, type and contents.
fn jbox(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
}

/// `codestream` in a JP2 file whose boxes describe `image`.
pub(crate) fn jp2(
    image: &Image,
    width: u32,
    height: u32,
    codestream: &[u8],
    opts: &Options,
) -> Vec<u8> {
    let mut out = jp2_head(image, width, height, codestream.len(), opts);
    out.extend_from_slice(codestream);
    out
}

/// The JPX feature an enumerated colour space needs, none for those of JP2.
fn jpx_space_feature(space: u32) -> Option<u16> {
    const FEATURES: [(u32, u16); 18] = [
        (0, 47),
        (15, 48),
        (1, 49),
        (3, 50),
        (4, 51),
        (9, 52),
        (13, 53),
        (11, 54),
        (12, 55),
        (14, 56),
        (19, 58),
        (20, 60),
        (21, 61),
        (24, 71),
        (22, 73),
        (23, 74),
        (25, 83),
        (26, 85),
    ];
    FEATURES.iter().find(|f| f.0 == space).map(|f| f.1)
}

/// A JP2 file up to the codestream of `length` bytes.
pub(crate) fn jp2_head(
    image: &Image,
    width: u32,
    height: u32,
    length: usize,
    opts: &Options,
) -> Vec<u8> {
    let comps = &image.components;
    let channels = opts.palette.as_ref().map_or(comps.len(), |p| p.0.len());
    let space: u32 = opts
        .colour_space
        .unwrap_or(if channels >= 3 { 16 } else { 17 });
    let restricted = opts.icc.as_deref().is_none_or(crate::jp2::restricted_icc);
    // Reader requirements past a plain JP2 file: GIS metadata in XML (67), an unrestricted ICC
    // profile (44), or a colour space JP2 does not list.
    let mut features = Vec::new();
    if !restricted {
        features.push(44);
    } else if opts.icc.is_none() {
        features.extend(jpx_space_feature(space));
    }
    if !opts.pixel_formats.is_empty() {
        // Floating point (81) or fixed point (80) samples.
        let fixed = opts.pixel_formats.iter().any(|f| f.1 >> 12 == 3);
        let float = opts.pixel_formats.iter().any(|f| f.1 >> 12 == 4);
        features.extend(fixed.then_some(80).into_iter().chain(float.then_some(81)));
    }
    for c in &opts.more_colours {
        match c.as_slice() {
            [3, ..] => features.push(44),
            [1, _, _, s @ ..] if s.len() >= 4 => {
                features.extend(jpx_space_feature(u32::from_be_bytes([
                    s[0], s[1], s[2], s[3],
                ])))
            }
            _ => {}
        }
    }
    if opts.layer_per_component {
        features.push(2);
    }
    features.sort_unstable();
    features.dedup();
    let mut out = crate::jp2::SIGNATURE.to_vec();
    if features.is_empty() && opts.more_colours.is_empty() && !opts.jpx {
        jbox(&mut out, b"ftyp", b"jp2 \0\0\0\0jp2 ");
    } else {
        // A JPX file that JP2 readers can still read: a Part 1 codestream (5) decodes it and the
        // other features are needed to understand all of it.
        jbox(&mut out, b"ftyp", b"jpx \0\0\0\0jp2 jpx ");
        let n = features.len() + 1;
        let mut rreq = vec![1, !(0xFFu8 >> n), 0x80, 0, n as u8];
        for (i, f) in std::iter::once(5).chain(features).enumerate() {
            rreq.extend(f.to_be_bytes());
            rreq.push(0x80 >> i);
        }
        rreq.extend(0u16.to_be_bytes());
        jbox(&mut out, b"rreq", &rreq);
    }
    let depth = |c: &crate::decode::Component| {
        let bits = opts.target_bits.map_or(c.precision, |b| c.precision.min(b));
        (bits - 1) | ((c.signed as u8) << 7)
    };

    let same = comps.iter().all(|c| depth(c) == depth(&comps[0]));
    let mut header = Vec::new();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&(comps.len() as u16).to_be_bytes());
    ihdr.extend_from_slice(&[if same { depth(&comps[0]) } else { 255 }, 7, 0, 0]);
    jbox(&mut header, b"ihdr", &ihdr);
    if !same {
        let bpcc: Vec<u8> = comps.iter().map(depth).collect();
        jbox(&mut header, b"bpcc", &bpcc);
    }
    let mut colrs = Vec::new();
    match &opts.icc {
        Some(icc) => {
            let mut colr = vec![if restricted { 2 } else { 3 }, 0, 0];
            colr.extend_from_slice(icc);
            jbox(&mut colrs, b"colr", &colr);
        }
        None => {
            let mut colr = vec![1, 0, 0];
            colr.extend_from_slice(&space.to_be_bytes());
            jbox(&mut colrs, b"colr", &colr);
        }
    }
    for colr in &opts.more_colours {
        jbox(&mut colrs, b"colr", colr);
    }
    header.extend_from_slice(&colrs);
    let colours = match (&opts.icc, space) {
        (Some(icc), _) if icc.get(16..20) == Some(&b"CMYK"[..]) => 4,
        (Some(icc), _) if icc.get(16..20) == Some(&b"GRAY"[..]) => 1,
        (None, 12) => 4,
        (_, 17) => 1,
        _ => 3,
    };
    if !opts.pixel_formats.is_empty() {
        let mut pxfm = (opts.pixel_formats.len() as u16).to_be_bytes().to_vec();
        for &(c, f) in &opts.pixel_formats {
            pxfm.extend(c.to_be_bytes());
            pxfm.extend(f.to_be_bytes());
        }
        jbox(&mut header, b"pxfm", &pxfm);
    }
    if let Some((columns, bits)) = &opts.palette {
        let entries = columns[0].len();
        let mut pclr = (entries as u16).to_be_bytes().to_vec();
        pclr.push(columns.len() as u8);
        pclr.extend(std::iter::repeat_n(bits - 1, columns.len()));
        let bytes = bits.div_ceil(8) as usize;
        for e in 0..entries {
            for c in columns {
                pclr.extend(&(c[e] as u32).to_be_bytes()[4 - bytes..]);
            }
        }
        jbox(&mut header, b"pclr", &pclr);
        let cmap: Vec<u8> = (0..columns.len() as u8)
            .flat_map(|c| [0, 0, 1, c])
            .collect();
        jbox(&mut header, b"cmap", &cmap);
    }
    if opts.alpha || channels > colours {
        let mut cdef = (channels as u16).to_be_bytes().to_vec();
        for i in 0..channels {
            let (kind, assoc) = match i {
                i if i < colours => (0u16, i as u16 + 1),
                i if i == colours && opts.alpha => (1, 0),
                _ => (0xFFFF, 0xFFFF),
            };
            for v in [i as u16, kind, assoc] {
                cdef.extend_from_slice(&v.to_be_bytes());
            }
        }
        jbox(&mut header, b"cdef", &cdef);
    }
    let mut res = Vec::new();
    for (kind, r) in [(b"resc", opts.resolution), (b"resd", opts.display)] {
        let Some(r) = r else { continue };
        let mut body = Vec::new();
        for (n, d, _) in [r.vertical, r.horizontal] {
            body.extend_from_slice(&n.to_be_bytes());
            body.extend_from_slice(&d.to_be_bytes());
        }
        body.extend([r.vertical.2 as u8, r.horizontal.2 as u8]);
        jbox(&mut res, kind, &body);
    }
    if !res.is_empty() {
        jbox(&mut header, b"res ", &res);
    }
    jbox(&mut out, b"jp2h", &header);
    if opts.layer_per_component {
        // The first layer stays the picture the JP2 header describes.
        let mut first = Vec::new();
        jbox(&mut first, b"cgrp", &colrs);
        jbox(&mut out, b"jplh", &first);
        let n = comps.len() as u16;
        for k in 0..n {
            let mut grey = Vec::new();
            jbox(&mut grey, b"colr", &[1, 0, 0, 0, 0, 0, 17]);
            let mut layer = Vec::new();
            jbox(&mut layer, b"cgrp", &grey);
            let mut cdef = n.to_be_bytes().to_vec();
            for i in 0..n {
                let (kind, assoc) = if i == k {
                    (0u16, 1u16)
                } else {
                    (0xFFFF, 0xFFFF)
                };
                for v in [i, kind, assoc] {
                    cdef.extend(v.to_be_bytes());
                }
            }
            jbox(&mut layer, b"cdef", &cdef);
            // Every layer shows the one codestream, unscaled.
            jbox(&mut layer, b"creg", &[0, 1, 0, 1, 0, 0, 1, 1, 0, 0]);
            jbox(&mut out, b"jplh", &layer);
        }
    }
    out.extend_from_slice(&opts.boxes);
    out.extend_from_slice(&(length as u32 + 8).to_be_bytes());
    out.extend_from_slice(b"jp2c");
    out
}
