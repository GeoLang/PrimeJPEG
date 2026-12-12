//! Tests of tile-components that mix HT and classic code-blocks, on packets written by hand.

use std::path::PathBuf;

use super::t2::{self, CodeBlock, Tile};
use crate::Document;
use crate::codestream::Codestream;

struct BitWriter {
    out: Vec<u8>,
    buf: u8,
    n: u32,
    limit: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: Vec::new(),
            buf: 0,
            n: 0,
            limit: 8,
        }
    }

    fn bit(&mut self, b: bool) {
        self.buf = (self.buf << 1) | u8::from(b);
        self.n += 1;
        if self.n == self.limit {
            self.out.push(self.buf);
            self.limit = if self.buf == 0xFF { 7 } else { 8 };
            self.buf = 0;
            self.n = 0;
        }
    }

    fn bits(&mut self, v: u32, k: u32) {
        for i in (0..k).rev() {
            self.bit(v >> i & 1 == 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.n != 0 {
            self.bit(false);
        }
        if self.out.last() == Some(&0xFF) {
            self.out.push(0);
        }
        self.out
    }
}

struct TagEncoder {
    levels: Vec<(usize, usize)>,
    value: Vec<u32>,
    low: Vec<u32>,
    known: Vec<bool>,
}

impl TagEncoder {
    fn new(w: usize, h: usize, leaves: &[u32]) -> Self {
        let mut levels = Vec::new();
        let mut value = leaves.to_vec();
        let (mut lw, mut lh, mut start) = (w.max(1), h.max(1), 0);
        loop {
            levels.push((start, lw));
            if lw == 1 && lh == 1 {
                break;
            }
            let (nw, nh) = (lw.div_ceil(2), lh.div_ceil(2));
            for j in 0..nh {
                for i in 0..nw {
                    let mut m = u32::MAX;
                    for y in 2 * j..(2 * j + 2).min(lh) {
                        for x in 2 * i..(2 * i + 2).min(lw) {
                            m = m.min(value[start + y * lw + x]);
                        }
                    }
                    value.push(m);
                }
            }
            start += lw * lh;
            (lw, lh) = (nw, nh);
        }
        let n = value.len();
        TagEncoder {
            levels,
            value,
            low: vec![0; n],
            known: vec![false; n],
        }
    }

    fn encode(&mut self, bw: &mut BitWriter, x: usize, y: usize, threshold: u32) {
        let mut low = 0;
        for (i, &(start, w)) in self.levels.iter().enumerate().rev() {
            let n = start + (y >> i) * w + (x >> i);
            low = low.max(self.low[n]);
            while low < threshold && !self.known[n] {
                if low >= self.value[n] {
                    bw.bit(true);
                    self.known[n] = true;
                } else {
                    bw.bit(false);
                    low += 1;
                }
            }
            self.low[n] = low;
        }
    }
}

fn write_passes(bw: &mut BitWriter, n: u32) {
    match n {
        1 => bw.bits(0, 1),
        2 => bw.bits(0b10, 2),
        3..=5 => bw.bits(0b1100 | (n - 3), 4),
        6..=36 => bw.bits((0b1111 << 5) | (n - 6), 9),
        _ => bw.bits((0b1_1111_1111 << 7) | (n - 37), 16),
    }
}

fn width(lblock: u32, n: u32) -> u32 {
    lblock + 31 - n.leading_zeros()
}

fn open(name: &str) -> Option<(Codestream, Vec<u8>, Tile)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let data = std::fs::read(root.join(name)).ok()?;
    let doc = Document::parse(&data).unwrap();
    let bytes = doc.codestream_bytes(&data).to_vec();
    let tile = t2::read_tile(&doc.codestream, &bytes, 0).unwrap();
    Some((doc.codestream, bytes, tile))
}

fn mb(cs: &Codestream, band_index: usize) -> i64 {
    let q = cs.main.qcd.as_ref().unwrap();
    q.guard_bits as i64 + q.steps[band_index].exponent as i64 - 1
}

fn block_segments(cb: &CodeBlock) -> Vec<(u32, &[u8])> {
    cb.segments
        .iter()
        .filter(|s| s.passes > 0)
        .map(|s| (s.passes, s.data.as_slice()))
        .collect()
}

/// A codestream of the grey fixture whose code-blocks are by turns those of its classic and of
/// its HT coding, with how many it has of each and the picture's samples.
fn mixed() -> Option<(Vec<u8>, [usize; 2], Vec<u8>)> {
    let (Some((cs_c, bytes_c, tile_c)), Some((cs_h, _, tile_h))) = (
        open("opj-grey-lossless.j2k"),
        open("ojph-grey-lossless.j2c"),
    ) else {
        eprintln!("no classic/HT fixtures; run scripts/make-fixtures.sh");
        return None;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let pgm = std::fs::read(root.join("grey.pgm")).unwrap();
    let pixels = &pgm[pgm.len() - 257 * 193..];

    let (tc_c, tc_h) = (&tile_c.components[0], &tile_h.components[0]);
    assert_eq!(tc_c.resolutions.len(), tc_h.resolutions.len());
    let mut packets = Vec::new();
    let mut kinds = [0usize; 2];
    for r in 0..tc_c.resolutions.len() {
        assert_eq!(tc_c.precincts[r].len(), 1);
        let (pc, ph) = (&tc_c.precincts[r][0], &tc_h.precincts[r][0]);
        let mut bw = BitWriter::new();
        let mut body = Vec::new();
        bw.bit(true);
        for (bi, (bc, bh)) in pc.bands.iter().zip(&ph.bands).enumerate() {
            assert_eq!(bc.blocks.len(), bh.blocks.len());
            let band_index = if r == 0 { 0 } else { 3 * (r - 1) + 1 + bi };
            let shift = mb(&cs_c, band_index) - mb(&cs_h, band_index);
            let w = bc.blocks_wide.max(1);
            let h = bc.blocks.len().div_ceil(w);
            let pick: Vec<bool> = (0..bc.blocks.len())
                .map(|k| (r + bi + k) % 2 == 0)
                .collect();
            let chosen: Vec<&CodeBlock> = (0..bc.blocks.len())
                .map(|k| {
                    if pick[k] {
                        &bh.blocks[k]
                    } else {
                        &bc.blocks[k]
                    }
                })
                .collect();
            let inclusion: Vec<u32> = chosen
                .iter()
                .map(|cb| u32::from(!(cb.included && cb.passes > 0)))
                .collect();
            let zero: Vec<u32> = chosen
                .iter()
                .zip(&pick)
                .map(|(cb, &ht)| {
                    let z = cb.zero_bitplanes as i64 + if ht { shift } else { 0 };
                    assert!(z >= 0);
                    z as u32
                })
                .collect();
            let mut incl_tree = TagEncoder::new(w, h, &inclusion);
            let mut zero_tree = TagEncoder::new(w, h, &zero);
            for (k, cb) in chosen.iter().enumerate() {
                let (x, y) = (k % w, k / w);
                incl_tree.encode(&mut bw, x, y, 1);
                if inclusion[k] != 0 {
                    continue;
                }
                zero_tree.encode(&mut bw, x, y, zero[k] + 1);
                let segs = block_segments(cb);
                if !pick[k] {
                    assert_eq!(segs.len(), 1);
                }
                write_passes(&mut bw, cb.passes);
                let mut lblock = 3;
                while segs
                    .iter()
                    .any(|&(n, d)| d.len() as u64 >= 1 << width(lblock, n))
                {
                    lblock += 1;
                }
                if pick[k] {
                    lblock += 1;
                }
                for _ in 3..lblock {
                    bw.bit(true);
                }
                bw.bit(false);
                for &(n, d) in &segs {
                    bw.bits(d.len() as u32, width(lblock, n));
                    body.extend_from_slice(d);
                }
                kinds[usize::from(pick[k])] += 1;
            }
        }
        packets.extend(bw.finish());
        packets.extend(body);
    }
    assert!(kinds[0] > 0 && kinds[1] > 0, "{kinds:?}");

    let sot = cs_c.tile_parts[0].offset;
    let mut out = bytes_c[..sot].to_vec();
    // An HTJ2K codestream of the MIXED set: Rsiz, then CAP with Ccap15 (T.814 A.2, A.3).
    out[6] |= 0x40;
    let after_siz = 4 + u16::from_be_bytes([out[4], out[5]]) as usize;
    out.splice(
        after_siz..after_siz,
        [0xFF, 0x50, 0, 8, 0, 2, 0, 0, 0xC0, 0],
    );
    let cod = out.windows(2).position(|w| w == [0xFF, 0x52]).unwrap();
    out[cod + 12] |= 0xC0;
    let psot = (12 + 2 + packets.len()) as u32;
    out.extend_from_slice(&[0xFF, 0x90, 0, 10, 0, 0]);
    out.extend_from_slice(&psot.to_be_bytes());
    out.extend_from_slice(&[0, 1, 0xFF, 0x93]);
    out.extend_from_slice(&packets);
    out.extend_from_slice(&[0xFF, 0xD9]);
    Some((out, kinds, pixels.to_vec()))
}

/// How many classic and HT code-blocks the first tile-component of `file` has.
fn kinds_of(file: &[u8]) -> [usize; 2] {
    let doc = Document::parse(file).unwrap();
    let tile = t2::read_tile(&doc.codestream, file, 0).unwrap();
    let mut seen = [0usize; 2];
    for prec in tile.components[0].precincts.iter().flatten() {
        for cb in prec.bands.iter().flat_map(|b| &b.blocks) {
            if let Some(ht) = cb.ht {
                seen[usize::from(ht)] += 1;
            }
        }
    }
    seen
}

fn samples(file: &[u8]) -> Vec<u8> {
    let image = Document::parse(file).unwrap().decode(file).unwrap();
    image.components[0].data.iter().map(|&v| v as u8).collect()
}

#[test]
fn mixed_code_blocks_decode_bit_exact() {
    let Some((out, kinds, pixels)) = mixed() else {
        return;
    };
    let doc = Document::parse(&out).unwrap();
    assert!(
        doc.codestream
            .main
            .cod
            .as_ref()
            .unwrap()
            .coding
            .block_style
            .ht_mixed()
    );
    assert_eq!(kinds_of(&out), kinds);
    assert_eq!(samples(&out), pixels);
}
