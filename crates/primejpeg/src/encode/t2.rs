//! Packet headers as the encoder writes them (T.800 B.10): the bit writer with its stuffing, tag
//! trees, and the header of one packet with the bytes of its code-blocks queued behind it.

use super::t1::CodedBlock;
use crate::codestream::ComponentCoding;
use crate::decode::t2::segment_index_from;

/// Header bits, most significant first; the byte after 0xFF takes seven (T.800 B.10.1).
pub(crate) struct BitWriter {
    pub out: Vec<u8>,
    byte: u8,
    /// Bits still free in `byte`, of the `cap` it takes.
    left: u32,
    cap: u32,
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter {
            out: Vec::new(),
            byte: 0,
            left: 8,
            cap: 8,
        }
    }

    #[inline]
    pub fn put(&mut self, bit: bool) {
        self.left -= 1;
        self.byte |= (bit as u8) << self.left;
        if self.left == 0 {
            self.out.push(self.byte);
            self.cap = if self.byte == 0xFF { 7 } else { 8 };
            self.left = self.cap;
            self.byte = 0;
        }
    }

    pub fn bits(&mut self, v: u32, n: u32) {
        for k in (0..n).rev() {
            self.put((v >> k) & 1 == 1);
        }
    }

    /// Pads the last byte with zeros. A header may not end on 0xFF, so the stuffed byte after one
    /// is written even when no bit is left for it.
    pub fn finish(mut self) -> Vec<u8> {
        if self.left < self.cap {
            self.out.push(self.byte);
        }
        if self.out.last() == Some(&0xFF) {
            self.out.push(0);
        }
        self.out
    }
}

/// A tag tree over a band's code-blocks, as the encoder walks it (T.800 B.10.2).
pub(crate) struct TagTree {
    /// First node and row width of each level, the leaves first.
    levels: Vec<(usize, usize)>,
    /// The smallest leaf under each node.
    value: Vec<u32>,
    /// What the decoder already knows each node's value to be at least.
    low: Vec<u32>,
    /// Nodes whose value has been told in full.
    known: Vec<bool>,
}

impl TagTree {
    pub fn new(width: usize, height: usize, leaves: &[u32]) -> TagTree {
        let mut levels = Vec::new();
        let (mut w, mut h, mut start) = (width.max(1), height.max(1), 0);
        loop {
            levels.push((start, w));
            start += w * h;
            if w == 1 && h == 1 {
                break;
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let mut value = vec![u32::MAX; start];
        value[..leaves.len()].copy_from_slice(leaves);
        let (mut w, mut h) = (width.max(1), height.max(1));
        for l in 1..levels.len() {
            let (ps, pw) = levels[l - 1];
            let (s, nw) = levels[l];
            for y in 0..h {
                for x in 0..w {
                    let v = value[ps + y * pw + x];
                    let t = s + (y / 2) * nw + x / 2;
                    value[t] = value[t].min(v);
                }
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        TagTree {
            levels,
            value,
            low: vec![0; start],
            known: vec![false; start],
        }
    }

    /// Writes what is not yet known of whether the leaf at (`x`, `y`) is below `threshold`.
    pub fn encode(&mut self, bits: &mut BitWriter, x: usize, y: usize, threshold: u32) {
        let mut low = 0;
        for i in (0..self.levels.len()).rev() {
            let (start, w) = self.levels[i];
            let n = start + (y >> i) * w + (x >> i);
            low = low.max(self.low[n]);
            while low < threshold {
                if low >= self.value[n] {
                    if !self.known[n] {
                        bits.put(true);
                        self.known[n] = true;
                    }
                    break;
                }
                bits.put(false);
                low += 1;
            }
            self.low[n] = low;
        }
    }
}

/// What earlier packets of a precinct have said of one band's code-blocks.
pub(crate) struct BandState {
    pub wide: usize,
    inclusion: TagTree,
    zero: TagTree,
    lblock: Vec<u32>,
    sent: Vec<u32>,
}

/// A precinct's code-blocks of one band, `wide` by `high`, in raster order.
pub(crate) struct BandBlocks<'a, 'c> {
    pub wide: usize,
    pub high: usize,
    /// A block, its missing bit-planes, and the passes it has been cut to at the end of each layer.
    pub blocks: Vec<(&'a CodedBlock, u32, &'c [u32])>,
}

impl BandState {
    pub fn new(band: &BandBlocks) -> BandState {
        let first: Vec<u32> = band
            .blocks
            .iter()
            .map(|(_, _, cuts)| {
                cuts.iter()
                    .position(|&c| c > 0)
                    .map_or(u32::MAX - 1, |l| l as u32)
            })
            .collect();
        let zero: Vec<u32> = band.blocks.iter().map(|(_, z, _)| *z).collect();
        BandState {
            wide: band.wide,
            inclusion: TagTree::new(band.wide, band.high, &first),
            zero: TagTree::new(band.wide, band.high, &zero),
            lblock: vec![3; band.blocks.len()],
            sent: vec![0; band.blocks.len()],
        }
    }
}

/// The codeword for `n` coding passes (T.800 Table B.4).
fn passes_code(bits: &mut BitWriter, n: u32) {
    match n {
        1 => bits.bits(0, 1),
        2 => bits.bits(0b10, 2),
        3..=5 => bits.bits(0b1100 | (n - 3), 4),
        6..=36 => bits.bits((0x1E0) | (n - 6), 9),
        _ => bits.bits((0xFF80) | (n - 37), 16),
    }
}

/// The HT set, of three passes each, that holds the last pass a block sends. The sets before it are
/// not sent: the count of missing bit-planes says which bit-plane the set is at.
pub(crate) fn ht_set(cuts: &[u32]) -> u32 {
    cuts.last().map_or(0, |&c| c.saturating_sub(1) / 3)
}

fn bit_len(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Writes the header of a precinct's packet for `layer` to `head`, in the order of T.800 B.10.8,
/// and queues the bytes each block adds in `body`. With `eph` the header ends in an EPH marker.
pub(crate) fn packet<'a>(
    layer: usize,
    bands: &[BandBlocks<'a, '_>],
    states: &mut [BandState],
    coding: &ComponentCoding,
    eph: bool,
    head: &mut Vec<u8>,
    body: &mut Vec<&'a [u8]>,
) {
    let (style, first) = (coding.block_style, coding.bypass_start());
    let seg = |p: u32| segment_index_from(style, first, p);
    let mut bits = BitWriter::new();
    let empty = bands.iter().all(|b| {
        b.blocks
            .iter()
            .all(|(_, _, cuts)| cuts[layer] == if layer == 0 { 0 } else { cuts[layer - 1] })
    });
    bits.put(!empty);
    if !empty {
        for (band, st) in bands.iter().zip(states.iter_mut()) {
            for (k, (cb, _, cuts)) in band.blocks.iter().enumerate() {
                let (x, y) = (k % st.wide.max(1), k / st.wide.max(1));
                let start = st.sent[k];
                let end = cuts[layer];
                if start == 0 {
                    // A block not yet in any packet is placed through the tag tree of first layers;
                    // one that has been is one bit (B.10.4).
                    st.inclusion.encode(&mut bits, x, y, layer as u32 + 1);
                } else {
                    bits.put(end > start);
                }
                if end == start {
                    continue;
                }
                if start == 0 {
                    let z = st.zero.value_at(x, y);
                    st.zero.encode(&mut bits, x, y, z + 1);
                }
                let skip = if style.ht() && start == 0 {
                    3 * ht_set(cuts)
                } else {
                    0
                };
                passes_code(&mut bits, end - start - skip);
                let rate = |p: u32| {
                    if p == 0 {
                        0
                    } else {
                        cb.passes[p as usize - 1].rate
                    }
                };
                // Lengths are signalled a codeword segment at a time (B.10.7.2). An HT block's
                // first contribution has two: its cleanup pass, then its refinement passes
                // together.
                let (pieces, from) = if style.ht() && start == 0 {
                    let mut pieces = vec![(1, rate(skip + 1) - rate(skip))];
                    if end > skip + 1 {
                        pieces.push((end - skip - 1, rate(end) - rate(skip + 1)));
                    }
                    (pieces, skip)
                } else if style.ht() {
                    (vec![(end - start, rate(end) - rate(start))], start)
                } else {
                    let mut pieces: Vec<(u32, u32)> = Vec::new();
                    let mut p = start;
                    while p < end {
                        let s = seg(p);
                        let mut q = p + 1;
                        while q < end && seg(q) == s {
                            q += 1;
                        }
                        pieces.push((q - p, rate(q) - rate(p)));
                        p = q;
                    }
                    (pieces, start)
                };
                // Lblock grows by one for every 1 bit until each segment's length fits (B.10.7.1).
                let lb = st.lblock[k];
                let need = pieces
                    .iter()
                    .map(|&(n, len)| bit_len(len).saturating_sub(bit_len(n) - 1 + lb))
                    .max()
                    .unwrap_or(0);
                for _ in 0..need {
                    bits.put(true);
                }
                bits.put(false);
                st.lblock[k] = lb + need;
                for &(n, len) in &pieces {
                    bits.bits(len, st.lblock[k] + bit_len(n) - 1);
                }
                body.push(&cb.bytes()[rate(from) as usize..rate(end) as usize]);
                st.sent[k] = end;
            }
        }
    }
    head.extend_from_slice(&bits.finish());
    if eph {
        head.extend_from_slice(&[0xFF, 0x92]);
    }
}

impl TagTree {
    fn value_at(&self, x: usize, y: usize) -> u32 {
        let (start, w) = self.levels[0];
        self.value[start + y * w + x]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::bits::BitReader;
    use crate::decode::tagtree::TagTree as Dec;

    #[test]
    fn tag_tree_round_trip() {
        let (w, h) = (5, 3);
        let vals: Vec<u32> = (0..15).map(|i| (i * 7 % 5) as u32).collect();
        let mut enc = TagTree::new(w, h, &vals);
        let mut bits = BitWriter::new();
        for t in 1..6 {
            for k in 0..15 {
                enc.encode(&mut bits, k % w, k / w, t);
            }
        }
        let data = bits.finish();
        let mut dec = Dec::with(Vec::new, w, h);
        let mut r = BitReader::new(&data, 0);
        for t in 1..6 {
            for (k, &v) in vals.iter().enumerate() {
                let inc = dec.decode(0, &mut r, k % w, k / w, t).unwrap();
                assert_eq!(inc, v < t);
            }
        }
    }
}
