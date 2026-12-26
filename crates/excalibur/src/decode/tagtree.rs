use super::bits::BitReader;
use super::carve::Carved;
use crate::error::Result;

pub(crate) type Node = [[u32; 2]; 2];

const UNREAD: Node = [[u32::MAX, 0]; 2];

const FEW: usize = 3;

const LEVELS: usize = 34;

#[derive(Debug, Clone)]
enum Nodes {
    Few([Node; FEW]),
    Many(Carved<Node>),
}

impl Default for Nodes {
    fn default() -> Self {
        Nodes::Many(Carved::default())
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TagTree {
    w: usize,
    h: usize,
    nodes: Nodes,
}

impl TagTree {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with(spare: impl FnOnce() -> Vec<Node>, width: usize, height: usize) -> TagTree {
        let list = |count, node| {
            let mut nodes = spare();
            nodes.clear();
            nodes.resize(count, node);
            Carved::from(nodes)
        };
        TagTree::carved(list, width, height)
    }

    pub fn carved(
        carve: impl FnOnce(usize, Node) -> Carved<Node>,
        width: usize,
        height: usize,
    ) -> TagTree {
        let (w, h) = (width.max(1), height.max(1));
        let mut t = TagTree {
            w,
            h,
            nodes: Nodes::default(),
        };
        let mut path = [0; LEVELS];
        let n = t.path(w - 1, h - 1, &mut path);
        t.nodes = match path[n - 1] + 1 {
            ..=FEW => Nodes::Few([UNREAD; FEW]),
            count => Nodes::Many(carve(count, UNREAD)),
        };
        t
    }

    #[inline(always)]
    fn nodes(&mut self) -> &mut [Node] {
        match &mut self.nodes {
            Nodes::Few(n) => n,
            Nodes::Many(n) => n,
        }
    }

    #[inline]
    fn path(&self, x: usize, y: usize, out: &mut [usize; LEVELS]) -> usize {
        let (mut w, mut h, mut start, mut k) = (self.w, self.h, 0, 0);
        loop {
            out[k] = start + (y >> k) * w + (x >> k);
            k += 1;
            if w == 1 && h == 1 {
                return k;
            }
            start += w * h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
    }

    pub fn decode(
        &mut self,
        tree: usize,
        bits: &mut BitReader,
        x: usize,
        y: usize,
        threshold: u32,
    ) -> Result<bool> {
        // Up from the leaf to the nearest node whose value is known. Such a node and all
        // above it are settled, and the bound it left is the bound a walk from the root
        // would bring down to it: only the nodes below it are read for.
        let mut path = [0u32; LEVELS];
        let (mut w, mut h, mut start, mut n, mut low) = (self.w, self.h, 0, 0, 0);
        let (leaf, nodes) = (y * w + x, self.nodes());
        loop {
            let i = start + (y >> n) * w + (x >> n);
            let [value, bound] = nodes[i][tree];
            if bound >= value {
                low = bound;
                break;
            }
            path[n] = i as u32;
            n += 1;
            if w == 1 && h == 1 {
                break;
            }
            start += w * h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        for &i in path[..n].iter().rev() {
            let [value, l] = &mut nodes[i as usize][tree];
            low = low.max(*l);
            let most = threshold.min(*value);
            if low < most {
                let (zeros, one) = bits.zeros(most - low)?;
                low += zeros;
                if one {
                    *value = low;
                }
            }
            *l = low;
        }
        Ok(nodes[leaf][tree][0] < threshold)
    }

    pub fn value(&self, tree: usize, x: usize, y: usize) -> u32 {
        let nodes: &[Node] = match &self.nodes {
            Nodes::Few(n) => n,
            Nodes::Many(n) => n,
        };
        nodes[y * self.w + x][tree][0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_walk_reads_what_rising_thresholds_read() {
        let carved = |n, node| super::super::carve::Carver::default().carve(n, |_| node);
        let data: Vec<u8> = (0..64u32)
            .map(|i| ((i * 0x9E37) >> 3) as u8 & 0x7F)
            .collect();
        for (w, h) in [(1, 1), (3, 2), (5, 7), (16, 1), (9, 9)] {
            let (mut a, mut b) = (TagTree::with(Vec::new, w, h), TagTree::carved(carved, w, h));
            let (mut ra, mut rb) = (BitReader::new(&data, 0), BitReader::new(&data, 0));
            for y in 0..h {
                for x in 0..w {
                    let mut t = 1;
                    while !a.decode(1, &mut ra, x, y, t).unwrap() && t < 64 {
                        t += 1;
                    }
                    let _ = b.decode(1, &mut rb, x, y, 64).unwrap();
                    assert_eq!(a.value(1, x, y), b.value(1, x, y), "{w}x{h} at {x},{y}");
                    assert_eq!(ra.clone().bits(8).ok(), rb.clone().bits(8).ok());
                }
            }
        }
    }
}
