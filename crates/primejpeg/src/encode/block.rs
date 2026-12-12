//! Code-block input to the block coders and their coded output.

/// Quantised code-block of at most 64 x 64 samples as bit-plane masks.
#[derive(Debug, Clone)]
pub struct BlockIn {
    /// Width in samples.
    pub w: usize,
    /// Height in rows.
    pub h: usize,
    /// `planes[p][y]` has bit `x` set when bit `p` of the magnitude at `(x, y)` is set.
    pub planes: Vec<[u64; 64]>,
    /// Bit `x` of `signs[y]` is set when the sample at `(x, y)` is negative.
    pub signs: [u64; 64],
    /// Magnitudes in raster order, when the coder wants them whole.
    pub mags: Option<Vec<u32>>,
    /// Distortion reduction per unit of squared error, per plane.
    pub weights: Vec<f64>,
}

impl BlockIn {
    /// Builds the masks of a `w` x `h` block from signed values `stride` apart.
    pub fn from_values(w: usize, h: usize, values: &[i32], stride: usize, mags: bool) -> BlockIn {
        assert!(w <= 64 && h <= 64);
        let mut signs = [0u64; 64];
        let mut all = 0u32;
        let rows = || (0..h).map(|y| &values[y * stride..][..w]);
        for (y, row) in rows().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                signs[y] |= ((v < 0) as u64) << x;
                all |= v.unsigned_abs();
            }
        }
        let k = 32 - all.leading_zeros() as usize;
        let mut planes = vec![[0u64; 64]; k];
        for (y, row) in rows().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                let m = v.unsigned_abs();
                for (p, plane) in planes.iter_mut().enumerate() {
                    plane[y] |= ((m >> p & 1) as u64) << x;
                }
            }
        }
        BlockIn {
            w,
            h,
            planes,
            signs,
            mags: mags.then(|| rows().flatten().map(|v| v.unsigned_abs()).collect()),
            weights: (0..k).map(|p| (4f64).powi(p as i32)).collect(),
        }
    }
}

/// Coding pass boundary: bytes up to the end of the pass, its slope and distortion reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pass {
    /// Bytes from the start of the block's data.
    pub len: u32,
    /// Distortion reduction per byte up to this pass.
    pub slope: f64,
    /// Distortion reduction up to the end of the pass.
    pub dist: f64,
}

/// Append-only coded bytes of one block, kept in chunks, with its pass records.
#[derive(Debug, Clone, Default)]
pub struct CodeSink {
    /// Byte chunks in order.
    pub chunks: Vec<Vec<u8>>,
    /// Pass records in order.
    pub passes: Vec<Pass>,
}

impl CodeSink {
    /// Appends `bytes`.
    pub fn push(&mut self, bytes: &[u8]) {
        self.chunks.push(bytes.to_vec());
    }

    /// Total bytes appended.
    pub fn len(&self) -> usize {
        self.chunks.iter().map(Vec::len).sum()
    }

    /// True when nothing has been appended.
    pub fn is_empty(&self) -> bool {
        self.chunks.iter().all(Vec::is_empty)
    }

    /// Bytes in order.
    pub fn bytes(&self) -> impl Iterator<Item = u8> + '_ {
        self.chunks.iter().flatten().copied()
    }
}

impl From<super::t1::CodedBlock> for CodeSink {
    fn from(cb: super::t1::CodedBlock) -> CodeSink {
        let passes = cb
            .passes
            .iter()
            .map(|p| Pass {
                len: p.rate,
                slope: p.dist / p.rate.max(1) as f64,
                dist: p.dist,
            })
            .collect();
        CodeSink {
            chunks: vec![cb.data],
            passes,
        }
    }
}

/// Samples a block coder reads, in the form the transform left them.
#[derive(Clone, Copy)]
pub(crate) enum Src<'a> {
    Int {
        values: &'a [i32],
        stride: usize,
    },
    Short {
        values: &'a [i16],
        stride: usize,
    },
    Float {
        values: &'a [f32],
        stride: usize,
        inv: f64,
    },
    Exact {
        values: &'a [i32],
        exact: &'a [f64],
        stride: usize,
    },
    /// Magnitudes already quantised, signed, with the top four bits of each one's fraction
    /// below them: all a classic block reads of a sample.
    Quant {
        values: &'a [i16],
        stride: usize,
    },
    /// Reversible samples of components of 30 bits and more, beyond what 32 bits hold.
    Long {
        values: &'a [i64],
        stride: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_hold_every_bit_and_sign() {
        let values = [5, -3, 0, 8, -1, 2];
        let b = BlockIn::from_values(3, 2, &values, 3, true);
        assert_eq!(b.planes.len(), 4);
        assert_eq!(b.signs[..2], [0b010, 0b010]);
        assert_eq!(b.planes[0][..2], [0b011, 0b010]);
        assert_eq!(b.planes[3][..2], [0b000, 0b001]);
        assert_eq!(b.mags.as_deref(), Some(&[5, 3, 0, 8, 1, 2][..]));
    }
}
