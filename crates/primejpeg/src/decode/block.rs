//! Decoded code-block samples as handed from the block decoders to the transfer.

/// Code-block samples in sign-magnitude rows: the top bit of each word is the sign, the bits
/// below it hold twice the magnitude plus the half-step reconstruction bit.
#[derive(Debug, Default)]
pub struct BlockOut {
    /// Width in samples.
    pub w: usize,
    /// Height in rows.
    pub h: usize,
    /// Words between row starts.
    pub stride: usize,
    /// Value bits below the sign; 15 or fewer use `narrow`, otherwise `wide`.
    pub bits: u32,
    /// Rows when `bits <= 15`.
    pub narrow: Vec<u16>,
    /// Rows when `bits > 15`.
    pub wide: Vec<u32>,
}

impl BlockOut {
    /// Sizes the buffer for a `w` x `h` block of `bits` value bits, all samples zero.
    pub fn reset(&mut self, w: usize, h: usize, bits: u32) {
        (self.w, self.h, self.stride, self.bits) = (w, h, w, bits);
        let (n, m) = if bits <= 15 { (w * h, 0) } else { (0, w * h) };
        self.narrow.clear();
        self.narrow.resize(n, 0);
        self.wide.clear();
        self.wide.resize(m, 0);
    }

    /// Stores `v` (twice the magnitude plus the half-step bit) and its sign at `(x, y)`.
    pub fn put(&mut self, x: usize, y: usize, v: u64, neg: bool) {
        let at = y * self.stride + x;
        if self.bits <= 15 {
            self.narrow[at] = v as u16 | (neg as u16) << 15;
        } else {
            self.wide[at] = v as u32 | (neg as u32) << 31;
        }
    }
}

/// One bit per 64-column panel of a line, set when the panel holds a nonzero sample.
pub type ZeroMask = u64;
