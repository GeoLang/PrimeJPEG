#[derive(Debug, Default)]
pub struct BlockOut {
    pub w: usize,
    pub h: usize,
    pub stride: usize,
    pub bits: u32,
    pub narrow: Vec<u16>,
    pub wide: Vec<u32>,
}

impl BlockOut {
    pub fn reset(&mut self, w: usize, h: usize, bits: u32) {
        (self.w, self.h, self.stride, self.bits) = (w, h, w, bits);
        let (n, m) = if bits <= 15 { (w * h, 0) } else { (0, w * h) };
        self.narrow.clear();
        self.narrow.resize(n, 0);
        self.wide.clear();
        self.wide.resize(m, 0);
    }

    pub fn put(&mut self, x: usize, y: usize, v: u64, neg: bool) {
        let at = y * self.stride + x;
        if self.bits <= 15 {
            self.narrow[at] = v as u16 | (neg as u16) << 15;
        } else {
            self.wide[at] = v as u32 | (neg as u32) << 31;
        }
    }
}

pub type ZeroMask = u64;
