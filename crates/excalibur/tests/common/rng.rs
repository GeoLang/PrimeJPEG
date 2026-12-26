use excalibur::decode::{Component, Image};

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.below((hi - lo + 1) as u64) as u32
    }

    pub fn chance(&mut self, one_in: u64) -> bool {
        self.below(one_in) == 0
    }

    pub fn image(&mut self, w: u32, h: u32, comps: usize, precision: u8, signed: bool) -> Image {
        let half = if signed { 1i64 << (precision - 1) } else { 0 };
        let max = (1u64 << precision) - 1;
        let components = (0..comps)
            .map(|_| Component {
                width: w,
                height: h,
                precision,
                signed,
                data: (0..w * h)
                    .map(|i| {
                        let v = if self.chance(3) {
                            self.below(max + 1)
                        } else {
                            (i as u64 * 5) & max
                        };
                        (v as i64 - half) as i32
                    })
                    .collect(),
            })
            .collect();
        Image { components }
    }
}
