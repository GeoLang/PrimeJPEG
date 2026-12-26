use std::hint::select_unpredictable;

pub(crate) const QE: [(u32, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0AC1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1C01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1C01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0AC1, 31, 28, false),
    (0x09C1, 32, 29, false),
    (0x08A1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02A1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

pub const CX_RUN: usize = 17;
pub const CX_UNIFORM: usize = 18;

pub(crate) const CONTEXTS: usize = 32;

pub(crate) const INITIAL_STATES: [usize; CONTEXTS] = {
    let mut states = [0; CONTEXTS];
    states[0] = 4;
    states[CX_RUN] = 3;
    states[CX_UNIFORM] = 46;
    states
};

const VALUE_SHIFT: u32 = 48;

const PROBABILITY_MASK: u64 = 0xFFFF << VALUE_SHIFT;

const LEAST_INTERVAL: u64 = 0x8000 << VALUE_SHIFT;

const INDEX_MASK: u64 = 0x7F;

const FIRST_BYTE_SHIFT: u32 = VALUE_SHIFT - u8::BITS;

const fn marker(held_bits: u32) -> u64 {
    1 << (VALUE_SHIFT - 1 - held_bits)
}

pub(crate) const fn context(state: usize, mps: usize) -> u64 {
    (QE[state].0 as u64) << VALUE_SHIFT | (state * 2 + mps) as u64
}

static NEXT: [u64; 256] = {
    let mut next = [0; 256];
    let mut i = 0;
    while i < 2 * QE.len() {
        let (state, mps) = (i / 2, i % 2);
        let (_, nmps, nlps, switch) = QE[state];
        next[2 * i] = context(nmps as usize, mps);
        next[2 * i + 1] = context(nlps as usize, mps ^ switch as usize);
        i += 1;
    }
    next
};

pub(crate) type Ctx = [u64; CONTEXTS];

pub(crate) fn fresh_contexts() -> Ctx {
    INITIAL_STATES.map(|state| context(state, 0))
}

#[derive(Clone, Copy)]
pub(crate) struct Mq<'a, const LEAN: bool = false> {
    data: &'a [u8],
    pos: usize,
    a: u64,
    c: u64,
}

impl<'a, const LEAN: bool> Mq<'a, LEAN> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut d = Mq {
            data,
            pos: 0,
            a: LEAST_INTERVAL,
            c: 0,
        };
        d.c = d.byte(0) << VALUE_SHIFT | marker(0);
        let mut d = d.fill();
        d.c <<= 7;
        d
    }

    #[inline(always)]
    fn byte(&self, i: usize) -> u64 {
        self.data.get(i).map_or(0xFF, |&b| b as u64)
    }

    #[inline(never)]
    fn fill(mut self) -> Self {
        let held_bits = VALUE_SHIFT - 1 - self.c.trailing_zeros();
        self.c ^= marker(held_bits);
        if let Some(&next) = self.data.get(self.pos..).and_then(<[u8]>::first_chunk::<8>) {
            let next = u64::from_be_bytes(next);
            let zeros_for_ff = !next;
            let has_ff = zeros_for_ff.wrapping_sub(0x0101_0101_0101_0101) & next;
            if has_ff & 0x8080_8080_8080_8080 == 0 {
                let taken = (FIRST_BYTE_SHIFT - held_bits).div_ceil(u8::BITS);
                let six_bytes = next << 8 >> 16;
                let unused_bits = VALUE_SHIFT - u8::BITS * taken;
                let kept = six_bytes >> unused_bits << unused_bits;
                self.c = self.c.wrapping_add(kept >> held_bits);
                self.c |= marker(held_bits + u8::BITS * taken);
                self.pos += taken as usize;
                return self;
            }
        }
        self.fill_by_bytes(held_bits)
    }

    fn fill_by_bytes(mut self, mut held_bits: u32) -> Self {
        while held_bits < FIRST_BYTE_SHIFT {
            let shift = FIRST_BYTE_SHIFT - held_bits;
            let b = self.byte(self.pos);
            let n = self.byte(self.pos + 1);
            if b == 0xFF && n > 0x8F {
                self.c = self.c.wrapping_add(0xFF << shift);
                held_bits += 8;
            } else if b == 0xFF {
                self.pos += 1;
                self.c = self.c.wrapping_add(n << (shift + 1));
                held_bits += 7;
            } else {
                self.pos += 1;
                self.c = self.c.wrapping_add(n << shift);
                held_bits += 8;
            }
        }
        self.c |= marker(held_bits);
        self
    }

    #[inline(always)]
    pub(crate) fn decode(&mut self, context: &mut u64) -> u32 {
        let current = *context;
        let mps = current as u32 & 1;
        let qe = current & PROBABILITY_MASK;
        let a = self.a - qe;
        if LEAN && a >= LEAST_INTERVAL && self.c >= qe {
            self.a = a;
            self.c -= qe;
            return mps;
        }
        let exchange = self.c < qe;
        let lps = (a < qe) ^ exchange;
        let next = NEXT[((current & INDEX_MASK) << 1) as usize | lps as usize];
        // rustc turns a plain `if` here into jumps that are mispredicted
        let a = select_unpredictable(exchange, qe, a);
        self.c -= select_unpredictable(exchange, 0, qe);
        *context = select_unpredictable(a < LEAST_INTERVAL, next, current);
        let n = a.leading_zeros();
        self.a = a << n;
        self.c <<= n;
        let marker_left_low_half = self.c as u32 == 0;
        if marker_left_low_half {
            *self = self.fill();
        }
        mps ^ lps as u32
    }

    #[inline(always)]
    pub(crate) fn zeros(&mut self, context: u64, n: u32) -> u32 {
        if context & 1 != 0 {
            return 0;
        }
        let qe = (context >> VALUE_SHIFT) as u32;
        let room = self.c.min(self.a - LEAST_INTERVAL);
        let d = (room >> VALUE_SHIFT) as u32;
        let k = if n * qe <= d { n } else { d / qe };
        let taken = ((k * qe) as u64) << VALUE_SHIFT;
        self.a -= taken;
        self.c -= taken;
        k
    }
}

#[derive(Clone, Copy)]
pub struct RawDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    c: u32,
    ct: u32,
}

impl<'a> RawDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        RawDecoder {
            data,
            pos: 0,
            c: 0,
            ct: 0,
        }
    }

    pub fn decode(&mut self) -> u32 {
        if self.ct == 0 {
            if self.c == 0xFF {
                let b = self.data.get(self.pos).copied().unwrap_or(0xFF);
                if b > 0x8F {
                    self.c = 0xFF;
                    self.ct = 8;
                } else {
                    self.c = b as u32;
                    self.pos += 1;
                    self.ct = 7;
                }
            } else {
                self.c = self.data.get(self.pos).copied().unwrap_or(0xFF) as u32;
                self.pos += 1;
                self.ct = 8;
            }
        }
        self.ct -= 1;
        (self.c >> self.ct) & 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filling_eight_bytes_at_once_matches_filling_by_bytes() {
        let mut data: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        data[1000..1004].copy_from_slice(&[0xFF, 0x12, 0xFF, 0x8F]);
        data[3000..3002].copy_from_slice(&[0xFF, 0x90]);
        for pos in 0..data.len() + 2 {
            for held_bits in 0..=15 {
                let unmarked: Mq = Mq {
                    data: &data,
                    pos,
                    a: LEAST_INTERVAL,
                    c: 0x1234 << VALUE_SHIFT,
                };
                let mut start = unmarked;
                start.c |= marker(held_bits);
                let (fast, slow) = (start.fill(), unmarked.fill_by_bytes(held_bits));
                assert_eq!(
                    (fast.pos, fast.c),
                    (slow.pos, slow.c),
                    "byte {pos}, {held_bits} bits held"
                );
            }
        }
    }
}
