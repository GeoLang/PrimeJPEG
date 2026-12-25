//! The MQ arithmetic decoder (T.800 Annex C) and the raw bit decoder of the bypass mode. A context
//! is one packed word, so a decision reads its probability and both next states without a branch on
//! which symbol came.

/// The probability states (T.800 Table C.2): Qe, the state after an MPS and after an LPS, and
/// whether an LPS swaps the sense of the MPS.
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

/// The contexts of the cleanup pass's run-length decision and of its uniform bits.
pub const CX_RUN: usize = 17;
pub const CX_UNIFORM: usize = 18;

/// The packed word of a context in `state` whose MPS is `mps`.
const fn word(state: usize, mps: usize) -> u32 {
    QE[state].0 | ((state * 2 + mps) as u32) << 16
}

/// Context word after an MPS (low half) and an LPS (high half) renormalisation, by table row.
pub(crate) static NEXT: [u64; 128] = {
    let mut t = [0u64; 128];
    let mut i = 0;
    while i < 94 {
        let (s, mps) = (i / 2, i % 2);
        let (_, nmps, nlps, switch) = QE[s];
        let m = word(nmps as usize, mps) as u64;
        let l = word(nlps as usize, mps ^ switch as usize) as u64;
        t[i] = m | l << 32;
        i += 1;
    }
    t
};

/// Contexts as packed words: Qe in bits 0..16, table row `state * 2 + mps` from bit 16.
pub(crate) type Ctx = [u32; 32];

/// Every context at its initial state (T.800 Table D.7).
pub(crate) fn fresh_contexts() -> Ctx {
    let mut c = [word(0, 0); 32];
    c[0] = word(4, 0);
    c[CX_RUN] = word(3, 0);
    c[CX_UNIFORM] = word(46, 0);
    c
}

#[derive(Clone, Copy)]
/// The decoder's registers (T.800 C.3.1). The code register is 64 bits wide, the 16 that are
/// compared on top, so bytes are taken in several at a time.
///
/// A decision costs the same whichever symbol comes, which suits data where neither can be
/// foretold. `LEAN` tries the likely symbol without renormalisation first and leaves at once
/// when that is what came: far fewer instructions where nearly every decision goes that way,
/// slower where the processor cannot guess.
pub(crate) struct Mq<'a, const LEAN: bool = false> {
    data: &'a [u8],
    pos: usize,
    a: u32,
    c: u64,
    ct: u32,
}

impl<'a, const LEAN: bool> Mq<'a, LEAN> {
    /// INITDEC (T.800 C.3.5).
    pub(crate) fn new(data: &'a [u8]) -> Self {
        let mut d = Mq {
            data,
            pos: 0,
            a: 0x8000,
            c: 0,
            ct: 0,
        };
        d.c = d.byte(0) << 48;
        let mut d = d.fill();
        d.c <<= 7;
        d.ct -= 7;
        d
    }

    /// Byte `i`; past the end the decoder reads 0xFF, as the standard has it.
    #[inline(always)]
    fn byte(&self, i: usize) -> u64 {
        self.data.get(i).map_or(0xFF, |&b| b as u64)
    }

    #[inline(never)]
    /// BYTEIN (T.800 C.3.4) until the register is full: a byte after 0xFF brings seven bits, and at
    /// a marker, 0xFF before a byte above 0x8F, ones are fed and no byte is passed.
    fn fill(mut self) -> Self {
        if let Some(&next) = self.data.get(self.pos..).and_then(<[u8]>::first_chunk::<8>) {
            let next = u64::from_be_bytes(next);
            let zeros_for_ff = !next;
            let has_ff = zeros_for_ff.wrapping_sub(0x0101_0101_0101_0101) & next;
            if has_ff & 0x8080_8080_8080_8080 == 0 {
                let taken = (40 - self.ct) / 8 + 1;
                let six_bytes = next << 8 >> 16;
                let kept = six_bytes >> (48 - 8 * taken) << (48 - 8 * taken);
                self.c = self.c.wrapping_add(kept >> self.ct);
                self.ct += 8 * taken;
                self.pos += taken as usize;
                return self;
            }
        }
        self.fill_by_bytes()
    }

    fn fill_by_bytes(mut self) -> Self {
        while self.ct <= 40 {
            let b = self.byte(self.pos);
            let n = self.byte(self.pos + 1);
            if b == 0xFF && n > 0x8F {
                self.c = self.c.wrapping_add(0xFF << (40 - self.ct));
                self.ct += 8;
            } else if b == 0xFF {
                self.pos += 1;
                self.c = self.c.wrapping_add(n << (41 - self.ct));
                self.ct += 7;
            } else {
                self.pos += 1;
                self.c = self.c.wrapping_add(n << (40 - self.ct));
                self.ct += 8;
            }
        }
        self
    }

    #[inline(always)]
    /// Decodes a decision in the context `w` and moves the context on (T.800 C.3.2).
    pub(crate) fn decode(&mut self, w: &mut u32) -> u32 {
        let cur = *w;
        let qe = cur & 0xFFFF;
        let a = self.a - qe;
        if LEAN && a >= 0x8000 && ((self.c >> 48) as u32) >= qe {
            self.a = a;
            self.c -= (qe as u64) << 48;
            return cur >> 16 & 1;
        }
        let pair = NEXT[(cur >> 16 & 127) as usize];
        let exch = ((self.c >> 48) as u32) < qe;
        let lps = (a < qe) ^ exch;
        let ren = exch | (a < 0x8000);
        let a = if exch { qe } else { a };
        self.c -= if exch { 0 } else { (qe as u64) << 48 };
        *w = if ren {
            (pair >> (32 * lps as u32)) as u32
        } else {
            cur
        };
        let n = a.leading_zeros() - 16;
        if self.ct < n {
            *self = self.fill();
        }
        self.a = a << n;
        self.c <<= n;
        self.ct -= n;
        (cur >> 16 & 1) ^ lps as u32
    }

    /// Takes up to `n` decisions of context `w` that decode as a zero MPS without
    /// renormalisation; returns how many.
    #[inline(always)]
    pub(crate) fn zeros(&mut self, w: u32, n: u32) -> u32 {
        if w >> 16 & 1 != 0 {
            return 0;
        }
        let qe = w & 0xFFFF;
        let d = ((self.c >> 48) as u32).min(self.a - 0x8000);
        let k = if n * qe <= d { n } else { d / qe };
        self.a -= k * qe;
        self.c -= ((k * qe) as u64) << 48;
        k
    }
}

#[derive(Clone, Copy)]
/// Bits of a pass coded without the arithmetic coder (T.800 D.6), most significant first; the byte
/// after 0xFF holds seven.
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
            for ct in 0..=15 {
                let start: Mq = Mq {
                    data: &data,
                    pos,
                    a: 0x8000,
                    c: 0x1234 << 48,
                    ct,
                };
                let (fast, slow) = (start.fill(), start.fill_by_bytes());
                assert_eq!(
                    (fast.pos, fast.c, fast.ct),
                    (slow.pos, slow.c, slow.ct),
                    "byte {pos}, {ct} bits held"
                );
            }
        }
    }
}
