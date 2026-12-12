//! The MQ arithmetic encoder (T.800 C.2) and the raw bit writer of the bypass mode (T.800 D.6),
//! each with its plain and its predictable termination.

use crate::decode::mq::{NEXT, QE};

/// Context words by table row, four a row: the word kept, after an MPS renormalisation and
/// after an LPS.
static STEP: [u32; 512] = {
    let mut t = [0u32; 512];
    let mut r = 0;
    while r < 94 {
        t[4 * r] = QE[r / 2].0 | (r as u32) << 16;
        t[4 * r + 1] = NEXT[r] as u32;
        t[4 * r + 2] = (NEXT[r] >> 32) as u32;
        r += 1;
    }
    t
};

/// Marks a decision byte that stands for several equal decisions; see [`Reg::run`].
pub(crate) const REPEAT: u8 = 0x20;

/// MQ coder registers; `e` counts the bits shifted out of C plus `ct`.
#[derive(Clone, Copy)]
pub(crate) struct Reg {
    a: u32,
    c: u32,
    ct: u32,
    e: u32,
}

impl Default for Reg {
    fn default() -> Reg {
        Reg {
            a: 0x8000,
            c: 0,
            ct: 12,
            e: 12,
        }
    }
}

#[inline]
/// BYTEOUT (T.800 C.2.7): a carry goes into the last byte, and the byte after 0xFF takes seven
/// bits. Returns what is left of the code register and the bits its next byte takes.
fn byte_out(out: &mut Vec<u8>, mut c: u32) -> (u32, u32) {
    let last = out.last_mut().expect("leading byte");
    if *last != 0xFF && c >= 0x800_0000 {
        *last += 1;
        c &= 0x7FF_FFFF;
    }
    if *last == 0xFF {
        out.push((c >> 20) as u8);
        (c & 0xF_FFFF, 7)
    } else {
        out.push((c >> 19) as u8);
        (c & 0x7_FFFF, 8)
    }
}

#[inline(never)]
#[cold]
/// Shifts the code register `n` places and writes the bytes that fills.
fn shift_out(out: &mut Vec<u8>, r: &mut Reg, mut n: u32) {
    while n >= r.ct {
        r.c <<= r.ct;
        n -= r.ct;
        (r.c, r.ct) = byte_out(out, r.c);
        r.e += r.ct;
    }
    r.c <<= n;
    r.ct -= n;
}

impl Reg {
    /// Codes decision bytes in order: context in bits 0 to 4, decision in bit 7.
    ///
    /// A byte with bit 5 set stands for as many equal decisions as the byte after it says.
    pub fn run(&mut self, out: &mut Vec<u8>, cx: &mut [u32], dec: &[u8]) {
        let mut r = *self;
        let mut i = 0;
        while i < dec.len() {
            let s = dec[i];
            let w = &mut cx[(s & 31) as usize];
            if s & REPEAT != 0 {
                r.repeat(out, w, (s >> 7) as u32, dec[i + 1] as u32);
                i += 2;
                continue;
            }
            r.encode(out, w, (s >> 7) as u32, true);
            i += 1;
        }
        *self = r;
    }

    /// Codes decision `d` in context word `cx` `n` times over. While it is the likely symbol
    /// and the interval has room, all the decisions that leave the interval normalised go in
    /// one step: each would take the same estimate off the interval and add it to the code.
    #[inline(never)]
    pub fn repeat(&mut self, out: &mut Vec<u8>, cx: &mut u32, d: u32, mut n: u32) {
        while n > 0 {
            let qe = *cx & 0xFFFF;
            let likely = (d ^ *cx >> 16) & 1 == 0;
            let room = self.a.saturating_sub(0x8000) / qe;
            if likely && room > 0 {
                let k = room.min(n);
                self.a -= k * qe;
                self.c += k * qe;
                n -= k;
            } else {
                self.encode(out, cx, d, true);
                n -= 1;
            }
        }
    }

    /// Renormalisation shifts since the codeword started.
    pub fn shifts(&self) -> u32 {
        self.e - self.ct
    }

    /// Codes decision `d` in context word `cx`. With `predict`, an MPS without
    /// renormalisation takes a branch; otherwise only byte output does.
    #[inline(always)]
    pub fn encode(&mut self, out: &mut Vec<u8>, cx: &mut u32, d: u32, predict: bool) {
        let w = *cx;
        let qe = w & 0xFFFF;
        let a = self.a - qe;
        let lps = (d ^ w >> 16) & 1 != 0;
        if predict && !lps && a >= 0x8000 {
            self.a = a;
            self.c += qe;
            return;
        }
        let low = lps ^ (a < qe);
        let ren = lps | (a < 0x8000);
        let a = if low { qe } else { a };
        self.c += if low { 0 } else { qe };
        *cx = if predict {
            (NEXT[(w >> 16 & 127) as usize] >> (32 * lps as u32)) as u32
        } else {
            STEP[4 * (w >> 16 & 127) as usize + ren as usize + lps as usize]
        };
        let n = a.leading_zeros() - 16;
        self.a = a << n;
        if n < self.ct {
            self.c <<= n;
            self.ct -= n;
        } else {
            shift_out(out, self, n);
        }
    }
}

#[derive(Default)]
/// An MQ codeword in the making. `out` begins with a byte that is there to take a carry and is no
/// part of the codeword.
pub(crate) struct MqEncoder {
    pub r: Reg,
    pub out: Vec<u8>,
}

impl MqEncoder {
    /// Starts a new codeword, keeping the output allocation.
    pub fn restart(&mut self) {
        self.out.clear();
        self.out.push(0);
        self.r = Reg::default();
    }

    pub fn encode(&mut self, cx: &mut u32, d: u32) {
        self.r.encode(&mut self.out, cx, d, true);
    }

    fn emit(&mut self) {
        (self.r.c, self.r.ct) = byte_out(&mut self.out, self.r.c);
    }

    /// Ends the codeword and returns its bytes: by FLUSH (T.800 C.2.9), without a last byte of
    /// 0xFF, or where `predictable` by the procedure of T.800 D.4.2 that a decoder can check.
    pub fn flush(&mut self, predictable: bool) -> &[u8] {
        if predictable {
            let mut k = 12i32 - self.r.ct as i32;
            while k > 0 {
                self.r.c <<= self.r.ct;
                self.emit();
                k -= self.r.ct as i32;
            }
            if self.out.last() != Some(&0xFF) {
                self.emit();
            }
            self.out.pop();
        } else {
            let t = self.r.c + self.r.a;
            self.r.c |= 0xFFFF;
            if self.r.c >= t {
                self.r.c -= 0x8000;
            }
            self.r.c <<= self.r.ct;
            self.emit();
            self.r.c <<= self.r.ct;
            self.emit();
            if self.out.last() == Some(&0xFF) {
                self.out.pop();
            }
        }
        &self.out[1..]
    }
}

/// Decoder read position after a non-decreasing number of renormalisation shifts.
pub(crate) struct Position<'a> {
    data: &'a [u8],
    pos: usize,
    ct: u32,
    shifts: u32,
}

impl<'a> Position<'a> {
    /// A decoder at the start of `data`, with the bits its initialisation takes already read.
    pub fn new(data: &'a [u8]) -> Position<'a> {
        let mut p = Position {
            data,
            pos: 0,
            ct: 0,
            shifts: 0,
        };
        p.ct = p.step() - 7;
        p
    }

    fn byte(&self, i: usize) -> u8 {
        self.data.get(i).copied().unwrap_or(0xFF)
    }

    /// Moves a byte on as the decoder's BYTEIN would and returns the bits it brings; at a marker it
    /// stays.
    fn step(&mut self) -> u32 {
        if self.byte(self.pos) != 0xFF {
            self.pos += 1;
            8
        } else if self.byte(self.pos + 1) > 0x8F {
            8
        } else {
            self.pos += 1;
            7
        }
    }

    /// Bytes the decoder has taken once it has shifted `shifts` times.
    pub fn at(&mut self, shifts: u32) -> usize {
        let mut n = shifts - self.shifts;
        self.shifts = shifts;
        while n > 0 {
            if self.ct == 0 {
                self.ct = self.step();
            }
            let t = self.ct.min(n);
            self.ct -= t;
            n -= t;
        }
        self.pos
    }
}

/// Raw bits of a bypass pass, most significant first; the byte after 0xFF takes seven.
pub(crate) struct RawEncoder {
    out: Vec<u8>,
    c: u8,
    ct: u32,
    /// Bits the byte being filled takes, of which `ct` are still free.
    fresh: u32,
}

impl Default for RawEncoder {
    fn default() -> RawEncoder {
        RawEncoder::new()
    }
}

impl RawEncoder {
    pub fn new() -> RawEncoder {
        RawEncoder {
            out: Vec::new(),
            c: 0,
            ct: 8,
            fresh: 8,
        }
    }

    #[inline]
    pub fn put(&mut self, bit: u32) {
        self.ct -= 1;
        self.c |= (bit as u8) << self.ct;
        if self.ct == 0 {
            self.out.push(self.c);
            self.fresh = if self.c == 0xFF { 7 } else { 8 };
            self.ct = self.fresh;
            self.c = 0;
        }
    }

    /// Bytes written, a part-filled one counted.
    pub fn len(&self) -> usize {
        self.out.len() + usize::from(self.ct < self.fresh)
    }

    /// Fills the last byte with alternating bits from zero on. A last byte of 0xFF is dropped, or
    /// where `predictable` followed by the byte the stuffing rule would bring (T.800 D.6).
    pub fn flush(&mut self, predictable: bool) -> &[u8] {
        let mut b = 0;
        while self.ct < self.fresh {
            self.put(b);
            b ^= 1;
        }
        if self.out.last() == Some(&0xFF) {
            if predictable {
                self.out.push(0x2A);
            } else {
                self.out.pop();
            }
        }
        &self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::mq::RawDecoder;
    use crate::decode::mq::{CX_RUN, Mq, QE, fresh_contexts};

    struct Reference<'a> {
        data: &'a [u8],
        pos: usize,
        a: u32,
        c: u32,
        ct: u32,
    }

    impl Reference<'_> {
        fn byte(&self, i: usize) -> u32 {
            self.data.get(i).copied().unwrap_or(0xFF) as u32
        }

        fn byte_in(&mut self) {
            if self.byte(self.pos) == 0xFF {
                if self.byte(self.pos + 1) > 0x8F {
                    self.c += 0xFF00;
                    self.ct = 8;
                } else {
                    self.pos += 1;
                    self.c += self.byte(self.pos) << 9;
                    self.ct = 7;
                }
            } else {
                self.pos += 1;
                self.c += self.byte(self.pos) << 8;
                self.ct = 8;
            }
        }

        fn new(data: &[u8]) -> Reference<'_> {
            let mut r = Reference {
                data,
                pos: 0,
                a: 0x8000,
                c: 0,
                ct: 0,
            };
            r.c = r.byte(0) << 16;
            r.byte_in();
            r.c <<= 7;
            r.ct -= 7;
            r
        }

        fn decode(&mut self, w: &mut u32) -> u32 {
            let (state, mps) = ((*w >> 17) as usize, *w >> 16 & 1);
            let (qe, nmps, nlps, switch) = QE[state];
            self.a -= qe;
            let lps = if (self.c >> 16) < qe {
                let lps = self.a >= qe;
                self.a = qe;
                lps
            } else {
                self.c -= qe << 16;
                if self.a & 0x8000 != 0 {
                    return mps;
                }
                self.a < qe
            };
            let (state, mps_next) = if lps {
                (nlps, mps ^ switch as u32)
            } else {
                (nmps, mps)
            };
            *w = QE[state as usize].0 | (state as u32 * 2 + mps_next) << 16;
            while self.a & 0x8000 == 0 {
                if self.ct == 0 {
                    self.byte_in();
                }
                self.a <<= 1;
                self.c <<= 1;
                self.ct -= 1;
            }
            mps ^ lps as u32
        }
    }

    #[test]
    fn fast_decoder_matches_reference_on_arbitrary_bytes() {
        against_reference::<false>();
        against_reference::<true>();
    }

    fn against_reference<const LEAN: bool>() {
        let mut seed = 99u32;
        let mut next = || {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            seed >> 16
        };
        for len in [0usize, 1, 2, 3, 7, 64, 3000] {
            let data: Vec<u8> = (0..len)
                .map(|_| match next() % 5 {
                    0 => 0xFF,
                    1 => 0x80 + (next() % 16) as u8,
                    _ => next() as u8,
                })
                .collect();
            let mut dec = Mq::<LEAN>::new(&data);
            let mut reference = Reference::new(&data);
            let mut ctx = fresh_contexts();
            let mut ctx2 = fresh_contexts();
            for i in 0..20000 {
                if next() % 8 == 0 {
                    let k = dec.zeros(ctx[CX_RUN], next() % 40);
                    for _ in 0..k {
                        assert_eq!(reference.decode(&mut ctx2[CX_RUN]), 0, "len {len} run {i}");
                    }
                    assert_eq!(ctx, ctx2);
                    continue;
                }
                let cx = (next() % 19) as usize;
                assert_eq!(
                    dec.decode(&mut ctx[cx]),
                    reference.decode(&mut ctx2[cx]),
                    "len {len} symbol {i}"
                );
            }
        }
    }

    #[test]
    fn mq_and_raw_round_trip() {
        let mut seed = 12345u32;
        let symbols: Vec<(usize, u32)> = (0..20000)
            .map(|i| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                let cx = (seed >> 16) as usize % 19;
                let d = u32::from((seed >> 8) % 7 < if cx < 9 { 1 } else { 3 } || i % 97 == 0);
                (cx, d)
            })
            .collect();
        for predictable in [false, true] {
            let mut enc = MqEncoder::default();
            enc.restart();
            let mut ctx = fresh_contexts();
            let mut shifts = Vec::new();
            for &(cx, d) in &symbols {
                enc.encode(&mut ctx[cx], d);
                shifts.push(enc.r.shifts());
            }
            let data = enc.flush(predictable).to_vec();
            let mut dec = Mq::<false>::new(&data);
            let mut reference = Reference::new(&data);
            let mut at = Position::new(&data);
            let mut ctx = fresh_contexts();
            let mut ctx2 = fresh_contexts();
            for (&(cx, d), &s) in symbols.iter().zip(&shifts) {
                assert_eq!(dec.decode(&mut ctx[cx]), d);
                assert_eq!(reference.decode(&mut ctx2[cx]), d);
                assert_eq!(reference.pos, at.at(s));
            }
            let mut raw = RawEncoder::new();
            for &(_, d) in &symbols {
                raw.put(d);
            }
            let data = raw.flush(predictable).to_vec();
            let mut dec = RawDecoder::new(&data);
            for &(_, d) in &symbols {
                assert_eq!(dec.decode(), d);
            }
        }
    }
}
