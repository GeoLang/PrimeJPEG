use crate::decode::mq::{CONTEXTS, INITIAL_STATES, QE};

const fn word(state: usize, mps: usize) -> u32 {
    QE[state].0 | ((state * 2 + mps) as u32) << 16
}

static NEXT: [u64; 128] = {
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

pub(crate) type Ctx = [u32; CONTEXTS];

pub(crate) fn fresh_contexts() -> Ctx {
    INITIAL_STATES.map(|state| word(state, 0))
}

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

pub(crate) const REPEAT: u8 = 0x20;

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

    pub fn shifts(&self) -> u32 {
        self.e - self.ct
    }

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
pub(crate) struct MqEncoder {
    pub r: Reg,
    pub out: Vec<u8>,
}

impl MqEncoder {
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

pub(crate) struct Position<'a> {
    data: &'a [u8],
    pos: usize,
    ct: u32,
    shifts: u32,
}

impl<'a> Position<'a> {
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

pub(crate) struct RawEncoder {
    out: Vec<u8>,
    c: u8,
    ct: u32,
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

    pub fn len(&self) -> usize {
        self.out.len() + usize::from(self.ct < self.fresh)
    }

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
    use crate::decode::mq::{self, CX_RUN, Mq, QE};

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

        fn decode(&mut self, w: &mut u64) -> u32 {
            let (state, mps) = ((*w as u32 >> 1) as usize, *w as u32 & 1);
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
            *w = mq::context(state as usize, mps_next as usize);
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
            let mut ctx = mq::fresh_contexts();
            let mut ctx2 = mq::fresh_contexts();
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
            let mut ctx = mq::fresh_contexts();
            let mut ctx2 = mq::fresh_contexts();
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
