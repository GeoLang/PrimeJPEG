use super::QM;

#[inline(always)]
pub(super) fn dep<const BITS: u32>(src: u64, mask: u64) -> u64 {
    let pairs = mask - (mask >> 1 & 0x5555_5555_5555_5555);
    let nibbles = (pairs & 0x3333_3333_3333_3333) + (pairs >> 2 & 0x3333_3333_3333_3333);
    let bytes = (nibbles + (nibbles >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    let before = bytes.wrapping_mul(0x0101_0101_0101_0101) - bytes;
    let mut out = 0;
    for j in (0..BITS).step_by(8) {
        let m = (mask >> j) as usize & 255;
        let s = src >> (before >> j & 255);
        let low = NIBBLE[m & 15][s as usize & 15];
        let high = NIBBLE[m >> 4][(s >> (nibbles >> j & 15)) as usize & 15];
        out |= ((low | high << 4) as u64) << j;
    }
    out
}

const NIBBLE: [[u8; 16]; 16] = {
    let mut t = [[0u8; 16]; 16];
    let mut m = 0;
    while m < 16 {
        let mut s = 0;
        while s < 16 {
            let (mut out, mut k, mut b) = (0u8, 0, 0);
            while b < 4 {
                if m >> b & 1 != 0 {
                    out |= ((s >> k & 1) << b) as u8;
                    k += 1;
                }
                b += 1;
            }
            t[m][s] = out;
            s += 1;
        }
        m += 1;
    }
    t
};

const COLUMN: [u16; 4096] = {
    let mut t = [0u16; 4096];
    let mut i = 0;
    while i < 4096 {
        let (open, ext, bits) = (i & 15, i >> 4 & 15, i >> 8);
        let (mut on, mut k, mut r) = (0, 0, 0);
        while r < 4 {
            let above = r > 0 && on >> (r - 1) & 1 != 0;
            if open >> r & 1 != 0 && (ext >> r & 1 != 0 || above) {
                on |= (bits >> k & 1) << r;
                k += 1;
            }
            r += 1;
        }
        let reach = (on | on << 1 | on >> 1) & 15;
        let ones = (on & 1) + (on >> 1 & 1) + (on >> 2 & 1) + (on >> 3);
        t[i] = (on | reach << 4 | k << 8 | ones << 11) as u16;
        i += 1;
    }
    t
};

#[cfg_attr(not(windows), repr(C, align(8192)))]
#[cfg_attr(windows, repr(C, align(4096)))]
struct Columns([u16; 4096]);

static COLUMNS: Columns = Columns(COLUMN);

#[repr(C, align(4096))]
struct Takes([u8; 4096]);

static TAKES: Takes = Takes({
    let mut t = [0u8; 4096];
    let mut i = 0;
    while i < 4096 {
        t[i] = (COLUMN[i] >> 8 & 7) as u8;
        i += 1;
    }
    t
});

#[inline(always)]
pub(super) fn group(open: u16, ext: u16, stream: u64) -> (u16, u16, u32, u16) {
    let (open, ext) = (open as usize, ext as usize);
    let base: [usize; 4] =
        std::array::from_fn(|c| open >> (4 * c) & 15 | (ext >> (4 * c) & 15) << 4);
    let (mut on, mut t, mut w, mut taken) = (0u16, 0usize, stream, 0u32);
    let mut ones = [0u32; 4];
    for (c, q) in ones.iter_mut().enumerate() {
        let (at, bits) = (base[c] | t & 0xF0, (w as usize & 15) << 8);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` is below 256 and `bits` a multiple of 256 below 4096, so `bits | at`
        // is below 4096, inside both tables, wherever the program is loaded.
        let (entry, k) = unsafe {
            (
                *COLUMNS.0.get_unchecked(bits | at),
                *TAKES.0.get_unchecked(bits | at),
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (entry, k) = (COLUMNS.0[bits | at], TAKES.0[bits | at]);
        t = entry as usize;
        let k = k as u32;
        on |= ((t & 15) as u16) << (4 * c);
        w >>= k;
        taken += k;
        *q = (t >> 11) as u32;
    }
    let (mut signs, mut at) = (0u16, 0);
    for (c, &n) in ones.iter().enumerate() {
        let m = (on >> (4 * c) & 15) as usize;
        signs |= (NIBBLE[m][(w >> at) as usize & 15] as u16) << (4 * c);
        at += n;
    }
    (on, signs, taken + at, (t >> 4 & 15) as u16)
}

pub(super) fn events_used(rec: &[u32; QM + 8], a: usize, b: usize) -> usize {
    let end = a + b.saturating_sub(a).div_ceil(8) * 8;
    rec[a..end].iter().map(|e| (e >> 14 & 1) as usize).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn widened(open: u16, ext: u16, stream: u64) -> (u16, u16, u32, u16) {
        let deal = |s: u64, m: u16| {
            let (mut out, mut k) = (0u16, 0);
            for b in (0..16).filter(|b| m >> b & 1 != 0) {
                out |= ((s >> k & 1) as u16) << b;
                k += 1;
            }
            out
        };
        let mut members = open & ext;
        let mut on = deal(stream, members);
        loop {
            let right = on << 4;
            let spread = (on << 1 & 0xEEEE) | right | (right << 1 & 0xEEE0) | (right >> 1 & 0x7770);
            let wider = open & (ext | spread);
            if wider == members {
                break;
            }
            members = wider;
            on = deal(stream, members);
        }
        let used = members.count_ones();
        let last = on >> 12;
        let reach = (last | last << 1 | last >> 1) & 0xF;
        (on, deal(stream >> used, on), used + on.count_ones(), reach)
    }

    #[test]
    fn column_tables_match_widened_members() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..1_000_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let (open, ext) = (x as u16, (x >> 16) as u16 & (x >> 40) as u16);
            let stream = x.rotate_left(23);
            assert_eq!(
                group(open, ext, stream),
                widened(open, ext, stream),
                "{open:x} {ext:x}"
            );
        }
    }
}
