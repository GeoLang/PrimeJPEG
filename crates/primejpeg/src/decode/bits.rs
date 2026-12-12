//! Packet header bits as the decoder reads them (T.800 B.10.1): most significant first, with the
//! stuffed bit after a byte of 0xFF skipped.

use crate::error::{Error, Result};

#[derive(Clone)]
/// A reader of packet header bits from `data`, byte `pos` on.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// The byte being read under the one before it, and the bits of it still unread.
    buf: u32,
    ct: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            buf: 0,
            ct: 0,
        }
    }

    /// Takes the next byte; after 0xFF it holds seven bits.
    fn byte_in(&mut self) -> Result<()> {
        let b = *self.data.get(self.pos).ok_or(Error::Truncated {
            what: "packet header",
            offset: self.pos,
        })?;
        self.pos += 1;
        self.buf = (self.buf << 8) & 0xFFFF;
        self.ct = if self.buf == 0xFF00 { 7 } else { 8 };
        self.buf |= b as u32;
        Ok(())
    }

    #[inline]
    pub fn bit(&mut self) -> Result<bool> {
        if self.ct == 0 {
            self.byte_in()?;
        }
        self.ct -= 1;
        Ok((self.buf >> self.ct) & 1 == 1)
    }

    /// The next `n` bits as a number, first bit highest.
    pub fn bits(&mut self, mut n: u32) -> Result<u32> {
        let mut v = 0u64;
        while n > 0 {
            if self.ct == 0 {
                self.byte_in()?;
            }
            let k = n.min(self.ct);
            self.ct -= k;
            v = (v << k) | ((self.buf >> self.ct) & ((1 << k) - 1)) as u64;
            n -= k;
        }
        Ok(v as u32)
    }

    /// Reads zero bits, `most` of them at most, and the one bit after them if it comes
    /// first; returns how many zeros, and whether the one came.
    #[inline]
    pub fn zeros(&mut self, most: u32) -> Result<(u32, bool)> {
        let mut n = 0;
        while n < most {
            if self.ct == 0 {
                self.byte_in()?;
            }
            let window = self.buf & ((1 << self.ct) - 1);
            let lead = window.leading_zeros() + self.ct - 32;
            let k = lead.min(most - n);
            n += k;
            self.ct -= k;
            if k < lead || n == most {
                break;
            }
            if lead < self.ct + k {
                self.ct -= 1;
                return Ok((n, true));
            }
        }
        Ok((n, false))
    }

    /// Ends the header and returns the place of the byte after it. A header that ends on 0xFF has
    /// one more byte, of stuffing alone.
    pub fn align(&mut self) -> Result<usize> {
        if self.buf & 0xFF == 0xFF {
            self.byte_in()?;
        }
        self.ct = 0;
        self.buf = 0;
        Ok(self.pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_match_single_bits() {
        let data = [
            0xA5, 0xFF, 0x7F, 0x00, 0xFF, 0x01, 0x3C, 0xFF, 0x80, 0x55, 0x12, 0xEE,
        ];
        for widths in [
            &[1, 2, 3, 4, 5, 6, 7, 8][..],
            &[13, 1, 17],
            &[32, 9],
            &[7, 7, 7, 7, 7, 7],
        ] {
            let (mut a, mut b) = (BitReader::new(&data, 0), BitReader::new(&data, 0));
            for &n in widths {
                let one = (0..n).try_fold(0u32, |v, _| Ok::<_, Error>((v << 1) | a.bit()? as u32));
                assert_eq!(one.ok(), b.bits(n).ok(), "{widths:?} at {n}");
            }
            assert_eq!(a.align().ok(), b.align().ok());
        }
    }

    #[test]
    fn zero_runs_match_single_bits() {
        let data = [
            0x00, 0x01, 0xFF, 0x00, 0x80, 0x00, 0x00, 0x10, 0xFF, 0x7F, 0x03, 0x00,
        ];
        for most in [1, 2, 5, 9, 16, 40] {
            let (mut a, mut b) = (BitReader::new(&data, 0), BitReader::new(&data, 0));
            loop {
                let mut one = (0, false);
                while one.0 < most {
                    match a.bit() {
                        Ok(true) => {
                            one.1 = true;
                            break;
                        }
                        Ok(false) => one.0 += 1,
                        Err(_) => break,
                    }
                }
                let run = b.zeros(most);
                if run.is_err() {
                    break;
                }
                assert_eq!(Ok(one), run.map_err(|_| ()), "most {most}");
            }
        }
    }
}
