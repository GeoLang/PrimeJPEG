//! PGX reader and writer (the conformance test format).

use super::pnm::number;
use super::rows::RowSource;
use super::{Samples, Source};
use crate::decode::Component;
use crate::error::{Error, Result};

#[derive(Debug)]
struct Header {
    little: bool,
    bytes: usize,
    start: usize,
    layout: Component,
}

fn header(data: &[u8]) -> Result<Header> {
    let nl = data
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| Error::invalid("PGX", "no header line"))?;
    let header = String::from_utf8_lossy(&data[..nl])
        .replace('+', " + ")
        .replace('-', " - ");
    let t: Vec<&str> = header.split_whitespace().collect();
    if t.len() < 5 || t[0] != "PG" {
        return Err(Error::invalid("PGX", "bad header"));
    }
    let little = t[1] == "LM";
    let (signed, rest) = match t[2] {
        "-" => (true, &t[3..]),
        "+" => (false, &t[3..]),
        _ => (false, &t[2..]),
    };
    if rest.len() < 3 {
        return Err(Error::invalid("PGX", "bad header"));
    }
    let precision = number(rest[0], "PGX")?;
    let width = number(rest[1], "PGX")?;
    let height = number(rest[2], "PGX")?;
    if !(1..=31).contains(&precision) || width == 0 || height == 0 {
        return Err(Error::invalid("PGX", "bad precision or size"));
    }
    let bytes = match precision {
        1..=8 => 1,
        9..=16 => 2,
        _ => 4,
    };
    let n = width as usize * height as usize;
    if data.len() < nl + 1 + n * bytes {
        return Err(Error::Truncated {
            what: "PGX samples",
            offset: data.len(),
        });
    }
    Ok(Header {
        little,
        bytes,
        start: nl + 1,
        layout: Component {
            width,
            height,
            precision: precision as u8,
            signed,
            data: Vec::new(),
        },
    })
}

impl Header {
    fn rows(&self, data: &[u8], y: std::ops::Range<u32>, out: &mut Vec<i32>) {
        let row = self.layout.width as usize * self.bytes;
        let body = &data[self.start + y.start as usize * row..self.start + y.end as usize * row];
        let signed = self.layout.signed;
        // Each width on its own, so that the loops go in vectors.
        match (self.bytes, self.little) {
            (1, _) => match signed {
                true => out.extend(body.iter().map(|&x| i32::from(x as i8))),
                false => out.extend(body.iter().map(|&x| i32::from(x))),
            },
            (2, little) => {
                let v = body.as_chunks::<2>().0;
                let at = out.len();
                out.resize(at + v.len(), 0);
                let o = &mut out[at..];
                match (little, signed) {
                    (true, false) => o
                        .iter_mut()
                        .zip(v)
                        .for_each(|(o, c)| *o = u16::from_le_bytes(*c).into()),
                    (false, false) => o
                        .iter_mut()
                        .zip(v)
                        .for_each(|(o, c)| *o = u16::from_be_bytes(*c).into()),
                    (true, true) => o
                        .iter_mut()
                        .zip(v)
                        .for_each(|(o, c)| *o = i16::from_le_bytes(*c).into()),
                    (false, true) => o
                        .iter_mut()
                        .zip(v)
                        .for_each(|(o, c)| *o = i16::from_be_bytes(*c).into()),
                }
            }
            (_, little) => {
                // Four bytes hold 17 to 31 bits; the top bit of an unsigned value is never set.
                out.extend(body.as_chunks::<4>().0.iter().map(|&c| match little {
                    true => i32::from_le_bytes(c),
                    false => i32::from_be_bytes(c),
                }))
            }
        }
    }
}

/// Reads a PGX file.
pub fn read(data: &[u8]) -> Result<Component> {
    let h = header(data)?;
    let mut v = Vec::new();
    h.rows(data, 0..h.layout.height, &mut v);
    Ok(Component {
        data: v,
        ..h.layout
    })
}

/// PGX rows pulled from the file as they are needed.
#[derive(Debug)]
pub struct Rows {
    data: Source,
    head: Header,
    layout: [Component; 1],
    next: u32,
}

impl Rows {
    /// Reads the header of `data`.
    pub fn new(data: Source) -> Result<Rows> {
        let head = header(&data)?;
        Ok(Rows {
            layout: [head.layout.clone()],
            next: 0,
            data,
            head,
        })
    }
}

impl RowSource for Rows {
    fn layout(&self) -> &[Component] {
        &self.layout
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, _: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        let n = rows.min(self.head.layout.height - self.next);
        out.clear();
        self.head.rows(&self.data, self.next..self.next + n, out);
        self.next += n;
        let row = self.head.layout.width as usize * self.head.bytes;
        self.data
            .consume(self.head.start + self.next as usize * row);
        Ok(n)
    }

    fn interleaved(&self) -> Option<usize> {
        let h = &self.head;
        (!h.layout.signed && (h.bytes == 1 || !h.little)).then_some(h.bytes)
    }

    fn interleaved_whole(&self) -> Option<&[u8]> {
        let l = &self.head.layout;
        let all = l.width as usize * l.height as usize * self.head.bytes;
        self.data.get(self.head.start..self.head.start + all)
    }

    fn read_interleaved(&mut self, rows: u32, out: &mut Vec<u8>) -> Result<u32> {
        let n = rows.min(self.head.layout.height - self.next);
        let row = self.head.layout.width as usize * self.head.bytes;
        let at = self.head.start + self.next as usize * row;
        out.clear();
        out.extend_from_slice(&self.data[at..at + n as usize * row]);
        self.next += n;
        self.data.consume(at + n as usize * row);
        Ok(n)
    }

    fn rewind(&mut self) -> Result<()> {
        self.next = 0;
        self.data.restart();
        Ok(())
    }
}

/// Streams one component as PGX stripe by stripe.
#[derive(Debug)]
pub struct Writer<W> {
    out: W,
    bytes: usize,
    buf: Vec<u8>,
}

impl<W: std::io::Write> Writer<W> {
    /// Writes the header of `height` rows of a component like `first`.
    pub fn new(mut out: W, first: &Component, height: u32) -> Result<Self> {
        let sign = if first.signed { '-' } else { '+' };
        let (p, w) = (first.precision, first.width);
        writeln!(out, "PG ML {sign}{p} {w} {height}")?;
        Ok(Writer {
            out,
            bytes: match p {
                0..=8 => 1,
                9..=16 => 2,
                _ => 4,
            },
            buf: Vec::new(),
        })
    }

    /// Appends the rows of `stripe`.
    pub fn rows(&mut self, stripe: &Component) -> Result<()> {
        let b = self.bytes;
        self.buf.clear();
        for &v in &stripe.data {
            self.buf.extend_from_slice(&v.to_be_bytes()[4 - b..]);
        }
        self.out.write_all(&self.buf)?;
        Ok(())
    }

    /// Flushes the rows written and returns the sink.
    pub fn finish(mut self) -> Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Writes a component as PGX.
pub fn write(c: &Component) -> Vec<u8> {
    let mut w = Writer::new(Vec::new(), c, c.height).expect("writes to memory");
    w.rows(c).expect("writes to memory");
    w.out
}
