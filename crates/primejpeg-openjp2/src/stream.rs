//! The OpenJPEG API's stream: read and write callbacks with a user pointer, or a file.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::ptr;

use primejpeg::io::Source;

use crate::types::{FreeFn, ReadFn, SeekFn, SkipFn, WriteFn};

const FAIL: usize = usize::MAX;

#[derive(Debug)]
pub(crate) struct Stream {
    read: ReadFn,
    write: WriteFn,
    skip: SkipFn,
    seek: SeekFn,
    free: FreeFn,
    user: *mut c_void,
    length: u64,
    input: bool,
    path: Option<PathBuf>,
}

/// The main header prefix of a seekable stream, before any tile-part bytes are read.
#[derive(Debug, Clone)]
pub(crate) struct HeaderPrefix {
    /// Bytes `0..first_sot` of the stream (or up to EOF if no tile-parts precede it).
    pub(crate) bytes: Vec<u8>,
    /// Offset of the J2K codestream inside `bytes`.
    pub(crate) cs_offset: usize,
    /// If the file is wrapped in JP2, offset of the `jp2c` box header in `bytes` and whether
    /// its length field occupies 16 bytes (extended length) instead of 8.
    pub(crate) jp2c_box: Option<(usize, bool)>,
    /// Stream offset of the first `SOT` marker, or `None` if the prefix reached EOC/EOF.
    pub(crate) first_sot: Option<u64>,
}

/// Location of a single tile-part in a seekable stream.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileSpan {
    pub(crate) tile: u16,
    pub(crate) part: u8,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

impl Stream {
    pub(crate) fn is_seekable(&self) -> bool {
        self.path.is_none() && self.seek.is_some() && self.read.is_some()
    }

    pub(crate) unsafe fn seek_to(&mut self, pos: u64) -> Result<(), String> {
        let seek = self.seek.ok_or("stream has no seek function")?;
        let Ok(off) = i64::try_from(pos) else {
            return Err("stream offset overflow".into());
        };
        // SAFETY: the stream's seek callback with its user pointer (`OPJ_TRUE != 0`).
        if unsafe { seek(off, self.user) } == 0 {
            return Err("stream seek failed".into());
        }
        Ok(())
    }

    /// Reads up to `dst.len()` bytes starting at stream offset `pos`.
    pub(crate) unsafe fn read_at(&mut self, pos: u64, dst: &mut [u8]) -> Result<usize, String> {
        // SAFETY: caller holds exclusive access to `self`.
        unsafe { self.seek_to(pos) }?;
        let read = self.read.ok_or("stream has no read function")?;
        let mut total = 0;
        while total < dst.len() {
            let rem = &mut dst[total..];
            // SAFETY: `rem` is valid for `rem.len()` writable bytes.
            let n = unsafe { read(rem.as_mut_ptr().cast(), rem.len(), self.user) };
            if n == FAIL || n == 0 {
                break;
            }
            total += n.min(rem.len());
        }
        Ok(total)
    }

    /// Reads only JP2 header boxes and the J2K main header from a seekable custom stream,
    /// stopping at the first `SOT` marker so opening headers skips reading tile bodies.
    pub(crate) unsafe fn read_header_prefix(&mut self) -> Result<Option<HeaderPrefix>, String> {
        if !self.is_seekable() {
            return Ok(None);
        }
        let max_len = if self.length == 0 {
            u64::MAX
        } else {
            self.length
        };
        let read_exact_opt = |s: &mut Self, pos: u64, buf: &mut [u8]| -> Result<bool, String> {
            // SAFETY: valid exclusive access to `s`.
            let n = unsafe { s.read_at(pos, buf) }?;
            Ok(n == buf.len())
        };
        let mut head = [0u8; 12];
        // SAFETY: seeking to start of stream.
        let n0 = unsafe { self.read_at(0, &mut head) }?;
        if n0 < 2 {
            return Ok(None);
        }
        let mut prefix = Vec::with_capacity(16 << 10);
        let mut pos: u64 = 0;
        let mut jp2c_box = None;
        const MAX_HEAD: usize = 8 << 20;

        if head[..2] != [0xFF, 0x4F] {
            if n0 < 12 || &head[..8] != b"\x00\x00\x00\x0CjP  " {
                return Ok(None);
            }
            let mut saw_jp2h = false;
            loop {
                if pos >= max_len || prefix.len() > MAX_HEAD {
                    return Ok(None);
                }
                let mut bh = [0u8; 16];
                // SAFETY: reading 8 or 16 byte box header.
                let bn = unsafe { self.read_at(pos, &mut bh[..8]) }?;
                if bn < 8 {
                    return Ok(None);
                }
                let lbox = u32::from_be_bytes([bh[0], bh[1], bh[2], bh[3]]) as u64;
                let (hlen, blen) = match lbox {
                    1 => {
                        // SAFETY: reading extended 64-bit box length.
                        if !read_exact_opt(self, pos + 8, &mut bh[8..16])? {
                            return Ok(None);
                        }
                        (
                            16usize,
                            u64::from_be_bytes(bh[8..16].try_into().unwrap()),
                        )
                    }
                    0 => (8usize, max_len.saturating_sub(pos)),
                    n => (8usize, n),
                };
                if blen < hlen as u64 {
                    return Ok(None);
                }
                let btype = &bh[4..8];
                if btype == b"jp2c" {
                    if !saw_jp2h {
                        return Ok(None);
                    }
                    let box_off = prefix.len();
                    prefix.extend_from_slice(&bh[..hlen]);
                    jp2c_box = Some((box_off, hlen == 16));
                    pos += hlen as u64;
                    break;
                }
                if btype == b"jp2h" {
                    saw_jp2h = true;
                }
                let Ok(len_usize) = usize::try_from(blen) else {
                    return Ok(None);
                };
                if len_usize > MAX_HEAD || prefix.len() + len_usize > MAX_HEAD {
                    return Ok(None);
                }
                let start = prefix.len();
                prefix.resize(start + len_usize, 0);
                if !read_exact_opt(self, pos, &mut prefix[start..start + len_usize])? {
                    return Ok(None);
                }
                pos += blen;
            }
        }

        let cs_offset = prefix.len();
        // Buffered sequential scan from `pos` through SOC + main header marker segments.
        // SAFETY: seeking to start of codestream.
        unsafe { self.seek_to(pos) }?;
        let read_fn = self.read.ok_or("stream has no read function")?;
        let mut buf = Vec::with_capacity(16 << 10);
        let mut filled = 0usize;
        let fill_min = |s: &mut Self, buf: &mut Vec<u8>, at: &mut usize, need: usize| -> bool {
            while buf.len() - *at < need {
                if *at > 0 {
                    buf.drain(..*at);
                    *at = 0;
                }
                let prev = buf.len();
                let want = (16 << 10).max(need);
                if prev + want > MAX_HEAD {
                    return false;
                }
                buf.resize(prev + want, 0);
                // SAFETY: reading from sequential cursor inside `buf`.
                let n = unsafe { read_fn(buf[prev..].as_mut_ptr().cast(), want, s.user) };
                if n == FAIL || n == 0 {
                    buf.truncate(prev);
                    return buf.len() - *at >= need;
                }
                buf.truncate(prev + n.min(want));
            }
            true
        };

        if !fill_min(self, &mut buf, &mut filled, 2) || buf[filled..filled + 2] != [0xFF, 0x4F] {
            return Ok(None);
        }
        prefix.extend_from_slice(&buf[filled..filled + 2]);
        filled += 2;
        pos += 2;

        let mut first_sot = None;
        loop {
            if prefix.len() > MAX_HEAD || pos >= max_len {
                return Ok(None);
            }
            if !fill_min(self, &mut buf, &mut filled, 2) {
                break;
            }
            let marker = u16::from_be_bytes([buf[filled], buf[filled + 1]]);
            if marker >> 8 != 0xFF {
                return Ok(None);
            }
            if marker == 0xFF90 {
                first_sot = Some(pos);
                break;
            }
            if marker == 0xFFD9 {
                prefix.extend_from_slice(&buf[filled..filled + 2]);
                break;
            }
            if (0xFF30..=0xFF3F).contains(&marker) {
                prefix.extend_from_slice(&buf[filled..filled + 2]);
                filled += 2;
                pos += 2;
                continue;
            }
            if !fill_min(self, &mut buf, &mut filled, 4) {
                return Ok(None);
            }
            let seg_len = u16::from_be_bytes([buf[filled + 2], buf[filled + 3]]) as usize;
            if seg_len < 2 {
                return Ok(None);
            }
            let total = 2 + seg_len;
            if !fill_min(self, &mut buf, &mut filled, total) {
                return Ok(None);
            }
            prefix.extend_from_slice(&buf[filled..filled + total]);
            filled += total;
            pos += total as u64;
        }
        Ok(Some(HeaderPrefix {
            bytes: prefix,
            cs_offset,
            jp2c_box,
            first_sot,
        }))
    }

    /// Walks `SOT` markers starting at `first_sot` using `seek`, returning `None` if a
    /// tile-part has `Psot == 0` or an unexpected marker that needs a full stream scan.
    pub(crate) unsafe fn scan_tile_parts(
        &mut self,
        first_sot: u64,
    ) -> Result<Option<Vec<TileSpan>>, String> {
        if !self.is_seekable() {
            return Ok(None);
        }
        let max_len = if self.length == 0 {
            u64::MAX
        } else {
            self.length
        };
        let mut spans = Vec::new();
        let mut pos = first_sot;
        let mut sot = [0u8; 12];
        while pos + 2 <= max_len {
            // SAFETY: valid stream handle.
            let n = unsafe { self.read_at(pos, &mut sot) }?;
            if n < 2 || sot[..2] == [0xFF, 0xD9] {
                break;
            }
            if n < 12 || sot[..4] != [0xFF, 0x90, 0x00, 0x0A] {
                return Ok(None);
            }
            let tile = u16::from_be_bytes([sot[4], sot[5]]);
            let psot = u32::from_be_bytes([sot[6], sot[7], sot[8], sot[9]]) as u64;
            let part = sot[10];
            if psot < 14 {
                return Ok(None);
            }
            spans.push(TileSpan {
                tile,
                part,
                offset: pos,
                len: psot,
            });
            let Some(next) = pos.checked_add(psot) else {
                return Ok(None);
            };
            pos = next;
        }
        Ok(Some(spans))
    }

    pub(crate) unsafe fn read_all(&mut self) -> Result<Source, String> {
        if let Some(p) = &self.path {
            return Source::open(p).map_err(|e| format!("{}: {e}", p.display()));
        }
        if self.seek.is_some() {
            // SAFETY: reset cursor after any header prefix reads before reading whole stream.
            unsafe { self.seek_to(0) }?;
        }
        let read = self.read.ok_or("stream has no read function")?;
        let limit = match self.length {
            0 => u64::MAX,
            n => n,
        };
        let mut out = Vec::new();
        let mut chunk = vec![0u8; 1 << 20];
        while (out.len() as u64) < limit {
            let want = chunk.len().min((limit - out.len() as u64) as usize);
            // SAFETY: the stream's read callback with the pointer the stream was given, and a
            // buffer of `want` bytes.
            let n = unsafe { read(chunk.as_mut_ptr().cast(), want, self.user) };
            if n == FAIL || n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n.min(want)]);
        }
        if out.is_empty() {
            return Err("stream is empty".into());
        }
        Ok(Source::from(out))
    }

    pub(crate) unsafe fn write_all(&mut self, mut data: &[u8]) -> Result<(), String> {
        let write = self.write.ok_or("stream has no write function")?;
        while !data.is_empty() {
            // SAFETY: the stream's write callback with the pointer the stream was given, and
            // `data.len()` bytes to read.
            let n = unsafe { write(data.as_ptr() as *mut c_void, data.len(), self.user) };
            if n == FAIL || n == 0 {
                return Err("stream write failed".into());
            }
            data = &data[n.min(data.len())..];
        }
        Ok(())
    }
}

pub(crate) unsafe fn stream<'a>(p: *mut c_void) -> Option<&'a mut Stream> {
    // SAFETY: the caller's contract: `p` is null or a stream this library made, in no other use.
    unsafe { p.cast::<Stream>().as_mut() }
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_stream_create(_buffer: usize, input: c_int) -> *mut c_void {
    Box::into_raw(Box::new(Stream {
        read: None,
        write: None,
        skip: None,
        seek: None,
        free: None,
        user: ptr::null_mut(),
        length: 0,
        input: input != 0,
        path: None,
    }))
    .cast()
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_stream_default_create(input: c_int) -> *mut c_void {
    opj_stream_create(1 << 20, input)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_destroy(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    // SAFETY: `p` came from `opj_stream_create*` and by the caller's word is destroyed once.
    let s = unsafe { Box::from_raw(p.cast::<Stream>()) };
    if let Some(f) = s.free {
        // SAFETY: the stream's own callback with its own pointer, for the last time.
        unsafe { f(s.user) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_read_function(p: *mut c_void, f: ReadFn) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) }
        && s.input
    {
        s.read = f;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_write_function(p: *mut c_void, f: WriteFn) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) }
        && !s.input
    {
        s.write = f;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_skip_function(p: *mut c_void, f: SkipFn) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) } {
        s.skip = f;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_seek_function(p: *mut c_void, f: SeekFn) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) } {
        s.seek = f;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_user_data(p: *mut c_void, data: *mut c_void, f: FreeFn) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) } {
        s.user = data;
        s.free = f;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_set_user_data_length(p: *mut c_void, length: u64) {
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    if let Some(s) = unsafe { stream(p) } {
        s.length = length;
    }
}

unsafe fn file<'a>(user: *mut c_void) -> &'a mut File {
    // SAFETY: the caller's contract: `user` is the `File` a file stream was created around.
    unsafe { &mut *user.cast::<File>() }
}

unsafe extern "C" fn file_read(buf: *mut c_void, n: usize, user: *mut c_void) -> usize {
    // SAFETY: by the stream's contract `buf` holds `n` bytes to fill.
    let out = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), n) };
    // SAFETY: `user` is this stream's file.
    match unsafe { file(user) }.read(out) {
        Ok(0) | Err(_) => FAIL,
        Ok(k) => k,
    }
}

unsafe extern "C" fn file_write(buf: *mut c_void, n: usize, user: *mut c_void) -> usize {
    // SAFETY: by the stream's contract `buf` holds `n` bytes.
    let data = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), n) };
    // SAFETY: `user` is this stream's file.
    match unsafe { file(user) }.write_all(data) {
        Ok(()) => n,
        Err(_) => FAIL,
    }
}

unsafe extern "C" fn file_free(user: *mut c_void) {
    // SAFETY: `user` is the box a file stream was created around, freed once with the stream.
    drop(unsafe { Box::from_raw(user.cast::<File>()) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_create_file_stream(
    name: *const c_char,
    buffer: usize,
    input: c_int,
) -> *mut c_void {
    if name.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `name` is not null here, and by the caller's word a string ending in a NUL.
    let Ok(path) = unsafe { CStr::from_ptr(name) }.to_str() else {
        return ptr::null_mut();
    };
    let opened = if input != 0 {
        File::open(path)
    } else {
        File::create(path)
    };
    let Ok(f) = opened else {
        return ptr::null_mut();
    };
    let length = f.metadata().map_or(0, |m| m.len());
    let p = opj_stream_create(buffer, input);
    // SAFETY: `opj_stream_create` has just returned `p`, a stream.
    let s = unsafe { &mut *p.cast::<Stream>() };
    s.read = Some(file_read);
    s.write = Some(file_write);
    s.free = Some(file_free);
    s.user = Box::into_raw(Box::new(f)).cast();
    if input != 0 {
        s.length = length;
        s.path = Some(PathBuf::from(path));
    }
    p
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_stream_create_default_file_stream(
    name: *const c_char,
    input: c_int,
) -> *mut c_void {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { opj_stream_create_file_stream(name, 1 << 20, input) }
}
