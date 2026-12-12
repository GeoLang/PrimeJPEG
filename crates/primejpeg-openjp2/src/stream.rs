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
    free: FreeFn,
    user: *mut c_void,
    length: u64,
    input: bool,
    path: Option<PathBuf>,
}

impl Stream {
    pub(crate) unsafe fn read_all(&mut self) -> Result<Source, String> {
        if let Some(p) = &self.path {
            return Source::open(p).map_err(|e| format!("{}: {e}", p.display()));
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
pub extern "C" fn opj_stream_set_skip_function(_p: *mut c_void, _f: SkipFn) {}

#[unsafe(no_mangle)]
pub extern "C" fn opj_stream_set_seek_function(_p: *mut c_void, _f: SeekFn) {}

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
