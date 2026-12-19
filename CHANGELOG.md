# Changelog

## Unreleased

- PrimeJPEG is now licensed under Apache 2.0 only. Releases up to 0.1.4 stay available under MIT
  or Apache 2.0.

## 0.1.4

- A file that declares many quality layers over a few bytes of data no longer makes the decoder
  hang or run out of memory.
- A raw layout naming billions of components is refused before any memory is taken for it.
- A comment is written whole up to the 65,531 bytes its segment holds, where it was cut at 65,000.
- `libopenjp2` reports the colour space once the header is read, as OpenJPEG does, so that
  programs which size their output from it open paletted files.

## 0.1.3

- The WebAssembly package decodes on threads: `initThreads()` starts a pool of web workers when
  called from a worker of a cross-origin isolated page, and leaves everything on the calling
  thread anywhere else. The package holds a build with threads and one without, and loads the
  one the page can run.

## 0.1.2

- Usage guides on the crate pages of the command-line tool, the C library and `libopenjp2`.

## 0.1.1

- The Node.js package ships prebuilt binaries, and each release carries the command-line tool
  and the C library for Linux, macOS and Windows.
- Examples on the crate's front page, and a description for every item of the C API and in
  `primejpeg.h`.

## 0.1.0

First public release.

- Decoding of JPEG 2000 Part 1, HTJ2K (Part 15) and Part 2 codestreams and JP2/JPX files.
- Encoding of JPEG 2000 Part 1 and Part 2, lossless and lossy, with rate control by size,
  slope, PSNR or ratio.
- `libopenjp2`, a drop-in replacement for OpenJPEG 2.5's library.
- The `primejpeg` command-line tool, and C, Python, Node.js, WebAssembly, Java, .NET, Go and Swift
  bindings.
