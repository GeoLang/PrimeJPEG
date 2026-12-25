# Changelog

## Unreleased

- 2026-12-22: Decoding from an `io::Source` on Linux 7.0 and 7.1 no longer gives zeros or wrong
  pixels now and then. Those kernels can free a page table still in use when 2 MiB of a mapping
  or more is dropped in one call, so a `Source` now drops 1 MiB at a time. Linux 7.1.9 fixes it.
- A small JP2 or JPX file can no longer make parsing take gigabytes: the palette, component
  depths and mapping, colour specifications, channel definitions, pixel formats, registrations
  and link URLs are shared between the codestreams and layers that use them, not copied for each.
  `CodestreamHeader`, `Layer`, `Jp2::colours` and `Stream::External` hold them in `Arc`, and
  `Layer::registration` is a `Registrations`.
- `set_memory_limit` also covers the headers a Compositing Layer Extensions box repeats,
  codestreams joined from fragments, and channels rendered through a component mapping or from
  several codestreams.
- `libopenjp2` requests huge pages at an aligned address for its decoded components. The request
  failed before, so Linux mapped them 4 KB at a time.
- `libopenjp2` writes to each huge page of its decoded components from one thread before decoding,
  so Linux clears it once. Threads that wrote to a new page together each cleared a copy.
- `Document::walk_view` goes straight to the tiles of a region when the file has TLM markers. It
  checks each tile-part header it reads, and walks the whole file with a warning when the TLM
  lengths do not match.
- The command-line tool and the Python and Node.js packages read only the tile-part headers that
  a region decode needs. Damage elsewhere in the file is then not reported.
- This version is licensed under AGPL 3.0 (`LICENSE`). The code from
  https://github.com/alam00000/PrimeJPEG stays under Apache 2.0. `NOTICE` has both
  licenses.

## 0.1.5

- PrimeJPEG is now licensed under Apache 2.0 only, with a root `NOTICE` file and package metadata.
  Releases up to 0.1.4 stay available under MIT or Apache 2.0.
- `libopenjp2` now decodes straight into OpenJPEG component buffers using `Document::decode_view_planes`
  and SIMD `i32` packing (AVX2, SSE4.1, NEON), removes redundant tile-damage checks and quadratic
  tile scans, and streams regions/tile-parts lazily on seekable streams (up to 4.6x faster on
  classic JPEG 2000 and 3.3x faster on HTJ2K at 8 threads, with lower median peak memory).
- Added concurrent host-thread pool caching and fallback serialization so callers such as GDAL
  workers do not contend when invoking `opj_codec_set_threads` concurrently.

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
