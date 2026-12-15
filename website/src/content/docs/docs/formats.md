---
title: Formats and features
description: The file formats, JPEG 2000 parts, bit depths, platforms and languages PrimeJPEG supports.
---

A quick answer to "does it handle my file?". For how to use any of it, see the guides.

## Files it reads

PrimeJPEG tells the format from the file's contents, so the extension does not matter.

| Extension | What it is | Decode | Encode |
|---|---|---|---|
| `.jp2`, `.jpg2` | The standard JPEG 2000 file | Yes | Yes |
| `.j2k`, `.j2c`, `.jpc` | A bare codestream, with no wrapper | Yes | Yes |
| `.jph` | An HTJ2K file | Yes | [Plus](/plus) |
| `.jhc` | A bare HTJ2K codestream | Yes | [Plus](/plus) |
| `.jpx`, `.jpf` | The extended file format of Part 2 | Yes | Yes |
| `.jpm` | Compound documents (Part 6) | The first picture inside only | No |
| `.mj2` | Motion JPEG 2000 video | [Plus](/plus) | [Plus](/plus) |

## Standards

| Standard | What it covers | Support |
|---|---|---|
| ISO/IEC 15444-1 (Part 1) | Classic JPEG 2000 | Decode and encode |
| ISO/IEC 15444-15 (Part 15) | HTJ2K, the high-throughput block coder | Decode. Encode in [Plus](/plus). |
| ISO/IEC 15444-2 (Part 2) | Extensions: component transforms, other wavelets, JPX | Decode and encode |

## Decoding

| Feature | Support |
|---|---|
| Lossless (5/3) and lossy (9/7) | Yes |
| Bit depths | 1 to 32 bits per sample, signed or unsigned |
| A region of the picture | Yes |
| A lower resolution | Yes |
| Fewer quality layers | Yes |
| Chosen components | Yes |
| Damaged files | Decoded around by default, or refused with strict mode |
| Memory limits | Yes |

See [Decode a picture](/docs/decode/) and [Decode part of a picture](/docs/partial/).

## Encoding

| Feature | Support |
|---|---|
| Lossless (5/3) and lossy (9/7) | Yes |
| To a size: bits per pixel, a ratio, or a byte limit | Yes |
| To a quality: 0 to 100, or a PSNR | Yes |
| Several quality layers | Yes |
| Tiles, precincts, every progression order | Yes |
| Regions of interest | Yes |
| Profiles: cinema, broadcast, IMF | Yes |
| Part 2: component transforms, other wavelets, single-sample overlap | Yes |
| HTJ2K | [Plus](/plus) |

See [Encode a picture](/docs/encode/).

## Picture formats the command-line tool converts

| Direction | Formats |
|---|---|
| Reads and writes | TIFF (including BigTIFF and GeoTIFF), PNG, BMP, TGA, PNM, PAM, PFM, PGX, YUV and raw samples |
| Reads only | JPEG |

ICC profiles, palettes and metadata are kept.

## Languages

| Language | Package | Install |
|---|---|---|
| Command line | `primejpeg-cli` | `cargo install primejpeg-cli`, or a [release download](/docs/install/) |
| Rust | [`primejpeg`](/docs/libraries/rust/) | `cargo add primejpeg` |
| Python | [`primejpeg`](/docs/libraries/python/) | `pip install primejpeg` |
| Node.js | [`primejpeg`](/docs/libraries/node/) | `npm install primejpeg` |
| Browser | [`primejpeg-wasm`](/docs/libraries/wasm/) | `npm install primejpeg-wasm` |
| C and C++ | [`libprimejpeg_capi`](/docs/libraries/c/) | A [release download](/docs/install/) |
| Java, .NET, Go, Swift | [From the repository](/docs/libraries/others/) | Built from a clone |

## Platforms

| | |
|---|---|
| **Operating systems** | Linux, macOS and Windows |
| **Processors** | x86-64 and Arm (including Apple silicon) |
| **SIMD** | AVX2 and AVX-512 on x86-64, NEON on Arm. The fastest your processor has is chosen when the program runs. |
| **Threads** | Every core, by default |
| **WebAssembly** | Any modern browser, with SIMD, and threads where the page allows them |

## In PrimeJPEG Plus

HTJ2K encoding, GPU acceleration, JPIP streaming, video and cinema formats (Motion JPEG 2000, MXF, D-Cinema, IMF), and more picture formats (OpenEXR, DPX, DICOM, NITF, HEIF). See [PrimeJPEG Plus](/plus).
