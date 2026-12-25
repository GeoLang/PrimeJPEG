<p align="center">
  <img src="website/public/favicon.svg" width="96" height="96" alt="PrimeJPEG logo">
</p>

<h1 align="center">PrimeJPEG</h1>

> GeoLang's copy of [PrimeJPEG](https://github.com/alam00000/PrimeJPEG) 0.1.5, with the changes listed under Unreleased in the [changelog](CHANGELOG.md). The changes are on the `geolang` branch, and `main` is upstream's main. It is a git dependency of the GeoLang repos and is not published to crates.io.

<p align="center">PrimeJPEG is made by the BentoPDF team and is one of its product offerings.</p>

<p align="center">
  <a href="https://github.com/sponsors/alam00000"><img src="https://img.shields.io/github/sponsors/alam00000?label=Sponsor&logo=githubsponsors" alt="Sponsor"></a>
</p>

A fast, memory-safe JPEG 2000 and HTJ2K codec. In our benchmarks it decodes faster than every other implementation we tested, including Kakadu, and ships a drop-in `libopenjp2` so existing OpenJPEG applications run without recompiling.

This repository holds the open-source edition, licensed under AGPL 3.0, with parts under Apache 2.0. [PrimeJPEG Plus](#primejpeg-plus) is the commercial edition, adding HTJ2K encoding, GPU acceleration, JPIP streaming, video containers, and more.

## Table of Contents

- [Quick Start](#quick-start)
- [Usage](#usage)
  - [CLI](#cli)
  - [Rust](#rust)
  - [Other Languages](#other-languages)
  - [Building and Testing](#building-and-testing)
- [Benchmarks](#benchmarks)
  - [Libraries Tested](#libraries-tested)
  - [Test Setup](#test-setup)
  - [Decoding](#decoding)
  - [Encoding](#encoding)
  - [Damaged Files](#damaged-files)
  - [OpenJPEG Test Suite](#openjpeg-test-suite)
- [Why PrimeJPEG](#why-primejpeg)
  - [Comparison](#comparison)
- [Supported Formats and Capabilities](#supported-formats-and-capabilities)
  - [Codec](#codec)
  - [Image Formats](#image-formats)
  - [Platforms and Bindings](#platforms-and-bindings)
- [OpenJPEG Compatibility](#openjpeg-compatibility)
- [PrimeJPEG Plus](#primejpeg-plus)
- [License and Contributing](#license-and-contributing)

## Quick Start

From a local clone:

```sh
cargo install --path crates/primejpeg-cli

primejpeg decode picture.jp2 picture.png
primejpeg encode picture.ppm picture.j2k --lossless
```

Run `primejpeg` with no arguments to see all subcommands and flags.

## Usage

### CLI

```sh
primejpeg info picture.jp2
primejpeg decode big.jp2 part.png --region 4096,4096,1024,1024 --reduce 2
primejpeg encode picture.ppm picture.jp2 --rate 1,0.5 --order RPCL --tiles 512x512
```

### Rust

```rust
use primejpeg::Document;

let data = std::fs::read("picture.jp2")?;
let doc = Document::parse(&data)?;
let image = doc.decode(&data)?;
```

`primejpeg::api` exposes a higher-level settings API matching what the language bindings wrap.

### Other Languages

| | |
|---|---|
| **C** | `crates/primejpeg-capi` builds `libprimejpeg_capi` with `crates/primejpeg-capi/include/primejpeg.h`; see `examples/decode.c` for a PPM decoder example |
| **Python** | `pip install crates/primejpeg-python`, then `primejpeg.decode(...)` (zero-copy via `numpy.asarray`) |
| **Node.js** | `crates/primejpeg-node` (`npm run build`), includes TypeScript declarations |
| **WebAssembly** | `scripts/build-wasm.sh` builds a WASM package exporting `Decoder` and `encode` |
| **Java** | `bindings/java` (Java 22+) calls the C library through the foreign function API, with no native glue to build; see `Example.java` |
| **.NET** | `bindings/dotnet/PrimeJpeg` (.NET 8+) wraps the C library with P/Invoke; see `Example` (C#) and `VbExample` (Visual Basic) |
| **Go** | `bindings/go` wraps the C library with cgo; see `example/main.go` |
| **Swift** | `bindings/swift` is a Swift package over the C library; see `Sources/Example` |

### Building and Testing

```sh
cargo build --release
scripts/fetch-conformance.sh   # official ISO/IEC 15444-4 conformance suite
scripts/make-fixtures.sh       # small test fixtures (uses OpenJPEG tools if installed)
cargo test --workspace --release
```

## Benchmarks

We tested against 10,000 real-world classic JPEG 2000 and HTJ2K files: scanned books, newspapers, satellite imagery, solar and Mars observations, medical scans, film frames, PDF-embedded images, and conformance/test suites from other JPEG 2000 projects. Nine decoders ran on the full set, and seven encoders ran on a 1,000-image subset across two cloud machines.

Everything needed to reproduce the run (file lists, source URLs, download and build scripts, the benchmark harness, and per-file results) is in [bench](bench).

### Libraries Tested

| Library | Version | Language |
|---|---|---|
| **PrimeJPEG** | **0.1.0** | Rust |
| Kakadu | 8.4.1 | C++ |
| OpenJPEG | 2.5.4 | C |
| Grok | 21.1.0 | C++ |
| OpenJPH | 0.33.0 | C++ |
| OpenHTJ2K | 0.30.0 | C++ |
| j2k | 0.15.0 | Rust |
| hayro-jpeg2000 | 0.5.0 | Rust |

PrimeJPEG open-source results are from latest; HTJ2K encoding was benchmarked on PrimeJPEG Plus latest. For Kakadu, we used its free Linux binaries (`kdu_expand` in fast mode, `kdu_compress` in normal mode).

### Test Setup

- **Hardware:** Google Cloud `c4-standard-16` (Intel Xeon Platinum 8581C) and `c4d-standard-16` (AMD EPYC 9B45), 8 cores each, Ubuntu 24.04.
- **Builds:** Compiled from release source using the optimization flags recommended by each project's build guide.
- **PrimeJPEG as OpenJPEG:** OpenJPEG's own CLI tools dynamically linked against PrimeJPEG's drop-in `libopenjp2` (see [OpenJPEG Compatibility](#openjpeg-compatibility)).
- **Methodology:** One warmup pass followed by a single timed run, tested at 1 thread (pinned to one core) and 8 threads. Each row sums only the files completed by every library in that table so the workload stays identical across columns.

### Decoding

Total time in seconds (lower is better).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/opening-classic-dark.png">
  <img src="bench/charts/opening-classic.png" width="100%" alt="Decoding 8,258 classic JPEG 2000 files on Intel: total seconds per library on 1 and 8 threads">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/opening-htj2k-dark.png">
  <img src="bench/charts/opening-htj2k.png" width="100%" alt="Decoding 1,591 HTJ2K files on Intel: total seconds per library on 1 and 8 threads">
</picture>

#### Full resolution, classic JPEG 2000 (8,258 files)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenHTJ2K | j2k | hayro |
|---|---|---|---|---|---|---|---|---|
| AMD, 1 thread | **1,261 s** | **1,419 s** | 1,665 s | 2,923 s | 1,803 s | 1,938 s | 1,409 s | 2,316 s |
| AMD, 8 threads | **185 s** | **257 s** | 246 s | 739 s | 359 s | 533 s | 318 s | – |
| Intel, 1 thread | **1,479 s** | **1,694 s** | 1,784 s | 3,184 s | 1,932 s | 2,116 s | 1,651 s | 2,891 s |
| Intel, 8 threads | **236 s** | **335 s** | 292 s | 1,553 s | 460 s | 706 s | 440 s | – |

OpenJPH only decodes HTJ2K; hayro-jpeg2000 is single-threaded.

#### Full resolution, HTJ2K (1,591 files)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenJPH | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|---|---|
| AMD, 1 thread | **37 s** | **69 s** | 46 s | 237 s | 73 s | 68 s | 87 s | 92 s |
| AMD, 8 threads | **8.8 s** | **24 s** | 14 s | 72 s | 27 s | – | 43 s | 34 s |
| Intel, 1 thread | **47 s** | **90 s** | 60 s | 300 s | 104 s | 85 s | 114 s | 132 s |
| Intel, 8 threads | **14 s** | **37 s** | 22 s | 121 s | 40 s | – | 73 s | 49 s |

hayro-jpeg2000 does not support HTJ2K; OpenJPH is single-threaded.

#### Quarter resolution, classic JPEG 2000 (7,472 files)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|---|
| AMD, 1 thread | **249 s** | **258 s** | 316 s | 423 s | 339 s | 378 s | 247 s |
| AMD, 8 threads | **44 s** | **47 s** | 59 s | 138 s | 83 s | 134 s | 67 s |
| Intel, 1 thread | **291 s** | **307 s** | 334 s | 464 s | 355 s | 431 s | 280 s |
| Intel, 8 threads | **56 s** | **62 s** | 69 s | 238 s | 107 s | 198 s | 87 s |

Decoded at 1/4 width and height. hayro-jpeg2000 does not support reduced-resolution decoding.

#### Quarter resolution, HTJ2K (1,591 files)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenJPH | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|---|---|
| AMD, 1 thread | **5.5 s** | **7.9 s** | 7.2 s | 23 s | 11 s | 11 s | 17 s | 7.8 s |
| AMD, 8 threads | **2.9 s** | **4.6 s** | 4.9 s | 11 s | 8.0 s | – | 15 s | 5.2 s |
| Intel, 1 thread | **6.8 s** | **10 s** | 8.9 s | 29 s | 14 s | 16 s | 27 s | 10 s |
| Intel, 8 threads | **4.3 s** | **6.8 s** | 6.7 s | 20 s | 11 s | – | 28 s | 8.1 s |

Decoded at 1/4 width and height; OpenJPH is single-threaded.

#### 1024 × 1024 center region (4,224 files)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|---|
| AMD, 1 thread | **93 s** | **102 s** | 122 s | 204 s | 138 s | 156 s | 130 s |
| AMD, 8 threads | **20 s** | **26 s** | 28 s | 94 s | 44 s | 73 s | 37 s |
| Intel, 1 thread | **108 s** | **122 s** | 133 s | 249 s | 152 s | 186 s | 152 s |
| Intel, 8 threads | **26 s** | **35 s** | 34 s | 143 s | 58 s | 113 s | 51 s |

Center 1024 × 1024 crop of images at least 2048 × 2048. OpenJPH and hayro-jpeg2000 do not support region decoding.

#### Memory usage and accuracy

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenJPH | OpenHTJ2K | j2k | hayro |
|---|---|---|---|---|---|---|---|---|---|
| Median peak memory | **10 MB** | **40 MB** | 9 MB | 43 MB | 35 MB | 10 MB | 20 MB | 36 MB | 81 MB |
| Files decoded | **10,000 of 10,000** | **9,998 of 10,000** | 9,999 of 10,000 | 9,997 of 10,000 | 9,963 of 10,000 | 1,598 of 1,598 | 9,998 of 10,000 | 9,875 of 10,000 | 8,399 of 8,402 |
| Matches majority output | **9,998 of 10,000** | **9,996 of 9,996** | 9,699 of 9,997 | 9,995 of 9,995 | 9,905 of 9,961 | 1,598 of 1,598 | 9,995 of 9,996 | 8,465 of 8,778 | 6,363 of 6,388 |

Peak memory is the median peak while decoding a full image on 1 thread. "Matches majority output" counts files where a decoder's output is within 1 sample level of the majority of decoders. OpenJPH covers HTJ2K only and hayro-jpeg2000 covers classic only (and always outputs 8-bit samples, so it is only compared on 8-bit inputs). On two conformance files (`p0_06.j2k` and `file2.jp2`), decoders split into two groups, so those two are omitted from the other decoders' agreement counts.

PrimeJPEG leads every timed decoding row except single-threaded quarter-resolution classic, where `j2k` is slightly ahead (247 s vs 249 s on AMD; 280 s vs 291 s on Intel). Median memory use is 10 MB, right alongside Kakadu (9 MB). On `p0_06.j2k`, every decoder including PrimeJPEG stays within standard error bounds; on `file2.jp2`, OpenJPEG, OpenHTJ2K, and Kakadu match PrimeJPEG.

### Encoding

Total time in seconds (lower is better). Lossless runs are verified bit-exact on round-trip; lossy runs target the same file size and are measured by PSNR against the source (higher is better).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/saving-classic-lossless-dark.png">
  <img src="bench/charts/saving-classic-lossless.png" width="100%" alt="Classic JPEG 2000 lossless encoding on Intel: total seconds per library on 1 and 8 threads">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/saving-classic-lossy-dark.png">
  <img src="bench/charts/saving-classic-lossy.png" width="100%" alt="Classic JPEG 2000 lossy encoding on Intel: total seconds per library on 1 and 8 threads">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/saving-htj2k-lossless-dark.png">
  <img src="bench/charts/saving-htj2k-lossless.png" width="100%" alt="HTJ2K lossless encoding on Intel: total seconds per library on 1 and 8 threads">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/saving-htj2k-lossy-dark.png">
  <img src="bench/charts/saving-htj2k-lossy.png" width="100%" alt="HTJ2K lossy encoding on Intel: total seconds per library on 1 and 8 threads">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/quality-dark.png">
  <img src="bench/charts/quality.png" width="100%" alt="Average PSNR for size-matched lossy encoding, classic JPEG 2000 and HTJ2K">
</picture>

#### Classic lossless (953 files)

| | **PrimeJPEG** | Kakadu | OpenJPEG | Grok | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|
| AMD, 1 thread | **360 s** | 749 s | 964 s | 796 s | 932 s | 700 s |
| AMD, 8 threads | **52 s** | 103 s | 168 s | 127 s | 232 s | 155 s |
| Intel, 1 thread | **391 s** | 789 s | 1,041 s | 856 s | 1,100 s | 841 s |
| Intel, 8 threads | **67 s** | 115 s | 221 s | 149 s | 352 s | 210 s |
| Total size | **5,771 MB** | 5,770 MB | 5,749 MB | 5,749 MB | 5,749 MB | 5,771 MB |
| Failed or crashed | **0** | 8 | 0 | 0 | 0 | 0 |

#### Classic lossy (923 files)

| | **PrimeJPEG** | Kakadu | OpenJPEG | Grok | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|
| AMD, 1 thread | **100 s** | 148 s | 403 s | 272 s | 339 s | 537 s |
| AMD, 8 threads | **20 s** | 25 s | 87 s | 55 s | 112 s | 122 s |
| Intel, 1 thread | **117 s** | 162 s | 448 s | 312 s | 422 s | 686 s |
| Intel, 8 threads | **32 s** | 31 s | 122 s | 70 s | 179 s | 174 s |
| Average PSNR | **47.22 dB** | 46.89 dB | 46.83 dB | 47.20 dB | 46.70 dB | 46.68 dB |
| Failed or crashed | **0** | 8 | 0 | 0 | 0 | 120 |

#### HTJ2K lossless (953 files)

| | **PrimeJPEG Plus** | Kakadu | Grok | OpenJPH | OpenHTJ2K | j2k |
|---|---|---|---|---|---|---|
| AMD, 1 thread | **25 s** | 26 s | 170 s | 115 s | 173 s | 161 s |
| AMD, 8 threads | **10 s** | 11 s | 50 s | – | 123 s | 82 s |
| Intel, 1 thread | **39 s** | 39 s | 202 s | 135 s | 291 s | 258 s |
| Intel, 8 threads | **22 s** | 22 s | 66 s | – | 233 s | 131 s |
| Total size | **6,388 MB** | 6,390 MB | 6,378 MB | 6,367 MB | 6,366 MB | 6,389 MB |
| Failed or crashed | **0** | 8 | 0 | 0 | 0 | 0 |

#### HTJ2K lossy (915 files)

| | **PrimeJPEG Plus** | Kakadu | OpenHTJ2K | j2k |
|---|---|---|---|---|
| AMD, 1 thread | **24 s** | 18 s | 138 s | 186 s |
| AMD, 8 threads | **9.3 s** | 8.1 s | 86 s | 65 s |
| Intel, 1 thread | **35 s** | 25 s | 217 s | 325 s |
| Intel, 8 threads | **21 s** | 15 s | 154 s | 113 s |
| Average PSNR | **44.62 dB** | 44.11 dB | 44.87 dB | 44.41 dB |
| Failed or crashed | **0** | 30 | 0 | 108 |

"Failed or crashed" totals failures across all four configurations (both machines, 1 and 8 threads). HTJ2K encoding is part of PrimeJPEG Plus; OpenJPH is single-threaded, and Grok and OpenJPH do not support rate-targeted HTJ2K encoding.

For classic lossless encoding, PrimeJPEG is roughly 2× faster than Kakadu (2.08× / 1.98× on AMD, 2.02× / 1.72× on Intel), while OpenJPEG, Grok, OpenHTJ2K, and OpenJPH produce 0.2%–0.4% smaller files. On classic lossy, PrimeJPEG is faster on AMD (1 and 8 threads) and Intel 1-thread, essentially tied with Kakadu on Intel 8-thread (32 s vs 31 s), and achieves the highest mean PSNR (47.22 dB, with Grok at 47.20 dB).

On HTJ2K lossless, PrimeJPEG Plus matches Kakadu across the board (25 s vs 26 s and 10 s vs 11 s on AMD; 39 s vs 39 s and 22 s vs 22 s on Intel). On HTJ2K lossy, Kakadu is faster (18 s vs 24 s and 8.1 s vs 9.3 s on AMD; 25 s vs 35 s and 15 s vs 21 s on Intel), though both sit well ahead of the other HTJ2K encoders. PrimeJPEG Plus now runs single-pass HTJ2K encoding (4–8× faster than our initial run), trading 0.5 dB of PSNR, which still puts it 0.51 dB above Kakadu and 0.21 dB above j2k (behind OpenHTJ2K).

Every file encoded by PrimeJPEG decodes cleanly in the other libraries with matching output (within normal lossy rounding variance), with two quirks on Kakadu's side: Kakadu crashed on 4 files under 8 threads (3 of which also crash Kakadu on the original inputs), and it diverged from PrimeJPEG and the other four decoders on two near-blank pages compressed to 2,200:1 and 6,000:1 in HTJ2K.

### Damaged Files

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/damaged-dark.png">
  <img src="bench/charts/damaged.png" width="100%" alt="Damaged files: crashes, hangs, and successfully decoded images per library">
</picture>

#### 1,983 malformed / corrupted files (single-threaded)

| | **PrimeJPEG** | **PrimeJPEG as OpenJPEG** | Kakadu | OpenJPEG | Grok | OpenJPH | OpenHTJ2K | j2k | hayro |
|---|---|---|---|---|---|---|---|---|---|
| AMD: crashed | **0** | **0** | 0 | 0 | 0 | 0 | 1 | 1 | 6 |
| AMD: hung | **0** | **0** | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Intel: crashed | **0** | **0** | 0 | 0 | 0 | 0 | 0 | 1 | 6 |
| Intel: hung | **0** | **0** | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| Decoded an image | **1,806** | **1,109** | 1,675 | 848 | 1,715 | 188 | 1,464 | 684 | 1,098 |

This set combines 183 malformed files from OpenJPEG's own test suite with 1,800 corrupted copies from the main corpus (truncated streams, bit flips, zeroed byte ranges, modified headers, and overwritten codeblocks). PrimeJPEG had zero crashes or hangs and recovered an image from more files than any other decoder.

### OpenJPEG Test Suite

Running OpenJPEG's test suite against PrimeJPEG's `libopenjp2` passes 1,754 of the 1,789 tests that OpenJPEG itself passes. Most of the 35 differences are byte-exact reference checks where lossy decodes differ by 1 sample level on a handful of pixels (PrimeJPEG tracks a 64-bit reference more closely) or lossy encodes emit a different codestream at the same size and PSNR. The remaining cases are malformed or edge-case inputs where the two implementations make different recovery decisions.

## Why PrimeJPEG

- **Vectorized pipeline:** The wavelet transform, HTJ2K block decoder, color transforms, and pixel conversion use hand-written AVX2, AVX-512, and NEON code selected at runtime, so a single binary runs fast on any CPU.
- **Multi-threaded:** Uses every available core, as shown in the 1-thread vs. 8-thread benchmarks above.
- **Memory-safe:** Written in Rust and continuously fuzzed, with configurable memory allocation limits for untrusted inputs.
- **Drop-in OpenJPEG ABI:** Builds `libopenjp2` with the OpenJPEG 2.5 C API so existing binaries and builds work without code changes.

### Comparison

| | PrimeJPEG | OpenJPEG 2.5.4 | Grok 21.1 | Kakadu 8.4 |
|---|---|---|---|---|
| License | AGPL 3.0 and Apache 2.0 | BSD 2-Clause | AGPL 3.0 | Proprietary |
| Language | Rust | C | C++ | C++ |
| HTJ2K decode | Yes | Yes | Yes | Yes |
| HTJ2K encode | PrimeJPEG Plus | No | Yes | Yes |
| Max bit depth | 32-bit | 31-bit | 16-bit | – |
| OpenJPEG ABI | Yes (drop-in) | Yes | No | No |
| GPU support | PrimeJPEG Plus (CUDA, Metal; decode & encode) | No | Paid NVIDIA plugin (encode only) | No |
| Maintenance status | Active | [Marked unmaintained](https://github.com/uclouvain/openjpeg/commit/06bbae8b5d5e57f8c28fe862b80a9464b320e314) (July 2026) | Active | Active |

## Supported Formats and Capabilities

### Codec

| | |
|---|---|
| **Decoding** | JPEG 2000 Part 1 (ISO/IEC 15444-1), HTJ2K (Part 15), and Part 2 extensions: `.j2k`, `.j2c`, `.jp2`, `.jph`, `.jpx` |
| **Partial decoding** | Region-of-interest crops, resolution reduction, quality layer truncation, and component selection without decoding the full codestream |
| **Encoding** | Classic JPEG 2000, lossless (5/3) or lossy (9/7): target size/bpp, target PSNR/quality, multi-layer, tiles, precincts, any progression order, ROI, and Part 2 extensions (component transforms, other wavelets, single-sample overlap) |
| **Bit depths** | 1 to 32 bits per sample |
| **Hardening** | Memory-safe Rust, configurable decoder memory caps, continuous fuzzing |

HTJ2K encoding is available in [PrimeJPEG Plus](#primejpeg-plus).

### Image Formats

Reads and writes TIFF (including BigTIFF and GeoTIFF), PNG, JPEG (decode), BMP, TGA, PNM, PAM, PFM, PGX, YUV, and raw samples, preserving ICC profiles, palettes, and metadata.

### Platforms and Bindings

| | |
|---|---|
| **SIMD** | AVX2 and AVX-512 (x86-64) and NEON (Arm), selected at runtime |
| **Threading** | Multi-threaded across all cores |
| **Bindings** | Rust crate, C API, CLI, Python, Node.js, WebAssembly, Java, .NET, Go, and Swift |

## OpenJPEG Compatibility

`crates/primejpeg-openjp2` builds `libopenjp2` implementing the OpenJPEG 2.5 API (`openjpeg.h`, `opj_*` symbols, `libopenjp2.so.7` on Linux). Use `scripts/install-openjp2.sh` to build and install it alongside `libopenjp2.pc` and `OpenJPEGConfig.cmake`:

```sh
scripts/install-openjp2.sh /usr/local
```

Existing binaries linked against OpenJPEG (including `opj_compress`, `opj_decompress`, and `opj_dump`) run on PrimeJPEG without rebuilding.

## PrimeJPEG Plus

Everything above is open source and included in this repository. PrimeJPEG Plus is the commercial edition built on top of it:

| | Additions in PrimeJPEG Plus |
|---|---|
| **HTJ2K encoding** | Fast Part 15 block encoder (lossless or rate/PSNR/quality-targeted) with identical byte output at any thread count |
| **GPU acceleration** | Decode and encode on NVIDIA (CUDA) and Apple (Metal), or auto-dispatch between CPU and GPU; lossless output is identical across backends |
| **Large-scale & distributed** | Streaming band/tile encoding with bounded memory, distributed encoding across multiple hosts, constant bit rate (CBR), and core and NUMA node pinning |
| **Lossless transcoding & editing** | Zero-recompression edits: change progression orders, precincts, tile-parts, and markers; strip layers, resolutions, or components; re-rate; exact region cropping; lossless rotation/flip; classic ↔ HTJ2K transcoding; merging, stitching, blending, and batch directory operations |
| **JPIP streaming** | Full JPIP server (sessions, TCP/UDP, rate limiting, load balancing, admin UI), caching client, browser viewer, and codestream layout optimization for cloud storage, viewers, and archives so remote readers make fewer, smaller requests |
| **Video & cinema** | Motion JPEG 2000, MXF (OP1a / OP-Atom), AES-128 encrypted D-Cinema picture and sound track files, IMF track files, MP4/MOV reading, MPEG-TS, low-latency live RTP streaming, interlaced video, CBR, and compliance profiles for digital cinema (2K, 4K, scalable, long-term storage), broadcast, and IMF |
| **Extra formats** | OpenEXR (every compression mode and HTJ2K chunks), DPX, DICOM, NITF, HEIF, GMLJP2, and JPX compositions/animations |
| **Support** | Support with guaranteed response times |

For pricing, evaluation builds, or licensing questions, email [contact@bentopdf.com](mailto:contact@bentopdf.com).

## License and Contributing

Copyright 2026 Grok Image Compression Inc.
Copyright 2026 Abdullah Alam (BentoPDF) and contributors.

Licensed under the GNU Affero General Public License, version 3 ([LICENSE](LICENSE)). The code from https://github.com/alam00000/PrimeJPEG is under the Apache License, Version 2.0. [NOTICE](NOTICE) has both licenses. Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in PrimeJPEG is licensed as above without additional terms; see [CONTRIBUTING.md](CONTRIBUTING.md).

Kakadu, Grok, and OpenJPEG are trademarks or product names of their respective owners, referenced here solely for benchmark comparison.
