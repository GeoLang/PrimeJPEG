---
title: Replace OpenJPEG
description: Run programs built for OpenJPEG on PrimeJPEG, without rebuilding them or changing their code.
---

If you already use OpenJPEG, you can switch to PrimeJPEG without touching your code. PrimeJPEG builds its own `libopenjp2` with the same functions and the same file name. Install it, and programs that load OpenJPEG load PrimeJPEG instead.

In our [benchmark](/#benchmarks) the same programs then decode HTJ2K and JPEG 2000 files 3.2 to 4.6 times faster (on 8 threads).

## Before you begin

You need [Rust](https://rustup.rs) 1.89 or newer and a clone of the repository:

```sh
git clone https://github.com/alam00000/PrimeJPEG
cd PrimeJPEG
```

## Try it without installing

Build the library into a folder of its own, and point one program at it. Nothing on your system changes.

```sh
scripts/install-openjp2.sh /tmp/primejpeg
```

Then run any program that uses OpenJPEG with that folder first in its library path. On Linux:

```sh
LD_LIBRARY_PATH=/tmp/primejpeg/lib opj_decompress -i picture.jp2 -o picture.png
```

On macOS the variable is `DYLD_LIBRARY_PATH`.

`opj_decompress` is OpenJPEG's own tool, and it is now running on PrimeJPEG. The same works for anything else linked against `libopenjp2`.

## Install it for everything

When you are happy, install it where OpenJPEG lives:

```sh
scripts/install-openjp2.sh /usr/local
```

This installs the library under the prefix you give, laid out as OpenJPEG lays itself out:

| File | What it is for |
|---|---|
| `lib/libopenjp2.so.7` | The library, under OpenJPEG's own name (`libopenjp2.7.dylib` on macOS) |
| `include/openjpeg-2.5/openjpeg.h` | The header, for programs you compile |
| `lib/pkgconfig/libopenjp2.pc` | So `pkg-config` finds it |
| `lib/cmake/openjpeg-2.5/OpenJPEGConfig.cmake` | So CMake's `find_package(OpenJPEG)` finds it |

`DESTDIR` is honoured, for packaging.

## What works

- **Programs you already have.** Anything linked against OpenJPEG 2.5, including OpenJPEG's own `opj_compress`, `opj_decompress` and `opj_dump`. No rebuild.
- **Programs you compile.** Builds that find OpenJPEG through `pkg-config` or CMake pick up PrimeJPEG the same way.
- **The same API.** The OpenJPEG 2.5 functions (`opj_*`) and `openjpeg.h`.

PrimeJPEG passes 1,754 of the 1,789 tests in OpenJPEG's own test suite that OpenJPEG itself passes. Most of the 35 differences are checks that compare lossy output byte for byte, where the two decoders differ by one level on a few pixels.

## What is different

- **Lossy pixels can differ by one level.** Both results are within what the standard allows. Lossless files decode identically.
- **Damaged files.** The two libraries make different choices about how much of a broken file to recover. PrimeJPEG usually recovers more.

## Getting more speed

The OpenJPEG API was not designed for speed, and going through it costs some. If you can change your code, call PrimeJPEG directly: the [C library](/docs/libraries/c/) is the closest match, and it is the fastest path.

## Go back

The library replaces a file. To return to OpenJPEG, reinstall OpenJPEG's package, or delete the files under the prefix you installed to.
