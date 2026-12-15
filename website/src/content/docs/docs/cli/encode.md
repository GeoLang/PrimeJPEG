---
title: Encoding
description: Encode JPEG 2000 with the primejpeg tool, lossless or to a size or quality.
---

```sh
primejpeg encode <input> <output> [options]
```

`encode` reads a picture and writes JPEG 2000. The extension of the output picks the kind of file.

```sh
primejpeg encode photo.png photo.jp2 --lossless
```

| Output | What it is |
|---|---|
| `.jp2` | A JP2 file: the picture in a wrapper that records its colour space. Use this unless you have a reason not to. |
| `.j2k`, `.j2c` | A bare codestream, for embedding in another format |

The input can be TIFF, BigTIFF, PNG, JPEG, BMP, TGA, PAM, PFM, PBM, PGM, PPM, PGX, YUV or raw samples. Several inputs separated by commas are joined into one picture, in order.

:::note
HTJ2K encoding (`--ht`) is part of [PrimeJPEG Plus](/plus). The open edition encodes classic JPEG 2000 and decodes both.
:::

## Examples

```sh
# Lossless: every pixel kept
primejpeg encode photo.png photo.jp2 --lossless

# One bit per pixel: 24 times smaller than raw 8-bit RGB
primejpeg encode photo.png photo.jp2 --rate 1

# Twenty times smaller than the raw pixels
primejpeg encode photo.png photo.jp2 --ratio 20

# A quality from 0 to 100
primejpeg encode photo.png photo.jp2 --quality 80

# No larger than 500,000 bytes
primejpeg encode photo.png photo.jp2 --max-bytes 500000

# Three quality layers: a rough preview, then two refinements
primejpeg encode photo.png photo.jp2 --rate 0.25,1,2

# A large picture for viewers: tiles, low resolutions first, with index markers
primejpeg encode map.tif map.jp2 --lossless --tiles 1024x1024 --order RPCL --tlm --plt

# Spend the bits on one area: x,y,width,height
primejpeg encode scan.tif scan.jp2 --rate 0.5 --roi rect:800,600,400,300

# Store a note in the file
primejpeg encode photo.png photo.jp2 --lossless --comment "scanned 2026-12-14"
```

## Lossless or lossy

| Flag | What it does |
|---|---|
| `--lossless` | Reversible 5/3 coding. The default when no size or quality is given. |
| `--irreversible` | Irreversible 9/7 coding |

## How small, or how good

Give one of these. Several values make several quality layers.

| Flag | What it does |
|---|---|
| `--rate R[,R...]` | Bits per pixel |
| `--ratio N[,N...]` | Compression ratio |
| `--psnr DB[,DB...]` | PSNR in decibels, checked by decoding |
| `--quality Q` | A quality from 0 to 100 |
| `--qfactor Q` | A quality factor like JPEG's: 50 is moderate, 85 very high |
| `--max-bytes N` | A size limit that overrides every other target |
| `--visual` | Weight subbands by the eye's sensitivity to contrast |

## Structure

| Flag | What it does |
|---|---|
| `--levels N` | Wavelet decomposition levels (default 5) |
| `--tiles WxH` | Tile size |
| `--order LRCP\|RLCP\|RPCL\|PCRL\|CPRL` | Progression order |
| `--layers N` | N quality layers |
| `--blocks WxH` | Code-block size (default 64x64) |
| `--precincts WxH[,WxH...]` | Precinct sizes, from the highest resolution down |
| `--tile-parts R\|L\|C` | Split tile-parts by resolution, layer or component |
| `--modes M[,M...]` | Code-block modes: `BYPASS`, `RESET`, `RESTART`, `CAUSAL`, `ERTERM`, `SEGMARK` |
| `--sop` `--eph` `--tlm` `--plt` | Write these markers |
| `--no-mct` | No colour transform |
| `--subsampling XxY[,XxY...]` | Sub-sampling of each component |
| `--chroma 420` | Store RGB as YCbCr with both chroma planes halved each way |
| `--crop X,Y,W,H` | Encode only this area of the input |

## Regions of interest

```sh
primejpeg encode scan.tif scan.jp2 --rate 0.5 --roi rect:800,600,400,300
```

| Flag | What it does |
|---|---|
| `--roi rect:X,Y,W,H` | A rectangle. Repeatable. |
| `--roi ellipse:CX,CY,RX,RY` | An ellipse |
| `--roi mask:FILE[,T]` | A mask picture: samples above T (0 to 1, default 0.5) are inside |
| `--roi-weight W` | Favour the region in rate control by this weight, instead of shifting it above the background |

## Colour and metadata

| Flag | What it does |
|---|---|
| `--colour SPEC` | The colour specification of a `.jp2`: a named space (`sRGB`, `sYCC`, `grey`, `CMYK`, `CIELab`, ...) or `icc:FILE` |
| `--alpha` | The component after the colour channels is alpha |
| `--comment TEXT` | Add a comment |
| `--xml FILE` | Add FILE as an XML box. Repeatable. |
| `--no-metadata` | Drop ICC profiles, resolution, XMP, EXIF, IPTC and XML |
| `--no-palette` | Code the colours of an indexed picture. By default a lossless `.jp2` keeps its palette. |

## Raw and YUV input

| Flag | What it does |
|---|---|
| `--raw W,H,C,BITS,s\|u[,be\|le]` | Planar raw input in this layout |
| `--size WxH` | Frame size of a raw or YUV file |
| `--pix FORMAT` | `yuv420p`, `yuv422p`, `yuv444p` or `gray`, with `10le` or `16le` for deeper samples |
| `--frame N` | Frame number (default 0) |

## Profiles

`--profile NAME` holds the output to a profile, and refuses to write a stream that would break it.

| Names | For |
|---|---|
| `profile0`, `profile1` | The Part 1 profiles |
| `cinema2k`, `cinema2k-48`, `cinema4k`, `cinema2k-scalable`, `cinema4k-scalable`, `cinema-lts` | Digital cinema |
| `broadcast-single@L`, `broadcast-multi@L`, `broadcast-reversible@6\|7` | Broadcast, at level L |
| `imf2k`, `imf4k`, `imf8k`, and `-rev` forms | IMF |

Profiles with byte or sample-rate limits need `--fps F`. `--rules FILE` takes a profile of your own.

## Part 2

The encoder also writes Part 2 (ISO/IEC 15444-2) extensions: component transforms (`--mct`), point transforms (`--nlt`), DC offsets (`--dco`), other wavelet kernels (`--atk`), single sample overlap (`--sso`) and trellis coded quantization (`--trellis`). Run `primejpeg` with no arguments for their forms.

## Threads

`--threads N` sets the worker threads. The bytes written are the same at any thread count.
