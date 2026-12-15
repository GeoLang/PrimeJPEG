---
title: Decoding
description: Decode JPEG 2000 and HTJ2K files with the primejpeg tool, whole or in part.
---

```sh
primejpeg decode <input> <output> [options]
```

`decode` reads any JPEG 2000 or HTJ2K file and writes a picture. The extension of the output picks its format.

```sh
primejpeg decode picture.jp2 picture.png
```

| Extension | Format |
|---|---|
| `.png` | PNG, 8 or 16 bits |
| `.tif`, `.tiff` | TIFF. `.btf` or `--bigtiff` for files over 4 GB. |
| `.bmp`, `.tga` | BMP, TGA |
| `.ppm`, `.pgm`, `.pbm`, `.pam`, `.pfm` | The PNM family |
| `.pgx`, `.yuv`, `.raw` | PGX, planar YUV, raw samples |

## Examples

```sh
# Half size, quarter size
primejpeg decode big.jp2 half.png --reduce 1
primejpeg decode big.jp2 quarter.png --reduce 2

# A 1024 x 1024 area starting at (4096, 4096)
primejpeg decode big.jp2 part.png --region 4096,4096,1024,1024

# The same area at a quarter of the size: a 256 x 256 picture
primejpeg decode big.jp2 part.png --region 4096,4096,1024,1024 --reduce 2

# Exactly 300 x 300, resampled from the nearest size up
primejpeg decode big.jp2 icon.png --scale 300x300

# Turned a quarter turn
primejpeg decode scan.jp2 upright.png --rotate 90

# A compressed TIFF
primejpeg decode scan.jp2 scan.tif --deflate

# One file per channel: bands_0.png, bands_1.png, ...
primejpeg decode bands.jp2 bands.png --split

# Refuse a damaged file instead of recovering what is left
primejpeg decode upload.jp2 out.png --strict
```

## Part of a picture

Only what the options ask for is decoded, so these are fast on large files.

| Flag | What it does |
|---|---|
| `--region X,Y,W,H` | This area of the full-resolution picture |
| `--reduce N` | Discard the N highest resolutions: each halves the width and height |
| `--size WxH` | The smallest resolution that is at least W by H |
| `--scale F` or `--scale WxH` | The picture at F times its size, or exactly W by H: decoded at the smallest resolution that is large enough, then resampled |
| `--layers N` | The first N quality layers |
| `--tile N` | Tile N alone |
| `--components C[,C...]` | These components, without colour conversion |
| `--bytes N` or `--rate R` | Only the first N bytes of the codestream, or R bits per pixel of it |

## Orientation

| Flag | What it does |
|---|---|
| `--rotate 90\|180\|270` | Rotate |
| `--flip h\|v` | Flip across or down |
| `--transpose` | Swap rows and columns |

They apply in the order given.

## What is written

| Flag | What it does |
|---|---|
| `--bits N[,N...]` | Rescale each component to N bits. `Nc` clips instead. The last value repeats. |
| `--force-rgb` | Write grey as RGB |
| `--no-alpha` | Drop the alpha channel |
| `--upsample` | Expand sub-sampled components to full size |
| `--split` | Write a file per channel, `output_N.ext` |
| `--cmyk` | Keep four CMYK components unconverted |
| `--no-metadata` | Drop ICC profiles, resolution, XMP, EXIF, IPTC and XML |
| `--deflate` | Compress TIFF output |
| `--bigtiff` | Write BigTIFF |
| `--packed` | TIFF integers of 1 to 7 or 9 to 15 bits, stored packed at their own depth |
| `--raw W,H,C,BITS,s\|u[,be\|le]` | Planar raw output in this layout |

## Speed and precision

Lossy (9/7) pictures are decoded in 32-bit floating point by default, with the last level of 8-bit data in 16-bit fixed point. That is faster, and within a hundredth of a decibel of the exact result.

| Flag | What it does |
|---|---|
| `--precise` | Floating point throughout |
| `--exact` | 64-bit floating point |
| `--tolerance E` | Leave undecoded what changes the picture by less than E levels of an 8-bit one. Faster, and for small E not visible. |

## JPX files

| Flag | What it does |
|---|---|
| `--layer N` | Compositing layer N, rendered with its own colour (default 0) |
| `--codestream N` | Codestream N, its components as they are coded |
| `--link-dir DIR[:DIR]` | Directories linked codestreams may be read from. By default, none. |

## Looking inside

| Flag | What it does |
|---|---|
| `--stats` | Print the compressed bytes read for each quality layer and resolution |
| `--index FILE` | Write the tiles, tile-parts and packets of the input, with their positions |
| `--block-stats FILE` | Write a CSV row per code-block: place, missing bit-planes, passes, bytes |
