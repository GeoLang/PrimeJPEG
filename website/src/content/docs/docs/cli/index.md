---
title: The command line
description: "The primejpeg tool: look inside a file, decode it, encode one, or process a whole folder."
---

`primejpeg` is one program with three commands. Each takes an input and, for `decode` and `encode`, an output. The extension of the output picks its format.

```sh
primejpeg info picture.jp2                          # what is in the file
primejpeg decode picture.jp2 picture.png            # JPEG 2000 to PNG
primejpeg encode picture.png picture.jp2 --lossless # PNG to JPEG 2000
```

Not installed yet? See [Install](/docs/install/#the-command-line-tool).

## The three commands

| Command | What it does | Page |
|---|---|---|
| `primejpeg info <file>` | Prints what a file holds, without decoding it | Below |
| `primejpeg decode <input> <output>` | Decodes all or part of a picture | [Decoding](/docs/cli/decode/) |
| `primejpeg encode <input> <output>` | Encodes a picture, lossless or to a size or quality | [Encoding](/docs/cli/encode/) |

Run `primejpeg` with no arguments to see every flag.

## Recipes

Copy the one you need.

```sh
# Decode to PNG, TIFF or any other format
primejpeg decode scan.jp2 scan.png
primejpeg decode scan.jp2 scan.tif

# A thumbnail, without decoding the full picture
primejpeg decode huge.jp2 thumbnail.png --reduce 4

# One area of a large picture: x,y,width,height
primejpeg decode huge.jp2 part.png --region 4096,4096,1024,1024

# The smallest size that is at least 800 x 600
primejpeg decode huge.jp2 preview.png --size 800x600

# Encode without losing a pixel
primejpeg encode photo.png photo.jp2 --lossless

# Encode to one bit per pixel
primejpeg encode photo.png photo.jp2 --rate 1

# Encode to a quality from 0 to 100
primejpeg encode photo.png photo.jp2 --quality 80

# Encode a large picture for viewers: tiles, low resolutions first
primejpeg encode map.tif map.jp2 --lossless --tiles 1024x1024 --order RPCL

# Convert a whole folder
primejpeg decode --in-dir scans --out-dir pngs --format png
```

## info

`info` prints a file's structure. It is fast: nothing is decoded.

```sh
primejpeg info picture.jp2
```

```txt title="Output"
file: JP2 family, brand 'jp2 ', compatible 'jp2 '
boxes:
  'jP  ' at 0, 4 bytes
  'ftyp' at 12, 12 bytes
  'jp2h' at 32, 37 bytes
    'ihdr' at 40, 14 bytes
    'colr' at 62, 7 bytes
  'jp2c' at 77, 42684 bytes
image header: 640x480, 3 components, bits 8
codestream 0: jp2c box, 42684 bytes
layer 0: codestreams [0]
  colour: enumerated sRGB (16)
codestream: 42684 bytes, Rsiz 0x0000
image: 640x480 at 0,0
tiles: 1x1 grid of 640x480 at 0,0
component 0: 8 bits, sub-sampling 1x1, size 640x480
component 1: 8 bits, sub-sampling 1x1, size 640x480
component 2: 8 bits, sub-sampling 1x1, size 640x480
coding: 1 layers, LRCP order, 5 levels, code-blocks 64x64, 5/3 reversible wavelet, MCT 1, modes []
quantization: none (reversible), 2 guard bits, 16 step sizes
tile-parts: 1 across 1 of 1 tiles, 42582 bytes of packet data
```

How to read it:

| Line | Tells you |
|---|---|
| `file` and `boxes` | The wrapper around the picture. A bare `.j2k` codestream has none. |
| `image` | The size in pixels |
| `tiles` | How the picture is cut into tiles |
| `component N` | The bit depth of each component, and whether it is sub-sampled |
| `coding` | Quality layers, progression order, wavelet levels, and which wavelet. `5/3 reversible` is lossless; `9/7 irreversible` is lossy. |
| `colour` | The colour space |

| Flag | What it adds |
|---|---|
| `--xml` | The file's XML metadata |
| `--hex N` | The first N bytes of each box, in hexadecimal |
| `--record` | Prints only the `encode` flags that write a file with the same structure, such as `--lossless --levels 5 --blocks 64x64 --order LRCP` |

Give `info` a folder and it describes every file in it, in name order.

## Whole folders

`decode` and `encode` both take a folder in place of a file. `--format` picks the output format.

```sh
primejpeg decode --in-dir scans --out-dir pngs --format png
primejpeg encode --in-dir tiffs --out-dir jp2 --format jp2 --lossless
```

Files are processed in parallel. The tool estimates the memory each needs and stays within a budget: 2048 MiB by default, or `--memory MiB`. Every other flag of `decode` and `encode` works here too, and applies to each file.

The exit code is 1 if any file fails, so a script can tell.

## Threads, memory and damaged files

| Flag | Works with | What it does |
|---|---|---|
| `--threads N` | `decode`, `encode` | Worker threads. The default is one per core. The `PRIMEJPEG_THREADS` environment variable does the same. The bytes written do not depend on it. |
| `--memory MiB` | `decode`, folders | The most memory a decode may allocate, or a whole-folder run may use at once |
| `--strict` | `decode` | Fail on a damaged file instead of decoding what can be recovered |
| `--quiet` | `decode` | Print less |

## Exit codes

`0` when everything worked, `1` when anything failed. Errors go to standard error and name the file:

```txt
primejpeg: notes.txt: expected SOC at byte 0, found marker 0x6865
```
