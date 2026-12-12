# Benchmark

Everything needed to repeat the [benchmarks in the main README](../README.md#benchmarks): the list
of 10,000 test pictures and where each one came from, a script that downloads them, the 1,983
damaged files, a script that builds every program at its exact release, the program that runs the
tests, our results picture by picture, and the script that turns results into the README's tables.

## What was measured

**Opening** all 10,000 pictures: the whole picture, a quarter of its width and height, and a
1024 x 1024 area from the middle (on pictures of 2048 x 2048 or more), each on 1 thread and on 8.
Every program's picture is then compared with PrimeJPEG's.

**Saving** 1,000 of the pictures, chosen to cover every kind ([saves.txt](saves.txt)), four ways:
classic lossless, classic lossy, HTJ2K lossless and HTJ2K lossy, on 1 thread and on 8. Lossless
files must give back every sample exactly. Lossy files are all made to the same size, an eighth of
PrimeJPEG's lossless file, and their quality is their PSNR against the original. PrimeJPEG's own
files are also opened by the other programs, to check that they read them. 43 of the 1,000 pictures
have channels of different sizes or depths, which a raw input file cannot hold, so no program saved
those.

**Damaged files:** each decoder once, on one thread, on each of the 1,983 damaged files, counting
crashes and hangs.

Each test is one run, after one untimed try of the whole picture that also finds the pictures a
program cannot open. Every run is a separate process started by [harness/runner.c](harness/runner.c),
which times it from start to exit and reads its peak memory. 1 thread runs on one core, 8 threads
on eight cores. A run that takes longer than its limit is stopped and counted as a hang.

## The programs

| Program | Version | How it was run |
|---|---|---|
| PrimeJPEG | the open edition, latest | [pgxdump](pgxdump) `FILE --engine`, with `PRIMEJPEG_THREADS`; saving with `primejpeg encode` |
| PrimeJPEG as OpenJPEG | the same commit | OpenJPEG's own test program, [harness/opj_h.c](harness/opj_h.c), with our `libopenjp2.so.7` in place of OpenJPEG's |
| PrimeJPEG Plus | the commercial edition, as of December 11, 2026 | HTJ2K saving only (the open edition does not save HTJ2K) |
| Kakadu | 8.4.1, its free Linux programs | opening: `kdu_buffered_expand -fastest`, its fast mode; saving: `kdu_buffered_compress -no_weights`, with `Cmodes=HT` for HTJ2K and `Cplex={6,EST,0.25,0}` for HTJ2K at a size, as its guide recommends |
| OpenJPEG | 2.5.4 | [harness/opj_h.c](harness/opj_h.c) and [opj_e.c](harness/opj_e.c) |
| Grok | 21.1.0 | [harness/grk_h.cpp](harness/grk_h.cpp) and [grk_e.cpp](harness/grk_e.cpp) |
| OpenJPH | 0.33.0 | [harness/ojph_h.cpp](harness/ojph_h.cpp) and [ojph_e.cpp](harness/ojph_e.cpp); HTJ2K files only, one thread (it has no threads), no areas |
| OpenHTJ2K | 0.30.0 | [harness/ohtj_h.cpp](harness/ohtj_h.cpp) and [ohtj_e.cpp](harness/ohtj_e.cpp) |
| j2k | 0.15.0 (Rust) | [rust/j2k_h](rust/j2k_h) |
| hayro-jpeg2000 | 0.5.0 (Rust) | [rust/hayro_h](rust/hayro_h); classic files only, one thread, whole pictures only |

Every library is built from its release source, checked against its SHA-256, the way its own guide
gives for the fastest code on the machine ([build.sh](build.sh)). Grok and OpenJPH cannot save
HTJ2K to a size, so they are not in the HTJ2K lossy test.

## The machines

Google Cloud, Ubuntu 24.04, December 5 and 6, 2026:

- **Intel:** `c4-standard-16`, Intel Xeon Platinum 8581C, 16 virtual processors (8 cores)
- **AMD:** `c4d-standard-16`, AMD EPYC 9B45 (Zen 5), 16 virtual processors (8 cores)

The 10,000 pictures were split into 10 parts, each run on its own machine of each kind: 20
machines, every one checked to have the same processor. PrimeJPEG Plus's HTJ2K saving was measured
again on December 11, 2026, on four machines of each kind, with the same runner and the same
sizes for the lossy files; the other programs' numbers are those of the first run.

## The files

[files.tsv](files.tsv) lists the 10,000 pictures, 18.9 GB in all. Each file's name is its
SHA-256, and the list gives its size, bit depth, tiles, the kind of picture, where it came from and
its license:

- **8,498** are files as their publishers put them out: scanned books (Internet Archive),
  newspapers (Library of Congress), satellite pictures (Sentinel-2), the Sun (Helioviewer), Mars
  (HiRISE), medical scans (NCI Imaging Data Commons and others), films (Xiph), pictures inside
  public PDF files, and the test files of other JPEG 2000 projects.
- **1,502** are HTJ2K files we made from published pictures, with the program and settings named
  in `made_by` and the picture in `made_from`. They are in the zips of this repository's
  [`bench10k-files-1`](https://github.com/alam00000/PrimeJPEG/releases/tag/bench10k-files-1) release.

[broken.tsv](broken.tsv) lists the 1,983 damaged files: 183 test files that OpenJPEG publishes for
its own tests, and 1,800 copies of small pictures of the list with one kind of damage each (cut
short, bits flipped, bytes zeroed, a header byte changed or a block of bytes copied over another),
spelled out in the list so that [damage.py](damage.py) makes them again byte for byte.

```sh
python3 bench/fetch.py ~/files                    # the 10,000 pictures
python3 bench/fetch.py ~/files --set save         # only the 1,000 of the saving tests (3.9 GB)
python3 bench/fetch.py ~/files --broken           # and the damaged files
```

Every file is checked against its hash. Files inside zip archives, DICOM studies, TIFF files and
PDF files are read out of the larger download with range requests, so only the part needed is
fetched. PDF files protected against editing, which open without a password, are decrypted.

## Running it

On Ubuntu 24.04, with Rust installed:

```sh
sudo apt install build-essential cmake git curl unzip pkg-config python3-numpy \
    libtiff-dev libpng-dev liblcms2-dev libjpeg-dev libcurl4-openssl-dev zlib1g-dev
KAKADU_ZIP=~/KDU841_Demo_Apps_for_Linux-x86-64_231117.zip bench/build.sh
cd bench
FILES=~/files python3 run.py open files.tsv ~/intel.jsonl saves.txt
FILES=~/files python3 run.py broken broken.tsv ~/intel-broken.jsonl
python3 tables.py ~                               # the README's tables from your results
```

`build.sh` puts every program in `~/k` (`KIT` to change it). Kakadu is not free software, so it is
not downloaded for you: get its free Linux programs from kakadusoftware.com, or leave `KAKADU_ZIP`
out to run without it. PrimeJPEG Plus is not in this repository; without it PrimeJPEG's HTJ2K saves
are left out.

The whole set took us about 18 hours of machine time on AMD and 23 on Intel. To split it, give each
machine part of the list (with its first line) and put the results together:

```sh
awk -v n=10 -v k=3 'NR == 1 || (NR - 2) % n == k' files.tsv > part-3.tsv
```

A run that stops picks up where it left off: pictures already in the results file are skipped.

## Our results

[results](results) has every picture's results from our run, one line each, for each machine:
`intel.jsonl.gz` and `amd.jsonl.gz` for the pictures, `intel-broken.jsonl.gz` and
`amd-broken.jsonl.gz` for the damaged files. For each picture and program: whether it opened the
picture (`open`); milliseconds and peak memory in KiB on 1 and 8 threads for the whole picture
(`full`), a quarter of the size (`reduce2`) and the area (`region`); how its picture compared with
PrimeJPEG's (`check`: `same`, `peak1` for one shade at most, `peakN` for more); and for saving,
time, memory, bytes, exactness or PSNR, and how other programs read PrimeJPEG's file (`save`).

```sh
python3 bench/tables.py                           # remakes the README's tables from them
python3 bench/charts.py                           # and its charts, in bench/charts (PNG needs Chrome)
```
