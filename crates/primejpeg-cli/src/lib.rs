//! The `primejpeg` command: its arguments, and the info, decode and encode commands. Whole-folder
//! runs are in a module of their own.
//!
//! This crate is the command-line tool; the library is the `primejpeg` crate.
//!
//! ```sh
//! cargo install primejpeg-cli
//! ```
//!
//! # Commands
//!
//! ```sh
//! primejpeg info picture.jp2
//! primejpeg decode picture.jp2 picture.png
//! primejpeg encode picture.ppm picture.jp2 --lossless
//! ```
//!
//! `info` prints what a file holds: its size, tiles, components, layers, progression order and
//! wavelet. `decode` writes TIFF, PNG, BMP, TGA, PNM, PAM, PFM, PGX, YUV or raw, and `encode`
//! reads those and JPEG and writes a codestream (`.j2k`) or a JP2 file. Run `primejpeg` with no
//! arguments for every flag.
//!
//! # Part of a picture
//!
//! ```sh
//! primejpeg decode big.jp2 part.png --region 4096,4096,1024,1024 --reduce 2
//! primejpeg decode big.jp2 small.png --size 800x600
//! ```
//!
//! `--region X,Y,W,H` is in full-resolution pixels, `--reduce N` discards the N highest
//! resolutions, `--layers N` keeps the first N quality layers, and `--size WxH` picks the
//! smallest resolution at least that large.
//!
//! # Encoding
//!
//! ```sh
//! primejpeg encode picture.tif picture.jp2 --lossless
//! primejpeg encode picture.ppm picture.jp2 --rate 1,0.5 --order RPCL --tiles 512x512
//! ```
//!
//! # Whole folders
//!
//! ```sh
//! primejpeg decode --in-dir scans --out-dir pngs --format png
//! primejpeg encode --in-dir tiffs --out-dir jp2 --format jp2 --lossless
//! ```
//!
//! Files are processed in parallel within an estimate of the memory they need, 2048 MiB unless
//! `--memory MiB` says otherwise. The exit code is 1 if any file fails.
//!
//! # Threads and damaged files
//!
//! `--threads N` sets the worker threads of `decode` and `encode`, as the `PRIMEJPEG_THREADS`
//! environment variable does. `decode` also takes `--strict`, to fail on a damaged file instead
//! of decoding what can be recovered, `--memory MiB`, the most it may allocate, and `--quiet`.

mod batch;
#[cfg(target_vendor = "apple")]
mod memory;

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use primejpeg::api::{Region, View};
use primejpeg::codestream::part2::NltKind;
use primejpeg::codestream::{Codestream, Part2, QuantStyle, markers};
use primejpeg::decode::{Component, Image};
use primejpeg::jp2::{Colour, JBox, Meta, Resolution, colour_space_name};
use primejpeg::orient::Orientation;
use primejpeg::{Document, Rendered, Space, Stream, io};

/// The commands.
const COMMANDS: &str = "usage: primejpeg info <file.j2k|file.jp2|file.jph|folder> [--record] [--xml] [--hex N]
         a folder: every file in it, in name order, each under its name
       primejpeg decode <input> <output.tif|tiff|btf|png|bmp|tga|pam|pfm|pbm|pgm|ppm|pgx|yuv|raw> [decode options]
       primejpeg encode <input[,input...]> <output.j2k|output.j2c|output.jp2> [options]
       primejpeg encode|decode --in-dir DIR --out-dir DIR --format EXT [--memory MiB] [options]
         every file of DIR, in parallel within MiB (default 2048) of estimated memory; exit 1 if any fails
";
/// Decode options.
const DECODE: &str = "decode options:
  --reduce N            discard the N highest resolutions
  --layers N            decode the first N quality layers
  --region X,Y,W,H      decode this area of the full-resolution image
  --tile N              decode tile N
  --layer N             JPX compositing layer N, rendered with its own colour (default 0)
  --codestream N        codestream N of a JP2-family file, its components as they are coded
  --size WxH            smallest resolution at least WxH, with layers in proportion
  --rotate 90|180|270 --flip h|v --transpose   reorient the picture, in the order given
  --scale F|WxH         the picture at F times its size, or at exactly WxH: decoded at the smallest
                        resolution that is large enough, then resampled
  --tolerance E         leave undecoded what changes the picture by less than E levels of an 8-bit
                        one (root mean square, a subband): the lowest bit-planes of classic
                        code-blocks, the refinement passes and finer sets of HT ones; faster, and
                        for small E not to be seen
  --components C[,C...] write these codestream components without colour conversion
  --upsample            expand sub-sampled components to full size
  --split               write output_N.ext for each channel
  --bits N[c][,N[c]...] rescale each component to N bits, or clip it with c; the last repeats
  --force-rgb           write grey as RGB
  --no-alpha            drop the alpha channel
  --bytes N | --rate R  decode only the first N codestream bytes, or R bits per pixel of them
  --raw W,H,C,BITS,s|u[,be|le][@DXxDY,...]   planar raw output in this layout
  --no-metadata         drop ICC profiles, resolution, XMP, EXIF, IPTC and XML
  --exact               decode 9/7 data in 64-bit floating point (default 32-bit)
  --precise             decode 9/7 data in floating point throughout; by default the last
                        level of 8-bit data is in 16-bit fixed point, which is faster and
                        within a hundredth of a decibel
  --cmyk                keep four CMYK components unconverted (TIFF photometric 5)
  --index FILE          write the tiles, tile-parts and packets of the input with their positions
  --block-stats FILE    write a CSV row per code-block: place, missing bit-planes, passes, bytes
  --stats               print the compressed bytes read for each quality layer and resolution
  --link-dir DIR[:DIR] directories a JPX file's linked codestreams may be read from (default: none,
                        or PRIMEJPEG_LINK_DIRS)
  --true-zero          signed RGB or grey samples render with zero as black and the top as white,
                        not zero as mid grey
  --as-float E         read samples with no pixel format box as float bit patterns with E exponent
                        bits (5 for half floats, 8 for single), written as floats
  --packed              TIFF integers of 1-7 or 9-15 bits stored packed at their own depth
  --deflate --bigtiff --strict --quiet --threads N --memory MiB
";
/// Encode inputs and their options.
const INPUTS: &str = "encode inputs: TIFF, BigTIFF, PNG, JPEG, BMP, TGA, PAM, PFM, PBM, PGM, PPM, PGX, YUV or raw; several, separated by commas,
  are joined into one image in order
input options:
  --raw W,H,C,BITS,s|u[,be|le][@DXxDY,...]   planar raw input in this layout
  --raw-offset BYTES    bytes before the first raw image; with --frame N, image N of several
  --no-metadata         drop ICC profiles, resolution, XMP, EXIF, IPTC and XML
  --size WxH            raw/YUV frame size
  --pix FORMAT          raw/YUV layout: yuv420p, yuv422p, yuv444p or gray, with 10le or 16le for deeper samples
  --frame N             raw/YUV frame number (default 0)
  --float-range MIN,MAX scale float samples from this range (default: the image's own range)
  --float-format P,E    keep float samples losslessly as P-bit floats with E exponent bits (32-bit floats
                        as 24,8 drop 8 mantissa bits; 16,5 is half float), with a pixel format box
  --float-bits N        bits for scaled float samples (default 16; half floats are kept exactly unless scaling is asked for;
                        with --nlt sign they are stored as their sign-magnitude bit patterns)
";
/// Encode options, Part 2 among them.
const ENCODE: &str = "encode options:
  --lossless            reversible 5/3 coding (the default when no rate is given)
  --irreversible        irreversible 9/7 coding
  --rate R[,R...]       quality layers at R bits per pixel of codestream
  --slope S[,S...]      quality layers at distortion-length slopes S
  --layers N            N quality layers
  --levels N            wavelet decomposition levels (default 5)
  --tiles WxH           tile size
  --tile-origin X,Y     tile grid origin
  --origin X,Y          image origin on the reference grid
  --order LRCP|RLCP|RPCL|PCRL|CPRL
  --blocks WxH          code-block size (default 64x64)
  --anchor X,Y          start code-block and precinct partitions at 1 instead of 0 across and down
                        (Part 2), so the last block of a band of size k*block+1 is whole
  --precincts WxH[,WxH...]  precinct sizes from the highest resolution down
  --modes M[,M...]      BYPASS RESET RESTART CAUSAL ERTERM SEGMARK
  --sop --eph --tlm --plt
  --jpip-index          add a JPIP Codestream Index box (T.808 Annex I) to a .jp2 output
  --tile-parts R|L|C    split tile-parts by resolution, layer or component
  --tile-part-bytes N   start another tile-part where a packet would take one past N bytes
  --interleave-tile-parts  write the first tile-part of every tile, then the second, and so on
  --tlm-index 0|1|2     TLM tile index bytes (0: one tile-part per tile, in order); writes TLM
  --tlm-length 2|4      TLM tile-part length bytes; writes TLM
  --plt-split R|L|C     a PLT segment per resolution, layer or component of a tile-part; writes PLT
  --plm                 the packet lengths of every tile-part in the main header (PLM); those
                        of a tile-part must fit 255 bytes there
  --no-mct              no colour transform
  --guard N             guard bits (default 2)
  --derived             derived quantization step sizes
  --step F              irreversible base step size as a fraction of the sample range (default
                        1/256 up to 8 bits, one sample up to 12 bits, 1/4096 past that)
  --comment TEXT        add a comment marker
  --repeat N            code the picture N more times from memory and report the time a save
  --layer-info          add a comment giving the size every quality layer brings the codestream to
  --subsampling XxY[,XxY...]  sub-sampling of each component
  --quality Q           irreversible step sizes from a quality of 0 to 100
  --qfactor Q           quality factor as JPEG's (50 moderate, 85 very high), by the JPEG 2000 Qfactor
                        guideline: visually weighted steps that fade to plain error from 65 to 97
  --visual              weight subbands by the eye's contrast sensitivity
  --weights grey|chroma contrast model by component: luminance everywhere, or chroma for
                        components 1 and 2 even without a colour transform; implies --visual
  --band-weight [cN:][lN:][ll|hl|lh|hh:]W  amplitude weight of matching subbands (repeatable);
                        level 1 is the finest
  --quality-model K=V[,K=V...]  quality model constants: base slope frequency peak chroma floor
  --masking on|threshold=T,strength=S  discount the distortion of busy blocks in rate control
                        (default threshold 8 quantiser steps, strength 0.5)
  --pow2-steps          irreversible steps rounded to powers of two
  --abs-steps S[,S...]  irreversible step of every subband (LL, then HL LH HH from the coarsest level),
                        as a fraction of its nominal range; one value with --derived
  --abs-ranges R[,R...] reversible range bits of every subband, in the same order
  --fix16               power-of-two steps and at most 15 magnitude bits with guard bits, for
                        16-bit fixed-point codecs
  --weighted-steps      --band-weight and --visual weights scale the steps, not only rate control
  --step-range LO,HI    clamp irreversible subband steps to this fraction of the sample range
  --spacing bytes|slope space intermediate layers by halving size or evenly in slope
  --alpha               the component after the colour channels is alpha
  --label [rect:X,Y,W,H:|ellipse:CX,CY,RX,RY:|layer:N:|codestream:N:]TEXT  a label, alone or tied
                        to a region (an ROI description), a compositing layer or a codestream (repeatable)
  --xml FILE            add FILE as an XML box (repeatable)
  --layer-per-component  in a .jpx output, a compositing layer for each component (as grey) after
                        the first, full picture
  --aspect R            display aspect: vertical over horizontal sample spacing (a resd box)
  --box FILE[,FILE...]  insert boxes after the JP2 header: a whole box, or its four-character type
                        on the first line and the contents after it
  --no-palette          code the colours of an indexed BMP, PNG or TIFF; by default a lossless .jp2 keeps
                        its indices and palette (pclr, cmap)
  --colour SPEC[@P[,A]]  colour specification written in the JP2 header, repeatable (the first is the
                        one JP2 readers use, later ones carry precedence P and approximation A): an
                        enumerated space by name (sRGB, sYCC, grey, CMYK, CIELab, YCbCr2, ROMM-RGB, …),
                        icc:FILE, grey-gamma:G,B or rgb-gamma:G,B,XR,YR,XG,YG,XB,YB,D50|D65 (a profile
                        built from a tone curve, as sRGB is 2.4,0.055); spaces outside JP2 make a JPX file
  --roi rect:X,Y,W,H | ellipse:CX,CY,RX,RY | mask:FILE[,T]   region of interest (repeatable); a mask
                        picture is stretched over each component, samples above T (0-1, default 0.5) inside
  --roi-components C[,C...]  components the region applies to (default all)
  --roi-weight W        favour the region in rate control by this distortion weight instead of
                        shifting it above the background
  --roi-levels N        the subbands of the N coarsest levels count as inside the region
  --poc [tN:]RS,CS,LE,RE,CE,ORDER[/...]  progression changes, main or tile header
  --set SCOPE:key=value[:key=value...]   per-tile or per-component coding; SCOPE is
                        cN, tN or tNcN; keys levels blocks precincts modes reversible
                        step guard derived, and order and layers (fewer) for a tile
  --ppm | --ppt         packed packet headers in the main or tile-part headers
  --threads N           worker threads (or PRIMEJPEG_THREADS); output does not depend on it
  --rules FILE          a profile of one's own (key = value lines: max_bytes, max_bits_per_pixel, levels,
                        block, ht, reversible, tiles, order, layers, components, max_bits, precincts, sop,
                        eph, tlm, plt); its options come first and the file made must keep it
  --profile NAME        profile0 profile1 cinema2k cinema2k-48 cinema4k cinema2k-scalable
                        cinema4k-scalable cinema-lts broadcast-single@L broadcast-multi@L
                        broadcast-reversible@6|7 imf2k@M.S imf4k imf8k imf2k-rev imf4k-rev
                        imf8k-rev, and imf2k-ht, imf2k-rev-ht and so on for HT; the stream is
                        refused if it would break the profile
  --fps F               frame rate for profile byte and sample-rate limits
  --psnr DB[,DB...]     quality layers at these PSNRs, checked by decoding
  --ratio N[,N...]      quality layers at these compression ratios
  --max-bytes N         codestream size limit over every other target
  --resolution-caps [SCOPE:]B[,B...]  code-block bytes allowed for resolutions 0 to r, lowest first;
                        repeatable with a scope cN, tN or tNcN to cap one component, tile or both
  --agg-caps C:c0,c1,...  component C's bytes count against component c_r's caps at resolution r
                        (lowest first, the last repeating): 1:0 and 2:0 cap all three in c0's caps
  --index FILE          write the tiles, tile-parts and packets of the output with their positions
  --block-stats FILE    write a CSV row per code-block of the output
  --crop X,Y,W,H        encode only this area of the input
  --chroma 420          store RGB as full-range YCbCr with both chroma planes halved each way
  --layer-planes LL[,HL,LH,HH...][/...]  fixed layer allocation, one group per layer: bit-planes
                        taken through the layer for each band, lowest resolution first, counted
                        from the band's top; the last resolution repeats
  --rate-tolerance PCT  stop searching once a size or PSNR target is within PCT percent
  --target-bits N       round deeper samples to N bits before coding
  --repeatable          byte targets set from the whole image, at the cost of a second pass over
                        it (default: one pass); both give the same bytes at any thread count
  --keep-strips         two-pass rated saves transform the image once, holding every band
                        sample in memory between the passes
Part 2 (ISO/IEC 15444-2) encode options:
  --mct matrix:FILE | dependency | dwt:LEVELS   component transform; FILE holds CSV rows of the
                        forward matrix, or n+1 integer rows of reversible lifting steps
  --mct-components C[,C...]  components it applies to, in order (default all)
  --mct-stage KIND[@C,C...]  a further transform stage after --mct, same kinds (repeatable);
                        every stage before the last must be reversible
  --nlt sign | gamma:E,S,T,A,B | lut:FILE   point transform the decoder applies last
  --dco D[,D...]        DC offset per component in place of the level shift
  --atk FILE            wavelet kernel: 'reversible' or 'irreversible K', then one whole-sample
                        symmetric lifting step per line, EPS BETA C... when reversible
  --sso WxH             single sample overlap: the wavelet runs on cells of W by H samples (powers
                        of two) that share their edge rows and columns, each on its own
  --trellis             trellis coded quantisation of irreversible coding (Part 2)
  --tile-overlap right|left,down|up  tiles overlap their neighbours by one column and row,
                        reaching right or left and down or up (Part 2); tile size and origin must
                        line up with the levels
  --splits B|H|V[,...]  split of each decomposition level: both ways, horizontal or vertical
  --detail-splits D[,D...][/S,S...]  split detail subbands further (Part 2): depth per level, 1 to
                        3, the last repeating; then 0-3 per split subband (default 1, both ways)
  --modes BYPASS_E1|BYPASS_E2  bypass after one (E1), two (E2) or three (both) bit-planes
";

/// Prints the help text.
fn print_usage() {
    for part in [COMMANDS, DECODE, INPUTS, ENCODE] {
        eprint!("{part}");
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn cap_arenas() {
    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }
    const M_ARENA_MAX: i32 = -8;
    const M_TOP_PAD: i32 = -2;
    // The heap then grows 64 MB at a time, in ranges wide enough for the kernel to back
    // with huge pages, instead of a page fault for every 4 KB the decoder first touches.
    // SAFETY: `mallopt` only sets two parameters of the allocator, both ones it documents.
    unsafe {
        mallopt(M_ARENA_MAX, 4);
        mallopt(M_TOP_PAD, 64 << 20);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn cap_arenas() {}

/// Runs the command line `std::env::args`.
#[cfg(target_vendor = "apple")]
#[global_allocator]
static MEMORY: memory::Memory = memory::Memory;

pub fn main() -> ExitCode {
    #[cfg(target_vendor = "apple")]
    memory::choose();
    // Output piped into a reader that stops early, such as `head`, ends the run quietly.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info.payload();
        let text = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        if text.starts_with("failed printing to stdout") && text.contains("Broken pipe") {
            std::process::exit(0);
        }
        report(info);
    }));
    cap_arenas();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = settings(&mut args) {
        eprintln!("primejpeg: {}", tr(e.to_string()));
        return ExitCode::from(1);
    }
    let report = args
        .iter()
        .position(|a| a == "--report")
        .map(|i| args.remove(i));
    let start = std::time::Instant::now();
    let code = run(&args.iter().map(String::as_str).collect::<Vec<_>>());
    if report.is_some() {
        eprintln!("primejpeg: {}", usage(start.elapsed().as_secs_f64()));
    }
    code
}

fn settings(args: &mut Vec<String>) -> Result<(), String> {
    for _ in 0..16 {
        let Some(i) = args.iter().position(|a| a == "--settings") else {
            return Ok(());
        };
        let path = args.get(i + 1).ok_or("--settings needs a file")?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let words: Vec<String> = text
            .lines()
            .flat_map(|l| l.split('#').next().unwrap_or("").split_whitespace())
            .map(String::from)
            .collect();
        args.splice(i..i + 2, words);
    }
    Err("--settings nested more than 16 deep".into())
}

/// The most memory this process has had to itself: pages of mapped files, which the system
/// keeps for as long as it has room after they are given back, do not count.
#[cfg(target_os = "macos")]
fn footprint() -> Option<f64> {
    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    // struct rusage_info_v4: a 16-byte identifier and 35 counters of 64 bits, the peak
    // footprint the 29th of them.
    let mut info = [0u64; 37];
    // SAFETY: flavour 4 fills a struct rusage_info_v4, which `info` has the size of.
    (unsafe { proc_pid_rusage(getpid(), 4, info.as_mut_ptr()) } == 0).then(|| info[30] as f64)
}

/// A line of what the run took: wall time, processor time and the most memory held.
fn usage(wall: f64) -> String {
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Usage {
            user: [i64; 2],
            system: [i64; 2],
            peak: i64,
            rest: [i64; 13],
        }
        unsafe extern "C" {
            fn getrusage(who: i32, usage: *mut Usage) -> i32;
        }
        let mut u = Usage {
            user: [0; 2],
            system: [0; 2],
            peak: 0,
            rest: [0; 13],
        };
        // SAFETY: on 64-bit Linux and macOS, struct rusage is two 16-byte timevals followed by
        // 14 longs, which `Usage` mirrors; getrusage only writes into it.
        if unsafe { getrusage(0, &mut u) } == 0 {
            let secs = |t: [i64; 2]| t[0] as f64 + (t[1] as u64 & 0xFFFF_FFFF) as f64 / 1e6;
            let cpu = secs(u.user) + secs(u.system);
            // The footprint on macOS. Elsewhere ru_maxrss, in KiB; Linux carries a parent's
            // peak across a vfork and exec, so this process's own VmHWM is read there instead.
            let elsewhere = || {
                let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
                let high = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
                let high = high.and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok());
                high.unwrap_or(u.peak as f64) * 1024.0
            };
            #[cfg(target_os = "macos")]
            let peak = footprint().unwrap_or_else(elsewhere);
            #[cfg(not(target_os = "macos"))]
            let peak = elsewhere();
            return format!(
                "{wall:.3} s wall, {cpu:.3} s CPU ({:.1} cores busy), peak memory {:.1} MiB",
                cpu / wall.max(1e-9),
                peak / 1048576.0
            );
        }
    }
    format!("{wall:.3} s wall")
}

/// Commands that run over a whole folder with `--in-dir`.
const BATCHED: &[&str] = &["encode", "decode"];

/// Runs one command; the exit code is 0 for done and 1 for failed.
fn run(args: &[&str]) -> ExitCode {
    match args {
        ["--version"] | ["-V"] => {
            println!("primejpeg {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        [cmd, rest @ ..] if BATCHED.contains(cmd) && rest.contains(&"--in-dir") => {
            match batch::run(cmd, rest) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(1),
                Err(e) => {
                    eprintln!("primejpeg: {cmd}: {}", tr(e.to_string()));
                    ExitCode::from(1)
                }
            }
        }
        ["decode", input, output, rest @ ..] => match decode(input, output, rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("primejpeg: {input}: {}", tr(e.to_string()));
                ExitCode::from(1)
            }
        },
        ["encode", input, output, rest @ ..] => match encode(input, output, rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("primejpeg: {input}: {}", tr(e.to_string()));
                ExitCode::from(1)
            }
        },
        ["info", path, rest @ ..]
            if rest
                .iter()
                .all(|a| a.starts_with("--") || a.parse::<usize>().is_ok())
                && !rest.is_empty() =>
        {
            each_file(path, |p| info_with(p, rest))
        }
        ["info", path] => each_file(path, info),
        _ => {
            print_usage();
            ExitCode::from(64)
        }
    }
}

/// Set by `--quiet`: notes and warnings are not printed.
static QUIET: AtomicBool = AtomicBool::new(false);
/// Bytes of each undescribed box `info` dumps in hex.
static HEX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

macro_rules! say {
    ($($t:tt)*) => {
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!("{}", tr(format!($($t)*)));
        }
    };
}

/// `text` in the user's words: `PRIMEJPEG_MESSAGES` may name a file of `from => to` lines, each
/// replacing a piece of English wherever it appears in what is printed, in the order given.
fn tr(text: String) -> String {
    static TABLE: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let Some(path) = std::env::var_os("PRIMEJPEG_MESSAGES") else {
            return Vec::new();
        };
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_once(" => "))
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    });
    table
        .iter()
        .fold(text, |t, (from, to)| t.replace(from.as_str(), to))
}

#[derive(Debug, Clone, Copy)]
/// How much of a codestream to decode: so many bytes, or so many bits per pixel of them.
enum Budget {
    Bytes(usize),
    Rate(f64),
}

#[derive(Debug, Clone, Default)]
/// The decode command's options.
struct Decode {
    view: View,
    components: Option<Vec<usize>>,
    tile: Option<u32>,
    size: Option<(u32, u32)>,
    scale: Option<Scaled>,
    orient: Orientation,
    layer: Option<usize>,
    codestream: Option<usize>,
    bits: Vec<(u8, bool)>,
    rgb: bool,
    opaque: bool,
    budget: Option<Budget>,
    upsample: bool,
    split: bool,
    cmyk: bool,
    index: Option<String>,
    block_stats: Option<String>,
    stats: bool,
    float_exponent: Option<u8>,
    true_zero: bool,
    raw: Option<io::raw::Layout>,
    strict: bool,
    exact: bool,
    precise: bool,
    tolerance: f32,
    bare: bool,
    write: io::WriteOptions,
}

/// The size `--scale` asks for: a factor of the area decoded, or a width and height.
#[derive(Debug, Clone, Copy)]
enum Scaled {
    By(f64),
    To(u32, u32),
}

impl Decode {
    fn parse(args: &[&str]) -> Result<Decode, Box<dyn std::error::Error>> {
        let mut d = Decode::default();
        let mut it = args.iter();
        while let Some(&flag) = it.next() {
            let mut value = || -> Result<&str, String> {
                it.next()
                    .copied()
                    .ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag {
                "--strict" => d.strict = true,
                "--exact" => d.exact = true,
                "--precise" => d.precise = true,
                "--tolerance" => d.tolerance = value()?.parse()?,
                "--deflate" => d.write.deflate = true,
                "--bigtiff" => d.write.bigtiff = true,
                "--packed" => d.write.packed = true,
                "--cmyk" => d.cmyk = true,
                "--index" => d.index = Some(value()?.to_string()),
                "--block-stats" => d.block_stats = Some(value()?.to_string()),
                "--stats" => d.stats = true,
                "--true-zero" => d.true_zero = true,
                "--link-dir" => {
                    primejpeg::set_link_dirs(value()?.split(':').map(Into::into).collect())
                }
                "--as-float" => {
                    d.float_exponent = Some(value()?.trim_start_matches(['F', 'f']).parse()?)
                }
                "--threads" => primejpeg::set_threads(value()?.parse()?),
                "--memory" => primejpeg::set_memory_limit(value()?.parse::<u64>()? << 20),
                "--reduce" => d.view.reduce = value()?.parse()?,
                "--layers" => d.view.layers = Some(value()?.parse()?),
                "--region" => d.view.region = Some(region(value()?)?),
                "--components" => d.components = Some(list(value()?)?),
                "--tile" => d.tile = Some(value()?.parse()?),
                "--layer" => d.layer = Some(value()?.parse()?),
                "--codestream" => d.codestream = Some(value()?.parse()?),
                "--size" => d.size = Some(pair(value()?, 'x')?),
                "--rotate" => {
                    let v = value()?;
                    let r = v.parse().ok().and_then(Orientation::rotate);
                    let r = r.ok_or_else(|| format!("rotation {v} is not 90, 180 or 270"))?;
                    d.orient = d.orient.then(r);
                }
                "--flip" => {
                    let (hflip, vflip) = match value()? {
                        "h" => (true, false),
                        "v" => (false, true),
                        v => return Err(format!("unknown flip {v}: use h or v").into()),
                    };
                    d.orient = d.orient.then(Orientation {
                        transpose: false,
                        hflip,
                        vflip,
                    });
                }
                "--transpose" => {
                    d.orient = d.orient.then(Orientation {
                        transpose: true,
                        ..Orientation::default()
                    })
                }
                "--scale" => {
                    let v = value()?;
                    d.scale = Some(match v.parse::<f64>() {
                        Ok(f) if f > 0.0 && f.is_finite() => Scaled::By(f),
                        Ok(_) => return Err(format!("--scale {v} is not a size").into()),
                        Err(_) => {
                            let (w, h) = pair(v, 'x')?;
                            Scaled::To(w, h)
                        }
                    });
                }
                "--bits" => {
                    for v in value()?.split(',') {
                        let (n, clip) = v.strip_suffix('c').map_or((v, false), |n| (n, true));
                        let b: u8 = n.parse()?;
                        if !(1..=16).contains(&b) {
                            return Err("--bits takes 1 to 16".into());
                        }
                        d.bits.push((b, clip));
                    }
                }
                "--force-rgb" => d.rgb = true,
                "--no-alpha" => d.opaque = true,
                "--bytes" => d.budget = Some(Budget::Bytes(value()?.parse()?)),
                "--rate" => d.budget = Some(Budget::Rate(value()?.parse()?)),
                "--upsample" => d.upsample = true,
                "--split" => d.split = true,
                "--raw" => d.raw = Some(io::raw::Layout::parse(value()?)?),
                "--quiet" => QUIET.store(true, Ordering::Relaxed),
                "--no-metadata" => d.bare = true,
                f => return Err(format!("unknown option {f}").into()),
            }
        }
        Ok(d)
    }

    fn meta(&self, doc: &Document, data: &[u8], space: &Space) -> io::Metadata {
        if self.bare {
            io::Metadata::default()
        } else {
            io::metadata(doc, data, space)
        }
    }

    fn picks(&self) -> bool {
        self.components.is_some() || self.upsample || self.split || self.cmyk
    }
}

fn region(v: &str) -> Result<Region, String> {
    match list::<u32>(v)?[..] {
        [x, y, width, height] => Ok(Region {
            x,
            y,
            width,
            height,
        }),
        _ => Err("--region needs X,Y,W,H".into()),
    }
}

fn decode(input: &str, output: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    decode_file(input, output, &Decode::parse(args)?)
}

/// Decodes one file. An output that fails part-way is removed, so that no half-written picture is
/// left behind.
fn decode_file(input: &str, output: &str, d: &Decode) -> Result<(), Box<dyn std::error::Error>> {
    let data = io::Source::open(input)?;
    if let Some(path) = &d.index {
        write_index(path, &data)?;
    }
    if let Some(path) = &d.block_stats {
        write_block_stats(path, &data)?;
    }
    if d.stats {
        print_stats(&data, &d.view)?;
    }
    let done = write_decoded(input, &data, output, d);
    if done.is_err() {
        let stem = output.rsplit_once('.').map_or(output, |(s, _)| s);
        MADE.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|p| {
                let ours = p == output || p.starts_with(&format!("{stem}_"));
                if ours {
                    let _ = std::fs::remove_file(p);
                }
                !ours
            });
    }
    done
}

/// Writes the tiles, tile-parts and packets of `file` with their byte ranges in the codestream.
fn write_index(path: &str, file: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    use std::fmt::Write;
    let doc = Document::parse(file)?;
    let data = doc.codestream_bytes(file);
    let cs = &doc.codestream;
    let s = &cs.siz;
    let mut out = String::from(
        "# primejpeg codestream index 1: byte ranges [start, end) in the codestream\n",
    );
    let at = if doc.assembled.is_some() {
        "fragmented".into()
    } else {
        doc.codestream_offset.to_string()
    };
    writeln!(out, "codestream {at} {}", data.len())?;
    writeln!(
        out,
        "image {} {} {} {} components {}",
        s.x0,
        s.y0,
        s.width,
        s.height,
        s.components.len()
    )?;
    writeln!(
        out,
        "tiles {} {} size {} {}",
        s.tiles_across(),
        s.tiles_down(),
        s.tile_width,
        s.tile_height
    )?;
    writeln!(
        out,
        "main-header 0 {}",
        cs.tile_parts.first().map_or(data.len(), |p| p.offset)
    )?;
    for t in 0..s.tile_count() as u32 {
        let parts: Vec<_> = cs
            .tile_parts
            .iter()
            .filter(|p| p.tile as u32 == t)
            .collect();
        if parts.is_empty() {
            continue;
        }
        writeln!(out, "tile {t}")?;
        for p in &parts {
            writeln!(
                out,
                "  part {} {} {} body {} {}",
                p.part, p.offset, p.data.end, p.data.start, p.data.end
            )?;
        }
        let mut sum = 0;
        let bodies: Vec<(usize, usize, usize)> = parts
            .iter()
            .map(|p| {
                sum += p.data.len();
                (sum - p.data.len(), p.data.start, p.data.len())
            })
            .collect();
        let mut prev = 0;
        for sp in primejpeg::decode::t2::packet_spans(cs, data, t)? {
            let (k, at, _) = bodies
                .iter()
                .find(|(k, _, n)| prev < k + n)
                .or(bodies.last())
                .copied()
                .unwrap_or_default();
            let (a, b) = (at + prev - k, at + sp.end - k);
            writeln!(
                out,
                "  packet {} {} {} {} {a} {b}",
                sp.layer, sp.resolution, sp.component, sp.precinct
            )?;
            prev = sp.end;
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn warn(input: &str, warnings: &[primejpeg::Error]) {
    for w in warnings {
        say!("primejpeg: {input}: skipped {w}");
    }
}

/// Brings each component to the depth asked for, by scaling or, where the flag says, by clipping.
fn rescale(comps: &mut [Component], bits: &[(u8, bool)]) {
    for (i, c) in comps.iter_mut().enumerate() {
        let Some(&(bits, clip)) = bits.get(i).or(bits.last()) else {
            return;
        };
        if clip {
            let (lo, hi) = match c.signed {
                true => (-(1 << (bits - 1)), (1 << (bits - 1)) - 1),
                false => (0, (1 << bits) - 1),
            };
            c.data.iter_mut().for_each(|v| *v = (*v).clamp(lo, hi));
        } else {
            let from = (1i64 << c.precision.min(62)) - 1;
            let to = (1i64 << bits) - 1;
            for v in &mut c.data {
                *v = ((*v as i64 * to + from / 2) / from) as i32;
            }
        }
        c.precision = bits;
    }
}

/// Repeats the samples of sub-sampled components until all are of one size.
fn upsample(image: &mut Image) {
    let w = image.components.iter().map(|c| c.width).max().unwrap_or(0);
    let h = image.components.iter().map(|c| c.height).max().unwrap_or(0);
    for c in &mut image.components {
        if (c.width, c.height) == (w, h) || c.width == 0 || c.height == 0 {
            continue;
        }
        let (cw, ch) = (c.width as u64, c.height as u64);
        c.data = (0..h as u64)
            .flat_map(|y| (0..w as u64).map(move |x| (y * ch / h as u64, x * cw / w as u64)))
            .map(|(y, x)| c.data[(y * cw + x) as usize])
            .collect();
        (c.width, c.height) = (w, h);
    }
}

fn grey_to_rgb(comps: &mut Vec<Component>, colours: &mut usize) {
    if *colours == 1 && !comps.is_empty() {
        comps.insert(1, comps[0].clone());
        comps.insert(1, comps[0].clone());
        *colours = 3;
    }
}

fn adjust_rendered(r: &mut Rendered, d: &Decode) {
    if d.opaque && r.alpha {
        r.image.components.pop();
        r.alpha = false;
    }
    if d.rgb && r.colour_channels == 1 {
        grey_to_rgb(&mut r.image.components, &mut r.colour_channels);
        r.space = Space::Srgb;
    }
    rescale(&mut r.image.components, &d.bits);
}

fn append(whole: &mut Image, s: &Image) {
    if whole.components.is_empty() {
        whole.components = s.components.clone();
        return;
    }
    for (a, b) in whole.components.iter_mut().zip(&s.components) {
        a.height += b.height;
        a.data.extend_from_slice(&b.data);
    }
}

fn save(path: &str, r: &io::Raster, d: &Decode) -> Result<(), Box<dyn std::error::Error>> {
    let ext = io::extension(path);
    let bytes = match ext.as_str() {
        _ if d.raw.is_some() => io::raw::write(r, d.raw.as_ref().ok_or("raw layout")?)?,
        "pgm" | "ppm" | "pnm" => io::pnm::write(&r.image)
            .ok_or("PGM/PPM output needs equal unsigned channels of up to 16 bits")?,
        "pbm" => {
            io::pnm::write_pbm(&r.image).ok_or("PBM output needs one unsigned 1-bit channel")?
        }
        "pgx" => {
            let (stem, _) = path.rsplit_once('.').unwrap_or((path, ""));
            let n = r.image.components.len();
            for (i, c) in r.image.components.iter().enumerate() {
                let name = if n == 1 {
                    path.to_string()
                } else {
                    format!("{stem}_{i}.pgx")
                };
                std::fs::write(&name, io::pgx::write(c))?;
            }
            return Ok(());
        }
        _ => io::write(path, r, d.write)?,
    };
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Decodes or renders the whole view at once and writes it.
fn write_whole(
    input: &str,
    doc: &Document,
    data: &[u8],
    output: &str,
    view: &View,
    d: &Decode,
    target: Option<(u32, u32)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut r = if d.picks() {
        let mut image = Image {
            components: Vec::new(),
        };
        warn(
            input,
            &doc.decode_view_stripes(data, view, &mut |s| {
                append(&mut image, s);
                Ok(())
            })?,
        );
        if let Some(list) = &d.components {
            image.components = list
                .iter()
                .map(|&i| {
                    image
                        .components
                        .get(i)
                        .cloned()
                        .ok_or_else(|| format!("no component {i}"))
                })
                .collect::<Result<_, _>>()?;
        }
        if d.upsample {
            upsample(&mut image);
        }
        let colours = match image.components.len() {
            n if d.cmyk && n >= 4 => 4,
            _ if d.cmyk => return Err("--cmyk needs four components".into()),
            3.. => 3,
            _ => 1,
        };
        let mut r = io::Raster::new(image, colours, false, io::Samples::Int);
        r.meta = d.meta(
            doc,
            data,
            &if d.cmyk {
                Space::Unconverted("CMYK".into())
            } else {
                Space::Srgb
            },
        );
        r
    } else {
        let rendered = doc.render_view_native(data, view)?;
        if d.budget.is_none() {
            warn(input, &rendered.warnings);
        }
        note(input, &rendered.space);
        let mut r = io::from_rendered(doc, data, rendered)?;
        if d.bare {
            r.meta = io::Metadata::default();
        }
        if let Some(e) = d.float_exponent.filter(|_| r.samples == io::Samples::Int) {
            io::as_floats(&mut r, e);
        }
        r
    };
    if d.rgb {
        grey_to_rgb(&mut r.image.components, &mut r.colours);
    }
    if r.samples == io::Samples::Int {
        rescale(&mut r.image.components, &d.bits);
    }
    if d.orient != Orientation::default() {
        r.image = d.orient.apply(&r.image);
        if d.orient.transpose {
            for s in &mut r.subsampling {
                *s = (s.1, s.0);
            }
        }
    }
    if let Some((w, h)) = target {
        r = io::scale::resize(&r, w, h)?;
    }
    if !d.split {
        return save(output, &r, d);
    }
    let (stem, ext) = output.rsplit_once('.').unwrap_or((output, ""));
    for (i, c) in r.image.components.iter().enumerate() {
        let one = io::Raster::new(
            Image {
                components: vec![c.clone()],
            },
            1,
            false,
            r.samples,
        );
        save(&format!("{stem}_{i}.{ext}"), &one, d)?;
    }
    Ok(())
}

fn note(input: &str, space: &Space) {
    if let Space::Unconverted(name) = space {
        say!("primejpeg: {input}: colour space {name} written without conversion");
    }
}

type File = std::io::BufWriter<std::fs::File>;

/// Output files created so far by the decode under way, for removal if it fails.
static MADE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn create(path: &str) -> primejpeg::Result<File> {
    let file = std::fs::File::create(path)?;
    MADE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(path.to_string());
    Ok(std::io::BufWriter::with_capacity(1 << 20, file))
}

/// A picture file written a band of rows at a time.
enum Out {
    Pnm(io::pnm::Writer<File>),
    Png(io::png::Writer<File>),
    Pgx(Vec<io::pgx::Writer<File>>),
    Tiff(io::tiff::Writer<File>),
    Yuv(io::yuv::Writer<File>),
}

impl Out {
    fn pgx(output: &str, first: &Image, heights: &[u32], note: bool) -> primejpeg::Result<Out> {
        let (stem, ext) = output.rsplit_once('.').unwrap_or((output, ""));
        let n = first.components.len();
        let mut out = Vec::with_capacity(n);
        for (i, (c, &h)) in first.components.iter().zip(heights).enumerate() {
            let name = if n == 1 && ext == "pgx" {
                output.to_string()
            } else {
                format!("{stem}_{i}.pgx")
            };
            if note {
                say!("primejpeg: cannot write PGM/PPM, wrote {name}");
            }
            out.push(io::pgx::Writer::new(create(&name)?, c, h)?);
        }
        Ok(Out::Pgx(out))
    }

    fn rendered(
        output: &str,
        png: bool,
        r: &Rendered,
        height: u32,
        meta: &io::Metadata,
    ) -> primejpeg::Result<Out> {
        let image = &r.image;
        if png {
            return match io::png::Writer::new(create(output)?, image, height, meta)? {
                Some(w) => Ok(Out::Png(w)),
                None => Err(primejpeg::Error::Unsupported {
                    what: "PNG output",
                    detail: "channels are signed, empty or differ in size".into(),
                }),
            };
        }
        if let Some(w) = io::pnm::Writer::new(create(output)?, image, height)? {
            return Ok(Out::Pnm(w));
        }
        std::fs::remove_file(output)?;
        let heights: Vec<u32> = image
            .components
            .iter()
            .map(|c| c.height + height - r.height)
            .collect();
        Out::pgx(output, image, &heights, true)
    }

    fn rows(&mut self, image: &Image) -> primejpeg::Result<()> {
        match self {
            Out::Pnm(w) => w.rows(image),
            Out::Png(w) => w.rows(image),
            Out::Pgx(ws) => ws
                .iter_mut()
                .zip(&image.components)
                .try_for_each(|(w, c)| w.rows(c)),
            Out::Yuv(w) => w.rows(image),
            Out::Tiff(_) => unreachable!("TIFF takes rasters"),
        }
    }

    fn finish(self) -> primejpeg::Result<()> {
        match self {
            Out::Pnm(w) => w.finish().map(drop),
            Out::Png(w) => w.finish().map(drop),
            Out::Pgx(ws) => ws.into_iter().try_for_each(|w| w.finish().map(drop)),
            Out::Tiff(w) => w.finish().map(drop),
            Out::Yuv(w) => {
                let l = w.layout();
                w.finish()?;
                say!("primejpeg: wrote {}x{} {}", l.width, l.height, l.name());
                Ok(())
            }
        }
    }
}

/// Output formats written from the whole picture at once, never in bands of rows.
const WHOLE: &[&str] = &["bmp", "dib", "tga", "pfm", "pam", "pbm"];

/// Decodes `data` as the options ask and writes the picture, in bands of rows where the output
/// format and the options allow it.
fn write_decoded(
    input: &str,
    data: &[u8],
    output: &str,
    d: &Decode,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut doc = match (d.codestream, d.layer) {
        (Some(c), _) => Document::parse_codestream(data, c)?,
        (None, Some(l)) => Document::parse_layer(data, l)?,
        _ if d.strict => Document::parse_strict(data)?,
        _ => Document::parse_main_header(data)?,
    };
    if let Some(b) = d.budget {
        let siz = &doc.codestream.siz;
        let pixels = (siz.width - siz.x0) as f64 * (siz.height - siz.y0) as f64;
        let bytes = match b {
            Budget::Bytes(n) => n,
            Budget::Rate(r) => (r * pixels / 8.0) as usize,
        };
        doc = doc.truncated(data, bytes)?;
    }
    doc.codestream.exact = d.exact;
    doc.codestream.precise = d.precise;
    doc.codestream.true_zero = d.true_zero;
    doc.codestream.tolerance = d.tolerance;
    let mut view = d.view.clone();
    if let Some(t) = d.tile {
        view.region = Some(doc.tile_region(t)?);
    }
    if let Some((w, h)) = d.size {
        let fit = doc.fit(w, h)?;
        view.reduce = fit.reduce;
        view.layers = view.layers.or(fit.layers);
    }
    let ext = io::extension(output);
    let whole = WHOLE.contains(&ext.as_str());
    // A picture asked for at a size of its own is decoded at the smallest resolution that
    // is at least as large, the region's where there is one.
    let mut target = None;
    if let Some(scaled) = d.scale {
        let at = |reduce: u32| {
            doc.view_size(
                &View {
                    reduce,
                    ..view.clone()
                },
                None,
            )
        };
        let (w, h) = at(0)?;
        let (tw, th) = match scaled {
            Scaled::By(f) => ((w as f64 * f).round() as u32, (h as f64 * f).round() as u32),
            Scaled::To(w, h) => (w, h),
        };
        let (tw, th) = (tw.max(1), th.max(1));
        let levels = doc
            .codestream
            .main
            .cod
            .as_ref()
            .map_or(0, |c| c.coding.levels) as u32;
        let enough = |r: &u32| at(*r).is_ok_and(|(w, h)| w >= tw && h >= th);
        view.reduce = (0..=levels).rev().find(enough).unwrap_or(0);
        target = Some((tw, th));
    }
    doc.walk_view(data, &view)?;
    let turned = d.orient != Orientation::default();
    if whole || d.picks() || d.raw.is_some() || target.is_some() || turned {
        return write_whole(input, &doc, data, output, &view, d, target);
    }
    if matches!(ext.as_str(), "pgm" | "ppm" | "pnm")
        && d.bits.is_empty()
        && !d.rgb
        && let Some((w, h, n, bits)) = doc.bytes_layout(data, &view)?
    {
        return write_pnm(input, &doc, data, output, &view, (w, h, n, bits), d);
    }
    let mut out: Option<Out> = None;
    let mut fail = None;
    let warnings = if matches!(ext.as_str(), "yuv" | "raw" | "pgx") {
        let heights = (0..doc.codestream.siz.components.len())
            .map(|c| doc.view_size(&view, Some(c)).map(|s| s.1))
            .collect::<primejpeg::Result<Vec<u32>>>()?;
        let mut put = |s: &mut Image| {
            rescale(&mut s.components, &d.bits);
            let o = match &mut out {
                Some(o) => o,
                None if ext == "pgx" => out.insert(Out::pgx(output, s, &heights, false)?),
                None => out.insert(Out::Yuv(io::yuv::Writer::new(
                    create(output)?,
                    s,
                    &heights,
                )?)),
            };
            o.rows(s)
        };
        doc.decode_view_stripes(data, &view, &mut |s| {
            if fail.is_none() {
                fail = put(s).err();
            }
            Ok(())
        })?
    } else {
        let tiff = matches!(ext.as_str(), "tif" | "tiff" | "btf" | "tf8");
        let big = d.write.bigtiff || matches!(ext.as_str(), "btf" | "tf8");
        let mut put = |r: &mut Rendered, height: u32| {
            if out.is_none() {
                note(input, &r.space);
            }
            adjust_rendered(r, d);
            if !tiff {
                let o = match &mut out {
                    Some(o) => o,
                    None => {
                        let meta = d.meta(&doc, data, &r.space);
                        out.insert(Out::rendered(output, ext == "png", r, height, &meta)?)
                    }
                };
                return o.rows(&r.image);
            }
            let mut x = io::from_rendered(&doc, data, r.take())?;
            if d.bare {
                x.meta = io::Metadata::default();
            }
            match &mut out {
                Some(Out::Tiff(t)) => t.rows(&x)?,
                _ => {
                    let mut t = io::tiff::Writer::new(
                        create(output)?,
                        &x,
                        height,
                        d.write.deflate,
                        big,
                        d.write.packed,
                    )?;
                    t.rows(&x)?;
                    out = Some(Out::Tiff(t));
                }
            }
            r.image = x.image;
            Ok(())
        };
        doc.render_view_stripes(data, &view, tiff, &mut |r, h| {
            if fail.is_none() {
                fail = put(r, h).err();
            }
            Ok(())
        })?
    };
    if d.budget.is_none() {
        warn(input, &warnings);
    }
    if let Some(e) = fail {
        return Err(e.into());
    }
    if let Some(o) = out {
        o.finish()?;
    }
    Ok(())
}

/// Writes PGM or PPM rows straight from the decoder's interleaved samples.
fn write_pnm(
    input: &str,
    doc: &Document,
    data: &[u8],
    output: &str,
    view: &View,
    (w, h, n, bits): (u32, u32, usize, u8),
    d: &Decode,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write as _;
    let mut f = create(output)?;
    let kind = if n == 3 { "P6" } else { "P5" };
    write!(f, "{kind}\n{w} {h}\n{}\n", (1u32 << bits) - 1)?;
    let mut fail = None;
    let warnings = doc
        .decode_view_bytes(data, view, true, &mut |rows| {
            if fail.is_none() {
                fail = f.write_all(rows).err();
            }
            Ok(())
        })?
        .ok_or("PGM/PPM rows need rendering")?;
    if d.budget.is_none() {
        warn(input, &warnings);
    }
    if let Some(e) = fail {
        return Err(e.into());
    }
    f.flush()?;
    Ok(())
}

fn pair(v: &str, sep: char) -> Result<(u32, u32), String> {
    let (a, b) = v
        .split_once(sep)
        .ok_or_else(|| format!("expected two numbers separated by '{sep}' in '{v}'"))?;
    let n = |s: &str| s.parse::<u32>().map_err(|_| format!("bad number '{s}'"));
    Ok((n(a)?, n(b)?))
}

fn exponent(v: u32) -> Result<u8, String> {
    if v.is_power_of_two() {
        Ok(v.trailing_zeros() as u8)
    } else {
        Err(format!("{v} is not a power of two"))
    }
}

fn list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, String> {
    v.split(',')
        .map(|s| s.trim().parse().map_err(|_| format!("bad value '{s}'")))
        .collect()
}

fn progression(v: &str) -> Result<primejpeg::codestream::Progression, String> {
    use primejpeg::codestream::Progression;
    Ok(match v.to_ascii_uppercase().as_str() {
        "LRCP" => Progression::Lrcp,
        "RLCP" => Progression::Rlcp,
        "RPCL" => Progression::Rpcl,
        "PCRL" => Progression::Pcrl,
        "CPRL" => Progression::Cprl,
        v => return Err(format!("unknown progression order {v}")),
    })
}

fn modes(v: &str) -> Result<primejpeg::codestream::BlockStyle, String> {
    let mut m = 0u8;
    for name in v.split(['|', '+']) {
        m |= match name.to_ascii_uppercase().as_str() {
            "BYPASS" => 0x01,
            "RESET" => 0x02,
            "RESTART" => 0x04,
            "CAUSAL" => 0x08,
            "HT" => 0x40,
            "ERTERM" => 0x10,
            "SEGMARK" => 0x20,
            "NONE" | "" => 0,
            v => return Err(format!("unknown mode {v}")),
        };
    }
    Ok(primejpeg::codestream::BlockStyle(m))
}

fn precincts(v: &str) -> Result<Vec<(u8, u8)>, String> {
    v.split([',', '/'])
        .map(|p| {
            let (w, h) = pair(p, 'x')?;
            Ok((exponent(w)?, exponent(h)?))
        })
        .collect()
}

fn yes(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "yes" | "y" | "true" | "1" | "on" => Ok(true),
        "no" | "n" | "false" | "0" | "off" => Ok(false),
        _ => Err(format!("expected yes or no, got '{v}'")),
    }
}

fn scope(s: &str) -> Result<(Option<u32>, Option<usize>), String> {
    let bad = || format!("bad scope '{s}': use cN, tN or tNcN");
    let s = s.to_ascii_lowercase();
    let (t, c) = match s.strip_prefix('t') {
        Some(rest) => match rest.split_once('c') {
            Some((t, c)) => (Some(t), Some(c)),
            None => (Some(rest), None),
        },
        None => (None, Some(s.strip_prefix('c').ok_or_else(bad)?)),
    };
    let t = t.map(|v| v.parse::<u32>().map_err(|_| bad())).transpose()?;
    let c = c
        .map(|v| v.parse::<usize>().map_err(|_| bad()))
        .transpose()?;
    Ok((t, c))
}

/// One `--set` argument: a scope, then the coding settings that differ in it.
fn set_override(o: &mut primejpeg::encode::Options, v: &str) -> Result<(), String> {
    use primejpeg::encode::{Coding, Override};
    let (head, rest) = v
        .split_once(':')
        .ok_or_else(|| format!("expected SCOPE:key=value in '{v}'"))?;
    let (tile, component) = scope(head)?;
    let mut coding = Coding::default();
    for kv in rest.split(':') {
        let (k, val) = kv
            .split_once('=')
            .ok_or_else(|| format!("expected key=value in '{kv}'"))?;
        let num = |s: &str| s.parse::<f64>().map_err(|_| format!("bad number '{s}'"));
        match k {
            "levels" => coding.levels = Some(num(val)? as u8),
            "blocks" => {
                let (w, h) = pair(val, 'x')?;
                coding.block = Some((exponent(w)?, exponent(h)?));
            }
            "precincts" => coding.precincts = Some(precincts(val)?),
            "modes" => coding.modes = Some(modes(val)?),
            "reversible" => coding.reversible = Some(yes(val)?),
            "step" => coding.step = Some(num(val)?),
            "guard" => coding.guard_bits = Some(num(val)? as u8),
            "derived" => coding.derived = Some(yes(val)?),
            "order" => match (tile, component) {
                (Some(t), None) => o.tile_progression.push((t, progression(val)?)),
                _ => return Err("order can only be set for a whole tile (tN)".into()),
            },
            "layers" => match (tile, component) {
                (Some(t), None) => o.tile_layers.push((t, num(val)? as u16)),
                _ => return Err("layers can only be set for a whole tile (tN)".into()),
            },
            _ => return Err(format!("unknown setting '{k}'")),
        }
    }
    if coding != Coding::default() {
        o.overrides.push(Override {
            tile,
            component,
            coding,
        });
    }
    Ok(())
}

fn pocs(v: &str) -> Result<(Option<u32>, Vec<primejpeg::codestream::PocEntry>), String> {
    let (tile, body) = match v.split_once(':') {
        Some((t, b)) => (
            Some(
                t.trim_start_matches(['t', 'T'])
                    .parse::<u32>()
                    .map_err(|_| format!("bad tile '{t}'"))?,
            ),
            b,
        ),
        None => (None, v),
    };
    let entries = body
        .split('/')
        .map(|e| {
            let f: Vec<&str> = e.split(',').collect();
            if f.len() != 6 {
                return Err(format!("expected RS,CS,LE,RE,CE,ORDER in '{e}'"));
            }
            let n = |s: &str| s.parse::<u32>().map_err(|_| format!("bad number '{s}'"));
            Ok(primejpeg::codestream::PocEntry {
                resolution_start: n(f[0])? as u8,
                component_start: n(f[1])? as u16,
                layer_end: n(f[2])? as u16,
                resolution_end: n(f[3])? as u8,
                component_end: n(f[4])? as u16,
                progression: progression(f[5])?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((tile, entries))
}

fn mask(v: &str) -> Result<primejpeg::encode::Mask, Box<dyn std::error::Error>> {
    let (path, threshold) = v.rsplit_once(',').unwrap_or((v, "0.5"));
    let r = io::read(path, &std::fs::read(path)?, None)?;
    let c = &r.image.components[0];
    let top = ((1u64 << c.precision) - 1) as f32;
    Ok(primejpeg::encode::Mask {
        width: c.width,
        height: c.height,
        values: c.data.iter().map(|&v| v as f32 / top).collect(),
        threshold: threshold.parse()?,
    })
}

/// A box from a file: a whole box already, or a line naming its four-character type followed by
/// the contents.
fn user_box(data: &[u8]) -> Option<Vec<u8>> {
    let whole =
        data.len() >= 8 && u32::from_be_bytes(data[..4].try_into().ok()?) as usize == data.len();
    if whole {
        return Some(data.to_vec());
    }
    let line = data
        .iter()
        .position(|&c| c == b'\n')
        .filter(|&n| n <= 128)?;
    let kind = data[..line].strip_suffix(b"\r").unwrap_or(&data[..line]);
    let kind: [u8; 4] = kind.try_into().ok()?;
    let body = &data[line + 1..];
    let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    Some(out)
}

/// `P,E` or `PFE` (as `24F8`): float samples kept as P-bit floats with E exponent bits.
fn float_format(v: &str) -> Result<(u8, u8), String> {
    let (p, e) = v
        .split_once([',', 'F', 'f'])
        .ok_or_else(|| format!("expected BITS,EXPONENT or BITSFEXPONENT, not {v}"))?;
    let n = |s: &str| s.parse::<u8>().map_err(|_| format!("bad number in {v}"));
    Ok((n(p)?, n(e)?))
}

/// `--label [rect:X,Y,W,H:|ellipse:CX,CY,RX,RY:|layer:N:|codestream:N:]TEXT` as an association
/// of what the label names, if anything, and the label.
fn described(v: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use primejpeg::jp2::{self, RegionDesc};
    let (target, text) = match v.split_once(':') {
        Some((k @ ("rect" | "ellipse" | "layer" | "codestream"), rest)) => {
            let (args, text) = rest.split_once(':').ok_or("expected KIND:NUMBERS:TEXT")?;
            let n: Vec<u32> = list(args)?;
            let what = match (k, n.as_slice()) {
                ("layer", [l]) => jp2::numbers_box(&[2 << 24 | l]),
                ("codestream", [c]) => jp2::numbers_box(&[1 << 24 | c]),
                ("rect" | "ellipse", [x, y, w, h]) => jp2::regions_box(&[RegionDesc {
                    coded: false,
                    kind: (k == "ellipse") as u8,
                    priority: 0,
                    x: *x,
                    y: *y,
                    width: *w,
                    height: *h,
                }]),
                _ => return Err(format!("bad numbers in --label {v}").into()),
            };
            (Some(what), text)
        }
        _ => (None, v),
    };
    let mut parts: Vec<Vec<u8>> = target.into_iter().collect();
    parts.push(jp2::label_box(text));
    Ok(jp2::association_box(&parts))
}

/// Whether `output` names a JP2 or JPX file.
fn jp2_family(output: &str) -> bool {
    matches!(io::extension(output).as_str(), "jp2" | "jpx" | "jpf")
}

fn be(b: &[u8]) -> u32 {
    u32::from_be_bytes(b[..4].try_into().expect("four bytes"))
}

/// A `colr` box body for `--colour`.
fn colour_spec(v: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use primejpeg::jp2;
    let (spec, order) = v.rsplit_once('@').unwrap_or((v, ""));
    let order: Vec<i32> = if order.is_empty() {
        vec![]
    } else {
        list(order)?
    };
    let (prec, approx) = (*order.first().unwrap_or(&0), *order.get(1).unwrap_or(&0));
    if !(-128..=127).contains(&prec) || !(0..=4).contains(&approx) {
        return Err(format!("precedence -128 to 127 and approximation 0 to 4 in '{v}'").into());
    }
    let (kind, args) = spec.split_once(':').unwrap_or((spec, ""));
    let numbers = || list::<f64>(args);
    let icc = match kind {
        "icc" => Some(std::fs::read(args)?),
        "grey-gamma" | "gray-gamma" => match numbers()?[..] {
            [g, b] => Some(jp2::gamma_profile(g, b, None)),
            _ => return Err("grey-gamma:GAMMA,BETA".into()),
        },
        "rgb-gamma" => {
            let (n, white) = args.rsplit_once(',').ok_or("rgb-gamma needs numbers")?;
            let white = match white {
                "D50" => [0.3457, 0.3585],
                "D65" => [0.3127, 0.3290],
                _ => return Err("rgb-gamma ends in D50 or D65".into()),
            };
            match list::<f64>(n)?[..] {
                [g, b, xr, yr, xg, yg, xb, yb] => Some(jp2::gamma_profile(
                    g,
                    b,
                    Some(([xr, yr, xg, yg, xb, yb], white)),
                )),
                _ => return Err("rgb-gamma:GAMMA,BETA,XR,YR,XG,YG,XB,YB,D50|D65".into()),
            }
        }
        _ => None,
    };
    let mut body = vec![0, prec as u8, approx as u8];
    match &icc {
        Some(p) => {
            body[0] = if jp2::restricted_icc(p) { 2 } else { 3 };
            body.extend(p);
        }
        None => {
            let space = jp2::colour_space_from_name(spec)
                .ok_or_else(|| format!("unknown colour space '{spec}'"))?;
            body[0] = 1;
            body.extend(space.to_be_bytes());
        }
    }
    Ok(body)
}

fn shape(v: &str) -> Result<primejpeg::encode::Shape, String> {
    use primejpeg::encode::Shape;
    let (kind, rest) = v
        .split_once(':')
        .ok_or_else(|| format!("expected rect:X,Y,W,H or ellipse:CX,CY,RX,RY in '{v}'"))?;
    let n: Vec<f64> = list(rest)?;
    if n.len() != 4 || n.iter().any(|x| *x < 0.0) {
        return Err(format!("expected four non-negative numbers in '{v}'"));
    }
    Ok(match kind {
        "rect" => Shape::Rect {
            x: n[0] as u32,
            y: n[1] as u32,
            width: n[2] as u32,
            height: n[3] as u32,
        },
        "ellipse" => Shape::Ellipse {
            cx: n[0],
            cy: n[1],
            rx: n[2],
            ry: n[3],
        },
        _ => return Err(format!("unknown region shape '{kind}'")),
    })
}

fn rows(path: &str) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
    Ok(std::fs::read_to_string(path)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| list(&l.replace([' ', '\t', ';'], ",").replace(",,", ",")))
        .collect::<Result<_, _>>()?)
}

fn mct(v: &str) -> Result<primejpeg::encode::MctKind, Box<dyn std::error::Error>> {
    use primejpeg::encode::MctKind;
    let (kind, arg) = v.split_once(':').unwrap_or((v, ""));
    Ok(match kind {
        "dependency" => MctKind::Dependency,
        "dwt" => MctKind::Wavelet(if arg.is_empty() { 1 } else { arg.parse()? }),
        "matrix" => {
            let m = rows(arg)?;
            let n = m.first().map_or(0, Vec::len);
            if m.len() == n + 1 && m.iter().flatten().all(|v| v.fract() == 0.0) {
                MctKind::Lifting(
                    m.iter()
                        .map(|r| r.iter().map(|&v| v as i32).collect())
                        .collect(),
                )
            } else {
                MctKind::Matrix(m)
            }
        }
        _ => return Err(format!("unknown component transform {v}").into()),
    })
}

fn nlt(v: &str) -> Result<NltKind, Box<dyn std::error::Error>> {
    let (kind, arg) = v.split_once(':').unwrap_or((v, ""));
    Ok(match kind {
        "sign" => NltKind::SignMagnitude,
        "gamma" => match list::<f64>(arg)?[..] {
            [e, s, t, a, b] => NltKind::Gamma { e, s, t, a, b },
            _ => return Err("gamma needs E,S,T,A,B".into()),
        },
        "lut" => {
            let values: Vec<u32> = rows(arg)?.into_iter().flatten().map(|v| v as u32).collect();
            let top = values.iter().max().copied().unwrap_or(1);
            NltKind::Lut {
                dmin: 0.0,
                dmax: 1.0,
                bits: (32 - top.leading_zeros()).max(1) as u8,
                values,
            }
        }
        _ => return Err(format!("unknown point transform {v}").into()),
    })
}

fn kernel(path: &str) -> Result<primejpeg::codestream::part2::Atk, Box<dyn std::error::Error>> {
    use primejpeg::codestream::part2::{Atk, LiftingStep};
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
    let (reversible, k) = match head[..] {
        ["reversible"] => (true, 1.0),
        ["irreversible", k] => (false, k.parse()?),
        _ => return Err("a kernel file starts with 'reversible' or 'irreversible K'".into()),
    };
    let steps = lines
        .map(|l| -> Result<LiftingStep, Box<dyn std::error::Error>> {
            let f: Vec<f64> = list(&l.split_whitespace().collect::<Vec<_>>().join(","))?;
            let (epsilon, beta, coeffs) = if reversible {
                match &f[..] {
                    [e, b, c @ ..] if !c.is_empty() => (*e as u8, *b, c.to_vec()),
                    _ => return Err("a reversible step is EPS BETA C...".into()),
                }
            } else {
                (0, 0.0, f)
            };
            Ok(LiftingStep {
                offset: None,
                epsilon,
                beta,
                coeffs,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Atk {
        index: 2,
        reversible,
        whole_sample: true,
        odd_first: false,
        symmetric_extension: true,
        k,
        steps,
    })
}

fn splits(v: &str) -> Result<Vec<u8>, String> {
    v.split(',')
        .map(|s| match s.trim().to_ascii_uppercase().as_str() {
            "B" => Ok(1),
            "H" => Ok(2),
            "V" => Ok(3),
            s => Err(format!("unknown split {s}: use B, H or V")),
        })
        .collect()
}

/// Reads the input pictures into one raster, a component after another, with the options their
/// formats left for the encoder.
fn read_inputs(
    input: &str,
    args: &[&str],
    o: &mut primejpeg::encode::Options,
) -> Result<(Image, Option<io::Palette>), Box<dyn std::error::Error>> {
    use primejpeg::encode::Options;
    let flag = |name: &str| {
        args.windows(2)
            .rev()
            .find(|w| w[0] == name)
            .map(|w| w[1].to_string())
    };
    let pix = flag("--pix").unwrap_or_else(|| "yuv420p".to_string());
    let frame: usize = flag("--frame").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let range = flag("--float-range")
        .map(|v| -> Result<(f32, f32), String> {
            let v: Vec<f32> = list(&v)?;
            if v.len() != 2 {
                return Err("--float-range needs MIN,MAX".into());
            }
            Ok((v[0], v[1]))
        })
        .transpose()?;
    let float_bits: Option<u8> = flag("--float-bits").map(|v| v.parse()).transpose()?;
    let scale = match (range, float_bits) {
        (None, None) => None,
        (r, b) => {
            let (min, max) = r.unwrap_or((0.0, 1.0));
            Some(io::Scale {
                min,
                max,
                bits: b.unwrap_or(16),
            })
        }
    };
    let paths: Vec<&str> = input.split(',').collect();
    let mut components = Vec::new();
    let mut palette = None;
    for (i, path) in paths.iter().enumerate() {
        let data = std::fs::read(path)?;
        let raw = flag("--size")
            .map(|s| io::yuv::Layout::parse(&s, &pix, frame))
            .transpose()?;
        let mut raster = match flag("--raw") {
            Some(l) => {
                // A file of several images, after any header: image `--frame` of them.
                let l = io::raw::Layout::parse(&l)?;
                let skip: usize = flag("--raw-offset")
                    .map(|v| v.parse())
                    .transpose()?
                    .unwrap_or(0);
                let at = skip + frame * l.image_bytes();
                io::raw::read(
                    data.get(at..)
                        .ok_or("--raw-offset or --frame past the end")?,
                    &l,
                )?
            }
            None => io::read(path, &data, raw)?,
        };
        if args.contains(&"--no-metadata") {
            raster.meta = io::Metadata::default();
        }
        if let Some(v) = flag("--crop") {
            match list::<u32>(&v)?[..] {
                [x, y, w, h] => crop(&mut raster, (x, y, w, h))?,
                _ => return Err("--crop needs X,Y,W,H".into()),
            }
        }
        match flag("--chroma").as_deref() {
            Some("420") => to_420(&mut raster)?,
            Some(c) => return Err(format!("--chroma takes 420, not {c}").into()),
            None => {}
        }
        let mut prepared = Options::default();
        if flag("--nlt").as_deref() == Some("sign") {
            prepared.part2.nlt = Some(NltKind::SignMagnitude);
        }
        prepared.float_format = flag("--float-format")
            .map(|v| float_format(&v))
            .transpose()?;
        let image = io::prepare(&raster, scale, &mut prepared)?;
        if i == 0 {
            adopt(o, prepared, paths.len() == 1);
        }
        if paths.len() == 1
            && raw.is_none()
            && flag("--crop").is_none()
            && flag("--chroma").is_none()
        {
            palette = raster.meta.palette.take();
        }
        components.extend(image.components);
    }
    Ok((Image { components }, palette))
}

fn crop(r: &mut io::Raster, (x, y, w, h): (u32, u32, u32, u32)) -> Result<(), String> {
    for (i, c) in r.image.components.iter_mut().enumerate() {
        let (dx, dy) = r
            .subsampling
            .get(i)
            .map_or((1, 1), |&(a, b)| (a as u32, b as u32));
        let (x0, y0) = (x / dx, y / dy);
        let (x1, y1) = ((x + w).div_ceil(dx), (y + h).div_ceil(dy));
        if w == 0 || h == 0 || x % dx + y % dy != 0 || x1 > c.width || y1 > c.height {
            return Err(format!("--crop {x},{y},{w},{h} does not fit component {i}"));
        }
        let cw = c.width as usize;
        let rows = (y0 as usize..y1 as usize).map(|r| r * cw);
        c.data = rows
            .flat_map(|r| c.data[r + x0 as usize..r + x1 as usize].to_vec())
            .collect();
        (c.width, c.height) = (x1 - x0, y1 - y0);
    }
    Ok(())
}

/// Full-range YCbCr (sYCC) with both chroma planes averaged over 2x2 samples.
fn to_420(r: &mut io::Raster) -> Result<(), String> {
    let comps = &mut r.image.components;
    if r.colours != 3 || !r.subsampling.is_empty() || r.samples != io::Samples::Int {
        return Err("--chroma 420 needs unsampled integer RGB".into());
    }
    let c0 = &comps[0];
    let (w, h, p) = (c0.width as usize, c0.height as usize, c0.precision);
    if comps[..3]
        .iter()
        .any(|c| c.signed || (c.width, c.height, c.precision) != (c0.width, c0.height, p))
    {
        return Err("--chroma 420 needs equal unsigned RGB channels".into());
    }
    let (mid, max) = ((1i64 << (p - 1)) as f64, ((1i64 << p) - 1) as f64);
    let ycc: Vec<[f64; 3]> = (0..w * h)
        .map(|i| {
            let [r, g, b] = [0, 1, 2].map(|k| comps[k].data[i] as f64);
            [
                0.299 * r + 0.587 * g + 0.114 * b,
                -0.168736 * r - 0.331264 * g + 0.5 * b + mid,
                0.5 * r - 0.418688 * g - 0.081312 * b + mid,
            ]
        })
        .collect();
    let q = |v: f64| v.round().clamp(0.0, max) as i32;
    comps[0].data = ycc.iter().map(|v| q(v[0])).collect();
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    for k in 1..3 {
        comps[k].data = (0..cw * ch)
            .map(|i| {
                let (x, y) = (i % cw * 2, i / cw * 2);
                let at = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
                let near = at.iter().filter(|&&(a, b)| a < w && b < h);
                let n = near.clone().count() as f64;
                q(near.map(|&(a, b)| ycc[b * w + a][k]).sum::<f64>() / n)
            })
            .collect();
        (comps[k].width, comps[k].height) = (cw as u32, ch as u32);
    }
    r.subsampling = (0..comps.len())
        .map(|k| if k == 1 || k == 2 { (2, 2) } else { (1, 1) })
        .collect();
    Ok(())
}

/// Takes over what the input file said of itself: metadata always, and colour, alpha and
/// sub-sampling where it is the only input.
fn adopt(o: &mut primejpeg::encode::Options, p: primejpeg::encode::Options, single: bool) {
    o.boxes = p.boxes;
    o.icc = p.icc;
    o.resolution = p.resolution;
    o.pixel_formats = p.pixel_formats;
    if p.part2.nlt.is_some() {
        o.part2.nlt = p.part2.nlt;
    }
    if single {
        o.alpha = p.alpha;
        o.colour_space = p.colour_space;
        o.subsampling = p.subsampling;
        o.mct = p.mct;
    }
}

type Rows = (Box<dyn io::rows::RowSource + Send>, io::Raster);

fn ints(src: impl io::rows::RowSource + Send + 'static) -> Option<Rows> {
    let image = Image {
        components: src.layout().to_vec(),
    };
    let colours = if image.components.len() >= 3 { 3 } else { 1 };
    let r = io::Raster::new(image, colours, false, io::Samples::Int);
    Some((Box::new(src), r))
}

/// The input as a source of rows, for encoding without the whole picture in memory; none where the
/// input or the options need it whole.
fn row_source(input: &str, args: &[&str]) -> Result<Option<Rows>, Box<dyn std::error::Error>> {
    let shaped = [
        "--crop",
        "--chroma",
        "--size",
        "--float-range",
        "--float-bits",
        "--profile",
        "--nlt",
    ];
    if args.iter().any(|a| shaped.contains(a)) {
        return Ok(None);
    }
    let flag = |name: &str| {
        args.windows(2)
            .find(|w| w[0] == name)
            .map(|w| w[1].to_string())
    };
    if let Some(spec) = flag("--raw") {
        if input.contains(',') {
            return Ok(None);
        }
        let l = io::raw::Layout::parse(&spec)?;
        let skip: usize = flag("--raw-offset")
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(0);
        let frame: usize = flag("--frame").map(|v| v.parse()).transpose()?.unwrap_or(0);
        let at = skip + frame * l.image_bytes();
        let src = io::raw::Rows::new(io::Source::open(input)?, &l, at)?;
        let mut r = ints(src);
        if let Some((_, raster)) = &mut r
            && l.sampling.iter().any(|&s| s != (1, 1))
        {
            raster.subsampling = l.sampling;
        }
        return Ok(r);
    }
    // A component a file, as PGX or PGM, is read a few rows of each at a time.
    if input.contains(',') {
        let mut parts: Vec<Box<dyn io::rows::RowSource + Send>> = Vec::new();
        for part in input.split(',') {
            let src = io::Source::open(part)?;
            match io::extension(part).as_str() {
                "pgx" => parts.push(Box::new(io::pgx::Rows::new(src)?)),
                "pgm" => parts.push(Box::new(io::pnm::Rows::new(src)?)),
                _ => return Ok(None),
            }
        }
        return Ok(io::rows::Planar::new(parts).ok().and_then(ints));
    }
    Ok(match io::extension(input).as_str() {
        "pgx" => ints(io::pgx::Rows::new(io::Source::open(input)?)?),
        "pbm" | "pgm" | "ppm" | "pnm" => ints(io::pnm::Rows::new(io::Source::open(input)?)?),
        "tif" | "tiff" | "btf" | "tf8" => io::tiff::Rows::new(io::Source::open(input)?)?.map(|t| {
            let r = t.raster().clone();
            (Box::new(t) as Box<dyn io::rows::RowSource + Send>, r)
        }),
        _ => None,
    })
}

fn encode(input: &str, output: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    // A rules file of one's own gives its options first; what the command line says wins, and
    // the file made is checked against the rules.
    let Some(i) = args.iter().position(|&a| a == "--rules") else {
        return encode_with(input, output, args);
    };
    let path = args.get(i + 1).ok_or("--rules needs a file")?;
    let rules = primejpeg::profile::Rules::parse(&std::fs::read_to_string(path)?)?;
    let given: Vec<String> = rules.options();
    let mut all: Vec<&str> = given.iter().map(String::as_str).collect();
    all.extend(args[..i].iter().chain(&args[i + 2..]));
    encode_with(input, output, &all)?;
    let broken = rules.check(&std::fs::read(output)?)?;
    if let Some(v) = broken.first() {
        let _ = std::fs::remove_file(output);
        return Err(format!("{path}: {} ({} broken)", v.detail, broken.len()).into());
    }
    Ok(())
}

fn encode_with(input: &str, output: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    use primejpeg::encode::{self, Options};
    use primejpeg::profile;
    let mut o = Options::default();
    let whole = args.contains(&"--float-format") || args.contains(&"--repeat");
    let rows = if whole {
        None
    } else {
        row_source(input, args)?
    };
    if let Some((mut src, mut raster)) = rows {
        if args.contains(&"--no-metadata") {
            raster.meta = io::Metadata::default();
        }
        let mut prepared = Options::default();
        let image = io::prepare(&raster, None, &mut prepared)?;
        adopt(&mut o, prepared, true);
        let (mut o, _) = options(&image, o, args)?;
        o.jpx = matches!(io::extension(output).as_str(), "jpx" | "jpf");
        let jp2 = jp2_family(output);
        let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(output)?);
        let done = encode::encode_rows_to(&mut *src, &o, jp2.then_some(&image), &mut file)
            .and_then(|()| Ok(std::io::Write::flush(&mut file)?));
        if let Err(e) = done {
            drop(file);
            let _ = std::fs::remove_file(output);
            return Err(e.into());
        }
        return index_of(output, args);
    }
    let (mut image, palette) = read_inputs(input, args, &mut o)?;
    let base = o.clone();
    let (mut o, mut profile) = options(&image, o, args)?;
    let lossless = o.reversible
        && o.layers.last() == Some(&encode::Layer::All)
        && o.quality.is_none()
        && o.qfactor.is_none()
        && profile.is_none();
    let indexed = lossless && !args.contains(&"--no-palette");
    if let Some(p) = palette.filter(|_| indexed)
        && jp2_family(output)
    {
        image = Image {
            components: vec![p.indices],
        };
        let indexed = Options {
            alpha: p.columns.len() == 2 || p.columns.len() == 4,
            palette: Some((p.columns, p.bits)),
            ..base
        };
        (o, profile) = options(&image, indexed, args)?;
    }
    o.jpx = matches!(io::extension(output).as_str(), "jpx" | "jpf");
    let code = || match &profile {
        Some(p) => profile::encode(&image, &o, p),
        None => encode::encode(&image, &o),
    };
    // Speed runs: the picture held in memory is coded this many more times.
    let repeat: usize = args
        .windows(2)
        .find(|w| w[0] == "--repeat")
        .map(|w| w[1].parse())
        .transpose()?
        .unwrap_or(0);
    let start = std::time::Instant::now();
    let codestream = code()?;
    if repeat > 0 {
        let first = start.elapsed().as_secs_f64();
        let again = std::time::Instant::now();
        for _ in 0..repeat {
            code()?;
        }
        say!(
            "primejpeg: first save {:.2} ms, then {:.2} ms a save over {repeat} more",
            first * 1e3,
            again.elapsed().as_secs_f64() * 1e3 / repeat as f64
        );
    }
    let bytes = if jp2_family(output) {
        encode::wrap_jp2(&image, &codestream, &o)?
    } else {
        codestream
    };
    std::fs::write(output, bytes)?;
    index_of(output, args)
}

/// Writes what `--index`, `--block-stats`, `--jpip-index` and `--layer-info` ask for from the
/// file just made.
fn index_of(output: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let path = |flag: &str| args.windows(2).find(|w| w[0] == flag).map(|w| w[1]);
    if args.contains(&"--layer-info") {
        let file = std::fs::read(output)?;
        let doc = Document::parse(&file)?;
        let at = doc.codestream_offset;
        let cs = with_layer_info(doc.codestream_bytes(&file))?;
        let mut out = file[..at].to_vec();
        // The codestream box grows by the comment where its length is written.
        if at >= 8 && &file[at - 4..at] == b"jp2c" {
            let len = u32::from_be_bytes(file[at - 8..at - 4].try_into()?);
            if len != 0 {
                let grown = len as usize + cs.len() - doc.codestream_bytes(&file).len();
                out[at - 8..at - 4].copy_from_slice(&(grown as u32).to_be_bytes());
            }
        }
        out.extend(&cs);
        out.extend(&file[at + doc.codestream_bytes(&file).len()..]);
        std::fs::write(output, out)?;
    }
    let (index, stats) = (path("--index"), path("--block-stats"));
    if args.contains(&"--jpip-index") {
        let file = std::fs::read(output)?;
        std::fs::write(output, primejpeg::index::append(&file)?)?;
    }
    if index.is_none() && stats.is_none() {
        return Ok(());
    }
    let file = std::fs::read(output)?;
    if let Some(p) = index {
        write_index(p, &file)?;
    }
    if let Some(p) = stats {
        write_block_stats(p, &file)?;
    }
    Ok(())
}

/// Prints the compressed bytes a decode of `view` reads, by quality layer and by resolution.
fn print_stats(file: &[u8], view: &View) -> Result<(), Box<dyn std::error::Error>> {
    let doc = Document::parse(file)?;
    let data = doc.codestream_bytes(file);
    let cs = &doc.codestream;
    let layers = cs.main.cod.as_ref().map_or(1, |c| c.layers as usize);
    let keep = view.layers.map_or(layers, usize::from).min(layers);
    let (mut by_layer, mut by_res) = (vec![0usize; layers], Vec::<usize>::new());
    for t in 0..cs.siz.tile_count() as u32 {
        let mut prev = 0;
        for sp in primejpeg::decode::t2::packet_spans(cs, data, t)? {
            let n = sp.end - prev;
            prev = sp.end;
            let levels = cs.coding_for(Some(t as u16), sp.component as u16).levels as u32;
            if (sp.layer as usize) >= keep || sp.resolution + view.reduce > levels {
                continue;
            }
            by_layer[sp.layer as usize] += n;
            if by_res.len() <= sp.resolution as usize {
                by_res.resize(sp.resolution as usize + 1, 0);
            }
            by_res[sp.resolution as usize] += n;
        }
    }
    let total: usize = by_layer.iter().sum();
    eprintln!("primejpeg: {total} packet bytes read of {}", data.len());
    let mut sum = 0;
    for (l, n) in by_layer.iter().enumerate().take(keep) {
        sum += n;
        eprintln!("  layer {l}: {n} bytes, {sum} through it");
    }
    for (r, n) in by_res.iter().enumerate() {
        eprintln!("  resolution {r}: {n} bytes");
    }
    Ok(())
}

/// Writes one CSV row per code-block of `file`: where it is, its missing bit-planes, coding
/// passes and bytes.
fn write_block_stats(path: &str, file: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    use std::fmt::Write;
    let doc = Document::parse(file)?;
    let data = doc.codestream_bytes(file);
    let cs = &doc.codestream;
    let mut out = String::from(
        "tile,component,resolution,precinct,band,block,x0,y0,x1,y1,zero_planes,passes,bytes\n",
    );
    for t in 0..cs.siz.tile_count() as u32 {
        if cs.parts(t).next().is_none() {
            continue;
        }
        let tile = primejpeg::decode::t2::read_tile(cs, data, t)?;
        for (c, tc) in tile.components.iter().enumerate() {
            for (r, precincts) in tc.precincts.iter().enumerate() {
                for (p, precinct) in precincts.iter().enumerate() {
                    for (b, band) in precinct.bands.iter().enumerate() {
                        for (k, blk) in band.blocks.iter().enumerate() {
                            let bytes: usize = blk.segments.iter().map(|s| s.data.len()).sum();
                            let q = blk.rect;
                            writeln!(
                                out,
                                "{t},{c},{r},{p},{b},{k},{},{},{},{},{},{},{bytes}",
                                q.x0, q.y0, q.x1, q.y1, blk.zero_bitplanes, blk.passes
                            )?;
                        }
                    }
                }
            }
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

type Coding = (
    primejpeg::encode::Options,
    Option<primejpeg::profile::Profile>,
);

/// `[cN:][lN:][ll|hl|lh|hh:]W`: a weight for the subbands of a component, level and
/// orientation.
fn band_weight(v: &str) -> Result<primejpeg::encode::BandWeight, String> {
    use primejpeg::decode::geom::Orientation;
    let mut parts: Vec<&str> = v.split(':').collect();
    let weight = parts
        .pop()
        .and_then(|w| w.parse().ok())
        .ok_or(format!("band weight {v} needs a number last"))?;
    let mut b = primejpeg::encode::BandWeight {
        component: None,
        level: None,
        orientation: None,
        weight,
    };
    for p in parts {
        let p = p.to_ascii_lowercase();
        let bad = || format!("bad band weight field {p}");
        match p.as_str() {
            "ll" => b.orientation = Some(Orientation::Ll),
            "hl" => b.orientation = Some(Orientation::Hl),
            "lh" => b.orientation = Some(Orientation::Lh),
            "hh" => b.orientation = Some(Orientation::Hh),
            _ if p.starts_with('c') => b.component = Some(p[1..].parse().map_err(|_| bad())?),
            _ if p.starts_with('l') => b.level = Some(p[1..].parse().map_err(|_| bad())?),
            _ => return Err(format!("bad band weight field {p}")),
        }
    }
    Ok(b)
}

/// `key=value,...` over the constants of the quality model.
fn quality_model(m: &mut primejpeg::encode::QualityModel, v: &str) -> Result<(), String> {
    for kv in v.split(',') {
        let (k, x) = kv
            .split_once('=')
            .ok_or(format!("quality model takes key=value, not {kv}"))?;
        let x: f64 = x.parse().map_err(|_| format!("bad number in {kv}"))?;
        match k {
            "base" => m.base = x,
            "slope" => m.slope = x,
            "frequency" => m.frequency = x,
            "peak" => m.peak = x,
            "chroma" => m.chroma = x,
            "floor" => m.floor = x,
            _ => return Err(format!("unknown quality model key {k}")),
        }
    }
    Ok(())
}

fn tile_split(v: &str) -> Result<primejpeg::encode::TilePartSplit, String> {
    use primejpeg::encode::TilePartSplit;
    Ok(match v.to_ascii_uppercase().as_str() {
        "R" => TilePartSplit::Resolution,
        "L" => TilePartSplit::Layer,
        "C" => TilePartSplit::Component,
        v => return Err(format!("unknown split {v}")),
    })
}

/// Sub-sampling implied by component sizes, when each size has exactly one factor.
fn subsampling(image: &Image) -> Option<Vec<(u8, u8)>> {
    let comps = &image.components;
    let w = comps.iter().map(|c| c.width).max()?;
    let h = comps.iter().map(|c| c.height).max()?;
    if comps.iter().all(|c| (c.width, c.height) == (w, h)) {
        return None;
    }
    let factor = |full: u32, n: u32| {
        let mut fits = (1..=255u32).filter(|&d| full.div_ceil(d) == n);
        let d = fits.next()?;
        fits.next().is_none().then_some(d as u8)
    };
    comps
        .iter()
        .map(|c| Some((factor(w, c.width)?, factor(h, c.height)?)))
        .collect()
}

/// The encode command's arguments as encoder options.
fn options(
    image: &Image,
    mut o: primejpeg::encode::Options,
    args: &[&str],
) -> Result<Coding, Box<dyn std::error::Error>> {
    use primejpeg::encode::{Layer, Packed, Roi};
    use primejpeg::profile::Profile;
    let flag_value = |name: &str| {
        args.windows(2)
            .rev()
            .find(|w| w[0] == name)
            .map(|w| w[1].to_string())
    };
    let fps: Option<f64> = flag_value("--fps").map(|v| v.parse()).transpose()?;
    let mut profile = flag_value("--profile")
        .map(|v| Profile::parse(&v))
        .transpose()?;
    if let Some(p) = profile.as_mut() {
        p.fps = fps.or(p.fps);
        if let Some(t) = flag_value("--tiles") {
            o.tile_size = Some(pair(&t, 'x')?);
        }
        p.apply(&mut o, image);
    }
    let mut rates: Vec<f64> = Vec::new();
    let mut slopes: Vec<f64> = Vec::new();
    let mut layers: Option<usize> = None;
    let (mut lossless, mut irreversible) = (false, false);
    let mut slope_spacing = false;
    let mut roi = Roi::default();
    let mut colours = Vec::new();
    let mut ht = false;
    let mut psnrs: Vec<f64> = Vec::new();
    let mut ratios: Vec<f64> = Vec::new();
    let mut transform = None;
    let mut transformed = Vec::new();
    let mut it = args.iter();
    while let Some(&flag) = it.next() {
        let mut value = || -> Result<&str, String> {
            it.next()
                .copied()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--profile" | "--fps" | "--size" | "--pix" | "--frame" | "--float-range"
            | "--float-format" | "--float-bits" | "--raw" | "--index" | "--block-stats"
            | "--crop" | "--chroma" | "--raw-offset" | "--repeat" => {
                value()?;
            }
            "--no-metadata" | "--jpip-index" | "--no-palette" | "--layer-info" => {}
            "--lossless" => lossless = true,
            "--irreversible" => irreversible = true,
            "--rate" => rates = list(value()?)?,
            "--slope" => slopes = list(value()?)?,
            "--layers" => layers = Some(value()?.parse()?),
            "--spacing" => {
                slope_spacing = match value()? {
                    "slope" => true,
                    "bytes" => false,
                    v => return Err(format!("unknown layer spacing {v}").into()),
                }
            }
            "--quality" => o.quality = Some(value()?.parse()?),
            "--qfactor" => o.qfactor = Some(value()?.parse()?),
            "--visual" => o.visual = true,
            "--weights" => {
                o.weight_preset = Some(match value()? {
                    "grey" | "gray" => primejpeg::encode::WeightPreset::Grey,
                    "chroma" => primejpeg::encode::WeightPreset::Chroma,
                    v => return Err(format!("unknown weight preset {v}").into()),
                })
            }
            "--band-weight" => o.band_weights.push(band_weight(value()?)?),
            "--quality-model" => quality_model(&mut o.quality_model, value()?)?,
            "--pow2-steps" => o.pow2_steps = true,
            "--masking" => {
                let mut m = primejpeg::encode::Masking::default();
                for kv in value()?
                    .split(',')
                    .filter(|kv| !kv.is_empty() && *kv != "on")
                {
                    let (k, x) = kv
                        .split_once('=')
                        .ok_or(format!("--masking takes key=value, not {kv}"))?;
                    match k {
                        "threshold" => m.threshold = x.parse()?,
                        "strength" => m.strength = x.parse()?,
                        _ => return Err(format!("unknown masking key {k}").into()),
                    }
                }
                o.masking = Some(m);
            }
            "--step-range" => {
                let (lo, hi) = value()?.split_once(',').ok_or("--step-range takes LO,HI")?;
                o.step_range = Some((lo.parse()?, hi.parse()?));
            }
            "--levels" => o.levels = value()?.parse()?,
            "--tiles" => o.tile_size = Some(pair(value()?, 'x')?),
            "--tile-origin" => o.tile_origin = pair(value()?, ',')?,
            "--origin" => o.origin = pair(value()?, ',')?,
            "--order" => o.progression = progression(value()?)?,
            "--blocks" => {
                let (w, h) = pair(value()?, 'x')?;
                o.block = (exponent(w)?, exponent(h)?);
            }
            "--precincts" => o.precincts = precincts(value()?)?,
            "--anchor" => {
                let (x, y) = pair(value()?, ',')?;
                if x > 1 || y > 1 {
                    return Err("--anchor takes 0 or 1 across and down".into());
                }
                o.anchor = (x == 1, y == 1);
            }
            "--modes" => {
                let v = value()?.to_ascii_uppercase().replace(',', "|");
                let (ext, rest): (Vec<&str>, Vec<&str>) =
                    v.split(['|', '+']).partition(|m| m.starts_with("BYPASS_E"));
                for m in ext {
                    o.part2.bypass |= match m {
                        "BYPASS_E1" => 1,
                        "BYPASS_E2" => 2,
                        _ => return Err(format!("unknown mode {m}").into()),
                    };
                }
                o.modes = modes(&rest.join("|"))?;
            }
            "--mct" => transform = Some(mct(value()?)?),
            "--mct-components" => transformed = list(value()?)?,
            "--mct-stage" => {
                let v = value()?;
                let (kind, comps) = v.split_once('@').unwrap_or((v, ""));
                o.part2.mct_stages.push(primejpeg::encode::Mct {
                    kind: mct(kind)?,
                    components: if comps.is_empty() {
                        Vec::new()
                    } else {
                        list(comps)?
                    },
                });
            }
            "--nlt" => o.part2.nlt = Some(nlt(value()?)?),
            "--dco" => o.part2.dco = list(value()?)?,
            "--atk" => o.part2.kernel = Some(kernel(value()?)?),
            "--detail-splits" => {
                let v = value()?;
                let (depth, splits) = v.split_once('/').unwrap_or((v, ""));
                o.part2.detail_splits = Some(primejpeg::encode::DetailSplits {
                    depth: list(depth)?,
                    splits: if splits.is_empty() {
                        Vec::new()
                    } else {
                        list(splits)?
                    },
                });
            }
            "--sso" => {
                let (w, h): (u32, u32) = pair(value()?, 'x')?;
                if !w.is_power_of_two() || !h.is_power_of_two() || w > 1 << 15 || h > 1 << 15 {
                    return Err("--sso cells are powers of two up to 32768".into());
                }
                o.part2.sso = Some((w.ilog2() as u8, h.ilog2() as u8));
            }
            "--trellis" => o.part2.trellis = true,
            "--tile-overlap" => {
                o.part2.tile_overlap = match value()? {
                    "right,down" => Some((true, true)),
                    "right,up" => Some((true, false)),
                    "left,down" => Some((false, true)),
                    "left,up" => Some((false, false)),
                    v => return Err(format!("--tile-overlap {v}: right|left,down|up").into()),
                };
            }
            "--splits" => {
                o.part2.splits = splits(value()?)?;
                o.levels = o.part2.splits.len() as u8;
            }
            "--psnr" => psnrs = list(value()?)?,
            "--ratio" => ratios = list(value()?)?,
            "--max-bytes" => o.max_bytes = Some(value()?.parse()?),
            "--resolution-caps" => {
                let v = value()?;
                match v.split_once(':') {
                    Some((head, caps)) => {
                        let (t, c) = scope(head)?;
                        o.scoped_caps.push((t, c, list(caps)?));
                    }
                    None => o.resolution_caps = list(v)?,
                }
            }
            "--agg-caps" => {
                let v = value()?;
                let (c, to) = v.split_once(':').ok_or("--agg-caps takes C:c0,c1,...")?;
                o.agg_caps
                    .push((c.trim_start_matches('c').parse()?, list(to)?));
            }
            "--layer-planes" => o.fixed_planes = layer_planes(value()?)?,
            "--rate-tolerance" => o.rate_tolerance = value()?.parse::<f64>()? / 100.0,
            "--target-bits" => o.target_bits = Some(value()?.parse()?),
            "--ht" => ht = true,
            "--repeatable" => o.repeatable = true,
            "--keep-strips" => o.keep_strips = true,
            "--subsampling" => {
                o.subsampling = value()?
                    .split(',')
                    .map(|p| {
                        let (x, y) = pair(p, 'x')?;
                        Ok((x as u8, y as u8))
                    })
                    .collect::<Result<_, String>>()?
            }
            "--set" => set_override(&mut o, value()?)?,
            "--poc" => match pocs(value()?)? {
                (None, e) => o.poc = e,
                (Some(t), e) => o.tile_poc.push((t, e)),
            },
            "--roi" => {
                let v = value()?;
                match v.strip_prefix("mask:") {
                    Some(m) => roi.masks.push(mask(m)?),
                    None => roi.shapes.push(shape(v)?),
                }
            }
            "--roi-components" => roi.components = list(value()?)?,
            "--roi-weight" => roi.weight = Some(value()?.parse()?),
            "--roi-levels" => roi.levels = value()?.parse()?,
            "--ppm" => o.packed = Some(Packed::Main),
            "--ppt" => o.packed = Some(Packed::Tile),
            "--threads" => o.threads = Some(value()?.parse()?),
            "--sop" => o.sop = true,
            "--eph" => o.eph = true,
            "--tlm" => o.tlm = true,
            "--plt" => o.plt = true,
            "--plm" => o.plm = true,
            "--tlm-index" => {
                o.tlm = true;
                o.tlm_style.index = Some(match value()? {
                    "0" => 0,
                    "1" => 1,
                    "2" => 2,
                    v => {
                        return Err(
                            format!("TLM tile indices take 0, 1 or 2 bytes, not {v}").into()
                        );
                    }
                })
            }
            "--tlm-length" => {
                o.tlm = true;
                o.tlm_style.length = Some(match value()? {
                    "2" => 2,
                    "4" => 4,
                    v => return Err(format!("TLM lengths take 2 or 4 bytes, not {v}").into()),
                })
            }
            "--plt-split" => {
                o.plt = true;
                o.plt_split = Some(tile_split(value()?)?);
            }
            "--tile-part-bytes" => o.tile_part_bytes = Some(value()?.parse()?),
            "--interleave-tile-parts" => o.interleave = true,
            "--tile-parts" => o.tile_parts = Some(tile_split(value()?)?),
            "--no-mct" => o.mct = Some(false),
            "--guard" => o.guard_bits = value()?.parse()?,
            "--derived" => o.derived = true,
            "--step" => o.step = Some(value()?.parse()?),
            "--comment" => o.comment = Some(value()?.to_string()),
            "--colour" | "--color" => colours.push(colour_spec(value()?)?),
            "--alpha" => o.alpha = true,
            "--layer-per-component" => o.layer_per_component = true,
            "--xml" => o
                .boxes
                .extend(primejpeg::jp2::xml_box(&std::fs::read_to_string(value()?)?)),
            "--label" => o.boxes.extend(described(value()?)?),
            "--abs-steps" => o.abs_steps = Some(list(value()?)?),
            "--abs-ranges" => o.abs_ranges = Some(list(value()?)?),
            "--fix16" => o.fix16 = true,
            "--weighted-steps" => o.weighted_steps = true,
            "--aspect" => {
                let r: f64 = value()?.parse()?;
                if !(r > 0.0 && r.is_finite()) {
                    return Err("--aspect takes a positive ratio".into());
                }
                o.display = Some(Resolution::from_per_metre(3780.0, 3780.0 / r));
            }
            "--box" => {
                for path in value()?.split(',') {
                    o.boxes
                        .extend(user_box(&std::fs::read(path)?).ok_or_else(|| {
                            format!("{path}: neither a whole box nor a type line and its contents")
                        })?);
                }
            }
            f => return Err(format!("unknown option {f}").into()),
        }
    }
    if !roi.shapes.is_empty() || !roi.masks.is_empty() {
        o.roi = Some(roi);
    }
    if let Some((first, rest)) = colours.split_first() {
        match first.as_slice() {
            [1, 0, 0, s @ ..] => (o.colour_space, o.icc) = (Some(be(s)), None),
            [_, 0, 0, icc @ ..] => (o.colour_space, o.icc) = (None, Some(icc.to_vec())),
            _ => return Err("the first --colour is the JP2 one and takes no precedence".into()),
        }
        o.more_colours = rest.to_vec();
    }
    o.part2.mct = transform.map(|kind| primejpeg::encode::Mct {
        kind,
        components: transformed,
    });
    if ht {
        o.modes = primejpeg::codestream::BlockStyle(o.modes.0 | 0x40);
    }
    if o.subsampling.is_empty() {
        o.subsampling = subsampling(image).unwrap_or_default();
    }
    let rate_given = !rates.is_empty()
        || !psnrs.is_empty()
        || !ratios.is_empty()
        || !slopes.is_empty()
        || lossless
        || irreversible
        || layers.is_some()
        || o.quality.is_some()
        || o.qfactor.is_some();
    if profile.is_none() || rate_given {
        let first = &image.components[0];
        let (dx, dy) = o.subsampling.first().copied().unwrap_or((1, 1));
        let pixels = first.width as f64 * dx as f64 * first.height as f64 * dy as f64;
        o.reversible = lossless
            || (!irreversible
                && rates.is_empty()
                && slopes.is_empty()
                && psnrs.is_empty()
                && ratios.is_empty()
                && o.quality.is_none()
                && o.qfactor.is_none());
        let n = layers.unwrap_or(1).max(1);
        rates.sort_by(f64::total_cmp);
        o.layers = if let Some(&top) = rates.last() {
            let bytes = |r: f64| Layer::Bytes((r * pixels / 8.0) as u64);
            if slope_spacing && n > rates.len().min(2) {
                let low = if rates.len() >= 2 {
                    rates[0]
                } else {
                    top / n as f64
                };
                let mut v = vec![bytes(low)];
                v.extend((0..n - 2).map(|_| Layer::Interpolated));
                v.push(bytes(top));
                v
            } else if rates.len() == 1 && n > 1 {
                (0..n)
                    .map(|k| bytes(top / 2f64.powi((n - 1 - k) as i32)))
                    .collect()
            } else {
                rates.iter().map(|&r| bytes(r)).collect()
            }
        } else if !psnrs.is_empty() {
            psnrs.sort_by(f64::total_cmp);
            psnrs.into_iter().map(Layer::Psnr).collect()
        } else if !ratios.is_empty() {
            ratios.sort_by(|a, b| b.total_cmp(a));
            ratios.into_iter().map(Layer::Ratio).collect()
        } else if !slopes.is_empty() {
            slopes.sort_by(|a, b| b.total_cmp(a));
            slopes.into_iter().map(Layer::Slope).collect()
        } else if o.reversible {
            lossless = true;
            if slope_spacing && n >= 4 {
                let mut v = vec![Layer::Fraction(1.0 / 2f64.powi(n as i32 - 1))];
                v.extend((0..n - 3).map(|_| Layer::Interpolated));
                v.push(Layer::Fraction(0.5));
                v
            } else {
                (0..n - 1)
                    .map(|k| Layer::Fraction(1.0 / 2f64.powi((n - 1 - k) as i32)))
                    .collect()
            }
        } else {
            vec![Layer::All]
        };
        if lossless {
            o.layers.push(Layer::All);
        }
    }
    if !o.fixed_planes.is_empty() {
        o.layers = vec![Layer::All; o.fixed_planes.len()];
    }
    if let Some(p) = &profile {
        p.finish(&mut o);
    }
    Ok((o, profile))
}

fn layer_planes(v: &str) -> Result<Vec<Vec<[u8; 3]>>, String> {
    v.split('/')
        .map(|l| {
            let n = list::<u8>(l)?;
            if n.len() % 3 != 1 {
                return Err(format!(
                    "--layer-planes group '{l}' needs LL then HL,LH,HH triples"
                ));
            }
            Ok(std::iter::once([n[0]; 3])
                .chain(n[1..].chunks(3).map(|t| [t[0], t[1], t[2]]))
                .collect())
        })
        .collect()
}

/// Runs `one` on `path`, or on every file of a folder in name order, each under its name.
fn each_file(path: &str, one: impl Fn(&str) -> Result<(), Box<dyn std::error::Error>>) -> ExitCode {
    let run = |p: &str| match one(p) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("primejpeg: {p}: {}", tr(e.to_string()));
            false
        }
    };
    let ok = match std::fs::read_dir(path) {
        Ok(dir) => {
            let mut files: Vec<_> = dir.filter_map(|e| Some(e.ok()?.path())).collect();
            files.retain(|p| p.is_file());
            files.sort();
            let named = |p: &std::path::PathBuf| {
                println!("{}:", p.display());
                run(&p.to_string_lossy())
            };
            files.iter().filter(|p| !named(p)).count() == 0
        }
        Err(_) => run(path),
    };
    ExitCode::from(u8::from(!ok))
}

fn info(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let data = io::Source::open(path)?;
    describe(&data)
}

/// The codestream with a comment in its main header giving the size every quality layer
/// brings it to, so a reader can pick layers by size without parsing packets.
fn with_layer_info(cs: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let parsed = Codestream::parse(cs)?;
    let layers = parsed
        .main
        .cod
        .as_ref()
        .map_or(1, |c| c.layers.max(1) as usize);
    let mut bytes = vec![0usize; layers];
    for t in 0..parsed.siz.tile_count() as u32 {
        let mut prev = 0;
        for sp in primejpeg::decode::t2::packet_spans(&parsed, cs, t)? {
            bytes[(sp.layer as usize).min(layers - 1)] += sp.end - prev;
            prev = sp.end;
        }
    }
    let s = &parsed.siz;
    let pixels = (s.width - s.x0) as f64 * (s.height - s.y0) as f64;
    let head = cs.len() - bytes.iter().sum::<usize>();
    let mut text =
        String::from("layer sizes without this comment: layer, bytes through it, bits per pixel\n");
    let mut sum = head;
    for (l, n) in bytes.iter().enumerate() {
        sum += n;
        text += &format!("{l} {sum} {:.4}\n", sum as f64 * 8.0 / pixels);
    }
    let at = parsed.tile_parts.first().map_or(cs.len() - 2, |p| p.offset);
    let mut com = vec![0xFF, 0x64];
    com.extend(((text.len() + 4) as u16).to_be_bytes());
    com.extend([0, 1]);
    com.extend(text.as_bytes());
    Ok([&cs[..at], &com, &cs[at..]].concat())
}

/// The encode options that code a picture as `path` is coded: structure, modes, markers and
/// the size of every quality layer.
fn record(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    use primejpeg::codestream::{ComponentCoding, QuantStyle};
    let file = std::fs::read(path)?;
    let doc = Document::parse(&file)?;
    let data = doc.codestream_bytes(&file);
    let cs = &doc.codestream;
    let s = &cs.siz;
    let cod = cs.main.cod.as_ref().ok_or("no COD marker")?;
    let mut out = Vec::new();
    let names = ["BYPASS", "RESET", "RESTART", "CAUSAL", "ERTERM", "SEGMARK"];
    let modes = |m: u8| {
        let v: Vec<&str> = (0..6)
            .filter(|b| m >> b & 1 == 1)
            .map(|b| names[b])
            .collect();
        if v.is_empty() {
            "NONE".to_string()
        } else {
            v.join("+")
        }
    };
    // Precinct sizes highest resolution first, none where all are maximal.
    let sizes = |c: &ComponentCoding| -> Vec<(u8, u8)> {
        match c.precincts.iter().all(|&p| p == (15, 15)) {
            true => Vec::new(),
            false => c.precincts.iter().rev().copied().collect(),
        }
    };
    let precincts = |c: &ComponentCoding| {
        let v: Vec<String> = sizes(c)
            .iter()
            .map(|&(w, h)| format!("{}x{}", 1u32 << w, 1u32 << h))
            .collect();
        v.join(",")
    };
    // Equal once the shorter list repeats its last size, as the options read them.
    let same_sizes = |a: &[(u8, u8)], b: &[(u8, u8)]| {
        let at = |v: &[(u8, u8)], i: usize| v.get(i).or(v.last()).copied();
        (0..a.len().max(b.len())).all(|i| at(a, i) == at(b, i))
    };
    // Settings of `c` that differ from `base`, as `--set` keys.
    let differ = |c: &ComponentCoding, base: &ComponentCoding| {
        let mut k = Vec::new();
        if c.levels != base.levels {
            k.push(format!("levels={}", c.levels));
        }
        if (c.block_width_exp, c.block_height_exp) != (base.block_width_exp, base.block_height_exp)
        {
            k.push(format!(
                "blocks={}x{}",
                1u32 << c.block_width_exp,
                1u32 << c.block_height_exp
            ));
        }
        if !same_sizes(&sizes(c), &sizes(base)) {
            k.push(format!("precincts={}", precincts(c)));
        }
        if c.block_style.0 & 0x3F != base.block_style.0 & 0x3F {
            k.push(format!("modes={}", modes(c.block_style.0 & 0x3F)));
        }
        if c.transform != base.transform {
            k.push(format!(
                "reversible={}",
                if c.transform == 1 { "yes" } else { "no" }
            ));
        }
        k
    };
    let cc = &cod.coding;
    let reversible = cc.transform == 1;
    let last = cod.layers.max(1) as usize - 1;
    let mut layers = vec![0usize; last + 1];
    let mut packets = 0;
    for t in 0..s.tile_count() as u32 {
        let mut prev = 0;
        for sp in primejpeg::decode::t2::packet_spans(cs, data, t)? {
            layers[(sp.layer as usize).min(last)] += sp.end - prev;
            packets += sp.end - prev;
            prev = sp.end;
        }
    }
    let (dx, dy) = (s.components[0].dx as f64, s.components[0].dy as f64);
    let pixels = (s.width - s.x0).div_ceil(dx as u32) as f64
        * dx
        * (s.height - s.y0).div_ceil(dy as u32) as f64
        * dy;
    // Packet lengths in tile-part headers come a share for each layer.
    let plt: usize = cs
        .tile_parts
        .iter()
        .flat_map(|p| p.plt.iter().map(|(_, r)| r.len() + 4))
        .sum();
    let share = plt / layers.len();
    let mut sum = data.len() - packets - plt;
    let rates: Vec<String> = layers
        .iter()
        .map(|&n| {
            sum += n + share;
            format!("{:.4}", sum as f64 * 8.0 / pixels)
        })
        .collect();
    let keep = if reversible {
        rates.len() - 1
    } else {
        rates.len()
    };
    out.push(
        if reversible {
            "--lossless"
        } else {
            "--irreversible"
        }
        .to_string(),
    );
    if keep > 0 {
        out.push(format!("--rate {}", rates[..keep].join(",")));
    }
    out.push(format!("--levels {}", cc.levels));
    out.push(format!(
        "--blocks {}x{}",
        1u32 << cc.block_width_exp,
        1u32 << cc.block_height_exp
    ));
    out.push(format!("--order {}", cod.progression.name()));
    if !sizes(cc).is_empty() {
        out.push(format!("--precincts {}", precincts(cc)));
    }
    if cc.block_style.0 & 0x3F != 0 {
        out.push(format!("--modes {}", modes(cc.block_style.0 & 0x3F)));
    }
    if cc.block_style.0 & 0x40 != 0 {
        out.push("--ht".into());
    }
    if cod.mct == 0 && s.components.len() >= 3 {
        out.push("--no-mct".into());
    }
    if (s.tile_width, s.tile_height) != (s.width - s.tile_x0, s.height - s.tile_y0) {
        out.push(format!("--tiles {}x{}", s.tile_width, s.tile_height));
    }
    if (s.tile_x0, s.tile_y0) != (0, 0) {
        out.push(format!("--tile-origin {},{}", s.tile_x0, s.tile_y0));
    }
    if (s.x0, s.y0) != (0, 0) {
        out.push(format!("--origin {},{}", s.x0, s.y0));
    }
    if s.components.iter().any(|c| (c.dx, c.dy) != (1, 1)) {
        let v: Vec<String> = s
            .components
            .iter()
            .map(|c| format!("{}x{}", c.dx, c.dy))
            .collect();
        out.push(format!("--subsampling {}", v.join(",")));
    }
    if let Some(q) = &cs.main.qcd {
        if q.guard_bits != 2 {
            out.push(format!("--guard {}", q.guard_bits));
        }
        if q.style == QuantStyle::ScalarDerived {
            out.push("--derived".into());
        }
    }
    for (flag, on) in [
        ("--sop", cod.style & 2 != 0),
        ("--eph", cod.style & 4 != 0),
        ("--tlm", !cs.tlm.is_empty()),
        ("--plt", cs.tile_parts.iter().any(|p| !p.plt.is_empty())),
        ("--ppm", !cs.ppm.is_empty()),
        ("--ppt", cs.tile_parts.iter().any(|p| !p.ppt.is_empty())),
    ] {
        if on {
            out.push(flag.into());
        }
    }
    let poc = |t: Option<u32>, v: &[primejpeg::codestream::PocEntry]| {
        let e: Vec<String> = v
            .iter()
            .map(|e| {
                format!(
                    "{},{},{},{},{},{}",
                    e.resolution_start,
                    e.component_start,
                    e.layer_end,
                    e.resolution_end,
                    e.component_end,
                    e.progression.name()
                )
            })
            .collect();
        format!(
            "--poc {}{}",
            t.map_or(String::new(), |t| format!("t{t}:")),
            e.join("/")
        )
    };
    if !cs.main.poc.is_empty() {
        out.push(poc(None, &cs.main.poc));
    }
    for (c, coc) in &cs.main.coc {
        let k = differ(&coc.coding, cc);
        if !k.is_empty() {
            out.push(format!("--set c{c}:{}", k.join(":")));
        }
    }
    for p in cs.tile_parts.iter().filter(|p| p.part == 0) {
        let t = p.tile;
        let base = p.header.cod.as_ref().map_or(cc, |c| &c.coding);
        let mut k = differ(base, cc);
        if let Some(c) = p
            .header
            .cod
            .as_ref()
            .filter(|c| c.progression != cod.progression)
        {
            k.push(format!("order={}", c.progression.name()));
        }
        if let Some(c) = p.header.cod.as_ref().filter(|c| c.layers != cod.layers) {
            k.push(format!("layers={}", c.layers));
        }
        if !k.is_empty() {
            out.push(format!("--set t{t}:{}", k.join(":")));
        }
        for (c, coc) in &p.header.coc {
            let k = differ(&coc.coding, base);
            if !k.is_empty() {
                out.push(format!("--set t{t}c{c}:{}", k.join(":")));
            }
        }
        if !p.header.poc.is_empty() {
            out.push(poc(Some(t as u32), &p.header.poc));
        }
    }
    Ok(out.join(" "))
}

/// Prints a file's structure: boxes, colour, metadata and every marker segment.
fn describe(data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let doc = Document::parse(data)?;
    if let Some(jp2) = &doc.jp2 {
        println!(
            "file: JP2 family, brand '{}', compatible {}",
            ascii(&jp2.brand),
            jp2.compatible
                .iter()
                .map(|c| format!("'{}'", ascii(c)))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!("boxes:");
        for b in &jp2.boxes {
            print_box(b, 1, data);
        }
        if let Some(h) = &jp2.header {
            println!(
                "image header: {}x{}, {} components, bits {}",
                h.width,
                h.height,
                h.components,
                if h.bits == 255 {
                    "vary".into()
                } else {
                    format!(
                        "{}{}",
                        (h.bits & 0x7F) + 1,
                        if h.bits & 0x80 != 0 { " signed" } else { "" }
                    )
                }
            );
        }
        if let Some(r) = &jp2.requirements {
            println!(
                "reader requirements: standard features {:?}, {} vendor features",
                r.standard,
                r.vendor.len()
            );
        }
        for (i, s) in jp2.codestreams.iter().enumerate() {
            match s {
                Stream::Box(r) => println!("codestream {i}: jp2c box, {} bytes", r.len()),
                Stream::Fragments(f) => println!(
                    "codestream {i}: {} fragments, {} bytes",
                    f.len(),
                    f.iter().map(|r| r.len()).sum::<usize>()
                ),
                Stream::External(parts) => {
                    let urls: Vec<&str> = parts.iter().filter_map(|p| p.0.as_deref()).collect();
                    println!(
                        "codestream {i}: {} fragments, {} bytes, linked from {}",
                        parts.len(),
                        parts.iter().map(|p| p.2).sum::<u64>(),
                        urls.join(", ")
                    )
                }
            }
        }
        for (i, h) in jp2.codestream_headers.iter().enumerate() {
            if let Some(p) = &h.palette {
                println!(
                    "codestream {i} palette: {} entries, {} columns",
                    p.entries,
                    p.columns.len()
                );
            }
            if let Some(m) = &h.mapping {
                let parts: Vec<String> = m
                    .iter()
                    .map(|m| match m.palette_column {
                        Some(c) => format!("c{}->p{c}", m.component),
                        None => format!("c{}", m.component),
                    })
                    .collect();
                println!("codestream {i} component mapping: {}", parts.join(" "));
            }
            if !h.depths.is_empty() {
                let d: Vec<String> = h
                    .depths
                    .iter()
                    .map(|d| format!("{}{}", d.bits, if d.signed { "s" } else { "" }))
                    .collect();
                println!("codestream {i} bits per component: {}", d.join(" "));
            }
        }
        for (i, l) in jp2.layers.iter().enumerate() {
            println!("layer {i}: codestreams {:?}", l.codestreams(i));
            for c in l.colours.iter() {
                print_colour(c);
            }
            if let Some(defs) = &l.channels {
                for d in defs.iter() {
                    println!(
                        "  channel {}: {:?}, association {}",
                        d.channel, d.kind, d.association
                    );
                }
            }
            if let Some(o) = l.opacity {
                println!("  opacity: {o:?}");
            }
            for (name, r) in [("capture", l.capture), ("display", l.display)] {
                if let Some(r) = r {
                    let (h, v) = r.per_metre();
                    println!("  {name} resolution: {h:.2} x {v:.2} per metre");
                }
            }
        }
        for m in &jp2.metadata {
            print_meta(m, 0);
        }
    } else {
        println!("file: raw codestream");
    }
    print_codestream(&doc.codestream);
    Ok(())
}

fn print_colour(c: &Colour) {
    match c {
        Colour::Enumerated { space, .. } => {
            println!(
                "  colour: enumerated {} ({space})",
                colour_space_name(*space)
            )
        }
        Colour::Icc {
            method, profile, ..
        } => println!(
            "  colour: ICC profile, method {method}, {} bytes",
            profile.len()
        ),
        Colour::Other { method, .. } => println!("  colour: method {method}"),
    }
}

fn print_meta(m: &Meta, depth: usize) {
    let pad = "  ".repeat(depth);
    let hex = |id: &[u8; 16]| id.iter().map(|b| format!("{b:02x}")).collect::<String>();
    match m {
        Meta::Xml(t) => println!(
            "{pad}xml: {} characters: {}",
            t.chars().count(),
            t.chars().take(60).collect::<String>().replace('\n', " ")
        ),
        Meta::Uuid { id, data } => println!("{pad}uuid {}: {} bytes", hex(id), data.len()),
        Meta::UuidInfo { ids, url } => println!(
            "{pad}uuid info: {} at '{url}'",
            ids.iter().map(hex).collect::<Vec<_>>().join(" ")
        ),
        Meta::Label(t) => println!("{pad}label: {t}"),
        Meta::Numbers(n) => {
            let named: Vec<String> = n
                .iter()
                .map(|&v| match v >> 24 {
                    0 => "the rendered picture".to_string(),
                    1 => format!("codestream {}", v & 0xFF_FFFF),
                    2 => format!("layer {}", v & 0xFF_FFFF),
                    _ => format!("{v:#x}"),
                })
                .collect();
            println!("{pad}number list: {}", named.join(", "));
        }
        Meta::Regions(r) => {
            for r in r {
                let shape = match r.kind {
                    0 => "rectangle",
                    1 => "ellipse",
                    _ => "refinement",
                };
                println!(
                    "{pad}region: {shape} {},{} {}x{}, priority {}{}",
                    r.x,
                    r.y,
                    r.width,
                    r.height,
                    r.priority,
                    if r.coded { ", coded first" } else { "" }
                );
            }
        }
        Meta::Association(children) => {
            println!("{pad}association:");
            for c in children {
                print_meta(c, depth + 1);
            }
        }
    }
}

fn ascii(b: &[u8; 4]) -> String {
    b.iter()
        .map(|&c| {
            if c.is_ascii_graphic() || c == b' ' {
                c as char
            } else {
                '?'
            }
        })
        .collect()
}

fn print_box(b: &JBox, depth: usize, data: &[u8]) {
    println!(
        "{}'{}' at {}, {} bytes",
        "  ".repeat(depth),
        b.kind_str(),
        b.offset,
        b.payload.len()
    );
    let hex = HEX.load(Ordering::Relaxed);
    if hex > 0 && b.children.is_empty() && &b.kind != b"jp2c" {
        let body = &data[b.payload.start..b.payload.end.min(b.payload.start + hex)];
        for line in hex_lines(body) {
            println!("{}  {line}", "  ".repeat(depth));
        }
    }
    for c in &b.children {
        print_box(c, depth + 1, data);
    }
}

/// Sixteen bytes a line: offset, hex and printable characters.
fn hex_lines(b: &[u8]) -> Vec<String> {
    b.chunks(16)
        .enumerate()
        .map(|(i, c)| {
            let hex: Vec<String> = c.iter().map(|v| format!("{v:02x}")).collect();
            let text: String = c
                .iter()
                .map(|&v| {
                    if v.is_ascii_graphic() || v == b' ' {
                        v as char
                    } else {
                        '.'
                    }
                })
                .collect();
            format!("{:06x}  {:<47}  {text}", i * 16, hex.join(" "))
        })
        .collect()
}

/// `info` with `--xml` and `--hex N`.
fn info_with(path: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let mut xml = false;
    let mut it = args.iter();
    while let Some(&a) = it.next() {
        match a {
            "--xml" => xml = true,
            "--hex" => HEX.store(
                it.next().ok_or("--hex needs a byte count")?.parse()?,
                Ordering::Relaxed,
            ),
            "--record" => {
                println!("{}", record(path)?);
                return Ok(());
            }
            f => return Err(format!("unknown option {f}").into()),
        }
    }
    if !xml {
        return info(path);
    }
    let data = io::Source::open(path)?;
    print!("{}", info_xml(&data)?);
    Ok(())
}

/// The structure of a file as XML: boxes nested as they are, each codestream's image, tiles,
/// coding and comments.
fn info_xml(data: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
    use std::fmt::Write;
    let esc = |t: &str| {
        t.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    let doc = Document::parse(data)?;
    let mut out = String::from("<?xml version=\"1.0\"?>\n<file>\n");
    fn boxes(out: &mut String, b: &JBox, depth: usize, data: &[u8], esc: &dyn Fn(&str) -> String) {
        let pad = "  ".repeat(depth);
        let kind = esc(&b.kind_str());
        let head = b.payload.start - b.offset;
        let open = format!(
            "{pad}<box type=\"{kind}\" pos=\"{}\" header=\"{head}\" body=\"{}\"",
            b.offset,
            b.payload.len()
        );
        let hex = HEX.load(Ordering::Relaxed);
        if b.children.is_empty() && (hex == 0 || &b.kind == b"jp2c") {
            let _ = writeln!(out, "{open}/>");
            return;
        }
        let _ = writeln!(out, "{open}>");
        for c in &b.children {
            boxes(out, c, depth + 1, data, esc);
        }
        if b.children.is_empty() {
            let body = &data[b.payload.start..b.payload.end.min(b.payload.start + hex)];
            for line in hex_lines(body) {
                let _ = writeln!(out, "{pad}  <hex>{}</hex>", esc(&line));
            }
        }
        let _ = writeln!(out, "{pad}</box>");
    }
    if let Some(jp2) = &doc.jp2 {
        for b in &jp2.boxes {
            boxes(&mut out, b, 1, data, &esc);
        }
    }
    let cs = &doc.codestream;
    let s = &cs.siz;
    writeln!(
        out,
        "  <codestream bytes=\"{}\" rsiz=\"0x{:04X}\">",
        cs.length, s.rsiz
    )?;
    writeln!(
        out,
        "    <image width=\"{}\" height=\"{}\" x0=\"{}\" y0=\"{}\"/>",
        s.width - s.x0,
        s.height - s.y0,
        s.x0,
        s.y0
    )?;
    writeln!(
        out,
        "    <tiles width=\"{}\" height=\"{}\" x0=\"{}\" y0=\"{}\" count=\"{}\"/>",
        s.tile_width,
        s.tile_height,
        s.tile_x0,
        s.tile_y0,
        s.tile_count()
    )?;
    for (i, c) in s.components.iter().enumerate() {
        writeln!(
            out,
            "    <component index=\"{i}\" bits=\"{}\" signed=\"{}\" dx=\"{}\" dy=\"{}\"/>",
            c.precision, c.signed, c.dx, c.dy
        )?;
    }
    if let Some(cod) = &cs.main.cod {
        let cc = &cod.coding;
        writeln!(
            out,
            "    <coding order=\"{}\" layers=\"{}\" mct=\"{}\" levels=\"{}\" blocks=\"{}x{}\" style=\"0x{:02X}\" reversible=\"{}\"/>",
            cod.progression.name(),
            cod.layers,
            cod.mct,
            cc.levels,
            1u32 << cc.block_width_exp,
            1u32 << cc.block_height_exp,
            cc.block_style.0,
            cc.transform == 1
        )?;
    }
    for c in &cs.main.comments {
        writeln!(
            out,
            "    <comment>{}</comment>",
            esc(&String::from_utf8_lossy(&c.data))
        )?;
    }
    out.push_str("  </codestream>\n</file>\n");
    Ok(out)
}

fn print_codestream(cs: &Codestream) {
    let s = &cs.siz;
    let mut profile = format!("Rsiz 0x{:04X}", s.rsiz);
    if s.is_part2() {
        profile.push_str(", Part 2");
    }
    if s.is_ht() || cs.cap.as_ref().is_some_and(|c| c.has_part(15)) {
        profile.push_str(", HTJ2K");
    }
    println!("codestream: {} bytes, {}", cs.length, profile);
    println!(
        "image: {}x{} at {},{}",
        s.width - s.x0,
        s.height - s.y0,
        s.x0,
        s.y0
    );
    println!(
        "tiles: {}x{} grid of {}x{} at {},{}",
        s.tiles_across(),
        s.tiles_down(),
        s.tile_width,
        s.tile_height,
        s.tile_x0,
        s.tile_y0
    );
    for (i, c) in s.components.iter().enumerate() {
        println!(
            "component {i}: {} bits{}, sub-sampling {}x{}, size {}x{}",
            c.precision,
            if c.signed { " signed" } else { "" },
            c.dx,
            c.dy,
            s.component_width(i),
            s.component_height(i)
        );
    }
    let cod = cs.main.cod.as_ref().expect("checked");
    let cc = &cod.coding;
    let style = cc.block_style;
    let mut modes = Vec::new();
    for (on, name) in [
        (style.bypass(), "BYPASS"),
        (style.reset(), "RESET"),
        (style.terminate_all(), "RESTART"),
        (style.vertical_causal(), "CAUSAL"),
        (style.predictable_termination(), "ERTERM"),
        (style.segmentation_symbols(), "SEGMARK"),
    ] {
        if on {
            modes.push(name);
        }
    }
    if style.ht_mixed() {
        modes.push("HT+classic mixed");
    } else if style.ht() {
        modes.push("HT");
    }
    println!(
        "coding: {} layers, {} order, {} levels, code-blocks {}x{}, {} wavelet, MCT {}, modes [{}]{}{}",
        cod.layers,
        cod.progression.name(),
        cc.decomposition_index
            .map_or(cc.levels.to_string(), |i| format!("style #{i}")),
        1u32 << cc.block_width_exp,
        1u32 << cc.block_height_exp,
        if cc.reversible() {
            "5/3 reversible"
        } else if cc.transform == 0 {
            "9/7 irreversible"
        } else {
            "custom"
        },
        cod.mct,
        modes.join(" "),
        if cod.sop() { ", SOP" } else { "" },
        if cod.eph() { ", EPH" } else { "" },
    );
    if cod.style & 1 != 0 {
        println!(
            "precincts: {}",
            cc.precincts
                .iter()
                .map(|(x, y)| format!("{}x{}", 1u32 << x, 1u32 << y))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let q = cs.main.qcd.as_ref().expect("checked");
    println!(
        "quantization: {}, {} guard bits, {} step sizes",
        match q.style {
            QuantStyle::None => "none (reversible)",
            QuantStyle::ScalarDerived => "scalar derived",
            QuantStyle::ScalarExpounded => "scalar expounded",
        },
        q.guard_bits,
        q.steps.len()
    );
    if let Some(cap) = &cs.cap {
        println!("capabilities: Pcap 0x{:08X}, Ccap {:?}", cap.pcap, cap.ccap);
    }
    for c in &cs.main.comments {
        if let Some(t) = c.text() {
            println!("comment: {t}");
        }
    }
    let extra: Vec<&str> = [
        (!cs.tlm.is_empty(), "TLM"),
        (!cs.plm.is_empty(), "PLM"),
        (!cs.ppm.is_empty(), "PPM"),
        (!cs.crg.is_empty(), "CRG"),
        (!cs.main.poc.is_empty(), "POC"),
        (!cs.main.coc.is_empty(), "COC"),
        (!cs.main.qcc.is_empty(), "QCC"),
        (!cs.main.rgn.is_empty(), "RGN"),
    ]
    .into_iter()
    .filter_map(|(on, n)| on.then_some(n))
    .collect();
    if !extra.is_empty() {
        println!("main header also has: {}", extra.join(" "));
    }
    print_part2("main header", &cs.main.part2);
    for t in &cs.tile_parts {
        print_part2(&format!("tile {} part {}", t.tile, t.part), &t.header.part2);
    }
    for o in &cs.main.other {
        println!(
            "main header marker 0x{:04X} ({}), {} bytes",
            o.marker,
            markers::name(o.marker),
            o.body.len()
        );
    }
    let bytes: usize = cs.tile_parts.iter().map(|p| p.data.len()).sum();
    println!(
        "tile-parts: {} across {} of {} tiles, {} bytes of packet data{}",
        cs.tile_parts.len(),
        cs.tiles_seen(),
        s.tile_count(),
        bytes,
        if cs.has_eoc { "" } else { ", no EOC" }
    );
}

fn print_part2(scope: &str, p: &Part2) {
    let split = |v: &[u8]| -> String {
        v.iter()
            .map(|d| ["-", "B", "H", "V"][*d as usize & 3])
            .collect::<Vec<_>>()
            .join("")
    };
    for d in &p.dfs {
        println!("{scope}: DFS #{} splits {}", d.index, split(&d.splits));
    }
    for a in &p.ads {
        println!(
            "{scope}: ADS #{} sub-levels {:?} structure {}",
            a.index,
            a.sublevels,
            split(&a.structure)
        );
    }
    for a in &p.atk {
        println!(
            "{scope}: ATK #{} {} {} kernel, {} lifting steps, {} extension, K {}",
            a.index,
            if a.reversible {
                "reversible"
            } else {
                "irreversible"
            },
            if a.whole_sample {
                "whole-sample symmetric"
            } else {
                "arbitrary"
            },
            a.steps.len(),
            if a.symmetric_extension {
                "symmetric"
            } else {
                "constant"
            },
            a.k
        );
    }
    if let Some(c) = &p.cbd {
        let depths: Vec<String> = c
            .depths
            .iter()
            .map(|(b, s)| format!("{}{b}", if *s { "-" } else { "+" }))
            .collect();
        println!(
            "{scope}: CBD {} output components, bit depths {}",
            c.count,
            depths.join(" ")
        );
    }
    for m in &p.mct {
        let kind =
            ["dependency", "decorrelation", "offset", "reserved"][(m.imct >> 8) as usize & 3];
        println!(
            "{scope}: MCT #{} {kind} array, segment {}, {} bytes",
            m.imct & 0xFF,
            m.z,
            m.data.len()
        );
    }
    for m in &p.mcc {
        println!(
            "{scope}: MCC #{} segment {}, {} bytes",
            m.index,
            m.z,
            m.data.len()
        );
    }
    if let Some(stages) = &p.mco {
        println!("{scope}: MCO stages {stages:?}");
    }
    for n in &p.nlt {
        let kind = match n.kind {
            NltKind::None => "none",
            NltKind::Gamma { .. } => "gamma",
            NltKind::Lut { .. } => "lookup table",
            NltKind::SignMagnitude => "sign-magnitude",
        };
        let comp = if n.component == 0xFFFF {
            "all components".to_string()
        } else {
            format!("component {}", n.component)
        };
        println!(
            "{scope}: NLT {kind} for {comp}, output {}{} bits",
            if n.signed { "signed " } else { "" },
            n.precision
        );
    }
    if let Some(d) = &p.dco {
        println!("{scope}: DCO offsets {d:?}");
    }
    for v in &p.vms {
        println!("{scope}: VMS for component {}", v.component);
    }
}
