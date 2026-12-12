//! The walk of the parent module, as a macro so that it is built twice for Intel processors:
//! over the AVX2 and bit deposit kernels, and over the plain ones for processors without.

/// The walk and the passes after it, with the processor features its functions are built
/// for on x86-64: `$wide` where the refinement passes run, `$narrow` elsewhere.
macro_rules! walk {
    ($wide:literal, $narrow:literal) => {
        /// Decodes `n` code-blocks, each handed to `done` as it completes: 16-bit words when it
        /// went through the kernels here, `None` for `done` to decode some other way.
        pub(in crate::decode::ht) fn run(
            n: usize,
            with: With,
            done: &mut dyn FnMut(usize, Option<Decoded>, With),
        ) {
            STATE.with(|s| {
                let mut s = s.borrow_mut();
                let state = s.get_or_insert_with(State::new);
                // SAFETY: `available` vouched for the features the kernels are built for.
                unsafe { drive(state, n, with, done) }
            })
        }

        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $wide))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn drive(
            state: &mut State,
            n: usize,
            with: With,
            done: &mut dyn FnMut(usize, Option<Decoded>, With),
        ) {
            let State {
                core,
                slots,
                scratch,
            } = state;
            let core: *mut Core = &mut **core;
            let mut lanes: [Option<Lane>; 2] = [None, None];
            let mut next = 0;
            loop {
                for k in 0..2 {
                    loop {
                        match &mut lanes[k] {
                            // SAFETY: `core` is the state's own block of tables and rows.
                            Some(l) if l.cur.j < unsafe { (*core).rows[k].end } => break,
                            Some(l) => {
                                // SAFETY: lane `k` was set up on `core` and `slots[k]`.
                                if unsafe { advance(core, k, l, &mut slots[k], scratch) } {
                                    break;
                                }
                                let l = lanes[k].take().expect("lane just matched");
                                finish(l, &mut slots[k], &mut *with, &mut *done);
                            }
                            None if next == n => break,
                            None => {
                                let i = next;
                                next += 1;
                                let mut asked = false;
                                with(i, &mut |b| {
                                    asked = true;
                                    // SAFETY: as above; the lane is new.
                                    lanes[k] = unsafe { start(core, k, &mut slots[k], i, b) };
                                });
                                if asked && lanes[k].is_none() {
                                    done(i, None, &mut *with);
                                }
                            }
                        }
                    }
                }
                let [a, b] = &mut lanes;
                // SAFETY: each lane present has pairs left before its row's `end`, and its row,
                // streams and events were set up by `start` or `advance`.
                unsafe {
                    match (a, b) {
                        (Some(a), Some(b)) => match (a.r == 0, b.r == 0) {
                            (false, false) => {
                                walk_two::<false, false>(core, &mut a.cur, &mut b.cur)
                            }
                            (true, false) => walk_two::<true, false>(core, &mut a.cur, &mut b.cur),
                            (false, true) => walk_two::<false, true>(core, &mut a.cur, &mut b.cur),
                            (true, true) => walk_two::<true, true>(core, &mut a.cur, &mut b.cur),
                        },
                        (Some(a), None) if a.r == 0 => walk_one::<true>(core, 0, &mut a.cur),
                        (Some(a), None) => walk_one::<false>(core, 0, &mut a.cur),
                        (None, Some(b)) if b.r == 0 => walk_one::<true>(core, 1, &mut b.cur),
                        (None, Some(b)) => walk_one::<false>(core, 1, &mut b.cur),
                        (None, None) => break,
                    }
                }
            }
        }

        /// Runs a finished block's refinement and hands it over.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $wide))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        fn finish(
            l: Lane,
            slot: &mut Slot,
            with: With,
            done: &mut dyn FnMut(usize, Option<Decoded>, With),
        ) {
            let (i, shape) = (l.index, l.shape);
            if !l.fits {
                return done(i, None, with);
            }
            let with = &mut *with;
            if l.refines {
                with(i, &mut |(_, _, causal, planes, segs)| {
                    if let Some(plan) = plan(causal, planes, segs) {
                        refine(&shape, slot, plan.refine, l.p0 - 1, plan.passes, causal);
                    }
                });
            }
            let words = Decoded::Words {
                w: shape.w,
                h: shape.h,
                stride: shape.stride(),
                words: &slot.out,
                half: l.half,
            };
            done(i, Some(words), with);
        }

        /// SigProp and, with a second pass, MagRef of `plane` over the block's words, a stripe of
        /// four rows at a time.
        ///
        /// Sample bits of a stripe sit in words of 16 columns, bit `4 * column + row`, which is the
        /// order the passes visit them in. A sample is a SigProp member when one of its eight
        /// neighbours is significant: from the cleanup, from the stripe above, or earlier in this
        /// pass. Members of four columns take their bits from the stream in visiting order, so the
        /// members are deposited with one instruction, widened by the samples that turned
        /// significant and deposited again until nothing changes; the signs of those four columns
        /// follow in the stream.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $wide))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        fn refine(
            shape: &Shape,
            slot: &mut Slot,
            data: &[u8],
            plane: u32,
            passes: u32,
            causal: bool,
        ) {
            let (w, h, qs) = (shape.w, shape.h, shape.qs);
            let (stripes, words) = (h.div_ceil(4), w.div_ceil(16));
            let spp_end = pack_forward(data, 0, PAD, &mut slot.ms);
            let mrp_end = match passes {
                2.. => pack_backward(data, 0, 0, true, PAD, &mut slot.vlc),
                _ => 0,
            };
            let (spp, mrp) = (&slot.ms[..], &slot.vlc[..]);
            let peek = |s: &[u8], at: usize| {
                let b = s[at >> 3..][..8].try_into().expect("eight bytes");
                u64::from_le_bytes(b) >> (at & 7)
            };

            // Cleanup significance of every stripe, and of none after the last.
            slot.sig.clear();
            slot.sig.resize((stripes + 1) * words, 0);
            let mut bytes = [0u8; QM + 8];
            for s in 0..stripes {
                let rows = (h - 4 * s).min(4);
                let live = (1u8 << rows) - 1;
                let top = &slot.rho[2 * s * qs..][..qs];
                let bottom = slot.rho.get((2 * s + 1) * qs..(2 * s + 2) * qs);
                for (q, b) in bytes[..qs].iter_mut().enumerate() {
                    let x = top[q] | bottom.map_or(0, |r| r[q]) << 4;
                    // Two rows of a quad to its two columns of four.
                    *b = (x & 0xC3 | (x & 0x0C) << 2 | (x & 0x30) >> 2) & (live | live << 4);
                }
                if w % 2 == 1 {
                    bytes[w / 2] &= 0x0F;
                }
                for (i, word) in slot.sig[s * words..][..words].iter_mut().enumerate() {
                    *word =
                        u64::from_le_bytes(bytes[8 * i..][..8].try_into().expect("eight bytes"));
                }
            }

            let mut above = [0u64; QM / 8 + 2];
            let mut reach = [0u64; QM / 8 + 2];
            let (mut fresh, mut sign, mut bit) = ([0u64; QM / 8], [0u64; QM / 8], [0u64; QM / 8]);
            // The SigProp stream's next bits, `held` of them, the rest starting at bit `fill`: the
            // next 32 are loaded while a group is decoded and taken in once fewer than 32 are held,
            // so that no group waits on a load. Bits from the end on are zero, as the padding is.
            let (mut bits, mut held, mut fill) = (peek(spp, 0), 56u32, 56usize);
            let mut mrp_at = 0;
            let less = if passes > 1 {
                (1u16 << plane).wrapping_neg()
            } else {
                0
            };
            let add = [less, 2 << plane, 3 << plane, 0x8000];
            for s in 0..stripes {
                let rows = (h - 4 * s).min(4);
                let live = ROW * ((1u64 << rows) - 1);
                let (sig, next) = slot.sig[s * words..].split_at(words);
                let below = !causal && s + 1 < stripes;
                // Per sample, whether it or the sample over or under it is significant; `above`
                // has the last row of the stripe before, after its SigProp.
                for i in 0..words {
                    let under = if below { (next[i] & ROW) << 3 } else { 0 };
                    let up = (sig[i] << 1 & !ROW) | above[1 + i];
                    let down = (sig[i] >> 1 & !(ROW << 3)) | under;
                    reach[1 + i] = up | sig[i] | down;
                    above[1 + i] = up | down;
                }
                reach[1 + words] = 0;
                let mut near = 0u16;
                for i in 0..words {
                    let sides = (reach[1 + i] << 4 | reach[i] >> 60)
                        | (reach[1 + i] >> 4 | reach[2 + i] << 60);
                    let ext = sides | above[1 + i];
                    let columns = if 16 * (i + 1) <= w {
                        !0
                    } else {
                        (1u64 << (4 * (w - 16 * i))) - 1
                    };
                    let open = !sig[i] & live & columns;
                    let (mut new, mut signs) = (0u64, 0u64);
                    for g in 0..4 {
                        let open = (open >> (16 * g)) as u16;
                        let ext = (ext >> (16 * g)) as u16 | near;
                        near = 0;
                        if open & ext == 0 {
                            continue;
                        }
                        let more = peek(spp, fill.min(spp_end));
                        let (on, sg, taken, reach) = group(open, ext, bits);
                        signs |= (sg as u64) << (16 * g);
                        bits >>= taken;
                        held -= taken;
                        if held < 32 {
                            bits |= more << held;
                            (held, fill) = (held + 32, fill + 32);
                        }
                        new |= (on as u64) << (16 * g);
                        near = reach;
                    }
                    fresh[i] = new;
                    sign[i] = signs;
                }
                for i in 0..words {
                    above[1 + i] = (sig[i] | fresh[i]) >> 3 & ROW;
                    bit[i] = 0;
                    if passes > 1 {
                        for half in 0..2 {
                            let on = (sig[i] >> (32 * half)) as u32;
                            let bits = dep::<32>(peek(mrp, mrp_at), on as u64);
                            mrp_at = (mrp_at + on.count_ones() as usize).min(mrp_end);
                            bit[i] |= bits << (32 * half);
                        }
                    }
                }
                for r in 0..rows {
                    let row = &mut slot.out[(4 * s + r) * shape.stride()..][..16 * words];
                    for (i, v) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                        if passes == 1 {
                            // No magnitude refinement: only what turned significant changes.
                            if fresh[i] & ROW << r != 0 {
                                bump(v, r, [fresh[i], sign[i]], [add[2], add[3]]);
                            }
                        } else if (sig[i] | fresh[i]) & ROW << r != 0 {
                            bump(v, r, [sig[i], bit[i], fresh[i], sign[i]], add);
                        }
                    }
                }
            }
        }

        /// Sets lane `k` up on a block, or returns `None` for a block the kernels here do not take.
        ///
        /// # Safety
        /// `core` must be valid and lane `k` of it free.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $narrow))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn start(
            core: *mut Core,
            k: usize,
            slot: &mut Slot,
            index: usize,
            b: Block,
        ) -> Option<Lane> {
            let (w, h, causal, planes, segs) = b;
            let shape = Shape::new(w, h);
            if w == 0 || h == 0 || shape.qs > QM {
                return None;
            }
            let plan = plan(causal, planes, segs)?;
            // Without the doubling the words hold a plane more; the half step then needs a plane
            // below the cleanup's, and refinement one below that.
            let half = plan.p0 >= 2;
            let p0 = plan.p0 - half as u32;
            if p0 > 12 {
                return None;
            }
            let data = plan.data;
            let lcup = data.len();
            if lcup < 2 {
                return None;
            }
            let scup = ((data[lcup - 1] as usize) << 4) + (data[lcup - 2] & 0xF) as usize;
            if scup < 2 || scup > lcup || scup > 4079 {
                return None;
            }
            let pairs = shape.qs / 2 * shape.qh;
            let ms_end = pack_forward(&data[..lcup - scup], 0xFF, 8 * shape.q8 + PAD, &mut slot.ms);
            let d = data[lcup - 2];
            let nibble = (d >> 4) as u64;
            let n = if nibble & 7 == 7 { 3 } else { 4 };
            let head = nibble & ((1 << n) - 1);
            let src = &data[lcup - scup..lcup - 2];
            pack_backward(src, head, n, d > 0x8F, 4 * pairs + PAD, &mut slot.vlc);
            slot.tail.clear();
            slot.tail.extend_from_slice(&data[lcup - scup..]);
            slot.events.clear();
            slot.events.resize((2 * pairs + shape.qs + 256) / 8 + 16, 0);
            let cells = shape.stride() * 2 * shape.qh;
            if slot.out.len() < cells {
                slot.out.resize(cells, 0);
            }
            let refines = plan.passes > 0 && plan.p0 > 0;
            if refines {
                slot.rho.clear();
                slot.rho.resize(shape.qs * shape.qh, 0);
            }
            let vlc = slot.vlc.as_ptr();
            let mut l = Lane {
                index,
                shape,
                p0,
                half,
                refines,
                r: 0,
                from: 0,
                to: 0,
                mel: Mel::new(0, scup - 1),
                at: 0,
                cur: Cursor {
                    j: 0,
                    // SAFETY: the unstuffed stream is at least `PAD` bytes long.
                    w: unsafe { load64(vlc) },
                    n: 56,
                    ev: 0,
                    left: 0,
                },
                ms_end,
                ms_at: 0,
                fits: true,
                flip: 0,
            };
            for e in &mut slot.edges {
                e.clear();
                e.resize(shape.q8 + 16, 0);
            }
            // SAFETY: the caller's; the stream has `PAD` bytes and more.
            unsafe {
                let row = &mut (*core).rows[k];
                row.vlc = vlc.add(7);
                row.ctx[..shape.q8 + 8].fill(0);
                // A wider block before this one left entries that the last quad would read as
                // its neighbour.
                row.rec[shape.q8..shape.q8 + 8].fill(0);
                row_begin(row, &l);
                chunk_begin(row, &mut l, slot);
            }
            Some(l)
        }

        /// One step of a block's walk in its first row or, without `FIRST`, a row below: a run of
        /// quad pairs with no context and no MEL event stepped over, or a quad pair decoded, its two
        /// context codewords and then its residual prefixes. `s` is the core and `lo` the offset of
        /// the block's row in it.
        ///
        /// # Safety
        /// The row at `lo` must be set up, pair `c.j` before its `end`, and the VLC stream have
        /// four bytes a pair to its padded end.
        #[inline(always)]
        unsafe fn step<const FIRST: bool>(s: *mut u8, lo: usize, c: &mut Cursor) {
            // SAFETY: the offsets stay inside the row for a pair before `end`, the two table
            // indices are below 4096 and 256 by their masks, and the caller vouches for the stream.
            unsafe {
                let j = c.j;
                let ctx = s.add(lo + CTX + 8 * j).cast::<u32>();
                let rec = s.add(lo + REC + 8 * j).cast::<u32>();
                let (c0, c1) = (*ctx, *ctx.add(1));
                let k0 = c.left | c0;
                let ev = c.ev;
                if k0 | c1 | ev as u32 & 0x1800 == 0 {
                    let q = 2 * j;
                    let bare = *s.add(lo + BARE).cast::<u64>().add(q / 64) >> (q % 64);
                    let end = *s.add(lo + END).cast::<usize>();
                    let run = (!bare)
                        .trailing_zeros()
                        .min((ev >> 11).trailing_zeros())
                        .min(2 * (end - j) as u32)
                        & !1;
                    c.j = j + (run / 2) as usize;
                    c.ev = ev >> run;
                    // Pairs stepped over have no entries.
                    c.left = if run == 0 { c.left } else { 0 };
                    *s.add(lo + SKIPPED).cast::<usize>() += run as usize;
                    return;
                }
                let w = c.w;
                let table = match FIRST {
                    true => FOLD[0].as_ptr(),
                    false => s.add(TABLE).cast::<u32>(),
                };
                let i0 = k0 | ev as u32 & 0x800 | w as u32 & 0x7F;
                let e0 = *table.add(i0 as usize);
                let ev = ev >> (k0 == 0) as u32;
                let w = w >> (e0 & 63);
                let k1 = e0 & 0x780 | c1;
                let i1 = k1 | ev as u32 & 0x800 | w as u32 & 0x7F;
                let e1 = *table.add(i1 as usize);
                c.ev = ev >> (k1 == 0) as u32;
                let w = w >> (e1 & 63);
                *rec = e0;
                *rec.add(1) = e1;
                c.left = e1 & 0x780;
                let mut ui = w as u32 & 63 | ((e0 & 0x40) + 2 * (e1 & 0x40));
                let mut bias = 0;
                if FIRST && ui >= 192 {
                    // Both quads of a first-row pair have residuals: one more MEL event says
                    // whether both residuals start from two.
                    let one = (c.ev >> 11 & 1) as u32;
                    c.ev >>= 1;
                    *s.add(lo + SKIPPED).cast::<usize>() += 1;
                    ui += 64 * (1 - one);
                    bias = (2u64 << 24 | 2 << 56) * one as u64;
                }
                let up = *s.add(PREFIXES + 8 * ui as usize).cast::<u64>() + bias;
                // The window is refilled before the prefix bits leave it, so that the refill's
                // place in it does not wait on the prefix table.
                let n = c.n.wrapping_sub(e0.wrapping_add(e1) as u64) & 63;
                let vlc = s.add(lo + VLC).cast::<*const u8>();
                let w = w | load64(*vlc) << n;
                *vlc = (*vlc).add(7 - (n >> 3) as usize);
                *s.add(lo + RAW + 8 * j).cast::<u64>() = w;
                *s.add(lo + UP + 8 * j).cast::<u64>() = up;
                c.w = w >> (up & 63);
                c.n = (n | 56).wrapping_sub(up);
                c.j = j + 1;
            }
        }

        /// Walks both lanes until one reaches the end of its pairs.
        ///
        /// # Safety
        /// As [`step`] for both lanes.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $narrow))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn walk_two<const A: bool, const B: bool>(
            core: *mut Core,
            a: &mut Cursor,
            b: &mut Cursor,
        ) {
            // SAFETY: the caller's.
            unsafe {
                let s = core.cast::<u8>();
                let (ea, eb) = ((*core).rows[0].end, (*core).rows[1].end);
                let (mut x, mut y) = (*a, *b);
                while x.j < ea && y.j < eb {
                    step::<A>(s, ROWS, &mut x);
                    step::<B>(s, ROWS + size_of::<Row>(), &mut y);
                }
                *a = x;
                *b = y;
            }
        }

        /// Walks lane `k` to the end of its pairs.
        ///
        /// # Safety
        /// As [`step`].
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $narrow))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn walk_one<const FIRST: bool>(core: *mut Core, k: usize, a: &mut Cursor) {
            // SAFETY: the caller's.
            unsafe {
                let s = core.cast::<u8>();
                let end = (*core).rows[k].end;
                let mut x = *a;
                while x.j < end {
                    step::<FIRST>(s, ROWS + k * size_of::<Row>(), &mut x);
                }
                *a = x;
            }
        }

        /// Decodes any quad pair: of the first row or not, with its second quad or without.
        /// Returns the MEL events it used beyond those its entries flag.
        ///
        /// # Safety
        /// As [`step`], with pair `c.j` anywhere in the row.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $narrow))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn pair(row: &mut Row, first: bool, two: bool, c: &mut Cursor) -> usize {
            let j = c.j;
            let table = &FOLD[!first as usize];
            let mut e = [0u32; 2];
            let mut left = c.left;
            for i in 0..1 + two as usize {
                let ctx = if first { 0 } else { row.ctx[2 * j + i] };
                e[i] = table[(left | ctx | c.ev as u32 & 0x800 | c.w as u32 & 0x7F) as usize];
                c.w >>= e[i] & 7;
                c.ev >>= e[i] >> 14 & 1;
                left = e[i] & 0x780;
            }
            row.rec[2 * j] = e[0];
            row.rec[2 * j + 1] = e[1];
            c.left = e[1] & 0x780;
            let mut ui = c.w as usize & 63 | (e[0] & 0x40) as usize | (2 * (e[1] & 0x40) as usize);
            let (mut bias, mut extra) = (0u64, 0);
            if first && ui >= 192 {
                if c.ev & 0x800 != 0 {
                    bias = 2 << 24 | 2 << 56;
                } else {
                    ui += 64;
                }
                c.ev >>= 1;
                extra = 1;
            }
            let up = PREFIX[ui];
            let used = (e[0] & 7) as u64 + (e[1] & 7) as u64;
            let n = c.n.wrapping_sub(used) & 63;
            // SAFETY: the caller's.
            unsafe {
                c.w |= load64(row.vlc) << n;
                row.vlc = row.vlc.add(7 - (n >> 3) as usize);
            }
            row.raw[j] = c.w;
            row.up[j] = up + bias;
            c.w >>= up & 63;
            c.n = (n | 56) - (up & 63);
            c.j = j + 1;
            extra
        }

        /// Takes lane `k` from the end of its interleaved pairs to its next ones: the pairs left to
        /// [`pair`], then at a row's end the samples and the next row. False once the block is done.
        ///
        /// # Safety
        /// The lane must have been set up on row `k` of `core` and on `slot`.
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = $narrow))]
        #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
        unsafe fn advance(
            core: *mut Core,
            k: usize,
            l: &mut Lane,
            slot: &mut Slot,
            scratch: &mut Scratch,
        ) -> bool {
            // SAFETY: the caller's; no other reference to the row is live.
            let row = unsafe { &mut (*core).rows[k] };
            let shape = l.shape;
            let pairs = shape.qs / 2;
            loop {
                let mut used = row.skipped;
                while l.cur.j < l.to {
                    let two = 2 * l.cur.j + 1 < shape.qw;
                    // SAFETY: the row and its stream are the lane's.
                    used += unsafe { pair(row, l.r == 0, two, &mut l.cur) };
                }
                l.at += used + events_used(&row.rec, 2 * l.from, (2 * l.from + 32).min(shape.q8));
                if l.to < pairs {
                    l.from = l.to;
                } else {
                    if l.refines {
                        let rho = &mut slot.rho[l.r * shape.qs..][..shape.qs];
                        for (q, &e) in rho.iter_mut().zip(&row.rec) {
                            *q = (e >> 20 & 15) as u8;
                        }
                    }
                    let at = 2 * l.r * shape.stride();
                    let (top, bottom) =
                        slot.out[at..][..2 * shape.stride()].split_at_mut(shape.stride());
                    // SAFETY: the MagSgn stream is padded for a row's worth of fields past its
                    // end, and the rows have `q8` quads' room.
                    unsafe {
                        samples(
                            row,
                            l,
                            slot.ms.as_ptr(),
                            scratch,
                            &mut slot.edges,
                            top,
                            bottom,
                        )
                    };
                    contexts(row, shape.q8);
                    l.r += 1;
                    if l.r == shape.qh || !l.fits {
                        return false;
                    }
                    l.from = 0;
                    row_begin(row, l);
                }
                chunk_begin(row, l, slot);
                if row.end > l.cur.j {
                    return true;
                }
            }
        }
    };
}
