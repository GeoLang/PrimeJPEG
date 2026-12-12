//! The 128-bit vector operations the kernels shared by WebAssembly and by Intel processors
//! without AVX2 are written in: WebAssembly's own, and the same names made from SSE4.1 and
//! SSSE3. Counts and values stay within what both units treat alike: shifts below the lane's
//! width, and compared or narrowed words below 2^15.

#[cfg(target_arch = "x86_64")]
pub(super) use sse::*;
#[cfg(target_feature = "simd128")]
pub(super) use wasm::*;

#[cfg(target_feature = "simd128")]
mod wasm {
    pub(in crate::encode) use std::arch::wasm32::*;

    /// The two bytes of each word exchanged.
    #[inline(always)]
    pub(in crate::encode) fn swap_bytes(a: v128) -> v128 {
        i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(a, a)
    }

    /// The two words of each 32-bit lane exchanged.
    #[inline(always)]
    pub(in crate::encode) fn swap_words(a: v128) -> v128 {
        i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(a, a)
    }

    /// The high byte of each word, in the low eight bytes.
    #[inline(always)]
    pub(in crate::encode) fn odd_bytes(a: v128) -> v128 {
        i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15>(a, a)
    }

    /// The last word of `a`, then the first seven of `b`.
    #[inline(always)]
    pub(in crate::encode) fn shift_in(a: v128, b: v128) -> v128 {
        i16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(a, b)
    }

    #[inline(always)]
    pub(in crate::encode) fn bytes(v: [u8; 16]) -> v128 {
        // SAFETY: the array holds one vector.
        unsafe { v128_load(v.as_ptr().cast()) }
    }

    #[inline(always)]
    pub(in crate::encode) fn last_word(a: v128) -> u32 {
        u16x8_extract_lane::<7>(a) as u32
    }

    #[inline(always)]
    pub(in crate::encode) fn halves(a: v128) -> [u64; 2] {
        [u64x2_extract_lane::<0>(a), u64x2_extract_lane::<1>(a)]
    }

    /// The low halves of `a` and `b`, a byte of each in turn; the high halves; and the same
    /// by words.
    #[inline(always)]
    pub(in crate::encode) fn zip_bytes_low(a: v128, b: v128) -> v128 {
        i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)
    }

    #[inline(always)]
    pub(in crate::encode) fn zip_bytes_high(a: v128, b: v128) -> v128 {
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b)
    }

    #[inline(always)]
    pub(in crate::encode) fn zip_words_low(a: v128, b: v128) -> v128 {
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)
    }

    #[inline(always)]
    pub(in crate::encode) fn zip_words_high(a: v128, b: v128) -> v128 {
        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)
    }

    /// Floats cut off to whole numbers; one too large for a lane leaves a word that does not
    /// fit sixteen bits, which is all its callers ask of it.
    #[inline(always)]
    pub(in crate::encode) fn whole(a: v128) -> v128 {
        i32x4_trunc_sat_f32x4(a)
    }

    /// `x` in the low eight bytes, nothing above.
    #[inline(always)]
    pub(in crate::encode) fn low(x: u64) -> v128 {
        u64x2(x, 0)
    }

    /// The high eight bytes of `a`, in both halves.
    #[inline(always)]
    pub(in crate::encode) fn high_half(a: v128) -> v128 {
        i64x2_shuffle::<1, 1>(a, a)
    }

    /// The low eight bytes of `a`, then those of `b`.
    #[inline(always)]
    pub(in crate::encode) fn join_low(a: v128, b: v128) -> v128 {
        i64x2_shuffle::<0, 2>(a, b)
    }

    #[inline(always)]
    pub(in crate::encode) fn first(a: v128) -> u32 {
        u32x4_extract_lane::<0>(a)
    }

    /// Stores the low eight bytes of `a`.
    ///
    /// # Safety
    ///
    /// `p` addresses eight bytes.
    #[inline(always)]
    pub(in crate::encode) unsafe fn store_low(a: v128, p: *mut u8) {
        // SAFETY: as the caller promises.
        unsafe { v128_store64_lane::<0>(a, p.cast()) }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
mod sse {
    use std::arch::x86_64::*;

    pub(in crate::encode) type v128 = __m128i;

    macro_rules! ops {
        ($($(#[$m:meta])* fn $name:ident($($a:ident: $t:ty),*) -> $r:ty $body:block)*) => {$(
            $(#[$m])*
            #[inline]
            #[target_feature(enable = "sse4.1,ssse3")]
            pub(in crate::encode) fn $name($($a: $t),*) -> $r $body
        )*};
    }

    ops! {
        fn u16x8_splat(x: u16) -> v128 { _mm_set1_epi16(x as i16) }
        fn u32x4_splat(x: u32) -> v128 { _mm_set1_epi32(x as i32) }
        #[allow(clippy::too_many_arguments)]
        fn u16x8(a: u16, b: u16, c: u16, d: u16, e: u16, f: u16, g: u16, h: u16) -> v128 {
            _mm_setr_epi16(a as i16, b as i16, c as i16, d as i16, e as i16, f as i16, g as i16, h as i16)
        }
        fn bytes(v: [u8; 16]) -> v128 {
            // SAFETY: the array holds one vector.
            unsafe { _mm_loadu_si128(v.as_ptr().cast()) }
        }
        fn u16x8_shr(a: v128, n: u32) -> v128 { _mm_srl_epi16(a, _mm_cvtsi32_si128(n as i32)) }
        fn u32x4_shr(a: v128, n: u32) -> v128 { _mm_srl_epi32(a, _mm_cvtsi32_si128(n as i32)) }
        fn i16x8_shl(a: v128, n: u32) -> v128 { _mm_sll_epi16(a, _mm_cvtsi32_si128(n as i32)) }
        fn i32x4_shl(a: v128, n: u32) -> v128 { _mm_sll_epi32(a, _mm_cvtsi32_si128(n as i32)) }
        fn f32x4_convert_u32x4(a: v128) -> v128 { _mm_castps_si128(_mm_cvtepi32_ps(a)) }
        fn i32x4_max(a: v128, b: v128) -> v128 { _mm_max_epi32(a, b) }
        fn u32x4_min(a: v128, b: v128) -> v128 { _mm_min_epu32(a, b) }
        fn i32x4_add(a: v128, b: v128) -> v128 { _mm_add_epi32(a, b) }
        fn i32x4_sub(a: v128, b: v128) -> v128 { _mm_sub_epi32(a, b) }
        fn i32x4_mul(a: v128, b: v128) -> v128 { _mm_mullo_epi32(a, b) }
        fn i16x8_add(a: v128, b: v128) -> v128 { _mm_add_epi16(a, b) }
        fn i16x8_sub(a: v128, b: v128) -> v128 { _mm_sub_epi16(a, b) }
        fn i8x16_sub(a: v128, b: v128) -> v128 { _mm_sub_epi8(a, b) }
        fn u16x8_sub_sat(a: v128, b: v128) -> v128 { _mm_subs_epu16(a, b) }
        fn v128_or(a: v128, b: v128) -> v128 { _mm_or_si128(a, b) }
        fn v128_and(a: v128, b: v128) -> v128 { _mm_and_si128(a, b) }
        fn v128_andnot(a: v128, b: v128) -> v128 { _mm_andnot_si128(b, a) }
        fn v128_bitselect(a: v128, b: v128, m: v128) -> v128 {
            _mm_or_si128(_mm_and_si128(a, m), _mm_andnot_si128(m, b))
        }
        fn v128_any_true(a: v128) -> bool { _mm_testz_si128(a, a) == 0 }
        fn u16x8_narrow_i32x4(a: v128, b: v128) -> v128 { _mm_packus_epi32(a, b) }
        fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 { _mm_packs_epi32(a, b) }
        fn u8x16_narrow_i16x8(a: v128, b: v128) -> v128 { _mm_packus_epi16(a, b) }
        fn u32x4_extend_low_u16x8(a: v128) -> v128 { _mm_cvtepu16_epi32(a) }
        fn u32x4_extend_high_u16x8(a: v128) -> v128 { _mm_cvtepu16_epi32(_mm_srli_si128::<8>(a)) }
        fn u16x8_extadd_pairwise_u8x16(a: v128) -> v128 { _mm_maddubs_epi16(a, _mm_set1_epi8(1)) }
        fn u32x4_extadd_pairwise_u16x8(a: v128) -> v128 { _mm_madd_epi16(a, _mm_set1_epi16(1)) }
        fn u8x16_max(a: v128, b: v128) -> v128 { _mm_max_epu8(a, b) }
        fn u16x8_max(a: v128, b: v128) -> v128 { _mm_max_epu16(a, b) }
        fn u16x8_min(a: v128, b: v128) -> v128 { _mm_min_epu16(a, b) }
        fn i8x16_eq(a: v128, b: v128) -> v128 { _mm_cmpeq_epi8(a, b) }
        fn i8x16_ne(a: v128, b: v128) -> v128 { _mm_xor_si128(_mm_cmpeq_epi8(a, b), _mm_set1_epi8(-1)) }
        fn i16x8_eq(a: v128, b: v128) -> v128 { _mm_cmpeq_epi16(a, b) }
        fn u16x8_gt(a: v128, b: v128) -> v128 { _mm_cmpgt_epi16(a, b) }
        fn u16x8_lt(a: v128, b: v128) -> v128 { _mm_cmpgt_epi16(b, a) }
        fn i16x8_bitmask(a: v128) -> u8 { _mm_movemask_epi8(_mm_packs_epi16(a, _mm_setzero_si128())) as u8 }
        /// Nothing for an index of sixteen or more, as WebAssembly has it.
        fn i8x16_swizzle(t: v128, i: v128) -> v128 { _mm_shuffle_epi8(t, _mm_adds_epu8(i, _mm_set1_epi8(0x70))) }
        fn u8x16_splat(x: u8) -> v128 { _mm_set1_epi8(x as i8) }
        fn u64x2_splat(x: u64) -> v128 { _mm_set1_epi64x(x as i64) }
        fn f32x4_splat(x: f32) -> v128 { _mm_castps_si128(_mm_set1_ps(x)) }
        fn u64x2_shr(a: v128, n: u32) -> v128 { _mm_srl_epi64(a, _mm_cvtsi32_si128(n as i32)) }
        fn u64x2_shl(a: v128, n: u32) -> v128 { _mm_sll_epi64(a, _mm_cvtsi32_si128(n as i32)) }
        fn v128_xor(a: v128, b: v128) -> v128 { _mm_xor_si128(a, b) }
        fn i16x8_abs(a: v128) -> v128 { _mm_abs_epi16(a) }
        fn f32x4_mul(a: v128, b: v128) -> v128 {
            _mm_castps_si128(_mm_mul_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)))
        }
        fn f32x4_abs(a: v128) -> v128 { _mm_and_si128(a, _mm_set1_epi32(i32::MAX)) }
        fn f32x4_pmax(a: v128, b: v128) -> v128 {
            _mm_castps_si128(_mm_max_ps(_mm_castsi128_ps(b), _mm_castsi128_ps(a)))
        }
        fn whole(a: v128) -> v128 { _mm_cvttps_epi32(_mm_castsi128_ps(a)) }
        fn zip_bytes_low(a: v128, b: v128) -> v128 { _mm_unpacklo_epi8(a, b) }
        fn zip_bytes_high(a: v128, b: v128) -> v128 { _mm_unpackhi_epi8(a, b) }
        fn zip_words_low(a: v128, b: v128) -> v128 { _mm_unpacklo_epi16(a, b) }
        fn zip_words_high(a: v128, b: v128) -> v128 { _mm_unpackhi_epi16(a, b) }
        fn low(x: u64) -> v128 { _mm_cvtsi64_si128(x as i64) }
        fn high_half(a: v128) -> v128 { _mm_unpackhi_epi64(a, a) }
        fn join_low(a: v128, b: v128) -> v128 { _mm_unpacklo_epi64(a, b) }
        fn first(a: v128) -> u32 { _mm_cvtsi128_si32(a) as u32 }
        fn f32x4_lt(a: v128, b: v128) -> v128 {
            _mm_castps_si128(_mm_cmplt_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b)))
        }
        fn f64x2_splat(x: f64) -> v128 { _mm_castpd_si128(_mm_set1_pd(x)) }
        fn f64x2_mul(a: v128, b: v128) -> v128 {
            _mm_castpd_si128(_mm_mul_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)))
        }
        fn f64x2_sub(a: v128, b: v128) -> v128 {
            _mm_castpd_si128(_mm_sub_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)))
        }
        fn f64x2_lt(a: v128, b: v128) -> v128 {
            _mm_castpd_si128(_mm_cmplt_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)))
        }
        fn f64x2_promote_low_f32x4(a: v128) -> v128 { _mm_castpd_si128(_mm_cvtps_pd(_mm_castsi128_ps(a))) }
        fn f64x2_convert_low_i32x4(a: v128) -> v128 { _mm_castpd_si128(_mm_cvtepi32_pd(a)) }
        /// As WebAssembly has it below 2^31, which is as far as its callers take it.
        fn i32x4_trunc_sat_f64x2_zero(a: v128) -> v128 { _mm_cvttpd_epi32(_mm_castsi128_pd(a)) }
        fn swap_bytes(a: v128) -> v128 { _mm_or_si128(_mm_slli_epi16::<8>(a), _mm_srli_epi16::<8>(a)) }
        fn swap_words(a: v128) -> v128 { _mm_or_si128(_mm_slli_epi32::<16>(a), _mm_srli_epi32::<16>(a)) }
        fn odd_bytes(a: v128) -> v128 {
            let odd = _mm_srli_epi16::<8>(a);
            _mm_packus_epi16(odd, odd)
        }
        fn shift_in(a: v128, b: v128) -> v128 { _mm_alignr_epi8::<14>(b, a) }
        fn last_word(a: v128) -> u32 { _mm_extract_epi16::<7>(a) as u32 }
        fn halves(a: v128) -> [u64; 2] { [_mm_cvtsi128_si64(a) as u64, _mm_extract_epi64::<1>(a) as u64] }
    }

    /// # Safety
    ///
    /// `p` addresses sixteen bytes; the processor has SSE4.1 and SSSE3, as for the rest.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(in crate::encode) unsafe fn v128_load(p: *const v128) -> v128 {
        // SAFETY: as the caller promises.
        unsafe { _mm_loadu_si128(p) }
    }

    /// # Safety
    ///
    /// `p` addresses sixteen bytes.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(in crate::encode) unsafe fn v128_store(p: *mut v128, a: v128) {
        // SAFETY: as the caller promises.
        unsafe { _mm_storeu_si128(p, a) }
    }

    /// # Safety
    ///
    /// `p` addresses eight bytes.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(in crate::encode) unsafe fn store_low(a: v128, p: *mut u8) {
        // SAFETY: as the caller promises.
        unsafe { _mm_storel_epi64(p.cast(), a) }
    }

    /// # Safety
    ///
    /// `p` addresses eight bytes.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(in crate::encode) unsafe fn u16x8_load_extend_u8x8(p: *const u8) -> v128 {
        // SAFETY: as the caller promises.
        unsafe { _mm_cvtepu8_epi16(_mm_loadl_epi64(p.cast())) }
    }
}
