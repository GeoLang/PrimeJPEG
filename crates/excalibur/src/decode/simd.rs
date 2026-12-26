#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Base,
}

#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn cap() -> u8 {
    static CAP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| match std::env::var("EXCALIBUR_ISA").as_deref() {
        Ok("scalar" | "sse") => 0,
        Ok("avx2") => 1,
        _ => 2,
    })
}

#[inline(always)]
pub(crate) fn vectors() -> bool {
    match cfg!(target_arch = "aarch64") {
        true => cap() >= 1,
        false => isa() != Isa::Base,
    }
}

#[inline(always)]
pub(crate) fn narrow() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static NARROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NARROW.get_or_init(|| {
            isa() == Isa::Base
                && std::env::var("EXCALIBUR_ISA").as_deref() != Ok("scalar")
                && is_x86_feature_detected!("sse4.1")
                && is_x86_feature_detected!("ssse3")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub(crate) fn isa() -> Isa {
    static ISA: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();
    *ISA.get_or_init(detect)
}

fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        // Every CPU with AVX2 fuses multiply-adds as well; one that does not runs the
        // plain loops.
        let fused = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        if cap() >= 2
            && fused
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512dq")
        {
            return Isa::Avx512;
        }
        if cap() >= 1 && fused {
            return Isa::Avx2;
        }
    }
    Isa::Base
}

#[inline(always)]
pub(crate) fn wide<R>(f: impl FnOnce() -> R) -> R {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: `isa` names a unit only where the processor has it.
            unsafe { run(f) }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: `isa` names a unit only where the processor has it.
            unsafe { run(f) }
        }
        Isa::Base => f(),
    }
}

#[inline(always)]
pub(crate) fn bits<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if has_bits() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt")]
        unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: the CPU has these instructions; `has_bits` asked it.
        return unsafe { run(f) };
    }
    f()
}

#[cfg(target_arch = "x86_64")]
fn has_bits() -> bool {
    static BITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        cap() >= 1
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
    })
}
