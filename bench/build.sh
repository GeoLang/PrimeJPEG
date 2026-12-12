#!/bin/bash
# build.sh : downloads every program of the benchmark at its exact release, checks each download
# against its SHA-256, and builds it for this machine, into $KIT (default ~/k): programs in
# $KIT/bin, our OpenJPEG replacement in $KIT/dropin, Kakadu in $KIT/kakadu.
#
#   PRIMEJPEG_SRC=dir  a PrimeJPEG source tree (default: the checkout this script is in)
#   KAKADU_ZIP=file    Kakadu's free Linux programs, KDU841_Demo_Apps_for_Linux-x86-64_231117.zip,
#                      from kakadusoftware.com (left out when not given)
#
# Each C and C++ library is built the way its own guide gives for the fastest code on the machine
# it runs on (Release, -O3 -march=native; OpenHTJ2K's default is already native; Grok picks its
# vector code when it runs), the Rust
# libraries with -C target-cpu=native, and PrimeJPEG as it ships.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
K=${KIT:-$HOME/k}
S=$K/src
B=$K/bin
O=$K/opt
mkdir -p "$S" "$B" "$O" "$K/dropin"
J=$(nproc)
NATIVE="-O3 -march=native -DNDEBUG"

fetch() { # url sha256 file
    [ -f "$S/$3" ] || curl -fsSL --retry 5 -o "$S/$3" "$1"
    echo "$2  $S/$3" | sha256sum -c --quiet
}
unpack() { # dir tarball
    rm -rf "${S:?}/$1" && mkdir -p "$S/$1" && tar -xzf "$S/$2" -C "$S/$1" --strip-components=1
}

fetch https://github.com/uclouvain/openjpeg/archive/refs/tags/v2.5.4.tar.gz \
    a695fbe19c0165f295a8531b1e4e855cd94d0875d2f88ec4b61080677e27188a openjpeg-2.5.4.tar.gz
fetch https://github.com/GrokImageCompression/grok/releases/download/v21.1.0/source-full.tar.gz \
    c2900f76f5f5f35cf0b49447d2ccbb18df8698a98bd5291481f1e395e2842634 grok-21.1.0.tar.gz
fetch https://github.com/aous72/OpenJPH/archive/refs/tags/0.33.0.tar.gz \
    3437f296ff8531b35558650b0ed7fde45cad39394329eef4064a3d4900cf101f openjph-0.33.0.tar.gz
fetch https://github.com/osamu620/OpenHTJ2K/archive/refs/tags/v0.30.0.tar.gz \
    6dbe56f08618ea35c70f0a96c97cddfc034ee0cec754f45662c1f182f01fa563 openhtj2k-0.30.0.tar.gz

unpack openjpeg openjpeg-2.5.4.tar.gz
cmake -S "$S/openjpeg" -B "$S/openjpeg/b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$NATIVE" \
    -DBUILD_CODEC=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$O/openjpeg" >/dev/null
cmake --build "$S/openjpeg/b" -j "$J" >/dev/null && cmake --install "$S/openjpeg/b" >/dev/null

# Grok's fast opening path (Mercury) is built with cargo, which its build needs on the PATH.
# Grok is built as its INSTALL.md gives (Release): its vector code picks the best the chip has
# when it runs, and -march=native stops its Mercury code compiling with GCC 13 on Intel AVX-512.
unpack grok grok-21.1.0.tar.gz
cmake -S "$S/grok" -B "$S/grok/b" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$O/grok" >/dev/null
cmake --build "$S/grok/b" -j "$J" >/dev/null && cmake --install "$S/grok/b" >/dev/null

unpack openjph openjph-0.33.0.tar.gz
cmake -S "$S/openjph" -B "$S/openjph/b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$NATIVE" \
    -DOJPH_ENABLE_TIFF_SUPPORT=OFF -DOJPH_BUILD_EXECUTABLES=OFF -DCMAKE_INSTALL_PREFIX="$O/openjph" >/dev/null
cmake --build "$S/openjph/b" -j "$J" >/dev/null && cmake --install "$S/openjph/b" >/dev/null

unpack openhtj2k openhtj2k-0.30.0.tar.gz
cmake -S "$S/openhtj2k" -B "$S/openhtj2k/b" -DCMAKE_BUILD_TYPE=Release -DOPENHTJ2K_BUILD_APPS=OFF \
    -DCMAKE_INSTALL_PREFIX="$O/openhtj2k" >/dev/null
cmake --build "$S/openhtj2k/b" -j "$J" >/dev/null && cmake --install "$S/openhtj2k/b" >/dev/null

libdir() { dirname "$(find "$O/$1" -name "$2" | head -1)"; }
X=$HERE/harness
cc -O2 $X/runner.c -o "$B/runner"
L=$(libdir openjpeg 'libopenjp2.so*')
cc $NATIVE $X/opj_h.c -I"$O/openjpeg/include/openjpeg-2.5" -L"$L" -Wl,-rpath,"$L" -lopenjp2 -o "$B/opj_h"
cc $NATIVE $X/opj_e.c -I"$O/openjpeg/include/openjpeg-2.5" -L"$L" -Wl,-rpath,"$L" -lopenjp2 -o "$B/opj_e"
G=$(ls -d "$O"/grok/include/grok-*)
L=$(libdir grok 'libgrokj2k.so*')
c++ $NATIVE -std=c++20 $X/grk_h.cpp -I"$G" -L"$L" -Wl,-rpath,"$L" -lgrokj2k -o "$B/grk_h"
c++ $NATIVE -std=c++20 $X/grk_e.cpp -I"$G" -L"$L" -Wl,-rpath,"$L" -lgrokj2k -o "$B/grk_e"
L=$(libdir openjph 'libopenjph.so*')
c++ $NATIVE $X/ojph_h.cpp -I"$O/openjph/include" -L"$L" -Wl,-rpath,"$L" -lopenjph -o "$B/ojph_h"
c++ $NATIVE $X/ojph_e.cpp -I"$O/openjph/include" -L"$L" -Wl,-rpath,"$L" -lopenjph -o "$B/ojph_e"
I=$O/openhtj2k/include/open_htj2k/interface
L=$(libdir openhtj2k 'libopenhtj2k.so*')
c++ $NATIVE -std=c++17 $X/ohtj_h.cpp -I"$I" -L"$L" -Wl,-rpath,"$L" -lopenhtj2k -lpthread -o "$B/ohtj_h"
c++ $NATIVE -std=c++17 $X/ohtj_e.cpp -I"$I" -L"$L" -Wl,-rpath,"$L" -lopenhtj2k -lpthread -o "$B/ohtj_e"

# The two Rust libraries, at the versions their Cargo.lock files pin.
for h in j2k_h hayro_h; do
    RUSTFLAGS="-C target-cpu=native" cargo build -q --release --locked \
        --manifest-path "$HERE/rust/$h/Cargo.toml" --target-dir "$S/rust"
    cp "$S/rust/release/$h" "$B/"
done

# PrimeJPEG, its timing helper and its OpenJPEG replacement, as they ship.
P=${PRIMEJPEG_SRC:-$(cd "$HERE/.." && pwd)}
cargo build -q --release --manifest-path "$P/bench/pgxdump/Cargo.toml" --target-dir "$S/pj"
cargo build -q --release --manifest-path "$P/Cargo.toml" -p primejpeg-cli -p primejpeg-openjp2 --target-dir "$S/pj"
cp "$S/pj/release/pgxdump" "$S/pj/release/primejpeg" "$B/"
cp "$S/pj/release/libopenjp2.so" "$K/dropin/libopenjp2.so.7"

if [ -n "${KAKADU_ZIP:-}" ]; then
    echo "5a1afd4b24d211798215d90b194b80cc397c221e75919cc145a691026e5c748d  $KAKADU_ZIP" | sha256sum -c --quiet
    rm -rf "$K/kakadu" && mkdir -p "$K/kakadu"
    unzip -q -j "$KAKADU_ZIP" 'KDU841_Demo_Apps_for_Linux-x86-64_231117/*' -x '*/._*' -d "$K/kakadu"
    chmod +x "$K"/kakadu/kdu_*
fi
ls "$B"
