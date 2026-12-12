#!/usr/bin/env bash
# Builds PrimeJPEG's libopenjp2 and installs it under PREFIX as OpenJPEG 2.5.4 lays itself out:
# the shared and static library, openjpeg-2.5/openjpeg.h, libopenjp2.pc and OpenJPEGConfig.cmake,
# so that pkg-config, CMake and plain -lopenjp2 find it in place of OpenJPEG.
#
#   scripts/install-openjp2.sh [PREFIX]   (default /usr/local; DESTDIR is honoured)
set -euo pipefail

PREFIX="${1:-/usr/local}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION=2.5.4
SOVERSION=7
LIBDIR="${DESTDIR:-}$PREFIX/lib"
INCDIR="${DESTDIR:-}$PREFIX/include/openjpeg-2.5"

cargo build --release -p primejpeg-openjp2 --manifest-path "$ROOT/Cargo.toml"
OUT="${CARGO_TARGET_DIR:-$ROOT/target}/release"

mkdir -p "$LIBDIR/pkgconfig" "$LIBDIR/cmake/openjpeg-2.5" "$INCDIR"
install -m 644 "$ROOT/crates/primejpeg-openjp2/include/openjpeg.h" \
  "$ROOT/crates/primejpeg-openjp2/include/opj_config.h" "$INCDIR/"
install -m 644 "$OUT/libopenjp2.a" "$LIBDIR/"

case "$(uname -s)" in
  Darwin)
    install -m 755 "$OUT/libopenjp2.dylib" "$LIBDIR/libopenjp2.$VERSION.dylib"
    install_name_tool -id "$PREFIX/lib/libopenjp2.$SOVERSION.dylib" "$LIBDIR/libopenjp2.$VERSION.dylib"
    ln -sf "libopenjp2.$VERSION.dylib" "$LIBDIR/libopenjp2.$SOVERSION.dylib"
    ln -sf "libopenjp2.$SOVERSION.dylib" "$LIBDIR/libopenjp2.dylib"
    SHARED="libopenjp2.dylib"
    ;;
  *)
    install -m 755 "$OUT/libopenjp2.so" "$LIBDIR/libopenjp2.so.$VERSION"
    ln -sf "libopenjp2.so.$VERSION" "$LIBDIR/libopenjp2.so.$SOVERSION"
    ln -sf "libopenjp2.so.$SOVERSION" "$LIBDIR/libopenjp2.so"
    SHARED="libopenjp2.so"
    ;;
esac

cat > "$LIBDIR/pkgconfig/libopenjp2.pc" <<PC
prefix=$PREFIX
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include/openjpeg-2.5

Name: openjp2
Description: JPEG 2000 library (PrimeJPEG, compatible with OpenJPEG $VERSION)
URL: https://github.com/alam00000/PrimeJPEG
Version: $VERSION
Libs: -L\${libdir} -lopenjp2
Libs.private: -lm -lpthread
Cflags: -I\${includedir}
PC

cat > "$LIBDIR/cmake/openjpeg-2.5/OpenJPEGConfig.cmake" <<CMAKE
# PrimeJPEG's libopenjp2, laid out as OpenJPEG $VERSION installs itself.
get_filename_component(_opj_prefix "\${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(OPENJPEG_MAJOR_VERSION 2)
set(OPENJPEG_MINOR_VERSION 5)
set(OPENJPEG_BUILD_VERSION 4)
set(OPENJPEG_VERSION $VERSION)
set(OPENJPEG_INCLUDE_DIRS "\${_opj_prefix}/include/openjpeg-2.5")
if(NOT TARGET openjp2)
  add_library(openjp2 SHARED IMPORTED)
  set_target_properties(openjp2 PROPERTIES
    IMPORTED_LOCATION "\${_opj_prefix}/lib/$SHARED"
    INTERFACE_INCLUDE_DIRECTORIES "\${OPENJPEG_INCLUDE_DIRS}")
endif()
set(OPENJPEG_LIBRARIES openjp2)
set(OpenJPEG_FOUND TRUE)
CMAKE

cat > "$LIBDIR/cmake/openjpeg-2.5/OpenJPEGConfigVersion.cmake" <<CMAKE
set(PACKAGE_VERSION $VERSION)
if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)
  set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
  set(PACKAGE_VERSION_COMPATIBLE TRUE)
  if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)
    set(PACKAGE_VERSION_EXACT TRUE)
  endif()
endif()
CMAKE

echo "libopenjp2 $VERSION (PrimeJPEG) installed under ${DESTDIR:-}$PREFIX"
