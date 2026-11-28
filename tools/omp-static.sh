#!/usr/bin/env bash
#
# Build a STATIC OpenMP runtime (libomp.a) and print the flags that link it into qbsolve.
#
# Why this exists: no mainstream distro package ships a static libomp. Verified against the
# Ubuntu noble / jammy and Debian sid file lists for libomp-*-dev: they carry libomp.so and
# libompd.so, plus libomptarget*.a, but no libomp.a. So `clang -fopenmp` always produces a
# binary with a NEEDED entry for libomp, and `clang -fopenmp -static-openmp` fails outright
# with "unable to find library -lomp". The published artifact then needs an OpenMP runtime
# installed at run time, which is at odds with a single-file solver.
#
# This script closes that gap by building the runtime from the pinned upstream source tarball.
# The standalone OpenMP tarball cannot be configured as-is: it calls three LLVM cmake modules
# that live in llvm/cmake/modules and are not part of the tarball (LLVMCheckCompilerLinkerFlag,
# ExtendPath, and the same macro pulled in via config-ix). We supply small equivalents from
# this directory instead of fetching the whole llvm tree for two macros.
#
# Usage:
#   eval "$(tools/omp-static.sh)"     # exports QB_STATIC_OMP_FLAGS for the link step
#   tools/omp-static.sh --print-dir   # just print the directory holding libomp.a
#
# Result is asserted by the caller: the linked binary must show only libc.so.6 and libm.so.6.

set -euo pipefail

# Pinned upstream source. Bump deliberately: the artifact we publish must be traceable to a
# checksum, not to "whatever the release was on the day CI ran".
OPENMP_VERSION="${OPENMP_VERSION:-18.1.8}"
OPENMP_SHA256="${OPENMP_SHA256:-60ed57245e73894e4a2a89b15889f367bd906abfe6d3f92e1718223d4b496150}"
OPENMP_URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-${OPENMP_VERSION}/openmp-${OPENMP_VERSION}.src.tar.xz"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_ROOT="${QB_BUILD_ROOT:-/tmp/qp-static-omp-${OPENMP_VERSION}}"
SRC_DIR="${BUILD_ROOT}/openmp-${OPENMP_VERSION}.src"
LIB_DIR="${BUILD_ROOT}/build/runtime/src"

log() { echo "[omp-static] $*" >&2; }

if [[ "${1:-}" == "--print-dir" ]]; then
  echo "$LIB_DIR"
  exit 0
fi

mkdir -p "$BUILD_ROOT"

# --- fetch + verify -------------------------------------------------------------
TARBALL="${BUILD_ROOT}/openmp-${OPENMP_VERSION}.src.tar.xz"
if [[ ! -f "$TARBALL" ]]; then
  log "downloading openmp ${OPENMP_VERSION}"
  curl -fsSL --retry 3 --max-time 300 -o "$TARBALL" "$OPENMP_URL"
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TARBALL" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "$TARBALL" | awk '{print $1}')"
else
  log "FATAL: no sha256 tool; refusing to link an unverified runtime"
  exit 1
fi

if [[ "$ACTUAL" != "$OPENMP_SHA256" ]]; then
  log "FATAL: checksum mismatch for ${TARBALL}"
  log "       expected ${OPENMP_SHA256}"
  log "       actual   ${ACTUAL}"
  exit 1
fi
log "checksum ok"

# --- configure + build ----------------------------------------------------------
if [[ ! -f "${LIB_DIR}/libomp.a" ]]; then
  if [[ ! -d "$SRC_DIR" ]]; then
    tar -xf "$TARBALL" -C "$BUILD_ROOT"
  fi

  # cmake 4.x dropped compatibility with the pre-3.5 cmake_minimum_required this tarball
  # still declares, so the policy floor is pinned explicitly rather than left to chance.
  log "building static libomp ${OPENMP_VERSION}"
  cmake -G Ninja -S "$SRC_DIR" -B "${BUILD_ROOT}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLIBOMP_ENABLE_SHARED=FALSE \
    -DLIBOMP_INSTALL_ALIASES=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_PROJECT_INCLUDE_BEFORE="${HERE}/omp-static-pre.cmake" \
    > "${BUILD_ROOT}/configure.log" 2>&1 || {
      log "FATAL: configure failed, see ${BUILD_ROOT}/configure.log"
      tail -30 "${BUILD_ROOT}/configure.log" >&2
      exit 1
    }

  GEN="${QB_GENERATOR:-Ninja}"
  if [[ "$GEN" == "Ninja" ]] && command -v ninja >/dev/null 2>&1; then
    ninja -C "${BUILD_ROOT}/build" omp > "${BUILD_ROOT}/build.log" 2>&1
  else
    make -C "${BUILD_ROOT}/build" omp -j"$(nproc)" > "${BUILD_ROOT}/build.log" 2>&1
  fi || {
    log "FATAL: build failed, see ${BUILD_ROOT}/build.log"
    tail -30 "${BUILD_ROOT}/build.log" >&2
    exit 1
  }
fi

if [[ ! -f "${LIB_DIR}/libomp.a" ]]; then
  log "FATAL: build finished but ${LIB_DIR}/libomp.a is missing"
  exit 1
fi

# -fopenmp selects the runtime, -static-openmp asks for the archive instead of the .so, and
# -L points at the one we just built. libm stays last because the math symbols are referenced
# by qbsolve.c and the linker resolves left to right.
echo "export QB_STATIC_OMP_CFLAGS=\"-fopenmp -static-openmp -L${LIB_DIR}\""
log "static runtime ready at ${LIB_DIR}/libomp.a"
