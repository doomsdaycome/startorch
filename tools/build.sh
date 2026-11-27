#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build.sh [options]

Options:
  -o, --output DIR    Build directory (default: build)
  -t, --test          Build tests
  -e, --example       Build examples
  -c, --cuda-toolkit  Enable CUDA toolkit
  -s, --shared        Build shared libraries (default: static)
      --static        Build static libraries
      --std VER       C++ standard: 17 or 23 (default: 17)
      --debug         Debug build (default: Release)
  -h, --help          Show this help

Short flags can be combined: -tec
EOF
}

die() {
  echo "Error: $1" >&2
  echo "Try 'build.sh --help'." >&2
  exit 1
}

parse_args() {
  while (($#)); do
    case "$1" in
    -h | --help)
      usage
      exit 0
      ;;

    -o | --output)
      (($# >= 2)) || die "Missing value for $1"
      BUILD_DIR="$2"
      shift 2
      ;;

    --output=*)
      BUILD_DIR="${1#*=}"
      shift
      ;;

    --std)
      (($# >= 2)) || die "Missing value for $1"
      CXX_STANDARD="$2"
      shift 2
      ;;

    --std=*)
      CXX_STANDARD="${1#*=}"
      shift
      ;;

    --debug)
      BUILD_TYPE="Debug"
      shift
      ;;

    --test)
      BUILD_TESTS="ON"
      shift
      ;;

    --example)
      BUILD_EXAMPLES="ON"
      shift
      ;;

    --cuda-toolkit)
      ENABLE_CUDA_TOOLKIT="ON"
      shift
      ;;

    --shared)
      BUILD_SHARED_LIBS="ON"
      shift
      ;;

    --static)
      BUILD_SHARED_LIBS="OFF"
      shift
      ;;

    -[tecs]*)
      flags="${1#-}"

      [[ "$flags" =~ ^[tecs]+$ ]] || die "Unknown option: $1"

      for ((i = 0; i < ${#flags}; i++)); do
        case "${flags:i:1}" in
        t) BUILD_TESTS="ON" ;;
        e) BUILD_EXAMPLES="ON" ;;
        c) ENABLE_CUDA_TOOLKIT="ON" ;;
        s) BUILD_SHARED_LIBS="ON" ;;
        esac
      done

      shift
      ;;

    *)
      die "Unknown option: $1"
      ;;
    esac
  done
}

validate_config() {
  [[ -n "$BUILD_DIR" ]] || die "Output directory is empty"

  case "$CXX_STANDARD" in
  17 | 23) ;;
  *) die "Unsupported C++ standard: $CXX_STANDARD (use 17 or 23)" ;;
  esac
}

configure_build() {
  cmake -S "$SOURCE_DIR" -B "$BUILD_DIR" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CXX_STANDARD="$CXX_STANDARD" \
    -DCMAKE_CXX_STANDARD_REQUIRED=ON \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DBUILD_SHARED_LIBS="$BUILD_SHARED_LIBS" \
    -DBUILD_TESTS="$BUILD_TESTS" \
    -DBUILD_EXAMPLES="$BUILD_EXAMPLES" \
    -DENABLE_CUDA_TOOLKIT="$ENABLE_CUDA_TOOLKIT"
}

build_project() {
  local jobs
  jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"

  cmake --build "$BUILD_DIR" --parallel "$jobs"
}

# Project paths
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Build configuration
BUILD_DIR="build"
BUILD_TYPE="Release"
BUILD_SHARED_LIBS="OFF"
BUILD_TESTS="OFF"
BUILD_EXAMPLES="OFF"
ENABLE_CUDA_TOOLKIT="OFF"
CXX_STANDARD="17"

# Build flow
parse_args "$@"
validate_config
configure_build
build_project
