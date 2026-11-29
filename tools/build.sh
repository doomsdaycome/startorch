#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build.sh [options]

Configures and builds the startorch project using CMake.

Options:
  -o, --output DIR    Build directory (default: build)
  -s, --shared        Build shared libraries (default: static)
      --static        Build static libraries
  -e, --example       Build examples
  -t, --test          Build tests
      --cuda-toolkit  Enable CUDA toolkit
      --cxx-23        Enable C++23 support (default: C++17)
      --debug         Debug build (default: Release)
  -h, --help          Show this help

Short flags can be combined: -set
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

    --cxx-23)
      ENABLE_CXX_23="ON"
      shift
      ;;

    -[set]*)
      flags="${1#-}"

      [[ "$flags" =~ ^[tes]+$ ]] || die "Unknown option: $1"

      for ((i = 0; i < ${#flags}; i++)); do
        case "${flags:i:1}" in
        s) BUILD_SHARED_LIBS="ON" ;;
        e) BUILD_EXAMPLES="ON" ;;
        t) BUILD_TESTS="ON" ;;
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
}

configure_build() {
  cmake -S "$SOURCE_DIR" -B "$BUILD_DIR" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CXX_STANDARD_REQUIRED=ON \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DBUILD_SHARED_LIBS="$BUILD_SHARED_LIBS" \
    -DBUILD_TESTS="$BUILD_TESTS" \
    -DBUILD_EXAMPLES="$BUILD_EXAMPLES" \
    -DENABLE_CUDA_TOOLKIT="$ENABLE_CUDA_TOOLKIT" \
    -DENABLE_CXX_23="$ENABLE_CXX_23"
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
ENABLE_CXX_23="OFF"

# Build flow
parse_args "$@"
validate_config
configure_build
build_project
