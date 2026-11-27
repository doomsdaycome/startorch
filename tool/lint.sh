#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: lint.sh [options] [DIR]

Runs clang-tidy on .cpp .c .cu files.
Skips .git, build, third_party, external.

Arguments:
  DIR                 Directory or file to check (default: .)

Options:
  -b, --build DIR     Directory containing compile_commands.json (default: build)
  -f, --fix           Apply fixes in place
  -h, --help          Show this help
EOF
}

die() {
  echo "Error: $1" >&2
  echo "Try 'lint.sh --help'." >&2
  exit 1
}

parse_args() {
  while (($#)); do
    case "$1" in
    -h | --help)
      usage
      exit 0
      ;;

    -f | --fix)
      APPLY_FIXES="ON"
      shift
      ;;

    -b | --build)
      (($# >= 2)) || die "Missing value for $1"
      BUILD_DIR="$2"
      shift 2
      ;;

    --build=*)
      BUILD_DIR="${1#*=}"
      shift
      ;;

    -*)
      die "Unknown option: $1"
      ;;

    *)
      [[ -z "$TARGET_PATH" ]] || die "Multiple target paths specified"
      TARGET_PATH="$1"
      shift
      ;;
    esac
  done
}

validate_config() {
  command -v clang-tidy >/dev/null 2>&1 ||
    die "clang-tidy not found in PATH"

  [[ -e "$TARGET_PATH" ]] ||
    die "No such path: $TARGET_PATH"

  [[ -n "$BUILD_DIR" ]] ||
    die "Build directory is empty"

  [[ -f "$BUILD_DIR/compile_commands.json" ]] ||
    die "Missing $BUILD_DIR/compile_commands.json, build first"
}

lint_files() {
  local args jobs

  args=(
    -p "$BUILD_DIR"
    --quiet
    --warnings-as-errors='*'
  )

  if [[ "$APPLY_FIXES" == "ON" ]]; then
    args+=(--fix)
  fi

  jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"

  find "$TARGET_PATH" \
    \( -name .git -o -name build -o -name third_party -o -name external \) -prune -o \
    -type f \( -name "*.cpp" -o -name "*.c" -o -name "*.cu" \) -print0 |
    xargs -0 -r -n1 -P"$jobs" clang-tidy "${args[@]}"
}

main() {
  BUILD_DIR="build"
  APPLY_FIXES="OFF"
  TARGET_PATH=""

  parse_args "$@"

  TARGET_PATH="${TARGET_PATH:-.}"

  validate_config
  lint_files
}

main "$@"
