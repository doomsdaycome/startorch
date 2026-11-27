#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: format.sh [options] [DIR]

Formats .cpp .hpp .c .h .cu .cuh files with clang-format.
Skips .git, build, third_party, external.

Arguments:
  DIR                 Directory or file to format (default: .)

Options:
  -c, --check         Don't modify files; exit non-zero if any need formatting
  -h, --help          Show this help
EOF
}

die() {
  echo "Error: $1" >&2
  echo "Try 'format.sh --help'." >&2
  exit 1
}

parse_args() {
  while (($#)); do
    case "$1" in
    -h | --help)
      usage
      exit 0
      ;;

    -c | --check)
      CHECK_ONLY="ON"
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
  command -v clang-format >/dev/null 2>&1 ||
    die "clang-format not found in PATH"

  [[ -e "$TARGET_PATH" ]] ||
    die "No such path: $TARGET_PATH"
}

format_files() {
  local mode

  if [[ "$CHECK_ONLY" == "ON" ]]; then
    mode=(--dry-run --Werror)
  else
    mode=(-i)
  fi

  find "$TARGET_PATH" \
    \( -name .git -o -name build -o -name third_party -o -name external \) -prune -o \
    -type f \( \
    -name "*.cpp" -o \
    -name "*.hpp" -o \
    -name "*.c" -o \
    -name "*.h" -o \
    -name "*.cu" -o \
    -name "*.cuh" \
    \) \
    -exec clang-format --style=file --fallback-style=none "${mode[@]}" {} +
}

main() {
  CHECK_ONLY="OFF"
  TARGET_PATH=""

  parse_args "$@"

  TARGET_PATH="${TARGET_PATH:-.}"

  validate_config
  format_files
}

main "$@"
