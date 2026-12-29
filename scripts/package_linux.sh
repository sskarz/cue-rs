#!/usr/bin/env bash
set -euo pipefail

# Package Aere Cue (cue-gpui) for Linux x64 or arm64 as a tar.gz archive.
#
# Usage:
#   scripts/package_linux.sh [--tag v0.6.0-alpha.1] [--target x86_64-unknown-linux-gnu]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"

TAG="${CUE_VERSION_TAG:-}"
TARGET="${CUE_TARGET:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)
      TAG="$2"
      shift 2
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

cd "$ROOT_DIR"

if [[ -n "$TAG" ]] && { [[ ! "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$TAG" == *".."* ]]; }; then
  echo "Error: invalid --tag value '$TAG'" >&2
  exit 1
fi

ARCH_TARGET="${TARGET:-$(rustc -vV | sed -n 's/^host: //p')}"
case "$ARCH_TARGET" in
  x86_64-unknown-linux-gnu) ARCH=x64 ;;
  aarch64-unknown-linux-gnu) ARCH=arm64 ;;
  *) echo "Unsupported Linux target: $ARCH_TARGET" >&2; exit 1 ;;
esac

BUILD_CMD=(cargo build --release -p cue-gpui)
if [[ -n "$TARGET" ]]; then
  BUILD_CMD+=(--target "$TARGET")
  TARGET_DIR="${ROOT_DIR}/target/${TARGET}/release"
else
  TARGET_DIR="${ROOT_DIR}/target/release"
fi

echo "==> Building cue-gpui (${TARGET:-host})..."
"${BUILD_CMD[@]}"

if [[ -x "${TARGET_DIR}/cue-gpui" ]]; then
  BIN_PATH="${TARGET_DIR}/cue-gpui"
elif [[ -x "${TARGET_DIR}/cue" ]]; then
  BIN_PATH="${TARGET_DIR}/cue"
else
  echo "Error: compiled binary not found in ${TARGET_DIR}" >&2
  exit 1
fi

mkdir -p "$DIST_DIR"
STAGING_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/cue-linux.XXXXXX")"
trap 'rm -rf "$STAGING_ROOT"' EXIT

PKG_DIR="${STAGING_ROOT}/cue-linux-${ARCH}"
mkdir -p "$PKG_DIR"

cp "$BIN_PATH" "${PKG_DIR}/cue"
chmod +x "${PKG_DIR}/cue"

if [[ -d "${ROOT_DIR}/assets" ]]; then
  cp -R "${ROOT_DIR}/assets" "${PKG_DIR}/assets"
fi

if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
  cp "${ROOT_DIR}/LICENSE" "${PKG_DIR}/LICENSE"
fi

cat > "${PKG_DIR}/aere-cue.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Aere Cue
Comment=Cross-platform desktop automation and Scribble HUD
Exec=cue
Icon=aere-cue
Terminal=false
Categories=Utility;Accessibility;
StartupWMClass=cue-gpui
DESKTOP

if [[ -n "$TAG" ]]; then
  TAR_NAME="Cue-${TAG}-linux-${ARCH}.tar.gz"
else
  TAR_NAME="Cue-linux-${ARCH}.tar.gz"
fi
TAR_PATH="${DIST_DIR}/${TAR_NAME}"

rm -f "$TAR_PATH"
echo "==> Creating ${TAR_PATH}..."
tar -C "$STAGING_ROOT" -czf "$TAR_PATH" "cue-linux-${ARCH}"

echo "==> Packaged Linux archive: ${TAR_PATH}"
