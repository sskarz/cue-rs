#!/usr/bin/env bash
set -euo pipefail

# Render scripts/dmg/background.html → assets/dmg-bg.png (1320 × 800 px = 660 × 400 pt @2x).
#
# This is a design-time helper only: scripts/package_macos.sh consumes the committed
# assets/dmg-bg.png and never needs a browser. Requires a local Chrome/Chromium build
# (override with CHROME_BIN=/path/to/chrome) and macOS `sips`.
#
# Usage:
#   scripts/dmg/render_background.sh [output.png]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SRC="${SCRIPT_DIR}/background.html"
OUT="${1:-${ROOT_DIR}/assets/dmg-bg.png}"

CHROME="${CHROME_BIN:-}"
if [[ -z "$CHROME" ]]; then
  for candidate in \
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    "/Applications/Chromium.app/Contents/MacOS/Chromium" \
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"; do
    if [[ -x "$candidate" ]]; then
      CHROME="$candidate"
      break
    fi
  done
fi

if [[ -z "$CHROME" || ! -x "$CHROME" ]]; then
  echo "error: no Chrome/Chromium found to render ${SRC}; set CHROME_BIN=/path/to/chrome" >&2
  exit 1
fi

if ! command -v sips >/dev/null 2>&1; then
  echo "error: sips not found (macOS required)" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cue-dmg-bg.XXXXXX")"
cleanup() { rm -rf "${WORK_DIR}"; }
trap cleanup EXIT

echo "==> Rendering ${SRC} at 660×400 pt @2x with ${CHROME##*/}..."
"$CHROME" \
  --headless=new \
  --disable-gpu \
  --hide-scrollbars \
  --no-first-run \
  --no-default-browser-check \
  --force-device-scale-factor=2 \
  --window-size=660,400 \
  --virtual-time-budget=2000 \
  --user-data-dir="${WORK_DIR}/profile" \
  --screenshot="${WORK_DIR}/raw.png" \
  "file://${SRC}" >/dev/null 2>&1

if [[ ! -s "${WORK_DIR}/raw.png" ]]; then
  echo "error: headless render produced no screenshot" >&2
  exit 1
fi

WIDTH="$(sips -g pixelWidth "${WORK_DIR}/raw.png" | awk '/pixelWidth/ { print $2 }')"
HEIGHT="$(sips -g pixelHeight "${WORK_DIR}/raw.png" | awk '/pixelHeight/ { print $2 }')"
if [[ "$WIDTH" != "1320" || "$HEIGHT" != "800" ]]; then
  echo "error: rendered ${WIDTH}×${HEIGHT}, expected 1320×800 (@2x of 660×400 pt)" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
# Tag as 144 DPI (= 2 px per point) so Finder lays the bitmap out as 660 × 400 pt on
# Retina displays instead of a 1320 × 800 pt crop. Without this, Finder zooms the art.
sips -s format png -s dpiWidth 144 -s dpiHeight 144 "${WORK_DIR}/raw.png" --out "$OUT" >/dev/null

DPI_W="$(sips -g dpiWidth "$OUT" | awk '/dpiWidth/ { print $2 }')"
DPI_H="$(sips -g dpiHeight "$OUT" | awk '/dpiHeight/ { print $2 }')"
if [[ "$DPI_W" != "144.000" || "$DPI_H" != "144.000" ]]; then
  echo "error: ${OUT} is ${DPI_W}×${DPI_H} DPI, expected 144×144 (660×400 pt @2x)" >&2
  exit 1
fi
echo "==> Wrote ${OUT} (${WIDTH}×${HEIGHT} px @ ${DPI_W%.*} DPI → 660×400 pt)"
