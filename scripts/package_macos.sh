#!/usr/bin/env bash
set -euo pipefail

# Package Aere Cue (cue-gpui) as a macOS .app bundle and styled Scribble .dmg installer.
#
# The styled DMG is produced deterministically — no Finder session, no AppleScript:
#   · assets/dmg-bg.png       Option A “Warm Paper Scribble” backdrop (1320×800 px @144 DPI = 660×400 pt @2x)
#   · scripts/dmg/dmg_style.py writes the 660×428 pt Finder layout into .DS_Store
#                             (background alias, 112 pt icons, 13 pt labels, icon centres (185,225)/(475,225))
#   · the HFS+ read-write image is compressed to UDZO and verified from a read-only mount
# The same code path runs on a desktop and on headless CI (GitHub Actions).
#
# Usage:
#   scripts/package_macos.sh [--tag v0.6.0-alpha.1] [--target aarch64-apple-darwin] \
#                            [--lsui-element true|false] [--adhoc] [--require-notarize] \
#                            [--skip-build] [--plain] [--out /path/to/Cue.dmg]
#
#   --plain      build an unstyled DMG (no .DS_Store / background) — explicit opt-out only
#   --out PATH   write the DMG to PATH instead of dist/Cue-<tag>-macos-arm64.dmg (relative
#                paths are resolved from the current directory; lets preview builds avoid
#                overwriting an existing release artefact)
#
# Requirements for the styled DMG: macOS, python3 (Xcode Command Line Tools), hdiutil, diskutil.
# No GUI login or Finder automation permission is needed.
#
# Optional signing & notarization environment variables (explicit settings win over auto-detection):
#   CUE_SIGN_IDENTITY     Developer ID Application identity (auto-detected if unset, unless --adhoc)
#   CUE_NOTARY_PROFILE    notarytool keychain profile name (auto-detects "aere-notary" if unset)
#   CUE_NOTARY_KEY_PATH   App Store Connect API private key (.p8) path — preferred for CI
#   CUE_NOTARY_KEY_ID     App Store Connect API key ID
#   CUE_NOTARY_ISSUER_ID  App Store Connect API issuer UUID
#   CUE_SIGN_APPLE_ID     Apple ID email for notarytool
#   CUE_SIGN_TEAM_ID      Apple Developer Team ID for notarytool
#   CUE_SIGN_APP_PASSWORD App-specific password for notarytool
#
# Notary preference: CUE_NOTARY_PROFILE → CUE_NOTARY_KEY_* (API key) → CUE_SIGN_APPLE_ID/TEAM_ID/APP_PASSWORD → auto-detected "aere-notary" profile.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
ASSETS_DIR="${ROOT_DIR}/assets"

TAG="${CUE_VERSION_TAG:-}"
TARGET="${CUE_TARGET:-}"
LSUI_ELEMENT="${CUE_LSUI_ELEMENT:-true}"
ADHOC=0
REQUIRE_NOTARIZE=0
SKIP_BUILD=0
PLAIN=0
OUT_PATH=""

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
    --lsui-element)
      LSUI_ELEMENT="$2"
      shift 2
      ;;
    --adhoc)
      ADHOC=1
      shift
      ;;
    --require-notarize)
      REQUIRE_NOTARIZE=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --plain)
      PLAIN=1
      shift
      ;;
    --out)
      OUT_PATH="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '3,34p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

case "$LSUI_ELEMENT" in
  true|false) ;;
  *)
    echo "Invalid --lsui-element value '$LSUI_ELEMENT' (expected 'true' or 'false')" >&2
    exit 1
    ;;
esac

if [[ -n "$OUT_PATH" && "$OUT_PATH" != /* ]]; then
  OUT_PATH="$(pwd)/${OUT_PATH}"
fi

cd "$ROOT_DIR"

APP_VERSION="${CUE_APP_VERSION:-}"
if [[ -z "$APP_VERSION" ]]; then
  if [[ -n "$TAG" ]]; then
    APP_VERSION="${TAG#v}"
  else
    APP_VERSION="$(sed -nE 's/^version = "([^"]+)"/\1/p' Cargo.toml | head -n 1)"
  fi
fi
APP_VERSION="${APP_VERSION:-0.1.0}"
if [[ -n "$TAG" ]] && { [[ ! "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$TAG" == *".."* ]]; }; then
  echo "Error: invalid --tag value '$TAG'" >&2
  exit 1
fi
if [[ ! "$APP_VERSION" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$APP_VERSION" == *".."* ]]; then
  echo "Error: invalid APP_VERSION value '$APP_VERSION'" >&2
  exit 1
fi

BUILD_CMD=(cargo build --release -p cue-gpui)
if [[ -n "$TARGET" ]]; then
  BUILD_CMD+=(--target "$TARGET")
  TARGET_DIR="${ROOT_DIR}/target/${TARGET}/release"
else
  TARGET_DIR="${ROOT_DIR}/target/release"
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "==> Building cue-gpui (${TARGET:-host})..."
  "${BUILD_CMD[@]}"
else
  echo "==> Skipping cargo build (--skip-build); using existing binary in ${TARGET_DIR}..."
fi

if [[ -x "${TARGET_DIR}/cue-gpui" ]]; then
  BIN_PATH="${TARGET_DIR}/cue-gpui"
elif [[ -x "${TARGET_DIR}/cue" ]]; then
  BIN_PATH="${TARGET_DIR}/cue"
else
  echo "Error: compiled binary not found in ${TARGET_DIR}" >&2
  exit 1
fi

APP_NAME="Cue"
VOL_NAME="Install Cue"
APP_DIR="${DIST_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
ICON_SRC="${ASSETS_DIR}/AppIcon.icns"
DMG_BG_SRC="${ASSETS_DIR}/dmg-bg.png"
DMG_STYLE_PY="${SCRIPT_DIR}/dmg/dmg_style.py"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$BIN_PATH" "${MACOS_DIR}/Cue"
chmod +x "${MACOS_DIR}/Cue"

if [[ -d "$ASSETS_DIR" ]]; then
  cp -R "$ASSETS_DIR" "${RESOURCES_DIR}/assets"
fi

if [[ -f "$ICON_SRC" ]]; then
  cp "$ICON_SRC" "${RESOURCES_DIR}/AppIcon.icns"
else
  echo "Warning: ${ICON_SRC} not found; Cue.app will not include a custom AppIcon.icns." >&2
fi

if [[ -f "${ROOT_DIR}/LICENSE" ]]; then
  cp "${ROOT_DIR}/LICENSE" "${RESOURCES_DIR}/LICENSE"
fi

cat > "${CONTENTS_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Aere Cue</string>
    <key>CFBundleExecutable</key>
    <string>Cue</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.aere.cue</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Cue</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${APP_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${APP_VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <${LSUI_ELEMENT}/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Aere Cue listens for voice commands when voice mode is active.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Aere Cue uses on-device speech recognition to transcribe your voice commands.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>Aere Cue inspects the active screen to assist with desktop automation.</string>
</dict>
</plist>
PLIST

pick_dev_id() {
  security find-identity -v -p codesigning 2>/dev/null \
    | awk -F'"' '/Developer ID Application:/ { print $2; exit }' || true
}

SIGN_IDENTITY=""
if [[ "$ADHOC" -eq 1 ]]; then
  SIGN_IDENTITY="-"
elif [[ -n "${CUE_SIGN_IDENTITY:-}" ]]; then
  SIGN_IDENTITY="${CUE_SIGN_IDENTITY}"
else
  SIGN_IDENTITY="$(pick_dev_id)"
fi

ENTITLEMENTS_PLIST="${SCRIPT_DIR}/macos_entitlements.plist"
if [[ ! -f "$ENTITLEMENTS_PLIST" ]]; then
  echo "Error: ${ENTITLEMENTS_PLIST} not found; required for hardened runtime microphone access." >&2
  exit 1
fi

if [[ -n "$SIGN_IDENTITY" && "$SIGN_IDENTITY" != "-" ]]; then
  echo "==> Signing Cue.app with Developer ID: ${SIGN_IDENTITY}"
  codesign --force --deep --options runtime --timestamp --entitlements "$ENTITLEMENTS_PLIST" --sign "${SIGN_IDENTITY}" "$APP_DIR"
else
  echo "==> Ad-hoc signing Cue.app"
  codesign --force --deep --entitlements "$ENTITLEMENTS_PLIST" --sign - "$APP_DIR"
fi

echo "==> Verifying Cue.app code signature..."
codesign --verify --strict --deep --verbose=2 "$APP_DIR"

if [[ -n "$TAG" ]]; then
  DMG_NAME="Cue-${TAG}-macos-arm64.dmg"
else
  DMG_NAME="Cue-macos-arm64.dmg"
fi
if [[ -n "$OUT_PATH" ]]; then
  DMG_PATH="$OUT_PATH"
else
  DMG_PATH="${DIST_DIR}/${DMG_NAME}"
fi
DMG_NAME="$(basename "$DMG_PATH")"
mkdir -p "$(dirname "$DMG_PATH")"

# Canonical temp dir: hdiutil -mountpoint wants a real path (not the /var → /private/var symlink).
WORK_DIR="$(cd "$(mktemp -d "${TMPDIR:-/tmp}/cue-dmg.XXXXXX")" && pwd -P)"
MOUNT_DEV=""
MOUNT_DIR=""
VERIFY_DEV=""
VERIFY_DIR=""

detach_image() {
  local dev="$1"
  local attempt
  for attempt in 1 2 3 4 5; do
    if hdiutil detach "$dev" -quiet >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  hdiutil detach "$dev" -force -quiet >/dev/null 2>&1 || true
}

cleanup() {
  if [[ -n "${VERIFY_DEV}" ]]; then
    detach_image "${VERIFY_DEV}"
    VERIFY_DEV=""
  fi
  if [[ -n "${MOUNT_DEV}" ]]; then
    detach_image "${MOUNT_DEV}"
    MOUNT_DEV=""
  fi
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

create_plain_dmg() {
  local plain_stage="${WORK_DIR}/plain-stage"
  rm -rf "$plain_stage"
  mkdir -p "$plain_stage"
  ditto "$APP_DIR" "${plain_stage}/${APP_NAME}.app"
  ln -s /Applications "${plain_stage}/Applications"
  rm -f "$DMG_PATH"
  echo "==> Creating plain DMG ${DMG_PATH}..."
  hdiutil create \
    -volname "$VOL_NAME" \
    -srcfolder "$plain_stage" \
    -ov \
    -format UDZO \
    "$DMG_PATH"
}

# Deterministic styled DMG: no Finder automation, no AppleScript, no autosave race.
#   1. Stage Cue.app, the Applications symlink, .VolumeIcon.icns and .background/dmg-bg.png.
#   2. Build a read-write HFS+ image and mount it read-write at a private mount point
#      (so a user's own "/Volumes/Install Cue" can never collide with the build).
#   3. Write .DS_Store with scripts/dmg/dmg_style.py (background alias created while mounted).
#   4. Hide helper files, detach, compress to UDZO, then re-mount read-only and verify the
#      .DS_Store, background picture, Applications symlink and Cue.app bundle.
create_styled_dmg() {
  local stage_dir="${WORK_DIR}/stage"
  local rw_dmg="${WORK_DIR}/${APP_NAME}-rw.dmg"
  local mount_dir="${WORK_DIR}/mnt"
  local verify_dir="${WORK_DIR}/verify"
  local attach_output

  mkdir -p "${stage_dir}/.background" "${mount_dir}" "${verify_dir}"

  echo "==> Staging ${APP_NAME}.app, Applications symlink, and Warm Paper Scribble backdrop..."
  ditto "$APP_DIR" "${stage_dir}/${APP_NAME}.app"
  ln -s /Applications "${stage_dir}/Applications"
  cp "$DMG_BG_SRC" "${stage_dir}/.background/dmg-bg.png"

  if [[ -f "$ICON_SRC" ]]; then
    cp "$ICON_SRC" "${stage_dir}/.VolumeIcon.icns"
  fi

  echo "==> Creating temporary read-write HFS+ disk image..."
  hdiutil create \
    -srcfolder "$stage_dir" \
    -volname "$VOL_NAME" \
    -fs HFS+ \
    -fsargs "-c c=64,a=16,e=16" \
    -format UDRW \
    -ov \
    "$rw_dmg" >/dev/null

  echo "==> Mounting temporary disk image at a private mount point..."
  attach_output="$(hdiutil attach -readwrite -noverify -noautoopen -nobrowse -mountpoint "$mount_dir" "$rw_dmg")"
  MOUNT_DEV="$(printf '%s\n' "$attach_output" | awk '/^\/dev\// { print $1; exit }')"
  MOUNT_DIR="$mount_dir"
  if [[ -z "$MOUNT_DEV" || ! -d "$MOUNT_DIR" ]]; then
    echo "Warning: failed to attach ${rw_dmg}." >&2
    return 1
  fi

  if [[ -f "$ICON_SRC" ]]; then
    cp "$ICON_SRC" "${MOUNT_DIR}/.VolumeIcon.icns"
    chflags hidden "${MOUNT_DIR}/.VolumeIcon.icns" 2>/dev/null || true
    if command -v SetFile >/dev/null 2>&1; then
      SetFile -c icnC "${MOUNT_DIR}/.VolumeIcon.icns" 2>/dev/null || true
      SetFile -a C "${MOUNT_DIR}" 2>/dev/null || true
    fi
  fi

  echo "==> Writing deterministic Finder layout (.DS_Store)..."
  python3 "$DMG_STYLE_PY" write --volume "$MOUNT_DIR"
  echo "==> Verifying Finder layout metadata before compression..."
  python3 "$DMG_STYLE_PY" verify --volume "$MOUNT_DIR"

  chflags hidden "${MOUNT_DIR}/.background" 2>/dev/null || true
  rm -rf "${MOUNT_DIR}/.fseventsd" "${MOUNT_DIR}/.Trashes" 2>/dev/null || true
  sync

  echo "==> Detaching temporary disk image..."
  detach_image "$MOUNT_DEV"
  MOUNT_DEV=""
  MOUNT_DIR=""

  rm -f "$DMG_PATH"
  echo "==> Compressing styled DMG to ${DMG_PATH}..."
  hdiutil convert "$rw_dmg" \
    -format UDZO \
    -imagekey zlib-level=9 \
    -ov \
    -o "$DMG_PATH" >/dev/null

  echo "==> Verifying styled DMG from a read-only mount..."
  attach_output="$(hdiutil attach -readonly -noverify -noautoopen -nobrowse -mountpoint "$verify_dir" "$DMG_PATH")"
  VERIFY_DEV="$(printf '%s\n' "$attach_output" | awk '/^\/dev\// { print $1; exit }')"
  VERIFY_DIR="$verify_dir"
  if [[ -z "$VERIFY_DEV" || ! -d "$VERIFY_DIR" ]]; then
    echo "Warning: failed to re-mount ${DMG_PATH} for verification." >&2
    return 1
  fi
  python3 "$DMG_STYLE_PY" verify --volume "$VERIFY_DIR"
  detach_image "$VERIFY_DEV"
  VERIFY_DEV=""
  VERIFY_DIR=""
}

if [[ "$PLAIN" -eq 1 ]]; then
  echo "==> Building plain unstyled DMG (--plain)..."
  create_plain_dmg
elif [[ ! -f "$DMG_BG_SRC" ]]; then
  echo "Error: ${DMG_BG_SRC} not found; cannot build the styled DMG (restore the asset or pass --plain)." >&2
  exit 1
elif [[ ! -f "$DMG_STYLE_PY" ]]; then
  echo "Error: ${DMG_STYLE_PY} not found; cannot build the styled DMG (restore it or pass --plain)." >&2
  exit 1
elif ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required to write the DMG's Finder layout. Install the Xcode Command Line Tools or pass --plain." >&2
  exit 1
else
  if ! create_styled_dmg; then
    echo "Error: styled DMG creation failed; refusing to silently fall back to a plain image (pass --plain to build one intentionally)." >&2
    exit 1
  fi
fi

echo "==> Verifying DMG integrity..."
hdiutil verify "$DMG_PATH"

NOTARIZED=0
if [[ -n "$SIGN_IDENTITY" && "$SIGN_IDENTITY" != "-" ]]; then
  echo "==> Signing DMG with Developer ID..."
  codesign --force --timestamp --sign "${SIGN_IDENTITY}" "$DMG_PATH"
  codesign --verify --verbose=2 "$DMG_PATH"

  NOTARY_ARGS=()
  NOTARY_MODE=""

  if [[ -n "${CUE_NOTARY_PROFILE:-}" ]]; then
    NOTARY_MODE="keychain profile (${CUE_NOTARY_PROFILE})"
    NOTARY_ARGS=(--keychain-profile "${CUE_NOTARY_PROFILE}")
  elif [[ -n "${CUE_NOTARY_KEY_PATH:-}" && -n "${CUE_NOTARY_KEY_ID:-}" && -n "${CUE_NOTARY_ISSUER_ID:-}" ]]; then
    if [[ ! -f "${CUE_NOTARY_KEY_PATH}" ]]; then
      echo "Error: CUE_NOTARY_KEY_PATH does not exist: ${CUE_NOTARY_KEY_PATH}" >&2
      exit 1
    fi
    NOTARY_MODE="App Store Connect API key (${CUE_NOTARY_KEY_ID})"
    NOTARY_ARGS=(--key "${CUE_NOTARY_KEY_PATH}" --key-id "${CUE_NOTARY_KEY_ID}" --issuer "${CUE_NOTARY_ISSUER_ID}")
  elif [[ -n "${CUE_SIGN_APPLE_ID:-}" && -n "${CUE_SIGN_TEAM_ID:-}" && -n "${CUE_SIGN_APP_PASSWORD:-}" ]]; then
    NOTARY_MODE="Apple ID (${CUE_SIGN_APPLE_ID})"
    NOTARY_ARGS=(--apple-id "${CUE_SIGN_APPLE_ID}" --team-id "${CUE_SIGN_TEAM_ID}" --password "${CUE_SIGN_APP_PASSWORD}")
  elif xcrun notarytool history --keychain-profile "aere-notary" >/dev/null 2>&1; then
    NOTARY_MODE="keychain profile (aere-notary)"
    NOTARY_ARGS=(--keychain-profile "aere-notary")
  fi

  if [[ ${#NOTARY_ARGS[@]} -gt 0 ]]; then
    echo "==> Notarizing ${DMG_NAME} using ${NOTARY_MODE}..."
    xcrun notarytool submit "$DMG_PATH" "${NOTARY_ARGS[@]}" --wait

    echo "==> Stapling notarization ticket..."
    xcrun stapler staple "$DMG_PATH"
    xcrun stapler staple "$APP_DIR" >/dev/null 2>&1 || true

    echo "==> Verifying Gatekeeper assessment..."
    spctl --assess --type execute --verbose "$APP_DIR"
    NOTARIZED=1
  else
    echo "==> Skipping Apple notarization (no notary credentials configured)."
    echo "    To enable automatic notarization on this Mac, run once:"
    echo '    xcrun notarytool store-credentials "aere-notary" --apple-id <your-apple-id> --team-id UK7W47N4TX'
    if [[ "$REQUIRE_NOTARIZE" -eq 1 ]]; then
      echo "Error: --require-notarize was specified, but no notarization credentials are configured." >&2
      exit 1
    fi
  fi
else
  if [[ "$REQUIRE_NOTARIZE" -eq 1 ]]; then
    echo "Error: --require-notarize requires a Developer ID Application signing identity (cannot notarize ad-hoc builds)." >&2
    exit 1
  fi
fi

echo "==> Packaged macOS artifacts:"
echo "    App:       ${APP_DIR}"
echo "    DMG:       ${DMG_PATH}"
echo "    Signed:    ${SIGN_IDENTITY:-ad-hoc}"
echo "    Notarized: $([[ "$NOTARIZED" -eq 1 ]] && echo "yes" || echo "no")"
