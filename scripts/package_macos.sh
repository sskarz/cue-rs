#!/usr/bin/env bash
set -euo pipefail

# Package Aere Cue (cue-gpui) as a macOS .app bundle and .dmg disk image.
#
# Usage:
#   scripts/package_macos.sh [--tag v0.6.0-alpha.1] [--target aarch64-apple-darwin] [--lsui-element true|false]
#
# Optional signing & notarization environment variables:
#   CUE_SIGN_IDENTITY     Developer ID Application identity (ad-hoc if unset)
#   CUE_SIGN_APPLE_ID     Apple ID email for notarytool
#   CUE_SIGN_TEAM_ID      Apple Developer Team ID for notarytool
#   CUE_SIGN_APP_PASSWORD App-specific password for notarytool

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"

TAG="${CUE_VERSION_TAG:-}"
TARGET="${CUE_TARGET:-}"
LSUI_ELEMENT="${CUE_LSUI_ELEMENT:-true}"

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
    -h|--help)
      sed -n '3,14p' "$0"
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

APP_DIR="${DIST_DIR}/Cue.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$BIN_PATH" "${MACOS_DIR}/Cue"
chmod +x "${MACOS_DIR}/Cue"

if [[ -d "${ROOT_DIR}/assets" ]]; then
  cp -R "${ROOT_DIR}/assets" "${RESOURCES_DIR}/assets"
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
    <key>NSScreenCaptureUsageDescription</key>
    <string>Aere Cue inspects the active screen to assist with desktop automation.</string>
</dict>
</plist>
PLIST

if [[ -n "${CUE_SIGN_IDENTITY:-}" ]]; then
  echo "==> Signing Cue.app with Developer ID: ${CUE_SIGN_IDENTITY}"
  codesign --force --deep --options runtime --timestamp --sign "${CUE_SIGN_IDENTITY}" "$APP_DIR"
else
  echo "==> Ad-hoc signing Cue.app (CUE_SIGN_IDENTITY not set)"
  codesign --force --deep --sign - "$APP_DIR"
fi

if [[ -n "$TAG" ]]; then
  DMG_NAME="Cue-${TAG}-macos-arm64.dmg"
else
  DMG_NAME="Cue-macos-arm64.dmg"
fi
DMG_PATH="${DIST_DIR}/${DMG_NAME}"

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cue-dmg.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

cp -R "$APP_DIR" "${STAGING_DIR}/Cue.app"
ln -s /Applications "${STAGING_DIR}/Applications"

rm -f "$DMG_PATH"
echo "==> Creating ${DMG_PATH}..."
hdiutil create \
  -volname "Aere Cue" \
  -srcfolder "$STAGING_DIR" \
  -ov \
  -format UDZO \
  "$DMG_PATH"

if [[ -n "${CUE_SIGN_IDENTITY:-}" ]]; then
  echo "==> Signing DMG with Developer ID..."
  codesign --force --timestamp --sign "${CUE_SIGN_IDENTITY}" "$DMG_PATH"

  if [[ -n "${CUE_SIGN_APPLE_ID:-}" && -n "${CUE_SIGN_TEAM_ID:-}" && -n "${CUE_SIGN_APP_PASSWORD:-}" ]]; then
    echo "==> Notarizing and stapling ${DMG_NAME}..."
    xcrun notarytool submit "$DMG_PATH" \
      --apple-id "$CUE_SIGN_APPLE_ID" \
      --team-id "$CUE_SIGN_TEAM_ID" \
      --password "$CUE_SIGN_APP_PASSWORD" \
      --wait
    xcrun stapler staple "$DMG_PATH"
  fi
fi

echo "==> Packaged macOS artifacts:"
echo "    App: ${APP_DIR}"
echo "    DMG: ${DMG_PATH}"
