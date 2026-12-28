#!/usr/bin/env python3
"""Deterministic Finder styling for the Aere Cue macOS disk image.

Writes (and verifies) the `.DS_Store` that gives the mounted volume its
660 × 400 pt scribble window:

    window bounds  660 × 428 pt  (660 × 400 content + 28 pt title bar)
    background     .background/dmg-bg.png  (1320 × 800 px @ 144 DPI = @2x)
    Cue.app        icon centre (185, 225), 112 pt icon, 13 pt label
    Applications   icon centre (475, 225), 112 pt icon, 13 pt label
    view           icon view, not arranged, no toolbar/sidebar/status bar

Unlike the old AppleScript/Finder approach this never talks to Finder, so it
works headless (CI) and cannot be clobbered by Finder's asynchronous window
autosave. The background alias is created with `mac_alias` while the
read-write image is mounted; Finder resolves it by volume name + relative
path once the compressed DMG is opened on any Mac.

Usage:
    dmg_style.py write  --volume /path/to/mounted/rw/image
    dmg_style.py verify --volume /path/to/mounted/image
    dmg_style.py --help

Pure Python 3.9+ (macOS). Third-party helpers (`ds_store` 1.3.4 and
`mac_alias` 2.2.4, both MIT) are vendored under scripts/dmg/vendor/.
"""

import argparse
import os
import plistlib
import struct
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENDOR_DIR = os.path.join(SCRIPT_DIR, "vendor")
if VENDOR_DIR not in sys.path:
    sys.path.insert(0, VENDOR_DIR)

from ds_store import DSStore  # noqa: E402  (vendored)
from mac_alias import Alias  # noqa: E402  (vendored)

# ---------------------------------------------------------------------------
# Cue DMG layout — keep in sync with scripts/package_macos.sh and
# scripts/dmg/background.html (the backdrop's arrow sits between these icon centres).
# ---------------------------------------------------------------------------
DEFAULT_VOLUME_NAME = "Install Cue"
DEFAULT_BACKGROUND = ".background/dmg-bg.png"
DEFAULT_WINDOW_BOUNDS = (140, 569, 660, 428)  # Cocoa {{x, y}, {w, h}} in points
DEFAULT_ICON_SIZE = 112.0
DEFAULT_TEXT_SIZE = 13.0
DEFAULT_ITEMS = (("Cue.app", 185, 225), ("Applications", 475, 225))

EXPECTED_BACKGROUND_PIXELS = (1320, 800)  # 660 × 400 pt @2x
EXPECTED_BACKGROUND_DPI = 144.0  # 2 px per point, so Finder lays it out as 660 × 400 pt
EXPECTED_APPS_SYMLINK_TARGET = "/Applications"


def format_window_bounds(bounds):
    x, y, w, h = bounds
    return "{{%d, %d}, {%d, %d}}" % (x, y, w, h)


def parse_item(text):
    """Parse 'NAME=X,Y' into (name, x, y)."""
    try:
        name, coords = text.rsplit("=", 1)
        xs, ys = coords.split(",", 1)
        return name.strip(), int(xs), int(ys)
    except Exception:
        raise argparse.ArgumentTypeError("expected NAME=X,Y (for example Cue.app=185,225), got %r" % text)


def parse_bounds(text):
    """Parse 'X,Y,W,H' into a 4-tuple of ints."""
    try:
        parts = tuple(int(p) for p in text.split(","))
        if len(parts) != 4:
            raise ValueError
        return parts
    except Exception:
        raise argparse.ArgumentTypeError("expected X,Y,W,H (for example 140,569,660,428), got %r" % text)


def read_png_info(path):
    """Return (width, height, dpi_x, dpi_y) from a PNG's IHDR + pHYs chunks (dpi None if absent)."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG file" % path)
    width = height = None
    dpi_x = dpi_y = None
    offset = 8
    while offset + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        payload = data[offset + 8:offset + 8 + length]
        if kind == b"IHDR" and length >= 8:
            width, height = struct.unpack(">II", payload[:8])
        elif kind == b"pHYs" and length >= 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", payload[:9])
            if unit == 1:  # pixels per metre
                dpi_x = ppu_x * 0.0254
                dpi_y = ppu_y * 0.0254
        elif kind == b"IEND":
            break
        offset += 12 + length
    if width is None or height is None:
        raise ValueError("%s has no PNG IHDR" % path)
    return width, height, dpi_x, dpi_y


def volume_name_of(mount_dir):
    """Ask Disk Arbitration for the on-disk volume name of a mounted directory."""
    try:
        out = subprocess.check_output(
            ["diskutil", "info", "-plist", os.path.abspath(mount_dir)],
            stderr=subprocess.DEVNULL,
        )
        info = plistlib.loads(out)
        return info.get("VolumeName")
    except Exception:
        return None


def check_background_file(path):
    """Validate the curated background PNG (pixels + DPI). Returns (w, h, dpi_x, dpi_y)."""
    width, height, dpi_x, dpi_y = read_png_info(path)
    if (width, height) != EXPECTED_BACKGROUND_PIXELS:
        raise ValueError(
            "background %s is %d×%d px, expected %d×%d px (660×400 pt @2x)"
            % ((path, width, height) + EXPECTED_BACKGROUND_PIXELS)
        )
    if dpi_x is None or dpi_y is None:
        raise ValueError(
            "background %s has no pHYs DPI chunk; re-render it with scripts/dmg/render_background.sh "
            "(needs 144 DPI so Finder draws it as 660×400 pt)" % path
        )
    if abs(dpi_x - EXPECTED_BACKGROUND_DPI) > 0.5 or abs(dpi_y - EXPECTED_BACKGROUND_DPI) > 0.5:
        raise ValueError(
            "background %s is %.2f×%.2f DPI, expected %.0f×%.0f DPI (re-render with scripts/dmg/render_background.sh)"
            % (path, dpi_x, dpi_y, EXPECTED_BACKGROUND_DPI, EXPECTED_BACKGROUND_DPI)
        )
    return width, height, dpi_x, dpi_y


def finder_bwsp(bounds):
    """Finder window state (matches what Finder itself writes on macOS 13–27)."""
    return {
        "ContainerShowSidebar": False,
        "ShowSidebar": False,
        "ShowStatusBar": False,
        "ShowTabView": False,
        "ShowToolbar": False,
        "WindowBounds": format_window_bounds(bounds),
    }


def finder_icvp(alias_bytes, icon_size, text_size):
    """Icon-view options: custom picture background, free icon placement, chosen icon/text size."""
    return {
        "arrangeBy": "none",
        "backgroundColorBlue": 1.0,
        "backgroundColorGreen": 1.0,
        "backgroundColorRed": 1.0,
        "backgroundImageAlias": alias_bytes,
        "backgroundType": 2,
        "gridOffsetX": 0.0,
        "gridOffsetY": 0.0,
        "gridSpacing": 100.0,
        "iconSize": float(icon_size),
        "labelOnBottom": True,
        "scrollPositionX": 0.0,
        "scrollPositionY": 0.0,
        "showIconPreview": True,
        "showItemInfo": False,
        "textSize": float(text_size),
        "viewOptionsVersion": 1,
    }


def build_options(args):
    items = tuple(args.item) if args.item else DEFAULT_ITEMS
    return {
        "background": args.background,
        "bounds": args.window_bounds,
        "icon_size": args.icon_size,
        "text_size": args.text_size,
        "items": items,
        "volume_name": args.volume_name,
    }


def cmd_write(args):
    opts = build_options(args)
    volume = os.path.abspath(args.volume)
    if not os.path.isdir(volume):
        raise SystemExit("error: volume root does not exist: %s" % volume)

    actual_volume_name = volume_name_of(volume)
    if actual_volume_name != opts["volume_name"]:
        raise SystemExit(
            "error: %s is on volume %r, expected %r — the background alias is resolved by "
            "volume name, so mount the image with the right name (hdiutil create -volname ...)"
            % (volume, actual_volume_name, opts["volume_name"])
        )

    bg_path = os.path.join(volume, opts["background"].lstrip("/"))
    if not os.path.isfile(bg_path):
        raise SystemExit("error: background picture not found in image: %s" % bg_path)
    check_background_file(bg_path)

    for name, _x, _y in opts["items"]:
        if not os.path.lexists(os.path.join(volume, name)):
            raise SystemExit("error: item %r not found in image root %s" % (name, volume))

    alias = Alias.for_file(bg_path)
    alias_bytes = alias.to_bytes()
    if not alias_bytes:
        raise SystemExit("error: mac_alias produced an empty alias for %s" % bg_path)
    # Sanity-check that the alias round-trips before we bake it into .DS_Store.
    decoded = Alias.from_bytes(alias_bytes)
    if decoded.volume is None or decoded.volume.name != opts["volume_name"]:
        raise SystemExit("error: generated alias does not reference volume %r" % opts["volume_name"])

    ds_path = os.path.join(volume, ".DS_Store")
    with DSStore.open(ds_path, "w+") as store:
        store["."]["vSrn"] = ("long", 1)
        store["."]["bwsp"] = finder_bwsp(opts["bounds"])
        store["."]["icvp"] = finder_icvp(alias_bytes, opts["icon_size"], opts["text_size"])
        for name, x, y in opts["items"]:
            store[name]["Iloc"] = (x, y)

    print("==> Wrote %s (%d bytes)" % (ds_path, os.path.getsize(ds_path)))
    print("    WindowBounds %s · icon view " % format_window_bounds(opts["bounds"]))
    print("    background %s · %d-byte alias → volume %r"
          % (opts["background"], len(alias_bytes), opts["volume_name"]))
    print("    icon size %g pt · text size %g pt · items: %s"
          % (opts["icon_size"], opts["text_size"],
             ", ".join("%s=(%d, %d)" % item for item in opts["items"])))


def cmd_verify(args):
    opts = build_options(args)
    volume = os.path.abspath(args.volume)
    problems = []

    def check(condition, message):
        if not condition:
            problems.append(message)

    ds_path = os.path.join(volume, ".DS_Store")
    if not os.path.isfile(ds_path):
        raise SystemExit("FAIL: %s does not exist" % ds_path)

    records = {}
    with DSStore.open(ds_path, "r") as store:
        for entry in store:
            records[(entry.filename, entry.code.decode("latin1"))] = entry.value

    expected_bwsp = finder_bwsp(opts["bounds"])
    bwsp = records.get((".", "bwsp"))
    check(isinstance(bwsp, dict), "missing . bwsp record")
    if isinstance(bwsp, dict):
        for key, want in expected_bwsp.items():
            check(bwsp.get(key) == want, "bwsp[%s] = %r, expected %r" % (key, bwsp.get(key), want))

    icvp = records.get((".", "icvp"))
    check(isinstance(icvp, dict), "missing . icvp record")
    alias_info = ""
    if isinstance(icvp, dict):
        check(icvp.get("backgroundType") == 2,
              "icvp[backgroundType] = %r, expected 2 (picture)" % (icvp.get("backgroundType"),))
        check(icvp.get("arrangeBy") == "none", "icvp[arrangeBy] = %r, expected 'none'" % (icvp.get("arrangeBy"),))
        check(icvp.get("iconSize") == float(opts["icon_size"]),
              "icvp[iconSize] = %r, expected %r" % (icvp.get("iconSize"), float(opts["icon_size"])))
        check(icvp.get("textSize") == float(opts["text_size"]),
              "icvp[textSize] = %r, expected %r" % (icvp.get("textSize"), float(opts["text_size"])))
        check(icvp.get("labelOnBottom") is True, "icvp[labelOnBottom] is not True")
        check(icvp.get("showIconPreview") is True, "icvp[showIconPreview] is not True")
        check(icvp.get("viewOptionsVersion") == 1, "icvp[viewOptionsVersion] != 1")
        alias_bytes = icvp.get("backgroundImageAlias")
        check(isinstance(alias_bytes, (bytes, bytearray)) and len(alias_bytes) > 0,
              "icvp[backgroundImageAlias] is missing or empty")
        if isinstance(alias_bytes, (bytes, bytearray)) and alias_bytes:
            try:
                alias = Alias.from_bytes(bytes(alias_bytes))
                bg_name = os.path.basename(opts["background"])
                target_name = getattr(alias.target, "filename", None)
                posix_rel = getattr(alias.target, "posix_path", None)
                vol_name = getattr(alias.volume, "name", None)
                check(target_name == bg_name, "alias target filename %r, expected %r" % (target_name, bg_name))
                if posix_rel:
                    check(posix_rel.lstrip("/").replace(":", "/") == opts["background"].lstrip("/").replace(":", "/"),
                          "alias target path %r, expected %r" % (posix_rel, opts["background"]))
                check(vol_name == opts["volume_name"],
                      "alias volume name %r, expected %r" % (vol_name, opts["volume_name"]))
                alias_info = "%d-byte alias → %s:%s" % (len(alias_bytes), vol_name, posix_rel or target_name)
            except Exception as exc:  # pragma: no cover - defensive
                problems.append("backgroundImageAlias could not be decoded: %s" % exc)

    expected_iloc = {name: (x, y) for name, x, y in opts["items"]}
    for name, coords in expected_iloc.items():
        got = records.get((name, "Iloc"))
        check(got == coords, "Iloc[%s] = %r, expected %r" % (name, got, coords))
        check(os.path.lexists(os.path.join(volume, name)), "item %r missing from image root" % name)
    unexpected = sorted(
        "%s=%r" % (name, value)
        for (name, code), value in records.items()
        if code == "Iloc" and name not in expected_iloc
    )
    if unexpected:
        print("note: extra Iloc records: %s" % ", ".join(unexpected))

    # Filesystem payload checks: background picture, Applications symlink, Cue.app bundle.
    bg_path = os.path.join(volume, opts["background"].lstrip("/"))
    check(os.path.isfile(bg_path), "background picture missing: %s" % bg_path)
    bg_info = ""
    if os.path.isfile(bg_path):
        try:
            w, h, dx, dy = check_background_file(bg_path)
            bg_info = "%d×%d px @ %.0f DPI (660×400 pt @2x)" % (w, h, dx)
        except ValueError as exc:
            problems.append(str(exc))
    apps_path = os.path.join(volume, "Applications")
    check(os.path.islink(apps_path) and os.readlink(apps_path) == EXPECTED_APPS_SYMLINK_TARGET,
          "Applications must be a symlink to %s (got %r)"
          % (EXPECTED_APPS_SYMLINK_TARGET, os.readlink(apps_path) if os.path.islink(apps_path) else None))
    app_path = os.path.join(volume, "Cue.app")
    check(os.path.isdir(os.path.join(app_path, "Contents", "MacOS")),
          "Cue.app bundle is missing or incomplete at %s" % app_path)

    if problems:
        print("FAIL: %d problem(s) in %s" % (len(problems), ds_path), file=sys.stderr)
        for problem in problems:
            print("  - %s" % problem, file=sys.stderr)
        raise SystemExit(1)

    print("==> Verified styled DMG: %s" % ds_path)
    print("    WindowBounds %s · icon view · backgroundType 2" % format_window_bounds(opts["bounds"]))
    if alias_info:
        print("    %s" % alias_info)
    for name, x, y in opts["items"]:
        print("    %s icon centre (%d, %d)" % (name, x, y))
    if bg_info:
        print("    background %s · %s" % (opts["background"], bg_info))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Deterministically write/verify the Finder-styled .DS_Store for the Aere Cue macOS DMG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--volume", required=True, help="root of the mounted disk image")
        p.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME,
                       help="expected on-disk volume name (default: %(default)r)")
        p.add_argument("--background", default=DEFAULT_BACKGROUND,
                       help="background picture path inside the image (default: %(default)s)")
        p.add_argument("--window-bounds", type=parse_bounds, default=DEFAULT_WINDOW_BOUNDS,
                       help="Finder WindowBounds as Cocoa X,Y,W,H in points (default: 140,569,660,428)")
        p.add_argument("--icon-size", type=float, default=DEFAULT_ICON_SIZE, help="icon size in points (default: 112)")
        p.add_argument("--text-size", type=float, default=DEFAULT_TEXT_SIZE, help="label text size in points (default: 13)")
        p.add_argument("--item", type=parse_item, action="append", metavar="NAME=X,Y",
                       help="icon name and centre in the 660×400 pt canvas; repeatable "
                            "(default: Cue.app=185,225 and Applications=475,225)")

    w = sub.add_parser("write", help="write .DS_Store into a mounted read-write image")
    common(w)
    w.set_defaults(func=cmd_write)

    v = sub.add_parser("verify", help="verify .DS_Store + payload of a mounted image")
    common(v)
    v.set_defaults(func=cmd_verify)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
