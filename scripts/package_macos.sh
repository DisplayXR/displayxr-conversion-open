#!/bin/bash
# Copyright 2026, The DisplayXR Project
# SPDX-License-Identifier: BSL-1.0
#
# Package a `cmake --install` tree as a system-wide macOS installer (Apple silicon):
#   package_macos.sh <dist-dir> <version> <out-dir>
# Output: <out-dir>/DisplayXROpenConversion-<version>.pkg
#
# The macOS twin of package_deb.sh. Build the tree as Release, arm64, deployment target 14.0
# (what the pinned ONNX Runtime needs; the minimum macOS is read back from the binary):
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENCONV_BUILD_TESTS=OFF \
#     -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
#   cmake --build build && cmake --install build --prefix dist
#
# --- Installed layout ------------------------------------------------------------------
#   /Library/Application Support/DisplayXR/DisplayProcessors/200-open-conversion-conversion-provider.json
#       the discovery manifest, in the runtime's system manifest root on macOS (the
#       -conversion-provider.json suffix routes it to the conversion loader; the display-
#       processor and input loaders never read it)
#   /Library/Application Support/DisplayXR/lib/displayxr/plugins/open-conversion/
#       the dist tree (DisplayXR-OpenConversion.dylib, libonnxruntime.dylib, *.models.json,
#       the SHARP licence text, licenses/) + uninstall.sh
# The payload goes in its own subdirectory for the same reason as on Linux: the provider
# resolves everything from its own directory and loads EVERY *.models.json next to it as one of
# its packs. Everything is root-owned and nothing is group/world-writable, under the prefix the
# runtime's provenance check classifies as platform-trusted.
#
# --- Model weights: none in the package -------------------------------------------------
# The runtime's model store downloads them on first use, per user, in the process that hosts
# the provider (displayxr-conversion-host, started by the service as the logged-in user).
#
# --- Install scripts ---------------------------------------------------------------------
# preinstall: the runtime floor (OPENCONV_MIN_RUNTIME_VERSION in CMakeLists.txt, the .deb's
# Depends floor), the Leia SR plug-in's policy: refuse only an installed runtime below it.
# postinstall: restart a RUNNING displayxr-service (never start one, always exit 0), because the
# service's manifest watch polls the per-user directory only and would not see this manifest.
#
# --- Signing -------------------------------------------------------------------------------
# scripts/macos_sign_notarize.sh (a verbatim copy of the runtime's): sign-tree on the payload
# (Developer ID + hardened runtime + timestamp when DXR_MACOS_APP_IDENTITY is set, else ad-hoc),
# then finalize-pkg (productsign + notarize + staple, each only when its credentials are set).
# Unset = an unsigned .pkg, which is what a PR check builds.
set -euo pipefail

[ "$#" -eq 3 ] || { echo "usage: $0 <dist-dir> <version> <out-dir>" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$(cd "$1" && pwd)"; VERSION="${2#v}"; OUT="$3"
SIGN="$ROOT/scripts/macos_sign_notarize.sh"
PKG_ID=com.displayxr.conversion.open
PREFIX="/Library/Application Support/DisplayXR"
DEST="$PREFIX/lib/displayxr/plugins/open-conversion"
MANIFEST_NAME=200-open-conversion-conversion-provider.json
DYLIB_NAME=DisplayXR-OpenConversion.dylib

die() { echo "error: $*" >&2; exit 1; }
case "$VERSION" in [0-9]*) : ;; *) die "version '$VERSION' does not start with a digit" ;; esac

MIN_RUNTIME_VERSION="$(sed -nE 's/^set\(OPENCONV_MIN_RUNTIME_VERSION[[:space:]]+"([^"]+)".*/\1/p' "$ROOT/CMakeLists.txt")"
[[ "$MIN_RUNTIME_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
	die "OPENCONV_MIN_RUNTIME_VERSION not found (or not X.Y.Z) in CMakeLists.txt"

[ -f "$DIST/$DYLIB_NAME" ] || die "$DIST/$DYLIB_NAME not found (run cmake --install first)"
[ -f "$DIST/libonnxruntime.dylib" ] || die "$DIST/libonnxruntime.dylib not found"
[ -f "$DIST/dxr-open-default.models.json" ] || die "the default pack is not in $DIST"

# Extended attributes (com.apple.provenance, quarantine) become AppleDouble `._*` entries in
# the payload. COPYFILE_DISABLE stops tar/cpio-style copies from writing them, and ditto stages
# without them; a host whose shell sets an xattr that cannot be removed is handled after
# pkgbuild below.
export COPYFILE_DISABLE=1
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PAYLOAD="$WORK/payload"
P_DEST="$PAYLOAD$DEST"
mkdir -p "$P_DEST" "$PAYLOAD$PREFIX/DisplayProcessors"
ditto --norsrc --noextattr --noacl "$DIST" "$P_DEST"
install -m 0755 "$ROOT/scripts/macos/uninstall.sh" "$P_DEST/uninstall.sh"
# Files 0644 (uninstall.sh 0755), directories 0755: nothing group/world-writable may ship.
find "$PAYLOAD" -type d -exec chmod 0755 {} +
find "$PAYLOAD" -type f ! -name uninstall.sh -exec chmod 0644 {} +

# --- Guards on the Mach-O files ---------------------------------------------------------
P_DYLIB="$P_DEST/$DYLIB_NAME"
for f in "$P_DEST"/*.dylib; do
	[ "$(lipo -archs "$f")" = arm64 ] || die "$(basename "$f") is not arm64-only: $(lipo -archs "$f")"
done
EXPORTS="$(nm -gU "$P_DYLIB" | awk '$2 == "T" { print $3 }')"
[ "$EXPORTS" = "_xrtConversionPluginNegotiate" ] ||
	die "$DYLIB_NAME must export exactly _xrtConversionPluginNegotiate, exports: $EXPORTS"
! otool -L "$P_DYLIB" | grep -q onnxruntime ||
	die "$DYLIB_NAME links ONNX Runtime at load time; it must load it by absolute path"
# Every load path and rpath must resolve on a Mac without Homebrew or this build box.
for f in "$P_DEST"/*.dylib; do
	bad="$(otool -L "$f" | tail -n +2 | awk '{print $1}' |
		grep -E '^(/opt/homebrew|/usr/local|/tmp|/private|/Users)/' || true)"
	bad_rpath="$(otool -l "$f" | awk '/LC_RPATH/{r=1} r && $1=="path"{print $2; r=0}' |
		grep -vE '^@(loader|executable)_path' || true)"
	[ -z "$bad$bad_rpath" ] || die "$(basename "$f") references build-box paths: $bad $bad_rpath"
done
# The minimum macOS is what the binaries were built for, never a guess: the highest of them.
MIN_MACOS="$(for f in "$P_DEST"/*.dylib; do
	otool -l "$f" | awk '/LC_BUILD_VERSION/{b=1} b && $1=="minos"{print $2; exit}'
done | sort -V | tail -1)"
[ -n "$MIN_MACOS" ] || die "cannot read the minimum macOS (LC_BUILD_VERSION) of the dylibs"

# --- The discovery manifest --------------------------------------------------------------
packs=""
for p in "$P_DEST"/*.models.json; do
	[ -e "$p" ] || continue
	packs="${packs:+$packs, }\"$DEST/$(basename "$p")\""
done
MANIFEST="$PAYLOAD$PREFIX/DisplayProcessors/$MANIFEST_NAME"
cat >"$MANIFEST" <<JSON
{
    "file_format_version": "1.0",
    "plugin": {
        "id":           "open-conversion",
        "display_name": "DXR Open Conversion",
        "vendor":       "DisplayXR",
        "version":      "$VERSION",
        "binary_path":  "$DEST/$DYLIB_NAME",
        "probe_order":  200,
        "packs": [ $packs ]
    }
}
JSON
chmod 0644 "$MANIFEST"
python3 -I -c 'import json,sys; json.load(open(sys.argv[1]))' "$MANIFEST" || die "the manifest is not valid JSON"

echo "=== DXR Open Conversion .pkg ==="
echo "  version:        $VERSION"
echo "  runtime floor:  $MIN_RUNTIME_VERSION (OPENCONV_MIN_RUNTIME_VERSION)"
echo "  minimum macOS:  $MIN_MACOS"
"$SIGN" status | sed 's/^/  /'

# --- Sign every Mach-O (LAST thing that touches them) ------------------------------------
"$SIGN" sign-tree "$P_DEST"

# --- Component + product -----------------------------------------------------------------
mkdir -p "$WORK/scripts" "$WORK/component"
sed -e "s#@MIN_RUNTIME_VERSION@#$MIN_RUNTIME_VERSION#g" "$ROOT/scripts/macos/preinstall" >"$WORK/scripts/preinstall"
install -m 0644 "$ROOT/scripts/macos/postinstall" "$WORK/scripts/postinstall"
chmod 0755 "$WORK/scripts/preinstall" "$WORK/scripts/postinstall"

COMPONENT="$WORK/component/open-conversion.pkg"
pkgbuild --root "$PAYLOAD" --scripts "$WORK/scripts" --identifier "$PKG_ID" --version "$VERSION" \
	--install-location / --ownership recommended "$COMPONENT"

# On a host where every file carries an xattr that cannot be removed (com.apple.provenance, set
# for files written by sandboxed / agent shells), pkgbuild archives an AppleDouble `._<name>`
# next to EVERY payload path, which Installer would lay down as real files. Then rebuild the
# component's Payload (cpio odc, root-owned) and Bom (0/0) from the staged tree, keeping
# pkgbuild's PackageInfo and scripts (the Leia SR plug-in's .pkg does the same). CI runners and
# ordinary terminals never take this path.
if pkgutil --payload-files "$COMPONENT" | grep -q '/\._'; then
	echo "  pkgbuild archived AppleDouble ._ entries (unremovable xattrs): repacking Payload + Bom"
	C="$WORK/expanded"
	pkgutil --expand "$COMPONENT" "$C"
	mkbom "$PAYLOAD" "$WORK/raw.bom"
	lsbom "$WORK/raw.bom" | awk -F'\t' 'BEGIN{OFS="\t"} {$3="0/0"; print}' >"$WORK/bom.txt"
	rm -f "$C/Bom" "$WORK/raw.bom"
	mkbom -i "$WORK/bom.txt" "$C/Bom"
	(cd "$PAYLOAD" && find . | LC_ALL=C sort | cpio -o --quiet --format odc -R 0:0 | gzip -9) >"$C/Payload"
	nfiles="$(lsbom "$C/Bom" | wc -l | tr -d ' ')"
	perl -pi -e "s/numberOfFiles=\"\\d+\"/numberOfFiles=\"$nfiles\"/" "$C/PackageInfo"
	rm -f "$COMPONENT"
	pkgutil --flatten "$C" "$COMPONENT"
fi

# Apple silicon only, and no older macOS than the binaries need.
productbuild --synthesize --package "$COMPONENT" "$WORK/Distribution.xml"
perl -0pi -e 's|(<installer-gui-script[^>]*>)|$1\n    <title>DXR Open Conversion</title>|' "$WORK/Distribution.xml"
# (synthesize writes hostArchitectures from the payload's slices; pin it to arm64)
if grep -q 'hostArchitectures=' "$WORK/Distribution.xml"; then
	perl -0pi -e 's|hostArchitectures="[^"]*"|hostArchitectures="arm64"|' "$WORK/Distribution.xml"
else
	perl -0pi -e 's|<options |<options hostArchitectures="arm64" |' "$WORK/Distribution.xml"
fi
perl -0pi -e "s|(</installer-gui-script>)|    <allowed-os-versions><os-version min=\"$MIN_MACOS\"/></allowed-os-versions>\n\$1|" "$WORK/Distribution.xml"
for want in '<title>DXR Open Conversion</title>' 'hostArchitectures="arm64"' "<os-version min=\"$MIN_MACOS\"/>"; do
	grep -qF "$want" "$WORK/Distribution.xml" || die "Distribution.xml: '$want' not inserted"
done

mkdir -p "$OUT"
OUT_PKG="$(cd "$OUT" && pwd)/DisplayXROpenConversion-$VERSION.pkg"
rm -f "$OUT_PKG"
productbuild --distribution "$WORK/Distribution.xml" --package-path "$WORK/component" "$OUT_PKG"

# --- Verify what we built (no install) ----------------------------------------------------
if pkgutil --payload-files "$OUT_PKG" | grep -q '/\._'; then die "AppleDouble ._ entries in the payload"; fi
for f in "DisplayProcessors/$MANIFEST_NAME" "lib/displayxr/plugins/open-conversion/$DYLIB_NAME" \
	lib/displayxr/plugins/open-conversion/libonnxruntime.dylib \
	lib/displayxr/plugins/open-conversion/dxr-open-default.models.json \
	lib/displayxr/plugins/open-conversion/uninstall.sh lib/displayxr/plugins/open-conversion/licenses/LICENSE; do
	pkgutil --payload-files "$OUT_PKG" | grep -qxF "./${PREFIX#/}/$f" || die "payload lacks $f"
done

# Sign the product, notarize, staple: each only when its credentials are set.
"$SIGN" finalize-pkg "$OUT_PKG"

echo "==> $OUT_PKG"
ls -l "$OUT_PKG"
echo "    --- payload ---"
pkgutil --payload-files "$OUT_PKG" | sed 's/^/    /'
