#!/bin/bash
# Copyright 2026, The DisplayXR Project
# SPDX-License-Identifier: BSL-1.0
#
# Remove DXR Open Conversion (installed by DisplayXROpenConversion-<version>.pkg):
#   sudo "/Library/Application Support/DisplayXR/lib/displayxr/plugins/open-conversion/uninstall.sh"
# Only this provider's manifest and files go. The runtime, and the model store with every model
# it downloaded (per user; `displayxr-cli conv models list` names its root), are left alone.
set -euo pipefail
PREFIX="/Library/Application Support/DisplayXR"
MANIFEST="$PREFIX/DisplayProcessors/200-open-conversion-conversion-provider.json"
DEST="$PREFIX/lib/displayxr/plugins/open-conversion"

[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }

# Manifest first: from here on no new host is started from the files that are leaving.
rm -f "$MANIFEST"
rm -rf "$DEST"
pkgutil --forget com.displayxr.conversion.open >/dev/null 2>&1 || true

# A running service keeps listing the provider until it re-reads the system root (it polls the
# per-user directory only), so restart it, but only if it is running; never start one.
CONSOLE_USER="$(stat -f%Su /dev/console 2>/dev/null || true)"
if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != root ]; then
	CONSOLE_UID="$(id -u "$CONSOLE_USER" 2>/dev/null || true)"
	if [ -n "$CONSOLE_UID" ] &&
		launchctl print "gui/$CONSOLE_UID/com.displayxr.service" 2>/dev/null | grep -q 'state = running'; then
		launchctl kickstart -k "gui/$CONSOLE_UID/com.displayxr.service" >/dev/null 2>&1 || true
	fi
fi
echo "DXR Open Conversion removed."
