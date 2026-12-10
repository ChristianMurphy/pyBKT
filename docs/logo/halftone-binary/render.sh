#!/usr/bin/env bash
# Render the contact sheet to PNG with headless Chromium.
# Usage: CHROME=/path/to/chrome docs/logo/halftone-binary/render.sh
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-chromium}"

size=$(sed -n '1s/^<svg[^>]* width="\([0-9]*\)" height="\([0-9]*\)".*/\1,\2/p' sheet.svg)
"$CHROME" --headless --no-sandbox --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=2 --window-size="$size" \
  --screenshot=sheet.png "file://$PWD/sheet.svg" >/dev/null 2>&1
