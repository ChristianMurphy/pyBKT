#!/usr/bin/env bash
# Render the contact sheets to PNG with headless Chromium.
# Usage: CHROME=/path/to/chrome docs/logo/halftone-binary/render.sh
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-chromium}"

for sheet in sheet*.svg contexts*.svg; do
  size=$(sed -n '1s/^<svg[^>]* width="\([0-9]*\)" height="\([0-9]*\)".*/\1,\2/p' "$sheet")
  "$CHROME" --headless --no-sandbox --disable-gpu --hide-scrollbars \
    --force-device-scale-factor=2 --window-size="$size" \
    --screenshot="${sheet%.svg}.png" "file://$PWD/$sheet" >/dev/null 2>&1
done
