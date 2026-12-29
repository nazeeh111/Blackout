#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# File providers can add Finder presentation metadata to *.app directories
# as soon as they appear. Sign in a plain directory with the same Contents
# layout. Package the five verified files under their final application name.
stage=.work/Blackout-stage
bundle=$stage/Contents
cache="$PWD/.work/module-cache"
mkdir -p "$cache" "$bundle/MacOS" "$bundle/Resources"
python3 -B -m tools.bundle
cp -X dist/Blackout.html "$bundle/Resources/Blackout.html"
cp -X native/Info.plist "$bundle/"
if [[ ! -f .work/icon || native/icon.swift -nt .work/icon ]]; then
  swiftc -module-cache-path "$cache" native/icon.swift -o .work/icon
fi
.work/icon .work/Blackout.iconset
python3 -B -m tools.icns .work/Blackout.iconset "$bundle/Resources/Blackout.icns"
if [[ ! -e "$bundle/MacOS/Blackout" || native/main.swift -nt "$bundle/MacOS/Blackout" ]]; then
  swiftc -target "$(uname -m)-apple-macosx13.0" -module-cache-path "$cache" -O native/main.swift -o "$bundle/MacOS/Blackout"
fi
codesign -f -s - --timestamp=none "$stage"
codesign --verify --deep --strict "$stage"
python3 -B -m tools.mac_archive "$stage" "dist/Blackout-macOS-$(uname -m).zip"
app=dist/Blackout.app
mkdir -p "$app"
cp -RX "$bundle" "$app/"
if xattr "$app" | grep -qx com.apple.FinderInfo; then
  xattr -d com.apple.FinderInfo "$app"
fi
codesign --verify --deep "$app"
"$app/Contents/MacOS/Blackout" --check
