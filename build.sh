#!/bin/bash
# Build the Mac app into ./build (git-ignored).
#
#   ./build.sh                    Debug build
#   ./build.sh Release            Release build
#
# The app (apps/VectorizerMac) is a Swift package, not an Xcode project, so
# this assembles the .app itself: executable + Info.plist + icon + the
# `vectorizer` command-line tool (Contents/Helpers/vectorizer), ad-hoc
# signed. Arm64 only, as the Rust engine's static library is.
#
# The Rust engine is built in release for either configuration: only the
# Swift side changes, and a debug engine is too slow to use.
#
# Exits non-zero if the build fails. Prints the path of the built app last.
set -euo pipefail

cd "$(dirname "$0")"

CONFIGURATION="${1:-Debug}"
BUILD_DIR="build"
PACKAGE="apps/VectorizerMac"

case "$CONFIGURATION" in
  Debug)   SWIFT_CONFIGURATION=debug ;;
  Release) SWIFT_CONFIGURATION=release ;;
  *)
    echo "error: configuration must be Debug or Release, not \"$CONFIGURATION\"" >&2
    exit 2
    ;;
esac

# The engine (git-ignored, under Packages/VectorizerKit/Libraries) and the
# command-line tool (target/release/vectorizer): cargo rebuilds only what
# changed.
"$PACKAGE/Packages/VectorizerKit/Scripts/build-rust.sh"

SWIFT_BUILD=(swift build --package-path "$PACKAGE" -c "$SWIFT_CONFIGURATION" --arch arm64)
"${SWIFT_BUILD[@]}"
BIN=$("${SWIFT_BUILD[@]}" --show-bin-path)

# The app's name (CFBundleName) and its executable's (CFBundleExecutable, the
# Swift target) come from Support/Info.plist, so read them rather than
# hard-coding either.
INFO_PLIST="$PACKAGE/Support/Info.plist"
NAME=$(/usr/libexec/PlistBuddy -c "Print :CFBundleName" "$INFO_PLIST")
EXECUTABLE=$(/usr/libexec/PlistBuddy -c "Print :CFBundleExecutable" "$INFO_PLIST")

APP="$BUILD_DIR/$CONFIGURATION/$NAME.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Helpers" "$APP/Contents/Resources"
cp "$BIN/$EXECUTABLE" "$APP/Contents/MacOS/$EXECUTABLE"
# The command-line tool ships inside the app. It stands alone (the engine is
# linked in statically), so it can be run in place or symlinked onto PATH.
cp target/release/vectorizer "$APP/Contents/Helpers/vectorizer"
cp "$INFO_PLIST" "$APP/Contents/Info.plist"
# The icon (Support/AppIcon.icon, an Icon Composer document): actool compiles
# it into Assets.car, which Info.plist's CFBundleIconName names, plus an
# AppIcon.icns for CFBundleIconFile. Quiet unless it fails.
ICON_PLIST=$(mktemp -t vectorizer-icon)
trap 'rm -f "$ICON_PLIST"' EXIT
if ! ACTOOL_OUTPUT=$(xcrun actool "$PACKAGE/Support/AppIcon.icon" \
    --compile "$APP/Contents/Resources" \
    --app-icon AppIcon \
    --platform macosx \
    --minimum-deployment-target "$(/usr/libexec/PlistBuddy -c "Print :LSMinimumSystemVersion" "$INFO_PLIST")" \
    --output-partial-info-plist "$ICON_PLIST" \
    --output-format human-readable-text 2>&1) \
    || [[ ! -f "$APP/Contents/Resources/Assets.car" ]]; then
  echo "$ACTOOL_OUTPUT" >&2
  echo "error: could not compile $PACKAGE/Support/AppIcon.icon" >&2
  exit 1
fi
# The SwiftPM resource bundle is not copied: inside an .app the icon comes
# from Info.plist, and the app only reads Bundle.module when run as a bare
# executable.
# Ad-hoc signatures, nested code first: signing the app seals it. Quiet
# unless it fails.
for CODE in "$APP/Contents/Helpers/vectorizer" "$APP"; do
  if ! CODESIGN_OUTPUT=$(codesign --force --sign - "$CODE" 2>&1); then
    echo "$CODESIGN_OUTPUT" >&2
    echo "error: could not sign $CODE" >&2
    exit 1
  fi
done

echo "Built: $APP"
