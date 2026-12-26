#!/usr/bin/env bash
# Download, verify and install Sekirei's recommended NNUE weight so the engine
# uses it without an EvalFile setting.
#
# Usage: scripts/install_default_weights.sh [DEST_DIR]
#   DEST_DIR defaults to ${XDG_DATA_HOME:-$HOME/.local/share}/sekirei, one of
#   the places the engine searches (see docs/nnue_weights.md). Pass the
#   directory of the sekirei executable to install next to it instead.
#
# Requires curl, xz and sha256sum or shasum.
set -euo pipefail

TAG="v0.5.8"
ASSET="sekirei-halfkp-r8-v0.5.8.bin.xz"
FILE="sekirei-halfkp-r8-v0.5.8.bin"
XZ_SHA256="651f86c90202a0e4e04d7a45eb7014d712c7035388d6e084404c1ea0f8753811"
BIN_SHA256="7fec7bc92b3d11c05f57468f544c959ed0feda0d6ecb7fb8c2dc615aa173f98b"
URL="https://github.com/kent-tokyo/sekirei/releases/download/${TAG}/${ASSET}"

DEST="${1:-${XDG_DATA_HOME:-$HOME/.local/share}/sekirei}"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

for tool in curl xz; do
  command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool is required" >&2; exit 1; }
done

if [[ -f "$DEST/$FILE" ]] && [[ "$(sha256 "$DEST/$FILE")" == "$BIN_SHA256" ]]; then
  echo "already installed: $DEST/$FILE"
  exit 0
fi

mkdir -p "$DEST"
work="$(mktemp -d "$DEST/.install.XXXXXX")"
trap 'rm -rf "$work"' EXIT

echo "downloading $URL"
curl -fL --retry 3 -o "$work/$ASSET" "$URL"
[[ "$(sha256 "$work/$ASSET")" == "$XZ_SHA256" ]] || { echo "error: $ASSET checksum mismatch" >&2; exit 1; }
xz -d "$work/$ASSET"
[[ "$(sha256 "$work/$FILE")" == "$BIN_SHA256" ]] || { echo "error: $FILE checksum mismatch" >&2; exit 1; }
mv "$work/$FILE" "$DEST/$FILE"
echo "installed: $DEST/$FILE"
echo "Sekirei now loads it at isready when EvalFile is not set (FV_SCALE default 24)."
