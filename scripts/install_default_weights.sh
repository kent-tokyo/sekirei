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

TAG="v0.5.6"
ASSET="sekirei-halfkp-r7-v0.5.6.bin.xz"
FILE="sekirei-halfkp-r7-v0.5.6.bin"
XZ_SHA256="ee749c9b4abd02b2cf0e39dedff1408850e9a74f53999d4d4b0500f159c950cd"
BIN_SHA256="fcecc63b64f2ca64bc0af1a99e2bb9cefd1dccfe49d2b8edaca0afbe42c4e84f"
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
