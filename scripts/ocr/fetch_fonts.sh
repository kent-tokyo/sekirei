#!/bin/sh
# Download the OFL fonts used to train sekirei-ocr. Compare the hashes with
# crates/sekirei-ocr/model/training.json: upstream may update a font.
set -eu
dir=${1:?usage: fetch_fonts.sh DIR}
mkdir -p "$dir"
base=https://raw.githubusercontent.com/google/fonts/main/ofl
for f in bizudgothic/BIZUDGothic-Regular bizudmincho/BIZUDMincho-Regular \
  bizudpgothic/BIZUDPGothic-Regular dotgothic16/DotGothic16-Regular hinamincho/HinaMincho-Regular \
  ibmplexsansjp/IBMPlexSansJP-Regular kaiseiopti/KaiseiOpti-Regular kiwimaru/KiwiMaru-Regular \
  kleeone/KleeOne-Regular mplus1p/MPLUS1p-Bold mplus1p/MPLUS1p-Regular \
  mplusrounded1c/MPLUSRounded1c-Regular murecho/Murecho%5Bwght%5D notosansjp/NotoSansJP%5Bwght%5D \
  notoserifjp/NotoSerifJP%5Bwght%5D sawarabigothic/SawarabiGothic-Regular \
  sawarabimincho/SawarabiMincho-Regular shipporimincho/ShipporiMincho-Bold \
  shipporimincho/ShipporiMincho-Regular zenkakugothicnew/ZenKakuGothicNew-Regular \
  zenmarugothic/ZenMaruGothic-Regular zenoldmincho/ZenOldMincho-Regular; do
  name=$(basename "$f" | sed 's/%5B/[/;s/%5D/]/')
  curl -sfL -o "$dir/$name" "$base/$f.ttf"
done
