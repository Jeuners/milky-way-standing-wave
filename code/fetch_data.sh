#!/bin/bash
# Downloads the published measurements used in section 5 into ../data (not part of this repository).
# SPARC: Lelli, McGaugh, Schombert 2016, https://zenodo.org/records/16284118 (CC BY 4.0). Andromeda: tables in the arXiv sources.
set -e
cd "$(dirname "$0")"; mkdir -p ../data/sparc/rotmod ../data/m31; cd ../data
Z=https://zenodo.org/api/records/16284118/files
[ -s sparc/SPARC_Lelli2016c.mrt ] || curl -fL --no-progress-meter --retry 5 --retry-all-errors --connect-timeout 20 -o sparc/SPARC_Lelli2016c.mrt $Z/SPARC_Lelli2016c.mrt/content
[ -s sparc/Rotmod_LTG.zip ] || curl -fL --no-progress-meter --retry 5 --retry-all-errors --connect-timeout 20 -o sparc/Rotmod_LTG.zip $Z/Rotmod_LTG.zip/content
unzip -qo sparc/Rotmod_LTG.zip -d sparc/rotmod
for i in 0909.3846 0912.4133 2401.01517; do
  [ -d m31/$i ] && continue
  mkdir -p m31/$i.part; curl -fL --no-progress-meter --retry 5 --retry-all-errors --connect-timeout 20 -o m31/$i.src https://arxiv.org/e-print/$i; tar xzf m31/$i.src -C m31/$i.part; mv m31/$i.part m31/$i
done
echo "$(ls sparc/rotmod/*_rotmod.dat | wc -l) SPARC curves, $(ls -d m31/*/ | wc -l) Andromeda sources"
