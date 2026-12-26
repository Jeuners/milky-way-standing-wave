#!/bin/bash
# 3D runs with stars that have mass (Table 4; needs Jaxion, a GPU helps; CORES = runs at the same time, default 1). Finished runs are skipped.
D=../results/raw/live; mkdir -p $D
{
C="disc 175 12 0.1 1 96 240"
for s in 5 6 7; do
  echo "calm__$s|$C --kind calm --star-seed $s"; echo "calm_control_n__$s|disc 175 12 0.1 1 128 240 --kind calm --star-seed $s"; echo "calm_control_grid__$s|$C --kind calm --grid 0.33333333 --star-seed $s"
  for i in 1 2 3 4; do for f in "disc 175 12 0.1" "disc 175 12 0.2" "oval 175 12 0.1"; do echo "main__${f// /_}_${i}_$s|$f $i 96 240 --star-seed $s"; done; done
  echo "control_dt__$s|$C 0.0025 --star-seed $s"; echo "control_n__$s|disc 175 12 0.1 1 128 240 --star-seed $s"; echo "control_stars__$s|$C --stars 400000 --star-seed $s"; echo "control_grid__$s|$C --grid 0.33333333 --star-seed $s"
done
for i in 1 2 3 4 5; do echo "main__disc_400_80_0.2_${i}_5|disc 400 80 0.2 $i 96 400"; done
for i in 1 2 3; do echo "main__oval_400_80_0.2_${i}_5|oval 400 80 0.2 $i 96 400"; done
} | tr '\n' '\0' | xargs -0 -n 1 -P "${CORES:-1}" bash -c 'l=../results/raw/live/${1%%|*}.log; grep -qs RESULT "$l" || python3 run_live_disc.py ${1#*|} > "$l" 2>&1' _
python3 collect_live_disc.py
