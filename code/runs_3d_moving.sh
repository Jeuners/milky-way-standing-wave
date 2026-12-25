#!/bin/bash
# all 3D runs with fixed and moving visible matter (needs Jaxion), about 30 to 90 seconds each on an Apple M4; finished runs are skipped
D=../results/raw; mkdir -p $D
{
for s in 1 2 3 4; do for f in disc 1.1,1,.9 oval 1.5,1,.7; do for v in moving fixed; do echo "$f 175 12 0.1 $s 72 240 0.005 --visible $v"; done; done; done
for s in 1 2 3 4; do for f in disc oval; do for v in moving fixed; do echo "$f 175 12 0.2 $s 72 240 0.005 --visible $v"; done; done; done
for f in disc oval 1.5,1,.7; do echo "$f 175 12 0.0 1 72 240 0.005 --visible moving"; done
for f in disc oval; do echo "$f 175 12 0.1 4 96 240 0.005 --visible moving"; done
echo "disc 175 12 0.2 1 72 240 0.0025 --visible moving"
for s in 1 2 3; do for f in disc oval; do for v in moving fixed; do echo "$f 400 80 0.2 $s 96 400 0.005 --visible $v"; done; done; done
} | xargs -P "${CORES:-3}" -I{} bash -c 'a="{}"; l='$D'/${a// /_}.log; grep -qs RESULT "$l" || python3 run_3d_moving.py $a > "$l" 2>&1'
python3 collect_3d.py
