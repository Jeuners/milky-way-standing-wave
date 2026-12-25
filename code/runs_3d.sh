#!/bin/bash
# all 3D runs, about 1.5 to 5 minutes each on one core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf '%s\n' "sphere 400 80 0 1 96 400" "disc 400 80 0 1 96 400" "disc 400 80 0.2 1 96 400" "oval 400 80 0.2 2 96 400" \
 "disc 400 80 0.2 3 96 400" "disc 400 80 0.1 4 96 400" "disc 175 12 0 1 72 240" "disc 175 12 0.2 1 72 240" \
 "disc 175 12 0.2 2 72 240" "disc 175 12 0.1 3 72 240" "oval 175 12 0.1 4 72 240" "disc 175 12 0.2 1 96 240" > /tmp/runs3d.txt
echo "shape,mass_1e9,width_kpc,disorder,seed,n,box_kpc,dev_eilers,dev_ou,dev_jiao,M25_1e9,v50,fluct_M8,sigma_r,sigma_z,held_percent" > ../results/three_d.csv
xargs -P "${CORES:-3}" -L1 python3 run_3d.py < /tmp/runs3d.txt >> ../results/three_d.csv
