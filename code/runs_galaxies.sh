#!/bin/bash
# all fits of section 5 (Tables 5 to 7), about an hour on an Apple M4 with CORES=9
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash fetch_data.sh
for k in main strict fine large_box synthetic_1 synthetic_2; do python3 run_galaxies.py $k; done
python3 run_andromeda.py
python3 run_clock_rule.py A; python3 run_clock_rule.py A --fine; python3 run_clock_rule.py B
python3 collect_galaxies.py
