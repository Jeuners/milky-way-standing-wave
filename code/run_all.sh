#!/bin/bash
# Recomputes everything and builds the PDF. Start it inside code/.
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 ground_state.py
python3 comparison.py
python3 runs_sphere.py
python3 wall_vs_well.py
python3 clock_source.py
python3 stars_gas.py
python3 time_series.py
bash runs_3d.sh
python3 figures.py
python3 figures.py de
python3 preprint_de.py
node print_pdf.js
