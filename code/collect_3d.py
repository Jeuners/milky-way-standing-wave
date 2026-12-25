"""Collects ../results/raw (from runs_3d_moving.sh) into ../results/three_d_moving.csv, including the comparison bins of the Gaia profiles
(stars sorted by their radius at the end) and the test which part of the field force stirs the stars."""
import csv, glob, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ring_test import load, orbits, PARTS

BINS = [5, 7, 9, 11, 13]
AXES = {'disc': '1:1:1', '1.1,1,.9': '1.1:1:0.9', 'oval': '1.25:1:0.8', '1.5,1,.7': '1.5:1:0.7'}
BASE = ['mass_1e9', 'width_kpc', 'disorder', 'seed', 'n', 'box_kpc', 'dt', 'dev_eilers', 'dev_ou', 'dev_jiao', 'M25_1e9', 'v50', 'fluct_M8', 'sigma_r', 'sigma_z', 'held_percent']
half68 = lambda v: (np.percentile(v, 84.13) - np.percentile(v, 15.87)) / 2
rms = lambda v: float(np.sqrt(np.mean(v**2)))


def one(log):
    a = json.loads([x for x in open(log) if x.startswith('RESULT')][0][7:])
    d, F = load(f"../results/raw/{a['shape']}_{a['mass_1e9']:.0f}_{a['width_kpc']:.0f}_{a['disorder']}_{a['seed']}_{a['n']}_{a['dt']}_{a['visible']}.npz")
    row = [AXES[a['shape']], a['visible']] + [round(a[k], 4) if isinstance(a[k], float) else a[k] for k in BASE]
    row.append(round(rms(d['vr'][(d['r0'] >= 7) & (d['r0'] < 10)]), 2))
    for p in PARTS.values():
        r0, v = orbits(F, p); row.append(round(rms(v[:, (r0 >= 7) & (r0 < 10)]), 2))
    z = d['z']
    for v in (d['vr'], d['st'][5]):
        for f in (half68, np.std):
            row += [round(float(f(v[(z >= lo) & (z < hi)])), 2) for lo, hi in zip(BINS, BINS[1:])]
    return row


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as p:
        rows = list(p.map(one, sorted(glob.glob('../results/raw/*.log'))))
    rows.sort(key=lambda r: (r[3], r[1], r[0], r[4], r[5], r[6], -r[8]))
    with open('../results/three_d_moving.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['axes', 'visible'] + BASE + ['sigma_r_start7_10'] + [f'{k}_start7_10' for k in PARTS]
                   + [f'{s}_{lo}_{hi}' for s in ('sigma_r_half68', 'sigma_r_std', 'sigma_z_half68', 'sigma_z_std') for lo, hi in zip(BINS, BINS[1:])])
        w.writerows(rows)
