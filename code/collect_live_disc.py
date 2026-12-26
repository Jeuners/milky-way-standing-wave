"""Writes ../results/live_disc.csv (Table 4) from the logs of runs_live_disc.sh"""
import csv, glob, json, os
R = []
for f in sorted(glob.glob('../results/raw/live/*.log')):
    q = json.loads(open(f).read().split('RESULT ')[1].split('\n')[0]); q['kind'] = os.path.basename(f).split('__')[0]
    R.append({**{k: q[k] for k in ('kind', 'shape', 'mass_1e9', 'width_kpc', 'disorder', 'seed', 'star_seed', 'n', 'dt', 'stars', 'disc_grid')}, **{f'sigma_r_{a}_{a+2}': s for a, s in zip((5, 7, 9, 11), q['sigma_r'])}, 'bar_end': q['bar_end'], 'momentum_error': q['momentum_error']})
with open('../results/live_disc.csv', 'w', newline='') as h: w = csv.DictWriter(h, R[0], lineterminator='\n'); w.writeheader(); w.writerows(R)
print(len(R), 'runs')
