"""All spherically symmetric runs. Usage: python runs_sphere.py [group]; writes ../results/sphere_<group>.csv"""
import csv, sys, time
from model import evolve
S4, S3 = range(1, 5), range(1, 4)
compact, wide = dict(L=400., N=1000), dict(L=1000., N=1800)
GROUPS = {
    'compact_10': ([(M, w, .1, q) for w in (10, 12, 14) for M in (165, 185) for q in S4], compact),
    'compact_20': ([(M, w, .2, q) for w in (10, 12, 14) for M in (165, 185) for q in S4], compact),
    'wide': ([(400, 80, U, q) for U in (0., .1, .2, .5, 1.) for q in S4], wide),
    'halo': ([(700, 300, .1, q) for q in range(1, 12)], wide),
    'width_scan': ([(M, w, .1, 1) for w in (8, 12, 18, 27, 40, 60) for M in (160, 190, 240)], compact),
    'control_frozen': ([(400, 80, .2, q) for q in S3], dict(wide, frozen=True)),
    'control_reflecting': ([(M, w, U, q) for w in (10, 12) for M in (165, 185) for U in (.1, .2) for q in (1, 2)], dict(compact, edge=None)),
    'control_fine_compact': ([(185, 12, .2, q) for q in S3], dict(L=400., N=2000, dt=.00125)),
    'control_fine_wide': ([(400, 80, .2, q) for q in S3], dict(L=1000., N=3600, dt=.00125)),
}
for name in sys.argv[1:] or GROUPS:
    t = time.time()
    a, kw = GROUPS[name]
    z = evolve(a, **kw)
    with open(f'../results/sphere_{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, z[0].keys())
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in q.items()} for q in z])
    print(name, len(z), f'{time.time() - t:.0f}s', flush=True)
