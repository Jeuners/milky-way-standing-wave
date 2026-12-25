"""Field mass within 8 kpc over time for Figure 3. Writes ../results/time_series.csv"""
import csv
import numpy as np
from model import *
R = {}
for name, s, kw in (('compact', (185, 12, .1, 1), dict(L=400., N=1000)), ('wide', (400, 80, .1, 1), dict(L=1000., N=1800))):
    K = Sphere(**kw)
    p = K.start(*s)[:, None]
    P, M = K.potential(p)
    a = []
    for i in range(int(13.3 / GYR / K.dt)):
        if i % 8 == 0:
            a.append((i * K.dt * GYR, np.interp(8, K.r, M[:, 0]) / 1e9))
        p, P, M = K.step(p, P)
    R[name] = np.array(a)
with open('../results/time_series.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow(['t_gyr', 'M8_compact_1e9', 'M8_wide_1e9'])
    w.writerows([(f'{t:.3f}', f'{x:.2f}', f'{y:.2f}') for (t, x), (_, y) in zip(R['compact'], R['wide'])])
