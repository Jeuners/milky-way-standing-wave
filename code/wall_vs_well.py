"""Wall at the edge versus smooth well (logarithmic potential): same stars, 4 Gyr. Writes ../results/wall_vs_well.csv"""
import csv
import numpy as np
from scipy.optimize import minimize
from model import *
v2m = lambda r, V, c: V * V * r * r / (r * r + c * c)
o = minimize(lambda p: deviation(EILERS, lambda r: np.sqrt(v2_visible(r) + v2m(r, *p))), [170, 3], method='Nelder-Mead').x
g = np.random.default_rng(1)
r0 = 25 * (.08 + .9 * g.random(3000)**.75)
a = 2 * np.pi * g.random(3000)
# initial speed: measured values, joined smoothly to the visible-matter curve inside
vs = np.where(r0 > 5, np.interp(r0, *EILERS.T), np.sqrt(v2_visible(r0) + (234**2 - v2_visible(5.)) * (r0 / 5)**2))
Z = []
for name, Rw in (('well', None), ('wall', 25), ('wall', 15), ('wall', 10)):
    k = r0 < (Rw or 99)
    x = np.array([r0 * np.cos(a), r0 * np.sin(a)])[:, k]
    v = np.array([-vs * np.sin(a), vs * np.cos(a)])[:, k]
    h, b = 2e-4, [[] for _ in range(12)]
    for i in range(int(4 / GYR / h)):
        x += v * h / 2
        r = np.maximum(np.hypot(*x), .15)
        f = (v2_visible(r) + (0 if Rw else v2m(r, *o))) / r**2
        if Rw:
            f = f + np.where(r > Rw, 4e5 * (r - Rw) / r, 0)
        v -= f * x * h
        x += v * h / 2
        if i > 15000 and i % 500 == 0:
            r = np.hypot(*x)
            vt = (x[0] * v[1] - x[1] * v[0]) / r
            for j in range(12):
                b[j].extend(vt[(r / 25 * 12).astype(int) == j])
    r = np.hypot(*x)
    q = [(25 / 12 * (j + .5), np.mean(y)) for j, y in enumerate(b) if len(y) > 50 and j > 1]
    d = 100 * np.sqrt(np.mean([(y / np.interp(R, *EILERS.T) - 1)**2 for R, y in q]))
    Z.append((name, Rw or '', f'{d:.1f}', f'{np.sqrt(np.mean((np.sum(x * v, 0) / r)**2)):.1f}', f'{100 * np.mean(abs(r / r0[k] - 1) < .25):.0f}'))
with open('../results/wall_vs_well.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow('kind,wall_radius_kpc,dev_speed,sigma_r,on_orbit_25percent'.split(','))
    w.writerows(Z)
print(o, Z)
