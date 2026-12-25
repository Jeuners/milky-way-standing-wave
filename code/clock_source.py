"""Black hole as a clock source: near-point source at the centre whose frequency (energy per mass) drops from E0 by D * 1e-6 c^2.
inject: source adds field, empty start.   redistribute: starts from a thin field, every gain is taken from outside 40 kpc.
Writes ../results/clock_source.csv"""
import csv
import numpy as np
from model import *
E0, C2, T = -8626., 299792.458**2, 13.3            # E0: lowest state in the potential of the visible matter alone

def compute(starts, A, D, Td, redistribute, **kw):
    K = Sphere(**kw)
    r, dt = K.r, K.dt
    A, D, Td = (np.asarray(x, float) for x in (A, D, Td))
    p = np.zeros((K.N, len(A)), complex) if starts is None else np.stack([K.start(*s) for s in starts], 1)
    q = r * np.exp(-r * r)
    q = (q / np.sqrt(np.sum(q * q) * K.dr))[:, None]
    outer = (r > 40)[:, None]
    P, M = K.potential(p)
    ph, acc, n = np.zeros(len(A)), 0, 0
    for i in range(int(T / dt / GYR)):
        t = i * dt * GYR
        an = (t < Td) & (A > 0)
        ph += (E0 + 800 - np.where(D > 0, D * 1e-6 * C2 + 800, 0) * t / Td) / K.nu * dt
        new = p - 1j * dt * A * an * np.sqrt(1e9) * q * np.exp(-1j * ph)
        if redistribute:
            m0, m1 = (np.sum(abs(x)**2, 0) * K.dr for x in (p, new))
            rest = np.sum(abs(new)**2 * outer, 0) * K.dr
            fac = 1 - (m1 - m0) / np.maximum(rest, 1e-3)
            new = np.where(fac > 0, np.where(outer, np.sqrt(np.maximum(fac, 0)), 1), np.sqrt(m0 / np.maximum(m1, 1e-9))) * new
        p, P, M = K.step(new, P)
        if t > .8 * T:
            acc, n = acc + M, n + 1
    M = acc / n
    return [(np.interp(25, r, M[:, j]) / 1e9, deviation(EILERS, lambda x: np.sqrt(v2_visible(x) + G * np.interp(x, r, M[:, j]) / x)))
            for j in range(len(A))]

Z = []
c = [(A, D, Td) for D in (.52, 0.) for Td in (6, 8, 10, 12) for A in (60, 150, 200, 250, 300)]
for x, y in zip(c, compute(None, *zip(*c), False, L=170., N=700, dt=.001 / GYR)):
    Z.append(('inject', *x, 0, 0, *y))
s = [(M, 80, U, q) for M in (250, 400) for U in (.1, .25) for q in range(1, 6)]
for A in (0, 150):
    for x, y in zip(s, compute(s, [A] * 20, [.52] * 20, [8] * 20, True, L=400., N=1000)):
        Z.append(('redistribute', A, .52, 8, x[0], x[2], *y))
with open('../results/clock_source.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow('kind,strength,clock_drop_ppm,duration_gyr,initial_field_1e9,disorder,M25_1e9,dev_eilers'.split(','))
    w.writerows([(*z[:-2], f'{z[-2]:.1f}', f'{z[-1]:.2f}') for z in Z])
