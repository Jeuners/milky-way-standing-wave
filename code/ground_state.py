"""Self-bound wave: fits total mass and particle mass to Eilers, checks that it stands still forwards and backwards in time,
and its dispersal without gravity. Writes ../results/ground_state.csv"""
import csv
import numpy as np
from scipy.optimize import minimize
from model import *

def curve(M, m, N=1500, L=150.):
    K = Sphere(L=L, N=N, m=m)
    u = K.ground_state(M)
    Mr = K.potential(u[:, None] + 0j)[1][:, 0]
    return K, u, Mr, lambda x: np.sqrt(v2_visible(x) + G * np.interp(x, K.r, Mr) / x)

o = minimize(lambda p: deviation(EILERS, curve(p[0], p[1] * 1e-24)[3]), [155, 1.2], method='Nelder-Mead',
             options=dict(xatol=.01, fatol=1e-4))
M, m = o.x
K, u, Mr, v = curve(M, m * 1e-24, 3000)
rho = (u / K.r)**2
Z = dict(M_1e9=M, m_1e24_eV=m, dev_eilers=deviation(EILERS, v), dev_ou=deviation(OU, v), dev_jiao=deviation(JIAO, v),
         half_density_kpc=float(np.interp(-.5, -rho / rho[0], K.r)), M25_1e9=np.interp(25, K.r, Mr) / 1e9, v50=float(v(50.)))
for name, dt in (('forward', .002), ('backward', -.002)):
    Q = Sphere(L=200., N=1300, dt=dt, m=m * 1e-24, edge=None)
    w = Q.ground_state(M)
    p = w[:, None] + 0j
    P, _ = Q.potential(p)
    for _ in range(int(4 / GYR / abs(dt))):
        p, P, _ = Q.step(p, P)
    Z['density_change_4gyr_' + name] = float(np.max(abs(abs(p[:, 0])**2 - w**2)) / np.max(w**2))
Q = Sphere(L=400., N=1500, dt=.001, m=m * 1e-24)
Q.B = 0 * Q.B
p = np.interp(Q.r, K.r, u, right=0)[:, None] + 0j
zeroP = np.zeros((Q.N, 1))
for _ in range(int(.5 / GYR / .001)):
    p, _, Mz = Q.step(p, zeroP)
Z['M25_no_gravity_after_0.5gyr'] = np.interp(25, Q.r, Mz[:, 0]) / 1e9
with open('../results/ground_state.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow(['quantity', 'value'])
    w.writerows([(k, f'{x:.5g}') for k, x in Z.items()])
print(Z)
