"""Compares three descriptions of the rotation curve, each fitted to each data set with the same visible matter:
the wave at rest (2 values), an NFW dark matter halo (2 values) and a constant speed (1 value).
Writes ../results/model_comparison.csv"""
import csv
from scipy.optimize import minimize
from model import *

DATA = dict(eilers=EILERS, ou=OU, jiao=JIAO)
H0 = .07                                                    # km/s per kpc, defines M200


def wave(p):
    K = Sphere(L=150., N=1500, m=p[1] * 1e-24)
    Mr = K.potential(K.ground_state(p[0])[:, None] + 0j)[1][:, 0]
    return lambda r: np.sqrt(v2_visible(r) + G * np.interp(r, K.r, Mr) / r)


def nfw(p):
    M, c = 1e12 * abs(p[0]), abs(p[1])
    rs = (G * M / (100 * H0**2))**(1 / 3) / c               # M200 = 100 H0^2 r200^3 / G
    m = lambda x: np.log(1 + x) - x / (1 + x)
    return lambda r: np.sqrt(v2_visible(r) + G * M * m(r / rs) / m(c) / r)


def constant(p):
    return lambda r: p[0] + 0 * r


MODELS = [('wave', wave, [[155, 1.05], [140, 1.2]], ('field_mass_1e9', 'particle_mass_1e24_eV')),
          ('nfw', nfw, [[.6, 19], [1., 10], [.35, 35]], ('M200_1e12', 'concentration')),
          ('constant', constant, [[215.]], ('speed_km_s', ''))]
if __name__ == '__main__':
    rows = []
    for fit, d in DATA.items():
        for name, f, starts, names in MODELS:
            fits = [minimize(lambda p: deviation(d, f(p)), s, method='Nelder-Mead',
                             options=dict(xatol=1e-3, fatol=1e-4, maxiter=400)) for s in starts]
            o = min(fits, key=lambda o: o.fun)
            print(fit, name, [round(q.fun, 3) for q in fits])
            v = f(o.x)
            q = list(o.x) + ['']
            rows.append(dict(fitted_to=fit, model=name, value_1=names[0], fit_1=f'{q[0]:.4g}', value_2=names[1],
                             fit_2=f'{q[1]:.4g}' if names[1] else '',
                             **{'dev_' + k: f'{deviation(e, v):.2f}' for k, e in DATA.items()}, v50=f'{float(v(np.array(50.))):.0f}'))
    with open('../results/model_comparison.csv', 'w', newline='') as h:
        w = csv.DictWriter(h, rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
