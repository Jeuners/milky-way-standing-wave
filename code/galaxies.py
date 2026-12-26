"""Wave at rest and NFW halo in other galaxies, spherically symmetric. Units kpc, km/s, solar masses.
Needs the published measurements in ../data (bash fetch_data.sh). Used by run_galaxies.py, run_andromeda.py, run_clock_rule.py"""
import os, re, sys, numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares
from scipy.special import iv, kv
import model
from model import G, M_FIELD, nu
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/'); RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../results/raw/'); os.makedirs(RAW, exist_ok=True)


def load():
    """SPARC galaxies with quality 1 or 2, inclination of at least 30 degrees and at least 8 points"""
    out = []
    for line in open(DATA + 'sparc/SPARC_Lelli2016c.mrt').read().split('-' * 80)[-1].strip('\n').split('\n'):
        f = line.split()
        if len(f) < 18: continue
        d = np.loadtxt(DATA + f'sparc/rotmod/{f[0]}_rotmod.dat', ndmin=2)
        g = dict(name=f[0], hubble_type=int(f[1]), D=float(f[2]), eD=float(f[3]), distance_method=int(f[4]), inc=float(f[5]), einc=float(f[6]), quality=int(f[17]),
                 r=d[:, 0], v=d[:, 1], e=d[:, 2], gas=d[:, 3], disc=d[:, 4], bulge=d[:, 5])
        if g['quality'] <= 2 and g['inc'] >= 30 and len(d) >= 8: out.append(g)
    return sorted(out, key=lambda g: g['name'])


def visible2(g, y_disc, y_bulge):
    """speed^2 of the visible matter at the measured radii (catalogue distance)"""
    return g['gas'] * abs(g['gas']) + y_disc * g['disc'] * abs(g['disc']) + y_bulge * g['bulge'] * abs(g['bulge'])


def bowl(rb, vb2, L, N):
    """radial grid and potential of the visible matter from its speed^2 vb2 at rb"""
    dr = L / (N + 1); r = dr * np.arange(1, N + 1)
    v2 = np.where(r < rb[0], vb2[0] * (r / rb[0])**2, np.interp(r, rb, vb2)); v2 = np.where(r > rb[-1], vb2[-1] * rb[-1] / r, v2)
    q = v2 / r * dr; return dr, r, -(np.cumsum(q[::-1])[::-1] - q / 2) - vb2[-1] * rb[-1] / L


def lowest(n, dr, r, B, P, M, tol, most):
    """lowest state of the field (Schroedinger-Poisson), iterated until its own gravity P is consistent"""
    for i in range(most):
        w, u = eigh_tridiagonal(n * n / dr**2 + P + B, np.full(len(r) - 1, -.5 * n * n / dr**2), select='i', select_range=(0, 0), check_finite=False)
        u = u[:, 0]**2; u *= M / u.sum(); Mr = np.cumsum(u) - u / 2; x = u / r
        Pn = -G * (Mr / r + np.cumsum(x[::-1])[::-1] - x / 2)
        if np.max(abs(Pn - P)) < tol * np.max(abs(Pn)): break
        P = .4 * P + .6 * Pn
    return Mr, -np.sum(u * (Pn + B)) / M


def wave(rb, vb2, M, m, N=1200, box=1.):
    """wave at rest with field mass M and fixed clock: radii and mass inside"""
    n = nu(m); Mb = max(vb2[-1], 0) * rb[-1] / G; dr, r, B = bowl(rb, vb2, box * max(15 * n * n / (G * (M + Mb)), 1.3 * rb[-1]), N)
    return r, lowest(n, dr, r, B, -G * M / np.hypot(r, 3 * n * n / (G * (M + Mb))), M, 1e-6, 300)[0]


def wave_rule(rb, vb2, M, nu0, p, N=1000, box=1.):
    """same, but the clock follows the mean depth of the well: nu = nu0 (depth / (200 km/s)^2)^p, solved self-consistently"""
    Mb = max(vb2[-1], 0) * rb[-1] / G; n = nu0
    for k in range(12):
        dr, r, B = bowl(rb, vb2, box * max(15 * n * n / (G * (M + Mb)), 1.3 * rb[-1]), N)
        Mr, depth = lowest(n, dr, r, B, -G * M / np.hypot(r, 3 * n * n / (G * (M + Mb))), M, 1e-5, 200)
        new = nu0 * (max(depth, 1.) / 200.**2)**p
        if abs(np.log(new / n)) < 1e-3: break
        n = np.exp(np.log(n) + (np.log(new) - np.log(n)) / (1 + 1.5 * p))
    return r, Mr


def speed2(r, s): R, Mr = s; return G * np.where(r < R[0], Mr[0] * (r / R[0])**3, np.interp(r, R, Mr)) / r


def nfw2(r, lM, c0=.905, c1=-.101):
    """NFW halo, H0 = 70; concentration from its mass (Dutton & Maccio 2014 unless given)"""
    c = 10**(c0 + c1 * (lM + np.log10(.7) - 12)); M = 10**lM; rs = (G * M / (100 * .07**2))**(1 / 3) / c; f = lambda x: np.log(1 + x) - x / (1 + x)
    return G * M * f(r / rs) / f(c) / r


def residuals(p, g, kind, value, floor=.05, **k):
    """p: mass-to-light of disc and bulge, distance, inclination (in units of their uncertainty), log10 field mass.
    kind: wave (value = m), rule (value = nu0, p), nfw (value = c0, c1 or None), visible"""
    s = (g['D'] + p[2] * g['eD']) / g['D']; f = np.sin(np.radians(g['inc'])) / np.sin(np.radians(np.clip(g['inc'] + p[3] * g['einc'], 5, 90)))
    r = g['r'] * s; b = visible2(g, .5 * 10**(.1 * p[0]), .7 * 10**(.1 * p[1])) * s; v2 = b
    if kind == 'wave': v2 = b + speed2(r, wave(r, b, 10**p[4], value, **k))
    if kind == 'rule': v2 = b + speed2(r, wave_rule(r, b, 10**p[4], *value, **k))
    if kind == 'nfw': v2 = b + nfw2(r, p[4], *(value or ()))
    return np.concatenate([(np.sign(v2) * np.sqrt(abs(v2)) / f - g['v']) / np.sqrt(g['e']**2 + (floor * g['v'])**2), p[:4]])


# --- Milky Way and Andromeda with one common procedure
def number(x): return float(x) if re.match(r'^[\d.]+$', x) else np.nan
def rows(text, columns): return [f for f in ([x.replace('\\', '').strip() for x in line.split('&')] for line in text.split('\n')) if len(f) == columns]
def part(name, start, end): t = open(DATA + 'm31/' + name).read(); t = t[t.index(start):]; return t[:t.index(end)]
def curves():
    """name -> (galaxy, table r, v, error); Andromeda from 8 kpc outwards. Also sets the gas mass profile of Andromeda"""
    global GAS_R, GAS_M
    t = part('0909.3846/lc1.tex', '\\hi\\ rotation curve, surface density', '\\enddata'); C = np.array([[number(f[k]) for k in (1, 8, 9, 10)] for f in rows(t[t.index('\\startdata'):], 11)])
    GAS_R, S = C[:, 0], C[:, 3] * 1e6 * 1.33; GAS_M = np.r_[0, np.cumsum(.5 * (S[1:] * GAS_R[1:] + S[:-1] * GAS_R[:-1]) * 2 * np.pi * np.diff(GAS_R))] + S[0] * np.pi * GAS_R[0]**2
    c = C[(C[:, 0] >= 8) & np.isfinite(C[:, 1])]; bins = [c[(c[:, 0] >= x) & (c[:, 0] < x + 1)] for x in np.arange(8, 39.5, 1.)]
    chemin = np.array([[s[:, 0].mean(), s[:, 1].mean(), max(np.sqrt((s[:, 2]**2).mean()), s[:, 1].std())] for s in bins if len(s)])   # 1 kpc bins
    corbelli = np.array([[float(f[k]) for k in (0, 6, 7)] for f in rows(part('0912.4133/ec_m31.tex', '\\label{rotcur}', '\\end{table}'), 8) if np.isfinite(number(f[0]))])
    zhang = np.array([[float(f[k]) for k in (0, 2, 3)] for f in rows(part('2401.01517/paper.tex', '\\label{tab:RotCurve}', '\\end{table}'), 5) if np.isfinite(number(f[0]))])
    mw = lambda d: np.c_[d, .02 * d[:, 1]]; cut = lambda d: d[d[:, 0] >= 8]
    return {'milky_way_ou': ('MW', mw(model.OU)), 'milky_way_jiao': ('MW', mw(model.JIAO)), 'andromeda_corbelli': ('M31', cut(corbelli)), 'andromeda_chemin': ('M31', chemin), 'andromeda_zhang': ('M31', cut(zhang))}
RG = np.r_[np.geomspace(.05, 8, 40), np.linspace(8.3, 60, 80), np.geomspace(62, 200, 25)]
def visible_big(galaxy, p, s, width):
    """speed^2 of the visible matter on RG. p: bulge mass, disc mass, disc scale length in units of their uncertainty; s: distance factor"""
    if galaxy == 'MW': return G * model.M_HOLE / RG + G * model.M_BULGE * 10**(.1 * width * p[0]) * RG**2 / (RG**2 + .16)**1.5 + G * model.M_DISC * 10**(.1 * width * p[1]) * RG**2 / (RG**2 + 3.3**2)**1.5
    Mb, Md, h = 3.5e10 * 10**(.15 * width * p[0]) * s * s, 7.5e10 * 10**(.15 * width * p[1]) * s * s, (5.3 + .5 * p[2]) * s; y = RG / 2 / h
    return 2 * G * Md / h * y * y * (iv(0, y) * kv(0, y) - iv(1, y) * kv(1, y)) + G * Mb * RG / (RG + .6 * s)**2 + G * np.interp(RG / s, GAS_R, GAS_M) * s * s / RG
def residuals_big(q, galaxy, d, kind, value, floor=.05, width=1., **k):
    """q: the three of visible_big, distance (3 %), inclination (77 +- 1.5 degrees), log10 field mass"""
    p = q[:5]; m31 = galaxy == 'M31'; s = 1 + .03 * p[3] if m31 else 1.; b = visible_big(galaxy, p, s, width); r = d[:, 0] * s
    f = nfw2(r, q[5], *(value or ())) if kind == 'nfw' else speed2(r, wave(RG, b, 10**q[5], value, **k) if kind == 'wave' else wave_rule(RG, b, 10**q[5], *value, **k))
    tilt = np.sin(np.radians(min(77 + 1.5 * p[4], 89.9))) / np.sin(np.radians(77)) if m31 else 1.
    return np.r_[(np.sqrt(f + np.interp(r, RG, b)) * tilt - d[:, 1]) / np.hypot(d[:, 2], floor * d[:, 1]), p]


def best_fit(f, args, lo, hi, scan, starts, step, tol, most, start=None, minima=False, **k):
    """smallest chi^2; the field mass is scanned first, then refined from the best scan points (or from `start`)"""
    lo, hi = np.array(lo, float), np.array(hi, float); n = len(lo) - 1
    if start is not None: S = [np.array(start)]
    else:
        c = [np.sum(f(np.r_[np.zeros(n), q], *args, **k)**2) for q in scan]; i = range(len(c))
        if minima: i = [j for j in i if (j == 0 or c[j] <= c[j-1]) and (j == len(c)-1 or c[j] <= c[j+1])]
        S = [np.r_[np.zeros(n), scan[j]] for j in sorted(i, key=lambda j: c[j])[:starts]]
    o = [least_squares(f, np.clip(s, lo + 1e-6, hi - 1e-6), args=args, kwargs=k, bounds=(lo, hi), diff_step=step, x_scale=[1] * n + [.2], ftol=tol, xtol=tol, max_nfev=most) for s in S]
    b = min(o, key=lambda q: q.cost); return 2 * b.cost, b.x.tolist()
def limits(g): return [-5, -5, max(-5, -.8 * g['D'] / g['eD']) if g['eD'] else -1e-3, -5, 6.], [5, 5, 5, 5, 14.]
def fit(g, kind, value=None, floor=.05, **k):
    lo, hi = limits(g)
    if kind == 'visible': o = least_squares(residuals, np.zeros(4), args=(g, 'visible', None, floor), bounds=(lo[:4], hi[:4])); return 2 * o.cost, o.x.tolist()
    return best_fit(residuals, (g, kind, value, floor), lo, hi, np.arange(7, 14, .25), 3, 1e-3, 1e-5, 40, minima=True, **k)
