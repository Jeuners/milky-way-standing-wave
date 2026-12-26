"""One rule for the clock: nu = nu0 (depth of the well / (200 km/s)^2)^p. Tuned on one random half of the galaxies, then predicts the other half,
the Milky Way and Andromeda. Usage: run_clock_rule.py A | B [--fine]   (tune on this half; --fine: predict again with half the grid spacing)
-> ../results/raw/clock_rule_<half>[_fine].json. Tuning minimises the sum of chi^2, at most 100 counted per galaxy. CORES=9 python3 run_clock_rule.py A"""
import json, time; from multiprocessing import Pool; from scipy.optimize import minimize; from galaxies import *
HALF = sys.argv[1] if len(sys.argv) > 1 else 'A'; FINE = '--fine' in sys.argv; ALL = load(); order = np.random.default_rng(26).permutation(len(ALL)); HALVES = {'A': [ALL[i] for i in order[:66]], 'B': [ALL[i] for i in order[66:]]}; C = curves()
def job(j):
    g, kind, value, start, k = j
    if isinstance(g, str): return g, best_fit(residuals_big, (*C[g], kind, value), [-4] * 5 + [8.], [4] * 5 + [14.5], np.arange(8, 13.6, .35), 2, 2e-3, 1e-4, 20, start, **k)
    return g['name'], best_fit(residuals, (g, kind, value), *limits(g), np.arange(8, 13.6, .35), 2, 2e-3, 1e-4, 20, start, **k)
def value(kind, x): return (10**x[0], x[1]) if kind == 'rule' else tuple(x)
def tune(pool, galaxies, kind, x0, step):
    warm = {}
    def cost(x):
        R = pool.map(job, [(g, kind, value(kind, x), warm.get(g['name']), {}) for g in galaxies], chunksize=2); warm.update({n: y for n, (c, y) in R}); s = sum(min(c, 100) for n, (c, y) in R); print(kind, np.round(x, 3), round(s, 1), flush=True); return s
    x0 = np.array(x0); return minimize(cost, x0, method='Nelder-Mead', options=dict(initial_simplex=[x0, x0 + [step[0], 0], x0 + [0, step[1]]], xatol=.01, fatol=1., maxfev=32)).x.tolist()
if __name__ == '__main__':
    t = time.time(); F = RAW + f'clock_rule_{HALF}'
    with Pool(int(os.environ.get('CORES', 6))) as pool:
        if FINE: x, y = (json.load(open(F + '.json'))[k] for k in ('rule', 'nfw_tuned'))
        else: x = tune(pool, HALVES[HALF], 'rule', [np.log10(nu(M_FIELD)), 1.], (.2, -.3)); y = tune(pool, HALVES[HALF], 'nfw', [.905, -.101], (.1, .06))
        T = HALVES['B' if HALF == 'A' else 'A'] + list(C); go = lambda kind, z, k: dict(pool.map(job, [(g, kind, value(kind, z), None, k) for g in T], chunksize=1))
        json.dump(dict(rule=x, nfw_tuned=y, fits_rule=go('rule', x, dict(N=2000) if FINE else {}), fits_nfw_tuned=go('nfw', y, {})), open(F + ('_fine' if FINE else '') + '.json', 'w'))
    print(f'tuned on {HALF}: nu0 = {10**x[0] / nu(M_FIELD):.3f} x Milky Way, p = {x[1]:.3f}, {time.time() - t:.0f} s')
