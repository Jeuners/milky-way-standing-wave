"""One clock for 131 SPARC galaxies? Fits the wave with the clock of the Milky Way, with a clock of its own, an NFW halo and visible matter only.
Usage: run_galaxies.py main | strict | fine | large_box | synthetic_1 | synthetic_2   -> ../results/raw/sparc_<name>.json
strict: published errors only (no 5% floor). fine: half the grid spacing. large_box: twice the domain.
synthetic_*: galaxies made from the wave with the Milky Way clock (false alarms); 1 inherits distance, mass-to-light and inclination from
the real fits, 2 draws them from their usual uncertainties. All but strict need main first. CORES=9 python3 run_galaxies.py main"""
import json, time; from multiprocessing import Pool; from galaxies import *
NAME = sys.argv[1] if len(sys.argv) > 1 else 'main'; FLOOR = 0. if NAME == 'strict' else .05; CHECK, SYN = NAME in ('fine', 'large_box'), NAME.startswith('synthetic')
GRID = dict(fine=dict(N=2400), large_box=dict(N=2400, box=2.)).get(NAME, {}); LM = np.round(np.arange(-25.5, -21.4, .2), 2); MW = round(float(np.log10(M_FIELD)), 3)
MAIN = {q['name']: q for q in json.load(open(RAW + 'sparc_main.json'))} if CHECK or SYN else {}


def one(g):
    if SYN:
        p = np.array(MAIN[g['name']]['p_wave']); rng = np.random.default_rng(sum(map(ord, g['name'])))
        if NAME == 'synthetic_2': p[:4] = np.clip(rng.normal(size=4), -2.5, 2.5); p[2] = max(p[2], -.5 * g['D'] / max(g['eD'], 1e-3))
        w = np.sqrt(g['e']**2 + (FLOOR * g['v'])**2); v = residuals(p, g, 'wave', M_FIELD, FLOOR)[:len(w)] * w + g['v']
        g = dict(g); g['v'] = np.maximum(v + rng.normal(size=len(w)) * w, 1.); g['e'] = np.sqrt(np.maximum(w**2 - (FLOOR * g['v'])**2, .25))
    o = dict(name=g['name'], hubble_type=g['hubble_type'], quality=g['quality'], distance_method=g['distance_method'], points=len(g['r']), vmax=float(g['v'].max()))
    o['chi2_wave'], o['p_wave'] = fit(g, 'wave', M_FIELD, FLOOR, **GRID); o['chi2_nfw'], o['p_nfw'] = fit(g, 'nfw', None, FLOOR); o['chi2_visible'], _ = fit(g, 'visible', None, FLOOR); P, X = {}, {}
    def probe(l):
        l = round(float(l), 3)
        if l not in P: P[l], X[l] = fit(g, 'wave', 10**l, FLOOR, **GRID)
    if CHECK: b = MAIN[g['name']]['log_own']; [probe(l) for l in (np.log10(M_FIELD), b - .05, b, b + .05)]
    else:
        for l in LM: probe(l)
        for h in (.1, .05): b = min(P, key=P.get); probe(b - h); probe(b + h)
    P[MW] = min(o['chi2_wave'], P.get(MW, 1e99)); X.setdefault(MW, o['p_wave']); b = min(P, key=P.get)
    return dict(o, log_own=b, chi2_own=P[b], p_own=X[b], profile={str(k): v for k, v in sorted(P.items())})


if __name__ == '__main__':
    t = time.time()
    with Pool(int(os.environ.get('CORES', 6))) as pool: R = list(pool.imap_unordered(one, sorted(load(), key=lambda g: -len(g['r']))))
    json.dump(R, open(RAW + f'sparc_{NAME}.json', 'w')); d = np.array([q['chi2_wave'] - q['chi2_own'] for q in R])
    print(f'{NAME}: {(d > 16).sum()} of {len(d)} galaxies contradict, {time.time() - t:.0f} s')
