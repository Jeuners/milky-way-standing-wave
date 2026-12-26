"""Milky Way and Andromeda, same procedure, clock scanned. -> ../results/raw/andromeda.json   (CORES=9 python3 run_andromeda.py)"""
import json, time; from multiprocessing import Pool; from galaxies import *
C = curves(); MW = str(round(float(np.log10(M_FIELD)), 4)); LM = [*np.round(np.arange(-25.4, -22.9, .1), 2), float(MW), 0]   # 0: NFW halo
CASES = {n: (*c, .05, 1) for n, c in C.items()}
for n in ('andromeda_corbelli', 'andromeda_chemin'): g, d = C[n]; CASES |= {n + '_to_30_kpc': (g, d[d[:, 0] < 30], .05, 1), n + '_errors_only': (g, d, 0., 1), n + '_visible_mass_twice_as_free': (g, d, .05, 2)}
def job(j):
    n, l = j; g, d, floor, width = CASES[n]
    return n, str(l), best_fit(residuals_big, (g, d, 'wave' if l else 'nfw', 10**l if l else None, floor, width), [-4] * 5 + [8], [4] * 5 + [14.5], np.arange(9.5, 13.6, .25), 2, 1e-3, 1e-5, 30)
if __name__ == '__main__':
    t = time.time(); R = {n: {} for n in CASES}
    with Pool(int(os.environ.get('CORES', 6))) as pool:
        for n, l, o in pool.imap_unordered(job, [(n, l) for n in CASES for l in LM], chunksize=2): R[n][l] = o
    json.dump(R, open(RAW + 'andromeda.json', 'w')); print(f'andromeda: {len(R)} cases, {time.time() - t:.0f} s')
