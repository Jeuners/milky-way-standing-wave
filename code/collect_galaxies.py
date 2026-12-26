"""Writes the tables of section 5 (../results/sparc_*.csv, andromeda.csv, clock_rule*.csv) from ../results/raw"""
import csv, json; from galaxies import *
def write(n, R):
    with open(RAW + f'../{n}.csv', 'w', newline='') as h: w = csv.DictWriter(h, R[0], lineterminator='\n'); w.writeheader(); w.writerows(R)
J = lambda n: json.load(open(RAW + n + '.json')); S = lambda n: {q['name']: q for q in J('sparc_' + n)}; r2 = lambda x: round(x, 2); GX = {g['name']: g for g in load()}
H, ST, F, X, K1, K2 = (S(n) for n in ('main', 'strict', 'fine', 'large_box', 'synthetic_1', 'synthetic_2')); assert set(H) == set(ST) == set(F) == set(X) == set(K1) == set(K2) == set(GX)
keys = sorted(set.intersection(*[set(q['profile']) for q in H.values()]), key=float); order = sorted(H, key=lambda n: (-H[n]['points'], n))
write('sparc_fits', [dict(galaxy=n, **{k: q[k] for k in ('hubble_type', 'quality', 'distance_method', 'points')}, vmax=round(q['vmax'], 1), field_mass_log=round(q['p_wave'][4], 3), chi2_wave=r2(q['chi2_wave']), chi2_wave_own_mass=r2(q['chi2_own']), log_own_mass=q['log_own'],
     chi2_nfw=r2(q['chi2_nfw']), chi2_visible=r2(q['chi2_visible']), chi2_wave_strict=r2(ST[n]['chi2_wave']), chi2_own_strict=r2(ST[n]['chi2_own']), chi2_wave_fine=r2(F[n]['chi2_wave']), chi2_own_fine=r2(F[n]['chi2_own']), chi2_wave_large_box=r2(X[n]['chi2_wave']), chi2_own_large_box=r2(X[n]['chi2_own']),
     diff_synthetic_1=r2(K1[n]['chi2_wave'] - K1[n]['chi2_own']), diff_synthetic_2=r2(K2[n]['chi2_wave'] - K2[n]['chi2_own']), **{'chi2_at_' + k: r2(q['profile'][k]) for k in keys}) for n, q in ((n, H[n]) for n in order)])
E = []
for n in ('DDO154', 'NGC2841'):
    g, q = GX[n], H[n]; w = np.sqrt(g['e']**2 + (.05 * g['v'])**2); c = [residuals(np.array(q['p_' + k]), g, kind, m)[:len(w)] * w + g['v'] for k, kind, m in (('wave', 'wave', M_FIELD), ('own', 'wave', 10**q['log_own']), ('nfw', 'nfw', None))]
    E += [dict(galaxy=n, r=g['r'][i], v=g['v'][i], err=g['e'][i], wave=r2(c[0][i]), wave_own_mass=r2(c[1][i]), nfw=r2(c[2][i])) for i in range(len(w))]
write('sparc_examples', E); T = {s: J('clock_rule_' + s) for s in 'AB'}; TF = J('clock_rule_A_fine'); W = lambda s: T[s]['fits_rule']
write('clock_rule', [dict(galaxy=n, predicted_from=s, chi2_rule=r2(W(s)[n][0]), chi2_rule_fine=r2(TF['fits_rule'][n][0]) if s == 'A' else '', chi2_same_clock=r2(H[n]['chi2_wave']), chi2_own=r2(min(H[n]['chi2_own'], W(s)[n][0])), chi2_nfw=r2(H[n]['chi2_nfw']), chi2_nfw_tuned=r2(T[s]['fits_nfw_tuned'][n][0])) for s in 'AB' for n in sorted(W(s)) if n in H])
write('clock_rule_values', [dict(tuned_on=s, nu0_over_milky_way=round(10**T[s]['rule'][0] / nu(M_FIELD), 4), exponent=round(T[s]['rule'][1], 4)) for s in 'AB'])
A = J('andromeda'); MW = str(round(float(np.log10(M_FIELD)), 4)); K = [k for k in A['milky_way_ou'] if k != '0']; best = {n: min(A[n][k][0] for k in K) for n in A}; joint = lambda n, o: r2(min(A[n][k][0] + A[o][k][0] for k in K) - best[n] - best[o])
write('andromeda', [dict(curve=n, chi2_same_clock=r2(q[MW][0]), chi2_own=r2(best[n]), chi2_nfw=r2(q['0'][0]), joint_cost_ou=joint(n, 'milky_way_ou'), joint_cost_jiao=joint(n, 'milky_way_jiao'), chi2_rule_A=r2(W('A')[n][0]) if n in W('A') else '', chi2_rule_B=r2(W('B')[n][0]) if n in W('B') else '') for n, q in A.items()])
print(len(H), 'galaxies,', len(A), 'cases for the Milky Way and Andromeda')
