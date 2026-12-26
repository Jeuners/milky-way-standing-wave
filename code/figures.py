"""Creates the figures from the CSV files and the model. figures.py: English, figures.py de: German (fig*_de)."""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import *
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'path', 'axes.edgecolor': '#888', 'font.family': 'DejaVu Sans'})
W, D, T = '#0f8a7c', '#b4482a', '#333333'
DE = {
    'distance from the centre (kpc)': 'Abstand vom Zentrum (kpc)',
    'circular speed (km/s)': 'Umlauftempo (km/s)',
    'with wave': 'mit Welle',
    'visible matter only': 'nur sichtbare Materie',
    'Eilers et al. 2019 (fitted)': 'Eilers u. a. 2019 (angepasst)',
    'Ou et al. (not fitted)': 'Ou u. a. (nicht angepasst)',
    'Jiao et al. (not fitted)': 'Jiao u. a. (nicht angepasst)',
    'Ablimit and Zhao 2017 (not fitted)': 'Ablimit und Zhao 2017 (nicht angepasst)',
    'Gaia,\nat 8 kpc': 'Gaia,\nbei 8 kpc',
    'spherical runs': 'Kugelrechnung',
    '3D, visible matter fixed (as in v1.1)': '3D, sichtbare Materie fest (wie in 1.1)',
    '3D, visible matter moves': '3D, sichtbare Materie beweglich',
    'initial width of the field (kpc)': 'Breite des Feldes am Anfang (kpc)',
    'radial velocity spread of stars (km/s)': 'radiale Unruhe der Sterne (km/s)',
    'time (Gyr)': 'Zeit (Mrd. Jahre)',
    'field within 8 kpc\n(10⁹ solar masses)': 'Feld innerhalb 8 kpc\n(Mrd. Sonnenmassen)',
    'visible matter moves': 'sichtbare Materie beweglich',
    'visible matter fixed (v1.1)': 'sichtbare Materie fest (1.1)',
    'radial velocity spread (km/s)': 'radiale Unruhe (km/s)',
    'measured, Melnik et al.': 'gemessen, Melnik u. a.',
    'measured, Sun et al.': 'gemessen, Sun u. a.',
    'wide start': 'aus der Weite',
    'compact start': 'gebündelt',
    'compact, strongly oval': 'gebündelt, stark oval',
}
LANG = '_de' if 'de' in sys.argv[1:] else ''
t = lambda x: DE[x] if LANG else x
read = lambda n: list(csv.DictReader(open(f'../results/{n}.csv')))
Z = {r['quantity']: float(r['value']) for r in read('ground_state')}
K = Sphere(L=150., N=2500, m=Z['m_1e24_eV'] * 1e-24)
u = K.ground_state(Z['M_1e9'])
Mr = K.potential(u[:, None] + 0j)[1][:, 0]
r = np.linspace(1.5, 52, 300)
f, a = plt.subplots(figsize=(6.6, 3.5))
a.plot(r, np.sqrt(v2_visible(r) + G * np.interp(r, K.r, Mr) / r), color=W, lw=2)
a.plot(r, np.sqrt(v2_visible(r)), color='#777', lw=1.5, ls='--')
a.plot(*EILERS.T, 'o', color=T, ms=5, label=t('Eilers et al. 2019 (fitted)'))
a.plot(*OU.T, 's', mfc='none', color=D, ms=4.5, label=t('Ou et al. (not fitted)'))
a.plot(*JIAO.T, '^', mfc='none', color='#4a5fa8', ms=4.5, label=t('Jiao et al. (not fitted)'))
a.errorbar([50], [180], [31.92], fmt='D', color=T, ms=5, capsize=3, label=t('Ablimit and Zhao 2017 (not fitted)'))
a.text(33, 175, t('with wave'))
a.text(33, 100, t('visible matter only'))
a.set(xlabel=t('distance from the centre (kpc)'), ylabel=t('circular speed (km/s)'), ylim=(0, 260), xlim=(0, 53))
a.legend(frameon=False, loc='lower left', fontsize=8)
f.tight_layout(); f.savefig(f'../figures/fig1_rotation_curve{LANG}.svg'); f.savefig(f'../figures/fig1_rotation_curve{LANG}.png', dpi=200)
f, a = plt.subplots(figsize=(6.6, 3))
a.axhspan(31, 35, color='#d2d2cc', lw=0)
a.text(104, 37, t('Gaia,\nat 8 kpc'), va='bottom', fontsize=8)
for n in ('sphere_width_scan', 'sphere_compact_10', 'sphere_compact_20', 'sphere_wide'):
    q = [x for x in read(n) if float(x['disorder']) <= .2 and float(x['dev_eilers']) <= 10]
    a.plot([float(x['width_kpc']) for x in q], [float(x['sigma_r']) for x in q], 'o', color=W, ms=4.5, alpha=.6, label=t('spherical runs') if 'wide' in n else None)
q = [x for x in read('three_d_moving') if float(x['dt']) == .005]
for vis, c, k, l in (('fixed', '#aaa', 1.05, t('3D, visible matter fixed (as in v1.1)')), ('moving', D, 1.12, t('3D, visible matter moves'))):
    p = [x for x in q if x['visible'] == vis]
    a.plot([float(x['width_kpc']) * k for x in p], [float(x['sigma_r']) for x in p], 'D', color=c, mfc='none', ms=5, label=l)
a.set(xlabel=t('initial width of the field (kpc)'), ylabel=t('radial velocity spread of stars (km/s)'), xscale='log', xlim=(7, 150), ylim=(0, 100))
a.set_xticks([8, 12, 18, 27, 40, 80]); a.set_xticklabels([8, 12, 18, 27, 40, 80]); a.minorticks_off()
a.legend(frameon=False, loc='upper left', fontsize=8)
f.tight_layout(); f.savefig(f'../figures/fig2_velocity_spread{LANG}.svg'); f.savefig(f'../figures/fig2_velocity_spread{LANG}.png', dpi=200)
v = np.array([[float(y) for y in x.values()] for x in read('time_series')])
f, a = plt.subplots(figsize=(6.6, 2.8))
a.plot(v[:, 0], v[:, 2], color='#999', lw=1); a.plot(v[:, 0], v[:, 1], color=W, lw=1.8)
a.legend([t('wide start'), t('compact start')], frameon=False, loc='upper right', ncol=2, fontsize=8)
a.set(xlabel=t('time (Gyr)'), ylabel=t('field within 8 kpc\n(10⁹ solar masses)'), xlim=(0, 13.4), ylim=(0, 175)); a.set_xticks(range(0, 14, 2))
f.tight_layout(); f.savefig(f'../figures/fig3_breathing{LANG}.svg'); f.savefig(f'../figures/fig3_breathing{LANG}.png', dpi=200)

# spread of the stars against radius, compared with published profiles from Gaia data
R = np.linspace(5, 11, 50); RS = np.linspace(7.5, 13.5, 50); mid = [6, 8, 10, 12]
f, axs = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
for a, vis, title in zip(axs, ('moving', 'fixed'), (t('visible matter moves'), t('visible matter fixed (v1.1)'))):
    for x in [x for x in q if x['visible'] == vis]:
        wide, strong = float(x['width_kpc']) > 50, x['axes'].startswith('1.5')
        a.plot(mid, [float(x[f'sigma_r_std_{m - 1}_{m + 1}']) for m in mid], color=D if wide else '#c9a227' if strong else W, lw=1, alpha=.65)
    a.plot(R, 44 * np.exp(-R / 22.3), color=T, lw=2.4); a.plot(RS, 34.18 * np.exp(-(RS - 8.34) / 20.31), color=T, lw=2.4, ls='--')
    a.set(xlabel=t('distance from the centre (kpc)'), xlim=(5, 13.6), ylim=(0, 140)); a.set_title(title, fontsize=9, loc='left')
axs[0].set_ylabel(t('radial velocity spread (km/s)'))
H = [plt.Line2D([], [], color=c, lw=w, ls=l) for c, w, l in ((T, 2.4, '-'), (T, 2.4, '--'), (D, 1.4, '-'), (W, 1.4, '-'), ('#c9a227', 1.4, '-'))]
f.legend(H, [t('measured, Melnik et al.'), t('measured, Sun et al.'), t('wide start'), t('compact start'), t('compact, strongly oval')], frameon=False, loc='lower center', ncol=3, fontsize=8)
f.tight_layout(rect=(0, .13, 1, 1)); f.savefig(f'../figures/fig4_spread_by_radius{LANG}.svg'); f.savefig(f'../figures/fig4_spread_by_radius{LANG}.png', dpi=200)

# version 1.3: oscillation time wanted by other galaxies
DE.update({'preferred oscillation time (years)': 'bevorzugte Schwingungsdauer (Jahre)', 'highest measured speed (km/s)': 'größtes gemessenes Tempo (km/s)', 'compatible': 'verträglich', 'contradicts': 'widerspricht', 'Milky Way\nvalue': 'Wert der\nMilchstraße',
           'wave, Milky Way clock': 'Welle, Takt der Milchstraße', 'wave, own clock': 'Welle, eigener Takt', 'NFW halo': 'NFW-Halo', 'radius (kpc)': 'Abstand (kpc)', 'speed (km/s)': 'Tempo (km/s)', 'dwarf galaxy': 'Zwerggalaxie', 'large galaxy': 'große Galaxie'})
q = read('sparc_fits'); ty = lambda l: 4.135667696e-15 / 3.15576e7 / 10 ** l; lm = ty(np.array([float(x['log_own_mass']) for x in q])); vm = np.array([float(x['vmax']) for x in q]); bad = np.array([float(x['chi2_wave']) - float(x['chi2_wave_own_mass']) > 16 for x in q])
f, axs = plt.subplots(1, 3, figsize=(6.8, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1, 1])); a = axs[0]
a.scatter(lm[~bad], vm[~bad], s=11, color='#9aa5ad', label=t('compatible')); a.scatter(lm[bad], vm[bad], s=13, color=D, marker='D', label=t('contradicts')); a.axvline(ty(np.log10(M_FIELD)), color=W, lw=1.8)
a.text(ty(np.log10(M_FIELD)) * .8, 420, t('Milky Way\nvalue'), color=W, fontsize=7, va='center', ha='right'); a.set_xscale('log'); a.set_yscale('log'); a.set_yticks([20, 50, 100, 200, 400]); a.set_yticklabels([20, 50, 100, 200, 400]); a.minorticks_off(); a.set_ylim(6.5, 560); a.set_xlim(.35, 6e4); a.set_xticks([1, 10, 100, 1000, 10000]); a.set_xticklabels(['1', '10', '100', '1.000' if LANG else '1,000', '10.000' if LANG else '10,000'])
a.set_xlabel(t('preferred oscillation time (years)'), fontsize=7.5); a.set_ylabel(t('highest measured speed (km/s)'), fontsize=7.5); a.legend(frameon=False, fontsize=7, loc='lower right', handletextpad=.1)
for a, n, l in zip(axs[1:], ('DDO154', 'NGC2841'), ('dwarf galaxy', 'large galaxy')):
    e = [x for x in read('sparc_examples') if x['galaxy'] == n]; c = lambda k: [float(x[k]) for x in e]
    a.errorbar(c('r'), c('v'), c('err'), fmt='o', color=T, ms=2.5, lw=.7)
    H = [a.plot(c('r'), c(k), color=u, lw=1.6, ls=s)[0] for k, u, s in (('wave', W, '-'), ('wave_own_mass', '#4a5fa8', '--'), ('nfw', '#c9a227', '-.'))]
    a.set_title(f'{n}, {t(l)}', fontsize=7.5, loc='left'); a.set_xlabel(t('radius (kpc)'), fontsize=7.5); a.set_ylim(0, None)
axs[1].set_ylabel(t('speed (km/s)'), fontsize=7.5); [a.tick_params(labelsize=7) for a in axs]
f.legend(H, [t('wave, Milky Way clock'), t('wave, own clock'), t('NFW halo')], frameon=False, loc='lower center', ncol=3, fontsize=7.5)
f.tight_layout(rect=(0, .07, 1, 1)); f.savefig(f'../figures/fig5_other_galaxies{LANG}.svg'); f.savefig(f'../figures/fig5_other_galaxies{LANG}.png', dpi=200)
