"""Creates the figures from the CSV files and the model."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import *
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'path', 'axes.edgecolor': '#888', 'font.family': 'DejaVu Sans'})
W, D, T = '#0f8a7c', '#b4482a', '#333333'
read = lambda n: list(csv.DictReader(open(f'../results/{n}.csv')))
Z = {r['quantity']: float(r['value']) for r in read('ground_state')}
K = Sphere(L=150., N=2500, m=Z['m_1e24_eV'] * 1e-24)
u = K.ground_state(Z['M_1e9'])
Mr = K.potential(u[:, None] + 0j)[1][:, 0]
r = np.linspace(1.5, 52, 300)
f, a = plt.subplots(figsize=(6.6, 3.5))
a.plot(r, np.sqrt(v2_visible(r) + G * np.interp(r, K.r, Mr) / r), color=W, lw=2)
a.plot(r, np.sqrt(v2_visible(r)), color='#777', lw=1.5, ls='--')
a.plot(*EILERS.T, 'o', color=T, ms=5, label='Eilers et al. 2019 (fitted)')
a.plot(*OU.T, 's', mfc='none', color=D, ms=4.5, label='Ou et al. (not fitted)')
a.plot(*JIAO.T, '^', mfc='none', color='#4a5fa8', ms=4.5, label='Jiao et al. (not fitted)')
a.errorbar([50], [180], [31.92], fmt='D', color=T, ms=5, capsize=3, label='Ablimit and Zhao 2017 (not fitted)')
a.text(33, 175, 'with wave')
a.text(33, 100, 'visible matter only')
a.set(xlabel='distance from the centre (kpc)', ylabel='circular speed (km/s)', ylim=(0, 260), xlim=(0, 53))
a.legend(frameon=False, loc='lower left', fontsize=8)
f.tight_layout(); f.savefig('../figures/fig1_rotation_curve.svg'); f.savefig('../figures/fig1_rotation_curve.png', dpi=200)
f, a = plt.subplots(figsize=(6.6, 3))
a.axhspan(30, 55, color='#e6e6e2', lw=0)
a.text(97, 42, 'Milky Way,\ntypical', va='center', fontsize=8)
for n in ('sphere_width_scan', 'sphere_compact_10', 'sphere_compact_20', 'sphere_wide'):
    q = [x for x in read(n) if float(x['disorder']) <= .2 and float(x['dev_eilers']) <= 10]
    a.plot([float(x['width_kpc']) for x in q], [float(x['sigma_r']) for x in q], 'o', color=W, ms=4.5, alpha=.6, label='spherical runs' if 'wide' in n else None)
q = read('three_d')
a.plot([float(x['width_kpc']) * 1.04 for x in q], [float(x['sigma_r']) for x in q], 'D', color=D, mfc='none', ms=5.5, label='full 3D runs')
a.set(xlabel='initial width of the field (kpc)', ylabel='radial velocity spread of stars (km/s)', xscale='log', xlim=(7, 150), ylim=(0, 100))
a.set_xticks([8, 12, 18, 27, 40, 80]); a.set_xticklabels([8, 12, 18, 27, 40, 80]); a.minorticks_off()
a.legend(frameon=False, loc='upper left', fontsize=8)
f.tight_layout(); f.savefig('../figures/fig2_velocity_spread.svg'); f.savefig('../figures/fig2_velocity_spread.png', dpi=200)
v = np.array([[float(y) for y in x.values()] for x in read('time_series')])
f, a = plt.subplots(figsize=(6.6, 2.8))
a.plot(v[:, 0], v[:, 2], color='#999', lw=1); a.plot(v[:, 0], v[:, 1], color=W, lw=1.8)
a.legend(['wide start', 'compact start'], frameon=False, loc='upper right', ncol=2, fontsize=8)
a.set(xlabel='time (Gyr)', ylabel='field within 8 kpc\n(10⁹ solar masses)', xlim=(0, 13.4), ylim=(0, 175)); a.set_xticks(range(0, 14, 2))
f.tight_layout(); f.savefig('../figures/fig3_breathing.svg'); f.savefig('../figures/fig3_breathing.png', dpi=200)
