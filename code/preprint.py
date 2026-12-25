"""Builds ../preprint.html from the result tables (print to PDF with print_pdf.js)."""
import csv
read = lambda n: list(csv.DictReader(open(f'../results/{n}.csv')))
Z = {r['quantity']: float(r['value']) for r in read('ground_state')}
fmt = lambda x, d=0: f'{x:.{d}f}'
def span(R, k, d=0):
    v = [float(r[k]) for r in R]
    a, b = fmt(min(v), d), fmt(max(v), d)
    return a if a == b else f'{a}–{b}'
pick = lambda R, **k: [r for r in R if all(float(r[q]) == v if isinstance(v, (int, float)) else r[q] == v for q, v in k.items())]
compact = read('sphere_compact_10') + read('sphere_compact_20')
wide, halo, dd, scan = read('sphere_wide'), read('sphere_halo'), read('three_d'), read('sphere_width_scan')
reflecting = read('sphere_control_reflecting')
fc, fw = read('sphere_control_fine_compact'), read('sphere_control_fine_wide')
clock, sg, wells = read('clock_source'), read('stars_gas'), read('wall_vs_well')
d_compact, d_wide = pick(dd, width_kpc=12), pick(dd, width_kpc=80)
walls = pick(wells, kind='wall')
assert len(compact) == 48 and len(d_compact) == 6 and len(d_wide) == 6
inj = [r for r in clock if r['kind'] == 'inject' and float(r['clock_drop_ppm']) > 0 and float(r['strength']) >= 150]
inj0 = [r for r in clock if r['kind'] == 'inject' and float(r['clock_drop_ppm']) == 0 and float(r['strength']) >= 150]
red = lambda A, M: [r for r in clock if r['kind'] == 'redistribute' and float(r['strength']) == A and float(r['initial_field_1e9']) == M]
hits = lambda R: sum(float(r['dev_eilers']) <= 10 for r in R)
damp = [float(r['fluct_M8_9to13']) for r in sg]
def row(name, R):
    return (f'<tr><td>{name}<td>{len(R)}<td>{hits(R)}<td>{span(R, "dev_eilers", 1)}<td>{span(R, "dev_ou", 1)}<td>{span(R, "dev_jiao", 1)}'
            f'<td>{span(R, "v50")}<td>{span(R, "fluct_M8", 2)}<td>{span(R, "sigma_r")}<td>{span(R, "held_percent")}')
table = lambda z: '<table><tr><th>Start<th>Runs<th>Dev. ≤ 10%<th>Dev. Eilers (%)<th>Dev. Ou (%)<th>Dev. Jiao (%)<th>v(50 kpc)<th>Fluctuation M(&lt;8 kpc)<th>σ<sub>R</sub><th>held (%)' + ''.join(z) + '</table>'
cmp = {(r['fitted_to'], r['model']): r for r in read('model_comparison')}
flat = float(cmp['eilers', 'constant']['dev_eilers'])
unique_wide = [r for r in wide if float(r['disorder']) > 0] + [r for r in wide if float(r['disorder']) == 0][:1]
below = lambda R: sum(float(r['dev_eilers']) < flat for r in R)
def cmp_row(name, key):
    one = lambda x: fmt(float(x), 1)
    q = [cmp[d, key] for d in ('eilers', 'ou', 'jiao')]
    return (f'<tr><td>{name}' + ''.join(f'<td>{one(r["dev_" + r["fitted_to"]])}' for r in q)
            + ''.join(f'<td>{one(q[0]["dev_" + d])}' for d in ('ou', 'jiao')) + f'<td>{q[0]["v50"]}<td>{min(int(r["v50"]) for r in q)}–{max(int(r["v50"]) for r in q)}')
html = f'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>A single standing wave in the Milky Way needs a calm, compact beginning</title><style>
@page{{size:A4;margin:21mm 20mm}}body{{font:10.3pt/1.45 "DejaVu Serif",Georgia,serif;color:#111;margin:0}}h1{{font-size:18pt;line-height:1.2;margin:0 0 6pt}}h2{{font-size:12.5pt;margin:16pt 0 4pt;break-after:avoid}}p{{margin:0 0 7pt}}
.a{{background:#f3f3ef;padding:9pt 11pt;margin:10pt 0}}.m{{color:#444;font-size:9pt}}table{{border-collapse:collapse;width:100%;font:7.2pt/1.3 "DejaVu Sans",sans-serif;margin:6pt 0 4pt;break-inside:avoid}}td,th{{border-bottom:.5pt solid #bbb;padding:3pt 4pt;text-align:right;vertical-align:bottom}}td:first-child,th:first-child{{text-align:left}}td:not(:first-child){{white-space:nowrap}}
figure{{margin:8pt 0;break-inside:avoid}}img{{width:100%}}figcaption,.c{{font-size:8.6pt;color:#333;margin-bottom:9pt}}math{{font-size:11.5pt}}.g{{text-align:center;margin:6pt 0 9pt}}li{{margin-bottom:3pt}}.q li{{font-size:9pt}}a{{color:inherit}}</style>
<h1>A single standing wave in the Milky Way needs a calm, compact beginning</h1>
<p>H.G.O. Dillenberg · dillenberg.net<br><span class="m">Preprint, not peer reviewed. Version 1.1, December 2026. English version of the German original. New in 1.1: comparison with a standard dark matter halo (Table 1), a stricter yardstick and one more bound on the particle mass. Model and runs are unchanged.</span></p>
<div class="a"><p style="margin:0"><b>Abstract.</b> We test whether a single, permanently standing wave of a very light field, instead of a cloud of particles, can explain the rotation of the Milky Way out to 25 kpc. We solve the Schrödinger–Poisson equation in the gravitational field of the visible matter. With two fitted values (field mass {fmt(Z['M_1e9'])}·10⁹ solar masses, particle mass {fmt(Z['m_1e24_eV'], 2)}·10⁻²⁴ eV), the wave at rest deviates by {fmt(Z['dev_eilers'], 1)}% from the fitted rotation curve and by {fmt(Z['dev_ou'], 1)}% and {fmt(Z['dev_jiao'], 1)}% from two later Gaia analyses that were not fitted. A standard dark matter halo (NFW) with two fitted values does better on the fitted curve (0.4%) and at 50 kpc; the wave does better on the two later analyses. The history is decisive. If the field collapses from a wide start (80 kpc), the wave still fluctuates after billions of years and gives test stars a radial velocity spread of {span([r for r in wide if float(r['disorder']) <= .2], 'sigma_r')} km/s. If it starts compact (10–14 kpc), the spread is {span(compact, 'sigma_r')} km/s. Full 3D runs give {span(d_wide, 'sigma_r')} and {span(d_compact, 'sigma_r')} km/s. The model provides too little gravity at 50 kpc, and its particle mass lies far below known lower bounds for a field that makes up all dark matter.</p></div>

<h2>1. Question and context</h2>
<p>Stars in the Milky Way orbit faster than the visible matter alone allows. The question of this work arose independently of the literature: can <i>one single</i> standing wave carry the whole galaxy, and does its cause lie in the past rather than in the present?</p>
<p>A search in December 2026 found the following precursors. Sin (preprint 1992, PRD 1994) described the halo of a galaxy as one single matter wave [13]. Ji and Sin added the visible matter in 1994 and arrived at particle masses around 3·10⁻²⁴ eV [14]; both use states with nodes, for other galaxies. Arbey et al. used the nodeless ground state in 2001 [15]. Under the name <i>fuzzy dark matter</i> the field has been known since 2000 [1–3]. Guzmán and Ureña-López showed that very different beginnings lead to the ground state [16]; Church et al. studied how fluctuations of the field heat the disc stars of the Milky Way [4]. The standing wave, the equation and the heating are therefore not new.</p>
<p>What was not found is a comparison of how calm the stars of the Milky Way stay depending on whether such a galaxy-wide wave collapses from a wide start or begins compact. This is the contribution of this work. The search was limited and does not exclude overlooked work.</p>

<h2>2. Model</h2>
<div class="g"><math display="block"><mi>i</mi><mfrac><mrow><mo>∂</mo><mi>ψ</mi></mrow><mrow><mo>∂</mo><mi>t</mi></mrow></mfrac><mo>=</mo><mo>−</mo><mfrac><mi>ν</mi><mn>2</mn></mfrac><msup><mo>∇</mo><mn>2</mn></msup><mi>ψ</mi><mo>+</mo><mfrac><mrow><mi>Φ</mi><mo>+</mo><msub><mi>Φ</mi><mi>s</mi></msub></mrow><mi>ν</mi></mfrac><mi>ψ</mi><mo>,</mo><mspace width="1.6em"/><msup><mo>∇</mo><mn>2</mn></msup><mi>Φ</mi><mo>=</mo><mn>4</mn><mi>π</mi><mi>G</mi><msup><mrow><mo>|</mo><mi>ψ</mi><mo>|</mo></mrow><mn>2</mn></msup><mo>,</mo><mspace width="1.6em"/><mi>ν</mi><mo>=</mo><mfrac><mi>ℏ</mi><mi>m</mi></mfrac></math></div>
<p>|ψ|² is the density of the field and Φ<sub>s</sub> the fixed gravitational potential of the visible matter: bulge (10·10⁹ solar masses, scale 0.4 kpc), disc (50·10⁹, 3.3 kpc) and black hole (4.3·10⁶). The sum agrees with common estimates [5].</p>
<p><b>Spherical runs.</b> Crank–Nicolson scheme for u = rψ, domain out to 400 or 1,000 kpc, time step 2.4 Myr, absorbing outer boundary, duration 13.3 Gyr. The start is a Gaussian field ψ ∝ exp(−r²/2W²) of width W. A fraction U of the mass sits in twelve random modes and is called disorder here. Mass and width of the initial fields were chosen after preliminary runs so that roughly the required mass ends up in the galaxy; the success rates therefore hold only for this selection. <b>3D runs.</b> Fourier scheme on 72³ or 96³ points in boxes of 240 or 400 kpc, with a flat disc.</p>
<p><b>Stars.</b> During the last 4 Gyr, 500 (spherical) or 1,200 (3D) test stars are followed, started on circular orbits of the mean gravity. σ<sub>R</sub> is the root mean square of their radial velocity at the end. “Held” means: less than one and a half times as far out as at the start. The comparison range is 30–55 km/s, which a recent review adopts for giant stars of the disc [6].</p>
<p><b>Measurements.</b> The fit uses only seven rounded points following Eilers et al. [7]. Ou et al. [8] and Jiao et al. [9] serve as a check but are not independent, since they measure the same galaxy and partly similar stars. All deviations are root mean square relative deviations of the speed, not weighted by measurement errors.</p>

<h2>3. The wave at rest</h2>
<p>The lowest state with {fmt(Z['M_1e9'])}·10⁹ solar masses and m = {fmt(Z['m_1e24_eV'], 2)}·10⁻²⁴ eV falls to half its density at {fmt(Z['half_density_kpc'], 1)} kpc. It contains {fmt(Z['M25_1e9'])}·10⁹ solar masses within 25 kpc (Fig. 1). Over 4 Gyr its density changes by at most {fmt(100 * Z['density_change_4gyr_forward'], 1)}% of the peak density, whether computed forwards or backwards in time. Without any gravity, only {fmt(Z['M25_no_gravity_after_0.5gyr'])}·10⁹ solar masses would remain within 25 kpc after 0.5 Gyr. The wave thus holds itself together.</p>
<figure><img src="figures/fig1_rotation_curve.svg"><figcaption><b>Fig. 1.</b> Rotation curve with the wave at rest. Only the filled circles are fitted. At 50 kpc the model lies below the measurement, at {fmt(Z['v50'])} km/s.</figcaption></figure>

<p><b>Comparison with the usual model.</b> Table 1 sets the wave against a dark matter halo of the NFW form [17], also with two fitted values (mass and concentration), and against a constant speed with one. The visible matter is the same in all cases. On the points following Eilers et al. the NFW halo is clearly better, and it also meets the measured 180 ± 32 km/s at 50 kpc [10]. On the analyses of Ou et al. and Jiao et al., which fall more steeply outside, the wave is better, even if the halo is fitted to them. The halo then needs a concentration of about {float(cmp['ou', 'nfw']['fit_2']):.0f}, and {float(cmp['eilers', 'nfw']['fit_2']):.0f} for Eilers et al.; simulations without gas and stars give about 9 for such masses [18]. Ou et al. also find that a cored profile describes their curve better than a generalised NFW profile [8]. The comparison does not decide between the models: it ignores measurement errors, fixes the visible matter, and the seven points following Eilers et al. lie on a straight line by construction.</p>
<table><tr><th>Model<th>Fitted to Eilers: dev. (%)<th>Fitted to Ou: dev. (%)<th>Fitted to Jiao: dev. (%)<th>Eilers fit against Ou (%)<th>Eilers fit against Jiao (%)<th>v(50 kpc), Eilers fit<th>v(50 kpc), all fits{cmp_row('wave at rest (2 values)', 'wave')}{cmp_row('NFW halo (2 values)', 'nfw')}{cmp_row('constant speed (1 value)', 'constant')}</table>
<p class="c"><b>Table 1.</b> Three descriptions of the rotation curve with the same visible matter. Speed in km/s.</p>

<h2>4. The history decides</h2>
{table([row('compact: 165/185·10⁹, W = 10–14 kpc, U = 0.1/0.2', compact)] + [row(f'wide: 400·10⁹, W = 80 kpc, U = {fmt(U, 1)}', pick(wide, disorder=U)[:1 if U == 0 else None]) for U in (0., .1, .2, .5, 1.)] + [row('very wide: 700·10⁹, W = 300 kpc, U = 0.1', halo)])}
<p class="c"><b>Table 2.</b> Spherical runs, range over all runs. Initial field in solar masses, speed and σ<sub>R</sub> in km/s.</p>
<p>A disordered field disperses. A calm field starting wide does form a wave with a suitable rotation curve, but this wave keeps breathing inside and stirs up the stars. If the field starts compact, the curve is matched to 10% or better in {hits(compact)} of {len(compact)} runs, and the stars stay calm. In the scan over the initial width, the spread rises from {span(pick(scan, width_kpc=12), 'sigma_r')} km/s at 12 kpc to {span(pick(scan, width_kpc=60), 'sigma_r')} km/s at 60 kpc.</p>
<p>The limit of 10% is loose: a constant speed already deviates by only {fmt(flat, 1)}% from the points following Eilers et al. Below this stricter mark lie {below(compact)} of {len(compact)} compact runs and {below(unique_wide)} of {len(unique_wide)} wide ones (400·10⁹). The rotation curve alone is therefore weak evidence; the difference between the two beginnings shows in the calm of the stars.</p>
<figure><img src="figures/fig2_velocity_spread.svg"><figcaption><b>Fig. 2.</b> Radial velocity spread of the test stars against the initial width of the field. Spherical runs: only those with U ≤ 0.2 and at most 10% deviation from the rotation curve. 3D: all runs.</figcaption></figure>
<figure><img src="figures/fig3_breathing.svg"><figcaption><b>Fig. 3.</b> Mass of the field within 8 kpc for a compact start (185·10⁹ solar masses, 12 kpc) and a wide start (400·10⁹, 80 kpc), both with U = 0.1.</figcaption></figure>
<p><b>Full 3D runs.</b> The difference persists without spherical symmetry. Among the compact starts, the oval field does worst.</p>
<table><tr><th>Start (3D)<th>Runs<th>Dev. Eilers (%)<th>Fluctuation M(&lt;8 kpc)<th>σ<sub>R</sub><th>of which oval<th>held (%)
<tr><td>compact: 175·10⁹, 12 kpc<td>{len(d_compact)}<td>{span(d_compact, 'dev_eilers', 1)}<td>{span(d_compact, 'fluct_M8', 2)}<td>{span(d_compact, 'sigma_r')}<td>{span(pick(d_compact, shape='oval'), 'sigma_r')}<td>{span(d_compact, 'held_percent')}
<tr><td>wide: 400·10⁹, 80 kpc<td>{len(d_wide)}<td>{span(d_wide, 'dev_eilers', 1)}<td>{span(d_wide, 'fluct_M8', 2)}<td>{span(d_wide, 'sigma_r')}<td>{span(pick(d_wide, shape='oval'), 'sigma_r')}<td>{span(d_wide, 'held_percent')}</table>
<p class="c"><b>Table 3.</b> 3D runs with U = 0 to 0.2. Speed and σ<sub>R</sub> in km/s.</p>
<p><b>Controls.</b> With a frozen wave σ<sub>R</sub> stays below 0.1 km/s, so the spread comes from the fluctuation. Doubled resolution gives {span(fc, 'sigma_r')} (compact, U = 0.2, 12 kpc, 185·10⁹) and {span(fw, 'sigma_r')} km/s (wide, U = 0.2). With a reflecting instead of an absorbing boundary, the compact start gives {span(reflecting, 'sigma_r')} km/s.</p>

<h2>5. Rejected routes</h2>
<ul><li><b>Wall instead of well.</b> If only a wall at the edge holds the stars back, their circular speed deviates by {span(walls, 'dev_speed')}%, with σ<sub>R</sub> = {span(walls, 'sigma_r')} km/s. The hold must be spread over the whole galaxy.</li>
<li><b>Black hole as a clock.</b> If a source at the centre feeds in field and its frequency drops by 0.52 millionths, a wave grows in all {len(inj)} runs with sufficient strength ({span(inj, 'M25_1e9')}·10⁹ solar masses within 25 kpc, {hits(inj)} of them with at most 10% deviation). With a fixed frequency it stays at {span(inj0, 'M25_1e9')}·10⁹ and no run matches. The energy is supplied from outside; the hole itself contains tens of thousands of times too little. If the source only rearranges existing field, it does not help reliably: with an initial field of 250·10⁹, {hits(red(150, 250))} of 10 runs match (without source {hits(red(0, 250))}); with 400·10⁹, {hits(red(150, 400))} of 10 (without source {hits(red(0, 400))}).</li>
<li><b>Damping by stars and gas.</b> If the disc responds as live matter, the fluctuation within 8 kpc only falls from {fmt(damp[1], 2)} to {fmt(min(damp[2:]), 2)}–{fmt(max(damp[2:]), 2)}. In some of these runs part of the disc is ejected early; they count only as a rough test.</li>
<li><b>Hawking radiation</b> of the central hole supplies about 10⁻²⁴ joules in 13 Gyr, while the rest energy (Mc²) of the field is about 10⁵⁸ joules.</li></ul>

<h2>6. Limits and open problems</h2>
<ul><li><b>The beginning is assumed.</b> A compact field already resembles the finished wave. This work does not explain why it began that way. That a compact field stays calm is therefore not surprising in itself. The work only shows that in this model the stars become too restless if the field collapses from a wide start.</li>
<li><b>Gravity is missing at 50 kpc.</b> The compact start gives {span(compact, 'v50')} km/s, while 180 ± 32 is measured [10]. Stellar streams require about 377·10⁹ solar masses in total there [6]; the model has {span(compact, 'M50_total_1e9')}·10⁹. More and wider field narrows the gap but makes the stars too restless (Table 2, last row).</li>
<li><b>The particle mass is very small.</b> For a field that makes up all dark matter, observations give lower bounds of 2·10⁻²⁰ eV (Lyman-α forest [11]) and 3·10⁻¹⁹ eV (dwarf galaxies [12]); the heating of the Milky Way disc implies more than 0.6·10⁻²² eV [4]. Rotation curves of 175 other galaxies disfavour 10⁻²⁴ to 10⁻²⁰ eV for all dark matter, if the relation between wave and halo found in simulations holds [19]. The value needed here lies about 60 times below the bound from disc heating and about 20,000 times or more below the two strictest ones. As long as these bounds hold, the model is not tenable as an explanation of all dark matter.</li>
<li><b>The outer decline is disputed.</b> Whether the rotation curve really falls as steeply as in [8, 9] is open [6]. Other models with limited mass also fall off outside.</li>
<li><b>One galaxy only.</b> Other galaxies, the cosmic microwave background and structure formation are not treated.</li>
<li><b>Simplifications.</b> Newtonian gravity, fixed visible matter, simplified mass distribution, test stars without back-reaction, few 3D runs on a coarse grid.</li></ul>

<h2>7. Testable statements</h2>
<p>First, the model requires the circular speed to keep falling beyond about 25 kpc, to {span(compact, 'v50')} km/s at 50 kpc. If a clearly higher value is confirmed there, the model is refuted in this form. The NFW halo of Table 1 gives {cmp["jiao", "nfw"]["v50"]}–{cmp["eilers", "nfw"]["v50"]} km/s there, so a precise measurement at 50 kpc can separate the two. Second, the field inside the galaxy may hardly fluctuate today, otherwise the disc stars would be more restless than observed.</p>

<h2>Data, code and tools</h2>
<p>All results come from the accompanying scripts (folder <i>code</i>); tables and numbers in this text are generated from them. The question and the guiding ideas (one single standing wave, cause in the past) are by H.G.O. Dillenberg. Programming, calculations, literature search, draft text and translation were done with the help of the AI system Claude (Anthropic). Responsibility for the content lies with H.G.O. Dillenberg.</p>
<h2>References</h2><ol class="q">
<li>Hu, Barkana, Gruzinov (2000), Cold and Fuzzy Dark Matter, PRL 85, 1158. arXiv:astro-ph/0003365</li>
<li>Schive, Chiueh, Broadhurst (2014), Cosmic Structure as the Quantum Interference of a Coherent Dark Wave, Nature Physics. arXiv:1406.6586</li>
<li>Hui, Ostriker, Tremaine, Witten (2017), Ultralight scalars as cosmological dark matter, PRD 95, 043541. arXiv:1610.08297</li>
<li>Church, Ostriker, Mocz (2019), Heating of Milky Way disc Stars by Dark Matter Fluctuations in Cold Dark Matter and Fuzzy Dark Matter Paradigms, MNRAS 485, 2861. arXiv:1809.04744</li>
<li>Bland-Hawthorn, Gerhard (2016), The Galaxy in Context, ARA&amp;A 54, 529. arXiv:1602.07702</li>
<li>Melchiorri, Ruchika (2026), The Rotation Curve of the Milky Way: State of the Art, the Keplerian Decline Debate, and Implications for Dark Matter. arXiv:2608.10189</li>
<li>Eilers, Hogg, Rix, Ness (2019), The Circular Velocity Curve of the Milky Way from 5 to 25 kpc, ApJ 871, 120. arXiv:1810.09466</li>
<li>Ou, Eilers, Necib, Frebel (2023), The dark matter profile of the Milky Way inferred from its circular velocity curve. arXiv:2303.12838</li>
<li>Jiao et al. (2023), Detection of the Keplerian decline in the Milky Way rotation curve, A&amp;A. arXiv:2309.00048</li>
<li>Ablimit, Zhao (2017), The Milky Way's circular velocity curve and its constraint on the Galactic mass with RR Lyrae stars, ApJ 846, 10. arXiv:1708.00170</li>
<li>Rogers, Peiris (2021), Strong bound on canonical ultra-light axion dark matter from the Lyman-alpha forest. arXiv:2007.12705</li>
<li>Dalal, Kravtsov (2022), Not so fuzzy: excluding FDM with sizes and stellar kinematics of ultra-faint dwarf galaxies. arXiv:2203.05750</li>
<li>Sin (preprint 1992, PRD 1994), Late-time phase transition and the galactic halo as a Bose liquid, PRD 50, 3650. arXiv:hep-ph/9205208</li>
<li>Ji, Sin (1994), Late-time phase transition and the galactic halo as a Bose liquid. II. The effect of visible matter, PRD 50, 3655. arXiv:hep-ph/9409267</li>
<li>Arbey, Lesgourgues, Salati (2001), Quintessential Haloes around Galaxies, PRD 64, 123528. arXiv:astro-ph/0105564</li>
<li>Guzmán, Ureña-López (2006), Gravitational cooling of self-gravitating Bose-Condensates, ApJ 645, 814. arXiv:astro-ph/0603613</li>
<li>Navarro, Frenk, White (1997), A Universal Density Profile from Hierarchical Clustering, ApJ 490, 493. arXiv:astro-ph/9611107</li>
<li>Dutton, Macciò (2014), Cold dark matter haloes in the Planck era: evolution of structural parameters for Einasto and NFW profiles, MNRAS 441, 3359. arXiv:1402.7073</li>
<li>Bar, Blum, Sun (2022), Galactic rotation curves versus ultralight dark matter: A systematic comparison with SPARC data, PRD 105, 083015. arXiv:2111.03070</li></ol>'''
open('../preprint.html', 'w').write(html)
