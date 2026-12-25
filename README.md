# A single standing wave in the Milky Way

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25628111-0f8a7c)](https://doi.org/10.5281/zenodo.25628111)

Can one standing wave of a very light field explain the rotation of the Milky Way? And what brings it to rest? This repository holds the preprint, the code and all results, including the runs that failed.

- [`preprint.pdf`](preprint.pdf): the preprint in English
- [`preprint_de.pdf`](preprint_de.pdf): the German original
- [Interactive simulation](https://claude.ai/artifact/J3z1m8aGRcbme4dPWN3j3L): try the wave yourself, change its start width and watch the stars (German and English)

![Radial velocity spread of stars against the initial width of the field](figures/fig2_velocity_spread.png)

**In short:** if the field starts compact, the wave settles and the stars stay calm. If it collapses from a wide start, the wave keeps fluctuating and stirs up the stars. A standard dark matter halo describes the older rotation curve and the speed at 50 kpc better, the wave describes the two newer Gaia curves better (Table 1 of the preprint). Still open are why the field began compact, the missing gravity at 50 kpc and the very small particle mass (section 6 of the preprint). Not peer reviewed.

## Contents

- `code/model.py`: equations, visible matter, measured points, spherical solver, test stars
- `code/runs_sphere.py`: all spherically symmetric runs and controls
- `code/run_3d.py`, `code/runs_3d.sh`: 3D runs of versions 1.0 and 1.1 (visible matter fixed)
- `code/run_3d_moving.py`, `code/runs_3d_moving.sh`: 3D runs of version 1.2 with [Jaxion](https://github.com/JaxionProject/jaxion), visible matter fixed or moving
- `code/ring_test.py`, `code/collect_3d.py`: which part of the field stirs the stars, comparison bins for the Gaia profiles
- `code/ground_state.py`: wave at rest, fit, stability forwards and backwards in time
- `code/comparison.py`: wave, NFW halo and constant speed fitted to the same data
- `code/clock_source.py`, `code/wall_vs_well.py`, `code/stars_gas.py`: rejected routes
- `code/time_series.py`, `code/figures.py`, `code/preprint.py`, `code/preprint_de.py`, `code/print_pdf.js`: figures and PDF
- `results/*.csv`: the numbers behind the preprint

## Reproduce

```bash
cd code && pip install -r requirements.txt && npm install playwright && npx playwright install chromium && bash run_all.sh
```

The 3D runs of version 1.2 are started separately with `bash runs_3d_moving.sh` and need Jaxion (commit 3d4f0d4) with JAX 0.6.0; about 20 minutes on an Apple M4. The other 3D runs take roughly 15 to 40 minutes depending on the machine, everything else a few minutes. All random numbers use fixed seeds.

## Columns

| Column | Meaning |
|---|---|
| `mass_1e9`, `width_kpc`, `disorder` | initial field: mass in 10⁹ solar masses, width, disordered fraction |
| `dev_*` | deviation from the measured rotation curve in per cent |
| `M25_1e9` | field mass within 25 kpc in 10⁹ solar masses |
| `v50`, `M50_total_1e9` | circular speed (km/s) and total mass at 50 kpc |
| `fluct_M8` | relative fluctuation of the field mass within 8 kpc during the last 4 Gyr |
| `sigma_r` | radial velocity spread of the test stars in km/s |
| `held_percent` | share of stars below 1.5 times their starting radius |

`results/model_comparison.csv` has its own columns: `fitted_to` (data set used for the fit), `model`, the fitted values, `dev_*` and `v50` as above.

`results/three_d_moving.csv` has more columns: `axes` (shape of the initial field), `visible` (visible matter fixed or moving), `sigma_z` (vertical spread), `*_start7_10` (stars that started at 7–10 kpc; `only_round`, `round_and_sloshing`, `round_and_oval`: stirred by these parts of the field only), `sigma_*_std_a_b` and `sigma_*_half68_a_b` (stars found at a–b kpc at the end: standard deviation, half width of the central 68%).

## Versions

- **1.2.1**: the yardstick for the velocity spread is now the spread measured with Gaia (about 31–35 km/s at 8 kpc) instead of 30–55 km/s. The review cited for that range uses it for the asymmetric drift correction, not for the spread. Two wordings on the 3D runs are more precise. All runs are unchanged.
- **1.2** (https://doi.org/10.5281/zenodo.25635269): 3D runs repeated with Jaxion and with visible matter that moves as one rigid body. Holding it fixed had stirred up the stars artificially, so the 3D spreads in 1.0 and 1.1 are too high. Comparison with measured spreads by radius. The spherical runs are unchanged.
- **1.1**: comparison with a standard dark matter halo (NFW) and a constant speed, stricter yardstick for the rotation curve, one more bound on the particle mass. Model and runs are unchanged.
- **1.0**: first version, https://doi.org/10.5281/zenodo.25628112

## Cite

Dillenberg, H.G.O. (2026). *A single standing wave in the Milky Way needs a calm, compact beginning.* Preprint, Zenodo. https://doi.org/10.5281/zenodo.25628111

This DOI always leads to the latest version.

## Credits and license

Question and guiding ideas: H.G.O. Dillenberg ([dillenberg.net](https://dillenberg.net)). Programming, calculations, draft text and translation with the help of the AI system Claude (Anthropic).

Code: MIT (`LICENSE`). Text, figures and results: CC BY 4.0 (`LICENSE-TEXT.md`). Please credit H.G.O. Dillenberg.
