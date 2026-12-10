# The 1870 → 2010 split with T the top-50 m temperature (case `ac1_t50`; #19)

*Robustness check for [skewness_split_before_2010.md](skewness_split_before_2010.md) (case
`ac1`), for #19 (a sub-issue of #14). Same experiments, figures and tables, with T the Niño 3
temperature averaged over the top 50 m instead of SST. Last update: Dec 9, 2026.*

## Set-up

As in the `ac1` report, except for T:
- **Case `ac1_t50`:** as `ac1` (centred differences, lag 2, one seasonal harmonic; α from the
  net heat flux with H = 50 m), with **T = Niño 3 temperature over the top 50 m** (5°S–5°N,
  `Th_3D.nc`), the layer the fluxes' 50 m conversion assumes. Its T_scale is 1.33 K (`ac1`:
  1.23 K), so its non-dimensional coefficients aren't directly comparable: the same
  dimensional cubic damping gives a T³ coefficient (1.33/1.23)² = 1.17 times larger here.
- **Experiments and effects:** as in `ac1` (500 copies; standard errors at most 0.003 for
  skewness and 0.006 K² for the variance).
- **Statistics:** of DJF-mean T, which here is the **top-50 m temperature, not SST.** So the
  variances below are larger than `ac1`'s and aren't SST variances.

Scripts, run with `early ac1_t50`; outputs end in `_early_ac1_t50`, in
`results/ro_sensitivity/`: `season_R.py`, `term_split.py`, `season_split.py`.

**The control's change, 1870 → 2010** (`ac1` in brackets):

| | Variance (K²) | Warm (K²) | Cold (K²) | Skewness |
|---|---|---|---|---|
| Control's change | +0.92 [+0.68] | +0.51 [+0.31] | +0.31 [+0.30] | −0.04 [−0.08] |
| Effect of R's whole change | +0.65 [+0.43] | +0.36 [+0.21] | +0.21 [+0.18] | −0.017 [−0.03] |

In 2010 the control's standard deviation of DJF T is 1.71 K and its skewness +0.25
(`ac1`: 1.52 K, +0.18).

## Summary

- **The variance rise is still α's.** α's change alone gives +0.54 K² of R's +0.65 (83%;
  `ac1` 95%); R_o's adds +0.15 (`ac1` +0.04).
- **α acts through weaker damping in the growth season,** as in `ac1`: −α's linear term rises
  from June to December (+0.36 in ASO), and α's effect comes almost entirely from June–December
  (+0.51 of +0.54 K²).
- **R_o's linear change no longer lowers the variance over the year** (T¹ alone: warm +0.02,
  cold −0.03 K²; `ac1` −0.11 and −0.08). Its spring rise is larger relative to its ASO drop
  (annual mean +0.22 against `ac1` +0.16). In ASO alone its linear change still gives
  −0.45 K² (`ac1` −0.48).
- **R_o's cubic damping weakens in ASO as in `ac1`** (+0.10, ≈ +0.08 in `ac1`'s units; `ac1`
  +0.12), with about zero annual-mean change.
- **The small skewness drop is α's quadratic term,** as in `ac1` (−0.047; `ac1` −0.058).

## Seasonal cycles of the coefficients

![Linear, quadratic and cubic terms in 1870 and 2010](../../results/ro_sensitivity/season_split_coefs_compact_early_ac1_t50.png)

*As in the `ac1` report: the linear, quadratic and cubic terms of R_o, −α and R (T in units
of its standard deviation, 1.33 K, per year), in 1870 and 2010, their change, and its annual
and Aug–Jan means. August–October shaded. `season_split_coefs_early_ac1_t50.png` shows all
terms.*

Changes 1870 → 2010 (per year; annual mean, ASO mean, and the largest monthly change):

| | Annual | ASO | Largest |
|---|---|---|---|
| R_o, T¹ | +0.22 [+0.16] | −0.34 [−0.44] | +0.84 (Mar), −0.39 (Sep) |
| −α, T¹ | +0.11 [+0.11] | +0.36 [+0.38] | +0.38 (Sep), −0.17 (Mar) |
| R_o, T² | −0.04 [−0.02] | −0.01 | −0.08 (Apr–May) |
| −α, T² | −0.07 [−0.06] | −0.04 | −0.11 (Apr–May) |
| R_o, T³ | +0.00 [+0.02] | +0.10 [+0.12] | +0.12 (Aug) |
| −α, T³ | +0.05 [+0.03] | −0.01 [−0.02] | +0.13 (Apr) |

- **Linear term:** the same pattern as `ac1`. −α's linear term is about zero in
  September–October 2010 (−0.03 and 0.00), against −0.42 and −0.34 in 1870.
- **Quadratic term:** R's falls by 0.10 (annual mean), mostly −α's; R's quadratic term stays
  positive in every month.
- **Cubic term:** R_o's weakens in June–October and strengthens in December–April, with no
  annual-mean change.

## Which months of R matter

*`season_R.py early ac1_t50`: `season_R_effects_early_ac1_t50.png`,
`season_R_effects_4_early_ac1_t50.png`, `season_R_effects_time_early_ac1_t50.png`,
`season_R_dR_early_ac1_t50.png`, `season_R_effects_early_ac1_t50.txt`.*

| R keeps its 1870 values in | Skewness | Variance (K²) | Warm (K²) | Cold (K²) |
|---|---|---|---|---|
| NDJ | −0.042 [−0.030] | +0.15 [+0.06] | +0.05 | +0.07 |
| FMA | +0.009 [+0.009] | +0.06 [+0.05] | +0.05 | −0.00 |
| MJJ | +0.012 [+0.005] | +0.24 [+0.19] | +0.16 | +0.05 |
| ASO | +0.007 [−0.012] | +0.26 [+0.16] | +0.15 | +0.09 |
| Jun–Dec | −0.009 [−0.029] | +0.51 [+0.31] | +0.29 | +0.17 |
| Aug–Jan | −0.032 [−0.041] | +0.42 [+0.23] | +0.21 | +0.16 |
| All months | −0.017 [−0.030] | +0.65 [+0.43] | +0.36 | +0.21 |

- **R's variance effect is spread over May–November,** peaking in JAS (+0.28). Jun–Dec gives
  79% of it (`ac1` 73%).
- **R's skewness effect comes from NDJ–DJF** (about −0.04), offset by spring (MAM–AMJ +0.02).
- *Checks:* the all-months experiment equals the R experiment exactly; the four
  non-overlapping windows add up to within 0.06 K² and 0.003 in skewness.

## Which terms carry R_o's and α's effects

*`term_split.py early ac1_t50`: `term_split_effects_early_ac1_t50.png`,
`term_split_effects_early_ac1_t50.txt`.*

![Effects of R_o's and α's terms](../../results/ro_sensitivity/term_split_effects_early_ac1_t50.png)

| Effect in 2010 | T¹ | T² | T³ | h | single terms summed | all terms |
|---|---|---|---|---|---|---|
| Skewness, R_o | +0.009 | −0.005 | +0.007 | — | +0.011 | +0.010 |
| Skewness, α | +0.024 | −0.047 | −0.000 | −0.000 | −0.023 | −0.026 |
| Warm (K²), R_o | +0.02 | −0.02 | +0.12 | — | +0.12 | +0.11 |
| Warm (K²), α | +0.38 | −0.12 | −0.00 | 0.00 | +0.26 | +0.30 |
| Cold (K²), R_o | −0.03 | −0.00 | +0.05 | — | +0.02 | +0.03 |
| Cold (K²), α | +0.17 | +0.02 | −0.02 | 0.00 | +0.17 | +0.18 |

*R's whole change: skewness −0.017, warm +0.36, cold +0.21 K².*

- **α's linear term raises the variance** (warm +0.38, cold +0.17 K²); its quadratic term
  shifts variance from El Niño to La Niña (warm −0.12, cold +0.02) and gives the skewness drop
  (−0.047). Both as in `ac1`.
- **R_o's linear change has little net effect over the year,** so its weaker cubic damping
  (warm +0.12, cold +0.05) is no longer cancelled, and R_o's whole change adds +0.11 and
  +0.03 K².
- **The terms add up** within 0.04 K² and 0.003 in skewness for each part.
- *Check:* R_o's and α's all-term experiments equal the 1870-referenced ones exactly.

**Skewness against an amplitude-only scaling (2010).**

| 2010 | std of DJF T (K) | skewness | skewness predicted from σ alone |
|---|---|---|---|
| control | 1.71 | +0.25 | — |
| R_o's T¹ change removed | 1.72 | +0.24 | +0.25 |
| α's T¹ change removed | 1.53 | +0.23 | +0.23 |
| α's T² change removed | 1.74 | +0.30 | +0.26 |

*Predicted = the control's skewness × the ratio of standard deviations; means over copies.*

As in `ac1`: the linear terms follow the amplitude scaling, and α's quadratic change acts
directly.

## In which months R_o and α act

*`season_split.py early ac1_t50`: `season_split_effects_early_ac1_t50.png`,
`season_split_effects_early_ac1_t50.txt`.*

![Effects by season of R_o and α](../../results/ro_sensitivity/season_split_effects_early_ac1_t50.png)

| Effect in 2010 | AMJ | MJJ | JJA | JAS | ASO | SON | OND | NDJ | all months |
|---|---|---|---|---|---|---|---|---|---|
| Variance (K²), R_o | +0.11 | +0.10 | +0.02 | −0.05 | −0.07 | −0.03 | +0.03 | +0.08 | +0.15 |
| Variance (K²), α | +0.07 | +0.16 | +0.26 | +0.33 | +0.33 | +0.25 | +0.14 | +0.06 | +0.54 |
| Skewness, R_o | +0.017 | +0.008 | +0.002 | +0.005 | +0.012 | +0.015 | +0.004 | −0.017 | +0.010 |
| Skewness, α | +0.006 | +0.004 | +0.002 | −0.002 | −0.008 | −0.016 | −0.022 | −0.023 | −0.026 |

- **Variance, R_o:** raises it in spring (AMJ–MJJ, +0.11) and early winter (NDJ, +0.08), and
  lowers it less in JAS–SON than in `ac1` (−0.07 at most, against −0.10). Jan–May +0.14,
  Jun–Dec +0.02. In ASO its linear change alone gives −0.45 K² (`ac1` −0.48), offset by its
  cubic term.
- **Variance, α:** acts from MJJ to OND, peaking in JAS–ASO (+0.33), as in `ac1`. Jun–Dec
  +0.51, Jan–May +0.05. In ASO its linear change alone gives +0.42 K² (`ac1` +0.35).
- **Skewness:** α lowers it from ASO to DJF (−0.023 in NDJ), as in `ac1`; R_o's effects are
  ≤ 0.017 in every window.

## Compared with `ac1`

- **Robust:** α's change carries most of R's variance rise, through weaker damping in the
  growth season, with the same months (JAS–ASO peak); α's quadratic term gives the small
  skewness drop; in ASO, R_o's linear drop and −α's linear rise have effects of similar size
  and opposite sign (−0.45 and +0.42 K²); R_o's cubic damping weakens in Aug–Oct.
- **Different:** R_o's linear change has no net effect over the year, so R_o's net effect is
  larger (+0.15 K², 23% of R's), carried by its cubic weakening. Variances are larger
  throughout because T is the top-50 m temperature.

## Links

- #19; [skewness_split_before_2010.md](skewness_split_before_2010.md) (`ac1`),
  [skewness_split_before_2010_ac2.md](skewness_split_before_2010_ac2.md) (2 harmonics);
  `scripts/cesm2/ro_sensitivity/cubic_robustness.py` (coefficients across cases).
