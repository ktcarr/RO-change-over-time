# The 1870 → 2010 split with two seasonal harmonics (case `ac2`; #19)

*Robustness check for [skewness_split_before_2010.md](skewness_split_before_2010.md) (case
`ac1`), for #19 (a sub-issue of #14). Same experiments, figures and tables, with the RO fitted
with 2 harmonics of the seasonal cycle instead of 1. Last update: Dec 9, 2026.*

## Set-up

As in the `ac1` report, except for the fit:
- **Case `ac2`:** centred differences, lag 2, **two** seasonal harmonics for every coefficient;
  α from the net heat flux with H = 50 m. R_o = R + α on R's terms.
- **Experiments:** each removes one part's change since 1870 (R, R_o or α) in some terms or
  calendar months.
- **Effect** = control minus experiment in the 2010 window, mean over 500 copies (same noise
  in both runs). Standard errors are at most 0.003 for skewness and 0.005 K² for the variance.
- **Statistics:** skewness of DJF-mean Niño 3 T (SST); the variance of DJF T (K², mean square
  about each window's median) and its warm and cold contributions.

Scripts, run with `early ac2`; outputs end in `_early_ac2`, in `results/ro_sensitivity/`:
`season_R.py`, `term_split.py`, `season_split.py`.

**The control's change, 1870 → 2010** (`ac1` in brackets):

| | Variance (K²) | Warm (K²) | Cold (K²) | Skewness |
|---|---|---|---|---|
| Control's change | +0.65 [+0.68] | +0.32 [+0.31] | +0.26 [+0.30] | −0.04 [−0.08] |
| Effect of R's whole change | +0.48 [+0.43] | +0.26 [+0.21] | +0.17 [+0.18] | −0.009 [−0.03] |

In 2010 the control's standard deviation of DJF T is 1.52 K and its skewness +0.17
(`ac1`: 1.52 K, +0.18).

## Summary

- **The variance rise is still α's.** α's change alone gives +0.37 K² of R's +0.48 (77%;
  `ac1` 95%); R_o's adds +0.09 (`ac1` +0.04).
- **α still acts through weaker damping in the growth season:** −α's linear term rises from
  May to December (+0.31 in ASO). α's effect comes entirely from June–December (+0.37 K²).
- **R_o's linear and cubic changes are both larger and move earlier.** With two harmonics, its
  linear term falls most in June–August (−0.60 in July; `ac1` −0.50 in September) and its cubic
  damping weakens most in May–July (+0.63 in June; `ac1` +0.15 in August). They still offset:
  T¹ alone −0.27 K², T³ alone +0.33 K² (all months, warm plus cold).
- **R_o's months shift.** It raises the variance through JAS and lowers it in ASO–OND (SON
  −0.24 K²), so its effect changes sign one to two months later than its linear term does.
- **The skewness drop is small** (R's −0.009; `ac1` −0.03). α's quadratic term still lowers
  skewness (−0.029), but its other terms and R_o's offset it.

## Seasonal cycles of the coefficients

![Linear, quadratic and cubic terms in 1870 and 2010](../../results/ro_sensitivity/season_split_coefs_compact_early_ac2.png)

*As in the `ac1` report: the linear, quadratic and cubic terms of R_o, −α and R (T in units
of its standard deviation, per year), in 1870 and 2010, their change, and its annual and
Aug–Jan means. August–October shaded. `season_split_coefs_early_ac2.png` shows all terms.*

Changes 1870 → 2010 (per year; annual mean, ASO mean, and the largest monthly change):

| | Annual | ASO | Largest |
|---|---|---|---|
| R_o, T¹ | +0.09 [+0.16] | −0.27 [−0.44] | +0.90 (Mar), −0.60 (Jul) |
| −α, T¹ | +0.12 [+0.11] | +0.31 [+0.38] | +0.36 (Jul), −0.27 (Feb–Mar) |
| R_o, T² | −0.03 [−0.02] | −0.03 | −0.13 (Apr) |
| −α, T² | −0.04 [−0.06] | −0.02 | −0.07 (Apr–May) |
| R_o, T³ | +0.13 [+0.02] | +0.10 [+0.12] | +0.63 (Jun) |
| −α, T³ | −0.02 [+0.03] | −0.01 [−0.02] | −0.17 (Jun) |

- **Linear term:** the pattern is ac1's (R_o rises in winter–spring and falls in summer–fall;
  −α rises in the growth season), with R_o's drop a month or two earlier.
- **Quadratic term:** small changes in both parts, as in `ac1`. R's quadratic term stays
  positive in every month.
- **Cubic term:** R_o's weakening is concentrated in May–July and large (+0.63 in June);
  −α's cubic term strengthens there by about a quarter as much (−0.17 in June).

## Which months of R matter

*`season_R.py early ac2`: `season_R_effects_early_ac2.png`, `season_R_effects_4_early_ac2.png`,
`season_R_effects_time_early_ac2.png`, `season_R_dR_early_ac2.png`,
`season_R_effects_early_ac2.txt`.*

| R keeps its 1870 values in | Skewness | Variance (K²) | Warm (K²) | Cold (K²) |
|---|---|---|---|---|
| NDJ | −0.023 [−0.030] | +0.11 [+0.06] | +0.04 | +0.05 |
| FMA | +0.010 [+0.009] | +0.02 [+0.05] | +0.03 | −0.01 |
| MJJ | +0.013 [+0.005] | +0.20 [+0.19] | +0.12 | +0.06 |
| ASO | −0.007 [−0.012] | +0.20 [+0.16] | +0.11 | +0.09 |
| Jun–Dec | −0.019 [−0.029] | +0.42 [+0.31] | +0.21 | +0.16 |
| Aug–Jan | −0.029 [−0.041] | +0.31 [+0.23] | +0.15 | +0.13 |
| All months | −0.009 [−0.030] | +0.48 [+0.43] | +0.26 | +0.17 |

- **R's variance effect is spread over May–November** as in `ac1`, peaking in JJA–JAS (+0.26).
  Jun–Dec gives 86% of it (`ac1` 73%).
- **R's skewness effect is near zero:** SON–OND lower it (−0.045) and MAM–JAS raise it
  (+0.02), nearly cancelling.
- *Checks:* the all-months experiment equals the R experiment exactly; the four
  non-overlapping windows add up to within 0.06 K² and 0.003 in skewness.

## Which terms carry R_o's and α's effects

*`term_split.py early ac2`: `term_split_effects_early_ac2.png`, `term_split_effects_early_ac2.txt`.*

![Effects of R_o's and α's terms](../../results/ro_sensitivity/term_split_effects_early_ac2.png)

| Effect in 2010 | T¹ | T² | T³ | h | single terms summed | all terms |
|---|---|---|---|---|---|---|
| Skewness, R_o | −0.012 | −0.014 | +0.011 | — | −0.015 | −0.008 |
| Skewness, α | +0.032 | −0.029 | −0.006 | −0.003 | −0.006 | −0.005 |
| Warm (K²), R_o | −0.19 | −0.02 | +0.21 | — | +0.01 | +0.04 |
| Warm (K²), α | +0.30 | −0.04 | −0.09 | +0.01 | +0.17 | +0.20 |
| Cold (K²), R_o | −0.08 | +0.01 | +0.12 | — | +0.04 | +0.05 |
| Cold (K²), α | +0.15 | +0.02 | −0.06 | 0.00 | +0.11 | +0.12 |

*R's whole change: skewness −0.009, warm +0.26, cold +0.17 K².*

- **α's linear term raises the variance** as in `ac1` (warm +0.30, cold +0.15 K²).
- **α's cubic term now matters a little** (warm −0.09, cold −0.06 K²; `ac1` −0.03 and −0.02):
  it strengthens in June, where R_o's weakens.
- **R_o's linear and cubic terms still cancel,** each larger than in `ac1`'s warm contribution
  (−0.19 and +0.21 K² against −0.11 and +0.15).
- **α's quadratic term lowers skewness less** (−0.029 against −0.058).
- *Check:* R_o's and α's all-term experiments equal the 1870-referenced ones exactly.

**Skewness against an amplitude-only scaling (2010).**

| 2010 | std of DJF T (K) | skewness | skewness predicted from σ alone |
|---|---|---|---|
| control | 1.52 | +0.17 | — |
| R_o's T¹ change removed | 1.62 | +0.18 | +0.18 |
| α's T¹ change removed | 1.35 | +0.14 | +0.15 |
| α's T² change removed | 1.53 | +0.20 | +0.17 |

*Predicted = the control's skewness × the ratio of standard deviations; means over copies.*

As in `ac1`, the linear terms' skewness effects follow the amplitude scaling and α's
quadratic change acts directly.

## In which months R_o and α act

*`season_split.py early ac2`: `season_split_effects_early_ac2.png`,
`season_split_effects_early_ac2.txt`.*

![Effects by season of R_o and α](../../results/ro_sensitivity/season_split_effects_early_ac2.png)

| Effect in 2010 | AMJ | MJJ | JJA | JAS | ASO | SON | OND | NDJ | all months |
|---|---|---|---|---|---|---|---|---|---|
| Variance (K²), R_o | +0.11 | +0.16 | +0.17 | +0.09 | −0.10 | −0.24 | −0.12 | +0.06 | +0.09 |
| Variance (K²), α | +0.01 | +0.02 | +0.07 | +0.18 | +0.30 | +0.32 | +0.20 | +0.05 | +0.37 |
| Skewness, R_o | +0.008 | +0.009 | +0.018 | +0.013 | −0.024 | −0.057 | −0.036 | −0.000 | −0.008 |
| Skewness, α | +0.008 | +0.004 | −0.002 | +0.003 | +0.013 | +0.012 | −0.007 | −0.022 | −0.005 |

- **Variance, R_o:** raises the variance from AMJ to JAS (+0.17 in JJA) and lowers it in
  ASO–OND (−0.24 in SON); net +0.09. Jan–May +0.10, Jun–Dec +0.03. In ASO its linear change
  alone gives −0.27 K² (`ac1` −0.48).
- **Variance, α:** acts from JAS to OND, peaking in SON (+0.32; `ac1` JAS–ASO, +0.27).
  Jun–Dec carries all of it (+0.37); Jan–May nothing (+0.004). In ASO its linear change alone
  gives +0.29 K² (`ac1` +0.35).
- **Skewness:** R_o's changes in SON lower it most (−0.057), offset by its summer changes;
  α lowers it in NDJ (−0.022).
- **The growth months still decide the variance for both parts,** a month later than in `ac1`
  for α.

## Compared with `ac1`

- **Robust:** α's change carries most of R's variance rise, through weaker damping in the
  growth season (June–December); R_o's net effect is small and positive; R_o's spring rise and
  growth-season drop offset in its linear term; R_o's cubic damping weakens.
- **Not robust:** how much of R's effect α carries (77% against 95%), the size and timing of
  R_o's cubic weakening (+0.63 in June against +0.15 in August), and the size of the skewness
  drop (−0.009 against −0.03).

## Links

- #19; [skewness_split_before_2010.md](skewness_split_before_2010.md) (`ac1`),
  [skewness_split_before_2010_t50.md](skewness_split_before_2010_t50.md) (T = top-50 m);
  `scripts/cesm2/ro_sensitivity/cubic_robustness.py` (coefficients across cases).
