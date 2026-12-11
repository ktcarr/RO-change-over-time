# Robust and non-robust RO results after 2010, and contradictions with the published version (#12, #14)

*Summary for drafting the post-2010 section of the paper outline (`~/ch3/dec-2026_paper-outline.tex`).
Written Dec 11, 2026. Details and figures: `ro_robustness.md` ("Robust and not robust" and the sections it cites),
`skewness_split_after_2010.md` (#14). Numbers: `results/outline/shared/compare-cases.txt`,
`results/ro_sensitivity/tables_robustness.txt`.*

## Conventions

- **Cases**: RO fit settings (`src/ro_cases.py`). "published" is the scheme behind the earlier outline
  (`~/ch3/paper-outline.tex`); ac1 is the current scheme; the other cases vary one or more settings.
  Ranges below are over six to eight cases.
- **Statistics**: variance of DJF Niño 3 SST about each window's median (K²), and its skewness. Warm and cold
  contributions: the parts of the variance from DJF anomalies above and below the window's median (K²).
- **Effect**: control minus an experiment that holds one part of the RO at its earlier value (mean over 500
  simulated 40-year copies). Negative means that part's change lowered the statistic. Values are for
  2010 → 2080 unless stated.
- **CESM2's changes, 2010 → 2080**: variance −0.43 K², skewness −0.26.
- **Symbols**: R is the SST growth rate, R = R_o − α; R_o is its ocean part, α the surface heat-flux feedback
  (split into shortwave, latent heat and longwave). F1, F2 and ε are the other RO parameters.

## Robust (same sign and timing in every case)

1. **The shortwave feedback drives the variance drop**: −1.45 to −2.2 K² from 2010 to 2080. The net α gives
   −1.25 to −2.1 K².
2. **R_o raises the variance after 2010**: +0.07 to +0.8 K², partly offsetting α. It also strengthens
   La Niña: +0.15 to +0.34 K² by 2080.
3. **The skewness drop comes almost entirely from R**: −0.26 to −0.31 in every case. Noise, F1, F2 and ε each
   contribute less than about 0.07.
4. **The net α weakens El Niño at least as much as La Niña after 2010.** By 2080 the warm contribution falls by
   0.47 to 1.00 K² and the cold one by 0.33 to 0.40 K².
5. **Latent heat weakens only El Niño, and longwave strengthens mostly La Niña.** Both act after about 2000 and
   both are modest (≤ 0.2 K²).
6. **The noise and F1 changes hold the variance up after 2010**: each adds +0.2 to +0.5 K² by 2080, which is
   why the variance peaks around 2020–2030, later than R's effect.
7. **The RO overshoots the skewness drop in every case**: the control gives −0.32 to −0.42 against CESM2's
   −0.26. The RO's error is about two-thirds of CESM2's change, so it is not small next to the skewness changes
   being explained. For the variance it is small.
8. **Timing within the year**: R_o's skewness effect starts in June–September and peaks around ASO, with 1 or 2
   seasonal harmonics. R's skewness effect peaks in ASO.

## Not robust

- **The R_o/α split of the skewness drop.** In ac1 and its variants, R_o gives −0.17 to −0.20 and α −0.09 to
  −0.17. That roughly even split holds across most fits of α and does not depend on α's ĥ term. But:
  - in published, R_o's effect is **+0.02**. No single setting explains the gap: centering and the fitting
    choices each account for about half;
  - if α is fitted on T alone with lag-2 instruments, R_o shrinks to −0.06 to −0.12. That fit is biased,
    because the instrument picks up the ĥ signal;
  - if the shoaling of the mixed layer counts as part of α's change, the split becomes R_o −0.04,
    α −0.27 (#9).
- **Shortwave's share of the skewness drop**: −0.02 to −0.14 across cases and fits. The rest of α's effect
  comes from latent heat and longwave, so shortwave is about half of α's skewness effect or less.
- **The sizes of R_o's and α's late effects on the variance.** After about 2040 they don't add up to R's
  effect: R_o + α − R ranges from −0.49 to +0.37 K² by 2080. Only their signs are robust.
- **The size of the net flux's El Niño–La Niña gap in 2080**: 0.10 to 0.61 K².
- **Which α coefficient carries the asymmetry**: with 1 seasonal harmonic, α₂ (the T² term) of latent heat and
  longwave, not shortwave. Not checked for the published α.
- **α's seasonal timing**: with 2 harmonics, α raises skewness in May–September and lowers it more in
  October–January; with 1 harmonic, summer is near zero. The totals are similar.

## Contradictions with the published version

1. **"The asymmetry is driven largely by surface heat fluxes"** (claim 3 in the repo's CLAUDE.md; "heat flux
   changes possibly drive changes in ENSO asymmetry" in `paper-outline.tex`). This doesn't hold for skewness.
   The fluxes give a quarter to two-fifths of the control's skewness drop, and R_o gives as much or more in
   every case except published. Published gets "fluxes only" because its settings put R_o's effect at zero,
   not because of the dynamics.
2. **"Ocean feedbacks … oppose changes in α after 2010."** Still holds for the variance, but not for skewness,
   where R_o and α push the same way.
3. **R_o's contribution to El Niño.** Published has R_o strengthening El Niño (+0.32 K²); every other case has
   about zero. That part of the published story comes from its settings.
4. **"The RO reproduces the asymmetric changes," including the rise in asymmetry before 2010.** Only the
   published settings reproduce the pre-2010 rise. They get it from removing the median without a fitted
   constant, which ties the T² coefficient to CESM2's own skewness. The cost is too much asymmetry in 1870
   (0.43 against 0.26 K²) and too large a late drop (−0.68 against −0.46 K²). That match is a compensation of
   errors, not evidence about the dynamics.
5. **"Shortwave dominates the symmetric changes; latent heat and longwave the asymmetric ones."** Survives:
   consistent with the robust results above.

## Against the current outline's post-2010 bullets

- **"Decrease in variance driven mainly by increased shortwave damping"**: robust in sign and dominant in size,
  but R_o, noise and F1 partly offset it.
- **"Both shortwave and R_o contribute to decrease in skewness"**: R_o's contribution holds everywhere except
  published, but its size depends on how α is fitted and on the mixed-layer choice. For the fluxes,
  "α as a whole (shortwave, latent heat and longwave)" is safer than "shortwave." Either way, the claim needs a
  caveat that the RO overshoots the skewness drop by about 0.1–0.15.

## With a 2010 baseline (Dec 11, 2026)

The late effects above are the 1870-baseline effect in 2080 minus that in 2010. Keeping each
part at its 2010 values instead (`ro_sensitivity/late_baseline.py`; `ro_robustness.md`,
"Late effects from a 2010 baseline") changes no signs and moves nothing between the lists
above:
- **Skewness:** R −0.24 to −0.28; R_o −0.15 to −0.19 (published +0.005); net α −0.10 to
  −0.20. R_o and α stay comparable, and published's R_o ≈ 0 is not an interaction artifact.
- **The flux split shifts further from shortwave:** shortwave −0.03 to −0.12, latent heat +
  longwave −0.07 to −0.13, larger than shortwave in 6 of 8 cases.
- **Variance:** the drops are larger, R's by 0.02–0.17 K² and α's and the shortwave's by
  0.08–0.31 K²; shortwave still dominates.
- **Warm and cold:** R's and α's El Niño–La Niña gaps shrink (R: −0.38 to −0.70 K², against
  −0.46 to −0.95), but both still weaken El Niño more in every case.

Decision (Dec 11, 2026): the outline's figures keep the 1870 baseline for now.

## Open (#12, #14)

- Whether any physically motivated setting gets the 1870 asymmetry level, its pre-2010 rise and the post-2010
  drop together.
- Whether ENSO's eastward pattern shift is the mechanism behind R_o's summer skewness effect.
