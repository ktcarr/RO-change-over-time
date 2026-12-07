# Which RO results are robust? (#12)

*Report for question #12. Rewritten as understanding changes. Last update: Dec 7, 2026.*

## Question

Which results of the RO attribution hold across the leading fit settings, and which
don't? In particular: is the RO's error against CESM2 small compared with the changes in
El Niño / La Niña asymmetry that the story explains? The goal is not to match CESM2
exactly. It is to keep the paper's claims to the results that are robust.

## Setup

**Cases** (`scripts/cesm2/ro_sensitivity/cases.py`; all fitted in 40-year windows of the
100-member CESM2 ensemble, every 10 years, labeled by the window's center):

| Case | Differences, instrument lag | Seasonal harmonics (ac_order) | α | Noise |
|---|---|---|---|---|
| published | centered, lag 1 | 3 | one cubic fit on T per calendar month | residuals × 1.45 (hand-tuned) |
| ac3 | centered, lag 2 | 3 | XRO's fit (T, ĥ, T², T³, constant; lag 2) | memory-corrected |
| ac1 | centered, lag 2 | 1 | as ac3 | memory-corrected |
| ac1_alphaT | as ac1 | 1 | cubic fit on T at lag 0 (harmonics) | as ac1 |
| fwd_ac3, fwd_ac1 | forward, lag 1 | 3, 1 | as ac3 | memory-corrected |

`ac1` is the scheme chosen on Dec 7 (#1). `ac1_alphaT` has the same RO and control as
`ac1`; only α, and so the R_o and α experiments, differ.

**Statistics** of DJF-mean Niño 3 SST (T), in each window:
- σ: standard deviation (K);
- skewness;
- the warm and cold contributions to the variance: the parts of the variance from DJF
  anomalies above and below the window's median (K²; `src.ro.get_contributions`);
- the asymmetry: warm minus cold (K²).

CESM2 values are means over the 100 members. RO values are means over 500 simulated
40-year copies, leaving out copies that diverged (T non-finite or beyond 10 standard
deviations; `src.ro.get_diverged`). No control simulation has a diverged copy.

**Effects**: an experiment fixes one part of the RO at its 1870 value. Its effect is the
control's contribution minus the experiment's (K²), averaged over the copies that diverged
in neither run. A positive effect means the change since 1870 made those events
stronger.

Script: `scripts/cesm2/ro_sensitivity/robustness.py` (reads the caches of
`simulate_case.py`). Numbers: `results/ro_sensitivity/tables_robustness.txt`.

## The control against CESM2

![control](../../results/ro_sensitivity/robustness_control.png)

The same statistics minus each curve's 1870 value, to compare the changes (bottom row:
the RO's error in the change since 1870):

![control change](../../results/ro_sensitivity/robustness_control_change.png)

- **Until about 1990, every case follows CESM2's changes** in σ, skewness, and the warm
  and cold contributions (errors in the change within about ±0.05).
- **CESM2's rise in asymmetry happens mostly in 1990–2010**, through a jump in the warm
  contribution (+0.42 K² by 2010). Every RO case falls short of it (+0.26 to +0.36 K²);
  only the published settings also keep La Niña flat then, so they alone get part of
  the rise in asymmetry.
- **After 2010, every case's changes run ahead of CESM2's**: σ and the warm
  contribution fall too fast. In the centered lag-2 cases, the cold contribution also
  keeps rising (+0.19 K² too much by 2080 for ac1), while in the forward and published
  cases it stays within about ±0.05 K² of CESM2's change until 2070
  (+0.11 for published in 2080).

Change in the asymmetry (warm − cold, K²), and the RO's error:

| | 1870 → 2010 | 2010 → 2080 | Error in 2080 (RO − CESM2) |
|---|---|---|---|
| CESM2 | +0.22 | −0.46 | |
| published | +0.17 | −0.69 | −0.10 |
| centered, lag 2 (ac3, ac1) | +0.03, +0.01 | −0.69, −0.69 | −0.27, −0.35 |
| forward, lag 1 (fwd_ac3, fwd_ac1) | +0.01, +0.00 | −0.42, −0.43 | −0.16, −0.17 |

- **The early rise in asymmetry is reproduced only by the published settings.** In
  CESM2, El Niño grows faster than La Niña up to 2010: warm +0.42, cold +0.21 K². With
  the lag-2 or forward schemes, warm and cold grow together (e.g. ac1: +0.31, +0.30), so
  the asymmetry barely changes.
- **Every case with centered differences overstates the late drop**: −0.69 against
  −0.46. With lag 2 the main cause is La Niña, which keeps growing after 2010 (ac1:
  +0.13 K², CESM2: +0.03), plus an El Niño drop that is too large (−0.57 vs −0.43). With
  the published settings it is both: El Niño falls too far (−0.53) and La Niña keeps
  growing (+0.16).
- **Forward differences match the size of the late drop** (−0.42, −0.43), but start from
  too little asymmetry, so they end 0.16–0.17 K² too low.

### Skewness

| | 1870 | 2010 | 2080 | Change 2010 → 2080 |
|---|---|---|---|---|
| CESM2 | 0.26 | 0.25 | −0.02 | −0.26 |
| published | 0.38 | 0.37 | −0.05 | −0.42 |
| centered, lag 2 (ac3, ac1) | 0.26, 0.26 | 0.21, 0.18 | −0.20, −0.23 | −0.40, −0.41 |
| forward, lag 1 (fwd_ac3, fwd_ac1) | 0.28, 0.29 | 0.20, 0.20 | −0.16, −0.14 | −0.36, −0.34 |

- **The newer schemes match CESM2's skewness until about 1990** (errors within ±0.05).
  Then their skewness falls too early (from about 2000, CESM2 from about 2020) and too
  far, ending at −0.14 to −0.23 against −0.02.
- **The published settings are about 0.1 too skewed until 2040** but end at CESM2's
  value. Their drop after 2010 is also too large (−0.42 vs −0.26).
- This is the same overshoot as in the asymmetry: every case turns El Niño-dominated
  variability into La Niña-dominated variability faster than CESM2.
- **The values are about 15% too small** (closer to zero than the true skewness). Each
  member's (or copy's) skewness comes from 40 DJF values, and the moment estimator
  (`scipy.stats.skew`) is biased toward zero at that size: in a Monte Carlo of 40
  independent values with true skewness ±0.25 or +0.5, its mean is 0.85 times the true
  value. CESM2 and the RO, and controls and experiments, share the bias, so comparisons
  and effects keep their signs and ranking. Pooling members would remove it, if absolute
  values are needed.

### Forward differences: is the low σ a seasonal-cycle artifact, and is it constant?

![seasonal](../../results/ro_sensitivity/robustness_seasonal.png)

*σ (top) and skewness (bottom) of monthly T by calendar month, pooled over members (or
copies) and years, in the first and last windows.*

- **Not an ac_order artifact.** Both forward cases have the right seasonal shape,
  including the winter maximum. Three harmonics make the bias worse, not better: σ in
  2080 is −0.18 K for fwd_ac3 and −0.13 K for fwd_ac1.
- **Not constant.** σ's error grows from −0.04 K (1870) to −0.13 K (2080) for fwd_ac1,
  and the warm contribution's from −0.04 to −0.22 K². The extra bias in 2080 is mostly
  in September–February, the growth and peak season. So the forward scheme's bias changes with
  the parameters, and part of the late decrease in σ could be numerical.
- For comparison, the centered lag-2 bias in σ shrinks over time: +0.07 K → +0.02 K
  (ac1).

### Skewness by calendar month

- **1870:** every case has CESM2's shape: positive skewness, largest in February–April
  and smallest in July–August. The published settings are too skewed in February–April
  (up to 0.58 in March vs 0.35) and September–December.
- **2080: no case gets the seasonal phase.** CESM2's skewness is negative in
  March–June (lowest −0.38 in May) and about zero from July to December. Every RO case
  is near zero or slightly negative in spring, and most negative in August–December
  (ac1: −0.57 in October). This is the late-century phase mismatch found in round 2,
  and it doesn't depend on the scheme. The published settings are the least wrong in
  the autumn (−0.1 to −0.17).

## Linear dynamics: lagged correlations of T and ĥ

![lagcorr](../../results/ro_sensitivity/robustness_lagcorr.png)

*Autocorrelations of monthly T and ĥ, and the correlation of T(t) with ĥ(t + lag),
pooled over members (or copies), in 1870 (top) and 2080 (bottom). CESM2's ĥ depends on
how it is computed: one regression on T (thick gray; all cases but published) or one
per calendar month (dashed; published).*

- **All cases reproduce CESM2's linear dynamics in both windows.** The oscillation's
  period shows up as T's autocorrelation minimum at about ±15 months, deeper in 2080
  (−0.46) than in 1870 (−0.27). ĥ leads T by about 6–8 months (peak correlation 0.4 in
  1870, 0.6 in 2080), and T leads −ĥ by about 8 months.
- **Small differences:** the forward cases have a weaker oscillation in 2080 (T's
  minimum −0.32 vs −0.46). The published case's ĥ autocorrelation is deeper in 1870
  than CESM2's with the same ĥ (−0.33 vs −0.25).
- So the schemes differ in the nonlinear statistics (skewness, the warm and cold
  contributions), not in the linear ones.

## Experiment effects across cases

![effects](../../results/ro_sensitivity/robustness_effects.png)

Effects in 2080, warm / cold (K²):

| Case | R | R_o | α net | α SW | α LH | α LW | noise | F1 |
|---|---|---|---|---|---|---|---|---|
| published | −0.43 / +0.06 | +0.32 / +0.34 | −1.00 / −0.39 | −0.73 / −0.70 | −0.19 / −0.02 | +0.09 / +0.19 | +0.16 / +0.18 | +0.11 / +0.16 |
| ac3 | −0.55 / −0.06 | +0.06 / +0.30 | −0.66 / −0.59 \* | −0.66 / −0.71 | −0.07 / −0.06 | +0.08 / +0.19 | +0.09 / +0.13 | +0.14 / +0.14 |
| ac1 | −0.81 / −0.23 | +0.00 / +0.26 | −0.59 / −0.36 | −0.51 / −0.70 | −0.13 / −0.02 | +0.06 / +0.21 | +0.14 / +0.24 | +0.16 / +0.28 |
| ac1_alphaT | −0.81 / −0.23 | −0.01 / +0.28 | −0.64 / −0.40 | −0.54 / −0.51 | −0.16 / −0.11 | +0.08 / +0.18 | +0.14 / +0.24 | +0.16 / +0.28 |
| fwd_ac3 | −0.49 / −0.07 | −0.01 / +0.20 | −0.50 / −0.40 | −0.53 / −0.59 | −0.04 / −0.01 | +0.06 / +0.14 | +0.13 / +0.18 | +0.09 / +0.09 |
| fwd_ac1 | −0.68 / −0.21 | −0.06 / +0.15 | −0.47 / −0.33 | −0.44 / −0.53 | −0.09 / −0.03 | +0.05 / +0.15 | +0.15 / +0.20 | +0.12 / +0.18 |

\* Not reliable: removing the change in ac3's net α makes the T³ coefficient positive
in some months (up to +0.61 in 2080), and 211 of the 500 copies diverge in 2080 (54 in
2070). The mean is over the survivors, a biased sample; the median would be no better.
Elsewhere, at most 11 (copy, window) pairs diverge in any experiment (fwd_ac3, net α).

### Effects on the total variance and on skewness

![effects on variance and skewness](../../results/ro_sensitivity/robustness_effects_var_skew.png)

*Top: effect on the total DJF variance (warm + cold contributions, K²). Bottom: effect on
the skewness of DJF T. Each effect is control minus experiment, per copy (the two share
their noise), then the mean over copies that diverged in neither.*

Range of the effects in 2080 across the six cases:

| Effect of | On total variance (K²) | On skewness |
|---|---|---|
| R | −0.40 to −1.19 | −0.31 to −0.35 |
| R_o | +0.09 to +0.73 | −0.19 to −0.24 (published: +0.02) |
| α net | −0.91 to −1.62 | −0.12 to −0.21 |
| α SW | −1.09 to −1.65 | −0.02 to −0.12 |
| α LH | −0.07 to −0.32 | −0.04 to −0.11 |
| α LW | +0.22 to +0.31 | −0.04 to −0.09 |
| noise, F1 | +0.20 to +0.49 | about 0 |

- **The effects on skewness agree across cases much better than the warm/cold effects.**
  R is the clearest: its effect on variance differs by a factor of 3, its effect on
  skewness is −0.33 ± 0.02 in every case.
- **The late drop in skewness comes mostly from R and R_o, not from shortwave.** R
  lowers skewness by about 0.33 and R_o by about 0.2 after 2010 (every case except
  published). The net α lowers it by 0.12–0.21, mostly through latent heat and longwave.
  Shortwave drives the rise and fall of the variance but changes the skewness little.
- **Noise and F1 change the variance, not the skewness**: they scale both phases.
- Before about 2010 the effects on skewness are small (|Δ| ≲ 0.07) and alike in every
  case.
- For claim 3 ("the asymmetry is driven largely by surface heat fluxes"): measured by
  skewness, about half or less of the late drop comes from the fluxes, and little of it
  from shortwave.

### Do the effects add up to the control's change?

![decomposition, warm and cold](../../results/ro_sensitivity/robustness_decomp.png)

![decomposition, variance and skewness](../../results/ro_sensitivity/robustness_decomp_var_skew.png)

*As in the paper's RO-experiments figure: the effects of the noise, R, F1, and F2 and ε
(each control minus experiment), their sum, and the sum minus the control's change since
1870 (the part from interactions between the parts, with the opposite sign). Top
figure: warm and cold contributions (K²); bottom: total variance (K²) and skewness. One
line per case (ac1_alphaT left out: these experiments are the same as ac1's). Values read
off the figures.*

- **The sum matches the control's change until about 2040** in every case (sum minus
  control within ±0.05 K² for warm, cold and the variance). By 2080 the sum is below the
  control's change: warm by up to 0.25 K², the variance by 0.05–0.38 K² (largest in ac1);
  cold stays within ±0.07 K² except ac3 (−0.14). So the interactions between the parts
  are small until 2040 and moderate at the end, mostly on El Niño.
- **Why the variance peaks later (about 2020–2030) than R's effect (about 2000–2010):**
  after 2010 the effects of the noise and F1 keep growing (+0.2 to +0.5 K² by 2080) and
  hold the variance up while R's effect falls.
- **Warm follows R. Cold rises through R until 2010; after that R's effect on cold falls
  and the noise and F1 (+0.1 to +0.3 K² each) keep La Niña growing.** F1's effect on
  cold is largest in ac1 (+0.28 K²), part of its La Niña overshoot.
- **F2 and ε matter little** (|Δ| ≲ 0.1 K²).
- **Skewness is almost all R:** R's effect is −0.31 to −0.35 of the sum's −0.32 to −0.39;
  the noise, F1, and F2 and ε each change it by less than about 0.05. The control's
  drop is larger: sum minus control grows slowly to about +0.03 by 2010 and +0.07 to
  +0.14 by 2080 in the newer cases, so up to about a third of the late drop comes from
  interactions between the parts. In the published case the sum matches the control
  (within 0.04). All cases agree on R's effect, the published one only falling later
  (after about 2020).

## Robust and not robust

**Robust** (same sign and timing in all six cases):
1. **The shortwave feedback drives the rise and fall.** Until about 2010, the change in
   α_SW strengthens both kinds of events, El Niño more (2010: +0.20 to +0.28 warm,
   +0.09 to +0.11 cold). After 2010 it weakens both, by about 0.4–0.7 K² by 2080.
2. **The net α weakens El Niño at least as much as La Niña after 2010** (2080: warm
   −0.47 to −1.00, cold −0.33 to −0.40, leaving out ac3's unreliable value). The gap
   ranges from 0.10 K² (fwd_ac3) to 0.61 K² (published), so its size is not robust.
3. **Latent heat weakens only El Niño, longwave strengthens mostly La Niña**, both after
   about 2000, both modest (≤ 0.2 K²).
4. **R as a whole weakens El Niño much more than La Niña by 2080** (warm −0.43 to −0.81,
   cold +0.06 to −0.23).
5. **R_o strengthens La Niña after 2010** (+0.15 to +0.34 K² by 2080).
6. **The noise and F1 changes strengthen both, slightly more for La Niña** (≤ 0.28 K²).
7. **The linear dynamics** (lagged correlations of T and ĥ) match CESM2 in every case.
8. **The late drop in skewness and asymmetry is too large** in every case with centered
   differences, and the late-century seasonal phase of skewness is wrong in every case.
9. **Measured by skewness, R and R_o drive the late drop more than the fluxes**: R
   −0.31 to −0.35, R_o −0.19 to −0.24 (not in published), net α −0.12 to −0.21, of
   which shortwave −0.02 to −0.12 (2080).

**Not robust:**
- **R_o's effect on El Niño**: +0.32 K² in the published settings, about zero in every
  other case. The published story's ocean contribution to El Niño comes from its scheme.
- **The size of the net flux's asymmetry in 2080** (see item 2).
- **The early (pre-2010) rise in asymmetry**, which only the published settings
  reproduce. The shortwave effect favors El Niño before 2010 in every case (item 1),
  but in the newer schemes the rest of the RO cancels it.
- **Which α coefficient carries the asymmetry**: with ac_order 1, α₂ of latent heat and
  longwave, not shortwave (`alpha_split_time.png`; not yet checked for the published α).

## Open points for the next steps of #12

- The early asymmetry rise: why do the lag-2 and forward schemes miss it while the
  published one gets it? The published scheme differs from ac3 in several ways at once:
  lag 1, α fitted per month, the noise (residuals × 1.45), no constant, the median
  removed, and ĥ regressed per month. A one-change-at-a-time test (e.g. published
  with lag 2) would locate it.
- The La Niña overshoot after 2010 with lag 2: R_o, the noise and F1 each add 0.15–0.3
  K² to La Niña by 2080.
- Alternative variables (50 m temperature, relative SST, mixed-layer depth) as in #12's
  steps.
