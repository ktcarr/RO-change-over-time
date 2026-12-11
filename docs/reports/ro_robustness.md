# Which RO results are robust? (#12)

*Report for question #12. Rewritten as understanding changes. Last update: Dec 11, 2026.*

## Question

Which results of the RO attribution hold across the leading fit settings, and which
don't? In particular: is the RO's error against CESM2 small compared with the changes in
El Niño / La Niña asymmetry that the story explains? The goal is not to match CESM2
exactly. It is to keep the paper's claims to the results that are robust.

## Setup

**Cases** (`src/ro_cases.py`; all fitted in 40-year windows of the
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
control's statistic minus the experiment's, per copy (the two share their noise), then
averaged over the copies that diverged in neither run. Two statistics:
- the variance of DJF T: the mean square about each window's median (K²), so it doesn't
  depend on how T was centered;
- the skewness of DJF T.

A positive effect means the change since 1870 raised the statistic.

Script: `scripts/cesm2/ro_sensitivity/robustness.py` (reads the caches of
`simulate_case.py`; `python ro_sensitivity/robustness.py <set>`, with the sets
`robustness`, the six cases above, and `tvar`, `hhat`, `cseas`). Numbers:
`results/ro_sensitivity/tables_<set>.txt`, which also has the effects on the warm and
cold contributions.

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
  member's (or copy's) skewness comes from 39 DJF values (the full DJF seasons in
  a 40-year window), and the moment estimator (`scipy.stats.skew`) is biased toward
  zero at that size: in a Monte Carlo of 40 independent values with true skewness ±0.25 or +0.5, its mean is 0.85 times the true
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

Three figures, each with the effect on the variance of DJF T (top, K²) and on its
skewness (bottom), one line per case. Values below are for 2080 unless stated; CESM2's
changes since 1870 are +0.28 K² in variance and −0.28 in skewness.

Range of the effects in 2080 across the six cases:

| Effect of | On variance (K²) | On skewness |
|---|---|---|
| R | −0.40 to −1.19 | −0.31 to −0.35 |
| F1 | +0.20 to +0.49 | −0.03 to +0.04 |
| F2, ε | −0.16 to +0.08 | −0.07 to −0.01 |
| noise | +0.24 to +0.42 | −0.02 to +0.02 |
| R_o | +0.09 to +0.73 | −0.19 to −0.24 (published: +0.02) |
| α net | −0.91 to −1.62 \* | −0.12 to −0.21 |
| α SW | −1.09 to −1.65 | −0.02 to −0.12 |
| α LH | −0.07 to −0.32 | −0.04 to −0.11 |
| α LW | +0.22 to +0.31 | −0.04 to −0.09 |

\* ac3's net α (−1.46) is not reliable: removing the change in its net α makes the T³
coefficient positive in some months (up to +0.61 in 2080), and 211 of the 500 copies
diverge in 2080 (54 in 2070). The mean is over the survivors, a biased sample; the
median would be no better. Elsewhere, at most 11 (copy, window) pairs diverge in any
experiment (fwd_ac3, net α).

### The RO's parts, the interactions and the RO's error

![effects of the RO's parts](../../results/ro_sensitivity/robustness_effects_params.png)

*The effects of R, F1, F2 and ε, and the noise (as in the paper's RO-experiments
figure); the control's change since 1870 minus their sum (the interactions between the
parts); and the control's change minus CESM2's (the RO's error in the change). The six
panels add up to CESM2's change since 1870. ac1_alphaT is left out: its RO and these
experiments are ac1's.*

- **The parts add up to the control's change until about 2040.** By 2080 the control's
  variance change is above the sum by +0.03 (published) to +0.37 K² (ac1); on skewness
  the control's drop is larger than the sum by 0.04 (published) to 0.14 (ac3). So up to
  about a third of the late drop in skewness comes from interactions between the parts.
- **Why the variance peaks later (about 2020–2030) than R's effect (about 2000–2010):**
  after 2010 the effects of the noise and F1 keep growing (+0.2 to +0.5 K² by 2080) and
  hold the variance up while R's effect falls.
- **Skewness is almost all R:** −0.31 to −0.35; the noise, F1, and F2 and ε each change
  it by less than about 0.07.
- **The RO's error in the variance change is small next to the effects** (−0.09 to
  −0.33 K², against R and the fluxes' ±1 K²). **Its error in the skewness change is not:**
  −0.15 to −0.21, about two-thirds of CESM2's change (−0.28) and half of R's effect.
  This is the late overshoot seen in the control.

### R_o and α

![effects of R_o and alpha](../../results/ro_sensitivity/robustness_effects_Ro_alpha.png)

*The effects of R_o (ocean dynamics) and of the net heat flux feedback α, and
R_o + α − R: R = R_o − α, so this is the interaction between fixing R_o and α
separately, against fixing them together.*

- **Before about 2040 the split is clean:** R_o + α − R is within ±0.05 in every case.
  Until 2010 the rise in variance comes from α (+0.32 to +0.46 K² in 2010), not R_o
  (−0.09 to +0.11). With ĥ refitted in every window, R_o lowers it (−0.29 K²; see
  "ĥ: one regression, per calendar month, or per window").
- **By 2080 the variance split isn't additive, and its interaction differs in sign
  between cases:** R_o + α − R ranges from −0.49 K² (published) to +0.37 K² (ac1). So the
  sizes of R_o's and α's late effects on the variance are not robust; their signs are
  (α lowers it by about 1 K², R_o raises it by 0.1–0.7 K²).
- **On skewness the split is close to additive** (|R_o + α − R| ≤ 0.08, published
  +0.13): R_o lowers skewness by about 0.2 (every case but published) and α by 0.12–0.21.

### The parts of α

![effects of alpha's parts](../../results/ro_sensitivity/robustness_effects_alpha_parts.png)

*The effects of α's shortwave, latent heat and longwave parts, and their sum minus the
net α's effect (sensible heat, which has no experiment of its own, plus the interactions).*

- **The parts add up to the net α** within 0.18 K² in variance and 0.06 in skewness.
- **Shortwave drives the rise and fall of the variance** (2010: +0.32 to +0.43 K²; 2080:
  −1.09 to −1.65 K²) **but changes the skewness little** (it raises it by about 0.05 in
  2010 and lowers it by 0.02–0.12 by 2080).
- **Latent heat and longwave lower the skewness after 2000** (each −0.04 to −0.11 by
  2080), while longwave raises the variance (+0.22 to +0.31 K²).
- For claim 3 ("the asymmetry is driven largely by surface heat fluxes"): measured by
  skewness, a quarter to two-fifths of the control's drop since 1870 comes from the
  fluxes (net α −0.12 to −0.21 of −0.43 to −0.49), mostly latent heat and longwave,
  little from shortwave.

### α's ĥ term (#1, Dec 9, 2026)

α from XRO's fit has an ĥ term (the flux's part of F₁). A surface flux has no direct physical
reason to depend on the thermocline depth, and the ĥ term might take El Niño/La Niña asymmetry
away from α's T terms. Two questions, answered from existing runs. Effects are as above:
control minus experiment, mean over 500 copies, on DJF skewness and on the warm and cold
contributions to the DJF variance (K²).

**Bookkeeping: which experiment holds α's ĥ term.** The R_o experiment fixes only R_o's T terms
(T, T², T³); the α experiments fix all of α's terms, ĥ included. α's ĥ term fixed alone
(`term_split.py`, ac1; net heat flux):

| α's ĥ term fixed alone | Skewness | Warm (K²) | Cold (K²) |
|---|---|---|---|
| Change since 2010 removed, effect in 2080 | −0.004 | +0.015 | +0.025 |
| Change since 1870 removed, effect in 2010 | −0.004 | −0.003 | +0.004 |

Booked with R_o instead of α, it would move R_o's effect on skewness after 2010 from −0.172 to
about −0.176 and α's from −0.165 to −0.159. `ac1_split`'s α experiments without the ĥ term
agree: the net flux's skewness effect from 2010 to 2080 is −0.14 either way. The shortwave's
variance effect in 2080 changes from −1.40 (ĥ fixed) to −1.18 K² (ĥ left free).

**Estimation: ĥ as a predictor.** Leaving ĥ out of α's fit changes α's T terms, and R_o's by the
same amount, since R = R_o − α and R doesn't change. The only check so far is ac1_alphaT (α
fitted on T alone at lag 0, without an instrument). Change in the effect on skewness from 2010
to 2080 (each experiment removes the change since 1870):

| Experiment | ac1 (α with ĥ) | ac1_alphaT (α on T alone) |
|---|---|---|
| R_o | −0.20 | −0.22 |
| α, net heat flux | −0.14 | −0.17 |
| α, shortwave | −0.11 | −0.17 |
| R (the same RO) | −0.31 | −0.31 |

- **The R_o/α split of the post-2010 skewness decline doesn't depend on ĥ:** the bookkeeping is
  negligible, and α on T alone moves R_o's share by 0.02.
- ac1_alphaT changes two things (no ĥ, no instrument). The one-change test, ĥ as an instrument
  but not as a predictor, is done in the next section ("T, lag 2, h inst.").

### Ways to fit α (Dec 11, 2026)

![effects by fit of alpha](../../results/ro_sensitivity/alpha_on_T.png)

ac1's RO and control, with α (net heat flux and shortwave) refitted six ways
(`ro_sensitivity/alpha_on_T.py`; table `results/ro_sensitivity/alpha_on_T.txt`). Every fit
has 1 annual harmonic per term and, unless stated, a constant without a seasonal cycle:

- **h, lag 2**: predictors T, T², T³ and ĥ; the predictors 2 months earlier as instruments
  (ac1's fit; reproduces ac1's α within 0.007 yr⁻¹);
- **h, lag 0**: the same predictors, least squares;
- **T, lag 2**: T, T², T³ only, their values 2 months earlier as instruments;
- **T, lag 2, h inst.**: as T, lag 2, with ĥ 2 months earlier as a further instrument
  (two-stage least squares);
- **T, lag 0**: T, T², T³ only, least squares;
- **T, lag 0, no const**: the same without the constant (ac1_alphaT's fit).

Effect on DJF skewness, change from 2010 to 2080 (control minus experiment, mean over 500
copies; "other" = net minus shortwave):

| Fit | α, net | R_o | α, shortwave | α, other fluxes |
|---|---|---|---|---|
| h, lag 2 (ac1) | −0.14 | −0.20 | −0.12 | −0.09 |
| h, lag 0 | −0.16 | −0.25 | −0.13 | −0.07 |
| T, lag 2 | −0.15 | −0.12 | −0.11 | −0.13 |
| T, lag 2, h inst. | −0.16 | −0.06 | −0.13 | −0.14 |
| T, lag 0 | −0.17 | −0.19 | −0.14 | −0.09 |
| T, lag 0, no const | −0.18 | −0.21 | −0.17 | −0.05 |

- **α's own late effect on skewness hardly depends on the fit** (−0.14 to −0.18). R_o's does:
  it is −0.19 to −0.25 except in the two T-only fits with lag-2 instruments (−0.06, −0.12).
- **Why those two differ: an omitted-variable bias.** T two months earlier is correlated with
  ĥ now (−0.23 to −0.33 by window, against −0.05 to +0.10 at lag 0), and Q regresses on ĥ
  (γ ≈ 0.7–0.8 yr⁻¹ for the net flux, with T in units of its standard deviation). Without ĥ
  as a predictor, the lag-2 instrument loads part of γĥ onto the T terms: α₁ of the net flux
  in 1870 is 0.74 (T, lag 2) against 0.97–1.05 in the other fits. At lag 0 the instrument is
  nearly uncorrelated with ĥ, so leaving ĥ out barely changes α. γ is a regression
  coefficient, not a claim that the flux responds to ĥ; including it only keeps that
  correlation out of the T terms.
- **Without the constant, α₂ is biased low**, because T² has a nonzero mean (net flux α₂ in
  2080: 0.17 without, 0.30 with). This moves skewness between the shortwave and the other
  fluxes (shortwave −0.17 against −0.14), not between α and R_o.
- **An equivalent view of R_o:** fitting R with lag-2 instruments, then R_o by fitting
  dT/dt − Q − F₁ĥ on T, T², T³ (and the constant) with the same instruments, gives
  R_o = R + α exactly (checked to 1e-13 in 1870, 2010, 2080) when α is fitted with those
  same instruments and predictors. So the choice of α's fit is the choice of R_o's.
- Candidate default: **T, lag 0** with the constant (α on T alone, as in the appendix
  derivation; least squares, so no omitted-ĥ bias through the instrument).

### Why published gives R_o no part in the late skewness drop (Dec 11, 2026)

![published vs ac1](../../results/ro_sensitivity/published_vs_ac1.png)

In the published settings R_o's effect on skewness from 2010 to 2080 is +0.02; in ac1,
−0.20. The two differ in seven settings. 14 cases change one setting, or one group, at a time
from either end (`src/ro_cases.py`, tags `pub_*` and `ac1_*`; `ro_sensitivity/published_vs_ac1.py`,
table `results/ro_sensitivity/published_vs_ac1.txt`). R_o's effect on skewness, 2080 minus 2010:

| Case | Change | R_o |
|---|---|---|
| published | | +0.02 |
| pub_const | + constant | +0.05 |
| pub_mean | mean removed, not median | +0.01 |
| pub_lag2 | lag 2 instruments | −0.03 |
| pub_ac1 | 1 harmonic | −0.05 |
| pub_hconst | ĥ from one regression | +0.01 |
| pub_fitnoise | memory-corrected noise | +0.03 |
| pub_alphaxro | α from XRO's fit (with ĥ) | −0.07 |
| pub_center | mean removed + constant | −0.11 |
| pub_fit | lag 2 + 1 harmonic + XRO's α | −0.11 |
| ac1_noconst | ac1 without the constant | −0.08 |
| ac1_median | ac1, median removed | −0.17 |
| ac1_lag1 | ac1, lag 1 | −0.17 |
| ac3 | ac1, 3 harmonics | −0.17 |
| ac1_hmonth | ac1, ĥ per month | −0.18 |
| ac1_resnoise | ac1, residual noise × 1.45 | −0.19 |
| ac1_alphamonth | ac1, α per month on T | −0.21 |
| ac1 | | −0.20 |

- **No single setting explains it.** From published, each change alone moves R_o by at most
  −0.09 (α from XRO's fit).
- **Two groups each recover about half:** centering (mean removed and a constant;
  pub_center −0.11) and the fit (lag 2, 1 harmonic, XRO's α; pub_fit −0.11). From the ac1
  end, only the constant matters on its own (ac1_noconst −0.08); the rest stay within 0.04
  of ac1.
- **The constant matters only together with removing the mean**: added alone to published
  (median removed) it does nothing (+0.05), but in ac1 removing it halves R_o's effect.
- **The α fit is not the main cause**: per calendar month on T (published's α) versus
  XRO's fit changes R_o's effect by 0.01 at the ac1 end (ac1_alphamonth) and by 0.09 at the
  published end (pub_alphaxro).
- R itself changes less: −0.28 (published) against −0.31 (ac1). What moves is the split of
  R between R_o, α and their interaction (published leaves −0.14 in the interaction, ac1
  +0.04).

### Why published matches CESM2's early rise in asymmetry (Dec 11, 2026)

The same 14 one-change cases, read for the control's asymmetry (warm − cold, K²: the
variance from DJF values above each window's 75th percentile minus that from values
below its 25th, both about the window's median, mean over members or copies) and the
skewness of DJF T. "1870" is the value in the 1870 window, the other columns its changes.
R₂ is the fitted T² coefficient of R, annual mean (yr⁻¹, T in units of its standard
deviation). Script `ro_sensitivity/centering.py`, table `results/ro_sensitivity/centering.txt`
(part A, with every case).

| Case | Asym. 1870 | 1870 → 2010 | 2010 → 2080 | Skewness 2010 → 2080 | R₂ in 1870 / 2010 / 2080 |
|---|---|---|---|---|---|
| CESM2 | 0.26 | +0.22 | −0.46 | −0.26 | |
| published | 0.43 | +0.17 | −0.68 | −0.42 | 0.35 / 0.29 / 0.03 |
| pub_mean (mean removed) | 0.27 | +0.04 | −0.38 | −0.22 | 0.24 / 0.18 / 0.04 |
| pub_center (mean removed + constant) | 0.45 | +0.08 | −0.60 | −0.33 | 0.40 / 0.30 / 0.09 |
| pub_const (+ constant) | 0.49 | +0.12 | −0.63 | −0.36 | 0.41 / 0.32 / 0.09 |
| pub_lag2, pub_ac1, pub_hconst, pub_fitnoise | 0.39–0.49 | +0.17 to +0.19 | −0.64 to −0.79 | −0.35 to −0.47 | |
| ac1_median | 0.35 | +0.06 | −0.72 | −0.42 | 0.39 / 0.31 / −0.13 |
| ac1_noconst | 0.20 | +0.02 | −0.43 | −0.26 | 0.19 / 0.14 / −0.06 |
| ac1 | 0.36 | +0.00 | −0.69 | −0.42 | 0.35 / 0.26 / −0.07 |

- **The early rise comes from removing the median, not from the fit.** Lag 1, 3
  harmonics, ĥ per month and the noise each keep it (+0.17 to +0.19); removing the mean
  instead drops it to +0.04. From the ac1 end, removing the median alone gives only +0.06:
  it works together with the missing constant.
- **How:** with the median removed, T's mean is the mean − median offset, which follows
  CESM2's own skewness (+0.04σ in 1870, +0.07σ in 2010, −0.02σ in 2080). Without a
  constant, the fit absorbs it mostly into R₂ (T² has the largest mean of the
  predictors): published's R₂ is 0.11 above pub_mean's in 1870 and 2010, and about the
  same in 2080, when the offset is gone. So the published fit's nonlinearity partly
  follows CESM2's skewness through the centering, not only the dynamics.
- **What it costs:** the higher R₂ makes the asymmetry grow with the variance until 2010,
  as in CESM2, but also makes the 1870 asymmetry too large (0.43 against 0.26) and the late
  drop too large (−0.68 against −0.46), since the extra R₂ is gone by 2080.
- **No case gets all three** (the 1870 level, the early rise, the late drop): the
  mean-removed cases without a constant (pub_mean, ac1_noconst) get the level and the late
  drop (ac1_noconst: −0.43 and skewness −0.26, against −0.46 and −0.26) but not the rise.
  So published's closer match to the warm and cold changes is a compensation, not
  evidence for its dynamics.
- Not explained here: published's deeper ĥ autocorrelation in 1870 (ĥ per month with
  lag 1).

## Other variables as T

![T variables, changes](../../results/ro_sensitivity/tvar_control_change.png)

*As the control figure, for ac1 (Niño 3 SST), ac1_t50 (T₅₀: Niño 3 temperature averaged
over the top 50 m) and ac1_rsst (relative SST: Niño 3 SST minus the 15°S–15°N mean
SST), each compared with CESM2 in its own variable (thick gray: solid SST, dashed T₅₀,
dotted relative SST). All three are ac1 otherwise.*

Change 1870 → 2080 in CESM2, and the RO's error in it (RO − CESM2, same variable):

| Statistic | SST: CESM2 | SST: RO error | T₅₀: CESM2 | T₅₀: RO error | RSST: CESM2 | RSST: RO error |
|---|---|---|---|---|---|---|
| warm − cold (K²) | −0.24 | −0.45 | −0.34 | −0.52 | −0.09 | −0.37 |
| skewness | −0.28 | −0.21 | −0.29 | −0.16 | −0.21 | −0.29 |
| σ (K) | +0.12 | −0.05 | +0.22 | −0.05 | +0.10 | −0.09 |

- **The asymmetry overshoot doesn't depend on the variable.** The RO's asymmetry change is
  two to three times CESM2's for SST and T₅₀, and about five times for relative SST
  (whose change in CESM2 is small).
- **Neither variable fixes the late-century seasonal phase of skewness**
  (`tvar_seasonal.png`): CESM2's minimum is in May in all three variables; T₅₀ and
  relative SST flatten the RO's October minimum instead of moving it.
- **T₅₀ is the most consistent case for the flux attribution**, since α's fluxes are
  turned into warming rates with a 50 m layer, the layer T₅₀ averages over.

![T variables, R_o and alpha](../../results/ro_sensitivity/tvar_effects_Ro_alpha.png)

*Effects of R_o and α, and their interaction, for the three variables (as above).*

| Effect in 2080 | SST (ac1): variance (K²) | SST (ac1): skewness | T₅₀: variance (K²) | T₅₀: skewness |
|---|---|---|---|---|
| R | −1.19 | −0.34 | −0.94 | −0.31 |
| R_o | +0.27 | −0.20 | +0.59 | −0.20 |
| α net | −1.09 | −0.19 | −1.06 | −0.14 |
| R_o + α − R | +0.37 | −0.05 | +0.47 | −0.02 |
| α SW | −1.40 | −0.06 | −1.65 | −0.03 |

- **With T₅₀ the attribution is the same as with SST:** α drives the rise (2010: +0.54 K²)
  and the fall (2080: −1.06 K²) of the variance, shortwave most of it; on skewness, R_o
  and α each lower it, R_o somewhat more (−0.20 against −0.14).
- **The variance's R_o / α split has a large interaction by 2080 in T₅₀ too** (+0.47 K²),
  so as with SST, only the signs of R_o's and α's late effects on the variance are
  robust.
- **For relative SST, read only the statistics.** α uses Niño 3's fluxes, but the
  tendency of relative SST also has the tropical mean's, so those go into R_o.

## Mixed-layer depth and shortwave penetration (#9)

![MLD effects on variance and skewness](../../results/ro_sensitivity/mld_effects_var_skew.png)

*Effects of R_o and α (net and by flux) on the variance (K²) and skewness of DJF T, for
ac1 with the fluxes turned into warming rates with different layer depths H (script
`mld.py`):*
- *50 m: constant (ac1);*
- *seasonal: CESM2's ensemble-mean Niño 3 mixed-layer depth seasonal cycle in
  1850–1889, scaled to a 50 m mean;*
- *seasonal + trend: that depth in every month of the record, so it also shoals under
  warming;*
- *each of the last two with shortwave penetration: only the shortwave absorbed above H
  warms the layer.*

*Only α (and so R_o = R + α) changes; the RO, its control, and the R experiment are
ac1's.*

| Effect in 2080 | 50 m: variance (K²) | 50 m: skewness | Seasonal: variance | Seasonal: skewness | Seasonal + trend: variance | Seasonal + trend: skewness |
|---|---|---|---|---|---|---|
| R_o | +0.27 | −0.20 | +0.42 | −0.15 | +0.94 | −0.04 |
| α net | −1.09 | −0.19 | −1.16 | −0.22 | −2.83 | −0.27 |
| α SW | −1.40 | −0.06 | −1.37 | −0.06 | −1.44 | −0.16 |
| α LH | −0.17 | −0.10 | −0.27 | −0.15 | −1.35 | −0.11 |
| α LW | +0.31 | −0.09 | +0.28 | −0.09 | +0.26 | −0.07 |

- **A seasonal H changes little** (each effect by ≤ 0.15).
- **A shoaling H more than doubles the net α's effect on the variance** (−2.83 K²),
  mostly through latent heat (−1.35 K²), with R_o compensating (+0.94 K²). On skewness it
  moves the late drop from R_o to α: α −0.27, R_o −0.04.
- **Shortwave penetration changes every effect by ≤ 0.1.**
- So whether the shoaling counts as part of α's change (an open decision) decides how
  the skewness drop splits between ocean dynamics and fluxes; R's total effect doesn't
  depend on it.

## ĥ: one regression, per calendar month, or per window

![h_hat cases, changes](../../results/ro_sensitivity/hhat_control_change.png)

*As the control figure, for ac1 (ĥ = h − cT with one coefficient c = 0.48 for all months
and windows) and three cases that fit c per calendar month (ac1_hmonth; c reaches 0.8–1.0
in September–November), per window (ac1_hwin; c rises from 0.44 to 0.56), or both
(ac1_hwin_month). The published settings fitted ĥ per calendar month.*

| In 2080 | ac1 | per month | per window | both |
|---|---|---|---|---|
| Skewness error (RO − CESM2) | −0.22 | −0.13 | −0.21 | −0.11 |
| Asymmetry change 2010 → 2080 (K²; CESM2 −0.46) | −0.69 | −0.51 | −0.68 | −0.50 |
| Effect of R on variance (K²) | −1.19 | −0.58 | −0.87 | −0.22 |
| Effect of R_o on variance (K²) | +0.27 | +0.47 | +0.53 | +0.77 |
| Effect of α net on variance (K²) | −1.09 | −1.10 | −1.24 | −1.35 |
| Effect of R on skewness | −0.34 | −0.33 | −0.34 | −0.31 |

- **Fitting ĥ per calendar month improves the fit** (`hhat_seasonal.png`): the 2080
  errors in asymmetry and skewness shrink by a third to two-fifths, and σ's error to
  ≤ 0.02 K.
  It doesn't fix the late-century phase of skewness (the RO's minimum is still in
  October, shallower: about −0.3 instead of −0.57).
- **Fitting ĥ per window changes nothing in the fit** but moves variance from R to R_o,
  in both periods. ĥ = h − cT, so a c that changes between windows moves F₁c from F₁ĥ
  into R. Effects on the variance of DJF T in 2010 (K², change since 1870 removed;
  `tables_hhat.txt`):

  | In 2010 | ac1 | per month | per window | both |
  |---|---|---|---|---|
  | R | +0.43 | +0.41 | +0.26 | +0.26 |
  | R_o | +0.04 | +0.05 | −0.29 | −0.24 |
  | α, net heat flux | +0.41 | +0.39 | +0.51 | +0.47 |
  | α, shortwave | +0.43 | +0.35 | +0.45 | +0.36 |

  The early rise still comes from α, more clearly than in ac1, but per window R_o lowers
  the variance before 2010 instead of leaving it unchanged. The skewness effects don't
  change (2010: within 0.02; 2080: R −0.31 to −0.34, R_o −0.16 to −0.20, α −0.14 to
  −0.19).
- **The flux and skewness attributions are robust to ĥ**: α net −1.1 to −1.35 K², R on
  skewness −0.31 to −0.34. The variance split between R and R_o is not.
- ac1 (one regression) stays the reference case (decision pending, #12).

### ĥ in units of thermocline displacement (Dec 11, 2026)

![h units](../../results/ro_sensitivity/h_units.png)

ĥ comes from sea level, so its rise over time could partly be thermal expansion rather than
thermocline displacement, and that would show up as a rise in F₁ (outline Fig. S9). ac1
refitted with ĥ multiplied by a factor s per window (`ro_sensitivity/h_units.py`; table
`results/ro_sensitivity/h_units.txt`): sea level as is (s = 1); corrected for the warming's
thermal expansion of the top 70 m (s = 0.93 by 2080); or converted with the stratification
(the density difference between 305 m and the top 50 m; s = 0.85 by 2080). Effects on the
variance of DJF T in 2080 (K², change since 1870 removed):

| Experiment | sea level | expansion | stratification |
|---|---|---|---|
| F₁ (annual mean in 2080, yr⁻¹) | 2.37 | 2.55 | 2.81 |
| F₁ | +0.49 | +0.56 | +0.65 |
| ĥ's noise | +0.42 | +0.34 | +0.18 |
| F₂ | −0.06 | −0.09 | −0.19 |
| F₁, F₂ and ĥ's noise together | +0.60 | +0.61 | +0.62 |

- **The correction makes F₁'s rise steeper, not flatter**: rescaling ĥ by s divides F₁ by s
  and multiplies F₂ and ĥ's noise by s, and s falls over time.
- **Only the joint effect of F₁, F₂ and ĥ's noise is independent of ĥ's units** (+0.60 to
  +0.62 K²); how it splits among them is not. The effects on skewness are all small
  (|effect| ≤ 0.05).

## Seasonal constant

*ac1_cseas: as ac1, with the constant given one seasonal harmonic, to test whether the
flat constant causes the late-century phase error of skewness (`cseas_*.png`).*

- **It makes the fit slightly worse:** the skewness error in 2080 is −0.26 (ac1: −0.22),
  the cold contribution's +0.30 K² (ac1: +0.21). By calendar month, its 2080 skewness
  keeps the October minimum and deepens it (−0.85, ac1 −0.57). The flat constant is not
  the cause of the phase error.

## Fixing the constant in the experiments

*Script `scripts/cesm2/ro_sensitivity/fix_constant.py`; figure
`results/ro_sensitivity/fix_constant_effects.png`, numbers in `fix_constant_effects.txt`.*

The R, R_o and α experiments fix their terms (T, T², T³; α also h) to 1870, but the T
equation's constant c_T (flat through the year in ac1) keeps changing in every one of them.
With T's monthly means removed, c_T roughly balances the mean of the nonlinear terms (about
−R₂⟨T²⟩), so fixing R₂ alone could leave an offset. The experiments were repeated with the
constant fixed too: R with c_T fixed; R_o and α with the change in their own constants
removed (α's constant is minus that of the flux's fit, which alpha.nc doesn't keep; R_o's is
c_T plus α's); and c_T alone. Same seed and initial condition as the control.

![fix constant](../../results/ro_sensitivity/fix_constant_effects.png)

*Effects (control minus experiment, relative to 1870 terms) on DJF skewness and on the
variance of DJF T (K²) in the 2010 and 2080 windows, mean over the 500 copies kept, with
±1 standard error. Gray: the existing experiments (constant changing); purple: with the
constant fixed too.*

| Effect in 2080 | Skewness: existing | Skewness: constant fixed | Variance (K²): existing | Variance (K²): constant fixed |
|---|---|---|---|---|
| R | −0.34 | −0.35 | −1.19 | −1.13 |
| R_o | −0.20 | −0.20 | +0.27 | +0.28 |
| α (net flux) | −0.19 | −0.20 | −1.09 | −1.07 |
| c_T alone | — | −0.02 | — | +0.01 |

- **The constant barely matters.** Its own change since 1870 lowers 2080 skewness by 0.017,
  and fixing it moves no skewness effect by more than 0.02.
- **The split after 2010 holds.** The change of the skewness effect from 2010 to 2080 is
  −0.20 (existing) vs −0.23 (constant fixed) for R_o, and −0.14 vs −0.14 for α.

## T₅₀, mixed-layer depth and ENSO's spatial structure (#13)

*Diagnostics for whether the late drop in skewness, and its different R_o / α splits for
SST, T₅₀ and a shoaling mixed layer, come with changes in the T₅₀–SST relation, in the
Niño 3 mixed-layer depth, or in ENSO's spatial structure. Each is shown for the 40-year
windows centered on 1870, 2010 and 2080 and for DJF, MAM, JJA and SON seasonal means.
Scripts in `scripts/cesm2/explore/` (`nino3_scatter.py`, `eof_by_window.py`,
`composites_by_window.py`); figures in `results/structure/`.*

![T50 vs SST](../../results/structure/nino3_scatter_T50.png)

*Niño 3 T₅₀ anomaly against Niño 3 SST anomaly (all members), with the correlation r,
the least-squares slope (red), and means in 0.5 K bins of SST (black).*

- **T₅₀ follows SST closely and linearly in every season and window** (r = 0.98–1.00).
  The slope is slightly above 1 and grows late (DJF 1.06 → 1.07 → 1.14). So a
  weakening T₅₀–SST relation does not explain why the R_o / α split differs between
  SST and T₅₀.

![MLD vs SST](../../results/structure/nino3_scatter_mld.png)

*Niño 3 mixed-layer depth (total, m) against Niño 3 SST anomaly, as above.*

- **The mean mixed layer shoals by about 25%** (1870 → 2080: DJF 32 → 24 m, JJA 52 → 39 m).
- **The El Niño / La Niña asymmetry of the depth is season dependent and modest.**
  In MAM the layer is shallower in El Niño (−1.7 → −0.9 m/K); in SON deeper
  (+0.4 → +1.3 m/K). Before 2080, DJF shows an inverted U, with a shallower layer for
  strong events of both signs.

![EOF profiles](../../results/structure/eof_profiles.png)

*Leading EOF of seasonal-mean SST anomalies over 120°E–80°W, 10°S–10°N, per season and
window (cos-latitude weighted, SST and SSH regressed on its standardized PC), averaged
over 5°S–5°N. Rows 3 and 4 scale SSH to 1870 stratification: by α (thermal expansion
coefficient, top 70 m), and by the density step across the thermocline (Δρ = ρ at 305 m
minus ρ over the top 50 m, from the forced equatorial temperature section, gsw, SA = 35).
Niño 3 factors (1870 value / window value): α 0.98 (2010) and 0.92 (2080); Δρ 0.95 and 0.82.
Explained variance: DJF 85–87%, MAM and JJA 66–75%.*

- **The SST pattern shifts east in MAM and JJA by 2080**, not in DJF (the DJF peak
  stays near 200°E; its amplitude goes 1.5 → 1.8 → 1.6 K).
- **The SSH pattern doesn't shift east.** It grows in the east in every season
  (DJF 6 → 7.5 → 8.7 cm).
- **Scaled by Δρ, the 2010 → 2080 SSH growth in the east nearly disappears.** It is the
  stratification increasing. The 1870 → 2010 growth, and the deeper western minimum in
  DJF 2080, are not.

![EOF meridional](../../results/structure/eof_meridional.png)

*As above, averaged over Niño 3 longitudes (150°W–90°W), against latitude.*

- **The SST pattern hardly narrows meridionally** from 2010 to 2080 (slightly north of
  5°N in JJA and SON). The contraction is zonal, not meridional.

![composites](../../results/structure/composite_profiles.png)

*El Niño and La Niña composites (the top and bottom 10% of the Niño 3 SST anomaly in
each season and window) of equatorial (5°S–5°N) SST, SST divided by the composite's
Niño 3 SST, SSH (La Niña sign-flipped), and the mean SST minus its 120°E–80°W mean; 2010
solid, 2080 dashed. Differences 2080 − 2010: `composite_differences.png`.*

- **In DJF only El Niño changes:** it loses its central Pacific warming (about −1 K
  near 185°E, −0.28 in shape). La Niña changes by less than 0.1. This change is
  asymmetric, the kind that would lower skewness.
- **In MAM both phases lose their central Pacific warming** (about −0.45 in shape).
- **The mean zonal gradient flattens** (west about −0.8 K, east +0.5 to +0.9 K).

![composites, total relative SST](../../results/structure/composite_rsst_total.png)

*The composites' total relative SST: climatology plus composite anomaly, minus the
15°S–15°N mean SST of the same samples; climatology black.*

- **In DJF 2080, El Niño's relative SST is nearly flat across the basin** (about +0.6 to
  +1.7 K). In 2010 it peaked at +2 K near 185°E and fell to 0 at 250°E. So in 2080,
  Niño 3 is above the tropical mean during El Niño, though its anomaly is smaller.
- **La Niña's relative SST rises with the climatology's.**

**Summary.** The T₅₀–SST relation doesn't change, and the mixed-layer depth asymmetry is
modest. ENSO's structure does change after 2010:
- El Niño loses its central Pacific warming in DJF, so the change is asymmetric;
- the SST pattern shifts east in spring and summer;
- the mean zonal SST gradient flattens.

These are the kinds of change that could lower skewness through both ocean dynamics and
fluxes. Whether they account for R_o's and α's shared skewness effects is not yet
tested.

**Suggestion:** pursue this as a question, since the answer decides whether the R_o / α
split of the skewness drop needs a choice of mixed-layer depth at all.

## Harmonics and the instrument's lag: round-trip biases (Dec 11, 2026)

Do more seasonal harmonics, or forward differences with a lag-1 instrument (stronger after
the spring barrier), bias the fit more than ac1? From the round trips already saved
(`roundtrip.py`, `results/ro_sensitivity/<case>/roundtrip.nc`). The RO fitted to CESM2 in
1870 and in 2080 is taken as the truth. It is simulated 5 times at CESM2's sample size
(100 members × 40 years) and refitted with the same settings, h left as simulated. Bias =
mean refit over the 5 seeds minus the truth, in each calendar month. R₁, R₂ and R₃ are
the T equation's linear, quadratic and cubic coefficients (yr⁻¹, T in units of its
standard deviation).

**Bias in each window** (largest |bias| over months; 1870 / 2080):

| Case | R₂ | R₃ | Linear terms (annual-mean bias) |
|---|---|---|---|
| ac1 (centered, lag 2, 1 harmonic) | 0.08 / 0.16 (Jul) | 0.04 / 0.06 | R₁ −0.03 / +0.04 |
| ac2 (2 harmonics) | 0.27 / 0.24 (May–Jul, too high) | 0.07 / 0.04 | |
| ac3 (3 harmonics) | 0.30 / 0.27 | 0.34 (Jun–Aug) / 0.09 | |
| fwd_ac1 (forward, lag 1, 1 harmonic) | 0.15 / 0.09 | 0.06 / 0.05 | R₁ −0.14 / −0.20 (true 0.19 / −0.03), F₁ −0.13 / −0.12, F₂ −0.16 / −0.18 |

The biases are 5–8 times the spread over seeds, so they are not sampling noise. The
README's "ac1 recovers R₂ and R₃ within 0.07 in every month" holds in 1870 only; in 2080
ac1's R₂ is 0.16 too high in July.

**Bias in the change from 1870 to 2080**, which is what the experiments depend on: the
refitted change minus the true change, rms over months (largest month in brackets):

| Case | R₁ | R₂ | R₃ |
|---|---|---|---|
| ac1 | 0.09 (0.16) | 0.06 (0.09) | 0.05 (0.09) |
| fwd_ac1 | 0.08 (0.13) | 0.07 (0.12) | 0.02 (0.03) |
| ac2 | 0.13 (0.22) | 0.07 (0.14) | 0.05 (0.10) |
| ac3 | 0.43 (0.89) | 0.13 (0.25) | 0.17 (0.43) |
| fwd_ac3 | 0.31 (0.61) | 0.13 (0.27) | 0.09 (0.21) |

True annual-mean changes: R₁ and R₂ −0.2 to −0.5, R₃ +0.1 to +0.3. Standard error of the
mean refitted change: 0.02–0.04 for the 1-harmonic cases, up to 0.13 (ac2's R₁) and 0.17
(ac3's R₁).

- **With 1 harmonic, centered (lag 2) and forward (lag 1) differences are about equally
  biased in the change.** Forward's bias is in the level of the linear terms (R₁, F₁, F₂
  too weak), nearly the same in both windows, so it mostly cancels in the change. It does
  not cancel in levels (σ about 0.06 K too low throughout in the forward cases).
- **A lag-1 instrument doesn't fix the extra harmonics:** fwd_ac3 is about as biased as
  ac3. The problem is the number of seasonal coefficients for the sample size more than
  the instrument's lag.
- **ac2's level bias in R₂ mostly cancels in the change** (rms 0.07, like ac1), so its
  seasonal experiments are a fair comparison. Its R₁ and R₃ changes are noisy with 5
  seeds (standard error about 0.1).
- So for the paper's claims (changes over time and their seasonal attribution) the
  choice between centered lag 2 and forward lag 1 matters little at 1 harmonic; for
  levels, forward's bias matters more. A stronger instrument without forward's bias
  would be lags 2 and 3 together (overidentified two-stage least squares; not in ro_tools).
- Caveats: 5 seeds, two windows. The round trip sees only the biases that its
  simulation reproduces (it does show forward's level bias). There is no fwd_ac2 case,
  and ac1_lag1 (centered, lag 1) has no round trip.

### Seasonal attribution after 2010 with 2 harmonics (Dec 11, 2026)

![ac2 seasonal split](../../results/ro_sensitivity/season_split_effects_ac2.png)

Does a second harmonic move the 2010 → 2080 attribution earlier in the year (into the
spring and summer, when ENSO's pattern shifts east; #13, #14)? `season_R.py`,
`season_split.py` and `term_split.py` with `late ac2` (tables
`season_R_effects_ac2.txt`, `season_split_effects_ac2.txt`; ac1's without the suffix).
Effect in 2080 of removing the change since 2010 in one 3-month window only (control
minus experiment, mean over 500 copies, standard errors ≤ 0.01). The windows overlap, so
the rows show timing; they don't add up to the total. Both cases fit α with XRO's fit
(with ĥ).

Whole R, variance of DJF T (K²):

| | MJJ | JJA | JAS | ASO | SON | OND | All months |
|---|---|---|---|---|---|---|---|
| ac1 | −0.24 | −0.46 | −0.64 | −0.73 | −0.74 | −0.61 | −1.75 |
| ac2 | −0.05 | −0.09 | −0.27 | −0.65 | −0.99 | −0.83 | −1.22 |

Skewness of DJF T:

| | MJJ | JJA | JAS | ASO | SON | OND | NDJ | All months |
|---|---|---|---|---|---|---|---|---|
| R, ac1 | −0.02 | −0.09 | −0.15 | −0.17 | −0.15 | −0.09 | −0.05 | −0.27 |
| R, ac2 | −0.05 | −0.10 | −0.16 | −0.20 | −0.18 | −0.10 | −0.02 | −0.28 |
| R_o, ac1 | −0.02 | −0.08 | −0.13 | −0.13 | −0.09 | +0.01 | +0.08 | −0.17 |
| R_o, ac2 | −0.06 | −0.12 | −0.17 | −0.19 | −0.10 | +0.07 | +0.17 | −0.14 |
| α, ac1 | +0.01 | 0.00 | −0.02 | −0.04 | −0.07 | −0.10 | −0.10 | −0.17 |
| α, ac2 | +0.08 | +0.10 | +0.09 | −0.01 | −0.10 | −0.15 | −0.15 | −0.14 |

- **No shift into spring with 2 harmonics.** R's skewness drop has the same timing (peak
  ASO in both); its variance drop moves *later* (ac2: almost all from ASO–OND; ac1: much
  of it already from JJA–JAS).
- **R_o's skewness effect starts in June–September in both**, a little larger in summer
  with 2 harmonics (JJA −0.12 against −0.08) and more positive in early winter; similar
  totals. The summer timing, when ENSO's pattern shifts east, is robust to the number of
  harmonics.
- **α's seasonal pattern depends on the harmonics:** with 2, α raises skewness in
  May–September (+0.08 to +0.10) and lowers it more in October–January; with 1, summer is
  near zero. The totals are similar (−0.14, −0.17). ac2's summer R₂ is too high by about
  0.25 in each window of the round trip (above; it largely cancels in the change), so
  its summer α should be read with caution.
- Not run: 3 harmonics for 2010 → 2080. ac2's seasonal experiments for 1870 → 2010 are in
  `skewness_split_before_2010_ac2.md` (there R_o's changes move one to two months earlier).

## Removing the ensemble mean (Dec 11, 2026)

Wu et al. (2025, ERL 20, 104077) find that removing the ensemble mean of a large ensemble
lowers ENSO's amplitude and its forced change, against a running mean or a quadratic
trend: each member is part of the mean it is measured from, and the mean carries a residual
they relate to ENSO's rectification. Here the anomalies are each member minus the
100-member mean at each month; each window and calendar month's mean (ac1) or median
(published) over members and years is then removed. After the ensemble mean, the mean over
members is zero at every month, so removing the window's mean changes nothing (the fitting
data's mean T is 0.000); removing the median shifts T (previous section).

CESM2's DJF Niño 3 SST with five centerings (script `ro_sensitivity/centering.py`, part
B; total SST reconstructed from the EOFs). Same statistics as above, in K² except skewness;
the variance is the mean square about the window's median; the running means take 31
values of each calendar month, centered (one-sided in the first and last 15 years):

1. **ensemble mean**: removed at each month (ours);
2. **leave-one-out**: the mean of the other 99 members removed;
3. **member running mean**: each member's running mean removed from its total SST;
4. **ensemble mean + member running mean**: 1, then each member's running mean of its
   anomaly removed (each member's own decadal variability, rectified part included);
5. **running ensemble mean**: the running mean of the ensemble mean removed from each
   member's total SST.

| Centering | Variance 1870 | 1870 → 2010 | 2010 → 2080 | Asym. 1870 → 2010 | 2010 → 2080 | Skewness 2010 → 2080 |
|---|---|---|---|---|---|---|
| 1. ensemble mean | 1.51 | +0.71 | −0.42 | +0.21 | −0.46 | −0.26 |
| 2. leave-one-out | 1.54 | +0.72 | −0.43 | +0.22 | −0.47 | −0.26 |
| 3. member running mean | 1.53 | +0.70 | −0.42 | +0.26 | −0.54 | −0.29 |
| 4. ensemble mean + member running mean | 1.49 | +0.71 | −0.41 | +0.21 | −0.46 | −0.26 |
| 5. running ensemble mean | 1.54 | +0.71 | −0.43 | +0.27 | −0.52 | −0.29 |

- **The member's own share of the mean lowers the variance by about 2%** (2 against 1)
  and leaves its changes unchanged (within 0.01 K²).
- **Each member's own decadal variability doesn't matter** (4 against 1).
- **3 and 5 differ from 1 by up to 0.08 K² in the asymmetry** because they keep the
  ensemble mean's month-to-month departures from its running mean. Those have a standard
  deviation of 0.15–0.16 K, against 0.11–0.13 K from sampling alone (the spread over
  members / √100): the rest is forced (1870 window: Krakatoa, 1883) or, in 2080, likely the
  one-sided running mean at the end of the record. So 3 and 5 are not cleaner: they count
  forced and sampling departures as ENSO.
- **The RO's parameters barely change either** (round trip, `ro_sensitivity/roundtrip_ensmean.py`,
  `results/ro_sensitivity/<tag>/roundtrip_ensmean.nc`). The RO fitted to CESM2 in 1870
  and in 2080 is the truth; 5 synthetic ensembles of 100 members × 40 years (no forcing)
  are refitted as simulated and with the ensemble mean at each month removed, on the same
  seeds. The bias from removing the ensemble mean is the refit with it removed minus the
  refit as simulated: its annual mean over the cycle, mean over the 5 seeds (yr⁻¹, T and
  ĥ in units of their standard deviations), against the fit's own bias (as simulated
  minus truth):

  | Case, window | R₁ | R₂ | R₃ | F₁, F₂, ε | Fit's own bias, R₁ / R₂ |
  |---|---|---|---|---|---|
  | ac1_alphaTc, 1870 | −0.023 | −0.009 | +0.011 | −0.013 to +0.001 | −0.03 / +0.01 |
  | ac1_alphaTc, 2080 | −0.021 | +0.007 | +0.007 | −0.008 to −0.004 | +0.04 / +0.03 |
  | published, 1870 | −0.005 | −0.009 | +0.006 | −0.009 to −0.004 | +0.04 / −0.10 |
  | published, 2080 | −0.004 | −0.008 | +0.001 | −0.007 to −0.005 | +0.08 / +0.01 |

  In single calendar months the bias reaches 0.05 (ac1_alphaTc) and, with published's 3
  harmonics, 0.15 in R₂ in one month, against the fit's own monthly bias of up to 0.16 and
  0.40. It is about the same in both windows, so it nearly cancels in the 1870 → 2080
  changes (R₂ +0.016 against a true change of −0.42 for ac1_alphaTc). Removing the other
  members' mean instead (leave-one-out) gives the same biases, so they come from the
  sampling error common to all members, not from each member's own share. The synthetic
  ensembles are stationary within a window, so the test doesn't include a forced change
  in variance within the window.

## Late effects from a 2010 baseline (Dec 11, 2026)

![late effects, both baselines](../../results/ro_sensitivity/late_baseline.png)

*Effect in 2080 of each part's change since 2010, in the eight cases of the outline's case
comparison. Hollow: the late effects used so far (1870 baseline: the effect in 2080 minus
that in 2010, each experiment keeping the part at its 1870 values). Filled: the experiment
keeps the part at its 2010 values (2010 baseline), so the effect is that of the change since
2010 alone, without the interaction with the part's pre-2010 change.*

Script `ro_sensitivity/late_baseline.py` (`late_baseline.pbs`, one job per case; only the
windows from 2010 are simulated, with the control's seeds); table
`results/ro_sensitivity/late_baseline.txt` (with the warm and cold contributions and the
2010 baseline's standard errors, 0.002–0.02). ac1's 2010-baseline values reproduce the
"All months" effects of `season_R.py` and `season_split.py` (R −0.28, R_o −0.17, α −0.17 in
skewness). Ranges over the eight cases, 1870 baseline → 2010 baseline:

| Effect of | On variance (K²) | On skewness |
|---|---|---|
| R | −0.79 to −1.63 → −0.83 to −1.76 | −0.26 to −0.31 → −0.24 to −0.28 |
| R_o (published left out) | +0.07 to +0.44 → +0.08 to +0.46 (ac1_hwin +0.82 → +0.68) | −0.17 to −0.20 → −0.15 to −0.19 |
| R_o, published | +0.82 → +0.81 | +0.02 → +0.005 |
| α, net | −1.25 to −2.10 → −1.37 to −2.33 | −0.09 to −0.17 → −0.10 to −0.20 |
| α, shortwave | −1.45 to −2.23 → −1.60 to −2.40 | −0.06 to −0.14 → −0.03 to −0.12 |
| α, latent heat + longwave | −0.02 to +0.46 → −0.08 to +0.33 | −0.03 to −0.09 → −0.07 to −0.13 |

- **No sign changes, and nothing moves between the robust and not-robust lists.**
- **Skewness:** R's drop is 0.01–0.04 smaller with the 2010 baseline; R_o and α stay
  comparable (R_o at least α in 5 of the 7 non-published cases). Published's R_o stays about
  zero, so it comes from the published settings, not from the pre-2010 interactions.
- **The flux split of the skewness drop shifts away from shortwave:** shortwave's effect is
  0.02–0.04 smaller and latent heat + longwave's 0.02–0.05 larger, so latent heat +
  longwave exceed shortwave in 6 of 8 cases (not in ac1_alphaTc and ac3, where the two are
  about equal or shortwave is larger).
- **Variance:** the drops are larger with the 2010 baseline, R's by 0.02–0.17 K² and α's
  and the shortwave's by 0.08–0.31 K²; the shortwave still dominates in every case.
- **Warm and cold:** with the 2010 baseline the fluxes weaken La Niña more (net α's cold
  effect −0.49 to −0.72 → −0.57 to −0.83 K²), so the El Niño–La Niña gap of R's effect
  shrinks from −0.46 to −0.95 to −0.38 to −0.70 K² (warm minus cold), and that of the net
  α from −0.13 to −0.71 to −0.07 to −0.68 K². R and α still weaken El Niño more in every case.
- The outline's figures keep the 1870 baseline for now (Decision on #12, Dec 11, 2026).

## Robust and not robust

**Robust** (same sign and timing in all six cases; warm and cold effects in
`tables_robustness.txt`; the late effects also hold with a 2010 baseline, see "Late effects
from a 2010 baseline"):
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
   which shortwave −0.02 to −0.12 (2080). The same holds with T₅₀ as T.
10. **The overshoot doesn't come from the choice of T**: it is as large with T₅₀ or
    relative SST as with SST.

**Not robust:**
- **R_o's effect on El Niño**: +0.32 K² in the published settings, about zero in every
  other case. The published story's ocean contribution to El Niño comes from its scheme.
- **R_o's share of the late skewness drop**: about zero in published, −0.17 to −0.21 in
  ac1 and its one-change variants; no single published setting causes the gap (centering
  and the fit each account for about half; "Why published gives R_o no part", above). It
  also shrinks to −0.06 to −0.12 if α is fitted on T alone with lag-2 instruments, which
  is biased ("Ways to fit α").
- **The size of the net flux's asymmetry in 2080** (see item 2).
- **The early (pre-2010) rise in asymmetry**, which only the published settings
  reproduce. The shortwave effect favors El Niño before 2010 in every case (item 1),
  but in the newer schemes the rest of the RO cancels it. The published settings get it
  from removing the median without a constant, which ties R₂ to CESM2's own skewness and
  costs the 1870 level and the late drop ("Why published matches CESM2's early rise").
- **The sizes of R_o's and α's late effects on the variance**: R_o + α − R ranges from
  −0.49 to +0.37 K² in 2080 (the split is additive before about 2040), and the variance
  split between R and R_o depends on how ĥ is fitted.
- **How the late skewness drop splits between R_o and α**, if the shoaling of the mixed
  layer counts as part of α's change (R_o −0.04, α −0.27, against −0.20 and −0.19).
- **Which α coefficient carries the asymmetry**: with ac_order 1, α₂ of latent heat and
  longwave, not shortwave (`alpha_split_time.png`; not yet checked for the published α).

## Open points for the next steps of #12

- The early asymmetry rise: published gets it from the median and the missing constant
  (Dec 11); open whether any physically motivated setting gets the level, the rise and
  the late drop together.
- The La Niña overshoot after 2010 with lag 2: R_o, the noise and F1 each add 0.15–0.3
  K² to La Niña by 2080.
- Alternative variables: T₅₀, relative SST, the mixed-layer depth and shortwave
  penetration are done (above). Open: whether the shoaling counts as part of α's
  change (#9), and which ĥ fit to use.
- Does the change in ENSO's spatial structure explain why R_o and α both lower the
  skewness after 2010? The diagnostics are done (#13, section above): El Niño loses its
  central Pacific warming in DJF, the pattern shifts east in spring and summer, and the
  mean gradient flattens. The test of the mechanism is open.
