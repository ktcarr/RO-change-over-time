# What sets the RO's variance and skewness change from 1870 to 2010? (#18)

*Report for #18, a sub-issue of #14. It repeats the RO experiments of
[skewness_split_after_2010.md](skewness_split_after_2010.md) for the changes from 1870 to
2010. Last update: Dec 8, 2026.*

## Question

From 1870 to 2010, ENSO's variance in the RO (case `ac1`) rises, and its DJF skewness falls
a little. Which of R_o's and α's changes, which terms (T¹, T², T³), and which calendar months
carry these changes? How does this differ from the split after 2010?

## Set-up

Everything is as in the after-2010 report, with the reference window 1870 in place of 2010
and the effects read in the 2010 window in place of 2080:
- **Case `ac1`:** centred differences, lag 2, one seasonal harmonic; α from the net heat
  flux with H = 50 m. R_o = R + α on R's terms, so R = R_o + (−α).
- **Experiments:** each removes one part's change since 1870 (R, R_o or α) in some terms or
  calendar months, while everything else changes as fitted.
- **Effect** = control minus experiment in the 2010 window, mean over the 500 simulated
  copies (same noise in both runs). Standard errors are at most 0.003 for skewness and
  0.005 K² for the variance, too small to show.
- **Statistics:**
  - skewness of DJF-mean Niño 3 T;
  - the variance of DJF T (K², mean square about each window's median), and its warm and
    cold contributions (anomalies above and below the median).

The scripts are the after-2010 ones, run with the period argument `early`. Outputs end in
`_early`, in `results/ro_sensitivity/`:
- `season_R.py` (R in each set of months);
- `term_split.py` (term by term);
- `season_split.py` (R_o and α by month set, and the coefficient figures).

**The control's change, 1870 → 2010:**

| | Variance (K²) | Warm (K²) | Cold (K²) | Skewness |
|---|---|---|---|---|
| Control's change | +0.68 | +0.31 | +0.30 | −0.08 |
| Effect of R's whole change | +0.43 | +0.21 | +0.18 | −0.03 |

In 2010 the control's standard deviation of DJF T is 1.52 K and its skewness +0.18.

## Summary

- **The variance rise is α's.** α's change alone raises the 2010 variance by 0.41 K², R's
  whole change by 0.43 K²; R_o's adds only 0.04 K².
- **R_o's linear term rises in the annual mean, yet lowers the variance.** Its spring rise
  and its growth-season (JAS–SON) drop nearly cancel. Removing its linear change alone
  lowers both the warm and the cold contribution. So the annual mean of a part's linear
  term is a poor guide to its variance effect here: the months matter.
- **α acts through weaker damping in the growth season.** −α's linear term rises in
  July–November (by up to +0.4 in ASO), where anomalies grow. Most of α's variance effect
  comes from removing its change in JJA–SON.
- **The small skewness drop is also α's,** through its quadratic term: α's T² change gives
  −0.06; R_o's whole change gives +0.005.
- **Compared with after 2010:** α again carries R's variance effect, with the opposite
  sign. Then its damping strengthened in October–March; now it weakens in the growth
  season. R_o's quadratic term barely changes before 2010, whereas after 2010 its drop was
  the main skewness effect.

## Seasonal cycles of the coefficients

![Linear and quadratic terms in 1870 and 2010](../../results/ro_sensitivity/season_split_coefs_compact_early.png)

*The linear and quadratic terms of R_o, −α and R (T in units of its standard deviation,
per year): their seasonal cycle in 1870 and 2010, their change, and the change averaged
over the year and over Aug–Jan (bars). August–October shaded.
`season_split_coefs_early.png` adds the cubic term.*

- **Linear term (T¹):**
  - R_o's rises in December–May (up to +0.8 in March) and falls in August–November (−0.5
    in September). Annual mean +0.16; ASO −0.44.
  - −α's falls slightly in January–March and rises from May to December (+0.4 in
    September–October). Annual mean +0.11; ASO +0.38. So α damps less in the growth
    season: −α's linear term is about zero in September–October 2010, against −0.36 and −0.26
    in 1870.
  - R's own rises in winter and spring and changes little in July–November.
- **Quadratic term (T²):**
  - R's falls by 0.09 (annual mean). Most of this is −α's (−0.064), whose fall is largest in
    April–May (−0.11).
  - R_o's falls by 0.02 (−0.06 in May–June; about zero in winter).
  - R's quadratic term stays positive in every month.
- **Cubic term (T³):** R_o's cubic damping weakens in May–October (ASO +0.12).

## Which months of R matter

*`season_R.py early`: `season_R_effects_early.png`, `season_R_effects_4_early.png`,
`season_R_effects_time_early.png`, `season_R_dR_early.png`, `season_R_effects_early.txt`.*

| R keeps its 1870 values in | Skewness | Variance (K²) | Warm (K²) | Cold (K²) |
|---|---|---|---|---|
| NDJ | −0.030 | +0.06 | +0.01 | +0.04 |
| FMA | +0.009 | +0.05 | +0.03 | +0.01 |
| MJJ | +0.005 | +0.19 | +0.11 | +0.07 |
| ASO | −0.012 | +0.16 | +0.07 | +0.08 |
| Jun–Dec | −0.029 | +0.31 | +0.15 | +0.14 |
| Aug–Jan | −0.041 | +0.23 | +0.09 | +0.13 |
| All months | −0.030 | +0.43 | +0.21 | +0.18 |

- **R's variance effect is spread over May–November,** peaking in JJA (+0.21), with no
  single season dominant. Jun–Dec gives 73% of it.
- **R's skewness effect is small** (−0.03, against the control's −0.08). It comes from
  OND–DJF (about −0.03), partly offset by spring (MAM +0.02).
- *Checks:*
  - The all-months experiment equals the existing R experiment (R fixed to 1870, its 2010
    effect) exactly, as it must.
  - The four non-overlapping windows add up to within 0.04 K² for the variance and 0.002
    for skewness.

## Which terms carry R_o's and α's effects

*`term_split.py early`: `term_split_effects_early.png`, `term_split_effects_early.txt`.*

![Effects of R_o's and α's terms](../../results/ro_sensitivity/term_split_effects_early.png)

| Effect in 2010 | T¹ | T² | T³ | h | single terms summed | all terms |
|---|---|---|---|---|---|---|
| Skewness, R_o | −0.002 | −0.011 | +0.016 | — | +0.003 | +0.005 |
| Skewness, α | +0.024 | −0.058 | −0.002 | −0.004 | −0.040 | −0.043 |
| Warm (K²), R_o | −0.11 | −0.03 | +0.15 | — | +0.01 | +0.03 |
| Warm (K²), α | +0.28 | −0.10 | −0.03 | 0.00 | +0.15 | +0.18 |
| Cold (K²), R_o | −0.08 | +0.01 | +0.08 | — | +0.01 | +0.02 |
| Cold (K²), α | +0.15 | +0.04 | −0.02 | 0.00 | +0.17 | +0.17 |

*R's whole change: skewness −0.030, warm +0.21, cold +0.18 K². R_o's and α's T terms
together: −0.034, +0.21, +0.19.*

- **α's linear term raises the variance** (warm +0.28, cold +0.15 K²). Its quadratic term
  shifts variance from El Niño to La Niña (warm −0.10, cold +0.04) and gives most of the
  skewness drop (−0.06).
- **R_o's terms cancel.**
  - Its linear change lowers the variance (warm −0.11, cold −0.08 K²), despite the
    annual-mean rise.
  - Its weaker cubic damping raises it by about as much (warm +0.15, cold +0.08).
  - Together they leave +0.03 and +0.02 K².
- **The terms add up better than after 2010.** α's single terms sum to −0.040 against
  −0.043 together in skewness; R_o's to +0.003 against +0.005. R_o's and α's T terms sum to
  R's effect within 0.004 in skewness and 0.013 K² in the variance contributions.
- *Check:* R_o's and α's all-term experiments equal the existing 1870-referenced ones
  exactly.

**Skewness against an amplitude-only scaling (2010).** In units of σ the nonlinear
coefficients are R₂σ and R₃σ², so if ENSO's amplitude alone set the skewness, it would
scale with σ.

| 2010 | std of DJF T (K) | skewness | skewness predicted from σ alone |
|---|---|---|---|
| control | 1.52 | +0.18 | — |
| R_o's T¹ change removed | 1.59 | +0.18 | +0.19 |
| α's T¹ change removed | 1.36 | +0.15 | +0.16 |
| α's T² change removed | 1.54 | +0.24 | +0.18 |

*Predicted = the control's skewness × the ratio of standard deviations; means over copies.*

Here the linear terms' skewness effects match the amplitude scaling. With positive skewness
in 2010, a larger ENSO is more skewed, and α's linear change raises skewness by about as
much as its σ change predicts. After 2010 this scaling failed. α's quadratic change acts
directly, not through the amplitude.

## In which months R_o and α act

*`season_split.py early`: `season_split_effects_early.png`, `season_split_effects_early.txt`.*

![Effects by season of R_o and α](../../results/ro_sensitivity/season_split_effects_early.png)

*Effect in 2010 of removing each part's change since 1870 in one running 3-month window, at
its centre month (Aug–Oct shaded). Right: all months and Aug–Jan. R from `season_R.py`.*

| Effect in 2010 | AMJ | MJJ | JJA | JAS | ASO | SON | OND | NDJ | all months |
|---|---|---|---|---|---|---|---|---|---|
| Variance (K²), R_o | +0.10 | +0.07 | 0.00 | −0.07 | −0.10 | −0.09 | −0.04 | +0.03 | +0.04 |
| Variance (K²), α | +0.05 | +0.13 | +0.22 | +0.27 | +0.26 | +0.20 | +0.11 | +0.04 | +0.41 |
| Skewness, R_o | +0.012 | +0.004 | −0.003 | −0.005 | −0.002 | +0.001 | +0.001 | −0.005 | +0.005 |
| Skewness, α | +0.005 | +0.001 | −0.005 | −0.011 | −0.016 | −0.022 | −0.027 | −0.026 | −0.043 |

- **Variance, R_o:** its change raises the variance in December–June (Jan–May +0.14 K²)
  and lowers it in July–November (Jun–Dec −0.09). The net is +0.04 K².
  - In ASO its linear change alone gives −0.48 K²: the growth season's drop in R_o's linear
    term is a large effect.
  - Its weaker cubic damping (T³) and the spring rise offset it.
- **Variance, α:** its change raises the variance from MJJ to SON, peaking in JAS–ASO
  (+0.27). Jun–Dec carries all of it (+0.41); Jan–May nothing (+0.01). In ASO, α's linear
  change alone gives +0.35 K².
- **Skewness:** α lowers skewness from JAS to DJF (peak −0.027 in OND); R_o's effects are
  ≤ 0.015 in every window.
- **The months that matter for the variance are the growth months for both parts.** In ASO,
  R_o's linear term falls by 0.44 and −α's rises by 0.38, and their variance effects are of
  similar size and opposite sign (−0.48 and +0.35 K² for T¹ alone). Over the year, R_o's
  spring rise offsets its ASO drop, while α's change is concentrated in the growth season.
  So the annual-mean argument (Liouville's formula) doesn't decide which part dominates:
  - It fixes only the product of the T and h modes' yearly growth, not ENSO's amplitude
    alone.
  - The nonlinear terms change as well.
- *Checks:*
  - With all months, both parts equal `term_split.py`'s experiments exactly.
  - The four non-overlapping windows add up for both parts (variance R_o 0.050 against
    0.038 K², α 0.43 against 0.41 K²; skewness within 0.002).

*Caveats (as after 2010):*
- Removing a change in some months gives a stepwise seasonal cycle that the one-harmonic
  fit never produced.
- These are the months that matter for the RO's DJF statistics, not necessarily for CESM2's.

## Compared with after 2010

| | 1870 → 2010 | 2010 → 2080 |
|---|---|---|
| Control: variance, skewness | +0.68 K², −0.08 | −0.52 K², −0.41 |
| R's effect: variance, skewness | +0.43 K², −0.03 | −1.75 K², −0.27 |
| R_o's effect: variance, skewness | +0.04 K², +0.005 | +0.22 K², −0.17 |
| α's effect: variance, skewness | +0.41 K², −0.04 | −1.69 K², −0.17 |
| α's months (variance) | Jun–Dec, peak JAS–ASO | Oct–Mar (NDJ −0.89 K²) and ASO (−0.39 K²) |
| R_o's quadratic term (annual mean) | −0.02 | −0.27 |

*Effects in the last window of each period (2010 or 2080), all months.*

- In both periods α's change sets R's variance effect, and R_o's seasonal redistribution
  nearly cancels in the annual sum.
- The skewness story differs:
  - Before 2010 the drop is small and mostly α's quadratic term.
  - After 2010, R_o's quadratic term weakens and carries half of a drop five times larger.

## Links

- #18; parent #14 and its report [skewness_split_after_2010.md](skewness_split_after_2010.md);
  #16 (term split), #17 (by season).
