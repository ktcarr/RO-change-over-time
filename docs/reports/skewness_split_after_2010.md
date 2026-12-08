# Why do R_o and α both reduce ENSO's skewness after 2010? (#14)

*Report for question #14 (a sub-question of #12). Rewritten as understanding changes. Last
update: Dec 8, 2026.*

## Question

After 2010, both R_o (the ocean-dynamics part of the SST growth rate) and α (the surface
heat-flux feedback) reduce the skewness of DJF Niño 3 SST in the recharge oscillator (RO).
What sets the split between them, and is it physical or an artifact of how α is
estimated? In particular:
- Does R_o's quadratic term change because ENSO's pattern shifts east into Niño 3, as α's
  shortwave feedback does, or does it weaken in place?
- Does a seasonally (or time-) varying mixed-layer depth move the split?
- Which months matter? α's spatial structure was averaged over Jun–Dec, but ENSO's SST
  pattern shifts east mostly in MAM–JJA (#13).

## Status

| Analysis | Status |
|---|---|
| T₃ − T₅₀ against T₃, and their tendencies | done |
| Which months of R matter for the skewness change | done |
| Spatial structure of R_o | next |
| Seasonality of the R_o and α changes, constant vs seasonal mixed-layer depth | to do |
| Literature on ENSO's variance and skewness decline | to do |

**So far:** in the RO, R's effect on skewness after 2010 comes from August–January, mostly
August–October, not from MAM–JJA. The spatial-structure and season analyses that follow
should average over ASO or Aug–Jan, alongside Jun–Dec.

## SST against the top-50 m temperature

*Script `scripts/cesm2/explore/t3_minus_t50.py`; figures in `results/structure/`. T₃ and
T₅₀ are Niño 3 SST and Niño 3 temperature averaged over the top 50 m, both anomalies from
the ensemble mean (K). Each point is a seasonal mean of one member in one year of a 40-year
window centered on 1870, 2010 or 2080 (100 members × 40 years). The slope is that of the y
quantity on the x quantity; a negative slope means T₅₀ anomalies are larger than SST
anomalies (slope = 1 − slope of T₅₀ on T₃). Black dots: means of y in bins of x.*

![T3 - T50 vs T3](../../results/structure/nino3_scatter_T3_minus_T50.png)

- **T₃ − T₅₀ against T₃ shows the late change that T₅₀ against T₃ hid** (r = 0.98–1.00
  there). In DJF and SON the slope doubles by 2080 (DJF −0.06 → −0.07 → −0.14; SON
  −0.06 → −0.06 → −0.13), with r ≈ −0.8.
- **It is asymmetric in 2080.** In strong La Niñas (T₃ ≈ −3 K) T₅₀ is about 0.5 K colder
  than SST; in strong El Niños (T₃ ≈ +3 K) only about 0.27 K warmer. So by 2080 the
  near-surface layer damps La Niña's SST anomaly more than El Niño's.
- MAM and JJA change little and have weak correlations (|r| ≤ 0.45).

![d(T3 - T50)/dt vs dT3/dt](../../results/structure/nino3_scatter_dT3_minus_dT50.png)

*As above, for the monthly tendencies (centered differences, as in the RO fits, K/month),
averaged over each season.*

- **The tendencies differ most in MAM**: the slope goes −0.12 → −0.15 → −0.32, with
  r = −0.65 in 2080. In spring 2080, T₅₀ changes about 1.3 times as fast as SST. SON
  changes less (−0.09 → −0.16); DJF little; JJA ≈ 0.
- The binned means level off at both extremes, with no clear El Niño / La Niña asymmetry.

*Limits: seasonal means of monthly tendencies, not the RO's fitted terms.*

## Which months of R matter

*Script `scripts/cesm2/ro_sensitivity/season_R.py`; figures and table
(`season_R_effects.txt`) in `results/ro_sensitivity/`.*

**Experiments.** R is the T equation's R₁T + R₂T² + R₃T³, before any split into R_o and α.
Each experiment takes the `ac1` case's fits (centered differences, instrument lag 2, one
seasonal harmonic) and keeps R₁, R₂ and R₃ at their 2010 values in some calendar months
only; the other months, and all other terms, change as fitted. The month sets are the 12
running 3-month windows (JFM, FMA, …, DJF), Jun–Dec, Jan–May, Aug–Jan and all months.

**Effects** are control minus experiment, for:
- the skewness of DJF T;
- the variance of DJF T (mean square about each window's median, K²), and its warm and
  cold contributions (from anomalies above and below the median, K²).

The control and the experiments share their noise, so each simulated copy's effect is a
paired difference; the effects are means over the 500 copies, leaving out copies that
diverged in either run. A negative effect means R's change since 2010 in those months
lowers that quantity.

![effects of 3-month windows](../../results/ro_sensitivity/season_R_effects.png)

*Effect in 2080 of keeping R at its 2010 values in each running 3-month window (bars at the
window's centre month; ± one standard error of the mean over copies). Horizontal lines:
all months (solid), Jun–Dec (dashed), Jan–May (dotted).*

![effects of 4 seasons](../../results/ro_sensitivity/season_R_effects_4.png)

*As above, for four non-overlapping windows covering the year.*

| R keeps its 2010 values in | Skewness | Variance (K²) | Warm (K²) | Cold (K²) |
|---|---|---|---|---|
| NDJ | −0.05 | −0.35 | −0.19 | −0.15 |
| FMA | −0.01 | +0.03 | 0.00 | +0.03 |
| MJJ | −0.02 | −0.24 | −0.09 | −0.12 |
| ASO | −0.17 | −0.73 | −0.39 | −0.22 |
| Jun–Dec | −0.23 | −1.66 | −0.87 | −0.57 |
| Aug–Jan | −0.25 | −1.34 | −0.78 | −0.41 |
| All months | −0.27 | −1.75 | −0.98 | −0.55 |
| *Control's change, 2010 → 2080* | *−0.41* | *−0.52* | *−0.57* | *+0.13* |

*Effects in 2080. Standard errors of the mean over copies are at most 0.008 for skewness
and 0.017 K² for the variance.*

- **R's effect on skewness comes from August–January.** The running windows JAS, ASO and
  SON each give −0.15 to −0.17; JJA −0.085; MAM about +0.01. Aug–Jan carries 92% of the
  all-months effect, Jun–Dec 84%, Jan–May 11%.
- **R's change explains about two thirds of the RO's skewness drop** after 2010 (−0.27 of
  the control's −0.41).
- **From August to October it lowers El Niño's contribution about twice as much as La
  Niña's** (ASO: warm −0.39, cold −0.22 K²): this is where the asymmetry comes from.
- **The seasons add up for skewness, not for the variance.** NDJ + FMA + MJJ + ASO gives
  −0.25 against −0.27 for all months; DJF + MAM + JJA + SON gives −0.268 against −0.273.
  For the variance the sum is −1.29 K² against −1.75: the seasons interact.
- **Check against the existing R experiment** (R kept at 1870, its effect in 2080 minus in
  2010): skewness −0.31 against −0.27 here, warm −1.02 against −0.98 K². They agree
  roughly, as expected (the two experiments perturb different states).

![effects over time](../../results/ro_sensitivity/season_R_effects_time.png)

*Effects from 2010 to 2080. Top two rows: variance and skewness, mean over copies (black)
and the 10–90% range of single copies' effects (gray). Bottom: warm (red) and cold (blue)
contributions.*

- **El Niño first, La Niña decades later.** In every column with an effect, R's change
  lowers the warm contribution from 2010 on, while the cold contribution changes little
  (slightly positive) until about 2040–2050 and then falls quickly. This echoes claim 1
  (El Niño's amplitude starts decreasing about 50 years before La Niña's).
- **The gray range is zero in 2010 by construction and widens with the effect.** In 2010
  the experiment's parameters equal the control's, so with the same noise every copy's
  effect is exactly 0. Later, each copy's effect is roughly its own sensitivity (which
  depends on the events it contains) times R's change, so the spread grows with the mean.
  For the variance, the range's width stays at 0.6–1.0 times the mean effect; for skewness
  at about 1.0 until 2060, rising to 1.5 by 2080. The range shows how much one 40-year
  realization's effect can vary, the scale to compare with CESM2's member-to-member
  spread; the mean is far better constrained.

![change in R](../../results/ro_sensitivity/season_R_dR.png)

*R(T) = R₁ + R₂T + R₃T² in 2080 minus 2010 (yr⁻¹) by calendar month, for anomalies of
−2, −1, +1 and +2 standard deviations of T in that calendar month.*

- **Warm events' growth rate drops most in July–September** (about −1.5 yr⁻¹ at +1σ and
  +2σ). Cold events' rises in February–May (+1 yr⁻¹ at −2σ), but that spring change has
  almost no effect on DJF skewness, perhaps because anomalies are small in spring and ENSO
  grows in the second half of the year.

**Caveats.**
- With one seasonal harmonic, R's fitted seasonal cycle is smooth; keeping it at 2010 in
  some months only gives a stepwise cycle the fit never produced.
- DJF skewness is the paper's metric. The RO gets the 2080 seasonal phase of skewness wrong
  in every case (#12's report, "Skewness by calendar month"), so these are the months that
  matter for the RO's R, not necessarily for CESM2's.

**Implication.** This points away from the MAM–JJA eastward shift as the source of R's
skewness effect. The R_o maps (next step) should be averaged over ASO (or Aug–Jan) as well
as Jun–Dec, and the seasonal R_o / α comparison should ask which dominates in ASO.

## Links

- Issue #14; parent #12 (`docs/reports/ro_robustness.md`); #13 (ENSO's spatial structure);
  #9 (mixed-layer depth); #3 (cloud feedback, α's spatial structure).
- Paper outline (`~/ch3/paper-outline.tex`): "Skewness change from ENSO's spatial
  structure?".
