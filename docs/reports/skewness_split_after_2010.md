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
| Spatial structure of R_o | done |
| Which depth for α: effective depth vs CESM2's mixed layer; top-50 m budget | done |
| Which of R_o's and α's terms lower the skewness (term-by-term RO experiments) | done |
| Seasonality of the R_o and α changes (H = 50 m) | done |
| Literature on ENSO's variance and skewness decline | done (first pass) |

**So far:**
- In the RO, R's effect on skewness after 2010 comes from August–January, mostly
  August–October, not from MAM–JJA.
- In August–January, R_o's quadratic term weakens in place across Niño 3; it does not shift
  east into the box (in MAM–JJA its negative lobe approaches the box).
  α's negative quadratic lobe in the west Pacific does move east, by 20–50° of longitude
  depending on the season.
- The season analyses that follow should average over ASO or Aug–Jan, alongside Jun–Dec.
- The α / R_o split depends on the depth α uses. CESM2's mixed layer shoals over Niño 3,
  but the depth the ENSO anomaly occupies doesn't, so the fixed 50 m layer is the
  consistent choice; with the top-50 m budget, R_o still carries about ¾ of R's T² drop.
- R_o and α lower the 2080 skewness equally (−0.17 each) through different terms. R_o's
  T² change has the larger effect (−0.17 vs α's −0.10), but R_o's linear term rises after
  2010 and raises skewness (+0.11), while α's falls and lowers it (−0.08). How the linear
  terms change skewness is open: not through ENSO's amplitude alone.
- By season: in ENSO's growth season (JAS–SON) R_o carries most of the skewness drop
  (ASO: −0.13 against α's −0.04); α acts later, through stronger damping in October–March
  (NDJ: −0.10). Over the year, α carries all of R's variance drop; R_o's change lowers the
  variance in the growth season and raises it in winter.
- Literature (first pass, see "What published work found"): published mechanisms for the
  variance drop (weaker thermocline feedback, stronger shortwave and latent damping as
  convection reaches the east) fit α's post-2010 rise. For the skewness drop, the
  weaker nonlinearity of the convective (wind) response would act through R_o's T² term.
  Before 2010, the literature puts the variance rise in ocean stratification (R_o in our
  split), while our RO puts it in α.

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
skewness effect. The R_o maps (below) are averaged over ASO and Aug–Jan as well as Jun–Dec.
The seasonal R_o / α comparison should ask which of the two dominates in ASO.

## Spatial structure of R, α and R_o

*Script `scripts/cesm2/explore/R_maps.py` (#15); figures in `results/structure/`
(`R_maps_T1_<months>`, `R_maps_T2_<months>`, `R_profiles_<months>`, `R_maps_check`), all
shown in [R_maps_figures.md](R_maps_figures.md).*

**Method.** Each map is the RO's own fit (case `ac1`) with a local tendency in place of the
Niño 3 dT/dt. The predictors are unchanged: Niño 3 T, ĥ, T², T³, and the seasonal harmonics.
- **R(x)** is fitted to the local SST tendency. It is the total growth-rate coefficient, as
  in the RO's T equation.
- **α(x)** is fitted to the local net surface heat flux, converted to the warming rate of a
  50 m mixed layer, with the sign flipped so that a positive α damps T.
- **R_o(x) = R(x) + α(x)** is the ocean-dynamics part.

The figures show **−α** rather than α, so all three share R's sign convention: positive
grows T, negative (blue) damps it. The text below gives α itself.

So each map shows how the local tendency responds to the *Niño 3* state: it is a
regression map, not a local feedback.

The fit is linear in the tendency, so the maps are built from the EOF-compressed fields
(300 modes): each mode's score tendency is fitted once, then multiplied by the mode's
pattern. Coefficients are in units of T's standard deviation (σ = 1.23 K) and years: the
T term in yr⁻¹, the T² term in yr⁻¹σ⁻¹. A month set's value is the mean of the fitted
seasonal cycle (one harmonic) over those calendar months.

**Check.** The maps' Niño 3 means reproduce the `ac1` fits in all 22 windows and 12
months:
- α matches `alpha.nc` to roundoff (that flux is rebuilt from the same EOFs);
- R matches the T row of `fits.nc` to within 0.3% of the coefficients' size. The EOF-rebuilt
  Niño 3 SST differs from T₃ by 0.16% rms.

Truncation is checked for the box mean only: no uncompressed gridded field is at hand
for single grid points.

![equatorial profiles, ASO](../../results/structure/R_profiles_ASO.png)

*5°S–5°N mean of the T² term (top) and T term (bottom) against longitude, averaged over
August–October: R (black), −α (red) and R_o (blue) in the 40-year window centred on 2010
(left), and their change 2010 → 2080 (right; R = R_o + (−α)). Gray lines: Niño 3's edges
(210°E, 270°E). The other month sets look alike (`R_profiles_<months>`).*

![T2 maps, ASO](../../results/structure/R_maps_T2_ASO.png)

*The T² term, ASO. Left: the 2010 window. Right: the change 2010 → 2080 per K of tropical
(30°S–30°N) warming, with the 2010 field as open black contours (negative dashed). Magenta
box: Niño 3.*

**R_o's T² term in Niño 3**, in yr⁻¹σ⁻¹. This is the area-weighted mean over the box and over
its western (210–240°E) and eastern (240–270°E) halves, in the 2010 and 2080 windows:

| Months | Niño 3 | Western half | Eastern half |
|---|---|---|---|
| ASO | 0.23 → 0.05 | 0.26 → 0.02 | 0.19 → 0.09 |
| Aug–Jan | 0.35 → 0.23 | 0.36 → 0.21 | 0.35 → 0.26 |
| Jun–Dec | 0.33 → 0.12 | 0.33 → 0.10 | 0.33 → 0.14 |
| MAM | 0.70 → 0.26 | 0.57 → 0.27 | 0.84 → 0.24 |
| JJA | 0.35 → −0.03 | 0.31 → −0.05 | 0.39 → −0.02 |

- **R_o's quadratic term mostly weakens in place.** In spring and early summer (MAM, JJA)
  part of the change may come from the lobe moving east.
  - In every month set it falls across the whole of Niño 3.
  - The western half falls more in ASO (−0.24 against −0.10) and Aug–Jan (−0.15 against
    −0.09); the halves fall about equally in Jun–Dec and JJA; the eastern half falls more in
    MAM.
  - Even where the western half falls more, it stays at or above zero (ASO 0.02). In 2080,
    the negative lobe's eastern edge (the first longitude east of its minimum where R_o's
    T² term is positive) is at 174°E in ASO, 176°E in Aug–Jan and 179°E in Jun–Dec, 30–35°
    west of the box. In MAM it reaches 204°E, near the box's western edge. In JJA, R_o's
    T² term is near zero across the whole box.
  - R_o's negative lobe in the west Pacific stays near 150°E (the minimum moves at most
    8°), gets weaker (ASO −0.65 → −0.57), and its eastern edge moves only 10° east in ASO
    (164°E → 174°E).
- **α's negative lobe does shift east** (the red lobe of −α in the figures).
  - α's T² minimum also stays near 150°E, but the lobe deepens (ASO −0.43 → −0.68) and its
    eastern edge moves east: by 25° in ASO (161°E → 186°E), 33° in Jun–Dec, 40° in MAM and
    50° in JJA (to 216°E, inside Niño 3).
  - In Niño 3 itself, α's T² term rises (ASO 0.15 → 0.23).
  - This matches the eastward shift of α's quadratic shortwave feedback (#3).
- **The total R's T² term in Niño 3 changes sign** (ASO 0.07 → −0.17). R_o's fall gives
  about 70% of this and α's rise about 30% (ΔR = ΔR_o − Δα: −0.24 ≈ −0.18 − 0.08).
- **The T term does the same in ASO.** R's linear term in Niño 3 drops from 1.22 to
  −0.07 yr⁻¹; R_o gives −0.80 of this and α (0.04 → 0.53) gives −0.49. The drop is
  sharpest east of 200°E, where R's linear term goes negative by 2080.

**Caveats.**
- These are regressions on the Niño 3 state. A weaker R_o at a grid point means its tendency
  responds less to Niño 3's T², not necessarily that a local process weakens.
- The mixed-layer depth is a constant 50 m, so α's amplitude scales with 1/H. The next
  subsection tests the time-varying depth; the season analysis (constant vs seasonal H)
  will test the seasonal one.
- One seasonal harmonic: the month-set values come from a smooth fitted cycle.

### Which depth for α?

*Scripts `explore/H_eff.py` and `explore/R_profiles_T50.py`; figures and tables in
[R_maps_figures.md](R_maps_figures.md), last two sections.*

The split between α and R_o is a choice of control volume: α is the flux divided by a depth
H, and R_o takes the rest. With CESM2's own mixed-layer depth at each grid point (window
mean) in place of 50 m, −α carries almost all of R's T² drop in Niño 3 (ASO, 2010 → 2080:
Δ(−α) −0.24, ΔR_o −0.01), because the eastern Pacific mixed layer is shallow and shoals.
But large −α changes are then cancelled by R_o, which suggests the layer is thinner than
the anomaly. One check bears on the choice of depth, and a second tests the 50 m split:

- **The anomaly's effective depth doesn't shoal.** H_eff = 50 m × the slope of T₅₀ on SST
  (Niño 3, all members) is the depth that turns the top-50 m heat budget into the SST
  equation. In ASO it goes 52.6 → 52.4 → 55.3 m (1870, 2010, 2080), while the mixed layer
  goes 42.6 → 40.6 → 34.2 m. So the shoaling mixed layer would strengthen α by 25% by
  2080, the effective depth would weaken it by 5%. H_eff isn't a mixed-layer depth (with
  the top 80 m it is about 88 m, as the thermocline's anomalies enter), but it shows the
  top-50 m budget and the SST equation nearly coincide in every window.
- **The 50 m split is self-consistent.** In the SST version, R comes from the SST tendency
  while α assumes a 50 m layer. Fitting R to the T₅₀ tendency along the
  equator (5°S–5°N, CESM2's ocean output, no EOFs) makes R_o = R + α the ocean part of
  that layer's budget, with no mixed-layer assumption. In Niño 3 (ASO, 2010 → 2080) the T²
  term's drop splits as ΔR −0.29 = Δ(−α) −0.08 + ΔR_o −0.21 (SST: −0.25 = −0.08 − 0.17),
  and R_o's T² term falls across the whole box. The T term's drop splits about evenly
  (−1.01 = −0.49 − 0.52; SST: −1.28 = −0.49 − 0.80). This shows the 50 m answer doesn't
  hinge on the SST / 50 m mismatch; it doesn't by itself favour 50 m over the mixed layer,
  whose own budget is equally self-consistent.

So the time-varying mixed-layer depth does move the split, but it is not the depth the
anomalies occupy. With a consistent fixed layer, the answer below holds.

**Answer to the first sub-question.** In the months that matter for R's skewness effect
(August–January), R_o's quadratic term weakens in place over Niño 3; it does not shift east
like α's. In MAM–JJA its negative lobe does approach the box. So the R_o part of the
skewness drop is not the eastward shift of ENSO's pattern seen in α, at least in how the
tendency responds to Niño 3's state.

## Which terms carry R_o's and α's skewness effects

*Script `scripts/cesm2/ro_sensitivity/term_split.py` (#16); figure and table
(`term_split_effects.txt`) in `results/ro_sensitivity/`.*

**Why.** In the RO's own Niño 3 fits, R's T² coefficient falls by 0.33 from 2010 to 2080
(annual mean, non-dimensional T, per year), of which R_o carries 0.27 and −α 0.07; yet
removing R_o's change and removing α's change lower the DJF skewness by about the same
amount. The linear terms change the other way: R_o's T¹ coefficient rises by 0.34 and −α's
falls by 0.86.

**Experiments.** Case `ac1` (centered differences, lag 2, one seasonal harmonic, α from the
net heat flux with H = 50 m). Each experiment removes one part's change since **2010** in
one term (T¹, T², T³, or α's h term) or in all of them, while everything else changes as
fitted; "R" fixes R's three terms to 2010. Effect = control minus experiment in the 2080
window, mean over the 500 simulated copies (same noise as the control), ± one standard
error. Skewness is that of DJF-mean Niño 3 T; the warm and cold contributions are to the
variance of DJF T (K²).

![Effects of R_o's and α's terms](../../results/ro_sensitivity/term_split_effects.png)

| Effect on 2080 DJF skewness | T¹ | T² | T³ | h | single terms summed | all terms |
|---|---|---|---|---|---|---|
| R_o | +0.11 | −0.17 | −0.06 | — | −0.11 | −0.17 |
| α (net heat flux) | −0.08 | −0.10 | −0.02 | 0.00 | −0.20 | −0.17 |

*Standard errors 0.001–0.008.*

- **The quadratic terms favour R_o, the linear terms α.** R_o's T² change lowers skewness
  more than α's (−0.17 vs −0.10), but R_o's rising linear term offsets part of it (+0.11)
  while α's falling linear term adds to α's (−0.08). Together they leave the two parts
  equal.
- **R_o's T² effect is 1.7 times α's, against 4 times for the annual-mean coefficients.**
  In ASO, the months that carry R's skewness effect, the coefficient ratio is 2.3
  (−0.17 vs −0.08), so the season may explain part of the gap (to test in the seasonality
  step).
- **α's linear term sets the variance.** Removing its change adds about 1 K² to each of
  the warm and cold contributions; every other single term changes them by 0.12 K² or less.
- **The terms are not additive.** R_o's single terms sum to −0.11 against −0.17 together
  (the cold contribution: +0.07 against +0.22); R_o and α together give −0.33 against −0.27
  for fixing R. So the term split is good to about ±0.06 in skewness; the ranking above is
  larger.
- *Check:* referenced to 2010, R_o's and α's all-term effects are −0.17 and −0.17; the
  1870-referenced experiments give −0.20 and −0.14 (effect in 2080 minus effect in 2010).
  The difference is the effects' nonlinearity in the parameters.

**The linear terms do not act through ENSO's amplitude alone.** In units of T's standard
deviation σ, the nonlinear coefficients are R₂σ and R₃σ², so if one quadratic term set the
skewness, it would scale with σ. It doesn't:

| 2080 | std of DJF T (K) | skewness | skewness predicted from σ alone |
|---|---|---|---|
| control | 1.35 | −0.23 | — |
| R_o's T¹ change removed | 1.34 | −0.33 | −0.23 |
| α's T¹ change removed | 2.06 | −0.15 | −0.36 |

*Predicted = the control's skewness × the ratio of standard deviations. Means over copies.*

The control's skewness is negative by 2080, so a larger σ alone would make it more negative;
removing α's linear change makes ENSO 53% larger but its skewness *less* negative. Removing
R_o's linear change leaves σ unchanged but makes skewness more negative. So the linear terms
change skewness some other way: through the relative weight of the quadratic and cubic
terms (σ against σ²), through the other nonlinear terms (the TH and H² terms of the T
equation, the T² term of the h equation), or by moving when in the year anomalies grow
relative to the months when R₂ is strongest. Which one is not tested.

## In which months R_o and α act

*Script `scripts/cesm2/ro_sensitivity/season_split.py` (#17); figures and table
(`season_split_effects.txt`) in `results/ro_sensitivity/`. α from the net heat flux with
H = 50 m, kept from the effective-depth check.*

**Seasonal cycles of the coefficients.** R, R_o = R + α and −α in the `ac1` fits (T in
units of its standard deviation, per year), in 1870, 2010 and 2080, and their change from
2010 to 2080 (right; ASO shaded).

![Seasonal cycles of R, R_o and -α](../../results/ro_sensitivity/season_split_coefs.png)

- **T¹:** R_o's linear term rises strongly from December to May (by up to +1.9) and falls
  in July–October (about −1.2); −α falls in every month, most in December–March (−1.4),
  least in July–September (−0.3). In ASO most of R's linear drop is R_o's.
- **T²:** R_o's quadratic term drops most in April–June (−0.5) and by about −0.3 in ASO;
  −α's changes little and evenly (−0.05 to −0.07).
- **T³:** R and R_o's cubic damping weakens in May–September; −α's in winter.

*The linear and quadratic terms only, in 2010 and 2080 (same y scale), their change, and
the change averaged over the year and over Aug–Jan (bars). −α is α's part of R, so
R = R_o + (−α).*

![Linear and quadratic terms in 2010 and 2080](../../results/ro_sensitivity/season_split_coefs_compact.png)

- **By 2080, R's quadratic term is negative from April to October** (minimum −0.32 in
  July; positive in every month in 2010, minimum +0.05 in September). R_o's falls to about
  zero in June–August (−0.06 in July, from +0.34), while −α's stays near −0.25. So through
  the growth season the nonlinear growth rate favours La Niña in 2080, consistent with the
  control's negative DJF skewness then (−0.23); in 2010 R_o's positive quadratic term
  outweighs α's in every month.
- R's linear term in 2080 is near zero or negative from September to January; R_o's falls
  in ASO (0.84, 0.31, 0.23 against 2.05, 1.22, 0.50 in 2010).
- R_o's quadratic drop peaks in May (−0.5) and fades by October, so its Aug–Jan mean
  (−0.12) is less than half its annual mean (−0.27); its skewness effect still comes from
  JAS–SON, as the season moves into the growth months.

**Experiments.** As `season_R.py`, but for one part at a time: R_o's or α's change since
2010 is removed in one running 3-month window (or Aug–Jan, Jun–Dec, Jan–May, all months)
and kept elsewhere (`src.ro.restrict_part_to_months`, then `remove_change_in_R`); in ASO
also T¹ and T² alone. Effect = control minus experiment in 2080, mean over 500 copies
(standard errors at most 0.008 for skewness, 0.02 K² for the variance). R's curve is
`season_R.py`'s.

![Effects by season of R_o and α](../../results/ro_sensitivity/season_split_effects.png)

*Left: effect of each running 3-month window, at its centre month (Aug–Oct shaded). Right:
all months and Aug–Jan.*

| Effect in 2080 | JAS | ASO | SON | OND | NDJ | DJF | JFM | all months |
|---|---|---|---|---|---|---|---|---|
| Skewness, R_o | −0.13 | −0.13 | −0.08 | 0.00 | +0.07 | +0.05 | +0.01 | −0.17 |
| Skewness, α | −0.02 | −0.04 | −0.07 | −0.10 | −0.10 | −0.08 | −0.05 | −0.17 |
| Variance (K²), R_o | | −0.25 | | | +0.43 | | | +0.22 |
| Variance (K²), α | | −0.39 | | | −0.89 | | | −1.69 |

- **In ENSO's growth season R_o dominates the skewness drop.** In ASO R_o lowers skewness
  by 0.13 against α's 0.04; within a window the two add up to R's effect (ASO: −0.17).
- **α acts later, in October–March**, peaking in OND–NDJ (about −0.10). R_o's winter
  changes slightly raise skewness.
- **The season explains why R_o's T² effect is only 1.7 times α's (#16).** In ASO, R_o's
  T² change alone gives −0.088 and α's −0.044, a ratio of 2.0, close to the ASO
  coefficient ratio (2.3) rather than the annual one (4). Neither part's T¹ change in ASO
  affects skewness (+0.016, +0.001), though both change the variance.
- **Why α dominates the variance, although R_o's linear term falls more in ASO.** Both
  parts lower the variance in the growth season (ASO: R_o −0.25, α −0.39 K²). In winter
  R_o's rising linear term raises it (NDJ +0.43) while α's damping lowers it (−0.89). Over
  the year R_o's change raises the variance (+0.22 K², all in La Niña's contribution) and
  α's lowers it (−1.69), close to R's −1.75. This is also why R's own variance effect
  looks concentrated in ASO in `season_R.py`: in winter R_o and α offset each other. For
  a linear RO with seasonal coefficients, the annual mean of the growth rate sets the
  yearly decay (Liouville's formula), so a seasonal redistribution like R_o's changes the
  amplitude much less than α's all-year damping.
- *Checks:* with all months, both parts reproduce `term_split.py` exactly. The four
  non-overlapping windows (NDJ, FMA, MJJ, ASO) add up for α (skewness −0.157 against
  −0.165) but not for R_o (−0.075 against −0.172): R_o's seasons interact, so the split is
  reliable for which months matter, not as an exact budget.

*Caveats (as `season_R.py`): removing a change in some months gives a stepwise seasonal
cycle the one-harmonic fit never produced; the RO's seasonal phase of skewness in 2080 is
off, so this says which months matter in the RO, not necessarily in CESM2.*

## What published work found

*First pass, Dec 8, 2026 (#14). Papers from the Zotero library, read in full or by
section unless noted. This section reports the papers' findings; how they relate to our
RO results is in the "Relation to our results" lines. Most of the CMIP studies cover the
period after 2100, later than our 2080.*

**Variance rise before 2010.**
- Cai et al. (2023, Nat. Rev. Earth Environ.): in CMIP6, ENSO SST variance is about 10%
  larger after 1960 than before, beyond internal variability in large ensembles. Across
  models the rise scales with stronger equatorial upper-ocean stratification (the surface
  warms before the subsurface), which strengthens ocean–atmosphere coupling. In the two
  models with single-forcing runs, falling aerosols after the mid-1980s added to it.
- Tuckman & Yang (2026, arXiv v2 of June 29, 2026; includes the CESM2 large ensemble under SSP3-7.0): ENSO
  rises, then falls, under warming. El Niño maxima warm with the surface (little upwelling
  during El Niño), while La Niña minima, set by upwelled subsurface water, lag by decades
  (the subtropical-cell time; their fitted lag for CESM2 is about 27 years, bootstrap range
  12–45 years), so the range between them widens.
  In an idealized MITgcm budget the rise comes from stratification (the Ekman feedback),
  the fall from a slower Walker circulation and stronger surface-flux damping
  (Clausius–Clapeyron). That MITgcm has no clouds and no shortwave anomalies; v2's
  discussion notes that the missing anomalous shortwave radiation probably causes
  quantitative errors in their fitted parameters.
- *Relation to our results:* in the RO, α carries the rise to 2010 (+0.41 of R's
  +0.43 K²; low-cloud brightening, `skewness_split_before_2010.md`), and R_o's net effect is
  about zero. The stratification signal may still be in R_o: its weaker cubic damping in
  summer and its spring rise in the linear term are offset by its falling linear term in
  the fall.

**Variance drop after 2010.**
- Peng, Xie & Deser (2024, Nat. Clim. Change), 2241–2290 vs 1941–1990, 15 CMIP models:
  the eastern Pacific passes the convective threshold, mean upwelling collapses, and the
  thermocline feedback weakens (weaker upwelling, and a larger thermal expansion
  coefficient, so a given sea-level anomaly means a smaller subsurface temperature
  anomaly). Thermodynamic damping strengthens, mostly from shortwave (convection over the
  warmer eastern Pacific) and latent heat.
- Geng et al. (2024, Nat. Commun.; supplement only read): the same transition to a
  permanent El Niño-like state after 2100 lowers ENSO variance.
- *Relation to our results:* stronger shortwave damping from convection matches α's linear
  rise after 2010, which comes mostly from mid cloud (#3).

**Skewness drop after 2010.**
- Geng & Cai (2025, GRL), 14 CMIP models with positive skewness: skewness falls after
  2100, in the third moment, not as a side effect of the variance change. Once the
  eastern Pacific passes the convective threshold, rainfall can drop as much for cold
  anomalies as it rises for warm ones, so the convective (and wind) response becomes less
  asymmetric. The nonlinear SST response to the thermocline changes little.
- Tuckman (2025, GRL), idealized MITgcm equilibrium runs: weaker ENSO in warmer climates
  is less nonlinear, because the nonlinear advection terms shrink faster than the linear
  ones as the anomalies get smaller.
- Liu et al. (2023, npj Clim. Atmos. Sci.), CESM1 CO₂-removal ensemble: eastern Pacific
  skewness falls near the CO₂ peak because the El Niño-like mean zonal SST gradient caps
  El Niño's maximum intensity, and because larger variance divides the third moment by
  more; the subsurface nonlinear dynamical heating that favours El Niño also weakens.
- Kohyama, Hartmann & Battisti (2018, GRL), GFDL-ESM2M and MIROC5 under 4×CO₂: stronger
  stratification makes the thermocline less sensitive to wind, so SST's nonlinear response
  to the thermocline weakens, and with it both the asymmetry and (in GFDL-ESM2M) the
  amplitude.
- *Relation to our results:* a nonlinear wind response is part of R_o in our split, so
  Geng & Cai's mechanism would show up as R_o's T² drop. Tuckman (2025)'s amplitude
  argument is the one our scaling check contradicts for α's linear term (σ alone predicts
  −0.36, the experiment gives −0.15).

**Bounds on T and cubic damping (hypothesis for R_o's weaker cubic term before 2010).**
- Battisti & Hirst (1989, J. Atmos. Sci.; abstract read, the PDF is a scan): in the
  Zebiak–Cane model the limiting nonlinearity is how the temperature of upwelled water
  depends on thermocline depth, and the nonlinearities act mainly as a bound on ENSO's
  amplitude; they derive a nonlinear analog model (its exact cubic form not yet checked).
- The nonlinear recharge oscillator of Jin (1998) and Timmermann et al. (2003), as used by
  Kohyama et al. (2018), writes the subsurface temperature as a tanh between a warm
  temperature T_r and a deep temperature T_r0: the two caps of our hypothesis. Kohyama &
  Hartmann (2017, not in the library) take the gap between the near-surface and
  below-thermocline temperatures as what sets the nonlinear warming response.
- *Relation to our results:* wider caps would weaken cubic damping and raise variance,
  while Kohyama et al. find that stronger stratification weakens nonlinearity and
  amplitude through a stiffer thermocline. The two act through different channels
  (T's saturation vs h's response to wind); the proposed CESM2 test of the caps (D₊, D₋,
  and R_o's R₃/R₁; comment on #14) would tell them apart.

**Not in the Zotero library** (DOIs to add): Kohyama & Hartmann 2017,
10.1175/jcli-d-16-0541.1; Ham 2017, 10.1002/2017gl074842; Jin 1998,
10.1175/1520-0469(1998)055<2458:asmftp>2.0.co;2.

## Links

- Issue #14; parent #12 (`docs/reports/ro_robustness.md`); #13 (ENSO's spatial structure);
  #9 (mixed-layer depth); #3 (cloud feedback, α's spatial structure); #15 (maps of R, α and
  R_o); #16 (term-by-term RO experiments); #17 (by season).
- Paper outline (`~/ch3/paper-outline.tex`): "Skewness change from ENSO's spatial
  structure?".
