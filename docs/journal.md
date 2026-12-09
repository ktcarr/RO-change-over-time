# Research journal: RO-change-over-time

How the research proceeded, newest entry first: progress by question, decisions and
infrastructure changes. Drafted with the `research-journal` skill (`~/claude-config`).
Dates in Hawaii time (HST). Figures are copies in `journal_figs/`, as they were on the entry's
date. Issues: [ktcarr/RO-change-over-time](https://github.com/ktcarr/RO-change-over-time/issues).


## Dec 9, 2026
### on cubic v linear damping in ASO
- There's an apparent contradiction in the attribution of 1870-2010 variance changes to seasonal changes in $R_o$ and $\alpha$: while changes in $R$ during ASO show up as important, linear changes in $R_o$ and $\alpha$ largely cancel during this season (i.e., there is less damping from surface heat fluxes, and weaker linear growth from the ocean). In some cases, the decrease in linear growth from $R_o$ is stronger than the decrease in damping from $\alpha$.
- The explanation is that $R_o$'s change in linear growth trades off with its cubic damping, depending on how parameters are estimated. In other words, fits with a larger decrease in linear growth tend to have a larger decrease in cubic damping.
- While there is a large trade-off between the linear and cubic terms in $R_o$, the tradeoff doesn't have a large effect on how much of the variance change is attributed to $R_o$: in all cases, $\alpha$ changes dominate over $R_o$ changes during ASO with respect to their impact on changes in DJF variance.

### Integrating "capping" effect in the RO with cubic term
**nonlinear symmetric terms connect RO to capping idea** While these results suggest that a weakening of cubic damping isn't as important for variance changes, it may be a useful way to link our results to recent work suggesting that ENSO's variance changes can be interpreted as a widening of warm \& cold "caps" on eastern equatorial SST (set by the warm pool and subsurface temperature, respectively; e.g., see Tuckman and Yang, 2026). One path forwards is to use a simplified RO which explicitly includes the caps, and see if the parameters change.  

**A simple capping model** One way is to look at changes in the cubic term. An even simpler approach is to use a linear RO (stripping away complexity) and use a tanh form for the caps. Then, check whether the caps or linear growth rate terms matter more for the variance changes (our current results suggest the linear term matters more). Using relative SST may also be helpful.

**Physical relationships** Cane and Zebiak suggest the capping effect could come from tanh-dependence of Tsub on thermocline depth. I'm not sure what the effect comes from in Tuckman and Yang.


### Checking Tuckman & Yang's argument in CESM2 ([#14](https://github.com/ktcarr/RO-change-over-time/issues/14#issuecomment-7569646329))
Checks of Tuckman & Yang (2026, arXiv v2) against CESM2. Series are 20-yr causal means, as changes from 1960–80; ΔG is the change in global-mean SST.

**Do they connect the caps to the budget?** Only in words.
- The fast El Niño / slow La Niña section motivates the switch to mean stratification.
- Their budget composites El Niño only and is linear in T′ (only the mean Γ̄ evolves), so the caps never enter it.
- Our cap derivation (`docs/cap_derivation.md`) is the explicit budget link they don't make. Added to the lit review (UH-postdoc `84aaee6`).

**Lag-linear model.**
- With their metric, CESM2's ENSO strength peaks in 2039.
- Their model, refitted to CESM2 (R² = 0.44), puts the peak in 2062–2074 on an erf fit to the warming: 25–35 yr late.
- Accelerating stratification doesn't contradict the model. Its transient term keeps growing while warming accelerates, and ENSO can peak while it grows. The tension is the timing.

**Their chain of slopes (Supp. Text 3).**
- Each link fits well (R² ≥ 0.98).
- But the stratification proxy built from the slopes has R² = 0.86 and the wrong shape: too large in 2000–2040, too flat after 2080. Stratification is a small difference of two large changes.

**Overlay.**
- The Niño 3 subsurface (50–80 m) reaches each warming level ~10–12 yr after subtropical SST, not their 27 yr.
- So subsurface minus tropical SST is about 2/3 of what their lag implies (−1.2 vs −1.8 K by 2100).

<img src="journal_figs/2026-12-09_tuckman_yang_overlay.png" width="60%">

*(a) Change since 1960–80 of subtropical Pacific SST (15–30°N/S, 130–280°E), tropical Pacific SST (5°S–5°N, 130–290°E), the Niño 3 50–80 m mean (5°S–5°N), and subtropical SST shifted 27.2 yr later. (b) Subsurface minus tropical SST, observed and with the 27.2-yr lag. Ensemble means; x axis is the end year of the 20-yr causal window. Source: `explore/tuckman_yang_checks.py`, copied Dec 9, 2026.*

**Caps** (their 20-yr max/min diagnostic, with NDJ means).
- Warm side (max − mean): largest in 2038, at the ENSO peak; falls 0.4 K by 2080.
- Cold side (mean − min): flat at ~2.8 K from 2040 to ~2090.
- Mean minus 50–80 m: keeps rising (+1.2 to 1.5 K since 1980) in both the 5°S–5°N and 1.5°S–1.5°N bands. So La Niña's extreme doesn't follow this vertical difference.

<img src="journal_figs/2026-12-09_nino3_caps.png" width="60%">

*Niño 3, NDJ. (a) Change since 1960–80 of the warmest NDJ (strongest El Niño), mean NDJ and coldest NDJ (strongest La Niña) per 20-yr causal window, each per member then averaged over the 100 members, and of the 50–80 m mean for two latitude bands. (b) Distances: max − mean, mean − min, and mean − subsurface. Source: `explore/nino3_caps.py`, copied Dec 9, 2026.*

**Takeaways.**
- The early part of their picture holds in CESM2: El Niño warms first, and the subsurface lags.
- The decline comes from a closing warm side (El Niño failing to keep up with the mean) from ~2040, while stratification still rises. This fits the RO result that α drives the decline, and surface fluxes may explain the missing piece.
- The cold side's link to stratification is weak at 50–80 m. It may follow deeper source water: the on-hold thermocline/T_sub test.


## Dec 8, 2026
### My summary of RO updates

<img src="journal_figs/2026-12-08_overview_effects.png" width="100%">

*Change since 1870 in the variance (left, K²) and skewness (right) of DJF Niño 3 T in the RO control (first column), and the effect of removing the change since 1870 in R, R_o, α (net heat flux) or α's shortwave part (other columns); y axes shared within each row. Effect = control minus experiment, mean over 500 simulated copies, so each line is the part of the control's change that the removed change causes. Case ac1 (H = 50 m). Source: `ro_sensitivity/overview.py`, copied Dec 8, 2026.*

#### 1. variance increases before 2010 driven by decrease in $\alpha$
*Hypothesis*: driven by increase positive low-cloud feedback resulting from increased brightness of low clouds.

**RO evidence**
- $R$ drives change in variance
- linear $\alpha$ decreases most in boreal summer/fall
- linear $R_0$ increases slightly in boreal spring, but its annual mean change is close to zero

<img src="journal_figs/2026-12-08_term_split_variance_early.png" width="42%">

*Effect in 2010 on the DJF variance (K²) of removing R_o's (blue) or α's (red) change since 1870: its single terms (T¹, T², T³, α's h) removed one at a time and summed, or all together; grey: R fixed, and the sum of the R_o (all terms) and α (T terms) effects. Mean over 500 copies, ± one standard error. Source: `ro_sensitivity/term_split.py plot early`, copied Dec 8, 2026.*

<img src="journal_figs/2026-12-08_season_split_effects_early.png" width="31%">

*Effect in 2010 on the DJF variance (top, K²) and skewness (bottom) of removing R_o's, α's or R's change since 1870 in one running 3-month window (left, at its centre month; Aug–Oct shaded) or in longer sets (right). Source: `ro_sensitivity/season_split.py plot early`, copied Dec 8, 2026.*

<img src="journal_figs/2026-12-08_season_split_coefs_compact_early.png" width="68%">

*For reference: linear (top, yr⁻¹), quadratic (middle) and cubic (bottom) coefficients of R_o, −α (net heat flux) and R = R_o + (−α) by calendar month in 1870 and 2010 (T non-dimensional, in units of its standard deviation), their change, and the change's annual and Aug–Jan means (bars); Aug–Oct shaded. Source: `ro_sensitivity/season_split.py coefs early`, copied Dec 8, 2026.*

**Why does $\alpha$ decrease?**  
- decreases in $\alpha$ are dominated by the shortwave component.  
- increases in the shortwave component are driven by low-cloud feedbacks.
- increases in low-cloud feedback are dominated by increases in the efficiency of cloud feedbacks, rather than the low-cloud response to ENSO. 

<img src="journal_figs/2026-12-08_cloud_response_low_jun-dec_linear.png" width="58%">

*Low cloud, fractional change since 1870 in the linear coefficient of its part of α_cloud (α*, left), in its shortwave effect per % cloud (k, middle) and in its response to T (β, right); Jun–Dec mean, Niño 3; thin dashed: 10th–90th percentiles over single members. Top row of the figure in `results/cloud_feedback/cloud_feedback_story.md` section 5 (`explore/cloud_feedback/cloud_response.py`), copied Dec 8, 2026.*

- Note: this is consistent with a brightening effect from increased aerosol emissions over the period

#### 2. variance decrease after 2010 driven by increase in $\alpha$
**RO evidence**
- RO experiments show that $\alpha$ matters more overall
- while both $R_o$ and $\alpha$ decrease in boreal summer, $R_o$ actually increases in boreal winter, opposing the net decrease in growth rate. Larger damping from $\alpha$ dominates in this season. The change in annual-mean $R_o$ is positive, while the change in annual-mean $\alpha$ is strongly negative.

<img src="journal_figs/2026-12-08_season_split_effects.png" width="31%">

*As the season-split effects in section 1, for the effect in 2080 of removing the change since 2010. Source: `ro_sensitivity/season_split.py plot`, copied Dec 8, 2026.*

<img src="journal_figs/2026-12-08_season_split_coefs_compact.png" width="68%">

*For reference: as the coefficient figure in section 1, for 2010 and 2080. Source: `ro_sensitivity/season_split.py coefs`, copied Dec 8, 2026.*

**Why does linear surface heat flux damping ($\alpha$) increase?**  
*Not sure...* Hypotheses:
- decrease in aerosols reverses low-cloud brightness effect from earlier period ($k$ decreases?)
- weakening meridional/zonal gradients in eastern equatorial Pacific reduce mean low-cloud cover (reducing linear component of $\beta$ for low clouds, and strength of positive low cloud feedback). They also make it easier to initiate deep convection (strengthing the negative high/mid cloud feedback)

<img src="journal_figs/2026-12-08_cloud_response_alpha_jun-dec.png" width="69%">

*Change since 1870 in the linear (top, yr⁻¹) and quadratic (bottom, K⁻¹ yr⁻¹) coefficients of α_cloud (left) and of its low, mid and High* parts, Jun–Dec, Niño 3; thin dashed: single members (10th–90th percentiles). 2010 → 2080: α₁ +0.77 (mid +0.53, low +0.22). Source: `results/cloud_feedback/cloud_feedback_story.md` section 4, copied Dec 8, 2026.*


#### 3. skewness decrease after 2010 driven by (i) decrease in strength of ocean feedbacks which generate ENSO asymmetry and (ii) increase in nonlinear damping strength.
**RO results**
- $R_o$ and $\alpha$ account for approximately equal shares in decrease in skewness
- annual-mean changes in quadratic component $R_o$ are much larger than $\alpha$
- while quadratic component drives $R_o$'s contribution to skewness decrease, both linear and quadratic components drive $\alpha$'s contribution: stronger damping weakens variance (reducing importance of nonlinearities overall). 
- The decrease in $R_o$'s quadratic component is very large in springtime, when ENSO's spatial structure changes most.
- The seasonal structure of $\alpha$'s quadratic component doesn't change much. It's seasonal contribution to skewness changes mirrors its linear component.

<img src="journal_figs/2026-12-08_term_split_skewness.png" width="42%">

*Effect in 2080 on the skewness of DJF Niño 3 T of removing R_o's (blue) or α's (red) change since 2010: its single terms (T¹, T², T³, α's h) removed one at a time and summed, or all together; grey: R fixed, and the sum of the R_o (all terms) and α (T terms) effects. Mean over 500 copies, ± one standard error. Source: `ro_sensitivity/term_split.py plot`, copied Dec 8, 2026.*

**Why does quadratic $R_o$ decrease?**  
*Not sure...* Hypotheses/notes:
- eastward shift in spatial structure of ENSO during boreal spring/summer? while summer/fall changes $R_o$ matter more for skewness, the magnitude of its changes during spring are much larger, when the spatial structure of changes in ENSO are largest. perhaps the weaker shifts in boreal fall are enough to affect the nonlinear component of the growth rate? One possible culprit in the heat budget is the nonlinear dynamical heating term, which past studies suggest drives ENSO's asymmetry in the current climate. Note that in our estimates, $R_o$ doesn't go negative in the warmer climate -- negative skewness in this climate arises from stronger nonlinearity of surface heat flux damping (see below).

**Why do $\alpha$ changes contribute to decreased skewness**
*Note sure...* Hypotheses/notes:
- past work suggests stronger nonlinear damping from latent heat flux (e.g., Tuckman et al, 2026) and shortwave feedbacks (e.g., Geng and Cai, 2026?)
- our analysis suggests linear component also contributes, by weakening variance

### open questions / to-do
- choose seasons more carefully for $R_o$ and $\alpha$ (i.e., focus on seasons where $R_o$/$\alpha$ changes are larger in addition to overall changes in $R$)
- hovmoller plot of $R_o$, $\alpha$, and $R$ as a function of longitude and seasonal cycle? this might help to show zonal shifts...
- re-do splits before/after 2010 using $T_{50}$?
- do we need more harmonics for seasonal cycle? seems like seasonal cycle may be an important part of the story
- re-do cloud fit with a lagged instrument, so it matches $\alpha$ estimate in RO-based analysis
- "Stronger damping weakens variance, reducing the importance of nonlinearities" is contradicted. how to explain?
- check shortwave/longwave decomp. One way to reconcile: look at post-2010 change in shortwave, rather than 1870-2080 change.
- before 2010, R's linear change is ~0 in Aug–Oct (R_o's drop, about −0.5 yr⁻¹, cancels −α's rise, about +0.4), yet removing R's Aug–Oct change lowers the 2010 DJF variance by 0.16 K². By elimination this is R's cubic term: its coefficient becomes less negative (+0.15, +0.10, +0.05 yr⁻¹ in Aug, Sep, Oct; weaker damping of large events), almost all from R_o. In Aug–Oct, the linear changes alone give −0.13 K² (R_o −0.48, α +0.35); all terms give +0.16 (R_o −0.10, α +0.26); R_o's T² change alone gives −0.01, so R_o's T³ change would be about +0.38. Open: confirm with an experiment removing R_o's T³ change in Aug–Oct alone. If it holds, "R drives the variance rise" becomes α's lower linear damping (summer/fall) plus R_o's weaker cubic damping (summer), with R_o's falling linear term offsetting the latter. Why does R_o's cubic damping weaken?
- hypothesis for R_o's weaker cubic damping: T is bounded by a warm cap D₊ (warm pool) and a cold cap D₋ (upwelled subsurface water; cf. Zebiak–Cane's tanh dependence of T_sub on thermocline depth, Tuckman's bounds). The simplest law with both caps, dT/dt = R₁T(1 − T/D₊)(1 + T/D₋), gives a cubic coefficient −R₁/(D₊D₋) and a quadratic R₁(1/D₋ − 1/D₊), so widening the caps weakens cubic damping. If mainly the cold cap recedes (stronger stratification), the quadratic term falls too: both match R_o before 2010 (Aug T³ +0.15, T² ≈ −0.05), and R_o keeps both trends after 2010, so one mechanism could link the pre-2010 variance rise and the post-2010 skewness drop. Checks: (1) R₃/R₁ (removes the falling linear term): R_o's goes from about −0.12 to −0.07 (Aug) and −0.14 to −0.10 (Sep), so the caps widen by roughly 1.4–1.7× there, less in Oct (read off the curves); (2) T_scale is fixed (1.23 K), so these are dimensional changes. Test in CESM2: by window, Aug–Oct, D₊ = warm-pool SST (or convective threshold) − mean Niño 3 SST and D₋ = mean Niño 3 SST − subsurface Niño 3 temperature (50–100 m or at the thermocline); compare −R₁/(D₊D₋) and R₁(1/D₋ − 1/D₊) (in units of T_scale) with R_o's fitted T³ and T². Caveat: part of the saturation may sit in the RO's Th and h² terms. Literature: check Battisti & Hirst (1989) for a cubic term derived from ZC, and Tuckman's bounds argument.
- how much does the cubic term matter, all months? From the existing term split (effect on 2010 DJF variance of removing each change since 1870, warm + cold contributions): R_o T³ +0.23 K², α T¹ +0.43, R_o T¹ −0.19 (R, all terms: +0.39). So R_o's weaker cubic damping is the second-largest single change, about half of α's linear one, and R_o's falling linear term nearly cancels it; it dominates R's change only in Aug–Oct, where R's linear change is ~0. Supports the cap mechanism in a weaker form ("caps widen, hidden by R_o's falling R₁"). **To run (planned for Dec 9):** (a) R_o's (and α's) T³ change removed in Aug–Oct alone (`season_split.py`, next to the T¹ and T² ASO experiments; ~1 min of simulation); (b) R₃/R₁ computed from the fits by month and window, instead of read off the curves (cubic weakening from wider caps vs from R_o's falling R₁); (c) check whether the caps also explain R_o's T² change.
- does Tuckman's decline (caps closing) contradict R_o's continued T³ weakening and T² fall after 2010? Probably not. Tuckman & Yang v2 (eq. 9) split ENSO's change into an equilibrium part, (α+β)ΔGMST, with α+β < 0 in CESM2 (0.247 − 0.307 = −0.06 K⁻¹; Walker slowdown, surface-flux damping), and a transient part, −β[ΔGMST(t) − ΔGMST(t − t_lag)], which grows with the warming over the last t_lag (~27 yr in CESM2): the cap/stratification part. Under SSP3-7.0 warming accelerates through 2100, so the transient part (the cap distance) likely keeps growing through 2080, and ENSO declines because the equilibrium part overtakes it. That matches the RO: α's damping drives the post-2010 drop, while R_o's cubic damping keeps weakening. Caveats: (1) "caps still widening in 2080" is my inference from their model's form; check in CESM2 (their diagnostic: 20-yr max and min of Niño 3 SST by window); (2) the cap model's T² = R₁(1/D₋ − 1/D₊): El Niño-like warming shrinks D₊ (warm pool − Niño 3), which raises T², so R_o's T² fall needs D₋ to grow faster; otherwise T²'s fall needs another mechanism (e.g. Geng & Cai's weaker convective nonlinearity).
- **To run (Dec 9), the physical relationship behind the caps:** in CESM2 (`eofs_temp_3d.nc` for subsurface temperature, the RO data for h), by window, Aug–Oct and annual, Niño 3: subsurface temperature anomaly (base of the mixed layer, ~50–75 m, or the entrainment temperature) against local thermocline-depth anomaly. Fit (i) a cubic, T_sub = a₁h + a₂h² + a₃h³ (track a₃, a₂), and (ii) Zebiak–Cane's tanh with separate saturation amplitudes for deepening and shoaling (the asymptotes are the caps D₊, D₋ in K). Compare sign and timing (1870 → 2010 → 2080, by month) with R_o's T³ and T² changes; add Kohyama et al.'s step (iii), SST against the thermocline. Caveats: the RO's T³ is in Niño 3 SST, the physical nonlinearity in h (they connect through the T–h coupling, and part shows in the RO's Th and h² terms), so expect agreement in sign and timing, not equality; the EOF truncation may smooth extremes (spot-check a few windows against full fields).

## Dec 4, 2026

### Literature notes: aerosols, k_low and the pre-2010 mean state (draft, to refine)

Context ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3#issuecomment-7427059930)):
low cloud's shortwave effect per % of cloud over Niño 3 (k_low, Jun–Dec) is flat until the
1950 window (1.34–1.37 W m⁻² %⁻¹), rises to 1.50 by the 2010 window (1990–2029), then falls
back to 1.37 by 2080. The change is in k, not in low cloud's response to T. Hypothesis:
anthropogenic aerosols brighten the low clouds (more reflection per % of cover).

**Our check: biomass burning.** CESM2-LE members 0–49 use the CMIP6 biomass-burning
emissions, members 50–99 the smoothed ones (SMBB); they differ in 1990–2020
([LENS2 page](https://www.cesm.ucar.edu/community-projects/lens2); our member order follows
the sorted archive file names, `cmip6` before `smbb`). k_low fitted on each half rises
identically (1.34 → 1.50); the halves differ by ≤ 0.009 W m⁻² %⁻¹, about the noise before
1950. So the biomass-burning difference doesn't drive the rise; anthropogenic sulfate,
shared by both halves, remains the candidate. (The SMBB runs also include an SO2/SO4
emission bug fix.)

**Aerosols and CESM2's low clouds** (abstract-level; to read in full):
- CESM2's clouds are very susceptible to aerosol: Australian wildfire smoke brightened low
  clouds in the southeast Pacific enough to cool Niño 3.4 for years
  ([Fasullo et al. 2023](https://doi.org/10.1126/sciadv.adg1213)); in a marine cloud
  brightening intercomparison, CESM2's clouds were much more susceptible than E3SMv2's or
  UKESM1's ([Rasch et al. 2024](https://doi.org/10.5194/gmd-17-7963-2024)).
- In GCMs, more aerosol raises liquid water path through rain suppression
  ([Mülmenstädt et al. 2024](https://consensus.app/papers/details/w:c135509e-6a1e-473b-b4d3-6eba2ac77b91/)):
  with the Twomey effect, both would raise k_low.
- Timing: global aerosol forcing grows after ~1950 and peaks around the 1980s–2000s
  ([Bauer et al. 2022](https://doi.org/10.1029/2022MS003070)), consistent with the k_low rise.
  Under SSP3-7.0 it stays near present-day levels to 2100
  ([Lund et al. 2019](https://doi.org/10.5194/acp-19-13827-2019)), so aerosols alone don't
  explain k_low's fall after 2010 (another process, e.g. warming weakening aerosol–cloud
  interactions, [Sun et al. 2026](https://consensus.app/papers/details/w:39b3831e-1c81-4705-a333-b59c208abe77/)).

**Aerosols and the tropical Pacific mean state before ~2010** (could tie the mean-state
change and the ENSO feedback change together):
- Aerosols cool the tropical Pacific, more in the east, in CMIP6 large ensembles (1950–2014)
  ([Maher et al. 2026](https://consensus.app/papers/details/w:1001e2ee-c742-418c-8e2c-2d33c2152946/)).
- Single-forcing large ensembles: ozone and/or aerosols strengthen the zonal SST gradient
  through stronger trades, model-dependent
  ([Chung et al. 2024](https://consensus.app/papers/details/w:80b15ffc-80c3-4342-8c94-82fbb310d25b/));
  both the global aerosol increase (1940–1980) and its west-to-east shift (1980–2020) give
  a La Niña-like pattern ([Kang et al. 2021](https://consensus.app/papers/details/w:d16c5dec-21c8-4611-8e34-2191b9de5764/);
  [Shi et al. 2022](https://consensus.app/papers/details/w:1795eed8-39cf-4301-a2e5-a4b6ba60b3df/), CESM1).
- In CESM, an aerosol increase then decrease sustains La Niña-like conditions through a
  low cloud–wind–evaporation–SST feedback in the southeast Pacific
  ([Hwang et al. 2024](https://consensus.app/papers/details/w:2dab78dc-32df-4120-aa27-7cacc740002a/)).
- Aerosols amplify ENSO variability in the historical period (CMIP6, through ocean
  feedbacks and a weaker annual cycle) ([Ren et al. 2025](https://consensus.app/papers/details/w:4fa9ab10-6c3d-4f53-8cda-e2f098e954ea/)).
- Not found: a paper attributing CESM2-LE's own pre-2010 tropical Pacific pattern change to
  aerosols, or one linking aerosols to ENSO's cloud feedback. The tool for that is the
  CESM2 single-forcing large ensemble (anthropogenic-aerosol-only runs, 1850–2050;
  [Simpson et al. 2023](https://consensus.app/papers/details/w:a21c4f7a-a957-4e07-a0a3-75cd11fd9c80/)):
  k_low and the mean SST pattern there would test both (future work).

To add to Zotero (DOIs): 10.1029/2021GL097420 (Fasullo 2022), 10.1126/sciadv.abo2405
(DeRepentigny 2022), 10.5194/acp-19-13827-2019 (Lund 2019), 10.5194/gmd-17-7963-2024
(Rasch 2024); others above still to check.

## Dec 3, 2026

### Ideas:
- Look at meridional gradient in eastern equatorial Pacific! e.g., equator to 10-15S. This may be relevant for low clouds and relate more closely to change in Bjerknes feedback than east-west gradient. (at the very least, it should relate more closely to low cloud feedback?)
- Recall: Alex suggested we should be able to see a meridional bias in extent of low-clouds south of equator in Eastern Pacific.
- some ideas: look at precip/seasonal cycle for this region as well! Maybe Shang-Ping Xie papers?

### Notes from meeting with Caro
- to-do: validate CESM2's low-cloud effect by comparing to obs (spatial/temporal/seasonal?). See if we can use scaling argument/physical reasoning to explain discrepancy. This could be final piece to tie things together. E.g.,
  - obs/models are in different regimes?
  - model is exaggerating something from observations?
  - some ideas: look at seasonal cycle/climatology of low-clouds/precip
- to-do: send results to Alex/Caro/Jérôme for feedback.
- to-do: while waiting for feedback, begin outlining! (target $\sim 5$ figs? e.g., GRL-style). Would be useful exercise to re-visit literature.

### my (preliminary) summary of yesterday (see [notes](../docs/notes.md#diagnosing-cre) for full/corrected details)

We decomposed cloud contribution to the shortwave radiative feedback as:
$$
  \alpha_{\text{cre}} = \alpha_{\text{sw}}-\alpha_{\text{sw*}}\approx \alpha_{\text{sw}},
$$
where $\alpha_{\text{sw}}$ is the shortwave radiation feedback (response of $Q_{\text{sw}}$ to $T_3$ anomalies):
$$
  \alpha_{\text{sw}} = f(T_3),
$$
with $f$ a nonlinear function, and $\alpha_{\text{sw*}}$ is the clearsky shortwave feedback (very small, and doesn't change much over time).  

Next, we attempted to separate the effects of low, medium, and high clouds to $\alpha_{\text{cre}}$ with:
$$
  Q_{\text{sw}}-Q_{\text{sw*}} = \sum_{i=\{\text{lo, mid, hi}\}} k_i \cdot C_i,
$$
where $C_i$ is the fraction of cloud coverage at the given level and $k_i$ is a constant coefficient, estimated from linear regression.


## Dec 2, 2026 (in progress)

**Progress**
- **Cloud feedback** ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3)): plotted
  the low, mid and high cloud response to the Niño 3 SST anomaly over time. The coefficients
  don't really follow the patterns in the cloud climatology or in α (the cloud part of the
  shortwave feedback); not sure why.
  <img src="journal_figs/2026-12-02_cloud_response_over_time_coefs.png" width="69%">
  *Linear (top) and quadratic (bottom) coefficients of the cloud shortwave feedback α_cloud
  and of the low, mid and high cloud responses over Niño 3, annual mean, by 40-year window;
  dashed: 10th-90th percentiles over single members. Source:
  `explore/cloud_feedback/cloud_response.py`, "Cloud coefficients over time" in `results/cloud_feedback/cloud_feedback.md`,
  copied Dec 2, 2026.*
- **Cloud feedback** ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3)): low
  cloud's shortwave effect per % of cloud (k_low, from regressing the surface shortwave cloud
  effect on the three cloud fractions) strengthens by about 10% until ~2010, then returns to
  its 1870 value by 2080. Its shape looks a lot like the change in the Bjerknes feedback and
  in El Niño amplitude over time. The sign matches: k is negative and low cloud thins over a
  warm anomaly, so a more negative k_low means more sunlight reaches the surface per K of
  warming, a smaller (more amplifying) α, and a larger growth rate. Mid and high cloud shade
  more per % of cloud over the whole period instead.
  <img src="journal_figs/2026-12-02_high_first_k_change.png" width="54%">
  *Left: change since 1870 in k (W m⁻² %⁻¹; annual mean of the monthly values) for low cloud,
  Mid\* (mid cloud minus the part that follows high cloud) and high cloud, by 40-year window.
  Right: b, the slope of mid cloud on high cloud (% mid per % high), annual and June-December
  means. Source: `explore/cloud_feedback/alpha_cloud_decomposition_high_first.py`, section 6
  of `results/cloud_feedback/cloud_feedback.md`, copied Dec 2, 2026.*
- **Which season matters for ENSO's variance change**
  ([#1](https://github.com/ktcarr/RO-change-over-time/issues/1)): idea: a seasonal
  sensitivity analysis with the RO (fix the parameters in some calendar months, let the rest
  change over time) to find which seasons matter.

**Decisions**
- Scope of the cloud feedback analysis: reproduce the change in cloud climatology, split the
  shortwave feedback into clear-sky and cloud parts, and fit each cloud level's response to T
  ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3#issuecomment-7355114146)).
- The cloud feedback analysis centers T and the fluxes on each window's mean, not median
  ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3#issuecomment-7355697680)).

**Infrastructure**
- Data: new cloud radiative effect diagnostic (surface shortwave cloud effect, all-sky minus
  clear-sky) ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3#issuecomment-7355211105)).
