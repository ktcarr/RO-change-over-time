# Shortwave cloud feedback after 2010: Figure A and supporting figures (#24)

*Figure A (a placeholder, Dec 11, 2026) for the post-2010 variance section of the Dec 2026 outline,
and figures that support its argument: potential supplements, or numbers for the text. The images are
in `results/` (gitignored, so they show only in a local preview). RO case `ac1_alphaTc`.*

**Definitions, used throughout**

- **Windows**: 2010 = 1990–2029, 2080 = 2060–2099 (100 members × 40 years each).
  **OND** = October–December. **Niño 3** = 5°S–5°N, 210–270°E.
- **α₁\***: linear coefficient of the shortwave cloud feedback on the Niño 3 SST anomaly T₃
  (yr⁻¹), fitted with T₃² and T₃³ terms and a constant. Positive damps T₃, negative amplifies it.
- **RSST**: relative SST, Niño 3 SST minus the 15°S–15°N mean (K). Its OND mean warms from
  −2.61 K (2010) to −1.75 K (2080).
- **C**: low or mid cloud fraction (%). **k**: surface shortwave blocked per % of cloud
  (W m⁻² per %), from a regression on low, mid and high cloud. −kC is the cloud's part of the
  shortwave cloud effect. High cloud shared with mid cloud counts as mid.
- **β₁**: linear response of cloud fraction to T₃ (% per K), same fit as α₁\*.

**Summary**

- α₁\* rises by 0.98 yr⁻¹ in OND from 2010 to 2080: mid cloud responds more strongly to T₃ (more
  damping, +0.62) and low cloud more weakly (less amplification, +0.39).
- Cloud fraction against RSST follows similar curves in the two windows. Warmer RSST moves the
  climate along them, onto a steeper part for mid cloud and a flatter part for low cloud.
- This sliding gives about 70% of the change in α₁\*: nearly all of low cloud's part, about half
  of mid cloud's. The rest of mid cloud's is a steeper curve and a larger k.
- Both clouds' changes raise α₁\* (lower the growth rate), so their effects add. In the RO, shortwave's
  change since 2010 lowers the 2080 DJF variance by 1.89 K²: mid cloud alone 1.15, low cloud alone 0.52.

## Figure A (placeholder)

![Current Figure A](../../results/outline/ac1_alphaTc/sw-post2010.png)

*(i) Change in α₁\* from 2010 to 2080 by calendar month, total and low and mid cloud parts; OND
shaded. (ii) OND Niño 3 RSST against the shortwave cloud effect (all-sky minus clear-sky net surface shortwave, total); one point per member and
year, dots are binned means, the vertical dashed line is the window's mean RSST, and 2010's curve
is repeated on the 2080 panel (green). (iii)–(v) α₁\* and its low and mid cloud parts along the
equator (5°S–5°N) in OND; vertical lines are Niño 3's edges.*

The two curves in (ii) nearly overlap: 2080 is 1–2 W m⁻² higher on the cold side and 3–5 lower on the
warm side. The mean cloud effect weakens from −52.3 to −46.5 W m⁻²: sliding to warmer RSST along
2010's curve gives +7.1, and the curve's own change −1.2.

The all-sky net shortwave doesn't change in the mean (236 W m⁻² in both windows), because the clear-sky
flux drops by about 6 W m⁻², by nearly the same amount at every RSST. Panel (ii) leaves this out: it
would lower the 2080 curve without changing its slope, which is what sets the feedback.

Script: `scripts/cesm2/outline_figs/sw-post2010.py`

# Supporting figures

## S1. RO experiments: low and mid cloud's effect on the variance

![RO experiments by cloud](../../results/ro_sensitivity/cloud_split.png)

*Effect in 2080 of the change since 2010 in each part of the shortwave feedback: control minus an
experiment that keeps the part at its 2010 values (mean over 500 simulated copies; black lines:
standard errors). Left: variance of DJF T₃; right: skewness. Filled: all of the part's terms (T, T²,
T³); outlined: the T term (α₁) only. Rest: all shortwave minus low and mid cloud.*

- **Mid cloud matters about twice as much as low cloud**, and the rest is negligible. The separate
  effects add up to −1.69 K², a bit less than −1.89 for all shortwave, since the RO is nonlinear.
- **For the variance, α₁ gives the sign and the ranking but overstates the size**: alone, −2.83 K²
  for all shortwave. The T² and T³ terms offset about a third of it, probably through the weaker T³
  damping (not tested on its own).
- The shortwave's skewness effect (−0.12) is all mid cloud's, mostly from its T² and T³ terms.

**By season**

![RO experiments by cloud and season](../../results/ro_sensitivity/cloud_split_season.png)

*Left: change in α₁ from 2010 to 2080 by calendar month. Right: effect on the 2080 DJF variance of each
part's change (all terms) in one 3-month window only, plotted at its middle month. The windows overlap,
so the effects don't add up to the all-months ones above.*

- **Both clouds' changes matter most in OND** (low −0.29 K², mid −0.49, all shortwave −0.86), the season
  of Figure A's panels (ii)–(v). Mid cloud's α₁ rises most in January–February, but changes before the
  DJF peak affect its variance more.
- Mid cloud's effect is larger than low cloud's in every window.

Script: `scripts/cesm2/ro_sensitivity/cloud_split.py`; numbers in
`results/ro_sensitivity/cloud_split.txt` and `cloud_split_season.txt`

## S2. Low and mid cloud: along the equator, and against relative SST

![Low and mid cloud](../../results/cloud_feedback/figs/cloud_low_mid_post2010.png)

*Low cloud (top) and mid cloud (bottom), OND. Columns: climatology along the equator (5°S–5°N);
β₁ along the equator; −kC over Niño 3 against RSST, with C the total cloud fraction; C over Niño 3
against RSST. Dots are binned means; vertical dashed lines are each window's mean RSST.*

Slope of the fourth column's curves (% per K of RSST; cubic fits):

| Cloud | 2010 curve at 2010 mean | 2010 curve at 2080 mean | 2080 curve at 2080 mean | Share of the change from sliding |
|---|---|---|---|---|
| Low | −9.6 | −7.6 | −7.5 | 95% |
| Mid | 2.1 | 3.7 | 4.7 | 62% |

Script: `scripts/cesm2/explore/cloud_feedback/cloud_low_mid_post2010.py`

## S3. Low and mid cloud by latitude

![Meridional profiles](../../results/cloud_feedback/figs/cloud_low_mid_meridional.png)

*As Figure S2's first two columns, but averaged over 150°W–90°W at each latitude; vertical lines are
5°S and 5°N.*

Mid cloud's changes are in the northern half of Niño 3: the convective band spreads toward the
equator, while its peak near 9°N barely changes.

Script: `scripts/cesm2/explore/cloud_feedback/cloud_low_mid_meridional.py`

## S4. α₁ with k, the curve and the RSST distribution held at 2010

![alpha_1 with parts held fixed](../../results/cloud_feedback/figs/alpha_mean_shift.png)

*α₁\* parts from low (top) and mid (bottom) cloud in every 40-year window, OND and Jun–Dec. Black:
actual. Blue: 2010's k. Orange: also 2010's curve of C against RSST. Red dotted: also 2010's RSST
distribution, with only its mean changing.*

Where the orange and red lines follow the black one, sliding along the 2010 curve explains the
change: closely for low cloud after 2010, about half for mid cloud.

Script: `scripts/cesm2/explore/cloud_feedback/alpha_mean_shift.py`

## S5. The same split, including the total shortwave feedback

![Split of the alpha_1 change](../../results/cloud_feedback/figs/alpha_curve_shift.png)

*Rows: total α₁\*, low cloud's part, mid cloud's part. Left: by calendar month, the actual fits,
fits to each window's own curve, and to 2010's curve at 2080's RSST (dotted). Right: the 2010 to
2080 change split into the mean moving along 2010's curve, the curve's change (here of shortwave,
−kC, against RSST, so k's change is included), and scatter about the curve.*

In OND, sliding gives 0.70 of the total's 0.98 yr⁻¹.

Script: `scripts/cesm2/explore/cloud_feedback/alpha_curve_shift.py`
