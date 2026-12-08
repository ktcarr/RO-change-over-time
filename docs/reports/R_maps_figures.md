# Maps of R, α and R_o: ASO figures (#15)

*Made by `scripts/cesm2/explore/R_maps.py` (`plot` and `check` steps), `H_eff.py` and
`R_profiles_T50.py` (last two sections); the images are in
`results/structure/` (gitignored, so they show only in a local preview). Method, check and
findings: [skewness_split_after_2010.md](skewness_split_after_2010.md), section "Spatial
structure of R, α and R_o".*

- **R**: the RO's T-equation coefficients fitted to the local SST tendency (the total growth rate).
- **α**: fitted to minus the local net heat flux's warming rate (50 m mixed layer); positive α damps T.
- **R_o = R + α**: the ocean-dynamics part.
- The maps and profiles show **−α**, so every row has R's sign convention: positive grows T,
  negative (blue) damps it.
- **T term** in yr⁻¹; **T² term** in yr⁻¹σ⁻¹ (σ = 1.23 K, the standard deviation of Niño 3 T).
- Maps (as the cloud feedback maps of #3): 29°S–29°N; columns are the window centred on 2010,
  then the change 2010 → 2080 per K of tropical (30°S–30°N) warming, with the 2010 field as
  open black contours (negative dashed); magenta box: Niño 3.
- Profiles: 5°S–5°N mean of R (black), −α (red) and R_o (blue) in the 2010 window (left) and
  their change 2010 → 2080 (right; the plain difference, not per K); gray lines are Niño 3's
  edges (210°E, 270°E).
- ASO values are the mean over August–October of the fitted seasonal cycle (one harmonic). The
  script also draws Aug–Jan, Jun–Dec, MAM and JJA (`results/structure/`), not shown here.

## Niño 3 change since 2010, and check against the ac1 fits

![check](../../results/structure/R_maps_check.png)

*Change since the 2010 window of the Niño 3 means of the maps (solid), and of the ac1 case's
own fits (dashed, under the solid lines), in the windows centred on 2010–2080, ASO mean. R =
R_o + (−α), so the black line is the sum of the other two. The T⁰ term (σ yr⁻¹) is the T
equation's constant, flat through the year in ac1; it likely balances the mean of the
nonlinear terms (roughly −R₂⟨T²⟩; not checked term by term). −α's T⁰ term has no fit to compare with (alpha.nc doesn't
keep the flux's constant).*

## ASO

*August–October.*

**T² term**

![T2 maps, ASO](../../results/structure/R_maps_T2_ASO.png)

**T term**

![T1 maps, ASO](../../results/structure/R_maps_T1_ASO.png)

**T⁰ term (the constant)**

![T0 maps, ASO](../../results/structure/R_maps_T0_ASO.png)

*The T equation's constant (σ yr⁻¹), fitted at each grid point like the other terms (flat
through the year, as in ac1).*

**Equatorial profiles**

![profiles, ASO](../../results/structure/R_profiles_ASO.png)

## Which depth for α? Effective depth in Niño 3

*α turns the flux into a warming rate with a depth H, so its size scales with 1/H. A local
mixed-layer depth (CESM2's, which shoals) moves R's T² drop almost entirely into −α
(in Niño 3, ASO: Δ(−α) −0.24 and ΔR_o −0.01, against −0.08 and −0.18 with 50 m), with
large α/R_o cancellation. This section checks which depth the anomalies actually occupy.
The local-MLD figures are no longer shown (`R_maps.py` still draws them, files `*_mld`).*

![effective depth](../../results/structure/H_eff_nino3.png)

*Fractional change since the 1870 window of 1/H (H₁₈₇₀ / H − 1, %), the factor by which a
depth alone changes α, for 22 40-year windows; ASO (left), all months (right).
H_eff = D × the least-squares slope of T_D (Niño 3 temperature averaged over the top D m) on
Niño 3 SST, both anomalies from the ensemble mean, all 100 members and the window's months
pooled: the depth that turns the top-D-m heat budget into the SST equation. Black, gray:
D = 50 and 80 m; dashed: the 50 m slope from SST > 0 (warm side) and SST < 0 (cold side)
only. Green: CESM2's ensemble-mean Niño 3 mixed-layer depth over the same months.*

| Niño 3, ASO (m) | 1870 | 2010 | 2080 |
|---|---|---|---|
| H_eff, D = 50 m | 52.6 | 52.4 | 55.3 |
| H_eff, D = 80 m | 87.8 | 87.4 | 96.2 |
| CESM2 mixed-layer depth | 42.6 | 40.6 | 34.2 |

- **The mixed layer shoals, but the anomaly doesn't.** By 2080 the mixed-layer depth would
  strengthen α by 25%, while H_eff (50 m) would weaken it by 5%. The warm and cold sides
  differ by under 2 points, so depth adds little to the T² term.
- **H_eff is not a mixed-layer depth:** it grows with D (about 88 m for D = 80 m), because
  the thermocline's anomalies below 50 m exceed SST's. It only checks how a chosen layer's
  budget maps onto SST. For the top 50 m, T₅₀ ≈ 1.05–1.1 × SST throughout, so the 50 m
  budget and the SST equation nearly coincide.
- The mixed layer stays well shallower than H_eff: heat put into it is mixed downward, which
  the local-MLD split books as a large −α cancelled by R_o.

## The top-50 m budget along the equator

![profiles, top-50 m budget, ASO](../../results/structure/R_profiles_T50_ASO.png)

*As the equatorial profiles above, with R fitted to the tendency of T₅₀ (temperature averaged
over the top 50 m and 5°S–5°N, from CESM2's ocean output on its ~1.1° grid, all members, no
EOFs) instead of SST, using ac1's predictors. α is the 50 m α above, so R_o = R + α is the
ocean part of the top-50 m heat budget, with no assumption about the mixed layer. Solid:
R (T₅₀), −α, R_o (T₅₀); thin dashed: R and R_o from SST, for comparison.*

| Term, Niño 3 | ΔR | Δ(−α) | ΔR_o |
|---|---|---|---|
| T² (yr⁻¹σ⁻¹), top-50 m budget | −0.29 | −0.08 | −0.21 |
| T² (yr⁻¹σ⁻¹), SST | −0.25 | −0.08 | −0.17 |
| T (yr⁻¹), top-50 m budget | −1.01 | −0.49 | −0.52 |
| T (yr⁻¹), SST | −1.28 | −0.49 | −0.80 |

*Δ: 2080 window minus 2010 window, ASO mean, averaged over 210–270°E of the 5°S–5°N
profiles (so slightly different from the area means above).*

- **R_o's T² term still carries about ¾ of R's T² drop,** and it falls across all of Niño 3,
  as in the SST version: with a consistent 50 m control volume it weakens in place.
- **The T term's drop splits about evenly** between −α and R_o (about 40/60 with SST),
  because T₅₀'s R falls less than SST's.
- West of about 160°E, −α and R_o swing in opposite directions in both versions (α's large
  2010 values, cancelled by R_o); this is outside Niño 3.
