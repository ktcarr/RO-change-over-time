# Maps of R, α and R_o: ASO figures (#15)

*Made by `scripts/cesm2/explore/R_maps.py` (`plot` and `check` steps); the images are in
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
R_o + (−α), so the black line is the sum of the other two.*

## ASO

*August–October.*

**T² term**

![T2 maps, ASO](../../results/structure/R_maps_T2_ASO.png)

**T term**

![T1 maps, ASO](../../results/structure/R_maps_T1_ASO.png)

**Equatorial profiles**

![profiles, ASO](../../results/structure/R_profiles_ASO.png)

## With CESM2's mixed-layer depth

*The same figures, with α computed for CESM2's own mixed layer instead of 50 m (files
`*_mld`). H(x) is the ensemble-mean mixed-layer depth (CMIP6 `mlotst`) at each grid point,
averaged over each 40-year window (all months), at its actual depth (no rescaling). H is
constant within a window and the fit is linear, so α_H(x) = α₅₀(x) × 50 m / H(x) exactly,
with no refit. R is unchanged; R_o = R + α_H changes with α. α is masked where H < 10 m
(about 50 coastal shelf-sea points, all west of 150°E, where H falls to ~1 m). Colour levels
are the same as above.*

![mixed-layer depth](../../results/structure/mld_maps.png)

*Mixed-layer depth in the 2010 window (left; contours at 20, 40, 60 m), and its change
2010 → 2080 per K of tropical warming (right). Niño 3 is shallower than 50 m and shoals:
western half 41 → 33 m, eastern half 29 → 24 m (2010 → 2080).*

![Niño 3 change, local MLD](../../results/structure/R_nino3_change_mld.png)

*As the first figure, with the local mixed-layer depth (maps only: no RO fit uses this α).*

**T² term**

![T2 maps, ASO, local MLD](../../results/structure/R_maps_T2_ASO_mld.png)

**T term**

![T1 maps, ASO, local MLD](../../results/structure/R_maps_T1_ASO_mld.png)

**Equatorial profiles**

![profiles, ASO, local MLD](../../results/structure/R_profiles_ASO_mld.png)

**What changes (ASO, Niño 3 means, 2010 → 2080).** The split of R's change between −α and
R_o moves towards −α:

| Term | ΔR | Δ(−α), 50 m | ΔR_o, 50 m | Δ(−α), local H | ΔR_o, local H |
|---|---|---|---|---|---|
| T (yr⁻¹) | −1.29 | −0.49 | −0.80 | −0.93 | −0.35 |
| T² (yr⁻¹σ⁻¹) | −0.24 | −0.08 | −0.18 | −0.24 | −0.01 |

*Δ: the 2080 window minus the 2010 window, ASO mean of the Niño 3 (5°S–5°N, 210–270°E)
area mean. ΔR = Δ(−α) + ΔR_o, up to rounding.*

- With the local depth, −α's T² term carries almost all of R's T² drop in Niño 3, because
  the eastern Pacific mixed layer is shallow (about 25–40 m) and shoals, which strengthens α
  there.
- R_o's T² term in Niño 3 then barely changes on average (0.31 → 0.30), but it is
  redistributed: it falls in the western half (0.30 → 0.14) and rises in the eastern half
  (0.32 → 0.47). This differs from the 50 m version, where it weakens across the whole box.
