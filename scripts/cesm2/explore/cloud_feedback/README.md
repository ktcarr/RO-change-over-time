# Cloud feedback analysis (issue #3)

How the low, mid and high cloud response changes ENSO's shortwave feedback in CESM2.
Run from `scripts/cesm2` (`MPLBACKEND=Agg ../../envs/bin/python explore/cloud_feedback/<script>.py`);
figures go to `SAVE_FP/cloud_feedback/figs/` (PDF and PNG); `SAVE_FP/cloud_feedback/cloud_feedback.md` collects them with captions.

- `cloud_climatology.py`: change in the forced cloud fraction climatology (Jun–Dec, 5°S–5°N) over the RO windows, with the change in the zonal SST gradient.
- `sw_clearsky_cloud.py`: the shortwave feedback α_SW over Niño 3 split into clear-sky and cloud parts, for warm, neutral and cold anomalies over time, and its linear and quadratic coefficients by calendar month.
- `cloud_response.py`: Jun–Dec linear and quadratic coefficients over time of α_cloud and each level's part of it (change since 1870), one figure per level (low, mid* = mid cloud minus its high-cloud part, high) with its part of α_cloud, k and cloud fraction response β, and α, k and β by calendar month (1870, 2010, 2080).
- `cloud_scatter.py`: total low, mid and high cloud fraction over Niño 3 against T (December, 1870/2010/2080), with a cubic fit per panel (slide 23 of the Jul 16 group meeting), plus Mid* (mid cloud minus the part that follows high cloud).
- `cloud_response_profiles.py`: the linear and quadratic coefficients of the low, mid* and high cloud response to the Niño 3 T at each longitude along the equator (Jun–Dec, 1870/2010/2080), mid cloud against two versions of mid* (b fitted locally or over Niño 3), and the response on warm, neutral and cold anomalies next to α_cloud (2010).
- `swcre_regression.py`: the cloud shortwave effect over Niño 3 regressed on the low, mid and high cloud fractions in each window and calendar month, with diagnostics (R², collinearity, agreement between the two halves of the ensemble).
- `swcre_reconstruction.py`: the cloud shortwave effect against its reconstruction from the three cloud fractions (low + mid* + high), and the residual binned by the reconstruction and by T, to check for biases beyond R².
- `alpha_cloud_decomposition.py`: α_cloud split into the contributions of low, mid* (mid cloud minus its high-cloud part) and high cloud and a residual (using the regression's k), as changes since 1870 (total, reconstruction and residual; then each level) and by calendar month, also with k held at 1870.
- `alpha_cloud_decomposition_high_first.py`: why the decomposition uses Mid* (mid cloud minus its high-cloud part): k with it (change since 1870, and by calendar month), and the slope of mid on high cloud (over time and by calendar month); checks that only the credit between mid and high cloud changes.
- `mid_low_removed.py`: α_cloud's parts with mid** (mid cloud minus its high- and low-cloud parts, by multiple regression) against mid*, as changes since 1870 (Jun–Dec), with the slopes and mid cloud's response.
- `mid_high_scatter.py`: total mid against high cloud fraction over Niño 3 (December and Jun–Dec; 1870/2010/2080), colored by T, with binned means and the linear removal Mid* assumes.
- `mid_nonlinear_removed.py`: α_cloud's parts with a polynomial in high cloud (degree 1 = mid*, 2, 3) removed from mid cloud and credited to high cloud, as changes since 1870 (Jun–Dec), with mid cloud's own response and the fitted polynomial.
- `alpha_cloud_nonlinear_k.py`: α_cloud split with mid cloud dropped and a nonlinear k (quadratic in low and high cloud plus their product), against the linear split with mid*; parts' changes since 1870 (Jun–Dec), R², and Q* against each model's reconstruction.
- `alpha_cloud_overlap.py`: α_cloud split with a random-overlap model of cloud shading (F_SW = F_SW,clear Π(1 − aᵢCᵢ), total fractions, aᵢ fitted by bounded least squares in each window and month, on the totals or on the variability only, with and without mid cloud): aᵢ, R², effective k against the linear k, the parts’ changes since 1870 (Jun–Dec), and Q* against each model’s reconstruction.
