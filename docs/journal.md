# Research journal: RO-change-over-time

How the research proceeded, newest entry first: progress by question, decisions and
infrastructure changes. Drafted with the `research-journal` skill (`~/claude-config`).
Dates in Hawaii time (HST). Figures are copies in `journal_figs/`, as they were on the entry's
date. Issues: [ktcarr/RO-change-over-time](https://github.com/ktcarr/RO-change-over-time/issues).

## Dec 2, 2026 (in progress)

**Progress**
- **Cloud feedback** ([#3](https://github.com/ktcarr/RO-change-over-time/issues/3)): plotted
  the low, mid and high cloud response to the Niño 3 SST anomaly over time. The coefficients
  don't really follow the patterns in the cloud climatology or in α (the cloud part of the
  shortwave feedback); not sure why.
  <img src="journal_figs/2026-12-02_cloud_response_over_time_coefs.png" width="100%">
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
  <img src="journal_figs/2026-12-02_high_first_k_change.png" width="100%">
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
