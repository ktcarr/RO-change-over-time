# Notes

## To-dos
### RO validation
- check that RO can reproduce statistics from MPI

### MPI validation
- compute $T$ and $h$ in ORAS5
- plot $SST$ variance in MPI

### Core RO
- modify code so that $\epsilon$ parameter is fixed when fitting

## Questions
- How to generate RO ensemble? E.g.
    - Take mean parameters?
    - For each RO, draw parameters from distribution? For now we fit a different RO model to each MPI ensemble member (so we have an RO ensemble with equal number of members to MPI). To increase RO ensemble size could (i) randomly draw RO member from ensemble or (ii) estimate covariance of parameters, then randomly draw set of parameters.


## Math

### Removing seasonal dependence of $\epsilon$
$$
\begin{aligned}
    J &= \sum_{k,n}\left(Y_{kn} - \sum_j A_{kj}X_{jn}\right)^2\\
    \frac{\partial J}{\partial A_{k'j'}} &= \sum_{k,n}2\left(Y_{kn} - \sum_j A_{kj}X_{jn}\right)\left(- \delta(k=k') \cdot X_{j'n}\right)\\
    &= -2\sum_{n}\left(Y_{k'n} - \sum_j A_{k'j}X_{jn}\right)X_{j'n}\\
    &= -2\sum_n Y_{k'n} X_{j'n} + 2\sum_j A_{k'j} \sum_n X_{jn} X_{j'n}\\
    &= -2\left<y_{k'}, x_{j'}\right> + 2\sum_j A_{k'j} \left<x_j, x_{j'}\right>\\
    \implies \frac{\partial J}{\partial A_{k'}} &= -2\left<y_{k'}, \mathbf{x}\right> + 2\sum_j A_{k'j} \left<x_j, \mathbf{x}\right>\\
    &= -2\left<y_{k'}, \mathbf{x}\right> + 2 A_{k'} \left<\mathbf{x},\mathbf{x}\right>
\end{aligned}
$$
Next, suppose $A_{k', \ell'}\equiv 0$. Then for $j'\neq\ell'$ we have:
$$
\begin{aligned}
    \frac{\partial J}{\partial A_{k' j'}} &= -2\sum_n Y_{k'n} X_{j'n} + 2\sum_{j\neq \ell} A_{k'j} \sum_n X_{jn} X_{j'n}\\
    &= -2\left<y_{k'}, x_{j'}\right> + 2 \sum_{j\neq \ell'} A_{k'j}\left< x_j, x_{j'}\right>
\end{aligned}
$$
Then we have:
$$
    \frac{\partial J}{\partial \tilde{A}_{k'}} = -2\left<y_{k'}, \tilde{\mathbf{x}}\right> + 2 \tilde{A}_{k'}\left<\tilde{\mathbf{x}}, \tilde{\mathbf{x}}\right>
$$

### Computing variance from EOFs
Let $X$ be the EOF-reconstructed data, $X=USV^T$. Then the outer product of the data is:
$$
    \text{diag}\left(X X^T\right) = \text{diag}\left(U S^2 U^T\right)
$$
This is equal to the covariance if the data is centered. If not, then:
$$
\begin{aligned}
    X &= \bar{X} + X' = U S V^T = U S \left(\bar{V} + V'\right)^T\\
    \bar{X} &= U S \bar{V}^T\\
    X' &= U S \left(V'\right)^T\\
    \implies \text{var}(X) = \text{diag}\left(X'X'^T\right) &= \text{diag}\Big(U S \left(V'^T V'\right) S U^T\Big)
\end{aligned}
$$

## Diagnosing CRE
How the cloud radiative effect (CRE) part of ENSO's shortwave feedback is split by cloud level in
CESM2 (issue #3; scripts in `scripts/cesm2/explore/cloud_feedback/`, results in
`results/cloud_feedback/cloud_feedback.md`).

### Feedback coefficients
All quantities are Niño 3 averages (5°S-5°N, 150°W-90°W) and anomalies: the ensemble mean is
removed, then each 40-year window's mean for each calendar month (over members and years).
Fluxes $Q$ are in $\mathrm{W\,m^{-2}}$, positive into the ocean. In each window and calendar month,
pooling members and years, a flux is converted to the warming rate of a mixed layer of depth
$H = 50$ m and fitted on $T$ with a cubic (`src.ro.fit_alpha`):
$$
    \frac{Q}{\rho c_p H} \approx -\alpha(T)\,T, \qquad \alpha(T) = \alpha_1 + \alpha_2 T + \alpha_3 T^2,
$$
so positive $\alpha$ damps $T$. $\alpha_1$ ($\mathrm{yr}^{-1}$) is the feedback on small anomalies;
$\alpha_2$ ($\mathrm{K^{-1}\,yr^{-1}}$) is the asymmetry: $\alpha(+T) - \alpha(-T) = 2\alpha_2 T$, so
$\alpha_2 > 0$ means warm anomalies are damped more than cold ones. (The fit is done on
$T/T_\text{scale}$, with $T_\text{scale}$ the standard deviation of $T$, and the
coefficients are converted back to per kelvin.)

### Diagnosing the cloud radiative effect (CRE)
With $Q_\text{sw}$ the all-sky net surface shortwave (`fsns`) and $Q_\text{sw,cs}$ the clear-sky
one (`fsnsc`), the CRE is:
$$ 
Q^* = Q_\text{sw} - Q_\text{sw,cs}.
$$
Clouds reduce incoming shortwave radiation, so generally the total $Q_{\text{sw}}\leq Q_{\text{sw,cs}}$ and  total $Q^*\leq 0$.

We can define the CRE component of the shortwave feedback $\alpha_{\text{sw}}$ as:
$$
    \frac{Q^*}{\rho c_p H} \approx -\alpha^*(T)\,T,
$$
where:
$$
    \alpha_\text{sw} = \alpha_\text{sw,cs} + \alpha^*.
$$

The clear-sky part is not negligible $\Big(|\alpha_{\text{sw,cs}}|\approx\frac{1}{3}|\alpha^*|\Big)$, but it is approximately linear and its changes over time are small compared to those of $\alpha_\text{sw}$.

### CRE contributions from low, mid and high clouds
Next, we partition the CRE contribution from clouds at different levels as:
$$
    Q^* = Q^*_{\text{lo}} + Q^*_{\text{mid}^\perp} + Q^*_{\text{hi}} + r,
$$
where:
$$
    Q^*_{i} = -k_i\, C_i.
$$
Here $C_i$ is the cloud fraction anomaly at the given $\text{level}^\dagger$ and $k_i$ represents the efficiency of the clouds at level $i$ in generating CRE, estimated via regression to minimize the residual $r$. $k_i$ is constant within each 40-year window and calendar month, but refitted for each, so it can change over time and through the year. The negative sign is used to ensure that $k_i$ is positive: as cloud fraction increases, incoming shortwave radiation and $Q^*$ decrease. So a larger $k_i$ means that clouds in the given layer are more efficient at reducing incoming radiation.

### Estimating CRE feedbacks
Following the conventions above, we define the shortwave CRE feedback for clouds at each level as:
$$
    \frac{Q_i^*}{\rho c_p H} \approx -\alpha_i^*(T)\,T.
$$
There are two options for estimating $\alpha_i^*$:  
**Direct**  
Estimate $\alpha_i^*$ directly with a least squares fit between $Q_i^*$ and $T$. Note that an analogous regression on $r$ yields a residual CRE feedback, $\alpha_r^*$, which isn't attributed to clouds at any of the levels. Since the fit is linear in the flux, the parts add up exactly:
$$
    \alpha^* = \alpha^*_{\text{lo}} + \alpha^*_{\text{mid}^\perp} + \alpha^*_{\text{hi}} + \alpha^*_r.
$$

**Indirect**  
Alternatively, write the cloud fraction at level $i$ as a function of $T$:
$$
    C_i \approx \beta_i(T)\,T,
$$
such that the contribution of CRE from the $i^{th}$ level is:
$$
    Q_i^* \approx -k_i\,\beta_i(T)\,T.
$$
Then we can compute the total CRE feedback from level $i$ diagnostically as:
$$
    \alpha_i^*(T) = \frac{k_i\,\beta_i(T)}{\rho c_p H}.
$$
Since $k_i$ is constant within each window and calendar month, and $\beta_i$ is fitted with the same cubic on the same sample, this gives exactly the direct route's $\alpha_i^*$. The residual has no $k$ or $\beta$, so $\alpha_r^*$ comes only from the direct route (which the code uses).

### Some intuition
- $k_i$ acts like an efficiency of clouds in generating shortwave anomalies at the surface (units are $\mathrm{W~m}^{-2}~\%^{-1}$; in words: shortwave anomaly per percentage point of cloud coverage). This is positive for all cloud levels. A larger $k$ means a given cloud fraction generates a larger shortwave anomaly. *A cautionary note*: it describes the regression, not a single cloud's physics (e.g., from Claude: $k$ can change with cloud thickness, with overlap (e.g. low cloud under high cloud), or with insolation).

- $\beta_i(T)$ is the response of clouds to SST anomaly. This is typically positive for high clouds (warming leads to deep convection) and negative for low clouds (warming thins low cloud coverage).

### Notes
$^\dagger C_{\text{lo}}$, $C_{\text{mid}}$, and $C_{\text{hi}}$ are diagnosed as CAM's `CLDLOW`, `CLDMED`, and `CLDHGH`. Because there is a strong correlation between high and mid cloud fractions (0.75-0.8); we remove the linearly covarying part from mid-level clouds prior to estimating $k_i$. I.e., rather than $C_\text{mid}$, we use $C_{\text{mid}^\perp}$, defined as:
$$
    C_{\text{mid}^\perp} = C_\text{mid} - b\, C_\text{hi},
$$
with $b$ the slope of $C_\text{mid}$ on $C_\text{hi}$. This only moves credit from mid to high cloud: $k_\text{hi} \to k_\text{hi} + b\,k_\text{mid}$, while $k_\text{lo}$, $k_\text{mid}$, the fit, $r$ and $R^2$ are unchanged. The physical reasoning is that a deep convective cloud fills both the mid and high bands, but we credit it to high cloud, since its high top is what marks it as deep. The regression can't tell the two bands apart, so this is a choice of attribution.

