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
Fluxes $Q$ are in W m$^{-2}$, positive into the ocean. In each window and calendar month,
pooling members and years, a flux is converted to the warming rate of a mixed layer of depth
$H = 50$ m and fitted on $T_3$ with a cubic (`src.ro.fit_alpha`):
$$
    \frac{Q}{\rho c_p H} = -\alpha(T_3)\,T_3, \qquad \alpha(T_3) = \alpha_1 + \alpha_2 T_3 + \alpha_3 T_3^2,
$$
so positive $\alpha$ damps $T_3$. $\alpha_1$ (yr$^{-1}$) is the feedback on small anomalies;
$\alpha_2$ (K$^{-1}$ yr$^{-1}$) is the asymmetry: $\alpha(+T) - \alpha(-T) = 2\alpha_2 T$, so
$\alpha_2 > 0$ means warm anomalies are damped more than cold ones. (The fit is done on
$T_3/T_\text{scale}$, with $T_\text{scale}$ the standard deviation of $T_3$, and the
coefficients are converted back to per kelvin.)

### Clear-sky and cloud parts
With $Q_\text{sw}$ the all-sky net surface shortwave (`fsns`) and $Q_\text{sw*}$ the clear-sky
one (`fsnsc`), the cloud effect is $Q_\text{cre} = Q_\text{sw} - Q_\text{sw*}$ (negative: clouds
block sunlight). The least-squares fit is linear in $Q$, so
$$
    \alpha_\text{sw} = \alpha_\text{sw*} + \alpha_\text{cre}
$$
exactly, for each coefficient. The clear-sky part is small ($\alpha_1 \approx 0.15$ yr$^{-1}$,
$\alpha_2 \approx 0$) and nearly constant, so the changes in $\alpha_\text{sw}$ over time come
almost entirely from $\alpha_\text{cre}$ (but $\alpha_\text{cre} \neq \alpha_\text{sw}$: the
clear-sky offset is comparable to $\alpha_\text{cre}$'s own size).

### Split by cloud level
**Step 1: regression on the cloud fractions.** In each window and calendar month, pooling
members and years:
$$
    Q_\text{cre} = \sum_{i \in \{\text{lo, mid*, hi}\}} k_i\, C_i + r,
$$
where $C_i$ is the cloud fraction anomaly (%) within level $i$'s pressure band (CAM's `CLDLOW`,
`CLDMED`, `CLDHGH`; they can overlap vertically, so they don't add up to the total cover),
$k_i$ (W m$^{-2}$ %$^{-1}$, negative) is the shortwave effect of a % of level-$i$ cloud with the
other two held fixed, and $r$ is the residual (the three fractions explain 94-96% of the
variance).

Mid and high cloud move together (correlation 0.75-0.8: one deep convective cloud fills both
bands), so mid cloud enters with its high-cloud part removed:
$$
    C_\text{mid*} = C_\text{mid} - b\, C_\text{hi},
$$
with $b$ the slope of $C_\text{mid}$ on $C_\text{hi}$ (same windows and months, no intercept).
This only moves credit from mid to high cloud: $k_\text{hi} \to k_\text{hi} + b\,k_\text{mid}$,
while $k_\text{lo}$, $k_\text{mid}$, the fit, $r$ and $R^2$ are unchanged.

**Step 2: fit each part on $T_3$.** Each series $k_i C_i$ (and $r$) is a flux; it is converted
and fitted on $T_3$ exactly as above, giving $\alpha_i$. Since the fit is linear in the flux
and the parts add up to $Q_\text{cre}$,
$$
    \alpha_\text{cre} = \alpha_\text{lo} + \alpha_\text{mid*} + \alpha_\text{hi} + \alpha_r
$$
exactly, for each coefficient (checked to $10^{-14}$).

**Equivalent two-fit form.** $k_i$ is constant within a window and calendar month, so the fit
of $k_i C_i$ is $k_i$ times the fit of $C_i$. With the cloud response fitted the same way
(sign kept), $C_i = c_{i,1} T_3 + c_{i,2} T_3^2 + c_{i,3} T_3^3$ (% K$^{-n}$),
$$
    \alpha_{i,n} = -\frac{k_i\, c_{i,n}}{\rho c_p H}, \qquad n = 1, 2, 3.
$$
E.g. low cloud: $k < 0$ and $c_1 < 0$ (it thins over warm water), so $\alpha_{\text{lo},1} < 0$:
it amplifies.

**$k$ fixed.** Holding $k_i$ at its 1870 value while $c_i$ changes separates the two causes of a
change in $\alpha_i$: the gap between $\alpha_i$ and its fixed-$k$ version is
$-\left(k_i(t) - k_i(1870)\right) c_{i,n}(t) / (\rho c_p H)$.

### If $k$ depends on $T$
Not done yet. If $k_i(T) = k_i^0 + k_i' T$, then
$$
    k_i(T)\, C_i = k_i^0 c_{i,1} T + \left(k_i^0 c_{i,2} + k_i' c_{i,1}\right) T^2 + \dots,
$$
so the two-fit form breaks down: a % of cloud that blocks a different amount of sunlight over
warm than over cold water adds $k_i' c_{i,1}$ to the asymmetry. With $k$ fitted as a constant,
this part ends up in $r$ (whose $\alpha_2$ rises to about +0.035 K$^{-1}$ yr$^{-1}$ by 2080,
annual mean). Fitting the product series still works if $k_i(T)$ is known. Possible tests:
interaction terms in step 1, $Q_\text{cre} = \sum_i (k_i^0 + k_i' T)\,C_i + r$, then fit each
$(k_i^0 + k_i' T)\,C_i$ on $T_3$ and check whether $\alpha_{r,2}$ shrinks; or, more simply,
regress separately on warm ($T_3 > 0$) and cold ($T_3 < 0$) months and compare the $k$'s.
