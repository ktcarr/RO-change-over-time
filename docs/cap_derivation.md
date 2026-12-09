# Warm and cold caps from the mixed-layer heat budget

Draft derivation (Dec 9, 2026; issue #14) of where "caps" on eastern equatorial SST enter the
mixed-layer heat budget, and so the RO. This is my own reconstruction, not taken from Tuckman & Yang's
equations; check each step.

## 1. Setup

Mixed layer of fixed depth $H_m$ in the cold tongue, temperature $T = \bar T + T'$. The water
entrained at its base has temperature $T_e = \bar T_e + T_e'$. The upwelling at the base is
$w = \bar w + w'$, positive upward. The upwelling term of the mixed layer's heat budget is
(derived in section 1a), with $\mathcal H$ the Heaviside function:

$$
\begin{aligned}
H_m\,U \equiv -\mathcal{H}(w)\,w\,(T - T_e).
\end{aligned}
\tag{1}
$$

Notation: $\Delta \bar T \equiv \bar T - \bar T_e > 0$ is the mean temperature difference across the
base of the mixed layer, a measure of the stratification.

Assumptions (all can be relaxed later):
- $\bar w > 0$ (mean upwelling).
- Linear wind and Ekman response: $w' = -\mu T'$ with $\mu > 0$. A warm anomaly brings westerly wind
  anomalies, which weaken upwelling.
- Other processes are left out: zonal and meridional advection, and changes in the mixed-layer depth.

## 1a. Where (1) comes from: integrating over the mixed layer

Start from the depth-dependent budget in flux form, using continuity
$\nabla_h\cdot\mathbf u + \partial w/\partial z = 0$ (horizontal velocity $\mathbf u$, vertical
velocity $w$, $z$ up, surface at $z = 0$):

$$
\begin{aligned}
\frac{\partial T}{\partial t} + \nabla_h\cdot(\mathbf u\,T) + \frac{\partial (wT)}{\partial z}
= \frac{\partial}{\partial z}\Big(\kappa\frac{\partial T}{\partial z}\Big).
\end{aligned}
\tag{1a}
$$

Assume the mixed layer, $-H_m < z < 0$, is well mixed: $T(z) = T$ there. Its base is a thin
entrainment zone, where the temperature jumps from $T$ to the temperature of the water below. Write
$w \equiv w(-H_m)$ for the vertical velocity at the base ($w(0) = 0$ at the surface).

**Where to stop the integral.** Following Frankignoul (1985), integrate (1a) from the surface down
to *just below* the entrainment zone, $z = -H_m^-$. Define $T_b \equiv T(-H_m^-)$, the temperature
just below the jump. It is **not** the mixed-layer temperature $T$: the jump lies inside the
range of integration. The zone is thin, so the tendency and horizontal-flux integrals over it are
negligible. The vertical flux at the lower limit is evaluated below the jump. Mixing stops below
the entrainment zone, so the turbulent flux there is taken as zero.

Term by term:
- Tendency: $H_m\,\partial T/\partial t$.
- Vertical flux: $\big[wT\big]_{-H_m^-}^{0} = 0 - w\,T_b$.
- Horizontal flux: see below.
- Right-hand side: the surface heat flux; the turbulent flux at the lower limit is zero.

*Why not stop just above the jump?* You could. At $z = -H_m^+$ the temperature is $T$, so the
vertical flux there is $-wT$. That cancels the $+wT$ from the horizontal divergence (below), and
advection gives no net heating. The heating then appears instead as the **turbulent** flux at
$-H_m^+$: inside the thin zone, the arriving water is mixed up into the layer. The total
(advective plus turbulent) flux is continuous through the zone, so both choices give the same
answer. They differ only in whether the heat exchange is booked as advection (limit below the jump)
or as turbulent mixing (limit above it). Stopping below the jump is the convenient choice: there
the turbulent flux vanishes, and the advected temperature is known.

**The thin-zone limit: why $T$ can be treated as uniform even though the integral crosses the jump.**
Frankignoul (1985, p. 361, following Niiler & Kraus 1977) assumes "that the entrainment zone is
thin enough to be modeled as a discontinuity". Give the zone a thickness $\delta$, from
$-H_m - \delta$ to $-H_m$, and let $\delta \to 0$. (He states the assumption; this argument is
mine.)
- *Bounded integrands vanish over the zone.* $\partial T/\partial t$, $\nabla_h\cdot(\mathbf u T)$
  and $T\,\partial w/\partial z$ stay finite inside the zone: $T$ is finite, and $w$ is continuous
  across it, so $\partial w/\partial z$ and $\nabla_h\cdot\mathbf u$ are finite. Their integrals over
  the zone are $O(\delta)$ and vanish. This is what allows $T$ to be taken outside these integrals,
  e.g. $\int T\,\nabla_h\cdot\mathbf u\,dz = T\int\nabla_h\cdot\mathbf u\,dz = T\,w$, even though the
  range of integration includes the zone.
- *Flux divergences do not.* $w$ is continuous but $T$ jumps by $T - T_b$, so the advective flux
  $wT$ jumps by $w(T - T_b)$ across the zone. Its derivative $\partial(wT)/\partial z$ is about
  $w(T - T_b)/\delta$ inside the zone: a delta function as $\delta \to 0$. Its integral over the
  zone stays $w(T - T_b)$ however thin the zone is. So this term, and the turbulent flux divergence,
  are integrated exactly, as fluxes at the two ends. It is the only place where the choice of
  lower limit matters.

Why the two cases differ. If $|f| \le M$ inside the zone, with $M$ independent of $\delta$, then
$\big|\int_{\text{zone}} f\,dz\big| \le M\delta \to 0$. For a $z$-derivative, the fundamental theorem
of calculus fixes the integral instead:

$$
\begin{aligned}
\int_{\text{zone}} \frac{\partial (wT)}{\partial z}\,dz = (wT)_{\text{top}} - (wT)_{\text{bottom}} = w\,(T - T_b),
\end{aligned}
$$

whatever $\delta$ is. A fixed integral over a shrinking interval means the integrand must grow like
$1/\delta$. For example, if $T$ ramps linearly from $T_b$ to $T$ across the zone:

| $\delta$ | $\partial(wT)/\partial z$ inside the zone | Integral over the zone |
|---|---|---|
| 1 m | $w(T - T_b)/(1\ \text{m})$ | $w(T - T_b)$ |
| 0.1 m | 10 times larger | $w(T - T_b)$ |
| $\to 0$ | $\to\infty$ (a delta function) | $w(T - T_b)$ |

**The criterion:** an integral over the zone survives the limit when its integrand contains a
derivative taken *across the jump*. This is true of $z$-derivatives of anything that jumps (the
advective flux $wT$, the turbulent flux), and of $t$- or $x$-derivatives when the jump moves. The
distinction is not "flux or not flux". For example, if the base deepens, a fixed depth inside the
zone sees the jump pass in a time of about $\delta/(\partial h/\partial t)$. So there
$\partial T/\partial t \sim (T - T_b)(\partial h/\partial t)/\delta$, and its integral over the zone
leaves $(T - T_b)\,\partial h/\partial t$: Frankignoul's deepening term (next bullet).
- *Moving or sloping base.* If the jump's depth $h$ varies in time or space, the integrals of
  $\partial T/\partial t$ and $\nabla_h\cdot(\mathbf u T)$ across it (Leibniz rule) leave terms
  proportional to the jump. These are the $\partial h/\partial t$ and $\mathbf v_+\cdot\nabla h$
  parts of Frankignoul's $w_e$ (below). With a fixed, flat base they are zero.
- *Caveat for the cold tongue.* The picture fits a sharp seasonal thermocline. In the eastern
  equatorial Pacific the mixed layer sits on a thick thermocline, sheared by the Equatorial
  Undercurrent, and the temperature falls gradually below it. Then "the temperature just below the
  jump" depends on the depth chosen for $T_e$. Zebiak–Cane take $T_{sub}$ at a fixed depth and
  blend it with $T$ through $\gamma$. For CESM2, $\Delta\bar T$ (and so $D_-$ and the Ekman
  feedback's strength) should be computed for several depths of $T_e$, to check the sensitivity.

The horizontal flux, with $\mathbf u_m$ the layer-mean velocity (and $T$ uniform in the layer):

$$
\begin{aligned}
\int_{-H_m}^{0} \nabla_h\cdot(\mathbf u\,T)\,dz
&= H_m\,\mathbf u_m\cdot\nabla_h T \;+\; T\int_{-H_m}^{0}\nabla_h\cdot\mathbf u\,dz.
\end{aligned}
$$

By continuity, the divergence integral is set by the vertical velocity at the base:

$$
\begin{aligned}
\int_{-H_m}^{0}\nabla_h\cdot\mathbf u\,dz
= -\int_{-H_m}^{0}\frac{\partial w}{\partial z}\,dz
= -\big[w(0) - w(-H_m)\big]
= +w.
\end{aligned}
$$

So the horizontal flux contributes $H_m\,\mathbf u_m\cdot\nabla_h T + w\,T$.

The two $w$ pieces combine:

$$
\begin{aligned}
H_m\frac{\partial T}{\partial t} = -H_m\,\mathbf u_m\cdot\nabla_h T \;-\; w\,(T - T_b) \;+\; \frac{Q}{\rho c_p} + \dots
\end{aligned}
\tag{1b}
$$

The physics: upwelling ($w > 0$) makes the layer's horizontal flow diverge. Water of temperature
$T$ leaves sideways and is replaced by water from below the jump, at temperature $T_b$. The term $w(T - T_b)$
is the heat lost in that exchange. Neither the vertical flux nor the horizontal divergence gives it
alone; it is their sum.

What water sits just below the jump depends on the direction of flow (upwind):
- $w > 0$: water rising from below, the subsurface water: $T_b = T_e$. The term is $-w(T - T_e)$.
- $w < 0$: the flow carries mixed-layer water down through the base. The water just below the
  jump is then detrained mixed-layer water, so $T_b = T$ and the term is $0$. Downwelling leaves
  mixed-layer water behind and changes nothing inside. (With a base at a fixed depth, sustained
  downwelling would push the jump down. Holding it at $-H_m$ is part of the parameterization:
  Kraus & Turner 1967, as used by Frankignoul.)

Together, $-\mathcal H(w)\,w\,(T - T_e)$, which is (1). Zebiak & Cane (1987) use this form, with
$\mathcal H(w)\,w$ written $M(w)$. They also let $T_e$ mix subsurface and mixed-layer water,
$T_e = \gamma T_{sub} + (1 - \gamma)T$, so that $T - T_e = \gamma(T - T_{sub})$. (Check: written
from memory.)

**Comparison with Frankignoul (1985, Rev. Geophys., §2.1, eqs. 2–4).** He derives the same term
in the same way: flux form, integration to just below the mixed layer, a uniform layer with a jump
at its base. His eq. 2 is

$$
\begin{aligned}
h\frac{\partial T}{\partial t} + h\,\mathbf v\cdot\nabla T + (T - T_+)\,w_e - \kappa h\nabla^2 T +
\frac{Q - Q_+}{\rho C_p} = 0,
\end{aligned}
$$

with $T_+$ the temperature just below the entrainment zone (our $T_e$), $Q$ the heat flux at the
surface (positive upward), and $Q_+$ the heat flux at the base (which he then neglects). His
entrainment velocity is (eqs. 3–4)

$$
\begin{aligned}
w_e = \Lambda\Big(\frac{\partial h}{\partial t} + \nabla\cdot(h\mathbf v)\Big)
= \Lambda\Big(\frac{\partial h}{\partial t} + w_+ + \mathbf v_+\cdot\nabla h\Big),
\qquad \Lambda = \begin{cases}1 & \text{if the bracket} > 0\\ 0 & \text{otherwise.}\end{cases}
\end{aligned}
$$

So (1) is his eq. 2 with a fixed, flat base ($\partial h/\partial t = 0$, $\nabla h = 0$). Then
$w_e = \mathcal H(w)\,w$ and $\Lambda$ is our $\mathcal H$. In general, $w_e$ is the velocity
of water crossing the base *relative to the moving base*. It includes entrainment by deepening of
the mixed layer ($\partial h/\partial t$) and flow along a sloping base ($\mathbf v_+\cdot\nabla h$),
not only the vertical velocity $w_+$. With a fixed $H_m$, deepening does not appear in our $w'$. He
has no entrainment-mixing factor: his $T_+$ is simply the water below, i.e. $\gamma = 1$ in ZC's form.

The familiar advective form $-w\,\partial T/\partial z$ is the same term. Its vertical gradient is
taken across the base, $\partial T/\partial z \approx (T - T_e)/H_m$. So there is no separate depth
average to do for the Ekman feedback: both feedbacks come from linearizing this one integrated
term (section 2).

**Which terms count as thermocline feedback and which as Ekman feedback.** Linearizing the product
$w\,(T - T_e)$ gives four terms (section 2). The usual naming (the Bjerknes-stability framework,
Jin et al. 2006) goes by which factor carries the anomaly:

| Term in $-H_m U'$ | Factor that is anomalous | Name |
|---|---|---|
| $\bar w\,T'$ | surface part of the gradient | mean-upwelling (dynamical) damping |
| $-\bar w\,T_e'$ | subsurface part of the gradient, with $T_e'$ set by $h'$ | thermocline feedback |
| $w'\,\Delta\bar T$ | upwelling, acting on the mean stratification | Ekman feedback |
| $w'\,(T' - T_e')$ | both | nonlinear dynamical heating (An & Jin 2004); not in the linear framework |

The split is a convention for the terms of one product, not a split between separate physical
processes:
- With ZC's mixing, $T_e'$ contains $(1-\gamma)T'$. So part of what looks like thermocline
  feedback is really damping by $T'$ itself.
- The nonlinear term mixes both routes. Its $w'T'$ part goes with Ekman (section 3), its $w'T_e'$
  part with both (a $Th$ term).

(I have not checked how An et al. 1999 handle the thermocline term over the mixed layer. If their
gradient is taken inside the layer rather than across its base, the bookkeeping differs from (1b).)

## 2. Linear and nonlinear upwelling terms

While $w > 0$, the anomaly of (1) is (the mean of the product term, a constant, is dropped):

$$
\begin{aligned}
H_m\,U' &= -\Big[(\bar w + w')(\Delta\bar T + T' - T_e') - \bar w\,\Delta\bar T\Big] \\
   &= \underbrace{-\,\bar w\,T'}_{\text{mean-upwelling damping}}
      \;\underbrace{+\,\bar w\,T_e'}_{\text{thermocline feedback}}
      \;\underbrace{-\,w'\,\Delta\bar T}_{\text{Ekman feedback}}
      \;\underbrace{-\,w'\,(T' - T_e')}_{\text{nonlinear}}.
\end{aligned}
\tag{2}
$$

- The thermocline feedback is Zebiak–Cane's route to caps: $T_e'$ depends nonlinearly on the
  thermocline depth (section 5).
- The Ekman and nonlinear terms are the route that Tuckman & Yang emphasize (sections 3 and 4).

## 3. Ekman route: the terms of (2) that act through $w'$

Of the four terms in (2), two act through the upwelling anomaly $w'$: the Ekman feedback
$-w'\Delta\bar T$ and the nonlinear term $-w'(T' - T_e')$. The thermocline feedback acts through
$T_e'$. To look at the Ekman route on its own, set $T_e' = 0$. This means the entrained water's
temperature is held at its mean (no thermocline-depth anomalies), so the upwelling term depends on
$T'$ only through $w'$ and through $T'$ itself. With $T_e' = 0$ and $w' = -\mu T'$, the terms of (2)
are:

$$
\begin{aligned}
H_m\,U' &= \underbrace{-\,\bar w\,T'}_{\text{mean-upwelling damping}}
      \;\underbrace{+\,\mu\Delta\bar T\,T'}_{\text{Ekman feedback}}
      \;\underbrace{+\,\mu\,T'^2}_{\text{nonlinear}} \\
   &= (\mu\Delta\bar T - \bar w)\,T' + \mu\,T'^2
\qquad (\text{valid while } w = \bar w - \mu T' > 0).
\end{aligned}
\tag{3}
$$

The Ekman feedback on its own is linear in $T'$, so it cannot make a cap. The cap comes from the
nonlinear term $\mu T'^2$: it is the same upwelling anomaly $w'$ acting on the anomalous
temperature difference $T'$ rather than on the mean one $\Delta\bar T$. To see where it saturates,
add back the mean term $H_m\bar U = -\bar w\Delta\bar T$. The total upwelling term then factors:

$$
\begin{aligned}
H_m\,U = H_m(\bar U + U') = -(\bar w - \mu T')(\Delta\bar T + T')
\quad \text{for } T' < T_*,
\qquad U = 0 \quad \text{for } T' \ge T_*,
\qquad T_* \equiv \frac{\bar w}{\mu}.
\end{aligned}
\tag{4}
$$

This is just (1), with total upwelling $w = \bar w - \mu T'$ and total temperature difference
$T - T_e = \Delta\bar T + T'$. Above $T_*$ the total upwelling would be negative, so the Heaviside
function sets $U = 0$. (3) holds only below $T_*$.

Below $T_*$, (4) is an upward-opening parabola in $T'$. It is negative (cooling) between its two
roots, which are the two caps:
- **Cold cap, at $T' = -\Delta\bar T$, i.e. $T = \bar T_e$.** Here the second factor of (4) is zero:
  the surface is as cold as the water upwelled into it, so more upwelling cannot cool it. The
  cooling is strongest at the vertex, $T'_v = -\tfrac{1}{2}(\Delta\bar T - T_*)$. Below $T'_v$ the
  slope of (4) changes sign: a colder surface is cooled *less*.
- **Warm cap, at $T' = T_*$.** Here the first factor of (4) is zero: the total upwelling
  $\bar w - \mu T'$ reaches zero. Above it the upwelling term stays at $0$, so it adds no further
  growth. This cap comes from the Heaviside function, not from a smooth polynomial.

Notes on (3):
- The linear coefficient grows with the stratification: $\partial/\partial\Delta\bar T = \mu$.
- The quadratic coefficient $\mu$ does **not** depend on $\Delta\bar T$.
- $\mu T'^2 \ge 0$ warms both phases. This is the nonlinear dynamical heating that favours
  El Niño (positive skewness; An & Jin 2004).

## 4. A toy T equation: where the anomaly stops growing

Add linear surface-flux damping $-\lambda T'$. Here $\lambda > 0$ plays the role of $\alpha$, and it
relaxes $T$ toward a radiative-equilibrium temperature $T_r$. The mean state then balances
heating against upwelling cooling:

$$
\begin{aligned}
0 = \lambda H_m (T_r - \bar T) - \bar w\,\Delta\bar T
\quad\Longrightarrow\quad
T_r - \bar T = \frac{\bar w\,\Delta\bar T}{\lambda H_m}.
\end{aligned}
\tag{5}
$$

The anomaly equation is $H_m\,dT'/dt = -\lambda H_m T' + H_m U'$, plus forcing.

**Below $T_*$** (from (3)):

$$
\begin{aligned}
H_m\frac{dT'}{dt} = (\mu\Delta\bar T - \bar w - \lambda H_m)\,T' + \mu\,T'^2
\quad\Longrightarrow\quad
R_1 = \frac{\mu\Delta\bar T - \bar w - \lambda H_m}{H_m},
\qquad R_2 = \frac{\mu}{H_m}.
\end{aligned}
\tag{6}
$$

If $R_1 > 0$ (the toy is unstable at small amplitude), growth stops on the cold side at

$$
\begin{aligned}
T' = -D_-,\qquad D_- = \frac{R_1}{R_2} = \Delta\bar T - \frac{\bar w + \lambda H_m}{\mu}.
\end{aligned}
\tag{7}
$$

This is the cap model's form $R_1 T'(1 + T'/D_-)$, with no warm cap in the smooth part. **Correction
to my earlier message: $D_-$ is not $\Delta\bar T$ itself.** It is smaller by $(\bar w + \lambda H_m)/\mu$.
But it widens one-for-one with the stratification: $\partial D_-/\partial \Delta\bar T = 1$ (with
$\mu$, $\bar w$ and $\lambda$ fixed).

**Above $T_*$** the upwelling term is $0$. So $H_m U' = H_m(U - \bar U) = +\bar w\Delta\bar T$ (the mean
upwelling cooling is lost), and

$$
\begin{aligned}
H_m\frac{dT'}{dt} = -\lambda H_m T' + \bar w\,\Delta\bar T
\quad\Longrightarrow\quad
D_+ = \frac{\bar w\,\Delta\bar T}{\lambda H_m} = T_r - \bar T \;\text{ (by (5))}.
\end{aligned}
\tag{8}
$$

So **the warm cap is the temperature the surface would reach with no upwelling**, which is
roughly the warm pool's temperature. It is set by the surface-flux damping $\lambda$, i.e. by
$\alpha$, not by the ocean. Consistency check: $D_+ > T_*$ requires $\mu\Delta\bar T > \lambda H_m$.
This holds whenever $R_1 > 0$ in (6).

How each cap moves with the mean state:

| Cap | Expression | Moves with |
|---|---|---|
| cold, $D_-$ | $\Delta\bar T - (\bar w + \lambda H_m)/\mu$ | stratification (one-for-one); weaker $\mu$, $\bar w$ or $\lambda$ |
| warm, $D_+$ | $T_r - \bar T = \bar w\Delta\bar T/(\lambda H_m)$ | stratification and mean upwelling; inversely with $\lambda$ |

If the surface warms before the subsurface, $\Delta\bar T$ grows and **both caps widen**. That
matches Tuckman & Yang's picture: El Niño maxima follow the surface, La Niña minima follow the
upwelled water. The same change also raises $R_1$, by $\mu\,\delta\Delta\bar T/H_m$.

## 5. Zebiak–Cane route: the thermocline feedback

In Zebiak & Cane (1987), the entrained temperature saturates with the eastern thermocline depth
anomaly $h_E'$. The generic form (check the exact ZC constants and their asymmetry) is

$$
\begin{aligned}
T_e' = f(h_E') = A_\pm\Big[\tanh\big(b_\pm(\bar h + h_E')\big) - \tanh\big(b_\pm \bar h\big)\Big],
\end{aligned}
\tag{9}
$$

with separate constants for $h_E' > 0$ and $h_E' < 0$. $T_e'$ is bounded as $|h_E'|$ grows. It
enters (2) through $+\bar w\,T_e'$.

**The eastern thermocline responds to $T$ as well as to the recharge.** Following `docs/notes.md`,
write the eastern depth anomaly as the part carried by the RO's $h$, plus a tilt that adjusts
quickly to the wind and so to $T$:

$$
\begin{aligned}
h_E' = \hat h + \nu T', \qquad \nu > 0.
\end{aligned}
\tag{10}
$$

($\nu$ is the tilt coefficient; `docs/notes.md` calls it $\mu$, which here is the upwelling response.)
Expand $f$ about $h_E' = 0$: $f(x) \approx a_1 x + a_2 x^2 + a_3 x^3$. A tanh gives $a_3 < 0$
(saturation at both ends). The sign of $a_2$ depends on where the mean thermocline $\bar h$ sits on
the curve, which sets the asymmetry. Then

$$
\begin{aligned}
\bar w\,f(\hat h + \nu T')
&= \underbrace{\bar w a_1 \hat h + \bar w a_2 \hat h^2 + \bar w a_3 \hat h^3}_{h\text{ terms}}
 \;+\; \underbrace{\bar w a_1 \nu\,T' + \bar w a_2 \nu^2\,T'^2 + \bar w a_3 \nu^3\,T'^3}_{T\text{ terms}} \\
&\quad + \underbrace{\bar w\big(2a_2\nu\,\hat h T' + 3a_3\nu\,\hat h^2 T' + 3a_3\nu^2\,\hat h T'^2\big)}_{\text{mixed } T h \text{ terms}}.
\end{aligned}
\tag{11}
$$

So the Zebiak–Cane nonlinearity acts on $T$ **directly**, through the tilt. Its pure-$T$ part gives
$R$ a quadratic term, $\bar w a_2\nu^2$, and a cubic damping, $\bar w a_3\nu^3 < 0$, of the same form
as the cap model. **Correction to an earlier version of this note,** which said that this route
reaches $T^2$ and $T^3$ only by aliasing through the T–h correlation. That holds only for the
$\hat h$ and mixed parts.

The caps widen in this route if the saturation levels $A_\pm$ grow (a larger range of subsurface
temperatures), if the curve flattens ($b_\pm$ smaller), or if the tilt response $\nu$ weakens.

The nonlinear term of (2) also gives a cross term $-w'(-T_e') = -\mu T' T_e'$. With (10) this
contains $T'\hat h$ and $T'^2$ parts.

## 6. Mapping onto our RO

In our fits (`maskNT=["T2", "T3"]`), the T equation has nonlinear terms in $T$ only. It has no
$h^2$, $h^3$ or $Th$ terms. So:

| Route | Budget term (in $H_m U'$) | Would appear in the RO as | In our fit |
|---|---|---|---|
| Ekman, smooth part | $\mu\Delta\bar T\,T' + \mu T'^2$ | $R$'s $T^1$ and $T^2$ | $T^1$, $T^2$ |
| Ekman, warm cap (shut-off at $T_*$) | kink in $U(T')$ | not polynomial | aliased into $T^2$, $T^3$ |
| Warm cap's level, $D_+$ | $\lambda$, i.e. surface fluxes | $\alpha$'s terms | $\alpha$ (inside $R$) |
| Zebiak–Cane, through the tilt ($\nu T'$) | $\bar w(a_1\nu T' + a_2\nu^2 T'^2 + a_3\nu^3 T'^3)$ | $R$'s $T^1$, $T^2$, $T^3$ | $T^1$, $T^2$, $T^3$ directly |
| Zebiak–Cane, through the recharge ($\hat h$) | $\bar w(a_1\hat h + a_2\hat h^2 + a_3\hat h^3)$ | $F_1$, $h^2$, $h^3$ | $F_1$; the rest aliased into $T^2$, $T^3$ |
| Zebiak–Cane, mixed | $\hat h T'$, $\hat h^2 T'$, $\hat h T'^2$ | $Th$ terms | aliased into $T^2$, $T^3$ |

So both routes put cap-like terms straight into $R$'s $T^2$ and $T^3$. R_o's weaker cubic damping
before 2010 could come from either, and the fit cannot tell them apart. The CESM2 diagnostics
(section 8) have to separate them.

## 7. Checks against our results, and caveats

- (6) predicts that more stratification raises the linear growth $R_1$ and leaves $R_2$ unchanged.
  - Matches: R_o's $T^2$ change is not robust (#19, 1b).
  - Doesn't match: R_o's Aug–Oct $T^1$ falls before 2010. That would need $\mu$ or $\bar w$ to
    weaken, or another term to change.
- In the RO, $R_1 < 0$ in some months (the oscillation runs through $h$). Then (7) is not a fixed
  point. The caps act instead as limits on excursions driven by $h$ and noise.
- $w' = -\mu T'$ assumes a linear wind response. A convective threshold makes $\mu$ depend on $T'$
  (Geng & Cai 2025). That is another nonlinearity, and it would also land in $R$'s $T^2$.
- Zonal advection ($-u'\,\partial\bar T/\partial x$, and $-u'\,\partial T'/\partial x$) is left out.
  It is also nonlinear, and it could carry the warm cap too: the warm-pool edge.

## 8. CESM2 tests this suggests

1. $\Delta\bar T(t) = \bar T - \bar T_e$ in the cold tongue over time. By (7), $D_-$ should widen by
   about the same amount.
2. $w'$ against $T'$ (or $\tau_x'$): is the response linear, and how often does $\bar w - \mu T'$
   reach $0$ (the warm cap $T_*$)?
3. $T_e'$ against $h'$ (Zebiak–Cane): cubic and tanh fits, in 1870 and 2010.
