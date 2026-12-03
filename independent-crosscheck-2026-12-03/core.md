# Structural Zero Dynamics — Core Specification v0.1
結構零點動力學 | 2026-11-27 | Draft for independent review

## Scope
Self-contained finite-degree polynomial model. No conjecture, physical irreversibility, governance axiom, or zeta hypothesis is required. Existing LIN System definitions remain unchanged. This is a mathematical research draft, not a novelty claim or canonical release.

## 1. Definitions and well-posedness
Let N >= 1, P_0 a monic complex polynomial of degree N, alpha a nonzero real constant, beta a continuous real function on an interval I containing 0. Let B(t)=integral_0^t beta(u) du. Define
$$\partial_t P=\alpha\partial_z^2 P-\beta(t)\partial_z P.$$
The unique monic polynomial solution is
$$P_t(z)=\sum_{m=0}^{\lfloor N/2\rfloor}\frac{(\alpha t)^m}{m!}P_0^{(2m)}(z-B(t)).$$
Proof: the finite sum differentiates termwise, and the chain rule gives the PDE and initial condition. Uniqueness follows from the finite-dimensional linear coefficient ODE with continuous coefficients. The leading coefficient is preserved. Translation and the finite heat operator commute; both are invertible, with inverse translation and negative heat parameter. No irreversibility follows.

## 2. Simple-zero dynamics
On an open interval with simple roots, local C1 labels exist by the implicit function theorem. Differentiating P_t(s_k)=0 gives s'_k=-partial_t P/P'_t at s_k. Factoring P=(z-s_k)Q gives P''(s_k)/P'(s_k)=2Q'(s_k)/Q(s_k)=2 sum_{j != k} 1/(s_k-s_j). Hence
$$s'_k=\beta-2\alpha\sum_{j\ne k}\frac1{s_k-s_j}.$$
Conversely, distinct differentiable roots satisfying this ODE produce a monic polynomial satisfying the PDE: the residual has degree at most N-1 and vanishes at N distinct roots. The root ODE is not defined at collisions.

## 3. Centroid and translation
The centroid c=N^{-1} sum s_k obeys c'=beta by pairwise antisymmetry. This holds even at collisions by Vieta: the coefficient of z^{N-1} has derivative -N beta. Thus c(t)=c(0)+B(t). The explicit solution shows every root is translated by B(t) relative to the zero-drift solution, preserving all pairwise differences as multisets.

## 4. Exact quadratic collision
For N=2 write P=(z-delta)^2-lambda. Matching coefficients yields delta'=beta and lambda'=-2 alpha. Thus delta=delta_0+B(t), lambda=lambda_0-2 alpha t, and roots delta ± sqrt(lambda). Assume delta_0 real, lambda_0>0, alpha>0 and the interval contains t_c=lambda_0/(2 alpha). Before t_c the roots are real; at t_c they coincide at delta(t_c); after t_c they form a nonreal conjugate pair. Gap magnitude is 2 sqrt(2 alpha |t-t_c|). Away from collision, s'_±=beta ∓ alpha/sqrt(lambda), using a consistent local square-root branch. Each root's speed relative to the drift is sqrt(alpha/2)|t-t_c|^{-1/2}; the relative speed of the pair is d'=-2 alpha/sqrt(lambda), magnitude sqrt(2 alpha)|t-t_c|^{-1/2}; total speed also includes drift. This is a change in real-root count, not a claim of thermodynamic phase transition.

## 5. Constant drift geometry
Under the assumptions in section 4, beta(t)=beta_0 != 0 gives x=x_c+beta_0(t-t_c), y²=2 alpha(t-t_c) after collision. Eliminating t gives x=x_c+beta_0 y²/(2 alpha). This is an exact parabola (or its interval-restricted arcs). For beta_0=0 it degenerates to a vertical line.

## 6. Environmental coupling
For two distinct roots let d=s_1-s_2 and A=sum_{j=3}^N 1/[(s_1-s_j)(s_2-s_j)]. Subtracting their ODEs gives
$$d'=-4\alpha/d+2\alpha d A.$$
The second term is called environmental coupling correction here as working terminology. It is not generally zero. With w=d², w'=-8 alpha+4 alpha w A.

## 7. Isolated collision asymptotic (conditional theorem)
Suppose a pair approaches the same finite point as t approaches t_c from one side, remains simple before the limit, and all other roots stay uniformly separated from both. Then A is bounded, w tends to zero, and w' tends to -8 alpha. Integrating to the endpoint gives w=-8 alpha(t-t_c)+o(|t-t_c|). Consequently |d|/sqrt(|t-t_c|) tends to sqrt(8|alpha|). This proves a conditional leading-order gap law, not existence of a collision or a universal prediction algorithm. If other roots approach simultaneously, the boundedness assumption may fail. No exact independent quadratic equation is asserted for an embedded pair.

## 8. Convention and research boundary
The archive E04 uses exp(-tau D²); with zero drift it corresponds to alpha t=-tau. Positive alpha in this specification causes attraction for a real isolated pair; no general stability label is assigned to its sign. Mirror collapse and collision bifurcation are descriptive labels, not axioms. D3 classification is methodological metadata, not mathematics. Real coefficients are preserved only if initial coefficients are real under the stated real parameters.

## 9. Pending verification
Independent proof review, reproducible numerical tests, literature comparison and Lean 4 formalization are pending. Multi-root collisions, predictive lead time, false alarms, robustness and LIN System interfaces remain research questions. Existing polynomial heat flow and root dynamics literature must be compared before originality claims. The earlier E01–E04 archive remains separate; conjecture-related material is outside this core. No publication or main merge in this commit.
