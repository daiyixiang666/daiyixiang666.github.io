---
tocDepth: 3
title: "Understanding Optimizers Through Norms"
description: "From vector and matrix norms to the update rules of SGD, Adam, and Muon."
---

“Move in the direction of steepest descent” sounds like a complete instruction. But it leaves something unspecified: how are we measuring the size of a step?

This question is easier to see before looking at any particular optimizer. Start with three vector norms, extend the idea to matrices, and then use those norms to choose a parameter update.

## Background: vector and matrix norms

### 1. Three ways to measure a vector

Let $x=(x_1,\ldots,x_d)^\top\in\mathbb R^d$. A norm assigns a nonnegative size to $x$. It is zero only at the zero vector, scales by $|c|$ when $x$ is multiplied by $c$, and satisfies the triangle inequality. Different norms can satisfy all three properties while measuring size differently.

The most familiar family is

$$
\|x\|_p=\left(\sum_{i=1}^{d}\lvert x_i\rvert^p\right)^{1/p},\qquad 1\leq p<\infty.
$$

Three cases will be enough here:

<div class="table-scroll" role="region" aria-label="Vector norms" tabindex="0">

| Vector norm | Definition | What a budget of one means |
| :--- | :--- | :--- |
| $L_1$: $\|x\|_1$ | $\sum_i \lvert x_i\rvert$ | The absolute values share a total budget of one. |
| $L_2$: $\|x\|_2$ | $\sqrt{\sum_i x_i^2}$ | The squared coordinates sum to at most one. |
| $L_\infty$: $\|x\|_\infty$ | $\max_i \lvert x_i\rvert$ | Every coordinate has its own bound of one. |

</div>

For the same vector $x=(3,4)^\top$,

$$
\|x\|_1=7,\qquad \|x\|_2=5,\qquad \|x\|_\infty=4.
$$

None of these numbers contradicts the others. They answer different questions about the same vector. In this article, $L_p$ and $\ell_p$ refer to these finite-dimensional vector norms.

#### Draw the allowed steps

A norm's **unit ball** is the set $B_p=\{x:\|x\|_p\leq1\}$. “Ball” includes its interior; the shape need not be round.

<div class="widget" data-widget="vectorballs">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/vector-balls-mobile.svg" /><img src="/figures/vector-balls.svg" alt="The L1 unit ball is a diamond, the L2 ball a disk, and the L-infinity ball a square, all drawn on the same coordinate scale." width="1200" height="440" /></picture>
<figcaption>Figure 1. Three definitions of a unit-sized vector. The axes use the same scale in all panels.</figcaption>
</figure>
</div>

With an $L_1$ budget, spending more on one coordinate leaves less for the others. With an $L_2$ budget, coordinates also compete, but through their squares. With an $L_\infty$ budget, each coordinate can reach its bound independently.

For example, $(1,1)$ is allowed by the $L_\infty$ unit ball, but its $L_2$ norm is $\sqrt2$ and its $L_1$ norm is $2$. Giving two methods a radius of one in different norms does **not** give them the same Euclidean movement budget.

### 2. A matrix can be measured in two ways

Now let $A\in\mathbb R^{m\times n}$. We can view it as a collection of $mn$ entries, or as a linear map that takes an input $x\in\mathbb R^n$ to an output $Ax\in\mathbb R^m$.

The first view leads naturally to the **Frobenius norm**:

$$
\|A\|_F=\sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n}a_{ij}^2}
=\|\operatorname{vec}(A)\|_2.
$$

Here $\operatorname{vec}(A)$ just stacks the entries into a vector. Their order does not affect this norm. Frobenius is the Euclidean length of that vector.

The second view asks how much the matrix can amplify an input. Once we choose a vector norm for the input and output, we can define an **induced matrix norm**:

$$
\|A\|_{p\to p}
:=\sup_{x\ne0}\frac{\|Ax\|_p}{\|x\|_p}
=\sup_{\|x\|_p\leq1}\|Ax\|_p.
$$

This is the largest output size possible under a unit input budget. The input and output use the same type of vector norm, even if their dimensions differ. In the table below, $\|A\|_p$ is shorthand for $\|A\|_{p\to p}$.

<div class="table-scroll" role="region" aria-label="Matrix norms" tabindex="0">

| Matrix norm | Formula | What it measures |
| :--- | :--- | :--- |
| Induced $L_1$: $\|A\|_1$ | $\max_j\sum_i\lvert a_{ij}\rvert$ | Largest absolute column sum. |
| Induced $L_2$: $\|A\|_2$ | $\sigma_{\max}(A)$ | Largest amplification of Euclidean input length. Also called the **spectral norm**. |
| Induced $L_\infty$: $\|A\|_\infty$ | $\max_i\sum_j\lvert a_{ij}\rvert$ | Largest absolute row sum. |
| Frobenius: $\|A\|_F$ | $\sqrt{\sum_{i,j}a_{ij}^2}$ | Euclidean length of all entries taken together. |

</div>

The same subscripts mean different things depending on whether the object is a vector or a matrix. In particular,

$$
\boxed{\|A\|_2\ne\sqrt{\sum_{i,j}a_{ij}^2}\quad\text{in general}.}
$$

The expression on the right is $\|A\|_F$. Likewise, the entrywise sum $\sum_{i,j}\lvert a_{ij}\rvert$ is an entrywise $L_1$ norm, but it is **not** the induced matrix $L_1$ norm used here.

### 3. Matrix L2 versus Frobenius

The distinction becomes visible when a matrix acts on a circle. Consider

$$
A=\begin{pmatrix}1&2\\0&2\end{pmatrix}.
$$

As a Euclidean unit input moves around the circle, $Ax$ traces an ellipse.

<div class="widget" data-widget="matrixmap">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-map-mobile.svg" /><img src="/figures/matrix-map.svg" alt="For A with rows (1,2) and (0,2), the input unit circle maps to an ellipse. A blue unit input direction maps to the ellipse's longest semiaxis, of length about 2.921." width="1100" height="490" loading="lazy" /></picture>
<figcaption>Figure 2. Blue arrows show a most-amplified unit input and its output. The gray output arrow is the other principal semiaxis; the dashed circle has radius one.</figcaption>
</figure>
</div>

The ellipse's semiaxis lengths are the **singular values** of $A$. To see why, write a singular value decomposition $A=U\Sigma V^\top$. The orthogonal factors $U$ and $V$ preserve Euclidean lengths; $\Sigma$ stretches orthogonal directions by the singular values. The largest possible stretch is therefore

$$
\|A\|_2=\sigma_1.
$$

Frobenius combines all singular values instead:

$$
\|A\|_F^2
=\operatorname{tr}(A^\top A)
=\sum_k\sigma_k^2.
$$

The trace is the sum of diagonal entries. Here $\operatorname{tr}(A^\top A)$ adds the squared length of every column, which is exactly the sum of squared entries.

So spectral norm keeps the **largest** semiaxis; Frobenius takes the square root of the **sum of squared** semiaxis lengths. For a nonzero matrix of rank $r$,

$$
\|A\|_2\leq\|A\|_F\leq\sqrt r\,\|A\|_2.
$$

The inequalities follow directly from $\sigma_1^2\leq\sum_k\sigma_k^2\leq r\sigma_1^2$. Here rank means the number of nonzero singular values.

#### Compare their unit balls on a matrix slice

A $2\times2$ matrix lives in a four-dimensional space of entries. We can draw a two-dimensional slice by restricting it to $A=\operatorname{diag}(a,b)$:

$$
\|A\|_2=\max(|a|,|b|),\qquad
\|A\|_F=\sqrt{a^2+b^2}.
$$

<div class="widget" data-widget="matrixslice">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-balls-mobile.svg" /><img src="/figures/matrix-balls.svg" alt="On the diagonal-matrix slice diag(a,b), the spectral unit ball is a square and the Frobenius unit ball is a disk. The identity matrix at (1,1) belongs to the square but lies outside the disk." width="1000" height="460" loading="lazy" /></picture>
<figcaption>Figure 3. A slice of matrix space, not the full matrix ball. The marked point is the identity: spectral norm one, Frobenius norm square root of two.</figcaption>
</figure>
</div>

The identity preserves the Euclidean length of every input, so its induced $L_2$ norm is one. But it has two unit entries, so its Frobenius norm is $\sqrt2$. More generally, $\|I_n\|_2=1$ while $\|I_n\|_F=\sqrt n$.

### 4. Put the numbers side by side

Return to the same matrix $A=\left(\begin{smallmatrix}1&2\\0&2\end{smallmatrix}\right)$. Its absolute column sums are $1$ and $4$; its absolute row sums are $3$ and $2$. Also,

$$
A^\top A=\begin{pmatrix}1&2\\2&8\end{pmatrix},
\qquad
\lambda_{\max}(A^\top A)=\frac{9+\sqrt{65}}{2}.
$$

The largest eigenvalue of $A^\top A$ is the square of the largest singular value. This gives a concrete comparison:

<div class="table-scroll" role="region" aria-label="Numerical matrix comparison" tabindex="0">

| Quantity | Value for this $A$ |
| :--- | :--- |
| Induced matrix $L_1$ | $4$ |
| Induced matrix $L_2$ | $\sqrt{(9+\sqrt{65})/2}\approx2.921$ |
| Induced matrix $L_\infty$ | $3$ |
| Frobenius | $\sqrt{1^2+2^2+0^2+2^2}=3$ |
| Entrywise $L_1$ | $1+2+0+2=5$ |

</div>

The equality between Frobenius and induced $L_\infty$ in this example is coincidental. Their definitions are different.

In NumPy, specify which norm you mean:

```python
import numpy as np

x = np.array([3., 4.])
A = np.array([[1., 2.], [0., 2.]])

np.linalg.norm(x, ord=1)       # 7.0
np.linalg.norm(x, ord=2)       # 5.0
np.linalg.norm(x, ord=np.inf)  # 4.0

np.linalg.norm(A, ord=1)       # 4.0: largest column sum
np.linalg.norm(A, ord=2)       # 2.920809626...: spectral
np.linalg.norm(A, ord=np.inf)  # 3.0: largest row sum
np.linalg.norm(A, ord="fro")   # 3.0: Frobenius
np.linalg.norm(A.ravel(), 2)   # 3.0: vectorized L2
```

For a two-dimensional array, `np.linalg.norm(A)` defaults to Frobenius, not spectral. For a one-dimensional array, the default is vector $L_2$. The array's shape matters as well as `ord`. See the [NumPy norm reference](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) for the complete conventions.

## Using norms to choose updates

### 5. Why a step needs a budget

Let $w$ be the current parameters, $\Delta$ one update step, and $g=\nabla\mathcal L(w)$ the gradient. For matrix parameters, $\langle g,\Delta\rangle$ means the Frobenius inner product $\operatorname{tr}(g^\top\Delta)$. A first-order Taylor expansion gives

$$
\mathcal L(w+\Delta)\approx\mathcal L(w)+\langle g,\Delta\rangle.
$$

Minimizing the right-hand side directly says: walk along $-g$ forever. A linear function has no lower bound. The trouble is not the math; it is that the approximation is only trustworthy near $w$. So every update rule has to answer one question: **how far do we trust this linear model?**

#### The penalty stands in for the curvature we ignored

Suppose the gradient is $L$-Lipschitz in some norm $\|\cdot\|$ (the precise definition is in the proof below). Then for every $\Delta$,

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac{L}{2}\|\Delta\|^2.
$$

The right-hand side is an **upper bound** on the true loss: the linear term buys the decrease, and the quadratic term bounds how wrong the linear approximation can be. Minimizing this bound guarantees that the true loss goes down. The larger $L$, the more curved the loss, and the more cautious the step should be.

<details class="proof">
<summary>Definitions and proof</summary>

The **dual norm** is

$$
\|g\|_*:=\max_{\|d\|\leq1}\langle g,d\rangle,
$$

which immediately gives $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$. An $L$-Lipschitz gradient means $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$. Then

$$
\begin{aligned}
\mathcal L(w+\Delta)-\mathcal L(w)-\langle g,\Delta\rangle
&=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta)-g,\,\Delta\rangle\,d\tau\\
&\leq\int_0^1 L\tau\|\Delta\|^2\,d\tau=\frac{L}{2}\|\Delta\|^2.
\end{aligned}
$$

</details>

This gives the norm a concrete job: **a norm is the ruler that measures how far a step goes, and a good ruler is one under which the loss looks smooth**. The same loss can be sharply curved under one ruler and fairly flat under another.

#### The learning rate is the size of the budget

Given a ruler $\|\cdot\|$, there are two common ways to limit a step. A **hard budget** caps the step at radius $r$:

$$
\min_{\|\Delta\|\leq r}\;\langle g,\Delta\rangle.
$$

A **penalty** is the upper bound above, with $L$ replaced by a tunable $1/\eta$:

$$
\min_{\Delta}\;\Bigl\{\langle g,\Delta\rangle+\frac{1}{2\eta}\|\Delta\|^2\Bigr\}.
$$

Here $r$ and $\eta$ are the **learning rate**, written two ways. They answer "how far"; the norm answers "which way". The two questions separate cleanly because **the best direction does not depend on the learning rate**. Define the best direction under a unit budget,

$$
d^\star\in\underset{\|d\|\leq1}{\operatorname{argmin}}\;\langle g,d\rangle,
\qquad\langle g,d^\star\rangle=-\|g\|_*.
$$

Both versions step along $d^\star$:

$$
\boxed{\Delta^\star_r=r\,d^\star,\qquad\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star.}
$$

The hard budget always steps exactly $r$; the penalty steps $\eta\|g\|_*$, so a larger gradient means a longer step.

<details class="proof">
<summary>Proof</summary>

Let $g\neq0$. Then $\|d^\star\|=1$, since otherwise scaling $d^\star$ up would make $\langle g,d^\star\rangle=-\|g\|_*<0$ even smaller. Take any $\Delta$ and write $t=\|\Delta\|$. By the definition of the dual norm, $\langle g,\Delta\rangle\geq-t\|g\|_*$, with equality at $\Delta=t\,d^\star$.

- Hard budget: $t\leq r$, so the objective is $\geq-r\|g\|_*$, attained by $r\,d^\star$.
- Penalty: the objective is $\geq-t\|g\|_*+t^2/(2\eta)$, a quadratic in $t$ minimized at $t=\eta\|g\|_*$ with value $-\tfrac{\eta}{2}\|g\|_*^2$, attained by $\eta\|g\|_*\,d^\star$.

If $\eta\leq1/L$, plugging this step into the upper bound shows the loss drops by at least $\tfrac{\eta}{2}\|g\|_*^2$ per step.

</details>

So the whole framework has three knobs:

1. The **norm** sets the direction $d^\star$, i.e. how the budget is shared across coordinates or singular directions.
2. The **learning rate** ($r$ or $\eta$) sets the length.
3. **Hard budget or penalty** decides whether the length tracks the gradient's size. A hard-budget step does not shrink on its own as the gradient shrinks, so near an optimum it relies on learning-rate decay.

This argument does not choose the learning rate; that is still a hyperparameter. What it answers is: given a learning rate, **what should the step look like?** The next section fixes $g$, changes only the ruler, and computes each $d^\star$; its Figure 4 is interactive, so you can turn all three knobs yourself.

### 6. Change the ruler, change the direction

#### Vector $L_1$, $L_2$ and $L_\infty$

For the three vector norms from Part 1, the best direction can be written down directly:

<div class="table-scroll" role="region" aria-label="Best direction under three vector norms" tabindex="0">

| Ruler | Best direction $d^\star$ ($g\neq0$) | Dual norm $\lVert g\rVert_*$ |
| :--- | :--- | :--- |
| $L_2$ | $-g/\lVert g\rVert_2$ | $\lVert g\rVert_2$ |
| $L_\infty$ | $-\operatorname{sign}(g)$ | $\lVert g\rVert_1$ |
| $L_1$ | $-\operatorname{sign}(g_k)\,e_k$, $k\in\arg\max_i\lvert g_i\rvert$ | $\lVert g\rVert_\infty$ |

</div>

Here $e_k$ has a one in coordinate $k$ and zeros elsewhere, and $\operatorname{sign}$ acts coordinatewise. Intuitively:

- The $L_2$ unit ball is round, so the best direction is the negative gradient itself.
- $L_\infty$ lets every coordinate move its full amount independently, so every coordinate moves fully downhill and only the sign of the gradient survives.
- $L_1$ makes all coordinates share one budget, and the best use of it is to spend everything on the coordinate with the largest gradient magnitude.

<details class="proof">
<summary>Proof</summary>

- $L_2$: by Cauchy–Schwarz, $\langle g,d\rangle\geq-\|g\|_2\|d\|_2\geq-\|g\|_2$, with equality at $d=-g/\|g\|_2$.
- $L_\infty$: each $\lvert d_i\rvert\leq1$, so $\langle g,d\rangle=\sum_ig_id_i\geq-\sum_i\lvert g_i\rvert$, with equality at $d_i=-\operatorname{sign}(g_i)$.
- $L_1$: $\langle g,d\rangle\geq-\sum_i\lvert g_i\rvert\lvert d_i\rvert\geq-\|g\|_\infty\|d\|_1\geq-\|g\|_\infty$, with equality when the whole budget goes to a largest coordinate. With ties, the optimum is not unique.

</details>

<div class="widget" data-widget="steepest">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/steepest-steps-mobile.svg" /><img src="/figures/steepest-steps.svg" alt="For gradient (3,4) and radius one, the L1-optimal step is (0,-1), the L2-optimal step is (-0.6,-0.8), and the L-infinity-optimal step is (-1,-1). Parallel level lines touch each unit ball at those points." width="1200" height="460" loading="lazy" /></picture>
<figcaption>Figure 4. One gradient, three rulers. Gray lines are level sets of 3Δ₁ + 4Δ₂; each colored dashed line passes through the optimum on the corresponding unit ball.</figcaption>
</figure>
</div>

For $g=(3,4)^\top$ the three best directions are $(-0.6,-0.8)$, $(-1,-1)$ and $(0,-1)$, with first-order decreases $5$, $7$ and $4$: exactly the three dual norms. This does not rank the rulers. The three unit balls have different sizes, so "radius one" is not the same budget under each.

#### Coordinate-weighted $L_2$

Give each coordinate its own positive movement cost: let $D$ be a positive diagonal matrix and define $\|\Delta\|_D:=\sqrt{\Delta^\top D\Delta}$. The circle becomes an ellipse, and the larger $D_{ii}$, the more expensive it is to move along coordinate $i$. Now

$$
d^\star=-\frac{D^{-1}g}{\|g\|_{D^{-1}}},\qquad
\|g\|_*=\|g\|_{D^{-1}}=\sqrt{g^\top D^{-1}g}.
$$

In the penalty solution the length factor cancels:

$$
\boxed{\Delta^\star_\eta=-\eta\,D^{-1}g.}
$$

Each coordinate's gradient is divided by its own cost: expensive coordinates move less, cheap ones move more.

<details class="proof">
<summary>Proof</summary>

Let $u=D^{1/2}\Delta$. Then $\|\Delta\|_D=\|u\|_2$ and $\langle g,\Delta\rangle=\langle D^{-1/2}g,\,u\rangle$, so this is the plain $L_2$ case: the best $u$ points along $-D^{-1/2}g$, and the dual norm is $\|D^{-1/2}g\|_2=\|g\|_{D^{-1}}$. Mapping back with $\Delta=D^{-1/2}u$ gives the result.

</details>

With $g=(3,4)^\top$, $D=\operatorname{diag}(9,4)$ and $\eta=0.1$,

$$
\Delta^\star_\eta=-0.1\begin{pmatrix}3/9\\4/4\end{pmatrix}
=\begin{pmatrix}-1/30\\-0.1\end{pmatrix},
$$

while plain $L_2$ gives $(-0.3,-0.4)^\top$. Changing the ruler changes both the direction and how much each coordinate gets.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/adam-geometry-mobile.svg" /><img src="/figures/adam-geometry.svg" alt="For the fixed gradient (3,4), the Euclidean unit ball is a circle and the weighted unit ball with D equal to diag(9,4) is an ellipse. Their optimal arrows point in different directions." width="1080" height="480" loading="lazy" /></picture>
<figcaption>Figure 5. One gradient, two rulers. The circle is the Euclidean unit ball, the ellipse is the unit ball for D = diag(9,4), and each arrow is that ruler's best direction d*. The penalty update moves along the same direction, only with a different length.</figcaption>
</figure>

#### The spectral norm for matrices

For matrix parameters, such as a linear layer $y=Wx$, an update can also be measured by what it does to inputs:

$$
\|(\Delta W)x\|_2\leq\|\Delta W\|_2\,\|x\|_2.
$$

The spectral norm $\|\Delta W\|_2$ bounds how much the layer's output can change for any unit input. That is closer to what a layer actually cares about than the size of its entries.

Let $G\neq0$ have compact SVD $G=U\Sigma V^\top=\sum_i\sigma_iu_iv_i^\top$ (nonzero singular values only). The two matrix rulers give:

<div class="table-scroll" role="region" aria-label="Best direction under two matrix norms" tabindex="0">

| Ruler | Best direction $d^\star$ | Dual norm $\lVert G\rVert_*$ |
| :--- | :--- | :--- |
| Frobenius | $-G/\lVert G\rVert_F$ | $\lVert G\rVert_F=\sqrt{\sum_i\sigma_i^2}$ |
| Spectral | $-UV^\top$ | Nuclear norm $\sum_i\sigma_i$ |

</div>

Frobenius shrinks all singular values by the same factor and keeps their relative sizes. The spectral norm **replaces every nonzero singular value with 1** and keeps only the singular directions.

This is the vector picture again, applied to singular values: the Frobenius norm is the $L_2$ norm of the singular values, the spectral norm is their $L_\infty$ norm, and the nuclear norm is their $L_1$ norm. Just as $L_\infty$ takes the sign of each coordinate, the spectral norm takes the "sign" of each singular value.

<details class="proof">
<summary>Proof</summary>

The Frobenius case is the $L_2$ result applied to all entries as one vector. For the spectral case: if $\|\Delta W\|_2\leq1$, then $u_i^\top\Delta W v_i\geq-1$ for the unit vectors $u_i,v_i$, so

$$
\langle G,\Delta W\rangle=\sum_i\sigma_i\,u_i^\top\Delta Wv_i\geq-\sum_i\sigma_i.
$$

$\Delta W=-UV^\top$ has spectral norm one and maps each $v_i$ to $-u_i$, so it attains the bound. When $G$ is rank-deficient the optimum is not unique.

</details>

For $G=\operatorname{diag}(3,1)$, Frobenius gives $-\operatorname{diag}(3,1)/\sqrt{10}$ and the spectral norm gives $-I_2$.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-steps-mobile.svg" /><img src="/figures/matrix-steps.svg" alt="On the diagonal update slice diag(a,b), gradient diag(3,1) gives the Frobenius optimum (-3,-1) divided by root ten and the spectral optimum (-1,-1)." width="1080" height="480" loading="lazy" /></picture>
<figcaption>Figure 6. One matrix gradient, two rulers. On the diagonal slice ΔW = diag(a,b), the Frobenius budget makes the entries share one sum-of-squares budget, while the spectral budget lets each singular direction move a full unit on its own.</figcaption>
</figure>

<div class="widget" data-widget="singular"></div>

Note that the inner product $\langle G,\Delta W\rangle=\operatorname{tr}(G^\top\Delta W)$ is the same under both rulers: it measures the first-order effect on the loss, and the ruler only decides which steps we compare. Using the Frobenius inner product does not commit us to a Frobenius budget.

### 7. From rulers to SGD, Adam and Muon

An optimizer can be split into four choices: a **linear signal** $s_t$ (the current gradient, or a running average of it), a **ruler**, a **step rule** (hard budget or penalty), and a **learning rate**. Replace $g$ in Section 5 with $s_t$, and SGD, Adam and Muon are three different sets of choices.

#### SGD: $L_2$ ruler + penalty

<div class="section-alias" id="6-sgd-a-squared-euclidean-movement-cost"></div>

Take the current minibatch gradient $s_t=g_t$, the $L_2$ ruler (Frobenius for matrix parameters) and the penalty rule:

$$
\boxed{\Delta_t=-\eta_t\,g_t.}
$$

This is **SGD without momentum or weight decay**. "Stochastic" describes how the gradient is estimated; the $L_2$ ruler describes how that estimate becomes a step.

#### Adam: weighted $L_2$ ruler + penalty

<div class="section-alias" id="7-adam-a-changing-coordinate-weighted-l2-geometry"></div>

Adam uses the gradient history to build both the signal and the ruler. Starting from $m_0=v_0=0$,

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2},
\end{aligned}
\qquad
\widehat m_t=\frac{m_t}{1-\beta_1^t},\quad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
$$

$m_t$ is a signed average of gradients, $v_t$ averages elementwise squares (a second raw moment, not a variance), and the denominators correct the bias from zero initialization. Then set

$$
s_t=\widehat m_t,\qquad
D_t=\operatorname{diag}\bigl(\sqrt{\widehat v_t}+\varepsilon\bigr),\quad\varepsilon>0,
$$

and plug into the weighted-$L_2$ result $-\eta_tD_t^{-1}s_t$. Coordinatewise,

$$
\boxed{\Delta_{t,i}=-\eta_t\,
\frac{\widehat m_{t,i}}{\sqrt{\widehat v_{t,i}}+\varepsilon}.}
$$

This is Adam without weight decay ([Kingma and Ba, Algorithm 1](https://arxiv.org/abs/1412.6980)). The interpretation is exact when $D_t$ is held fixed within a step; it does not mean $D_t$ is the Hessian, and the ruler itself keeps changing during training.

There is also a link to $L_\infty$. At the first step $\widehat m_1=g_1$ and $\widehat v_1=g_1^{\odot2}$, so $\Delta_{1,i}=-\eta_1g_{1,i}/(\lvert g_{1,i}\rvert+\varepsilon)\approx-\eta_1\operatorname{sign}(g_{1,i})$, close to the $L_\infty$ direction. After that, numerator and denominator both summarize history, and the update is no longer a simple sign.

#### Muon: spectral ruler + hard budget

<div class="section-alias" id="8-muon-from-a-spectral-budget-to-a-matrix-update"></div>

Muon acts on matrix parameters, and its signal is matrix momentum:

$$
B_t=\mu B_{t-1}+(1-\mu)G_t,\qquad B_0=0,\quad0\leq\mu<1.
$$

If $B_t=U_t\Sigma_tV_t^\top$, the spectral ruler with a hard budget gives

$$
\boxed{\Delta W_t=-r_t\,U_tV_t^\top.}
$$

That is: keep the singular directions of the momentum matrix and set all its nonzero singular values to the same size $r_t$. Because the budget is hard, every step has spectral norm exactly $r_t$, regardless of the gradient's size.

Real Muon approximates $U_tV_t^\top$ with a few Newton–Schulz iterations instead of an explicit SVD; see [Keller Jordan's original write-up](https://kellerjordan.github.io/posts/muon/). A schematic full update is

$$
W_t=(1-\eta_t\lambda)W_{t-1}-\eta_t\,s_{m,n}\operatorname{Ortho}(B_t),
$$

where $\lambda\geq0$ is decoupled weight decay, $s_{m,n}$ is an implementation-dependent shape scale, and ideally $\operatorname{Ortho}(B_t)=U_tV_t^\top$, which corresponds to $r_t=\eta_ts_{m,n}$. Nesterov-style momentum, shape scaling, weight decay and the numerical approximation are all choices made outside the norm argument. Also, it is the update that gets orthogonalized; the weight matrix itself does not become orthogonal.

#### All three in one table

<div class="section-alias" id="9-put-sgd-adam-and-muon-in-the-same-picture"></div>

<div class="table-scroll" role="region" aria-label="Optimizer comparison" tabindex="0">

| Optimizer | Linear signal | Ruler | Step rule | Update |
| :--- | :--- | :--- | :--- | :--- |
| SGD | Current gradient $g_t$ | $L_2$ / Frobenius | Penalty: length tracks the gradient | $-\eta_tg_t$ |
| Adam | Running average $\widehat m_t$ | Weighted $L_2$, $D_t$ from $\widehat v_t$ | Penalty: length tracks the gradient | $-\eta_tD_t^{-1}\widehat m_t$ |
| Muon (idealized) | Matrix momentum $B_t$ | Spectral | Hard budget: fixed length | $-r_tU_tV_t^\top$ |

</div>

The whole chain is: **the linear model is only locally trustworthy → limit the step with a ruler → the ruler sets the direction and the learning rate sets the length → the optimizer decides what signal the ruler acts on**. The table compares those choices; it does not rank training performance.

Finally, this is still a local calculation. The upper-bound guarantee holds only when the gradient really is $L$-smooth and $\eta\leq1/L$. A minibatch gradient need not decrease the full-data loss, and momentum need not decrease the current batch's loss. The norm argument explains where a step comes from; how it behaves at finite step sizes still has to be checked by experiment.
