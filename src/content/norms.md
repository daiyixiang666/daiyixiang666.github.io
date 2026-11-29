---
tocDepth: 3
title: "Understanding Optimizers Through Norms"
description: "From vector and matrix norms to the update rules of SGD, Adam, and Muon."
---

“Move in the direction of steepest descent” is missing one condition: what measures the size of a step. Measure it differently and the steepest direction changes.

This article first covers three vector norms and a few matrix norms, then uses them to derive parameter updates: fix a "ruler" for step size, and within what the ruler allows, decrease the loss as much as possible. SGD, Adam and Muon correspond to different rulers.

The main results are in numbered boxes. Proofs are collapsed by default; click to expand.

<div class="note">

**Summary**

1. The same subscript means different things for vectors and matrices. A matrix's induced $L_2$ norm is its largest singular value; its Frobenius norm is the square root of the sum of squared singular values ([Result 1](#r1)).
2. A first-order Taylor expansion is only trustworthy locally, and the norm is the ruler that limits the step; a good ruler is one under which the loss looks smooth ([Result 2](#r2)).
3. The ruler sets the direction and the learning rate sets the length, independently of each other ([Result 3](#r3)).
4. $L_2$ gives the negative gradient, $L_\infty$ its sign, and $L_1$ moves only the largest coordinate; weighted $L_2$ gives $-\eta D^{-1}g$; the spectral norm replaces every singular value of the gradient with 1 ([Results 4–6](#r4)).
5. SGD, Adam and Muon are "$L_2$ + penalty", "weighted $L_2$ + penalty" and "spectral norm + hard budget" ([Result 7](#r7)).

</div>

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

This is the largest output size possible under a unit input budget. The input and output may have different dimensions, but they use the same type of vector norm. In the table below, $\|A\|_p$ is shorthand for $\|A\|_{p\to p}$.

<div class="table-scroll" role="region" aria-label="Matrix norms" tabindex="0">

| Matrix norm | Formula | What it measures |
| :--- | :--- | :--- |
| Induced $L_1$: $\|A\|_1$ | $\max_j\sum_i\lvert a_{ij}\rvert$ | Largest absolute column sum. |
| Induced $L_2$: $\|A\|_2$ | $\sigma_{\max}(A)$ | Largest amplification of Euclidean input length. Also called the **spectral norm**. |
| Induced $L_\infty$: $\|A\|_\infty$ | $\max_i\sum_j\lvert a_{ij}\rvert$ | Largest absolute row sum. |
| Frobenius: $\|A\|_F$ | $\sqrt{\sum_{i,j}a_{ij}^2}$ | Euclidean length of all entries taken together. |

</div>

<details class="proof"><summary>Derivation: why induced L1 is the largest column sum and induced L∞ the largest row sum</summary>

**Induced $L_1$.** Let $a_{:,j}$ be column $j$, $c_j=\|a_{:,j}\|_1=\sum_i\lvert a_{ij}\rvert$ its absolute sum, and $c_{\max}=\max_jc_j$.

Step 1. Write $Ax$ as a combination of the columns:

$$
Ax=\sum_{j=1}^n x_j\,a_{:,j}.
$$

Step 2. Apply the triangle inequality for the vector $L_1$ norm, then homogeneity $\|x_ja_{:,j}\|_1=\lvert x_j\rvert\,\|a_{:,j}\|_1$:

$$
\|Ax\|_1\leq\sum_j\|x_j\,a_{:,j}\|_1=\sum_j\lvert x_j\rvert\,c_j .
$$

Step 3. Each $c_j\leq c_{\max}$, so

$$
\sum_j\lvert x_j\rvert\,c_j\leq c_{\max}\sum_j\lvert x_j\rvert=c_{\max}\|x\|_1 .
$$

Hence $\|Ax\|_1\leq c_{\max}$ for every $\|x\|_1\leq1$, that is, $\|A\|_1\leq c_{\max}$.

Step 4. The bound is attained. Let column $j^\star$ have the largest absolute sum and take $x=e_{j^\star}$ (entry $j^\star$ equal to 1, the rest 0). Then $\|x\|_1=1$, $Ax=a_{:,j^\star}$ and $\|Ax\|_1=c_{\max}$. So $\|A\|_1=c_{\max}=\max_j\sum_i\lvert a_{ij}\rvert$.

**Induced $L_\infty$.** Let $\rho_i=\sum_j\lvert a_{ij}\rvert$ be the absolute sum of row $i$, and $\rho_{\max}=\max_i\rho_i$.

Step 1. Take any $\|x\|_\infty\leq1$, so every $\lvert x_j\rvert\leq1$. Output $i$ satisfies

$$
\lvert(Ax)_i\rvert=\Big\lvert\sum_ja_{ij}x_j\Big\rvert\leq\sum_j\lvert a_{ij}\rvert\,\lvert x_j\rvert\leq\sum_j\lvert a_{ij}\rvert=\rho_i ,
$$

where the first inequality is the scalar triangle inequality and the second uses $\lvert x_j\rvert\leq1$.

Step 2. Take the maximum over $i$: $\|Ax\|_\infty=\max_i\lvert(Ax)_i\rvert\leq\rho_{\max}$, so $\|A\|_\infty\leq\rho_{\max}$.

Step 3. Let row $i^\star$ have the largest absolute sum and take $x_j=\operatorname{sign}(a_{i^\star j})$ (with $x_j=1$ where $a_{i^\star j}=0$). Then $\|x\|_\infty\leq1$ and

$$
(Ax)_{i^\star}=\sum_ja_{i^\star j}\operatorname{sign}(a_{i^\star j})=\sum_j\lvert a_{i^\star j}\rvert=\rho_{\max},
$$

so $\|Ax\|_\infty\geq\rho_{\max}$. The two bounds meet: $\|A\|_\infty=\max_i\sum_j\lvert a_{ij}\rvert$.

Induced $L_2$ equals the largest singular value; see Section 3.

</details>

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

The ellipse's semiaxis lengths are the **singular values** of $A$, $\sigma_1\geq\sigma_2\geq\cdots\geq0$. From the singular value decomposition $A=U\Sigma V^\top$ ($U$, $V$ orthogonal, $\Sigma$ diagonal),

$$
\|A\|_2=\sigma_1,\qquad
\|A\|_F^2=\operatorname{tr}(A^\top A)=\sum_k\sigma_k^2.
$$

<details class="proof"><summary>Derivation</summary>

First, the facts we need. In the singular value decomposition $A=U\Sigma V^\top$, $U\in\mathbb R^{m\times m}$ and $V\in\mathbb R^{n\times n}$ are orthogonal ($U^\top U=I$, $V^\top V=VV^\top=I$), and $\Sigma$ is an $m\times n$ rectangular diagonal matrix with diagonal entries $\sigma_1\geq\sigma_2\geq\cdots\geq0$. Orthogonal matrices preserve Euclidean length: $\|Uz\|_2^2=z^\top U^\top Uz=z^\top z=\|z\|_2^2$.

**Spectral norm.**

Step 1. Let $y=V^\top x$. $V^\top$ is also orthogonal, so $\|y\|_2=\|x\|_2$; and since $V$ is invertible, $y$ ranges over all unit vectors as $x$ does.

Step 2. $Ax=U\Sigma V^\top x=U(\Sigma y)$. $U$ preserves length, so $\|Ax\|_2=\|\Sigma y\|_2$.

Step 3. Entry $k$ of $\Sigma y$ is $\sigma_ky_k$ (entries beyond the diagonal are zero), so

$$
\|\Sigma y\|_2^2=\sum_k\sigma_k^2y_k^2\leq\sigma_1^2\sum_ky_k^2=\sigma_1^2\|y\|_2^2=\sigma_1^2\|x\|_2^2 ,
$$

where the inequality uses $\sigma_k^2\leq\sigma_1^2$ for every $k$. Hence $\|Ax\|_2\leq\sigma_1\|x\|_2$, that is, $\|A\|_2\leq\sigma_1$.

Step 4. Take $y=e_1$, that is, $x=Ve_1=v_1$ (the first column of $V$, the first right singular vector). Then $\|\Sigma y\|_2=\sigma_1$. The bound is attained, so $\|A\|_2=\sigma_1$.

**Frobenius norm.**

Step 1. Entry $(j,j)$ of $A^\top A$ is $(A^\top A)_{jj}=\sum_ia_{ij}a_{ij}=\sum_ia_{ij}^2$, the squared length of column $j$. Summing over $j$,

$$
\operatorname{tr}(A^\top A)=\sum_j\sum_ia_{ij}^2=\|A\|_F^2 .
$$

Step 2. Substitute the SVD: $A^\top A=V\Sigma^\top U^\top U\Sigma V^\top=V(\Sigma^\top\Sigma)V^\top$, where $\Sigma^\top\Sigma$ is $n\times n$ diagonal with entries $\sigma_k^2$.

Step 3. Use the cyclic property of the trace, $\operatorname{tr}(XY)=\operatorname{tr}(YX)$:

$$
\operatorname{tr}(A^\top A)=\operatorname{tr}\big(V(\Sigma^\top\Sigma)V^\top\big)=\operatorname{tr}\big((\Sigma^\top\Sigma)V^\top V\big)=\operatorname{tr}(\Sigma^\top\Sigma)=\sum_k\sigma_k^2 .
$$

**Why the image of the unit circle is an ellipse with the singular values as semiaxes.** Take the $2\times2$ case with $\sigma_2>0$. Write a unit input as $x=Vy$ with $\|y\|_2=1$; the output is $Ax=U\Sigma y$. In coordinates along the columns $u_1,u_2$ of $U$, the output is $z=U^\top Ax=\Sigma y=(\sigma_1y_1,\ \sigma_2y_2)$. From $y_1^2+y_2^2=1$,

$$
\frac{z_1^2}{\sigma_1^2}+\frac{z_2^2}{\sigma_2^2}=1 ,
$$

an ellipse with semiaxis $\sigma_1$ along $u_1$ and $\sigma_2$ along $u_2$. The longest semiaxis comes from $y=e_1$, the same input that attains the spectral norm.

</details>

So the spectral norm looks only at the **largest** semiaxis, and the Frobenius norm at the **sum of squared** semiaxis lengths. From $\sigma_1^2\leq\sum_k\sigma_k^2\leq r\sigma_1^2$ (with $r$ the rank, the number of nonzero singular values) we get the following.

<div class="key" id="r1">

A matrix's induced $L_2$ norm (the spectral norm) is its largest singular value $\sigma_1$, and its Frobenius norm is $\sqrt{\sum_k\sigma_k^2}$. For a nonzero matrix of rank $r$,

$$
\|A\|_2\leq\|A\|_F\leq\sqrt r\,\|A\|_2 .
$$

</div>

<details class="proof"><summary>Derivation: the inequality between the two norms</summary>

Let $A\neq0$ have rank $r$ and nonzero singular values $\sigma_1\geq\cdots\geq\sigma_r>0$; the rest are zero, so $\|A\|_F^2=\sum_{k=1}^r\sigma_k^2$.

Left side: $\sum_{k=1}^r\sigma_k^2\geq\sigma_1^2$, since the right-hand side is just the first term and the other terms are nonnegative. Taking square roots, $\|A\|_F\geq\sigma_1=\|A\|_2$.

Right side: each term satisfies $\sigma_k^2\leq\sigma_1^2$ and there are $r$ terms, so $\sum_{k=1}^r\sigma_k^2\leq r\sigma_1^2$. Taking square roots, $\|A\|_F\leq\sqrt r\,\|A\|_2$.

The left inequality is an equality exactly when $r=1$, the right one exactly when all nonzero singular values are equal. For example, all $n$ singular values of $I_n$ are 1, and $\|I_n\|_F=\sqrt n=\sqrt n\,\|I_n\|_2$.

</details>

#### Compare their unit balls on a matrix slice

A $2\times2$ matrix lives in a four-dimensional space of entries. We can draw a two-dimensional slice by restricting it to $A=\operatorname{diag}(a,b)$:

$$
\|A\|_2=\max(|a|,|b|),\qquad
\|A\|_F=\sqrt{a^2+b^2}.
$$

<details class="proof"><summary>Derivation: the two norms of a diagonal matrix</summary>

The Frobenius norm follows from the definition: the only nonzero entries are $a$ and $b$, so $\|A\|_F=\sqrt{a^2+b^2}$.

Spectral norm: for any $x=(x_1,x_2)^\top$, $Ax=(ax_1,\ bx_2)^\top$, so

$$
\|Ax\|_2^2=a^2x_1^2+b^2x_2^2\leq\max(a^2,b^2)\,(x_1^2+x_2^2)=\max(a^2,b^2)\,\|x\|_2^2 .
$$

If $\lvert a\rvert\geq\lvert b\rvert$, $x=e_1$ gives $\|Ax\|_2=\lvert a\rvert$; otherwise $x=e_2$ gives $\lvert b\rvert$. So $\|A\|_2=\max(\lvert a\rvert,\lvert b\rvert)$. Put differently, the singular values of $\operatorname{diag}(a,b)$ are $\lvert a\rvert$ and $\lvert b\rvert$.

</details>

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

The characteristic polynomial of $A^\top A$ is $\lambda^2-9\lambda+4$ (trace 9, determinant $8-4=4$), and the larger root is the value above. It is the square of the largest singular value. This gives a concrete comparison:

<div class="table-scroll" role="region" aria-label="Numerical matrix comparison" tabindex="0">

| Quantity | Value for this $A$ |
| :--- | :--- |
| Induced matrix $L_1$ | $4$ |
| Induced matrix $L_2$ | $\sqrt{(9+\sqrt{65})/2}\approx2.921$ |
| Induced matrix $L_\infty$ | $3$ |
| Frobenius | $\sqrt{1^2+2^2+0^2+2^2}=3$ |
| Entrywise $L_1$ | $1+2+0+2=5$ |

</div>

<details class="proof"><summary>Derivation: each entry of the table</summary>

**Column and row sums.** Column 1, $(1,0)^\top$, has absolute sum $1$; column 2, $(2,2)^\top$, has $4$. The largest column sum, $4$, is the induced $L_1$ norm. Row 1, $(1,2)$, has absolute sum $3$; row 2, $(0,2)$, has $2$. The largest row sum, $3$, is the induced $L_\infty$ norm.

**$A^\top A$.**

$$
A^\top A=\begin{pmatrix}1&0\\2&2\end{pmatrix}\begin{pmatrix}1&2\\0&2\end{pmatrix}
=\begin{pmatrix}1\cdot1+0\cdot0&1\cdot2+0\cdot2\\2\cdot1+2\cdot0&2\cdot2+2\cdot2\end{pmatrix}
=\begin{pmatrix}1&2\\2&8\end{pmatrix}.
$$

**Eigenvalues.** The characteristic polynomial of a $2\times2$ matrix $M$ is $\det(\lambda I-M)=\lambda^2-\operatorname{tr}(M)\,\lambda+\det M$. Here $\operatorname{tr}=1+8=9$ and $\det=1\cdot8-2\cdot2=4$, so we solve $\lambda^2-9\lambda+4=0$. By the quadratic formula,

$$
\lambda=\frac{9\pm\sqrt{81-16}}{2}=\frac{9\pm\sqrt{65}}{2},\qquad\lambda_1\approx8.531,\quad\lambda_2\approx0.469 .
$$

**Singular values.** Section 3 showed $A^\top A=V(\Sigma^\top\Sigma)V^\top$, so the eigenvalues of $A^\top A$ are the $\sigma_k^2$. Hence $\sigma_1=\sqrt{\lambda_1}\approx2.921$ and $\sigma_2=\sqrt{\lambda_2}\approx0.685$.

**Two checks.** $\sigma_1^2+\sigma_2^2=\lambda_1+\lambda_2=9$, matching $\|A\|_F^2=1+4+0+4=9$; and $\sigma_1\sigma_2=\sqrt{\lambda_1\lambda_2}=\sqrt4=2$, matching $\lvert\det A\rvert=\lvert1\cdot2-2\cdot0\rvert=2$.

</details>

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

Minimizing the right-hand side directly walks along $-g$ forever, because a linear function has no lower bound. But the approximation is only trustworthy near $w$, so every update rule first has to decide how far to trust this linear model.

#### Two definitions

Given a norm $\|\cdot\|$ (called a "ruler" below), its **dual norm** is

$$
\|g\|_*:=\max_{\|d\|\leq1}\langle g,d\rangle ,
$$

the largest inner product $g$ can have with a step of unit size. The definition immediately gives $\langle g,\Delta\rangle\geq-\|g\|_*\|\Delta\|$: a step of size $\|\Delta\|$ under this ruler decreases the first-order term by at most $\|g\|_*\|\Delta\|$.

<details class="proof"><summary>Derivation: three properties of the dual norm</summary>

Three properties are used repeatedly below. All follow from the definition $\|g\|_*=\max_{\|d\|\leq1}\langle g,d\rangle$. (The maximum exists because the unit ball is closed and bounded and $\langle g,d\rangle$ is continuous in $d$.)

**(1) $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$.** For $\Delta=0$ both sides are 0. For $\Delta\neq0$, $d=\Delta/\|\Delta\|$ has $\|d\|=1$, so $\langle g,d\rangle\leq\|g\|_*$. Multiplying both sides by $\|\Delta\|>0$ and using linearity of the inner product gives $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$.

**(2) $\langle g,\Delta\rangle\geq-\|g\|_*\|\Delta\|$.** Apply (1) to $-\Delta$. A norm satisfies $\|-\Delta\|=\|\Delta\|$, so $\langle g,-\Delta\rangle\leq\|g\|_*\|\Delta\|$, that is, $-\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$. This is the inequality in the text.

**(3) $\min_{\|d\|\leq1}\langle g,d\rangle=-\|g\|_*$.** The unit ball is symmetric about the origin ($\|d\|\leq1$ if and only if $\|-d\|\leq1$), so replacing $d$ by $-d$ leaves the feasible set unchanged:

$$
\min_{\|d\|\leq1}\langle g,d\rangle=\min_{\|d\|\leq1}\langle g,-d\rangle=-\max_{\|d\|\leq1}\langle g,d\rangle=-\|g\|_* .
$$

Also, $\|g\|_*>0$ when $g\neq0$: take $d=g/\|g\|$, so that $\langle g,d\rangle=\|g\|_2^2/\|g\|>0$.

</details>

The gradient is **$L$-Lipschitz** under this ruler if $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$: moving the parameters by $\|a-b\|$ changes the gradient by at most $L$ times that. The larger $L$, the more curved the loss.

#### The penalty stands in for the curvature we ignored

If the gradient is $L$-Lipschitz, then for every $\Delta$,

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac{L}{2}\|\Delta\|^2.
$$

The right-hand side is an **upper bound** on the true loss: the linear term buys the decrease, and the quadratic term bounds how wrong the linear approximation can be. Minimizing this bound guarantees that the true loss goes down.

<details class="proof">
<summary>Proof</summary>

Assume $\mathcal L$ is differentiable and its gradient satisfies $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$.

Step 1. Reduce to a function of one variable. Let $\varphi(\tau)=\mathcal L(w+\tau\Delta)$ for $\tau\in[0,1]$. By the chain rule, $\varphi'(\tau)=\langle\nabla\mathcal L(w+\tau\Delta),\Delta\rangle$.

Step 2. By the fundamental theorem of calculus,

$$
\mathcal L(w+\Delta)-\mathcal L(w)=\varphi(1)-\varphi(0)=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta),\Delta\rangle\,d\tau .
$$

Step 3. Subtract the linear term. Since $\langle g,\Delta\rangle=\int_0^1\langle g,\Delta\rangle\,d\tau$,

$$
\mathcal L(w+\Delta)-\mathcal L(w)-\langle g,\Delta\rangle=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta)-g,\,\Delta\rangle\,d\tau .
$$

Step 4. Bound the integrand pointwise. Let $h_\tau=\nabla\mathcal L(w+\tau\Delta)-g$. By property (1) of the dual norm, $\langle h_\tau,\Delta\rangle\leq\|h_\tau\|_*\|\Delta\|$. By the Lipschitz condition (with $a=w+\tau\Delta$, $b=w$, and $g=\nabla\mathcal L(w)$), $\|h_\tau\|_*\leq L\|\tau\Delta\|=L\tau\|\Delta\|$. Together,

$$
\langle h_\tau,\Delta\rangle\leq L\tau\|\Delta\|^2 .
$$

Step 5. Integrate: $\int_0^1L\tau\|\Delta\|^2\,d\tau=\tfrac L2\|\Delta\|^2$. Substituting into Step 3 and rearranging,

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac L2\|\Delta\|^2 .
$$

</details>

<div class="key" id="r2">

A norm is the ruler that measures how far a step goes. Under a ruler in which the gradient is $L$-Lipschitz, $\langle g,\Delta\rangle+\frac L2\|\Delta\|^2$ bounds the change in loss. A good ruler is one with a small $L$, under which the loss looks smooth: the same loss can be sharply curved under one ruler and fairly flat under another.

</div>

#### The learning rate is the size of the budget

Given a ruler $\|\cdot\|$, there are two common ways to limit a step. A **hard budget** caps the step at radius $r$:

$$
\min_{\|\Delta\|\leq r}\;\langle g,\Delta\rangle.
$$

A **penalty** is the upper bound above, with $L$ replaced by a tunable $1/\eta$:

$$
\min_{\Delta}\;\Bigl\{\langle g,\Delta\rangle+\frac{1}{2\eta}\|\Delta\|^2\Bigr\}.
$$

Here $r$ and $\eta$ are two ways of writing the **learning rate**. They decide how far to go; the norm decides which way. Define the best direction under a unit budget,

$$
d^\star\in\underset{\|d\|\leq1}{\operatorname{argmin}}\;\langle g,d\rangle,
\qquad\langle g,d^\star\rangle=-\|g\|_*,
$$

where the second equality is property (3) of the dual norm above.

<div class="key" id="r3">

Both versions step along the same direction $d^\star$:

$$
\Delta^\star_r=r\,d^\star,\qquad\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star.
$$

The direction is set by the ruler alone and does not depend on the learning rate. The hard budget always steps exactly $r$; the penalty steps $\eta\|g\|_*$, so a larger gradient means a longer step.

</div>

<details class="proof">
<summary>Proof</summary>

Assume $g\neq0$ (for $g=0$ both problems are solved by $\Delta=0$). By property (3) of the dual norm, $\langle g,d^\star\rangle=-\|g\|_*<0$.

**Step 1: $\|d^\star\|=1$.** Suppose $\|d^\star\|<1$. Since $\langle g,d^\star\rangle\neq0$, $d^\star\neq0$. Let $\tilde d=d^\star/\|d^\star\|$. It is still in the unit ball, and $\langle g,\tilde d\rangle=\langle g,d^\star\rangle/\|d^\star\|<\langle g,d^\star\rangle$ (dividing a negative number by a positive number below 1 makes it more negative), contradicting that $d^\star$ is a minimizer.

**Step 2: split a step into length and direction.** Take any $\Delta$ and let $t=\|\Delta\|\geq0$. By property (2) of the dual norm,

$$
\langle g,\Delta\rangle\geq-t\,\|g\|_* .
$$

For $\Delta=t\,d^\star$ we have $\|t\,d^\star\|=t$ and $\langle g,t\,d^\star\rangle=t\langle g,d^\star\rangle=-t\|g\|_*$, so equality holds. For every fixed length $t$ the best direction is $d^\star$, and only $t$ remains to be chosen.

**Step 3: hard budget.** The constraint is $t\leq r$. The objective is $\geq-t\|g\|_*\geq-r\|g\|_*$, where the second inequality uses $t\leq r$ and $\|g\|_*>0$. $\Delta=r\,d^\star$ attains $-r\|g\|_*$, so $\Delta^\star_r=r\,d^\star$.

**Step 4: penalty.** The objective is $\geq-t\|g\|_*+\dfrac{t^2}{2\eta}$, with equality at $\Delta=t\,d^\star$. Completing the square,

$$
-t\|g\|_*+\frac{t^2}{2\eta}=\frac{1}{2\eta}\big(t-\eta\|g\|_*\big)^2-\frac{\eta}{2}\|g\|_*^2 ,
$$

which is smallest at $t=\eta\|g\|_*$, with minimum $-\tfrac\eta2\|g\|_*^2$. So $\Delta^\star_\eta=\eta\|g\|_*\,d^\star$.

**Step 5: guaranteed decrease.** If $\eta\leq1/L$, then $\tfrac L2\leq\tfrac1{2\eta}$. Substituting into the bound of Result 2,

$$
\begin{aligned}
\mathcal L(w+\Delta^\star_\eta)&\leq\mathcal L(w)+\langle g,\Delta^\star_\eta\rangle+\frac{L}{2}\|\Delta^\star_\eta\|^2\\
&\leq\mathcal L(w)+\langle g,\Delta^\star_\eta\rangle+\frac{1}{2\eta}\|\Delta^\star_\eta\|^2\\
&=\mathcal L(w)-\frac{\eta}{2}\|g\|_*^2 ,
\end{aligned}
$$

where the last equality is the minimum computed in Step 4.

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

Here $e_k$ has a one in coordinate $k$ and zeros elsewhere, and $\operatorname{sign}$ acts coordinatewise.

<div class="key" id="r4">

Under the $L_2$ ruler the best direction is the negative gradient; under $L_\infty$ it is the sign of the negative gradient; under $L_1$ it moves only along the coordinate with the largest gradient magnitude.

</div>

Intuitively:

- The $L_2$ unit ball is round, so the best direction is the negative gradient itself.
- $L_\infty$ lets every coordinate move its full amount independently, so every coordinate moves fully downhill and only the sign of the gradient survives.
- $L_1$ makes all coordinates share one budget, and the best use of it is to spend everything on the coordinate with the largest gradient magnitude.

<details class="proof">
<summary>Proof</summary>

Each case has two steps: a lower bound that holds for every unit step, then a $d$ that attains it. The absolute value of the bound is the dual norm.

**$L_2$.** By the Cauchy–Schwarz inequality $\lvert\langle g,d\rangle\rvert\leq\|g\|_2\|d\|_2$, every $\|d\|_2\leq1$ gives $\langle g,d\rangle\geq-\|g\|_2\|d\|_2\geq-\|g\|_2$. Take $d=-g/\|g\|_2$: then $\|d\|_2=1$ and $\langle g,d\rangle=-\langle g,g\rangle/\|g\|_2=-\|g\|_2^2/\|g\|_2=-\|g\|_2$. So the dual norm is $\|g\|_2$.

**$L_\infty$.** The constraint $\|d\|_\infty\leq1$ means $\lvert d_i\rvert\leq1$ for every $i$, with no coupling between coordinates. Each term satisfies $g_id_i\geq-\lvert g_i\rvert\lvert d_i\rvert\geq-\lvert g_i\rvert$; summing, $\langle g,d\rangle\geq-\sum_i\lvert g_i\rvert=-\|g\|_1$. With $d_i=-\operatorname{sign}(g_i)$ each term equals $-\lvert g_i\rvert$, which attains the bound. (A coordinate with $g_i=0$ contributes nothing, so any $d_i\in[-1,1]$ works there.) So the dual norm is $\|g\|_1$.

**$L_1$.** Bound each term first: $g_id_i\geq-\lvert g_i\rvert\lvert d_i\rvert\geq-\|g\|_\infty\lvert d_i\rvert$, using $\lvert g_i\rvert\leq\max_j\lvert g_j\rvert=\|g\|_\infty$. Summing,

$$
\langle g,d\rangle\geq-\|g\|_\infty\sum_i\lvert d_i\rvert=-\|g\|_\infty\|d\|_1\geq-\|g\|_\infty .
$$

Pick $k$ with $\lvert g_k\rvert=\|g\|_\infty$ and set $d=-\operatorname{sign}(g_k)e_k$: then $\|d\|_1=1$ and $\langle g,d\rangle=-g_k\operatorname{sign}(g_k)=-\lvert g_k\rvert=-\|g\|_\infty$. So the dual norm is $\|g\|_\infty$. If several coordinates tie for the maximum, splitting the budget among them in any proportion also attains the bound, so the optimum is not unique.

**Example $g=(3,4)^\top$.** $L_2$: $\|g\|_2=\sqrt{9+16}=5$, $d^\star=(-0.6,-0.8)$, $\langle g,d^\star\rangle=-1.8-3.2=-5$. $L_\infty$: $d^\star=(-1,-1)$, $\langle g,d^\star\rangle=-3-4=-7=-\|g\|_1$. $L_1$: $\lvert g_2\rvert=4>\lvert g_1\rvert=3$, so $k=2$, $d^\star=(0,-1)$ and $\langle g,d^\star\rangle=-4=-\|g\|_\infty$.

</details>

<div class="widget" data-widget="steepest">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/steepest-steps-mobile.svg" /><img src="/figures/steepest-steps.svg" alt="For gradient (3,4) and radius one, the L1-optimal step is (0,-1), the L2-optimal step is (-0.6,-0.8), and the L-infinity-optimal step is (-1,-1). Parallel level lines touch each unit ball at those points." width="1200" height="460" loading="lazy" /></picture>
<figcaption>Figure 4. One gradient, three rulers. Gray lines are level sets of 3Δ₁ + 4Δ₂; each colored dashed line passes through the optimum on the corresponding unit ball.</figcaption>
</figure>
</div>

For $g=(3,4)^\top$ the three best directions are $(-0.6,-0.8)$, $(-1,-1)$ and $(0,-1)$, with first-order decreases $5$, $7$ and $4$: exactly the three dual norms. These numbers do not rank the rulers: the three unit balls have different sizes, so "radius one" is not the same budget under each.

#### Coordinate-weighted $L_2$

Give each coordinate its own positive movement cost: let $D$ be a positive diagonal matrix and define $\|\Delta\|_D:=\sqrt{\Delta^\top D\Delta}$. The circle becomes an ellipse, and the larger $D_{ii}$, the more expensive it is to move along coordinate $i$. Now

$$
d^\star=-\frac{D^{-1}g}{\|g\|_{D^{-1}}},\qquad
\|g\|_*=\|g\|_{D^{-1}}=\sqrt{g^\top D^{-1}g}.
$$

In the penalty solution $\Delta^\star_\eta=\eta\|g\|_*d^\star$, the length factor $\|g\|_{D^{-1}}$ cancels.

<div class="key" id="r5">

The coordinate-weighted $L_2$ ruler $\|\Delta\|_D=\sqrt{\Delta^\top D\Delta}$ with a penalty gives

$$
\Delta^\star_\eta=-\eta\,D^{-1}g .
$$

Each coordinate's gradient is divided by its own cost of movement: expensive coordinates move less, cheap ones move more.

</div>

<details class="proof">
<summary>Proof</summary>

Write $D=\operatorname{diag}(D_{11},\ldots,D_{dd})$ with $D_{ii}>0$, $D^{1/2}=\operatorname{diag}(\sqrt{D_{11}},\ldots,\sqrt{D_{dd}})$, and $D^{-1/2}$ for its inverse. All of these matrices are symmetric.

**Step 1: change variables.** Let $u=D^{1/2}\Delta$, so $\Delta=D^{-1/2}u$. Then

$$
\|\Delta\|_D^2=\Delta^\top D\Delta=\Delta^\top D^{1/2}D^{1/2}\Delta=(D^{1/2}\Delta)^\top(D^{1/2}\Delta)=\|u\|_2^2 ,
$$

$$
\langle g,\Delta\rangle=g^\top D^{-1/2}u=(D^{-1/2}g)^\top u=\langle\tilde g,u\rangle,\qquad\tilde g:=D^{-1/2}g .
$$

So minimizing $\langle g,\Delta\rangle$ over $\|\Delta\|_D\leq1$ is the same as minimizing $\langle\tilde g,u\rangle$ over $\|u\|_2\leq1$.

**Step 2: apply the $L_2$ result.** The optimum is $u^\star=-\tilde g/\|\tilde g\|_2$ with minimum $-\|\tilde g\|_2$, where

$$
\|\tilde g\|_2^2=g^\top D^{-1/2}D^{-1/2}g=g^\top D^{-1}g=\|g\|_{D^{-1}}^2 ,
$$

so the dual norm is $\|g\|_*=\|g\|_{D^{-1}}$.

**Step 3: map back to $\Delta$.**

$$
d^\star=D^{-1/2}u^\star=-\frac{D^{-1/2}D^{-1/2}g}{\|g\|_{D^{-1}}}=-\frac{D^{-1}g}{\|g\|_{D^{-1}}} .
$$

**Step 4: the penalty step.** By Result 3,

$$
\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star=\eta\,\|g\|_{D^{-1}}\cdot\Big(-\frac{D^{-1}g}{\|g\|_{D^{-1}}}\Big)=-\eta\,D^{-1}g ,
$$

or, coordinate by coordinate, $\Delta^\star_{\eta,i}=-\eta\,g_i/D_{ii}$.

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

The **nuclear norm** in the table is the sum of the singular values.

<div class="key" id="r6">

The Frobenius ruler shrinks all singular values of the gradient by the same factor and keeps their relative sizes. The spectral ruler replaces every nonzero singular value with 1 and keeps only the singular directions, giving $-UV^\top$.

</div>

This is the vector picture again, applied to singular values: the Frobenius norm is the $L_2$ norm of the singular values, the spectral norm is their $L_\infty$ norm, and the nuclear norm is their $L_1$ norm. Just as $L_\infty$ takes the sign of each coordinate, the spectral norm takes the "sign" of each singular value.

<details class="proof">
<summary>Proof</summary>

**Frobenius.** $\langle G,\Delta W\rangle=\operatorname{tr}(G^\top\Delta W)=\sum_{i,j}G_{ij}\Delta W_{ij}=\langle\operatorname{vec}G,\operatorname{vec}\Delta W\rangle$ and $\|\Delta W\|_F=\|\operatorname{vec}\Delta W\|_2$, so this is the $L_2$ problem on $mn$-dimensional vectors: $d^\star=-G/\|G\|_F$, with dual norm $\|G\|_F$. Substituting $G=\sum_i\sigma_iu_iv_i^\top$,

$$
d^\star=-\sum_i\frac{\sigma_i}{\|G\|_F}\,u_iv_i^\top ,
$$

so the singular directions are unchanged and every singular value is divided by the same number $\|G\|_F=\sqrt{\sum_i\sigma_i^2}$, which keeps their relative sizes.

**Spectral norm, step 1: expand the inner product along singular directions.** Using $G^\top=\sum_i\sigma_iv_iu_i^\top$ and the linearity and cyclic property of the trace,

$$
\langle G,\Delta W\rangle=\operatorname{tr}\Big(\sum_i\sigma_iv_iu_i^\top\Delta W\Big)=\sum_i\sigma_i\operatorname{tr}\big(v_i\,(u_i^\top\Delta W)\big)=\sum_i\sigma_i\,u_i^\top\Delta W\,v_i ,
$$

where the last step uses $\operatorname{tr}(v\,(u^\top M))=\operatorname{tr}((u^\top M)\,v)=u^\top Mv$ (a scalar).

**Step 2: a lower bound on each term.** Let $\|\Delta W\|_2\leq1$. By Cauchy–Schwarz and the definition of the spectral norm,

$$
\lvert u_i^\top\Delta W\,v_i\rvert\leq\|u_i\|_2\,\|\Delta W\,v_i\|_2\leq\|\Delta W\|_2\,\|v_i\|_2\leq1 ,
$$

using $\|u_i\|_2=\|v_i\|_2=1$. So $u_i^\top\Delta Wv_i\geq-1$; multiplying by $\sigma_i>0$ and summing,

$$
\langle G,\Delta W\rangle\geq-\sum_i\sigma_i .
$$

**Step 3: attain the bound.** Let $\Delta W=-UV^\top=-\sum_ju_jv_j^\top$. The columns of $V$ are orthonormal, $v_j^\top v_i=\mathbb 1[i=j]$, so $\Delta W\,v_i=-u_i$ and $u_i^\top\Delta W\,v_i=-u_i^\top u_i=-1$: every term reaches $-1$. It is also feasible: for any $x$, $\|UV^\top x\|_2=\|V^\top x\|_2\leq\|x\|_2$ (the orthonormal columns of $U$ preserve length, and $V^\top x$ holds the coordinates of $x$ in the span of the columns of $V$, so it is no longer than $x$), hence $\|-UV^\top\|_2\leq1$.

**Conclusion.** The optimal direction is $d^\star=-UV^\top$ and the dual norm is the nuclear norm $\sum_i\sigma_i$. When $G$ is rank-deficient, $\Delta W$ can get any extra component in directions orthogonal to the columns of both $U$ and $V$ (as long as its spectral norm stays at most one) without changing the inner product, so the optimum is not unique.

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

<details class="proof"><summary>Derivation: bias correction, and why the first step is close to a sign</summary>

**Unroll $m_t$.** Starting from $m_0=0$ and substituting the recursion repeatedly,

$$
\begin{aligned}
m_t&=(1-\beta_1)g_t+\beta_1m_{t-1}\\
&=(1-\beta_1)g_t+\beta_1(1-\beta_1)g_{t-1}+\beta_1^2m_{t-2}\\
&=\cdots=(1-\beta_1)\sum_{k=1}^t\beta_1^{\,t-k}g_k .
\end{aligned}
$$

The weights sum to a geometric series:

$$
(1-\beta_1)\sum_{k=1}^t\beta_1^{\,t-k}=(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^{\,j}=(1-\beta_1)\cdot\frac{1-\beta_1^t}{1-\beta_1}=1-\beta_1^t .
$$

So even if every gradient equals the same $g$, $m_t=(1-\beta_1^t)\,g$, which is smaller than $g$, most of all for small $t$ (at $t=1$ it is only $(1-\beta_1)g$). Dividing by $1-\beta_1^t$ restores the weights to sum to 1; that is $\widehat m_t$. $v_t$ has the same recursion with $\beta_2$ in place of $\beta_1$ and $g_k^{\odot2}$ in place of $g_k$: $v_t=(1-\beta_2)\sum_{k=1}^t\beta_2^{\,t-k}g_k^{\odot2}$, whose weights sum to $1-\beta_2^t$, so dividing by $1-\beta_2^t$ gives $\widehat v_t$.

**First step.** At $t=1$, $m_1=(1-\beta_1)g_1$ and $\widehat m_1=m_1/(1-\beta_1)=g_1$; $v_1=(1-\beta_2)g_1^{\odot2}$ and $\widehat v_1=g_1^{\odot2}$, so $\sqrt{\widehat v_{1,i}}=\lvert g_{1,i}\rvert$. Substituting into the update,

$$
\Delta_{1,i}=-\eta_1\,\frac{g_{1,i}}{\lvert g_{1,i}\rvert+\varepsilon}.
$$

When $\lvert g_{1,i}\rvert\gg\varepsilon$ the fraction is close to $g_{1,i}/\lvert g_{1,i}\rvert=\operatorname{sign}(g_{1,i})$.

</details>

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

<div class="key" id="r7">

SGD, Adam and Muon are three sets of choices in one framework: SGD is an $L_2$ ruler with a penalty, Adam a weighted $L_2$ ruler built from gradient history with a penalty, and Muon a spectral ruler with a hard budget. They differ in the ruler, the step rule, and the signal the ruler acts on.

</div>

The whole chain is: the linear model is only locally trustworthy → limit the step with a ruler → the ruler sets the direction and the learning rate sets the length → the optimizer decides what signal the ruler acts on. The table compares those choices; it does not rank training performance.

Finally, this is still a local calculation. The upper-bound guarantee holds only when the gradient really is $L$-smooth and $\eta\leq1/L$. A minibatch gradient need not decrease the full-data loss, and momentum need not decrease the current batch's loss. The norm argument explains where a step comes from; how it behaves at finite step sizes still has to be checked by experiment.
