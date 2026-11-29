---
tocDepth: 3
widgets: cfg
title: "What CFG Actually Amplifies"
description: "Deriving classifier-free guidance from Bayes' rule, why it does not sample the distribution it claims to, and the fixes, multi-condition versions and CFG-free training methods that followed. Every figure can be dragged."
---

Nearly every text-to-image inference script has the line $v = v_u + w\,(v_c - v_u)$, with $w$ usually set between 4 and 7.5. The usual explanation is that it "makes the image follow the prompt more closely". But which distribution does it actually make the model sample from? Why does a large $w$ oversaturate images and reduce diversity? And why do some codebases set the scale to 0 and get something other than unconditional generation?

This article derives CFG from Bayes' rule, then looks at where it goes wrong in theory, which part each later method fixes, and finally multi-condition guidance and training methods that do without CFG. All toy models here are Gaussian mixtures with closed-form scores and velocity fields, so every interactive figure is computed exactly in the browser, with no trained network.

The main results are in numbered boxes. Derivations are collapsed by default; click to expand.

<div class="note">

**Summary**

1. At each fixed noise level, CFG samples $p_t(x)\,p_t(c\mid x)^w$: it amplifies only how well the image matches the condition ([Result 1](#r1)), which is the same as rewarding pointwise mutual information and penalizing "typical" images ([Result 2](#r2)).
2. The tilts at different noise levels are inconsistent with each other, so what CFG strings together is more extreme than $p_0(x)\,p_0(c\mid x)^w$, and most of the diversity loss comes from this ([Result 3](#r3)). At high noise the implicit classifier is nearly flat ([Result 4](#r4)).
3. The benefit of CFG mixes condition alignment with quality correction; autoguidance keeps only the latter ([Result 5](#r5)).
4. BAGEL's nested multi-condition CFG makes the effective text strength $w_Iw_T$ and adds a factor that penalizes ignoring the source image ([Result 6](#r6)); in its code, a scale of 0 is not unconditional generation ([Result 7](#r7)).
5. Training guidance into the model saves only inference compute and inherits the bias of Section 3 unchanged ([Result 8](#r8)).

</div>

**Notation.** $s_u=\nabla_x\log p_t(x)$ is the unconditional score, $s_c=\nabla_x\log p_t(x\mid c)$ the conditional score, and $t$ the noise level. $w$ follows the Stable Diffusion convention: $w=0$ is unconditional generation and $w=1$ is plain conditional generation. Ho & Salimans write $(1+w)\epsilon_c-w\epsilon_u$, so their $w=0$ is $w=1$ here; convert when reading the paper.

## 1. From Bayes' rule to CFG

### 1.1 CFG amplifies the match

By Bayes' rule,

$$
p_t(x\mid c)=\frac{p_t(x)\,p_t(c\mid x)}{p(c)} .
$$

$p(c)$ does not depend on $x$, so taking logs and the gradient in $x$ gives

$$
\nabla_x\log p_t(c\mid x)=s_c-s_u .
$$

The difference term in CFG is exactly the gradient of this "implicit classifier". Substituting into the CFG formula:

$$
s_{\mathrm{CFG}}=s_u+w\,(s_c-s_u)=\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x).
$$

<div class="key" id="r1">

At each fixed $t$, the CFG score is the score of the density

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x)\,p_t(c\mid x)^{w}.
$$

The exponent on $p_t(x)$ stays at 1; only the match between image and condition, $p_t(c\mid x)$, is raised to the power $w$.

</div>

<details class="derive"><summary>Derivation: which density the CFG score belongs to</summary>

**Step 1, Bayes' rule.** Noise is added only to the image and does not change the distribution of the condition, so the denominator is $p(c)$, independent of $t$:

$$
p_t(x\mid c)=\frac{p_t(x)\,p_t(c\mid x)}{p(c)} .
$$

**Step 2, take logs.** Products and quotients become sums and differences:

$$
\log p_t(x\mid c)=\log p_t(x)+\log p_t(c\mid x)-\log p(c).
$$

**Step 3, take the gradient in $x$.** $\log p(c)$ does not depend on $x$, so its gradient is 0. The left side is $s_c$ and the first term on the right is $s_u$:

$$
s_c=s_u+\nabla_x\log p_t(c\mid x)\quad\Longrightarrow\quad\nabla_x\log p_t(c\mid x)=s_c-s_u .
$$

**Step 4, substitute into CFG.** $s_u+w\,(s_c-s_u)=\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x)$.

**Step 5, combine into one log.** Using $w\log a=\log a^w$, $\log a+\log b=\log(ab)$ and linearity of the gradient:

$$
\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x)=\nabla_x\log\big[p_t(x)\,p_t(c\mid x)^w\big].
$$

**Step 6, normalize.** $p_t(x)\,p_t(c\mid x)^w$ does not integrate to 1 in general. Let $Z_t=\int p_t(x)\,p_t(c\mid x)^w\,dx$. Since $0\le p_t(c\mid x)\le1$, for $w\ge0$ we have $p_t(c\mid x)^w\le1$, so the integrand is at most $p_t(x)$ and $Z_t\le1$ is finite. $\tilde p_t=p_t(x)\,p_t(c\mid x)^w/Z_t$ is a valid density; $Z_t$ does not depend on $x$, so $\nabla_x\log Z_t=0$ and its score is exactly the CFG score.

</details>


### 1.2 Why not just sharpen the conditional

A more "naive" idea is to raise the conditional itself to a power, that is, temperature scaling $p_t(x\mid c)^w$. Expanding,

$$
p_t(x\mid c)^w\;\propto\;p_t(x)^{w}\,p_t(c\mid x)^{w},
$$

so the image prior $p_t(x)$ is sharpened as well. A discrete example with three candidates shows the difference. Let the prompt be "a red cat sitting on the moon", with the prior $p(x)$ and the match $p(c\mid x)$ of the three candidate images shown in the left column below.

<figure class="cw-fig">
<div class="cw" data-widget="bars">This interactive figure needs JavaScript.</div>
<figcaption>Drag w. Sharpening the conditional only makes candidates that were already likely more dominant and never changes their order; CFG pushes C, which has a low prior but matches the prompt well, to the top.</figcaption>
</figure>

Temperature scaling is a monotone transform: it only makes the model more confident in what it already believed. CFG changes how much weight the model gives the condition when it judges. That is why CFG makes images that are rare in the training set but fit the prompt well much easier to generate.

<details class="derive"><summary>Derivation: what each kind of amplification does to the three candidates</summary>

**Step 1, expanding temperature scaling.** $p_t(x\mid c)^w=\big(p_t(x)\,p_t(c\mid x)/p(c)\big)^w=p(c)^{-w}\,p_t(x)^w\,p_t(c\mid x)^w$, and the constant $p(c)^{-w}$ cancels on normalization.

**Step 2, temperature scaling keeps the ranking.** For any two candidates $x_1,x_2$,

$$
\frac{p(x_1\mid c)^w}{p(x_2\mid c)^w}=\left(\frac{p(x_1\mid c)}{p(x_2\mid c)}\right)^{w}.
$$

For $w>0$, $y\mapsto y^w$ is increasing and $1^w=1$: a ratio above 1 stays above 1, only further from 1. The more probable candidate becomes more probable, and the ranking does not change.

**Step 3, the CFG ratio.**

$$
\frac{\tilde p(x_1)}{\tilde p(x_2)}=\frac{p(x_1)}{p(x_2)}\left(\frac{p(c\mid x_1)}{p(c\mid x_2)}\right)^{w}.
$$

The prior ratio is fixed while the match ratio grows exponentially in $w$. If $x_1$ matches better, it comes first once $w$ is large enough, however small its prior.

**Step 4, the numbers in the figure.** Prior $p(x)=(0.8,\,0.15,\,0.05)$, match $p(c\mid x)=(0.05,\,0.3,\,0.9)$, and $w=4$.

- Original conditional: $p(x)\,p(c\mid x)=(0.04,\,0.045,\,0.045)$, sum $0.13$, normalized $(0.31,\,0.35,\,0.35)$.
- Temperature scaling: $(0.04^4,\,0.045^4,\,0.045^4)=(2.56,\,4.10,\,4.10)\times10^{-6}$, normalized $(0.24,\,0.38,\,0.38)$. A drops; B and C were tied and are still tied.
- CFG: $p(x)\,p(c\mid x)^4=(0.8\times6.25\times10^{-6},\;0.15\times0.0081,\;0.05\times0.656)=(5.0\times10^{-6},\;1.2\times10^{-3},\;0.033)$, normalized to about $(0.0001,\,0.036,\,0.964)$. C alone is first.

</details>


## 2. Three readings of one formula

### 2.1 Pointwise mutual information

Substituting $p_t(c\mid x)=p_t(x\mid c)\,p(c)/p_t(x)$,

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}.
$$

The ratio in parentheses measures how much the condition raises this image's relative probability. Its log,

$$
\log\frac{p_t(x\mid c)}{p_t(x)}=\log\frac{p_t(c\mid x)}{p(c)},
$$

is exactly the pointwise mutual information (PMI) between $x$ and $c$. So CFG can be read as rewarding PMI on top of the original conditional, with strength $w-1$. A high-probability image is not necessarily related to the condition; dividing by $p_t(x)$ removes that part.

<details class="derive"><summary>Derivation: from the product form to the PMI form</summary>

**Step 1, rewrite the match with Bayes' rule.** $p_t(c\mid x)=p_t(x\mid c)\,p(c)/p_t(x)$.

**Step 2, substitute into the product form.**

$$
p_t(x)\,p_t(c\mid x)^w=p_t(x)\cdot\frac{p_t(x\mid c)^w\,p(c)^w}{p_t(x)^w}=p(c)^w\cdot\frac{p_t(x\mid c)^w}{p_t(x)^{w-1}} .
$$

$p(c)^w$ does not depend on $x$ and cancels on normalization. This step also gives the negative-exponent form of Section 2.2.

**Step 3, pull out one factor of $p_t(x\mid c)$.** Write the power $w$ in the numerator as $1+(w-1)$:

$$
\frac{p_t(x\mid c)^w}{p_t(x)^{w-1}}=p_t(x\mid c)\cdot\frac{p_t(x\mid c)^{w-1}}{p_t(x)^{w-1}}=p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}.
$$

**Step 4, the ratio is PMI.** Pointwise mutual information is defined as $\mathrm{PMI}(x;c)=\log\frac{p(x,c)}{p(x)\,p(c)}$. The joint factors two ways, $p(x,c)=p(x\mid c)\,p(c)=p(c\mid x)\,p(x)$; substituting each gives

$$
\mathrm{PMI}(x;c)=\log\frac{p(x\mid c)}{p(x)}=\log\frac{p(c\mid x)}{p(c)} .
$$

So $\log\tilde p_t(x\mid c)=\log p_t(x\mid c)+(w-1)\,\mathrm{PMI}_t(x;c)+\text{const}$.

</details>


### 2.2 A negative exponent: CFG penalizes the "typical"

The same expression can be written as

$$
\tilde p_t(x\mid c)\;\propto\;\frac{p_t(x\mid c)^{w}}{p_t(x)^{\,w-1}} .
$$

For $w>1$, $p_t(x)$ sits in the denominator with a negative exponent. CFG does not only reward images that match the condition; it **actively penalizes "typical" images with high unconditional probability**. Here is a one-dimensional example: the data are two equal classes, $p(x)=\tfrac12\mathcal N(-0.75,1)+\tfrac12\mathcal N(0.75,1)$, and the condition $c$ picks the right-hand class.

<figure class="cw-fig">
<div class="cw" data-widget="tilt1d">This interactive figure needs JavaScript.</div>
<figcaption>Blue is the CFG target density, ochre the sharpened conditional. Sharpening only narrows the distribution around 0.75; the CFG peak moves past the peak of p(x|c) itself, away from the other class: at w = 2, 4 and 8 it sits near 1.0, 1.3 and 1.6.</figcaption>
</figure>

<details class="derive"><summary>Derivation: why the peak in the 1D example moves past 0.75</summary>

Let $\mu=0.75$, $p(x\mid c)=\mathcal N(x;\mu,1)$ and $p(x)=\tfrac12\mathcal N(x;-\mu,1)+\tfrac12\mathcal N(x;\mu,1)$. We look only at $t=0$.

**Step 1, score of the conditional.** $\log\mathcal N(x;\mu,1)=-\tfrac12(x-\mu)^2+\text{const}$, whose derivative is $\mu-x$.

**Step 2, score of the mixture.** Expand both squares and pull out the common factor $e^{-(x^2+\mu^2)/2}$:

$$
p(x)=\frac{1}{2\sqrt{2\pi}}\Big(e^{-(x+\mu)^2/2}+e^{-(x-\mu)^2/2}\Big)=\frac{e^{-(x^2+\mu^2)/2}}{2\sqrt{2\pi}}\big(e^{-\mu x}+e^{\mu x}\big)=\frac{e^{-(x^2+\mu^2)/2}}{\sqrt{2\pi}}\cosh(\mu x).
$$

Taking logs, $\log p(x)=-\tfrac{x^2}{2}+\log\cosh(\mu x)+\text{const}$. With $(\log\cosh u)'=\tanh u$ and the chain rule, $\frac{d}{dx}\log p(x)=-x+\mu\tanh(\mu x)$.

**Step 3, score of the CFG target.** By Result 2, $\log\tilde p=w\log p(x\mid c)-(w-1)\log p(x)+\text{const}$, so

$$
\frac{d}{dx}\log\tilde p=w(\mu-x)-(w-1)\big(-x+\mu\tanh(\mu x)\big)=w\mu-x-(w-1)\,\mu\tanh(\mu x).
$$

**Step 4, there is a single peak.** Differentiating once more gives $-1-(w-1)\,\mu^2\,\mathrm{sech}^2(\mu x)$, which is negative everywhere for $w\ge1$. The score is strictly decreasing, has one zero, and $\tilde p$ has one peak.

**Step 5, where the peak is.** The peak is where the score vanishes: $x^*=\mu\big[w-(w-1)\tanh(\mu x^*)\big]$. Solving numerically by bisection gives $x^*\approx1.02,\ 1.31,\ 1.61$ for $w=2,4,8$.

**Step 6, the peak is always to the right of $\mu$.** At $x=\mu$ the score is $w\mu-\mu-(w-1)\mu\tanh(\mu^2)=(w-1)\,\mu\,\big(1-\tanh\mu^2\big)$. For $w>1$ this is positive: the density is still rising at $\mu$, so the peak lies further right.

**Step 7, compare with temperature scaling.** $p(x\mid c)^w\propto e^{-w(x-\mu)^2/2}$ is a Gaussian with mean $\mu$ and variance $1/w$. Its peak stays at $\mu$; it only gets narrower.

</details>


<div class="key" id="r2">

The CFG target density can be written as the conditional times a PMI factor:

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}=\frac{p_t(x\mid c)^{w}}{p_t(x)^{\,w-1}} .
$$

For $w>1$ it rewards PMI on top of the conditional and penalizes "typical" images of high unconditional probability with a negative exponent.

</div>

This is where the usual side effects of high $w$ come from: oversaturated colors, exaggerated contrast, formulaic composition. Such images do not look like an "average picture", the denominator is small, and they get rewarded. A negative prompt replaces the denominator with $p_t(x\mid c_{\mathrm{neg}})^{w-1}$, so what gets pushed down changes from "ordinary images" to "the thing you said you don't want".

Note that "the exponent on $p_t(x)$ stays at 1" holds only in the product form $p_t(x)\,p_t(c\mid x)^w$, because $p_t(c\mid x)$ itself contains $1/p_t(x)$. Written the other way, CFG's exponent on $p_t(x)$ is $1-w$.

### 2.3 Geometry: extrapolating along the difference

$$
s_{\mathrm{CFG}}=s_u+w\,(s_c-s_u)=w\,s_c+(1-w)\,s_u .
$$

The second equality just merges $w\,s_u$ into $s_u$: $s_u+w\,s_c-w\,s_u=w\,s_c+(1-w)\,s_u$. The two coefficients sum to 1, so the result always lies on the line through $s_u$ and $s_c$.


CFG does not lengthen the conditional score. It moves along the line from $s_u$ toward $s_c$:

- $w=0$: unconditional generation;
- $0<w<1$: interpolation between the two;
- $w=1$: plain conditional generation;
- $w>1$: extrapolation past $s_c$, putting extra weight on the condition.

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="geometry" data-t="0.35">This interactive figure needs JavaScript.</div>
<figcaption>A two-dimensional mixture of three classes; the blue class has two sub-modes. Drag the white dot to see the three arrows at that point; the shading is p_t(c|x). All arrows are scaled by the same t-dependent factor. Moving from inside the target class toward the other classes, s_c and s_u differ more and more: the difference is ∇log p_t(c|x), longest where p_t(c|x) is near 0, not at the border. Near the border, a slightly larger w already points the CFG arrow away from all the data.</figcaption>
</figure>

## 3. CFG does not sample the distribution it claims to

### 3.1 Noising and tilting do not commute

Result 1 holds only "at each fixed $t$". The problem is that the densities $p_t(x)\,p_t(c\mid x)^w$ at different noise levels are not the marginals of one diffusion process. In other words, the end point of CFG sampling is **not** $p_0(x)\,p_0(c\mid x)^w$.

One line of Jensen's inequality explains why. Given $x_0$, $x_t$ only adds noise that is independent of $c$, so

$$
p_t(c\mid x_t)=\mathbb E\big[\,p_0(c\mid x_0)\;\big|\;x_t\,\big].
$$

To actually sample $q_0\propto p_0(x_0)\,p_0(c\mid x_0)^w$, each noise level needs the noised marginal of $q_0$:

$$
q_t(x_t)\;\propto\;p_t(x_t)\;\mathbb E\big[\,p_0(c\mid x_0)^{w}\;\big|\;x_t\,\big],
$$

whereas CFG uses

$$
\tilde p_t(x_t)\;\propto\;p_t(x_t)\;\Big(\mathbb E\big[\,p_0(c\mid x_0)\;\big|\;x_t\,\big]\Big)^{w}.
$$

<details class="derive"><summary>Derivation: where these two expressions come from, and why the endpoint is wrong</summary>

**Setup.** Generation is a chain $c\to x_0\to x_t$: first the condition, then a clean image from $p_0(x_0\mid c)$, then noise from $p(x_t\mid x_0)$. The noising kernel looks only at $x_0$, not at $c$.

**Step 1: $p_t(c\mid x_t)$ is a posterior average.** Expand over $x_0$ by total probability, then use the product rule:

$$
p_t(c\mid x_t)=\int p(c,x_0\mid x_t)\,dx_0=\int p(c\mid x_0,x_t)\,p(x_0\mid x_t)\,dx_0 .
$$

Once $x_0$ is given, $x_t$ carries no further information about $c$. Checking with Bayes: $p(c\mid x_0,x_t)=\dfrac{p(x_t\mid x_0,c)\,p(c\mid x_0)}{p(x_t\mid x_0)}$, and since the kernel ignores $c$, $p(x_t\mid x_0,c)=p(x_t\mid x_0)$; cancelling leaves $p(c\mid x_0,x_t)=p_0(c\mid x_0)$. Substituting back:

$$
p_t(c\mid x_t)=\int p_0(c\mid x_0)\,p(x_0\mid x_t)\,dx_0=\mathbb E\big[p_0(c\mid x_0)\mid x_t\big].
$$

**Step 2: the noised marginal of $q_0$.** The target is $q_0(x_0)=p_0(x_0)\,p_0(c\mid x_0)^w/Z$. With the same kernel:

$$
q_t(x_t)=\int q_0(x_0)\,p(x_t\mid x_0)\,dx_0=\frac1Z\int p_0(c\mid x_0)^w\;p_0(x_0)\,p(x_t\mid x_0)\,dx_0 .
$$

By Bayes, $p_0(x_0)\,p(x_t\mid x_0)=p(x_0,x_t)=p_t(x_t)\,p(x_0\mid x_t)$. Substitute and move $p_t(x_t)$, which does not involve $x_0$, outside the integral:

$$
q_t(x_t)=\frac{p_t(x_t)}{Z}\int p_0(c\mid x_0)^w\,p(x_0\mid x_t)\,dx_0=\frac{p_t(x_t)}{Z}\,\mathbb E\big[p_0(c\mid x_0)^w\mid x_t\big].
$$

**Step 3: the density CFG uses at noise level $t$.** Substituting Step 1 into Result 1: $\tilde p_t(x_t)\propto p_t(x_t)\,p_t(c\mid x_t)^w=p_t(x_t)\big(\mathbb E[p_0(c\mid x_0)\mid x_t]\big)^w$.

**Step 4: the ratio.** Let $Y=p_0(c\mid x_0)$. Given $x_t$, $x_0$ follows the posterior $p(x_0\mid x_t)$, so $Y$ is a random variable in $[0,1]$. Dividing Step 2 by Step 3, $p_t(x_t)$ cancels:

$$
\frac{q_t(x_t)}{\tilde p_t(x_t)}\;\propto\;\frac{\mathbb E[Y^w\mid x_t]}{\big(\mathbb E[Y\mid x_t]\big)^w}=:R_t(x_t).
$$

For $w>1$, $y\mapsto y^w$ is strictly convex on $[0,1]$. Jensen's inequality gives $R_t\ge1$, with equality if and only if $Y$ is almost surely constant under the posterior. When the posterior sits inside one class, $Y$ barely varies and $R_t\approx1$; when it straddles a class boundary, $Y$ varies between 0 and 1 and $R_t>1$. Because $R_t$ varies with $x_t$, $q_t$ and $\tilde p_t$ differ by more than a constant, and their scores differ by $\nabla\log R_t\neq0$.

**Step 5: why the endpoint is wrong.** Driving the probability-flow ODE with the scores of a family $r_t$ yields $r_t$ at every $t$ only if the family satisfies the Fokker–Planck equation of the forward noising process, that is, only if $r_t$ is exactly the noised marginal of $r_0$. For the CFG family, the posterior at $t=0$ is a point mass, $R_0=1$, so $\tilde p_0=q_0$; but the noised marginal of $q_0$ is $q_t$, not $\tilde p_t$. $\{\tilde p_t\}$ fails the condition, and integrating along its scores does not in general end at $q_0$.

Where the condition comes from: under the probability-flow ODE $dx/dt=f-\tfrac12g^2\nabla\log r_t$, the particle density $\rho_t$ obeys the continuity equation $\partial_t\rho=-\nabla\cdot\big(\rho\,(f-\tfrac12g^2\nabla\log r_t)\big)$. Setting $\rho=r_t$ and using $r_t\nabla\log r_t=\nabla r_t$, the right side becomes $-\nabla\cdot(f\,r_t)+\tfrac12g^2\nabla^2 r_t$, which is the right side of the forward Fokker–Planck equation. So $\rho_t=r_t$ for all $t$ if and only if $r_t$ satisfies the forward Fokker–Planck equation, that is, $r_t$ is the noised marginal of $r_0$. The difference between the two panels of the particle figure below is exactly this.

</details>

One is "raise to the power $w$, then average", the other "average, then raise to the power $w$". For $w>1$, $y\mapsto y^w$ is convex, so by Jensen's inequality the first is never smaller than the second, and the two differ whenever the posterior $p(x_0\mid x_t)$ covers regions where the classifier takes different values.

<details class="derive"><summary>An extreme case: perfectly separated classes</summary>

If the classes do not overlap at $t=0$, every clean image belongs to exactly one class and $p_0(c\mid x_0)$ takes only the values 0 and 1.

**Step 1.** Any positive power of 0 or 1 is itself, so $Y^w=Y$.

**Step 2.** Substituting into Step 2 of the derivation above: $q_t(x_t)\propto p_t(x_t)\,\mathbb E[Y\mid x_t]=p_t(x_t)\,p_t(c\mid x_t)$, where the second equality uses Step 1 there.

**Step 3.** By Bayes, $p_t(x_t)\,p_t(c\mid x_t)=p(c)\,p_t(x_t\mid c)$, so

$$
q_t(x_t)\;\propto\;p_t(x_t\mid c).
$$

The true tilted distribution does not depend on $w$: it is just the ordinary conditional.

**Step 4.** CFG uses $\tilde p_t\propto p_t(x_t)\,p_t(c\mid x_t)^w=p(c)\,p_t(x_t\mid c)\cdot p_t(c\mid x_t)^{w-1}$, an extra factor $p_t(c\mid x_t)^{w-1}$ on top of the true target.

**Step 5.** That factor varies a lot across space. Inside class $c$, $p_t(c\mid x_t)\approx1$ and the factor is about 1; at the boundary between two classes, $p_t(c\mid x_t)\approx0.5$ and with $w=4$ the factor is $0.5^3=0.125$. At moderate noise the boundary region is wide, its density is cut to about one eighth, and trajectories are pushed away from the other class early on.

</details>

Chidambaram et al. (2024) prove this rigorously for two classes in one dimension. For $\tfrac12\mathcal N(1,1)+\tfrac12\mathcal N(-1,1)$, the guided probability-flow ODE gives $\tilde x\ge\sqrt w$ with probability $1-e^{-\Omega(w)}$; for compactly supported, disjoint classes, samples concentrate near the **edge of the class support farthest from the other class**. They also prove that with any nonzero score error, a large enough $w$ pushes samples out of the support. (They follow the Ho & Salimans notation, in which the tilt exponent is $1+w$.) The proofs are long; see the paper.

The particle animation below shows this. On the left is what CFG actually samples along the ODE; on the right are exact samples of $p_0(x)\,p_0(c\mid x)^w$ drawn on a fine grid. Both use the same closed-form model.

<figure class="cw-fig">
<div class="cw" data-widget="particles">This interactive figure needs JavaScript.</div>
<figcaption>The blue class has two sub-modes: the top-left one far from the other classes, the middle one close to orange and green. At w = 4, CFG almost completely drops the middle sub-mode (far : near = 100 : 0) while the exact tilted distribution stays near 50 : 50; at w = 10, half of the CFG samples land beyond 3σ of the data, and the tilted distribution barely changes.</figcaption>
</figure>

<div class="key" id="r3">

Each CFG step is score ascent on the tilt at one noise level, but these tilts are inconsistent with each other, and strung together they do not give $p_0(x)\,p_0(c\mid x)^w$. The actual result is more extreme than the tilted distribution: samples are pushed to edges far from the other classes, and modes near class borders are dropped wholesale. Most of the diversity loss at high $w$ comes from here, not from the tilted distribution itself.

</div>

### 3.2 The implicit classifier is nearly flat at high noise

CFG's difference $s_c-s_u$ is the gradient of an implicit classifier, and that classifier's quality varies a lot across noise levels. The figure below shows $p_t(c\mid x)$ and its gradient field.

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="classifier" data-t="0.8">This interactive figure needs JavaScript.</div>
<figcaption>Drag t from 0.1 to 0.95. At high noise, p_t(c|x) is close to the prior 1/3 over the whole plane, the gradient gets short, and it points in nearly the same direction everywhere. Multiplying it by w then adds no information about c; it just translates the whole cloud of samples in one direction.</figcaption>
</figure>

<div class="key" id="r4">

At high noise, the implicit classifier $p_t(c\mid x)$ is close to the prior everywhere, and its gradient is short and nearly uniform in direction. Multiplying by $w$ then adds no information about $c$; it only translates the whole cloud of samples in one direction and compresses diversity.

</div>

<details class="derive"><summary>Derivation: the implicit classifier's gradient for a Gaussian mixture</summary>

**Setup.** The toy model's clean data is a Gaussian mixture $p_0(x_0)=\sum_k\pi_k\,\mathcal N(x_0;m_k,\sigma^2I)$, and each component $k$ belongs to one class. Noise is added as $x_t=(1-t)\,x_0+t\,\epsilon$ with $\epsilon\sim\mathcal N(0,I)$, so $t=1$ is pure noise.

**Step 1, each component stays Gaussian after noising.** Multiplying $x_0\sim\mathcal N(m_k,\sigma^2I)$ by $(1-t)$ gives $\mathcal N\big((1-t)m_k,(1-t)^2\sigma^2I\big)$; adding the independent $t\epsilon\sim\mathcal N(0,t^2I)$, means add and variances add:

$$
x_t\mid k\;\sim\;\mathcal N\big((1-t)\,m_k,\;s_t^2I\big),\qquad s_t^2=(1-t)^2\sigma^2+t^2 .
$$

**Step 2, the mixture's score is a posterior-weighted average of component scores.** Let $\mathcal N_k(x)$ be the density from Step 1. $\nabla\log p=\nabla p/p$ and $\nabla\mathcal N_k=\mathcal N_k\,\nabla\log\mathcal N_k$, so

$$
\begin{aligned}
\nabla_x\log p_t(x)&=\frac{\sum_k\pi_k\mathcal N_k(x)\,\nabla\log\mathcal N_k(x)}{\sum_j\pi_j\mathcal N_j(x)}=\sum_k r_k(x)\Big(-\frac{x-(1-t)m_k}{s_t^2}\Big),\\
r_k(x)&=\frac{\pi_k\mathcal N_k(x)}{\sum_j\pi_j\mathcal N_j(x)} .
\end{aligned}
$$

$r_k(x)$ is the posterior probability that $x$ came from component $k$. The conditional $p_t(x\mid c)$ is the mixture of class $c$'s components only, so likewise $s_c=\sum_{k\in c}r^c_k(x)\big(-\frac{x-(1-t)m_k}{s_t^2}\big)$, where $r^c_k$ is the posterior normalized within class $c$.

**Step 3, subtract.** Each set of weights sums to 1, so the $-x/s_t^2$ term is the same on both sides and cancels:

$$
s_c-s_u=\frac{1-t}{s_t^2}\Big(\sum_{k\in c}r^c_k(x)\,m_k-\sum_k r_k(x)\,m_k\Big).
$$

The bracket is "which centre $x$ most resembles, looking only within class $c$" minus "which centre $x$ most resembles, ignoring class".

**Step 4, as $t\to1$ the arrows shrink.** The prefactor $\frac{1-t}{s_t^2}\to\frac{0}{1}=0$.

**Step 5, as $t\to1$ the direction becomes the same everywhere.** Expand the log of the posterior weight:

$$
\log\big(\pi_k\mathcal N_k(x)\big)=\log\pi_k-\frac{\|x\|^2}{2s_t^2}+\frac{(1-t)\,m_k^{\top}x}{s_t^2}-\frac{(1-t)^2\|m_k\|^2}{2s_t^2}+\text{const}.
$$

$-\|x\|^2/2s_t^2$ is the same for every $k$ and cancels on normalization; the last two terms carry a factor $(1-t)$ and vanish as $t\to1$. So $r_k(x)\to\pi_k$ and $r^c_k(x)\to\pi_k/\sum_{j\in c}\pi_j$, neither depending on $x$. The bracket tends to the constant vector $\bar m_c-\bar m$ (class $c$'s mean centre minus the overall mean centre), pointing the same way across the whole plane.

**Step 6, the classifier itself tends to the prior.** $p_t(c\mid x)=\sum_{k\in c}r_k(x)\to\sum_{k\in c}\pi_k=p(c)$. In the figure each class has 1/3.

</details>


This matches the observation of Kynkäänniemi et al. (2024) that guidance at high noise mostly compresses diversity. Real models have a second problem: $s_c-s_u$ is the difference of two network outputs, whose estimation errors cancel in the difference only if they are fully correlated, and are otherwise amplified by $w$. The third theorem of Chidambaram et al. in the previous subsection is about exactly this.

<details class="derive"><summary>Derivation: why estimation errors get amplified</summary>

Let the network outputs be $\hat s_c=s_c+e_c$ and $\hat s_u=s_u+e_u$, with estimation errors $e_c,e_u$. Substitute into CFG and group truth and error:

$$
\hat s_u+w(\hat s_c-\hat s_u)=\underbrace{s_u+w(s_c-s_u)}_{\text{ideal CFG}}+\underbrace{w\,e_c+(1-w)\,e_u}_{\text{error}} .
$$

If the two errors are uncorrelated with variance $\delta^2$ each, the error term has variance $w^2\delta^2+(1-w)^2\delta^2=\big(w^2+(w-1)^2\big)\delta^2$. At $w=1$ that is $\delta^2$; at $w=5$ it is $(25+16)\,\delta^2=41\,\delta^2$, a standard deviation about $\sqrt{41}\approx6.4$ times larger. Even if the two are perfectly correlated ($e_c=e_u=e$), the error term is $we+(1-w)e=e$: subtracting does not make it smaller.

</details>


### 3.3 Another reading: predictor–corrector

Bradley & Nakkiran (2024) offer a different view. They first prove that the same CFG formula gives different distributions with DDPM and with DDIM samplers, and that neither is $p(x\mid c)^{\gamma}p(x)^{1-\gamma}$. They then prove that in the SDE limit, CFG with a DDPM sampler is equivalent to

$$
\Delta\mathrm{CFG}_{\mathrm{DDPM}}(x,t,\gamma)=\Delta\mathrm{DDIM}(x,t)+\Delta\mathrm{LD}(x,t,\,2\gamma-1),
$$

that is, a conditional DDIM predictor step **without guidance**, plus one Langevin corrector step. The corrector targets the noisy distribution $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ with $\gamma'=2\gamma-1$. On this reading, $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ is only the direction of a local "pull" at each step, not the sampling target for the whole trajectory. This agrees with Section 3.1: the tilt means something only at a single noise level. Note that this equivalence is for the DDPM sampler only.

<details class="derive"><summary>Derivation: why the corrector's exponent is 2γ−1 in the SDE limit</summary>

This is a derivation in the SDE limit only; the rigorous proof is in the paper. Their $\gamma$ is this article's $w$. Write the forward process as $dx=f(x,t)\,dt+g(t)\,dW$; sampling runs time backwards, with $d\tau=-dt>0$.

**Step 1, continuous limits of the two samplers.** As the step size goes to 0, the DDPM sampler becomes the reverse SDE and the DDIM sampler becomes the probability-flow ODE ($s$ is the score used):

$$
\text{DDPM:}\ \ dx=\big[-f+g^2s\big]\,d\tau+g\,d\bar W,\qquad\text{DDIM:}\ \ dx=\big[-f+\tfrac12g^2s\big]\,d\tau .
$$

**Step 2, split the reverse SDE in two.** Write $g^2s$ as two copies of $\tfrac12g^2s$:

$$
dx=\underbrace{\big[-f+\tfrac12g^2s\big]\,d\tau}_{\text{ODE step}}+\underbrace{\tfrac12g^2s\,d\tau+g\,d\bar W}_{\text{Langevin step}} .
$$

The second half is Langevin dynamics $dx=\tfrac{\varepsilon}{2}\nabla\log\pi+\sqrt{\varepsilon}\,\xi$ with step size $\varepsilon=g^2d\tau$ (the variance of $g\,d\bar W$ is $g^2d\tau=\varepsilon$), which leaves the distribution $\pi$ with score $s$ invariant.

**Step 3, DDPM with CFG.** Both halves use $s_\gamma=s_u+\gamma(s_c-s_u)$. Split the ODE half into an unguided conditional ODE plus a remainder:

$$
-f+\tfrac12g^2s_\gamma=\big(-f+\tfrac12g^2s_c\big)+\tfrac12g^2(\gamma-1)(s_c-s_u),
$$

because $s_\gamma-s_c=(s_u-s_c)+\gamma(s_c-s_u)=(\gamma-1)(s_c-s_u)$.

**Step 4, merge the remainder into the Langevin half.** Adding the drifts:

$$
\tfrac12g^2\big[(\gamma-1)(s_c-s_u)+s_u+\gamma(s_c-s_u)\big]=\tfrac12g^2\big[s_u+(2\gamma-1)(s_c-s_u)\big].
$$

**Step 5, put it together.** CFG on DDPM $=$ an unguided conditional DDIM step $+$ a Langevin step with score $s_{\gamma'}=s_u+\gamma'(s_c-s_u)$, $\gamma'=2\gamma-1$. $s_{\gamma'}=\gamma's_c+(1-\gamma')s_u$ is the score of $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ (take logs and gradients as in Section 1). CFG on DDIM has no Langevin half and puts all the guidance in the ODE, which is why the two samplers give different distributions.

</details>


## 4. Fixes: which part each one changes

Taken apart, CFG has four things one can change: when to apply it, how much and in which direction, on which manifold, and what to use as the baseline. Each method below targets one of them.

<div class="table-scroll" role="region" aria-label="CFG fixes" tabindex="0">

| What changes | Method | Core operation |
| :--- | :--- | :--- |
| When | Interval guidance | Use $w$ only on a middle range of noise levels |
| | CFG-Zero* zero-init | Set the velocity to zero for the first steps |
| How much, which direction | APG | Remove the part of the difference parallel to $D_c$ |
| | CFG rescale, dynamic thresholding, BAGEL renorm | Pull the scale of the result back |
| | CFG-Zero* $s^*$ | First rescale $v_u$ to best match $v_c$ |
| On which manifold | CFG++ | Renoise with the unconditional $\hat\epsilon_u$ |
| Which baseline | Autoguidance | Replace $s_u$ with a weaker model under the same condition |
| | Negative prompt | Replace $s_u$ with $s_{c_{\mathrm{neg}}}$ |

</div>

The interactive figure below compares these methods on one toy model.

<div class="setup">

The data are the two-dimensional three-class mixture of Section 2.3, conditioned on the blue class (which has a far and a near sub-mode). So that "quality correction" has something to correct, the "trained model" is slightly blurrier than the data: each component's $\sigma$ is multiplied by 1.3. Both sides use this model, the same 500 initial noise samples and a fixed seed, sampling along the ODE. The default is $w=4$. Both metrics are computed against the data: the fraction of samples beyond 3σ (pushing out of the support), and the split between the far and near sub-modes (diversity). The data itself gives about 1% and 50 : 50.

</div>

<figure class="cw-fig">
<div class="cw" data-widget="fixes" data-method="apg">This interactive figure needs JavaScript.</div>
<figcaption>The left side is always plain CFG; the right side is the selected method. The two numbers under each panel are the two metrics from the setup above.</figcaption>
</figure>

Results with the default parameters:

<div class="table-scroll" role="region" aria-label="Toy-model results" tabindex="0">

| Sampling | Beyond 3σ | Far : near |
| :--- | :--- | :--- |
| No guidance ($w=1$) | 4.0% | 48 : 52 |
| Plain CFG | 13% | 100 : 0 |
| Interval, $t\in[0.2,0.8]$ | 3.6% | 99 : 1 |
| Interval, $t\in[0,0.3]$ | 1.2% | 50 : 50 |
| BAGEL default interval $t\in[0.4,1]$ | 13% | 100 : 0 |
| APG, $\eta=0$ | 0.4% | 49 : 51 |
| CFG-Zero*, $k=2$ | 1.0% | 89 : 11 |
| Renorm, min $=0$ | 17% | 55 : 45 |
| Autoguidance, weak model $\sigma\times2$ | 0% | 48 : 52 |
| CFG++, $\lambda=0.1$ | 1.4% | 59 : 41 |

</div>

<div class="note">

This is a two-dimensional toy: it illustrates mechanisms and cannot rank methods. Some known limitations:

- "Beyond 3σ" measures only samples escaping, not samples crowding too tightly, so Autoguidance's 0% may also mean over-sharpening.
- APG's numbers look good partly because the origin happens to sit near the center of the data, so "parallel to $D_c$" is exactly the "push outward" direction. Also, in two dimensions, removing the parallel part leaves guidance only one direction to move in, which is why the near sub-mode is squeezed into a line in the figure; images have thousands of dimensions and far more orthogonal directions.
- Renorm shortens the whole velocity in two dimensions, so particles do not travel far enough; image velocities have thousands of dimensions, and the norm ratio behaves differently.

</div>

### 4.1 When: interval guidance and zero-init

Kynkäänniemi et al. (2024) found that guidance clearly hurts at the start of the sampling chain (high noise), is largely unnecessary at the end (low noise), and helps only in the middle. The method is simple:

$$
w(\sigma)=\begin{cases}w,&\sigma\in(\sigma_{\mathrm{lo}},\sigma_{\mathrm{hi}}]\\ 1,&\text{otherwise}\end{cases}
$$

On EDM2-S the FID-optimal interval is $\sigma\in(0.28,\,2.90]$ with $w=2.1$; on SD-XL they use $(0.28,\,5.42]$ with $w=16$.

The toy model shows something worth noting: guidance on any stretch with $t>0.3$ is enough to lose the near sub-mode (guidance only on $[0.3,0.6]$ gives a far : near split of 92 : 8, only on $[0.6,1]$ gives 97 : 3). Turning off only the high-noise range ($[0.2,0.8]$) brings the escapes down but does not recover diversity; restricting guidance to $[0,0.3]$ gets both. Where the interval should be depends on the noise scale at which the data "makes its decisions"; there is no universal value.

BAGEL's text-to-image default is `cfg_interval=[0.4, 1.0]`, and in BAGEL $t=1$ is pure noise, so this interval turns guidance on in the **high-noise range** and off for the last $t\le0.4$. At the high-noise end this is the opposite of Kynkäänniemi's advice; switching it off at low noise does agree with them. With the default 50 steps and timestep shift 3, guidance is on for 41 of 49 steps. The default interval for editing is $[0,1]$, that is, always on.

<details class="derive"><summary>Derivation: why 41 of the 49 steps have guidance on</summary>

Following BAGEL's code: take 50 evenly spaced points $u_i=1-i/49$ ($i=0,\dots,49$), then apply the timestep shift $t_i=\dfrac{s\,u_i}{1+(s-1)\,u_i}$ with $s=3$. The last point $t=0$ is only the endpoint, so 49 steps are taken ($i=0,\dots,48$). Step $i$ has guidance on when $t_i>0.4$.

**Step 1, convert the condition back to $u$.** The denominator $1+2u$ is positive, so multiplying through keeps the inequality direction:

$$
\frac{3u}{1+2u}>0.4\iff3u>0.4+0.8u\iff2.2u>0.4\iff u>0.1818 .
$$

**Step 2, convert to step indices.** $1-i/49>0.1818\iff i<49\times0.8182=40.09$, so $i=0,1,\dots,40$: 41 steps.

For comparison, without the shift the condition is $u>0.4$, i.e. $i<29.4$: only 30 steps. The shift pushes more steps to the high-noise end.

</details>


CFG-Zero*'s zero-init (Fan et al., 2025) is more extreme: for the first $K$ steps it sets the velocity to zero and $x$ does not move. The reasoning is that a flow-matching model's velocity estimate is least accurate in the first few steps, so not moving beats following the wrong direction. The paper's default is $K=1$; $K=2$ works best on Lumina-Next and SD3, while on SD3.5 zeroing more steps makes things worse.

### 4.2 How much and which direction: APG, rescale and renorm

**APG** (Sadat et al., 2025) rewrites CFG as an update on the denoised prediction $D$ (that is, $\hat x_0$):

$$
\hat D=D_c+(w-1)\,\Delta D,\qquad \Delta D=D_c-D_u .
$$

It then splits $\Delta D$ into the component parallel to $D_c$ and the orthogonal component:

$$
\Delta D_{\parallel}=\frac{\langle\Delta D,D_c\rangle}{\langle D_c,D_c\rangle}D_c,\qquad \Delta D_{\perp}=\Delta D-\Delta D_{\parallel},
$$

and uses $\Delta D_{\perp}+\eta\,\Delta D_{\parallel}$ in place of $\Delta D$, with $\eta=0$ by default. Their observation is that the parallel component mostly amplifies the overall pixel magnitude and causes oversaturation, while the orthogonal component improves detail. The paper stresses that the projection must be done on $\hat x_0$, not on $\epsilon$. The full algorithm has two more pieces: clipping $\|\Delta D\|$ to a threshold $r$, and a "reverse momentum" with a negative coefficient.

<details class="derive"><summary>Derivation: CFG on D, and the projection formula</summary>

**Step 1, CFG on $D$ is the same as CFG on $\epsilon$.** With $x=\alpha\,x_0+\sigma\,\epsilon$, the denoised and noise predictions are related by $D=(x-\sigma\hat\epsilon)/\alpha$, an affine function of $\hat\epsilon$ for fixed $x$. In a combination whose coefficients sum to 1, the coefficient of $x/\alpha$ is $(1-w)+w=1$, so

$$
D_u+w(D_c-D_u)=\frac{x-\sigma\big[\hat\epsilon_u+w(\hat\epsilon_c-\hat\epsilon_u)\big]}{\alpha}.
$$

**Step 2, rewrite starting from $D_c$.** Expanding, $D_c+(w-1)(D_c-D_u)=D_c+wD_c-D_c-wD_u+D_u=D_u+w(D_c-D_u)$, so $\hat D=D_c+(w-1)\,\Delta D$.

**Step 3, the projection coefficient.** We want $\Delta D=a\,D_c+\Delta D_\perp$ with $\langle\Delta D_\perp,D_c\rangle=0$. Taking the inner product of both sides with $D_c$: $\langle\Delta D,D_c\rangle=a\,\langle D_c,D_c\rangle+0$, so $a=\langle\Delta D,D_c\rangle/\langle D_c,D_c\rangle$, the coefficient in $\Delta D_\parallel$.

**Step 4, the parallel part only changes magnitude.** $\hat D=D_c+(w-1)(a\,D_c+\Delta D_\perp)=\big(1+(w-1)a\big)D_c+(w-1)\Delta D_\perp$. The parallel part multiplies $D_c$ by a number: the direction is unchanged and only the overall pixel magnitude (contrast, saturation) moves. Only the orthogonal part changes the direction of $D_c$, that is, the content of the image.

</details>


**CFG rescale** (Lin et al., 2024) fixes the scale directly: it pulls the standard deviation of the CFG output back to that of the conditional output, then mixes with the original output,

$$
x_{\mathrm{rescaled}}=x_{\mathrm{cfg}}\cdot\frac{\mathrm{std}(x_{\mathrm{pos}})}{\mathrm{std}(x_{\mathrm{cfg}})},\qquad x_{\mathrm{final}}=\phi\,x_{\mathrm{rescaled}}+(1-\phi)\,x_{\mathrm{cfg}},
$$

with $\phi=0.7$ in the paper. The earlier **dynamic thresholding** (Imagen) takes a quantile $s$ of $|\hat x_0|$ at each step, and if $s>1$ clips $\hat x_0$ to $[-s,s]$ and divides by $s$.

**BAGEL's renorm** follows the same idea but only shrinks, never grows:

$$
v\leftarrow v_{\mathrm{cfg}}\cdot\mathrm{clip}\!\left(\frac{\|v_c\|}{\|v_{\mathrm{cfg}}\|},\;\texttt{cfg\_renorm\_min},\;1\right).
$$

`global` computes one norm over all tokens and channels; `channel` computes one per token; `text_channel` does it once per token, after text guidance and before image guidance. `cfg_renorm_min=1` turns renorm off.

**CFG-Zero*'s $s^*$** takes another angle: since $v_u$ is inaccurate, first rescale it to best match $v_c$, then extrapolate,

$$
s^*=\frac{\langle v_c,v_u\rangle}{\|v_u\|^2},\qquad \tilde v=(1-w)\,s^*v_u+w\,v_c .
$$

$s^*$ is the $s$ that minimizes $\|v_c-s\,v_u\|^2$. Expanding gives $\|v_c\|^2-2s\langle v_c,v_u\rangle+s^2\|v_u\|^2$, a quadratic in $s$ with leading coefficient $\|v_u\|^2>0$, so it opens upward; setting the derivative $-2\langle v_c,v_u\rangle+2s\|v_u\|^2$ to zero gives $s^*$. So $s^*v_u$ is the orthogonal projection of $v_c$ onto the direction of $v_u$.

### 4.3 On which manifold: CFG++

CFG++ (Chung et al., 2025) argues that the $\hat x_0$ obtained by CFG extrapolation has already left the data manifold, and renoising it with the same extrapolated $\hat\epsilon$ takes it further away. Its DDIM step is

$$
\hat\epsilon^{\lambda}=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u),\quad \hat x_0^{\lambda}=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon^{\lambda}}{\sqrt{\bar\alpha_t}},\quad x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u ,
$$

with $\lambda\in[0,1]$. The only difference from standard DDIM is that the last term uses $\hat\epsilon_u$ instead of $\hat\epsilon^{\lambda}$.

Subtracting the two shows why such a small $\lambda$ is enough: each CFG++ step moves an extra $-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$ compared with DDIM interpolated by $\lambda$. This term does not shrink with the step size, so the total guidance strength accumulates with the number of steps. The paper reports that at 50 NFE, $\lambda=1$ roughly matches CFG with $\omega\approx12.5$; with a different step count, this correspondence changes too.

<details class="derive"><summary>Derivation</summary>

**Step 1, write standard DDIM as a combination of $x_t$ and $\hat\epsilon^\lambda$.** Standard DDIM re-noises with $\hat\epsilon^\lambda$: $x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^\lambda+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon^\lambda$. Substitute the definition of $\hat x_0^\lambda$ and collect the two $\hat\epsilon^\lambda$ terms:

$$
x_{t-1}^{\mathrm{DDIM}}=\frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}}\,x_t+b_t\,\hat\epsilon^{\lambda},\qquad b_t=\sqrt{1-\bar\alpha_{t-1}}-\frac{\sqrt{\bar\alpha_{t-1}}\,\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}} .
$$

**Step 2, CFG++ changes only the last term.**

$$
x_{t-1}^{\mathrm{CFG++}}=\frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}}\,x_t-\frac{\sqrt{\bar\alpha_{t-1}}\,\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}}\,\hat\epsilon^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u .
$$

**Step 3, subtract.** Only the last term differs: $x^{\mathrm{CFG++}}_{t-1}-x^{\mathrm{DDIM}}_{t-1}=\sqrt{1-\bar\alpha_{t-1}}\,(\hat\epsilon_u-\hat\epsilon^\lambda)=-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$, using $\hat\epsilon^\lambda-\hat\epsilon_u=\lambda(\hat\epsilon_c-\hat\epsilon_u)$.

**Step 4, the guidance coefficient per step.** Substitute $\hat\epsilon^\lambda=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u)$ and look at the coefficient of $\lambda(\hat\epsilon_c-\hat\epsilon_u)$:

- Standard DDIM: $b_t$. When consecutive steps are close, $\bar\alpha_{t-1}\to\bar\alpha_t$, the two terms in $b_t$ approach each other and $b_t\to0$, of the same order as the step size.
- CFG++: $-\sqrt{\bar\alpha_{t-1}}\sqrt{1-\bar\alpha_t}/\sqrt{\bar\alpha_t}\to-\sqrt{1-\bar\alpha_t}$, which does not shrink with the step size.

So in standard DDIM the guidance displacement per step is proportional to the step size, and the total over the trajectory does not depend on the number of steps; CFG++ adds a step-size-independent displacement every step, so as long as $\hat\epsilon_c-\hat\epsilon_u$ does not shrink accordingly, more steps accumulate more guidance. This is why $\lambda$ only needs to lie in $[0,1]$, and why its correspondence to a CFG scale depends on the step count.

</details>

### 4.4 Which baseline: autoguidance

Autoguidance (Karras et al., 2024) replaces the unconditional model with a weaker model $D_0$ **under the same condition** (smaller, or trained less):

$$
D_w(x;\sigma,c)=D_0(x;\sigma,c)+w\,\big(D_1(x;\sigma,c)-D_0(x;\sigma,c)\big).
$$

The condition does not change at all, yet image quality improves clearly, without the diversity loss of CFG. It brought EDM2's ImageNet-512 FID down to 1.25. In their two-dimensional example, CFG drops whole branches and avoids class borders, while autoguidance tightens samples onto the manifold and keeps every branch.

This shows that the benefit of CFG mixes two components:

- **Condition alignment**: the PMI part from Section 2;
- **Quality correction**: the unconditional model has a harder task and fits worse, so part of the direction of $s_c-s_u$ is really "away from the model's errors".

<div class="key" id="r5">

CFG amplifies the difference between a good estimate and a worse one, and the condition is only one source of that difference. Its benefit mixes condition alignment with quality correction; autoguidance keeps only the quality correction, so it does not push samples away from other classes.

</div>

A negative prompt also changes the baseline: replacing $s_u$ with $s_{c_{\mathrm{neg}}}$ makes the target density $p_t(x\mid c)^w/p_t(x\mid c_{\mathrm{neg}})^{w-1}$.

<details class="derive"><summary>Derivation: the densities behind autoguidance and negative prompts</summary>

**Step 1, from $D$ to the score.** Tweedie's formula: for $x=x_0+\sigma n$ with $n\sim\mathcal N(0,I)$, $D(x;\sigma)=\mathbb E[x_0\mid x]=x+\sigma^2\nabla_x\log p_\sigma(x)$. $D$ is affine in the score with coefficient 1 on $x$.

**Step 2, a combination with coefficients summing to 1 carries over to scores.** In $D_0+w(D_1-D_0)$ the coefficient of $x$ is $(1-w)+w=1$, so

$$
D_0+w(D_1-D_0)=x+\sigma^2\big[s_0+w(s_1-s_0)\big],
$$

where $s_1,s_0$ are the good and bad models' scores under the same $c$.

**Step 3, back to densities.** Take logs and combine as in Section 1:

$$
s_0+w(s_1-s_0)=\nabla\log\Big[p_0\Big(\frac{p_1}{p_0}\Big)^{w}\Big]=\nabla\log\frac{p_1(x\mid c)^{w}}{p_0(x\mid c)^{w-1}} .
$$

**Step 4, compare with CFG.** CFG's ratio $p(x\mid c)/p(x)$ becomes $p(c\mid x)/p(c)$ by Bayes, so it amplifies the match to $c$. Autoguidance's ratio $p_1(x\mid c)/p_0(x\mid c)$ has the same condition on top and bottom, and no $p(c\mid x)$ comes out of it; it acts only where the two models disagree, that is, where the bad model errs.

**Step 5, negative prompts.** Expand the combination: $s_{c_{\mathrm{neg}}}+w(s_c-s_{c_{\mathrm{neg}}})=w\,s_c+(1-w)\,s_{c_{\mathrm{neg}}}=w\nabla\log p(x\mid c)-(w-1)\nabla\log p(x\mid c_{\mathrm{neg}})=\nabla\log\big[p(x\mid c)^w/p(x\mid c_{\mathrm{neg}})^{w-1}\big]$, so it corresponds to $p(x\mid c)^w/p(x\mid c_{\mathrm{neg}})^{w-1}$. Expanding both conditionals with Bayes, the exponent of $p(x)$ is $w-(w-1)=1$:

$$
\frac{p(x\mid c)^{w}}{p(x\mid c_{\mathrm{neg}})^{w-1}}\;\propto\;p(x)\,\frac{p(c\mid x)^{w}}{p(c_{\mathrm{neg}}\mid x)^{w-1}},
$$

which amplifies the match to $c$ and penalizes the match to $c_{\mathrm{neg}}$.

</details>


## 5. Multi-condition guidance: additive and nested

Image editing has two conditions: the input image $I$ and the text instruction $T$. A natural question is why not use a single joint CFG, $v_{\varnothing}+w\,(v_{TI}-v_{\varnothing})$.

### 5.1 One knob is not enough

By the derivation of Section 1, joint CFG corresponds to

$$
p(x)\,p(T,I\mid x)^{w}=p(x)\,\underbrace{p(I\mid x)^{w}}_{\text{look like the source}}\;\underbrace{p(T\mid x,I)^{w}}_{\text{follow the instruction}} .
$$

Both conditions are amplified by the same $w$, yet in editing they naturally conflict: the instruction asks for a change, the image condition asks to keep the source. A large $w$ strengthens both together. In practice the two are tuned very differently, 4 to 8 for text and 1 to 2 for the image.

InstructPix2Pix (Brooks et al., 2023) therefore uses two scales:

$$
\tilde e=e(\varnothing,\varnothing)+s_I\big(e(I,\varnothing)-e(\varnothing,\varnothing)\big)+s_T\big(e(I,T)-e(I,\varnothing)\big),
$$

which corresponds to $p(x)\,p(I\mid x)^{s_I}\,p(T\mid x,I)^{s_T}$, with two independent exponents. During training it drops only the image, only the text, and both, each with probability 5%.

<details class="derive"><summary>Derivation: the density behind the additive two-scale form</summary>

**Step 1, splitting joint CFG.** By the chain rule $p(T,I\mid x)=p(I\mid x)\,p(T\mid x,I)$, so $p(T,I\mid x)^w=p(I\mid x)^w\,p(T\mid x,I)^w$: both factors share one $w$.

**Step 2, collect InstructPix2Pix's coefficients by branch.** Expanding the brackets:

$$
\tilde e=(1-s_I)\,e(\varnothing,\varnothing)+(s_I-s_T)\,e(I,\varnothing)+s_T\,e(I,T).
$$

The noise prediction is proportional to the score, $\hat\epsilon=-\sigma_t\,s$, so combining noise predictions combines scores with the same coefficients, which combines log-densities.

**Step 3, expand each branch with Bayes** (dropping constants without $x$): $\log p(x)$; $\log p(x\mid I)=\log p(x)+\log p(I\mid x)$; $\log p(x\mid I,T)=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I)$, the last using the chain rule from Step 1.

**Step 4, collect coefficients.** $\log p(x)$: $(1-s_I)+(s_I-s_T)+s_T=1$; $\log p(I\mid x)$: $(s_I-s_T)+s_T=s_I$; $\log p(T\mid x,I)$: $s_T$. The result is $p(x)\,p(I\mid x)^{s_I}\,p(T\mid x,I)^{s_T}$.

</details>


### 5.2 BAGEL's nested form

BAGEL's code uses a different form. It computes three branches, $v_{TI}$ (both conditions), $v_I$ (image only, no text) and $v_T$ (text only, no image), and combines them in a nested way:

$$
v'=v_I+w_T\,(v_{TI}-v_I),\qquad v''=v_T+w_I\,(v'-v_T).
$$

Expanding,

$$
v''=(1-w_I)\,v_T+w_I(1-w_T)\,v_I+w_Iw_T\,v_{TI},
$$

and the three coefficients sum to 1. In flow matching, at fixed $t$ the velocity is an affine function of the score, $v=a_t\,x+b_t\,s$. Combining with coefficients $c_k$ gives $\sum_kc_kv_k=(\sum_kc_k)\,a_tx+b_t\sum_kc_ks_k$, so only when $\sum_kc_k=1$ is the $x$ term left unscaled and the combination equivalent to weighting the scores, that is, weighting log-densities. Splitting each $\log p(x\mid\cdot)$ with Bayes' rule and collecting coefficients gives

$$
\tilde p\;\propto\;p(x)\cdot p(I\mid x)^{w_I}\cdot p(T\mid x,I)^{\,w_Iw_T}\cdot p(T\mid x)^{\,1-w_I}.
$$

<details class="derive"><summary>Derivation</summary>

**Step 1, expand the nesting.** Substitute $v'$ into $v''$:

$$
v''=v_T+w_I\big(v_I+w_T(v_{TI}-v_I)-v_T\big)=(1-w_I)\,v_T+w_I\,v_I-w_Iw_T\,v_I+w_Iw_T\,v_{TI},
$$

and the two $v_I$ terms combine to $w_I(1-w_T)\,v_I$. The coefficients sum to $(1-w_I)+w_I(1-w_T)+w_Iw_T=1-w_I+w_I-w_Iw_T+w_Iw_T=1$.

**Step 2, the flow-matching velocity is affine in the score.** Let $x_t=(1-t)x_0+t\epsilon$ and $v=\mathbb E[\epsilon-x_0\mid x_t]$. Since $x_t\mid x_0\sim\mathcal N\big((1-t)x_0,t^2I\big)$, Tweedie's formula gives

$$
s=\nabla\log p_t(x)=\mathbb E\Big[-\frac{x-(1-t)x_0}{t^2}\;\Big|\;x\Big]\quad\Longrightarrow\quad\mathbb E[x_0\mid x]=\frac{x+t^2s}{1-t}.
$$

From $\epsilon=\big(x-(1-t)x_0\big)/t$, $\mathbb E[\epsilon\mid x]=\big(x-(x+t^2s)\big)/t=-t\,s$. Subtracting over a common denominator:

$$
v=-t\,s-\frac{x+t^2s}{1-t}=\frac{-t(1-t)s-x-t^2s}{1-t}=-\frac{x+t\,s}{1-t},
$$

so $a_t=-\frac{1}{1-t}$ and $b_t=-\frac{t}{1-t}$. Conditional velocities are the same with $s$ replaced by the corresponding conditional score.

**Step 3, with coefficients summing to 1, combining velocities combines scores.** $\sum_kc_kv_k=a_t\,x\sum_kc_k+b_t\sum_kc_ks_k=a_tx+b_t\sum_kc_ks_k$, exactly the velocity whose score is $\sum_kc_ks_k$.

**Step 4, combining scores combines log-densities.** $\sum_kc_ks_k=\nabla\sum_kc_k\log p_k$, so the target log-density is $(1-w_I)\log p(x\mid T)+w_I(1-w_T)\log p(x\mid I)+w_Iw_T\log p(x\mid T,I)$.

**Step 5, expand with Bayes** (dropping constants without $x$; the last line uses the chain rule $p(T,I\mid x)=p(I\mid x)\,p(T\mid x,I)$):

$$
\begin{aligned}
\log p(x\mid T)&=\log p(x)+\log p(T\mid x),\\
\log p(x\mid I)&=\log p(x)+\log p(I\mid x),\\
\log p(x\mid T,I)&=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I).
\end{aligned}
$$

**Step 6, collect terms.** $\log p(x)$ has coefficient $(1-w_I)+w_I(1-w_T)+w_Iw_T=1$; $\log p(I\mid x)$ appears in the last two lines, with coefficient $w_I(1-w_T)+w_Iw_T=w_I$; $\log p(T\mid x,I)$ appears only in the last line, with coefficient $w_Iw_T$; $\log p(T\mid x)$ appears only in the first line, with coefficient $1-w_I$.

</details>

<div class="key" id="r6">

BAGEL's nested CFG has three properties:

1. It needs no $v_{\varnothing}$ branch, and the exponent on $p(x)$ is still 1. That saves one forward pass, and training does not need to drop both conditions at once.
2. The effective text strength is $w_Iw_T$, not $w_T$. The outer image guidance amplifies the whole inner result once more, so the two knobs are coupled.
3. There is an extra factor $p(T\mid x)^{1-w_I}$. For $w_I>1$ its exponent is negative, penalizing results that match the text well without looking at the source image, which pushes the model toward "carry out the instruction in the context of this source image". That is exactly the bias editing wants.

</div>

### 5.3 Where the code and the formula disagree

In BAGEL's `_forward_flow`, the extra forward passes run only when a scale is greater than 1, and image guidance is written **inside** the text-guidance branch:

```python
if cfg_text_scale > 1.0:
    v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
    if cfg_img_scale > 1.0:
        v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
    else:
        v_t_ = v_t_text_
    # then renorm according to cfg_renorm_type (code abridged)
else:
    # No CFG
    pass
```

Three consequences follow:

- A scale of 1 turns that step off and needs no extra forward pass, which matches the formula.
- A scale of 0 does **not** give unconditional generation. By the formula, $w_T=0$ should fall back to $v_I$; but the code checks `> 1.0`, 0 fails it, the whole step is skipped, and the result is the full-condition $v_{TI}$.
- Whenever $w_T\le1$, image guidance does not run either, whatever $w_I$ is.

<div class="key" id="r7">

In BAGEL's code, setting a scale to 1 turns that step off; setting it to 0 is not unconditional generation but skips the step and falls back to the full-condition output. When $w_T\le1$, image guidance is disabled too.

</div>

Defaults in the notebook:

<div class="table-scroll" role="region" aria-label="BAGEL default CFG parameters" tabindex="0">

| Task | `cfg_text_scale` | `cfg_img_scale` | `cfg_interval` | `cfg_renorm_type` |
| :--- | :--- | :--- | :--- | :--- |
| Text-to-image | 4.0 | 1.0 | [0.4, 1.0] | global |
| Editing | 4.0 | 2.0 | [0.0, 1.0] | text_channel |

</div>

Both use `cfg_renorm_min` 0, `timestep_shift` 3, and 50 steps. Also, from reading the code (not running it), the text-to-image function in `app.py` does not pass `cfg_img_scale` and so inherits the default of 1.5 from the function signature. In text-to-image the "no image" branch has the same context as the conditional branch, so $v_T\approx v_{TI}$. Substituting into the expansion gives $v''=v_I+\big(1+w_I(w_T-1)\big)(v_{TI}-v_I)$, so the effective text scale becomes $1+1.5\,(w_T-1)$, about 5.5 at $w_T=4$.

<details class="derive"><summary>Derivation: why the effective text scale is about 5.5</summary>

**Step 1, the nested expansion** (Section 5.2): $v''=(1-w_I)\,v_T+w_I(1-w_T)\,v_I+w_Iw_T\,v_{TI}$.

**Step 2, what the branches mean in text-to-image.** There is no input image, so the text-only branch $v_T$ and the full branch $v_{TI}$ see the same context; $v_T\approx v_{TI}$, and we treat them as equal below. The image-only, no-text branch $v_I$ is in effect the unconditional branch.

**Step 3, substitute.** Replace $v_T$ with $v_{TI}$ and combine: $v''=w_I(1-w_T)\,v_I+\big(1-w_I+w_Iw_T\big)\,v_{TI}$.

**Step 4, write it as standard CFG.** Setting $v''=v_I+k\,(v_{TI}-v_I)=(1-k)\,v_I+k\,v_{TI}$ and matching the coefficient of $v_{TI}$ gives $k=1-w_I+w_Iw_T=1+w_I(w_T-1)$. The coefficient of $v_I$, $1-k=w_I-w_Iw_T=w_I(1-w_T)$, also matches.

**Step 5, plug in the numbers.** $w_I=1.5$, $w_T=4$: $k=1+1.5\times3=5.5$. Both scales exceed 1, so by the code in Section 5.3 both layers run.

</details>


The calculator below puts the two forms side by side and can switch between "by the formula" and "by the code".

<figure class="cw-fig">
<div class="cw" data-widget="multi">This interactive figure needs JavaScript.</div>
<figcaption>Branch coefficients and the equivalent target density of both forms for the same scales. Blue exponents are positive, red negative. With "Follow BAGEL's code" checked, drag w_T below 1 to see both steps stop running.</figcaption>
</figure>

## 6. Doing without CFG

CFG needs one or two extra forward passes per step, doubling inference cost. Another line of work trains the effect of guidance directly into the model.

### 6.1 Guidance distillation

Meng et al. (2023) distill in two stages. In the first, a student $\hat x_{\eta}(z_t,w)$ that takes $w$ as an extra input regresses the teacher's guided output $(1+w)\hat x_{c,\theta}-w\,\hat x_{\theta}$, with $w$ drawn uniformly from $[w_{\min},w_{\max}]$ and the student initialized from the conditional teacher. The second stage is progressive distillation, halving the number of steps each round.

In this article's notation, $(1+w)\hat x_c-w\,\hat x_u=\hat x_u+(1+w)(\hat x_c-\hat x_u)$, which is CFG with scale $1+w$. For a given input the regression target is deterministic, and the minimizer of a squared loss is the target itself, so the student learns exactly this combination.


### 6.2 Model-guidance

Tang et al. (2025) need no teacher; they change the training objective directly:

$$
\mathcal L_{\mathrm{MG}}=\big\|\epsilon_\theta(x_t,t,c)-\epsilon'\big\|^2,\qquad \epsilon'=\epsilon+w\cdot\mathrm{sg}\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big),
$$

where $\tilde\epsilon$ is the EMA model and $\mathrm{sg}$ is stop-gradient. The flow-matching version replaces $\epsilon$ with the velocity $u$. Training still drops the condition at some rate, and inference needs a single forward pass. FID on ImageNet-256 is 1.34.

<details class="derive"><summary>Derivation: what the model-guidance objective learns</summary>

**Step 1, the minimizer of a squared loss is the conditional expectation.** For fixed $(x_t,t,c)$, the $\epsilon_\theta$ minimizing $\mathbb E\|\epsilon_\theta-\epsilon'\|^2$ is $\mathbb E[\epsilon'\mid x_t,c]$.

**Step 2, the stop-gradient term is a constant.** The term inside $\mathrm{sg}(\cdot)$ depends only on $(x_t,c)$ and the EMA parameters, so it is constant for this expectation and comes out directly:

$$
\mathbb E[\epsilon'\mid x_t,c]=\mathbb E[\epsilon\mid x_t,c]+w\,\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big).
$$

**Step 3, the ideal case.** $\mathbb E[\epsilon\mid x_t,c]=\epsilon_c$ is the noise prediction an ordinary conditional model learns (by Tweedie, $\epsilon_c=-\sigma_t\nabla\log p_t(x_t\mid c)$). If the difference term held the true conditional and unconditional predictions $\epsilon_c,\epsilon_u$, the minimizer would be $\epsilon_c+w(\epsilon_c-\epsilon_u)=\epsilon_u+(1+w)(\epsilon_c-\epsilon_u)$, CFG with scale $1+w$ in this article's notation, corresponding to $p_t(x\mid c)\,p_t(c\mid x)^{w}$. That is the paper's starting point.

**Step 4, the actual case.** In training, the difference term comes from the EMA of the model being trained, whose conditional branch is itself learning a guided output. It is a self-consistent iteration, and the final effective scale need not be exactly $1+w$. The paper does not analyze this fixed point; $w$ is chosen by FID (about 1.5 works best).

</details>


### 6.3 Guidance-free training

Chen et al. (2025) introduce a pseudo-temperature $\beta=1/(1+s)$ and draw $\beta\sim U(0,1)$ during training:

$$
\mathcal L=\big\|\beta\,\epsilon^{s}_\theta(x_t\mid c,\beta)+(1-\beta)\,\mathrm{sg}\big[\epsilon^{u}_\theta(x_t\mid\varnothing,1)\big]-\epsilon\big\|^2 .
$$

The optimum is exactly the CFG combination: $\epsilon^{s*}=-\sigma_t\big[\tfrac1\beta\nabla\log p_t(x\mid c)-(\tfrac1\beta-1)\nabla\log p_t(x)\big]$. Sampling needs only one network conditioned on $\beta$, and the method also applies to autoregressive and masked models.

<details class="derive"><summary>Derivation: the optimum of guidance-free training</summary>

**Step 1, the equation the optimum satisfies.** Fix $(x_t,c,\beta)$. $\mathrm{sg}[\epsilon^u_\theta]$ receives no gradient and acts as a constant $\epsilon_u$. The minimizer of a squared loss is the conditional expectation, so the optimal $\epsilon^s$ satisfies

$$
\beta\,\epsilon^{s}+(1-\beta)\,\epsilon_u=\mathbb E[\epsilon\mid x_t,c]=\epsilon_c .
$$

**Step 2, solve for $\epsilon^{s*}$.** Rearrange and divide by $\beta$: $\epsilon^{s*}=\frac{1}{\beta}\epsilon_c-\frac{1-\beta}{\beta}\epsilon_u=\frac1\beta\epsilon_c-\big(\frac1\beta-1\big)\epsilon_u$.

**Step 3, convert to scores.** By Tweedie, $\epsilon_c=-\sigma_t\nabla\log p_t(x\mid c)$; $\epsilon^u_\theta(\cdot\mid\varnothing,1)$ is trained on condition-dropped data and learns the unconditional prediction $\epsilon_u=-\sigma_t\nabla\log p_t(x)$. Substituting gives the expression in the text.

**Step 4, in CFG form.** $\epsilon^{s*}=\epsilon_u+\frac1\beta(\epsilon_c-\epsilon_u)$, with scale $1/\beta=1+s$. As $\beta$ ranges over $(0,1)$, the scale ranges from 1 to infinity.

</details>


### 6.4 They save compute, not the problem

All three methods learn, at each noise level, $p_t(x\mid c)\,p_t(c\mid x)^w$ or the equivalent CFG score combination.

<details class="derive"><summary>Derivation: why the bias of Section 3 is inherited unchanged</summary>

**Step 1.** The optimum of each of the three methods equals, at every $t$, the CFG combination at some scale $W$, i.e. the score of $p_t(x)\,p_t(c\mid x)^{W}$.

**Step 2.** The sampling ODE is determined by the score at each $t$ alone. Same scores, same ODE, and the same noise reaches the same endpoint.

**Step 3.** So even a network that learns its target perfectly reproduces CFG's trajectories. Section 3.1 showed that this family $\tilde p_t$ is not the noised marginal of $q_0$ and does not end at $q_0$. The better the network learns, the more faithfully it reproduces this bias.

</details>


<div class="key" id="r8">

Guidance distillation, model-guidance and guidance-free training halve inference cost, but what they learn is still the per-noise-level tilt, so they inherit the problem of Section 3 unchanged: strung together it is still not $p_0(x)\,p_0(c\mid x)^w$, and samples are still pushed to the edges.

</div>

Solving both at once needs the kind of method in Section 4, which changes guidance itself.

## 7. Summary

<div class="table-scroll" role="region" aria-label="Method summary" tabindex="0">

| Method | Problem it targets | Extra cost |
| :--- | :--- | :--- |
| CFG | Make samples follow the condition | 1 extra forward pass per step |
| Interval guidance | Guidance at high noise only compresses diversity | Less (no $v_u$ outside the interval) |
| CFG-Zero* | Inaccurate early velocity, wrong scale of $v_u$ | None |
| APG | The parallel component causes oversaturation | None |
| CFG rescale / dynamic thresholding / renorm | Output scale runs away | None |
| CFG++ | Extrapolated $\hat x_0$ leaves the manifold | None |
| Autoguidance | Separate quality correction from condition alignment | Needs a weak model |
| Additive two-scale (InstructPix2Pix) | Two conditions need different strengths | 3 forward passes per step |
| Nested (BAGEL) | Same, without needing $v_{\varnothing}$ | 3 forward passes per step |
| Distillation / MG / GFT | Inference cost | Extra training cost |

</div>

Back to the opening question: CFG does not raise the conditional probability itself. It amplifies the extra information the condition provides relative to the unconditional distribution, the pointwise mutual information, and penalizes typicality along the way. But what it amplifies is a **biased estimate that changes with the noise level**: at high noise it is nearly flat, and the tilts at different noise levels are inconsistent with each other. Both the benefits and the side effects of CFG come from here, and the later fixes all work on these points.

## References

- Ho, J. & Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. arXiv:2207.12598.
- Chidambaram, M. et al. (2024). *What does guidance do? A fine-grained analysis in a simple setting*. NeurIPS 2024. arXiv:2409.13074.
- Bradley, A. & Nakkiran, P. (2024). *Classifier-Free Guidance is a Predictor-Corrector*. arXiv:2408.09000.
- Kynkäänniemi, T. et al. (2024). *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*. NeurIPS 2024. arXiv:2404.07724.
- Karras, T. et al. (2024). *Guiding a Diffusion Model with a Bad Version of Itself*. NeurIPS 2024. arXiv:2406.02507.
- Sadat, S., Hilliges, O. & Weber, R. M. (2025). *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models*. ICLR 2025. arXiv:2410.02416.
- Chung, H. et al. (2025). *CFG++: Manifold-constrained Classifier Free Guidance for Diffusion Models*. ICLR 2025. arXiv:2406.08070.
- Fan, W. et al. (2025). *CFG-Zero⋆: Improved Classifier-Free Guidance for Flow Matching Models*. arXiv:2503.18886.
- Lin, S. et al. (2024). *Common Diffusion Noise Schedules and Sample Steps are Flawed*. WACV 2024. arXiv:2305.08891.
- Saharia, C. et al. (2022). *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding*. NeurIPS 2022. arXiv:2205.11487.
- Meng, C. et al. (2023). *On Distillation of Guided Diffusion Models*. CVPR 2023. arXiv:2210.03142.
- Tang, Z. et al. (2025). *Diffusion Models without Classifier-free Guidance*. arXiv:2502.12154.
- Chen, H. et al. (2025). *Visual Generation Without Guidance*. ICML 2025. arXiv:2501.15420.
- Brooks, T., Holynski, A. & Efros, A. A. (2023). *InstructPix2Pix: Learning to Follow Image Editing Instructions*. CVPR 2023. arXiv:2211.09800.
- Deng, C. et al. (2025). *Emerging Properties in Unified Multimodal Pretraining* (BAGEL). arXiv:2505.14683. Code: github.com/ByteDance-Seed/Bagel.
