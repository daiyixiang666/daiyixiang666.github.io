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

CFG does not lengthen the conditional score. It moves along the line from $s_u$ toward $s_c$:

- $w=0$: unconditional generation;
- $0<w<1$: interpolation between the two;
- $w=1$: plain conditional generation;
- $w>1$: extrapolation past $s_c$, putting extra weight on the condition.

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="geometry" data-t="0.35">This interactive figure needs JavaScript.</div>
<figcaption>A two-dimensional mixture of three classes; the blue class has two sub-modes. Drag the white dot to see the three arrows at that point; the shading is p_t(c|x). All arrows are scaled by the same t-dependent factor. At the border between classes s_c and s_u differ most, and a slightly larger w already points the CFG arrow away from all the data.</figcaption>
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

<details class="derive"><summary>Derivation: where these two expressions come from</summary>

**$p_t(c\mid x_t)$ is a posterior mean.** Integrating over $x_0$, $p_t(c\mid x_t)=\int p(c\mid x_0,x_t)\,p(x_0\mid x_t)\,dx_0$. The noising does not depend on $c$, so given $x_0$, $c$ is independent of $x_t$ and $p(c\mid x_0,x_t)=p_0(c\mid x_0)$.

**$q_t$ is the noised marginal of $q_0$.** $q_t(x_t)=\int q_0(x_0)\,p(x_t\mid x_0)\,dx_0\propto\int p_0(x_0)\,p_0(c\mid x_0)^w\,p(x_t\mid x_0)\,dx_0$. By Bayes, $p_0(x_0)\,p(x_t\mid x_0)=p_t(x_t)\,p(x_0\mid x_t)$; substituting gives $q_t(x_t)\propto p_t(x_t)\int p(x_0\mid x_t)\,p_0(c\mid x_0)^w\,dx_0$.

</details>

One is "raise to the power $w$, then average", the other "average, then raise to the power $w$". For $w>1$, $y\mapsto y^w$ is convex, so by Jensen's inequality the first is never smaller than the second, and the two differ whenever the posterior $p(x_0\mid x_t)$ covers regions where the classifier takes different values.

<details class="derive"><summary>An extreme case: perfectly separated classes</summary>

If the classes do not overlap at $t=0$, $p_0(c\mid x_0)$ takes only the values 0 and 1, so $p_0(c\mid x_0)^w=p_0(c\mid x_0)$ and

$$
q_t(x_t)\;\propto\;p_t(x_t)\,p_t(c\mid x_t)\;\propto\;p_t(x_t\mid c).
$$

That is, the true tilted distribution does not depend on $w$ at all: it is just the plain conditional. Yet CFG still raises the posterior mean $p_t(c\mid x_t)$ to the power $w$. At moderate noise, $p_t(c\mid x_t)\approx 0.5$ near the border between classes, and $0.5^w$ pushes this region far down, so trajectories are driven away from the other class early on.

</details>

Chidambaram et al. (2024) prove this rigorously for two classes in one dimension. For $\tfrac12\mathcal N(1,1)+\tfrac12\mathcal N(-1,1)$, the guided probability-flow ODE gives $\tilde x\ge\sqrt w$ with probability $1-e^{-\Omega(w)}$; for compactly supported, disjoint classes, samples concentrate near the **edge of the class support farthest from the other class**. They also prove that with any nonzero score error, a large enough $w$ pushes samples out of the support. (They follow the Ho & Salimans notation, in which the tilt exponent is $1+w$.)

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

This matches the observation of Kynkäänniemi et al. (2024) that guidance at high noise mostly compresses diversity. Real models have a second problem: $s_c-s_u$ is the difference of two network outputs, whose estimation errors do not cancel and are amplified together by $w$. The third theorem of Chidambaram et al. in the previous subsection is about exactly this.

### 3.3 Another reading: predictor–corrector

Bradley & Nakkiran (2024) offer a different view. They first prove that the same CFG formula gives different distributions with DDPM and with DDIM samplers, and that neither is $p(x\mid c)^{\gamma}p(x)^{1-\gamma}$. They then prove that in the SDE limit, CFG with a DDPM sampler is equivalent to

$$
\Delta\mathrm{CFG}_{\mathrm{DDPM}}(x,t,\gamma)=\Delta\mathrm{DDIM}(x,t)+\Delta\mathrm{LD}(x,t,\,2\gamma-1),
$$

that is, a conditional DDIM predictor step **without guidance**, plus one Langevin corrector step. The corrector targets the noisy distribution $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ with $\gamma'=2\gamma-1$. On this reading, $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ is only the direction of a local "pull" at each step, not the sampling target for the whole trajectory. This agrees with Section 3.1: the tilt means something only at a single noise level. Note that this equivalence is for the DDPM sampler only.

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

The toy model shows something worth noting: the near sub-mode is lost during $t\approx0.3\sim0.6$. Turning off only the high-noise range ($[0.2,0.8]$) brings the escapes down but does not recover diversity; restricting guidance to $[0,0.3]$ gets both. Where the interval should be depends on the noise scale at which the data "makes its decisions"; there is no universal value.

BAGEL's text-to-image default is `cfg_interval=[0.4, 1.0]`, and in BAGEL $t=1$ is pure noise, so this interval turns guidance on in the **high-noise range** and off for the last $t\le0.4$, the opposite of Kynkäänniemi's advice. With the default 50 steps and timestep shift 3, guidance is on for 41 of 49 steps. The default interval for editing is $[0,1]$, that is, always on.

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

$s^*$ is the $s$ that minimizes $\|v_c-s\,v_u\|^2$ (differentiating in $s$: $-2\langle v_c,v_u\rangle+2s\|v_u\|^2=0$), so $s^*v_u$ is the projection of $v_c$ onto the direction of $v_u$.

### 4.3 On which manifold: CFG++

CFG++ (Chung et al., 2025) argues that the $\hat x_0$ obtained by CFG extrapolation has already left the data manifold, and renoising it with the same extrapolated $\hat\epsilon$ takes it further away. Its DDIM step is

$$
\hat\epsilon^{\lambda}=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u),\quad \hat x_0^{\lambda}=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon^{\lambda}}{\sqrt{\bar\alpha_t}},\quad x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u ,
$$

with $\lambda\in[0,1]$. The only difference from standard DDIM is that the last term uses $\hat\epsilon_u$ instead of $\hat\epsilon^{\lambda}$.

Subtracting the two shows why such a small $\lambda$ is enough: each CFG++ step moves an extra $-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$ compared with DDIM interpolated by $\lambda$. This term does not shrink with the step size, so the total guidance strength accumulates with the number of steps. The paper reports that at 50 NFE, $\lambda=1$ roughly matches CFG with $\omega\approx12.5$; with a different step count, this correspondence changes too.

<details class="derive"><summary>Derivation</summary>

Standard DDIM renoises with $\hat\epsilon^{\lambda}$: $x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon^{\lambda}$. CFG++ only replaces that last $\hat\epsilon^{\lambda}$ with $\hat\epsilon_u$, so the difference is $\sqrt{1-\bar\alpha_{t-1}}\,(\hat\epsilon_u-\hat\epsilon^{\lambda})=-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$.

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

The target log-density is $(1-w_I)\log p(x\mid T)+w_I(1-w_T)\log p(x\mid I)+w_Iw_T\log p(x\mid T,I)$. By Bayes (dropping constants in $x$):

$$
\begin{aligned}
\log p(x\mid T)&=\log p(x)+\log p(T\mid x),\\
\log p(x\mid I)&=\log p(x)+\log p(I\mid x),\\
\log p(x\mid T,I)&=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I).
\end{aligned}
$$

Collecting terms: the coefficient of $\log p(x)$ is $(1-w_I)+w_I(1-w_T)+w_Iw_T=1$; of $\log p(I\mid x)$, $w_I(1-w_T)+w_Iw_T=w_I$; of $\log p(T\mid x,I)$, $w_Iw_T$; of $\log p(T\mid x)$, $1-w_I$.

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

The calculator below puts the two forms side by side and can switch between "by the formula" and "by the code".

<figure class="cw-fig">
<div class="cw" data-widget="multi">This interactive figure needs JavaScript.</div>
<figcaption>Branch coefficients and the equivalent target density of both forms for the same scales. Blue exponents are positive, red negative. With "Follow BAGEL's code" checked, drag w_T below 1 to see both steps stop running.</figcaption>
</figure>

## 6. Doing without CFG

CFG needs one or two extra forward passes per step, doubling inference cost. Another line of work trains the effect of guidance directly into the model.

### 6.1 Guidance distillation

Meng et al. (2023) distill in two stages. In the first, a student $\hat x_{\eta}(z_t,w)$ that takes $w$ as an extra input regresses the teacher's guided output $(1+w)\hat x_{c,\theta}-w\,\hat x_{\theta}$, with $w$ drawn uniformly from $[w_{\min},w_{\max}]$ and the student initialized from the conditional teacher. The second stage is progressive distillation, halving the number of steps each round.

### 6.2 Model-guidance

Tang et al. (2025) need no teacher; they change the training objective directly:

$$
\mathcal L_{\mathrm{MG}}=\big\|\epsilon_\theta(x_t,t,c)-\epsilon'\big\|^2,\qquad \epsilon'=\epsilon+w\cdot\mathrm{sg}\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big),
$$

where $\tilde\epsilon$ is the EMA model and $\mathrm{sg}$ is stop-gradient. The flow-matching version replaces $\epsilon$ with the velocity $u$. Training still drops the condition at some rate, and inference needs a single forward pass. FID on ImageNet-256 is 1.34.

### 6.3 Guidance-free training

Chen et al. (2025) introduce a pseudo-temperature $\beta=1/(1+s)$ and draw $\beta\sim U(0,1)$ during training:

$$
\mathcal L=\big\|\beta\,\epsilon^{s}_\theta(x_t\mid c,\beta)+(1-\beta)\,\mathrm{sg}\big[\epsilon^{u}_\theta(x_t\mid\varnothing,1)\big]-\epsilon\big\|^2 .
$$

The optimum is exactly the CFG combination: $\epsilon^{s*}=-\sigma_t\big[\tfrac1\beta\nabla\log p_t(x\mid c)-(\tfrac1\beta-1)\nabla\log p_t(x)\big]$. Sampling needs only one network conditioned on $\beta$, and the method also applies to autoregressive and masked models.

### 6.4 They save compute, not the problem

All three methods learn, at each noise level, $p_t(x\mid c)\,p_t(c\mid x)^w$ or the equivalent CFG score combination.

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
