---
tocDepth: 3
title: "Reweight the Sampler, or the Loss?"
description: "When training diffusion and flow models, you can emphasize some noise levels by changing the timestep distribution or by weighting the loss. The two are equal in expectation and differ in the second moment of the gradient. This post derives that, checks it on a toy problem whose optimum is exactly computable, and reads the training code of SD3, FLUX, Wan, HunyuanVideo, Open-Sora, JiT, BAGEL and others to see what they actually do."
---

Every step of a diffusion or flow training loop does two things: draw a noise level, and compute the regression error at that noise level. To make the model care more about some noise levels, there are two places to intervene:

- **Change the sampling** (timestep reweighting): draw those noise levels more often.
- **Change the weight** (loss reweighting): draw as usual, and multiply the loss by a larger number when those noise levels come up.

Both appear all the time in code. SD3 draws timesteps from a logit-normal distribution. EDM multiplies each noise level by a $\lambda(\sigma)$. DiffSynth-Studio uses both at once when training Wan. CogVideoX's code has a line `weights = 1 / (1 - alphas_cumprod)`, which in fact changes nothing (Section 2 explains why).

If the two are equivalent in expectation, why would they differ at all? Which designs are derived and which are tuned?

The main results are in numbered boxes. Derivations are collapsed by default; click to expand.

<div class="note">

**Summary**

1. Both forms optimize the same objective, which depends only on the product $p\cdot w$ ([Result 1](#r1)).
2. Computing the MSE in a different space is the same as multiplying by a $\sigma$-dependent weight, so convert to one common space before reading a weight in code ([Result 2](#r2)).
3. The job of the weight is to align gradient magnitudes across noise levels, and most of it can be derived; the job of the sampling distribution is to allocate compute, and that is mostly empirical ([Result 3](#r3)). A shift is a translation of the logit mean ([Result 4](#r4)).
4. The two differ only in the second moment of the gradient estimate: implementing a distribution through weights makes the gradient noise about $1/\text{ESS}$ times that of sampling ([Result 5](#r5)), and under Adam the effective step shrinks accordingly ([Result 6](#r6)).
5. In the toy experiment, loss reweighting is exactly equivalent to shrinking the batch to an ESS fraction, and tuning the learning rate does not recover the gap ([Result 7](#r7)). So any emphasis you can implement through sampling should not be implemented through weights.

</div>

Section 6 checks these claims on a convex toy problem where the optimum and the objective value are exactly computable. Appendix A lists what 30+ open-source training codebases actually do, each with a link to a pinned commit.

**Notation.** $\sigma\in[0,1]$ is the noise fraction, with $\sigma=1$ pure noise:

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon,\qquad v=\epsilon-x .
$$

This matches SD3, FLUX and diffusers. The Wan paper, JiT, SenseNova and others use $t=1$ for clean data; when reading their code, substitute $\sigma=1-t$. The tables in Appendix A mark each codebase's direction.

## 1. Two ways to write the same objective

Write the training objective as

$$
\mathcal L(\theta)=\mathbb E_{\sigma\sim p}\big[\,w(\sigma)\,\ell_\theta(\sigma)\,\big],\qquad
\ell_\theta(\sigma)=\mathbb E_{x,\epsilon}\,\big\|f_\theta(x_\sigma,\sigma)-y\big\|^2 ,
$$

where $p$ is the sampling distribution, $w$ is the loss weight, and $y$ is the regression target. Define $Z=\mathbb E_p[w]$ and $q(\sigma)=p(\sigma)w(\sigma)/Z$. Then

$$
\mathcal L(\theta)=\int p(\sigma)w(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\int q(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\cdot\mathbb E_{\sigma\sim q}\big[\ell_\theta(\sigma)\big].
$$

<div class="key" id="r1">

The objective depends only on the product $p\cdot w$. "Sample from $p$ and multiply by $w$" and "sample from $q\propto p\,w$ with no weight" optimize the same function, and their expected gradients differ only by the constant $Z$, so they share the optimum and the expected update direction.

</div>

$Z$ is just the average weight, and it only affects the overall size of the gradient. If the weights average 2, the weighted form's gradient is twice the other form's, which is the same as doubling the learning rate. Under SGD, dividing the learning rate by $Z$ undoes it. Under Adam you don't even need that: Adam divides the gradient by its own running size, so if the gradient doubles, the numerator and denominator both double and the update stays the same (Section 5.3 goes into this).

None of this is new. Equation (18) of the SD3 paper says it directly: drawing timesteps from some distribution is the same as drawing them uniformly and multiplying by a weight. VDM (Kingma et al., 2021) and Kingma & Gao (2023) reach the same conclusion from the variational bound: the noise schedule does not change the objective, only how noisy the gradient is during training.

So if the objective is the same, where do the two forms differ? In how much the gradient computed at each step jitters. Averaged over many steps, the two gradients are identical, but the random fluctuation in a single step has a different size; mathematically, the second moment of the gradient differs. Section 5 computes this. Before that, it helps to look closely at the "weights" in code, because many of them are not what they look like.

## 2. Weights hidden in the parameterization

A network can predict $\epsilon$, $x$ or $v$, and the three are linearly related. If the network outputs $\hat v$, then

$$
\hat x=x_\sigma-\sigma\hat v,\qquad \hat\epsilon=x_\sigma+(1-\sigma)\hat v ,
$$

so the errors of the same prediction in the three spaces satisfy

$$
\|\hat x-x\|^2=\sigma^2\,\|\hat v-v\|^2,\qquad
\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\,\|\hat v-v\|^2 .
$$

<details class="derive"><summary>Derivation</summary>

From $x_\sigma=(1-\sigma)x+\sigma\epsilon$ and $v=\epsilon-x$, substituting $\epsilon=x+v$ into the first gives $x_\sigma=x+\sigma v$, so $x=x_\sigma-\sigma v$; then $\epsilon=x+v$ gives $\epsilon=x_\sigma+(1-\sigma)v$. The predictions $\hat x$ and $\hat\epsilon$ come from $\hat v$ by the same formulas. Subtracting, $\hat x-x=-\sigma(\hat v-v)$ and $\hat\epsilon-\epsilon=(1-\sigma)(\hat v-v)$; squaring gives the result.

</details>

All three examples below come from real code.

**x-prediction, loss in v space.** JiT (Li & He, 2025) has the network output $\hat x$ directly, then converts it to $\hat v=(\hat x-x_\sigma)/\sigma$ and compares with $v$:

```python
x_pred = self.net(z, t.flatten(), labels_dropped)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)   # in JiT, 1 - t is σ
loss = (v - v_pred) ** 2
```

By the conversion above, this multiplies the x-MSE by $1/\sigma^2$: the smaller σ, the larger the amplification, and it goes to infinity as σ→0. The code uses `clamp_min(t_eps)` to keep the denominator at 0.05 or above, so the amplification is at most $1/0.05^2=400$. The generation loss of SenseNova-U1/U1.5 copies this almost line for line. The weight has a clear reason: as $\sigma\to0$, $x_\sigma\approx x$ and the x error goes to zero on its own; without amplification the model would not learn the last bit of detail.

**v-prediction, loss in x space.** The diffusers SD3 training script defaults to `precondition_outputs=1`: it turns the network's $\hat v$ into $x_\sigma-\sigma\hat v$ and compares with $x$. By the conversion above, that multiplies the v-MSE by $\sigma^2$. This weight is not in any `weighting` variable, but it is on by default.

**Looks like a weight, actually cancels.** CogVideoX's fine-tuning code uses DDPM v-prediction, converts the network output to $\hat x_0$, and computes

```python
weights = 1 / (1 - alphas_cumprod[timesteps])
loss = torch.mean((weights * (latent_pred - latent) ** 2).reshape(batch_size, -1), dim=1)
```

On the VP path, $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$, so $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$. After multiplying by $1/(1-\bar\alpha)$, it is exactly the unweighted v-MSE. NVIDIA Cosmos-Predict2's $(1+\sigma)^2/\sigma^2$ is the same story: applied to the $\hat x_0$ error, it cancels the conversion factor exactly.

<details class="derive"><summary>Derivation: the conversion on the VP path</summary>

The VP path is $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$, and the v-prediction target is $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$. Check directly that

$$
\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,v=\bar\alpha\,x_0+(1-\bar\alpha)\,x_0=x_0 ,
$$

so $\hat x_0=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v$, and subtracting gives $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$.

</details>

<div class="key" id="r2">

Computing the MSE in a different space is the same as multiplying by a $\sigma$-dependent weight: the x error is the v error times $\sigma^2$, and the ε error is the v error times $(1-\sigma)^2$. Before reading the weight in a piece of code, convert the loss to one common space (the v error, say). Otherwise it is easy to mistake a parameterization change for a design choice, or to miss a real weight hiding in the parameterization.

</div>

## 3. What weights are for: aligning magnitudes

If weights and sampling are interchangeable in expectation, why have weights at all? Because they can do one thing sampling cannot: **change the size of each sample's gradient**.

EDM (Karras et al., 2022) was the first to spell this out. Its denoiser is $D=c_\text{skip}(\sigma)\,x+c_\text{out}(\sigma)\,F_\theta$, with loss weight

$$
\lambda(\sigma)=\frac{\sigma^2+\sigma_\text{data}^2}{(\sigma\,\sigma_\text{data})^2}=\frac{1}{c_\text{out}(\sigma)^2}.
$$

So $\lambda\cdot c_\text{out}^2=1$, and the effective weight on the raw network output $F_\theta$ is always 1. The paper's reason is that this makes the loss magnitude comparable across noise levels at the start of training. It is essentially **preconditioning**: every noise level pulls on the shared parameters with similar force.

EDM2 (Karras et al., 2024) pointed out that this balance holds only at initialization. Once training starts, gradient magnitudes at different noise levels drift in uncontrolled ways. Its fix is to learn an uncertainty $u(\sigma)$ for each $\sigma$, turning the loss into $\lambda(\sigma)\,\ell/e^{u(\sigma)}+u(\sigma)$. At the optimum $e^{u}$ equals the mean weighted loss at that noise level, which normalizes each noise level's loss. EDM2 also lowered Adam's $\beta_2$ from 0.999 to 0.99 so Adam adapts faster to changes in gradient magnitude. Section 5 comes back to this.

<details class="derive"><summary>Derivation: why e^u equals the mean loss</summary>

Write $L(\sigma)=\mathbb E[\lambda(\sigma)\,\ell]$. Differentiating in $u$ gives $-L\,e^{-u}+1=0$, so the optimal $e^{u}=L$. The gradient with respect to the network parameters is then $\nabla_\theta L/e^{u}=\nabla_\theta L/L$: each noise level's loss is divided by its own current size.

</details>

In rectified flow, the v-loss does this by itself. Since $v=\epsilon-x$ with $\epsilon$ independent of $x$,

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x),
$$

which does not depend on $\sigma$, so the regression target has the same scale at every noise level. That is why almost every flow-matching codebase in Appendix A sets $w=1$: the target scale is already aligned and there is no need for another weight. The $1/\sigma^2$ in JiT and SenseNova fits this view too: it converts the x-prediction error back into the constant-scale v space.

<div class="key" id="r3">

The job of the loss weight is to make gradient magnitudes comparable across noise levels (preconditioning). What it should be follows from the parameterization and the scale of the regression target, and most of it can be derived. The rectified-flow v target already has a scale independent of $\sigma$, so $w=1$ is the usual choice.

</div>

## 4. What sampling is for: allocating compute

Once magnitudes are aligned, gradients at different noise levels are about the same size, but they are not equally worth learning:

- At small $\sigma$, $x_\sigma\approx x$ and the network barely needs more than the identity map. There is little to learn.
- At large $\sigma$, the best prediction is close to the data mean, which also carries little information.
- The middle range decides composition and semantics, and that is where the loss has the most room to drop.

Figure 5a of the EDM paper shows this directly: after training, the loss drops noticeably only for middle $\sigma$, so EDM fits its sampling distribution over $\ln\sigma$ to that range, $\ln\sigma\sim\mathcal N(-1.2,\,1.2^2)$. SD3 compared uniform, logit-normal, mode and cosmap sampling, and rf/lognorm(0, 1) ranked best overall. These parameters are **tuned**: there are reasons behind them, but no closed form.

### 4.1 A shift is a move of the logit mean

Almost all modern code applies a shift after sampling:

$$
\operatorname{shift}_s(\sigma)=\frac{s\,\sigma}{1+(s-1)\,\sigma}.
$$

It looks like an extra nonlinear map, but in logit space it is only a translation:

$$
\operatorname{logit}\big(\operatorname{shift}_s(\sigma)\big)=\operatorname{logit}\sigma+\ln s .
$$

<details class="derive"><summary>Derivation</summary>

$1-\operatorname{shift}_s(\sigma)=\dfrac{1+(s-1)\sigma-s\sigma}{1+(s-1)\sigma}=\dfrac{1-\sigma}{1+(s-1)\sigma}$, so

$$
\frac{\operatorname{shift}_s(\sigma)}{1-\operatorname{shift}_s(\sigma)}=\frac{s\,\sigma}{1-\sigma},
$$

and taking logs gives the result. FLUX's form $e^\mu/(e^\mu+1/\sigma-1)$, with numerator and denominator multiplied by $\sigma$, becomes $e^\mu\sigma/(1+(e^\mu-1)\sigma)$: the shift with $s=e^\mu$.

</details>

<div class="key" id="r4">

A shift $s$ is a translation by $\ln s$ in logit space: logit-normal$(m,\,\text{std})$ after shift $s$ is logit-normal$(m+\ln s,\,\text{std})$. The shift and the logit mean are the same knob.

</div>

Appendix A.2 of the FLUX.1 Kontext report says so too. FLUX's dynamic shift is just $s=e^\mu$.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-shift-mobile.svg" /><img src="/figures/tw-shift.svg" alt="Left: the density of logit-normal(0,1) over the noise level σ, and its densities after shift 3 and shift 8, which pile up progressively toward the pure-noise end. Right: the same three distributions on a logit σ axis are three Gaussians of identical shape, translated by ln 3 and ln 8." width="1200" height="403" loading="lazy" /></picture>
<figcaption>On the σ axis a shift pushes the distribution toward noise; on the logit axis it just translates the Gaussian by ln s.</figcaption>
</figure>

### 4.2 Resolution and frame count: three forms, one knob

At higher resolution neighboring pixels are more redundant, so the image is "more visible" at the same $\sigma$ and needs more noise. SD3 uses a constant-image argument to derive that going from $n$ to $m$ pixels calls for a shift of $\sqrt{m/n}$. From 256² to 1024² the theoretical value is 4; the paper uses 3.

<details class="derive"><summary>Derivation: the constant-image argument</summary>

Suppose every pixel equals the same value $c$. Each pixel is observed as $z_i=(1-\sigma)c+\sigma\epsilon_i$; averaging $n$ pixels to estimate $c$ leaves an error with standard deviation $\dfrac{\sigma}{(1-\sigma)\sqrt n}$. Keeping the uncertainty the same with $m$ pixels requires

$$
\frac{\sigma_m}{1-\sigma_m}=\sqrt{\frac mn}\cdot\frac{\sigma_n}{1-\sigma_n},
$$

a logit translation of $\ln\sqrt{m/n}$. By Result 4 this is exactly a shift with $s=\sqrt{m/n}$.

</details>

The code in Appendix A writes the same idea in three forms:

- **A direct shift**: SD3/SD3.5 use a static 3. FLUX inference interpolates $\mu$ linearly in token count (0.5 at 256 tokens, 1.15 at 4096 tokens, so $s$ goes from 1.65 to 3.16). Open-Sora 2.0 trains with $s=\text{res\_lin}(\text{tokens})\cdot\sqrt{T}$, which also counts frames. LTX-2 sets the logit mean from the total token count.
- **Scaling the noise**: JiT and SenseNova do not shift. They multiply the noise by a factor $c$, giving $(1-\sigma)x+c\,\sigma\epsilon$. The ratio of signal to noise amplitude goes from $(1-\sigma)/\sigma$ to $(1-\sigma)/(c\sigma)$, so the SNR is divided by $c^2$ and $\sigma/(1-\sigma)$ is multiplied by $c$: the logit mean moves by $\ln c$. SenseNova's released launch scripts use $c=\sqrt{L/64}$, where $L$ is the number of image tokens. Its base sampling distribution follows JiT: logit-normal(−0.8, 0.8) in JiT's direction ($t=1$ clean). At $L=4096$, $c=8$, which moves the logit mean another $\ln 8\approx2.08$ toward noise, to −2.88; the median clean fraction drawn is only about 0.05. The difference is that the magnitude of the network input changes too, so SenseNova adds a noise-scale embedding that tells the network the current $c$.
- **Scaling $\sigma$**: for video, Cosmos-Predict2 multiplies EDM's $\sigma$ by $\sqrt{24}$, which is about a shift of 4.9.

The Wan 2.2 MoE is the extreme version of this idea: a high-noise expert and a low-noise expert split the $\sigma$ axis with one cut, and each trains only on its own side, which amounts to two truncated sampling distributions.

**This layer is mostly empirical**: the shape and parameters of the distribution are picked by ablations, and the derivations only give the direction and the rough size.

## 5. Beyond the expectation: the second moment

Back to the question left open in Section 1. The expected gradients are the same; so where is the difference?

### 5.1 The variance of the two estimators

Let $g_\theta(\sigma)$ be one sample's unweighted gradient (it also depends on the random $x$ and $\epsilon$), and let $r(\sigma)^2=\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2$, the mean squared gradient size at noise level $\sigma$. The per-sample second moments of the two forms are

$$
\begin{aligned}
\text{A: sample from } q \text{, multiply by } Z\quad &M_A=Z^2\,\mathbb E_{q}[r^2]=Z\,\mathbb E_p[w\,r^2],\\
\text{B: sample from } p \text{, multiply by } w\quad &M_B=\mathbb E_p[w^2\,r^2].
\end{aligned}
$$

<details class="derive"><summary>Derivation</summary>

A's per-sample estimator is $Z\,g_\theta(\sigma)$ with $\sigma\sim q$, so $M_A=Z^2\,\mathbb E_q[r^2]=Z^2\int\frac{p\,w}{Z}r^2=Z\,\mathbb E_p[w\,r^2]$. B's estimator is $w(\sigma)\,g_\theta(\sigma)$ with $\sigma\sim p$, so $M_B=\mathbb E_p[w^2r^2]$. Both have expectation $\mathbb E_p[w\,\nabla\ell]$.

</details>

Near the optimum the mean gradient is zero, so the second moment is the variance, which sets the noise floor of SGD.

If $r(\sigma)$ does not change much with $\sigma$, then

$$
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{\mathbb E_p[w]^2}=\frac{1}{\text{ESS}},\qquad
\text{ESS}=\frac{(\mathbb E_p w)^2}{\mathbb E_p[w^2]}\le1 .
$$

ESS is the effective sample fraction from importance sampling. The more uneven the weights, the smaller the ESS, and the noisier the gradient at the same batch size. Sampling uniformly and weighting by the logit-normal(0, 1) density gives an ESS of 0.78. Sharper targets give smaller ESS: 0.56 for SD3 with shift 3, and only 0.23 for SenseNova's equivalent distribution at $L=1024$.

<div class="key" id="r5">

Implementing a distribution through weights (B) gives a per-sample gradient second moment about $1/\text{ESS}$ times that of implementing it through sampling (A), where $\text{ESS}=(\mathbb E_pw)^2/\mathbb E_p[w^2]\le1$. This holds when the gradient size $r(\sigma)$ is similar across noise levels.

</div>

But moving all the weight into the sampler is not optimal either. Among all unbiased sampling distributions $\tilde q$, the one with the smallest second moment is

$$
\tilde q^{\,*}(\sigma)\ \propto\ p(\sigma)\,w(\sigma)\,r(\sigma),\qquad M^*=\big(\mathbb E_p[w\,r]\big)^2 .
$$

<details class="derive"><summary>Derivation</summary>

Sampling from $\tilde q$ and multiplying by $p\,w/\tilde q$ is unbiased, with second moment

$$
M(\tilde q)=\mathbb E_{\tilde q}\Big[\Big(\frac{p\,w}{\tilde q}\Big)^2r^2\Big]=\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma .
$$

By Cauchy–Schwarz, $\big(\int p\,w\,r\big)^2=\big(\int\frac{p\,w\,r}{\sqrt{\tilde q}}\sqrt{\tilde q}\big)^2\le\int\frac{p^2w^2r^2}{\tilde q}\cdot\int\tilde q=M(\tilde q)$, with equality when $\tilde q\propto p\,w\,r$. A and B are special cases of this estimator ($\tilde q=q$ and $\tilde q=p$), so $M^*\le M_A$ and $M^*\le M_B$.

</details>

The optimal distribution also multiplies by each noise level's gradient size $r(\sigma)$, which loss-weight design usually ignores. A is optimal only when $r$ is roughly constant.

The historical evidence all points the same way:

- Improved DDPM (Nichol & Dhariwal, 2021) found that optimizing the variational bound directly was too noisy, so it importance-sampled timesteps with $p_t\propto\sqrt{\mathbb E[L_t^2]}$ and changed the weight to $1/p_t$ accordingly.
- In the likelihood-weighted training of Song et al. (2021), the loss variance was 98.48 when sampling uniformly and multiplying by the weight, and 0.068 when sampling according to the weight (CIFAR-10).
- Appendix A.6 of Hang et al. (2024) gives the most direct comparison: the same Cosine-Ply distribution gives FID-10K **7.98** when used for sampling and **8.88** when rewritten as a loss weight.
- Kim et al. (2025) measured gradient variances differing by up to about 100× across timesteps, consistent with the role of $r(\sigma)$ in the optimal distribution above.

### 5.2 A real example: two reweightings fighting on one axis

DiffSynth-Studio is ModelScope's training framework and the de facto training code for Wan and Qwen-Image (the official repos ship inference code only). When it trains Wan, both mechanisms are on:

```python
# diffsynth/diffusion/flow_match.py: shift the grid by 5 first
sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
# then define a bell-shaped weight, zero at both ends, mean 1
y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
bsmntw_weighing = (y - y.min()) * (steps / (y - y.min()).sum())
# diffsynth/diffusion/loss.py: draw a grid index uniformly, multiply the loss by the weight
timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
loss = loss * pipe.scheduler.training_weight(timestep)
```

Drawing indices uniformly on a shift-5 grid means $u\sim U(0,1)$ and $\sigma=5u/(1+4u)$. Inverting, $u=\sigma/(5-4\sigma)$ and $du/d\sigma=5/(5-4\sigma)^2$, so the sampling density is $p(\sigma)\propto 5/(5-4\sigma)^2$, 25 times higher at the pure-noise end than at the clean end. The bell weight, however, is zero at $\sigma=1$. The figure shows what the combination does.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-diffsynth-mobile.svg" /><img src="/figures/tw-diffsynth.svg" alt="Left: when DiffSynth trains Wan, the sampling density rises monotonically from 0.2 at σ=0 to 5 at σ=1; the bell-shaped loss weight peaks at σ=0.5 and is zero at both ends; their product peaks around σ=0.77. Right: split into 10 bins in σ, the last bin [0.9, 1.0) gets 36% of the samples but only 10% of the effective weight; the ESS/N of the weights is 0.69." width="1200" height="403" loading="lazy" /></picture>
<figcaption>When DiffSynth trains Wan, sampling pushes the batch toward pure noise and the weight pushes that end's gradient back down.</figcaption>
</figure>

The range $\sigma\in[0.9,1.0)$ gets **36% of the samples but only 10% of the effective weight**. The ESS of the weights is 0.69, so about 31% of each batch is wasted. The same effective distribution $p\cdot w$ (peaking at $\sigma\approx0.77$) could be sampled directly with no waste.

### 5.3 Adam's second moment

The analysis above is for SGD. Most large models use Adam, whose update is

$$
\Delta\theta=-\eta\,\frac{\hat m}{\sqrt{\hat v}+\varepsilon},
$$

where $\hat v$ is a moving average of squared gradients. Three consequences follow:

1. **Global scale does not matter.** Multiply the weight by any constant and $\hat m$ and $\sqrt{\hat v}$ scale together, so the update is unchanged. Only the relative shape of $w(\sigma)$ matters; the normalizer $Z$ does not.
2. **Variance shrinks the effective step.** Roughly, $\hat m\approx G$ (the signal) and $\hat v\approx G^2+\operatorname{Var}$, so each coordinate's step is about $\eta\,|G|/\sqrt{G^2+\operatorname{Var}}$. With the same signal, more variance means less progress along it. B has more variance, so even at the same learning rate its effective step is smaller.
3. **Spikes are remembered for a long time.** Heavy-tailed weights occasionally produce a large gradient, and $\hat v$ jumps with it. With $\beta_2=0.999$ the memory is about 1000 steps, and the effective learning rate stays depressed for that whole stretch. EDM2's move to $\beta_2=0.99$ is exactly about making Adam adapt faster to changes in gradient size.

<div class="key" id="r6">

Under Adam the overall scale of the weight does not matter, but larger gradient variance raises $\sqrt{\hat v}$ and shrinks the effective step by about $\sqrt{1/\text{ESS}}$; gradient spikes from heavy-tailed weights are also remembered by $\hat v$ for a long time.

</div>

Gradient clipping (SenseNova's `clip_grad_norm=1.0`, for example) happens before Adam and can cut off spikes, but it also distorts the direction of the clipped step. I did not find a diffusion paper that analyzes how loss weights interact with Adam's second moment. The three points above are this post's own reasoning; Section 6 tests point 2.

### 5.4 Curvature is unchanged

Last, the Hessian. Both forms have the expected Hessian $\mathbb E_p[w(\sigma)\,H_\sigma]$, identical; so are the condition number, the optimum, and the ill-conditioned directions. On a quadratic objective, **the only difference between the two is gradient noise**. That is exactly the quantity the next section isolates.

## 6. A toy problem with a computable optimum

### 6.1 Setup

I wanted a problem where gradient noise can be measured on its own, so I picked a convex one:

- **Data**: a mixture of 8 Gaussians in the plane. Path and target follow this post's notation, $x_\sigma=(1-\sigma)x+\sigma\epsilon$, $v=\epsilon-x$.
- **Model**: $\hat v=\phi(x_\sigma,\sigma)^\top\theta$, where $\phi$ is a fixed 530-dimensional feature map (random Fourier features plus Legendre polynomials). The objective is quadratic in $\theta$. I compute the optimum $\theta^*$ and optimal value $J^*$ exactly from 2 million samples, so the excess $J(\theta)-J^*$ can be measured directly. By Section 5.4 the two forms have identical Hessians, so any difference seen here can only come from gradient noise.

I picked four target distributions $p^*$, each matching a real configuration:

| Target distribution | Real configuration | ESS of B |
| :--- | :--- | :--- |
| logit-normal(0, 1) | SD3 default | 0.78 |
| shift-5 grid × bell weight | DiffSynth training Wan | 0.69 |
| logit-normal(ln 3, 1) | SD3 with shift 3 | 0.56 |
| logit-normal(2.19, 0.8) | SenseNova's equivalent distribution at $L=1024$ | 0.23 |

Each target is implemented four ways, all with the same expected gradient:

- **A**: sample from $p^*$, no weight (timestep reweighting).
- **B**: sample from a base distribution, multiply by $p^*/\text{base}$ (loss reweighting). The base is uniform for the first three rows; the DiffSynth row uses its own original implementation.
- **C**: sample from $\tilde q^{\,*}\propto p^*\cdot r$, multiply by $p^*/\tilde q^{\,*}$. $r(\sigma)$ is measured at $\theta^*$, so this is an oracle optimum.
- **E**: like A, but with the batch shrunk to $64\times\text{ESS}$, to test whether "B equals A with a smaller batch".

<div class="setup">

Batch 64, 20,000 steps; SGD and Adam each sweep 5 learning rates, and each implementation takes its own best learning rate; 3 seeds. The metric is the mean excess $J(\theta)-J^*$ over the last 10% of steps, with a geometric mean across seeds. Code and full results are in `experiments/timestep_weighting/`.

</div>

### 6.2 Results

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-curves-mobile.svg" /><img src="/figures/tw-toy-curves.svg" alt="Four panels, one per target distribution; the vertical axis is the log excess objective under Adam and the horizontal axis is log steps. In each panel A and the oracle C nearly coincide and B stays above them; E, which is A with the shrunk batch, nearly coincides with B. The smaller the ESS, the larger the gap between B and A: in the SenseNova panel B ends with about 1.8 times A's excess." width="1400" height="396" loading="lazy" /></picture>
<figcaption>Training curves under Adam, each implementation at its own best learning rate. B and "A with a smaller batch" nearly coincide.</figcaption>
</figure>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-summary-mobile.svg" /><img src="/figures/tw-toy-summary.svg" alt="Left: per-sample gradient second moment at the optimum relative to A. B measures 1.32, 1.47, 1.81 and 4.36, against 1/ESS predictions of 1.29, 1.46, 1.77 and 4.44; C is about 1. Middle: at each method's best learning rate, B's final excess as a multiple of A's: 1.06, 1.14, 1.26, 1.65 under SGD and 1.09, 1.18, 1.18, 1.81 under Adam. Right: the ratio of B to A with the shrunk batch, all between 0.97 and 1.04." width="1500" height="398" loading="lazy" /></picture>
<figcaption>Left: gradient noise matches the 1/ESS prediction. Middle: tuning the learning rate does not make it up. Right: loss reweighting is equivalent to shrinking the batch by the ESS.</figcaption>
</figure>

**Gradient noise matches 1/ESS.** At the optimum, B's per-sample gradient second moment is 1.32, 1.47, 1.81 and 4.36 times A's, against the Section 5.1 predictions of 1.29, 1.46, 1.77 and 4.44. In this toy $r(\sigma)$ varies little where $p^*$ has mass, so the simple formula is enough.

**Tuning the learning rate does not make it up.** A lower learning rate lowers the noise but also slows convergence. With each implementation at its best, B's final excess is still 1.06 to 1.65 times A's (SGD) and 1.09 to 1.81 times (Adam), and the gap grows as the ESS shrinks.

**Loss reweighting is equivalent to a smaller batch.** Shrinking A's batch to $64\times\text{ESS}$ puts its ratio to B between 0.97 and 1.04.

<div class="key" id="r7">

In the toy experiment, implementing a distribution through weights works like implementing it through sampling with only an ESS fraction of each batch doing work. With each method at its own best learning rate the gap remains (1.06–1.65× under SGD, 1.09–1.81× under Adam), growing as ESS shrinks.

</div>

By that count, about 31% of the batch is wasted when DiffSynth trains Wan, and anyone reproducing SenseNova's high-resolution distribution with uniform sampling plus weights would waste about 77%.

**Adam's effective step shrinks by $\sqrt{1/\text{ESS}}$.** At the same learning rate, B's $\sqrt{\hat v}$ at the end of training averages 1.15, 1.22, 1.34 and 2.06 times A's, almost the same as $\sqrt{1/\text{ESS}}$ (1.13, 1.21, 1.33, 2.11). This confirms point 2 of Section 5.3: late in training $\hat v$ is dominated by noise, B is noisier, and Adam automatically takes smaller steps. It also explains why in the SenseNova case B's curve falls behind from the start of training, not only at the final noise floor.

**The oracle C brings no extra benefit here**; its ratio to A is between 0.97 and 1.02. The reason, again, is that $r(\sigma)$ is roughly constant in the region that matters, and then the optimal distribution reduces to A. In real networks the gradient size can differ a lot across noise levels (Kim et al. measured variance differences of about 100×), so adaptive sampling by $p\cdot w\cdot r$ might help, but this toy cannot show it.

**Limitations.** This is a convex linear model; the two forms share the Hessian and the optimum, so the difference is isolated entirely in the noise. Deep networks are non-convex, and the sampling distribution also shapes how representations form at each noise level during training. But the variance analysis of Section 5 does not rely on convexity, and the batch-equivalence conclusion should carry over to real training.

## 7. What frontier models actually do

Appendix A lists the code model by model. Here is the summary.

**Most code changes only the sampling.** The mainstream recipe is logit-normal (usually mean 0, std 1) plus a shift, with $w=1$. HunyuanVideo-1.5, Open-Sora 2.0, Open-Sora-Plan 1.5, LTX-2, Cosmos-Predict2.5, Sana, Lumina-Image-2.0, BAGEL, OmniGen2 and Show-o2 all do this. Video models put the frame count into the shift as well, such as Open-Sora 2.0's $\sqrt{T}$ and Cosmos-Predict2's $\sqrt{24}$.

**Explicit loss weights are rare.** Only EDM/EDM2, DiffSynth (Wan, Qwen-Image) and Open-Sora-Plan 1.3 (Min-SNR-5) have one on by default. Cosmos-Predict2.5 even asserts `self.weight == "uniform"` in code.

**Wan uses both.** The official Wan 2.1/2.2 repos have no training code. The paper only says timesteps are drawn from a logit-normal and does not mention a loss weight. The de facto training framework, DiffSynth, uses a shift-5 grid plus a bell weight, which does not match the paper.

**Training and inference shifts often disagree**:

| Model | Training shift | Inference shift |
| :--- | :--- | :--- |
| HunyuanVideo-1.5 | 3 | 5 |
| Show-o2 | about 1.79 (fixed 729 tokens) | 3 |
| BAGEL (code default) | 1 | 3 |
| Lumina-Image-2.0 | dynamic, about 3.16 at 1024² | static 6 |
| Wan 2.2 T2V (DiffSynth) | 5 | 12 (official) |

The model is conditioned on the actual $\sigma$, so a mismatch is not necessarily a bug: the inference shift decides how sampling steps are spaced and can be tuned separately. But it shows that the training distribution and the inference step spacing are two separate design choices that should not be conflated.

**Some community scripts silently drop or reverse the shift.** The diffusers FLUX and Qwen-Image training scripts read a scheduler config with a dynamic shift but never pass the resolution during training, so no shift is applied at all. The diffusers Lumina2 script uses the reversed interpolation $(1-\sigma)\epsilon+\sigma x$ but takes $\sigma$ from a shift grid that pushes toward 1, so the shift ends up pushing samples toward the clean end.

Put the history together and the field has been moving **from changing weights to changing sampling**: DDPM dropped the theoretical weights of the variational bound; Improved DDPM and Song et al. moved weights into the sampling distribution to cut variance; EDM separated the two roles, with weights for magnitude and sampling for compute; since SD3, mainstream code changes almost only the sampling.

## 8. Practical advice

1. **Convert to one space before reading a weight.** Write the loss as a weighted v error (or ε error), then decide whether it is a real weight, a parameterization change, or the two canceling.
2. **To emphasize a range of noise levels, use sampling.** Doing it with weights leaves you with only an ESS fraction of the batch. Let weights handle magnitude alignment only, and keep them bounded, like JiT's clamp or Min-SNR's cap.
3. **Do not stack sampling and weights on the same axis.** If you need both, merge them into one effective distribution $p\cdot w/Z$ and sample from that directly.
4. **A shift is a logit mean.** Resolution and frame adaptation can be written as a shift, a noise scale, or a $\sigma$ scale. The three are equivalent; pick one.
5. **Check the time direction and confirm the shift takes effect.** Neither bug in Section 7 raises an error; they just quietly change the training distribution.
6. **Under Adam, watch for spikes in $\hat v$.** With heavy-tailed weights, consider lowering $\beta_2$, or switch to sampling altogether.

## Appendix A: what training code actually does

Checked on 2026-11-28. "Code" means read from source at a pinned commit (not run); "paper" means the code is not public and only the paper's description is cited. The $\sigma$ columns are converted to this post's convention ($\sigma=1$ is pure noise); the "Native" column gives the codebase's own direction. "No shift" means no shift at training time.

### A.1 Image models and training frameworks

<div class="table-scroll" role="region" aria-label="Image models" tabindex="0">

| Model / codebase | Sampling | Shift | Explicit weight | Prediction → target (implicit weight) | Native | Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| diffusers SD3 script | logit-normal(0,1) | static 3 | none; `sigma_sqrt`/`cosmap` optional, with uniform sampling | v network, loss in x space ⇒ $\sigma^2\|\Delta v\|^2$ | σ=1 noise | [code](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/src/diffusers/training_utils.py#L366-L408) |
| diffusers FLUX / Qwen-Image scripts | uniform | none (dynamic config ignored) | none | v | σ=1 noise | code |
| diffusers Lumina2 script | uniform | static 6, but interpolation reversed ⇒ pushes toward clean | none | $x-\epsilon$ | σ=1 clean | [code](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/examples/dreambooth/train_dreambooth_lora_lumina2.py#L1380-L1417) |
| kohya sd-scripts (FLUX) | uniform under default shift 3; sigmoid, `flux_shift` optional | static 3 | only with `sigma_scaled` | default `sigma_scaled`; docs recommend raw | σ=1 noise | [code](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/flux_train_utils.py#L521-L587) |
| ai-toolkit | logit-normal(0,1) grid | none by default | bell table, off by default | v | σ=1 noise | [code](https://github.com/ostris/ai-toolkit/blob/89680b0e84a6aa0540d44b93025056b128369e54/toolkit/samplers/custom_flowmatch_sampler.py#L131-L145) |
| x-flux | uniform on shifted grid | fixed for 1024² (about 3.16) | none | v | σ=1 noise | [code](https://github.com/XLabs-AI/x-flux/blob/47495425dbed499be1e8e5a6e52628b07349cba2/train_flux_lora_deepspeed.py#L199-L271) |
| Sana | logit-normal(0,1) | static 3 (same at 512 and 1024) | `sqrt(1+σ²)/σ` exists, off by default | v | σ=1 noise | [code](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75) |
| Qwen-Image (DiffSynth) | uniform index | training fixed $\mu=0.8$; inference dynamic | **bell, on by default** | v | σ=1 noise | [code](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/flow_match.py#L462-L472) |
| Lumina-Image-2.0 | logit-normal(0,1) | training dynamic ($\mu=1.15$ at 1024²); inference static 6 | none | v | t=1 clean | [code](https://github.com/Alpha-VLLM/Lumina-Image-2.0/blob/4a4d6f856115db07e8ae127280ebcc3d9f65004e/transport/transport.py#L111-L137) |
| SD3 / SD3.5 | paper: logit-normal(0,1) | inference static 3 | — | v | σ=1 noise | paper; [inference code](https://github.com/Stability-AI/sd3.5/blob/8565799a3b41eb0c7ba976d18375f0f753f56402/sd3_infer.py#L503-L530) |
| FLUX.1 | no training code | inference dynamic $\mu$: 0.5→1.15 | — | v | σ=1 noise | [inference code](https://github.com/black-forest-labs/flux/blob/802fb4713906133fcbd0d8dc5351620ca4773036/src/flux/sampling.py#L277-L305) |
| Z-Image / HiDream-I1 / HunyuanImage-2.1 | no training code | inference static 6 / 6 or 3 / 5 | — | v | — | inference code |

</div>

### A.2 Video models

<div class="table-scroll" role="region" aria-label="Video models" tabindex="0">

| Model | Sampling | Shift | Explicit weight | Prediction → target | Video-specific | Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Wan 2.1 (paper) | logit-normal | not stated | none | v | — | paper |
| Wan 2.1/2.2 (DiffSynth) | uniform index on shift-5 grid, one t per step | static 5; official inference 5 or 12 | **bell, on by default** | v | TI2V first frame clean, t=0, no loss; 2.2 MoE experts trained separately, split at σ≈0.875 | [code](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/loss.py#L11-L32) |
| HunyuanVideo-1.5 | logit-normal(0,1) | training static 3, validation 5 | none | v | I2V with probability 0.3; first frame still in the loss | [code](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755) |
| Open-Sora 2.0 | logit-normal(0,1) | **dynamic**: res_lin(tokens)·$\sqrt T$, same in training and inference | none | v | condition frames still in the loss by default | [code](https://github.com/hpcaitech/Open-Sora/blob/7ad6a96a135feb81f755c84fb391818718f6beb2/scripts/diffusion/train.py#L384-L390) |
| Open-Sora-Plan 1.3 | stratified uniform integer t | zero-terminal-SNR | **Min-SNR-5** | DDPM v-pred | averaged over non-padding frames | [code](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0491d5789c81105451710bbb2eae6ea63c4fe63c/opensora/train/train_t2v_diffusers.py#L754-L770) |
| Open-Sora-Plan 1.5 | logit-normal(0,1) | dynamic (spatial tokens only) | none | v | — | [code](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0d7decfc3a9d50060afaae020614d4d4897c509b/mindspeed_mm/models/diffusion/opensoraplanv1_5_scheduler.py#L171-L187) |
| LTX-2 | logit-normal(μ(tokens), 1), quantile-stretched, 10% uniform mixed in | dynamic, μ 0.95→2.05 | none | v | condition tokens at t=0 and excluded from the loss | [code](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py#L77-L134) |
| CogVideoX | uniform integer t | logSNR shift (3 for 2B) | $1/(1-\bar\alpha)$, **cancels to plain v-MSE** | v-pred | I2V by channel concat | [code](https://github.com/zai-org/CogVideo/blob/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/finetune/models/cogvideox_t2v/lora_trainer.py#L124-L174) |
| Mochi 1 (fine-tuning) | uniform | none | none | $x-\epsilon$ | — | [code](https://github.com/genmoai/mochi/blob/15c9bad662df1fa3e7b53136423695b286484c08/demos/fine_tuner/train.py#L289-L373) |
| Cosmos-Predict2 | $\log\sigma\sim\mathcal N(0,1)$ | video σ×√24 (about shift 4.9) | $(1+\sigma)^2/\sigma^2$, **cancels to plain v-MSE** | v | — | [code](https://github.com/nvidia-cosmos/cosmos-predict2/blob/661da4774b0ca41d082a0ecbeb47550bcf07e03f/cosmos_predict2/models/video2world_model.py#L440-L452) |
| Cosmos-Predict2.5 | logit-normal(0,1) | static 5; code asserts dynamic is unsupported | asserted uniform | v | — | [code](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135) |
| HunyuanVideo 1.0 | paper: logit-normal | inference 7 (17 under 20 steps) | none | v | — | paper |
| MAGI-1 | paper: logit-normal(0, 0.5) + shift | about 70% of compute on the noisiest 30% | — | v | — | paper |
| Movie Gen / Seedance 1.0 | paper: logit-normal; Seedance adds a resolution- and duration-dependent shift | — | — | v | — | paper |

</div>

### A.3 Research codebases and unified multimodal models

<div class="table-scroll" role="region" aria-label="Research codebases and unified models" tabindex="0">

| Model | Sampling | Shift | Explicit weight | Prediction → target (implicit weight) | Other | Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EDM | $\ln\sigma\sim\mathcal N(-1.2,1.2^2)$ | — | $\lambda=1/c_\text{out}^2$ | effective weight 1 on the network output | — | [code](https://github.com/NVlabs/edm/blob/008a4e5316c8e3bfe61a62f874bddba254295afb/training/loss.py#L67-L79) |
| EDM2 | $\ln\sigma\sim\mathcal N(-0.4,1.0)$ (512) | — | $\lambda/e^{u(\sigma)}+u$, $u$ learned | same as EDM | — | [code](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/training_loop.py#L29-L40) |
| SiT | uniform | — | none | v | — | [code](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111) |
| REPA | uniform by default; logit-normal(0,1) optional | — | none (the `--weighting` flag actually changes sampling) | v | REPA loss ×0.5 | [code](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L56-L66) |
| LightningDiT | logit-normal(0,1) | none | none | v + cosine loss | — | [code](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118) |
| **JiT** | logit-normal, (−0.8, 0.8) in JiT's direction, i.e. (+0.8, 0.8) in σ | none; noise scaled up at high resolution | none | **x-prediction, v loss ⇒ $\|\Delta x\|^2/\max(\sigma,0.05)^2$** | — | [code](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63) |
| RAE | truncated logit-normal(0,1) | $s=\sqrt{CHW/4096}\approx6.93$ | none | v | — | [code](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181) |
| **SenseNova-U1/U1.5** | logit-normal, (−0.8, 0.8) in JiT's direction | off in launch scripts; noise ×$\sqrt{L/64}$ ≈ a $\ln c$ move | none (over time) | **x-prediction, v loss ⇒ $1/\sigma^2$** | per-token weight $1/\sqrt L$; noise-scale embedding | [code](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88) |
| BAGEL | logit-normal(0,1) | code default: training 1, inference 3; paper: pretraining 1, continued training 4 | none | v | code CE:MSE = 1:1, paper 0.25:1 | [code](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/modeling/bagel/bagel.py#L190-L192) |
| Show-o2 | logit-normal(0,1) | training fixed about 1.79; inference 3 | none | v | NTP loss coefficient 0.2 (stage 1) | [code](https://github.com/showlab/Show-o/blob/45a5a2de01d1ebd10cd5864d29310a76476cdf23/show-o2/transport/transport.py#L119-L139) |
| OmniGen2 | logit-normal(0,1) | training dynamic per image (3.16 at 1024²); inference uses another formula | none | v | — | [code](https://github.com/VectorSpaceLab/OmniGen2/blob/18e6f9d5271b517fcb32e999f10df943ae9b8f20/omnigen2/transport/transport.py#L127-L156) |
| BLIP3o | uniform | none | none | v | CE:diffusion = 1:1 | [code](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166) |

</div>

## References

- Ho, J., Jain, A. & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. arXiv:2006.11239.
- Nichol, A. & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML 2021. arXiv:2102.09672.
- Song, Y., Durkan, C., Murray, I. & Ermon, S. (2021). *Maximum Likelihood Training of Score-Based Diffusion Models*. NeurIPS 2021. arXiv:2101.09258.
- Kingma, D. P., Salimans, T., Poole, B. & Ho, J. (2021). *Variational Diffusion Models*. NeurIPS 2021. arXiv:2107.00630.
- Choi, J. et al. (2022). *Perception Prioritized Training of Diffusion Models*. CVPR 2022. arXiv:2204.00227.
- Karras, T., Aittala, M., Aila, T. & Laine, S. (2022). *Elucidating the Design Space of Diffusion-Based Generative Models*. NeurIPS 2022. arXiv:2206.00364.
- Hang, T. et al. (2023). *Efficient Diffusion Training via Min-SNR Weighting Strategy*. ICCV 2023. arXiv:2303.09556.
- Kingma, D. P. & Gao, R. (2023). *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*. NeurIPS 2023. arXiv:2303.00848.
- Karras, T. et al. (2024). *Analyzing and Improving the Training Dynamics of Diffusion Models*. CVPR 2024. arXiv:2312.02696.
- Esser, P. et al. (2024). *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. ICML 2024. arXiv:2403.03206.
- Hang, T., Gu, S., Geng, X. & Guo, B. (2024). *Improved Noise Schedule for Diffusion Training*. arXiv:2407.03297.
- Kim et al. (2025). *Adaptive Non-uniform Timestep Sampling for Accelerating Diffusion Model Training*. CVPR 2025. arXiv:2411.09998.
- Black Forest Labs et al. (2025). *FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space*. arXiv:2506.15742.
- Li, T. & He, K. (2025). *Back to Basics: Let Denoising Generative Models Denoise*. arXiv:2511.13720.
- Team Wan (2025). *Wan: Open and Advanced Large-Scale Video Generative Models*. arXiv:2503.20314.
- SenseNova (2026). *SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture*. arXiv:2605.12500.
