---
tocDepth: 3
widgets: timestep
title: "Reweight the Sampler, or the Loss?"
description: "When training diffusion and flow models, there are two ways to make the model learn more at some noise levels: draw them more often, or multiply their loss by a larger weight. On average the two give the same thing, but the weighted version has a noisier gradient. This post explains why, checks it with a small experiment that can be computed exactly, and looks at what the training code of SD3, FLUX, Wan, HunyuanVideo, Open-Sora, JiT, BAGEL and others actually does."
---

Each step of training a diffusion or flow model goes like this: draw a random noise level, add that much noise to a clean image, ask the network to undo it, and compute the error. If you think some noise levels matter more and want the model to learn more there, you have two options:

- **Change the sampling** (timestep reweighting): draw those noise levels more often.
- **Change the weight** (loss reweighting): keep the sampling as is, and when those noise levels come up, multiply their loss by a larger number.

Both are common in code. SD3 changes the distribution timesteps are drawn from, which is changing the sampling. EDM multiplies each noise level's loss by a factor $\lambda(\sigma)$, which is changing the weight. DiffSynth-Studio uses both when training Wan. Some code looks like it changes the weight but actually changes nothing, such as CogVideoX's `weights = 1 / (1 - alphas_cumprod)`; Section 2 explains why.

This post tries to answer three questions. Is there any difference between the two? If so, where is it? And of all the weights and distributions in these models, which ones are derived and which ones are found by trial?

The main results are in boxes. Derivations are folded; click to open them.

<div class="note">

**The short version**

1. Both options optimize the same objective. What matters is the product "sampling frequency × weight"; how you split it between the two does not change the objective ([Result 1](#r1)).
2. Many weights are hidden in what the network outputs. Whether the network predicts x or v changes the loss by a factor that depends on the noise level. Convert before reading a weight in code ([Result 2](#r2)).
3. Weights are good for making the loss the same size at every noise level, and most of that can be derived. Sampling is good for deciding where to spend more training, and that is mostly found by experiment ([Result 3](#r3)). The common shift operation is just a translation of the sampling distribution ([Result 4](#r4)).
4. The difference between the two is in the random fluctuation of the gradient. With weights the gradient is noisier, by roughly $1/\text{ESS}$ times. ESS is a number between 0 and 1 that gets smaller the more uneven the weights are ([Result 5](#r5)). Under Adam this also makes every step shorter ([Result 6](#r6)).
5. In a small experiment that can be computed exactly, using weights has the same effect as shrinking the batch to ESS times its size, and tuning the learning rate does not make up for it ([Result 7](#r7)). So to make the model learn more at some noise levels, change the sampling, not the weight.

</div>

The experiment in Section 6 is a convex problem whose optimum can be computed directly, so we can measure exactly how far training is from the optimum. Appendix A collects what the training code of 30+ open-source models actually does, each entry linked to a pinned commit.

**Notation.** This post uses $\sigma\in[0,1]$ for how much noise there is: $\sigma=1$ is pure noise and $\sigma=0$ is the clean image:

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon,\qquad v=\epsilon-x .
$$

Here $x$ is the clean image, $\epsilon$ is Gaussian noise, and $v$ is the "velocity" a flow model predicts. This matches SD3, FLUX and diffusers. The Wan paper, JiT, SenseNova and others go the other way and use $t=1$ for the clean image; when reading their code, substitute $\sigma=1-t$. The tables in Appendix A mark which direction each codebase uses.

## 1. Both options optimize the same objective

First, write down the training objective. Let $p(\sigma)$ be the distribution noise levels are drawn from, $w(\sigma)$ the loss weight, and $\ell_\theta(\sigma)$ the average error at noise level $\sigma$:

$$
\mathcal L(\theta)=\mathbb E_{\sigma\sim p}\big[\,w(\sigma)\,\ell_\theta(\sigma)\,\big],\qquad
\ell_\theta(\sigma)=\mathbb E_{x,\epsilon}\,\big\|f_\theta(x_\sigma,\sigma)-y\big\|^2 ,
$$

where $f_\theta$ is the network and $y$ is what it predicts (for example $v$).

Write the average as an integral and you see that $p$ and $w$ only appear as a product. So the product $p\,w$ can be renormalized into a new distribution. Let $Z=\mathbb E_p[w]$ be the average weight and $q(\sigma)=p(\sigma)w(\sigma)/Z$. $q$ is non-negative and integrates to 1, so it is a valid probability distribution, and

$$
\mathcal L(\theta)=\int p(\sigma)w(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\int q(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\cdot\mathbb E_{\sigma\sim q}\big[\ell_\theta(\sigma)\big].
$$

In other words, "draw from $p$ and multiply by $w$" and "draw from $q$ with no weight" compute the same thing, up to the constant $Z$.

<div class="key" id="r1">

The training objective depends only on the product "sampling distribution × weight", $p\cdot w$. "Draw from $p$, multiply by $w$" and "draw from $q\propto p\,w$, no weight" optimize the same function, and their average gradients differ only by the constant $Z$. So they have the same optimum, and on average each step goes in the same direction.

</div>

$Z$ is just the average weight, and it only affects the overall size of the gradient. If the weights average 2, the weighted form's gradient is twice the other form's, which is the same as doubling the learning rate. Under SGD, dividing the learning rate by $Z$ undoes it. Under Adam you don't even need that: Adam divides the gradient by its own running size, so if the gradient doubles, the numerator and denominator both double and the update stays the same (Section 5.3 goes into this).

None of this is new. Equation (18) of the SD3 paper says it directly: drawing timesteps from some distribution is the same as drawing them uniformly and multiplying by a weight. VDM (Kingma et al., 2021) and Kingma & Gao (2023) reach the same conclusion from the variational bound: the noise schedule does not change the objective, only how noisy the gradient is during training.

So if the objective is the same, where do the two forms differ? In how much the gradient computed at each step jitters. Averaged over many steps the two gradients are identical, but the random fluctuation in a single step has a different size; mathematically, the second moment of the gradient (the average of its square) differs. Section 5 computes this. Before that, it helps to look closely at the "weights" in code, because many of them are not what they look like.

## 2. Weights hidden in what the network outputs

This section asks: is the loss weight written in the code the weight that actually takes effect? Not necessarily, because what the network predicts also brings in a weight.

A network can predict the noise $\epsilon$, the clean image $x$, or the velocity $v$. Knowing one of them plus the current input $x_\sigma$, you can compute the other two. If the network outputs $\hat v$, then

$$
\hat x=x_\sigma-\sigma\hat v,\qquad \hat\epsilon=x_\sigma+(1-\sigma)\hat v .
$$

So for the same prediction, the errors measured on the three quantities are related by

$$
\|\hat x-x\|^2=\sigma^2\,\|\hat v-v\|^2,\qquad
\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\,\|\hat v-v\|^2 .
$$

<details class="derive"><summary>Derivation</summary>

From $x_\sigma=(1-\sigma)x+\sigma\epsilon$ and $v=\epsilon-x$, substituting $\epsilon=x+v$ into the first gives $x_\sigma=x+\sigma v$, so $x=x_\sigma-\sigma v$; then $\epsilon=x+v$ gives $\epsilon=x_\sigma+(1-\sigma)v$. The network's $\hat x$ and $\hat\epsilon$ come from $\hat v$ by the same formulas. Subtracting: $\hat x-x=-\sigma(\hat v-v)$ and $\hat\epsilon-\epsilon=(1-\sigma)(\hat v-v)$. Square both.

</details>

So with the network outputting the same thing, computing the MSE on $x$ is the same as computing it on $v$ and multiplying by $\sigma^2$. Measuring the error on a different quantity adds a weight that depends on $\sigma$. All three examples below come from real code.

**The network predicts x, the loss is on v.** JiT (Li & He, 2025) has the network output the clean image $\hat x$ directly, converts it to $\hat v=(\hat x-x_\sigma)/\sigma$, and compares with the true $v$:

```python
x_pred = self.net(z, t.flatten(), labels_dropped)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)   # in JiT, 1 - t is σ
loss = (v - v_pred) ** 2
```

By the conversion above, this multiplies the error on x by $1/\sigma^2$: the smaller σ, the larger the amplification, and it goes to infinity as σ→0. The code uses `clamp_min(t_eps)` to keep the denominator at 0.05 or above, so the amplification is at most $1/0.05^2=400$. The generation loss of SenseNova-U1/U1.5 copies this almost line for line. Why amplify? At small σ the input $x_\sigma$ is already almost the clean image, so the error on x is tiny to begin with. Without amplification these noise levels would contribute almost nothing to training, and the model would not learn the last bit of detail.

**The network predicts v, the loss is on x.** The diffusers SD3 training script defaults to `precondition_outputs=1`: it turns the network's $\hat v$ into $\hat x=x_\sigma-\sigma\hat v$ and compares with $x$. By the conversion above, that multiplies the error on v by $\sigma^2$, so the less noise, the smaller the weight. This weight is not in any variable called `weighting`, but it is on by default.

**Looks like a weight, actually cancels.** In CogVideoX's fine-tuning code the network predicts v (DDPM-style v-prediction). The code first converts the output to the clean image $\hat x_0$, then computes

```python
weights = 1 / (1 - alphas_cumprod[timesteps])
loss = torch.mean((weights * (latent_pred - latent) ** 2).reshape(batch_size, -1), dim=1)
```

In DDPM's way of adding noise (the VP path), $\bar\alpha$ is the fraction of clean signal. Under this path, $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$, so $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$. Multiplying by $1/(1-\bar\alpha)$ turns it back into the unweighted v error. NVIDIA Cosmos-Predict2's $(1+\sigma)^2/\sigma^2$ is the same: applied to the $\hat x_0$ error, it exactly cancels the conversion factor.

<details class="derive"><summary>Derivation: the conversion on the VP path</summary>

The VP path is $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$, and the v-prediction target is $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$. Check directly:

$$
\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,v=\bar\alpha\,x_0+(1-\bar\alpha)\,x_0=x_0 ,
$$

so $\hat x_0=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v$, and subtracting gives $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$.

</details>

<div class="key" id="r2">

Computing the MSE on a different quantity multiplies it by a weight that depends on $\sigma$: the error on x = the error on v × $\sigma^2$, and the error on ε = the error on v × $(1-\sigma)^2$. Before reading a weight in code, convert the loss to one quantity (v, say), then see what weight it really applies. Otherwise it is easy to mistake a plain conversion for a design choice, or to miss a real weight hidden in the conversion.

</div>

## 3. What weights are good for: making the loss the same size at every noise level

Section 1 says weights and sampling are interchangeable, so why have weights at all? Because there is one thing only a weight can do: change how large each sample's gradient is. Sampling only decides how often a noise level shows up; it cannot change how large its gradient is when it does.

Why change the gradient size? All noise levels share one network. If one noise level's loss is naturally 100 times larger than the others, its gradient is much larger too, training is dominated by it, and the other noise levels barely learn. Weights can bring these losses to the same scale.

EDM (Karras et al., 2022) was the first to spell this out. Note that EDM's $\sigma$ is the standard deviation of the noise and is not limited to $[0,1]$. It writes the denoiser as $D=c_\text{skip}(\sigma)\,x+c_\text{out}(\sigma)\,F_\theta$, where $F_\theta$ is the network's own output, $c_\text{skip}$ and $c_\text{out}$ are two factors that depend on $\sigma$, and $\sigma_\text{data}$ is the standard deviation of the data. The loss weight is

$$
\lambda(\sigma)=\frac{\sigma^2+\sigma_\text{data}^2}{(\sigma\,\sigma_\text{data})^2}=\frac{1}{c_\text{out}(\sigma)^2}.
$$

So $\lambda\cdot c_\text{out}^2=1$: measured on the network's own output $F_\theta$, every noise level has weight 1. The paper's reason is that this makes the loss about the same size at every noise level when training starts. This is often called preconditioning, meaning the scale of the problem is evened out before optimizing.

EDM2 (Karras et al., 2024) found that this balance only holds at the start. After training for a while, the losses at different noise levels grow and shrink on their own and are uneven again. Its fix is to learn one more number $u(\sigma)$ for each $\sigma$ and change the loss to $\lambda(\sigma)\,\ell/e^{u(\sigma)}+u(\sigma)$. At the optimum, $e^{u}$ equals that noise level's current average loss, so each noise level's loss is divided by its own size and stays around 1. EDM2 also changed Adam's $\beta_2$ from 0.999 to 0.99. $\beta_2$ sets how long Adam remembers the gradient size, and lowering it lets Adam keep up with changes in gradient size faster. Section 5 comes back to this.

<details class="derive"><summary>Derivation: why e^u ends up equal to the average loss</summary>

Let $L(\sigma)=\mathbb E[\lambda(\sigma)\,\ell]$. Differentiating in $u$: $-L\,e^{-u}+1=0$, so the optimal $e^{u}=L$. The gradient with respect to the network parameters is then $\nabla_\theta L/e^{u}=\nabla_\theta L/L$: each noise level's loss is divided by its own current size.

</details>

In rectified flow, using $v$ as the prediction target already does this. $v=\epsilon-x$, and the noise $\epsilon$ is independent of the image $x$, so the variance of $v$ is the sum of the two:

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x).
$$

This does not depend on $\sigma$. Whatever the noise level, the thing being predicted has the same size, so the loss is naturally on the same scale. That is why almost every flow-matching codebase in Appendix A sets $w=1$: the scale is already aligned and there is no need for a weight. The $1/\sigma^2$ in JiT and SenseNova follows the same logic: it converts the error on x back to v, whose size is constant.

<div class="key" id="r3">

Loss weights are good for making the gradient about the same size at every noise level. What they should be follows from what the network predicts and how large the target is, so most of it can be derived. The v target in rectified flow already has a size independent of $\sigma$, so $w=1$ is the usual choice.

</div>

## 4. What sampling is good for: deciding where to spend training

Once the loss sizes are aligned, gradients at different noise levels are about the same size, but they are not equally worth learning:

- At small $\sigma$ the input is almost the clean image, and the network can mostly copy its input. There is little to learn.
- At large $\sigma$ the input is almost all noise, and the best the network can do is predict something close to the average of all the data. Not much to learn there either.
- The middle range decides composition and content, and that is where the loss still has plenty of room to drop.

So more training samples should go to the middle. Figure 5a of the EDM paper shows this directly: after training, the loss drops noticeably only in the middle range, so EDM draws $\ln\sigma$ from the normal distribution $\mathcal N(-1.2,\,1.2^2)$, which covers that range. SD3 compared several sampling distributions, including uniform and logit-normal, and logit-normal(0, 1) did best overall. Logit-normal means: draw a normally distributed number $u$, then squash it into the range 0 to 1 with a sigmoid, $\sigma=1/(1+e^{-u})$. It has fewer samples at the two ends and more in the middle. These distributions and their parameters are found by experiment: there are reasons behind them, but no formula gives them directly.

### 4.1 A shift just translates the distribution

Almost all modern code applies a shift after drawing $\sigma$:

$$
\operatorname{shift}_s(\sigma)=\frac{s\,\sigma}{1+(s-1)\,\sigma}.
$$

With $s>1$ it pushes $\sigma$ toward 1 (pure noise). The formula looks complicated, but it becomes simple in logit coordinates. Logit is the inverse of the sigmoid, $\operatorname{logit}\sigma=\ln\big(\sigma/(1-\sigma)\big)$, and it stretches the range 0 to 1 over the whole real line. In these coordinates, a shift just adds a constant:

$$
\operatorname{logit}\big(\operatorname{shift}_s(\sigma)\big)=\operatorname{logit}\sigma+\ln s .
$$

<details class="derive"><summary>Derivation</summary>

$1-\operatorname{shift}_s(\sigma)=\dfrac{1+(s-1)\sigma-s\sigma}{1+(s-1)\sigma}=\dfrac{1-\sigma}{1+(s-1)\sigma}$, so

$$
\frac{\operatorname{shift}_s(\sigma)}{1-\operatorname{shift}_s(\sigma)}=\frac{s\,\sigma}{1-\sigma},
$$

and taking logs gives the result. FLUX's form $e^\mu/(e^\mu+1/\sigma-1)$, with numerator and denominator multiplied by $\sigma$, becomes $e^\mu\sigma/(1+(e^\mu-1)\sigma)$, which is the shift with $s=e^\mu$.

</details>

In logit coordinates a logit-normal is a normal distribution, and adding a constant translates that normal distribution.

<div class="key" id="r4">

In logit coordinates, shift $s$ is a translation by $\ln s$: logit-normal$(m,\,\text{std})$ after shift $s$ becomes logit-normal$(m+\ln s,\,\text{std})$. Tuning the shift and tuning the logit-normal mean are the same thing.

</div>

Appendix A.2 of the FLUX.1 Kontext report says this too. FLUX's "dynamic shift" is just $s=e^\mu$.

<div class="tw-mount" data-widget="shift">

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-shift-mobile.svg" /><img src="/figures/tw-shift.svg" alt="Left: the density of logit-normal(0,1) over the noise level σ, and its densities after shift 3 and shift 8, which pile up progressively toward the pure-noise end. Right: the same three distributions on a logit σ axis are three Gaussians of identical shape, translated by ln 3 and ln 8." width="1200" height="403" loading="lazy" /></picture>
<figcaption>On the σ axis a shift pushes the distribution toward noise; on the logit axis it just translates the normal distribution by ln s.</figcaption>
</figure>

</div>

### 4.2 Resolution and frame count: three ways to write the same thing

The higher the resolution, the more noise is needed. The reason is that neighboring pixels in a high-resolution image are very similar: with the same amount of noise, averaging nearby pixels still reveals the original image easily. SD3 uses an image whose pixels all have the same color to derive that when the pixel count goes from $n$ to $m$, the shift should be $\sqrt{m/n}$. From 256² to 1024² the theoretical value is 4; the paper uses 3.

<details class="derive"><summary>Derivation: an image with all pixels equal</summary>

Suppose every pixel equals the same value $c$. Each pixel observes $z_i=(1-\sigma)c+\sigma\epsilon_i$. Estimating $c$ by averaging $n$ pixels gives an error with standard deviation $\dfrac{\sigma}{(1-\sigma)\sqrt n}$. To make the uncertainty with $m$ pixels match that with $n$ pixels, we need

$$
\frac{\sigma_m}{1-\sigma_m}=\sqrt{\frac mn}\cdot\frac{\sigma_n}{1-\sigma_n},
$$

which is a logit translation of $\ln\sqrt{m/n}$. By Result 4, that is exactly the shift with $s=\sqrt{m/n}$.

</details>

The code in Appendix A writes this idea in three forms:

- **A direct shift**: SD3/SD3.5 use a fixed 3. FLUX at inference interpolates $\mu$ linearly in the token count (0.5 at 256 tokens, 1.15 at 4096 tokens, so $s$ goes from 1.65 to 3.16). Open-Sora 2.0 trains with $s=\text{res\_lin}(\text{tokens})\cdot\sqrt{T}$, which also counts the number of frames $T$. LTX-2 sets the logit mean from the total token count.
- **Scaling up the noise**: JiT and SenseNova do not shift. They multiply the noise by a factor $c$: $(1-\sigma)x+c\,\sigma\epsilon$. Making the noise $c$ times larger multiplies $\sigma/(1-\sigma)$ by $c$, which in logit coordinates is a translation by $\ln c$, the same effect as shift $c$. SenseNova's released launch scripts use $c=\sqrt{L/64}$, where $L$ is the number of image tokens. Its base sampling distribution follows JiT: logit-normal(−0.8, 0.8) in JiT's direction ($t=1$ clean). At $L=4096$, $c=8$, which moves the logit mean another $\ln 8\approx2.08$ toward noise, to −2.88; in the drawn samples, the median fraction of clean image is only about 0.05. Unlike a shift, scaling the noise also changes the size of the network's input, so SenseNova adds an embedding that tells the network the current $c$.
- **Scaling $\sigma$**: for video, Cosmos-Predict2 multiplies EDM's $\sigma$ by $\sqrt{24}$, which works out to roughly a shift of 4.9.

Wan 2.2 takes this idea all the way with two expert networks (MoE): one handles the high-noise range and the other the low-noise range. The $\sigma$ axis is cut in two, and each expert trains only on its own side, which amounts to each expert using a truncated sampling distribution.

This part is mostly experimental: the shape and parameters of the distribution are chosen by comparison experiments, and the derivations only tell you which direction to adjust and roughly by how much.

## 5. The real difference between the two: gradient fluctuation

Section 1 showed that the average gradients are the same. This section computes how much each step's gradient fluctuates.

### 5.1 With weights, the gradient is noisier

First, some definitions. Let $g_\theta(\sigma)$ be one sample's gradient without the weight (it also depends on the randomly drawn $x$ and $\epsilon$). Let $r(\sigma)^2=\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2$, which you can read as how large the gradient is at noise level $\sigma$.

To compare fluctuations, look at the average of a single sample's squared gradient, called the second moment. Near the optimum the average gradient is 0, so the second moment equals the variance, and it decides how much training jitters around the optimum at the end. The second moments of the two options are

$$
\begin{aligned}
\text{A: draw from } q \text{, multiply by } Z\quad &M_A=Z^2\,\mathbb E_{q}[r^2]=Z\,\mathbb E_p[w\,r^2],\\
\text{B: draw from } p \text{, multiply by } w\quad &M_B=\mathbb E_p[w^2\,r^2].
\end{aligned}
$$

<details class="derive"><summary>Derivation</summary>

A's per-sample gradient is $Z\,g_\theta(\sigma)$ with $\sigma\sim q$, so $M_A=Z^2\,\mathbb E_q[r^2]=Z^2\int\frac{p\,w}{Z}r^2=Z\,\mathbb E_p[w\,r^2]$. B's per-sample gradient is $w(\sigma)\,g_\theta(\sigma)$ with $\sigma\sim p$, so $M_B=\mathbb E_p[w^2r^2]$. Both have average $\mathbb E_p[w\,\nabla\ell]$.

</details>

If the gradient size $r(\sigma)$ is about the same at every noise level, the ratio is

$$
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{\mathbb E_p[w]^2}=\frac{1}{\text{ESS}},\qquad
\text{ESS}=\frac{(\mathbb E_p w)^2}{\mathbb E_p[w^2]}\le1 .
$$

ESS (effective sample size) comes from importance sampling. It is a number between 0 and 1 that measures how even the weights are. If all weights are equal, ESS = 1; the more uneven they are, the smaller the ESS and the noisier the gradient. Some examples: sampling uniformly and weighting by the logit-normal(0, 1) density gives an ESS of 0.78. The more concentrated the target distribution, the smaller the ESS: 0.56 for SD3 with shift 3, and only 0.23 for SenseNova's distribution at $L=1024$.

<div class="tw-mount" data-widget="ess"></div>

<div class="key" id="r5">

Implementing a distribution with weights (B) makes the per-sample gradient's second moment about $1/\text{ESS}$ times that of implementing it with sampling (A), where $\text{ESS}=(\mathbb E_pw)^2/\mathbb E_p[w^2]\le1$ gets smaller the more uneven the weights. This holds when the gradient size $r(\sigma)$ is about the same at every noise level.

</div>

So is moving all the weight into the sampling always best? Not quite. If you are allowed to pick any sampling distribution $\tilde q$ (and multiply by the matching weight so the average gradient is unchanged), the one with the least fluctuation is

$$
\tilde q^{\,*}(\sigma)\ \propto\ p(\sigma)\,w(\sigma)\,r(\sigma),\qquad M^*=\big(\mathbb E_p[w\,r]\big)^2 .
$$

<details class="derive"><summary>Derivation</summary>

Drawing from $\tilde q$ and multiplying by $p\,w/\tilde q$ leaves the average gradient unchanged, with second moment

$$
M(\tilde q)=\mathbb E_{\tilde q}\Big[\Big(\frac{p\,w}{\tilde q}\Big)^2r^2\Big]=\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma .
$$

By the Cauchy–Schwarz inequality, $\big(\int p\,w\,r\big)^2=\big(\int\frac{p\,w\,r}{\sqrt{\tilde q}}\sqrt{\tilde q}\big)^2\le\int\frac{p^2w^2r^2}{\tilde q}\cdot\int\tilde q=M(\tilde q)$, with equality when $\tilde q\propto p\,w\,r$. A and B are special cases ($\tilde q=q$ and $\tilde q=p$), so $M^*\le M_A$ and $M^*\le M_B$.

</details>

In other words, the ideal sampling distribution also multiplies by each noise level's gradient size $r(\sigma)$: draw more where the gradient is large, less where it is small. Common weight designs ignore this term. A is best only when $r$ is about the same at every noise level.

Earlier papers all support this:

- Improved DDPM (Nichol & Dhariwal, 2021) found that directly optimizing the weighted objective DDPM's theory gives (the variational bound) made the gradient too noisy. So it drew timesteps with $p_t\propto\sqrt{\mathbb E[L_t^2]}$ and multiplied by $1/p_t$ to keep the average unchanged, which moves the weight into the sampling.
- When Song et al. (2021) trained on CIFAR-10, sampling uniformly and multiplying by the weight gave a loss variance of 98.48; sampling according to the weight brought it down to 0.068.
- Appendix A.6 of Hang et al. (2024) gives the most direct comparison: the same Cosine-Ply distribution gives FID-10K 7.98 when used for sampling and 8.88 when used as a loss weight (lower is better).
- Kim et al. (2025) measured gradient variances differing by up to about 100× across timesteps, which shows that the $r(\sigma)$ in the optimal distribution above really does vary a lot in real models.

### 5.2 A real example: sampling and weights canceling each other

DiffSynth-Studio is ModelScope's training framework. The official Wan and Qwen-Image repos ship inference code only, so people training these two models mostly use DiffSynth. When it trains Wan, both options are on:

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

Drawing indices uniformly on a shift-5 grid is the same as drawing $u\sim U(0,1)$ and setting $\sigma=5u/(1+4u)$. Solving back gives $u=\sigma/(5-4\sigma)$ and $du/d\sigma=5/(5-4\sigma)^2$, so the density of the drawn $\sigma$ is $p(\sigma)\propto 5/(5-4\sigma)^2$: the pure-noise end is drawn 25 times as often as the clean end. But the bell weight is 0 at $\sigma=1$. So the sampling keeps drawing toward pure noise, and the weight multiplies the loss there by nearly 0. The figure shows the result.

<div class="tw-mount" data-widget="diffsynth">

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-diffsynth-mobile.svg" /><img src="/figures/tw-diffsynth.svg" alt="Left: when DiffSynth trains Wan, the sampling density rises monotonically from 0.2 at σ=0 to 5 at σ=1; the bell-shaped loss weight peaks at σ=0.5 and is zero at both ends; their product peaks around σ=0.8. Right: split into 10 bins in σ, the last bin [0.9, 1.0) gets 36% of the samples but only 10% of the effective weight; the ESS/N of the weights is 0.69." width="1200" height="403" loading="lazy" /></picture>
<figcaption>When DiffSynth trains Wan, sampling pushes the batch toward pure noise and the weight pushes that end's gradient back down.</figcaption>
</figure>

</div>

The range $\sigma\in[0.9,1.0)$ gets 36% of the samples but only 10% of the weight. By the formula in the previous section, the ESS of these weights is 0.69, so about 31% of each batch is wasted. The same effect (the product $p\cdot w$, peaking at $\sigma\approx0.8$) could be had by drawing from that distribution directly, without wasting a single sample.

### 5.3 What happens under Adam

The analysis above is for SGD. Large models usually use Adam, whose update is

$$
\Delta\theta=-\eta\,\frac{\hat m}{\sqrt{\hat v}+\varepsilon},
$$

where $\hat m$ is a moving average of the gradient and $\hat v$ is a moving average of the squared gradient (this $\hat v$ has nothing to do with the velocity $v$ above). Adam divides the gradient by $\sqrt{\hat v}$, which adjusts the step size automatically based on the gradient's recent size. This has three consequences:

1. **The overall scale of the weight does not matter.** Multiply the weight by a constant and $\hat m$ and $\sqrt{\hat v}$ grow by the same factor, so their ratio is unchanged. Only how the weight varies with $\sigma$ matters; its average $Z$ does not.
2. **The noisier the gradient, the shorter the step.** Roughly, $\hat m\approx G$ (the average gradient, i.e. the useful signal) and $\hat v\approx G^2+\operatorname{Var}$ (Var is the gradient's variance), so each coordinate's step is about $\eta\,|G|/\sqrt{G^2+\operatorname{Var}}$. With the same signal, more variance means a larger denominator and a shorter step. B has more variance, so at the same learning rate each of its steps is shorter.
3. **An occasional large gradient has a long-lasting effect.** If the weight is very large at some $\sigma$, now and then a very large gradient gets drawn, and $\hat v$ jumps with it. With $\beta_2=0.999$, $\hat v$ remembers roughly the last 1000 steps, and the step size stays small for all of them. EDM2 lowered $\beta_2$ to 0.99 precisely to make Adam forget faster.

<div class="key" id="r6">

Under Adam, the overall scale of the weight does not matter, but a larger gradient variance raises $\sqrt{\hat v}$ and makes every step shorter, by roughly $\sqrt{1/\text{ESS}}$ times. Occasional large gradients from places where the weight is very large also keep the step size small for a long time afterward.

</div>

Gradient clipping (SenseNova's `clip_grad_norm=1.0`, for example) shrinks overly large gradients before Adam sees them, which blocks these spikes, but it also changes the direction of the clipped step. I did not find a diffusion paper that studies how loss weights and Adam interact. The three points above are my own reasoning; Section 6 tests point 2 with an experiment.

### 5.4 The curvature is the same for both

One more question: do the two options change the shape of the optimization problem itself? No. The curvature of the loss surface is described by the Hessian (the matrix of second derivatives), and both options have the same average Hessian, $\mathbb E_p[w(\sigma)\,H_\sigma]$. So the shape of the loss surface, the optimum, and which directions are hard to optimize are all the same. If the objective is quadratic, the only difference between the two is gradient noise. The next section's experiment uses this to measure gradient noise on its own.

## 6. A small experiment with a computable optimum

### 6.1 Setup

In a real diffusion model many factors are mixed together, which makes it hard to see the effect of gradient noise alone. So I designed a small convex problem whose optimum can be computed directly:

- **Data**: a mixture of 8 Gaussians in the plane (8 points on a circle, each with a little spread). The noising and the prediction target follow this post's notation, $x_\sigma=(1-\sigma)x+\sigma\epsilon$, $v=\epsilon-x$.
- **Model**: a linear model $\hat v=\phi(x_\sigma,\sigma)^\top\theta$. $\phi$ is a fixed 530-dimensional feature map (random Fourier features plus Legendre polynomials), and only $\theta$ is trained. The objective is then a quadratic function of $\theta$, so I can solve for the optimum $\theta^*$ and optimal value $J^*$ directly from 2 million samples, then measure $J(\theta)-J^*$ during training, i.e. how far training is from the optimum (called the excess below). By Section 5.4 the two options have exactly the same Hessian here, so any difference seen can only come from gradient noise.

I picked four target distributions $p^*$, each matching a real model's configuration:

| Target distribution | Real configuration | ESS of B |
| :--- | :--- | :--- |
| logit-normal(0, 1) | SD3 default | 0.78 |
| shift-5 grid × bell weight | DiffSynth training Wan | 0.69 |
| logit-normal(ln 3, 1) | SD3 with shift 3 | 0.56 |
| logit-normal(2.19, 0.8) | SenseNova's distribution at $L=1024$ | 0.23 |

Each target is implemented four ways, all with the same average gradient:

- **A**: draw from $p^*$ directly, no weight (change the sampling).
- **B**: draw from a base distribution, multiply by $p^*/\text{base}$ (change the weight). The base is uniform for the first three rows; the DiffSynth row uses its own original implementation.
- **C**: draw from Section 5.1's optimal distribution $\tilde q^{\,*}\propto p^*\cdot r$ and multiply by $p^*/\tilde q^{\,*}$. $r(\sigma)$ is measured at the optimum, which real training does not have, so this is a "cheating" theoretical best.
- **E**: like A, but with the batch shrunk to $64\times\text{ESS}$, to test whether B is just A with a smaller batch.

<div class="setup">

Batch 64, 20,000 steps. SGD and Adam each try 5 learning rates, and each option uses its own best learning rate. 3 random seeds. The metric is the mean excess $J(\theta)-J^*$ over the last 10% of steps, geometric mean across seeds. Code and full results are in `experiments/timestep_weighting/`.

</div>

### 6.2 Results

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-curves-mobile.svg" /><img src="/figures/tw-toy-curves.svg" alt="Four panels, one per target distribution; the vertical axis is the log excess objective under Adam and the horizontal axis is log steps. In each panel A and the oracle C nearly coincide and B stays above them; E, which is A with the shrunk batch, nearly coincides with B. The smaller the ESS, the larger the gap between B and A: in the SenseNova panel B ends with about 1.8 times A's excess." width="1400" height="396" loading="lazy" /></picture>
<figcaption>Training curves under Adam, each option at its own best learning rate. B and "A with a smaller batch" nearly coincide.</figcaption>
</figure>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-summary-mobile.svg" /><img src="/figures/tw-toy-summary.svg" alt="Left: per-sample gradient second moment at the optimum relative to A. B measures 1.32, 1.47, 1.81 and 4.36, against 1/ESS predictions of 1.29, 1.46, 1.77 and 4.44; C is about 1. Middle: at each method's best learning rate, B's final excess as a multiple of A's: 1.06, 1.14, 1.26, 1.65 under SGD and 1.09, 1.18, 1.18, 1.81 under Adam. Right: the ratio of B to A with the shrunk batch, all between 0.97 and 1.04." width="1500" height="398" loading="lazy" /></picture>
<figcaption>Left: gradient noise matches the 1/ESS prediction. Middle: tuning the learning rate does not make it up. Right: changing the weight equals shrinking the batch to ESS times its size.</figcaption>
</figure>

**Gradient noise matches the 1/ESS prediction.** At the optimum, B's per-sample gradient second moment is 1.32, 1.47, 1.81 and 4.36 times A's, against Section 5.1's predicted 1/ESS of 1.29, 1.46, 1.77 and 4.44. In this experiment $r(\sigma)$ changes little where $p^*$ puts most of its samples, so the simple formula is accurate enough.

**Tuning the learning rate does not make it up.** A smaller learning rate lowers the noise but also slows convergence. With each option at its best learning rate, B still ends 1.06 to 1.65 times as far from the optimum as A (SGD) and 1.09 to 1.81 times (Adam), and the gap grows as the ESS shrinks.

**Changing the weight equals shrinking the batch.** After shrinking A's batch to $64\times\text{ESS}$, its ratio to B is between 0.97 and 1.04, nearly identical.

<div class="key" id="r7">

In this experiment, implementing a distribution with weights has the same effect as implementing it with sampling but with only ESS times the batch. With each option at its best learning rate the gap remains (1.06–1.65× under SGD, 1.09–1.81× under Adam), and it grows as the ESS shrinks.

</div>

By this conversion, about 31% of each batch is wasted when DiffSynth trains Wan, and anyone reproducing SenseNova's high-resolution distribution with uniform sampling plus weights would waste about 77%.

**Each Adam step is about $\sqrt{1/\text{ESS}}$ times shorter.** At the same learning rate, B's $\sqrt{\hat v}$ at the end of training averages 1.15, 1.22, 1.34 and 2.06 times A's, almost the same as $\sqrt{1/\text{ESS}}$ (1.13, 1.21, 1.33, 2.11). This confirms point 2 of Section 5.3: late in training $\hat v$ is mostly gradient noise, B is noisier, and Adam automatically shortens its steps. It also explains why in the SenseNova case B's curve falls behind from the start, not just at the level where it settles.

**The theoretical best C brings no extra benefit here**; its ratio to A is between 0.97 and 1.02. The reason, again, is that $r(\sigma)$ is about constant where it matters, and then the optimal distribution reduces to A. In real networks the gradient size can differ a lot across noise levels (Kim et al. measured variances differing by about 100×), so adaptive sampling by $p\cdot w\cdot r$ might help, but this experiment cannot show it.

**Limitations.** This is a convex linear model; the two options share the Hessian and the optimum, so the difference comes entirely from noise. Real deep networks are not convex, and the sampling distribution may also affect what representations the network learns at each noise level, none of which this experiment can measure. But Section 5's analysis of gradient fluctuation does not rely on convexity, so the conclusion that changing the weight equals shrinking the batch should hold in real training too.

## 7. What frontier models actually do

Appendix A lists each model's code in detail; here is the summary.

**Most code changes only the sampling.** The mainstream recipe is logit-normal (usually mean 0, std 1) plus a shift, with weight $w=1$. HunyuanVideo-1.5, Open-Sora 2.0, Open-Sora-Plan 1.5, LTX-2, Cosmos-Predict2.5, Sana, Lumina-Image-2.0, BAGEL, OmniGen2 and Show-o2 all do this. Video models also put the frame count into the shift, such as Open-Sora 2.0's $\sqrt{T}$ and Cosmos-Predict2's $\sqrt{24}$.

**Explicit loss weights are rare.** Only EDM/EDM2, DiffSynth (Wan, Qwen-Image) and Open-Sora-Plan 1.3 have one on by default. Open-Sora-Plan 1.3 uses Min-SNR-5: the weight is set from the signal-to-noise ratio (SNR, the energy of the clean signal relative to the noise) and capped at 5. Cosmos-Predict2.5 even asserts `self.weight == "uniform"` in code.

**Wan uses both.** The official Wan 2.1/2.2 repos have no training code. The paper only says timesteps are drawn from a logit-normal and does not mention a loss weight. But DiffSynth, which people actually use to train Wan, uses a shift-5 grid plus a bell weight, which is not what the paper describes.

**Training and inference shifts often differ**:

| Model | Training shift | Inference shift |
| :--- | :--- | :--- |
| HunyuanVideo-1.5 | 3 | 5 |
| Show-o2 | about 1.79 (fixed 729 tokens) | 3 |
| BAGEL (code default) | 1 | 3 |
| Lumina-Image-2.0 | dynamic, about 3.16 at 1024² | fixed 6 |
| Wan 2.2 T2V (DiffSynth) | 5 | 12 (official) |

This is not necessarily a bug. The model takes $\sigma$ as an input during training, so the inference shift only decides how the few dozen sampling steps are spread along the $\sigma$ axis, and it can be tuned on its own. But it does show that the training distribution and the inference step spacing are two separate choices that should not be mixed up.

**Some community scripts silently drop the shift or reverse its direction.** The diffusers FLUX and Qwen-Image training scripts read a scheduler config with a "dynamic shift" that only takes effect when given the resolution, but training never passes it, so no shift is applied at all. The diffusers Lumina2 script adds noise with the reversed $(1-\sigma)\epsilon+\sigma x$, but takes $\sigma$ from a shift grid that pushes toward 1, so the shift ends up pushing samples toward the clean end.

Looking back over the history, the field has kept moving from changing weights to changing sampling. DDPM did not use the weights its theory derived. Improved DDPM and Song et al. moved weights into the sampling distribution to reduce gradient noise. EDM separated the two jobs: weights align the loss size, sampling allocates training. Since SD3, mainstream code changes almost only the sampling.

## 8. Practical advice

1. **Convert to one quantity before reading a weight.** Write every loss as "error on v × some factor", then decide whether the factor is a real weight, a plain conversion, or the two canceling.
2. **To learn more at some noise levels, change the sampling.** With weights, only ESS of the batch is really doing work. Use weights only to align loss sizes, and give them a cap, like JiT's clamp or Min-SNR's limit.
3. **Don't let sampling and weights pull in opposite directions on the same noise levels.** If you need both, multiply them, normalize the product into one distribution $p\cdot w/Z$, and draw from that directly.
4. **A shift is a translation of the logit mean.** When adapting to resolution and frame count, a shift, scaling the noise, and scaling $\sigma$ all have the same effect. Pick one; don't stack them.
5. **Check the time direction and confirm the shift actually takes effect.** Neither bug in Section 7 raises an error; they just quietly change the distribution used for training.
6. **Under Adam, watch for $\hat v$ being pushed up by large gradients.** If the weight differs a lot across noise levels, consider lowering $\beta_2$, or switch to sampling.

## Appendix A: what training code actually does

Checked on 2026-11-28. Linked entries were read from source at a pinned commit (not run); entries marked "paper" have no public training code, so only the paper's description is cited. All σ values are converted to this post's convention (σ=1 is pure noise); the code of JiT, SenseNova, Lumina-Image-2.0 and the diffusers Lumina2 script itself uses t=1 for clean. The "Weight" column lists both the weight written explicitly in code and the implicit weight from what the network outputs (Section 2). Unless noted, the network predicts v and the loss is computed on v.

### A.1 Image models and training frameworks

<div class="table-scroll" role="region" aria-label="Image models" tabindex="0">

| Model | Sampling | Shift | Weight |
| :--- | :--- | :--- | :--- |
| [diffusers SD3 script](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/src/diffusers/training_utils.py#L366-L408) | logit-normal(0,1) | fixed 3 | implicit $\sigma^2$ (predicts v, loss on x); `sigma_sqrt`, `cosmap` optional |
| diffusers FLUX / Qwen-Image scripts | uniform | none (dynamic shift never takes effect) | none |
| [diffusers Lumina2 script](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/examples/dreambooth/train_dreambooth_lora_lumina2.py#L1380-L1417) | uniform | fixed 6, but reversed, so it pushes toward clean | none |
| [kohya sd-scripts (FLUX)](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/flux_train_utils.py#L521-L587) | uniform by default; sigmoid, `flux_shift` optional | fixed 3 | `sigma_scaled` on by default; docs suggest turning it off |
| [ai-toolkit](https://github.com/ostris/ai-toolkit/blob/89680b0e84a6aa0540d44b93025056b128369e54/toolkit/samplers/custom_flowmatch_sampler.py#L131-L145) | logit-normal(0,1) grid | none by default | bell table, off by default |
| [x-flux](https://github.com/XLabs-AI/x-flux/blob/47495425dbed499be1e8e5a6e52628b07349cba2/train_flux_lora_deepspeed.py#L199-L271) | uniform on the shifted grid | fixed for 1024², about 3.16 | none |
| [Sana](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75) | logit-normal(0,1) | fixed 3 (same at 512 and 1024) | `sqrt(1+σ²)/σ` available, off by default |
| [Qwen-Image (DiffSynth)](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/flow_match.py#L462-L472) | uniform grid index | training fixed $\mu=0.8$; inference dynamic | **bell, on by default** |
| [Lumina-Image-2.0](https://github.com/Alpha-VLLM/Lumina-Image-2.0/blob/4a4d6f856115db07e8ae127280ebcc3d9f65004e/transport/transport.py#L111-L137) | logit-normal(0,1) | training dynamic ($\mu=1.15$ at 1024²); inference fixed 6 | none |
| SD3 / SD3.5 (paper; [inference code](https://github.com/Stability-AI/sd3.5/blob/8565799a3b41eb0c7ba976d18375f0f753f56402/sd3_infer.py#L503-L530)) | logit-normal(0,1) | inference fixed 3 | not stated |
| FLUX.1 ([inference code](https://github.com/black-forest-labs/flux/blob/802fb4713906133fcbd0d8dc5351620ca4773036/src/flux/sampling.py#L277-L305)) | no training code | inference dynamic, $\mu$ from 0.5 to 1.15 | not stated |
| Z-Image / HiDream-I1 / HunyuanImage-2.1 | no training code | inference fixed 6 / 6 or 3 / 5 | not stated |

</div>

The diffusers Lumina2 script predicts the reversed $x-\epsilon$, which differs from v only in sign.

### A.2 Video models

<div class="table-scroll" role="region" aria-label="Video models" tabindex="0">

| Model | Sampling | Shift | Weight |
| :--- | :--- | :--- | :--- |
| Wan 2.1 (paper) | logit-normal | not stated | none |
| [Wan 2.1/2.2 (DiffSynth)](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/loss.py#L11-L32) | uniform index on a shift-5 grid, one t per step | training 5; official inference 5 or 12 | **bell, on by default** |
| [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755) | logit-normal(0,1) | training 3, validation 5 | none |
| [Open-Sora 2.0](https://github.com/hpcaitech/Open-Sora/blob/7ad6a96a135feb81f755c84fb391818718f6beb2/scripts/diffusion/train.py#L384-L390) | logit-normal(0,1) | dynamic: res_lin(tokens)·$\sqrt T$, same in training and inference | none |
| [Open-Sora-Plan 1.3](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0491d5789c81105451710bbb2eae6ea63c4fe63c/opensora/train/train_t2v_diffusers.py#L754-L770) | stratified uniform integer t | zero-terminal-SNR schedule | **Min-SNR-5** |
| [Open-Sora-Plan 1.5](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0d7decfc3a9d50060afaae020614d4d4897c509b/mindspeed_mm/models/diffusion/opensoraplanv1_5_scheduler.py#L171-L187) | logit-normal(0,1) | dynamic, spatial tokens only | none |
| [LTX-2](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py#L77-L134) | logit-normal(μ(tokens), 1), quantile-stretched, 10% uniform mixed in | dynamic, μ from 0.95 to 2.05 | none |
| [CogVideoX](https://github.com/zai-org/CogVideo/blob/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/finetune/models/cogvideox_t2v/lora_trainer.py#L124-L174) | uniform integer t | logSNR shift (3 for 2B) | $1/(1-\bar\alpha)$, cancels to unweighted |
| [Mochi 1 (fine-tuning)](https://github.com/genmoai/mochi/blob/15c9bad662df1fa3e7b53136423695b286484c08/demos/fine_tuner/train.py#L289-L373) | uniform | none | none |
| [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2/blob/661da4774b0ca41d082a0ecbeb47550bcf07e03f/cosmos_predict2/models/video2world_model.py#L440-L452) | $\log\sigma\sim\mathcal N(0,1)$ | video σ×√24, about shift 4.9 | $(1+\sigma)^2/\sigma^2$, cancels to unweighted |
| [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135) | logit-normal(0,1) | fixed 5; code asserts dynamic is unsupported | code asserts unweighted |
| HunyuanVideo 1.0 (paper) | logit-normal | inference 7 (17 under 20 steps) | none |
| MAGI-1 (paper) | logit-normal(0, 0.5) + shift | about 70% of training on the noisiest 30% | not stated |
| Movie Gen / Seedance 1.0 (paper) | logit-normal | Seedance adjusts the shift by resolution and duration | not stated |

</div>

Prediction targets: Open-Sora-Plan 1.3 and CogVideoX use DDPM v-prediction, Mochi 1 predicts $x-\epsilon$, and the rest predict v. Video-specific handling:

- Wan (DiffSynth): in TI2V the first frame stays clean (t=0) and is excluded from the loss; the two Wan 2.2 experts are split at σ≈0.875 and trained separately.
- HunyuanVideo-1.5: I2V with probability 0.3, and the first frame still counts in the loss. Open-Sora 2.0's condition frames also count in the loss by default.
- LTX-2: condition tokens are set to t=0 and excluded from the loss. Open-Sora-Plan 1.3 averages the loss over non-padding frames only. CogVideoX's I2V feeds the condition frame by channel concatenation.

### A.3 Research codebases and unified multimodal models

<div class="table-scroll" role="region" aria-label="Research codebases and unified models" tabindex="0">

| Model | Sampling | Shift | Weight |
| :--- | :--- | :--- | :--- |
| [EDM](https://github.com/NVlabs/edm/blob/008a4e5316c8e3bfe61a62f874bddba254295afb/training/loss.py#L67-L79) | $\ln\sigma\sim\mathcal N(-1.2,1.2^2)$ | — | $\lambda=1/c_\text{out}^2$, which is 1 on the network output |
| [EDM2](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/training_loop.py#L29-L40) | $\ln\sigma\sim\mathcal N(-0.4,1.0)$ (512) | — | $\lambda/e^{u(\sigma)}+u$, $u$ learned |
| [SiT](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111) | uniform | — | none |
| [REPA](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L56-L66) | uniform by default; logit-normal(0,1) optional | — | none (the `--weighting` flag actually changes sampling) |
| [LightningDiT](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118) | logit-normal(0,1) | none | none |
| [**JiT**](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63) | logit-normal(0.8, 0.8) | none; noise scaled up at high resolution | **implicit $1/\max(\sigma,0.05)^2$** (predicts x, loss on v) |
| [RAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181) | truncated logit-normal(0,1) | $s=\sqrt{CHW/4096}\approx6.93$ | none |
| [**SenseNova-U1/U1.5**](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88) | logit-normal(0.8, 0.8) | off in launch scripts; noise ×$\sqrt{L/64}$, about a logit move of $\ln c$ | **implicit $1/\sigma^2$** (same as JiT) |
| [BAGEL](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/modeling/bagel/bagel.py#L190-L192) | logit-normal(0,1) | code default: training 1, inference 3; paper: pretraining 1, continued training 4 | none |
| [Show-o2](https://github.com/showlab/Show-o/blob/45a5a2de01d1ebd10cd5864d29310a76476cdf23/show-o2/transport/transport.py#L119-L139) | logit-normal(0,1) | training fixed about 1.79; inference 3 | none |
| [OmniGen2](https://github.com/VectorSpaceLab/OmniGen2/blob/18e6f9d5271b517fcb32e999f10df943ae9b8f20/omnigen2/transport/transport.py#L127-L156) | logit-normal(0,1) | training dynamic per image (3.16 at 1024²); inference uses another formula | none |
| [BLIP3o](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166) | uniform | none | none |

</div>

In their own direction (t=1 clean), JiT and SenseNova write the sampling distribution as logit-normal(−0.8, 0.8); the table converts it to the σ direction. Other details: SenseNova weights each token's loss by $1/\sqrt L$ and adds a noise-scale embedding; LightningDiT adds a cosine loss; REPA's alignment loss has coefficient 0.5; BAGEL's code uses a text-to-image loss ratio of CE:MSE = 1:1, the paper 0.25:1; Show-o2's stage-1 text loss coefficient is 0.2; BLIP3o uses CE and diffusion loss at 1:1.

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
