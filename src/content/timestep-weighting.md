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

<details class="derive"><summary>Derivation: the expected gradients differ only by the constant Z</summary>

**Step 1: $q$ is a valid distribution.** Assume the weights are non-negative, $w(\sigma)\ge0$, and $Z=\mathbb E_p[w]>0$. Then $q=p\,w/Z\ge0$, and

$$
\int q(\sigma)\,d\sigma=\frac{1}{Z}\int p(\sigma)\,w(\sigma)\,d\sigma=\frac{1}{Z}\,\mathbb E_p[w]=\frac{Z}{Z}=1 .
$$

**Step 2: the gradient of the objective.** Assume $\ell_\theta(\sigma)$ is differentiable in $\theta$ with an integrable gradient, so the derivative can move inside the integral (dominated convergence):

$$
\nabla_\theta\mathcal L=\nabla_\theta\int p\,w\,\ell_\theta\,d\sigma=\int p(\sigma)\,w(\sigma)\,\nabla_\theta\ell_\theta(\sigma)\,d\sigma .
$$

**Step 3: form B (draw from $p$, multiply by $w$).** The per-sample gradient is $w(\sigma)\nabla_\theta\ell_\theta(\sigma)$ with $\sigma\sim p$. Its expectation is

$$
\mathbb E_{\sigma\sim p}\big[w\,\nabla_\theta\ell_\theta\big]=\int p\,w\,\nabla_\theta\ell_\theta\,d\sigma=\nabla_\theta\mathcal L .
$$

**Step 4: form A (draw from $q$, no weight).** The per-sample gradient is $\nabla_\theta\ell_\theta(\sigma)$ with $\sigma\sim q$. Substituting $q=p\,w/Z$:

$$
\mathbb E_{\sigma\sim q}\big[\nabla_\theta\ell_\theta\big]=\int\frac{p\,w}{Z}\,\nabla_\theta\ell_\theta\,d\sigma=\frac{1}{Z}\,\nabla_\theta\mathcal L .
$$

**Conclusion.** The two expected gradients point the same way and differ in size by a factor $Z$. Multiplying A's gradient by $Z$ (equivalently, its learning rate) makes the expectations identical. The points where the gradient vanishes are the same too, so the optimum is the same.

</details>

<div class="key" id="r1">

The training objective depends only on the product "sampling distribution × weight", $p\cdot w$. "Draw from $p$, multiply by $w$" and "draw from $q\propto p\,w$, no weight" optimize the same function, and their average gradients differ only by the constant $Z$. So they have the same optimum, and on average each step goes in the same direction.

</div>

$Z$ is just the average weight, and it only affects the overall size of the gradient. If the weights average 2, the weighted form's gradient is twice the other form's, which is the same as doubling the learning rate. Under SGD, dividing the learning rate by $Z$ undoes it. Under Adam you don't even need that: Adam divides the gradient by its own running size, so if the gradient doubles, the numerator and denominator both double and the update stays the same (Section 5.3 goes into this).

None of this is new. Equation (18) of the SD3 paper says it directly: drawing timesteps from some distribution is the same as drawing them uniformly and multiplying by a weight. VDM (Kingma et al., 2021) and Kingma & Gao (2023) reach the same conclusion from the variational bound: the noise schedule does not change the objective, only how noisy the gradient is during training.

So if the objective is the same, where do the two forms differ? In how much the gradient computed at each step jitters. Averaged over many steps the two gradients are identical, but the random fluctuation in a single step has a different size; mathematically, the second moment of the gradient (the average of its square) differs. Section 5 computes this. Before that, it helps to look closely at the "weights" in code, because many of them are not what they look like.

## 2. Weights hidden in what the network outputs

This section asks two questions. First, is the loss weight written in the code the weight that actually takes effect? Not necessarily, because what the network predicts also brings in a weight (Section 2.1). Second, EDM, flow matching and DDPM each write the noise level their own way; when are they actually the same training (Section 2.2)?

### 2.1 Computing the error on a different quantity adds a weight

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

**Step 1: write $x$ in terms of $v$.** From $v=\epsilon-x$ we get $\epsilon=x+v$. Substitute into $x_\sigma=(1-\sigma)x+\sigma\epsilon$:

$$
x_\sigma=(1-\sigma)x+\sigma(x+v)=x+\sigma v
\quad\Longrightarrow\quad
x=x_\sigma-\sigma v .
$$

**Step 2: write $\epsilon$ in terms of $v$.** Using $\epsilon=x+v$ again:

$$
\epsilon=(x_\sigma-\sigma v)+v=x_\sigma+(1-\sigma)v .
$$

**Step 3: the network's predictions use the same formulas.** When the network outputs $\hat v$, define $\hat x=x_\sigma-\sigma\hat v$ and $\hat\epsilon=x_\sigma+(1-\sigma)\hat v$. Note that $x_\sigma$ is the network's input, so it is the same quantity for the true and predicted values.

**Step 4: subtract; $x_\sigma$ cancels.**

$$
\hat x-x=(x_\sigma-\sigma\hat v)-(x_\sigma-\sigma v)=-\sigma(\hat v-v),\qquad
\hat\epsilon-\epsilon=(1-\sigma)(\hat v-v).
$$

**Step 5: take squared norms.** For any constant $c$ and vector $a$, $\|c\,a\|^2=c^2\|a\|^2$. So $\|\hat x-x\|^2=\sigma^2\|\hat v-v\|^2$ and $\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\|\hat v-v\|^2$.

</details>

So with the network outputting the same thing, computing the MSE on $x$ is the same as computing it on $v$ and multiplying by $\sigma^2$. Measuring the error on a different quantity adds a weight that depends on $\sigma$. All three examples below come from real code.

**The network predicts x, the loss is on v.** JiT (Li & He, 2025) has the network output the clean image $\hat x$ directly, converts it to $\hat v=(x_\sigma-\hat x)/\sigma$ (JiT's code uses the opposite direction, $v=x-\epsilon$, hence `x_pred - z`), and compares with the true $v$:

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

<details class="derive"><summary>Derivation: the conversion on the VP path, and Cosmos's weight</summary>

**CogVideoX.** DDPM's VP path is $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$, and the v-prediction target is defined as $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$.

Step 1, compute the two terms separately:

$$
\sqrt{\bar\alpha}\,x_t=\bar\alpha\,x_0+\sqrt{\bar\alpha(1-\bar\alpha)}\,\epsilon,\qquad
\sqrt{1-\bar\alpha}\,v=\sqrt{\bar\alpha(1-\bar\alpha)}\,\epsilon-(1-\bar\alpha)\,x_0 .
$$

Step 2, subtract; the $\epsilon$ terms cancel:

$$
\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,v=\bar\alpha\,x_0+(1-\bar\alpha)\,x_0=x_0 .
$$

Step 3, the code uses the same formula to get $\hat x_0=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v$ from $\hat v$. Subtracting step 2 gives $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$; squaring gives $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$.

Step 4, multiply by the weight in the code:

$$
\frac{1}{1-\bar\alpha}\,\|\hat x_0-x_0\|^2=\frac{1-\bar\alpha}{1-\bar\alpha}\,\|\hat v-v\|^2=\|\hat v-v\|^2 .
$$

**Cosmos-Predict2.** It uses EDM's noise scale $\sigma_e$ (not limited to $[0,1]$): noise is added as $x_0+\sigma_e\epsilon$, then divided by $1+\sigma_e$ to get the rectified-flow input

$$
\frac{x_0+\sigma_e\epsilon}{1+\sigma_e}=(1-\sigma)\,x_0+\sigma\,\epsilon,\qquad \sigma=\frac{\sigma_e}{1+\sigma_e}.
$$

By the first derivation above, $\|\hat x_0-x_0\|^2=\sigma^2\|\hat v-v\|^2=\dfrac{\sigma_e^2}{(1+\sigma_e)^2}\|\hat v-v\|^2$. Multiplying by the weight $(1+\sigma_e)^2/\sigma_e^2$ gives exactly $\|\hat v-v\|^2$.

</details>

<div class="key" id="r2">

Computing the MSE on a different quantity multiplies it by a weight that depends on $\sigma$: the error on x = the error on v × $\sigma^2$, and the error on ε = the error on v × $(1-\sigma)^2$. Before reading a weight in code, convert the loss to one quantity (v, say), then see what weight it really applies. Otherwise it is easy to mistake a plain conversion for a design choice, or to miss a real weight hidden in the conversion.

</div>

### 2.2 In terms of signal-to-noise ratio: when EDM, flow and DDPM are the same training

Section 2.1 compared everything at the same σ. But different codebases do not even define "noise level" the same way. Flow uses $\sigma\in[0,1]$. EDM uses a noise scale $\sigma_e\in(0,\infty)$ and adds noise as $x+\sigma_e\epsilon$. DDPM uses a discrete step $t$ and looks up a table of $\bar\alpha_t$. To compare them, we first need a shared coordinate. The natural choice is the signal-to-noise ratio (SNR): the variance of the signal in the input divided by the variance of the noise. Writing $\sigma_d$ for the standard deviation of the data, the SNRs of the three ways of adding noise are

$$
\text{flow: }\ \frac{(1-\sigma)^2\sigma_d^2}{\sigma^2},\qquad
\text{EDM: }\ \frac{\sigma_d^2}{\sigma_e^2},\qquad
\text{VP (DDPM): }\ \frac{\bar\alpha\,\sigma_d^2}{1-\bar\alpha}.
$$

Below we use its logarithm $\lambda=\ln\text{SNR}$, called the log-SNR. A larger λ means a cleaner input; a smaller λ means closer to pure noise.

Two inputs with the same SNR carry exactly the same content and differ only by an overall scale. For example, divide the flow input by $1-\sigma$:

$$
\frac{(1-\sigma)\,x+\sigma\,\epsilon}{1-\sigma}=x+\frac{\sigma}{1-\sigma}\,\epsilon ,
$$

The right side is the EDM form with $\sigma_e=\sigma/(1-\sigma)$. This is the same conversion used for Cosmos in Section 2.1. Dividing the VP input by $\sqrt{\bar\alpha}$ also gives the EDM form. Networks usually rescale their input to a similar size first (in EDM this factor is called $c_{in}$), which absorbs the overall scale. So the choice of how to write the noising does not by itself affect training. What does affect it is the value, at each λ, of the four things described below.

The same conversion also gives $\ln\sigma_e=\ln\sigma-\ln(1-\sigma)=\operatorname{logit}\sigma$. So SD3 drawing σ from logit-normal$(m,s)$ and EDM drawing $\sigma_e$ with $\ln\sigma_e\sim\mathcal N(m,s^2)$ are the same distribution, down to the parameters.

One more point is easy to miss: **"draw t uniformly" means nothing until you fix the schedule.** With t uniform, the density that lands on λ is

$$
p(\lambda)=\frac{1}{|d\lambda/dt|},
$$

so the flatter the schedule curve, the more samples land there. Fixing a noise schedule and drawing t uniformly therefore amounts to choosing a $p(\lambda)$. Flow with uniform σ, VP's cosine schedule and DDPM's linear β give three different $p(\lambda)$.

<details class="derive"><summary>Derivation: the SNR of each way of adding noise, logit-normal versus log-normal, and the density that uniform sampling puts on λ</summary>

**Step 1: SNR.** Write each input as $a\,x+b\,\epsilon$. Each dimension of $x$ has variance $\sigma_d^2$, each dimension of $\epsilon$ has variance 1, and the two are independent. The signal part $a\,x$ has variance $a^2\sigma_d^2$ and the noise part $b\,\epsilon$ has variance $b^2$, so $\text{SNR}=a^2\sigma_d^2/b^2$. The three forms are: flow $a=1-\sigma,\ b=\sigma$; EDM $a=1,\ b=\sigma_e$; VP $a=\sqrt{\bar\alpha},\ b=\sqrt{1-\bar\alpha}$. Substituting gives the three expressions in the text.

**Step 2: convert everything to $\sigma_e$.** Multiplying the input by a positive number multiplies both $a$ and $b$ by it, so the SNR is unchanged. Dividing the flow input by $1-\sigma$ gives $x+\frac{\sigma}{1-\sigma}\epsilon$, so $\sigma_e=\frac{\sigma}{1-\sigma}$. Dividing the VP input by $\sqrt{\bar\alpha}$ gives $x+\sqrt{\frac{1-\bar\alpha}{\bar\alpha}}\,\epsilon$, so $\sigma_e=\sqrt{(1-\bar\alpha)/\bar\alpha}$. In all three forms the SNR equals $\sigma_d^2/\sigma_e^2$, hence

$$
\lambda=\ln\frac{\sigma_d^2}{\sigma_e^2}=2\ln\sigma_d-2\ln\sigma_e .
$$

**Step 3: logit-normal is log-normal.** From $\sigma_e=\sigma/(1-\sigma)$, take logs: $\ln\sigma_e=\ln\sigma-\ln(1-\sigma)=\operatorname{logit}\sigma$. If $\operatorname{logit}\sigma\sim\mathcal N(m,s^2)$, then $\ln\sigma_e$ is the same random variable and also follows $\mathcal N(m,s^2)$. By Step 2, $\lambda=2\ln\sigma_d-2\ln\sigma_e\sim\mathcal N(2\ln\sigma_d-2m,\ 4s^2)$.

**Step 4: the density of λ when t is uniform.** λ is a monotone function of t. The probability that t falls in a small interval $dt$ is $1\cdot|dt|$ (the uniform density is 1), and then λ falls in the corresponding small interval $d\lambda$ with the same probability: $p(\lambda)\,|d\lambda|=|dt|$. So $p(\lambda)=|dt/d\lambda|=1/|d\lambda/dt|$.

**Step 5: three examples.**

- Flow, σ uniform: $\lambda=2\ln\sigma_d-2\operatorname{logit}\sigma$. Since $\frac{d}{d\sigma}\operatorname{logit}\sigma=\frac{1}{\sigma}+\frac{1}{1-\sigma}=\frac{1}{\sigma(1-\sigma)}$, we get $|d\lambda/d\sigma|=\frac{2}{\sigma(1-\sigma)}$ and $p(\lambda)=\frac{\sigma(1-\sigma)}{2}$. It peaks at $\sigma=0.5$ with value $1/8$.
- VP cosine, t uniform: $\bar\alpha=\cos^2(\pi t/2)$ (ignoring the small offset in the original), so $\sigma_e=\tan(\pi t/2)$ and $\lambda=2\ln\sigma_d-2\ln\tan(\pi t/2)$. Differentiating: $\frac{d}{dt}\ln\tan\frac{\pi t}{2}=\frac{\pi}{2}\cdot\frac{1}{\sin(\pi t/2)\cos(\pi t/2)}=\frac{\pi}{\sin(\pi t)}$, where the last step uses $2\sin\theta\cos\theta=\sin2\theta$. So $p(\lambda)=\frac{\sin(\pi t)}{2\pi}$, with maximum $\frac{1}{2\pi}\approx0.16$, more concentrated in the middle than flow's 0.125.
- DDPM linear β (1000 steps, $\beta$ rising linearly from $10^{-4}$ to 0.02): at the last step $\bar\alpha_T=\prod_i(1-\beta_i)\approx4.0\times10^{-5}$. With $\sigma_d=1$, $\lambda_{\min}=\ln\frac{\bar\alpha_T}{1-\bar\alpha_T}\approx-10.1$. It never trains at pure noise (λ = −∞), yet inference starts from pure noise.

</details>

<div class="tw-mount" data-widget="snr"></div>

So when are two training setups the same training? The following four things, as functions of λ, must all match:

1. **Sampling density $p(\lambda)$**: how often each noise level is drawn.
2. **Weight $w(\lambda)$**: up to a constant factor, because with Adam, multiplying the whole loss by a constant barely affects training (Section 5.3). The weight must include the part hidden in the output form, as in Section 2.1, so first convert every loss to the same quantity. Below, everything is converted to the MSE on ε.
3. **Preconditioning**: what the network input is multiplied by ($c_{in}$), and how the network output is combined into an estimate of the clean image, $\hat x=c_{skip}\,z+c_{out}\,F$. Section 3 covers EDM's coefficients in detail.
4. **Time conditioning**: whether the network is fed σ, t or $\ln\sigma_e/4$. Each is a one-to-one function of λ, so a large enough network does not care; but the time embedding resolves different ranges differently, so strictly speaking this must match too.

The first two together determine the objective, and only the product $p\cdot w$ matters ([Result 1](#r1)). With the same $p\cdot w$ split differently, the objective is the same and only the gradient noise differs (Section 5). The last two do not change the optimum, but they change how hard the optimization is.

Converted to the MSE on ε, the weights of common losses are:

| Network output and loss | Weight relative to ε-MSE |
|---|---|
| ε, MSE on ε | $1$ |
| x, MSE on x | $\sigma_e^2$ |
| Flow's v = ε − x | $(1+\sigma_e)^2$ |
| VP's v-prediction | $1+\sigma_e^2$ |
| EDM's F (with $\lambda(\sigma)$) | $1+\sigma_e^2/\sigma_d^2$ |

One example of "exactly the same" is EDM with $\sigma_d=1$ and VP's v-prediction. Both have weight $1+\sigma_e^2$, and the three preconditioning coefficients match term by term, so with the same $p(\lambda)$ they are the same training. Conversely, SD3 and EDM, even with the same $p(\lambda)$, differ in weight ($(1+\sigma_e)^2$ versus $1+\sigma_e^2$) and in preconditioning, so they are not the same training.

<details class="derive"><summary>Derivation: converting each loss to ε-MSE, and why EDM (σ_d = 1) equals VP's v-prediction</summary>

Everything below is in EDM's coordinates $z=x+\sigma_e\epsilon$. Any network output can be converted into a pair $(\hat x,\hat\epsilon)$ with $z=\hat x+\sigma_e\hat\epsilon$.

**Step 1: x.** The true values also satisfy $z=x+\sigma_e\epsilon$. Subtracting, $z$ cancels: $0=(\hat x-x)+\sigma_e(\hat\epsilon-\epsilon)$, i.e. $\hat x-x=-\sigma_e(\hat\epsilon-\epsilon)$. Squaring gives $\|\hat x-x\|^2=\sigma_e^2\,\|\hat\epsilon-\epsilon\|^2$.

**Step 2: flow's v.** Section 2.1 showed $\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\|\hat v-v\|^2$. From $\sigma=\frac{\sigma_e}{1+\sigma_e}$ we get $1-\sigma=\frac{1}{1+\sigma_e}$; substituting and rearranging: $\|\hat v-v\|^2=(1+\sigma_e)^2\,\|\hat\epsilon-\epsilon\|^2$.

**Step 3: VP's v.** VP's target is $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x$, and the prediction $\hat v$ is defined by the same formula, so

$$
\hat v-v=\sqrt{\bar\alpha}\,(\hat\epsilon-\epsilon)-\sqrt{1-\bar\alpha}\,(\hat x-x).
$$

By Step 1, $\hat x-x=-\sigma_e(\hat\epsilon-\epsilon)$, and $\sigma_e=\sqrt{(1-\bar\alpha)/\bar\alpha}$. Substituting:

$$
\hat v-v=\Big(\sqrt{\bar\alpha}+\frac{1-\bar\alpha}{\sqrt{\bar\alpha}}\Big)(\hat\epsilon-\epsilon)=\frac{\bar\alpha+(1-\bar\alpha)}{\sqrt{\bar\alpha}}\,(\hat\epsilon-\epsilon)=\frac{1}{\sqrt{\bar\alpha}}\,(\hat\epsilon-\epsilon).
$$

Also $\sigma_e^2=\frac{1-\bar\alpha}{\bar\alpha}=\frac{1}{\bar\alpha}-1$, so $\frac{1}{\bar\alpha}=1+\sigma_e^2$ and $\|\hat v-v\|^2=(1+\sigma_e^2)\,\|\hat\epsilon-\epsilon\|^2$.

**Step 4: EDM's F.** EDM writes $\hat x=c_{skip}z+c_{out}F$, and the training target $F$ is defined so that this holds for the true $x$. Subtracting gives $\hat x-x=c_{out}(\hat F-F)$. EDM's weight is $\lambda(\sigma)=1/c_{out}^2$, so its loss is

$$
\lambda(\sigma)\,\|\hat x-x\|^2=\|\hat F-F\|^2=\frac{\|\hat x-x\|^2}{c_{out}^2}.
$$

Substituting $c_{out}^2=\frac{\sigma_e^2\sigma_d^2}{\sigma_e^2+\sigma_d^2}$ and Step 1: $\|\hat F-F\|^2=\frac{\sigma_e^2+\sigma_d^2}{\sigma_e^2\sigma_d^2}\cdot\sigma_e^2\|\hat\epsilon-\epsilon\|^2=\Big(1+\frac{\sigma_e^2}{\sigma_d^2}\Big)\|\hat\epsilon-\epsilon\|^2$.

**Step 5: preconditioning of VP v-prediction.** VP's input is $x_t=\sqrt{\bar\alpha}\,x+\sqrt{1-\bar\alpha}\,\epsilon=\sqrt{\bar\alpha}\,z$, so $c_{in}=\sqrt{\bar\alpha}=\frac{1}{\sqrt{1+\sigma_e^2}}$. The CogVideoX derivation in Section 2.1 gives $\hat x=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v=\bar\alpha\,z-\sqrt{1-\bar\alpha}\,\hat v$, so

$$
c_{skip}=\bar\alpha=\frac{1}{1+\sigma_e^2},\qquad c_{out}=-\sqrt{1-\bar\alpha}=-\frac{\sigma_e}{\sqrt{1+\sigma_e^2}} .
$$

**Step 6: compare with EDM.** EDM's three coefficients are $c_{in}=\frac{1}{\sqrt{\sigma_e^2+\sigma_d^2}}$, $c_{skip}=\frac{\sigma_d^2}{\sigma_e^2+\sigma_d^2}$ and $c_{out}=\frac{\sigma_e\sigma_d}{\sqrt{\sigma_e^2+\sigma_d^2}}$. With $\sigma_d=1$ they become $\frac{1}{\sqrt{1+\sigma_e^2}}$, $\frac{1}{1+\sigma_e^2}$ and $\frac{\sigma_e}{\sqrt{1+\sigma_e^2}}$, which differ from Step 5 only in the sign of $c_{out}$. The sign just means the network learns $F=-\hat v$; the set of functions it can represent is identical. As for weights, Steps 3 and 4 both give $1+\sigma_e^2$ when $\sigma_d=1$. So with the same sampling distribution, the two are the same training. When $\sigma_d\ne1$, EDM's coefficients and weight change with $\sigma_d$ while VP v-prediction's do not, and the two are no longer the same.

**Step 7: compare SD3 with EDM.** The flow input is $x_\sigma=(1-\sigma)z$, so $c_{in}=1-\sigma=\frac{1}{1+\sigma_e}$. From $\hat x=x_\sigma-\sigma\hat v=(1-\sigma)z-\sigma\hat v$ we get $c_{skip}=\frac{1}{1+\sigma_e}$ and $c_{out}=-\frac{\sigma_e}{1+\sigma_e}$. These three coefficients differ from EDM's, and the weights $(1+\sigma_e)^2$ and $1+\sigma_e^2$ also differ, by exactly a factor of 2 at $\sigma_e=1$.

</details>

Try combining two setups yourself in the figure below.

<div class="tw-mount" data-widget="equiv"></div>

## 3. What weights are good for: making the loss the same size at every noise level

Section 1 says weights and sampling are interchangeable, so why have weights at all? Because there is one thing only a weight can do: change how large each sample's gradient is. Sampling only decides how often a noise level shows up; it cannot change how large its gradient is when it does.

Why change the gradient size? All noise levels share one network. If one noise level's loss is naturally 100 times larger than the others, its gradient is much larger too, training is dominated by it, and the other noise levels barely learn. Weights can bring these losses to the same scale.

EDM (Karras et al., 2022) was the first to spell this out. First, the problem. EDM measures the noise level by the noise standard deviation $\sigma$, which ranges from about 0.002 to 80 and is not limited to $[0,1]$; the network's input is $y=x+\sigma\epsilon$. If the network output the clean image directly and the MSE were computed on the clean image, then at small $\sigma$ the input is almost the answer and the error is near 0, while at large $\sigma$ the input is almost all noise and the error is as large as the whole image. The losses at different noise levels would differ by orders of magnitude.

EDM fixes this in two steps.

**Step one: the network only outputs a correction.** The denoised result is written as

$$
D(y)=c_\text{skip}(\sigma)\,y+c_\text{out}(\sigma)\,F_\theta(y),\qquad
c_\text{skip}=\frac{\sigma_\text{data}^2}{\sigma^2+\sigma_\text{data}^2},\quad
c_\text{out}=\frac{\sigma\,\sigma_\text{data}}{\sqrt{\sigma^2+\sigma_\text{data}^2}},
$$

where $F_\theta$ is the network's own output and $\sigma_\text{data}$ is the standard deviation of the data. $c_\text{skip}\,y$ is the part copied straight from the input; the network only supplies the remaining correction, scaled by $c_\text{out}$ to the right size. At small $\sigma$, $c_\text{skip}\approx1$: the result mostly copies the input, and the network fixes a small residual. At large $\sigma$, $c_\text{skip}\approx0$ and $c_\text{out}\approx\sigma_\text{data}$: the network has to draw essentially the whole image. The two coefficients are chosen so that the target the network fits has variance 1 at every noise level (derivation below).

**Step two: the loss weight is $\lambda=1/c_\text{out}^2$.** The network's part of $D$ is multiplied by $c_\text{out}$, so the error on the clean image is $c_\text{out}$ times the error on the network's output, and $c_\text{out}^2$ times after squaring. Multiplying by

$$
\lambda(\sigma)=\frac{1}{c_\text{out}(\sigma)^2}=\frac{\sigma^2+\sigma_\text{data}^2}{(\sigma\,\sigma_\text{data})^2}
$$

cancels that exactly, leaving an unweighted MSE on the network's output. Step one already made that MSE's target the same size at every noise level, so when training starts the loss is about the same size at every noise level.

This approach, evening out the scale of the problem before optimizing it, is often called preconditioning.

<details class="derive"><summary>Derivation: why λ = 1/c_out² means weight 1 on the network output</summary>

**Step 1: rewrite the loss in terms of $F_\theta$.** The network input is $y=x+\sigma\epsilon$ and the output is $D=c_\text{skip}\,y+c_\text{out}F_\theta$. So

$$
D-x=c_\text{out}\Big(F_\theta-\underbrace{\frac{x-c_\text{skip}\,y}{c_\text{out}}}_{F_\text{target}}\Big),\qquad
\lambda\,\|D-x\|^2=\lambda\,c_\text{out}^2\,\|F_\theta-F_\text{target}\|^2=\|F_\theta-F_\text{target}\|^2 ,
$$

where the last step uses $\lambda=1/c_\text{out}^2$. So for the network's own output, every noise level has weight 1.

**Step 2: $F_\text{target}$ has variance 1.** Let each coordinate of $x$ have variance $\sigma_\text{data}^2$, with $\epsilon$ standard Gaussian and independent of $x$. $x-c_\text{skip}y=(1-c_\text{skip})x-c_\text{skip}\sigma\epsilon$, and the variance of a sum of independent variables is the sum of their variances:

$$
\operatorname{Var}(x-c_\text{skip}y)=(1-c_\text{skip})^2\sigma_\text{data}^2+c_\text{skip}^2\sigma^2 .
$$

Substituting $1-c_\text{skip}=\sigma^2/(\sigma^2+\sigma_\text{data}^2)$:

$$
\frac{\sigma^4\sigma_\text{data}^2+\sigma_\text{data}^4\sigma^2}{(\sigma^2+\sigma_\text{data}^2)^2}
=\frac{\sigma^2\sigma_\text{data}^2(\sigma^2+\sigma_\text{data}^2)}{(\sigma^2+\sigma_\text{data}^2)^2}
=\frac{\sigma^2\sigma_\text{data}^2}{\sigma^2+\sigma_\text{data}^2}=c_\text{out}^2 .
$$

So $\operatorname{Var}(F_\text{target})=c_\text{out}^2/c_\text{out}^2=1$, independent of $\sigma$. The target the network fits has the same size at every noise level, and with weight 1, the loss starts out on the same scale at every noise level.

</details>

But this only makes the losses equal when training starts. EDM2 (Karras et al., 2024) found that after a while some noise levels' losses fall faster than others, and they are uneven again. Its fix is to divide each noise level's loss by its own current size automatically. Concretely, it learns one more function of the noise level, $u(\sigma)$. Since $\sigma$ is continuous, there is no way to store a separate number for each value, so EDM2 represents $u$ with a tiny network: $\ln\sigma/4$ goes through 128-dimensional Fourier features and then one linear layer that outputs a single number. This tiny network trains together with the main network, with the same optimizer and the same loss, which becomes

$$
\frac{\lambda(\sigma)\,\ell}{e^{u(\sigma)}}+u(\sigma).
$$

In EDM2's code it is these two lines:

```python
logvar = self.logvar_linear(self.logvar_fourier(c_noise))   # c_noise = ln(σ)/4; logvar is u(σ)
loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
```

Why does a $u$ trained this way end up equal to the average loss? Fix one $\sigma$. The derivative of the loss with respect to $u$ is $1-\lambda\ell/e^{u}$. If this noise level's loss is on average larger than $e^u$, the derivative is negative on average and gradient descent pushes $u$ up; if smaller, it pulls $u$ down. It stops exactly where $e^{u}=$ this noise level's current average weighted loss (derivation below). The $+u$ is essential: without it, $u$ would grow without bound and squash the loss to 0. The result is that the first term stays around 1: a noise level with a large loss is divided by a large number, and one with a small loss by a small number. After training $u$ is discarded; generation uses only the main network.

EDM2 also changed Adam's $\beta_2$ from 0.999 to 0.99. The larger $\beta_2$, the longer Adam remembers past gradient sizes (about 1000 steps for 0.999, about 100 for 0.99). Lowering it lets Adam keep up with changes in gradient size faster. Section 5.3 comes back to this.

<details class="derive"><summary>Derivation: why e^u ends up equal to the average loss</summary>

Fix one noise level $\sigma$ and let $L=\mathbb E[\lambda(\sigma)\,\ell]$ be its current average weighted loss. $u$ appears only in this noise level's term:

$$
J(u)=e^{-u}L+u .
$$

**Step 1: differentiate in $u$ and set to zero.** $\dfrac{dJ}{du}=-e^{-u}L+1=0$, so $e^{u}=L$.

**Step 2: check it is a minimum.** $\dfrac{d^2J}{du^2}=e^{-u}L>0$ (since $L>0$), so this is the unique minimum.

**Step 3: the gradient for the network parameters there.** $u$ does not depend on $\theta$, so

$$
\nabla_\theta J=e^{-u}\,\nabla_\theta L=\frac{\nabla_\theta L}{L}=\nabla_\theta\log L .
$$

Each noise level contributes the relative change of its own loss. If its loss is 10 times larger overall, this gradient does not change, so the noise levels stay balanced automatically.

</details>

In rectified flow, using $v$ as the prediction target already does this. $v=\epsilon-x$, and the noise $\epsilon$ is independent of the image $x$, so the variance of $v$ is the sum of the two:

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x).
$$

This does not depend on $\sigma$. Whatever the noise level, the thing being predicted has the same size, so the loss is naturally on the same scale. That is why almost every flow-matching codebase in Appendix A sets $w=1$: the scale is already aligned and there is no need for a weight. The $1/\sigma^2$ in JiT and SenseNova follows the same logic: it converts the error on x back to v, whose size is constant.

<details class="derive"><summary>Derivation: the variance of v does not depend on σ</summary>

For random variables $a,b$, $\operatorname{Var}(a-b)=\operatorname{Var}(a)+\operatorname{Var}(b)-2\operatorname{Cov}(a,b)$. Take $a=\epsilon$, $b=x$: the noise is drawn independently of the data, so $\operatorname{Cov}(\epsilon,x)=0$, and on each coordinate

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x)=1+\sigma_\text{data}^2 .
$$

The definition $v=\epsilon-x$ does not involve $\sigma$ at all, so its distribution is the same at every noise level. By contrast, for x-prediction the input is the answer as $\sigma\to0$ and the error goes to 0; ε-prediction behaves the same way as $\sigma\to1$. Their loss size varies with $\sigma$, and a weight has to make up for it.

</details>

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

**Step 1: compute $1-\operatorname{shift}_s(\sigma)$.** Over a common denominator:

$$
1-\frac{s\sigma}{1+(s-1)\sigma}=\frac{1+(s-1)\sigma-s\sigma}{1+(s-1)\sigma}=\frac{1-\sigma}{1+(s-1)\sigma}.
$$

**Step 2: take the ratio.** Dividing, the denominator $1+(s-1)\sigma$ cancels:

$$
\frac{\operatorname{shift}_s(\sigma)}{1-\operatorname{shift}_s(\sigma)}=\frac{s\,\sigma}{1-\sigma}.
$$

**Step 3: take logs.** $\ln(ab)=\ln a+\ln b$, so $\operatorname{logit}\operatorname{shift}_s(\sigma)=\ln s+\ln\dfrac{\sigma}{1-\sigma}=\operatorname{logit}\sigma+\ln s$.

**Step 4: the effect on the distribution.** If $\sigma$ follows logit-normal$(m,\text{std})$, i.e. $Z=\operatorname{logit}\sigma\sim\mathcal N(m,\text{std}^2)$, then $\operatorname{logit}\operatorname{shift}_s(\sigma)=Z+\ln s\sim\mathcal N(m+\ln s,\text{std}^2)$, which is logit-normal$(m+\ln s,\text{std})$.

**FLUX's form.** Multiplying the numerator and denominator of $e^\mu/(e^\mu+1/\sigma-1)$ by $\sigma$ gives $e^\mu\sigma/(e^\mu\sigma+1-\sigma)=e^\mu\sigma/(1+(e^\mu-1)\sigma)$, exactly the shift with $s=e^\mu$.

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

### 4.2 Resolution and frame count: three forms, one sampling distribution

The higher the resolution, the more noise is needed. The reason is that neighboring pixels in a high-resolution image are very similar: with the same amount of noise, averaging nearby pixels still reveals the original image easily. SD3 uses an image whose pixels all have the same color to derive that when the pixel count goes from $n$ to $m$, the shift should be $\sqrt{m/n}$. From 256² to 1024² the theoretical value is 4; the paper uses 3.

<details class="derive"><summary>Derivation: an image with all pixels equal</summary>

**Step 1: the observations.** Suppose every pixel equals the same value $c$, and each pixel gets independent noise: $z_i=(1-\sigma)c+\sigma\epsilon_i$, with $\epsilon_i$ independent standard Gaussians.

**Step 2: estimate $c$ from $n$ pixels.** The natural estimate averages and divides by $1-\sigma$:

$$
\hat c=\frac{1}{(1-\sigma)\,n}\sum_{i=1}^n z_i=c+\frac{\sigma}{1-\sigma}\cdot\frac1n\sum_{i=1}^n\epsilon_i .
$$

The average of $n$ independent standard Gaussians has variance $1/n$, i.e. standard deviation $1/\sqrt n$. So the estimate's error has standard deviation $\dfrac{\sigma}{(1-\sigma)\sqrt n}$. The more pixels, the easier it is to see $c$ at the same $\sigma$.

**Step 3: require both resolutions to be equally hard.** Set the error with $m$ pixels at $\sigma_m$ equal to the error with $n$ pixels at $\sigma_n$:

$$
\frac{\sigma_m}{(1-\sigma_m)\sqrt m}=\frac{\sigma_n}{(1-\sigma_n)\sqrt n}
\quad\Longrightarrow\quad
\frac{\sigma_m}{1-\sigma_m}=\sqrt{\frac mn}\cdot\frac{\sigma_n}{1-\sigma_n}.
$$

**Step 4: take logs.** $\operatorname{logit}\sigma_m=\operatorname{logit}\sigma_n+\ln\sqrt{m/n}$. By Result 4 this is the shift with $s=\sqrt{m/n}$. From 256² to 1024² the pixel count grows 16 times, so $s=\sqrt{16}=4$.

</details>

The code in Appendix A writes this idea in three forms:

- **A direct shift**: SD3/SD3.5 use a fixed 3. FLUX at inference interpolates $\mu$ linearly in the token count (0.5 at 256 tokens, 1.15 at 4096 tokens, so $s$ goes from 1.65 to 3.16). Open-Sora 2.0 trains with $s=\text{res\_lin}(\text{tokens})\cdot\sqrt{T}$, which also counts the number of frames $T$. LTX-2 sets the logit mean from the total token count.
- **Scaling up the noise**: JiT and SenseNova do not shift. They multiply the noise by a factor $c$: $(1-\sigma)x+c\,\sigma\epsilon$. Making the noise $c$ times larger multiplies $\sigma/(1-\sigma)$ by $c$, which in logit coordinates is a translation by $\ln c$, so the sampling distribution is the same as with shift $c$. It also changes the loss weight, though; see Section 4.3. SenseNova's released launch scripts use $c=\sqrt{L/64}$, where $L$ is the number of image tokens. Its base sampling distribution follows JiT: logit-normal(−0.8, 0.8) in JiT's direction ($t=1$ clean). At $L=4096$, $c=8$, which moves the logit mean another $\ln 8\approx2.08$ toward noise, to −2.88; in the drawn samples, the median fraction of clean image is only about 0.05. Unlike a shift, scaling the noise also changes the size of the network's input, so SenseNova adds an embedding that tells the network the current $c$.
- **Scaling $\sigma$**: for video, Cosmos-Predict2 multiplies EDM's $\sigma$ by $\sqrt{24}$, which works out to roughly a shift of 4.9.

<details class="derive"><summary>Derivation: why the three forms give the same sampling distribution, and the numbers in the text</summary>

**FLUX's $\mu$.** By the derivation above, the dynamic shift is $s=e^\mu$: $e^{0.5}\approx1.65$ and $e^{1.15}\approx3.16$.

**Scaling the noise.** The input is $(1-\sigma)x+c\,\sigma\epsilon$. Let $k=1-\sigma+c\sigma>0$ and divide the input by $k$:

$$
\frac{(1-\sigma)x+c\sigma\epsilon}{k}=(1-\sigma')\,x+\sigma'\epsilon,\qquad
\sigma'=\frac{c\sigma}{1-\sigma+c\sigma},\quad 1-\sigma'=\frac{1-\sigma}{1-\sigma+c\sigma}.
$$

So the noise-scaled input is the standard path's input at $\sigma'$, times a constant $k$. Dividing the two gives $\dfrac{\sigma'}{1-\sigma'}=c\cdot\dfrac{\sigma}{1-\sigma}$, and taking logs, $\operatorname{logit}\sigma'=\operatorname{logit}\sigma+\ln c$, the same as shift $c$. On the input side the only difference is the extra overall scale $k$; the difference in weight is covered in Section 4.3.

**SenseNova's numbers.** In JiT's direction, $\operatorname{logit}t\sim\mathcal N(-0.8,0.8^2)$ with $t=1-\sigma$. Since $\operatorname{logit}(1-\sigma)=\ln\frac{1-\sigma}{\sigma}=-\operatorname{logit}\sigma$, we have $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$. Then move by $\ln c$ with $c=\sqrt{L/64}$:

- $L=1024$: $c=4$, mean $0.8+\ln4\approx0.8+1.39=2.19$. This is where the logit-normal(2.19, 0.8) in Sections 5 and 6 comes from.
- $L=4096$: $c=8$, mean $0.8+\ln8\approx0.8+2.08=2.88$. A normal distribution's median is its mean, and the sigmoid is monotone, so the median $\sigma$ is $\operatorname{sigmoid}(2.88)\approx0.947$ and the median clean fraction $1-\sigma$ is about 0.053.

**Scaling $\sigma$.** EDM adds noise as $x_0+\sigma_e\epsilon$; dividing by $1+\sigma_e$ gives the rectified-flow $\sigma=\sigma_e/(1+\sigma_e)$, i.e. $\sigma/(1-\sigma)=\sigma_e$. Multiplying $\sigma_e$ by $k$ multiplies $\sigma/(1-\sigma)$ by $k$, a logit move of $\ln k$, which is shift $k$. Here $k=\sqrt{24}\approx4.90$.

</details>

Wan 2.2 takes this idea all the way with two expert networks (MoE): one handles the high-noise range and the other the low-noise range. The $\sigma$ axis is cut in two, and each expert trains only on its own side, which amounts to each expert using a truncated sampling distribution.

This part is mostly experimental: the shape and parameters of the distribution are chosen by comparison experiments, and the derivations only tell you which direction to adjust and roughly by how much.

### 4.3 How noise scaling differs from a shift: whether the weight moves too

The previous section said that scaling the noise by $c$ and shift $c$ give the same sampling distribution. But checked against the four conditions of Section 2.2, they are not the same training: when the noise is scaled, the weight moves as well. Both columns below use the output form of JiT and SenseNova, where the network predicts x and the loss is computed on v. Weights are converted to ε-MSE:

| | Shift $c$ | Noise ×$c$ |
|---|---|---|
| Sampling density $p(\lambda)$ | moves by $-2\ln c$ | moves by $-2\ln c$, the same |
| Weight $w(\lambda)$ | stays, $(1+\sigma_e)^2$ | moves along, $(c+\sigma_e)^2$ |
| Size of the network input | about 1 | changes with σ, up to $c$ |
| Time given to the network | the shifted $\sigma'$, squeezed near 1 | the original σ, plus $c$ (SenseNova) |

**Why design it this way: so that a given σ means the same thing at every resolution.** Take an image whose side is $c$ times longer, scale the noise by $c$ too, and average each $c\times c$ block. Averaging $c^2$ independent noise values shrinks their standard deviation to $1/c$, which exactly cancels the factor $c$. The averaged small image is exactly the input that low-resolution training sees at the same σ. So as far as the coarse structure of the image is concerned, the problem the model faces at σ = 0.7 is equally hard at 256² and at 2048².

If the problem is equally hard, a recipe tuned at low resolution can be carried over as is: how σ is drawn, the loss weight, where $1/\sigma^2$ is clamped, the range the time embedding uses, and how inference steps are spaced all stay unchanged. JiT's appendix says just this: going from 256² to 512², the noise is multiplied by 2 in order to reuse the same recipe, and nothing else is changed. SenseNova applies the idea to one model trained on many resolutions at once. Each image gets its own $c$ from its token count, with $c=8$ at 2048².

**Why the weight should move too.** The v-loss weight $1/\sigma^2$ is a compensation: the cleaner the input, the smaller the error on x, so the more it needs to be amplified (Section 2.1). Where it should amplify, and by how much, depends on when an input counts as clean. At a higher resolution the same $\sigma_e$ gives an image that is easier to make out, so that boundary moves. A shift moves the samples but not the weight. The samples are all pushed to around $\sigma'\approx1$, where $1/\sigma'^2$ is close to 1 everywhere, and the compensation mostly stops working. Take $c=8$ and the base distribution logit-normal(0.8, 0.8). The weight on the x error at three positions of the distribution is:

| Position in the distribution | Original recipe at 256² | Shift 8 | Noise ×8 |
|---|---|---|---|
| Cleanest 5% mark | 7.2 | 1.46 | 7.2 |
| Median | 2.1 | 1.12 | 2.1 |
| Noisiest 5% mark | 1.26 | 1.03 | 1.26 |
| Ratio between the two ends | 5.7× | 1.4× | 5.7× |

After shift 8 the loss is still nominally computed on v, but in practice it is close to a plain MSE on x. JiT measured the difference between these two losses at 256² (both predicting x): FID is 10.14 with the loss on x and 8.62 with the loss on v. That experiment had no shift, so it only shows that this weight helps. It is not a measurement of the gap between the two methods.

Conversely, to leave the network input alone, one can keep shift $c$ and multiply the v-loss by $\big(c(1-\sigma')+\sigma'\big)^2$. Then $p$ and $w$ both match noise scaling, and the only remaining differences are the network input and the time conditioning.

<details class="derive"><summary>Derivation: block averaging, how the weight moves, and the numbers in the table</summary>

Let the low-resolution training input be $(1-\sigma)x+\sigma\epsilon$. The high-resolution image has a side $c$ times longer, and we assume the low-resolution image is the high-resolution one averaged over $c\times c$ blocks.

**Step 1: average the high-resolution input.** The high-resolution input is $z_i=(1-\sigma)x_i+c\,\sigma\epsilon_i$, where $i$ runs over the $c^2$ pixels of a block. Averaging gives

$$
\bar z=(1-\sigma)\,\bar x+c\,\sigma\,\bar\epsilon .
$$

$\bar\epsilon$ is the average of $c^2$ independent standard Gaussians, so its variance is $1/c^2$ and its standard deviation $1/c$. Hence $c\,\bar\epsilon$ is again a standard Gaussian; call it $\epsilon'$. So $\bar z=(1-\sigma)\bar x+\sigma\epsilon'$, which has the same distribution as the low-resolution training input at the same σ.

**Step 2: split the loss into coarse structure and detail.** Let the error be $e_i=\hat x_i-x_i$ with block average $\bar e$. Write $e_i$ as $\bar e+(e_i-\bar e)$ and square it. The cross term $2\bar e\,(e_i-\bar e)$ averages to 0 over $i$, so

$$
\frac{1}{c^2}\sum_i e_i^2=\bar e^2+\frac{1}{c^2}\sum_i(e_i-\bar e)^2 .
$$

The first term is the error on the coarse structure and the second the error on the detail. By Step 1, if the network uses only $\bar z$ to estimate $\bar x$, the first term equals the low-resolution error at the same σ; call it $E(\sigma)$. The distribution of σ is the same and the weight is $1/\sigma^2$ in both cases, so this part's contribution to the objective, $p(\sigma)\,E(\sigma)/\sigma^2$, is also the same everywhere.

**Step 3: use a shift instead.** By Section 4.2, the same amount of information sits at $\sigma'=\dfrac{c\sigma}{1-\sigma+c\sigma}$ on the standard path. The error is still $E(\sigma)$, but the weight the code applies becomes $1/\sigma'^2$. Write the two weights in the same form:

$$
\frac{1}{\sigma^2}=\Big(1+\frac{1-\sigma}{\sigma}\Big)^2,\qquad
\frac{1}{\sigma'^2}=\Big(\frac{1-\sigma+c\sigma}{c\sigma}\Big)^2=\Big(1+\frac1c\cdot\frac{1-\sigma}{\sigma}\Big)^2 .
$$

The larger $c$ is, the closer the second expression gets to 1, i.e. to an MSE on x.

**Step 4: the numbers in the table.** $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$. The 5% and 95% points of a normal distribution lie $1.645\times0.8=1.316$ on either side of the mean, so the three logits are −0.516, 0.8 and 2.116.

- Without a shift: $\sigma=\operatorname{sigmoid}(\cdot)=0.374,\ 0.690,\ 0.892$ and $1/\sigma^2=7.2,\ 2.1,\ 1.26$. With noise ×8 the distribution of σ does not change, so the numbers are the same.
- Shift 8: each logit gains $\ln8=2.079$, giving 1.563, 2.879 and 4.195, so $\sigma'=0.827,\ 0.947,\ 0.985$ and $1/\sigma'^2=1.46,\ 1.12,\ 1.03$.

**Step 5: convert to ε-MSE.** With noise ×$c$, dividing the input by $1-\sigma$ gives $x+\frac{c\sigma}{1-\sigma}\epsilon$, so $\sigma_e=\frac{c\sigma}{1-\sigma}$, which solves to $\sigma=\frac{\sigma_e}{c+\sigma_e}$. Section 2.2 derived $\|\hat x-x\|^2=\sigma_e^2\|\hat\epsilon-\epsilon\|^2$. Multiplying both sides by $1/\sigma^2=\big(\frac{c+\sigma_e}{\sigma_e}\big)^2$ gives the weight $(c+\sigma_e)^2$. Setting $c=1$ recovers standard flow's $(1+\sigma_e)^2$. Also, $(c+\sigma_e)^2=c^2(1+\sigma_e/c)^2$. The factor $c^2$ is a constant and the rest depends only on $\sigma_e/c$, so this is the original weight moved by $\ln c$ in $\ln\sigma_e$, which is $-2\ln c$ in λ.

**Step 6: add the missing weight to a shift.** The missing factor is $\dfrac{1/\sigma^2}{1/\sigma'^2}=\Big(\dfrac{\sigma'}{\sigma}\Big)^2=\Big(\dfrac{c}{1-\sigma+c\sigma}\Big)^2$. The code only has $\sigma'$, so it must be written as a function of $\sigma'$. By Section 4.2, $1-\sigma'=\dfrac{1-\sigma}{1-\sigma+c\sigma}$, hence

$$
c(1-\sigma')+\sigma'=\frac{c(1-\sigma)+c\sigma}{1-\sigma+c\sigma}=\frac{c}{1-\sigma+c\sigma},
$$

which is exactly the square root of the missing factor.

</details>

The figure below is the same tool as in Section 2.2, with these two setups already selected. The two sampling curves on the top left overlap; the objectives on the top right do not.

<div class="tw-mount" data-widget="equiv" data-preset="noise"></div>

The method also has costs, and parts that have not been tested:

- **"Equally hard" only holds for coarse structure.** The extra detail of a high-resolution image does not exist in the low-resolution one, and it can only be learned when the noise is fairly small. Both methods push samples away from there: samples with $\sigma_e<1$ (noise weaker than signal, taking $\sigma_d=1$) are 16% of the base distribution but only about 0.016% at $c=8$. Noise scaling has a larger weight in this range (about 20 times that of the shift at $\sigma_e=1$), which makes up for some of it, but with so few samples the gradient is very noisy (Section 5).
- **The size of the network input is no longer fixed.** At $c=8$ the input's standard deviation varies between about 1 and 8, and the code does not normalize it. JiT trains a separate model for each resolution, so $c$ is a constant and the network does not need to be told. SenseNova mixes resolutions in one model, where the same σ with a different $c$ means a different amount of noise, so it adds a noise-scale embedding.
- **The papers contain no direct comparison.** The reason both papers give is to keep the signal-to-noise ratio consistent across resolutions. That the weight moves too is something I derived from their formulas. I did not find a comparison of noise ×$c$ against shift $c$ in either paper, so I don't know how much it helps in a large model. Section 4.4 is a small comparison of my own.

Making the noise larger relative to the image is not a new idea. Chen (2023) multiplies the image by a factor below 1, which has the same effect, and finds that the best factor gets smaller as resolution grows. The difference is that they normalize the input to unit variance before passing it to the network.

### 4.4 A controlled comparison: shift 8 against noise ×8

Section 4.3 only shows that the two methods weight the loss differently, not how much that matters. I found no existing comparison, so I ran a small one. The result first: **shift 8 and noise ×8 did not separate reliably. The weight that moves with the noise does make predictions at low noise more accurate, but when sampling runs all the way down, that gain does not always survive.**

**Data.** A 64×64 canvas is split into 2×2 cells, each holding one coloured MNIST digit, and diagonal cells share a colour. This puts two layers of information in the image: the mean colour of each 8×8 block is the coarse structure (where there is colour and how colours pair up), and the strokes are the detail. $c=8$ is exactly the ratio between the canvas side, 64, and its side after block averaging, 8.

**Arms.** The two methods differ in two places: the network input (together with the time), and the weight on the x error. Comparing only the two methods would not tell us which place causes a difference, so I separate them and test all four combinations:

| Arm | Network input | Weight on the x error | Why it is included |
|---|---|---|---|
| S | shift: $(1-\sigma')x+\sigma'\epsilon$ | $1/\sigma'^2$ | plain shift 8 |
| N | scaled noise: $(1-\sigma)x+8\sigma\epsilon$ | $1/\sigma^2$ | what JiT and SenseNova do |
| SW | shift | $1/\sigma^2$ | a shift plus the weight from Section 4.3; differs from S only in the weight |
| NW | scaled noise | $1/\sigma'^2$ | N without the weight that moves along; differs from N only in the weight |

For a given seed, all four arms share the same initial parameters, images, noise and σ, so they can be compared pair by pair.

<div class="setup">

A pixel-space DiT (about 7.5M parameters) that predicts x; batch 256, 15,000 steps, Adam, 3 seeds per arm. Each arm uses the learning rate that did best in its own 5,000-step pilot: 2e-3 for S and SW, 3e-3 for N and NW. The main metric is the **detail distance**: a digit classifier extracts features, and the feature distributions of generated and real images are compared with the same formula as FID. Lower is better; real against real gives 4.3. The code, the predictions written before the runs, and all numbers are in `experiments/shift_vs_noise/`.

</div>

<details class="derive"><summary>Full experimental settings</summary>

| Item | Setting |
|---|---|
| Distribution of σ | $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$, as in JiT and SenseNova; $\sigma'=\frac{8\sigma}{1-\sigma+8\sigma}$ |
| Weight | $1/\sigma^2$ or $1/\sigma'^2$, with the σ in the denominator clamped at 0.05 from below; then divided by its own mean, so every arm has mean weight 1 |
| Model | DiT, width 256, 6 layers, 4 attention heads, 8×8 patches, 64 tokens |
| Optimization | Adam, $\beta=(0.9,0.95)$, 500 warmup steps, constant learning rate afterwards; EMA 0.9995 |
| Learning rate pilot | 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, seed 0, 5,000 steps; N and NW were best at the upper end, so 5e-3 was added, where N diverged |
| Sampling | Euler, σ from 1 to 0 in 50 or 200 equal steps; the same starting noise for all arms |
| Evaluation | 10,000 images each time; the classifier is 98.4% accurate on digits and 100% on colours |

</details>

**Where sampling ends matters a lot.** The last Euler step returns the network's prediction of x at the last nonzero noise level. With 50 steps that is $\sigma_e=0.16$, where training almost never went: out of about 3.84 million samples in the whole run, the expected number with $\sigma_e<0.3$ is 0.6. In the pilot, 200 steps were often worse than 50, so before the main runs I added a second metric: take 200 steps, but on reaching $\sigma_e\approx1$ output the predicted x directly. After seeing the main results I also measured stopping at $\sigma_e\approx0.3$; that column is post hoc.

| Arm | 50 steps, all the way (main metric) | Stop at $\sigma_e\approx1$ | Stop at $\sigma_e\approx0.3$ (post hoc) |
|---|---|---|---|
| S | 201 / 325 / 205 | 199 / 298 / 224 | 161 / 307 / 172 |
| N | 277 / 291 / 343 | 277 / 269 / 226 | 259 / 243 / 293 |
| SW | 548 / 644 / 201 | 184 / 278 / 210 | 152 / 242 / 151 |
| NW | 491 / 319 / 304 | 290 / 367 / 318 | 318 / 293 / 296 |

The table shows the detail distance for seeds 0, 1 and 2 in that order. The standard set before the main runs: a difference counts as clear only if all 3 seeds agree in direction in both of the first two columns.

**S against N: no reliable difference.** In all three columns S wins on two seeds and loses on one. Changing the seed alone can move an arm by more than a hundred, so 3 seeds cannot resolve anything smaller.

**The weight: more accurate at low noise, but short of that standard.** S against SW, and NW against N, differ only in the weight and use the same learning rate:

- **Single-step predictions are better.** At $\sigma_e=1$ the arm with $1/\sigma^2$ has the lower detail error in all 6 pairs, by 6% to 14%. At $\sigma_e=3$ the gap is at most 4%, and from the median of the distribution upwards there is no visible gap. This agrees with the derivation: the extra weight in $1/\sigma^2$ is all at the low-noise end.
- **Generation is better too when sampling stops early.** Stopping at $\sigma_e\approx1$, all 6 pairs are better, by 5% to 29%. Stopping at 0.3, all 6 are again better.
- **It does not hold when sampling goes all the way.** Only 3 of the 6 pairs are better, and for seeds 0 and 1 the detail distance of SW is 2.7 and 2 times that of S. Before the runs I predicted that N and SW would do better; the main metric does not support that.

**Why SW gets worse when sampling goes all the way.** Measuring the prediction error at each noise level directly, seed 0 of SW starts to break down from $\sigma_e\approx0.16$ and seed 1 from 0.04. At 0.04 their total errors are 33 and 14 times those of S. Seed 2 is completely normal, and the other three arms do not break down; only S shows small rises in error. None of the four arms has training samples there, so the lack of training is only a precondition; it does not explain why only SW breaks. Seed 1 has another mismatch: 50-step sampling ends at 0.16, where the error measured on noised real images is normal, yet its samples are poor. I have not found the cause of either.

**The input: no conclusion.** At equal weight, most pairs in the two early-stopping columns favour the shift input, but not all of them. The shift-input arms also use a learning rate of 2e-3 and the scaled-noise arms 3e-3, so the effect of the learning rate is mixed in.

**What to do with this:**

- This experiment gives no reason to replace a shift with noise scaling for the sake of quality, or the other way round. The practical benefit of noise scaling is the one in Section 4.3: the recipe does not need retuning.
- If you want that weight, you can add it to a shift directly, but check whether the last sampling steps land at low noise levels that training never reached. There you can stop early, or mix a few low-noise samples into training. I have not tried the second option.
- Stopping early has a cost as well. Stopping at $\sigma_e\approx1$ makes the digits less legible for every seed of S, N and NW: the fraction the classifier is confident about drops by about 0.07 on average. I did not record this for stopping at 0.3.

**Limitations.** The model is small, the images are synthetic, each model is trained at one resolution, and there is no VAE. Even the best detail distance is about 150, still far from the 4.3 of real images. So this experiment cannot say how much SenseNova gains from noise scaling at 2048².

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

**Step 1: A's second moment.** A's per-sample gradient is $Z\,g_\theta(\sigma)$ with $\sigma\sim q$. Average over $x,\epsilon$ first, then over $\sigma$ (law of total expectation):

$$
M_A=\mathbb E_{\sigma\sim q}\Big[\mathbb E_{x,\epsilon}\|Z\,g_\theta(\sigma)\|^2\Big]=Z^2\int q\,r^2\,d\sigma=Z^2\int\frac{p\,w}{Z}\,r^2\,d\sigma=Z\,\mathbb E_p[w\,r^2].
$$

**Step 2: B's second moment.** B's per-sample gradient is $w(\sigma)\,g_\theta(\sigma)$ with $\sigma\sim p$:

$$
M_B=\mathbb E_{\sigma\sim p}\Big[w(\sigma)^2\,\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2\Big]=\mathbb E_p[w^2\,r^2].
$$

**Step 3: the means are the same.** By the derivation in Section 1, both have expectation $\int p\,w\,\nabla_\theta\ell_\theta\,d\sigma=\nabla_\theta\mathcal L$ (A already multiplied by $Z$).

**Step 4: the difference in second moments is the difference in variances.** For any random vector $X$, $\mathbb E\|X\|^2=\operatorname{tr}\operatorname{Cov}(X)+\|\mathbb EX\|^2$. The means are equal, so $M_B-M_A$ is exactly the difference in total variance, at every $\theta$. At the optimum the mean is 0, so the second moment is the variance itself.

</details>

If the gradient size $r(\sigma)$ is about the same at every noise level, the ratio is

$$
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{\mathbb E_p[w]^2}=\frac{1}{\text{ESS}},\qquad
\text{ESS}=\frac{(\mathbb E_p w)^2}{\mathbb E_p[w^2]}\le1 .
$$

ESS (effective sample size) comes from importance sampling. It is a number between 0 and 1 that measures how even the weights are. If all weights are equal, ESS = 1; the more uneven they are, the smaller the ESS and the noisier the gradient. Some examples: sampling uniformly and weighting by the logit-normal(0, 1) density gives an ESS of 0.78. The more concentrated the target distribution, the smaller the ESS: 0.56 for SD3 with shift 3, and only 0.23 for SenseNova's distribution at $L=1024$.

<div class="tw-mount" data-widget="ess"></div>

<details class="derive"><summary>Derivation: why the ratio is 1/ESS, and why ESS is called the effective sample fraction</summary>

**Step 1: the ratio.** If $r(\sigma)^2\equiv r^2$ is constant, it comes out of the expectations:

$$
M_A=Z\,r^2\,\mathbb E_p[w]=r^2\,(\mathbb E_pw)^2,\qquad M_B=r^2\,\mathbb E_p[w^2],\qquad
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{(\mathbb E_pw)^2}=\frac{1}{\text{ESS}} .
$$

**Step 2: $\text{ESS}\le1$.** Variance is non-negative: $\operatorname{Var}_p(w)=\mathbb E_p[w^2]-(\mathbb E_pw)^2\ge0$, so $(\mathbb E_pw)^2\le\mathbb E_p[w^2]$. Equality holds if and only if $w$ is constant, i.e. no weighting.

**Step 3: why "effective sample fraction".** Let $N$ samples $X_i$ be independent with common variance $s^2$. The weighted mean $\bar X=\sum_iw_iX_i/\sum_iw_i$ has variance

$$
\operatorname{Var}(\bar X)=\frac{\sum_iw_i^2\,s^2}{(\sum_iw_i)^2}=\frac{s^2}{N_\text{eff}},\qquad
N_\text{eff}=\frac{(\sum_iw_i)^2}{\sum_iw_i^2} .
$$

Without weights $N_\text{eff}=N$. $N_\text{eff}/N=\big(\frac1N\sum w_i\big)^2\big/\frac1N\sum w_i^2$, which tends to ESS for many samples. So $N$ weighted samples are as noisy as $N\cdot\text{ESS}$ unweighted ones.

**Step 4: the numbers in the text.** The base is the uniform distribution on $[0,1]$, $p\equiv1$, with weight $w=p^*$. Then $\mathbb E_pw=\int p^*=1$ and $\mathbb E_p[w^2]=\int(p^*)^2$, so $\text{ESS}=1\big/\int_0^1p^*(\sigma)^2\,d\sigma$. Numerical integration for the three logit-normals gives 0.776, 0.564 and 0.225, i.e. the 0.78, 0.56 and 0.23 in the text.

</details>

<div class="key" id="r5">

Implementing a distribution with weights (B) makes the per-sample gradient's second moment about $1/\text{ESS}$ times that of implementing it with sampling (A), where $\text{ESS}=(\mathbb E_pw)^2/\mathbb E_p[w^2]\le1$ gets smaller the more uneven the weights. This holds when the gradient size $r(\sigma)$ is about the same at every noise level.

</div>

So is moving all the weight into the sampling always best? Not quite. If you are allowed to pick any sampling distribution $\tilde q$ (and multiply by the matching weight so the average gradient is unchanged), the one with the least fluctuation is

$$
\tilde q^{\,*}(\sigma)\ \propto\ p(\sigma)\,w(\sigma)\,r(\sigma),\qquad M^*=\big(\mathbb E_p[w\,r]\big)^2 .
$$

<details class="derive"><summary>Derivation</summary>

**Step 1: every $\tilde q$ is unbiased.** Draw $\sigma$ from $\tilde q$ and use the per-sample gradient $\frac{p\,w}{\tilde q}\,g_\theta(\sigma)$. Its expectation is $\int\tilde q\cdot\frac{p\,w}{\tilde q}\,\nabla\ell=\int p\,w\,\nabla\ell$, the same as A and B (this needs $\tilde q>0$ wherever $p\,w>0$).

**Step 2: the second moment.** Averaging over $x,\epsilon$ first, as above:

$$
M(\tilde q)=\mathbb E_{\tilde q}\Big[\Big(\frac{p\,w}{\tilde q}\Big)^2r^2\Big]=\int\tilde q\cdot\frac{p^2w^2r^2}{\tilde q^2}\,d\sigma=\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma .
$$

**Step 3: a lower bound (Cauchy–Schwarz).** For functions $a,b$, $\big(\int ab\big)^2\le\int a^2\cdot\int b^2$, with equality if and only if $a\propto b$. Take $a=p\,w\,r/\sqrt{\tilde q}$ and $b=\sqrt{\tilde q}$:

$$
\Big(\int p\,w\,r\,d\sigma\Big)^2\le\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma\cdot\int\tilde q\,d\sigma=M(\tilde q)\cdot1 .
$$

**Step 4: when equality holds.** $a\propto b$ means $p\,w\,r/\sqrt{\tilde q}\propto\sqrt{\tilde q}$, i.e. $\tilde q\propto p\,w\,r$. Substituting $\tilde q^*=p\,w\,r/K$ with $K=\int p\,w\,r$: $M(\tilde q^*)=\int p^2w^2r^2\cdot\frac{K}{p\,w\,r}=K\int p\,w\,r=K^2$, which reaches the bound.

**Step 5: compare with A and B.** A is $\tilde q=q$ (weight $p\,w/q=Z$) and B is $\tilde q=p$ (weight $w$); both are special cases of this estimator, so $M^*\le M_A$ and $M^*\le M_B$. If $r$ is constant, $\tilde q^*\propto p\,w\propto q$, and the optimal distribution is A.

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

<details class="derive"><summary>Derivation: the sampling density and the numbers in the figure</summary>

**Step 1: change of variables.** Drawing a grid index uniformly amounts to $u\sim U(0,1)$ and $\sigma=g(u)=\dfrac{su}{1+(s-1)u}$. $g$ is increasing; solving back: $\sigma\big(1+(s-1)u\big)=su\Rightarrow\sigma=u\big(s-(s-1)\sigma\big)\Rightarrow u=\dfrac{\sigma}{s-(s-1)\sigma}$.

**Step 2: the density.** For a monotone change of variables, $p(\sigma)=p_u(u)\,\Big|\dfrac{du}{d\sigma}\Big|$, with $p_u\equiv1$. By the quotient rule:

$$
\frac{du}{d\sigma}=\frac{\big(s-(s-1)\sigma\big)+(s-1)\sigma}{\big(s-(s-1)\sigma\big)^2}=\frac{s}{\big(s-(s-1)\sigma\big)^2}.
$$

With $s=5$, $p(\sigma)=5/(5-4\sigma)^2$, $p(0)=1/5$ and $p(1)=5$: the two ends differ by a factor of 25.

**Step 3: the share of samples in $[0.9,1)$.** $\sigma\ge0.9\iff u\ge\dfrac{0.9}{5-4\times0.9}=\dfrac{0.9}{1.4}\approx0.643$, and $u$ is uniform, so the share is about $1-0.643=0.357$, i.e. 36%.

**Step 4: the weight share and the ESS.** Summing directly over DiffSynth's 1000 grid points $\sigma_i$: the weight share is $\sum_{\sigma_i\ge0.9}w_i\big/\sum_iw_i\approx0.10$, and the ESS is $(\sum_iw_i)^2\big/\big(1000\sum_iw_i^2\big)\approx0.69$ (the formula from step 3 in Section 5.1). The effective distribution $p(\sigma)w(\sigma)$ peaks at $\sigma\approx0.8$.

</details>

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

<details class="derive"><summary>Derivation: the three consequences, and the √(1/ESS) shorter step</summary>

Below, ignore the small $\varepsilon$ in the denominator and look at one coordinate at a time.

**Consequence 1: overall scale.** Multiply every gradient by $c>0$. $\hat m$ is a linear combination of gradients, so it becomes $c\,\hat m$; $\hat v$ is a linear combination of squared gradients, so it becomes $c^2\hat v$ and $\sqrt{\hat v}$ becomes $c\sqrt{\hat v}$. In the ratio $c$ cancels, and the update is unchanged.

**Consequence 2: variance shortens the step.** Suppose the gradients at different steps are i.i.d. with mean $G$ and variance $\operatorname{Var}$. $\hat m$ and $\hat v$ are moving averages whose weights sum to 1 (that is what the bias correction ensures), so $\mathbb E[\hat m]=G$ and $\mathbb E[\hat v]=\mathbb E[g^2]=\operatorname{Var}+G^2$ (the last step is the definition $\operatorname{Var}=\mathbb E[g^2]-G^2$). Replacing the random quantities by their expectations (reasonable when the averaging window is long), each step is about

$$
\eta\,\frac{G}{\sqrt{G^2+\operatorname{Var}}} .
$$

**Consequence 3: memory length.** $\hat v$ gives the squared gradient from $k$ steps ago weight $(1-\beta_2)\beta_2^k$. The average age is

$$
\sum_{k\ge0}k\,(1-\beta_2)\beta_2^k=\frac{\beta_2}{1-\beta_2},
$$

about 1000 steps for $\beta_2=0.999$ and about 100 for $\beta_2=0.99$.

**The step shrinks by $\sqrt{1/\text{ESS}}$.** Late in training $G\approx0$ and $\hat v\approx\operatorname{Var}$. With batch size $N$, the batch-mean gradient's variance is the per-sample variance divided by $N$, the same $N$ for both forms. By Section 5.1 the per-sample variance ratio is $\approx M_B/M_A=1/\text{ESS}$, so $\sqrt{\hat v_B}/\sqrt{\hat v_A}\approx\sqrt{1/\text{ESS}}$. At the same learning rate, B's step is about $\sqrt{\text{ESS}}$ times A's. This assumes the noise is spread across coordinates in roughly the same proportions for both forms, so the ratio of total second moments also applies to a single coordinate.

</details>

<div class="key" id="r6">

Under Adam, the overall scale of the weight does not matter, but a larger gradient variance raises $\sqrt{\hat v}$ and makes every step shorter, by roughly $\sqrt{1/\text{ESS}}$ times. Occasional large gradients from places where the weight is very large also keep the step size small for a long time afterward.

</div>

Gradient clipping (SenseNova's `clip_grad_norm=1.0`, for example) shrinks overly large gradients before Adam sees them, which blocks these spikes, but it also changes the direction of the clipped step. I did not find a diffusion paper that studies how loss weights and Adam interact. The three points above are my own reasoning; Section 6 tests point 2 with an experiment.

### 5.4 The curvature is the same for both

One more question: do the two options change the shape of the optimization problem itself? No. The curvature of the loss surface is described by the Hessian (the matrix of second derivatives), and both options have the same average Hessian, $\mathbb E_p[w(\sigma)\,H_\sigma]$. So the shape of the loss surface, the optimum, and which directions are hard to optimize are all the same. If the objective is quadratic, the only difference between the two is gradient noise. The next section's experiment uses this to measure gradient noise on its own.

<details class="derive"><summary>Derivation: the two forms have the same Hessian</summary>

Differentiate twice in $\theta$, again assuming the derivatives can move inside the integral:

$$
\nabla_\theta^2\mathcal L=\int p\,w\,\nabla_\theta^2\ell_\theta\,d\sigma=\mathbb E_p\big[w\,H_\sigma\big],\qquad H_\sigma=\nabla_\theta^2\ell_\theta(\sigma).
$$

B optimizes $\mathcal L$ itself. A optimizes $\mathbb E_q[\ell]$; multiplied by $Z$, its Hessian is $Z\int\frac{p\,w}{Z}H_\sigma=\mathbb E_p[w\,H_\sigma]$, exactly the same.

</details>

<details class="derive"><summary>Derivation: why changing the weight equals shrinking the batch</summary>

Take a quadratic objective $\mathcal L(\theta)=\mathcal L^*+\frac12e^\top He$ with $e=\theta-\theta^*$. SGD with batch size $N$:

$$
e_{k+1}=e_k-\eta\big(He_k+\xi_k\big)=(I-\eta H)\,e_k-\eta\,\xi_k ,
$$

where $\xi_k$ is the noise in the batch-mean gradient, with mean 0 and covariance $\Sigma/N$. $\Sigma$ is the per-sample gradient covariance at the optimum, and $\operatorname{tr}\Sigma=M$ (at the optimum the mean is 0, so the second moment is the total variance).

**Step 1: the stationary covariance.** Let $P=\mathbb E[e_ke_k^\top]$; at stationarity $P$ does not change with $k$. The noise is independent of the current error, so

$$
P=(I-\eta H)P(I-\eta H)+\eta^2\frac{\Sigma}{N}
\quad\Longrightarrow\quad
HP+PH=\eta\,HPH+\eta\frac{\Sigma}{N}.
$$

**Step 2: small learning rate.** $\eta HPH$ is smaller than $HP$ by a factor of order $\eta$; dropping it gives $HP+PH\approx\eta\Sigma/N$. Taking traces, and using $\operatorname{tr}(HP)=\operatorname{tr}(PH)$, gives $\operatorname{tr}(HP)\approx\eta\operatorname{tr}(\Sigma)/(2N)$.

**Step 3: the excess.** $\mathbb E[\mathcal L-\mathcal L^*]=\frac12\mathbb E[e^\top He]=\frac12\operatorname{tr}(HP)\approx\dfrac{\eta\,M}{4N}$. It depends on the gradient noise only through $M/N$.

**Step 4: compare.** B with batch $N$ has $M_B/N=M_A/(N\cdot\text{ESS})$, exactly the same as A with batch $N\cdot\text{ESS}$. By the first derivation in Section 5.4 they also share $H$, so the stationary excess is the same. If in addition the noise covariances differ only by a factor ($\Sigma_B\approx\Sigma_A/\text{ESS}$, not just in trace), the whole training dynamics are the same.

</details>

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
- **B**: draw from a base distribution, multiply by $p^*/\text{base}$ (change the weight). The base is uniform for the three logit-normal targets (rows 1, 3 and 4); the DiffSynth row uses its own original implementation.
- **C**: draw from Section 5.1's optimal distribution $\tilde q^{\,*}\propto p^*\cdot r$ and multiply by $p^*/\tilde q^{\,*}$. $r(\sigma)$ is measured at the optimum, which real training does not have, so this is a "cheating" theoretical best.
- **E**: like A, but with the batch shrunk to $64\times\text{ESS}$, to test whether B is just A with a smaller batch. The reasoning is in the second derivation of Section 5.4.

<div class="setup">

Batch 64, 20,000 steps. SGD and Adam each try 5 learning rates, and each option uses its own best learning rate (for SenseNova under SGD, B and E pick the smallest learning rate in the grid, 0.01, so their true optimum may be lower). 3 random seeds. The metric is the mean excess $J(\theta)-J^*$ over the last 10% of steps, geometric mean across seeds. Code and full results are in `experiments/timestep_weighting/`.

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
4. **A shift is a translation of the logit mean.** When adapting to resolution and frame count, a shift, scaling the noise, and scaling $\sigma$ all give the same sampling distribution. Pick one; don't stack them. Scaling the noise also moves the weight along (Section 4.3), although in a small experiment it did not separate reliably from a shift (Section 4.4).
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
- Chen, T. (2023). *On the Importance of Noise Scheduling for Diffusion Models*. arXiv:2301.10972.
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
