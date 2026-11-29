---
title: "When the Reward Model Lies"
description: "False positives, false negatives, and what they do to GRPO, Flow-GRPO and DiffusionNFT, from a two-action bandit to generating handwritten digits."
---

The reward models used in RL fine-tuning are always wrong some of the time. A verifier passes a wrong proof, a classifier calls a 5 a 3, a preference model scores a correct answer zero. The question is whether these errors make training converge to the wrong place.

The answer depends on two things: what kind of mistakes the reward model makes, and which algorithm uses the reward. This article first works the problem out on a toy model with two actions, then adds KL regularisation, GRPO's group normalisation, DiffusionNFT's positive/negative loss, many classes, and errors that depend on the sample. At the end, 78 runs of a flow model on MNIST test the results, and a further 42 runs test the theory as corrected after the first experiments.

The main results are in numbered boxes. Derivations are collapsed by default; click to expand.

<div class="note">

**Summary**

1. Noise that does not depend on the sample acts only through the signal gap $\Delta=1-\mathrm{FP}-\mathrm{FN}$ ([Result 1](#r1)).
2. Without KL, policy gradient reaches the same end point, at $\Delta$ times the speed ([Result 2](#r2)).
3. With KL, the end point moves toward the reference policy, as if the KL coefficient were $\beta/\Delta$ ([Result 3](#r3)). GRPO's group normalisation makes FN hold the policy back more than FP ([Result 4](#r4)).
4. DiffusionNFT's optimum is set by a covariance term, which at the population level depends only on $\Delta$, as policy gradient does ([Result 5](#r5)). It also has a self-consistency term that amplifies the model's own error when the mean reward is below ½. This explains why raw-reward NFT collapses to blank images under FN ([Result 6](#r6)).
5. When the reward model ranks a wrong class above the correct one, every algorithm follows it ([Result 7](#r7)).

</div>

## 1. Setup: a reward that makes mistakes

The policy has two outputs: $a=1$ (correct) and $a=0$ (wrong). Write $p=\pi_\theta(a=1)=\sigma(\theta)$, where $\theta$ is the logit. The true reward is $r(a)=\mathbb 1[a=1]$, but we only see a noisy binary reward $R$:

$$
P(R=1\mid a=0)=\mathrm{FP},\qquad P(R=0\mid a=1)=\mathrm{FN}.
$$

A **false positive** (FP) scores a wrong answer 1. A **false negative** (FN) scores a correct answer 0. We assume the chance of an error depends only on whether the answer is correct, not on any other detail of the sample. Section 6 drops this assumption.

Under this setup, the expected noisy reward is

$$
\mathbb E[R\mid a]=\mathrm{FP}+\underbrace{(1-\mathrm{FP}-\mathrm{FN})}_{\Delta}\,r(a).
$$

<details class="derive"><summary>Derivation</summary>

When $a=0$, $R=1$ with probability FP, so $\mathbb E[R\mid a=0]=\mathrm{FP}$. When $a=1$, $R=1$ with probability $1-\mathrm{FN}$, so $\mathbb E[R\mid a=1]=1-\mathrm{FN}=\mathrm{FP}+(1-\mathrm{FP}-\mathrm{FN})$. Since $r(0)=0$ and $r(1)=1$, the two cases combine into the formula above.

</details>

<div class="key" id="r1">

The noisy reward is an affine function of the true reward, with intercept FP and slope equal to the **signal gap** $\Delta=1-\mathrm{FP}-\mathrm{FN}$. The intercept has no effect on learning (a baseline removes it), so noise affects the direction of learning only through $\Delta$.

</div>

<div class="widget" data-widget="rnaffine">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-affine-mobile.svg" /><img src="/figures/rn-affine.svg" alt="Expected observed reward for wrong and correct answers. Clean reward goes from 0 to 1. FP=0.3 raises the left end to 0.3, FN=0.3 lowers the right end to 0.7, and both together give 0.3 to 0.7. With FP=FN=0.6 the line slopes downward." width="1000" height="560" /></picture>
<figcaption>Noise does not reorder the two actions while Δ &gt; 0. It only compresses the gap between them. When FP + FN &gt; 1, the gap changes sign.</figcaption>
</figure>
</div>

There are three cases, by the sign of $\Delta$:

<div class="table-scroll" role="region" aria-label="Three regimes" tabindex="0">

| Condition | What the reward model prefers |
| :--- | :--- |
| $\mathrm{FP}+\mathrm{FN}<1$ ($\Delta>0$) | The correct answer, with the gap shrunk to $\Delta$ |
| $\mathrm{FP}+\mathrm{FN}=1$ ($\Delta=0$) | Nothing: $R$ is independent of $a$ |
| $\mathrm{FP}+\mathrm{FN}>1$ ($\Delta<0$) | The wrong answer |

</div>

So a reward model with 40% FP and 40% FN is bad, but it still points the right way.

**FP/FN symmetry.** This term comes up throughout. If an algorithm responds to noise only through $\Delta$, then FP and FN are interchangeable: $(\mathrm{FP},\mathrm{FN})=(0.3,0)$ and $(0,0.3)$ both have $\Delta=0.7$ and give identical training. We call this FP/FN symmetry. Plain policy gradient and KL regularisation have it. GRPO's group std and the self-consistency term of raw-reward NFT break it.

## 2. Policy gradient: same end point, Δ times the speed

Without regularisation the objective is $J(\theta)=\mathbb E_{a\sim\pi_\theta}[R]$. By Result 1,

$$
J_{\text{noisy}}(\theta)=\mathrm{FP}+\Delta\,J_{\text{true}}(\theta),
\qquad
\nabla_\theta J_{\text{noisy}}=\Delta\,\nabla_\theta J_{\text{true}}.
$$

In the two-action model, gradient ascent with learning rate $\eta$ gives the expected logit dynamics

$$
\dot\theta=\eta\,\Delta\,p(1-p).
$$

<details class="derive"><summary>Derivation: logit dynamics</summary>

$J_{\text{true}}(\theta)=P(a=1)=p=\sigma(\theta)$, and $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))=p(1-p)$, so $\nabla_\theta J_{\text{noisy}}=\Delta\,p(1-p)$.

The same result comes directly from the REINFORCE estimator. With $\nabla_\theta\log\pi(1)=1-p$ and $\nabla_\theta\log\pi(0)=-p$,

$$
\mathbb E\big[R\,\nabla_\theta\log\pi(a)\big]
=p\,(1-\mathrm{FN})(1-p)+(1-p)\,\mathrm{FP}\,(-p)
=\Delta\,p(1-p).
$$

Subtracting any constant baseline $b$ leaves the expectation unchanged, because $\mathbb E[\nabla_\theta\log\pi(a)]=0$.

</details>

<div class="key" id="r2">

Without KL, as long as $\Delta>0$, policy gradient on the noisy reward still ends at $p=1$. The expected update is the clean update times $\Delta$, the same as multiplying the learning rate by $\Delta$. The expected update is FP/FN symmetric: 30% FP costs the same as 30% FN.

</div>

Noise also makes the gradient estimate noisier. $R$ is Bernoulli with mean $m=\mathrm{FP}+\Delta p$ and variance $m(1-m)$. The clean reward's variance $p(1-p)$ goes to zero as the policy improves. The noisy one is still $\mathrm{FN}(1-\mathrm{FN})$ at $p=1$.

## 3. GRPO: dividing by the group std

GRPO does not use $R$ directly. For a group of $G$ samples it uses the standardised advantage

$$
A_i=\frac{R_i-\operatorname{mean}(R_{1:G})}{\operatorname{std}(R_{1:G})}.
$$

For large groups, the group mean tends to $m$ and the group std to $s=\sqrt{m(1-m)}$, and the expected dynamics become

$$
\dot\theta=\eta\,\frac{\Delta}{s(p)}\,p(1-p),\qquad s(p)=\sqrt{m(1-m)},\; m=\mathrm{FP}+\Delta p.
$$

<details class="derive"><summary>Derivation: the large-group limit</summary>

As $G\to\infty$, $A_i\to(R_i-m)/s$. Here $m$ is a constant baseline and $1/s$ a constant scale, so the expected gradient is the Section 2 result divided by $s$:

$$
\mathbb E\big[A\,\nabla_\theta\log\pi(a)\big]=\frac{1}{s}\,\mathbb E\big[(R-m)\,\nabla_\theta\log\pi(a)\big]=\frac{\Delta\,p(1-p)}{s}.
$$

Section 4.3 treats finite $G$.

</details>

Noise compresses the reward gap to $\Delta$, and dividing by $s$ stretches part of it back. The compensation is incomplete because $s$ measures the total spread of $R$, including the noise itself.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-curves-mobile.svg" /><img src="/figures/rn-curves.svg" alt="Simulated learning curves of P(correct) from 0.1 under clean reward, FP=0.3, FN=0.3 and both, for three update rules. All runs converge to 1. The FP=FN=0.3 curve is slowest in every panel. Under the reward-weighted rule, FP=0.3 is clearly slower than FN=0.3." width="1300" height="400" loading="lazy" /></picture>
<figcaption>Monte Carlo simulation of the two-action model: SGD on the logit, learning rate 0.08, G = 8, 64 runs, starting from p = 0.1. Left: group-mean baseline. Middle: GRPO. Right: reward-weighted regression toward π<sub>old</sub>·r, which is how I first (wrongly) modelled DiffusionNFT; see Section 5.3.</figcaption>
</figure>

<div class="widget" data-widget="rncurves"></div>

The right panel below measures how many steps GRPO needs to reach $p=0.95$ over a grid of FP and FN. The contours run along anti-diagonals, so what matters is FP + FN, which is $\Delta$ again.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-heat-mobile.svg" /><img src="/figures/rn-heat.svg" alt="Three heat maps over FP and FN from 0 to 0.45. The signal gap decreases along anti-diagonals. The odds factor log((1-FN)/FP) depends mostly on FP. Simulated GRPO steps to reach 0.95 grow along anti-diagonals, like the signal gap." width="1400" height="420" loading="lazy" /></picture>
<figcaption>Left: the signal gap Δ, which sets policy-gradient speed. Middle: the log odds factor of reward-weighted regression (Section 5.3 explains why it does not apply to NFT). Right: simulated GRPO, whose cost follows Δ.</figcaption>
</figure>

## 4. Adding KL: the end point moves

Without regularisation the end point is always $p=1$, and noise only changes the speed. With a KL penalty toward a reference policy $\pi_{\text{ref}}$, the end point moves.

### 4.1 Raw reward: a larger KL coefficient

The objective $\mathbb E_\pi[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$ has the optimum

$$
\pi^*(a)\propto\pi_{\text{ref}}(a)\exp\!\big(\mathbb E[R\mid a]/\beta\big)
\;\Longrightarrow\;
\operatorname{logit}p^*=\operatorname{logit}p_{\text{ref}}+\frac{\Delta}{\beta}.
$$

<details class="derive"><summary>Derivation</summary>

Write $q_a=\mathbb E[R\mid a]$. Maximise $\sum_a\pi(a)q_a-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}$ subject to $\sum_a\pi(a)=1$. Setting the derivative in $\pi(a)$ to zero gives $q_a-\beta\big(\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}+1\big)-\mu=0$, so $\pi(a)\propto\pi_{\text{ref}}(a)e^{q_a/\beta}$. The log odds between the two actions differ by $(q_1-q_0)/\beta=\Delta/\beta$.

</details>

<div class="key" id="r3">

With KL, noise that does not depend on the sample is equivalent to replacing the KL coefficient $\beta$ with $\beta_{\text{eff}}=\beta/\Delta$: the end point moves toward the reference policy. It still depends only on $\Delta$, so for raw reward FP/FN symmetry still holds.

</div>

### 4.2 GRPO's group normalisation breaks the symmetry

For GRPO with KL, the expected logit dynamics are

$$
\dot\theta=p(1-p)\Big[\frac{\Delta}{s(p)}-\beta(\theta-\theta_{\text{ref}})\Big].
$$

<details class="derive"><summary>Derivation: gradient of the KL term</summary>

For a Bernoulli policy, $\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=p\log\frac{p}{p_{\text{ref}}}+(1-p)\log\frac{1-p}{1-p_{\text{ref}}}$. Its derivative in $p$ is $\operatorname{logit}p-\operatorname{logit}p_{\text{ref}}=\theta-\theta_{\text{ref}}$; multiply by $dp/d\theta=p(1-p)$. The reward term is the result of Section 3.

</details>

The $s(p)$ in the reward push $\Delta/s(p)$ breaks the symmetry. Swapping FP and FN leaves $\Delta$ unchanged, but $s$ behaves differently near $p\to1$:

* With $\mathrm{FN}=0$, $p\to1$ means $m\to1$ and $s\to0$. The reward push $\Delta/s$ grows without bound and eventually beats the linearly growing KL pull. Below a critical $\beta$, the policy saturates at $p=1$ as if there were no KL. The same happens with clean reward.
* With $\mathrm{FN}>0$, $s\ge\sqrt{\mathrm{FN}(1-\mathrm{FN})}$ near convergence. The push stays bounded, and KL balances it at some $p^*<1$.

<div class="widget" data-widget="rnkl">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-kl-mobile.svg" /><img src="/figures/rn-kl.svg" alt="P(correct) where training settles against the KL coefficient on a log scale. Raw reward with any noise of the same Delta gives a smooth decreasing curve. GRPO with clean reward and with FP=0.2 stays at 1 until beta is around 0.6 and then drops sharply. GRPO with FN=0.2 decreases smoothly." width="1000" height="590" loading="lazy" /></picture>
<figcaption>End point of the expected KL-regularised dynamics (G → ∞), starting from p<sub>ref</sub> = 0.1. Under GRPO normalisation, false negatives keep the group std away from zero, so the KL term can hold the policy.</figcaption>
</figure>
</div>

### 4.3 The finite-group correction

<div class="note">

This subsection was added after seeing the MNIST results. The analysis above predicts that clean and FP-only rewards saturate at 100%, which did not happen in the experiments (Section 7.5).

</div>

The analysis above uses the $G\to\infty$ std. With a finite group, a group where every sample is correct has zero std, and its advantage is defined as zero, not infinity. Near $p=1$ almost every group is like this. Only groups with exactly one wrong sample push: they occur with probability about $G(1-p)$ and each pushes about $1/\sqrt G$. The total push is about $\sqrt G\,(1-p)$, the same order as the KL pull $\beta(1-p)(\theta-\theta_{\text{ref}})$, so there is a finite end point near $\theta\approx\theta_{\text{ref}}+\sqrt G/\beta$.

Enumerating every possible group outcome at $G=16$ gives the exact expected update and the end point $p^*$. To match the MNIST experiments in Section 7, this uses $p_{\text{ref}}=0.15$ (the base model's share of 3s) and the sample standard deviation within the group (dividing by $G-1$, the PyTorch default). The figure above uses $p_{\text{ref}}=0.1$, so the $G=\infty$ columns differ from it.

<div class="table-scroll" role="region" aria-label="Finite G" tabindex="0">

| $\beta$ | clean, $G{=}\infty$ | clean, $G{=}16$ | FP 0.3, $G{=}\infty$ | FP 0.3, $G{=}16$ | FN 0.3, $G{=}\infty$ | FN 0.3, $G{=}16$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1 (saturates) | 0.996 | 1 (saturates) | 0.946 | 0.744 | 0.708 |
| 1.0 | 0.571 | 0.535 | 0.424 | 0.399 | 0.445 | 0.423 |

</div>

<div class="key" id="r4">

For GRPO with KL, FN keeps the policy furthest from saturation: the group std breaks FP/FN symmetry. With a finite group nothing saturates, and at moderate $\beta$ the end points are ordered clean > FP-only > FN-only.

</div>

## 5. DiffusionNFT

DiffusionNFT does not use policy gradient. It runs flow matching directly on the forward noising process. This section first derives the population optimum of its loss, then looks at each of the two terms in it.

<div class="note">

**This section is the theory as corrected after the experiments.** Before running anything, I treated NFT as "move the model toward $\pi_{\text{old}}\cdot r$" and predicted that FP would hurt more than FN. The experiments showed the opposite (Section 7.2). The derivation below came after the results. The original wrong prediction is at the end of Section 5.3.

</div>

### 5.1 The loss

Let $v_{\text{old}}$ be the velocity of the old model used for sampling, $v$ the velocity of the model being trained, and $\lambda>0$ a step parameter (the paper calls it $\beta$; I use a different letter so it is not confused with the KL coefficient). NFT builds two implicit velocities

$$
v^+=(1-\lambda)v_{\text{old}}+\lambda v,\qquad v^-=(1+\lambda)v_{\text{old}}-\lambda v .
$$

For each sample $x_0$ with reward $r\in[0,1]$, draw $t\sim U(0,1)$ and $\epsilon\sim\mathcal N(0,I)$, set $x_t=(1-t)x_0+t\epsilon$, and use the flow-matching target $u=\epsilon-x_0$. The per-sample loss is

$$
\ell(v)=r\,\big\|v^+-u\big\|^2+(1-r)\,\big\|v^--u\big\|^2 .
$$

Intuitively, a sample with reward 1 pulls $v^+$ toward it and a sample with reward 0 pulls $v^-$ toward it. Since $v$ enters $v^-$ with the opposite sign, the latter amounts to pushing $v$ away from it.

### 5.2 The optimum

Fix $x_t$ and minimise the expected loss over $v$:

$$
\boxed{\;v^*=v_{\text{old}}+\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)+\frac{2\bar r-1}{\lambda}\,\varepsilon\;}
$$

Here $\bar r=\mathbb E[r\mid x_t]$ and $\varepsilon=\mathbb E[u\mid x_t]-v_{\text{old}}$ is the old model's fitting error on **its own samples**. If $v_{\text{old}}$ were exactly the velocity of the old policy's samples, $\varepsilon$ would be zero.

<details class="derive"><summary>Derivation</summary>

Differentiate in $v$: $\partial\ell/\partial v=2\lambda\,r\,(v^+-u)-2\lambda\,(1-r)(v^--u)$. Take the conditional expectation at $x_t$ and set it to zero:

$$
\mathbb E\big[r\,(v^+-u)\big]=\mathbb E\big[(1-r)(v^--u)\big].
$$

Given $x_t$, $v$ and $v_{\text{old}}$ are constants. Expanding both sides:

$$
\bar r(1-\lambda)v_{\text{old}}+\bar r\lambda v-\mathbb E[ru]
=(1-\bar r)(1+\lambda)v_{\text{old}}-(1-\bar r)\lambda v-\mathbb E[(1-r)u].
$$

Move the terms with $v$ to the left:

$$
\lambda v=(1+\lambda-2\bar r)\,v_{\text{old}}+\mathbb E[(2r-1)u].
$$

Then use $\mathbb E[ru]=\operatorname{Cov}(r,u)+\bar r\,\mathbb E[u]$ and $\mathbb E[u]=v_{\text{old}}+\varepsilon$:

$$
\mathbb E[(2r-1)u]=2\operatorname{Cov}(r,u)+(2\bar r-1)(v_{\text{old}}+\varepsilon).
$$

Substituting back, the coefficient of $v_{\text{old}}$ becomes $(1+\lambda-2\bar r)+(2\bar r-1)=\lambda$. Dividing by $\lambda$ gives the boxed formula.

</details>

The optimum adds two terms to $v_{\text{old}}$: a covariance term and a self-consistency term.

### 5.3 The covariance term depends only on Δ, as in policy gradient

A covariance is unchanged when a constant is added to $r$ and scales linearly when $r$ is multiplied. Under noise that does not depend on the sample, $\mathbb E[r\mid x_0]=\mathrm{FP}+\Delta\cdot\mathbb 1[x_0\text{ correct}]$, and the flips themselves are independent of $u$, so

$$
\operatorname{Cov}(r,u\mid x_t)=\Delta\cdot\operatorname{Cov}\big(\mathbb 1[\text{correct}],u\mid x_t\big).
$$

<div class="key" id="r5">

DiffusionNFT's useful update is $\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)$. At the population level it behaves like policy gradient: $\Delta$ times the speed, FP/FN symmetric.

</div>

Together, the positive and negative branches cancel the constant FP the way a baseline does. The runs that did not collapse agree: normalised NFT ran at 0.78, 0.79 and 0.41 of the clean speed with FP only, FN only, and both, where $\Delta$ is 0.7, 0.7 and 0.4 (Section 7.3).

<div class="note">

**My original wrong prediction.** Before the experiments I looked only at the positive branch and treated one NFT step as moving to $\pi^+\propto\pi_{\text{old}}\cdot r$. With a binary reward, this multiplies the odds by $(1-\mathrm{FN})/\mathrm{FP}$: a factor of 2 for FP = 0.5, FN = 0, and infinity for FP = 0, FN = 0.5. So I predicted that FP would hurt far more than FN (the "reward-weighted" panels of the two figures in Section 3). That model leaves out the negative branch, which is exactly what supplies the baseline.

</div>

### 5.4 The self-consistency term amplifies error when the mean reward is below ½

The second term multiplies the old model's fitting error $\varepsilon$ by $c=(2\bar r-1)/\lambda$. After the old model moves to $v^*$, the remaining error is

$$
\mathbb E[u\mid x_t]-v^*=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

Over repeated updates, the error is multiplied by $(1-c)$ each time:

* For $0<c<2$, that is $\tfrac12<\bar r<\tfrac12+\lambda$, $|1-c|<1$ and the error shrinks.
* For $c<0$, that is $\bar r<\tfrac12$, $|1-c|>1$ and the error grows.

When most samples have $r=0$, the loss is mostly pushing the model away from its own outputs. Pushing away has no fixed target, so whatever error the model already has gets reinforced instead of corrected.

<div class="key" id="r6">

In raw-reward NFT, the self-consistency term amplifies the model's own fitting error when the mean reward $\bar r<\tfrac12$. FN lowers $\bar r$, so it breaks FP/FN symmetry: raw-reward NFT with FN collapses, and with the same FP it does not. Group normalisation pins $\bar r$ near ½, which is why it is stable.

</div>

With $\lambda=1$, $c=2\bar r-1$, and the unstable condition is just $\bar r<\tfrac12$. For a raw binary reward, $\bar r$ is the fraction of samples the reward model says yes to. With $p$ the current share of 3s:

<div class="table-scroll" role="region" aria-label="Mean reward" tabindex="0">

| Noise | $\bar r$ | Unstable range ($\bar r<\tfrac12$) |
| :--- | :--- | :--- |
| Clean | $p$ | $p<0.5$ (only at the start) |
| FP = 0.3 | $0.3+0.7p$ | $p<0.29$ |
| FN = 0.3 | $0.7p$ | $p<0.71$ |
| FP = FN = 0.3 | $0.3+0.4p$ | $p<0.5$ |
| Normalised / group-centred | about 0.5 in every group | essentially never |

</div>

FN lowers the ceiling on $\bar r$: with FN = 0.3 the model must pass $p=0.71$ to leave the unstable range, while with FP = 0.3 it only needs to pass 0.29.

### 5.5 Relation to the DiffusionNFT paper

[DiffusionNFT's Theorem 3.2](https://arxiv.org/abs/2509.16117) states that with unlimited data and model capacity, the optimum is $v^*=v_{\text{old}}+\tfrac{2}{\beta}\,\alpha(x_t)\,(v^+_{\text{pos}}-v_{\text{old}})$, where $\alpha(x_t)=\bar r$ and $v^+_{\text{pos}}$ is the velocity of the reward-weighted distribution $\pi^+$. The proof takes $v_{\text{old}}$ to be the exact velocity of the old policy's samples, that is $\varepsilon=0$. Under that assumption, $\bar r\,(v^+_{\text{pos}}-\mathbb E[u\mid x_t])=\operatorname{Cov}(r,u\mid x_t)$ and the two results agree. The formula above only adds the $\varepsilon$ term, which appears once the perfect-fit assumption is dropped. In practice $v_{\text{old}}$ is an EMA of a finite network sampled with a coarse sampler, so the assumption never holds exactly.

<details class="derive"><summary>Aside: the coefficient in the paper's Eq. 3</summary>

The paper's Eq. 3 writes the target as $v_{\text{old}}+\tfrac1\beta\Delta$. Differentiating the loss gives $2/\beta$, consistent with Theorem 3.2, so the $1/\beta$ looks like a typo. It does not affect anything here.

</details>

The paper uses a group-normalised reward $r=\tfrac12+\tfrac12\operatorname{clip}\!\big((r^{\text{raw}}-\text{mean})/Z,-1,1\big)$, motivated by visual rewards being continuous scores and by GRPO practice. The $\varepsilon$ term gives another reason: subtracting the group mean pins $\bar r$ near ½, which switches the self-consistency term off.

An untested consequence: when a group has very few positives, the clip breaks the centring. With $G=16$ and a binary reward normalised by the group std, one positive gives $\bar r\approx0.47$, two give 0.48, and three give 0.50. At $\lambda=1$ that is $c\approx-0.06$, a mild amplification, and it happens exactly when the policy is still bad. None of the normalised runs here show it, but sparser rewards, larger groups or smaller $\lambda$ would push in that direction.

### 5.6 Why look at raw-reward NFT at all

The paper uses the normalised reward by default, so raw-reward NFT is not its recommended setup. This article still tests it as a separate algorithm, for two reasons:

* The paper interprets $r$ as "the probability that a sample is good". For a 0/1 verifier reward, using it directly as $r$ is the most literal reading of that interpretation, and the one most likely to be adopted as is.
* It has a specific theoretical problem, the self-consistency term of Section 5.4. With raw reward, $\bar r$ is the reward model's pass rate and can stay below ½ for a long time. The normalised reward does not have this problem.

So with the paper's default normalised reward, collapse is not a concern. The raw-reward results show why that normalisation should not be dropped.

## 6. Beyond two actions: when noise can be exploited

So far the reward model has been equally wrong on every wrong answer. Real reward models are not, and two generalisations matter.

**Class-dependent errors.** With $K$ outputs and $q_c=\mathbb E[R\mid c]$, plain policy gradient converges to $\arg\max_c q_c$, and the KL optimum is $\pi^*(c)\propto\pi_{\text{ref}}(c)e^{q_c/\beta}$. Suppose the target is 3, the reward model scores 8s as 1 with probability $\rho$, and true 3s have some FN:

* If $\rho<1-\mathrm{FN}$, the policy still ends up drawing 3s. With KL, 8s keep more probability mass than any other wrong digit.
* If $\rho>1-\mathrm{FN}$, the ranking flips and the policy converges to 8s. FN = 0.2 with $\rho=0.9$ is enough.

<div class="key" id="r7">

When the reward model ranks a wrong class above the correct one ($q_{\text{wrong}}>q_{\text{correct}}$), the policy converges to that wrong class.

</div>

**Sample-dependent errors.** For a generative model the "action" is an image, and the error rate is a function $\mathrm{FP}(x)$ rather than a constant. Then $\mathbb E[R\mid x]$ is no longer an affine function of the true reward, and its maximiser can differ: among wrong images, the policy can move toward the ones the reward model misjudges most. This is reward hacking. All the earlier results assume the noise is independent of $x$ given correctness, so none of them rule it out.

## 7. MNIST experiments

### 7.1 Setup

<div class="table-scroll" role="region" aria-label="Experimental setup" tabindex="0">

| Item | Setting |
| :--- | :--- |
| Base model | Unconditional rectified-flow UNet trained on MNIST for 50 epochs. Digits roughly uniform; 3s are 14–17% |
| Target class | Digit 3 |
| Oracle | CNN classifier, 98.8% test accuracy |
| True reward | $\mathbb 1[\text{oracle's top-1 prediction is }3]$ |
| Training reward | The true reward, flipped according to the noise configuration below, as a 0/1 value |
| RL training | 300 iterations; 128 samples per iteration in 8 groups of $G=16$; AdamW, learning rate $10^{-5}$, gradient norm clipped to 1.0 |
| Evaluation | Every 10 iterations, 1000 images from a 20-step ODE sampler; report the fraction the oracle labels 3 (the "share of 3s" below) |
| Seeds and hardware | 2 seeds per configuration on one laptop RTX 4060, 78 runs in total |

</div>

Three algorithms:

* **Flow-GRPO**: 10-step SDE sampling ($\eta=0.7$), per-step Gaussian log-probabilities, group-normalised advantages, PPO clip 0.2. KL is the per-step Gaussian KL to the base model.
* **DiffusionNFT (normalised)**: 10-step ODE sampling, the loss of Section 5.1, $\lambda=1$, $r=\tfrac12+\tfrac12\operatorname{clip}(A/2,-1,1)$ with $A$ the group-normalised advantage. The old model used for sampling is an EMA of the trained model ($v_{\text{old}}\leftarrow0.9\,v_{\text{old}}+0.1\,v$ each iteration). "KL" is an L2 anchor $\beta\|v-v_{\text{ref}}\|^2$ to the base model's velocity.
* **DiffusionNFT (raw)**: the same, but using the 0/1 reward directly as $r$.

Noise configurations. The target is 3 in every configuration. FP and FN are as defined in Section 1, independent of the image:

<div class="table-scroll" role="region" aria-label="Noise configurations" tabindex="0">

| Configuration | FP | FN | $\Delta$ | Tests | Also run with KL |
| :--- | ---: | ---: | ---: | :--- | :---: |
| Clean | 0 | 0 | 1 | Baseline | Yes |
| FP only | 0.3 | 0 | 0.7 | FP/FN symmetry (Results 2, 5) | Yes |
| FN only | 0 | 0.3 | 0.7 | FP/FN symmetry; GRPO + KL (Result 4) | Yes |
| FP = FN = 0.3 | 0.3 | 0.3 | 0.4 | Speed scales with $\Delta$ | No |
| FP = FN = 0.45 | 0.45 | 0.45 | 0.1 | Almost no signal | No |
| FP = FN = 0.6 | 0.6 | 0.6 | −0.2 | Learns the wrong way when $\Delta<0$ | No |
| 8-confusion 0.7 | 0.7 on 8s, 0 elsewhere | 0 | — | $q_8=0.7<q_3=1$, should still draw 3s | Yes |
| 8-confusion 0.9 + FN 0.3 | 0.9 on 8s, 0 elsewhere | 0.3 | — | $q_8=0.9>q_3=0.7$, should switch to 8s (Result 7) | No |
| Weak reward model | depends on image | depends on image | — | Reward hacking | No |

</div>

KL coefficients: $\beta=0.04$ for Flow-GRPO and $\beta=0.1$ for both NFT variants. The "weak reward model" is an MLP trained on only 300 labels (82% test accuracy), with reward $\mathbb 1[\text{MLP says }3]$; the oracle is then used only for evaluation.

Code, logs and per-run results tables are in [`experiments/reward_noise_mnist`](https://github.com/daiyixiang666/daiyixiang666.github.io/tree/main/experiments/reward_noise_mnist).

### 7.2 Noise that does not depend on the image

<div class="setup">

Clean, FP only (0.3), FN only (0.3), FP = FN = 0.3; all three algorithms; no KL.

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-curves-mobile.svg" /><img src="/figures/rn-mnist-curves.svg" alt="Share of 3s over 300 RL iterations for Flow-GRPO, DiffusionNFT with normalised reward, and DiffusionNFT with raw reward, under clean reward, FP=0.3, FN=0.3 and both. Most curves rise toward 1, and FP=FN=0.3 is slowest. For raw-reward DiffusionNFT with FN=0.3, the curve plateaus near 0.6 and then collapses to about 0.05 after iteration 240." width="1300" height="400" loading="lazy" /></picture>
<figcaption>Share of 3s. Thick lines average two seeds; thin lines are individual seeds. Compare with the toy simulation in Section 3.</figcaption>
</figure>

Flow-GRPO matches Result 2. FP only and FN only have the same $\Delta$ and cost about the same: the share of 3s reaches 0.9 at iterations 180 and 190 on average, against 140 for clean reward, and both end above 0.96. With FP = FN = 0.3 ($\Delta=0.4$) the curves are still rising at iteration 300 (0.71 and 0.83 for the two seeds). Normalised NFT behaves the same way, slightly slower.

Raw-reward NFT is different. With FP only it is only a little slower than clean (ending at 0.97). With FN only it climbs to about 0.6, stays there for about 100 iterations, and then both seeds collapse, to 0.07 and 0.04 at iteration 300. This is the opposite of my pre-experiment prediction (FP hurts more), and it matches the corrected theory of Section 5.4: at the plateau $p\approx0.6$, so $\bar r\approx0.7\times0.6=0.42<\tfrac12$, and the model sat in the unstable range for a long time.

The samples show where the collapse went:

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-grids-mobile.svg" /><img src="/figures/rn-mnist-grids.svg" alt="Five 8-by-8 sample grids. Flow-GRPO with clean reward produces varied 3s. Flow-GRPO when 8s are rewarded more than 3s produces mostly clear 8s in one seed and dense, scribbled shapes in the other. Flow-GRPO with flipped reward produces many digits but few 3s. Raw-reward DiffusionNFT with FN=0.3 produces almost entirely blank black squares with a few small 3s." width="1600" height="400" loading="lazy" /></picture>
<figcaption>Final samples. The collapsed run produces blank canvases, which the oracle happens to label "1". The middle panel is the second seed of the 8-confusion run: the oracle calls 98% of these images "8", but many are not recognisable to a person (Section 7.6).</figcaption>
</figure>

The model did not drift to another digit. It erased its output. At the plateau around iteration 240, about 40% of samples were already blank, and that is where the non-3 mass had gone. KL slows this down but does not stop it: with KL the runs end at 0.49 and 0.67.

### 7.3 Speed, and what Adam does

<div class="setup">

The same runs as Section 7.2. Speed is the slope of $\operatorname{logit}p$ against iteration while $0.25<p<0.75$, averaged over two seeds and divided by the clean speed.

</div>

<div class="table-scroll" role="region" aria-label="Speed" tabindex="0">

| Speed relative to clean | FP only 0.3 | FN only 0.3 | FP = FN = 0.3 |
| :--- | ---: | ---: | ---: |
| $\Delta$ (plain policy gradient, SGD) | 0.70 | 0.70 | 0.40 |
| GRPO, $G=16$, expected dynamics | 0.71 | 0.71 | 0.38 |
| Flow-GRPO, measured | 0.91 | 0.90 | 0.46 |
| Normalised NFT, measured | 0.78 | 0.79 | 0.41 |
| Raw NFT, measured | 0.64 | collapsed | 0.32 |

</div>

FP/FN symmetry holds everywhere except raw NFT with FN. In size, Flow-GRPO lost only 10% of its speed where the theory predicts 29%.

The reason is the optimiser. Result 2's "speed times $\Delta$" assumes each step is proportional to the expected gradient, which is true for SGD. The experiments use AdamW with gradient clipping, and both divide out much of the gradient's overall scale. Without KL, the only effect of noise on the expected gradient is to multiply it by $\Delta$, with the end point unchanged, and Adam is nearly insensitive to an overall scale on the gradient, so most of that slowdown cancels. What remains comes from the noise making the gradient noisier.

<details class="derive"><summary>Derivation: the slowdown under Adam</summary>

Write the stochastic gradient as $g=\Delta\,\bar g+\xi$, where $\bar g$ is the expected gradient under clean reward and $\xi$ is zero-mean noise with variance $\sigma^2$. Adam's first and second moments are roughly $m\approx\Delta\bar g$ and $v\approx\Delta^2\bar g^2+\sigma^2$ (per coordinate), so the step is

$$
\frac{m}{\sqrt v}\approx\frac{\Delta\,\bar g}{\sqrt{\Delta^2\bar g^2+\sigma^2}}.
$$

* With little noise ($\sigma\ll\Delta|\bar g|$), the step is about $\operatorname{sign}(\bar g)$, independent of $\Delta$: no slowdown.
* With a lot of noise ($\sigma\gg\Delta|\bar g|$), the step is about $\Delta\bar g/\sigma$, and the slowdown is proportional to $\Delta$ as with SGD.

Real training is in between, so the slowdown is smaller than $\Delta$. Gradient clipping has a similar normalising effect when the gradient norm often exceeds the threshold.

The end point is unaffected: Adam's mean dynamics stop where the expected gradient is zero, the same fixed point as SGD. So with or without KL, Adam changes how fast the end point is reached, not where it is.

</details>

This explanation has not been tested. Rerunning with SGD would test it.

### 7.4 When the end point moves

<div class="setup">

FP = FN = 0.45, FP = FN = 0.6, 8-confusion 0.7, 8-confusion 0.9 + FN 0.3, and a clean control; all three algorithms; no KL.

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-destination-mobile.svg" /><img src="/figures/rn-mnist-destination.svg" alt="Final share of 3s (solid) and 8s (hatched) for five reward settings and three algorithms. Clean: almost all 3s. FP=FN=0.45: 3s between 0.19 and 0.37. FP=FN=0.6: 3s fall to 0.04 to 0.13, below the base model's 0.15. 8s rewarded at 0.7: almost all 3s. 8s rewarded at 0.9 with FN=0.3: 83 to 98 percent 8s and few 3s." width="1100" height="430" loading="lazy" /></picture>
<figcaption>Share of 3s (solid) and 8s (hatched) at the end of training, no KL. The dashed line is the base model's share of 3s.</figcaption>
</figure>

The predictions about sign and ranking hold for all three algorithms:

* **FP = FN = 0.6** ($\Delta=-0.2$): the model learns to avoid 3s. The share falls from 0.15 to 0.04–0.13.
* **FP = FN = 0.45** ($\Delta=0.1$): a slow drift in the right direction, 0.19–0.37 after 300 iterations.
* **8-confusion 0.7**: $q_8=0.7<q_3=1$, and every algorithm still ends up drawing 3s (0.93–0.996).
* **8-confusion 0.9 + FN 0.3**: $q_8=0.9>q_3=0.7$, and every algorithm switches to 8s (83–98%). The noisy reward settles around 0.87, above the 0.7 that perfect 3s would earn.

### 7.5 With KL

<div class="setup">

Clean, FP only (0.3), FN only (0.3), 8-confusion 0.7; all three algorithms; with KL (Flow-GRPO $\beta=0.04$, NFT $\beta=0.1$) against no KL.

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-kl-mobile.svg" /><img src="/figures/rn-mnist-kl.svg" alt="Final share of 3s with and without KL for each algorithm and four reward settings. Without KL almost every setting ends near 1. With KL, clean ends around 0.9 to 0.97, FP=0.3 and FN=0.3 end lower, and the 8-confusion setting ends lower too. Raw-reward DiffusionNFT with FN=0.3 is at 0.2 without KL and 0.5 to 0.67 with KL." width="1300" height="370" loading="lazy" /></picture>
<figcaption>Gray: no KL. Purple: with KL. Two seeds each.</figcaption>
</figure>

With KL, noise pulls every end point back toward the base model, as Result 3 says. Flow-GRPO's ordering is clean 0.95 > FP only 0.86 > FN only 0.80, with FN furthest from saturation, as Result 4 says. The large-group analysis (Section 4.2) says clean and FP-only should saturate at 100%, which did not happen; the finite-group correction of Section 4.3 gives exactly the observed ordering. The bandit's $\beta$ and Flow-GRPO's per-step Gaussian KL are on different scales, so only the ordering can be compared, not the numbers. With KL, 8-confusion 0.7 keeps 6–13% 8s against 1–2% for clean reward, as $\pi_{\text{ref}}(c)e^{q_c/\beta}$ predicts.

### 7.6 Reward hacking

<div class="setup">

Weak reward model; all three algorithms; no KL. Plus the samples from 8-confusion 0.9 + FN 0.3.

</div>

I expected the weak MLP's reward to be exploited: its reward keeps rising while the oracle's evaluation stalls. Instead the two rose together, and every algorithm ended at 0.95–0.997 on the oracle.

The reason is that this MLP happens to be a decent 3-detector: it labels 78% of true 3s as 3 and at most 9% of any other digit. Starting from a model that only draws plausible digits, the easiest way to raise its reward is to draw real 3s. The false positives it does have are mostly off the data manifold, and 300 small steps do not get there. To see hacking, the reward model needs a high FP on images that are on the manifold (as in the 8-confusion runs), or training has to be long and aggressive enough to leave the manifold.

The 8-confusion runs contain one counterexample, where the oracle rather than the weak model is exploited. One Flow-GRPO seed ends up drawing dense, overdrawn shapes that a person can hardly read, yet the oracle labels 98% of them 8. The reward only checks the oracle's top-1 label, and heavy ink with closed loops is enough for the CNN to say 8; the path from 3 to 8 also passes through hybrids, since closing the left side of a 3 makes an 8. The other seed of the same configuration and both NFT variants draw recognisable 8s, so this is not systematic. It does mean the "share of 8s" here is the oracle's judgement, not a person's: the evaluation metric and the reward use the same classifier, so exploitation of the oracle shows up only by looking at samples.

### 7.7 Scorecard

The "Prediction" column was written before the experiments.

<div class="table-scroll" role="region" aria-label="Scorecard" tabindex="0">

| Prediction | Result |
| :--- | :--- |
| Under policy gradient, FP and FN with the same $\Delta$ cost the same | Holds (Flow-GRPO, normalised NFT) |
| FP hurts raw NFT more than FN | **Does not hold**: FN collapses raw NFT to blank images. Corrected theory in Sections 5.3–5.4 |
| Learns the wrong answer when $\Delta<0$ | Holds |
| A class rewarded above the target takes over | Holds: switches to 8s |
| KL + noise moves the end point toward the reference | Holds |
| Under GRPO + KL, FN keeps the policy furthest from saturation, and clean / FP only saturate | Ordering holds; saturation does not happen, see Section 4.3 |
| Flow-GRPO slows down by about $\Delta$ | Slows down less than $\Delta$, possibly because of Adam (Section 7.3) |
| A weak learned reward gets hacked | Not with this reward model (Section 7.6) |

</div>

## 8. Follow-up: testing NFT's self-consistency term

The theory in Section 5.4 was derived after seeing the main sweep, so it needs new data. I wrote the predictions down first, then ran 42 follow-up runs.

<div class="setup">

DiffusionNFT, no KL, 450 iterations, 3 seeds per configuration, same base model and oracle as the main sweep. The fraction of blank samples is also logged. Blocks: **A** raw reward, FN ∈ {0.1, 0.2, 0.3, 0.45}, with clean and FP-only 0.3 controls; **B** raw reward with the negative branch removed, FN = 0.3; **C** raw reward with the group mean subtracted and 0.5 added (no std division), FN = 0.3; **D** raw reward, $\lambda$ = 0.3 and 0.1, FN = 0.3; **E** normalised reward run for the full 450 iterations.

</div>

### 8.1 An amplification index

To measure whether the model stayed in the unstable range long enough, sum the per-iteration amplification $\log|1-c|$ over every iteration with $c<0$. The old model moves only 10% toward the trained model each iteration (EMA 0.9), so each term is multiplied by 0.1. $\bar r$ comes from the logged mean reward.

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-amp-mobile.svg" /><img src="/figures/rn-mnist-amp.svg" alt="Scatter of the cumulative error-amplification index against the worst drop after the peak. All runs that never blank out have an index below 5 and a ratio near 1. Every run with an index of 10 or more drops sharply: main-sweep FN=0.3 runs at about 10 drop to near zero, follow-up FN=0.3 runs at 20 to 24 drop to zero, and FN=0.45 runs at 21 to 24 drop to about half." width="1000" height="560" loading="lazy" /></picture>
<figcaption>Cumulative amplification index Σ<sub>c&lt;0</sub> 0.1·log|1−c| against the deepest drop after the peak, for every raw-reward NFT run with λ = 1 that learned some 3s. Circles: the main sweep, used to define the index. Triangles: the follow-up sweep.</figcaption>
</figure>

In the main sweep, healthy runs have an index of at most 3.3 and both collapsed runs are around 10. I defined the index after seeing those runs, so the real test is the follow-up: all 12 raw-reward runs under clean, FP only 0.3, FN = 0.1 and FN = 0.2 stay below 4.7 and none collapses; all 6 runs at FN = 0.3 or 0.45 reach 20 or more and lose at least half their 3s.

The index only says whether the unstable range lasted long enough. It does not say how bad the outcome is, and it does not explain why the end state is a blank canvas: the theory says the error grows, not in which direction. One guess is that the negative samples (assorted digits and 3s) agree on where there is no ink, while the positive samples disagree on where there is ink. I have not checked this.

### 8.2 Predictions and results

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-followup-mobile.svg" /><img src="/figures/rn-mnist-followup.svg" alt="Three panels over 450 iterations. Left: share of 3s for raw-reward DiffusionNFT at FN 0.1, 0.2, 0.3 and 0.45. FN 0.1 and 0.2 rise to about 1. FN 0.3 peaks near 0.58 and falls to 0. FN 0.45 peaks near 0.46, falls to about 0.25, then recovers to 0.4. Middle: at FN=0.3, turning off the negative branch, centring the reward, or normalising it all rise to about 1. Raw reward with beta 0.3 and 0.1 drops earlier. Right: blank-sample fraction. Raw beta 1 goes to 1 after iteration 250. Beta 0.1 goes to 1 around iteration 120 and falls back by 220. Beta 0.3 peaks near 0.5. The three fixes stay at 0." width="1400" height="400" loading="lazy" /></picture>
<figcaption>Follow-up sweep. Thick lines are means over three seeds; thin lines are individual seeds. The figure's beta is λ in the text.</figcaption>
</figure>

<div class="table-scroll" role="region" aria-label="Predictions and results" tabindex="0">

| Block | Runs | Prediction (written first) | Result | |
| :--- | :--- | :--- | :--- | :---: |
| A | Raw, FN = 0.1, 0.2 | No collapse | All 6 runs end at 0.94–1.0 | ✓ |
| A | Raw, FN = 0.3 | Collapse | 3/3 collapse to 0.00–0.05, all samples blank | ✓ |
| A | Raw, FN = 0.45 | Collapse, earlier than FN = 0.3 | Blanking starts at the same time (iterations 150–170), reaches 68–94% blank, then partly recovers to 0.34–0.51 | ✗ |
| A | All raw runs | Blank images appear before the share of 3s drops | Blank > 5% at iterations 130–170; the drop at 200–250 | ✓ |
| B | Negative branch off, FN = 0.3 | No collapse | 0.94–0.99, never any blank samples | ✓ |
| C | Group-centred raw $r$, FN = 0.3 | No collapse | 1.00, no blanks | ✓ |
| D | Raw, $\lambda$ = 0.3 and 0.1, FN = 0.3 | Collapses earlier | $\lambda$ = 0.1 blanks at iterations 60–80 (against 130–170 for $\lambda$ = 1); at $\lambda$ = 0.3, two of three seeds reach 47% and 99% blank | ✓ (onset) |
| E | Normalised $r$, 450 iterations | Stays stable | Ends at 0.99, never below 0.98 after its peak | ✓ |

</div>

B and C are the decisive results. Removing the negative branch removes the collapse, so the push away from false-negative samples is necessary for it. Only subtracting the group mean (no std division) also removes it, so the trigger is the mean reward being below ½, not the scale of the reward. Together they rule out the explanation that raw rewards are simply too large or too noisy. D confirms a counterintuitive direction: a smaller $\lambda$ is usually thought of as a gentler update, yet it brought blanking forward by about half.

## 9. Open questions

* **Blanking is not always permanent.** At FN = 0.45, or with $\lambda$ = 0.1 or 0.3, the model blanks out and then partly recovers; at $\lambda$ = 1, FN = 0.3, blank is absorbing. The theory only says the error grows while $\bar r<\tfrac12$. One guess: once nearly every sample is blank and gets $r=0$, the negative branch pushes away from blank images and back toward digits. Whether this escape succeeds seems to depend on $\lambda$ and on how much digit-shaped mass is left, and I have no model for it.
* **How fast the collapse happens.** I predicted FN = 0.45 would collapse earlier because $\bar r$ stays below ½ longer, but the onset matched FN = 0.3. The index measures how long the unstable range lasts, not how fast the error grows inside it, and the growth rate clearly depends on more than $\bar r$.
* **The index when $\lambda\neq1$.** Then the stable condition is $0<c<2$, and the index should count both $c<0$ and $c>2$. Computed this way it orders the onsets correctly (the iteration where the index passes 5: 20 for $\lambda$ = 0.1, 40 for 0.3, 100–110 for 1), but it does not predict severity: one $\lambda$ = 0.3 seed reached 10 and stayed healthy. It is a warning sign, not a threshold.
* **The role of Adam** (Section 7.3) and **mild amplification of the normalised reward under sparse positives** (Section 5.5) have not been tested experimentally.
