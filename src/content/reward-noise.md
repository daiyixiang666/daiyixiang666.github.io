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

Compute the two values of $a$ separately. $R$ takes only the values 0 and 1, so $\mathbb E[R\mid a]=0\cdot P(R=0\mid a)+1\cdot P(R=1\mid a)=P(R=1\mid a)$.

* $a=0$ (wrong answer): by definition $P(R=1\mid a=0)=\mathrm{FP}$, so $\mathbb E[R\mid a=0]=\mathrm{FP}$.
* $a=1$ (correct answer): by definition $P(R=0\mid a=1)=\mathrm{FN}$, so $P(R=1\mid a=1)=1-\mathrm{FN}$ and $\mathbb E[R\mid a=1]=1-\mathrm{FN}$.

Rewrite the $a=1$ value as $1-\mathrm{FN}=\mathrm{FP}+(1-\mathrm{FP}-\mathrm{FN})=\mathrm{FP}+\Delta$. The two cases are then $\mathrm{FP}+\Delta\cdot0$ and $\mathrm{FP}+\Delta\cdot1$. Since $r(0)=0$ and $r(1)=1$, both are $\mathbb E[R\mid a]=\mathrm{FP}+\Delta\,r(a)$.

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

**Step 1: the objective.** Take the expectation over $R$ given $a$, then sum over $a\sim\pi_\theta$, and use Result 1:

$$
J_{\text{noisy}}(\theta)=\sum_{a\in\{0,1\}}\pi_\theta(a)\,\mathbb E[R\mid a]
=\sum_a\pi_\theta(a)\big(\mathrm{FP}+\Delta\,r(a)\big)
=\mathrm{FP}\underbrace{\sum_a\pi_\theta(a)}_{=1}+\Delta\underbrace{\sum_a\pi_\theta(a)\,r(a)}_{=J_{\text{true}}(\theta)} .
$$

The first equality uses that the distribution of $R$ given $a$ does not depend on $\theta$ (the noise depends only on whether the answer is correct). FP is a constant and vanishes under differentiation, so $\nabla_\theta J_{\text{noisy}}=\Delta\,\nabla_\theta J_{\text{true}}$.

**Step 2: the gradient in the two-action model.** $J_{\text{true}}(\theta)=\pi_\theta(1)\cdot1+\pi_\theta(0)\cdot0=p=\sigma(\theta)$. The derivative of the sigmoid is

$$
\sigma'(\theta)=\frac{e^{-\theta}}{(1+e^{-\theta})^2}=\frac{1}{1+e^{-\theta}}\cdot\frac{e^{-\theta}}{1+e^{-\theta}}=\sigma(\theta)\big(1-\sigma(\theta)\big)=p(1-p),
$$

so $\nabla_\theta J_{\text{noisy}}=\Delta\,p(1-p)$. Gradient ascent $\theta\leftarrow\theta+\eta\,\nabla_\theta J_{\text{noisy}}$, written in continuous time, is $\dot\theta=\eta\,\Delta\,p(1-p)$.

**Step 3: check with the REINFORCE estimator.** Training actually uses the single-sample estimate $R\,\nabla_\theta\log\pi_\theta(a)$. First the score functions of the two actions:

$$
\nabla_\theta\log\pi_\theta(1)=\nabla_\theta\log\sigma(\theta)=\frac{\sigma'(\theta)}{\sigma(\theta)}=1-p,
\qquad
\nabla_\theta\log\pi_\theta(0)=\nabla_\theta\log\big(1-\sigma(\theta)\big)=\frac{-\sigma'(\theta)}{1-\sigma(\theta)}=-p .
$$

Both can be written $\nabla_\theta\log\pi_\theta(a)=a-p$. Expand the expectation of the estimator over the two values of $a$; each term is "probability of picking the action × expected $R$ given the action × score function":

$$
\begin{aligned}
\mathbb E\big[R\,\nabla_\theta\log\pi_\theta(a)\big]
&=\underbrace{p}_{\pi(1)}\cdot\underbrace{(1-\mathrm{FN})}_{\mathbb E[R\mid a=1]}\cdot\underbrace{(1-p)}_{\nabla\log\pi(1)}
+\underbrace{(1-p)}_{\pi(0)}\cdot\underbrace{\mathrm{FP}}_{\mathbb E[R\mid a=0]}\cdot\underbrace{(-p)}_{\nabla\log\pi(0)}\\
&=p(1-p)\big[(1-\mathrm{FN})-\mathrm{FP}\big]=\Delta\,p(1-p),
\end{aligned}
$$

which matches Step 2.

**Step 4: a baseline does not change the expectation.** For any constant $b$,

$$
\mathbb E\big[b\,\nabla_\theta\log\pi_\theta(a)\big]=b\,\big[p\,(1-p)+(1-p)(-p)\big]=0 .
$$

This is the two-action case of the score-function identity $\mathbb E_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a)]=\sum_a\nabla_\theta\pi_\theta(a)=\nabla_\theta\sum_a\pi_\theta(a)=\nabla_\theta1=0$. So replacing $R$ by $R-b$ leaves the expected gradient at $\Delta\,p(1-p)$. With $b=\mathrm{FP}$, the expectation of $R-b$ given $a$ is exactly $\Delta\,r(a)$; this is what "a baseline removes the intercept" in Result 1 means.

**Step 5: the end point.** When $\Delta>0$, every finite $\theta$ has $p(1-p)>0$, so $\dot\theta=\eta\,\Delta\,p(1-p)>0$ and $\theta$ increases monotonically. It cannot converge to a finite value $\theta^*$: if it did, $\dot\theta$ would tend to $\eta\,\Delta\,p^*(1-p^*)>0$ and $\theta$ would keep growing at a positive rate, a contradiction. So $\theta\to\infty$ and $p\to1$, the same end point as with clean reward.

</details>

<div class="key" id="r2">

Without KL, as long as $\Delta>0$, policy gradient on the noisy reward still ends at $p=1$. The expected update is the clean update times $\Delta$, the same as multiplying the learning rate by $\Delta$. The expected update is FP/FN symmetric: 30% FP costs the same as 30% FN.

</div>

Noise also makes the gradient estimate noisier. $R$ is Bernoulli with mean $m=\mathrm{FP}+\Delta p$ and variance $m(1-m)$. The clean reward's variance $p(1-p)$ goes to zero as the policy improves. The noisy one is still $\mathrm{FN}(1-\mathrm{FN})$ at $p=1$.

<details class="derive"><summary>Derivation: mean and variance of the noisy reward</summary>

**Mean.** Split by $a$ (law of total probability):

$$
m=P(R=1)=P(a=1)\,P(R=1\mid a=1)+P(a=0)\,P(R=1\mid a=0)=p\,(1-\mathrm{FN})+(1-p)\,\mathrm{FP}=\mathrm{FP}+\Delta p .
$$

**Variance.** $R\in\{0,1\}$, so $R^2=R$, $\mathbb E[R^2]=\mathbb E[R]=m$, and $\operatorname{Var}(R)=\mathbb E[R^2]-m^2=m(1-m)$. This is the Bernoulli variance.

**Splitting it in two.** Use the law of total variance, $\operatorname{Var}(R)=\mathbb E\big[\operatorname{Var}(R\mid a)\big]+\operatorname{Var}\big(\mathbb E[R\mid a]\big)$:

* Part (i), spread caused by the flips. Given $a=1$, $R$ is Bernoulli with parameter $1-\mathrm{FN}$, variance $(1-\mathrm{FN})\mathrm{FN}$. Given $a=0$, $R$ is Bernoulli with parameter FP, variance $\mathrm{FP}(1-\mathrm{FP})$. Weighting by the probabilities of $a$: $\mathbb E[\operatorname{Var}(R\mid a)]=p\,\mathrm{FN}(1-\mathrm{FN})+(1-p)\,\mathrm{FP}(1-\mathrm{FP})$.
* Part (ii), spread caused by different actions. By Result 1, $\mathbb E[R\mid a]=\mathrm{FP}+\Delta a$ is an affine function of $a$, and $a$ is Bernoulli with parameter $p$, so $\operatorname{Var}(\mathbb E[R\mid a])=\Delta^2\operatorname{Var}(a)=\Delta^2p(1-p)$.

Together,

$$
m(1-m)=\underbrace{p\,\mathrm{FN}(1-\mathrm{FN})+(1-p)\,\mathrm{FP}(1-\mathrm{FP})}_{\text{(i)}}+\underbrace{\Delta^2\,p(1-p)}_{\text{(ii)}} .
$$

Numerical check: with FP = 0.3, FN = 0, $p=0.5$, the left side has $m=0.65$ and $m(1-m)=0.2275$; the right side is $0+0.5\times0.21+0.49\times0.25=0.105+0.1225=0.2275$.

Only part (ii) carries information about which action was sampled; part (i) is pure noise. With clean reward (FP = FN = 0, $\Delta=1$) part (i) is zero, the variance is $p(1-p)$, and it goes to zero as $p\to1$. With FN, part (ii) is zero at $p=1$ but part (i) is still $\mathrm{FN}(1-\mathrm{FN})$, which is $m(1-m)$ at $m=1-\mathrm{FN}$. Noise shrinks part (ii) by $\Delta^2$ and adds part (i), so the useful share of the spread in $R$ goes down.

</details>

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

**Step 1: limits of the group statistics.** Within a group, $R_1,\dots,R_G$ are i.i.d. Bernoulli with parameter $m=\mathrm{FP}+\Delta p$ (Section 2). By the law of large numbers, the group mean $\bar R=\frac1G\sum_jR_j\to m$ as $G\to\infty$. Since $R_j^2=R_j$ for $R_j\in\{0,1\}$, the (population) group variance simplifies to

$$
\frac1G\sum_j(R_j-\bar R)^2=\frac1G\sum_jR_j^2-\bar R^2=\bar R-\bar R^2=\bar R(1-\bar R)\;\longrightarrow\;m(1-m)=s^2 .
$$

The sample variance, which divides by $G-1$, has an extra factor $G/(G-1)\to1$ and the same limit. Hence $A_i\to(R_i-m)/s$.

**Step 2: the expected gradient.** GRPO's update direction is $\frac1G\sum_iA_i\,\nabla_\theta\log\pi_\theta(a_i)$. For finite $G$, $A_i$ depends on the other samples in the group through the group mean and std, and also on $R_i$ itself; but $R_i$ contributes only $R_i/G$ to the group mean and $O(1/G)$ to the group variance, so this coupling disappears as $G\to\infty$ and each term has the single-sample expectation $\mathbb E[A\,\nabla_\theta\log\pi_\theta(a)]$. Since $m$ and $s$ are constants, they come out of the expectation:

$$
\mathbb E\big[A\,\nabla_\theta\log\pi_\theta(a)\big]
=\frac1s\Big(\mathbb E\big[R\,\nabla_\theta\log\pi_\theta(a)\big]-m\,\mathbb E\big[\nabla_\theta\log\pi_\theta(a)\big]\Big)
=\frac1s\big(\Delta\,p(1-p)-m\cdot0\big)=\frac{\Delta\,p(1-p)}{s}.
$$

The first term uses Step 3 of the Section 2 derivation, the second uses $\mathbb E[\nabla_\theta\log\pi_\theta(a)]=0$ (Step 4 there). Multiplying by the learning rate $\eta$ gives $\dot\theta$ in the text.

With finite $G$ the group std can be zero and this limit no longer applies; see Section 4.3.

</details>

Noise compresses the reward gap to $\Delta$, and dividing by $s$ stretches part of it back. The compensation is incomplete because $s$ measures the total spread of $R$, including the noise itself.

<details class="derive"><summary>Derivation: why the compensation is incomplete</summary>

With clean reward, $m=p$ and $s=\sqrt{p(1-p)}$, so GRPO's push is $p(1-p)\cdot1/\sqrt{p(1-p)}$. With noise the push is $p(1-p)\cdot\Delta/s$. So it is enough to compare $\Delta/s$ with $1/\sqrt{p(1-p)}$.

The variance derivation in Section 2 splits $s^2=m(1-m)$ into the non-negative part (i) plus $\Delta^2p(1-p)$, so

$$
s^2\ge\Delta^2p(1-p)\quad\Longrightarrow\quad\frac{\Delta}{s}\le\frac{1}{\sqrt{p(1-p)}} .
$$

For $0<p<1$, equality requires part (i) to vanish, which means FN and FP are each 0 or 1; with $\Delta>0$ that leaves only FP = FN = 0. So whenever there is noise, the push after dividing by $s$ is still strictly smaller than the clean push.

A numerical example: with FP = 0.3, FN = 0, $p=0.5$, we get $m=0.65$, $s=\sqrt{0.65\times0.35}\approx0.477$ and $\Delta/s\approx0.7/0.477\approx1.47$, against $1/\sqrt{0.25}=2$ for clean reward. The noisy push is $1.47/2\approx0.73$ of the clean push, only slightly above the 0.7 without the division by $s$.

</details>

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

Write $q_a=\mathbb E[R\mid a]$. For the same reason as in Step 1 of the Section 2 derivation, $\mathbb E_\pi[R]=\sum_a\pi(a)q_a$. So, subject to the constraint $\sum_a\pi(a)=1$, we maximise

$$
F(\pi)=\sum_a\pi(a)\,q_a-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{ref}}(a)} .
$$

**Step 1: the Lagrange condition.** Introduce a multiplier $\mu$ for the normalisation constraint and set $\mathcal L=F(\pi)-\mu\big(\sum_a\pi(a)-1\big)$. Differentiate in one $\pi(a)$, using that the derivative of $\pi(a)\log\pi(a)$ is $\log\pi(a)+1$:

$$
\frac{\partial\mathcal L}{\partial\pi(a)}=q_a-\beta\Big(\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}+1\Big)-\mu=0 .
$$

**Step 2: solve for $\pi(a)$.** Rearrange, divide by $\beta$ and exponentiate:

$$
\log\pi(a)=\log\pi_{\text{ref}}(a)+\frac{q_a}{\beta}-1-\frac{\mu}{\beta}
\quad\Longrightarrow\quad
\pi(a)=\pi_{\text{ref}}(a)\,e^{q_a/\beta}\cdot e^{-1-\mu/\beta}.
$$

The last factor does not depend on $a$ and is fixed by the constraint: summing over $a$ must give 1, so $e^{-1-\mu/\beta}=1\big/\sum_b\pi_{\text{ref}}(b)e^{q_b/\beta}$. Therefore

$$
\pi^*(a)=\frac{\pi_{\text{ref}}(a)\,e^{q_a/\beta}}{\sum_b\pi_{\text{ref}}(b)\,e^{q_b/\beta}} .
$$

The first term of $F$ is linear in $\pi$ and the second is $-\beta$ times the KL, which is strictly convex in $\pi$, so $F$ is strictly concave and this stationary point is the unique maximum.

**Step 3: log odds for two actions.** Take the ratio of the two actions; the normalising constant cancels:

$$
\operatorname{logit}p^*=\log\frac{\pi^*(1)}{\pi^*(0)}=\log\frac{\pi_{\text{ref}}(1)}{\pi_{\text{ref}}(0)}+\frac{q_1-q_0}{\beta}=\operatorname{logit}p_{\text{ref}}+\frac{(1-\mathrm{FN})-\mathrm{FP}}{\beta}=\operatorname{logit}p_{\text{ref}}+\frac{\Delta}{\beta}.
$$

**Step 4: the equivalent KL coefficient.** With clean reward $q_1-q_0=1$, and a KL coefficient $\beta'$ gives the end point $\operatorname{logit}p_{\text{ref}}+1/\beta'$. Setting $1/\beta'=\Delta/\beta$ gives $\beta'=\beta/\Delta$. Another way to see it, which does not depend on the number of actions: for $\Delta>0$, by Result 1,

$$
\mathbb E_\pi[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=\mathrm{FP}+\Delta\Big(\mathbb E_\pi[r]-\frac{\beta}{\Delta}\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})\Big),
$$

and neither adding the constant FP nor multiplying by the positive $\Delta$ moves the maximiser. So the noisy objective has the same optimum as "clean reward with KL coefficient $\beta/\Delta$".

**Link to the dynamics.** The dynamics of Section 4.2 without GRPO's $1/s$ (that is, with raw reward) are $\dot\theta=p(1-p)\big[\Delta-\beta(\theta-\theta_{\text{ref}})\big]$, whose zero $\theta-\theta_{\text{ref}}=\Delta/\beta$ is exactly the result of Step 3.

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

Take $\eta=1$ here: $\eta$ only changes the time scale, not the end point. The objective is $J(\theta)-\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$, and $\dot\theta$ is its derivative in $\theta$.

**The KL term.** For a Bernoulli policy,

$$
\mathrm{KL}(p)=p\log\frac{p}{p_{\text{ref}}}+(1-p)\log\frac{1-p}{1-p_{\text{ref}}} .
$$

Differentiate term by term in $p$, using $(x\log x)'=\log x+1$:

$$
\frac{d\,\mathrm{KL}}{dp}=\Big(\log\frac{p}{p_{\text{ref}}}+1\Big)-\Big(\log\frac{1-p}{1-p_{\text{ref}}}+1\Big)
=\log\frac{p}{1-p}-\log\frac{p_{\text{ref}}}{1-p_{\text{ref}}}=\theta-\theta_{\text{ref}} .
$$

The last step uses $\operatorname{logit}p=\theta$. By the chain rule and $dp/d\theta=p(1-p)$ (the sigmoid derivative from Section 2),

$$
\frac{d\,\mathrm{KL}}{d\theta}=p(1-p)\,(\theta-\theta_{\text{ref}}) .
$$

**The reward term.** The large-group limit of Section 3 gives $\Delta\,p(1-p)/s(p)$.

**Together.** $\dot\theta=\Delta\,p(1-p)/s(p)-\beta\,p(1-p)(\theta-\theta_{\text{ref}})$; factoring out $p(1-p)$ gives the formula in the text. The end point is where the bracket vanishes: $\Delta/s(p^*)=\beta(\theta^*-\theta_{\text{ref}})$.

</details>

The $s(p)$ in the reward push $\Delta/s(p)$ breaks the symmetry. Swapping FP and FN leaves $\Delta$ unchanged, but $s$ behaves differently near $p\to1$:

* With $\mathrm{FN}=0$, $p\to1$ means $m\to1$ and $s\to0$. The reward push $\Delta/s$ grows without bound and eventually beats the linearly growing KL pull. Below a critical $\beta$, the policy saturates at $p=1$ as if there were no KL. The same happens with clean reward.
* With $\mathrm{FN}>0$, $s\ge\sqrt{\mathrm{FN}(1-\mathrm{FN})}$ near convergence. The push stays bounded, and KL balances it at some $p^*<1$.

<details class="derive"><summary>Derivation: the push in the two cases</summary>

Write the bracket as $f(\theta)=\Delta/s(p)-\beta(\theta-\theta_{\text{ref}})$. Since $p(1-p)>0$, $\dot\theta$ has the sign of $f$. Starting from $\theta=\theta_{\text{ref}}$, $f(\theta_{\text{ref}})=\Delta/s>0$, so $\theta$ moves up and stops where $f$ first reaches zero; if $f$ stays positive, $\theta\to\infty$, that is $p\to1$.

**FN = 0.** Then $\Delta=1-\mathrm{FP}$ and $m=\mathrm{FP}+(1-\mathrm{FP})p$, so

$$
1-m=(1-\mathrm{FP})-(1-\mathrm{FP})\,p=(1-\mathrm{FP})(1-p),\qquad
s^2=m(1-m)\approx(1-\mathrm{FP})(1-p) ,
$$

where the approximation uses $m\to1$ as $p\to1$. Also $1-p=1/(1+e^{\theta})\approx e^{-\theta}$, so the push is

$$
\frac{\Delta}{s}\approx\frac{1-\mathrm{FP}}{\sqrt{(1-\mathrm{FP})\,e^{-\theta}}}=\sqrt{1-\mathrm{FP}}\;e^{\theta/2},
$$

which grows exponentially in $\theta$, while the KL pull $\beta(\theta-\theta_{\text{ref}})$ grows only linearly. So $f>0$ for all large enough $\theta$. For larger $\beta$, $f$ can first drop to zero somewhere in between, and the policy stops there; for smaller $\beta$, $f$ is positive along the whole path and the policy saturates at $p=1$. The threshold is

$$
\beta_c=\min_{\theta>\theta_{\text{ref}}}\frac{\Delta}{s(p)\,(\theta-\theta_{\text{ref}})} ,
$$

since $\beta<\beta_c$ is equivalent to $f(\theta)>0$ for every $\theta>\theta_{\text{ref}}$. (The minimised function tends to infinity both as $\theta\to\theta_{\text{ref}}$ and as $\theta\to\infty$, so the minimum exists.) Clean reward is the special case FP = 0.

**FN > 0.** As $p\to1$, $m\to1-\mathrm{FN}<1$ and $s\to\sqrt{\mathrm{FN}(1-\mathrm{FN})}>0$, so the push $\Delta/s$ is bounded on a stretch of $p$ near 1. The bound in the text follows from this: $m(1-m)$ is a downward parabola in $m$, decreasing for $m\ge\tfrac12$; $m$ increases with $p$ up to $1-\mathrm{FN}$. So for $\mathrm{FN}<\tfrac12$, on the stretch where $m\ge\tfrac12$ (near convergence), $s^2\ge(1-\mathrm{FN})\,\mathrm{FN}$ and the push is at most $\Delta/\sqrt{\mathrm{FN}(1-\mathrm{FN})}$. The KL pull grows without bound in $\theta$, so $f$ eventually becomes negative. Since $f$ is continuous, the intermediate value theorem gives a finite $\theta^*$ with $f(\theta^*)=0$, that is $p^*<1$.

</details>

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

<details class="derive"><summary>Derivation: the push and the end point for a finite group</summary>

Start with clean reward ($R=a$), in the region where $p$ is close to 1 and $G(1-p)\ll1$. The group std is first taken as the population std (dividing by $G$); the difference for the sample std comes at the end.

**Step 1: only groups with mixed actions push.** From Section 2, $\nabla_\theta\log\pi_\theta(a)=a-p$. The update from one group is

$$
\frac1G\sum_iA_i\,(a_i-p)=\frac1G\sum_iA_i\,a_i-\frac pG\sum_iA_i=\frac1G\sum_{i:\,a_i=1}A_i ,
$$

where the last step uses that standardised advantages sum to zero: $\sum_iA_i=\big(\sum_iR_i-G\bar R\big)/\operatorname{std}=0$. If every sample in a group is correct, every $R_i=1$, the std is zero and the advantages are defined as zero (the implementation adds $10^{-4}$ to the denominator, and the numerator is zero), so the group does not push. More generally, when all actions in a group are the same, every sample has the same $\nabla_\theta\log\pi$ and the update is proportional to $\sum_iA_i=0$.

**Step 2: a group with exactly one wrong sample.** Such a group has $G-1$ samples with $R=1$ and one with $R=0$. Its mean and population std are

$$
\bar R=\frac{G-1}{G},\qquad
\operatorname{std}=\sqrt{\bar R(1-\bar R)}=\sqrt{\frac{G-1}{G}\cdot\frac1G}=\frac{\sqrt{G-1}}{G}.
$$

Write $A^{(1)}$ for the advantage of a correct sample and $A^{(0)}$ for the wrong one:

$$
A^{(1)}=\frac{1-\frac{G-1}{G}}{\sqrt{G-1}/G}=\frac{1/G}{\sqrt{G-1}/G}=\frac{1}{\sqrt{G-1}},\qquad
A^{(0)}=\frac{0-\frac{G-1}{G}}{\sqrt{G-1}/G}=-\frac{G-1}{\sqrt{G-1}}=-\sqrt{G-1}.
$$

Substituting into Step 1, summing over the $G-1$ samples with $a_i=1$:

$$
\frac1G\sum_{i:\,a_i=1}A_i=\frac1G\,(G-1)\cdot\frac{1}{\sqrt{G-1}}=\frac{\sqrt{G-1}}{G}\approx\frac{1}{\sqrt G}.
$$

The same comes out without the simplification of Step 1: the correct samples contribute $(G-1)\cdot\frac{1}{\sqrt{G-1}}\cdot(1-p)=\sqrt{G-1}\,(1-p)$, the wrong one contributes $(-\sqrt{G-1})\cdot(-p)=\sqrt{G-1}\,p$, the total is $\sqrt{G-1}$, and dividing by $G$ gives the same result. With $p$ close to 1, the push comes mostly from pushing away the one wrong sample.

**Step 3: average over groups.** A group contains exactly one wrong sample with probability $G(1-p)\,p^{G-1}\approx G(1-p)$ (using $p^{G-1}\approx1$). Two or more wrong samples have probability $O\big(G^2(1-p)^2\big)$, one order smaller, and are dropped. So the expected push is

$$
G(1-p)\cdot\frac{\sqrt{G-1}}{G}=\sqrt{G-1}\,(1-p)\approx\sqrt G\,(1-p).
$$

**Step 4: balance against the KL pull.** The KL pull from Section 4.2 is $\beta\,p(1-p)(\theta-\theta_{\text{ref}})\approx\beta(1-p)(\theta-\theta_{\text{ref}})$. Setting the two equal, the factor $(1-p)$ cancels:

$$
\sqrt{G-1}\,(1-p)=\beta(1-p)(\theta-\theta_{\text{ref}})\quad\Longrightarrow\quad\theta-\theta_{\text{ref}}=\frac{\sqrt{G-1}}{\beta}\approx\frac{\sqrt G}{\beta}.
$$

Compare $G\to\infty$: there, with FN = 0, the push $\Delta p(1-p)/s$ is about $\sqrt{1-\mathrm{FP}}\sqrt{1-p}$ (Section 4.2 derivation), while the KL pull is $(1-p)$ times $\theta-\theta_{\text{ref}}$, which grows only logarithmically, so the push always wins as $p\to1$. With finite $G$ the push drops to order $(1-p)$, the same order as the pull, so the end point is finite.

**Sample std.** The experiments and the table below use the sample std, which divides by $G-1$. It equals the population std times $\sqrt{G/(G-1)}$, here $1/\sqrt G$. Every advantage is therefore multiplied by $\sqrt{(G-1)/G}$, the push per group becomes $(G-1)/G^{3/2}$, and the end point becomes $\theta-\theta_{\text{ref}}\approx(G-1)/(\sqrt G\,\beta)$. With $G=16$, $\beta=0.5$ and $\theta_{\text{ref}}=\operatorname{logit}0.15\approx-1.73$, this gives $\theta\approx-1.73+15/(4\times0.5)=5.77$ and $p\approx0.997$, close to the 0.996 from exact enumeration in the table.

**With FP.** With FN = 0 and FP > 0, the one wrong sample is scored 1 with probability FP; then every $R$ in the group is 1 and there is no push. Only with probability $1-\mathrm{FP}$ is it scored 0 and gives the push above. So the expected push is multiplied by $1-\mathrm{FP}$ and the end point is about $\theta-\theta_{\text{ref}}\approx(1-\mathrm{FP})\sqrt{G-1}/\beta$, closer to the reference than with clean reward. This is where clean > FP-only in the table comes from. The approximation needs $G(1-p)\ll1$; with FP = 0.3 and $\beta=0.5$ the exact end point $p^*=0.946$ has $G(1-p)\approx0.9$, which is not small, so the table's exact enumeration is the number to use. With FN > 0 the large-group limit already gives a finite end point (Section 4.2), and finite $G$ only adds a small correction.

**The exact computation in the table.** Each sample's $(a,R)$ has four outcomes, $(1,1)$, $(1,0)$, $(0,1)$, $(0,0)$, with probabilities $p(1-\mathrm{FN})$, $p\,\mathrm{FN}$, $(1-p)\mathrm{FP}$, $(1-p)(1-\mathrm{FP})$. A group of 16 is determined by the counts of the four outcomes, which are multinomial. For each combination of counts, compute the group mean, the sample std, each sample's advantage and the group's update $\frac1G\sum_iA_i(a_i-p)$, then sum with the multinomial probabilities as weights to get the expected reward push. Subtract the KL pull $\beta\,p(1-p)(\theta-\theta_{\text{ref}})$, and starting from $\theta_{\text{ref}}$ find the first $\theta$ where the difference is zero; its $p$ is $p^*$. The $G=\infty$ columns use the formula of Section 4.2, again taking the first zero from $\theta_{\text{ref}}$.

</details>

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

**Setting.** The training data are samples $x_0$ from the old policy, plus random $t$, $\epsilon$ and the reward $r$. With unlimited capacity, $v(x_t,t)$ can take its value independently at each $(x_t,t)$, so minimising the total expected loss is the same as minimising the conditional expectation $\mathbb E[\ell(v)\mid x_t]$ at each fixed $(x_t,t)$. All expectations below are conditional on $x_t$ (and $t$), and the condition is dropped from the notation; given $x_t$, $v$ and $v_{\text{old}}$ are constant vectors, while $r$ and $u$ are random.

**Step 1: differentiate.** From $v^+=(1-\lambda)v_{\text{old}}+\lambda v$, $\partial v^+/\partial v=\lambda I$; from $v^-=(1+\lambda)v_{\text{old}}-\lambda v$, $\partial v^-/\partial v=-\lambda I$. With $\nabla_y\|y-u\|^2=2(y-u)$ and the chain rule:

$$
\frac{\partial\ell}{\partial v}=r\cdot2\lambda\,(v^+-u)+(1-r)\cdot2(-\lambda)\,(v^--u)=2\lambda\big[r\,(v^+-u)-(1-r)(v^--u)\big].
$$

**Step 2: first-order condition.** Take the conditional expectation, set it to zero, and divide by $2\lambda>0$:

$$
\mathbb E\big[r\,(v^+-u)\big]=\mathbb E\big[(1-r)(v^--u)\big].
$$

The Hessian of $\ell$ in $v$ is $2\lambda^2r\,I+2\lambda^2(1-r)\,I=2\lambda^2I$, which is positive definite, so this stationary point is the unique minimum.

**Step 3: expand both sides.** $v^\pm$ are constants and come out of the expectation, e.g. $\mathbb E[r\,v^+]=\bar r\,v^+$. Substituting the definitions of $v^\pm$:

$$
\bar r(1-\lambda)v_{\text{old}}+\bar r\lambda v-\mathbb E[ru]
=(1-\bar r)(1+\lambda)v_{\text{old}}-(1-\bar r)\lambda v-\mathbb E[(1-r)u].
$$

**Step 4: solve for $v$.** Move the terms with $v$ to the left and everything else to the right. On the left, $v$ has coefficient $\bar r\lambda+(1-\bar r)\lambda=\lambda$. On the right, $v_{\text{old}}$ has coefficient

$$
(1-\bar r)(1+\lambda)-\bar r(1-\lambda)=1+\lambda-\bar r-\bar r\lambda-\bar r+\bar r\lambda=1+\lambda-2\bar r ,
$$

and the terms with $u$ are $\mathbb E[ru]-\mathbb E[(1-r)u]=\mathbb E[(2r-1)u]$. So

$$
\lambda v=(1+\lambda-2\bar r)\,v_{\text{old}}+\mathbb E[(2r-1)u].
$$

**Step 5: split off the covariance and the fitting error.** By the definition of covariance, $\operatorname{Cov}(r,u)=\mathbb E[ru]-\bar r\,\mathbb E[u]$, so

$$
\mathbb E[(2r-1)u]=2\,\mathbb E[ru]-\mathbb E[u]=2\operatorname{Cov}(r,u)+2\bar r\,\mathbb E[u]-\mathbb E[u]=2\operatorname{Cov}(r,u)+(2\bar r-1)\,\mathbb E[u].
$$

Then substitute the definition of $\varepsilon$, $\mathbb E[u]=v_{\text{old}}+\varepsilon$:

$$
\mathbb E[(2r-1)u]=2\operatorname{Cov}(r,u)+(2\bar r-1)\,v_{\text{old}}+(2\bar r-1)\,\varepsilon .
$$

**Step 6: combine.** Substituting into Step 4, the total coefficient of $v_{\text{old}}$ is $(1+\lambda-2\bar r)+(2\bar r-1)=\lambda$:

$$
\lambda v=\lambda\,v_{\text{old}}+2\operatorname{Cov}(r,u)+(2\bar r-1)\,\varepsilon .
$$

Dividing both sides by $\lambda$ gives the boxed formula.

</details>

The optimum adds two terms to $v_{\text{old}}$: a covariance term and a self-consistency term.

### 5.3 The covariance term depends only on Δ, as in policy gradient

A covariance is unchanged when a constant is added to $r$ and scales linearly when $r$ is multiplied. Under noise that does not depend on the sample, $\mathbb E[r\mid x_0]=\mathrm{FP}+\Delta\cdot\mathbb 1[x_0\text{ correct}]$, and the flips themselves are independent of $u$, so

$$
\operatorname{Cov}(r,u\mid x_t)=\Delta\cdot\operatorname{Cov}\big(\mathbb 1[\text{correct}],u\mid x_t\big).
$$

<details class="derive"><summary>Derivation: the covariance under noise</summary>

Write $y(x_0)\in\{0,1\}$ for whether $x_0$ is correct.

**Step 1: given $x_t$, $u$ is a function of $x_0$.** Solve $x_t=(1-t)x_0+t\epsilon$ for $\epsilon=\big(x_t-(1-t)x_0\big)/t$ and substitute into $u=\epsilon-x_0$:

$$
u=\frac{x_t-(1-t)x_0}{t}-x_0=\frac{x_t-(1-t)x_0-t\,x_0}{t}=\frac{x_t-x_0}{t}.
$$

So given $x_t$ and $t$, the only randomness in $u$ comes from the posterior of $x_0$.

**Step 2: replace $r$ by its expectation given $x_0$.** The noise depends only on whether $x_0$ is correct, and the flips use independent random numbers, unrelated to $\epsilon$ and $t$, so $\mathbb E[r\mid x_0,x_t]=\mathbb E[r\mid x_0]=:g(x_0)$. By the tower property, first averaging over the flips given $(x_0,x_t)$:

$$
\mathbb E[ru\mid x_t]=\mathbb E\big[\,\mathbb E[r\mid x_0,x_t]\;u\;\big|\;x_t\big]=\mathbb E[g(x_0)\,u\mid x_t],\qquad
\mathbb E[r\mid x_t]=\mathbb E[g(x_0)\mid x_t].
$$

In the first equation $u$ can be moved outside the inner expectation because $u$ is fixed once $(x_0,x_t)$ is given (Step 1). Substituting both into $\operatorname{Cov}(r,u\mid x_t)=\mathbb E[ru\mid x_t]-\mathbb E[r\mid x_t]\,\mathbb E[u\mid x_t]$ gives $\operatorname{Cov}(r,u\mid x_t)=\operatorname{Cov}\big(g(x_0),u\mid x_t\big)$.

**Step 3: substitute $g$.** By Result 1, $g(x_0)=\mathrm{FP}+\Delta\,y(x_0)$. Covariance is linear in each argument, and the covariance of a constant with anything is zero:

$$
\operatorname{Cov}(\mathrm{FP}+\Delta\,y,\,u\mid x_t)=\operatorname{Cov}(\mathrm{FP},u\mid x_t)+\Delta\operatorname{Cov}(y,u\mid x_t)=0+\Delta\operatorname{Cov}(y,u\mid x_t),
$$

which is the formula in the text.

**Normalised reward.** In normalised NFT, $r$ is computed from the sample's own $R$ and the group statistics. In the large-group limit the group mean and std are constants (Step 1 of the Section 3 derivation), so $r=h(R)$ depends only on $R$. Since $R$ takes only the values 0 and 1, any function $h$ can be written $h(R)=h(0)+\big(h(1)-h(0)\big)R$, an affine function of $R$. Hence

$$
\operatorname{Cov}(r,u\mid x_t)=\big(h(1)-h(0)\big)\operatorname{Cov}(R,u\mid x_t)=\big(h(1)-h(0)\big)\,\Delta\operatorname{Cov}(y,u\mid x_t).
$$

The slope $h(1)-h(0)$ does not depend on $x$. Without clipping, $h(R)=\tfrac12+\tfrac12\cdot\tfrac{R-m}{2s}$ and the slope is $1/(4s)$, the same form as GRPO's $1/s$ (with clipping the slope takes a different value but is still a constant). So at the population level normalised NFT also depends on the noise only through $\Delta$ and the group std $s$, as GRPO does in Section 3.

</details>

<div class="key" id="r5">

DiffusionNFT's useful update is $\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)$. At the population level it behaves like policy gradient: $\Delta$ times the speed, FP/FN symmetric.

</div>

Together, the positive and negative branches cancel the constant FP the way a baseline does. The runs that did not collapse agree: normalised NFT ran at 0.78, 0.79 and 0.41 of the clean speed with FP only, FN only, and both, where $\Delta$ is 0.7, 0.7 and 0.4 (Section 7.3).

<div class="note">

**My original wrong prediction.** Before the experiments I looked only at the positive branch and treated one NFT step as moving to $\pi^+\propto\pi_{\text{old}}\cdot r$. With a binary reward, $\pi^+(a)\propto\pi_{\text{old}}(a)\,\mathbb E[R\mid a]$, so $\pi^+(1)/\pi^+(0)=\big(\pi_{\text{old}}(1)/\pi_{\text{old}}(0)\big)\cdot(1-\mathrm{FN})/\mathrm{FP}$ and the odds are multiplied by $(1-\mathrm{FN})/\mathrm{FP}$: a factor of 2 for FP = 0.5, FN = 0, and infinity for FP = 0, FN = 0.5. So I predicted that FP would hurt far more than FN (the "reward-weighted" panels of the two figures in Section 3). That model leaves out the negative branch, which is exactly what supplies the baseline.

</div>

### 5.4 The self-consistency term amplifies error when the mean reward is below ½

The second term multiplies the old model's fitting error $\varepsilon$ by $c=(2\bar r-1)/\lambda$. After the old model moves to $v^*$, the remaining error is

$$
\mathbb E[u\mid x_t]-v^*=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

Over repeated updates, the error is multiplied by $(1-c)$ each time:

* For $0<c<2$, that is $\tfrac12<\bar r<\tfrac12+\lambda$, $|1-c|<1$ and the error shrinks.
* For $c<0$, that is $\bar r<\tfrac12$, $|1-c|>1$ and the error grows.

<details class="derive"><summary>Derivation: the remaining error and the iteration</summary>

**Remaining error.** By the definition of $\varepsilon$, $\mathbb E[u\mid x_t]=v_{\text{old}}+\varepsilon$. Subtract the boxed $v^*$, writing $c=(2\bar r-1)/\lambda$:

$$
\mathbb E[u\mid x_t]-v^*=v_{\text{old}}+\varepsilon-v_{\text{old}}-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)-c\,\varepsilon=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

**Iteration.** To isolate how the error propagates, simplify: over a few updates the sample distribution stays roughly fixed, so $\mathbb E[u\mid x_t]$, $\bar r$ and the covariance term $C=\operatorname{Cov}(r,u\mid x_t)$ stay roughly fixed; after each update the old model is replaced by $v^*$. Writing $\varepsilon_k$ for the error before update $k$, the formula above gives the linear recursion

$$
\varepsilon_{k+1}=(1-c)\,\varepsilon_k-\tfrac{2}{\lambda}C .
$$

Unrolling it gives

$$
\varepsilon_k=(1-c)^k\,\varepsilon_0-\tfrac{2}{\lambda}C\sum_{j=0}^{k-1}(1-c)^j .
$$

The second term is the accumulated useful update. The first is the initial error, multiplied by $(1-c)$ each time; it goes to zero if and only if $|1-c|<1$, that is $0<c<2$.

**In terms of $\bar r$.** With $c=(2\bar r-1)/\lambda$ and $\lambda>0$:

* $c>0\iff\bar r>\tfrac12$, and $c<2\iff2\bar r-1<2\lambda\iff\bar r<\tfrac12+\lambda$. So $0<c<2\iff\tfrac12<\bar r<\tfrac12+\lambda$.
* $c<0\iff\bar r<\tfrac12$; then $1-c>1$ and the initial error grows like $(1-c)^k$.

Also, $\bar r\le1$ gives $c\le1/\lambda$. For $\lambda\ge\tfrac12$, $c>2$ cannot happen; for $\lambda<\tfrac12$, $\bar r>\tfrac12+\lambda$ also gives $1-c<-1$, and the error grows while flipping sign (Section 9).

**The old model in practice.** In the experiments the old model is an EMA that moves only 10% toward the trained model each iteration (Section 7.1), so the per-iteration factor is $1-0.1c$ rather than $1-c$: same direction, smaller size (Section 8.1). The recursion above is a linearisation at a fixed sample distribution. It says which way the error moves, not how large it ends up.

</details>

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

<details class="derive"><summary>Derivation: the mean rewards and unstable ranges in the table</summary>

With raw reward, $r=R$, and the fraction of samples scored 1 is $\mathbb E[R]=p(1-\mathrm{FN})+(1-p)\mathrm{FP}=\mathrm{FP}+\Delta p$ (the $m$ of the variance derivation in Section 2). The table uses this global mean as $\bar r$. Strictly, $\bar r=\mathbb E[r\mid x_t]$ varies with $x_t$: as $t\to1$, $x_t$ is nearly pure noise and carries no information about $x_0$, so $\bar r$ tends to the global mean; at small $t$, $\bar r$ is close to a single sample's $\mathbb E[r\mid x_0]$, which is $\mathrm{FP}+\Delta$ (correct sample) or $\mathrm{FP}$ (wrong sample). By the tower property the global mean is the average of $\bar r$ over $x_t$, so a global mean below ½ means at least part of the $x_t$ are in the unstable range.

Solving $\bar r<\tfrac12$ row by row:

* Clean: $\bar r=p<\tfrac12$.
* FP = 0.3 ($\Delta=0.7$): $0.3+0.7p<0.5\iff p<0.2/0.7\approx0.29$.
* FN = 0.3 ($\Delta=0.7$): $0.7p<0.5\iff p<0.5/0.7\approx0.71$.
* FP = FN = 0.3 ($\Delta=0.4$): $0.3+0.4p<0.5\iff p<0.2/0.4=0.5$.
* Group-centred ($r=R-\bar R+\tfrac12$): each group has $\frac1G\sum_ir_i=\bar R-\bar R+\tfrac12=\tfrac12$. The normalised reward without clipping also has $\sum_iA_i=0$, so its mean is exactly ½; the small bias from clipping is in Section 5.5.

</details>

FN lowers the ceiling on $\bar r$: with FN = 0.3 the model must pass $p=0.71$ to leave the unstable range, while with FP = 0.3 it only needs to pass 0.29.

### 5.5 Relation to the DiffusionNFT paper

[DiffusionNFT's Theorem 3.2](https://arxiv.org/abs/2509.16117) states that with unlimited data and model capacity, the optimum is $v^*=v_{\text{old}}+\tfrac{2}{\beta}\,\alpha(x_t)\,(v^+_{\text{pos}}-v_{\text{old}})$, where $\alpha(x_t)=\bar r$ and $v^+_{\text{pos}}$ is the velocity of the reward-weighted distribution $\pi^+$. The proof takes $v_{\text{old}}$ to be the exact velocity of the old policy's samples, that is $\varepsilon=0$. Under that assumption, $\bar r\,(v^+_{\text{pos}}-\mathbb E[u\mid x_t])=\operatorname{Cov}(r,u\mid x_t)$ and the two results agree. The formula above only adds the $\varepsilon$ term, which appears once the perfect-fit assumption is dropped. In practice $v_{\text{old}}$ is an EMA of a finite network sampled with a coarse sampler, so the assumption never holds exactly.

<details class="derive"><summary>Derivation: the two results agree under a perfect fit</summary>

**Step 1: the velocity of $\pi^+$ at $x_t$.** Write $g(x_0)=\mathbb E[r\mid x_0]$ and $\pi^+(x_0)=\pi_{\text{old}}(x_0)\,g(x_0)/Z$ with normalising constant $Z$. Both distributions use the same noising process $q(x_t\mid x_0)$. By Bayes' rule, the posterior of $x_0$ under $\pi^+$ is

$$
p^+(x_0\mid x_t)=\frac{\pi^+(x_0)\,q(x_t\mid x_0)}{\int\pi^+(x_0')\,q(x_t\mid x_0')\,dx_0'}
=\frac{\pi_{\text{old}}(x_0)\,q(x_t\mid x_0)\,g(x_0)}{\int\pi_{\text{old}}(x_0')\,q(x_t\mid x_0')\,g(x_0')\,dx_0'}
=p_{\text{old}}(x_0\mid x_t)\,\frac{g(x_0)}{\mathbb E[g(x_0)\mid x_t]} .
$$

The second equality cancels $Z$; the third writes the numerator as $p_{\text{old}}(x_0\mid x_t)\,p_{\text{old}}(x_t)\,g(x_0)$ and the denominator as $p_{\text{old}}(x_t)\,\mathbb E[g(x_0)\mid x_t]$, then cancels $p_{\text{old}}(x_t)$. The flow-matching velocity is the conditional expectation of $u$ given $x_t$, so

$$
v^+_{\text{pos}}=\mathbb E_{p^+}[u\mid x_t]=\frac{\mathbb E[g(x_0)\,u\mid x_t]}{\mathbb E[g(x_0)\mid x_t]}=\frac{\mathbb E[ru\mid x_t]}{\bar r},
$$

where the last step uses the two equations of Step 2 in the Section 5.3 derivation.

**Step 2: relation to the covariance.** Multiply by $\bar r$ and subtract $\bar r\,\mathbb E[u\mid x_t]$:

$$
\bar r\big(v^+_{\text{pos}}-\mathbb E[u\mid x_t]\big)=\mathbb E[ru\mid x_t]-\bar r\,\mathbb E[u\mid x_t]=\operatorname{Cov}(r,u\mid x_t).
$$

**Step 3: substitute into Theorem 3.2.** With $\varepsilon=0$, $\mathbb E[u\mid x_t]=v_{\text{old}}$, and the paper's $\beta$ is this article's $\lambda$, so the update term of Theorem 3.2 is

$$
\frac{2}{\lambda}\,\bar r\,\big(v^+_{\text{pos}}-v_{\text{old}}\big)=\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t),
$$

the same as the boxed formula without the $\varepsilon$ term.

</details>

<details class="derive"><summary>Aside: the coefficient in the paper's Eq. 3</summary>

The paper's Eq. 3 writes the target as $v_{\text{old}}+\tfrac1\beta\Delta$. Differentiating the loss (Step 6 of the Section 5.2 derivation) gives the coefficient $2/\beta$ ($2/\lambda$ in this article's notation), consistent with Theorem 3.2, so the $1/\beta$ looks like a typo. It does not affect anything here.

</details>

The paper uses a group-normalised reward $r=\tfrac12+\tfrac12\operatorname{clip}\!\big((r^{\text{raw}}-\text{mean})/Z,-1,1\big)$, motivated by visual rewards being continuous scores and by GRPO practice. The $\varepsilon$ term gives another reason: subtracting the group mean pins $\bar r$ near ½, which switches the self-consistency term off.

An untested consequence: when a group has very few positives, the clip breaks the centring. With $G=16$ and a binary reward normalised by the group std, one positive gives $\bar r\approx0.47$, two give 0.48, and three give 0.50. At $\lambda=1$ that is $c\approx-0.05$, a mild amplification, and it happens exactly when the policy is still bad. None of the normalised runs here show it, but sparser rewards, larger groups or smaller $\lambda$ would push in that direction.

<details class="derive"><summary>Derivation: the mean reward with sparse positives</summary>

As implemented in Section 7.1, $r=\tfrac12+\tfrac12\operatorname{clip}(A/2,-1,1)$ with $A=(R-\bar R)/\operatorname{std}$, where std is the sample std dividing by $G-1$ (the PyTorch default). Suppose $k$ of the $G$ samples in a group have $R=1$, and write $f=k/G$.

**Without clipping the mean reward is exactly ½.** $\sum_iA_i=0$, so $\frac1G\sum_ir_i=\tfrac12+\tfrac14\cdot\frac1G\sum_iA_i=\tfrac12$.

**Clipping cuts only the positive side.** The sample std is $\operatorname{std}=\sqrt{\tfrac{G}{G-1}f(1-f)}$. A positive sample has $A/2=(1-f)/(2\operatorname{std})$, a negative one $A/2=-f/(2\operatorname{std})$. For small $f$ the former exceeds 1 and is clipped to 1; the latter has absolute value below 1 and is untouched. The mean reward becomes

$$
\bar r=\tfrac12+\tfrac12\Big[f\cdot1+(1-f)\Big(-\frac{f}{2\operatorname{std}}\Big)\Big]=\tfrac12+\tfrac12\Big[f-\frac{f(1-f)}{2\operatorname{std}}\Big].
$$

The positive advantages exactly balanced the negative ones; once part of them is cut off, the negative side dominates and $\bar r$ falls below ½.

**Numbers for $G=16$.**

<div class="table-scroll" role="region" aria-label="Sparse positives" tabindex="0">

| $k$ | $f$ | std | positive $A/2$ (before clip) | $r$ of a negative | $\bar r$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0625 | 0.250 | 1.88 | 0.438 | 0.473 |
| 2 | 0.125 | 0.342 | 1.28 | 0.409 | 0.482 |
| 3 | 0.1875 | 0.403 | 1.01 | 0.384 | 0.499 |

</div>

For example, $k=1$: $\operatorname{std}=\sqrt{\tfrac{16}{15}\times0.0625\times0.9375}=0.25$, a negative sample has $A/2=-0.0625/0.5=-0.125$ and $r=0.5-0.0625=0.4375$, the positive one has $r=1$, and $\bar r=(1+15\times0.4375)/16\approx0.473$. At $\lambda=1$, $c=2\bar r-1\approx-0.055$, the $-0.05$ in the text. With the population std (dividing by $G$) one gets $\bar r\approx0.471$ and $c\approx-0.06$; the difference does not change the conclusion.

**Size and source of the bias.** A group with no positives ($k=0$) has zero std, all advantages zero and every $r=\tfrac12$, so no bias. The condition for clipping the positive side, $(1-f)/(2\operatorname{std})>1$, simplifies with the population std to $\sqrt{(1-f)/f}>2$, that is $f<0.2$; so the bias comes only from groups whose share of positives is below 20% but not zero. With the population std, $\bar r-\tfrac12=\tfrac12\big[f-\tfrac12\sqrt{f(1-f)}\big]$, which is most negative near $f\approx0.05$, at about $-0.03$, so this mechanism gives $|c|$ of at most about $0.06/\lambda$. As the pass rate falls from moderate to around $1/G$, groups with 1 to 3 positives become more common; at the same low pass rate, larger groups have fewer all-negative groups. Both put more groups in the biased range. A smaller $\lambda$ turns the same bias into a larger $|c|$.

</details>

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

<details class="derive"><summary>Derivation: end points with many classes</summary>

**The policy gradient.** Use the softmax parametrisation $\pi(c)=e^{\theta_c}/\sum_je^{\theta_j}$ and the objective $J=\sum_c\pi(c)\,q_c$ (for the reason in Step 1 of the Section 2 derivation). The softmax derivative is $\partial\pi(c)/\partial\theta_k=\pi(c)\big(\mathbb 1[c=k]-\pi(k)\big)$, so

$$
\frac{\partial J}{\partial\theta_k}=\sum_cq_c\,\pi(c)\big(\mathbb 1[c=k]-\pi(k)\big)=\pi(k)\,q_k-\pi(k)\sum_c\pi(c)\,q_c=\pi(k)\,(q_k-J).
$$

With two classes and $\theta_0=0$ fixed, $J=pq_1+(1-p)q_0$ and $q_1-J=(1-p)(q_1-q_0)$, so $\partial J/\partial\theta_1=p(1-p)(q_1-q_0)=\Delta\,p(1-p)$, which is Section 2 again.

**The end point is the class with the largest $q$.** Gradient ascent $\dot\theta_k=\eta\,\pi(k)(q_k-J)$ has three properties.

1. $J$ never decreases: $\dot J=\sum_k\frac{\partial J}{\partial\theta_k}\dot\theta_k=\eta\sum_k\big(\frac{\partial J}{\partial\theta_k}\big)^2\ge0$.
2. For finite $\theta$ every $\pi(k)>0$, so a zero gradient needs every $q_k=J$, which is impossible unless all classes have the same $q$. So the limits of the dynamics lie at $\theta\to\infty$: the policy concentrates on some set $S$ of classes that all share one value $q_S$.
3. Such a limit is stable only if $S$ consists of classes with the largest $q$. Suppose $q_S<q_{\max}$, the best class $c^*$ has a small probability $\delta$, and the rest of the probability is on $S$. Then $J=(1-\delta)q_S+\delta q_{\max}$, so $q_S-J=-\delta(q_{\max}-q_S)$ and $q_{\max}-J=(1-\delta)(q_{\max}-q_S)$. For any $j\in S$,

$$
\frac{d}{dt}\log\frac{\pi(c^*)}{\pi(j)}=\dot\theta_{c^*}-\dot\theta_j=\eta\big[\delta\,(q_{\max}-J)-\pi(j)\,(q_S-J)\big]=\eta\,\delta\,(q_{\max}-q_S)\big[(1-\delta)+\pi(j)\big]>0 .
$$

The ratio of $c^*$ to every class in $S$ grows, so probability leaves $S$ and the limit is unstable.

So the only stable end point puts all probability on $\arg\max_cq_c$. That exact-gradient ascent from any interior starting point does converge there is proved in Mei et al. (2020) on the global convergence of softmax policy gradient.

**The KL optimum.** Steps 1 and 2 of the Section 4.1 derivation never used that there are two actions, so they hold word for word for $K$ classes: $\pi^*(c)=\pi_{\text{ref}}(c)\,e^{q_c/\beta}\big/\sum_b\pi_{\text{ref}}(b)\,e^{q_b/\beta}$. The log ratio of any two classes is

$$
\log\frac{\pi^*(c)}{\pi^*(c')}=\log\frac{\pi_{\text{ref}}(c)}{\pi_{\text{ref}}(c')}+\frac{q_c-q_{c'}}{\beta}.
$$

**The 3-versus-8 example.** Here $q_3=1-\mathrm{FN}$, $q_8=\rho$, and $q=0$ for the other digits.

* Without KL: the end point is the class with the largest $q$. That is 3 when $\rho<1-\mathrm{FN}$ and 8 when $\rho>1-\mathrm{FN}$. With FN = 0.2 and $\rho=0.9$, $q_8=0.9>q_3=0.8$.
* With KL: for any other wrong digit $k$, $\log\frac{\pi^*(8)}{\pi^*(k)}=\log\frac{\pi_{\text{ref}}(8)}{\pi_{\text{ref}}(k)}+\frac{\rho}{\beta}$, so the probability ratio of 8 to $k$ is $e^{\rho/\beta}$ times its value under the reference policy. This is what "8s keep more probability mass than any other wrong digit" means.

</details>

<div class="key" id="r7">

When the reward model ranks a wrong class above the correct one ($q_{\text{wrong}}>q_{\text{correct}}$), the policy converges to that wrong class.

</div>

**Sample-dependent errors.** For a generative model the "action" is an image, and the error rate is a function $\mathrm{FP}(x)$ rather than a constant. Then $\mathbb E[R\mid x]$ is no longer an affine function of the true reward, and its maximiser can differ: among wrong images, the policy can move toward the ones the reward model misjudges most. This is reward hacking. All the earlier results assume the noise is independent of $x$ given correctness, so none of them rule it out.

<details class="derive"><summary>Derivation: the expected reward with sample-dependent errors</summary>

Repeat the computation of Section 1 for a single sample $x$, replacing the constants FP and FN by $\mathrm{FP}(x)$ and $\mathrm{FN}(x)$:

* $x$ wrong: $\mathbb E[R\mid x]=P(R=1\mid x)=\mathrm{FP}(x)$;
* $x$ correct: $\mathbb E[R\mid x]=1-\mathrm{FN}(x)$.

Together, $\mathbb E[R\mid x]=\mathrm{FP}(x)+\big(1-\mathrm{FP}(x)-\mathrm{FN}(x)\big)\,r(x)$. Both the intercept and the slope vary with $x$, so this is no longer an affine function of $r(x)$, and a constant baseline can only remove a constant, not the $x$-dependent intercept $\mathrm{FP}(x)$. Among wrong images, all differences in expected reward come from $\mathrm{FP}(x)$, so policy gradient moves probability from wrong images with small $\mathrm{FP}(x)$ to wrong images with large $\mathrm{FP}(x)$. If some wrong image has $\mathrm{FP}(x)$ above $1-\mathrm{FN}(x')$ for some correct images $x'$, the maximiser of the expected reward can even be a wrong image.

</details>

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

**Model.** For one coordinate, write the stochastic gradient as $g=\Delta\,\bar g+\xi$: $\bar g$ is the expected gradient under clean reward, noise multiplies the expected gradient by $\Delta$ (Result 2), and $\xi$ is a zero-mean random part with variance $\sigma^2$. Assume $\sigma^2$ is about the same with and without reward noise. The reason is that Flow-GRPO and normalised NFT both standardise rewards within a group: as long as the group std is non-zero, each group's advantages have the fixed sum of squares $\sum_iA_i^2=\sum_i(R_i-\bar R)^2/\operatorname{std}^2=G-1$, independent of the reward noise, so the size of the random part of the gradient barely changes.

**Adam's step.** Adam keeps an exponential moving average $m$ of the gradient and $v$ of its square (per coordinate). With decay rates close to 1 (the defaults are 0.9 and 0.999), they approximate expectations:

$$
m\approx\mathbb E[g]=\Delta\,\bar g,\qquad v\approx\mathbb E[g^2]=(\mathbb E[g])^2+\operatorname{Var}(g)=\Delta^2\bar g^2+\sigma^2 .
$$

Ignoring the learning rate, the step is

$$
\frac{m}{\sqrt v}\approx\frac{\Delta\,\bar g}{\sqrt{\Delta^2\bar g^2+\sigma^2}} ,
$$

and with clean reward ($\Delta=1$) it is $\bar g/\sqrt{\bar g^2+\sigma^2}$. The relative speed is the ratio:

$$
\kappa=\frac{\Delta\,\bar g\big/\sqrt{\Delta^2\bar g^2+\sigma^2}}{\bar g\big/\sqrt{\bar g^2+\sigma^2}}=\Delta\sqrt{\frac{\bar g^2+\sigma^2}{\Delta^2\bar g^2+\sigma^2}} .
$$

**Two extremes.**

* Little noise ($\sigma\ll\Delta|\bar g|$): the square root is about $\bar g^2/(\Delta^2\bar g^2)=1/\Delta^2$, so $\kappa\approx1$. The step is about $\operatorname{sign}(\bar g)$, independent of $\Delta$: no slowdown.
* A lot of noise ($\sigma\gg|\bar g|$): the square root is about $\sigma^2/\sigma^2=1$, so $\kappa\approx\Delta$. The step is about $\Delta\bar g/\sigma$, proportional to $\Delta$ as with SGD.

**In general.** For $0<\Delta\le1$, $\kappa^2=\Delta^2(\bar g^2+\sigma^2)/(\Delta^2\bar g^2+\sigma^2)$, and

* $\kappa^2\le1\iff\Delta^2\bar g^2+\Delta^2\sigma^2\le\Delta^2\bar g^2+\sigma^2\iff\Delta^2\le1$, which holds;
* $\kappa^2\ge\Delta^2\iff\bar g^2+\sigma^2\ge\Delta^2\bar g^2+\sigma^2\iff\Delta^2\le1$, which also holds.

So $\Delta\le\kappa\le1$: under Adam the relative speed lies between the SGD prediction $\Delta$ and 1, and the slowdown is smaller than $\Delta$. When the gradient norm often exceeds the threshold, gradient clipping replaces the update by $g/\|g\|$, which also divides out the overall scale of the gradient, with a similar effect.

**The end point is unaffected.** $m/\sqrt v=0$ if and only if $m=0$, that is, the expected gradient is zero, the same fixed point as SGD. With KL the expected gradient includes the KL term and the argument is unchanged. So with or without KL, Adam changes how fast the end point is reached, not where it is.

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

<details class="derive"><summary>Derivation: the per-iteration amplification under an EMA</summary>

The recursion of Section 5.4 assumes the old model is replaced by $v^*$ after each update. In the experiments the old model is updated as $v_{\text{old}}\leftarrow0.9\,v_{\text{old}}+0.1\,v$. If the trained model reaches $v^*$ within one iteration, the old model's error becomes

$$
\varepsilon_{k+1}=0.9\,\varepsilon_k+0.1\Big[(1-c)\,\varepsilon_k-\tfrac{2}{\lambda}C\Big]=(1-0.1c)\,\varepsilon_k-\tfrac{0.2}{\lambda}C ,
$$

so the per-iteration amplification factor is $1-0.1c$. For small $|c|$, the Taylor expansion $\log(1+x)\approx x$ gives $\log(1-0.1c)\approx-0.1c$ and $0.1\log(1-c)\approx-0.1c$, which agree to first order, so each term is taken as $0.1\log|1-c|$. For example, at $\bar r=0.42$ and $\lambda=1$, $c=-0.16$: $\log1.016\approx0.0159$ and $0.1\log1.16\approx0.0148$. The index uses the second form only for simplicity; the two differ by higher-order terms.

</details>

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
* **How fast the collapse happens.** I predicted FN = 0.45 would collapse earlier because $\bar r$ stays below ½ longer, but the onset matched FN = 0.3. The index measures how long the unstable range lasts, not how fast the error grows inside it; FN = 0.45 has a lower $\bar r$ yet the same onset, so the growth rate depends on more than $\bar r$.
* **The index when $\lambda\neq1$.** Then the stable condition is $0<c<2$, and the index should count both $c<0$ and $c>2$. Computed this way it orders the onsets correctly (the iteration where the index passes 5: 20 for $\lambda$ = 0.1, 40 for 0.3, 100–110 for 1), but it does not predict severity: one $\lambda$ = 0.3 seed reached 10 and stayed healthy. It is a warning sign, not a threshold.
* **The role of Adam** (Section 7.3) and **mild amplification of the normalised reward under sparse positives** (Section 5.5) have not been tested experimentally.
