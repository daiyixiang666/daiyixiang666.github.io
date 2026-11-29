---
title: "当奖励模型说谎时"
description: "假阳性、假阴性，以及它们对 GRPO、Flow-GRPO 和 DiffusionNFT 的影响：从双动作 bandit 到手写数字生成。"
---

RL 微调用的奖励模型总会出错：验证器放过错误的证明，分类器把 5 认成 3，偏好模型给正确答案打零分。问题是，这些错误会不会让训练收敛到错误的地方。

答案取决于两件事：奖励模型犯的是哪类错误，以及用这个奖励的是哪种算法。本文先在一个只有两个动作的玩具模型上把问题算清楚，再逐步加入 KL 正则、GRPO 的组归一化、DiffusionNFT 的正负分支损失、多类别和依赖样本的错误。最后用 MNIST 上的 78 组 flow 模型实验检验这些结论，再用 42 组后续实验检验实验后修正的理论。

文中带框的是主要结论，按编号排列；推导默认折叠，点开可看。

<div class="note">

**先说结论**

1. 与样本无关的噪声只通过信号差 $\Delta=1-\mathrm{FP}-\mathrm{FN}$ 起作用（[结论 1](#r1)）。
2. 不加 KL 时，策略梯度的终点不变，速度乘以 $\Delta$（[结论 2](#r2)）。
3. 加 KL 后终点向参考策略移动，等价于 KL 系数变成 $\beta/\Delta$（[结论 3](#r3)）；GRPO 的组归一化让 FN 比 FP 更能拉住策略（[结论 4](#r4)）。
4. DiffusionNFT 的最优解由一个协方差项决定，在总体层面上和策略梯度一样只看 $\Delta$（[结论 5](#r5)）；但它还有一个自洽项，平均奖励低于 ½ 时会放大模型自身误差，这解释了原始奖励 NFT 在 FN 下崩成空白图像（[结论 6](#r6)）。
5. 奖励模型把某个错误类别排在正确类别前面时，所有算法都会跟过去（[结论 7](#r7)）。

</div>

## 1. 设定：一个会出错的奖励

策略只有两个输出：$a=1$（正确）和 $a=0$（错误）。记 $p=\pi_\theta(a=1)=\sigma(\theta)$，其中 $\theta$ 是 logit。真实奖励为 $r(a)=\mathbb 1[a=1]$，但我们只能看到一个带噪的二值奖励 $R$：

$$
P(R=1\mid a=0)=\mathrm{FP},\qquad P(R=0\mid a=1)=\mathrm{FN}.
$$

**假阳性**（FP）是给错误答案打 1，**假阴性**（FN）是给正确答案打 0。这里假设出错的概率只取决于答案对不对，与样本的其他细节无关。第 6 节会去掉这个假设。

在这个设定下，带噪奖励的期望是

$$
\mathbb E[R\mid a]=\mathrm{FP}+\underbrace{(1-\mathrm{FP}-\mathrm{FN})}_{\Delta}\,r(a).
$$

<details class="derive"><summary>推导</summary>

$a=0$ 时 $R=1$ 的概率是 FP，所以 $\mathbb E[R\mid a=0]=\mathrm{FP}$。$a=1$ 时 $R=1$ 的概率是 $1-\mathrm{FN}$，所以 $\mathbb E[R\mid a=1]=1-\mathrm{FN}=\mathrm{FP}+(1-\mathrm{FP}-\mathrm{FN})$。两式合起来就是上面的形式，因为 $r(0)=0$，$r(1)=1$。

</details>

<div class="key" id="r1">

带噪奖励是真实奖励的仿射函数：截距为 FP，斜率为**信号差** $\Delta=1-\mathrm{FP}-\mathrm{FN}$。截距对学习没有作用（基线会把它减掉），所以噪声对学习方向的影响只通过 $\Delta$。

</div>

<div class="widget" data-widget="rnaffine">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-affine-mobile.svg" /><img src="/figures/rn-affine.svg" alt="错误答案与正确答案的期望观测奖励。干净奖励从 0 到 1。FP=0.3 把左端抬高到 0.3，FN=0.3 把右端压低到 0.7，两者同时存在时为 0.3 到 0.7。当 FP=FN=0.6 时，直线向下倾斜。" width="1000" height="560" /></picture>
<figcaption>只要 Δ &gt; 0，噪声就不会改变两个动作的排序，只会压缩它们之间的差距。当 FP + FN &gt; 1 时，差距变号。</figcaption>
</figure>
</div>

按 $\Delta$ 的符号分三种情形：

<div class="table-scroll" role="region" aria-label="三种情形" tabindex="0">

| 条件 | 奖励模型偏好什么 |
| :--- | :--- |
| $\mathrm{FP}+\mathrm{FN}<1$（$\Delta>0$） | 正确答案，但差距缩小为 $\Delta$ |
| $\mathrm{FP}+\mathrm{FN}=1$（$\Delta=0$） | 没有偏好：$R$ 与 $a$ 独立 |
| $\mathrm{FP}+\mathrm{FN}>1$（$\Delta<0$） | 错误答案 |

</div>

所以一个 FP 和 FN 都是 40% 的奖励模型虽然很差，仍然指向正确方向。

**FP/FN 对称。** 后文反复用到这个说法。如果一个算法对噪声的反应只通过 $\Delta$，那么 FP 和 FN 可以互换：$(\mathrm{FP},\mathrm{FN})=(0.3,0)$ 和 $(0,0.3)$ 的 $\Delta$ 都是 0.7，训练行为完全相同。我们把这种性质称为 FP/FN 对称。下面会看到，普通策略梯度和 KL 正则满足它，GRPO 的组内标准差和原始奖励 NFT 的自洽项会打破它。

## 2. 策略梯度：终点不变，速度乘以 Δ

不加正则时，目标是 $J(\theta)=\mathbb E_{a\sim\pi_\theta}[R]$。由结论 1，

$$
J_{\text{noisy}}(\theta)=\mathrm{FP}+\Delta\,J_{\text{true}}(\theta),
\qquad
\nabla_\theta J_{\text{noisy}}=\Delta\,\nabla_\theta J_{\text{true}}.
$$

在双动作模型里，以学习率 $\eta$ 做梯度上升，logit 的期望动力学是

$$
\dot\theta=\eta\,\Delta\,p(1-p).
$$

<details class="derive"><summary>推导：logit 的动力学</summary>

$J_{\text{true}}(\theta)=P(a=1)=p=\sigma(\theta)$，而 $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))=p(1-p)$，所以 $\nabla_\theta J_{\text{noisy}}=\Delta\,p(1-p)$。

也可以从 REINFORCE 估计量直接算。$\nabla_\theta\log\pi(1)=1-p$，$\nabla_\theta\log\pi(0)=-p$，于是

$$
\mathbb E\big[R\,\nabla_\theta\log\pi(a)\big]
=p\,(1-\mathrm{FN})(1-p)+(1-p)\,\mathrm{FP}\,(-p)
=\Delta\,p(1-p).
$$

减去任意常数基线 $b$ 不改变期望，因为 $\mathbb E[\nabla_\theta\log\pi(a)]=0$。

</details>

<div class="key" id="r2">

不加 KL 时，只要 $\Delta>0$，策略梯度在带噪奖励下的终点仍是 $p=1$；期望更新是干净更新乘以 $\Delta$，相当于学习率乘以 $\Delta$。期望更新满足 FP/FN 对称：FP 30% 和 FN 30% 代价相同。

</div>

噪声还会让梯度估计更嘈杂。$R$ 是参数为 $m=\mathrm{FP}+\Delta p$ 的伯努利变量，方差为 $m(1-m)$。干净奖励的方差是 $p(1-p)$，策略变好时趋于零；带噪奖励在 $p=1$ 时仍有 $\mathrm{FN}(1-\mathrm{FN})$。

## 3. GRPO：除以组内标准差

GRPO 不直接用 $R$。对一组 $G$ 个样本，它用标准化后的优势

$$
A_i=\frac{R_i-\operatorname{mean}(R_{1:G})}{\operatorname{std}(R_{1:G})}.
$$

组足够大时，组均值趋于 $m$，组标准差趋于 $s=\sqrt{m(1-m)}$，期望动力学变为

$$
\dot\theta=\eta\,\frac{\Delta}{s(p)}\,p(1-p),\qquad s(p)=\sqrt{m(1-m)},\; m=\mathrm{FP}+\Delta p.
$$

<details class="derive"><summary>推导：大组极限</summary>

$G\to\infty$ 时 $A_i\to(R_i-m)/s$。$m$ 是常数基线，$1/s$ 是常数缩放，所以期望梯度就是第 2 节的结果除以 $s$：

$$
\mathbb E\big[A\,\nabla_\theta\log\pi(a)\big]=\frac{1}{s}\,\mathbb E\big[(R-m)\,\nabla_\theta\log\pi(a)\big]=\frac{\Delta\,p(1-p)}{s}.
$$

有限 $G$ 的情形见第 4.3 节。

</details>

噪声把奖励差距压缩为 $\Delta$，除以 $s$ 又把它放大回来一部分。但 $s$ 衡量的是 $R$ 的总离散程度，包括噪声本身，所以抵消不完全。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-curves-mobile.svg" /><img src="/figures/rn-curves.svg" alt="三种更新规则下，P(correct) 从 0.1 出发的模拟学习曲线，分别对应干净奖励、FP=0.3、FN=0.3 以及两者同时存在。所有运行都收敛到 1。在每个子图中，FP=FN=0.3 的曲线都最慢。在奖励加权规则下，FP=0.3 明显慢于 FN=0.3。" width="1300" height="400" loading="lazy" /></picture>
<figcaption>双动作模型的 Monte Carlo 模拟：在 logit 上做 SGD，学习率 0.08，G = 8，64 次运行，从 p = 0.1 出发。左：组均值基线。中：GRPO。右：向 π<sub>old</sub>·r 的奖励加权回归，这是我最初对 DiffusionNFT 的（错误）建模，见第 5.3 节。</figcaption>
</figure>

<div class="widget" data-widget="rncurves"></div>

下图右侧子图是 GRPO 在 FP、FN 网格上到达 $p=0.95$ 所需的步数。等高线沿反对角线分布，说明起主要作用的是 FP + FN，也就是 $\Delta$。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-heat-mobile.svg" /><img src="/figures/rn-heat.svg" alt="FP 和 FN 从 0 到 0.45 的三张热力图。信号差沿反对角线递减。几率因子 log((1-FN)/FP) 主要取决于 FP。模拟 GRPO 达到 0.95 所需的步数沿反对角线增长，与信号差一致。" width="1400" height="420" loading="lazy" /></picture>
<figcaption>左：信号差 Δ，决定策略梯度的速度。中：奖励加权回归的对数几率因子（第 5.3 节说明它不适用于 NFT）。右：模拟的 GRPO，代价随 Δ 变化。</figcaption>
</figure>

## 4. 加入 KL：终点开始移动

不加正则时终点总是 $p=1$，噪声只影响速度。加入相对参考策略 $\pi_{\text{ref}}$ 的 KL 惩罚后，终点会移动。

### 4.1 原始奖励：等价于更大的 KL 系数

目标 $\mathbb E_\pi[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$ 的最优解是

$$
\pi^*(a)\propto\pi_{\text{ref}}(a)\exp\!\big(\mathbb E[R\mid a]/\beta\big)
\;\Longrightarrow\;
\operatorname{logit}p^*=\operatorname{logit}p_{\text{ref}}+\frac{\Delta}{\beta}.
$$

<details class="derive"><summary>推导</summary>

记 $q_a=\mathbb E[R\mid a]$。在 $\sum_a\pi(a)=1$ 的约束下最大化 $\sum_a\pi(a)q_a-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}$，对 $\pi(a)$ 求导并令其为零，得到 $q_a-\beta\big(\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}+1\big)-\mu=0$，即 $\pi(a)\propto\pi_{\text{ref}}(a)e^{q_a/\beta}$。两个动作的对数几率之差为 $(q_1-q_0)/\beta=\Delta/\beta$。

</details>

<div class="key" id="r3">

加入 KL 后，与样本无关的噪声等价于把 KL 系数从 $\beta$ 换成 $\beta_{\text{eff}}=\beta/\Delta$：终点向参考策略移动。它仍只依赖 $\Delta$，所以对原始奖励仍然 FP/FN 对称。

</div>

### 4.2 GRPO 的组归一化打破对称

GRPO 加 KL 后，logit 的期望动力学为

$$
\dot\theta=p(1-p)\Big[\frac{\Delta}{s(p)}-\beta(\theta-\theta_{\text{ref}})\Big].
$$

<details class="derive"><summary>推导：KL 项的梯度</summary>

对伯努利策略，$\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=p\log\frac{p}{p_{\text{ref}}}+(1-p)\log\frac{1-p}{1-p_{\text{ref}}}$。对 $p$ 求导得 $\operatorname{logit}p-\operatorname{logit}p_{\text{ref}}=\theta-\theta_{\text{ref}}$，再乘 $dp/d\theta=p(1-p)$。奖励项用第 3 节的结果。

</details>

奖励推力 $\Delta/s(p)$ 中的 $s(p)$ 打破了对称。FP 和 FN 互换时 $\Delta$ 不变，但 $s$ 在 $p\to1$ 附近的行为不同：

* $\mathrm{FN}=0$ 时，$p\to1$ 意味着 $m\to1$，$s\to0$。奖励推力 $\Delta/s$ 无界增长，最终压过线性增长的 KL 拉力。当 $\beta$ 低于某个临界值时，策略饱和到 $p=1$，和没有 KL 一样。干净奖励也是如此。
* $\mathrm{FN}>0$ 时，接近收敛处 $s\ge\sqrt{\mathrm{FN}(1-\mathrm{FN})}$，推力有界，KL 在某个 $p^*<1$ 处平衡它。

<div class="widget" data-widget="rnkl">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-kl-mobile.svg" /><img src="/figures/rn-kl.svg" alt="训练稳定时的 P(correct) 随 KL 系数（对数坐标）的变化。对原始奖励，任何具有相同 Delta 的噪声都给出同一条平滑下降的曲线。GRPO 在干净奖励和 FP=0.2 下一直保持在 1，直到 beta 约为 0.6 时才急剧下降。GRPO 在 FN=0.2 下平滑下降。" width="1000" height="590" loading="lazy" /></picture>
<figcaption>KL 正则化下期望动力学的终点（G → ∞），从 p<sub>ref</sub> = 0.1 出发。在 GRPO 归一化下，FN 让组内标准差远离零，KL 项因此能拉住策略。</figcaption>
</figure>
</div>

### 4.3 有限组大小的修正

<div class="note">

这一小节是看到 MNIST 结果之后补的。上面的分析预测干净奖励和仅 FP 会饱和到 100%，实验里没有出现（第 7.5 节）。

</div>

上面用的是 $G\to\infty$ 的标准差。组的大小有限时，一组样本全对，标准差为零，优势定义为零，而不是无穷大。在 $p=1$ 附近几乎每组都是这样，只有恰好含一个错误样本的组产生推力：这种组出现的概率约为 $G(1-p)$，每组推力约为 $1/\sqrt G$。总推力约为 $\sqrt G\,(1-p)$，与 KL 拉力 $\beta(1-p)(\theta-\theta_{\text{ref}})$ 同阶，所以在 $\theta\approx\theta_{\text{ref}}+\sqrt G/\beta$ 附近有一个有限的终点。

枚举 $G=16$ 时所有可能的组结果，精确计算期望更新，得到终点 $p^*$。为了和第 7 节的 MNIST 实验对照，这里取 $p_{\text{ref}}=0.15$（基础模型中 3 的占比），组内标准差用样本标准差（除以 $G-1$，PyTorch 的默认）。上面的图取 $p_{\text{ref}}=0.1$，所以 $G=\infty$ 一列和图上的数值不同。

<div class="table-scroll" role="region" aria-label="有限 G" tabindex="0">

| $\beta$ | 干净，$G{=}\infty$ | 干净，$G{=}16$ | FP 0.3，$G{=}\infty$ | FP 0.3，$G{=}16$ | FN 0.3，$G{=}\infty$ | FN 0.3，$G{=}16$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1（饱和） | 0.996 | 1（饱和） | 0.946 | 0.744 | 0.708 |
| 1.0 | 0.571 | 0.535 | 0.424 | 0.399 | 0.445 | 0.423 |

</div>

<div class="key" id="r4">

GRPO 加 KL 时，FN 让策略离饱和最远，FP/FN 对称被组内标准差打破。在有限组大小下没有任何情形饱和，中等 $\beta$ 下终点排序为干净 > 仅 FP > 仅 FN。

</div>

## 5. DiffusionNFT

DiffusionNFT 不用策略梯度，而是直接在前向加噪过程上做 flow matching。本节先推出它的损失在总体层面的最优解，再分别看最优解里的两项。

<div class="note">

**这一节是实验后修正过的理论。** 跑实验之前，我把 NFT 当成“把模型移向 $\pi_{\text{old}}\cdot r$”，并据此预测 FP 比 FN 伤害更大。实验结果恰好相反（第 7.2 节）。下面的推导是在看到结果之后做的，原来的错误预测放在第 5.3 节末尾。

</div>

### 5.1 损失函数

记 $v_{\text{old}}$ 为采样用的旧模型速度，$v$ 为正在训练的模型速度，$\lambda>0$ 为步长参数（论文里记作 $\beta$，这里换个字母，免得和 KL 系数混淆）。NFT 构造两个隐式速度

$$
v^+=(1-\lambda)v_{\text{old}}+\lambda v,\qquad v^-=(1+\lambda)v_{\text{old}}-\lambda v .
$$

对每个样本 $x_0$ 和它的奖励 $r\in[0,1]$，取 $t\sim U(0,1)$、$\epsilon\sim\mathcal N(0,I)$，令 $x_t=(1-t)x_0+t\epsilon$，flow matching 的目标为 $u=\epsilon-x_0$。单样本损失是

$$
\ell(v)=r\,\big\|v^+-u\big\|^2+(1-r)\,\big\|v^--u\big\|^2 .
$$

直观上，奖励为 1 的样本把 $v^+$ 拉向它，奖励为 0 的样本把 $v^-$ 拉向它。由于 $v^-$ 里 $v$ 的符号相反，后者等价于把 $v$ 推离它。

### 5.2 最优解

固定 $x_t$，对 $\ell$ 关于 $v$ 求期望并取最小值，得到

$$
\boxed{\;v^*=v_{\text{old}}+\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)+\frac{2\bar r-1}{\lambda}\,\varepsilon\;}
$$

其中 $\bar r=\mathbb E[r\mid x_t]$，$\varepsilon=\mathbb E[u\mid x_t]-v_{\text{old}}$ 是旧模型对**它自己的样本**的拟合误差。若 $v_{\text{old}}$ 恰好是旧策略样本的精确速度，则 $\varepsilon=0$。

<details class="derive"><summary>推导</summary>

对 $v$ 求导：$\partial\ell/\partial v=2\lambda\,r\,(v^+-u)-2\lambda\,(1-r)(v^--u)$。在 $x_t$ 处取条件期望并令其为零：

$$
\mathbb E\big[r\,(v^+-u)\big]=\mathbb E\big[(1-r)(v^--u)\big].
$$

$v$ 和 $v_{\text{old}}$ 在给定 $x_t$ 时是常数。展开两边：

$$
\bar r(1-\lambda)v_{\text{old}}+\bar r\lambda v-\mathbb E[ru]
=(1-\bar r)(1+\lambda)v_{\text{old}}-(1-\bar r)\lambda v-\mathbb E[(1-r)u].
$$

把含 $v$ 的项移到左边：

$$
\lambda v=(1+\lambda-2\bar r)\,v_{\text{old}}+\mathbb E[(2r-1)u].
$$

再用 $\mathbb E[ru]=\operatorname{Cov}(r,u)+\bar r\,\mathbb E[u]$ 和 $\mathbb E[u]=v_{\text{old}}+\varepsilon$：

$$
\mathbb E[(2r-1)u]=2\operatorname{Cov}(r,u)+(2\bar r-1)(v_{\text{old}}+\varepsilon).
$$

代回去，$v_{\text{old}}$ 的系数变成 $(1+\lambda-2\bar r)+(2\bar r-1)=\lambda$，两边除以 $\lambda$ 即得方框中的式子。

</details>

最优解在 $v_{\text{old}}$ 的基础上加了两项：协方差项和自洽项。

### 5.3 协方差项：和策略梯度一样只看 Δ

协方差在 $r$ 加常数时不变，在 $r$ 乘系数时线性缩放。在与样本无关的噪声下，$\mathbb E[r\mid x_0]=\mathrm{FP}+\Delta\cdot\mathbb 1[x_0\text{ 正确}]$，翻转本身与 $u$ 无关，所以

$$
\operatorname{Cov}(r,u\mid x_t)=\Delta\cdot\operatorname{Cov}\big(\mathbb 1[\text{正确}],u\mid x_t\big).
$$

<div class="key" id="r5">

DiffusionNFT 的有效更新是 $\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)$。在总体层面上它和策略梯度一样：速度乘以 $\Delta$，FP/FN 对称。

</div>

正分支和负分支合起来，像基线一样消掉了常数 FP。没崩塌的运行和这一点吻合：归一化 NFT 在仅 FP、仅 FN、两者同时存在时的速度分别是干净奖励的 0.78、0.79 和 0.41，对应的 $\Delta$ 为 0.7、0.7、0.4（第 7.3 节）。

<div class="note">

**我最初的错误预测。** 实验前我只看了正分支，把 NFT 的一步当成移向 $\pi^+\propto\pi_{\text{old}}\cdot r$。代入二值奖励，几率会乘以 $(1-\mathrm{FN})/\mathrm{FP}$：FP = 0.5、FN = 0 时因子为 2，FP = 0、FN = 0.5 时为无穷大。由此预测 FP 的伤害远大于 FN（第 3 节两张图中的“奖励加权”子图）。这个模型漏掉了负分支，而负分支恰好提供了基线。

</div>

### 5.4 自洽项：平均奖励低于 ½ 时放大误差

第二项把旧模型的拟合误差 $\varepsilon$ 乘以 $c=(2\bar r-1)/\lambda$。旧模型更新到 $v^*$ 之后，剩余误差为

$$
\mathbb E[u\mid x_t]-v^*=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

反复迭代时，误差每步乘以 $(1-c)$：

* $0<c<2$，即 $\tfrac12<\bar r<\tfrac12+\lambda$ 时，$|1-c|<1$，误差缩小；
* $c<0$，即 $\bar r<\tfrac12$ 时，$|1-c|>1$，误差被放大。

当大多数样本的 $r=0$ 时，损失主要在把模型推离它自己的输出。推离没有固定的目标，模型已有的误差会被强化而不是被纠正。

<div class="key" id="r6">

原始奖励 NFT 的自洽项在平均奖励 $\bar r<\tfrac12$ 时放大模型自身的拟合误差。FN 会压低 $\bar r$，所以它会打破 FP/FN 对称：带 FN 的原始奖励 NFT 会崩塌，带同样 FP 的不会。组归一化把 $\bar r$ 固定在 ½ 附近，因而稳定。

</div>

$\lambda=1$ 时 $c=2\bar r-1$，不稳定的条件就是 $\bar r<\tfrac12$。对原始二值奖励，$\bar r$ 就是奖励模型判为“是”的样本比例，设当前 3 的占比为 $p$：

<div class="table-scroll" role="region" aria-label="平均奖励" tabindex="0">

| 噪声 | $\bar r$ | 不稳定区间（$\bar r<\tfrac12$） |
| :--- | :--- | :--- |
| 干净 | $p$ | $p<0.5$（只在训练开头） |
| FP = 0.3 | $0.3+0.7p$ | $p<0.29$ |
| FN = 0.3 | $0.7p$ | $p<0.71$ |
| FP = FN = 0.3 | $0.3+0.4p$ | $p<0.5$ |
| 归一化 / 组内中心化 | 每组都约为 0.5 | 基本不进入 |

</div>

FN 压低了 $\bar r$ 的上限：FN = 0.3 时，模型要越过 $p=0.71$ 才能离开不稳定区间，而 FP = 0.3 只需越过 0.29。

### 5.5 和 DiffusionNFT 论文的关系

[DiffusionNFT 的定理 3.2](https://arxiv.org/abs/2509.16117) 给出：在数据和模型容量无限时，最优解为 $v^*=v_{\text{old}}+\tfrac{2}{\beta}\,\alpha(x_t)\,(v^+_{\text{pos}}-v_{\text{old}})$，其中 $\alpha(x_t)=\bar r$，$v^+_{\text{pos}}$ 是奖励加权分布 $\pi^+$ 的速度。论文的证明把 $v_{\text{old}}$ 取为旧策略样本的精确速度，即 $\varepsilon=0$。在这个假设下 $\bar r\,(v^+_{\text{pos}}-\mathbb E[u\mid x_t])=\operatorname{Cov}(r,u\mid x_t)$，两个结果一致。上面的式子只多了 $\varepsilon$ 项，它在去掉完美拟合假设时出现。实际中 $v_{\text{old}}$ 是有限网络的 EMA，又用粗粒度采样器采样，这个假设不会精确成立。

<details class="derive"><summary>附注：论文式 3 的系数</summary>

论文式 3 把目标写成 $v_{\text{old}}+\tfrac1\beta\Delta$。对损失求导得到的是 $2/\beta$，与定理 3.2 一致，所以 $1/\beta$ 应该是笔误。这不影响本文的结论。

</details>

论文用组归一化的奖励 $r=\tfrac12+\tfrac12\operatorname{clip}\!\big((r^{\text{raw}}-\text{mean})/Z,-1,1\big)$，给出的理由是视觉奖励是连续标量，同时沿用 GRPO 的做法。$\varepsilon$ 项提供了另一个理由：减去组均值把 $\bar r$ 固定在 ½ 附近，相当于关掉自洽项。

一个未检验的推论：组内正样本很少时，clip 会让中心化失效。$G=16$、二值奖励用组内标准差归一化时，一个正样本给出 $\bar r\approx0.47$，两个给出 0.48，三个给出 0.50。$\lambda=1$ 时 $c\approx-0.06$，是轻微的放大，而且正好发生在策略还很差的时候。本文的归一化运行没有出现这种迹象，但更稀疏的奖励、更大的组或更小的 $\lambda$ 会往这个方向推。

### 5.6 为什么还要看原始奖励 NFT

论文默认用归一化奖励，所以原始奖励 NFT 不是论文的推荐配置。本文仍然把它当作一个独立的算法来测，有两个原因：

* 论文把 $r$ 解释为“样本是好样本的概率”。对 0/1 验证器奖励，直接把它当作 $r$ 是这个解释最字面的用法，也是最容易被直接采用的用法。
* 它在理论上有一个具体问题，就是第 5.4 节的自洽项。原始奖励下 $\bar r$ 由奖励模型的通过率决定，可以长时间低于 ½。归一化奖励没有这个问题。

所以如果用的是论文默认的归一化奖励，可以不必担心崩塌；原始奖励 NFT 的结果说明的是这种归一化为什么不能省。

## 6. 超过两个动作：噪声什么时候能被利用

前面的奖励模型在所有错误答案上犯错的程度都一样。真实的奖励模型不是这样，有两种推广。

**类别相关的错误。** 设有 $K$ 个输出，$q_c=\mathbb E[R\mid c]$。普通策略梯度收敛到 $\arg\max_c q_c$，KL 最优解为 $\pi^*(c)\propto\pi_{\text{ref}}(c)e^{q_c/\beta}$。假设目标是 3，而奖励模型以概率 $\rho$ 给 8 打 1，同时在真实的 3 上有 FN：

* 若 $\rho<1-\mathrm{FN}$，策略最终仍画 3。加 KL 时，8 会比其他错误数字多保留一些概率质量。
* 若 $\rho>1-\mathrm{FN}$，排序翻转，策略收敛到 8。FN = 0.2、$\rho=0.9$ 就够了。

<div class="key" id="r7">

奖励模型把某个错误类别排在正确类别之前（$q_{\text{错}}>q_{\text{对}}$）时，策略会收敛到那个错误类别。

</div>

**样本相关的错误。** 对生成模型，“动作”是一张图像，错误率是一个函数 $\mathrm{FP}(x)$，不再是常数。此时 $\mathbb E[R\mid x]$ 不再是真实奖励的仿射函数，最大值点也可能不同：在错误图像内部，策略可以向奖励模型最容易误判的那些图像移动。这就是奖励攻击（reward hacking）。前面的结论都依赖“给定对错，噪声与 $x$ 无关”，所以都不能排除它。

## 7. MNIST 实验

### 7.1 实验设置

<div class="table-scroll" role="region" aria-label="实验设置" tabindex="0">

| 项目 | 设置 |
| :--- | :--- |
| 基础模型 | 无条件 rectified-flow UNet，在 MNIST 上训练 50 个 epoch。各数字大致均匀，3 占 14–17% |
| 目标类别 | 数字 3 |
| oracle | CNN 分类器，测试准确率 98.8% |
| 真实奖励 | $\mathbb 1[\text{oracle 的 top-1 预测是 }3]$ |
| 训练奖励 | 真实奖励按下表的噪声配置翻转后的 0/1 值 |
| RL 训练 | 300 次迭代；每次 128 个样本，分为 8 组，每组 $G=16$；AdamW，学习率 $10^{-5}$，梯度范数裁剪到 1.0 |
| 评估 | 每 10 次迭代用 20 步 ODE 采样 1000 张图，报告 oracle 判为 3 的比例（下文称“3 的占比”） |
| 种子与硬件 | 每种配置 2 个种子，一台笔记本 RTX 4060，共 78 次运行 |

</div>

三种算法：

* **Flow-GRPO**：10 步 SDE 采样（$\eta=0.7$），逐步高斯对数概率，组归一化优势，PPO clip 0.2。KL 为相对基础模型的逐步高斯 KL。
* **DiffusionNFT（归一化）**：10 步 ODE 采样，第 5.1 节的损失，$\lambda=1$，$r=\tfrac12+\tfrac12\operatorname{clip}(A/2,-1,1)$，其中 $A$ 为组归一化优势。采样用的旧模型是训练模型的 EMA（每次迭代 $v_{\text{old}}\leftarrow0.9\,v_{\text{old}}+0.1\,v$）。“KL”是相对基础模型速度的 L2 锚定项 $\beta\|v-v_{\text{ref}}\|^2$。
* **DiffusionNFT（原始）**：同上，但直接用 0/1 奖励作为 $r$。

噪声配置。所有配置的目标都是 3。FP、FN 都按第 1 节的定义，与图像无关：

<div class="table-scroll" role="region" aria-label="噪声配置" tabindex="0">

| 配置 | FP | FN | $\Delta$ | 检验什么 | 是否也跑了 KL |
| :--- | ---: | ---: | ---: | :--- | :---: |
| 干净 | 0 | 0 | 1 | 基准 | 是 |
| 仅 FP | 0.3 | 0 | 0.7 | FP/FN 对称（结论 2、5） | 是 |
| 仅 FN | 0 | 0.3 | 0.7 | FP/FN 对称；GRPO+KL（结论 4） | 是 |
| FP = FN = 0.3 | 0.3 | 0.3 | 0.4 | 速度随 $\Delta$ 变化 | 否 |
| FP = FN = 0.45 | 0.45 | 0.45 | 0.1 | 信号几乎为零 | 否 |
| FP = FN = 0.6 | 0.6 | 0.6 | −0.2 | $\Delta<0$ 时学反 | 否 |
| 8 混淆 0.7 | 8 为 0.7，其余 0 | 0 | — | $q_8=0.7<q_3=1$，仍应画 3 | 是 |
| 8 混淆 0.9 + FN 0.3 | 8 为 0.9，其余 0 | 0.3 | — | $q_8=0.9>q_3=0.7$，应转向 8（结论 7） | 否 |
| 弱奖励模型 | 依图像而定 | 依图像而定 | — | 奖励攻击 | 否 |

</div>

KL 系数：Flow-GRPO 取 $\beta=0.04$，两种 NFT 取 $\beta=0.1$。“弱奖励模型”是只用 300 个标签训练的 MLP（测试准确率 82%），奖励为 $\mathbb 1[\text{MLP 判为 }3]$，此时 oracle 只用于评估。

代码、日志和逐次运行的结果表见 [`experiments/reward_noise_mnist`](https://github.com/daiyixiang666/daiyixiang666.github.io/tree/main/experiments/reward_noise_mnist)。

### 7.2 与图像无关的噪声

<div class="setup">

干净、仅 FP（0.3）、仅 FN（0.3）、FP = FN = 0.3；三种算法；无 KL。

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-curves-mobile.svg" /><img src="/figures/rn-mnist-curves.svg" alt="Flow-GRPO、使用归一化奖励的 DiffusionNFT 和使用原始奖励的 DiffusionNFT 在 300 次 RL 迭代中 3 的占比，分别对应干净奖励、FP=0.3、FN=0.3 以及两者同时存在。大多数曲线升向 1，FP=FN=0.3 最慢。原始奖励的 DiffusionNFT 在 FN=0.3 下，曲线在 0.6 附近停滞，随后在第 240 次迭代之后崩塌到约 0.05。" width="1300" height="400" loading="lazy" /></picture>
<figcaption>3 的占比。粗线为两个种子的平均，细线为单个种子。可与第 3 节的玩具模拟对比。</figcaption>
</figure>

Flow-GRPO 符合结论 2。仅 FP 和仅 FN 的 $\Delta$ 相同，代价也差不多：3 的占比平均分别在第 180 和第 190 次迭代达到 0.9，干净奖励是第 140 次，最终都在 0.96 以上。FP = FN = 0.3（$\Delta=0.4$）时，第 300 次迭代曲线仍在上升（两个种子为 0.71 和 0.83）。归一化 NFT 的表现相同，只是略慢。

原始奖励 NFT 不同。仅 FP 时它只比干净奖励略慢（最终 0.97）。仅 FN 时它升到约 0.6，停留约 100 次迭代，然后两个种子都崩塌，第 300 次迭代降到 0.07 和 0.04。这与我实验前的预测（FP 更伤）方向相反，与第 5.4 节修正后的理论一致：停滞时 $p\approx0.6$，$\bar r\approx0.7\times0.6=0.42<\tfrac12$，模型在不稳定区间里停了很久。

崩塌的去向可以从样本看出来：

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-grids-mobile.svg" /><img src="/figures/rn-mnist-grids.svg" alt="五个 8×8 的样本网格。干净奖励下的 Flow-GRPO 生成多样的 3。当 8 的奖励高于 3 时，Flow-GRPO 在一个种子中生成大多清晰的 8，在另一个种子中生成密集、潦草的形状。奖励翻转时的 Flow-GRPO 生成许多数字，但 3 很少。FN=0.3 下原始奖励的 DiffusionNFT 几乎全是空白的黑色方块，只有少数小的 3。" width="1600" height="400" loading="lazy" /></picture>
<figcaption>最终样本。崩塌的运行生成空白画布，oracle 恰好把它们判为“1”。中间子图是 8 混淆实验的第二个种子：oracle 把其中 98% 判为“8”，但很多图像人眼认不出来（第 7.6 节）。</figcaption>
</figure>

模型没有漂到另一个数字，而是把输出擦掉了。在第 240 次迭代左右的平台期，约 40% 的样本已经是空白的，非 3 的概率质量就去了这里。加 KL 能减缓但不能阻止：有 KL 时终点为 0.49 和 0.67。

### 7.3 速度，以及 Adam 的作用

<div class="setup">

与第 7.2 节相同的运行。速度定义为 $0.25<p<0.75$ 期间 $\operatorname{logit}p$ 对迭代次数的斜率，取两个种子的平均，再除以干净奖励的速度。

</div>

<div class="table-scroll" role="region" aria-label="速度" tabindex="0">

| 相对干净奖励的速度 | 仅 FP 0.3 | 仅 FN 0.3 | FP = FN = 0.3 |
| :--- | ---: | ---: | ---: |
| $\Delta$（普通策略梯度，SGD） | 0.70 | 0.70 | 0.40 |
| GRPO，$G=16$，期望动力学 | 0.71 | 0.71 | 0.38 |
| Flow-GRPO，实测 | 0.91 | 0.90 | 0.46 |
| 归一化 NFT，实测 | 0.78 | 0.79 | 0.41 |
| 原始 NFT，实测 | 0.64 | 崩塌 | 0.32 |

</div>

除了带 FN 的原始 NFT，FP/FN 对称处处成立。数值上，Flow-GRPO 只慢了 10%，理论预测是 29%。

原因在优化器。结论 2 说的“速度乘以 $\Delta$”假设每步的位移正比于期望梯度，这对 SGD 成立。实验用的是 AdamW 加梯度裁剪，两者都会把梯度的整体尺度除掉一部分。不加 KL 时，噪声对期望梯度的作用只是乘以 $\Delta$，终点不变；而 Adam 对梯度的整体缩放几乎不敏感，所以这部分减速被大幅抵消。剩下的减速来自噪声让梯度变得更嘈杂。

<details class="derive"><summary>推导：Adam 下的减速</summary>

把单步随机梯度写成 $g=\Delta\,\bar g+\xi$，其中 $\bar g$ 是干净奖励下的期望梯度，$\xi$ 是方差为 $\sigma^2$ 的零均值噪声。Adam 的一阶矩和二阶矩近似为 $m\approx\Delta\bar g$，$v\approx\Delta^2\bar g^2+\sigma^2$（逐坐标），步长为

$$
\frac{m}{\sqrt v}\approx\frac{\Delta\,\bar g}{\sqrt{\Delta^2\bar g^2+\sigma^2}}.
$$

* 噪声小（$\sigma\ll\Delta|\bar g|$）时，步长约为 $\operatorname{sign}(\bar g)$，与 $\Delta$ 无关：没有减速。
* 噪声大（$\sigma\gg\Delta|\bar g|$）时，步长约为 $\Delta\bar g/\sigma$，减速与 SGD 一样正比于 $\Delta$。

实际情况介于两者之间，所以减速比 $\Delta$ 小。梯度裁剪在梯度范数经常超过阈值时也有类似的归一化效果。

终点不受影响：Adam 的平均动力学在期望梯度为零处停下，和 SGD 的不动点相同。所以无论有没有 KL，Adam 只改变到达终点的速度，不改变终点。

</details>

这个解释还没有验证，用 SGD 重跑一遍即可检验。

### 7.4 终点移动的情形

<div class="setup">

FP = FN = 0.45、FP = FN = 0.6、8 混淆 0.7、8 混淆 0.9 + FN 0.3，以及干净对照；三种算法；无 KL。

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-destination-mobile.svg" /><img src="/figures/rn-mnist-destination.svg" alt="五种奖励设置、三种算法下，最终 3 的占比（实心）和 8 的占比（斜线）。干净：几乎全是 3。FP=FN=0.45：3 的占比在 0.19 到 0.37 之间。FP=FN=0.6：3 降到 0.04 到 0.13，低于基础模型的 0.15。8 的奖励为 0.7：几乎全是 3。8 的奖励为 0.9 且 FN=0.3：83% 到 98% 是 8，3 很少。" width="1100" height="430" loading="lazy" /></picture>
<figcaption>训练结束时的 3 的占比（实心）和 8 的占比（斜线），无 KL。虚线为基础模型中 3 的占比。</figcaption>
</figure>

关于符号和排序的预测在三种算法上都成立：

* **FP = FN = 0.6**（$\Delta=-0.2$）：模型学会避开 3，占比从 0.15 降到 0.04–0.13。
* **FP = FN = 0.45**（$\Delta=0.1$）：朝正确方向缓慢漂移，300 次迭代后为 0.19–0.37。
* **8 混淆 0.7**：$q_8=0.7<q_3=1$，所有算法最终仍画 3（0.93–0.996）。
* **8 混淆 0.9 + FN 0.3**：$q_8=0.9>q_3=0.7$，所有算法都转向 8（83–98%）。带噪奖励稳定在约 0.87，高于完美画 3 能得到的 0.7。

### 7.5 加 KL 之后

<div class="setup">

干净、仅 FP（0.3）、仅 FN（0.3）、8 混淆 0.7；三种算法；有 KL（Flow-GRPO $\beta=0.04$，NFT $\beta=0.1$）与无 KL 对比。

</div>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-kl-mobile.svg" /><img src="/figures/rn-mnist-kl.svg" alt="各算法在四种奖励设置下，有无 KL 时最终 3 的占比。无 KL 时几乎每种设置都接近 1。有 KL 时，干净奖励最终约为 0.9 到 0.97，FP=0.3 和 FN=0.3 更低，8 混淆设置也更低。FN=0.3 下原始奖励的 DiffusionNFT 无 KL 时为 0.2，有 KL 时为 0.5 到 0.67。" width="1300" height="370" loading="lazy" /></picture>
<figcaption>灰色：无 KL。紫色：有 KL。每种设置各两个种子。</figcaption>
</figure>

加 KL 后，噪声把每个终点都拉回向基础模型，符合结论 3。Flow-GRPO 的排序为干净 0.95 > 仅 FP 0.86 > 仅 FN 0.80，FN 离饱和最远，符合结论 4。按大组极限（第 4.2 节），干净奖励和仅 FP 应饱和到 100%，实验里没有出现；第 4.3 节的有限组修正给出的正是实验中的排序。bandit 的 $\beta$ 与 Flow-GRPO 的逐步高斯 KL 不在同一尺度，只能比较排序，不能比较数值。8 混淆 0.7 加 KL 后保留了 6–13% 的 8，干净奖励只有 1–2%，符合 $\pi_{\text{ref}}(c)e^{q_c/\beta}$。

### 7.6 奖励攻击

<div class="setup">

弱奖励模型；三种算法；无 KL。另看 8 混淆 0.9 + FN 0.3 下的样本。

</div>

我原本预计弱 MLP 的奖励会被利用：它的奖励持续上升，oracle 的评估停滞。结果两者一起上升，所有算法在 oracle 上最终达到 0.95–0.997。

原因是这个 MLP 恰好是个不错的 3 检测器：它把 78% 的真实 3 判为 3，对其他任何数字最多 9%。从一个只会画像样数字的模型出发，提高它的奖励最容易的方式就是画真正的 3。它确实存在的假阳性大多在数据流形之外，300 个小步走不到那里。要观察到攻击，要么奖励模型在流形上的图像上有很高的 FP（如 8 混淆实验），要么训练更长、更激进，直到离开流形。

8 混淆实验里有一个反例，被攻击的是 oracle 而不是弱模型。Flow-GRPO 的一个种子最终画出密集、反复描画的形状，人很难认出来，但 oracle 把其中 98% 判为 8。奖励只看 oracle 的 top-1 标签，而浓重的墨迹加闭合的圈足以让 CNN 判为 8；从 3 到 8 的路径也会经过混合形态，把 3 的左侧封上就是 8。同一配置的另一个种子和两种 NFT 都画出了可辨认的 8，所以这不是系统性现象。它说明本文的“8 的占比”是 oracle 的判断，不是人的判断：评估指标和奖励用的是同一个分类器，对 oracle 的攻击只有看样本才能发现。

### 7.7 记分卡

“预测”一列是跑实验之前写下的。

<div class="table-scroll" role="region" aria-label="记分卡" tabindex="0">

| 预测 | 结果 |
| :--- | :--- |
| 策略梯度下，$\Delta$ 相同的 FP 和 FN 代价相同 | 成立（Flow-GRPO、归一化 NFT） |
| FP 对原始 NFT 的伤害大于 FN | **不成立**：FN 让原始 NFT 崩成空白图像。修正后的理论见第 5.3–5.4 节 |
| $\Delta<0$ 时学到错误答案 | 成立 |
| 奖励高于目标的类别会占据主导 | 成立：转向 8 |
| KL + 噪声使终点向参考策略移动 | 成立 |
| GRPO + KL 下 FN 让策略离饱和最远，干净 / 仅 FP 饱和 | 排序成立；饱和没有出现，原因见第 4.3 节 |
| Flow-GRPO 的减速约等于 $\Delta$ | 减速小于 $\Delta$，原因可能是 Adam（第 7.3 节） |
| 弱的学习型奖励会被攻击 | 在这个奖励模型下没有发生（第 7.6 节） |

</div>

## 8. 后续实验：检验 NFT 的自洽项

第 5.4 节的理论是看到主实验之后才推的，需要新的数据来检验。我先写下预测，再跑了 42 组后续实验。

<div class="setup">

DiffusionNFT，无 KL，450 次迭代，每种配置 3 个种子，基础模型和 oracle 与主实验相同。额外记录空白样本的比例。各组：**A** 原始奖励，FN ∈ {0.1, 0.2, 0.3, 0.45}，加干净和仅 FP 0.3 对照；**B** 原始奖励但去掉负分支，FN = 0.3；**C** 原始奖励在组内减均值再加 0.5（不除标准差），FN = 0.3；**D** 原始奖励，$\lambda$ = 0.3 和 0.1，FN = 0.3；**E** 归一化奖励跑满 450 次迭代。

</div>

### 8.1 一个放大指数

为了把“在不稳定区间停留得够不够久”量化，对所有 $c<0$ 的迭代累加每次迭代的放大量 $\log|1-c|$。旧模型每次迭代只向训练模型移动 10%（EMA 0.9），所以每项乘以 0.1。$\bar r$ 用记录下来的平均奖励。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-amp-mobile.svg" /><img src="/figures/rn-mnist-amp.svg" alt="累积误差放大指数与峰值后最大跌幅的散点图。所有从未变成空白的运行，指数都低于 5，比值接近 1。所有指数达到 10 及以上的运行都急剧下跌：主实验中指数约为 10 的 FN=0.3 运行跌到接近零，后续实验中指数为 20 到 24 的 FN=0.3 运行跌到零，指数为 21 到 24 的 FN=0.45 运行跌到约一半。" width="1000" height="560" loading="lazy" /></picture>
<figcaption>累积放大指数 Σ<sub>c&lt;0</sub> 0.1·log|1−c| 与峰值后最深跌幅的关系，涵盖所有 λ = 1 且学到了一些 3 的原始奖励 NFT 运行。圆点：主实验，用于定义该指数。三角形：后续实验。</figcaption>
</figure>

主实验中，健康运行的指数至多 3.3，两个崩塌运行都在 10 左右。这个指数是看过这些运行之后才定义的，所以真正的检验在后续实验：干净、仅 FP 0.3、FN = 0.1、FN = 0.2 下的 12 个原始奖励运行，指数都低于 4.7，没有一个崩塌；FN = 0.3 或 0.45 下的 6 个运行，指数都在 20 以上，3 的占比都至少跌掉一半。

这个指数只能说明不稳定区间是否持续得足够久，不能说明后果多严重，也不能解释为什么最终是空白画布：理论只说误差会增长，没说朝哪个方向。一个猜测是负样本（各种数字和 3）在“哪里没有墨迹”上一致，而正样本在“哪里有墨迹”上不一致。这一点还没验证。

### 8.2 预测与结果

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-followup-mobile.svg" /><img src="/figures/rn-mnist-followup.svg" alt="450 次迭代上的三个子图。左：原始奖励 DiffusionNFT 在 FN 为 0.1、0.2、0.3 和 0.45 时 3 的占比。FN 0.1 和 0.2 升到约 1。FN 0.3 在 0.58 附近达到峰值后跌到 0。FN 0.45 在 0.46 附近达到峰值，跌到约 0.25，然后恢复到 0.4。中：在 FN=0.3 时，关闭负分支、中心化奖励或归一化奖励都能升到约 1。beta 为 0.3 和 0.1 的原始奖励下跌得更早。右：空白样本比例。原始奖励 beta 1 在第 250 次迭代后升到 1。beta 0.1 在第 120 次迭代左右升到 1，到第 220 次迭代回落。beta 0.3 的峰值约为 0.5。三种修正方法始终为 0。" width="1400" height="400" loading="lazy" /></picture>
<figcaption>后续实验。粗线为三个种子的均值，细线为单个种子。图中的 beta 即正文的 λ。</figcaption>
</figure>

<div class="table-scroll" role="region" aria-label="预测与结果" tabindex="0">

| 组别 | 运行 | 预测（事先写下） | 结果 | |
| :--- | :--- | :--- | :--- | :---: |
| A | 原始，FN = 0.1、0.2 | 不崩塌 | 6 次运行最终为 0.94–1.0 | ✓ |
| A | 原始，FN = 0.3 | 崩塌 | 3/3 崩塌到 0.00–0.05，样本全部空白 | ✓ |
| A | 原始，FN = 0.45 | 崩塌，且早于 FN = 0.3 | 空白化开始的时间相同（第 150–170 次迭代），空白比例达到 68–94%，随后部分恢复到 0.34–0.51 | ✗ |
| A | 所有原始运行 | 空白图像先于 3 的占比下降出现 | 空白 > 5% 出现在第 130–170 次迭代，下降出现在第 200–250 次 | ✓ |
| B | 去掉负分支，FN = 0.3 | 不崩塌 | 0.94–0.99，从未出现空白 | ✓ |
| C | 组内中心化的原始 $r$，FN = 0.3 | 不崩塌 | 1.00，无空白 | ✓ |
| D | 原始，$\lambda$ = 0.3 和 0.1，FN = 0.3 | 更早崩塌 | $\lambda$ = 0.1 时第 60–80 次迭代空白化（$\lambda$ = 1 时为第 130–170 次）；$\lambda$ = 0.3 时三个种子中有两个的空白比例达到 47% 和 99% | ✓（起始时间） |
| E | 归一化 $r$，450 次迭代 | 保持稳定 | 最终 0.99，峰值后从未低于 0.98 | ✓ |

</div>

起决定作用的是 B 和 C。去掉负分支就没有崩塌，说明推离假阴性样本的那股力是崩塌的必要条件。只在组内减均值（不除标准差）也没有崩塌，说明触发因素是平均奖励低于 ½，而不是奖励的尺度。两者合起来排除了“原始奖励只是太大或太嘈杂”这个解释。D 证实了一个反直觉的方向：更小的 $\lambda$ 通常被当作更温和的更新，却让空白化提前了大约一半。

## 9. 还没解决的问题

* **空白不总是永久的。** FN = 0.45、或 $\lambda$ = 0.1、0.3 时，模型先空白化，然后部分恢复；$\lambda$ = 1、FN = 0.3 时空白是吸收态。理论只说明 $\bar r<\tfrac12$ 时误差会增长。一个猜测是：几乎所有样本都空白且 $r=0$ 时，负分支开始推离空白图像，把模型推回数字。逃逸能否成功似乎取决于 $\lambda$ 和剩下的数字形状有多少概率质量，我还没有模型。
* **崩塌的速度。** 我预测 FN = 0.45 会更早崩塌，因为 $\bar r$ 在 ½ 以下停得更久，但起始时间与 FN = 0.3 相同。放大指数衡量的是不稳定区间持续多久，不是区间内误差增长多快，而后者显然不只取决于 $\bar r$。
* **$\lambda\neq1$ 时的指数。** 此时稳定条件是 $0<c<2$，指数应同时计入 $c<0$ 和 $c>2$。这样算能给出正确的起始先后（指数超过 5 的时刻：$\lambda$ = 0.1 时第 20 次迭代，0.3 时第 40 次，1 时第 100–110 次），但不能预测严重程度：一个 $\lambda$ = 0.3 的种子指数达到 10，仍然健康。它是预警信号，不是阈值。
* **Adam 的作用**（第 7.3 节）和**归一化奖励在稀疏正样本下的轻微放大**（第 5.5 节）都还没有实验验证。
