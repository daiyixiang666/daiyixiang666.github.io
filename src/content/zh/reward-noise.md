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

按 $a$ 的两种取值分别算。$R$ 只取 0 和 1，所以 $\mathbb E[R\mid a]=0\cdot P(R=0\mid a)+1\cdot P(R=1\mid a)=P(R=1\mid a)$。

* $a=0$（错误答案）：按定义 $P(R=1\mid a=0)=\mathrm{FP}$，所以 $\mathbb E[R\mid a=0]=\mathrm{FP}$。
* $a=1$（正确答案）：按定义 $P(R=0\mid a=1)=\mathrm{FN}$，所以 $P(R=1\mid a=1)=1-\mathrm{FN}$，$\mathbb E[R\mid a=1]=1-\mathrm{FN}$。

把 $a=1$ 的结果改写成 $1-\mathrm{FN}=\mathrm{FP}+(1-\mathrm{FP}-\mathrm{FN})=\mathrm{FP}+\Delta$。于是两种情况分别是 $\mathrm{FP}+\Delta\cdot0$ 和 $\mathrm{FP}+\Delta\cdot1$。因为 $r(0)=0$、$r(1)=1$，两式可以统一写成 $\mathbb E[R\mid a]=\mathrm{FP}+\Delta\,r(a)$。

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

**第一步：目标函数。** 先在给定 $a$ 时对 $R$ 取期望，再对 $a\sim\pi_\theta$ 求和，并代入结论 1：

$$
J_{\text{noisy}}(\theta)=\sum_{a\in\{0,1\}}\pi_\theta(a)\,\mathbb E[R\mid a]
=\sum_a\pi_\theta(a)\big(\mathrm{FP}+\Delta\,r(a)\big)
=\mathrm{FP}\underbrace{\sum_a\pi_\theta(a)}_{=1}+\Delta\underbrace{\sum_a\pi_\theta(a)\,r(a)}_{=J_{\text{true}}(\theta)} .
$$

第一个等号用到：给定 $a$ 后 $R$ 的分布不依赖 $\theta$（噪声只取决于答案对不对）。FP 是常数，求导后消失，所以 $\nabla_\theta J_{\text{noisy}}=\Delta\,\nabla_\theta J_{\text{true}}$。

**第二步：双动作模型里的梯度。** $J_{\text{true}}(\theta)=\pi_\theta(1)\cdot1+\pi_\theta(0)\cdot0=p=\sigma(\theta)$。sigmoid 的导数为

$$
\sigma'(\theta)=\frac{e^{-\theta}}{(1+e^{-\theta})^2}=\frac{1}{1+e^{-\theta}}\cdot\frac{e^{-\theta}}{1+e^{-\theta}}=\sigma(\theta)\big(1-\sigma(\theta)\big)=p(1-p),
$$

所以 $\nabla_\theta J_{\text{noisy}}=\Delta\,p(1-p)$。梯度上升 $\theta\leftarrow\theta+\eta\,\nabla_\theta J_{\text{noisy}}$ 写成连续时间，就是 $\dot\theta=\eta\,\Delta\,p(1-p)$。

**第三步：用 REINFORCE 估计量验证。** 实际训练用的是单样本估计 $R\,\nabla_\theta\log\pi_\theta(a)$。先算两个动作的 score function：

$$
\nabla_\theta\log\pi_\theta(1)=\nabla_\theta\log\sigma(\theta)=\frac{\sigma'(\theta)}{\sigma(\theta)}=1-p,
\qquad
\nabla_\theta\log\pi_\theta(0)=\nabla_\theta\log\big(1-\sigma(\theta)\big)=\frac{-\sigma'(\theta)}{1-\sigma(\theta)}=-p .
$$

两个都可以写成 $\nabla_\theta\log\pi_\theta(a)=a-p$。估计量的期望按 $a$ 的两种取值展开，每一项是“选到这个动作的概率 × 给定动作时 $R$ 的期望 × score function”：

$$
\begin{aligned}
\mathbb E\big[R\,\nabla_\theta\log\pi_\theta(a)\big]
&=\underbrace{p}_{\pi(1)}\cdot\underbrace{(1-\mathrm{FN})}_{\mathbb E[R\mid a=1]}\cdot\underbrace{(1-p)}_{\nabla\log\pi(1)}
+\underbrace{(1-p)}_{\pi(0)}\cdot\underbrace{\mathrm{FP}}_{\mathbb E[R\mid a=0]}\cdot\underbrace{(-p)}_{\nabla\log\pi(0)}\\
&=p(1-p)\big[(1-\mathrm{FN})-\mathrm{FP}\big]=\Delta\,p(1-p),
\end{aligned}
$$

和第二步一致。

**第四步：基线不改变期望。** 对任意常数 $b$，

$$
\mathbb E\big[b\,\nabla_\theta\log\pi_\theta(a)\big]=b\,\big[p\,(1-p)+(1-p)(-p)\big]=0 .
$$

这是 score function 恒等式 $\mathbb E_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a)]=\sum_a\nabla_\theta\pi_\theta(a)=\nabla_\theta\sum_a\pi_\theta(a)=\nabla_\theta1=0$ 在双动作情形下的具体形式。所以把 $R$ 换成 $R-b$，期望梯度仍是 $\Delta\,p(1-p)$。取 $b=\mathrm{FP}$ 时，$R-b$ 在给定 $a$ 下的期望恰好是 $\Delta\,r(a)$，这就是结论 1 里“截距被基线减掉”的意思。

**第五步：终点。** $\Delta>0$ 时，对任何有限的 $\theta$ 都有 $p(1-p)>0$，所以 $\dot\theta=\eta\,\Delta\,p(1-p)>0$，$\theta$ 单调增加。它不会收敛到某个有限值 $\theta^*$：如果收敛，$\dot\theta$ 会趋于 $\eta\,\Delta\,p^*(1-p^*)>0$，$\theta$ 仍以正的速度增长，矛盾。所以 $\theta\to\infty$，$p\to1$，与干净奖励的终点相同。

</details>

<div class="key" id="r2">

不加 KL 时，只要 $\Delta>0$，策略梯度在带噪奖励下的终点仍是 $p=1$；期望更新是干净更新乘以 $\Delta$，相当于学习率乘以 $\Delta$。期望更新满足 FP/FN 对称：FP 30% 和 FN 30% 代价相同。

</div>

噪声还会让梯度估计更嘈杂。$R$ 是参数为 $m=\mathrm{FP}+\Delta p$ 的伯努利变量，方差为 $m(1-m)$。干净奖励的方差是 $p(1-p)$，策略变好时趋于零；带噪奖励在 $p=1$ 时仍有 $\mathrm{FN}(1-\mathrm{FN})$。

<details class="derive"><summary>推导：带噪奖励的均值和方差</summary>

**均值。** 按 $a$ 分解（全概率公式）：

$$
m=P(R=1)=P(a=1)\,P(R=1\mid a=1)+P(a=0)\,P(R=1\mid a=0)=p\,(1-\mathrm{FN})+(1-p)\,\mathrm{FP}=\mathrm{FP}+\Delta p .
$$

**方差。** $R\in\{0,1\}$，所以 $R^2=R$，$\mathbb E[R^2]=\mathbb E[R]=m$，$\operatorname{Var}(R)=\mathbb E[R^2]-m^2=m(1-m)$。这就是伯努利方差。

**拆成两部分。** 用全方差公式 $\operatorname{Var}(R)=\mathbb E\big[\operatorname{Var}(R\mid a)\big]+\operatorname{Var}\big(\mathbb E[R\mid a]\big)$：

* 第一部分（翻转造成的波动）。给定 $a=1$，$R$ 是参数 $1-\mathrm{FN}$ 的伯努利变量，方差 $(1-\mathrm{FN})\mathrm{FN}$；给定 $a=0$，$R$ 是参数 FP 的伯努利变量，方差 $\mathrm{FP}(1-\mathrm{FP})$。按 $a$ 的概率加权：$\mathbb E[\operatorname{Var}(R\mid a)]=p\,\mathrm{FN}(1-\mathrm{FN})+(1-p)\,\mathrm{FP}(1-\mathrm{FP})$。
* 第二部分（动作不同造成的波动）。由结论 1，$\mathbb E[R\mid a]=\mathrm{FP}+\Delta a$ 是 $a$ 的仿射函数，$a$ 是参数 $p$ 的伯努利变量，所以 $\operatorname{Var}(\mathbb E[R\mid a])=\Delta^2\operatorname{Var}(a)=\Delta^2p(1-p)$。

合起来

$$
m(1-m)=\underbrace{p\,\mathrm{FN}(1-\mathrm{FN})+(1-p)\,\mathrm{FP}(1-\mathrm{FP})}_{\text{(i)}}+\underbrace{\Delta^2\,p(1-p)}_{\text{(ii)}} .
$$

数值验证：FP = 0.3、FN = 0、$p=0.5$ 时，左边 $m=0.65$，$m(1-m)=0.2275$；右边 $0+0.5\times0.21+0.49\times0.25=0.105+0.1225=0.2275$。

只有第二部分携带“采样到了哪个动作”的信息，第一部分是纯噪声。干净奖励（FP = FN = 0，$\Delta=1$）时第一部分为零，方差就是 $p(1-p)$，$p\to1$ 时趋于零。有 FN 时，$p=1$ 处第二部分为零，第一部分仍为 $\mathrm{FN}(1-\mathrm{FN})$，也就是把 $m=1-\mathrm{FN}$ 代入 $m(1-m)$ 的结果。噪声把第二部分缩小为 $\Delta^2$ 倍，又加上了第一部分，所以 $R$ 中有用的波动占比变小。

</details>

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

**第一步：组统计量的极限。** 组内 $R_1,\dots,R_G$ 独立同分布，都是参数 $m=\mathrm{FP}+\Delta p$ 的伯努利变量（第 2 节）。由大数定律，$G\to\infty$ 时组均值 $\bar R=\frac1G\sum_jR_j\to m$。因为 $R_j\in\{0,1\}$ 时 $R_j^2=R_j$，组内（总体）方差可以化简为

$$
\frac1G\sum_j(R_j-\bar R)^2=\frac1G\sum_jR_j^2-\bar R^2=\bar R-\bar R^2=\bar R(1-\bar R)\;\longrightarrow\;m(1-m)=s^2 .
$$

除以 $G-1$ 的样本方差多一个因子 $G/(G-1)\to1$，极限相同。于是 $A_i\to(R_i-m)/s$。

**第二步：期望梯度。** GRPO 的更新方向是 $\frac1G\sum_iA_i\,\nabla_\theta\log\pi_\theta(a_i)$。有限 $G$ 时 $A_i$ 通过组均值和组标准差依赖同组的其他样本，也依赖 $R_i$ 本身；但 $R_i$ 对组均值的贡献只有 $R_i/G$，对组方差的贡献也是 $O(1/G)$，所以 $G\to\infty$ 时这种耦合消失，每一项的期望都等于单样本的 $\mathbb E[A\,\nabla_\theta\log\pi_\theta(a)]$。$m$ 和 $s$ 是常数，可以提出期望：

$$
\mathbb E\big[A\,\nabla_\theta\log\pi_\theta(a)\big]
=\frac1s\Big(\mathbb E\big[R\,\nabla_\theta\log\pi_\theta(a)\big]-m\,\mathbb E\big[\nabla_\theta\log\pi_\theta(a)\big]\Big)
=\frac1s\big(\Delta\,p(1-p)-m\cdot0\big)=\frac{\Delta\,p(1-p)}{s}.
$$

第一项用第 2 节推导第三步的结果，第二项用 $\mathbb E[\nabla_\theta\log\pi_\theta(a)]=0$（第 2 节推导第四步）。乘以学习率 $\eta$ 就是正文的 $\dot\theta$。

有限 $G$ 时组标准差可以为零，上面的极限不再适用，见第 4.3 节。

</details>

噪声把奖励差距压缩为 $\Delta$，除以 $s$ 又把它放大回来一部分。但 $s$ 衡量的是 $R$ 的总离散程度，包括噪声本身，所以抵消不完全。

<details class="derive"><summary>推导：为什么抵消不完全</summary>

干净奖励下 $m=p$，$s=\sqrt{p(1-p)}$，GRPO 的推力是 $p(1-p)\cdot1/\sqrt{p(1-p)}$。带噪时推力是 $p(1-p)\cdot\Delta/s$。所以只需比较 $\Delta/s$ 和 $1/\sqrt{p(1-p)}$。

第 2 节方差推导把 $s^2=m(1-m)$ 拆成了非负的第 (i) 部分加上 $\Delta^2p(1-p)$，所以

$$
s^2\ge\Delta^2p(1-p)\quad\Longrightarrow\quad\frac{\Delta}{s}\le\frac{1}{\sqrt{p(1-p)}} .
$$

对 $0<p<1$，等号要求第 (i) 部分为零，即 FN 和 FP 都只能取 0 或 1；在 $\Delta>0$ 的范围内只剩 FP = FN = 0。所以只要有噪声，除以 $s$ 之后的推力仍严格小于干净奖励的推力。

数值例子：FP = 0.3、FN = 0、$p=0.5$ 时，$m=0.65$，$s=\sqrt{0.65\times0.35}\approx0.477$，$\Delta/s\approx0.7/0.477\approx1.47$；干净奖励为 $1/\sqrt{0.25}=2$。带噪推力是干净推力的 $1.47/2\approx0.73$ 倍，只比不除以 $s$ 时的 0.7 倍略高。

</details>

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

记 $q_a=\mathbb E[R\mid a]$。与第 2 节推导第一步的理由相同，$\mathbb E_\pi[R]=\sum_a\pi(a)q_a$。所以要在约束 $\sum_a\pi(a)=1$ 下最大化

$$
F(\pi)=\sum_a\pi(a)\,q_a-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{ref}}(a)} .
$$

**第一步：拉格朗日条件。** 引入归一化约束的乘子 $\mu$，令 $\mathcal L=F(\pi)-\mu\big(\sum_a\pi(a)-1\big)$。对某一个 $\pi(a)$ 求偏导，其中 $\pi(a)\log\pi(a)$ 的导数是 $\log\pi(a)+1$：

$$
\frac{\partial\mathcal L}{\partial\pi(a)}=q_a-\beta\Big(\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}+1\Big)-\mu=0 .
$$

**第二步：解出 $\pi(a)$。** 移项，两边除以 $\beta$，再取指数：

$$
\log\pi(a)=\log\pi_{\text{ref}}(a)+\frac{q_a}{\beta}-1-\frac{\mu}{\beta}
\quad\Longrightarrow\quad
\pi(a)=\pi_{\text{ref}}(a)\,e^{q_a/\beta}\cdot e^{-1-\mu/\beta}.
$$

最后一个因子与 $a$ 无关，由归一化约束确定：对 $a$ 求和等于 1，得 $e^{-1-\mu/\beta}=1\big/\sum_b\pi_{\text{ref}}(b)e^{q_b/\beta}$。所以

$$
\pi^*(a)=\frac{\pi_{\text{ref}}(a)\,e^{q_a/\beta}}{\sum_b\pi_{\text{ref}}(b)\,e^{q_b/\beta}} .
$$

$F$ 的第一项对 $\pi$ 是线性的，第二项是 $-\beta$ 乘以关于 $\pi$ 严格凸的 KL，所以 $F$ 严格凹，这个驻点是唯一的最大值点。

**第三步：双动作的对数几率。** 取两个动作的比值，归一化常数约掉：

$$
\operatorname{logit}p^*=\log\frac{\pi^*(1)}{\pi^*(0)}=\log\frac{\pi_{\text{ref}}(1)}{\pi_{\text{ref}}(0)}+\frac{q_1-q_0}{\beta}=\operatorname{logit}p_{\text{ref}}+\frac{(1-\mathrm{FN})-\mathrm{FP}}{\beta}=\operatorname{logit}p_{\text{ref}}+\frac{\Delta}{\beta}.
$$

**第四步：等价的 KL 系数。** 干净奖励下 $q_1-q_0=1$，KL 系数为 $\beta'$ 时终点是 $\operatorname{logit}p_{\text{ref}}+1/\beta'$。令 $1/\beta'=\Delta/\beta$，得 $\beta'=\beta/\Delta$。还有一种不依赖动作个数的看法：$\Delta>0$ 时，由结论 1，

$$
\mathbb E_\pi[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})=\mathrm{FP}+\Delta\Big(\mathbb E_\pi[r]-\frac{\beta}{\Delta}\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})\Big),
$$

加常数 FP、乘正数 $\Delta$ 都不改变最大值点，所以带噪目标和“干净奖励、KL 系数 $\beta/\Delta$”的目标有相同的最优解。

**和动力学的对应。** 第 4.2 节的动力学去掉 GRPO 的 $1/s$（即直接用原始奖励）后是 $\dot\theta=p(1-p)\big[\Delta-\beta(\theta-\theta_{\text{ref}})\big]$，其零点 $\theta-\theta_{\text{ref}}=\Delta/\beta$ 正是第三步的结果。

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

这里取 $\eta=1$：$\eta$ 只改变时间尺度，不改变终点。目标是 $J(\theta)-\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$，$\dot\theta$ 是它对 $\theta$ 的导数。

**KL 项。** 伯努利策略的 KL 为

$$
\mathrm{KL}(p)=p\log\frac{p}{p_{\text{ref}}}+(1-p)\log\frac{1-p}{1-p_{\text{ref}}} .
$$

逐项对 $p$ 求导，用 $(x\log x)'=\log x+1$：

$$
\frac{d\,\mathrm{KL}}{dp}=\Big(\log\frac{p}{p_{\text{ref}}}+1\Big)-\Big(\log\frac{1-p}{1-p_{\text{ref}}}+1\Big)
=\log\frac{p}{1-p}-\log\frac{p_{\text{ref}}}{1-p_{\text{ref}}}=\theta-\theta_{\text{ref}} .
$$

最后一步用了 $\operatorname{logit}p=\theta$。由链式法则和 $dp/d\theta=p(1-p)$（第 2 节的 sigmoid 导数），

$$
\frac{d\,\mathrm{KL}}{d\theta}=p(1-p)\,(\theta-\theta_{\text{ref}}) .
$$

**奖励项。** 第 3 节的大组极限给出 $\Delta\,p(1-p)/s(p)$。

**合并。** $\dot\theta=\Delta\,p(1-p)/s(p)-\beta\,p(1-p)(\theta-\theta_{\text{ref}})$，提出公因子 $p(1-p)$ 就是正文的式子。终点满足方括号为零：$\Delta/s(p^*)=\beta(\theta^*-\theta_{\text{ref}})$。

</details>

奖励推力 $\Delta/s(p)$ 中的 $s(p)$ 打破了对称。FP 和 FN 互换时 $\Delta$ 不变，但 $s$ 在 $p\to1$ 附近的行为不同：

* $\mathrm{FN}=0$ 时，$p\to1$ 意味着 $m\to1$，$s\to0$。奖励推力 $\Delta/s$ 无界增长，最终压过线性增长的 KL 拉力。当 $\beta$ 低于某个临界值时，策略饱和到 $p=1$，和没有 KL 一样。干净奖励也是如此。
* $\mathrm{FN}>0$ 时，接近收敛处 $s\ge\sqrt{\mathrm{FN}(1-\mathrm{FN})}$，推力有界，KL 在某个 $p^*<1$ 处平衡它。

<details class="derive"><summary>推导：两种情形下推力的极限</summary>

记方括号为 $f(\theta)=\Delta/s(p)-\beta(\theta-\theta_{\text{ref}})$。$p(1-p)>0$，所以 $\dot\theta$ 与 $f$ 同号。从 $\theta=\theta_{\text{ref}}$ 出发时 $f(\theta_{\text{ref}})=\Delta/s>0$，$\theta$ 向上走，停在 $f$ 第一次降到零的地方；如果 $f$ 一直为正，$\theta\to\infty$，即 $p\to1$。

**FN = 0。** 此时 $\Delta=1-\mathrm{FP}$，$m=\mathrm{FP}+(1-\mathrm{FP})p$，

$$
1-m=(1-\mathrm{FP})-(1-\mathrm{FP})\,p=(1-\mathrm{FP})(1-p),\qquad
s^2=m(1-m)\approx(1-\mathrm{FP})(1-p) ,
$$

其中约等号用了 $p\to1$ 时 $m\to1$。又 $1-p=1/(1+e^{\theta})\approx e^{-\theta}$，所以推力

$$
\frac{\Delta}{s}\approx\frac{1-\mathrm{FP}}{\sqrt{(1-\mathrm{FP})\,e^{-\theta}}}=\sqrt{1-\mathrm{FP}}\;e^{\theta/2},
$$

随 $\theta$ 指数增长，而 KL 拉力 $\beta(\theta-\theta_{\text{ref}})$ 只线性增长。所以 $\theta$ 足够大时总有 $f>0$。$\beta$ 较大时，$f$ 可以在中间某处先降到零，策略停在那里；$\beta$ 较小时，$f$ 在整条路径上都为正，策略饱和到 $p=1$。分界是

$$
\beta_c=\min_{\theta>\theta_{\text{ref}}}\frac{\Delta}{s(p)\,(\theta-\theta_{\text{ref}})} ,
$$

$\beta<\beta_c$ 等价于 $f(\theta)>0$ 对所有 $\theta>\theta_{\text{ref}}$ 成立。（被最小化的函数在 $\theta\to\theta_{\text{ref}}$ 和 $\theta\to\infty$ 时都趋于无穷，所以最小值存在。）干净奖励是 FP = 0 的特例。

**FN > 0。** $p\to1$ 时 $m\to1-\mathrm{FN}<1$，$s\to\sqrt{\mathrm{FN}(1-\mathrm{FN})}>0$，所以在 $p$ 接近 1 的一段上推力 $\Delta/s$ 有界。正文的下界可以这样看：$m(1-m)$ 是 $m$ 的开口向下的抛物线，在 $m\ge\tfrac12$ 时随 $m$ 递减；$m$ 随 $p$ 增加，最大为 $1-\mathrm{FN}$。所以 $\mathrm{FN}<\tfrac12$ 时，在 $m\ge\tfrac12$ 这一段（即接近收敛处）有 $s^2\ge(1-\mathrm{FN})\,\mathrm{FN}$，推力 $\Delta/s\le\Delta/\sqrt{\mathrm{FN}(1-\mathrm{FN})}$。KL 拉力随 $\theta$ 无界增长，所以 $f$ 最终为负。$f$ 连续，由介值定理，存在有限的 $\theta^*$ 使 $f(\theta^*)=0$，对应 $p^*<1$。

</details>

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

<details class="derive"><summary>推导：有限组的推力和终点</summary>

先看干净奖励（$R=a$），在 $p$ 接近 1、$G(1-p)\ll1$ 的区域。组内标准差先用总体标准差（除以 $G$），最后再说样本标准差的差别。

**第一步：只有动作不全相同的组产生推力。** 由第 2 节，$\nabla_\theta\log\pi_\theta(a)=a-p$。一组的更新是

$$
\frac1G\sum_iA_i\,(a_i-p)=\frac1G\sum_iA_i\,a_i-\frac pG\sum_iA_i=\frac1G\sum_{i:\,a_i=1}A_i ,
$$

最后一步用了标准化优势之和为零：$\sum_iA_i=\big(\sum_iR_i-G\bar R\big)/\operatorname{std}=0$。如果一组样本全对，所有 $R_i=1$，标准差为零，优势按约定取零（实现中分母加了 $10^{-4}$，分子为零），这组没有推力。更一般地，组内动作全部相同时，所有样本的 $\nabla_\theta\log\pi$ 相同，更新正比于 $\sum_iA_i=0$。

**第二步：恰好一个错误样本的组。** 这样的组有 $G-1$ 个 $R=1$ 和一个 $R=0$。组均值和总体标准差为

$$
\bar R=\frac{G-1}{G},\qquad
\operatorname{std}=\sqrt{\bar R(1-\bar R)}=\sqrt{\frac{G-1}{G}\cdot\frac1G}=\frac{\sqrt{G-1}}{G}.
$$

记正确样本的优势为 $A^{(1)}$，错误样本的优势为 $A^{(0)}$：

$$
A^{(1)}=\frac{1-\frac{G-1}{G}}{\sqrt{G-1}/G}=\frac{1/G}{\sqrt{G-1}/G}=\frac{1}{\sqrt{G-1}},\qquad
A^{(0)}=\frac{0-\frac{G-1}{G}}{\sqrt{G-1}/G}=-\frac{G-1}{\sqrt{G-1}}=-\sqrt{G-1}.
$$

代入第一步，只对 $a_i=1$ 的 $G-1$ 个样本求和：

$$
\frac1G\sum_{i:\,a_i=1}A_i=\frac1G\,(G-1)\cdot\frac{1}{\sqrt{G-1}}=\frac{\sqrt{G-1}}{G}\approx\frac{1}{\sqrt G}.
$$

也可以不用第一步的化简直接算：正确样本贡献 $(G-1)\cdot\frac{1}{\sqrt{G-1}}\cdot(1-p)=\sqrt{G-1}\,(1-p)$，错误样本贡献 $(-\sqrt{G-1})\cdot(-p)=\sqrt{G-1}\,p$，合计 $\sqrt{G-1}$，除以 $G$ 得到同样的结果。$p$ 接近 1 时，推力主要来自把那个错误样本推开。

**第三步：对所有组取期望。** 一组恰好含一个错误样本的概率是 $G(1-p)\,p^{G-1}\approx G(1-p)$（$p^{G-1}\approx1$）。含两个及以上错误样本的概率是 $O\big(G^2(1-p)^2\big)$，比前者小一阶，略去。所以期望推力为

$$
G(1-p)\cdot\frac{\sqrt{G-1}}{G}=\sqrt{G-1}\,(1-p)\approx\sqrt G\,(1-p).
$$

**第四步：和 KL 拉力平衡。** 第 4.2 节的 KL 拉力是 $\beta\,p(1-p)(\theta-\theta_{\text{ref}})\approx\beta(1-p)(\theta-\theta_{\text{ref}})$。令两者相等，因子 $(1-p)$ 约掉：

$$
\sqrt{G-1}\,(1-p)=\beta(1-p)(\theta-\theta_{\text{ref}})\quad\Longrightarrow\quad\theta-\theta_{\text{ref}}=\frac{\sqrt{G-1}}{\beta}\approx\frac{\sqrt G}{\beta}.
$$

对比 $G\to\infty$：那里 FN = 0 时推力 $\Delta p(1-p)/s$ 约为 $\sqrt{1-\mathrm{FP}}\sqrt{1-p}$（第 4.2 节推导），而 KL 拉力是 $(1-p)$ 乘以只按对数增长的 $\theta-\theta_{\text{ref}}$，$p\to1$ 时推力总会胜出。有限 $G$ 时推力降为与拉力同阶的 $(1-p)$，所以终点有限。

**样本标准差。** 实验和下表用除以 $G-1$ 的样本标准差。它等于总体标准差乘以 $\sqrt{G/(G-1)}$，在这里为 $1/\sqrt G$。所有优势因此乘以 $\sqrt{(G-1)/G}$，每组推力变为 $(G-1)/G^{3/2}$，终点变为 $\theta-\theta_{\text{ref}}\approx(G-1)/(\sqrt G\,\beta)$。$G=16$、$\beta=0.5$、$\theta_{\text{ref}}=\operatorname{logit}0.15\approx-1.73$ 时，$\theta\approx-1.73+15/(4\times0.5)=5.77$，$p\approx0.997$，与下表精确枚举的 0.996 接近。

**带 FP 的情形。** FN = 0、FP > 0 时，那个错误样本以概率 FP 被判为 1，这时整组 $R$ 全为 1，没有推力；只有以概率 $1-\mathrm{FP}$ 被判为 0 时才得到上面的推力。所以期望推力乘以 $1-\mathrm{FP}$，终点约为 $\theta-\theta_{\text{ref}}\approx(1-\mathrm{FP})\sqrt{G-1}/\beta$，比干净奖励更靠近参考策略，这是表中干净 > 仅 FP 的原因。这个近似要求 $G(1-p)\ll1$；FP = 0.3、$\beta=0.5$ 时精确终点 $p^*=0.946$ 处 $G(1-p)\approx0.9$，已经不算小，数值以下表的精确枚举为准。FN > 0 时大组极限已经给出有限终点（第 4.2 节），有限 $G$ 只做小的修正。

**下表的精确计算。** 每个样本的 $(a,R)$ 有四种结果：$(1,1)$、$(1,0)$、$(0,1)$、$(0,0)$，概率分别为 $p(1-\mathrm{FN})$、$p\,\mathrm{FN}$、$(1-p)\mathrm{FP}$、$(1-p)(1-\mathrm{FP})$。一组 16 个样本由这四种结果的个数决定，个数服从多项分布。对每种个数组合算出组均值、样本标准差、各样本的优势和这一组的更新 $\frac1G\sum_iA_i(a_i-p)$，按多项分布的概率加权求和，得到期望奖励推力；减去 KL 拉力 $\beta\,p(1-p)(\theta-\theta_{\text{ref}})$，从 $\theta_{\text{ref}}$ 出发找第一个使两者之差为零的 $\theta$，对应的 $p$ 就是 $p^*$。$G=\infty$ 的列用第 4.2 节的式子，同样取从 $\theta_{\text{ref}}$ 出发的第一个零点。

</details>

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

**设定。** 训练数据是旧策略的样本 $x_0$，加上随机的 $t$、$\epsilon$ 和奖励 $r$。容量无限时，$v(x_t,t)$ 在每个 $(x_t,t)$ 上可以独立取值，所以最小化总的期望损失，等价于对每个固定的 $(x_t,t)$ 最小化条件期望 $\mathbb E[\ell(v)\mid x_t]$。下面的期望都是给定 $x_t$（和 $t$）的条件期望，省略条件不写；$v$、$v_{\text{old}}$ 在给定 $x_t$ 时是常向量，$r$ 和 $u$ 是随机的。

**第一步：求导。** 由 $v^+=(1-\lambda)v_{\text{old}}+\lambda v$ 得 $\partial v^+/\partial v=\lambda I$；由 $v^-=(1+\lambda)v_{\text{old}}-\lambda v$ 得 $\partial v^-/\partial v=-\lambda I$。用 $\nabla_y\|y-u\|^2=2(y-u)$ 和链式法则：

$$
\frac{\partial\ell}{\partial v}=r\cdot2\lambda\,(v^+-u)+(1-r)\cdot2(-\lambda)\,(v^--u)=2\lambda\big[r\,(v^+-u)-(1-r)(v^--u)\big].
$$

**第二步：一阶条件。** 取条件期望，令其为零，并除以 $2\lambda>0$：

$$
\mathbb E\big[r\,(v^+-u)\big]=\mathbb E\big[(1-r)(v^--u)\big].
$$

$\ell$ 对 $v$ 的 Hessian 是 $2\lambda^2r\,I+2\lambda^2(1-r)\,I=2\lambda^2I$，正定，所以这个驻点是唯一的最小值点。

**第三步：展开两边。** $v^\pm$ 是常数，可以提出期望，例如 $\mathbb E[r\,v^+]=\bar r\,v^+$。代入 $v^\pm$ 的定义：

$$
\bar r(1-\lambda)v_{\text{old}}+\bar r\lambda v-\mathbb E[ru]
=(1-\bar r)(1+\lambda)v_{\text{old}}-(1-\bar r)\lambda v-\mathbb E[(1-r)u].
$$

**第四步：解出 $v$。** 把含 $v$ 的项移到左边，其余移到右边。左边 $v$ 的系数为 $\bar r\lambda+(1-\bar r)\lambda=\lambda$。右边 $v_{\text{old}}$ 的系数为

$$
(1-\bar r)(1+\lambda)-\bar r(1-\lambda)=1+\lambda-\bar r-\bar r\lambda-\bar r+\bar r\lambda=1+\lambda-2\bar r ,
$$

含 $u$ 的项为 $\mathbb E[ru]-\mathbb E[(1-r)u]=\mathbb E[(2r-1)u]$。于是

$$
\lambda v=(1+\lambda-2\bar r)\,v_{\text{old}}+\mathbb E[(2r-1)u].
$$

**第五步：拆出协方差和拟合误差。** 由协方差的定义 $\operatorname{Cov}(r,u)=\mathbb E[ru]-\bar r\,\mathbb E[u]$，

$$
\mathbb E[(2r-1)u]=2\,\mathbb E[ru]-\mathbb E[u]=2\operatorname{Cov}(r,u)+2\bar r\,\mathbb E[u]-\mathbb E[u]=2\operatorname{Cov}(r,u)+(2\bar r-1)\,\mathbb E[u].
$$

再代入 $\varepsilon$ 的定义 $\mathbb E[u]=v_{\text{old}}+\varepsilon$：

$$
\mathbb E[(2r-1)u]=2\operatorname{Cov}(r,u)+(2\bar r-1)\,v_{\text{old}}+(2\bar r-1)\,\varepsilon .
$$

**第六步：合并。** 代回第四步，$v_{\text{old}}$ 的总系数为 $(1+\lambda-2\bar r)+(2\bar r-1)=\lambda$：

$$
\lambda v=\lambda\,v_{\text{old}}+2\operatorname{Cov}(r,u)+(2\bar r-1)\,\varepsilon .
$$

两边除以 $\lambda$ 即得方框中的式子。

</details>

最优解在 $v_{\text{old}}$ 的基础上加了两项：协方差项和自洽项。

### 5.3 协方差项：和策略梯度一样只看 Δ

协方差在 $r$ 加常数时不变，在 $r$ 乘系数时线性缩放。在与样本无关的噪声下，$\mathbb E[r\mid x_0]=\mathrm{FP}+\Delta\cdot\mathbb 1[x_0\text{ 正确}]$，翻转本身与 $u$ 无关，所以

$$
\operatorname{Cov}(r,u\mid x_t)=\Delta\cdot\operatorname{Cov}\big(\mathbb 1[\text{正确}],u\mid x_t\big).
$$

<details class="derive"><summary>推导：噪声下的协方差</summary>

记 $y(x_0)\in\{0,1\}$ 表示 $x_0$ 是否正确。

**第一步：给定 $x_t$ 时，$u$ 是 $x_0$ 的函数。** 由 $x_t=(1-t)x_0+t\epsilon$ 解出 $\epsilon=\big(x_t-(1-t)x_0\big)/t$，代入 $u=\epsilon-x_0$：

$$
u=\frac{x_t-(1-t)x_0}{t}-x_0=\frac{x_t-(1-t)x_0-t\,x_0}{t}=\frac{x_t-x_0}{t}.
$$

所以给定 $x_t$ 和 $t$ 后，$u$ 的随机性只来自 $x_0$ 的后验分布。

**第二步：把 $r$ 换成它在给定 $x_0$ 下的期望。** 噪声只取决于 $x_0$ 对不对，翻转用的是独立的随机数，与 $\epsilon$、$t$ 无关，所以 $\mathbb E[r\mid x_0,x_t]=\mathbb E[r\mid x_0]=:g(x_0)$。由全期望公式，先在给定 $(x_0,x_t)$ 时对翻转取期望：

$$
\mathbb E[ru\mid x_t]=\mathbb E\big[\,\mathbb E[r\mid x_0,x_t]\;u\;\big|\;x_t\big]=\mathbb E[g(x_0)\,u\mid x_t],\qquad
\mathbb E[r\mid x_t]=\mathbb E[g(x_0)\mid x_t].
$$

第一式能把 $u$ 移到内层期望外面，是因为给定 $(x_0,x_t)$ 时 $u$ 已经确定（第一步）。把两式代入 $\operatorname{Cov}(r,u\mid x_t)=\mathbb E[ru\mid x_t]-\mathbb E[r\mid x_t]\,\mathbb E[u\mid x_t]$，得到 $\operatorname{Cov}(r,u\mid x_t)=\operatorname{Cov}\big(g(x_0),u\mid x_t\big)$。

**第三步：代入 $g$。** 由结论 1，$g(x_0)=\mathrm{FP}+\Delta\,y(x_0)$。协方差对两个参数都是线性的，常数与任何变量的协方差为零：

$$
\operatorname{Cov}(\mathrm{FP}+\Delta\,y,\,u\mid x_t)=\operatorname{Cov}(\mathrm{FP},u\mid x_t)+\Delta\operatorname{Cov}(y,u\mid x_t)=0+\Delta\operatorname{Cov}(y,u\mid x_t),
$$

即正文的式子。

**归一化奖励。** 归一化 NFT 的 $r$ 由样本自己的 $R$ 和组内统计量算出。大组极限下组均值和组标准差是常数（第 3 节推导第一步），$r=h(R)$ 只依赖 $R$。$R$ 只取 0 和 1，所以任何函数 $h$ 都可以写成 $h(R)=h(0)+\big(h(1)-h(0)\big)R$，是 $R$ 的仿射函数。于是

$$
\operatorname{Cov}(r,u\mid x_t)=\big(h(1)-h(0)\big)\operatorname{Cov}(R,u\mid x_t)=\big(h(1)-h(0)\big)\,\Delta\operatorname{Cov}(y,u\mid x_t).
$$

斜率 $h(1)-h(0)$ 与 $x$ 无关。不触发 clip 时 $h(R)=\tfrac12+\tfrac12\cdot\tfrac{R-m}{2s}$，斜率为 $1/(4s)$，与 GRPO 的 $1/s$ 形式相同（触发 clip 时斜率的值不同，但仍是常数）。所以归一化 NFT 在总体层面上也只通过 $\Delta$ 和组标准差 $s$ 依赖噪声，和第 3 节的 GRPO 一样。

</details>

<div class="key" id="r5">

DiffusionNFT 的有效更新是 $\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)$。在总体层面上它和策略梯度一样：速度乘以 $\Delta$，FP/FN 对称。

</div>

正分支和负分支合起来，像基线一样消掉了常数 FP。没崩塌的运行和这一点吻合：归一化 NFT 在仅 FP、仅 FN、两者同时存在时的速度分别是干净奖励的 0.78、0.79 和 0.41，对应的 $\Delta$ 为 0.7、0.7、0.4（第 7.3 节）。

<div class="note">

**我最初的错误预测。** 实验前我只看了正分支，把 NFT 的一步当成移向 $\pi^+\propto\pi_{\text{old}}\cdot r$。代入二值奖励，$\pi^+(a)\propto\pi_{\text{old}}(a)\,\mathbb E[R\mid a]$，所以 $\pi^+(1)/\pi^+(0)=\big(\pi_{\text{old}}(1)/\pi_{\text{old}}(0)\big)\cdot(1-\mathrm{FN})/\mathrm{FP}$，几率会乘以 $(1-\mathrm{FN})/\mathrm{FP}$：FP = 0.5、FN = 0 时因子为 2，FP = 0、FN = 0.5 时为无穷大。由此预测 FP 的伤害远大于 FN（第 3 节两张图中的“奖励加权”子图）。这个模型漏掉了负分支，而负分支恰好提供了基线。

</div>

### 5.4 自洽项：平均奖励低于 ½ 时放大误差

第二项把旧模型的拟合误差 $\varepsilon$ 乘以 $c=(2\bar r-1)/\lambda$。旧模型更新到 $v^*$ 之后，剩余误差为

$$
\mathbb E[u\mid x_t]-v^*=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

反复迭代时，误差每步乘以 $(1-c)$：

* $0<c<2$，即 $\tfrac12<\bar r<\tfrac12+\lambda$ 时，$|1-c|<1$，误差缩小；
* $c<0$，即 $\bar r<\tfrac12$ 时，$|1-c|>1$，误差被放大。

<details class="derive"><summary>推导：剩余误差和迭代</summary>

**剩余误差。** 由 $\varepsilon$ 的定义，$\mathbb E[u\mid x_t]=v_{\text{old}}+\varepsilon$。减去方框中的 $v^*$，并记 $c=(2\bar r-1)/\lambda$：

$$
\mathbb E[u\mid x_t]-v^*=v_{\text{old}}+\varepsilon-v_{\text{old}}-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t)-c\,\varepsilon=(1-c)\,\varepsilon-\tfrac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t).
$$

**迭代。** 为了单独看误差怎么传递，做一个简化：在若干次更新内，样本分布近似不变，因而 $\mathbb E[u\mid x_t]$、$\bar r$ 和协方差项 $C=\operatorname{Cov}(r,u\mid x_t)$ 近似不变；每次更新后旧模型换成 $v^*$。记第 $k$ 次更新前的误差为 $\varepsilon_k$，上式给出线性递推

$$
\varepsilon_{k+1}=(1-c)\,\varepsilon_k-\tfrac{2}{\lambda}C .
$$

反复代入得

$$
\varepsilon_k=(1-c)^k\,\varepsilon_0-\tfrac{2}{\lambda}C\sum_{j=0}^{k-1}(1-c)^j .
$$

第二项是有用的更新累积下来的部分。第一项是初始误差，每次乘以 $(1-c)$；它趋于零当且仅当 $|1-c|<1$，即 $0<c<2$。

**换成 $\bar r$ 的条件。** $c=(2\bar r-1)/\lambda$，$\lambda>0$：

* $c>0\iff\bar r>\tfrac12$；$c<2\iff2\bar r-1<2\lambda\iff\bar r<\tfrac12+\lambda$。所以 $0<c<2\iff\tfrac12<\bar r<\tfrac12+\lambda$。
* $c<0\iff\bar r<\tfrac12$，这时 $1-c>1$，初始误差按 $(1-c)^k$ 增长。

另外 $\bar r\le1$ 给出 $c\le1/\lambda$。$\lambda\ge\tfrac12$ 时 $c>2$ 不会发生；$\lambda<\tfrac12$ 时，$\bar r>\tfrac12+\lambda$ 也会让 $1-c<-1$，误差边变号边增长（第 9 节）。

**实际中的旧模型。** 实验里旧模型是 EMA，每次只向训练模型移动 10%（第 7.1 节），每次迭代的因子因此是 $1-0.1c$ 而不是 $1-c$：方向相同，幅度变小（第 8.1 节）。上面的递推是固定样本分布下的线性化，只说明误差往哪个方向变化，不给出误差最终有多大。

</details>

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

<details class="derive"><summary>推导：表中的平均奖励和不稳定区间</summary>

原始奖励下 $r=R$，被判为 1 的样本比例是 $\mathbb E[R]=p(1-\mathrm{FN})+(1-p)\mathrm{FP}=\mathrm{FP}+\Delta p$（第 2 节方差推导里的 $m$）。表中用这个全局平均作为 $\bar r$。严格地说 $\bar r=\mathbb E[r\mid x_t]$ 随 $x_t$ 变化：$t\to1$ 时 $x_t$ 几乎是纯噪声，不含 $x_0$ 的信息，$\bar r$ 趋于全局平均；$t$ 较小时 $\bar r$ 接近单个样本的 $\mathbb E[r\mid x_0]$，即 $\mathrm{FP}+\Delta$（正确样本）或 $\mathrm{FP}$（错误样本）。由全期望公式，全局平均是各 $x_t$ 上 $\bar r$ 的平均，所以全局平均低于 ½ 意味着至少有一部分 $x_t$ 落在不稳定区间。

逐行解 $\bar r<\tfrac12$：

* 干净：$\bar r=p<\tfrac12$。
* FP = 0.3（$\Delta=0.7$）：$0.3+0.7p<0.5\iff p<0.2/0.7\approx0.29$。
* FN = 0.3（$\Delta=0.7$）：$0.7p<0.5\iff p<0.5/0.7\approx0.71$。
* FP = FN = 0.3（$\Delta=0.4$）：$0.3+0.4p<0.5\iff p<0.2/0.4=0.5$。
* 组内中心化（$r=R-\bar R+\tfrac12$）：每组 $\frac1G\sum_ir_i=\bar R-\bar R+\tfrac12=\tfrac12$。归一化奖励不触发 clip 时同样有 $\sum_iA_i=0$，平均奖励正好是 ½；clip 带来的小偏差见第 5.5 节。

</details>

FN 压低了 $\bar r$ 的上限：FN = 0.3 时，模型要越过 $p=0.71$ 才能离开不稳定区间，而 FP = 0.3 只需越过 0.29。

### 5.5 和 DiffusionNFT 论文的关系

[DiffusionNFT 的定理 3.2](https://arxiv.org/abs/2509.16117) 给出：在数据和模型容量无限时，最优解为 $v^*=v_{\text{old}}+\tfrac{2}{\beta}\,\alpha(x_t)\,(v^+_{\text{pos}}-v_{\text{old}})$，其中 $\alpha(x_t)=\bar r$，$v^+_{\text{pos}}$ 是奖励加权分布 $\pi^+$ 的速度。论文的证明把 $v_{\text{old}}$ 取为旧策略样本的精确速度，即 $\varepsilon=0$。在这个假设下 $\bar r\,(v^+_{\text{pos}}-\mathbb E[u\mid x_t])=\operatorname{Cov}(r,u\mid x_t)$，两个结果一致。上面的式子只多了 $\varepsilon$ 项，它在去掉完美拟合假设时出现。实际中 $v_{\text{old}}$ 是有限网络的 EMA，又用粗粒度采样器采样，这个假设不会精确成立。

<details class="derive"><summary>推导：完美拟合时两个结果一致</summary>

**第一步：$\pi^+$ 在 $x_t$ 处的速度。** 记 $g(x_0)=\mathbb E[r\mid x_0]$，$\pi^+(x_0)=\pi_{\text{old}}(x_0)\,g(x_0)/Z$，$Z$ 是归一化常数。两个分布用同一个加噪过程 $q(x_t\mid x_0)$。由贝叶斯公式，$\pi^+$ 下 $x_0$ 的后验为

$$
p^+(x_0\mid x_t)=\frac{\pi^+(x_0)\,q(x_t\mid x_0)}{\int\pi^+(x_0')\,q(x_t\mid x_0')\,dx_0'}
=\frac{\pi_{\text{old}}(x_0)\,q(x_t\mid x_0)\,g(x_0)}{\int\pi_{\text{old}}(x_0')\,q(x_t\mid x_0')\,g(x_0')\,dx_0'}
=p_{\text{old}}(x_0\mid x_t)\,\frac{g(x_0)}{\mathbb E[g(x_0)\mid x_t]} .
$$

第二个等号约掉了 $Z$；第三个等号把分子写成 $p_{\text{old}}(x_0\mid x_t)\,p_{\text{old}}(x_t)\,g(x_0)$，分母写成 $p_{\text{old}}(x_t)\,\mathbb E[g(x_0)\mid x_t]$，再约掉 $p_{\text{old}}(x_t)$。flow matching 的速度是给定 $x_t$ 时 $u$ 的条件期望，所以

$$
v^+_{\text{pos}}=\mathbb E_{p^+}[u\mid x_t]=\frac{\mathbb E[g(x_0)\,u\mid x_t]}{\mathbb E[g(x_0)\mid x_t]}=\frac{\mathbb E[ru\mid x_t]}{\bar r},
$$

最后一步用了第 5.3 节推导第二步的两个等式。

**第二步：与协方差的关系。** 两边乘以 $\bar r$ 再减去 $\bar r\,\mathbb E[u\mid x_t]$：

$$
\bar r\big(v^+_{\text{pos}}-\mathbb E[u\mid x_t]\big)=\mathbb E[ru\mid x_t]-\bar r\,\mathbb E[u\mid x_t]=\operatorname{Cov}(r,u\mid x_t).
$$

**第三步：代入定理 3.2。** $\varepsilon=0$ 时 $\mathbb E[u\mid x_t]=v_{\text{old}}$，论文的 $\beta$ 就是本文的 $\lambda$，定理 3.2 的更新项为

$$
\frac{2}{\lambda}\,\bar r\,\big(v^+_{\text{pos}}-v_{\text{old}}\big)=\frac{2}{\lambda}\operatorname{Cov}(r,u\mid x_t),
$$

与方框中的式子去掉 $\varepsilon$ 项后相同。

</details>

<details class="derive"><summary>附注：论文式 3 的系数</summary>

论文式 3 把目标写成 $v_{\text{old}}+\tfrac1\beta\Delta$。第 5.2 节推导第六步对损失求导得到的系数是 $2/\beta$（本文记作 $2/\lambda$），与定理 3.2 一致，所以 $1/\beta$ 应该是笔误。这不影响本文的结论。

</details>

论文用组归一化的奖励 $r=\tfrac12+\tfrac12\operatorname{clip}\!\big((r^{\text{raw}}-\text{mean})/Z,-1,1\big)$，给出的理由是视觉奖励是连续标量，同时沿用 GRPO 的做法。$\varepsilon$ 项提供了另一个理由：减去组均值把 $\bar r$ 固定在 ½ 附近，相当于关掉自洽项。

一个未检验的推论：组内正样本很少时，clip 会让中心化失效。$G=16$、二值奖励用组内标准差归一化时，一个正样本给出 $\bar r\approx0.47$，两个给出 0.48，三个给出 0.50。$\lambda=1$ 时 $c\approx-0.05$，是轻微的放大，而且正好发生在策略还很差的时候。本文的归一化运行没有出现这种迹象，但更稀疏的奖励、更大的组或更小的 $\lambda$ 会往这个方向推。

<details class="derive"><summary>推导：稀疏正样本时的平均奖励</summary>

按第 7.1 节的实现，$r=\tfrac12+\tfrac12\operatorname{clip}(A/2,-1,1)$，$A=(R-\bar R)/\operatorname{std}$，std 是除以 $G-1$ 的样本标准差（PyTorch 默认）。设一组 $G$ 个样本中有 $k$ 个 $R=1$，记 $f=k/G$。

**不触发 clip 时平均奖励正好是 ½。** $\sum_iA_i=0$，所以 $\frac1G\sum_ir_i=\tfrac12+\tfrac14\cdot\frac1G\sum_iA_i=\tfrac12$。

**clip 只截掉正样本一侧。** 样本标准差为 $\operatorname{std}=\sqrt{\tfrac{G}{G-1}f(1-f)}$。正样本的 $A/2=(1-f)/(2\operatorname{std})$，负样本的 $A/2=-f/(2\operatorname{std})$。$f$ 较小时前者大于 1，被截到 1；后者绝对值小于 1，不受影响。平均奖励变为

$$
\bar r=\tfrac12+\tfrac12\Big[f\cdot1+(1-f)\Big(-\frac{f}{2\operatorname{std}}\Big)\Big]=\tfrac12+\tfrac12\Big[f-\frac{f(1-f)}{2\operatorname{std}}\Big].
$$

正样本的优势本来正好和负样本的优势抵消，被截掉一部分之后负样本一侧占多数，$\bar r$ 低于 ½。

**$G=16$ 的数值。**

<div class="table-scroll" role="region" aria-label="稀疏正样本" tabindex="0">

| $k$ | $f$ | std | 正样本 $A/2$（clip 前） | 负样本的 $r$ | $\bar r$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0625 | 0.250 | 1.88 | 0.438 | 0.473 |
| 2 | 0.125 | 0.342 | 1.28 | 0.409 | 0.482 |
| 3 | 0.1875 | 0.403 | 1.01 | 0.384 | 0.499 |

</div>

例如 $k=1$：$\operatorname{std}=\sqrt{\tfrac{16}{15}\times0.0625\times0.9375}=0.25$，负样本 $A/2=-0.0625/0.5=-0.125$，$r=0.5-0.0625=0.4375$；正样本 $r=1$；$\bar r=(1+15\times0.4375)/16\approx0.473$。$\lambda=1$ 时 $c=2\bar r-1\approx-0.055$，即正文的 $-0.05$。若用除以 $G$ 的总体标准差，$\bar r\approx0.471$，$c\approx-0.06$，差别不影响结论。

**偏差的大小和来源。** 全是负样本的组（$k=0$）标准差为零，所有优势为零，$r$ 全为 ½，没有偏差。正样本一侧被 clip 的条件 $(1-f)/(2\operatorname{std})>1$ 用总体标准差化简为 $\sqrt{(1-f)/f}>2$，即 $f<0.2$；所以偏差只来自正样本比例低于 20% 但不为零的组。用总体标准差时 $\bar r-\tfrac12=\tfrac12\big[f-\tfrac12\sqrt{f(1-f)}\big]$，在 $f\approx0.05$ 处最负，约为 $-0.03$，所以这个机制给出的 $|c|$ 最多约 $0.06/\lambda$。通过率从中等降到 $1/G$ 附近时，含 1 到 3 个正样本的组越来越多；同样的低通过率下，组越大，全负的组越少。这两种情况都让更多组带上偏差。$\lambda$ 越小，同样的偏差对应的 $|c|$ 越大。

</details>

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

<details class="derive"><summary>推导：多类别下的终点</summary>

**策略梯度的梯度。** 用 softmax 参数化 $\pi(c)=e^{\theta_c}/\sum_je^{\theta_j}$，目标 $J=\sum_c\pi(c)\,q_c$（理由同第 2 节推导第一步）。softmax 的导数为 $\partial\pi(c)/\partial\theta_k=\pi(c)\big(\mathbb 1[c=k]-\pi(k)\big)$，所以

$$
\frac{\partial J}{\partial\theta_k}=\sum_cq_c\,\pi(c)\big(\mathbb 1[c=k]-\pi(k)\big)=\pi(k)\,q_k-\pi(k)\sum_c\pi(c)\,q_c=\pi(k)\,(q_k-J).
$$

两个类别、固定 $\theta_0=0$ 时，$J=pq_1+(1-p)q_0$，$q_1-J=(1-p)(q_1-q_0)$，所以 $\partial J/\partial\theta_1=p(1-p)(q_1-q_0)=\Delta\,p(1-p)$，回到第 2 节。

**终点是 $q$ 最大的类别。** 梯度上升 $\dot\theta_k=\eta\,\pi(k)(q_k-J)$ 有三个性质。

1. $J$ 单调不减：$\dot J=\sum_k\frac{\partial J}{\partial\theta_k}\dot\theta_k=\eta\sum_k\big(\frac{\partial J}{\partial\theta_k}\big)^2\ge0$。
2. $\theta$ 有限时所有 $\pi(k)>0$，梯度为零要求所有 $q_k=J$，只要各类别的 $q$ 不全相同就不可能。所以动力学的极限都在 $\theta$ 趋于无穷处：策略集中到某个类别集合 $S$ 上，$S$ 中各类别的 $q$ 相同，记为 $q_S$。
3. 只有 $S$ 由 $q$ 最大的类别组成时，这个极限才稳定。设 $q_S<q_{\max}$，最优类别 $c^*$ 上有很小的概率 $\delta$，其余概率都在 $S$ 上。这时 $J=(1-\delta)q_S+\delta q_{\max}$，于是 $q_S-J=-\delta(q_{\max}-q_S)$，$q_{\max}-J=(1-\delta)(q_{\max}-q_S)$。对任意 $j\in S$，

$$
\frac{d}{dt}\log\frac{\pi(c^*)}{\pi(j)}=\dot\theta_{c^*}-\dot\theta_j=\eta\big[\delta\,(q_{\max}-J)-\pi(j)\,(q_S-J)\big]=\eta\,\delta\,(q_{\max}-q_S)\big[(1-\delta)+\pi(j)\big]>0 .
$$

$c^*$ 相对 $S$ 中每个类别的比值都在增长，概率会离开 $S$，所以这个极限不稳定。

因此唯一稳定的终点是把概率集中在 $\arg\max_cq_c$ 上。从任意内部初值出发、用精确梯度时确实收敛到这里，Mei 等人（2020）关于 softmax 策略梯度全局收敛的结果给出了证明。

**KL 最优解。** 第 4.1 节推导的第一、二步从未用到动作只有两个，对 $K$ 个类别逐字成立：$\pi^*(c)=\pi_{\text{ref}}(c)\,e^{q_c/\beta}\big/\sum_b\pi_{\text{ref}}(b)\,e^{q_b/\beta}$。任意两类的对数比为

$$
\log\frac{\pi^*(c)}{\pi^*(c')}=\log\frac{\pi_{\text{ref}}(c)}{\pi_{\text{ref}}(c')}+\frac{q_c-q_{c'}}{\beta}.
$$

**3 和 8 的例子。** 此时 $q_3=1-\mathrm{FN}$，$q_8=\rho$，其他数字 $q=0$。

* 无 KL：终点是 $q$ 最大的类别。$\rho<1-\mathrm{FN}$ 时是 3，$\rho>1-\mathrm{FN}$ 时是 8。FN = 0.2、$\rho=0.9$ 时 $q_8=0.9>q_3=0.8$。
* 有 KL：对任意其他错误数字 $k$，$\log\frac{\pi^*(8)}{\pi^*(k)}=\log\frac{\pi_{\text{ref}}(8)}{\pi_{\text{ref}}(k)}+\frac{\rho}{\beta}$，即 8 与 $k$ 的概率比是参考策略中的 $e^{\rho/\beta}$ 倍。这就是“8 会比其他错误数字多保留一些概率质量”。

</details>

<div class="key" id="r7">

奖励模型把某个错误类别排在正确类别之前（$q_{\text{错}}>q_{\text{对}}$）时，策略会收敛到那个错误类别。

</div>

**样本相关的错误。** 对生成模型，“动作”是一张图像，错误率是一个函数 $\mathrm{FP}(x)$，不再是常数。此时 $\mathbb E[R\mid x]$ 不再是真实奖励的仿射函数，最大值点也可能不同：在错误图像内部，策略可以向奖励模型最容易误判的那些图像移动。这就是奖励攻击（reward hacking）。前面的结论都依赖“给定对错，噪声与 $x$ 无关”，所以都不能排除它。

<details class="derive"><summary>推导：样本相关错误下的期望奖励</summary>

对单个样本 $x$ 重复第 1 节的计算，只是把常数 FP、FN 换成 $\mathrm{FP}(x)$、$\mathrm{FN}(x)$：

* $x$ 错误：$\mathbb E[R\mid x]=P(R=1\mid x)=\mathrm{FP}(x)$；
* $x$ 正确：$\mathbb E[R\mid x]=1-\mathrm{FN}(x)$。

合起来 $\mathbb E[R\mid x]=\mathrm{FP}(x)+\big(1-\mathrm{FP}(x)-\mathrm{FN}(x)\big)\,r(x)$。截距和斜率都随 $x$ 变化，所以它不再是 $r(x)$ 的仿射函数；常数基线只能减掉常数，减不掉随 $x$ 变化的截距 $\mathrm{FP}(x)$。在错误图像之间，期望奖励的差异全部来自 $\mathrm{FP}(x)$，所以策略梯度会把概率从 $\mathrm{FP}(x)$ 小的错误图像移向 $\mathrm{FP}(x)$ 大的错误图像。如果某个错误图像的 $\mathrm{FP}(x)$ 超过某些正确图像的 $1-\mathrm{FN}(x')$，期望奖励的最大值点甚至可以落在错误图像上。

</details>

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

**模型。** 对某一个坐标，把单步随机梯度写成 $g=\Delta\,\bar g+\xi$：$\bar g$ 是干净奖励下的期望梯度，噪声让期望梯度乘以 $\Delta$（结论 2）；$\xi$ 是均值为零、方差为 $\sigma^2$ 的随机部分。这里假设 $\sigma^2$ 有没有奖励噪声都差不多。理由是 Flow-GRPO 和归一化 NFT 都在组内标准化奖励：只要组内标准差不为零，每组优势的平方和 $\sum_iA_i^2=\sum_i(R_i-\bar R)^2/\operatorname{std}^2=G-1$ 是固定的，与奖励噪声无关，梯度随机部分的大小因此基本不变。

**Adam 的步长。** Adam 维护梯度的指数滑动平均 $m$ 和梯度平方的指数滑动平均 $v$（逐坐标）。衰减率接近 1 时（默认 0.9 和 0.999），它们近似为期望：

$$
m\approx\mathbb E[g]=\Delta\,\bar g,\qquad v\approx\mathbb E[g^2]=(\mathbb E[g])^2+\operatorname{Var}(g)=\Delta^2\bar g^2+\sigma^2 .
$$

不计学习率，步长为

$$
\frac{m}{\sqrt v}\approx\frac{\Delta\,\bar g}{\sqrt{\Delta^2\bar g^2+\sigma^2}} ,
$$

干净奖励（$\Delta=1$）时为 $\bar g/\sqrt{\bar g^2+\sigma^2}$。相对速度是两者之比：

$$
\kappa=\frac{\Delta\,\bar g\big/\sqrt{\Delta^2\bar g^2+\sigma^2}}{\bar g\big/\sqrt{\bar g^2+\sigma^2}}=\Delta\sqrt{\frac{\bar g^2+\sigma^2}{\Delta^2\bar g^2+\sigma^2}} .
$$

**两个极端。**

* 噪声小（$\sigma\ll\Delta|\bar g|$）：根号里约为 $\bar g^2/(\Delta^2\bar g^2)=1/\Delta^2$，$\kappa\approx1$。步长约为 $\operatorname{sign}(\bar g)$，与 $\Delta$ 无关，没有减速。
* 噪声大（$\sigma\gg|\bar g|$）：根号里约为 $\sigma^2/\sigma^2=1$，$\kappa\approx\Delta$。步长约为 $\Delta\bar g/\sigma$，与 SGD 一样正比于 $\Delta$。

**一般情形。** 对 $0<\Delta\le1$，$\kappa^2=\Delta^2(\bar g^2+\sigma^2)/(\Delta^2\bar g^2+\sigma^2)$，并且

* $\kappa^2\le1\iff\Delta^2\bar g^2+\Delta^2\sigma^2\le\Delta^2\bar g^2+\sigma^2\iff\Delta^2\le1$，成立；
* $\kappa^2\ge\Delta^2\iff\bar g^2+\sigma^2\ge\Delta^2\bar g^2+\sigma^2\iff\Delta^2\le1$，也成立。

所以 $\Delta\le\kappa\le1$：Adam 下的相对速度介于 SGD 的预测 $\Delta$ 和 1 之间，减速比 $\Delta$ 小。梯度裁剪在梯度范数经常超过阈值时把更新换成 $g/\|g\|$，同样除掉了梯度的整体尺度，效果类似。

**终点不受影响。** $m/\sqrt v=0$ 当且仅当 $m=0$，即期望梯度为零，这和 SGD 的不动点相同。有 KL 时期望梯度包含 KL 项，结论不变。所以无论有没有 KL，Adam 只改变到达终点的速度，不改变终点。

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

<details class="derive"><summary>推导：EMA 下每次迭代的放大量</summary>

第 5.4 节的递推假设每次更新后旧模型整个换成 $v^*$。实验里旧模型按 $v_{\text{old}}\leftarrow0.9\,v_{\text{old}}+0.1\,v$ 更新。若训练模型在一次迭代内到达 $v^*$，旧模型的误差变为

$$
\varepsilon_{k+1}=0.9\,\varepsilon_k+0.1\Big[(1-c)\,\varepsilon_k-\tfrac{2}{\lambda}C\Big]=(1-0.1c)\,\varepsilon_k-\tfrac{0.2}{\lambda}C ,
$$

每次迭代的放大因子是 $1-0.1c$。对小的 $|c|$，泰勒展开 $\log(1+x)\approx x$ 给出 $\log(1-0.1c)\approx-0.1c$ 和 $0.1\log(1-c)\approx-0.1c$，两者一阶相同，所以每项取 $0.1\log|1-c|$。例如 $\bar r=0.42$、$\lambda=1$ 时 $c=-0.16$：$\log1.016\approx0.0159$，$0.1\log1.16\approx0.0148$。指数用后一种写法只是为了简单，两者只差高阶项。

</details>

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
* **崩塌的速度。** 我预测 FN = 0.45 会更早崩塌，因为 $\bar r$ 在 ½ 以下停得更久，但起始时间与 FN = 0.3 相同。放大指数衡量的是不稳定区间持续多久，不是区间内误差增长多快；FN = 0.45 的 $\bar r$ 更低、起始时间却相同，说明后者不只取决于 $\bar r$。
* **$\lambda\neq1$ 时的指数。** 此时稳定条件是 $0<c<2$，指数应同时计入 $c<0$ 和 $c>2$。这样算能给出正确的起始先后（指数超过 5 的时刻：$\lambda$ = 0.1 时第 20 次迭代，0.3 时第 40 次，1 时第 100–110 次），但不能预测严重程度：一个 $\lambda$ = 0.3 的种子指数达到 10，仍然健康。它是预警信号，不是阈值。
* **Adam 的作用**（第 7.3 节）和**归一化奖励在稀疏正样本下的轻微放大**（第 5.5 节）都还没有实验验证。
