---
tocDepth: 3
title: "改采样，还是改权重"
description: "扩散和 flow 模型训练时，可以通过 timestep 的采样分布或 loss 权重来强调某些噪声水平。两者在期望上等价，差别在梯度的二阶矩。本文推导这一点，用一个能算出最优解的玩具实验验证，并逐一查看 SD3、FLUX、Wan、HunyuanVideo、Open-Sora、JiT、BAGEL 等模型的训练代码是怎么做的。"
---

扩散模型和 flow 模型的训练循环里，每一步都要做两件事：抽一个噪声水平，算这个噪声水平上的回归误差。想让模型更重视某些噪声水平，有两个地方可以下手：

- **改采样**（timestep reweighting）：让这些噪声水平被抽到得更频繁。
- **改权重**（loss reweighting）：照常抽样，抽到这些噪声水平时把 loss 乘大一点。

两种写法在代码里都很常见。SD3 用 logit-normal 分布抽 timestep；EDM 给每个噪声水平乘一个 $\lambda(\sigma)$；DiffSynth-Studio 训练 Wan 时两种同时用；CogVideoX 的代码里也有一行 `weights = 1 / (1 - alphas_cumprod)`，但它其实什么都没有改（第 2 节会解释）。

这些写法在期望上是等价的，那为什么还会有区别？哪些设计是推导出来的，哪些是调出来的？

文中带框的是主要结论，推导默认折叠，点开可看。

<div class="note">

**先说结论**

1. 两种写法优化的是同一个目标，只依赖乘积 $p\cdot w$（[结论 1](#r1)）。
2. 换一个空间算 MSE 就等于乘了一个依赖 $\sigma$ 的权重，读代码里的权重前要先换算到同一个空间（[结论 2](#r2)）。
3. 权重的本职是对齐各噪声水平的梯度量级，大部分可以推出；采样分布的本职是分配算力，主要靠经验（[结论 3](#r3)）。shift 就是平移 logit 均值（[结论 4](#r4)）。
4. 两者的区别只在梯度估计的二阶矩：用权重实现一个分布，梯度噪声大约是用采样实现的 $1/\text{ESS}$ 倍（[结论 5](#r5)）；Adam 下有效步长还会相应缩小（[结论 6](#r6)）。
5. 玩具实验里，loss reweighting 恰好等价于把 batch 缩小到 ESS 倍，调学习率补不回来（[结论 7](#r7)）。所以能用采样实现的强调，就不要用权重实现。

</div>

第 6 节用一个凸的玩具问题验证这些结论。在这个问题里，最优解和目标函数值都能精确算出。附录 A 列出了 30 多个开源模型训练代码里的实际做法，每条都附了固定 commit 的代码链接。

**记号。** 本文用 $\sigma\in[0,1]$ 表示噪声占比，$\sigma=1$ 是纯噪声：

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon,\qquad v=\epsilon-x .
$$

这和 SD3、FLUX、diffusers 的约定一致。Wan 论文、JiT、SenseNova 等用 $t=1$ 表示干净图，读它们的代码时要换成 $\sigma=1-t$。附录 A 的表里标出了每个代码库的方向。

## 1. 同一个目标的两种写法

把训练目标写成

$$
\mathcal L(\theta)=\mathbb E_{\sigma\sim p}\big[\,w(\sigma)\,\ell_\theta(\sigma)\,\big],\qquad
\ell_\theta(\sigma)=\mathbb E_{x,\epsilon}\,\big\|f_\theta(x_\sigma,\sigma)-y\big\|^2 ,
$$

其中 $p$ 是采样分布，$w$ 是 loss 权重，$y$ 是回归目标。定义 $Z=\mathbb E_p[w]$ 和 $q(\sigma)=p(\sigma)w(\sigma)/Z$，就有

$$
\mathcal L(\theta)=\int p(\sigma)w(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\int q(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\cdot\mathbb E_{\sigma\sim q}\big[\ell_\theta(\sigma)\big].
$$

<div class="key" id="r1">

目标函数只依赖乘积 $p\cdot w$。“从 $p$ 抽样、乘 $w$”和“从 $q\propto p\,w$ 抽样、不加权”优化的是同一个函数，期望梯度只差一个常数 $Z$，所以最优解和期望更新方向都相同。

</div>

$Z$ 就是权重的平均值，它只影响梯度的整体大小。比如权重平均是 2，加权写法算出的梯度就是另一种写法的 2 倍，相当于学习率翻了一倍。用 SGD 时，把学习率除以 $Z$ 就补回来了。用 Adam 时连这一步都不用做：Adam 会把梯度除以它自己的历史大小，梯度整体乘 2，分子分母一起乘 2，更新不变（5.3 节细讲）。

这个结论不是新的。SD3 论文的式 (18) 就写了：从某个分布抽 timestep，等价于均匀抽 timestep 再乘一个权重。VDM（Kingma et al., 2021）和 Kingma & Gao（2023）从变分下界的角度得到了同样的结论：噪声调度不改变要优化的目标，只改变训练时梯度的噪声大小。

既然目标一样，两种写法到底差在哪？差在每一步算出来的梯度有多"抖"。两种写法的梯度平均下来完全相同，但单步的随机波动大小不同，数学上就是梯度的二阶矩不同。第 5 节专门算这个。在那之前，先把代码里的"权重"看清楚，因为很多权重并不是看上去那样。

## 2. 参数化里藏着的权重

网络可以预测 $\epsilon$、$x$ 或 $v$，三者之间是线性换算。若网络输出 $\hat v$，则

$$
\hat x=x_\sigma-\sigma\hat v,\qquad \hat\epsilon=x_\sigma+(1-\sigma)\hat v ,
$$

于是同一个预测在三个空间里的误差满足

$$
\|\hat x-x\|^2=\sigma^2\,\|\hat v-v\|^2,\qquad
\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\,\|\hat v-v\|^2 .
$$

<details class="derive"><summary>推导</summary>

由 $x_\sigma=(1-\sigma)x+\sigma\epsilon$ 和 $v=\epsilon-x$，把 $\epsilon=x+v$ 代入第一式得 $x_\sigma=x+\sigma v$，即 $x=x_\sigma-\sigma v$；再由 $\epsilon=x+v$ 得 $\epsilon=x_\sigma+(1-\sigma)v$。网络的预测 $\hat x$、$\hat\epsilon$ 按同样的式子由 $\hat v$ 得到，两式相减：$\hat x-x=-\sigma(\hat v-v)$，$\hat\epsilon-\epsilon=(1-\sigma)(\hat v-v)$，取平方即得。

</details>

下面三个例子都来自真实代码。

**x 预测，v 空间算 loss。** JiT（Li & He, 2025）让网络直接输出 $\hat x$，再换算成 $\hat v=(\hat x-x_\sigma)/\sigma$ 去和 $v$ 比较：

```python
x_pred = self.net(z, t.flatten(), labels_dropped)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)   # JiT 里 1 - t 就是 σ
loss = (v - v_pred) ** 2
```

按上面的换算，这相当于给 x-MSE 乘了 $1/\sigma^2$，σ 越小放大越多，σ→0 时会趋于无穷。代码用 `clamp_min(t_eps)` 把分母截在 0.05 以上，所以放大倍数最多是 $1/0.05^2=400$。SenseNova-U1/U1.5 的生成损失几乎逐行沿用了这个写法。这个权重有明确的理由：$\sigma\to0$ 时 $x_\sigma\approx x$，x 误差天然趋于零，不放大的话，模型学不到最后一点细节。

**v 预测，x 空间算 loss。** diffusers 的 SD3 训练脚本默认 `precondition_outputs=1`：把网络输出的 $\hat v$ 换成 $x_\sigma-\sigma\hat v$，再和 $x$ 比较。按上面的换算，这等于给 v-MSE 乘了 $\sigma^2$。这个权重没有写在任何 `weighting` 变量里，但默认就开着。

**看起来是权重，其实抵消了。** CogVideoX 的微调代码用 DDPM 的 v-prediction，把网络输出换成 $\hat x_0$ 后计算

```python
weights = 1 / (1 - alphas_cumprod[timesteps])
loss = torch.mean((weights * (latent_pred - latent) ** 2).reshape(batch_size, -1), dim=1)
```

在 VP 路径上，$\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$，所以 $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$。乘上 $1/(1-\bar\alpha)$ 之后，恰好是不加权的 v-MSE。NVIDIA Cosmos-Predict2 的 $(1+\sigma)^2/\sigma^2$ 也是同样的情况：它乘在 $\hat x_0$ 误差上，正好抵消换算因子。

<details class="derive"><summary>推导：VP 路径上的换算</summary>

VP 路径为 $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$，v-prediction 的目标是 $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$。直接验证

$$
\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,v=\bar\alpha\,x_0+(1-\bar\alpha)\,x_0=x_0 ,
$$

所以 $\hat x_0=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v$，两式相减得 $\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$。

</details>

<div class="key" id="r2">

换一个空间算 MSE，就等于乘了一个依赖 $\sigma$ 的权重：x 误差是 v 误差乘 $\sigma^2$，ε 误差是 v 误差乘 $(1-\sigma)^2$。读代码里的权重之前，要先把 loss 换算到同一个空间（比如 v 误差），否则容易把参数化的换算当成设计选择，或者漏掉藏在参数化里的真实权重。

</div>

## 3. 权重的本职：对齐量级

既然权重和采样在期望上可以互换，为什么还需要权重？因为它能做一件采样做不到的事：**改变单个样本梯度的大小**。

EDM（Karras et al., 2022）是第一个把这件事说清楚的。它的去噪器写成 $D=c_\text{skip}(\sigma)\,x+c_\text{out}(\sigma)\,F_\theta$，loss 权重取

$$
\lambda(\sigma)=\frac{\sigma^2+\sigma_\text{data}^2}{(\sigma\,\sigma_\text{data})^2}=\frac{1}{c_\text{out}(\sigma)^2}.
$$

于是 $\lambda\cdot c_\text{out}^2=1$，网络原始输出 $F_\theta$ 上的有效权重恒为 1。论文的理由是，这样在训练开始时各噪声水平的 loss 量级相当。这本质上是**预条件**：让每个噪声水平对共享参数的拉力处在同一个量级。

EDM2（Karras et al., 2024）指出，这种平衡只在初始化时成立。训练开始以后，各噪声水平的梯度大小会以不受控的方式漂移。它的修正是给每个 $\sigma$ 学一个不确定度 $u(\sigma)$，loss 变成 $\lambda(\sigma)\,\ell/e^{u(\sigma)}+u(\sigma)$。最优时 $e^{u}$ 等于该噪声水平的平均加权 loss，相当于把每个噪声水平的 loss 归一化。EDM2 还把 Adam 的 $\beta_2$ 从 0.999 降到 0.99，理由是让 Adam 更快适应梯度大小的变化。第 5 节会再回到这一点。

<details class="derive"><summary>推导：为什么 e^u 会等于平均 loss</summary>

记 $L(\sigma)=\mathbb E[\lambda(\sigma)\,\ell]$。对 $u$ 求导：$-L\,e^{-u}+1=0$，所以最优的 $e^{u}=L$。此时对网络参数的梯度是 $\nabla_\theta L/e^{u}=\nabla_\theta L/L$，每个噪声水平的 loss 都被除以它自己的当前大小。

</details>

在 rectified flow 里，v-loss 本身就做了这件事。$v=\epsilon-x$，而 $\epsilon$ 与 $x$ 独立，所以

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x),
$$

与 $\sigma$ 无关，回归目标在所有噪声水平上尺度相同。这解释了为什么附录 A 里几乎所有 flow-matching 代码库都令 $w=1$：目标尺度已经对齐了，没有必要再加权重。JiT 和 SenseNova 的 $1/\sigma^2$ 也可以从这个角度理解：它把 x 预测的误差换算回尺度恒定的 v 空间。

<div class="key" id="r3">

loss 权重的本职是让各噪声水平的梯度量级相当（预条件）。它应该取什么，由参数化和回归目标的尺度决定，大部分可以推导。rectified flow 的 v 目标尺度本来就与 $\sigma$ 无关，所以通常令 $w=1$。

</div>

## 4. 采样的本职：分配算力

量级对齐以后，各噪声水平的梯度大小相当，但它们并不同样值得学：

- $\sigma$ 很小时，$x_\sigma\approx x$，网络几乎只要做恒等映射，没什么可学的。
- $\sigma$ 很大时，最优预测接近数据均值，信息量也很少。
- 中间段决定构图和语义，loss 的可下降空间最大。

EDM 论文的图 5a 给出了直接的观察：训练后 loss 只在中间段的 $\sigma$ 上明显下降，于是它把 $\ln\sigma$ 的采样分布拟合到这一段，即 $\ln\sigma\sim\mathcal N(-1.2,\,1.2^2)$。SD3 系统比较了 uniform、logit-normal、mode 和 cosmap 几种采样分布，rf/lognorm(0, 1) 综合排名最好。这些参数是**调出来的**：有道理支撑，但没有闭式解。

### 4.1 shift 就是平移 logit 均值

几乎所有现代代码都会在采样之后再做一次 shift：

$$
\operatorname{shift}_s(\sigma)=\frac{s\,\sigma}{1+(s-1)\,\sigma}.
$$

它看起来是一个额外的非线性变换，但在 logit 空间里只是平移：

$$
\operatorname{logit}\big(\operatorname{shift}_s(\sigma)\big)=\operatorname{logit}\sigma+\ln s .
$$

<details class="derive"><summary>推导</summary>

$1-\operatorname{shift}_s(\sigma)=\dfrac{1+(s-1)\sigma-s\sigma}{1+(s-1)\sigma}=\dfrac{1-\sigma}{1+(s-1)\sigma}$，所以

$$
\frac{\operatorname{shift}_s(\sigma)}{1-\operatorname{shift}_s(\sigma)}=\frac{s\,\sigma}{1-\sigma},
$$

两边取对数即得。FLUX 的写法 $e^\mu/(e^\mu+1/\sigma-1)$ 分子分母同乘 $\sigma$，得 $e^\mu\sigma/(1+(e^\mu-1)\sigma)$，就是 $s=e^\mu$ 的 shift。

</details>

<div class="key" id="r4">

shift $s$ 在 logit 空间里是平移 $\ln s$：logit-normal$(m,\,\text{std})$ 经过 shift $s$ 之后就是 logit-normal$(m+\ln s,\,\text{std})$。shift 和 logit 均值是同一个旋钮。

</div>

FLUX.1 Kontext 技术报告的附录 A.2 也写明了这一点。FLUX 的动态 shift 就是 $s=e^\mu$。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-shift-mobile.svg" /><img src="/figures/tw-shift.svg" alt="左图：logit-normal(0,1) 在噪声水平 σ 上的密度，以及 shift 3 和 shift 8 之后的密度，后两者依次向纯噪声一端集中。右图：同样三个分布画在 logit σ 轴上，是三条形状相同、只是平移了 ln 3 和 ln 8 的高斯曲线。" width="1200" height="403" loading="lazy" /></picture>
<figcaption>shift 在 σ 轴上看是把分布推向噪声端，在 logit 轴上看只是把高斯平移 ln s。</figcaption>
</figure>

### 4.2 分辨率和帧数：三种写法，一个旋钮

分辨率越高，相邻像素越冗余，同一个 $\sigma$ 下图像越“看得清”，所以需要更多噪声。SD3 用一个常数图像的论证推出：分辨率从 $n$ 个像素变到 $m$ 个像素时，shift 应取 $\sqrt{m/n}$。从 256² 到 1024² 理论值是 4，论文实际用的是 3。

<details class="derive"><summary>推导：常数图像论证</summary>

设图像所有像素都等于同一个值 $c$。每个像素的观测是 $z_i=(1-\sigma)c+\sigma\epsilon_i$，用 $n$ 个像素的平均估计 $c$，误差的标准差是 $\dfrac{\sigma}{(1-\sigma)\sqrt n}$。要让 $m$ 个像素时的不确定性和 $n$ 个像素时一样，需要

$$
\frac{\sigma_m}{1-\sigma_m}=\sqrt{\frac mn}\cdot\frac{\sigma_n}{1-\sigma_n},
$$

也就是 logit 平移 $\ln\sqrt{m/n}$。由结论 4，这正是 $s=\sqrt{m/n}$ 的 shift。

</details>

附录 A 里的代码把同一个想法写成了三种形式：

- **直接 shift**：SD3/SD3.5 静态 3；FLUX 推理按 token 数线性插值 $\mu$（256 token 时 0.5，4096 token 时 1.15，即 $s$ 从 1.65 到 3.16）；Open-Sora 2.0 训练时用 $s=\text{res\_lin}(\text{tokens})\cdot\sqrt{T}$，把帧数也算进去；LTX-2 按总 token 数调 logit 均值。
- **放大噪声**：JiT 和 SenseNova 不做 shift，而是把噪声乘一个系数 $c$：$(1-\sigma)x+c\,\sigma\epsilon$。信号与噪声幅度之比从 $(1-\sigma)/\sigma$ 变成 $(1-\sigma)/(c\sigma)$，SNR 除以 $c^2$，相当于 $\sigma/(1-\sigma)$ 乘 $c$，即 logit 均值移动 $\ln c$。SenseNova 发布的启动脚本里取 $c=\sqrt{L/64}$，$L$ 是图像 token 数。它的基础采样分布沿用 JiT：在 JiT 的方向（$t=1$ 为干净）上是 logit-normal(−0.8, 0.8)。$L=4096$ 时 $c=8$，相当于把 logit 均值再向噪声端平移 $\ln 8\approx2.08$，变成 −2.88，采样到的干净占比中位数只有约 0.05。区别在于网络输入的幅值也变了，所以 SenseNova 额外加了一个 noise-scale embedding 告诉网络当前的 $c$。
- **缩放 $\sigma$**：Cosmos-Predict2 对视频把 EDM 的 $\sigma$ 乘以 $\sqrt{24}$，等价于 shift 约 4.9。

Wan 2.2 的 MoE 是这个思路的极端形式：高噪声专家和低噪声专家在 $\sigma$ 轴上一刀切开，各自只在自己那一段上训练，也就是两个截断的采样分布。

**这一层主要靠经验**：分布的形状和参数都是对比实验选出来的，推导只给出方向和大致的量级。

## 5. 期望之外：二阶矩

现在回到第 1 节留下的问题。期望梯度相同，两种写法的区别在哪里？

### 5.1 两个估计量的方差

记单个样本、未加权的梯度为 $g_\theta(\sigma)$（它还依赖随机的 $x$ 和 $\epsilon$），并令 $r(\sigma)^2=\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2$，即噪声水平 $\sigma$ 处梯度的均方大小。两种写法的单样本二阶矩分别是

$$
\begin{aligned}
\text{A：从 } q \text{ 抽样，乘 } Z\quad &M_A=Z^2\,\mathbb E_{q}[r^2]=Z\,\mathbb E_p[w\,r^2],\\
\text{B：从 } p \text{ 抽样，乘 } w\quad &M_B=\mathbb E_p[w^2\,r^2].
\end{aligned}
$$

<details class="derive"><summary>推导</summary>

A 的单样本估计量是 $Z\,g_\theta(\sigma)$，$\sigma\sim q$，所以 $M_A=Z^2\,\mathbb E_q[r^2]=Z^2\int\frac{p\,w}{Z}r^2=Z\,\mathbb E_p[w\,r^2]$。B 的估计量是 $w(\sigma)\,g_\theta(\sigma)$，$\sigma\sim p$，所以 $M_B=\mathbb E_p[w^2r^2]$。两者的期望都是 $\mathbb E_p[w\,\nabla\ell]$。

</details>

在最优解附近，平均梯度为零，二阶矩就是方差，它决定了 SGD 最后的噪声水平。

如果 $r(\sigma)$ 不怎么随 $\sigma$ 变化，那么

$$
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{\mathbb E_p[w]^2}=\frac{1}{\text{ESS}},\qquad
\text{ESS}=\frac{(\mathbb E_p w)^2}{\mathbb E_p[w^2]}\le1 .
$$

ESS 是重要性采样里的有效样本比例。权重越不均匀，ESS 越小，同样 batch 大小下的梯度噪声越大。均匀采样再乘 logit-normal(0, 1) 的密度作权重，ESS 是 0.78；目标分布越尖，ESS 越小：SD3 加 shift 3 时是 0.56，SenseNova 在 $L=1024$ 时等价的分布只有 0.23。

<div class="key" id="r5">

用权重实现一个分布（B），单样本梯度的二阶矩是用采样实现（A）的约 $1/\text{ESS}$ 倍，其中 $\text{ESS}=(\mathbb E_pw)^2/\mathbb E_p[w^2]\le1$。这在各噪声水平梯度大小 $r(\sigma)$ 相近时成立。

</div>

但"把权重全部挪进采样"也不是最优的。在所有无偏的采样分布 $\tilde q$ 中，二阶矩最小的是

$$
\tilde q^{\,*}(\sigma)\ \propto\ p(\sigma)\,w(\sigma)\,r(\sigma),\qquad M^*=\big(\mathbb E_p[w\,r]\big)^2 .
$$

<details class="derive"><summary>推导</summary>

从 $\tilde q$ 抽样、乘 $p\,w/\tilde q$ 的估计量是无偏的，二阶矩为

$$
M(\tilde q)=\mathbb E_{\tilde q}\Big[\Big(\frac{p\,w}{\tilde q}\Big)^2r^2\Big]=\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma .
$$

由 Cauchy–Schwarz，$\big(\int p\,w\,r\big)^2=\big(\int\frac{p\,w\,r}{\sqrt{\tilde q}}\sqrt{\tilde q}\big)^2\le\int\frac{p^2w^2r^2}{\tilde q}\cdot\int\tilde q=M(\tilde q)$，当 $\tilde q\propto p\,w\,r$ 时取等。A 和 B 都是这个估计量的特例（$\tilde q=q$ 和 $\tilde q=p$），所以 $M^*\le M_A$，$M^*\le M_B$。

</details>

最优分布还要乘上各噪声水平的梯度大小 $r(\sigma)$，而通常的 loss 权重设计都不考虑这一项。只有 $r$ 近似为常数时，A 才是最优的。

历史上的证据都指向同一个方向：

- Improved DDPM（Nichol & Dhariwal, 2021）直接优化变分下界时噪声太大，于是按 $p_t\propto\sqrt{\mathbb E[L_t^2]}$ 对 timestep 做重要性采样，权重随之变成 $1/p_t$。
- Song et al.（2021）的似然加权训练中，均匀抽样再乘权重时 loss 方差是 98.48；改成按权重抽样后降到 0.068（CIFAR-10）。
- Hang et al.（2024）的附录 A.6 做了最直接的对比：同一个 Cosine-Ply 分布，用来采样时 FID-10K 是 **7.98**，改写成 loss 权重是 **8.88**。
- Kim et al.（2025）测得不同 timestep 的梯度方差相差可达约 100 倍，与上面最优分布里 $r(\sigma)$ 的作用一致。

### 5.2 一个真实的例子：两种重加权在同一个轴上打架

DiffSynth-Studio 是 ModelScope 的训练框架，也是 Wan 和 Qwen-Image 事实上的训练代码（官方仓库只有推理代码）。它训练 Wan 时两种手段同时开着：

```python
# diffsynth/diffusion/flow_match.py：网格先做 shift 5
sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
# 再定义一个钟形权重，两端为 0，均值为 1
y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
bsmntw_weighing = (y - y.min()) * (steps / (y - y.min()).sum())
# diffsynth/diffusion/loss.py：均匀抽一个网格下标，loss 乘权重
timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
loss = loss * pipe.scheduler.training_weight(timestep)
```

在 shift 5 的网格上均匀抽下标，相当于 $u\sim U(0,1)$、$\sigma=5u/(1+4u)$。反解得 $u=\sigma/(5-4\sigma)$，$du/d\sigma=5/(5-4\sigma)^2$，所以采样密度是 $p(\sigma)\propto 5/(5-4\sigma)^2$，纯噪声一端是干净一端的 25 倍。钟形权重却在 $\sigma=1$ 处为零。两者叠加的结果见下图。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-diffsynth-mobile.svg" /><img src="/figures/tw-diffsynth.svg" alt="左图：DiffSynth 训练 Wan 时的采样密度从 σ=0 的 0.2 单调上升到 σ=1 的 5，钟形 loss 权重在 σ=0.5 处最大、两端为 0，两者乘积的峰在 σ 约 0.77。右图：按 σ 分成 10 个区间，最后一个区间 [0.9, 1.0) 拿到 36% 的样本，但只占 10% 的有效权重；权重的 ESS/N 为 0.69。" width="1200" height="403" loading="lazy" /></picture>
<figcaption>DiffSynth 训练 Wan 时，采样把 batch 推向纯噪声端，权重又把那一端的梯度压回去。</figcaption>
</figure>

$\sigma\in[0.9,1.0)$ 这一段拿到了 **36% 的样本，却只占 10% 的有效权重**；权重的 ESS 是 0.69，也就是约 31% 的 batch 被浪费了。同样的有效分布 $p\cdot w$（峰在 $\sigma\approx0.77$）完全可以直接采样得到，不浪费任何样本。

### 5.3 Adam 的二阶矩

上面的分析针对 SGD。多数大模型用 Adam，它的更新是

$$
\Delta\theta=-\eta\,\frac{\hat m}{\sqrt{\hat v}+\varepsilon},
$$

其中 $\hat v$ 是梯度平方的滑动平均。这带来三个后果：

1. **全局缩放无关紧要。** 权重乘任何常数，$\hat m$ 和 $\sqrt{\hat v}$ 同比例变化，更新不变。所以重要的只是 $w(\sigma)$ 的相对形状，归一化常数 $Z$ 无所谓。
2. **方差会压低有效步长。** 粗略地说，$\hat m\approx G$（信号），$\hat v\approx G^2+\operatorname{Var}$，每个坐标的步长约为 $\eta\,|G|/\sqrt{G^2+\operatorname{Var}}$。同样的信号，方差越大，沿信号方向走得越少。B 的方差更大，所以即使学习率相同，它的有效步长也更小。
3. **尖峰会被记很久。** 重尾的权重偶尔产生很大的梯度，$\hat v$ 随之跳高。$\beta_2=0.999$ 的记忆长度约 1000 步，这段时间里有效学习率都被压低。EDM2 把 $\beta_2$ 降到 0.99，正是为了让 Adam 更快适应梯度大小的变化。

<div class="key" id="r6">

用 Adam 时，权重的整体缩放无关紧要，但更大的梯度方差会抬高 $\sqrt{\hat v}$，让有效步长缩小约 $\sqrt{1/\text{ESS}}$ 倍；重尾权重产生的梯度尖峰还会被 $\hat v$ 记很久。

</div>

梯度裁剪（例如 SenseNova 的 `clip_grad_norm=1.0`）发生在 Adam 之前，可以截掉尖峰，但被截断的那一步的方向也被扭曲了。我没有找到专门分析"loss 权重和 Adam 二阶矩如何相互作用"的扩散论文，上面三点是本文的推论，第 6 节用实验验证第 2 点。

### 5.4 曲率不变

最后说明 Hessian 的情况。两种写法的期望 Hessian 都是 $\mathbb E_p[w(\sigma)\,H_\sigma]$，完全相同；条件数、最优解、病态方向也都相同。所以在二次目标上，**两者唯一的区别就是梯度噪声**。这正是下一节的实验要单独隔离出来的量。

## 6. 一个能算出最优解的玩具实验

### 6.1 设定

我想要一个能把"梯度噪声"单独拿出来测的问题，所以选了一个凸的版本：

- **数据**：二维平面上 8 个高斯的混合，路径和目标同本文记号，$x_\sigma=(1-\sigma)x+\sigma\epsilon$，$v=\epsilon-x$。
- **模型**：$\hat v=\phi(x_\sigma,\sigma)^\top\theta$，$\phi$ 是固定的 530 维特征（随机 Fourier 特征加 Legendre 多项式）。目标函数是 $\theta$ 的二次函数，我用 200 万个样本精确算出最优解 $\theta^*$ 和最优值 $J^*$，因此可以直接测量 excess $J(\theta)-J^*$。由 5.4 节，两种写法的 Hessian 完全相同，所以这里观察到的任何差别都只能来自梯度噪声。

我选了四个目标分布 $p^*$，每个都对应一个真实配置：

| 目标分布 | 对应的真实配置 | B 的 ESS |
| :--- | :--- | :--- |
| logit-normal(0, 1) | SD3 默认 | 0.78 |
| shift-5 网格 × 钟形权重 | DiffSynth 训练 Wan | 0.69 |
| logit-normal(ln 3, 1) | SD3 加 shift 3 | 0.56 |
| logit-normal(2.19, 0.8) | SenseNova 在 $L=1024$ 时等价的分布 | 0.23 |

每个目标分布用四种方式实现，它们的梯度期望都相同：

- **A**：从 $p^*$ 采样，不加权（timestep reweighting）。
- **B**：从基础分布采样，乘 $p^*/\text{基础分布}$（loss reweighting）。前三行的基础分布是均匀分布；DiffSynth 那一行就是它本来的实现。
- **C**：从 $\tilde q^{\,*}\propto p^*\cdot r$ 采样，乘 $p^*/\tilde q^{\,*}$。$r(\sigma)$ 在 $\theta^*$ 处测得，所以这是一个"作弊"的理论最优。
- **E**：和 A 一样，但 batch 缩小到 $64\times\text{ESS}$，用来检验"B 等于缩小了 batch 的 A"。

<div class="setup">

batch 64，20000 步；SGD 和 Adam 各扫 5 个学习率，每种实现取它自己最好的学习率；3 个随机种子。指标是最后 10% 步数上 excess $J(\theta)-J^*$ 的平均，种子之间取几何平均。代码和全部结果在 `experiments/timestep_weighting/` 里。

</div>

### 6.2 结果

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-curves-mobile.svg" /><img src="/figures/tw-toy-curves.svg" alt="四个子图对应四个目标分布，纵轴是 Adam 训练下 excess 目标值的对数，横轴是步数的对数。每个子图里，A 和理论最优的 C 两条曲线几乎重合，B 始终在上方；A 用缩小后 batch 的 E 曲线与 B 几乎重合。ESS 越小，B 与 A 的差距越大：SenseNova 那个子图里，最后 B 的 excess 约为 A 的 1.8 倍。" width="1400" height="396" loading="lazy" /></picture>
<figcaption>Adam 下的训练曲线，每种实现取各自最好的学习率。B 和"缩小 batch 的 A"几乎重合。</figcaption>
</figure>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-summary-mobile.svg" /><img src="/figures/tw-toy-summary.svg" alt="左图：最优点处单样本梯度二阶矩相对于 A 的比值。B 的实测值分别是 1.32、1.47、1.81、4.36，1/ESS 的预测值分别是 1.29、1.46、1.77、4.44；C 约为 1。中图：各自最好学习率下，B 的最终 excess 是 A 的倍数，SGD 为 1.06、1.14、1.26、1.65，Adam 为 1.09、1.18、1.18、1.81。右图：B 与缩小 batch 后的 A 之比，全部在 0.97 到 1.04 之间。" width="1500" height="398" loading="lazy" /></picture>
<figcaption>左：梯度噪声与 1/ESS 的预测一致。中：调好学习率也补不回来。右：loss reweighting 等价于把 batch 缩小到 ESS 倍。</figcaption>
</figure>

**梯度噪声与 1/ESS 一致。** 在最优点处，B 的单样本梯度二阶矩是 A 的 1.32、1.47、1.81 和 4.36 倍，5.1 节的预测 1/ESS 是 1.29、1.46、1.77 和 4.44。这个玩具里 $r(\sigma)$ 在 $p^*$ 有质量的区域变化不大，所以简单公式就够用了。

**调学习率补不回来。** 降低学习率可以压低噪声，但收敛也会变慢。每种实现各自调到最好之后，B 的最终 excess 仍是 A 的 1.06 到 1.65 倍（SGD）和 1.09 到 1.81 倍（Adam），ESS 越小差距越大。

**loss reweighting 等价于缩小 batch。** 把 A 的 batch 缩小到 $64\times\text{ESS}$ 之后，它和 B 的比值落在 0.97 到 1.04 之间。

<div class="key" id="r7">

在玩具实验里，用权重实现某个分布，效果等同于用采样实现、但每个 batch 只有 ESS 比例的样本在起作用。各自调到最好的学习率之后，差距仍在（SGD 1.06–1.65 倍，Adam 1.09–1.81 倍），ESS 越小差距越大。

</div>

按这个算法，DiffSynth 训练 Wan 时约 31% 的 batch 白算了；如果有人想用均匀采样加权重去复现 SenseNova 的高分辨率分布，会浪费约 77%。

**Adam 的有效步长按 $\sqrt{1/\text{ESS}}$ 缩小。** 学习率相同时，训练结束时 B 的 $\sqrt{\hat v}$ 平均是 A 的 1.15、1.22、1.34 和 2.06 倍，和 $\sqrt{1/\text{ESS}}$（1.13、1.21、1.33、2.11）几乎相同。这验证了 5.3 节的第 2 点：后期 $\hat v$ 主要由噪声决定，B 的噪声更大，Adam 就自动把步子迈得更小。这也解释了为什么在 SenseNova 那一组，B 的曲线从训练一开始就落后，而不只是最后的噪声水平更高。

**理论最优的 C 在这里没有带来额外好处**，与 A 的比值在 0.97 到 1.02 之间。原因同样是 $r(\sigma)$ 在主要区域近似为常数，此时最优分布退化为 A。真实网络里不同噪声水平的梯度大小可能相差很多（Kim et al. 测到方差相差约 100 倍），按 $p\cdot w\cdot r$ 自适应采样也许有用，但这个玩具无法说明这一点。

**局限。** 这是一个凸的线性模型，两种写法的 Hessian 和最优解都相同，差别被完全隔离到噪声上。深度网络是非凸的，采样分布还会影响训练过程中各噪声水平上的表示是怎么形成的。但第 5 节的方差分析不依赖凸性，batch 等效这个结论应该也适用于真实训练。

## 7. 前沿模型实际怎么做

附录 A 列出了逐个模型的代码。这里先概括。

**大多数代码只改采样。** 主流做法是 logit-normal（通常均值 0、标准差 1）加 shift，令 $w=1$。HunyuanVideo-1.5、Open-Sora 2.0、Open-Sora-Plan 1.5、LTX-2、Cosmos-Predict2.5、Sana、Lumina-Image-2.0、BAGEL、OmniGen2、Show-o2 都是这样。视频模型会把帧数也放进 shift，比如 Open-Sora 2.0 的 $\sqrt{T}$，Cosmos-Predict2 的 $\sqrt{24}$。

**显式的 loss 权重很少见。** 默认开着的只有 EDM/EDM2、DiffSynth（Wan、Qwen-Image）和 Open-Sora-Plan 1.3（Min-SNR-5）。Cosmos-Predict2.5 甚至在代码里断言 `self.weight == "uniform"`。

**Wan 两种都用。** 官方 Wan 2.1/2.2 仓库没有训练代码。论文只说 timestep 从 logit-normal 抽样，没有提 loss 权重。而事实上的训练框架 DiffSynth 用的是 shift-5 网格加钟形权重，与论文描述不一致。

**训练和推理的 shift 经常对不上**：

| 模型 | 训练 shift | 推理 shift |
| :--- | :--- | :--- |
| HunyuanVideo-1.5 | 3 | 5 |
| Show-o2 | 约 1.79（固定 729 token） | 3 |
| BAGEL（代码默认） | 1 | 3 |
| Lumina-Image-2.0 | 动态，1024² 时约 3.16 | 静态 6 |
| Wan 2.2 T2V（DiffSynth） | 5 | 12（官方） |

模型以实际的 $\sigma$ 为条件，所以不一致并不一定是错误：推理时的 shift 决定的是采样步怎么分布，可以单独调。但它说明训练分布和推理步长是两个独立的设计，不应混为一谈。

**有些社区脚本悄悄丢掉或用反了 shift。** diffusers 的 FLUX、Qwen-Image 训练脚本读取的调度器配置是动态 shift，而训练里从不传入分辨率，结果是完全不做 shift。diffusers 的 Lumina2 脚本用反向插值 $(1-\sigma)\epsilon+\sigma x$，$\sigma$ 却取自推向 1 的 shift 网格，结果 shift 把样本推向了干净一端。

把历史连起来看，整个领域一直在**从改权重转向改采样**：DDPM 扔掉了变分下界里的理论权重；Improved DDPM 和 Song et al. 为了降方差，把权重挪进了采样分布；EDM 把两个角色分开，权重负责量级，采样负责算力；SD3 以后，主流代码几乎只改采样。

## 8. 实践建议

1. **先换算到同一个空间再读权重。** 把 loss 写成 v 误差（或 ε 误差）的加权形式，再判断它是真的权重、参数化换算，还是两者抵消。
2. **想强调某段噪声，用采样实现。** 用权重实现，相当于 batch 只剩 ESS 那么多。权重只负责量级对齐，并保持有界，比如 JiT 的截断、Min-SNR 的上限。
3. **不要在同一个轴上叠加采样和权重。** 如果两者都要，先把它们合并成一个有效分布 $p\cdot w/Z$，再直接从这个分布采样。
4. **shift 就是 logit 均值。** 分辨率和帧数的适配可以写成 shift、放大噪声或缩放 $\sigma$，三者等价，选一种即可。
5. **检查时间方向，确认 shift 真的生效。** 第 7 节的两个 bug 都不会报错，只会悄悄改变训练分布。
6. **用 Adam 时留意 $\hat v$ 的尖峰。** 权重重尾时，考虑降低 $\beta_2$，或者干脆改成采样。

## 附录 A：训练代码里的实际做法

核查日期 2026-11-28。"代码"表示读自固定 commit 的源码（未运行）；"论文"表示代码不公开，只能引用论文描述。$\sigma$ 列统一换算成本文约定（$\sigma=1$ 为纯噪声）；"原约定"列标出代码库自己用的方向。"无 shift"指训练时不做 shift。

### A.1 图像模型与训练框架

<div class="table-scroll" role="region" aria-label="图像模型" tabindex="0">

| 模型 / 代码库 | 采样分布 | shift | 显式权重 | 预测 → 目标（隐式权重） | 原约定 | 来源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| diffusers SD3 脚本 | logit-normal(0,1) | 静态 3 | 无；`sigma_sqrt`/`cosmap` 可选，配均匀采样 | v 网络，x 空间 loss ⇒ $\sigma^2\|\Delta v\|^2$ | σ=1 噪声 | [代码](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/src/diffusers/training_utils.py#L366-L408) |
| diffusers FLUX / Qwen-Image 脚本 | 均匀 | 无（动态配置被忽略） | 无 | v | σ=1 噪声 | 代码 |
| diffusers Lumina2 脚本 | 均匀 | 静态 6，但插值反向 ⇒ 推向干净端 | 无 | $x-\epsilon$ | σ=1 干净 | [代码](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/examples/dreambooth/train_dreambooth_lora_lumina2.py#L1380-L1417) |
| kohya sd-scripts（FLUX） | 默认 shift 3 下均匀；可选 sigmoid、`flux_shift` | 静态 3 | 仅 `sigma_scaled` 时 | 默认 `sigma_scaled`，文档推荐 raw | σ=1 噪声 | [代码](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/flux_train_utils.py#L521-L587) |
| ai-toolkit | logit-normal(0,1) 网格 | 默认无 | 钟形表，默认关 | v | σ=1 噪声 | [代码](https://github.com/ostris/ai-toolkit/blob/89680b0e84a6aa0540d44b93025056b128369e54/toolkit/samplers/custom_flowmatch_sampler.py#L131-L145) |
| x-flux | shift 后网格上均匀 | 固定按 1024²（约 3.16） | 无 | v | σ=1 噪声 | [代码](https://github.com/XLabs-AI/x-flux/blob/47495425dbed499be1e8e5a6e52628b07349cba2/train_flux_lora_deepspeed.py#L199-L271) |
| Sana | logit-normal(0,1) | 静态 3（512 和 1024 相同） | `sqrt(1+σ²)/σ` 存在，默认关 | v | σ=1 噪声 | [代码](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75) |
| Qwen-Image（DiffSynth） | 均匀下标 | 训练固定 $\mu=0.8$；推理动态 | **钟形，默认开** | v | σ=1 噪声 | [代码](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/flow_match.py#L462-L472) |
| Lumina-Image-2.0 | logit-normal(0,1) | 训练动态（1024² 时 $\mu=1.15$）；推理静态 6 | 无 | v | t=1 干净 | [代码](https://github.com/Alpha-VLLM/Lumina-Image-2.0/blob/4a4d6f856115db07e8ae127280ebcc3d9f65004e/transport/transport.py#L111-L137) |
| SD3 / SD3.5 | 论文：logit-normal(0,1) | 推理静态 3 | — | v | σ=1 噪声 | 论文；[推理代码](https://github.com/Stability-AI/sd3.5/blob/8565799a3b41eb0c7ba976d18375f0f753f56402/sd3_infer.py#L503-L530) |
| FLUX.1 | 无训练代码 | 推理动态 $\mu$：0.5→1.15 | — | v | σ=1 噪声 | [推理代码](https://github.com/black-forest-labs/flux/blob/802fb4713906133fcbd0d8dc5351620ca4773036/src/flux/sampling.py#L277-L305) |
| Z-Image / HiDream-I1 / HunyuanImage-2.1 | 无训练代码 | 推理静态 6 / 6 或 3 / 5 | — | v | — | 推理代码 |

</div>

### A.2 视频模型

<div class="table-scroll" role="region" aria-label="视频模型" tabindex="0">

| 模型 | 采样分布 | shift | 显式权重 | 预测 → 目标 | 视频特有 | 来源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Wan 2.1（论文） | logit-normal | 未说明 | 无 | v | — | 论文 |
| Wan 2.1/2.2（DiffSynth） | shift 5 网格上均匀下标，每步一个 t | 静态 5；官方推理 5 或 12 | **钟形，默认开** | v | TI2V 首帧干净、t=0、不计 loss；2.2 MoE 两个专家按 σ≈0.875 截断分别训练 | [代码](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/loss.py#L11-L32) |
| HunyuanVideo-1.5 | logit-normal(0,1) | 训练静态 3，验证 5 | 无 | v | I2V 概率 0.3，首帧仍计 loss | [代码](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755) |
| Open-Sora 2.0 | logit-normal(0,1) | **动态**：res_lin(tokens)·$\sqrt T$，训练推理一致 | 无 | v | 条件帧默认仍计 loss | [代码](https://github.com/hpcaitech/Open-Sora/blob/7ad6a96a135feb81f755c84fb391818718f6beb2/scripts/diffusion/train.py#L384-L390) |
| Open-Sora-Plan 1.3 | 分层均匀整数 t | zero-terminal-SNR | **Min-SNR-5** | DDPM v-pred | 按非 padding 帧平均 | [代码](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0491d5789c81105451710bbb2eae6ea63c4fe63c/opensora/train/train_t2v_diffusers.py#L754-L770) |
| Open-Sora-Plan 1.5 | logit-normal(0,1) | 动态（只看空间 token） | 无 | v | — | [代码](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0d7decfc3a9d50060afaae020614d4d4897c509b/mindspeed_mm/models/diffusion/opensoraplanv1_5_scheduler.py#L171-L187) |
| LTX-2 | logit-normal(μ(tokens), 1)，按分位数拉伸，混 10% 均匀 | 动态，μ 0.95→2.05 | 无 | v | 条件 token t=0 且不计 loss | [代码](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py#L77-L134) |
| CogVideoX | 均匀整数 t | logSNR shift（2B 为 3） | $1/(1-\bar\alpha)$，**抵消后等于纯 v-MSE** | v-pred | I2V 通道拼接 | [代码](https://github.com/zai-org/CogVideo/blob/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/finetune/models/cogvideox_t2v/lora_trainer.py#L124-L174) |
| Mochi 1（微调） | 均匀 | 无 | 无 | $x-\epsilon$ | — | [代码](https://github.com/genmoai/mochi/blob/15c9bad662df1fa3e7b53136423695b286484c08/demos/fine_tuner/train.py#L289-L373) |
| Cosmos-Predict2 | $\log\sigma\sim\mathcal N(0,1)$ | 视频 σ×√24（约 shift 4.9） | $(1+\sigma)^2/\sigma^2$，**抵消后等于纯 v-MSE** | v | — | [代码](https://github.com/nvidia-cosmos/cosmos-predict2/blob/661da4774b0ca41d082a0ecbeb47550bcf07e03f/cosmos_predict2/models/video2world_model.py#L440-L452) |
| Cosmos-Predict2.5 | logit-normal(0,1) | 静态 5；代码断言不支持动态 | 断言为 uniform | v | — | [代码](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135) |
| HunyuanVideo 1.0 | 论文：logit-normal | 推理 7（少于 20 步时 17） | 无 | v | — | 论文 |
| MAGI-1 | 论文：logit-normal(0, 0.5) + shift | 约 70% 算力分给最嘈杂的 30% | — | v | — | 论文 |
| Movie Gen / Seedance 1.0 | 论文：logit-normal；Seedance 另有分辨率和时长相关 shift | — | — | v | — | 论文 |

</div>

### A.3 研究代码库与统一多模态模型

<div class="table-scroll" role="region" aria-label="研究代码库与统一模型" tabindex="0">

| 模型 | 采样分布 | shift | 显式权重 | 预测 → 目标（隐式权重） | 其他 | 来源 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EDM | $\ln\sigma\sim\mathcal N(-1.2,1.2^2)$ | — | $\lambda=1/c_\text{out}^2$ | 网络输出上有效权重为 1 | — | [代码](https://github.com/NVlabs/edm/blob/008a4e5316c8e3bfe61a62f874bddba254295afb/training/loss.py#L67-L79) |
| EDM2 | $\ln\sigma\sim\mathcal N(-0.4,1.0)$（512） | — | $\lambda/e^{u(\sigma)}+u$，$u$ 可学 | 同 EDM | — | [代码](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/training_loop.py#L29-L40) |
| SiT | 均匀 | — | 无 | v | — | [代码](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111) |
| REPA | 默认均匀；可选 logit-normal(0,1) | — | 无（名为 `--weighting` 的参数其实改的是采样） | v | REPA 损失 ×0.5 | [代码](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L56-L66) |
| LightningDiT | logit-normal(0,1) | 无 | 无 | v + 余弦损失 | — | [代码](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118) |
| **JiT** | logit-normal，JiT 方向 (−0.8, 0.8)，即 σ 方向 (+0.8, 0.8) | 无；高分辨率放大噪声 | 无 | **x 预测，v loss ⇒ $\|\Delta x\|^2/\max(\sigma,0.05)^2$** | — | [代码](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63) |
| RAE | 截断 logit-normal(0,1) | $s=\sqrt{CHW/4096}\approx6.93$ | 无 | v | — | [代码](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181) |
| **SenseNova-U1/U1.5** | logit-normal，JiT 方向 (−0.8, 0.8) | 启动脚本关闭；噪声 ×$\sqrt{L/64}$ ≈ 平移 $\ln c$ | 无（时间维度） | **x 预测，v loss ⇒ $1/\sigma^2$** | 每 token 权重 $1/\sqrt L$；noise-scale embedding | [代码](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88) |
| BAGEL | logit-normal(0,1) | 代码默认训练 1、推理 3；论文为预训练 1、继续训练 4 | 无 | v | 代码 CE:MSE=1:1，论文为 0.25:1 | [代码](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/modeling/bagel/bagel.py#L190-L192) |
| Show-o2 | logit-normal(0,1) | 训练固定约 1.79；推理 3 | 无 | v | NTP 损失系数 0.2（阶段 1） | [代码](https://github.com/showlab/Show-o/blob/45a5a2de01d1ebd10cd5864d29310a76476cdf23/show-o2/transport/transport.py#L119-L139) |
| OmniGen2 | logit-normal(0,1) | 训练逐图动态（1024² 时 3.16）；推理另一个公式 | 无 | v | — | [代码](https://github.com/VectorSpaceLab/OmniGen2/blob/18e6f9d5271b517fcb32e999f10df943ae9b8f20/omnigen2/transport/transport.py#L127-L156) |
| BLIP3o | 均匀 | 无 | 无 | v | CE:扩散 = 1:1 | [代码](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166) |

</div>

## 参考文献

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
