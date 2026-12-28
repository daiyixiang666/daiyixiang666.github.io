---
tocDepth: 3
widgets: timestep
title: "改采样，还是改权重"
description: "训练扩散和 flow 模型时，想让模型多学某些噪声水平，可以多抽它们，也可以给它们的 loss 乘更大的权重。两种办法平均下来一样，但用权重时梯度更抖。本文解释为什么，用一个能精确计算的小实验验证，并查看 SD3、FLUX、Wan、HunyuanVideo、Open-Sora、JiT、BAGEL 等模型的训练代码实际怎么做。"
---

训练扩散模型和 flow 模型时，每一步做的事情是：随机抽一个噪声水平，给干净图加上这么多噪声，让网络去还原，再算误差。如果你觉得某些噪声水平更重要，想让模型在那里多学一点，有两种办法：

- **改采样**（timestep reweighting）：让这些噪声水平被抽到的次数多一些。
- **改权重**（loss reweighting）：抽样不变，抽到这些噪声水平时，把 loss 乘一个大一点的数。

两种办法在代码里都很常见。SD3 换了抽 timestep 的分布，属于改采样；EDM 给每个噪声水平的 loss 乘一个系数 $\lambda(\sigma)$，属于改权重；DiffSynth-Studio 训练 Wan 时两种一起用。还有些代码看起来改了权重，其实什么都没改，比如 CogVideoX 里的 `weights = 1 / (1 - alphas_cumprod)`，第 2 节会解释。

本文想回答三个问题：这两种办法有没有区别？有的话，区别在哪？各个模型里的那些权重和分布，哪些是推出来的，哪些是试出来的？

文中带框的是主要结论，推导默认折叠，点开可看。

<div class="note">

**先说结论**

1. 两种办法优化的是同一个目标。真正起作用的是"抽样频率 × 权重"这个乘积，怎么拆成两部分不影响目标（[结论 1](#r1)）。
2. 很多权重藏在网络的输出形式里：网络预测 x 还是预测 v，loss 就差一个随噪声水平变化的系数。读代码时要先换算清楚（[结论 2](#r2)）。
3. 权重适合用来让各噪声水平的平均 loss 落在同一个量级，这部分大多能推出来。这里要一样的是均值：固定一个噪声水平，对图像和噪声取平均、乘完权重后的那个数；它不是 loss 的方差，也不必严格相等。采样适合用来决定在哪些噪声水平上多花训练量，这部分主要靠实验（[结论 3](#r3)）。常见的 shift 操作，其实就是把抽样分布整体平移（[结论 4](#r4)）。
4. 两种办法的差别在于梯度的随机波动。用权重时梯度更抖，抖的程度大约是用采样时的 $1/\text{ESS}$ 倍。ESS 是一个 0 到 1 之间的数，权重越不均匀它越小（[结论 5](#r5)）。用 Adam 时，这还会让每一步走得更短（[结论 6](#r6)）。
5. 在一个能精确计算的小实验里，用权重的效果就等于把 batch 缩小到原来的 ESS 倍，调学习率也补不回来（[结论 7](#r7)）。所以想多学哪些噪声水平，应该改采样，不要改权重。

</div>

第 6 节的小实验是一个凸问题，最优解能直接算出来，所以能精确测出训练离最优还差多少。附录 A 整理了 30 多个开源模型的训练代码实际怎么做，每条都附了固定到具体 commit 的代码链接。

**记号。** 本文用 $\sigma\in[0,1]$ 表示噪声占多少，$\sigma=1$ 是纯噪声，$\sigma=0$ 是干净图：

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon,\qquad v=\epsilon-x .
$$

其中 $x$ 是干净图，$\epsilon$ 是高斯噪声，$v$ 是 flow 模型要预测的"速度"。这和 SD3、FLUX、diffusers 的约定一致。Wan 论文、JiT、SenseNova 等反过来，用 $t=1$ 表示干净图，读它们的代码时要换成 $\sigma=1-t$。附录 A 的表里标了每个代码库用的是哪个方向。

## 1. 两种办法优化的是同一个目标

先把训练目标写出来。设 $p(\sigma)$ 是抽噪声水平用的分布，$w(\sigma)$ 是 loss 权重，$\ell_\theta(\sigma)$ 是噪声水平 $\sigma$ 上的平均误差：

$$
\mathcal L(\theta)=\mathbb E_{\sigma\sim p}\big[\,w(\sigma)\,\ell_\theta(\sigma)\,\big],\qquad
\ell_\theta(\sigma)=\mathbb E_{x,\epsilon}\,\big\|f_\theta(x_\sigma,\sigma)-y\big\|^2 ,
$$

其中 $f_\theta$ 是网络，$y$ 是它要预测的目标（比如 $v$）。

把这个平均写成积分，可以看到 $p$ 和 $w$ 只以乘积的形式出现。所以可以把乘积 $p\,w$ 重新归一化成一个新的分布：令 $Z=\mathbb E_p[w]$ 为权重的平均值，$q(\sigma)=p(\sigma)w(\sigma)/Z$。$q$ 非负、积分为 1，是一个合法的概率分布，于是

$$
\mathcal L(\theta)=\int p(\sigma)w(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\int q(\sigma)\,\ell_\theta(\sigma)\,d\sigma=Z\cdot\mathbb E_{\sigma\sim q}\big[\ell_\theta(\sigma)\big].
$$

也就是说，"按 $p$ 抽、乘权重 $w$"和"按 $q$ 抽、不乘权重"算的是同一个东西，只差一个常数 $Z$。

<details class="derive"><summary>推导：两种写法的期望梯度只差常数 Z</summary>

**第 1 步：$q$ 是合法的分布。** 假设权重非负，$w(\sigma)\ge0$，并且 $Z=\mathbb E_p[w]>0$。那么 $q=p\,w/Z\ge0$，而且

$$
\int q(\sigma)\,d\sigma=\frac{1}{Z}\int p(\sigma)\,w(\sigma)\,d\sigma=\frac{1}{Z}\,\mathbb E_p[w]=\frac{Z}{Z}=1 .
$$

**第 2 步：目标函数的梯度。** 假设 $\ell_\theta(\sigma)$ 对 $\theta$ 可导、梯度可积，这样可以把求导移进积分（控制收敛定理）：

$$
\nabla_\theta\mathcal L=\nabla_\theta\int p\,w\,\ell_\theta\,d\sigma=\int p(\sigma)\,w(\sigma)\,\nabla_\theta\ell_\theta(\sigma)\,d\sigma .
$$

**第 3 步：写法 B（按 $p$ 抽，乘 $w$）。** 单样本梯度是 $w(\sigma)\nabla_\theta\ell_\theta(\sigma)$，$\sigma\sim p$。它的期望是

$$
\mathbb E_{\sigma\sim p}\big[w\,\nabla_\theta\ell_\theta\big]=\int p\,w\,\nabla_\theta\ell_\theta\,d\sigma=\nabla_\theta\mathcal L .
$$

**第 4 步：写法 A（按 $q$ 抽，不加权）。** 单样本梯度是 $\nabla_\theta\ell_\theta(\sigma)$，$\sigma\sim q$。代入 $q=p\,w/Z$：

$$
\mathbb E_{\sigma\sim q}\big[\nabla_\theta\ell_\theta\big]=\int\frac{p\,w}{Z}\,\nabla_\theta\ell_\theta\,d\sigma=\frac{1}{Z}\,\nabla_\theta\mathcal L .
$$

**结论。** 两者的期望梯度方向相同，大小差 $Z$ 倍。把 A 的梯度乘 $Z$（等价于学习率乘 $Z$），两者的期望就完全相同。梯度为零的点也相同，所以最优解相同。

</details>

<div class="key" id="r1">

训练目标只取决于"抽样分布 × 权重"这个乘积 $p\cdot w$。"按 $p$ 抽、乘 $w$"和"按 $q\propto p\,w$ 抽、不加权"优化的是同一个函数，平均梯度只差一个常数 $Z$，所以最优解相同，平均来看每一步也往同一个方向走。

</div>

$Z$ 就是权重的平均值，它只影响梯度的整体大小。比如权重平均是 2，加权写法算出的梯度就是另一种写法的 2 倍，相当于学习率翻了一倍。用 SGD 时，把学习率除以 $Z$ 就补回来了。用 Adam 时连这一步都不用做：Adam 会把梯度除以它自己的历史大小，梯度整体乘 2，分子分母一起乘 2，更新不变（5.3 节细讲）。

这个结论不是新的。SD3 论文的式 (18) 就写了：从某个分布抽 timestep，等价于均匀抽 timestep 再乘一个权重。VDM（Kingma et al., 2021）和 Kingma & Gao（2023）从变分下界的角度得到了同样的结论：噪声调度不改变要优化的目标，只改变训练时梯度的噪声大小。

既然目标一样，两种写法到底差在哪？差在每一步算出来的梯度有多"抖"。两种写法的梯度平均下来完全相同，但单步的随机波动大小不同，数学上就是梯度的二阶矩（梯度平方的平均值）不同。第 5 节专门算这个。在那之前，先把代码里的"权重"看清楚，因为很多权重并不是看上去那样。

## 2. 网络的输出形式里藏着权重

这一节回答两个问题。第一，代码里写的 loss 权重，就是实际起作用的权重吗？不一定，因为网络预测什么，也会带来权重（2.1 节）。第二，EDM、flow matching、DDPM 各用一套写法表示噪声水平，它们什么时候其实是同一个训练（2.2 节）？

### 2.1 换一个量算误差，就多一个权重

网络可以预测噪声 $\epsilon$、干净图 $x$ 或速度 $v$。知道其中一个，再加上当前输入 $x_\sigma$，就能算出另外两个。如果网络输出 $\hat v$，那么

$$
\hat x=x_\sigma-\sigma\hat v,\qquad \hat\epsilon=x_\sigma+(1-\sigma)\hat v .
$$

于是同一个预测，分别在三个量上算误差，结果之间的关系是

$$
\|\hat x-x\|^2=\sigma^2\,\|\hat v-v\|^2,\qquad
\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\,\|\hat v-v\|^2 .
$$

<details class="derive"><summary>推导</summary>

**第 1 步：用 $v$ 表示 $x$。** 由 $v=\epsilon-x$ 得 $\epsilon=x+v$。代入 $x_\sigma=(1-\sigma)x+\sigma\epsilon$：

$$
x_\sigma=(1-\sigma)x+\sigma(x+v)=x+\sigma v
\quad\Longrightarrow\quad
x=x_\sigma-\sigma v .
$$

**第 2 步：用 $v$ 表示 $\epsilon$。** 再用 $\epsilon=x+v$：

$$
\epsilon=(x_\sigma-\sigma v)+v=x_\sigma+(1-\sigma)v .
$$

**第 3 步：网络的预测用同样的式子。** 网络输出 $\hat v$ 时，定义 $\hat x=x_\sigma-\sigma\hat v$，$\hat\epsilon=x_\sigma+(1-\sigma)\hat v$。注意 $x_\sigma$ 是网络的输入，对真实值和预测值是同一个量。

**第 4 步：相减，$x_\sigma$ 抵消。**

$$
\hat x-x=(x_\sigma-\sigma\hat v)-(x_\sigma-\sigma v)=-\sigma(\hat v-v),\qquad
\hat\epsilon-\epsilon=(1-\sigma)(\hat v-v).
$$

**第 5 步：取平方范数。** 对任意常数 $c$ 和向量 $a$，$\|c\,a\|^2=c^2\|a\|^2$。所以 $\|\hat x-x\|^2=\sigma^2\|\hat v-v\|^2$，$\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\|\hat v-v\|^2$。

</details>

也就是说，网络输出的是同一个东西，在 $x$ 上算 MSE，就等于在 $v$ 上算 MSE 再乘 $\sigma^2$。换一个量算误差，就相当于加了一个随 $\sigma$ 变化的权重。下面三个例子都来自真实代码。

**网络预测 x，在 v 上算 loss。** JiT（Li & He, 2025）让网络直接输出干净图 $\hat x$，再换算成 $\hat v=(x_\sigma-\hat x)/\sigma$（JiT 代码里 $v$ 的方向相反，是 $x-\epsilon$，所以写成 `x_pred - z`），和真实的 $v$ 比：

```python
x_pred = self.net(z, t.flatten(), labels_dropped)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)   # JiT 里 1 - t 就是 σ
loss = (v - v_pred) ** 2
```

按上面的换算，这相当于给 x 上的误差乘了 $1/\sigma^2$，σ 越小放大越多，σ→0 时会趋于无穷。代码用 `clamp_min(t_eps)` 把分母截在 0.05 以上，所以放大倍数最多是 $1/0.05^2=400$。SenseNova-U1/U1.5 的生成 loss 几乎逐行照搬了这个写法。为什么要放大？σ 很小时，输入 $x_\sigma$ 已经几乎就是干净图，x 上的误差本来就很小。不放大的话，这些噪声水平对训练几乎没有贡献，模型学不到最后那点细节。

**网络预测 v，在 x 上算 loss。** diffusers 的 SD3 训练脚本默认 `precondition_outputs=1`：先把网络输出的 $\hat v$ 换成 $\hat x=x_\sigma-\sigma\hat v$，再和 $x$ 比。按上面的换算，这等于给 v 上的误差乘了 $\sigma^2$，噪声越少的地方权重越小。这个权重不在任何叫 `weighting` 的变量里，但默认就是开着的。

**看起来加了权重，其实抵消了。** CogVideoX 的微调代码里，网络预测 v（DDPM 风格的 v-prediction）。代码先把输出换成干净图 $\hat x_0$，再算

```python
weights = 1 / (1 - alphas_cumprod[timesteps])
loss = torch.mean((weights * (latent_pred - latent) ** 2).reshape(batch_size, -1), dim=1)
```

DDPM 的加噪方式（VP 路径）里，$\bar\alpha$ 表示干净信号所占的比例。在这种加噪方式下，$\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$，所以 $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$。乘上 $1/(1-\bar\alpha)$ 之后，正好变回不加权的 v 误差。NVIDIA Cosmos-Predict2 的 $(1+\sigma)^2/\sigma^2$ 也是这样：它乘在 $\hat x_0$ 的误差上，正好抵消换算带来的系数。

<details class="derive"><summary>推导：VP 路径上的换算，以及 Cosmos 的权重</summary>

**CogVideoX。** DDPM 的 VP 路径是 $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$，v-prediction 的目标定义为 $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x_0$。

第 1 步，分别算两项：

$$
\sqrt{\bar\alpha}\,x_t=\bar\alpha\,x_0+\sqrt{\bar\alpha(1-\bar\alpha)}\,\epsilon,\qquad
\sqrt{1-\bar\alpha}\,v=\sqrt{\bar\alpha(1-\bar\alpha)}\,\epsilon-(1-\bar\alpha)\,x_0 .
$$

第 2 步，相减，$\epsilon$ 项抵消：

$$
\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,v=\bar\alpha\,x_0+(1-\bar\alpha)\,x_0=x_0 .
$$

第 3 步，代码用同样的式子从 $\hat v$ 算出 $\hat x_0=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v$。和第 2 步相减：$\hat x_0-x_0=-\sqrt{1-\bar\alpha}\,(\hat v-v)$，平方得 $\|\hat x_0-x_0\|^2=(1-\bar\alpha)\|\hat v-v\|^2$。

第 4 步，乘上代码里的权重：

$$
\frac{1}{1-\bar\alpha}\,\|\hat x_0-x_0\|^2=\frac{1-\bar\alpha}{1-\bar\alpha}\,\|\hat v-v\|^2=\|\hat v-v\|^2 .
$$

**Cosmos-Predict2。** 它用 EDM 的噪声尺度 $\sigma_e$（取值不限于 $[0,1]$）：加噪写成 $x_0+\sigma_e\epsilon$，再除以 $1+\sigma_e$ 得到 rectified flow 的输入

$$
\frac{x_0+\sigma_e\epsilon}{1+\sigma_e}=(1-\sigma)\,x_0+\sigma\,\epsilon,\qquad \sigma=\frac{\sigma_e}{1+\sigma_e}.
$$

由上面第一个推导，$\|\hat x_0-x_0\|^2=\sigma^2\|\hat v-v\|^2=\dfrac{\sigma_e^2}{(1+\sigma_e)^2}\|\hat v-v\|^2$。乘上权重 $(1+\sigma_e)^2/\sigma_e^2$，正好得到 $\|\hat v-v\|^2$。

</details>

<div class="key" id="r2">

在不同的量上算 MSE，等于乘了一个随 $\sigma$ 变化的权重：x 上的误差 = v 上的误差 × $\sigma^2$，ε 上的误差 = v 上的误差 × $(1-\sigma)^2$。读代码里的权重之前，先把 loss 都换算到同一个量上（比如 v），再看它到底加了什么权重。不然容易把单纯的换算当成设计，或者漏掉藏在换算里的真实权重。

</div>

### 2.2 换到信噪比上看：EDM、flow 和 DDPM 什么时候是同一个训练

2.1 节都是在同一个 σ 上比较。可是不同的代码库，连"噪声水平"都定义得不一样：flow 用 $\sigma\in[0,1]$；EDM 用噪声尺度 $\sigma_e\in(0,\infty)$，加噪写成 $x+\sigma_e\epsilon$；DDPM 用离散的步数 $t$，再查一张 $\bar\alpha_t$ 表。要比较它们，得先换到一个共用的坐标上。最自然的选择是信噪比（SNR），即输入里信号的方差除以噪声的方差。记数据的标准差为 $\sigma_d$，三种加噪方式的 SNR 分别是

$$
\text{flow：}\ \frac{(1-\sigma)^2\sigma_d^2}{\sigma^2},\qquad
\text{EDM：}\ \frac{\sigma_d^2}{\sigma_e^2},\qquad
\text{VP（DDPM）：}\ \frac{\bar\alpha\,\sigma_d^2}{1-\bar\alpha}.
$$

下文用它的对数 $\lambda=\ln\text{SNR}$，叫 log-SNR。λ 越大，输入越干净；λ 越小，越接近纯噪声。

SNR 相同的两个输入，内容完全一样，只差一个整体缩放。比如把 flow 的输入除以 $1-\sigma$：

$$
\frac{(1-\sigma)\,x+\sigma\,\epsilon}{1-\sigma}=x+\frac{\sigma}{1-\sigma}\,\epsilon ,
$$

右边就是 EDM 的写法，其中 $\sigma_e=\sigma/(1-\sigma)$。2.1 节讲 Cosmos 时用的就是这个换算。VP 的输入除以 $\sqrt{\bar\alpha}$ 也会变成 EDM 的写法。网络通常会先把输入缩放到差不多的大小（EDM 里这个系数叫 $c_{in}$），这个整体缩放就被吸收掉了。所以选哪套写法加噪，本身不影响训练。影响训练的，是后面要讲的四样东西在 λ 上各取什么值。

从这个换算还能直接得到 $\ln\sigma_e=\ln\sigma-\ln(1-\sigma)=\operatorname{logit}\sigma$。所以 SD3 用 logit-normal$(m,s)$ 抽 σ，和 EDM 用 $\ln\sigma_e\sim\mathcal N(m,s^2)$ 抽 $\sigma_e$，是同一个分布，连参数都一样。

还有一点容易忽略：**"均匀抽 t"只有配上 schedule 才有意义。** t 均匀时，落在 λ 上的密度是

$$
p(\lambda)=\frac{1}{|d\lambda/dt|},
$$

也就是 schedule 曲线越平的地方，抽到的越多。所以选定一个 noise schedule 再均匀抽 t，就等于选了一个 $p(\lambda)$。flow 的均匀 σ、VP 的 cosine schedule、DDPM 的线性 β，对应的是三个不同的 $p(\lambda)$。

<details class="derive"><summary>推导：三种加噪方式的 SNR、logit-normal 与对数正态，以及均匀抽样落到 λ 上的密度</summary>

**第 1 步：SNR。** 输入都写成 $a\,x+b\,\epsilon$，$x$ 的每一维方差是 $\sigma_d^2$，$\epsilon$ 的每一维方差是 1，两者独立。信号部分 $a\,x$ 的方差是 $a^2\sigma_d^2$，噪声部分 $b\,\epsilon$ 的方差是 $b^2$，所以 $\text{SNR}=a^2\sigma_d^2/b^2$。三种写法分别是：flow $a=1-\sigma,\ b=\sigma$；EDM $a=1,\ b=\sigma_e$；VP $a=\sqrt{\bar\alpha},\ b=\sqrt{1-\bar\alpha}$。代入就得到正文的三个式子。

**第 2 步：都换成 $\sigma_e$。** 输入整体乘一个正数，$a$ 和 $b$ 同乘这个数，SNR 不变。flow 的输入除以 $1-\sigma$，得到 $x+\frac{\sigma}{1-\sigma}\epsilon$，所以 $\sigma_e=\frac{\sigma}{1-\sigma}$。VP 的输入除以 $\sqrt{\bar\alpha}$，得到 $x+\sqrt{\frac{1-\bar\alpha}{\bar\alpha}}\,\epsilon$，所以 $\sigma_e=\sqrt{(1-\bar\alpha)/\bar\alpha}$。三种写法的 SNR 都等于 $\sigma_d^2/\sigma_e^2$，于是

$$
\lambda=\ln\frac{\sigma_d^2}{\sigma_e^2}=2\ln\sigma_d-2\ln\sigma_e .
$$

**第 3 步：logit-normal 就是对数正态。** 由 $\sigma_e=\sigma/(1-\sigma)$，取对数：$\ln\sigma_e=\ln\sigma-\ln(1-\sigma)=\operatorname{logit}\sigma$。如果 $\operatorname{logit}\sigma\sim\mathcal N(m,s^2)$，那么 $\ln\sigma_e$ 是同一个随机变量，也服从 $\mathcal N(m,s^2)$。再由第 2 步，$\lambda=2\ln\sigma_d-2\ln\sigma_e\sim\mathcal N(2\ln\sigma_d-2m,\ 4s^2)$。

**第 4 步：均匀抽 t 落到 λ 上的密度。** λ 是 t 的单调函数。t 落在一小段 $dt$ 里的概率是 $1\cdot|dt|$（均匀分布的密度是 1），这时 λ 落在对应的一小段 $d\lambda$ 里，概率相同：$p(\lambda)\,|d\lambda|=|dt|$。所以 $p(\lambda)=|dt/d\lambda|=1/|d\lambda/dt|$。

**第 5 步：三个例子。**

- flow，σ 均匀：$\lambda=2\ln\sigma_d-2\operatorname{logit}\sigma$。因为 $\frac{d}{d\sigma}\operatorname{logit}\sigma=\frac{1}{\sigma}+\frac{1}{1-\sigma}=\frac{1}{\sigma(1-\sigma)}$，所以 $|d\lambda/d\sigma|=\frac{2}{\sigma(1-\sigma)}$，$p(\lambda)=\frac{\sigma(1-\sigma)}{2}$。它在 $\sigma=0.5$ 时最大，等于 $1/8$。
- VP cosine，t 均匀：$\bar\alpha=\cos^2(\pi t/2)$（忽略原文里很小的偏移），所以 $\sigma_e=\tan(\pi t/2)$，$\lambda=2\ln\sigma_d-2\ln\tan(\pi t/2)$。求导：$\frac{d}{dt}\ln\tan\frac{\pi t}{2}=\frac{\pi}{2}\cdot\frac{1}{\sin(\pi t/2)\cos(\pi t/2)}=\frac{\pi}{\sin(\pi t)}$，最后一步用了 $2\sin\theta\cos\theta=\sin2\theta$。所以 $p(\lambda)=\frac{\sin(\pi t)}{2\pi}$，最大值 $\frac{1}{2\pi}\approx0.16$，比 flow 的 0.125 更集中在中间。
- DDPM 线性 β（1000 步，$\beta$ 从 $10^{-4}$ 线性增加到 0.02）：最后一步 $\bar\alpha_T=\prod_i(1-\beta_i)\approx4.0\times10^{-5}$。取 $\sigma_d=1$，$\lambda_{\min}=\ln\frac{\bar\alpha_T}{1-\bar\alpha_T}\approx-10.1$。也就是说，它从来不在纯噪声（λ = −∞）上训练，推理时却要从纯噪声出发。

</details>

<div class="tw-mount" data-widget="snr"></div>

那么两套训练配置在什么条件下是同一个训练？需要下面四样东西，作为 λ 的函数全部相同：

1. **采样密度 $p(\lambda)$**：每个噪声水平被抽到的频率。
2. **权重 $w(\lambda)$**：允许差一个常数倍，因为用 Adam 时，loss 整体乘一个常数几乎不影响训练（第 5.3 节）。这里的权重要包括 2.1 节那种藏在输出形式里的部分，所以要先把所有 loss 换算到同一个量上。下面统一换算到 ε 上的 MSE。
3. **预处理**：网络输入乘多少（$c_{in}$），以及网络输出怎样组合成对干净图的估计 $\hat x=c_{skip}\,z+c_{out}\,F$。第 3 节会细讲 EDM 的这几个系数。
4. **时间条件**：喂给网络的是 σ、t 还是 $\ln\sigma_e/4$。它们都是 λ 的一一对应函数，网络足够大时没有区别；但时间嵌入在不同区间的分辨率不同，严格说也要相同。

前两样合起来决定目标函数，而且只有乘积 $p\cdot w$ 起作用（[结论 1](#r1)）。$p\cdot w$ 相同、拆法不同，目标就一样，只是梯度噪声不同（第 5 节）。后两样不改变最优解，但会改变优化的难易。

换算到 ε 上的 MSE，常见几种 loss 的权重如下：

| 网络输出和 loss | 相对 ε-MSE 的权重 |
|---|---|
| ε，在 ε 上算 MSE | $1$ |
| x，在 x 上算 MSE | $\sigma_e^2$ |
| flow 的 v = ε − x | $(1+\sigma_e)^2$ |
| VP 的 v-prediction | $1+\sigma_e^2$ |
| EDM 的 F（带 $\lambda(\sigma)$） | $1+\sigma_e^2/\sigma_d^2$ |

一个"完全相同"的例子，是 $\sigma_d=1$ 时的 EDM 和 VP 的 v-prediction。两者的权重都是 $1+\sigma_e^2$，预处理的三个系数也逐项相同，只要 $p(\lambda)$ 取成一样，就是同一个训练。反过来，SD3 和 EDM 即使用同一个 $p(\lambda)$，权重（$(1+\sigma_e)^2$ 对 $1+\sigma_e^2$）和预处理也都不同，所以不是同一个训练。

<details class="derive"><summary>推导：各种 loss 换算到 ε-MSE，以及 EDM（σ_d = 1）为什么等于 VP 的 v-prediction</summary>

下面都在 EDM 的坐标 $z=x+\sigma_e\epsilon$ 上算。网络的任何一种输出，都能换算出一对 $(\hat x,\hat\epsilon)$，满足 $z=\hat x+\sigma_e\hat\epsilon$。

**第 1 步：x。** 真实值也满足 $z=x+\sigma_e\epsilon$。两式相减，$z$ 抵消：$0=(\hat x-x)+\sigma_e(\hat\epsilon-\epsilon)$，即 $\hat x-x=-\sigma_e(\hat\epsilon-\epsilon)$。平方得 $\|\hat x-x\|^2=\sigma_e^2\,\|\hat\epsilon-\epsilon\|^2$。

**第 2 步：flow 的 v。** 2.1 节已经推出 $\|\hat\epsilon-\epsilon\|^2=(1-\sigma)^2\|\hat v-v\|^2$。由 $\sigma=\frac{\sigma_e}{1+\sigma_e}$ 得 $1-\sigma=\frac{1}{1+\sigma_e}$，代入并移项：$\|\hat v-v\|^2=(1+\sigma_e)^2\,\|\hat\epsilon-\epsilon\|^2$。

**第 3 步：VP 的 v。** VP 的目标是 $v=\sqrt{\bar\alpha}\,\epsilon-\sqrt{1-\bar\alpha}\,x$，预测值 $\hat v$ 用同样的式子定义，所以

$$
\hat v-v=\sqrt{\bar\alpha}\,(\hat\epsilon-\epsilon)-\sqrt{1-\bar\alpha}\,(\hat x-x).
$$

由第 1 步，$\hat x-x=-\sigma_e(\hat\epsilon-\epsilon)$，并且 $\sigma_e=\sqrt{(1-\bar\alpha)/\bar\alpha}$。代入：

$$
\hat v-v=\Big(\sqrt{\bar\alpha}+\frac{1-\bar\alpha}{\sqrt{\bar\alpha}}\Big)(\hat\epsilon-\epsilon)=\frac{\bar\alpha+(1-\bar\alpha)}{\sqrt{\bar\alpha}}\,(\hat\epsilon-\epsilon)=\frac{1}{\sqrt{\bar\alpha}}\,(\hat\epsilon-\epsilon).
$$

又因为 $\sigma_e^2=\frac{1-\bar\alpha}{\bar\alpha}=\frac{1}{\bar\alpha}-1$，所以 $\frac{1}{\bar\alpha}=1+\sigma_e^2$，得 $\|\hat v-v\|^2=(1+\sigma_e^2)\,\|\hat\epsilon-\epsilon\|^2$。

**第 4 步：EDM 的 F。** EDM 写成 $\hat x=c_{skip}z+c_{out}F$，训练目标 $F$ 的定义是让这个式子对真实的 $x$ 成立。相减得 $\hat x-x=c_{out}(\hat F-F)$。EDM 的权重是 $\lambda(\sigma)=1/c_{out}^2$，所以它的 loss 是

$$
\lambda(\sigma)\,\|\hat x-x\|^2=\|\hat F-F\|^2=\frac{\|\hat x-x\|^2}{c_{out}^2}.
$$

代入 $c_{out}^2=\frac{\sigma_e^2\sigma_d^2}{\sigma_e^2+\sigma_d^2}$ 和第 1 步：$\|\hat F-F\|^2=\frac{\sigma_e^2+\sigma_d^2}{\sigma_e^2\sigma_d^2}\cdot\sigma_e^2\|\hat\epsilon-\epsilon\|^2=\Big(1+\frac{\sigma_e^2}{\sigma_d^2}\Big)\|\hat\epsilon-\epsilon\|^2$。

**第 5 步：VP v-prediction 的预处理。** VP 的输入是 $x_t=\sqrt{\bar\alpha}\,x+\sqrt{1-\bar\alpha}\,\epsilon=\sqrt{\bar\alpha}\,z$，所以 $c_{in}=\sqrt{\bar\alpha}=\frac{1}{\sqrt{1+\sigma_e^2}}$。2.1 节 CogVideoX 的推导给出 $\hat x=\sqrt{\bar\alpha}\,x_t-\sqrt{1-\bar\alpha}\,\hat v=\bar\alpha\,z-\sqrt{1-\bar\alpha}\,\hat v$，所以

$$
c_{skip}=\bar\alpha=\frac{1}{1+\sigma_e^2},\qquad c_{out}=-\sqrt{1-\bar\alpha}=-\frac{\sigma_e}{\sqrt{1+\sigma_e^2}} .
$$

**第 6 步：和 EDM 比。** EDM 的三个系数是 $c_{in}=\frac{1}{\sqrt{\sigma_e^2+\sigma_d^2}}$，$c_{skip}=\frac{\sigma_d^2}{\sigma_e^2+\sigma_d^2}$，$c_{out}=\frac{\sigma_e\sigma_d}{\sqrt{\sigma_e^2+\sigma_d^2}}$。取 $\sigma_d=1$，它们变成 $\frac{1}{\sqrt{1+\sigma_e^2}}$、$\frac{1}{1+\sigma_e^2}$、$\frac{\sigma_e}{\sqrt{1+\sigma_e^2}}$，和第 5 步只差 $c_{out}$ 的符号。符号只意味着网络学 $F=-\hat v$，网络能表示的函数完全一样。权重方面，第 3 步和第 4 步在 $\sigma_d=1$ 时都是 $1+\sigma_e^2$。所以采样分布也相同时，两者是同一个训练。$\sigma_d\ne1$ 时，EDM 的系数和权重随 $\sigma_d$ 改变，VP v-prediction 的不变，两者就不再相同。

**第 7 步：SD3 和 EDM 比。** flow 的输入是 $x_\sigma=(1-\sigma)z$，所以 $c_{in}=1-\sigma=\frac{1}{1+\sigma_e}$。由 $\hat x=x_\sigma-\sigma\hat v=(1-\sigma)z-\sigma\hat v$，得 $c_{skip}=\frac{1}{1+\sigma_e}$，$c_{out}=-\frac{\sigma_e}{1+\sigma_e}$。这三个系数和 EDM 的不同；权重 $(1+\sigma_e)^2$ 和 $1+\sigma_e^2$ 也不同，在 $\sigma_e=1$ 处正好差 2 倍。

</details>

下图可以自己组合两套配置来检查。

<div class="tw-mount" data-widget="equiv"></div>

## 3. 权重适合做什么：让各噪声水平的平均 loss 在同一个量级

第 1 节说权重和采样可以互换，那为什么还需要权重？因为有一件事只有权重能做：改变每个样本梯度的大小。采样只能决定某个噪声水平出现得多还是少，不能改变它出现时梯度有多大。

为什么要改梯度的大小？所有噪声水平共用同一个网络，如果某个噪声水平的 loss 天然比别的大很多，训练就会被它主导，其他噪声水平学得很慢。权重可以把这些 loss 拉到同一个量级。

### 3.1 "一样大"指的是什么一样

固定一个噪声水平 $\sigma$，换不同的图像 $x$ 和噪声 $\epsilon$，每次算出的 loss 都不同。把它们平均，再乘上权重，得到一个数：

$$
L(\sigma)=w(\sigma)\,\mathbb E_{x,\epsilon}\big\|f_\theta(x_\sigma,\sigma)-y\big\|^2 .
$$

**要一样的就是这个 $L(\sigma)$**：$\sigma=0.1$ 时的平均 loss，和 $\sigma=0.9$ 时的平均 loss，应该在同一个量级。差一两倍没关系，差几十上百倍就有问题。

**为什么是它。** 总 loss 是各个 $L(\sigma)$ 按抽样频率的平均。如果它们一样大，任何一个噪声水平的误差降低 10%，总 loss 减少得一样多，网络没有理由偏向谁。如果 $L(0.9)$ 是 $L(0.1)$ 的 100 倍，那么 $\sigma=0.9$ 处降低 1%，就抵得上 $\sigma=0.1$ 处的误差全部消失，网络自然只顾前者。

**有两样东西容易和它混淆：**

- **loss 的方差。** 同一个 $\sigma$ 下，有的图难、有的图容易，loss 会上下波动。这个波动不要求一样。权重对同一个 $\sigma$ 下的所有样本乘的是同一个数，均值和标准差一起缩放，两者的比值改不了。
- **预测目标的方差。** 它只决定训练刚开始时的 loss：那时网络输出接近 0，误差就约等于目标本身的大小。目标的方差处处相同，只能保证起点一样，不能保证学会之后还一样。

第二点可以用一个能精确计算的例子来看。假设数据是标准高斯，下面是每个坐标上的 $L(\sigma)$，"起点"指网络输出 0，"学会后"指网络已经是最优预测：

| 写法 | 阶段 | $\sigma=0.1$ | $\sigma=0.5$ | $\sigma=0.9$ |
| :--- | :--- | :--- | :--- | :--- |
| 预测 x，不加权 | 起点 | 1 | 1 | 1 |
| | 学会后 | **0.012** | 0.50 | 0.99 |
| 预测 v，不加权 | 起点 | 2 | 2 | 2 |
| | 学会后 | 1.22 | 2.00 | 1.22 |
| 预测 x，乘 $1/\sigma^2$ | 起点 | **100** | 4 | 1.23 |
| | 学会后 | 1.22 | 2.00 | 1.22 |

- **预测 x、不加权**：起点完全一样，学会后 $\sigma=0.9$ 的 loss 是 $\sigma=0.1$ 的 81 倍。低噪声处的细节误差几乎不影响总 loss。
- **预测 v**：起点一样，学会后最多也只差 1.6 倍。
- **预测 x、乘 $1/\sigma^2$**（JiT 的写法）：起点不一样，学会后和预测 v 完全相同。

所以只看起点会得出错误的结论。训练的大部分时间里网络已经大致学会，更要紧的是那时的 $L(\sigma)$ 是否在同一个量级。真实图像的数值会和表里不同，但预测 x 时低噪声处 loss 趋于 0 这一点不变。

<details class="derive"><summary>推导：表里的数怎么算</summary>

设 $x$ 和 $\epsilon$ 的每个坐标都是独立的标准高斯，$x_\sigma=(1-\sigma)x+\sigma\epsilon$，记 $d=\operatorname{Var}(x_\sigma)=(1-\sigma)^2+\sigma^2$。

**第 1 步：起点。** 网络输出 0，误差就是目标自己。预测 x 时是 $\mathbb E[x^2]=1$；预测 v 时是 $\mathbb E[(\epsilon-x)^2]=1+1=2$；预测 x 再乘 $1/\sigma^2$，是 $1/\sigma^2$。

**第 2 步：预测 x 的最优误差。** $x$ 和 $x_\sigma$ 是联合高斯，最优预测是线性的，剩下的误差是条件方差：

$$
\operatorname{Var}(x\mid x_\sigma)=\operatorname{Var}(x)-\frac{\operatorname{Cov}(x,x_\sigma)^2}{\operatorname{Var}(x_\sigma)}=1-\frac{(1-\sigma)^2}{d}=\frac{\sigma^2}{d}.
$$

**第 3 步：预测 v 的最优误差。** 由 $x_\sigma=x+\sigma v$ 得 $v=(x_\sigma-x)/\sigma$。给定 $x_\sigma$ 时只有 $x$ 是随机的，所以

$$
\operatorname{Var}(v\mid x_\sigma)=\frac{\operatorname{Var}(x\mid x_\sigma)}{\sigma^2}=\frac1d .
$$

这也正是第 2 步的结果乘 $1/\sigma^2$，所以表里第二种和第三种写法学会后的数相同。

**第 4 步：代入。** $\sigma=0.1$ 和 $0.9$ 时 $d=0.82$，$\sigma=0.5$ 时 $d=0.5$。$\sigma^2/d$ 依次是 $0.01/0.82=0.012$、$0.25/0.5=0.5$、$0.81/0.82=0.99$；$1/d$ 依次是 $1.22$、$2$、$1.22$。

</details>

**那梯度呢？** 不想让某个噪声水平主导训练，说到底是不想让它的梯度主导。但平均 loss 一样，不等于梯度一样大。对网络的输出求导，单个样本的梯度是 $2w\,(f_\theta-y)$，它的均方根大小是

$$
2\,w(\sigma)\sqrt{\mathbb E\|f_\theta-y\|^2}=2\sqrt{w(\sigma)\,L(\sigma)} .
$$

- **直接在网络输出上算 MSE、不加权时**（比如预测 v），$w=1$，$L$ 在同一个量级，这个梯度也在同一个量级。
- **网络输出上带权重时，两者会分开。** JiT 的网络输出 x，$w=1/\sigma^2$。上面的例子里，学会后 $\sigma=0.1$ 和 $0.9$ 的平均 loss 都是 1.22，输出上的梯度却差 9 倍。

参数上的梯度还要再乘网络自己的导数，它也随 $\sigma$ 变化，没有简单的公式。所以平均 loss 是一个容易算、容易调的指标，用它能避免相差几个数量级的失衡，但不能保证梯度精确相等。

### 3.2 EDM 和 EDM2 怎么做

EDM（Karras et al., 2022）最早把这件事讲清楚。先看问题出在哪。EDM 用噪声的标准差 $\sigma$ 表示噪声水平，取值大约从 0.002 到 80，不限于 $[0,1]$；网络的输入是 $y=x+\sigma\epsilon$。如果直接让网络输出干净图、在干净图上算 MSE，那么 $\sigma$ 很小时输入几乎就是答案，误差接近 0；$\sigma$ 很大时输入几乎全是噪声，误差和整张图一样大。学会之后，不同噪声水平的 loss 会差好几个数量级。

EDM 分两步解决这个问题。

**第一步：网络只输出"修正量"。** 去噪结果写成

$$
D(y)=c_\text{skip}(\sigma)\,y+c_\text{out}(\sigma)\,F_\theta(y),\qquad
c_\text{skip}=\frac{\sigma_\text{data}^2}{\sigma^2+\sigma_\text{data}^2},\quad
c_\text{out}=\frac{\sigma\,\sigma_\text{data}}{\sqrt{\sigma^2+\sigma_\text{data}^2}},
$$

其中 $F_\theta$ 是网络本身的输出，$\sigma_\text{data}$ 是数据的标准差。$c_\text{skip}\,y$ 是直接从输入抄过来的部分，网络只负责剩下的修正，再乘 $c_\text{out}$ 调到合适的大小。$\sigma$ 很小时 $c_\text{skip}\approx1$，结果主要靠抄输入，网络只修一点残差；$\sigma$ 很大时 $c_\text{skip}\approx0$、$c_\text{out}\approx\sigma_\text{data}$，网络基本要自己画出整张图。这两个系数是专门选的：它们让网络在每个噪声水平上要拟合的目标，方差都是 1（推导见下）。

**第二步：loss 权重取 $\lambda=1/c_\text{out}^2$。** $D$ 里网络的部分乘了 $c_\text{out}$，所以干净图上的误差是网络输出误差的 $c_\text{out}$ 倍，平方后是 $c_\text{out}^2$ 倍。乘上

$$
\lambda(\sigma)=\frac{1}{c_\text{out}(\sigma)^2}=\frac{\sigma^2+\sigma_\text{data}^2}{(\sigma\,\sigma_\text{data})^2}
$$

正好抵消，loss 变成网络输出上不加权的 MSE。第一步已经保证这个 MSE 的目标在每个噪声水平上大小一样，所以训练刚开始时，各噪声水平的平均 loss 大小差不多。

这种"先把问题的尺度调平，再去优化"的做法，常被叫做预条件（preconditioning）。

<details class="derive"><summary>推导：为什么 λ = 1/c_out² 等于网络输出上权重为 1</summary>

**第 1 步：把 loss 改写到 $F_\theta$ 上。** 网络输入是 $y=x+\sigma\epsilon$，输出 $D=c_\text{skip}\,y+c_\text{out}F_\theta$。于是

$$
D-x=c_\text{out}\Big(F_\theta-\underbrace{\frac{x-c_\text{skip}\,y}{c_\text{out}}}_{F_\text{target}}\Big),\qquad
\lambda\,\|D-x\|^2=\lambda\,c_\text{out}^2\,\|F_\theta-F_\text{target}\|^2=\|F_\theta-F_\text{target}\|^2 ,
$$

最后一步用了 $\lambda=1/c_\text{out}^2$。所以对网络本身的输出来说，每个噪声水平的权重都是 1。

**第 2 步：$F_\text{target}$ 的方差是 1。** 设 $x$ 每个坐标的方差是 $\sigma_\text{data}^2$，$\epsilon$ 是标准高斯，两者独立。$x-c_\text{skip}y=(1-c_\text{skip})x-c_\text{skip}\sigma\epsilon$，独立变量之和的方差等于方差之和：

$$
\operatorname{Var}(x-c_\text{skip}y)=(1-c_\text{skip})^2\sigma_\text{data}^2+c_\text{skip}^2\sigma^2 .
$$

代入 $1-c_\text{skip}=\sigma^2/(\sigma^2+\sigma_\text{data}^2)$：

$$
\frac{\sigma^4\sigma_\text{data}^2+\sigma_\text{data}^4\sigma^2}{(\sigma^2+\sigma_\text{data}^2)^2}
=\frac{\sigma^2\sigma_\text{data}^2(\sigma^2+\sigma_\text{data}^2)}{(\sigma^2+\sigma_\text{data}^2)^2}
=\frac{\sigma^2\sigma_\text{data}^2}{\sigma^2+\sigma_\text{data}^2}=c_\text{out}^2 .
$$

所以 $\operatorname{Var}(F_\text{target})=c_\text{out}^2/c_\text{out}^2=1$，与 $\sigma$ 无关。网络在每个噪声水平上要拟合的目标大小都一样，加上权重为 1，训练开始时各噪声水平的 loss 量级相当。

</details>

但按 3.1 节的区分，这只保证起点一样：训练刚开始时，各噪声水平的平均 loss 一样大。EDM2（Karras et al., 2024）发现，训练一段时间后，有的噪声水平 loss 降得快，有的降得慢，又不平了。它的办法是让每个噪声水平的 loss 自动除以自己当前的平均值，这样在整个训练过程中，平均 loss 都一样大。具体做法是再学一个随 $\sigma$ 变化的函数 $u(\sigma)$。$\sigma$ 是连续的，没法给每个值单独存一个数，所以 EDM2 用一个很小的网络来表示 $u$：把 $\ln\sigma/4$ 变成 128 维的 Fourier 特征，再接一个线性层，输出一个数。这个小网络和主网络一起训练，用同一个优化器、同一个 loss，loss 改成

$$
\frac{\lambda(\sigma)\,\ell}{e^{u(\sigma)}}+u(\sigma).
$$

EDM2 的代码就是这两行：

```python
logvar = self.logvar_linear(self.logvar_fourier(c_noise))   # c_noise = ln(σ)/4，logvar 就是 u(σ)
loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
```

为什么这样训练出来的 $u$ 会等于平均 loss？固定一个 $\sigma$，loss 对 $u$ 的导数是 $1-\lambda\ell/e^{u}$。如果这个噪声水平的 loss 平均比 $e^u$ 大，导数平均为负，梯度下降就把 $u$ 往上推；比 $e^u$ 小，就往下拉。停下来的位置正是 $e^{u}=$ 这个噪声水平当前的平均加权 loss（推导见下）。后面的 $+u$ 必不可少：没有它，$u$ 会无限变大，把 loss 压成 0。结果是第一项一直在 1 附近：loss 大的噪声水平被除以一个大数，loss 小的被除以一个小数。训练完以后 $u$ 就不用了，生成时只用主网络。

EDM2 这样做的目的，是不让各噪声水平的梯度大小相差太多；它实际拉平的是平均 loss。按 3.1 节的公式，除以平均 loss 之后，原来 loss 大的噪声水平，梯度反而会偏小一些。

EDM2 还把 Adam 的 $\beta_2$ 从 0.999 调到 0.99。$\beta_2$ 越大，Adam 记住过去梯度大小的时间越长（0.999 约 1000 步，0.99 约 100 步）。调小它，是为了让 Adam 更快跟上梯度大小的变化。5.3 节会再讲到这一点。

<details class="derive"><summary>推导：为什么 e^u 会等于平均 loss</summary>

固定一个噪声水平 $\sigma$，记 $L=\mathbb E[\lambda(\sigma)\,\ell]$ 为它当前的平均加权 loss。$u$ 只出现在这个噪声水平的项里：

$$
J(u)=e^{-u}L+u .
$$

**第 1 步：对 $u$ 求导并令其为零。** $\dfrac{dJ}{du}=-e^{-u}L+1=0$，解得 $e^{u}=L$。

**第 2 步：确认是最小值。** $\dfrac{d^2J}{du^2}=e^{-u}L>0$（$L>0$），所以这是唯一的最小值。

**第 3 步：此时对网络参数的梯度。** $u$ 不依赖 $\theta$，所以

$$
\nabla_\theta J=e^{-u}\,\nabla_\theta L=\frac{\nabla_\theta L}{L}=\nabla_\theta\log L .
$$

每个噪声水平贡献的是它自己 loss 的相对变化：不管原来的 loss 是大是小，降低同样的比例，对总目标的贡献都一样。

</details>

### 3.3 预测 v 时，为什么通常不用加权

在 rectified flow 里预测 $v=\epsilon-x$，起点和学会后都大致满足要求。

**起点一样。** 噪声 $\epsilon$ 和图像 $x$ 互相独立，所以 $v$ 的方差是两者方差之和，和 $\sigma$ 无关：

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x).
$$

**学会后也不会在某一头趋于 0。** 这一点才是 v 和 x、ε 的区别，因为 x 和 ε 自己的方差同样不随 $\sigma$ 变化。$\sigma$ 很小时，输入几乎就是 $x$，但里面的一点点噪声 $\epsilon$ 很难看清；$\sigma$ 很大时，输入几乎就是 $\epsilon$，但 $x$ 很难看清。$v$ 同时含有两者，所以在哪一头都有猜不准的部分。只预测 x，低噪声那头的 loss 会趋于 0；只预测 ε，高噪声那头会趋于 0。

这就是为什么附录 A 里几乎所有 flow matching 代码都令 $w=1$。JiT 和 SenseNova 让网络输出 x，再乘 $1/\sigma^2$，是为了抵消 x 误差在低噪声处的缩小，把它换算成 v 上的误差。它拉平的是学会后的 loss，不是起点。

<details class="derive"><summary>推导：v 的方差与 σ 无关</summary>

对随机变量 $a,b$，$\operatorname{Var}(a-b)=\operatorname{Var}(a)+\operatorname{Var}(b)-2\operatorname{Cov}(a,b)$。取 $a=\epsilon$、$b=x$：噪声是独立于数据抽的，所以 $\operatorname{Cov}(\epsilon,x)=0$，于是每个坐标上

$$
\operatorname{Var}(v)=\operatorname{Var}(\epsilon)+\operatorname{Var}(x)=1+\sigma_\text{data}^2 .
$$

$v=\epsilon-x$ 的定义里根本没有 $\sigma$，所以它的分布对所有噪声水平都相同。这只说明起点的 loss 一样；学会后的 loss 见 3.1 节的推导。

</details>

<div class="key" id="r3">

loss 权重适合用来让各噪声水平的平均 loss 落在同一个量级，不让某个噪声水平主导训练。要一样的是对图像和噪声取平均、乘完权重后的均值，不是 loss 的方差；而且不能只看训练起点，更要紧的是学会之后。权重该取多少，由网络预测什么决定，大部分可以推出来。预测 v 时，这两个阶段本来就在同一个量级，所以通常取 $w=1$。

</div>

## 4. 采样适合做什么：决定在哪里多花训练量

平均 loss 对齐以后，没有哪个噪声水平会靠数值大占便宜，但它们并不同样值得学。loss 里有一部分是再怎么训练也降不下去的，各噪声水平还能降多少并不一样：

- $\sigma$ 很小时，输入几乎就是干净图，网络基本照抄输入就行，没什么可学的。
- $\sigma$ 很大时，输入几乎全是噪声，网络能给出的最好预测接近所有数据的平均，能学的也不多。
- 中间那一段决定了构图和内容，loss 还有很大的下降空间。

所以应该把更多训练样本分给中间段。EDM 论文的图 5a 直接验证了这一点：训练后 loss 只在中间段明显下降，于是 EDM 让 $\ln\sigma$ 服从正态分布 $\mathcal N(-1.2,\,1.2^2)$，正好覆盖这一段。SD3 比较了均匀分布、logit-normal 等几种抽样分布，logit-normal(0, 1) 综合效果最好。logit-normal 的意思是：先抽一个服从正态分布的数 $u$，再用 sigmoid 把它压到 0 和 1 之间，$\sigma=1/(1+e^{-u})$。它两头少、中间多。这些分布和参数都是实验试出来的：有道理支撑，但没有公式能直接算出来。

### 4.1 shift 就是把分布整体平移

几乎所有现代代码在抽完 $\sigma$ 以后，还会再做一次 shift：

$$
\operatorname{shift}_s(\sigma)=\frac{s\,\sigma}{1+(s-1)\,\sigma}.
$$

$s>1$ 时，它把 $\sigma$ 往 1（纯噪声）那边推。这个公式看起来复杂，但换到 logit 坐标下就很简单。logit 是 sigmoid 的反函数，$\operatorname{logit}\sigma=\ln\big(\sigma/(1-\sigma)\big)$，它把 0 到 1 之间拉伸成整条实数轴。在这个坐标下，shift 只是加了一个常数：

$$
\operatorname{logit}\big(\operatorname{shift}_s(\sigma)\big)=\operatorname{logit}\sigma+\ln s .
$$

<details class="derive"><summary>推导</summary>

**第 1 步：算 $1-\operatorname{shift}_s(\sigma)$。** 通分：

$$
1-\frac{s\sigma}{1+(s-1)\sigma}=\frac{1+(s-1)\sigma-s\sigma}{1+(s-1)\sigma}=\frac{1-\sigma}{1+(s-1)\sigma}.
$$

**第 2 步：算比值。** 两式相除，分母 $1+(s-1)\sigma$ 抵消：

$$
\frac{\operatorname{shift}_s(\sigma)}{1-\operatorname{shift}_s(\sigma)}=\frac{s\,\sigma}{1-\sigma}.
$$

**第 3 步：取对数。** $\ln(ab)=\ln a+\ln b$，所以 $\operatorname{logit}\operatorname{shift}_s(\sigma)=\ln s+\ln\dfrac{\sigma}{1-\sigma}=\operatorname{logit}\sigma+\ln s$。

**第 4 步：对分布的作用。** 若 $\sigma$ 服从 logit-normal$(m,\text{std})$，即 $Z=\operatorname{logit}\sigma\sim\mathcal N(m,\text{std}^2)$，那么 $\operatorname{logit}\operatorname{shift}_s(\sigma)=Z+\ln s\sim\mathcal N(m+\ln s,\text{std}^2)$，也就是 logit-normal$(m+\ln s,\text{std})$。

**FLUX 的写法。** $e^\mu/(e^\mu+1/\sigma-1)$ 分子分母同乘 $\sigma$，得 $e^\mu\sigma/(e^\mu\sigma+1-\sigma)=e^\mu\sigma/(1+(e^\mu-1)\sigma)$，正是 $s=e^\mu$ 的 shift。

</details>

logit-normal 在 logit 坐标下就是一个正态分布，给它加一个常数，就是把这个正态分布平移。

<div class="key" id="r4">

shift $s$ 在 logit 坐标下就是平移 $\ln s$：logit-normal$(m,\,\text{std})$ 经过 shift $s$ 后变成 logit-normal$(m+\ln s,\,\text{std})$。调 shift 和调 logit-normal 的均值是同一回事。

</div>

FLUX.1 Kontext 技术报告的附录 A.2 也写了这一点。FLUX 的"动态 shift"就是 $s=e^\mu$。

<div class="tw-mount" data-widget="shift">

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-shift-mobile.svg" /><img src="/figures/tw-shift.svg" alt="左图：logit-normal(0,1) 在噪声水平 σ 上的密度，以及 shift 3 和 shift 8 之后的密度，后两者依次向纯噪声一端集中。右图：同样三个分布画在 logit σ 轴上，是三条形状相同、只是平移了 ln 3 和 ln 8 的高斯曲线。" width="1200" height="403" loading="lazy" /></picture>
<figcaption>在 σ 轴上看，shift 把分布推向噪声端；在 logit 轴上看，它只是把正态分布平移 ln s。</figcaption>
</figure>

</div>

### 4.2 分辨率和帧数：三种写法，同一个抽样分布

分辨率越高，需要的噪声越多。原因是高分辨率图像里相邻像素很像，加同样多的噪声，把周围像素平均一下，还是很容易看出原图。SD3 用一张所有像素颜色都相同的图推出：像素数从 $n$ 变到 $m$ 时，shift 应取 $\sqrt{m/n}$。从 256² 到 1024²，理论值是 4，论文实际用的是 3。

<details class="derive"><summary>推导：所有像素相同的图</summary>

**第 1 步：观测。** 设图像所有像素都等于同一个值 $c$，每个像素独立加噪：$z_i=(1-\sigma)c+\sigma\epsilon_i$，$\epsilon_i$ 是独立的标准高斯。

**第 2 步：从 $n$ 个像素估计 $c$。** 最自然的估计是平均后除以 $1-\sigma$：

$$
\hat c=\frac{1}{(1-\sigma)\,n}\sum_{i=1}^n z_i=c+\frac{\sigma}{1-\sigma}\cdot\frac1n\sum_{i=1}^n\epsilon_i .
$$

$n$ 个独立标准高斯的平均，方差是 $1/n$，标准差是 $1/\sqrt n$。所以估计误差的标准差是 $\dfrac{\sigma}{(1-\sigma)\sqrt n}$。像素越多，同样的 $\sigma$ 下越容易看出 $c$。

**第 3 步：要求两种分辨率一样难。** 令 $m$ 个像素在 $\sigma_m$ 时的误差等于 $n$ 个像素在 $\sigma_n$ 时的误差：

$$
\frac{\sigma_m}{(1-\sigma_m)\sqrt m}=\frac{\sigma_n}{(1-\sigma_n)\sqrt n}
\quad\Longrightarrow\quad
\frac{\sigma_m}{1-\sigma_m}=\sqrt{\frac mn}\cdot\frac{\sigma_n}{1-\sigma_n}.
$$

**第 4 步：取对数。** $\operatorname{logit}\sigma_m=\operatorname{logit}\sigma_n+\ln\sqrt{m/n}$。由结论 4，这就是 $s=\sqrt{m/n}$ 的 shift。256² 到 1024²，像素数变成 16 倍，$s=\sqrt{16}=4$。

</details>

附录 A 里的代码把这个想法写成了三种形式：

- **直接 shift**：SD3/SD3.5 固定用 3；FLUX 推理时按 token 数线性插值 $\mu$（256 个 token 时 0.5，4096 个 token 时 1.15，即 $s$ 从 1.65 到 3.16）；Open-Sora 2.0 训练时用 $s=\text{res\_lin}(\text{tokens})\cdot\sqrt{T}$，把帧数 $T$ 也算进去；LTX-2 按总 token 数调 logit 均值。
- **放大噪声**：JiT 和 SenseNova 不做 shift，而是把噪声乘一个系数 $c$：$(1-\sigma)x+c\,\sigma\epsilon$。噪声变成 $c$ 倍，相当于 $\sigma/(1-\sigma)$ 乘了 $c$，在 logit 坐标下就是平移 $\ln c$，抽样分布和 shift $c$ 的相同。但它还会改变 loss 的权重，见 4.3 节。SenseNova 发布的启动脚本里 $c=\sqrt{L/64}$，$L$ 是图像 token 数。它的基础抽样分布沿用 JiT：在 JiT 的方向（$t=1$ 为干净）上是 logit-normal(−0.8, 0.8)。$L=4096$ 时 $c=8$，logit 均值再往噪声那边移 $\ln 8\approx2.08$，变成 −2.88，抽到的样本里干净图所占比例的中位数只有约 0.05。和 shift 不同的是，放大噪声也会改变网络输入的大小，所以 SenseNova 额外加了一个 embedding，告诉网络当前的 $c$ 是多少。
- **缩放 $\sigma$**：Cosmos-Predict2 处理视频时把 EDM 的 $\sigma$ 乘以 $\sqrt{24}$，效果约等于 shift 4.9。

<details class="derive"><summary>推导：三种写法为什么给出同一个抽样分布，以及文中的数字</summary>

**FLUX 的 $\mu$。** 由上面的推导，动态 shift 就是 $s=e^\mu$：$e^{0.5}\approx1.65$，$e^{1.15}\approx3.16$。

**放大噪声。** 输入是 $(1-\sigma)x+c\,\sigma\epsilon$。令 $k=1-\sigma+c\sigma>0$，把输入除以 $k$：

$$
\frac{(1-\sigma)x+c\sigma\epsilon}{k}=(1-\sigma')\,x+\sigma'\epsilon,\qquad
\sigma'=\frac{c\sigma}{1-\sigma+c\sigma},\quad 1-\sigma'=\frac{1-\sigma}{1-\sigma+c\sigma}.
$$

所以放大噪声后的输入，就是标准路径在 $\sigma'$ 处的输入再乘一个常数 $k$。两式相除得 $\dfrac{\sigma'}{1-\sigma'}=c\cdot\dfrac{\sigma}{1-\sigma}$，取对数：$\operatorname{logit}\sigma'=\operatorname{logit}\sigma+\ln c$，和 shift $c$ 一样。输入上的区别只在多出来的整体缩放 $k$；权重上的区别在 4.3 节讲。

**SenseNova 的数字。** JiT 方向上 $\operatorname{logit}t\sim\mathcal N(-0.8,0.8^2)$，$t=1-\sigma$。因为 $\operatorname{logit}(1-\sigma)=\ln\frac{1-\sigma}{\sigma}=-\operatorname{logit}\sigma$，所以 $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$。再平移 $\ln c$，$c=\sqrt{L/64}$：

- $L=1024$：$c=4$，均值 $0.8+\ln4\approx0.8+1.39=2.19$。第 5、6 节的 logit-normal(2.19, 0.8) 就是这么来的。
- $L=4096$：$c=8$，均值 $0.8+\ln8\approx0.8+2.08=2.88$。正态分布的中位数是均值，sigmoid 单调，所以 $\sigma$ 的中位数是 $\operatorname{sigmoid}(2.88)\approx0.947$，干净图占比 $1-\sigma$ 的中位数约 0.053。

**缩放 $\sigma$。** EDM 的加噪是 $x_0+\sigma_e\epsilon$，除以 $1+\sigma_e$ 得到 rectified flow 的 $\sigma=\sigma_e/(1+\sigma_e)$，也就是 $\sigma/(1-\sigma)=\sigma_e$。把 $\sigma_e$ 乘 $k$，就是把 $\sigma/(1-\sigma)$ 乘 $k$，logit 平移 $\ln k$，等于 shift $k$。$k=\sqrt{24}\approx4.90$。

</details>

Wan 2.2 用了两个专家网络（MoE），把这个思路推到了头：一个专门处理噪声多的那一段，一个专门处理噪声少的那一段，在 $\sigma$ 轴上一刀切开，各自只在自己那段上训练。相当于每个专家用一个截断的抽样分布。

这一部分主要靠实验：分布的形状和参数是对比实验选出来的，推导只能告诉你往哪个方向调、大概调多少。

### 4.3 放大噪声和 shift 差在哪：权重有没有跟着搬

上一节说放大噪声 $c$ 倍和 shift $c$ 给出同一个抽样分布。但按 2.2 节的四个条件逐项对比，两者并不是同一个训练：放大噪声时，权重也跟着平移了。下面两列都用 JiT 和 SenseNova 的输出形式，即网络预测 x、在 v 上算 loss，权重换算到 ε-MSE 上：

| | shift $c$ | 噪声 ×$c$ |
|---|---|---|
| 采样密度 $p(\lambda)$ | 平移 $-2\ln c$ | 平移 $-2\ln c$，相同 |
| 权重 $w(\lambda)$ | 不动，$(1+\sigma_e)^2$ | 一起平移，$(c+\sigma_e)^2$ |
| 网络输入的大小 | 约为 1 | 随 σ 变化，最大到 $c$ |
| 网络收到的时间 | 平移后的 $\sigma'$，挤在 1 附近 | 原来的 σ，外加 $c$（SenseNova） |

**为什么要这样设计：让同一个 σ 在每个分辨率上都是同一件事。** 拿一张边长放大到 $c$ 倍的图，把噪声也放大 $c$ 倍，再把每个 $c\times c$ 的小块取平均。$c^2$ 个独立噪声平均后，标准差缩小到 $1/c$，正好抵消放大的 $c$ 倍。平均出来的小图，和低分辨率训练时在同一个 σ 上看到的输入完全一样。所以就图像的大致结构而言，模型在 σ = 0.7 时面对的问题，256² 和 2048² 一样难。

问题一样难，低分辨率上调好的配方就可以原样搬过来：σ 怎么抽、loss 的权重、$1/\sigma^2$ 的截断位置、时间嵌入用到的区间、推理时怎么分步，都不用改。JiT 的附录就是这么说的：从 256² 换到 512²，把噪声乘 2 是为了复用同一套配方，其余设置都没有动。SenseNova 把这个做法用到了一个模型同时训练多种分辨率的情况，每张图按自己的 token 数取 $c$，2048² 时 $c=8$。

**权重为什么也该跟着搬。** v-loss 的权重 $1/\sigma^2$ 是一种补偿：输入越干净，x 上的误差越小，所以要多放大一些（2.1 节）。它该在哪里放大多少，取决于"什么时候算干净"。分辨率提高以后，同样的 $\sigma_e$ 对应的图更容易看清，这条界线也就跟着移动了。shift 只搬了样本，没搬权重。样本都被推到 $\sigma'\approx1$ 附近，那里 $1/\sigma'^2$ 几乎处处等于 1，补偿就基本失效了。以 $c=8$、基础分布 logit-normal(0.8, 0.8) 为例，在分布的三个位置上算出 x 误差的权重：

| 样本在分布里的位置 | 256² 的原配方 | shift 8 | 噪声 ×8 |
|---|---|---|---|
| 最干净的 5% 处 | 7.2 | 1.46 | 7.2 |
| 中位数 | 2.1 | 1.12 | 2.1 |
| 最吵的 5% 处 | 1.26 | 1.03 | 1.26 |
| 两头相差 | 5.7 倍 | 1.4 倍 | 5.7 倍 |

shift 8 之后，名义上还在 v 上算 loss，实际已经接近直接在 x 上算 MSE。这两种 loss 的差别，JiT 在 256² 上测过（都预测 x）：在 x 上算，FID 是 10.14；在 v 上算，是 8.62。那个实验没有做 shift，所以只能说明这个权重有用，不能直接当作两种写法的差距。

反过来，如果不想改网络的输入，也可以保留 shift $c$，再给 v-loss 乘上 $\big(c(1-\sigma')+\sigma'\big)^2$。这样 $p$ 和 $w$ 都和放大噪声时相同，差别只剩网络的输入和时间条件。

<details class="derive"><summary>推导：小块平均、权重的平移，以及表里的数字</summary>

记低分辨率训练的输入为 $(1-\sigma)x+\sigma\epsilon$。高分辨率图的边长是它的 $c$ 倍，并假设低分辨率图就是高分辨率图按 $c\times c$ 小块取平均得到的。

**第 1 步：对高分辨率输入取平均。** 高分辨率的输入是 $z_i=(1-\sigma)x_i+c\,\sigma\epsilon_i$，$i$ 是小块里的像素，共 $c^2$ 个。取平均：

$$
\bar z=(1-\sigma)\,\bar x+c\,\sigma\,\bar\epsilon .
$$

$\bar\epsilon$ 是 $c^2$ 个独立标准高斯的平均，方差是 $1/c^2$，标准差是 $1/c$，所以 $c\,\bar\epsilon$ 又是标准高斯，记作 $\epsilon'$。于是 $\bar z=(1-\sigma)\bar x+\sigma\epsilon'$，和低分辨率训练在同一个 σ 上的输入同分布。

**第 2 步：loss 分成大致结构和细节两部分。** 记误差 $e_i=\hat x_i-x_i$，小块平均为 $\bar e$。把 $e_i$ 写成 $\bar e+(e_i-\bar e)$ 再平方，交叉项 $2\bar e\,(e_i-\bar e)$ 对 $i$ 求平均后为 0，因此

$$
\frac{1}{c^2}\sum_i e_i^2=\bar e^2+\frac{1}{c^2}\sum_i(e_i-\bar e)^2 .
$$

第一项是大致结构的误差，第二项是细节的误差。由第 1 步，如果网络估计 $\bar x$ 时只用到 $\bar z$，第一项和低分辨率时在同一个 σ 上的误差相同，记作 $E(\sigma)$。σ 的分布相同，权重也都是 $1/\sigma^2$，所以这一部分对目标函数的贡献 $p(\sigma)\,E(\sigma)/\sigma^2$ 也处处相同。

**第 3 步：换成 shift。** 由 4.2 节，同样的信息量在标准路径上位于 $\sigma'=\dfrac{c\sigma}{1-\sigma+c\sigma}$，误差还是 $E(\sigma)$，但代码乘的权重变成了 $1/\sigma'^2$。把两个权重写成同样的形式：

$$
\frac{1}{\sigma^2}=\Big(1+\frac{1-\sigma}{\sigma}\Big)^2,\qquad
\frac{1}{\sigma'^2}=\Big(\frac{1-\sigma+c\sigma}{c\sigma}\Big)^2=\Big(1+\frac1c\cdot\frac{1-\sigma}{\sigma}\Big)^2 .
$$

$c$ 越大，第二个式子越接近 1，也就是越接近在 x 上算 MSE。

**第 4 步：表里的数字。** $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$，正态分布 5% 和 95% 的位置在均值两侧 $1.645\times0.8=1.316$ 处，所以三个位置的 logit 是 −0.516、0.8、2.116。

- 不加 shift：$\sigma=\operatorname{sigmoid}(\cdot)=0.374,\ 0.690,\ 0.892$，$1/\sigma^2=7.2,\ 2.1,\ 1.26$。噪声 ×8 时 σ 的分布不变，所以数字相同。
- shift 8：logit 各加 $\ln8=2.079$，变成 1.563、2.879、4.195，$\sigma'=0.827,\ 0.947,\ 0.985$，$1/\sigma'^2=1.46,\ 1.12,\ 1.03$。

**第 5 步：换算到 ε-MSE。** 噪声 ×$c$ 时，输入除以 $1-\sigma$ 得到 $x+\frac{c\sigma}{1-\sigma}\epsilon$，所以 $\sigma_e=\frac{c\sigma}{1-\sigma}$，解出 $\sigma=\frac{\sigma_e}{c+\sigma_e}$。2.2 节推导过 $\|\hat x-x\|^2=\sigma_e^2\|\hat\epsilon-\epsilon\|^2$，两边乘 $1/\sigma^2=\big(\frac{c+\sigma_e}{\sigma_e}\big)^2$，权重就是 $(c+\sigma_e)^2$。取 $c=1$ 就是标准 flow 的 $(1+\sigma_e)^2$。又因为 $(c+\sigma_e)^2=c^2(1+\sigma_e/c)^2$，$c^2$ 是常数，剩下的部分只依赖 $\sigma_e/c$，所以它正是原来的权重在 $\ln\sigma_e$ 上平移 $\ln c$，在 λ 上平移 $-2\ln c$。

**第 6 步：给 shift 补上权重。** 要补的倍数是 $\dfrac{1/\sigma^2}{1/\sigma'^2}=\Big(\dfrac{\sigma'}{\sigma}\Big)^2=\Big(\dfrac{c}{1-\sigma+c\sigma}\Big)^2$。代码里只有 $\sigma'$，所以要把它换成 $\sigma'$ 的函数。由 4.2 节，$1-\sigma'=\dfrac{1-\sigma}{1-\sigma+c\sigma}$，因此

$$
c(1-\sigma')+\sigma'=\frac{c(1-\sigma)+c\sigma}{1-\sigma+c\sigma}=\frac{c}{1-\sigma+c\sigma},
$$

正好是要补的倍数的平方根。

</details>

下图是 2.2 节的同一个工具，已经选好了这两套配置。左上图里两条采样曲线重合，右上图里目标函数不重合。

<div class="tw-mount" data-widget="equiv" data-preset="noise"></div>

这个做法也有代价和没有验证的地方：

- **"一样难"只对大致结构成立。** 高分辨率多出来的细节在低分辨率图里并不存在，要在噪声比较小的时候才学得到。而两种写法都把样本推离了那里：$\sigma_e<1$（噪声比信号弱，取 $\sigma_d=1$）的样本，在基础分布里占 16%，$c=8$ 时只剩约 0.016%。放大噪声的权重在这一段更大（$\sigma_e=1$ 处是 shift 的约 20 倍），能补回一些，但样本太少，梯度会很抖（第 5 节）。
- **网络输入的大小不再固定。** $c=8$ 时，输入的标准差在约 1 到 8 之间变化，代码里没有再做归一化。JiT 每个分辨率单独训练一个模型，$c$ 是常数，所以不需要告诉网络。SenseNova 在一个模型里混合多种分辨率，同一个 σ 配上不同的 $c$，噪声大小就不同，所以加了 noise-scale embedding。
- **论文里没有直接的对照实验。** 两篇论文给出的理由都是让各分辨率的信噪比一致。"权重也跟着搬"是我从它们的公式推出来的，我没有在论文里找到"噪声 ×$c$"和"shift $c$"的对比，所以不知道它在大模型上实际带来多少提升。4.4 节是我自己做的一个小规模对照。

把噪声相对图像放大的想法早就有了。Chen (2023) 把图像乘一个小于 1 的系数，效果相同，并发现分辨率越高，最好的系数越小。不同的是，他们会先把输入归一化到单位方差，再送进网络。

### 4.4 对照实验：shift 8 和噪声 ×8

4.3 节只说明了两种写法的权重不同，没说这个不同有多大用。我没找到现成的对比，所以自己做了一个小的。先说结果：**shift 8 和噪声 ×8 没有分出稳定的高下；跟着搬的那个权重确实让低噪声处的预测更准，但采样走到底时，这点好处不一定留得住。**

**数据。** 64×64 的画布分成 2×2 四格，每格一个彩色的 MNIST 数字，对角的两格颜色相同。这样图里有两层信息：8×8 小块的平均颜色对应大致结构（哪里有颜色、颜色怎么搭配），笔画对应细节。$c=8$ 正好是画布边长 64 和小块平均后的边长 8 之比。

**分组。** 两种写法有两处不同：网络的输入（连同时间），和 x 误差上的权重。只比较这两种写法，看到差别也不知道是哪一处造成的，所以把两处拆开，两两搭配成四组：

| 组 | 网络输入 | x 误差的权重 | 为什么要有它 |
|---|---|---|---|
| S | shift：$(1-\sigma')x+\sigma'\epsilon$ | $1/\sigma'^2$ | 普通的 shift 8 |
| N | 噪声放大：$(1-\sigma)x+8\sigma\epsilon$ | $1/\sigma^2$ | JiT 和 SenseNova 的写法 |
| SW | shift | $1/\sigma^2$ | 给 shift 补上 4.3 节那个权重；和 S 只差权重 |
| NW | 噪声放大 | $1/\sigma'^2$ | 去掉 N 里跟着搬的权重；和 N 只差权重 |

同一个种子下，四组的初始参数、图片、噪声和 σ 全部相同，所以可以按种子一对一地比较。

<div class="setup">

像素空间的 DiT（约 750 万参数），预测 x；batch 256，15000 步，Adam，每组 3 个种子。学习率按每组 5000 步试跑的最好结果选：S、SW 用 2e-3，N、NW 用 3e-3。主要指标是**细节距离**：用一个数字分类器提取特征，比较生成图和真图的特征分布，算法和 FID 相同，越低越好；真图和真图比是 4.3。代码、开跑前写下的预测和全部数字在 `experiments/shift_vs_noise/` 里。

</div>

<details class="derive"><summary>完整的实验设置</summary>

| 项目 | 设置 |
|---|---|
| σ 的分布 | $\operatorname{logit}\sigma\sim\mathcal N(0.8,0.8^2)$，和 JiT、SenseNova 相同；$\sigma'=\frac{8\sigma}{1-\sigma+8\sigma}$ |
| 权重 | $1/\sigma^2$ 或 $1/\sigma'^2$，分母里的 σ 最小截断到 0.05；再除以各自的平均值，让每组的平均权重都是 1 |
| 模型 | DiT，宽 256，6 层，4 个注意力头，patch 8×8，共 64 个 token |
| 优化 | Adam，$\beta=(0.9,0.95)$，前 500 步预热，之后学习率不变；EMA 0.9995 |
| 学习率试跑 | 1e-4、3e-4、1e-3、2e-3、3e-3，种子 0，5000 步；N、NW 的最优值在上限，所以又试了 5e-3，N 在 5e-3 时发散 |
| 采样 | Euler，σ 从 1 到 0 均匀分成 50 步或 200 步；四组的初始噪声相同 |
| 评估 | 每次生成 10000 张；分类器的数字准确率 98.4%，颜色 100% |

</details>

**采样在哪里收尾很要紧。** Euler 的最后一步，直接输出网络在最后一个非零噪声处预测的 x。采 50 步时，那里 $\sigma_e=0.16$，训练几乎从没到过：整个训练约 384 万个样本，$\sigma_e<0.3$ 的期望只有 0.6 个。试跑时发现，采 200 步往往比 50 步还差，所以在正式实验之前加了第二个指标：采 200 步，走到 $\sigma_e\approx1$ 就直接输出预测的 x。看完正式结果后，又补测了停在 $\sigma_e\approx0.3$ 的情况，这一列是事后加的。

| 组 | 50 步走到底（主要指标） | 停在 $\sigma_e\approx1$ | 停在 $\sigma_e\approx0.3$（事后） |
|---|---|---|---|
| S | 201 / 325 / 205 | 199 / 298 / 224 | 161 / 307 / 172 |
| N | 277 / 291 / 343 | 277 / 269 / 226 | 259 / 243 / 293 |
| SW | 548 / 644 / 201 | 184 / 278 / 210 | 152 / 242 / 151 |
| NW | 491 / 319 / 304 | 290 / 367 / 318 | 318 / 293 / 296 |

表里是细节距离，每格依次是种子 0、1、2。正式实验开跑前定好的标准是：前两列里 3 个种子的方向都一致，才算明确的差别。

**S 对 N：没有稳定差别。** 三列里都是 S 赢两个种子、输一个。同一组换个种子，数字就能差一百多，3 个种子分不出更小的差别。

**权重：低噪声处更准，但没有达到上面的标准。** S 和 SW 比，NW 和 N 比，都只差权重，学习率也相同：

- **单步预测更准。** 在 $\sigma_e=1$ 处，用 $1/\sigma^2$ 的一方，6 次配对里细节误差全部更低，低 6% 到 14%。到 $\sigma_e=3$，差别最多 4%；分布里从中位数往上的那些噪声水平，看不出差别。这和推导一致：$1/\sigma^2$ 多给的权重都在低噪声那头。
- **提前停下时，生成也更好。** 停在 $\sigma_e\approx1$，6 次配对全部更好，好 5% 到 29%；停在 0.3 也是 6 次全部更好。
- **走到底时不成立。** 6 次里只有 3 次更好，SW 种子 0 和 1 的细节距离是 S 的 2.7 倍和 2 倍。我开跑前预测 N 和 SW 会更好，主要指标没有支持这个预测。

**SW 为什么走到底会变差。** 直接测各噪声水平上的预测误差，SW 的种子 0 从 $\sigma_e\approx0.16$ 往下开始坏掉，种子 1 从 0.04 往下坏掉，0.04 处的总误差是 S 的 33 倍和 14 倍；种子 2 完全正常。其余三组没有崩坏，只有 S 的误差有小幅升高。四组在那里都没有训练样本，所以"没训练到"只是前提，不能解释为什么只有 SW 坏。种子 1 还有一处对不上：50 步采样最后停在 0.16，在真图加噪上测，那里的误差是正常的，生成结果却很差。这两点的原因我都没有查清。

**输入：没有定论。** 权重相同时，提前停下的两列里，多数配对是 shift 输入更好，但不是全部。而且 shift 输入的两组学习率是 2e-3，噪声放大的两组是 3e-3，这里混进了学习率的影响。

**对使用的建议：**

- 从这个实验看，没有理由为了质量，专门把 shift 换成放大噪声，或者反过来。放大噪声的实际好处是 4.3 节说的配方不用重调。
- 想要那个权重，可以直接给 shift 补上，但要检查采样的最后几步是不是落在训练没到过的低噪声处。在那里可以提前停，也可以在训练时混入少量低噪声样本。后一种办法我没有试。
- 提前停也有代价。停在 $\sigma_e\approx1$ 时，S、N、NW 三组所有种子的数字都变得更不清楚：分类器很有把握的比例平均低了约 0.07。停在 0.3 时没有统计这一项。

**局限。** 模型小、图片是合成的，每个模型只训练一种分辨率，也没有用 VAE。最好的一组细节距离也有 150 左右，离真图的 4.3 还很远。所以这个实验不能说明 SenseNova 在 2048² 上从放大噪声里得到了多少。

## 5. 两种办法的真正区别：梯度的波动

第 1 节说两种办法的平均梯度一样。这一节算它们每一步的梯度波动有多大。

### 5.1 用权重时，梯度更抖

先定义几个量。记单个样本、不乘权重时的梯度为 $g_\theta(\sigma)$（它还取决于随机抽到的 $x$ 和 $\epsilon$）。令 $r(\sigma)^2=\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2$，可以理解为噪声水平 $\sigma$ 上梯度有多大。

为了比较波动，看单个样本梯度平方的平均值，也就是二阶矩。在最优解附近，平均梯度是 0，二阶矩就等于方差，它决定了训练到最后会在最优解附近抖得多厉害。两种办法的二阶矩分别是

$$
\begin{aligned}
\text{A：按 } q \text{ 抽，乘 } Z\quad &M_A=Z^2\,\mathbb E_{q}[r^2]=Z\,\mathbb E_p[w\,r^2],\\
\text{B：按 } p \text{ 抽，乘 } w\quad &M_B=\mathbb E_p[w^2\,r^2].
\end{aligned}
$$

<details class="derive"><summary>推导</summary>

**第 1 步：A 的二阶矩。** A 的单样本梯度是 $Z\,g_\theta(\sigma)$，$\sigma\sim q$。先对 $x,\epsilon$ 取平均，再对 $\sigma$ 取平均（全期望公式）：

$$
M_A=\mathbb E_{\sigma\sim q}\Big[\mathbb E_{x,\epsilon}\|Z\,g_\theta(\sigma)\|^2\Big]=Z^2\int q\,r^2\,d\sigma=Z^2\int\frac{p\,w}{Z}\,r^2\,d\sigma=Z\,\mathbb E_p[w\,r^2].
$$

**第 2 步：B 的二阶矩。** B 的单样本梯度是 $w(\sigma)\,g_\theta(\sigma)$，$\sigma\sim p$：

$$
M_B=\mathbb E_{\sigma\sim p}\Big[w(\sigma)^2\,\mathbb E_{x,\epsilon}\|g_\theta(\sigma)\|^2\Big]=\mathbb E_p[w^2\,r^2].
$$

**第 3 步：两者的均值相同。** 由 1 节的推导，两者的期望都是 $\int p\,w\,\nabla_\theta\ell_\theta\,d\sigma=\nabla_\theta\mathcal L$（A 已经乘了 $Z$）。

**第 4 步：二阶矩之差就是方差之差。** 对任意随机向量 $X$，$\mathbb E\|X\|^2=\operatorname{tr}\operatorname{Cov}(X)+\|\mathbb EX\|^2$。两者均值相同，所以 $M_B-M_A$ 正好等于两者总方差之差，这在任何 $\theta$ 处都成立。在最优解处均值为 0，二阶矩本身就是方差。

</details>

如果各噪声水平的梯度大小 $r(\sigma)$ 差不多，两者之比就是

$$
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{\mathbb E_p[w]^2}=\frac{1}{\text{ESS}},\qquad
\text{ESS}=\frac{(\mathbb E_p w)^2}{\mathbb E_p[w^2]}\le1 .
$$

ESS（effective sample size，有效样本比例）来自重要性采样，是一个 0 到 1 之间的数，衡量权重有多均匀。权重全都一样时 ESS = 1；权重越不均匀，ESS 越小，梯度越抖。举几个例子：均匀抽样、再用 logit-normal(0, 1) 的密度作权重，ESS 是 0.78。目标分布越集中，ESS 越小：SD3 加 shift 3 时是 0.56，SenseNova 在 $L=1024$ 时对应的分布只有 0.23。

<div class="tw-mount" data-widget="ess"></div>

<details class="derive"><summary>推导：比值为什么是 1/ESS，ESS 为什么叫有效样本比例</summary>

**第 1 步：比值。** 设 $r(\sigma)^2\equiv r^2$ 是常数，可以提到期望外面：

$$
M_A=Z\,r^2\,\mathbb E_p[w]=r^2\,(\mathbb E_pw)^2,\qquad M_B=r^2\,\mathbb E_p[w^2],\qquad
\frac{M_B}{M_A}=\frac{\mathbb E_p[w^2]}{(\mathbb E_pw)^2}=\frac{1}{\text{ESS}} .
$$

**第 2 步：$\text{ESS}\le1$。** 方差非负：$\operatorname{Var}_p(w)=\mathbb E_p[w^2]-(\mathbb E_pw)^2\ge0$，所以 $(\mathbb E_pw)^2\le\mathbb E_p[w^2]$。等号当且仅当 $w$ 是常数，也就是不加权。

**第 3 步：为什么叫有效样本比例。** 设 $N$ 个样本 $X_i$ 独立、方差都是 $s^2$，加权平均 $\bar X=\sum_iw_iX_i/\sum_iw_i$ 的方差是

$$
\operatorname{Var}(\bar X)=\frac{\sum_iw_i^2\,s^2}{(\sum_iw_i)^2}=\frac{s^2}{N_\text{eff}},\qquad
N_\text{eff}=\frac{(\sum_iw_i)^2}{\sum_iw_i^2} .
$$

不加权时 $N_\text{eff}=N$。$N_\text{eff}/N=\big(\frac1N\sum w_i\big)^2\big/\frac1N\sum w_i^2$，样本多时趋于 ESS。所以加权的 $N$ 个样本，噪声和不加权的 $N\cdot\text{ESS}$ 个样本一样。

**第 4 步：文中的数字。** 基础分布是 $[0,1]$ 上的均匀分布，$p\equiv1$，权重 $w=p^*$。于是 $\mathbb E_pw=\int p^*=1$，$\mathbb E_p[w^2]=\int(p^*)^2$，$\text{ESS}=1\big/\int_0^1p^*(\sigma)^2\,d\sigma$。对三个 logit-normal 做数值积分，得到 0.776、0.564、0.225，即文中的 0.78、0.56、0.23。

</details>

<div class="key" id="r5">

用权重实现一个分布（B），单个样本梯度的二阶矩大约是用采样实现（A）的 $1/\text{ESS}$ 倍，其中 $\text{ESS}=(\mathbb E_pw)^2/\mathbb E_p[w^2]\le1$，权重越不均匀越小。这在各噪声水平梯度大小 $r(\sigma)$ 差不多时成立。

</div>

那把权重全部挪进采样，是不是就最好？也不完全是。如果允许任意选抽样分布 $\tilde q$（再乘相应的权重，保证平均梯度不变），波动最小的选择是

$$
\tilde q^{\,*}(\sigma)\ \propto\ p(\sigma)\,w(\sigma)\,r(\sigma),\qquad M^*=\big(\mathbb E_p[w\,r]\big)^2 .
$$

<details class="derive"><summary>推导</summary>

**第 1 步：任意 $\tilde q$ 都无偏。** 从 $\tilde q$ 抽 $\sigma$，单样本梯度取 $\frac{p\,w}{\tilde q}\,g_\theta(\sigma)$。它的期望是 $\int\tilde q\cdot\frac{p\,w}{\tilde q}\,\nabla\ell=\int p\,w\,\nabla\ell$，和 A、B 一样（要求 $p\,w>0$ 的地方 $\tilde q>0$）。

**第 2 步：二阶矩。** 和上面一样先对 $x,\epsilon$ 平均：

$$
M(\tilde q)=\mathbb E_{\tilde q}\Big[\Big(\frac{p\,w}{\tilde q}\Big)^2r^2\Big]=\int\tilde q\cdot\frac{p^2w^2r^2}{\tilde q^2}\,d\sigma=\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma .
$$

**第 3 步：下界（Cauchy–Schwarz）。** 对函数 $a,b$，$\big(\int ab\big)^2\le\int a^2\cdot\int b^2$，等号当且仅当 $a\propto b$。取 $a=p\,w\,r/\sqrt{\tilde q}$，$b=\sqrt{\tilde q}$：

$$
\Big(\int p\,w\,r\,d\sigma\Big)^2\le\int\frac{p^2w^2r^2}{\tilde q}\,d\sigma\cdot\int\tilde q\,d\sigma=M(\tilde q)\cdot1 .
$$

**第 4 步：取等条件。** $a\propto b$ 即 $p\,w\,r/\sqrt{\tilde q}\propto\sqrt{\tilde q}$，即 $\tilde q\propto p\,w\,r$。代入 $\tilde q^*=p\,w\,r/K$，$K=\int p\,w\,r$：$M(\tilde q^*)=\int p^2w^2r^2\cdot\frac{K}{p\,w\,r}=K\int p\,w\,r=K^2$，正好达到下界。

**第 5 步：和 A、B 比较。** A 是 $\tilde q=q$（权重 $p\,w/q=Z$），B 是 $\tilde q=p$（权重 $w$），都是这个估计量的特例，所以 $M^*\le M_A$，$M^*\le M_B$。若 $r$ 是常数，$\tilde q^*\propto p\,w\propto q$，最优分布就是 A。

</details>

也就是说，最理想的抽样分布还要再乘上各噪声水平的梯度大小 $r(\sigma)$：梯度大的地方多抽，梯度小的地方少抽。常见的权重设计都不考虑这一项。只有 $r$ 在各噪声水平上差不多时，A 才是最好的。

以往的论文都支持这个结论：

- Improved DDPM（Nichol & Dhariwal, 2021）发现，直接优化 DDPM 理论推出的那个带权重的目标（变分下界）时，梯度噪声太大。于是按 $p_t\propto\sqrt{\mathbb E[L_t^2]}$ 抽 timestep，再乘 $1/p_t$ 保证平均不变，相当于把权重挪进了采样。
- Song et al.（2021）在 CIFAR-10 上训练时，均匀抽样再乘权重，loss 的方差是 98.48；改成按权重抽样，降到 0.068。
- Hang et al.（2024）的附录 A.6 做了最直接的对比：同一个 Cosine-Ply 分布，用来抽样时 FID-10K 是 7.98，改成 loss 权重是 8.88（越低越好）。
- Kim et al.（2025）测到不同 timestep 的梯度方差最多相差约 100 倍，说明上面最优分布里的 $r(\sigma)$ 在真实模型里确实差别很大。

### 5.2 实际例子：采样和权重互相抵消

DiffSynth-Studio 是 ModelScope 的训练框架。Wan 和 Qwen-Image 的官方仓库只有推理代码，大家训练这两个模型时基本都用它。它训练 Wan 时两种办法同时开着：

```python
# diffsynth/diffusion/flow_match.py：网格先做 shift 5
sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
# 再定义一个钟形权重，两端为 0，平均为 1
y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
bsmntw_weighing = (y - y.min()) * (steps / (y - y.min()).sum())
# diffsynth/diffusion/loss.py：均匀抽一个网格下标，loss 乘权重
timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
loss = loss * pipe.scheduler.training_weight(timestep)
```

在 shift 5 的网格上均匀抽下标，等于先抽 $u\sim U(0,1)$，再令 $\sigma=5u/(1+4u)$。反过来解出 $u=\sigma/(5-4\sigma)$，$du/d\sigma=5/(5-4\sigma)^2$，所以抽到的 $\sigma$ 的密度是 $p(\sigma)\propto 5/(5-4\sigma)^2$，纯噪声那头被抽到的频率是干净那头的 25 倍。而钟形权重在 $\sigma=1$ 处是 0。也就是说，采样拼命往纯噪声那头抽，权重又把那头的 loss 乘得接近 0。结果见下图。

<details class="derive"><summary>推导：抽样密度和图里的数字</summary>

**第 1 步：变量替换。** 均匀抽网格下标，相当于 $u\sim U(0,1)$，$\sigma=g(u)=\dfrac{su}{1+(s-1)u}$。$g$ 单调递增，反解：$\sigma\big(1+(s-1)u\big)=su\Rightarrow\sigma=u\big(s-(s-1)\sigma\big)\Rightarrow u=\dfrac{\sigma}{s-(s-1)\sigma}$。

**第 2 步：密度。** 单调变换的密度公式是 $p(\sigma)=p_u(u)\,\Big|\dfrac{du}{d\sigma}\Big|$，而 $p_u\equiv1$。用商的求导法则：

$$
\frac{du}{d\sigma}=\frac{\big(s-(s-1)\sigma\big)+(s-1)\sigma}{\big(s-(s-1)\sigma\big)^2}=\frac{s}{\big(s-(s-1)\sigma\big)^2}.
$$

$s=5$ 时 $p(\sigma)=5/(5-4\sigma)^2$，$p(0)=1/5$，$p(1)=5$，两端相差 25 倍。

**第 3 步：$[0.9,1)$ 的样本占比。** $\sigma\ge0.9\iff u\ge\dfrac{0.9}{5-4\times0.9}=\dfrac{0.9}{1.4}\approx0.643$，而 $u$ 均匀，所以占比约 $1-0.643=0.357$，即 36%。

**第 4 步：权重占比和 ESS。** 在 DiffSynth 的 1000 个网格点 $\sigma_i$ 上直接求和：权重占比是 $\sum_{\sigma_i\ge0.9}w_i\big/\sum_iw_i\approx0.10$；ESS 是 $(\sum_iw_i)^2\big/\big(1000\sum_iw_i^2\big)\approx0.69$（第 5.1 节第 3 步的公式）。真正起作用的分布 $p(\sigma)w(\sigma)$ 在 $\sigma\approx0.8$ 处最大。

</details>

<div class="tw-mount" data-widget="diffsynth">

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-diffsynth-mobile.svg" /><img src="/figures/tw-diffsynth.svg" alt="左图：DiffSynth 训练 Wan 时的采样密度从 σ=0 的 0.2 单调上升到 σ=1 的 5，钟形 loss 权重在 σ=0.5 处最大、两端为 0，两者乘积的峰在 σ 约 0.8。右图：按 σ 分成 10 个区间，最后一个区间 [0.9, 1.0) 拿到 36% 的样本，但只占 10% 的有效权重；权重的 ESS/N 为 0.69。" width="1200" height="403" loading="lazy" /></picture>
<figcaption>DiffSynth 训练 Wan 时，采样把 batch 推向纯噪声端，权重又把那一端的梯度压回去。</figcaption>
</figure>

</div>

$\sigma\in[0.9,1.0)$ 这一段拿到了 36% 的样本，却只占 10% 的权重。按上一节的公式，这组权重的 ESS 是 0.69，约 31% 的 batch 等于白算。其实同样的效果（乘积 $p\cdot w$，峰值在 $\sigma\approx0.8$）可以直接按这个分布抽样得到，一个样本都不浪费。

### 5.3 用 Adam 时会怎样

上面的分析针对 SGD。大模型一般用 Adam，它的更新是

$$
\Delta\theta=-\eta\,\frac{\hat m}{\sqrt{\hat v}+\varepsilon},
$$

其中 $\hat m$ 是梯度的滑动平均，$\hat v$ 是梯度平方的滑动平均（这里的 $\hat v$ 和前面的速度 $v$ 无关）。Adam 用 $\sqrt{\hat v}$ 去除梯度，相当于按梯度的历史大小自动调节步长。这带来三个后果：

1. **权重整体乘多少都没关系。** 权重乘一个常数，$\hat m$ 和 $\sqrt{\hat v}$ 同比例变大，相除以后不变。所以只有权重随 $\sigma$ 变化的相对形状才重要，平均值 $Z$ 无所谓。
2. **梯度越抖，步子越小。** 粗略地说，$\hat m\approx G$（梯度的平均值，也就是有用的信号），$\hat v\approx G^2+\operatorname{Var}$（Var 是梯度的方差），所以每个坐标的步长约为 $\eta\,|G|/\sqrt{G^2+\operatorname{Var}}$。信号一样时，方差越大，分母越大，步子越小。B 的方差更大，所以学习率相同时，它每一步走得更短。
3. **偶尔的大梯度会影响很久。** 如果权重在某些 $\sigma$ 上特别大，偶尔会抽到一个特别大的梯度，$\hat v$ 跟着跳高。$\beta_2=0.999$ 时，$\hat v$ 大约记得最近 1000 步，这 1000 步里步长都被压小。EDM2 把 $\beta_2$ 调到 0.99，就是为了让 Adam 忘得快一点。

<details class="derive"><summary>推导：三个后果，以及步长缩小 √(1/ESS) 倍</summary>

下面忽略分母里很小的 $\varepsilon$，并且每个坐标分开看。

**后果 1：整体缩放。** 把所有梯度乘 $c>0$。$\hat m$ 是梯度的线性组合，变成 $c\,\hat m$；$\hat v$ 是梯度平方的线性组合，变成 $c^2\hat v$，所以 $\sqrt{\hat v}$ 变成 $c\sqrt{\hat v}$。相除，$c$ 抵消，更新不变。

**后果 2：方差压低步长。** 设各步的梯度独立同分布，均值 $G$、方差 $\operatorname{Var}$。$\hat m$ 和 $\hat v$ 是滑动平均（权重和为 1，偏差修正正是为此），所以 $\mathbb E[\hat m]=G$，$\mathbb E[\hat v]=\mathbb E[g^2]=\operatorname{Var}+G^2$（最后一步是方差的定义 $\operatorname{Var}=\mathbb E[g^2]-G^2$）。用期望代替随机量（滑动平均窗口长时成立），每步约为

$$
\eta\,\frac{G}{\sqrt{G^2+\operatorname{Var}}} .
$$

**后果 3：记忆长度。** $\hat v$ 给 $k$ 步之前的梯度平方的权重是 $(1-\beta_2)\beta_2^k$。平均年龄是

$$
\sum_{k\ge0}k\,(1-\beta_2)\beta_2^k=\frac{\beta_2}{1-\beta_2},
$$

$\beta_2=0.999$ 时约 1000 步，$\beta_2=0.99$ 时约 100 步。

**步长缩小 $\sqrt{1/\text{ESS}}$ 倍。** 训练后期 $G\approx0$，$\hat v\approx\operatorname{Var}$。batch 大小为 $N$ 时，batch 平均梯度的方差是单样本方差除以 $N$，两种写法除以同一个 $N$。由 5.1 节，单样本方差之比 $\approx M_B/M_A=1/\text{ESS}$，所以 $\sqrt{\hat v_B}/\sqrt{\hat v_A}\approx\sqrt{1/\text{ESS}}$。学习率相同时，B 的步长约为 A 的 $\sqrt{\text{ESS}}$ 倍。这里假设噪声在各坐标上的相对分布两种写法差不多，所以总二阶矩之比也适用于单个坐标。

</details>

<div class="key" id="r6">

用 Adam 时，权重整体乘多少无关紧要，但梯度方差变大会抬高 $\sqrt{\hat v}$，让每一步变短，大约短 $\sqrt{1/\text{ESS}}$ 倍。权重特别大的地方偶尔产生的大梯度，还会让之后很长一段时间的步长都偏小。

</div>

梯度裁剪（比如 SenseNova 的 `clip_grad_norm=1.0`）在 Adam 之前把过大的梯度缩小，可以挡住这些大梯度，但被裁剪的那一步方向也会被改变。我没找到专门研究"loss 权重和 Adam 如何相互影响"的扩散论文，上面三点是我自己的推论，第 6 节用实验检验第 2 点。

### 5.4 两种办法的曲率相同

还有一个问题：两种办法会不会让优化问题本身的形状不同？不会。描述 loss 曲面弯曲程度的是 Hessian（二阶导数矩阵），两种办法的平均 Hessian 都是 $\mathbb E_p[w(\sigma)\,H_\sigma]$，完全一样。所以 loss 曲面的形状、最优解、哪些方向难优化，全都相同。如果目标是二次函数，两种办法唯一的区别就是梯度噪声。下一节的实验就利用这一点，把梯度噪声单独拿出来测。

<details class="derive"><summary>推导：两种写法的 Hessian 相同</summary>

对 $\theta$ 求两次导，同样假设求导可以移进积分：

$$
\nabla_\theta^2\mathcal L=\int p\,w\,\nabla_\theta^2\ell_\theta\,d\sigma=\mathbb E_p\big[w\,H_\sigma\big],\qquad H_\sigma=\nabla_\theta^2\ell_\theta(\sigma).
$$

B 优化的就是 $\mathcal L$。A 优化的是 $\mathbb E_q[\ell]$，乘 $Z$ 后 Hessian 是 $Z\int\frac{p\,w}{Z}H_\sigma=\mathbb E_p[w\,H_\sigma]$，完全相同。

</details>

<details class="derive"><summary>推导：为什么"改权重"等于"缩小 batch"</summary>

考虑二次目标 $\mathcal L(\theta)=\mathcal L^*+\frac12e^\top He$，$e=\theta-\theta^*$。batch 大小为 $N$ 的 SGD：

$$
e_{k+1}=e_k-\eta\big(He_k+\xi_k\big)=(I-\eta H)\,e_k-\eta\,\xi_k ,
$$

$\xi_k$ 是 batch 平均梯度的噪声，均值 0、协方差 $\Sigma/N$，$\Sigma$ 是单样本梯度在最优解处的协方差，且 $\operatorname{tr}\Sigma=M$（最优解处均值为 0，二阶矩等于总方差）。

**第 1 步：稳态协方差。** 记 $P=\mathbb E[e_ke_k^\top]$，稳态时 $P$ 不随 $k$ 变。噪声和当前误差独立，所以

$$
P=(I-\eta H)P(I-\eta H)+\eta^2\frac{\Sigma}{N}
\quad\Longrightarrow\quad
HP+PH=\eta\,HPH+\eta\frac{\Sigma}{N}.
$$

**第 2 步：小学习率近似。** $\eta HPH$ 比 $HP$ 小一个 $\eta$ 的量级，略去得 $HP+PH\approx\eta\Sigma/N$。两边取迹，$\operatorname{tr}(HP)=\operatorname{tr}(PH)$，所以 $\operatorname{tr}(HP)\approx\eta\operatorname{tr}(\Sigma)/(2N)$。

**第 3 步：excess。** $\mathbb E[\mathcal L-\mathcal L^*]=\frac12\mathbb E[e^\top He]=\frac12\operatorname{tr}(HP)\approx\dfrac{\eta\,M}{4N}$。它只通过 $M/N$ 依赖梯度噪声。

**第 4 步：比较。** B 用 batch $N$：$M_B/N=M_A/(N\cdot\text{ESS})$，和 A 用 batch $N\cdot\text{ESS}$ 完全一样。由 5.4 节第一个推导，两者的 $H$ 也相同，所以稳态的 excess 相同。若进一步两者的噪声协方差只差一个倍数（$\Sigma_B\approx\Sigma_A/\text{ESS}$，而不只是迹成比例），整个训练动态也相同。

</details>

## 6. 一个能算出最优解的小实验

### 6.1 设定

真实的扩散模型里很多因素混在一起，很难单独看出梯度噪声的影响。所以我设计了一个凸的小问题，最优解能直接算出来：

- **数据**：平面上 8 个高斯分布的混合（8 个点围成一圈，每个点周围有少量散开）。加噪方式和预测目标同本文记号，$x_\sigma=(1-\sigma)x+\sigma\epsilon$，$v=\epsilon-x$。
- **模型**：线性模型 $\hat v=\phi(x_\sigma,\sigma)^\top\theta$。$\phi$ 是固定不变的 530 维特征（随机 Fourier 特征加 Legendre 多项式），只训练 $\theta$。这样目标函数是 $\theta$ 的二次函数，可以用 200 万个样本直接解出最优解 $\theta^*$ 和最优值 $J^*$，再测训练过程中的 $J(\theta)-J^*$，也就是离最优还差多少（下文叫 excess）。由 5.4 节，两种办法在这里的 Hessian 完全一样，所以看到的任何差别都只来自梯度噪声。

我选了四个目标分布 $p^*$，每个都对应一个真实模型的配置：

| 目标分布 | 对应的真实配置 | B 的 ESS |
| :--- | :--- | :--- |
| logit-normal(0, 1) | SD3 默认 | 0.78 |
| shift-5 网格 × 钟形权重 | DiffSynth 训练 Wan | 0.69 |
| logit-normal(ln 3, 1) | SD3 加 shift 3 | 0.56 |
| logit-normal(2.19, 0.8) | SenseNova 在 $L=1024$ 时对应的分布 | 0.23 |

每个目标分布用四种方式实现，它们的平均梯度都一样：

- **A**：直接按 $p^*$ 抽，不加权（改采样）。
- **B**：按一个基础分布抽，乘 $p^*/\text{基础分布}$（改权重）。三个 logit-normal 目标（第 1、3、4 行）的基础分布是均匀分布；DiffSynth 那一行就用它原本的实现。
- **C**：按 5.1 节的最优分布 $\tilde q^{\,*}\propto p^*\cdot r$ 抽，再乘 $p^*/\tilde q^{\,*}$。$r(\sigma)$ 是在最优解处测的，实际训练时拿不到，所以这是一个"作弊"的理论上限。
- **E**：和 A 一样，但 batch 缩小到 $64\times\text{ESS}$，用来检验"B 是不是就等于 batch 变小的 A"。理论依据见 5.4 节的第二个推导。

<div class="setup">

batch 64，20000 步；SGD 和 Adam 各试 5 个学习率，每种方式取它自己最好的学习率（SenseNova 那组 SGD 下，B 和 E 的最优学习率落在网格最小值 0.01 上，真正的最优可能更小）；3 个随机种子。指标是最后 10% 步数上 excess $J(\theta)-J^*$ 的平均，种子之间取几何平均。代码和全部结果在 `experiments/timestep_weighting/` 里。

</div>

### 6.2 结果

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-curves-mobile.svg" /><img src="/figures/tw-toy-curves.svg" alt="四个子图对应四个目标分布，纵轴是 Adam 训练下 excess 目标值的对数，横轴是步数的对数。每个子图里，A 和理论最优的 C 两条曲线几乎重合，B 始终在上方；A 用缩小后 batch 的 E 曲线与 B 几乎重合。ESS 越小，B 与 A 的差距越大：SenseNova 那个子图里，最后 B 的 excess 约为 A 的 1.8 倍。" width="1400" height="396" loading="lazy" /></picture>
<figcaption>Adam 下的训练曲线，每种方式取各自最好的学习率。B 和"batch 变小的 A"几乎重合。</figcaption>
</figure>

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-toy-summary-mobile.svg" /><img src="/figures/tw-toy-summary.svg" alt="左图：最优点处单样本梯度二阶矩相对于 A 的比值。B 的实测值分别是 1.32、1.47、1.81、4.36，1/ESS 的预测值分别是 1.29、1.46、1.77、4.44；C 约为 1。中图：各自最好学习率下，B 的最终 excess 是 A 的倍数，SGD 为 1.06、1.14、1.26、1.65，Adam 为 1.09、1.18、1.18、1.81。右图：B 与缩小 batch 后的 A 之比，全部在 0.97 到 1.04 之间。" width="1500" height="398" loading="lazy" /></picture>
<figcaption>左：梯度噪声和 1/ESS 的预测一致。中：调好学习率也补不回来。右：改权重等于把 batch 缩小到 ESS 倍。</figcaption>
</figure>

**梯度噪声和 1/ESS 的预测一致。** 在最优解处，B 的单样本梯度二阶矩是 A 的 1.32、1.47、1.81 和 4.36 倍，5.1 节预测的 1/ESS 是 1.29、1.46、1.77 和 4.44。这个实验里，$r(\sigma)$ 在 $p^*$ 主要覆盖的区域变化不大，所以简单公式就够准了。

**调学习率也补不回来。** 学习率调小，噪声会变小，但收敛也会变慢。每种方式各自用最好的学习率，B 最后离最优的距离仍是 A 的 1.06 到 1.65 倍（SGD）和 1.09 到 1.81 倍（Adam），ESS 越小差距越大。

**改权重等于缩小 batch。** 把 A 的 batch 缩小到 $64\times\text{ESS}$ 之后，它和 B 的比值在 0.97 到 1.04 之间，几乎一样。

<div class="key" id="r7">

在这个实验里，用权重实现某个分布，效果和用采样实现、但 batch 只有原来 ESS 倍一样。各自调到最好的学习率之后，差距仍然存在（SGD 1.06–1.65 倍，Adam 1.09–1.81 倍），ESS 越小差距越大。

</div>

按这个换算，DiffSynth 训练 Wan 时约 31% 的 batch 白算了；如果有人用均匀抽样加权重去复现 SenseNova 的高分辨率分布，会浪费约 77%。

**Adam 每一步变短了约 $\sqrt{1/\text{ESS}}$ 倍。** 学习率相同时，训练结束时 B 的 $\sqrt{\hat v}$ 平均是 A 的 1.15、1.22、1.34 和 2.06 倍，和 $\sqrt{1/\text{ESS}}$（1.13、1.21、1.33、2.11）几乎相同。这验证了 5.3 节的第 2 点：训练后期 $\hat v$ 主要由梯度噪声决定，B 的噪声大，Adam 就自动把步子缩小。这也解释了为什么 SenseNova 那组里，B 的曲线从一开始就落后，而不只是最后停在更高的位置。

**理论最优的 C 在这里没有带来额外好处**，和 A 的比值在 0.97 到 1.02 之间。原因还是 $r(\sigma)$ 在主要区域差不多是常数，这时最优分布就退化成 A。真实网络里各噪声水平的梯度大小可能差很多（Kim et al. 测到方差相差约 100 倍），按 $p\cdot w\cdot r$ 自适应抽样也许有用，但这个实验说明不了这一点。

**局限。** 这是一个凸的线性模型，两种办法的 Hessian 和最优解都一样，差别完全来自噪声。真实的深度网络不是凸的，抽样分布还可能影响网络在各噪声水平上学到什么样的表示，这些这里都测不到。不过第 5 节对梯度波动的分析不依赖凸性，所以"改权重等于缩小 batch"这个结论在真实训练里应该也成立。

## 7. 前沿模型实际怎么做

附录 A 列出了每个模型的代码细节，这里先总结。

**大多数代码只改采样。** 主流做法是 logit-normal（通常均值 0、标准差 1）加 shift，权重 $w=1$。HunyuanVideo-1.5、Open-Sora 2.0、Open-Sora-Plan 1.5、LTX-2、Cosmos-Predict2.5、Sana、Lumina-Image-2.0、BAGEL、OmniGen2、Show-o2 都是这样。视频模型还会把帧数放进 shift，比如 Open-Sora 2.0 的 $\sqrt{T}$，Cosmos-Predict2 的 $\sqrt{24}$。

**显式的 loss 权重很少见。** 默认开着的只有 EDM/EDM2、DiffSynth（Wan、Qwen-Image）和 Open-Sora-Plan 1.3。Open-Sora-Plan 1.3 用的是 Min-SNR-5：按信噪比（SNR，干净信号和噪声的能量之比）设权重，并把它截在 5 以内。Cosmos-Predict2.5 甚至在代码里直接断言 `self.weight == "uniform"`。

**Wan 两种都用。** 官方 Wan 2.1/2.2 仓库没有训练代码。论文只说 timestep 从 logit-normal 抽，没有提 loss 权重。而大家实际用来训练 Wan 的 DiffSynth 用的是 shift-5 网格加钟形权重，和论文写的不一样。

**训练和推理的 shift 经常不一样**：

| 模型 | 训练 shift | 推理 shift |
| :--- | :--- | :--- |
| HunyuanVideo-1.5 | 3 | 5 |
| Show-o2 | 约 1.79（固定 729 token） | 3 |
| BAGEL（代码默认） | 1 | 3 |
| Lumina-Image-2.0 | 动态，1024² 时约 3.16 | 固定 6 |
| Wan 2.2 T2V（DiffSynth） | 5 | 12（官方） |

这不一定是错误。模型训练时把 $\sigma$ 当作输入，所以推理时的 shift 只决定那几十个采样步在 $\sigma$ 轴上怎么分布，可以单独调。但这说明训练用的分布和推理用的步长是两个独立的选择，不要混在一起。

**有些社区脚本悄悄丢掉了 shift，或者把方向用反了。** diffusers 的 FLUX、Qwen-Image 训练脚本读的调度器配置是"动态 shift"，需要传入分辨率才生效，但训练时从来不传，结果完全没做 shift。diffusers 的 Lumina2 脚本加噪时用的是反过来的 $(1-\sigma)\epsilon+\sigma x$，$\sigma$ 却来自往 1 推的 shift 网格，结果 shift 把样本推向了干净那头。

把历史串起来看，这个领域一直在从改权重转向改采样：DDPM 没用理论推出的权重；Improved DDPM 和 Song et al. 为了降低梯度噪声，把权重挪进了抽样分布；EDM 把两件事分开，权重负责对齐平均 loss 的大小，采样负责分配训练量；SD3 之后，主流代码几乎只改采样。

## 8. 实践建议

1. **先换算到同一个量上，再看权重。** 把 loss 都写成"v 上的误差 × 某个系数"，再判断这个系数是真正的权重、单纯的换算，还是两者抵消了。
2. **想多学某段噪声，就改采样。** 用权重的话，batch 实际只剩 ESS 那么多。权重只用来对齐平均 loss 的大小，而且要有上限，比如 JiT 的截断、Min-SNR 的上限。
3. **不要让采样和权重在同一段噪声上反着调。** 如果两者都需要，先把它们乘起来，归一化成一个分布 $p\cdot w/Z$，再直接按这个分布抽。
4. **shift 就是平移 logit 均值。** 适配分辨率和帧数时，shift、放大噪声、缩放 $\sigma$ 三种写法给出同一个抽样分布，选一种就行，不要叠加。放大噪声还会让权重一起平移（4.3 节），不过在小实验里，它和 shift 没有分出稳定的高下（4.4 节）。
5. **检查时间方向，确认 shift 真的生效了。** 第 7 节的两个 bug 都不会报错，只会悄悄改变训练用的分布。
6. **用 Adam 时，注意 $\hat v$ 被大梯度拉高。** 权重在不同噪声水平上差别很大时，可以考虑调小 $\beta_2$，或者干脆改成采样。

## 附录 A：训练代码里的实际做法

核查日期 2026-11-28。带链接的条目读自固定 commit 的源码（没有运行）；标"论文"的条目没有公开训练代码，只能引用论文的描述。表中的 σ 都已换算成本文的约定（σ=1 为纯噪声）；JiT、SenseNova、Lumina-Image-2.0 和 diffusers Lumina2 脚本的代码本身用 t=1 表示干净图。"权重"一列同时列出代码里显式写的权重，和网络输出形式带来的隐式权重（第 2 节）。除特别注明外，网络都预测 v，loss 也在 v 上算。

### A.1 图像模型与训练框架

<div class="table-scroll" role="region" aria-label="图像模型" tabindex="0">

| 模型 | 采样分布 | shift | 权重 |
| :--- | :--- | :--- | :--- |
| [diffusers SD3 脚本](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/src/diffusers/training_utils.py#L366-L408) | logit-normal(0,1) | 固定 3 | 隐式 $\sigma^2$（预测 v，在 x 上算 loss）；可选 `sigma_sqrt`、`cosmap` |
| diffusers FLUX / Qwen-Image 脚本 | 均匀 | 无（动态 shift 没生效） | 无 |
| [diffusers Lumina2 脚本](https://github.com/huggingface/diffusers/blob/ffd566461df1ab130c46bee8b0131469bcc756ed/examples/dreambooth/train_dreambooth_lora_lumina2.py#L1380-L1417) | 均匀 | 固定 6，但方向反了，推向干净端 | 无 |
| [kohya sd-scripts（FLUX）](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/flux_train_utils.py#L521-L587) | 默认均匀；可选 sigmoid、`flux_shift` | 固定 3 | 默认开 `sigma_scaled`，文档建议关掉 |
| [ai-toolkit](https://github.com/ostris/ai-toolkit/blob/89680b0e84a6aa0540d44b93025056b128369e54/toolkit/samplers/custom_flowmatch_sampler.py#L131-L145) | logit-normal(0,1) 网格 | 默认无 | 钟形表，默认关 |
| [x-flux](https://github.com/XLabs-AI/x-flux/blob/47495425dbed499be1e8e5a6e52628b07349cba2/train_flux_lora_deepspeed.py#L199-L271) | shift 后的网格上均匀 | 固定按 1024²，约 3.16 | 无 |
| [Sana](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75) | logit-normal(0,1) | 固定 3（512 和 1024 一样） | 有 `sqrt(1+σ²)/σ`，默认关 |
| [Qwen-Image（DiffSynth）](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/flow_match.py#L462-L472) | 均匀抽网格下标 | 训练固定 $\mu=0.8$；推理动态 | **钟形，默认开** |
| [Lumina-Image-2.0](https://github.com/Alpha-VLLM/Lumina-Image-2.0/blob/4a4d6f856115db07e8ae127280ebcc3d9f65004e/transport/transport.py#L111-L137) | logit-normal(0,1) | 训练动态（1024² 时 $\mu=1.15$）；推理固定 6 | 无 |
| SD3 / SD3.5（论文；[推理代码](https://github.com/Stability-AI/sd3.5/blob/8565799a3b41eb0c7ba976d18375f0f753f56402/sd3_infer.py#L503-L530)） | logit-normal(0,1) | 推理固定 3 | 未说明 |
| FLUX.1（[推理代码](https://github.com/black-forest-labs/flux/blob/802fb4713906133fcbd0d8dc5351620ca4773036/src/flux/sampling.py#L277-L305)） | 无训练代码 | 推理动态，$\mu$ 从 0.5 到 1.15 | 未说明 |
| Z-Image / HiDream-I1 / HunyuanImage-2.1 | 无训练代码 | 推理固定 6 / 6 或 3 / 5 | 未说明 |

</div>

diffusers Lumina2 脚本的预测目标是方向相反的 $x-\epsilon$，和 v 只差一个符号。

### A.2 视频模型

<div class="table-scroll" role="region" aria-label="视频模型" tabindex="0">

| 模型 | 采样分布 | shift | 权重 |
| :--- | :--- | :--- | :--- |
| Wan 2.1（论文） | logit-normal | 未说明 | 无 |
| [Wan 2.1/2.2（DiffSynth）](https://github.com/modelscope/DiffSynth-Studio/blob/f690e468dcb7d4ca213581c5c6cb70a6b07847d0/diffsynth/diffusion/loss.py#L11-L32) | shift-5 网格上均匀抽下标，每步一个 t | 训练 5；官方推理 5 或 12 | **钟形，默认开** |
| [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755) | logit-normal(0,1) | 训练 3，验证 5 | 无 |
| [Open-Sora 2.0](https://github.com/hpcaitech/Open-Sora/blob/7ad6a96a135feb81f755c84fb391818718f6beb2/scripts/diffusion/train.py#L384-L390) | logit-normal(0,1) | 动态：res_lin(tokens)·$\sqrt T$，训练推理一致 | 无 |
| [Open-Sora-Plan 1.3](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0491d5789c81105451710bbb2eae6ea63c4fe63c/opensora/train/train_t2v_diffusers.py#L754-L770) | 分层均匀抽整数 t | zero-terminal-SNR 调度 | **Min-SNR-5** |
| [Open-Sora-Plan 1.5](https://github.com/PKU-YuanGroup/Open-Sora-Plan/blob/0d7decfc3a9d50060afaae020614d4d4897c509b/mindspeed_mm/models/diffusion/opensoraplanv1_5_scheduler.py#L171-L187) | logit-normal(0,1) | 动态，只看空间 token 数 | 无 |
| [LTX-2](https://github.com/Lightricks/LTX-2/blob/c3a7efb18256cba2d76cc32f5b47811d7c9ad642/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py#L77-L134) | logit-normal(μ(tokens), 1)，按分位数拉伸，混入 10% 均匀 | 动态，μ 从 0.95 到 2.05 | 无 |
| [CogVideoX](https://github.com/zai-org/CogVideo/blob/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/finetune/models/cogvideox_t2v/lora_trainer.py#L124-L174) | 均匀抽整数 t | logSNR shift（2B 为 3） | $1/(1-\bar\alpha)$，抵消后等于不加权 |
| [Mochi 1（微调）](https://github.com/genmoai/mochi/blob/15c9bad662df1fa3e7b53136423695b286484c08/demos/fine_tuner/train.py#L289-L373) | 均匀 | 无 | 无 |
| [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2/blob/661da4774b0ca41d082a0ecbeb47550bcf07e03f/cosmos_predict2/models/video2world_model.py#L440-L452) | $\log\sigma\sim\mathcal N(0,1)$ | 视频 σ×√24，约等于 shift 4.9 | $(1+\sigma)^2/\sigma^2$，抵消后等于不加权 |
| [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135) | logit-normal(0,1) | 固定 5，代码断言不支持动态 | 代码断言为不加权 |
| HunyuanVideo 1.0（论文） | logit-normal | 推理 7（少于 20 步时 17） | 无 |
| MAGI-1（论文） | logit-normal(0, 0.5) + shift | 约 70% 训练量给最嘈杂的 30% | 未说明 |
| Movie Gen / Seedance 1.0（论文） | logit-normal | Seedance 按分辨率和时长调 shift | 未说明 |

</div>

预测目标：Open-Sora-Plan 1.3 和 CogVideoX 用 DDPM 的 v-prediction，Mochi 1 预测 $x-\epsilon$，其余都是 v。视频特有的处理：

- Wan（DiffSynth）：TI2V 的首帧保持干净（t=0），不计 loss；Wan 2.2 的两个专家在 σ≈0.875 处切开，分别训练。
- HunyuanVideo-1.5：30% 的概率做 I2V，首帧仍计 loss。Open-Sora 2.0 的条件帧默认也计 loss。
- LTX-2：条件 token 设为 t=0，不计 loss。Open-Sora-Plan 1.3 只在非 padding 帧上平均 loss。CogVideoX 的 I2V 用通道拼接输入条件帧。

### A.3 研究代码库与统一多模态模型

<div class="table-scroll" role="region" aria-label="研究代码库与统一模型" tabindex="0">

| 模型 | 采样分布 | shift | 权重 |
| :--- | :--- | :--- | :--- |
| [EDM](https://github.com/NVlabs/edm/blob/008a4e5316c8e3bfe61a62f874bddba254295afb/training/loss.py#L67-L79) | $\ln\sigma\sim\mathcal N(-1.2,1.2^2)$ | — | $\lambda=1/c_\text{out}^2$，换算到网络输出上为 1 |
| [EDM2](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/training_loop.py#L29-L40) | $\ln\sigma\sim\mathcal N(-0.4,1.0)$（512） | — | $\lambda/e^{u(\sigma)}+u$，$u$ 可学 |
| [SiT](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111) | 均匀 | — | 无 |
| [REPA](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L56-L66) | 默认均匀；可选 logit-normal(0,1) | — | 无（叫 `--weighting` 的参数其实改的是采样） |
| [LightningDiT](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118) | logit-normal(0,1) | 无 | 无 |
| [**JiT**](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63) | logit-normal(0.8, 0.8) | 无；高分辨率时放大噪声 | **隐式 $1/\max(\sigma,0.05)^2$**（预测 x，在 v 上算 loss） |
| [RAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181) | 截断 logit-normal(0,1) | $s=\sqrt{CHW/4096}\approx6.93$ | 无 |
| [**SenseNova-U1/U1.5**](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88) | logit-normal(0.8, 0.8) | 启动脚本里关闭；噪声 ×$\sqrt{L/64}$，约等于 logit 平移 $\ln c$ | **隐式 $1/\sigma^2$**（同 JiT） |
| [BAGEL](https://github.com/ByteDance-Seed/Bagel/blob/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/modeling/bagel/bagel.py#L190-L192) | logit-normal(0,1) | 代码默认训练 1、推理 3；论文为预训练 1、继续训练 4 | 无 |
| [Show-o2](https://github.com/showlab/Show-o/blob/45a5a2de01d1ebd10cd5864d29310a76476cdf23/show-o2/transport/transport.py#L119-L139) | logit-normal(0,1) | 训练固定约 1.79；推理 3 | 无 |
| [OmniGen2](https://github.com/VectorSpaceLab/OmniGen2/blob/18e6f9d5271b517fcb32e999f10df943ae9b8f20/omnigen2/transport/transport.py#L127-L156) | logit-normal(0,1) | 训练按每张图动态（1024² 时 3.16）；推理用另一个公式 | 无 |
| [BLIP3o](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166) | 均匀 | 无 | 无 |

</div>

JiT 和 SenseNova 的采样分布在它们自己的方向（t=1 为干净）上写作 logit-normal(−0.8, 0.8)，表中已换算成 σ 方向。其他细节：SenseNova 每个 token 的 loss 权重是 $1/\sqrt L$，并加了 noise-scale embedding；LightningDiT 另加余弦 loss；REPA 的对齐 loss 系数为 0.5；BAGEL 代码里文本和图像 loss 的比例是 CE:MSE = 1:1，论文是 0.25:1；Show-o2 第一阶段文本 loss 系数为 0.2；BLIP3o 的 CE 和扩散 loss 为 1:1。

## 参考文献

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
