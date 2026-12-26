---
tocDepth: 3
title: "联合生成 vs 串行生成：完整数学推导"
description: "从概率、信息、几何和扩散模型几个角度，推导音视频联合生成到底在哪些地方优于串行生成，哪些地方并不占优。"
---

给一段文本，要生成带声音的视频。可以先生成视频，再给视频配音，这叫**串行生成**（cascaded）；也可以让一个模型同时生成两者，这叫**联合生成**（joint）。两条路线都有人走：Movie Gen 用一个单独的模型给视频配音 [1]，MM-Diffusion 让视频和音频一起去噪 [2]。

常见的说法是联合生成在数学上更优，因为串行“先锁死了视频”。这个理由不成立：链式法则保证，两步都学准时，串行采样得到的就是正确的联合分布。联合生成的优势要到别处找：中间表示丢了信息、第二步没见过生成的视频、采样时调低了温度，以及两个模态共享参数。

<div class="note">

**先说结论**

1. 两步都准确时，串行和联合采到同一个分布；误差的分解方式也相同（[结论 1](#r1)）。
2. 串行的总误差不超过两步误差之和。但生成的视频和真实视频差得远时，这个保证是空的，第二步可能失灵（[结论 2](#r2)）。
3. 如果音频模型只能看到视频的压缩表示，丢掉的互信息就是误差的下限（[结论 3](#r3)）。
4. 在扩散模型里，串行和联合是同一个噪声平面上的两条路径，score 准确时终点相同（[结论 4](#r4)）。

</div>

## 1. 问题和记号

$V$ 是视频，$A$ 是音频，$T$ 是文本条件。$p$ 表示真实数据的分布，$q$ 表示模型的分布。下面所有分布都以 $T$ 为条件，为了简洁省略不写。

- **串行**：先从 $q_\theta(V)$ 采样得到 $\hat V$，再从 $q_\phi(A\mid \hat V)$ 采样得到 $\hat A$。两个模型分开训练。
- **联合**：一个模型 $q_\theta(V,A)$ 同时给出两者。

用 KL 散度衡量模型和数据的差距：$\mathrm{KL}(p\,\|\,q)=\mathbb E_p[\log p-\log q]$，它非负，两个分布相同时为零。最大化数据的对数似然，等价于最小化这个 KL。

## 2. 概率视角：拆成两步本身不亏

### 2.1 采样不是贪心

链式法则是恒等式：

$$
p(V,A)=p(V)\,p(A\mid V).
$$

先按 $p(V)$ 抽视频，再按 $p(A\mid V)$ 抽音频，得到一对 $(V,A)$ 的概率正好是 $p(V,A)$。看一个小例子：

<div class="table-scroll" role="region" aria-label="两种视频和两种音频的联合概率" tabindex="0">

| | $A_1$ | $A_2$ | 视频的概率 |
| :--- | :--- | :--- | :--- |
| $V_1$ | 0.30 | 0.30 | 0.60 |
| $V_2$ | 0.40 | 0 | 0.40 |

</div>

串行采样有 $0.4$ 的概率抽到 $V_2$，接着必定抽到 $A_1$，所以 $(V_2,A_1)$ 出现的概率是 $0.4\times1=0.40$，和表里一致。其他格子同理。

“锁死视频会错过更好的组合”说的是另一件事：**每一步都取概率最大的选项**。在这个例子里，先选概率最大的视频会选 $V_1$，之后最多得到 $0.30$，而全局最大的是 $(V_2,A_1)$ 的 $0.40$。这才是贪心。生成模型的目标是采样，不是找概率最大的那一个样本，所以这个反例不能直接用来否定串行生成。

### 2.2 什么时候真的会变贪心

实际采样常常会让结果更集中，例如调低温度，或者用 guidance 牺牲多样性换质量。这时顺序就有影响了。

用一个简化模型说明：把概率取 $\gamma$ 次方再归一化，$\gamma>1$ 时高概率的选项更突出。对整个联合分布这样做，和对两步分别这样做，结果不同。上面的例子里：

<div class="table-scroll" role="region" aria-label="不同锐化强度下抽到 V2 的概率" tabindex="0">

| $\gamma$ | 联合锐化后抽到 $V_2$ | 两步分别锐化后抽到 $V_2$ |
| :--- | :--- | :--- |
| 1（正常采样） | 0.40 | 0.40 |
| 2 | 0.47 | 0.31 |
| 4 | 0.61 | 0.16 |

</div>

<details class="derive"><summary>推导：两种锐化差在哪里</summary>

**联合锐化。** 新分布正比于 $p(V,A)^\gamma=p(V)^\gamma\,p(A\mid V)^\gamma$。对 $A$ 求和，得到视频的边缘分布：

$$
\tilde p_{\text{joint}}(V)\ \propto\ p(V)^\gamma\sum_A p(A\mid V)^\gamma .
$$

**分步锐化。** 第一步只看视频，所以

$$
\tilde p_{\text{cas}}(V)\ \propto\ p(V)^\gamma .
$$

两者差一个因子 $S_\gamma(V)=\sum_A p(A\mid V)^\gamma$。当 $\gamma=1$ 时它恒为 1，两种做法相同。当 $\gamma>1$ 时，音频越确定，$S_\gamma(V)$ 越大：音频完全确定时为 1，两种音频各占一半时为 $2\times 0.5^\gamma$。

**代入 $\gamma=2$。** 联合锐化的权重：$V_1$ 是 $0.3^2+0.3^2=0.18$，$V_2$ 是 $0.4^2=0.16$，所以 $V_2$ 的概率是 $0.16/0.34\approx0.47$。分步锐化的权重：$V_1$ 是 $0.6^2=0.36$，$V_2$ 是 $0.4^2=0.16$，所以 $V_2$ 的概率是 $0.16/0.52\approx0.31$。

</details>

联合锐化会偏向“声音很确定”的视频，分步锐化的第一步看不到这个信息。要注意，$\gamma>1$ 时两种结果都已经偏离真实分布。联合的好处在于，它偏向的是整体更可能的音画组合。实际使用的 classifier-free guidance 也不等于严格的 $\gamma$ 次方，这里只借它看趋势。

### 2.3 训练目标也能拆开

联合模型的 KL 同样可以用链式法则展开。任何 $q(V,A)$ 都能写成 $q(V)\,q(A\mid V)$，所以

$$
\mathrm{KL}\big(p(V,A)\,\|\,q(V,A)\big)
=\underbrace{\mathrm{KL}\big(p(V)\,\|\,q(V)\big)}_{\text{视频误差}}
+\underbrace{\mathbb E_{p(V)}\Big[\mathrm{KL}\big(p(A\mid V)\,\|\,q(A\mid V)\big)\Big]}_{\text{给定视频后的音频误差}} .
$$

串行训练的两个目标正好是右边的两项。

<details class="derive"><summary>推导：KL 的链式分解</summary>

从定义出发，把分子分母都按链式法则展开：

$$
\mathrm{KL}(p\,\|\,q)=\mathbb E_{p(V,A)}\left[\log\frac{p(V)\,p(A\mid V)}{q(V)\,q(A\mid V)}\right].
$$

对数把乘积变成求和：

$$
=\mathbb E_{p(V,A)}\left[\log\frac{p(V)}{q(V)}\right]+\mathbb E_{p(V,A)}\left[\log\frac{p(A\mid V)}{q(A\mid V)}\right].
$$

第一项里没有 $A$，对 $A$ 求期望后不变，等于 $\mathrm{KL}(p(V)\,\|\,q(V))$。第二项先固定 $V$，对 $A\sim p(A\mid V)$ 求期望，得到 $\mathrm{KL}(p(A\mid V)\,\|\,q(A\mid V))$，再对 $V\sim p(V)$ 求期望。全程没有近似，也没有用到 $q$ 是怎么训练的。

</details>

<div class="key" id="r1">

链式分解对串行和联合都成立。如果两部分的参数互不共享、模型容量足够，分开最小化两项和一起最小化总和，得到的最优解相同。联合目标没有凭空多出一项“对齐损失”。

</div>

原因很简单：第一项只含 $\theta$，第二项只含 $\phi$，两个互不相干的函数之和，分别取最小就是总和的最小。

### 2.4 联合训练多出来的是共享参数

当两个模态共用一套参数 $\theta$（例如同一个 Transformer）时，梯度是

$$
\nabla_\theta\mathcal L_{\text{joint}}
=\nabla_\theta\mathcal L_V(\theta)+\nabla_\theta\mathcal L_{A\mid V}(\theta).
$$

这里只有两项。音频的损失会更新处理视频的参数，这就是“交叉梯度”的全部含义，不存在第三项单独负责对齐。

共享参数是一个有用的假设：如果两个模态需要相似的特征，例如“物体在哪一刻碰撞”，音频数据就能帮视频分支学得更好。但数学不保证它一定有利。容量有限时，两个任务也可能争抢参数。这一条要靠实验回答。

## 3. 误差传播：第二步没见过生成的视频

### 3.1 误差会不会放大

串行时，音频模型训练看到的是真实视频 $V\sim p(V)$，推理看到的是生成视频 $\hat V\sim q(V)$。这种训练和推理条件不一致的现象，在自回归语言模型里叫 exposure bias [3, 4]。

容易犯的一个错误，是把 2.3 节第二项的期望从 $p(V)$ 换成 $q(V)$，再把差值当成“额外误差”。换完以后的式子不再是两个联合分布之间的 KL，而且差值可正可负。2.3 节的等式已经包含了模型的全部 KL 误差，不需要再加一项。

想看期望取在 $q(V)$ 下的误差，应该把 KL 反过来写：

$$
\mathrm{KL}(q\,\|\,p)=\mathrm{KL}\big(q(V)\,\|\,p(V)\big)+\mathbb E_{q(V)}\Big[\mathrm{KL}\big(q(A\mid V)\,\|\,p(A\mid V)\big)\Big].
$$

它衡量“生成的东西像不像真的”。只要模型会生成真实数据里不可能出现的视频，它就是无穷大。

要得到一个始终有限的界，可以换用全变差距离 $\mathrm{TV}(p,q)=\tfrac12\sum|p-q|$，取值在 0 到 1 之间，表示两个分布在同一事件上的概率最多差多少。记视频误差 $\delta_V=\mathrm{TV}(p(V),q(V))$，音频误差 $\delta_A=\mathbb E_{p(V)}[\mathrm{TV}(p(A\mid V),q(A\mid V))]$。

<div class="key" id="r2">

$$
\delta_V\ \le\ \mathrm{TV}\big(p(V,A),q(V,A)\big)\ \le\ \delta_V+\delta_A .
$$

右边说明两步的误差最多相加，不会相乘放大。左边说明音频模型再好，也补不回视频的误差。

</div>

<details class="proof"><summary>证明：两步误差的上下界</summary>

**上界。** 引入一个中间分布 $r(V,A)=p(V)\,q(A\mid V)$，也就是真实视频配上模型的音频。由三角不等式，

$$
\mathrm{TV}(p,q)\le\mathrm{TV}(p,r)+\mathrm{TV}(r,q).
$$

第一项中 $p$ 和 $r$ 的视频部分相同，可以提出来：

$$
\mathrm{TV}(p,r)=\tfrac12\sum_V p(V)\sum_A\big|p(A\mid V)-q(A\mid V)\big|=\delta_A .
$$

第二项中 $r$ 和 $q$ 的音频条件分布相同，对 $A$ 求和等于 1：

$$
\mathrm{TV}(r,q)=\tfrac12\sum_V\big|p(V)-q(V)\big|\sum_A q(A\mid V)=\delta_V .
$$

**下界。** 对固定的 $V$，绝对值的和不小于和的绝对值：

$$
\sum_A\big|p(V,A)-q(V,A)\big|\ \ge\ \Big|\sum_A\big(p(V,A)-q(V,A)\big)\Big|=\big|p(V)-q(V)\big| .
$$

两边对 $V$ 求和再乘 $\tfrac12$，得到 $\mathrm{TV}(p,q)\ge\delta_V$。连续变量把求和换成积分即可。

</details>

### 3.2 保证为什么可能是空的

如果每个生成视频都带一点真实视频没有的伪影，两个分布就几乎不重叠，$\delta_V$ 接近 1。上界仍然成立，但什么也没说。

这时，音频模型面对的是训练中从没出现过的输入。训练只约束它在真实视频上的表现，对带伪影的视频没有约束，结果可能不同步，也可能多出不存在的声音。串行生成的实际风险在这里。

### 3.3 联合生成也有偏移，但噪声会把它抹平一部分

联合扩散并非没有训练和推理的不一致。训练时，每一步的输入是真实数据加噪声；推理时，输入是模型自己前几步的结果。误差同样会沿着去噪过程积累。

差别在于两个模态看到对方时，对方还带着噪声。设加噪后 $z=\alpha x+\sigma\epsilon$，$p_\sigma$ 和 $q_\sigma$ 是真实视频和生成视频加噪后的分布，则

$$
\mathrm{KL}(p_\sigma\,\|\,q_\sigma)\ \le\ \frac{\alpha^2}{2\sigma^2}\,W_2^2\big(p(V),q(V)\big),
$$

其中 $W_2$ 是把一个分布搬成另一个所需的均方根距离。伪影很小，$W_2$ 就很小。即使加噪前两个分布完全不重叠，加噪后的 KL 也有限，并且噪声越大差别越小。

<details class="proof"><summary>证明：加噪后的 KL 上界</summary>

取 $p(V)$ 和 $q(V)$ 之间搬运代价最小的配对 $(x,y)$，满足 $\mathbb E\|x-y\|^2=W_2^2$。于是 $p_\sigma$ 是高斯 $\mathcal N(\alpha x,\sigma^2I)$ 对 $x$ 的混合，$q_\sigma$ 是 $\mathcal N(\alpha y,\sigma^2I)$ 对 $y$ 的混合，两边用同一组配对作为混合权重。

KL 对两个参数联合凸，所以混合之后的 KL 不超过各分量 KL 的平均：

$$
\mathrm{KL}(p_\sigma\,\|\,q_\sigma)\le\mathbb E_{(x,y)}\Big[\mathrm{KL}\big(\mathcal N(\alpha x,\sigma^2I)\,\|\,\mathcal N(\alpha y,\sigma^2I)\big)\Big].
$$

两个协方差相同的高斯，KL 等于均值距离的平方除以 $2\sigma^2$，即 $\alpha^2\|x-y\|^2/(2\sigma^2)$。代入并取期望，得到结论。

</details>

串行也能用这个办法：训练音频模型时，给作为条件的视频加噪声；推理时给生成的视频加同样强度的噪声。级联图像生成里这叫 conditioning augmentation [5]。代价是噪声也会盖掉视频细节。联合生成则在去噪过程中自然经历了从强到弱的噪声。

## 4. 信息视角：压缩表示会丢掉多少

### 4.1 互信息

互信息衡量知道一个变量后，另一个变量的不确定性减少了多少：

$$
I(V;A)=H(A)-H(A\mid V)=H(V)-H(V\mid A),
$$

其中 $H$ 是熵。口型和语音、碰撞画面和碰撞声、镜头切换和音乐段落，都会贡献互信息。

### 4.2 瓶颈的代价

很多串行系统不会把完整视频交给音频模型，而是给一个压缩表示 $Z=f(V)$。$Z$ 通常为别的目标设计，例如重建画面或识别语义，不一定保留“第 3.2 秒手指按下琴键”这样的时间信息。

给定 $V$ 后，$Z$ 就确定了，不再包含关于 $A$ 的新信息，所以 $A\to V\to Z$ 是马尔可夫链。数据处理不等式给出 $I(Z;A)\le I(V;A)$。记丢掉的部分为 $\Delta I=I(V;A)-I(Z;A)\ge0$。

<div class="key" id="r3">

音频模型只看 $Z$ 时，不管怎么训练，

$$
\mathbb E_{p(V)}\Big[\mathrm{KL}\big(p(A\mid V)\,\|\,q(A\mid Z)\big)\Big]\ \ge\ \Delta I ,
$$

等号在 $q(A\mid Z)=p(A\mid Z)$ 时取到。代回 2.3 节的分解，即使视频模型完美，总 KL 也至少是 $\Delta I$。

</div>

<details class="proof"><summary>证明：数据处理不等式和误差下限</summary>

**数据处理不等式。** 用两种顺序展开 $I(A;V,Z)$：

$$
I(A;V,Z)=I(A;Z)+I(A;V\mid Z)=I(A;V)+I(A;Z\mid V).
$$

由马尔可夫性，给定 $V$ 后 $A$ 和 $Z$ 独立，$I(A;Z\mid V)=0$。所以

$$
I(A;V)-I(A;Z)=I(A;V\mid Z)\ge0,
$$

即 $\Delta I=I(A;V\mid Z)$：在已经知道 $Z$ 的情况下，完整视频还能多告诉我们多少关于音频的事。

**残余不确定性。** 由 $H(A\mid Z)=H(A)-I(Z;A)$ 和 $H(A\mid V)=H(A)-I(V;A)$ 相减，

$$
H(A\mid Z)=H(A\mid V)+\Delta I .
$$

**误差下限。** 在对数里乘除 $p(A\mid Z)$：

$$
\mathbb E\left[\log\frac{p(A\mid V)}{q(A\mid Z)}\right]
=\mathbb E\left[\log\frac{p(A\mid V)}{p(A\mid Z)}\right]+\mathbb E\left[\log\frac{p(A\mid Z)}{q(A\mid Z)}\right].
$$

第一项等于 $H(A\mid Z)-H(A\mid V)=\Delta I$。第二项等于 $\mathbb E_{p(Z)}[\mathrm{KL}(p(A\mid Z)\,\|\,q(A\mid Z))]\ge0$，当 $q(A\mid Z)=p(A\mid Z)$ 时为零。

</details>

这是串行生成一个确定的劣势，但来源是**压缩表示**，与先后顺序无关。如果音频模型直接看视频模型使用的完整 latent，那么和在同一个 latent 上做联合生成相比，它没有多丢信息。反过来，联合模型的 latent 如果丢了时间信息，也一样补不回来。

### 4.3 “双向信息流”带来什么

互信息是对称的，但不能由此推出串行会损失信息。$p(V)p(A\mid V)$ 和 $p(A)p(V\mid A)$ 是同一个联合分布，先生成哪个都可以。如果用户要求“听到爆炸声”，这个要求写在 $T$ 里，第一步的 $p(V\mid T)$ 已经会偏向有爆炸的画面。

双向结构的实际价值在于灵活：同一个联合模型可以支持给视频配音、按音频生成视频，也可以在生成途中让两边互相修正。最后一点在第 6 节展开。

## 5. 几何视角：离合理的音画组合有多远

把所有合理的音画组合看成空间里的一个集合 $\mathcal M$。随便拿一段视频配一段音频，几乎都不在 $\mathcal M$ 里。记 $\pi_V(\mathcal M)$ 为其中出现过的所有视频，也就是 $\mathcal M$ 在视频空间的投影。

对任何一对输出，都有

$$
d\big((\hat V,\hat A),\mathcal M\big)\ \ge\ d\big(\hat V,\pi_V(\mathcal M)\big),
$$

并且选到最合适的音频时，两边相等。

<details class="proof"><summary>证明：最好的音频恰好取到下界</summary>

用欧氏距离，平方距离可以拆成两部分。对任意 $(v,a)\in\mathcal M$：

$$
\|(\hat V,\hat A)-(v,a)\|^2=\|\hat V-v\|^2+\|\hat A-a\|^2\ge\|\hat V-v\|^2\ge d\big(\hat V,\pi_V(\mathcal M)\big)^2 .
$$

对 $(v,a)$ 取下确界，得到不等式。

反过来，允许自由选择 $\hat A$。对任意 $(v,a)\in\mathcal M$，令 $\hat A=a$，第二部分为零，距离不超过 $\|\hat V-v\|$。再让 $v$ 在 $\pi_V(\mathcal M)$ 中靠近 $\hat V$，就得到

$$
\inf_{\hat A}d\big((\hat V,\hat A),\mathcal M\big)=d\big(\hat V,\pi_V(\mathcal M)\big).
$$

</details>

所以，视频偏了，音频救不回来；视频没偏，就一定存在（或能任意接近）合适的音频，问题只剩音频模型能不能找到它。这和结论 2 的两边对应。

这个不等式对联合生成同样成立。联合扩散也不是“从一开始就在流形上”：它从纯噪声出发，那里离 $\mathcal M$ 很远，去噪结束时才靠近。它的优势是视频还没定型时，音频可以参与决定往哪里走。

## 6. 扩散视角：同一个平面上的两条路

### 6.1 联合 score 里的反馈项

联合扩散给视频和音频的 latent 同时加噪：

$$
z_v=\alpha_t V+\sigma_t\epsilon_v,\qquad z_a=\alpha_t A+\sigma_t\epsilon_a .
$$

最优的噪声预测和 score（对数密度的梯度）只差一个系数：$\epsilon^*(z_v,z_a,t)=-\sigma_t\nabla\log p_t(z_v,z_a)$。它的视频部分可以写成

$$
\nabla_{z_v}\log p_t(z_v,z_a)
=\underbrace{\nabla_{z_v}\log p_t(z_v)}_{\text{只看视频}}
+\underbrace{\nabla_{z_v}\log p_t(z_a\mid z_v)}_{\text{音频的反馈}} .
$$

第二项把视频推向“更能解释当前音频”的方向。串行的第一步只有第一项。

这会让人以为串行少了一项，所以采样有偏。其实不会：$p_t(z_v)$ 已经对所有可能的音频做了平均，它本来就是视频单独的正确分布。

### 6.2 串行是一条 L 形路径

让两个模态的噪声强度各自变化，视频用 $s$，音频用 $t$，1 是纯噪声，0 是干净数据。所有组合构成一个正方形，生成就是从 $(1,1)$ 走到 $(0,0)$。Diffusion Forcing 训练的就是各部分噪声强度可以不同的模型 [6]。

<figure>
<img src="/figures/joint-cascade-paths.svg" alt="横轴是视频噪声强度，纵轴是音频噪声强度。联合生成沿对角线从右上角的纯噪声走到左下角的干净数据；串行生成先沿上边向左，把视频去噪，再沿左边向下，把音频去噪。" width="560" height="430" loading="lazy" />
<figcaption>图 1. 联合生成走对角线，串行生成先去完视频的噪声，再去音频的噪声。</figcaption>
</figure>

- 沿上边走时，音频是纯噪声，和视频无关，所以 $\nabla_{z_v}\log p(z_v,z_a)=\nabla_{z_v}\log p(z_v)$，正好是串行的第一步。
- 沿左边走时，视频已经干净，$\nabla_{z_a}\log p(z_a\mid V)$ 正好是串行的第二步。

<div class="key" id="r4">

如果路径上每一点的 score 都准确、步长足够小，那么从 $(1,1)$ 到 $(0,0)$ 的任何一条单调路径，终点都是同一个分布 $p(V,A)$。联合与串行的差别，只来自 score 误差和离散步长在不同路径上的大小。

</div>

<details class="proof"><summary>证明：终点与路径无关</summary>

记 $z_v^s=\alpha_sV+\sigma_s\epsilon_v$，$z_a^t=\alpha_tA+\sigma_t\epsilon_a$，其中 $\epsilon_v,\epsilon_a$ 与 $(V,A)$ 以及彼此都独立。记两者的联合分布为 $p_{s,t}$。

**只动视频。** 固定 $t$ 和 $z_a^t$ 的取值。此时视频服从 $p(V\mid z_a^t)$。因为 $\epsilon_v$ 和 $z_a^t$ 独立，$z_v^s$ 就是对这个条件分布做普通的加噪，它的密度是 $p_{s,t}(z_v\mid z_a)$。

反向扩散定理说，用正确的 score 做反向过程，可以把 $s$ 时刻的分布变成 $s'<s$ 时刻的分布。需要的 score 是

$$
\nabla_{z_v}\log p_{s,t}(z_v\mid z_a)=\nabla_{z_v}\log p_{s,t}(z_v,z_a),
$$

因为 $\log p(z_a)$ 不含 $z_v$，求梯度后为零。$z_a$ 本身没有改变，它的分布也没变。所以联合分布从 $p_{s,t}$ 变成了 $p_{s',t}$。

**只动音频。** 完全对称，联合分布从 $p_{s,t}$ 变成 $p_{s,t'}$。

**任意单调路径。** 横竖交替的折线由上面两种移动拼成，起点是 $p_{1,1}$，终点是 $p_{0,0}=p(V,A)$。光滑的单调路径，例如对角线，是台阶越来越细的折线的极限。L 形路径就是只有两段的折线。

</details>

### 6.3 score 不准时，两条路差在哪里

实际模型的 score 有误差，路径就重要了。

**对角线（联合）**：音频出现得早，视频在还模糊的时候就能收到反馈。前面的偏差后面还有机会调整。代价是网络要在两边都带噪声时判断它们的关系，要学的函数更复杂，还需要成对的音视频数据。

**L 形（串行）**：每一步的任务更单纯，可以直接用现成的视频模型，视频部分也能用大量无声视频训练。代价是走过拐角后，视频不能再改；音频面对的是干净但有伪影的视频，也没有 3.3 节里噪声的缓冲。

哪条路的总误差小，数学没有给出统一答案。它取决于模型容量、成对数据的数量和音画耦合的强弱。

## 7. 什么时候选哪一个

<div class="table-scroll" role="region" aria-label="联合生成和串行生成的比较" tabindex="0">

| 角度 | 两者相同的地方 | 联合可能占优的地方 | 串行怎么补 |
| :--- | :--- | :--- | :--- |
| 概率 | 准确采样时分布相同 | 锐化采样时偏向整体更可能的组合 | 多生成几个候选，按音画一致性挑选 |
| 训练目标 | KL 分解相同 | 共享参数，音频数据能帮助视频特征 | 音频模型复用视频模型的特征 |
| 误差传播 | 都有训练和推理的不一致 | 互相参考时带噪声，偏移被抹平一部分 | 给视频条件加噪，或用生成的视频训练 |
| 信息 | 用同一个 latent 时没有差别 | 避免额外的压缩表示 | 传完整 latent，或专门保留时间信息 |
| 扩散路径 | score 准确时终点相同 | 视频定型前能收到音频反馈 | 视频留一点噪声，和音频一起去完 |

</div>

耦合强的内容，例如对口型、演奏乐器、碰撞声，我会优先考虑联合生成：时间差一点就能看出来，视频定型前的反馈也更有用。

下面几种情况，串行很合理：

- **耦合弱**。例如只配一段背景音乐。由 $\Delta I\le I(V;A)$，互信息本来就小，丢也丢不了多少。
- **中间表示足够好**。如果 $Z$ 保留了事件时间、口型和语音内容，使 $I(Z;A)\approx I(V;A)$，瓶颈就几乎没有代价。
- **成对数据少，或者要复用已有模型**。单独训练视频模型，能用上没有声音或声音质量差的视频。

总的来说，联合生成的优势来自模型不完美时的纠错机会和共享特征，链式法则本身不偏向任何一方。判断一个串行系统差在哪里，可以按顺序查三件事：视频本身有没有问题，传给音频的表示丢了什么，音频模型有没有见过生成的视频。

## 参考

1. Movie Gen Team. [Movie Gen: A Cast of Media Foundation Models](https://arxiv.org/abs/2410.13720). 2024。
2. Ruan et al. [MM-Diffusion: Learning Multi-Modal Diffusion Models for Joint Audio and Video Generation](https://arxiv.org/abs/2212.09478). 2022。
3. Ranzato et al. [Sequence Level Training with Recurrent Neural Networks](https://arxiv.org/abs/1511.06732). 2015。
4. Bengio et al. [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099). 2015。
5. Ho et al. [Cascaded Diffusion Models for High Fidelity Image Generation](https://arxiv.org/abs/2106.15282). 2021。
6. Chen et al. [Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion](https://arxiv.org/abs/2407.01392). 2024。
