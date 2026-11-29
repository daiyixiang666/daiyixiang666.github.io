---
tocDepth: 3
widgets: cfg
title: "CFG 到底在放大什么"
description: "从 Bayes 公式推导 classifier-free guidance，看它为什么并不采样自己声称的分布，以及后来的修正、多条件版本和去掉 CFG 的训练方法。文中的图都可以拖动。"
---

几乎所有文生图模型的推理代码里都有一行 $v = v_u + w\,(v_c - v_u)$，$w$ 一般设成 4 到 7.5。这行代码通常被解释为"让图像更符合 prompt"。但它到底让模型从什么分布里采样？为什么 $w$ 太大时图像会过饱和、多样性下降？为什么有些模型的代码里把 scale 设成 0，得到的却不是无条件生成？

本文从 Bayes 公式出发推导 CFG，再看它在理论上错在哪里、后来的方法分别修了哪一环，最后讨论多条件 guidance 和不需要 CFG 的训练方法。文中的玩具模型都是高斯混合，score 和速度场都有解析解，所以所有交互图都在浏览器里实时精确计算，没有训练任何网络。

文中带框的是主要结论，推导默认折叠，点开可看。

<div class="note">

**先说结论**

1. 在每个固定的噪声水平，CFG 采样的是 $p_t(x)\,p_t(c\mid x)^w$：只放大图像与条件的匹配度（[结论 1](#r1)），等价于奖励点互信息、惩罚“典型”图像（[结论 2](#r2)）。
2. 各噪声水平上的 tilt 互相不一致，CFG 串起来的结果比 $p_0(x)\,p_0(c\mid x)^w$ 更极端，多样性下降主要来自这里（[结论 3](#r3)）；高噪声下的隐式分类器几乎是平的（[结论 4](#r4)）。
3. CFG 的收益混着条件对齐和质量修正两种成分，autoguidance 只保留后者（[结论 5](#r5)）。
4. BAGEL 的嵌套多条件 CFG 让文字的有效强度变成 $w_Iw_T$，并多出一项惩罚“不看原图”的因子（[结论 6](#r6)）；代码里 scale 设成 0 不是无条件生成（[结论 7](#r7)）。
5. 把 guidance 训练进模型只省掉推理算力，第 3 节的偏差原样继承（[结论 8](#r8)）。

</div>

**记号。** $s_u=\nabla_x\log p_t(x)$ 是无条件 score，$s_c=\nabla_x\log p_t(x\mid c)$ 是条件 score，$t$ 是噪声水平。本文的 $w$ 采用 Stable Diffusion 的约定：$w=0$ 是无条件生成，$w=1$ 是普通的条件生成。Ho & Salimans 原文写的是 $(1+w)\epsilon_c-w\epsilon_u$，那里的 $w=0$ 对应这里的 $w=1$，读论文时要换算。

## 1. 从 Bayes 公式到 CFG

### 1.1 CFG 放大的是匹配度

由 Bayes 公式，

$$
p_t(x\mid c)=\frac{p_t(x)\,p_t(c\mid x)}{p(c)} .
$$

$p(c)$ 与 $x$ 无关，取对数再对 $x$ 求梯度，得到

$$
\nabla_x\log p_t(c\mid x)=s_c-s_u .
$$

CFG 的差值项恰好就是这个"隐式分类器"的梯度。代入 CFG 公式：

$$
s_{\mathrm{CFG}}=s_u+w\,(s_c-s_u)=\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x).
$$

<div class="key" id="r1">

在每个固定的 $t$，CFG 的 score 是下面这个密度的 score：

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x)\,p_t(c\mid x)^{w}.
$$

$p_t(x)$ 的指数保持为 1，只有"图像与条件的匹配程度" $p_t(c\mid x)$ 被放大了 $w$ 倍。

</div>

### 1.2 为什么不直接放大条件分布

一个更"朴素"的想法是对条件分布本身做指数放大，也就是温度缩放 $p_t(x\mid c)^w$。展开后

$$
p_t(x\mid c)^w\;\propto\;p_t(x)^{w}\,p_t(c\mid x)^{w},
$$

图像本身的先验 $p_t(x)$ 也被一起放大了。两者的区别可以用一个三候选的离散例子看清楚。设 prompt 是"一只坐在月球上的红猫"，三张候选图的先验 $p(x)$ 和匹配度 $p(c\mid x)$ 如下图左列所示。

<figure class="cw-fig">
<div class="cw" data-widget="bars">需要 JavaScript 才能显示交互图。</div>
<figcaption>拖动 w。直接放大只是让原本概率高的候选更占优势，不会改变候选之间的排序；CFG 会把先验很低、但与 prompt 高度匹配的 C 推到第一。</figcaption>
</figure>

温度缩放是单调变换，它只会让模型对原本的判断更确信；CFG 改变的是模型在判断时对 condition 的重视程度。这就是 CFG 能把"在训练集里很罕见、但非常符合 prompt"的图像变得容易生成的原因。

## 2. 同一个公式的三种读法

### 2.1 点互信息

把 $p_t(c\mid x)=p_t(x\mid c)\,p(c)/p_t(x)$ 代回去，

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}.
$$

括号里的比值衡量的是：引入 condition 之后，这张图的相对概率提高了多少。它的对数

$$
\log\frac{p_t(x\mid c)}{p_t(x)}=\log\frac{p_t(c\mid x)}{p(c)}
$$

正是 $x$ 与 $c$ 的点互信息（PMI）。所以 CFG 可以理解为：在原始条件分布的基础上，额外奖励点互信息，奖励的强度是 $w-1$。一张图本身概率高，并不代表它与 condition 相关；除以 $p_t(x)$ 就是在扣掉这部分。

### 2.2 负指数：CFG 在惩罚"典型"

同一个式子还可以写成

$$
\tilde p_t(x\mid c)\;\propto\;\frac{p_t(x\mid c)^{w}}{p_t(x)^{\,w-1}} .
$$

当 $w>1$ 时，$p_t(x)$ 出现在分母上，指数为负。CFG 不只是奖励匹配 condition 的图，还在**主动惩罚无条件概率高的"典型"图像**。下面是一个一维例子：数据由两类各占一半组成，$p(x)=\tfrac12\mathcal N(-0.75,1)+\tfrac12\mathcal N(0.75,1)$，条件 $c$ 选右边那一类。

<figure class="cw-fig">
<div class="cw" data-widget="tilt1d">需要 JavaScript 才能显示交互图。</div>
<figcaption>蓝色是 CFG 的目标密度，橙色是直接指数放大。直接放大只会让分布在 0.75 附近变窄；CFG 的峰会越过 p(x|c) 自己的峰，被推到远离另一类的方向：w = 2、4、8 时峰分别约在 1.0、1.3、1.6。</figcaption>
</figure>

<div class="key" id="r2">

CFG 的目标密度可以写成 $p_t(x\mid c)\cdot\mathrm{PMI}$ 的形式：

$$
\tilde p_t(x\mid c)\;\propto\;p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}=\frac{p_t(x\mid c)^{w}}{p_t(x)^{\,w-1}} .
$$

$w>1$ 时它在条件分布之上奖励点互信息，同时以负指数惩罚无条件概率高的“典型”图像。

</div>

这正是高 $w$ 下常见副作用的来源：颜色过饱和、对比度夸张、构图模式化。这类图像不像"平均图片"，分母小，于是被奖励。negative prompt 则是把分母换成 $p_t(x\mid c_{\mathrm{neg}})^{w-1}$，被压低的从"普通图像"变成了"你指定不想要的东西"。

注意，"$p_t(x)$ 的指数保持为 1"只在乘积形式 $p_t(x)\,p_t(c\mid x)^w$ 里成立，因为 $p_t(c\mid x)$ 本身就含有 $1/p_t(x)$。换一种写法，CFG 对 $p_t(x)$ 的指数就是 $1-w$。

### 2.3 几何：沿差值方向外推

$$
s_{\mathrm{CFG}}=s_u+w\,(s_c-s_u)=w\,s_c+(1-w)\,s_u .
$$

CFG 不是把条件 score 拉长，而是沿着从 $s_u$ 指向 $s_c$ 的直线移动：

- $w=0$：无条件生成；
- $0<w<1$：在两者之间插值；
- $w=1$：普通的条件生成；
- $w>1$：越过 $s_c$ 继续外推，额外强调条件信息。

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="geometry" data-t="0.35">需要 JavaScript 才能显示交互图。</div>
<figcaption>二维三类高斯混合，蓝色类有两个子模式。拖动白点看该位置的三个箭头；底色是 p_t(c|x)。箭头按同一个与 t 有关的系数缩放显示。在两类交界处，s_c 和 s_u 的差最大，w 稍大一点 CFG 箭头就会指向离开所有数据的方向。</figcaption>
</figure>

## 3. CFG 并不在采样它声称的分布

### 3.1 加噪和 tilt 不能交换顺序

结论 1 只说了"在每个固定的 $t$"。问题在于：把每个噪声水平上的 $p_t(x)\,p_t(c\mid x)^w$ 串起来，它们并不是同一个扩散过程的边缘分布。换句话说，CFG 采样的终点**不是** $p_0(x)\,p_0(c\mid x)^w$。

原因可以用一行 Jensen 不等式说清楚。给定 $x_0$ 时，$x_t$ 只是加了与 $c$ 无关的噪声，所以

$$
p_t(c\mid x_t)=\mathbb E\big[\,p_0(c\mid x_0)\;\big|\;x_t\,\big].
$$

如果真想采样 $q_0\propto p_0(x_0)\,p_0(c\mid x_0)^w$，每个噪声水平上需要的是它加噪后的边缘分布：

$$
q_t(x_t)\;\propto\;p_t(x_t)\;\mathbb E\big[\,p_0(c\mid x_0)^{w}\;\big|\;x_t\,\big],
$$

而 CFG 用的是

$$
\tilde p_t(x_t)\;\propto\;p_t(x_t)\;\Big(\mathbb E\big[\,p_0(c\mid x_0)\;\big|\;x_t\,\big]\Big)^{w}.
$$

<details class="derive"><summary>推导：这两个式子从哪来</summary>

**$p_t(c\mid x_t)$ 是后验平均。** 对 $x_0$ 积分，$p_t(c\mid x_t)=\int p(c\mid x_0,x_t)\,p(x_0\mid x_t)\,dx_0$。加噪与 $c$ 无关，给定 $x_0$ 后 $c$ 与 $x_t$ 独立，所以 $p(c\mid x_0,x_t)=p_0(c\mid x_0)$。

**$q_t$ 是 $q_0$ 加噪后的边缘。** $q_t(x_t)=\int q_0(x_0)\,p(x_t\mid x_0)\,dx_0\propto\int p_0(x_0)\,p_0(c\mid x_0)^w\,p(x_t\mid x_0)\,dx_0$。由 Bayes，$p_0(x_0)\,p(x_t\mid x_0)=p_t(x_t)\,p(x_0\mid x_t)$，代入得 $q_t(x_t)\propto p_t(x_t)\int p(x_0\mid x_t)\,p_0(c\mid x_0)^w\,dx_0$。

</details>

一个是“先取 $w$ 次方再平均”，一个是“先平均再取 $w$ 次方”。$w>1$ 时 $y\mapsto y^w$ 是凸函数，由 Jensen 不等式前者总是不小于后者；只要后验 $p(x_0\mid x_t)$ 覆盖了分类器取值不同的区域，两者就不相等。

<details class="derive"><summary>一个极端情形：类别完全分开时</summary>

如果各类在 $t=0$ 时互不重叠，$p_0(c\mid x_0)$ 只取 0 和 1，于是 $p_0(c\mid x_0)^w=p_0(c\mid x_0)$，

$$
q_t(x_t)\;\propto\;p_t(x_t)\,p_t(c\mid x_t)\;\propto\;p_t(x_t\mid c).
$$

也就是说，真正的 tilt 分布与 $w$ 无关，就是普通的条件分布。可 CFG 仍然把后验平均 $p_t(c\mid x_t)$ 取 $w$ 次方：在中等噪声下，两类交界附近 $p_t(c\mid x_t)\approx 0.5$，$0.5^w$ 会把这片区域压得很低，轨迹在早期就被推离另一类。

</details>

Chidambaram et al. (2024) 在一维两类的设定下严格证明了这一点。对 $\tfrac12\mathcal N(1,1)+\tfrac12\mathcal N(-1,1)$，guided 的概率流 ODE 以 $1-e^{-\Omega(w)}$ 的概率给出 $\tilde x\ge\sqrt w$；对紧支撑、互不相交的两类，样本集中在类支撑集**远离另一类的那条边界**附近。他们还证明，只要 score 估计有任何非零误差，足够大的 $w$ 都会把样本推出支撑集。（他们沿用 Ho & Salimans 的记号，tilt 的指数写作 $1+w$。）

下面的粒子动画把这件事画了出来。左边是 CFG 沿 ODE 实际采样的结果，右边是用细网格对 $p_0(x)\,p_0(c\mid x)^w$ 精确采样的结果，两边用的是同一个解析模型。

<figure class="cw-fig">
<div class="cw" data-widget="particles">需要 JavaScript 才能显示交互图。</div>
<figcaption>蓝色类有两个子模式：左上角远离其他类，中间那个靠近橙色和绿色。w = 4 时，CFG 几乎把靠近中间的子模式完全丢掉（远/近 100 : 0），精确的 tilt 分布却仍是约 50 : 50；w = 10 时，CFG 有一半样本落在真实分布 3σ 之外，tilt 分布几乎没有变化。</figcaption>
</figure>

<div class="key" id="r3">

CFG 的每一步都在对一个噪声水平上的 tilt 做 score 上升，但这些 tilt 互相不一致，串起来的结果并不是 $p_0(x)\,p_0(c\mid x)^w$。实际效果比 tilt 分布更极端：样本被推向远离其他类的边缘，靠近类边界的模式被整片丢掉。高 $w$ 下的多样性下降主要来自这里，而不是来自 tilt 分布本身。

</div>

### 3.2 隐式分类器在高噪声下几乎是平的

CFG 的差值 $s_c-s_u$ 是一个隐式分类器的梯度，而这个分类器在不同噪声水平下的质量差别很大。下图画的是 $p_t(c\mid x)$ 和它的梯度场。

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="classifier" data-t="0.8">需要 JavaScript 才能显示交互图。</div>
<figcaption>把 t 从 0.1 拖到 0.95。噪声大时，p_t(c|x) 在整个平面上都接近先验 1/3，梯度变短，而且几乎处处指向同一个方向。此时乘以 w 并不会带来更多关于 c 的信息，只是把整团样本往同一个方向平移。</figcaption>
</figure>

<div class="key" id="r4">

噪声大时，隐式分类器 $p_t(c\mid x)$ 在整个空间都接近先验，梯度短且方向几乎一致。这时乘以 $w$ 不增加关于 $c$ 的信息，只是把整团样本往同一方向平移，压缩多样性。

</div>

这对应 Kynkäänniemi et al. (2024) 的观察：在高噪声段加 guidance 基本只是在压缩多样性。真实模型里还有第二个问题：$s_c-s_u$ 是两个网络输出的差，两者的估计误差不会互相抵消，而是被 $w$ 一起放大。上一节 Chidambaram et al. 的第三个定理说的就是这件事。

### 3.3 另一种解释：predictor–corrector

Bradley & Nakkiran (2024) 给出了一个不同的视角。他们先证明：同样的 CFG 公式，配 DDPM 采样器和配 DDIM 采样器得到的分布不同，而且两者都不是 $p(x\mid c)^{\gamma}p(x)^{1-\gamma}$。然后他们证明，在 SDE 极限下，DDPM 采样器上的 CFG 等价于

$$
\Delta\mathrm{CFG}_{\mathrm{DDPM}}(x,t,\gamma)=\Delta\mathrm{DDIM}(x,t)+\Delta\mathrm{LD}(x,t,\,2\gamma-1),
$$

即一个**不带 guidance** 的条件 DDIM 预测步，加上一步 Langevin 修正。修正步的目标是带噪分布 $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$，其中 $\gamma'=2\gamma-1$。按这个解释，$p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ 只是每一步在局部"拉一下"的方向，并不是全程的采样目标。这和 3.1 节的结论一致：tilt 只在单个噪声水平上有意义。注意这个等价只针对 DDPM 采样器。

## 4. 修正方法：改的是哪一环

把 CFG 拆开来看，它有四个可以改的地方：什么时候加、加多大和朝哪个方向、在哪个流形上加、拿谁当基线。下面的方法分别对应其中一环。

<div class="table-scroll" role="region" aria-label="CFG 修正方法" tabindex="0">

| 改什么 | 方法 | 核心操作 |
| :--- | :--- | :--- |
| 什么时候加 | Interval guidance | 只在中间一段噪声水平用 $w$ |
| | CFG-Zero* 的 zero-init | 最初几步速度置零 |
| 加多大、朝哪 | APG | 去掉差值中平行于 $D_c$ 的分量 |
| | CFG rescale、dynamic thresholding、BAGEL renorm | 把结果的尺度压回来 |
| | CFG-Zero* 的 $s^*$ | 先把 $v_u$ 缩放到与 $v_c$ 最匹配 |
| 在哪个流形上 | CFG++ | 重新加噪时用无条件的 $\hat\epsilon_u$ |
| 拿谁当基线 | Autoguidance | 把 $s_u$ 换成同一条件下的弱模型 |
| | Negative prompt | 把 $s_u$ 换成 $s_{c_{\mathrm{neg}}}$ |

</div>

下面这个交互图把这些方法放到同一个玩具模型上比较。

<div class="setup">

真实数据是第 2.3 节的二维三类高斯混合，条件选蓝色类（有远、近两个子模式）。为了让“质量修正”有东西可修，“训练好的模型”比真实数据略模糊：每个分量的 $\sigma$ 放大 1.3 倍。左右两边都用这个模型、同一批 500 个初始噪声、固定种子，沿 ODE 采样。默认 $w=4$。两个指标都相对真实数据计算：超出 3σ 的样本比例（衡量推出支撑集），以及远、近两个子模式的样本比例（衡量多样性）。真实数据约为 1% 和 50 : 50。

</div>

<figure class="cw-fig">
<div class="cw" data-widget="fixes" data-method="apg">需要 JavaScript 才能显示交互图。</div>
<figcaption>左边固定是标准 CFG，右边是所选方法。图下的两个数字即上面设置里的两个指标。</figcaption>
</figure>

默认参数下的结果：

<div class="table-scroll" role="region" aria-label="玩具模型上的结果" tabindex="0">

| 采样方式 | 超出 3σ | 远 : 近 |
| :--- | :--- | :--- |
| 不加 guidance（$w=1$） | 4.0% | 48 : 52 |
| 标准 CFG | 13% | 100 : 0 |
| Interval，$t\in[0.2,0.8]$ | 3.6% | 99 : 1 |
| Interval，$t\in[0,0.3]$ | 1.2% | 50 : 50 |
| BAGEL 默认区间 $t\in[0.4,1]$ | 13% | 100 : 0 |
| APG，$\eta=0$ | 0.4% | 49 : 51 |
| CFG-Zero*，$k=2$ | 1.0% | 89 : 11 |
| Renorm，min $=0$ | 17% | 55 : 45 |
| Autoguidance，弱模型 $\sigma\times2$ | 0% | 48 : 52 |
| CFG++，$\lambda=0.1$ | 1.4% | 59 : 41 |

</div>

<div class="note">

这是一个二维玩具，只能说明机制，不能用来给方法排名。几个已知的局限：

- "超出 3σ"只衡量样本跑出去，不衡量样本挤得太紧，所以 Autoguidance 的 0% 也可能意味着过度锐化。
- APG 的数字好看，一部分原因是原点恰好在数据中心附近，"平行于 $D_c$"刚好就是"往外推"的方向。另外二维里去掉平行分量后，guidance 只剩一个方向可走，所以图里近处子模式被压成了一条线；图像有成千上万维，正交方向要多得多。
- Renorm 在二维里会把整个速度压短，粒子走不到位；图像里的速度有成千上万维，模长比值的行为不同。

</div>

### 4.1 什么时候加：Interval guidance 与 zero-init

Kynkäänniemi et al. (2024) 发现 guidance 在采样链开头（高噪声）明显有害，在结尾（低噪声）基本不需要，只在中间有用。做法很简单：

$$
w(\sigma)=\begin{cases}w,&\sigma\in(\sigma_{\mathrm{lo}},\sigma_{\mathrm{hi}}]\\ 1,&\text{其他}\end{cases}
$$

EDM2-S 上 FID 最优的区间是 $\sigma\in(0.28,\,2.90]$，配 $w=2.1$；SD-XL 上用的是 $(0.28,\,5.42]$，配 $w=16$。

玩具模型里有一个值得注意的现象：近处子模式是在 $t\approx0.3\sim0.6$ 这一段被丢掉的。只关掉高噪声段（$[0.2,0.8]$）能把溢出降下来，却救不回多样性；把 guidance 限制在 $[0,0.3]$ 才能两者兼顾。区间该取在哪里，取决于数据在哪个噪声尺度上"做决定"，没有普适的数值。

BAGEL 的文生图默认 `cfg_interval=[0.4, 1.0]`，而它的 $t=1$ 是纯噪声，所以这个区间是在**高噪声段**开 guidance、最后 $t\le0.4$ 关掉，方向和 Kynkäänniemi 的建议正好相反。按默认的 50 步和 timestep shift 3 算，49 步里有 41 步开着 guidance。编辑任务的默认区间是 $[0,1]$，即全程开启。

CFG-Zero* (Fan et al., 2025) 的 zero-init 更极端：最初 $K$ 步直接把速度置零，$x$ 原地不动。理由是 flow matching 模型在最开始几步的速度估计最不准，与其跟着错的方向走，不如不走。论文默认 $K=1$，在 Lumina-Next 和 SD3 上 $K=2$ 最好，在 SD3.5 上置零越多反而越差。

### 4.2 加多大、朝哪个方向：APG、rescale 与 renorm

**APG**（Sadat et al., 2025）把 CFG 改写成在去噪预测 $D$（即 $\hat x_0$）上的更新：

$$
\hat D=D_c+(w-1)\,\Delta D,\qquad \Delta D=D_c-D_u .
$$

再把 $\Delta D$ 分解成平行于 $D_c$ 的分量和正交分量：

$$
\Delta D_{\parallel}=\frac{\langle\Delta D,D_c\rangle}{\langle D_c,D_c\rangle}D_c,\qquad \Delta D_{\perp}=\Delta D-\Delta D_{\parallel},
$$

用 $\Delta D_{\perp}+\eta\,\Delta D_{\parallel}$ 代替 $\Delta D$，默认 $\eta=0$。他们的观察是：平行分量主要在放大像素的整体幅度，造成过饱和；正交分量才在改善细节。论文强调投影必须在 $\hat x_0$ 上做，不能在 $\epsilon$ 上做。完整算法还有两个配件：把 $\|\Delta D\|$ 截断到阈值 $r$，以及一个系数为负的"反向动量"。

**CFG rescale**（Lin et al., 2024）直接修尺度：把 CFG 输出的标准差拉回条件输出的标准差，再和原输出混合，

$$
x_{\mathrm{rescaled}}=x_{\mathrm{cfg}}\cdot\frac{\mathrm{std}(x_{\mathrm{pos}})}{\mathrm{std}(x_{\mathrm{cfg}})},\qquad x_{\mathrm{final}}=\phi\,x_{\mathrm{rescaled}}+(1-\phi)\,x_{\mathrm{cfg}},
$$

论文用 $\phi=0.7$。更早的 **dynamic thresholding**（Imagen）在每一步取 $|\hat x_0|$ 的某个分位数 $s$，若 $s>1$ 就把 $\hat x_0$ 裁剪到 $[-s,s]$ 再除以 $s$。

**BAGEL 的 renorm** 是同一类思路，只缩不放：

$$
v\leftarrow v_{\mathrm{cfg}}\cdot\mathrm{clip}\!\left(\frac{\|v_c\|}{\|v_{\mathrm{cfg}}\|},\;\texttt{cfg\_renorm\_min},\;1\right).
$$

`global` 用所有 token 和通道算一个总模长；`channel` 对每个 token 单独算；`text_channel` 只在文字 guidance 之后、图像 guidance 之前按 token 做一次。`cfg_renorm_min=1` 等于关闭 renorm。

**CFG-Zero* 的 $s^*$** 换了个角度：既然 $v_u$ 不准，就先把它缩放到与 $v_c$ 最匹配，再做外推，

$$
s^*=\frac{\langle v_c,v_u\rangle}{\|v_u\|^2},\qquad \tilde v=(1-w)\,s^*v_u+w\,v_c .
$$

$s^*$ 是使 $\|v_c-s\,v_u\|^2$ 最小的 $s$（对 $s$ 求导：$-2\langle v_c,v_u\rangle+2s\|v_u\|^2=0$），所以 $s^*v_u$ 就是 $v_c$ 在 $v_u$ 方向上的投影。

### 4.3 在哪个流形上加：CFG++

CFG++（Chung et al., 2025）认为，CFG 外推得到的 $\hat x_0$ 已经离开了数据流形，再用同一个外推的 $\hat\epsilon$ 加噪会离得更远。它的 DDIM 步是

$$
\hat\epsilon^{\lambda}=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u),\quad \hat x_0^{\lambda}=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon^{\lambda}}{\sqrt{\bar\alpha_t}},\quad x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u ,
$$

$\lambda\in[0,1]$。和标准 DDIM 唯一的区别是最后一项用 $\hat\epsilon_u$ 而不是 $\hat\epsilon^{\lambda}$。

把两者相减可以看出 $\lambda$ 为什么这么小却够用：CFG++ 每一步比“用 $\lambda$ 做插值的 DDIM”多走了 $-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$。这一项不随步长缩小，所以总的 guidance 强度会随步数累积。论文报告在 50 NFE 下 $\lambda=1$ 大致相当于 CFG 的 $\omega\approx12.5$；换一个步数，这个对应关系也会变。

<details class="derive"><summary>推导</summary>

标准 DDIM 用 $\hat\epsilon^{\lambda}$ 重新加噪：$x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon^{\lambda}$。CFG++ 只把最后的 $\hat\epsilon^{\lambda}$ 换成 $\hat\epsilon_u$，两者之差为 $\sqrt{1-\bar\alpha_{t-1}}\,(\hat\epsilon_u-\hat\epsilon^{\lambda})=-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$。

</details>

### 4.4 拿谁当基线：Autoguidance

Autoguidance（Karras et al., 2024）把无条件模型换成**同一个条件下**能力更弱的模型 $D_0$（更小，或训练更少）：

$$
D_w(x;\sigma,c)=D_0(x;\sigma,c)+w\,\big(D_1(x;\sigma,c)-D_0(x;\sigma,c)\big).
$$

condition 完全没变，图像质量却明显提升，而且不像 CFG 那样损失多样性。EDM2 上 ImageNet-512 的 FID 因此降到 1.25。他们的二维例子里，CFG 会丢掉整条分支、避开类边界，autoguidance 则把样本收紧到流形上，同时保留所有分支。

这说明 CFG 的收益里混着两种成分：

- **条件对齐**：第 2 节说的点互信息那部分；
- **质量修正**：无条件模型任务更难、拟合更差，$s_c-s_u$ 的方向里有一部分其实是"远离模型误差"的方向。

<div class="key" id="r5">

CFG 放大的是“好估计相对差估计”的差值，condition 只是其中一种差别的来源。它的收益里混着条件对齐和质量修正；autoguidance 只保留质量修正，所以不会把样本推离其他类。

</div>

Negative prompt 也是在换基线：把 $s_u$ 换成 $s_{c_{\mathrm{neg}}}$，目标密度变成 $p_t(x\mid c)^w/p_t(x\mid c_{\mathrm{neg}})^{w-1}$。

## 5. 多条件 guidance：加性与嵌套

图像编辑有两个条件：输入图像 $I$ 和文字指令 $T$。一个自然的问题是：为什么不直接用一个 joint CFG，$v_{\varnothing}+w\,(v_{TI}-v_{\varnothing})$？

### 5.1 一个旋钮不够

按第 1 节的推导，joint CFG 对应

$$
p(x)\,p(T,I\mid x)^{w}=p(x)\,\underbrace{p(I\mid x)^{w}}_{\text{像原图}}\;\underbrace{p(T\mid x,I)^{w}}_{\text{听指令}} .
$$

两个条件被同一个 $w$ 放大，而在编辑任务里它们天然冲突：指令要求改图，图像条件要求保持原图。$w$ 一大，两边一起变强。实际调参时两者通常差很多，文字 4 到 8，图像 1 到 2。

InstructPix2Pix（Brooks et al., 2023）为此用了两个 scale：

$$
\tilde e=e(\varnothing,\varnothing)+s_I\big(e(I,\varnothing)-e(\varnothing,\varnothing)\big)+s_T\big(e(I,T)-e(I,\varnothing)\big),
$$

对应 $p(x)\,p(I\mid x)^{s_I}\,p(T\mid x,I)^{s_T}$，两个指数互相独立。训练时分别以 5% 的概率只丢图像、只丢文字、两者都丢。

### 5.2 BAGEL 的嵌套形式

BAGEL 的代码用的是另一种写法。它算三个分支：$v_{TI}$（两个条件都给）、$v_I$（只给图像，没有文字）、$v_T$（只给文字，没有图像），然后嵌套组合：

$$
v'=v_I+w_T\,(v_{TI}-v_I),\qquad v''=v_T+w_I\,(v'-v_T).
$$

展开得到

$$
v''=(1-w_I)\,v_T+w_I(1-w_T)\,v_I+w_Iw_T\,v_{TI},
$$

三个系数之和为 1。在 flow matching 里，固定 $t$ 时速度是 score 的仿射函数 $v=a_t\,x+b_t\,s$。对系数 $c_k$ 做组合得 $\sum_kc_kv_k=(\sum_kc_k)\,a_tx+b_t\sum_kc_ks_k$，只有 $\sum_kc_k=1$ 时 $x$ 项不被缩放，组合才等价于对 score 加权，也就是对 log-density 加权。把每个 $\log p(x\mid\cdot)$ 用 Bayes 公式拆开、合并系数，得到

$$
\tilde p\;\propto\;p(x)\cdot p(I\mid x)^{w_I}\cdot p(T\mid x,I)^{\,w_Iw_T}\cdot p(T\mid x)^{\,1-w_I}.
$$

<details class="derive"><summary>推导</summary>

目标的 log-density 是 $(1-w_I)\log p(x\mid T)+w_I(1-w_T)\log p(x\mid I)+w_Iw_T\log p(x\mid T,I)$。由 Bayes（丢掉与 $x$ 无关的常数）：

$$
\begin{aligned}
\log p(x\mid T)&=\log p(x)+\log p(T\mid x),\\
\log p(x\mid I)&=\log p(x)+\log p(I\mid x),\\
\log p(x\mid T,I)&=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I).
\end{aligned}
$$

逐项合并：$\log p(x)$ 的系数为 $(1-w_I)+w_I(1-w_T)+w_Iw_T=1$；$\log p(I\mid x)$ 为 $w_I(1-w_T)+w_Iw_T=w_I$；$\log p(T\mid x,I)$ 为 $w_Iw_T$；$\log p(T\mid x)$ 为 $1-w_I$。

</details>

<div class="key" id="r6">

BAGEL 的嵌套 CFG 有三个特点：

1. 不需要 $v_{\varnothing}$ 分支，$p(x)$ 的指数仍然是 1。省掉一次 forward，训练时也不必"同时丢两个条件"。
2. 文字的有效强度是 $w_Iw_T$，不是 $w_T$。外层的图像 guidance 把内层结果整体再放大一次，两个旋钮是耦合的。
3. 多出一项 $p(T\mid x)^{1-w_I}$。$w_I>1$ 时指数为负，惩罚"不看原图、只凭文字就很匹配"的结果，把模型推向"在这张原图的语境下执行指令"。这正是编辑任务想要的偏置。

</div>

### 5.3 代码与公式对不上的地方

BAGEL 的 `_forward_flow` 里，额外的 forward 只在 scale 大于 1 时才执行，而且图像 guidance 写在文字 guidance 的分支**内部**：

```python
if cfg_text_scale > 1.0:
    v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
    if cfg_img_scale > 1.0:
        v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
    else:
        v_t_ = v_t_text_
    # 之后按 cfg_renorm_type 做 renorm（代码有删节）
else:
    # No CFG
    pass
```

由此有三个推论：

- scale 设成 1 表示关闭这一层，不需要额外 forward，这和公式一致。
- scale 设成 0 **不会**得到无条件生成。按公式，$w_T=0$ 应该退回 $v_I$；但代码的判断是 `> 1.0`，0 不满足，整层被跳过，结果是 full-condition 的 $v_{TI}$。
- 只要 $w_T\le1$，图像 guidance 也不会执行，不管 $w_I$ 设成多少。

<div class="key" id="r7">

BAGEL 代码里，某个 scale 设成 1 是关闭这一层；设成 0 不是无条件生成，而是整层被跳过、退回全条件输出。$w_T\le1$ 时图像 guidance 也一起失效。

</div>

notebook 里的默认值：

<div class="table-scroll" role="region" aria-label="BAGEL 默认 CFG 参数" tabindex="0">

| 任务 | `cfg_text_scale` | `cfg_img_scale` | `cfg_interval` | `cfg_renorm_type` |
| :--- | :--- | :--- | :--- | :--- |
| 文生图 | 4.0 | 1.0 | [0.4, 1.0] | global |
| 编辑 | 4.0 | 2.0 | [0.0, 1.0] | text_channel |

</div>

两者的 `cfg_renorm_min` 都是 0，`timestep_shift` 都是 3，都是 50 步。另外，按代码阅读（没有实际运行），`app.py` 的文生图函数没有传 `cfg_img_scale`，会继承函数签名里的默认值 1.5。文生图时“不给图像”的分支和条件分支上下文相同，$v_T\approx v_{TI}$。代入展开式，$v''=v_I+\big(1+w_I(w_T-1)\big)(v_{TI}-v_I)$，所以文字的有效 scale 变成 $1+1.5\,(w_T-1)$，$w_T=4$ 时约为 5.5。

下面的计算器把两种形式放在一起，可以切换"按公式"和"按代码"。

<figure class="cw-fig">
<div class="cw" data-widget="multi">需要 JavaScript 才能显示交互图。</div>
<figcaption>同一组 scale 下两种形式的分支系数和等价目标密度。蓝色指数为正，红色为负。勾选"按 BAGEL 代码执行"后，把 w_T 拖到 1 以下，可以看到两层都不再执行。</figcaption>
</figure>

## 6. 不要 CFG

CFG 每一步要多算一到两次 forward，推理开销翻倍。另一条路线是把 guidance 的效果直接训练进模型。

### 6.1 Guidance distillation

Meng et al. (2023) 分两个阶段蒸馏。第一阶段，学生模型 $\hat x_{\eta}(z_t,w)$ 以 $w$ 为额外输入，回归教师的 guided 输出 $(1+w)\hat x_{c,\theta}-w\,\hat x_{\theta}$，$w$ 在 $[w_{\min},w_{\max}]$ 上均匀采样，学生从条件教师初始化。第二阶段再做渐进蒸馏，每轮把步数减半。

### 6.2 Model-guidance

Tang et al. (2025) 不需要教师模型，直接改训练目标：

$$
\mathcal L_{\mathrm{MG}}=\big\|\epsilon_\theta(x_t,t,c)-\epsilon'\big\|^2,\qquad \epsilon'=\epsilon+w\cdot\mathrm{sg}\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big),
$$

其中 $\tilde\epsilon$ 是 EMA 模型，$\mathrm{sg}$ 是 stop-gradient。flow matching 版本把 $\epsilon$ 换成速度 $u$。训练时仍以一定比例丢掉条件，推理时只需一次 forward。ImageNet-256 上 FID 为 1.34。

### 6.3 Guidance-free training

Chen et al. (2025) 引入伪温度 $\beta=1/(1+s)$，训练时 $\beta\sim U(0,1)$：

$$
\mathcal L=\big\|\beta\,\epsilon^{s}_\theta(x_t\mid c,\beta)+(1-\beta)\,\mathrm{sg}\big[\epsilon^{u}_\theta(x_t\mid\varnothing,1)\big]-\epsilon\big\|^2 .
$$

最优解恰好是 CFG 的组合：$\epsilon^{s*}=-\sigma_t\big[\tfrac1\beta\nabla\log p_t(x\mid c)-(\tfrac1\beta-1)\nabla\log p_t(x)\big]$。采样时一个以 $\beta$ 为条件的网络就够了，方法同样适用于自回归和 masked 模型。

### 6.4 省掉的是算力，不是问题

这三种方法学到的目标，都是每个噪声水平上的 $p_t(x\mid c)\,p_t(c\mid x)^w$，或者等价的 CFG score 组合。

<div class="key" id="r8">

guidance distillation、model-guidance 和 guidance-free training 把推理开销减半，但学到的仍是逐噪声水平的 tilt，第 3 节的问题原样继承：串起来的仍然不是 $p_0(x)\,p_0(c\mid x)^w$，样本仍会被推向边缘。

</div>

想同时解决两件事，需要的是第 4 节那类改变 guidance 本身的方法。

## 7. 小结

<div class="table-scroll" role="region" aria-label="方法小结" tabindex="0">

| 方法 | 针对的问题 | 额外开销 |
| :--- | :--- | :--- |
| CFG | 让样本更符合条件 | 每步多 1 次 forward |
| Interval guidance | 高噪声段 guidance 只在压缩多样性 | 更少（区间外不算 $v_u$） |
| CFG-Zero* | 早期速度不准、$v_u$ 尺度不对 | 无 |
| APG | 平行分量造成过饱和 | 无 |
| CFG rescale / dynamic thresholding / renorm | 输出尺度失控 | 无 |
| CFG++ | 外推后的 $\hat x_0$ 离开流形 | 无 |
| Autoguidance | 把质量修正和条件对齐分开 | 需要一个弱模型 |
| 加性双 scale（InstructPix2Pix） | 两个条件需要不同强度 | 每步 3 次 forward |
| 嵌套（BAGEL） | 同上，且不需要 $v_{\varnothing}$ | 每步 3 次 forward |
| Distillation / MG / GFT | 推理开销 | 训练时的额外成本 |

</div>

回到开头的问题：CFG 不是在提高条件概率本身，而是在放大 condition 相对于无条件分布提供的增量信息，也就是点互信息，并顺带惩罚典型性。但它放大的对象是一个**有偏、而且随噪声水平变化**的估计：高噪声下这个估计几乎是平的，各个噪声水平上的 tilt 也互相不一致。CFG 的好处和副作用都来自这里，后来的修正方法也都是在这几处下手。

## 参考文献

- Ho, J. & Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. arXiv:2207.12598.
- Chidambaram, M. et al. (2024). *What does guidance do? A fine-grained analysis in a simple setting*. NeurIPS 2024. arXiv:2409.13074.
- Bradley, A. & Nakkiran, P. (2024). *Classifier-Free Guidance is a Predictor-Corrector*. arXiv:2408.09000.
- Kynkäänniemi, T. et al. (2024). *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*. NeurIPS 2024. arXiv:2404.07724.
- Karras, T. et al. (2024). *Guiding a Diffusion Model with a Bad Version of Itself*. NeurIPS 2024. arXiv:2406.02507.
- Sadat, S., Hilliges, O. & Weber, R. M. (2025). *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models*. ICLR 2025. arXiv:2410.02416.
- Chung, H. et al. (2025). *CFG++: Manifold-constrained Classifier Free Guidance for Diffusion Models*. ICLR 2025. arXiv:2406.08070.
- Fan, W. et al. (2025). *CFG-Zero⋆: Improved Classifier-Free Guidance for Flow Matching Models*. arXiv:2503.18886.
- Lin, S. et al. (2024). *Common Diffusion Noise Schedules and Sample Steps are Flawed*. WACV 2024. arXiv:2305.08891.
- Saharia, C. et al. (2022). *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding*. NeurIPS 2022. arXiv:2205.11487.
- Meng, C. et al. (2023). *On Distillation of Guided Diffusion Models*. CVPR 2023. arXiv:2210.03142.
- Tang, Z. et al. (2025). *Diffusion Models without Classifier-free Guidance*. arXiv:2502.12154.
- Chen, H. et al. (2025). *Visual Generation Without Guidance*. ICML 2025. arXiv:2501.15420.
- Brooks, T., Holynski, A. & Efros, A. A. (2023). *InstructPix2Pix: Learning to Follow Image Editing Instructions*. CVPR 2023. arXiv:2211.09800.
- Deng, C. et al. (2025). *Emerging Properties in Unified Multimodal Pretraining*（BAGEL）. arXiv:2505.14683. 代码：github.com/ByteDance-Seed/Bagel。
