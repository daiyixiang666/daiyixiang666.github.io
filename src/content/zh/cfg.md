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

<details class="derive"><summary>推导：CFG 的 score 对应哪个密度</summary>

**第 1 步，Bayes 公式。** 加噪只作用在图像上，不改变条件本身的分布，所以分母是与 $t$ 无关的 $p(c)$：

$$
p_t(x\mid c)=\frac{p_t(x)\,p_t(c\mid x)}{p(c)} .
$$

**第 2 步，取对数。** 乘除变成加减：

$$
\log p_t(x\mid c)=\log p_t(x)+\log p_t(c\mid x)-\log p(c).
$$

**第 3 步，对 $x$ 求梯度。** $\log p(c)$ 不含 $x$，梯度为 0。左边是 $s_c$，右边第一项是 $s_u$：

$$
s_c=s_u+\nabla_x\log p_t(c\mid x)\quad\Longrightarrow\quad\nabla_x\log p_t(c\mid x)=s_c-s_u .
$$

**第 4 步，代入 CFG。** $s_u+w\,(s_c-s_u)=\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x)$。

**第 5 步，合成一个对数。** 用 $w\log a=\log a^w$ 和 $\log a+\log b=\log(ab)$，再利用梯度的线性：

$$
\nabla_x\log p_t(x)+w\,\nabla_x\log p_t(c\mid x)=\nabla_x\log\big[p_t(x)\,p_t(c\mid x)^w\big].
$$

**第 6 步，归一化。** $p_t(x)\,p_t(c\mid x)^w$ 的积分一般不是 1。记 $Z_t=\int p_t(x)\,p_t(c\mid x)^w\,dx$。因为 $0\le p_t(c\mid x)\le1$，$w\ge0$ 时 $p_t(c\mid x)^w\le1$，被积函数不超过 $p_t(x)$，所以 $Z_t\le1$ 有限。$\tilde p_t=p_t(x)\,p_t(c\mid x)^w/Z_t$ 是合法的密度；$Z_t$ 不含 $x$，$\nabla_x\log Z_t=0$，所以它的 score 正是 CFG 的 score。

</details>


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

<details class="derive"><summary>推导：两种放大对三个候选的作用</summary>

**第 1 步，温度缩放的展开。** $p_t(x\mid c)^w=\big(p_t(x)\,p_t(c\mid x)/p(c)\big)^w=p(c)^{-w}\,p_t(x)^w\,p_t(c\mid x)^w$，常数 $p(c)^{-w}$ 在归一化时约掉。

**第 2 步，温度缩放不改变排序。** 对任意两个候选 $x_1,x_2$，

$$
\frac{p(x_1\mid c)^w}{p(x_2\mid c)^w}=\left(\frac{p(x_1\mid c)}{p(x_2\mid c)}\right)^{w}.
$$

$w>0$ 时 $y\mapsto y^w$ 单调递增，且 $1^w=1$：比值原来大于 1 的仍大于 1，只是离 1 更远。所以原来概率高的更高，排序不变。

**第 3 步，CFG 的比值。**

$$
\frac{\tilde p(x_1)}{\tilde p(x_2)}=\frac{p(x_1)}{p(x_2)}\left(\frac{p(c\mid x_1)}{p(c\mid x_2)}\right)^{w}.
$$

先验之比固定，匹配度之比随 $w$ 指数增长。只要 $x_1$ 的匹配度更高，$w$ 足够大时它一定排到前面，不管先验差多少。

**第 4 步，代入图里的数字。** 先验 $p(x)=(0.8,\,0.15,\,0.05)$，匹配度 $p(c\mid x)=(0.05,\,0.3,\,0.9)$，取 $w=4$。

- 原始条件分布：$p(x)\,p(c\mid x)=(0.04,\,0.045,\,0.045)$，总和 $0.13$，归一化得 $(0.31,\,0.35,\,0.35)$。
- 温度缩放：$(0.04^4,\,0.045^4,\,0.045^4)=(2.56,\,4.10,\,4.10)\times10^{-6}$，归一化得 $(0.24,\,0.38,\,0.38)$。A 被压低，B 和 C 原来并列，现在仍然并列。
- CFG：$p(x)\,p(c\mid x)^4=(0.8\times6.25\times10^{-6},\;0.15\times0.0081,\;0.05\times0.656)=(5.0\times10^{-6},\;1.2\times10^{-3},\;0.033)$，归一化得约 $(0.0001,\,0.036,\,0.964)$。C 独占第一。

</details>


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

<details class="derive"><summary>推导：从乘积形式到点互信息形式</summary>

**第 1 步，用 Bayes 改写匹配度。** $p_t(c\mid x)=p_t(x\mid c)\,p(c)/p_t(x)$。

**第 2 步，代入乘积形式。**

$$
p_t(x)\,p_t(c\mid x)^w=p_t(x)\cdot\frac{p_t(x\mid c)^w\,p(c)^w}{p_t(x)^w}=p(c)^w\cdot\frac{p_t(x\mid c)^w}{p_t(x)^{w-1}} .
$$

$p(c)^w$ 不含 $x$，归一化时约掉。这一步同时给出了 2.2 节的负指数形式。

**第 3 步，拆出一个 $p_t(x\mid c)$。** 把分子的 $w$ 次方写成 $1+(w-1)$ 次：

$$
\frac{p_t(x\mid c)^w}{p_t(x)^{w-1}}=p_t(x\mid c)\cdot\frac{p_t(x\mid c)^{w-1}}{p_t(x)^{w-1}}=p_t(x\mid c)\left(\frac{p_t(x\mid c)}{p_t(x)}\right)^{w-1}.
$$

**第 4 步，这个比值就是 PMI。** 点互信息定义为 $\mathrm{PMI}(x;c)=\log\frac{p(x,c)}{p(x)\,p(c)}$。联合分布有两种分解 $p(x,c)=p(x\mid c)\,p(c)=p(c\mid x)\,p(x)$，分别代入得

$$
\mathrm{PMI}(x;c)=\log\frac{p(x\mid c)}{p(x)}=\log\frac{p(c\mid x)}{p(c)} .
$$

所以 $\log\tilde p_t(x\mid c)=\log p_t(x\mid c)+(w-1)\,\mathrm{PMI}_t(x;c)+\text{常数}$。

</details>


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

<details class="derive"><summary>推导：一维例子里的峰为什么越过 0.75</summary>

记 $\mu=0.75$，$p(x\mid c)=\mathcal N(x;\mu,1)$，$p(x)=\tfrac12\mathcal N(x;-\mu,1)+\tfrac12\mathcal N(x;\mu,1)$。这里只看 $t=0$。

**第 1 步，条件分布的 score。** $\log\mathcal N(x;\mu,1)=-\tfrac12(x-\mu)^2+\text{常数}$，求导得 $\mu-x$。

**第 2 步，混合分布的 score。** 展开两个平方，提出公共因子 $e^{-(x^2+\mu^2)/2}$：

$$
p(x)=\frac{1}{2\sqrt{2\pi}}\Big(e^{-(x+\mu)^2/2}+e^{-(x-\mu)^2/2}\Big)=\frac{e^{-(x^2+\mu^2)/2}}{2\sqrt{2\pi}}\big(e^{-\mu x}+e^{\mu x}\big)=\frac{e^{-(x^2+\mu^2)/2}}{\sqrt{2\pi}}\cosh(\mu x).
$$

取对数得 $\log p(x)=-\tfrac{x^2}{2}+\log\cosh(\mu x)+\text{常数}$。用 $(\log\cosh u)'=\tanh u$ 和链式法则，$\frac{d}{dx}\log p(x)=-x+\mu\tanh(\mu x)$。

**第 3 步，CFG 目标的 score。** 由结论 2，$\log\tilde p=w\log p(x\mid c)-(w-1)\log p(x)+\text{常数}$，所以

$$
\frac{d}{dx}\log\tilde p=w(\mu-x)-(w-1)\big(-x+\mu\tanh(\mu x)\big)=w\mu-x-(w-1)\,\mu\tanh(\mu x).
$$

**第 4 步，只有一个峰。** 再求一次导：$-1-(w-1)\,\mu^2\,\mathrm{sech}^2(\mu x)$，$w\ge1$ 时处处小于 0。所以 score 严格递减，只有一个零点，$\tilde p$ 只有一个峰。

**第 5 步，峰的位置。** 峰在 score 为零处，即 $x^*=\mu\big[w-(w-1)\tanh(\mu x^*)\big]$。用二分法数值求根：$w=2,4,8$ 时 $x^*\approx1.02,\ 1.31,\ 1.61$。

**第 6 步，峰一定在 $\mu$ 右边。** 在 $x=\mu$ 处 score 为 $w\mu-\mu-(w-1)\mu\tanh(\mu^2)=(w-1)\,\mu\,\big(1-\tanh\mu^2\big)$。$w>1$ 时它为正，密度在 $\mu$ 处还在上升，峰在更右边。

**第 7 步，对照温度缩放。** $p(x\mid c)^w\propto e^{-w(x-\mu)^2/2}$，是均值 $\mu$、方差 $1/w$ 的高斯。峰始终在 $\mu$，只是变窄。

</details>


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

第二个等号只是把 $w\,s_u$ 并进 $s_u$：$s_u+w\,s_c-w\,s_u=w\,s_c+(1-w)\,s_u$。两个系数之和为 1，所以结果总在过 $s_u$、$s_c$ 两点的直线上。


CFG 不是把条件 score 拉长，而是沿着从 $s_u$ 指向 $s_c$ 的直线移动：

- $w=0$：无条件生成；
- $0<w<1$：在两者之间插值；
- $w=1$：普通的条件生成；
- $w>1$：越过 $s_c$ 继续外推，额外强调条件信息。

<figure class="cw-fig">
<div class="cw" data-widget="field" data-mode="geometry" data-t="0.35">需要 JavaScript 才能显示交互图。</div>
<figcaption>二维三类高斯混合，蓝色类有两个子模式。拖动白点看该位置的三个箭头；底色是 p_t(c|x)。箭头按同一个与 t 有关的系数缩放显示。从目标类内部往其他类走，s_c 和 s_u 的差越来越大：它等于 ∇log p_t(c|x)，在 p_t(c|x) 接近 0 的地方最长，而不是在交界处。在交界附近，w 稍大一点，CFG 箭头就会指向离开所有数据的方向。</figcaption>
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

<details class="derive"><summary>推导：这两个式子从哪来，以及为什么终点不对</summary>

**设定。** 生成过程是一条链 $c\to x_0\to x_t$：先有条件，再按 $p_0(x_0\mid c)$ 生成干净图像，再按 $p(x_t\mid x_0)$ 加噪。加噪核只看 $x_0$，不看 $c$。

**第 1 步：$p_t(c\mid x_t)$ 是后验平均。** 对 $x_0$ 做全概率展开，再用乘法公式：

$$
p_t(c\mid x_t)=\int p(c,x_0\mid x_t)\,dx_0=\int p(c\mid x_0,x_t)\,p(x_0\mid x_t)\,dx_0 .
$$

给定 $x_0$ 后，$x_t$ 不再提供关于 $c$ 的信息。用 Bayes 验证：$p(c\mid x_0,x_t)=\dfrac{p(x_t\mid x_0,c)\,p(c\mid x_0)}{p(x_t\mid x_0)}$，而加噪核不看 $c$，$p(x_t\mid x_0,c)=p(x_t\mid x_0)$，约掉后得 $p(c\mid x_0,x_t)=p_0(c\mid x_0)$。代回：

$$
p_t(c\mid x_t)=\int p_0(c\mid x_0)\,p(x_0\mid x_t)\,dx_0=\mathbb E\big[p_0(c\mid x_0)\mid x_t\big].
$$

**第 2 步：$q_0$ 加噪后的边缘。** 目标 $q_0(x_0)=p_0(x_0)\,p_0(c\mid x_0)^w/Z$。用同一个加噪核：

$$
q_t(x_t)=\int q_0(x_0)\,p(x_t\mid x_0)\,dx_0=\frac1Z\int p_0(c\mid x_0)^w\;p_0(x_0)\,p(x_t\mid x_0)\,dx_0 .
$$

由 Bayes，$p_0(x_0)\,p(x_t\mid x_0)=p(x_0,x_t)=p_t(x_t)\,p(x_0\mid x_t)$。代入，并把不含 $x_0$ 的 $p_t(x_t)$ 提到积分外：

$$
q_t(x_t)=\frac{p_t(x_t)}{Z}\int p_0(c\mid x_0)^w\,p(x_0\mid x_t)\,dx_0=\frac{p_t(x_t)}{Z}\,\mathbb E\big[p_0(c\mid x_0)^w\mid x_t\big].
$$

**第 3 步：CFG 在噪声水平 $t$ 用的密度。** 把第 1 步代入结论 1：$\tilde p_t(x_t)\propto p_t(x_t)\,p_t(c\mid x_t)^w=p_t(x_t)\big(\mathbb E[p_0(c\mid x_0)\mid x_t]\big)^w$。

**第 4 步：两者之比。** 记 $Y=p_0(c\mid x_0)$。给定 $x_t$ 时 $x_0$ 服从后验 $p(x_0\mid x_t)$，所以 $Y$ 是一个取值在 $[0,1]$ 的随机变量。第 2、3 步相除，$p_t(x_t)$ 约掉：

$$
\frac{q_t(x_t)}{\tilde p_t(x_t)}\;\propto\;\frac{\mathbb E[Y^w\mid x_t]}{\big(\mathbb E[Y\mid x_t]\big)^w}=:R_t(x_t).
$$

$w>1$ 时 $y\mapsto y^w$ 在 $[0,1]$ 上严格凸。Jensen 不等式给出 $R_t\ge1$，等号当且仅当 $Y$ 在后验下几乎处处是常数。后验落在某一类内部时 $Y$ 几乎不变，$R_t\approx1$；后验跨过类边界时 $Y$ 在 0 和 1 之间变化，$R_t>1$。$R_t$ 随 $x_t$ 变化，所以 $q_t$ 和 $\tilde p_t$ 不只差一个常数，两者的 score 相差 $\nabla\log R_t\neq0$。

**第 5 步：为什么终点不对。** 用一族密度 $r_t$ 的 score 驱动概率流 ODE，能在每个 $t$ 得到 $r_t$ 的前提是：这族 $r_t$ 满足前向加噪过程的 Fokker–Planck 方程，也就是说 $r_t$ 正好是 $r_0$ 加噪后的边缘。CFG 这一族在 $t=0$ 时后验是点质量，$R_0=1$，所以 $\tilde p_0=q_0$；可 $q_0$ 加噪后的边缘是 $q_t$，不是 $\tilde p_t$。$\{\tilde p_t\}$ 不满足这个前提，沿它的 score 积分得到的终点一般不是 $q_0$。

这个前提的来历：概率流 ODE $dx/dt=f-\tfrac12g^2\nabla\log r_t$ 下，粒子的密度 $\rho_t$ 满足连续性方程 $\partial_t\rho=-\nabla\cdot\big(\rho\,(f-\tfrac12g^2\nabla\log r_t)\big)$。代入 $\rho=r_t$，并用 $r_t\nabla\log r_t=\nabla r_t$，右边变成 $-\nabla\cdot(f\,r_t)+\tfrac12g^2\nabla^2 r_t$，正是前向 Fokker–Planck 方程的右边。所以 $\rho_t=r_t$ 对所有 $t$ 成立，当且仅当 $r_t$ 满足前向 Fokker–Planck 方程，也就是 $r_t$ 是 $r_0$ 加噪后的边缘。下面粒子图左右两边的差别就是这个。

</details>

一个是“先取 $w$ 次方再平均”，一个是“先平均再取 $w$ 次方”。$w>1$ 时 $y\mapsto y^w$ 是凸函数，由 Jensen 不等式前者总是不小于后者；只要后验 $p(x_0\mid x_t)$ 覆盖了分类器取值不同的区域，两者就不相等。

<details class="derive"><summary>一个极端情形：类别完全分开时</summary>

如果各类在 $t=0$ 时互不重叠，每张干净图像只属于一类，$p_0(c\mid x_0)$ 只取 0 和 1。

**第 1 步。** 0 和 1 的任意正次幂都等于自己，所以 $Y^w=Y$。

**第 2 步。** 代入上面推导的第 2 步：$q_t(x_t)\propto p_t(x_t)\,\mathbb E[Y\mid x_t]=p_t(x_t)\,p_t(c\mid x_t)$，后一个等号用了第 1 步。

**第 3 步。** 由 Bayes，$p_t(x_t)\,p_t(c\mid x_t)=p(c)\,p_t(x_t\mid c)$，所以

$$
q_t(x_t)\;\propto\;p_t(x_t\mid c).
$$

真正的 tilt 分布与 $w$ 无关，就是普通的条件分布。

**第 4 步。** CFG 用的是 $\tilde p_t\propto p_t(x_t)\,p_t(c\mid x_t)^w=p(c)\,p_t(x_t\mid c)\cdot p_t(c\mid x_t)^{w-1}$，比真正的目标多出一个因子 $p_t(c\mid x_t)^{w-1}$。

**第 5 步。** 这个因子在不同位置差别很大。在类 $c$ 内部 $p_t(c\mid x_t)\approx1$，因子约为 1；在两类交界处 $p_t(c\mid x_t)\approx0.5$，$w=4$ 时因子为 $0.5^3=0.125$。中等噪声下交界区域很宽，这片区域的密度被压到约八分之一，轨迹在早期就被推离另一类。

</details>

Chidambaram et al. (2024) 在一维两类的设定下严格证明了这一点。对 $\tfrac12\mathcal N(1,1)+\tfrac12\mathcal N(-1,1)$，guided 的概率流 ODE 以 $1-e^{-\Omega(w)}$ 的概率给出 $\tilde x\ge\sqrt w$；对紧支撑、互不相交的两类，样本集中在类支撑集**远离另一类的那条边界**附近。他们还证明，只要 score 估计有任何非零误差，足够大的 $w$ 都会把样本推出支撑集。（他们沿用 Ho & Salimans 的记号，tilt 的指数写作 $1+w$。）证明较长，见原文。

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

<details class="derive"><summary>推导：高斯混合下隐式分类器的梯度</summary>

**设定。** 玩具模型的干净数据是高斯混合 $p_0(x_0)=\sum_k\pi_k\,\mathcal N(x_0;m_k,\sigma^2I)$，每个分量 $k$ 属于一个类。加噪方式是 $x_t=(1-t)\,x_0+t\,\epsilon$，$\epsilon\sim\mathcal N(0,I)$，$t=1$ 为纯噪声。

**第 1 步，每个分量加噪后仍是高斯。** $x_0\sim\mathcal N(m_k,\sigma^2I)$ 乘以 $(1-t)$ 得 $\mathcal N\big((1-t)m_k,(1-t)^2\sigma^2I\big)$；再加上独立的 $t\epsilon\sim\mathcal N(0,t^2I)$，独立高斯相加时均值相加、方差相加：

$$
x_t\mid k\;\sim\;\mathcal N\big((1-t)\,m_k,\;s_t^2I\big),\qquad s_t^2=(1-t)^2\sigma^2+t^2 .
$$

**第 2 步，混合的 score 是各分量 score 的后验加权平均。** 记 $\mathcal N_k(x)$ 为第 1 步的密度。$\nabla\log p=\nabla p/p$，而 $\nabla\mathcal N_k=\mathcal N_k\,\nabla\log\mathcal N_k$，所以

$$
\begin{aligned}
\nabla_x\log p_t(x)&=\frac{\sum_k\pi_k\mathcal N_k(x)\,\nabla\log\mathcal N_k(x)}{\sum_j\pi_j\mathcal N_j(x)}=\sum_k r_k(x)\Big(-\frac{x-(1-t)m_k}{s_t^2}\Big),\\
r_k(x)&=\frac{\pi_k\mathcal N_k(x)}{\sum_j\pi_j\mathcal N_j(x)} .
\end{aligned}
$$

$r_k(x)$ 是"$x$ 来自分量 $k$"的后验概率。条件分布 $p_t(x\mid c)$ 是只含类 $c$ 分量的混合，同理 $s_c=\sum_{k\in c}r^c_k(x)\big(-\frac{x-(1-t)m_k}{s_t^2}\big)$，其中 $r^c_k$ 是只在类 $c$ 内部归一化的后验。

**第 3 步，相减。** 两组权重各自加起来都是 1，所以 $-x/s_t^2$ 这一项在两边相同，相减后抵消：

$$
s_c-s_u=\frac{1-t}{s_t^2}\Big(\sum_{k\in c}r^c_k(x)\,m_k-\sum_k r_k(x)\,m_k\Big).
$$

括号里是"只在类 $c$ 里看，$x$ 最像哪个中心"减去"不看类别，$x$ 最像哪个中心"。

**第 4 步，$t\to1$ 时箭头变短。** 前置系数 $\frac{1-t}{s_t^2}\to\frac{0}{1}=0$。

**第 5 步，$t\to1$ 时方向变得处处相同。** 展开后验的对数：

$$
\log\big(\pi_k\mathcal N_k(x)\big)=\log\pi_k-\frac{\|x\|^2}{2s_t^2}+\frac{(1-t)\,m_k^{\top}x}{s_t^2}-\frac{(1-t)^2\|m_k\|^2}{2s_t^2}+\text{常数}.
$$

$-\|x\|^2/2s_t^2$ 对所有 $k$ 相同，归一化时约掉；后两项都带 $(1-t)$ 因子，$t\to1$ 时趋于 0。所以 $r_k(x)\to\pi_k$，$r^c_k(x)\to\pi_k/\sum_{j\in c}\pi_j$，都不再依赖 $x$。括号趋于常向量 $\bar m_c-\bar m$（类 $c$ 的平均中心减去全体的平均中心），整个平面上指向同一个方向。

**第 6 步，分类器本身趋于先验。** $p_t(c\mid x)=\sum_{k\in c}r_k(x)\to\sum_{k\in c}\pi_k=p(c)$。图里三类各占 1/3。

</details>


这对应 Kynkäänniemi et al. (2024) 的观察：在高噪声段加 guidance 基本只是在压缩多样性。真实模型里还有第二个问题：$s_c-s_u$ 是两个网络输出的差，两者的估计误差只有在完全相关时才会在差值里抵消，一般情况下会被 $w$ 放大。上一节 Chidambaram et al. 的第三个定理说的就是这件事。

<details class="derive"><summary>推导：估计误差为什么被放大</summary>

设网络输出 $\hat s_c=s_c+e_c$，$\hat s_u=s_u+e_u$，$e_c,e_u$ 是估计误差。代入 CFG 并按"真值"和"误差"分组：

$$
\hat s_u+w(\hat s_c-\hat s_u)=\underbrace{s_u+w(s_c-s_u)}_{\text{理想的 CFG}}+\underbrace{w\,e_c+(1-w)\,e_u}_{\text{误差}} .
$$

若两个误差互不相关、方差都是 $\delta^2$，误差项的方差是 $w^2\delta^2+(1-w)^2\delta^2=\big(w^2+(w-1)^2\big)\delta^2$。$w=1$ 时为 $\delta^2$；$w=5$ 时为 $(25+16)\,\delta^2=41\,\delta^2$，标准差放大约 $\sqrt{41}\approx6.4$ 倍。即使两者完全相关（$e_c=e_u=e$），误差项也是 $we+(1-w)e=e$，不会因为相减而变小。

</details>


### 3.3 另一种解释：predictor–corrector

Bradley & Nakkiran (2024) 给出了一个不同的视角。他们先证明：同样的 CFG 公式，配 DDPM 采样器和配 DDIM 采样器得到的分布不同，而且两者都不是 $p(x\mid c)^{\gamma}p(x)^{1-\gamma}$。然后他们证明，在 SDE 极限下，DDPM 采样器上的 CFG 等价于

$$
\Delta\mathrm{CFG}_{\mathrm{DDPM}}(x,t,\gamma)=\Delta\mathrm{DDIM}(x,t)+\Delta\mathrm{LD}(x,t,\,2\gamma-1),
$$

即一个**不带 guidance** 的条件 DDIM 预测步，加上一步 Langevin 修正。修正步的目标是带噪分布 $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$，其中 $\gamma'=2\gamma-1$。按这个解释，$p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ 只是每一步在局部"拉一下"的方向，并不是全程的采样目标。这和 3.1 节的结论一致：tilt 只在单个噪声水平上有意义。注意这个等价只针对 DDPM 采样器。

<details class="derive"><summary>推导：SDE 极限下修正步的指数为什么是 2γ−1</summary>

这里只在 SDE 极限下做推导，严格证明见原文。原文的 $\gamma$ 就是本文的 $w$。记前向过程 $dx=f(x,t)\,dt+g(t)\,dW$，采样时时间倒着走，记 $d\tau=-dt>0$。

**第 1 步，两种采样器的连续极限。** 步长趋于 0 时，DDPM 采样器是反向 SDE，DDIM 采样器是概率流 ODE（$s$ 为所用的 score）：

$$
\text{DDPM:}\ \ dx=\big[-f+g^2s\big]\,d\tau+g\,d\bar W,\qquad\text{DDIM:}\ \ dx=\big[-f+\tfrac12g^2s\big]\,d\tau .
$$

**第 2 步，把反向 SDE 拆成两半。** 把 $g^2s$ 拆成两个 $\tfrac12g^2s$：

$$
dx=\underbrace{\big[-f+\tfrac12g^2s\big]\,d\tau}_{\text{ODE 步}}+\underbrace{\tfrac12g^2s\,d\tau+g\,d\bar W}_{\text{Langevin 步}} .
$$

第二半是步长 $\varepsilon=g^2d\tau$ 的 Langevin 动力学 $dx=\tfrac{\varepsilon}{2}\nabla\log\pi+\sqrt{\varepsilon}\,\xi$（$g\,d\bar W$ 的方差是 $g^2d\tau=\varepsilon$），它让 score 为 $s$ 的分布 $\pi$ 保持不变。

**第 3 步，DDPM 加 CFG。** 两半里都用 $s_\gamma=s_u+\gamma(s_c-s_u)$。把 ODE 半步拆成"不带 guidance 的条件 ODE"加一个余项：

$$
-f+\tfrac12g^2s_\gamma=\big(-f+\tfrac12g^2s_c\big)+\tfrac12g^2(\gamma-1)(s_c-s_u),
$$

因为 $s_\gamma-s_c=(s_u-s_c)+\gamma(s_c-s_u)=(\gamma-1)(s_c-s_u)$。

**第 4 步，余项并入 Langevin 半步。** 漂移相加：

$$
\tfrac12g^2\big[(\gamma-1)(s_c-s_u)+s_u+\gamma(s_c-s_u)\big]=\tfrac12g^2\big[s_u+(2\gamma-1)(s_c-s_u)\big].
$$

**第 5 步，合起来。** DDPM 上的 CFG $=$ 不带 guidance 的条件 DDIM 步 $+$ 以 $s_{\gamma'}=s_u+\gamma'(s_c-s_u)$ 为 score 的 Langevin 步，$\gamma'=2\gamma-1$。$s_{\gamma'}=\gamma's_c+(1-\gamma')s_u$ 是 $p_t(x\mid c)^{\gamma'}p_t(x)^{1-\gamma'}$ 的 score（取对数再求梯度，和第 1 节一样）。DDIM 上的 CFG 没有 Langevin 半步，guidance 全在 ODE 里，所以两个采样器得到的分布不同。

</details>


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

玩具模型里有一个值得注意的现象：只要在 $t>0.3$ 的某一段开着 guidance，近处子模式就会被丢掉（只在 $[0.3,0.6]$ 开，远近比例是 92 : 8；只在 $[0.6,1]$ 开是 97 : 3）。只关掉高噪声段（$[0.2,0.8]$）能把溢出降下来，却救不回多样性；把 guidance 限制在 $[0,0.3]$ 才能两者兼顾。区间该取在哪里，取决于数据在哪个噪声尺度上"做决定"，没有普适的数值。

BAGEL 的文生图默认 `cfg_interval=[0.4, 1.0]`，而它的 $t=1$ 是纯噪声，所以这个区间是在**高噪声段**开 guidance、最后 $t\le0.4$ 关掉。在高噪声端，这和 Kynkäänniemi 的建议正好相反；低噪声端关掉这一点倒是一致的。按默认的 50 步和 timestep shift 3 算，49 步里有 41 步开着 guidance。编辑任务的默认区间是 $[0,1]$，即全程开启。

<details class="derive"><summary>推导：49 步里为什么有 41 步开着 guidance</summary>

按 BAGEL 代码的写法：先取 50 个均匀点 $u_i=1-i/49$（$i=0,\dots,49$），再做 timestep shift $t_i=\dfrac{s\,u_i}{1+(s-1)\,u_i}$，$s=3$。最后一个点 $t=0$ 只作终点，实际走 49 步（$i=0,\dots,48$）。第 $i$ 步开 guidance 的条件是 $t_i>0.4$。

**第 1 步，把条件换回 $u$。** 分母 $1+2u>0$，两边乘过去不改变不等号方向：

$$
\frac{3u}{1+2u}>0.4\iff3u>0.4+0.8u\iff2.2u>0.4\iff u>0.1818 .
$$

**第 2 步，换成步数。** $1-i/49>0.1818\iff i<49\times0.8182=40.09$，即 $i=0,1,\dots,40$，共 41 步。

作为对照，没有 shift 时条件是 $u>0.4$，即 $i<29.4$，只有 30 步。shift 把更多步数挤到了高噪声端。

</details>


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

<details class="derive"><summary>推导：在 D 上做 CFG，以及投影公式</summary>

**第 1 步，在 $D$ 上做 CFG 和在 $\epsilon$ 上做是同一件事。** 设 $x=\alpha\,x_0+\sigma\,\epsilon$，去噪预测和噪声预测的关系是 $D=(x-\sigma\hat\epsilon)/\alpha$，对固定的 $x$ 是 $\hat\epsilon$ 的仿射函数。做系数和为 1 的组合时，$x/\alpha$ 的系数是 $(1-w)+w=1$，所以

$$
D_u+w(D_c-D_u)=\frac{x-\sigma\big[\hat\epsilon_u+w(\hat\epsilon_c-\hat\epsilon_u)\big]}{\alpha}.
$$

**第 2 步，以 $D_c$ 为起点改写。** 右边展开 $D_c+(w-1)(D_c-D_u)=D_c+wD_c-D_c-wD_u+D_u=D_u+w(D_c-D_u)$，所以 $\hat D=D_c+(w-1)\,\Delta D$。

**第 3 步，投影系数。** 要把 $\Delta D$ 写成 $a\,D_c+\Delta D_\perp$，并要求 $\langle\Delta D_\perp,D_c\rangle=0$。两边和 $D_c$ 做内积：$\langle\Delta D,D_c\rangle=a\,\langle D_c,D_c\rangle+0$，解得 $a=\langle\Delta D,D_c\rangle/\langle D_c,D_c\rangle$，就是 $\Delta D_\parallel$ 的系数。

**第 4 步，平行分量只改变幅度。** $\hat D=D_c+(w-1)(a\,D_c+\Delta D_\perp)=\big(1+(w-1)a\big)D_c+(w-1)\Delta D_\perp$。平行部分等于把 $D_c$ 整体乘一个数：方向不变，只改变整张图的像素幅度（对比度、饱和度）。改变 $D_c$ 方向、也就是图像内容的，只有正交部分。

</details>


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

$s^*$ 是使 $\|v_c-s\,v_u\|^2$ 最小的 $s$。展开得 $\|v_c\|^2-2s\langle v_c,v_u\rangle+s^2\|v_u\|^2$，是 $s$ 的二次函数，二次项系数 $\|v_u\|^2>0$，开口向上；令导数 $-2\langle v_c,v_u\rangle+2s\|v_u\|^2=0$ 即得 $s^*$。所以 $s^*v_u$ 就是 $v_c$ 在 $v_u$ 方向上的正交投影。

### 4.3 在哪个流形上加：CFG++

CFG++（Chung et al., 2025）认为，CFG 外推得到的 $\hat x_0$ 已经离开了数据流形，再用同一个外推的 $\hat\epsilon$ 加噪会离得更远。它的 DDIM 步是

$$
\hat\epsilon^{\lambda}=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u),\quad \hat x_0^{\lambda}=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon^{\lambda}}{\sqrt{\bar\alpha_t}},\quad x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u ,
$$

$\lambda\in[0,1]$。和标准 DDIM 唯一的区别是最后一项用 $\hat\epsilon_u$ 而不是 $\hat\epsilon^{\lambda}$。

把两者相减可以看出 $\lambda$ 为什么这么小却够用：CFG++ 每一步比“用 $\lambda$ 做插值的 DDIM”多走了 $-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$。这一项不随步长缩小，所以总的 guidance 强度会随步数累积。论文报告在 50 NFE 下 $\lambda=1$ 大致相当于 CFG 的 $\omega\approx12.5$；换一个步数，这个对应关系也会变。

<details class="derive"><summary>推导</summary>

**第 1 步，把标准 DDIM 写成 $x_t$ 和 $\hat\epsilon^\lambda$ 的组合。** 标准 DDIM 用 $\hat\epsilon^\lambda$ 重新加噪：$x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0^\lambda+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon^\lambda$。代入 $\hat x_0^\lambda$ 的定义并合并 $\hat\epsilon^\lambda$ 的两项：

$$
x_{t-1}^{\mathrm{DDIM}}=\frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}}\,x_t+b_t\,\hat\epsilon^{\lambda},\qquad b_t=\sqrt{1-\bar\alpha_{t-1}}-\frac{\sqrt{\bar\alpha_{t-1}}\,\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}} .
$$

**第 2 步，CFG++ 只换最后一项。**

$$
x_{t-1}^{\mathrm{CFG++}}=\frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}}\,x_t-\frac{\sqrt{\bar\alpha_{t-1}}\,\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}}\,\hat\epsilon^{\lambda}+\sqrt{1-\bar\alpha_{t-1}}\,\hat\epsilon_u .
$$

**第 3 步，相减。** 只剩最后一项的差：$x^{\mathrm{CFG++}}_{t-1}-x^{\mathrm{DDIM}}_{t-1}=\sqrt{1-\bar\alpha_{t-1}}\,(\hat\epsilon_u-\hat\epsilon^\lambda)=-\sqrt{1-\bar\alpha_{t-1}}\,\lambda(\hat\epsilon_c-\hat\epsilon_u)$，用了 $\hat\epsilon^\lambda-\hat\epsilon_u=\lambda(\hat\epsilon_c-\hat\epsilon_u)$。

**第 4 步，每一步 guidance 的系数。** 把 $\hat\epsilon^\lambda=\hat\epsilon_u+\lambda(\hat\epsilon_c-\hat\epsilon_u)$ 代入，看 $\lambda(\hat\epsilon_c-\hat\epsilon_u)$ 前的系数：

- 标准 DDIM：$b_t$。相邻两步靠得很近时 $\bar\alpha_{t-1}\to\bar\alpha_t$，$b_t$ 里两项趋于相等，$b_t\to0$，大小与步长同阶。
- CFG++：$-\sqrt{\bar\alpha_{t-1}}\sqrt{1-\bar\alpha_t}/\sqrt{\bar\alpha_t}\to-\sqrt{1-\bar\alpha_t}$，不随步长变小。

所以标准 DDIM 每步的 guidance 位移与步长成正比，走完全程的总量与步数无关；CFG++ 每步都有一份与步长无关的位移，只要 $\hat\epsilon_c-\hat\epsilon_u$ 不随之变小，步数越多累积越多。这就是 $\lambda$ 只需取在 $[0,1]$，而它和 CFG scale 的对应关系又依赖步数的原因。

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

<details class="derive"><summary>推导：autoguidance 和 negative prompt 对应的密度</summary>

**第 1 步，从 $D$ 换到 score。** Tweedie 公式：对 $x=x_0+\sigma n$，$n\sim\mathcal N(0,I)$，有 $D(x;\sigma)=\mathbb E[x_0\mid x]=x+\sigma^2\nabla_x\log p_\sigma(x)$。$D$ 是 score 的仿射函数，$x$ 的系数为 1。

**第 2 步，系数和为 1 的组合落到 score 上。** $D_0+w(D_1-D_0)$ 中 $x$ 的系数是 $(1-w)+w=1$，所以

$$
D_0+w(D_1-D_0)=x+\sigma^2\big[s_0+w(s_1-s_0)\big],
$$

$s_1,s_0$ 分别是好模型、差模型在同一个 $c$ 下的 score。

**第 3 步，写回密度。** 和第 1 节一样取对数再合并：

$$
s_0+w(s_1-s_0)=\nabla\log\Big[p_0\Big(\frac{p_1}{p_0}\Big)^{w}\Big]=\nabla\log\frac{p_1(x\mid c)^{w}}{p_0(x\mid c)^{w-1}} .
$$

**第 4 步，和 CFG 对比。** CFG 的比值 $p(x\mid c)/p(x)$ 可以用 Bayes 化成 $p(c\mid x)/p(c)$，放大的是对 $c$ 的匹配度。autoguidance 的比值 $p_1(x\mid c)/p_0(x\mid c)$ 分子分母条件相同，化不出 $p(c\mid x)$；它只在两个模型意见不同的地方起作用，也就是差模型出错的地方。

**第 5 步，negative prompt。** 把组合展开：$s_{c_{\mathrm{neg}}}+w(s_c-s_{c_{\mathrm{neg}}})=w\,s_c+(1-w)\,s_{c_{\mathrm{neg}}}=w\nabla\log p(x\mid c)-(w-1)\nabla\log p(x\mid c_{\mathrm{neg}})=\nabla\log\big[p(x\mid c)^w/p(x\mid c_{\mathrm{neg}})^{w-1}\big]$，所以它对应 $p(x\mid c)^w/p(x\mid c_{\mathrm{neg}})^{w-1}$。两个条件密度都用 Bayes 写开，$p(x)$ 的指数是 $w-(w-1)=1$：

$$
\frac{p(x\mid c)^{w}}{p(x\mid c_{\mathrm{neg}})^{w-1}}\;\propto\;p(x)\,\frac{p(c\mid x)^{w}}{p(c_{\mathrm{neg}}\mid x)^{w-1}},
$$

即放大与 $c$ 的匹配度，同时惩罚与 $c_{\mathrm{neg}}$ 的匹配度。

</details>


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

<details class="derive"><summary>推导：两个 scale 的加性形式对应的密度</summary>

**第 1 步，joint CFG 的拆分。** 链式法则 $p(T,I\mid x)=p(I\mid x)\,p(T\mid x,I)$，所以 $p(T,I\mid x)^w=p(I\mid x)^w\,p(T\mid x,I)^w$，两个因子共用一个 $w$。

**第 2 步，按分支整理 InstructPix2Pix 的系数。** 展开括号：

$$
\tilde e=(1-s_I)\,e(\varnothing,\varnothing)+(s_I-s_T)\,e(I,\varnothing)+s_T\,e(I,T).
$$

噪声预测与 score 成正比，$\hat\epsilon=-\sigma_t\,s$，所以组合噪声预测就是用同样的系数组合 score，也就是组合 log-density。

**第 3 步，每个分支用 Bayes 写开**（丢掉不含 $x$ 的常数）：$\log p(x)$；$\log p(x\mid I)=\log p(x)+\log p(I\mid x)$；$\log p(x\mid I,T)=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I)$，最后一个用了第 1 步的链式法则。

**第 4 步，合并系数。** $\log p(x)$：$(1-s_I)+(s_I-s_T)+s_T=1$；$\log p(I\mid x)$：$(s_I-s_T)+s_T=s_I$；$\log p(T\mid x,I)$：$s_T$。得到 $p(x)\,p(I\mid x)^{s_I}\,p(T\mid x,I)^{s_T}$。

</details>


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

**第 1 步，展开嵌套。** 把 $v'$ 代入 $v''$：

$$
v''=v_T+w_I\big(v_I+w_T(v_{TI}-v_I)-v_T\big)=(1-w_I)\,v_T+w_I\,v_I-w_Iw_T\,v_I+w_Iw_T\,v_{TI},
$$

合并 $v_I$ 的两项得 $w_I(1-w_T)\,v_I$。三个系数之和 $(1-w_I)+w_I(1-w_T)+w_Iw_T=1-w_I+w_I-w_Iw_T+w_Iw_T=1$。

**第 2 步，flow matching 的速度是 score 的仿射函数。** 设 $x_t=(1-t)x_0+t\epsilon$，速度 $v=\mathbb E[\epsilon-x_0\mid x_t]$。因为 $x_t\mid x_0\sim\mathcal N\big((1-t)x_0,t^2I\big)$，由 Tweedie 公式

$$
s=\nabla\log p_t(x)=\mathbb E\Big[-\frac{x-(1-t)x_0}{t^2}\;\Big|\;x\Big]\quad\Longrightarrow\quad\mathbb E[x_0\mid x]=\frac{x+t^2s}{1-t}.
$$

再由 $\epsilon=\big(x-(1-t)x_0\big)/t$ 得 $\mathbb E[\epsilon\mid x]=\big(x-(x+t^2s)\big)/t=-t\,s$。相减并通分：

$$
v=-t\,s-\frac{x+t^2s}{1-t}=\frac{-t(1-t)s-x-t^2s}{1-t}=-\frac{x+t\,s}{1-t},
$$

即 $a_t=-\frac{1}{1-t}$，$b_t=-\frac{t}{1-t}$。条件速度同理，只是 $s$ 换成对应的条件 score。

**第 3 步，系数和为 1 时，速度组合就是 score 组合。** $\sum_kc_kv_k=a_t\,x\sum_kc_k+b_t\sum_kc_ks_k=a_tx+b_t\sum_kc_ks_k$，正好是以 $\sum_kc_ks_k$ 为 score 的速度。

**第 4 步，score 组合就是 log-density 组合。** $\sum_kc_ks_k=\nabla\sum_kc_k\log p_k$，所以目标的 log-density 是 $(1-w_I)\log p(x\mid T)+w_I(1-w_T)\log p(x\mid I)+w_Iw_T\log p(x\mid T,I)$。

**第 5 步，Bayes 拆开**（丢掉与 $x$ 无关的常数，最后一行用了链式法则 $p(T,I\mid x)=p(I\mid x)\,p(T\mid x,I)$）：

$$
\begin{aligned}
\log p(x\mid T)&=\log p(x)+\log p(T\mid x),\\
\log p(x\mid I)&=\log p(x)+\log p(I\mid x),\\
\log p(x\mid T,I)&=\log p(x)+\log p(I\mid x)+\log p(T\mid x,I).
\end{aligned}
$$

**第 6 步，逐项合并。** $\log p(x)$ 的系数为 $(1-w_I)+w_I(1-w_T)+w_Iw_T=1$；$\log p(I\mid x)$ 出现在后两行，系数为 $w_I(1-w_T)+w_Iw_T=w_I$；$\log p(T\mid x,I)$ 只在最后一行，系数为 $w_Iw_T$；$\log p(T\mid x)$ 只在第一行，系数为 $1-w_I$。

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

<details class="derive"><summary>推导：文字的有效 scale 为什么约为 5.5</summary>

**第 1 步，嵌套展开**（5.2 节）：$v''=(1-w_I)\,v_T+w_I(1-w_T)\,v_I+w_Iw_T\,v_{TI}$。

**第 2 步，文生图里分支的含义。** 文生图没有输入图像，"只给文字"的 $v_T$ 和"两个都给"的 $v_{TI}$ 看到的上下文相同，所以 $v_T\approx v_{TI}$，下面按相等处理；"只给图像、不给文字"的 $v_I$ 实际上就是无条件分支。

**第 3 步，代入。** 把 $v_T$ 换成 $v_{TI}$ 并合并：$v''=w_I(1-w_T)\,v_I+\big(1-w_I+w_Iw_T\big)\,v_{TI}$。

**第 4 步，写成标准 CFG。** 设 $v''=v_I+k\,(v_{TI}-v_I)=(1-k)\,v_I+k\,v_{TI}$，对照 $v_{TI}$ 的系数得 $k=1-w_I+w_Iw_T=1+w_I(w_T-1)$。$v_I$ 的系数 $1-k=w_I-w_Iw_T=w_I(1-w_T)$，也吻合。

**第 5 步，代入数值。** $w_I=1.5$，$w_T=4$：$k=1+1.5\times3=5.5$。两个 scale 都大于 1，按 5.3 节的代码两层都会执行。

</details>


下面的计算器把两种形式放在一起，可以切换"按公式"和"按代码"。

<figure class="cw-fig">
<div class="cw" data-widget="multi">需要 JavaScript 才能显示交互图。</div>
<figcaption>同一组 scale 下两种形式的分支系数和等价目标密度。蓝色指数为正，红色为负。勾选"按 BAGEL 代码执行"后，把 w_T 拖到 1 以下，可以看到两层都不再执行。</figcaption>
</figure>

## 6. 不要 CFG

CFG 每一步要多算一到两次 forward，推理开销翻倍。另一条路线是把 guidance 的效果直接训练进模型。

### 6.1 Guidance distillation

Meng et al. (2023) 分两个阶段蒸馏。第一阶段，学生模型 $\hat x_{\eta}(z_t,w)$ 以 $w$ 为额外输入，回归教师的 guided 输出 $(1+w)\hat x_{c,\theta}-w\,\hat x_{\theta}$，$w$ 在 $[w_{\min},w_{\max}]$ 上均匀采样，学生从条件教师初始化。第二阶段再做渐进蒸馏，每轮把步数减半。

换成本文的记号，$(1+w)\hat x_c-w\,\hat x_u=\hat x_u+(1+w)(\hat x_c-\hat x_u)$，即 scale 为 $1+w$ 的 CFG。对给定输入，回归目标是确定的，平方损失的最优解就是目标本身，所以学生学到的正是这个组合。


### 6.2 Model-guidance

Tang et al. (2025) 不需要教师模型，直接改训练目标：

$$
\mathcal L_{\mathrm{MG}}=\big\|\epsilon_\theta(x_t,t,c)-\epsilon'\big\|^2,\qquad \epsilon'=\epsilon+w\cdot\mathrm{sg}\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big),
$$

其中 $\tilde\epsilon$ 是 EMA 模型，$\mathrm{sg}$ 是 stop-gradient。flow matching 版本把 $\epsilon$ 换成速度 $u$。训练时仍以一定比例丢掉条件，推理时只需一次 forward。ImageNet-256 上 FID 为 1.34。

<details class="derive"><summary>推导：model-guidance 的目标在学什么</summary>

**第 1 步，平方损失的最优解是条件期望。** 对固定的 $(x_t,t,c)$，使 $\mathbb E\|\epsilon_\theta-\epsilon'\|^2$ 最小的 $\epsilon_\theta$ 是 $\mathbb E[\epsilon'\mid x_t,c]$。

**第 2 步，stop-gradient 的项是常数。** $\mathrm{sg}(\cdot)$ 里的项只依赖 $(x_t,c)$ 和 EMA 参数，对这个期望是常数，可以直接提出来：

$$
\mathbb E[\epsilon'\mid x_t,c]=\mathbb E[\epsilon\mid x_t,c]+w\,\big(\tilde\epsilon_\theta(x_t,t,c)-\tilde\epsilon_\theta(x_t,t,\varnothing)\big).
$$

**第 3 步，理想情形。** $\mathbb E[\epsilon\mid x_t,c]=\epsilon_c$ 是普通条件模型学到的噪声预测（由 Tweedie，$\epsilon_c=-\sigma_t\nabla\log p_t(x_t\mid c)$）。如果差值项里放的是真正的条件、无条件预测 $\epsilon_c,\epsilon_u$，最优解就是 $\epsilon_c+w(\epsilon_c-\epsilon_u)=\epsilon_u+(1+w)(\epsilon_c-\epsilon_u)$，即本文记号下 scale 为 $1+w$ 的 CFG，对应 $p_t(x\mid c)\,p_t(c\mid x)^{w}$，这也是论文的出发点。

**第 4 步，实际情形。** 实际训练时差值项来自正在训练的模型的 EMA，而它的条件分支自己就在学带 guidance 的输出，所以这是一个自洽的迭代，最终的等效 scale 不一定恰好是 $1+w$。论文没有分析这个不动点，$w$ 是按 FID 选的（最好的约为 1.5）。

</details>


### 6.3 Guidance-free training

Chen et al. (2025) 引入伪温度 $\beta=1/(1+s)$，训练时 $\beta\sim U(0,1)$：

$$
\mathcal L=\big\|\beta\,\epsilon^{s}_\theta(x_t\mid c,\beta)+(1-\beta)\,\mathrm{sg}\big[\epsilon^{u}_\theta(x_t\mid\varnothing,1)\big]-\epsilon\big\|^2 .
$$

最优解恰好是 CFG 的组合：$\epsilon^{s*}=-\sigma_t\big[\tfrac1\beta\nabla\log p_t(x\mid c)-(\tfrac1\beta-1)\nabla\log p_t(x)\big]$。采样时一个以 $\beta$ 为条件的网络就够了，方法同样适用于自回归和 masked 模型。

<details class="derive"><summary>推导：guidance-free training 的最优解</summary>

**第 1 步，最优解满足的方程。** 固定 $(x_t,c,\beta)$。$\mathrm{sg}[\epsilon^u_\theta]$ 不参与求导，视为常数 $\epsilon_u$。平方损失的最优解是条件期望，所以最优的 $\epsilon^s$ 满足

$$
\beta\,\epsilon^{s}+(1-\beta)\,\epsilon_u=\mathbb E[\epsilon\mid x_t,c]=\epsilon_c .
$$

**第 2 步，解出 $\epsilon^{s*}$。** 移项再除以 $\beta$：$\epsilon^{s*}=\frac{1}{\beta}\epsilon_c-\frac{1-\beta}{\beta}\epsilon_u=\frac1\beta\epsilon_c-\big(\frac1\beta-1\big)\epsilon_u$。

**第 3 步，换成 score。** 由 Tweedie，$\epsilon_c=-\sigma_t\nabla\log p_t(x\mid c)$；$\epsilon^u_\theta(\cdot\mid\varnothing,1)$ 在丢掉条件的数据上训练，学到的是无条件预测 $\epsilon_u=-\sigma_t\nabla\log p_t(x)$。代入即得正文的式子。

**第 4 步，写成 CFG 的形式。** $\epsilon^{s*}=\epsilon_u+\frac1\beta(\epsilon_c-\epsilon_u)$，scale 为 $1/\beta=1+s$。$\beta$ 在 $(0,1)$ 内取值，对应的 scale 从 1 到无穷。

</details>


### 6.4 省掉的是算力，不是问题

这三种方法学到的目标，都是每个噪声水平上的 $p_t(x\mid c)\,p_t(c\mid x)^w$，或者等价的 CFG score 组合。

<details class="derive"><summary>推导：为什么第 3 节的偏差会被原样继承</summary>

**第 1 步。** 上面三种方法的最优解，在每个 $t$ 都等于某个 scale $W$ 下 CFG 的组合，也就是 $p_t(x)\,p_t(c\mid x)^{W}$ 的 score。

**第 2 步。** 采样用的 ODE 只由每个 $t$ 上的 score 决定。score 相同，ODE 就相同，从同一个噪声出发会到达同一个终点。

**第 3 步。** 所以即使网络完美学到了目标，复现的也是 CFG 的轨迹。3.1 节已经说明这族 $\tilde p_t$ 不是 $q_0$ 加噪后的边缘，终点不是 $q_0$。网络学得越准，这个偏差就复现得越准。

</details>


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
