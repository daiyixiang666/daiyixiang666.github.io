---
title: "从范数理解优化器"
description: "从向量范数与矩阵范数出发，推导 SGD、Adam 和 Muon 的更新规则。"
---

“沿最速下降方向走”听起来像是一条完整的指令，但它漏掉了一件事：一步的大小到底该怎么衡量？

这个问题在看任何具体优化器之前反而更容易看清。我们先从三种向量范数讲起，再把同样的思路推广到矩阵，最后用这些范数来选择参数更新。

## 1. 衡量向量的三种方式

设 $x=(x_1,\ldots,x_d)^\top\in\mathbb R^d$。范数（norm）为 $x$ 赋予一个非负的大小：它只在零向量处为零；当 $x$ 乘以 $c$ 时按 $|c|$ 缩放；并且满足三角不等式。不同的范数都能满足这三条性质，但衡量大小的方式各不相同。

最常见的一族范数是

$$
\|x\|_p=\left(\sum_{i=1}^{d}\lvert x_i\rvert^p\right)^{1/p},\qquad 1\leq p<\infty.
$$

本文只需要其中三种：

<div class="table-scroll" role="region" aria-label="向量范数" tabindex="0">

| 向量范数 | 定义 | 预算为一意味着什么 |
| :--- | :--- | :--- |
| $L_1$: $\|x\|_1$ | $\sum_i \lvert x_i\rvert$ | 所有分量的绝对值共享总量为一的预算。 |
| $L_2$: $\|x\|_2$ | $\sqrt{\sum_i x_i^2}$ | 各坐标的平方和不超过一。 |
| $L_\infty$: $\|x\|_\infty$ | $\max_i \lvert x_i\rvert$ | 每个坐标各自拥有为一的上界。 |

</div>

对同一个向量 $x=(3,4)^\top$，

$$
\|x\|_1=7,\qquad \|x\|_2=5,\qquad \|x\|_\infty=4.
$$

这几个数并不互相矛盾，它们回答的是关于同一个向量的不同问题。本文中，$L_p$ 和 $\ell_p$ 都指这些有限维向量范数。

### 画出允许的步

范数的**单位球**（unit ball）是集合 $B_p=\{x:\|x\|_p\leq1\}$。这里的“球”包含其内部，形状也不必是圆的。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/vector-balls-mobile.svg" /><img src="/figures/vector-balls.svg" alt="L1 单位球是菱形，L2 单位球是圆盘，L-infinity 单位球是正方形，三者画在相同的坐标尺度上。" width="1200" height="440" /></picture>
<figcaption>图 1. “单位大小向量”的三种定义。所有子图的坐标轴尺度相同。</figcaption>
</figure>

在 $L_1$ 预算下，某个坐标花得越多，留给其他坐标的就越少。在 $L_2$ 预算下，各坐标同样相互竞争，只不过是通过平方来竞争。在 $L_\infty$ 预算下，每个坐标都可以独立地达到自己的上界。

例如，$(1,1)$ 落在 $L_\infty$ 单位球内，但它的 $L_2$ 范数是 $\sqrt2$，$L_1$ 范数是 $2$。在不同范数下给两种方法相同的半径一，**并不**等于给了它们相同的欧氏移动预算。

## 2. 矩阵有两种衡量方式

现在设 $A\in\mathbb R^{m\times n}$。我们可以把它看作 $mn$ 个元素的集合，也可以把它看作一个线性映射，将输入 $x\in\mathbb R^n$ 映射为输出 $Ax\in\mathbb R^m$。

第一种视角自然引出 **Frobenius 范数**：

$$
\|A\|_F=\sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n}a_{ij}^2}
=\|\operatorname{vec}(A)\|_2.
$$

这里 $\operatorname{vec}(A)$ 只是把所有元素堆成一个向量，堆叠顺序不影响这个范数。Frobenius 范数就是这个向量的欧氏长度。

第二种视角关心的是矩阵最多能把输入放大多少。为输入和输出选定一种向量范数之后，就可以定义**诱导矩阵范数**（induced matrix norm）：

$$
\|A\|_{p\to p}
:=\sup_{x\ne0}\frac{\|Ax\|_p}{\|x\|_p}
=\sup_{\|x\|_p\leq1}\|Ax\|_p.
$$

它表示在单位输入预算下，输出所能达到的最大大小。即使输入和输出的维度不同，二者使用的也是同一类向量范数。下表中，$\|A\|_p$ 是 $\|A\|_{p\to p}$ 的简写。

<div class="table-scroll" role="region" aria-label="矩阵范数" tabindex="0">

| 矩阵范数 | 公式 | 衡量的是什么 |
| :--- | :--- | :--- |
| 诱导 $L_1$: $\|A\|_1$ | $\max_j\sum_i\lvert a_{ij}\rvert$ | 各列绝对值之和的最大值。 |
| 诱导 $L_2$: $\|A\|_2$ | $\sigma_{\max}(A)$ | 对欧氏输入长度的最大放大倍数，也称为**谱范数**（spectral norm）。 |
| 诱导 $L_\infty$: $\|A\|_\infty$ | $\max_i\sum_j\lvert a_{ij}\rvert$ | 各行绝对值之和的最大值。 |
| Frobenius: $\|A\|_F$ | $\sqrt{\sum_{i,j}a_{ij}^2}$ | 把所有元素合在一起的欧氏长度。 |

</div>

同样的下标，作用在向量上和作用在矩阵上含义不同。特别地，

$$
\boxed{\|A\|_2\ne\sqrt{\sum_{i,j}a_{ij}^2}\quad\text{in general}.}
$$

右边的表达式其实是 $\|A\|_F$。同理，逐元素求和 $\sum_{i,j}\lvert a_{ij}\rvert$ 是逐元素的 $L_1$ 范数，但它**不是**这里所说的诱导矩阵 $L_1$ 范数。

### 为什么 1 范数看列，无穷范数看行？

记 $a_{:j}$ 为第 $j$ 列。对任意输入 $x$，

$$
\|Ax\|_1
=\left\|\sum_jx_ja_{:j}\right\|_1
\leq\sum_j|x_j|\,\|a_{:j}\|_1
\leq\left(\max_j\sum_i\lvert a_{ij}\rvert\right)\|x\|_1.
$$

取 $x=e_j$，即选中绝对值和最大那一列的坐标向量，就能取到这个上界。因此最大列和恰好就是诱导 $L_1$ 范数。

对于 $L_\infty$，每个输入坐标都满足 $|x_j|\leq1$。于是

$$
|(Ax)_i|\leq\sum_j\lvert a_{ij}\rvert.
$$

选出绝对值和最大的一行 $i_*$，令 $x_j=\operatorname{sign}(a_{i_*j})$。这样各项贡献同号相加，恰好取到上界；零矩阵的情形是平凡的。由此得到的就是最大行绝对值和。

## 3. 矩阵 L2 范数与 Frobenius 范数

当矩阵作用在一个圆上时，二者的区别就一目了然。考虑

$$
A=\begin{pmatrix}1&2\\0&2\end{pmatrix}.
$$

当欧氏单位输入沿圆周移动时，$Ax$ 描出一个椭圆。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-map-mobile.svg" /><img src="/figures/matrix-map.svg" alt="对于两行分别为 (1,2) 和 (0,2) 的矩阵 A，输入单位圆被映射为一个椭圆。蓝色的单位输入方向被映射到椭圆最长的半轴，长度约为 2.921。" width="1100" height="490" loading="lazy" /></picture>
<figcaption>图 2. 蓝色箭头表示一个被放大最多的单位输入及其输出。灰色输出箭头是另一条主半轴；虚线圆的半径为一。</figcaption>
</figure>

椭圆的各半轴长度就是 $A$ 的**奇异值**（singular values）。要理解这一点，写出奇异值分解 $A=U\Sigma V^\top$。正交因子 $U$ 和 $V$ 保持欧氏长度不变，$\Sigma$ 则按奇异值拉伸各个正交方向。因此，可能的最大拉伸就是

$$
\|A\|_2=\sigma_1.
$$

Frobenius 范数则把所有奇异值都综合在一起：

$$
\|A\|_F^2
=\operatorname{tr}(A^\top A)
=\sum_k\sigma_k^2.
$$

迹是对角元素之和。这里 $\operatorname{tr}(A^\top A)$ 把每一列的长度平方加起来，恰好等于所有元素的平方和。

所以，谱范数只保留**最长**的半轴；Frobenius 范数取的是各半轴长度**平方和**的平方根。对于秩为 $r$ 的非零矩阵，

$$
\|A\|_2\leq\|A\|_F\leq\sqrt r\,\|A\|_2.
$$

这两个不等式直接来自 $\sigma_1^2\leq\sum_k\sigma_k^2\leq r\sigma_1^2$。这里的秩指非零奇异值的个数。

### 在矩阵切片上比较二者的单位球

一个 $2\times2$ 矩阵位于由其元素构成的四维空间中。把它限制为 $A=\operatorname{diag}(a,b)$，就能画出一个二维切片：

$$
\|A\|_2=\max(|a|,|b|),\qquad
\|A\|_F=\sqrt{a^2+b^2}.
$$

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-balls-mobile.svg" /><img src="/figures/matrix-balls.svg" alt="在对角矩阵切片 diag(a,b) 上，谱范数单位球是正方形，Frobenius 单位球是圆盘。位于 (1,1) 的单位矩阵属于正方形，但落在圆盘之外。" width="1000" height="460" loading="lazy" /></picture>
<figcaption>图 3. 矩阵空间的一个切片，而非完整的矩阵单位球。标记点是单位矩阵：谱范数为一，Frobenius 范数为根号二。</figcaption>
</figure>

单位矩阵保持每个输入的欧氏长度不变，所以它的诱导 $L_2$ 范数为一；但它有两个值为一的元素，所以 Frobenius 范数是 $\sqrt2$。更一般地，$\|I_n\|_2=1$，而 $\|I_n\|_F=\sqrt n$。

## 4. 把数值放在一起比较

回到同一个矩阵 $A=\left(\begin{smallmatrix}1&2\\0&2\end{smallmatrix}\right)$。它各列的绝对值和为 $1$ 和 $4$，各行的绝对值和为 $3$ 和 $2$。此外，

$$
A^\top A=\begin{pmatrix}1&2\\2&8\end{pmatrix},
\qquad
\lambda_{\max}(A^\top A)=\frac{9+\sqrt{65}}{2}.
$$

$A^\top A$ 的最大特征值是最大奇异值的平方。由此可以得到一个具体的对比：

<div class="table-scroll" role="region" aria-label="矩阵范数数值对比" tabindex="0">

| 量 | 对这个 $A$ 的取值 |
| :--- | :--- |
| 诱导矩阵 $L_1$ | $4$ |
| 诱导矩阵 $L_2$ | $\sqrt{(9+\sqrt{65})/2}\approx2.921$ |
| 诱导矩阵 $L_\infty$ | $3$ |
| Frobenius | $\sqrt{1^2+2^2+0^2+2^2}=3$ |
| 逐元素 $L_1$ | $1+2+0+2=5$ |

</div>

在这个例子里，Frobenius 范数与诱导 $L_\infty$ 范数相等纯属巧合，二者的定义并不相同。

在 NumPy 中，需要明确指定你要的是哪个范数：

```python
import numpy as np

x = np.array([3., 4.])
A = np.array([[1., 2.], [0., 2.]])

np.linalg.norm(x, ord=1)       # 7.0
np.linalg.norm(x, ord=2)       # 5.0
np.linalg.norm(x, ord=np.inf)  # 4.0

np.linalg.norm(A, ord=1)       # 4.0: largest column sum
np.linalg.norm(A, ord=2)       # 2.920809626...: spectral
np.linalg.norm(A, ord=np.inf)  # 3.0: largest row sum
np.linalg.norm(A, ord="fro")   # 3.0: Frobenius
np.linalg.norm(A.ravel(), 2)   # 3.0: vectorized L2
```

对于二维数组，`np.linalg.norm(A)` 默认计算的是 Frobenius 范数，而不是谱范数；对于一维数组，默认是向量 $L_2$ 范数。也就是说，除了 `ord` 之外，数组的形状同样会影响结果。完整约定参见 [NumPy norm 文档](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html)。

## 5. 用范数来选择更新

设 $w\in\mathbb R^d$ 为当前参数，$\Delta$ 为候选增量，$g=\nabla\mathcal L(w)$ 为可微损失的梯度（gradient）。当增量较小时，

$$
\mathcal L(w+\Delta)-\mathcal L(w)
\approx g^\top\Delta.
$$

梯度预测的是一步更新的一阶效应，但它本身并不规定移动预算。如果不加任何限制地最小化这个线性表达式，那么当 $g\ne0$ 时，取 $\Delta=-t g$ 并让 $t$ 增大，它就会趋于 $-\infty$。但这并不意味着真实的损失会一直下降。

引入移动预算后，这个局部优化问题才是良定义的。施加预算的一种方式是选定一个范数和半径 $r>0$：

$$
\Delta^\star\in\underset{\|\Delta\|_p\leq r}{\operatorname{argmin}}\;g^\top\Delta.
$$

固定 $g$，只改变范数，最优步就会随之改变：

<div class="table-scroll" role="region" aria-label="最优向量增量" tabindex="0">

| 步长约束 | 一个最优增量（$g\ne0$ 时） | 最优一阶变化 |
| :--- | :--- | :--- |
| $\|\Delta\|_1\leq r$ | $-r\,\operatorname{sign}(g_k)e_k$, $k\in\arg\max_i\lvert g_i\rvert$ | $-r\|g\|_\infty$ |
| $\|\Delta\|_2\leq r$ | $-r\,g/\|g\|_2$ | $-r\|g\|_2$ |
| $\|\Delta\|_\infty\leq r$ | $-r\,\operatorname{sign}(g)$ | $-r\|g\|_1$ |

</div>

这里 $e_k$ 是第 $k$ 个坐标为一、其余坐标为零的向量。符号函数逐坐标作用，并约定 $\operatorname{sign}(0)=0$。若 $g=0$，所有可行步的一阶变化都是零，直接取零步即可。

### L1：把预算全部花在绝对值最大的坐标上

对任意可行步，

$$
g^\top\Delta\geq-\sum_i\lvert g_i\rvert|\Delta_i|
\geq-\|g\|_\infty\sum_i|\Delta_i|
\geq-r\|g\|_\infty.
$$

把全部预算花在 $\lvert g_i\rvert$ 最大的某个坐标上，并沿其符号的反方向移动，就能取到这个下界。如果有多个坐标并列最大，最优解不一定唯一：预算可以按相应的符号分配到这些坐标上。这个约束允许稀疏的最优步，但并不在所有情况下都强制得到唯一的稀疏解。

### L2：与负梯度方向对齐

由 Cauchy–Schwarz 不等式，

$$
g^\top\Delta\geq-\|g\|_2\|\Delta\|_2\geq-r\|g\|_2.
$$

步 $\Delta=-rg/\|g\|_2$ 恰好取到这个下界。这就是归一化的负梯度步：方向由 $g$ 决定，长度由 $r$ 决定。

### L-infinity：让每个坐标都顶到上界

约束 $|\Delta_i|\leq r$ 彼此独立。若 $g_i>0$，取 $\Delta_i=-r$；若 $g_i<0$，取 $\Delta_i=r$。因此，一个最优解是 $-r\operatorname{sign}(g)$，对应的目标值为 $-r\sum_i\lvert g_i\rvert$。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/steepest-steps-mobile.svg" /><img src="/figures/steepest-steps.svg" alt="对于梯度 (3,4) 和半径一，L1 下的最优步为 (0,-1)，L2 下为 (-0.6,-0.8)，L-infinity 下为 (-1,-1)。一组平行的等值线分别在这些点处与三个单位球相切。" width="1200" height="460" loading="lazy" /></picture>
<figcaption>图 4. 同一个梯度，不同的允许步。灰线是 3Δ₁ + 4Δ₂ 的等值线；每条彩色虚线经过对应约束下的最优点。</figcaption>
</figure>

对于 $g=(3,4)^\top$ 和 $r=1$，最优线性变化分别是 $-4$、$-5$ 和 $-7$。这些数字并不是在相同移动预算下对三种方法的排名：三个单位球所包含的步本来就不一样。

最后一列中的范数称为**对偶范数**（dual norms）。它们衡量的是梯度的线性效应在单位球上最大能有多大。这正是 $L_1$ 与 $L_\infty$ 互为对偶、而 $L_2$ 与自身对偶的原因。这些都是局部线性问题，与 [Boyd and Vandenberghe, §9.4](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) 中对最速下降（steepest descent）的处理一致。

## 6. 先把下降问题定义清楚

训练的目标是在参数 $\Theta$ 上最小化损失 $\mathcal L(\Theta)$。在当前参数 $\Theta_{t-1}$ 处，我们选择一个增量 $\Delta$，并令 $\Theta_t=\Theta_{t-1}+\Delta$。

对于可微损失，当前梯度 $G_t=\nabla\mathcal L(\Theta_{t-1})$ 给出局部模型

$$
\mathcal L(\Theta_{t-1}+\Delta)
\approx\mathcal L(\Theta_{t-1})+\langle G_t,\Delta\rangle.
$$

这里的配对对向量而言是点积，对矩阵而言是 Frobenius 内积。由于第一项与 $\Delta$ 无关，局部下降问题就是：在控制移动大小的同时，让 $\langle G_t,\Delta\rangle$ 尽可能小。

### 用移动规则把问题补完整

设 $\rho_t(\Delta)$ 是我们为增量选定的范数。补全这个局部问题有两种方式：

$$
\boxed{\min_{\rho_t(\Delta)\leq r_t}\langle G_t,\Delta\rangle}
$$

以及

$$
\boxed{\min_\Delta\left\{\langle G_t,\Delta\rangle
+\frac{1}{2\eta_t}\rho_t(\Delta)^2\right\}},
\qquad \eta_t>0.
$$

第一种施加硬半径 $r_t$；第二种则让大幅移动的代价越来越高。两者给出的步长不一定相同。范数的选择决定了几何结构，而半径或惩罚系数决定了如何在这一几何下确定步长。

我们也可以用历史梯度估计来代替当前梯度。把选定的线性信号记作 $S_t$，就得到一个通用模板：

$$
\min_\Delta\bigl\{\langle S_t,\Delta\rangle
+\text{movement cost or constraint}\bigr\}.
$$

为了比较不同的几何，我们先**固定 $S_t$，只改变范数**。解出这些局部问题之后，再去规定优化器如何构造 $S_t$ 以及它的移动规则。单凭一个范数并不能确定一个完整的优化器。

## 7. 改变范数，比较得到的步

下面三种选择回答的是同一个问题：给定一个线性信号，在允许的移动范围内，哪个增量能带来最大的预测改进？

### 选择 1：欧氏或 Frobenius 移动

对于向量信号 $s$，取 $\rho(\Delta)=\|\Delta\|_2$。在硬半径约束下，第 5 节已经给出 $s\ne0$ 时的归一化步 $-rs/\|s\|_2$。若改用平方移动代价，则需要求解

$$
\Delta^\star
=\underset{\Delta}{\operatorname{argmin}}\left\{
 s^\top\Delta+\frac{1}{2\eta}\|\Delta\|_2^2
\right\}.
$$

求导得 $s+\Delta/\eta=0$，因此

$$
\boxed{\Delta^\star=-\eta s.}
$$

每个坐标都付出相同的平方移动代价。对于矩阵信号 $S$，对应的范数是 Frobenius 范数：

$$
\underset{\Delta}{\operatorname{argmin}}\left\{
\langle S,\Delta\rangle_F+\frac{1}{2\eta}\|\Delta\|_F^2\right\}
=-\eta S.
$$

这正是把所有参数元素视为一个欧氏向量时得到的几何。硬半径版本的步长范数固定为 $r$；惩罚版本的步长范数为 $\eta\|s\|_2$，矩阵情形下为 $\eta\|S\|_F$。两者方向一致，但长度遵循不同的规则。

### 选择 2：坐标加权的 L2 范数

现在改变移动范数。设 $D_t$ 是一个正对角矩阵，在局部最小化过程中保持不变，定义

$$
\rho_t(\Delta)=\|\Delta\|_{D_t}
:=\sqrt{\Delta^\top D_t\Delta}.
$$

欧氏球于是变成了椭球。$D_t$ 的某个对角元越大，在对应坐标上移动的代价就越高。保持同样形式的线性目标和二次惩罚：

$$
\Delta_t
=\underset{\Delta}{\operatorname{argmin}}\left\{
 s_t^\top\Delta+\frac{1}{2\eta_t}\Delta^\top D_t\Delta\right\}.
$$

其导数为 $s_t+D_t\Delta/\eta_t$，因此

$$
\boxed{\Delta_t=-\eta_tD_t^{-1}s_t.}
$$

我们还没有说 $D_t$ 或 $s_t$ 应该如何选取。这个结果只说明：给定一个正对角的移动代价和一个线性信号，会得到怎样的更新。

取 $s_t=(3,4)^\top$、$D_t=\operatorname{diag}(9,4)$、$\eta_t=0.1$，

$$
\Delta_t=-0.1\begin{pmatrix}3/9\\4/4\end{pmatrix}
=\begin{pmatrix}-1/30\\-0.1\end{pmatrix}.
$$

在相同的信号和惩罚系数下，欧氏选择会给出 $(-0.3,-0.4)^\top$。改变范数，既改变了方向，也改变了分配到每个坐标上的量。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/adam-geometry-mobile.svg" /><img src="/figures/adam-geometry.svg" alt="对于固定的线性信号 (3,4)，欧氏单位球是圆，D 取 diag(9,4) 时的加权单位球是椭圆。两者的最优箭头指向不同方向。" width="1080" height="480" loading="lazy" /></picture>
<figcaption>图 5. 同一个线性信号，不同的移动范数。箭头是线性目标在各自单位球上的最小化点。这些球用于展示代价的等值线；上文的惩罚式更新并不施加固定的单位半径。</figcaption>
</figure>

### 选择 3：矩阵谱范数

矩阵也可以通过它对输入的作用来衡量。对于线性层 $y=Wx$，固定 $x$ 可得

$$
\Delta y=(\Delta W)x,\qquad
\|\Delta y\|_2\leq\|\Delta W\|_2\|x\|_2.
$$

这提示了另一种移动规则：用 $\rho(\Delta W)=\|\Delta W\|_2$ 限制单位输入下的最大输出变化。为了单独考察它的效果，固定矩阵信号 $G$，比较两个硬半径问题：

$$
\begin{array}{ll}
\displaystyle\min_{\|\Delta W\|_F\leq r}\langle G,\Delta W\rangle_F
&\displaystyle\Longrightarrow\quad\Delta W^\star=-r\frac{G}{\|G\|_F},\\[1em]
\displaystyle\min_{\|\Delta W\|_2\leq r}\langle G,\Delta W\rangle_F
&\displaystyle\Longrightarrow\quad\Delta W^\star=-rUV^\top.
\end{array}
$$

这里 $G\ne0$，$G=U\Sigma V^\top$ 是只保留非零奇异值的紧凑 SVD。第一个结果就是把向量 $L_2$ 的论证应用到所有元素上。对于第二个结果，写出 $G=\sum_{i=1}^{q}\sigma_i u_iv_i^\top$，其中 $q=\operatorname{rank}(G)$。

在谱范数约束下，每个 $v_i$ 和 $u_i$ 都是欧氏单位长度，因此 $u_i^\top\Delta Wv_i\geq-r$。于是

$$
\langle G,\Delta W\rangle_F
=\sum_i\sigma_i u_i^\top\Delta Wv_i
\geq-r\sum_i\sigma_i.
$$

取 $\Delta W=-rUV^\top$，它的谱范数为 $r$，并把每个 $v_i$ 映射到 $-ru_i$。它取到了这个下界，从而证明了上面的最优解。最优线性值为 $-r\|G\|_*$，其中 $\|G\|_*:=\sum_i\sigma_i$ 是核范数（nuclear norm），在 Frobenius 配对下与谱范数互为对偶。若 $G=0$，取零即可；对于秩亏的 $G$，最优解不一定唯一。

这个更新保留了奇异方向，但把每个非零奇异值都替换成相同的大小 $r$。相比之下，Frobenius 解把所有原始奇异值按同一个因子缩放，保留了它们之间的相对大小。

取 $G=\operatorname{diag}(3,1)$，半径为一，

$$
\Delta W_F=-\frac{\operatorname{diag}(3,1)}{\sqrt{10}},
\qquad
\Delta W_2=-I_2.
$$

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-steps-mobile.svg" /><img src="/figures/matrix-steps.svg" alt="在对角更新切片 diag(a,b) 上，梯度 diag(3,1) 给出的 Frobenius 最优解是 (-3,-1) 除以根号十，谱范数最优解是 (-1,-1)。" width="1080" height="480" loading="lazy" /></picture>
<figcaption>图 6. 同一个矩阵信号和半径，不同的范数。在对角切片 ΔW = diag(a,b) 上，Frobenius 预算让各元素共享同一个平方和预算，而谱范数预算允许每个奇异方向各自变化一个单位。两者的欧氏移动预算并不相同。</figcaption>
</figure>

两个问题中的内积始终没有变：

$$
\langle G,\Delta W\rangle_F
=\sum_{i,j}G_{ij}(\Delta W)_{ij}
=\operatorname{tr}(G^\top\Delta W).
$$

它描述的是对损失的一阶影响；范数则规定了我们在哪些移动之间做比较。使用 Frobenius 内积，并不意味着必须使用 Frobenius 移动预算。

## 8. 从这些范数选择到 SGD、Adam 和 Muon

现在我们已经从三种移动几何推导出了三条更新规则。要对应到真实的优化器，还需要指定它们的线性信号、范数或状态如何选取，以及步长如何确定。

### 欧氏代价 + 随机梯度：SGD

<div class="section-alias" id="6-sgd-a-squared-euclidean-movement-cost"></div>

在第 $t$ 步，取 $s_t=g_t=\nabla\mathcal L_t(w_{t-1})$，即当前小批量（minibatch）损失的梯度。使用选择 1 中的平方欧氏移动代价：

$$
\Delta_t=-\eta_tg_t,\qquad
w_t=w_{t-1}+\Delta_t.
$$

这就是**不带动量和权重衰减的 SGD**。对于矩阵参数，使用 Frobenius 范数，得到 $\Delta W_t=-\eta_tG_t$。“随机”说的是梯度如何估计；欧氏或 Frobenius 代价解释的则是这个估计如何变成一个增量。

### 加权 L2 代价 + 历史统计量：Adam

<div class="section-alias" id="7-adam-a-changing-coordinate-weighted-l2-geometry"></div>

选择 2 对任意固定的正对角矩阵 $D_t$ 给出了 $\Delta_t=-\eta_tD_t^{-1}s_t$。Adam 则根据梯度历史，对 $s_t$ 和 $D_t$ 都做了特定的选择。

从 $m_0=v_0=0$ 开始，定义

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2},
\end{aligned}
\qquad 0\leq\beta_1,\beta_2<1.
$$

第一个平均是带符号的；第二个使用逐元素平方，记录的是二阶原点矩，而不是方差。再对零初始化导致的权重之和不足进行校正：

$$
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
$$

接下来选择线性信号和移动度量：

$$
\begin{aligned}
s_t&=\widehat m_t,\\
D_t&=\operatorname{diag}\left(\sqrt{\widehat v_{t,1}}+\varepsilon,\ldots,
\sqrt{\widehat v_{t,d}}+\varepsilon\right),\qquad\varepsilon>0.
\end{aligned}
$$

把它们代入选择 2 中的加权范数解，逐坐标写出来就是

$$
\boxed{\Delta_{t,i}=-\eta_t
\frac{\widehat m_{t,i}}{\sqrt{\widehat v_{t,i}}+\varepsilon}.}
$$

这就还原出了不带权重衰减的 Adam；其中的历史统计量正是 [Kingma and Ba, Algorithm 1](https://arxiv.org/abs/1412.6980) 中的标准选择。只要在局部最小化过程中固定这些统计量，这个范数解释就是精确的。但这并不意味着 $D_t$ 是损失的 Hessian，也不意味着 Adam 在整个训练过程中使用一个固定的范数。

Adam 也不只是第 5 节中的 $L_\infty$ 符号规则。当每个非零梯度相对于 $\varepsilon$ 都足够大时，它的第一次更新近似呈符号形状；但此后，它的分子和分母汇总的都是历史信息。带符号的平均甚至可能指向与当前梯度相反的方向。

### 谱范数预算 + 矩阵动量：Muon 的核心

<div class="section-alias" id="8-muon-from-a-spectral-budget-to-a-matrix-update"></div>

对于紧凑 SVD 为 $U\Sigma V^\top$ 的固定矩阵信号，选择 3 给出了 $-rUV^\top$。把这一操作应用到矩阵动量信号上：

$$
B_t=\mu B_{t-1}+(1-\mu)G_t,\qquad
B_0=0,\quad0\leq\mu<1.
$$

若 $B_t=U_t\Sigma_tV_t^\top$，理想的谱范数预算解为

$$
\boxed{\Delta W_t=-r_tU_tV_t^\top.}
$$

这就是它与 Muon 之间的几何联系：保留动量矩阵的奇异方向，同时在施加步长缩放之前，把它的非零奇异值全部替换为一。这是一个矩阵运算，而不是逐元素取符号。

实际的 Muon 用几步 Newton–Schulz 迭代，在基于动量的更新上近似这一操作；参见 [Keller Jordan 的原始介绍](https://kellerjordan.github.io/posts/muon/)。一个示意性的动量版本是

$$
W_t=(1-\eta_t\lambda)W_{t-1}
-\eta_t s_{m,n}\operatorname{Ortho}(B_t).
$$

这里 $\lambda\geq0$ 是解耦权重衰减（decoupled weight decay），$s_{m,n}$ 是依赖于具体实现的形状缩放因子，理想情况下 $\operatorname{Ortho}(B_t)=U_tV_t^\top$。在这一理想化设定下，对于正的形状缩放因子，移动半径为 $r_t=\eta_t s_{m,n}$。有限步的数值迭代不一定能精确得到 SVD 的这个乘积。

有些实现会用 Nesterov 式的组合来代替 $B_t$。动量、形状缩放、权重衰减和数值近似，都是范数论证之外的额外选择。谱范数问题解释的是核心方向，并不能唯一确定每一种 Muon 实现。另外，对更新做正交化，并不会让更新后的权重矩阵本身变成正交矩阵。

### 同一个下降模板，不同的选择

<div class="section-alias" id="9-put-sgd-adam-and-muon-in-the-same-picture"></div>

<div class="table-scroll" role="region" aria-label="优化器几何对比" tabindex="0">

| 范数与移动规则 | 线性信号 | 推导出的增量 | 对应的优化器 |
| :--- | :--- | :--- | :--- |
| 欧氏或 Frobenius，平方代价 | 当前随机梯度 $g_t$ | $-\eta_tg_t$ | 朴素 SGD |
| 坐标加权 $L_2$，平方代价 | 历史平均 $\widehat m_t$，配合 Adam 的 $D_t$ | $-\eta_tD_t^{-1}\widehat m_t$ | Adam（状态固定时） |
| 矩阵谱范数，硬预算 | 矩阵动量 $B_t=U_t\Sigma_tV_t^\top$ | $-r_tU_tV_t^\top$ | 理想化的 Muon 核心 |

</div>

整条逻辑链是：**从局部下降问题出发，选择移动范数，得到相应的增量，再由优化器决定信号和步长**。三种方法的区别不仅在于几何结构，也在于它们如何构造这一几何所作用的信息。上表比较的是这些选择本身；它既不对训练效果做排名，也不意味着不同范数下的步长可以直接等同。

最后要强调，这只是一个局部计算。满足 $g^\top d<0$ 的方向 $d$，在正步长足够小时确实会降低同一个可微损失，但大步长仍可能让损失上升。小批量梯度不一定降低全数据上的损失，历史动量也不一定降低当前批次的损失。范数论证解释的是候选更新从何而来，而它在有限步长下的实际表现仍需另行检验。
