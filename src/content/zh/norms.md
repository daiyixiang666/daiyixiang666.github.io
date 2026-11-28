---
tocDepth: 3
title: "从范数理解优化器"
description: "从向量范数与矩阵范数出发，推导 SGD、Adam 和 Muon 的更新规则。"
---

“沿最速下降方向走”听起来像是一条完整的指令，但它漏掉了一件事：一步的大小到底该怎么衡量？

这个问题在看任何具体优化器之前反而更容易看清。我们先从三种向量范数讲起，再把同样的思路推广到矩阵，最后用这些范数来选择参数更新。

## 前置知识：向量与矩阵的范数

### 1. 衡量向量的三种方式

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

#### 画出允许的步

范数的**单位球**（unit ball）是集合 $B_p=\{x:\|x\|_p\leq1\}$。这里的“球”包含其内部，形状也不必是圆的。

<div class="widget" data-widget="vectorballs">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/vector-balls-mobile.svg" /><img src="/figures/vector-balls.svg" alt="L1 单位球是菱形，L2 单位球是圆盘，L-infinity 单位球是正方形，三者画在相同的坐标尺度上。" width="1200" height="440" /></picture>
<figcaption>图 1. “单位大小向量”的三种定义。所有子图的坐标轴尺度相同。</figcaption>
</figure>
</div>

在 $L_1$ 预算下，某个坐标花得越多，留给其他坐标的就越少。在 $L_2$ 预算下，各坐标同样相互竞争，只不过是通过平方来竞争。在 $L_\infty$ 预算下，每个坐标都可以独立地达到自己的上界。

例如，$(1,1)$ 落在 $L_\infty$ 单位球内，但它的 $L_2$ 范数是 $\sqrt2$，$L_1$ 范数是 $2$。在不同范数下给两种方法相同的半径一，**并不**等于给了它们相同的欧氏移动预算。

### 2. 矩阵有两种衡量方式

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

### 3. 矩阵 L2 范数与 Frobenius 范数

当矩阵作用在一个圆上时，二者的区别就一目了然。考虑

$$
A=\begin{pmatrix}1&2\\0&2\end{pmatrix}.
$$

当欧氏单位输入沿圆周移动时，$Ax$ 描出一个椭圆。

<div class="widget" data-widget="matrixmap">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-map-mobile.svg" /><img src="/figures/matrix-map.svg" alt="对于两行分别为 (1,2) 和 (0,2) 的矩阵 A，输入单位圆被映射为一个椭圆。蓝色的单位输入方向被映射到椭圆最长的半轴，长度约为 2.921。" width="1100" height="490" loading="lazy" /></picture>
<figcaption>图 2. 蓝色箭头表示一个被放大最多的单位输入及其输出。灰色输出箭头是另一条主半轴；虚线圆的半径为一。</figcaption>
</figure>
</div>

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

#### 在矩阵切片上比较二者的单位球

一个 $2\times2$ 矩阵位于由其元素构成的四维空间中。把它限制为 $A=\operatorname{diag}(a,b)$，就能画出一个二维切片：

$$
\|A\|_2=\max(|a|,|b|),\qquad
\|A\|_F=\sqrt{a^2+b^2}.
$$

<div class="widget" data-widget="matrixslice">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-balls-mobile.svg" /><img src="/figures/matrix-balls.svg" alt="在对角矩阵切片 diag(a,b) 上，谱范数单位球是正方形，Frobenius 单位球是圆盘。位于 (1,1) 的单位矩阵属于正方形，但落在圆盘之外。" width="1000" height="460" loading="lazy" /></picture>
<figcaption>图 3. 矩阵空间的一个切片，而非完整的矩阵单位球。标记点是单位矩阵：谱范数为一，Frobenius 范数为根号二。</figcaption>
</figure>
</div>

单位矩阵保持每个输入的欧氏长度不变，所以它的诱导 $L_2$ 范数为一；但它有两个值为一的元素，所以 Frobenius 范数是 $\sqrt2$。更一般地，$\|I_n\|_2=1$，而 $\|I_n\|_F=\sqrt n$。

### 4. 把数值放在一起比较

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

## 用范数选择更新

### 5. 为什么需要移动预算

设 $w$ 为当前参数，$\Delta$ 为一步更新，$g=\nabla\mathcal L(w)$ 为梯度。对矩阵参数，$\langle g,\Delta\rangle$ 指 Frobenius 内积 $\operatorname{tr}(g^\top\Delta)$。一阶泰勒展开给出

$$
\mathcal L(w+\Delta)\approx\mathcal L(w)+\langle g,\Delta\rangle.
$$

如果直接最小化右边，答案是沿 $-g$ 走到无穷远：线性函数没有下界。问题不在数学，而在于这个近似只在 $w$ 附近可信。所以任何更新规则都必须回答一个问题：**我们在多大范围内相信这个线性模型？**

#### 惩罚项替代的是被忽略的曲率

假设梯度在某个范数 $\|\cdot\|$ 下是 $L$-Lipschitz 的（精确定义见下方证明）。那么对任意 $\Delta$，

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac{L}{2}\|\Delta\|^2.
$$

右边是真实损失的一个**上界**：线性项负责下降，二次项估计线性近似最多会错多少。最小化这个上界，就能保证真实损失下降。$L$ 越大，损失越弯曲，步子就该越保守。

<details class="proof">
<summary>定义与证明</summary>

**对偶范数**定义为

$$
\|g\|_*:=\max_{\|d\|\leq1}\langle g,d\rangle,
$$

由定义直接得到 $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$。梯度 $L$-Lipschitz 指 $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$。于是

$$
\begin{aligned}
\mathcal L(w+\Delta)-\mathcal L(w)-\langle g,\Delta\rangle
&=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta)-g,\,\Delta\rangle\,d\tau\\
&\leq\int_0^1 L\tau\|\Delta\|^2\,d\tau=\frac{L}{2}\|\Delta\|^2.
\end{aligned}
$$

</details>

这给了范数一个具体的含义：**范数是衡量"走了多远"的尺子，好的尺子是让损失显得光滑的那一把**。同一个损失，在一把尺子下可能很弯曲，在另一把尺子下却相对平坦。

#### 学习率就是预算的大小

给定一把尺子 $\|\cdot\|$，有两种常见的方式限制步长。一种是**硬预算**，规定步长不超过半径 $r$：

$$
\min_{\|\Delta\|\leq r}\;\langle g,\Delta\rangle.
$$

另一种是**惩罚**，也就是上面的上界，把 $L$ 换成一个可调的 $1/\eta$：

$$
\min_{\Delta}\;\Bigl\{\langle g,\Delta\rangle+\frac{1}{2\eta}\|\Delta\|^2\Bigr\}.
$$

这里的 $r$ 和 $\eta$ 就是**学习率**，只是两种写法。它们回答"走多远"，范数回答"往哪走"。这两件事可以完全分开，因为**最优方向与学习率无关**。定义单位预算下的最优方向

$$
d^\star\in\underset{\|d\|\leq1}{\operatorname{argmin}}\;\langle g,d\rangle,
\qquad\langle g,d^\star\rangle=-\|g\|_*,
$$

两种写法的解都沿着 $d^\star$：

$$
\boxed{\Delta^\star_r=r\,d^\star,\qquad\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star.}
$$

硬预算的步长永远是 $r$；惩罚的步长是 $\eta\|g\|_*$，梯度越大，步子越大。

<details class="proof">
<summary>证明</summary>

设 $g\neq0$。此时 $\|d^\star\|=1$，否则把 $d^\star$ 放大还能让 $\langle g,d^\star\rangle=-\|g\|_*<0$ 更小。任取 $\Delta$，记 $t=\|\Delta\|$。由对偶范数的定义，$\langle g,\Delta\rangle\geq-t\|g\|_*$，且 $\Delta=t\,d^\star$ 时取等号。

- 硬预算：$t\leq r$，所以目标值 $\geq-r\|g\|_*$，由 $r\,d^\star$ 取到。
- 惩罚：目标值 $\geq-t\|g\|_*+t^2/(2\eta)$。这是 $t$ 的二次函数，在 $t=\eta\|g\|_*$ 处取最小值 $-\tfrac{\eta}{2}\|g\|_*^2$，由 $\eta\|g\|_*\,d^\star$ 取到。

若 $\eta\leq1/L$，代回上界可知每步损失至少下降 $\tfrac{\eta}{2}\|g\|_*^2$。

</details>

所以整个框架只有三个旋钮：

1. **范数**决定方向 $d^\star$，也就是预算如何在各个坐标或各个奇异方向之间分配；
2. **学习率**（$r$ 或 $\eta$）决定长度；
3. **硬预算还是惩罚**决定长度是否随梯度大小变化。硬预算的步长不会随梯度变小而自动变小，接近最优点时只能靠学习率衰减。

这套论证不负责选择学习率，学习率仍然是超参数。它回答的是：给定学习率，一步更新**应该长什么样**。下一节固定 $g$，只换尺子，算出各自的 $d^\star$；其中图 4 是一个交互图，可以亲手转动这三个旋钮。

### 6. 换一把尺子，换一个方向

#### 向量的 $L_1$、$L_2$、$L_\infty$

对第一部分的三种向量范数，最优方向可以直接写出：

<div class="table-scroll" role="region" aria-label="三种向量范数下的最优方向" tabindex="0">

| 尺子 | 最优方向 $d^\star$（$g\neq0$） | 对偶范数 $\lVert g\rVert_*$ |
| :--- | :--- | :--- |
| $L_2$ | $-g/\lVert g\rVert_2$ | $\lVert g\rVert_2$ |
| $L_\infty$ | $-\operatorname{sign}(g)$ | $\lVert g\rVert_1$ |
| $L_1$ | $-\operatorname{sign}(g_k)\,e_k$，$k\in\arg\max_i\lvert g_i\rvert$ | $\lVert g\rVert_\infty$ |

</div>

这里 $e_k$ 是第 $k$ 个坐标为一、其余为零的向量，$\operatorname{sign}$ 逐坐标作用。直观上：

- $L_2$ 的单位球是圆，最优方向就是负梯度本身；
- $L_\infty$ 允许每个坐标各自走满，于是每个坐标都朝下降方向走满，只留下梯度的符号；
- $L_1$ 让所有坐标共享一份预算，最划算的做法是全部花在梯度绝对值最大的那个坐标上。

<details class="proof">
<summary>证明</summary>

- $L_2$：由 Cauchy–Schwarz，$\langle g,d\rangle\geq-\|g\|_2\|d\|_2\geq-\|g\|_2$，$d=-g/\|g\|_2$ 时取等。
- $L_\infty$：每个 $\lvert d_i\rvert\leq1$，所以 $\langle g,d\rangle=\sum_ig_id_i\geq-\sum_i\lvert g_i\rvert$，$d_i=-\operatorname{sign}(g_i)$ 时取等。
- $L_1$：$\langle g,d\rangle\geq-\sum_i\lvert g_i\rvert\lvert d_i\rvert\geq-\|g\|_\infty\|d\|_1\geq-\|g\|_\infty$，把预算全部放在最大坐标上时取等。若有多个坐标并列最大，最优解不唯一。

</details>

<div class="widget" data-widget="steepest">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/steepest-steps-mobile.svg" /><img src="/figures/steepest-steps.svg" alt="对于梯度 (3,4) 和半径一，L1 下的最优步为 (0,-1)，L2 下为 (-0.6,-0.8)，L-infinity 下为 (-1,-1)。一组平行的等值线分别在这些点处与三个单位球相切。" width="1200" height="460" loading="lazy" /></picture>
<figcaption>图 4. 同一个梯度，三把尺子。灰线是 3Δ₁ + 4Δ₂ 的等值线；每条彩色虚线经过对应单位球上的最优点。</figcaption>
</figure>
</div>

对 $g=(3,4)^\top$，三个最优方向分别是 $(-0.6,-0.8)$、$(-1,-1)$ 和 $(0,-1)$，一阶下降量分别为 $5$、$7$、$4$，正好是三个对偶范数。这不是在给三把尺子排名：三个单位球大小不同，"半径为一"在三把尺子下并不是同一份预算。

#### 坐标加权的 $L_2$

给每个坐标一个正的移动代价：设 $D$ 为正对角矩阵，定义 $\|\Delta\|_D:=\sqrt{\Delta^\top D\Delta}$。圆变成了椭圆，$D_{ii}$ 越大，沿第 $i$ 个坐标走就越贵。此时

$$
d^\star=-\frac{D^{-1}g}{\|g\|_{D^{-1}}},\qquad
\|g\|_*=\|g\|_{D^{-1}}=\sqrt{g^\top D^{-1}g}.
$$

代入惩罚式的解，长度因子正好抵消：

$$
\boxed{\Delta^\star_\eta=-\eta\,D^{-1}g.}
$$

每个坐标的梯度被各自的代价除一下：贵的坐标少走，便宜的坐标多走。

<details class="proof">
<summary>证明</summary>

令 $u=D^{1/2}\Delta$，则 $\|\Delta\|_D=\|u\|_2$，且 $\langle g,\Delta\rangle=\langle D^{-1/2}g,\,u\rangle$。问题化为普通 $L_2$ 情形：最优 $u$ 沿 $-D^{-1/2}g$，对偶范数为 $\|D^{-1/2}g\|_2=\|g\|_{D^{-1}}$。换回 $\Delta=D^{-1/2}u$ 即得上式。

</details>

取 $g=(3,4)^\top$、$D=\operatorname{diag}(9,4)$、$\eta=0.1$：

$$
\Delta^\star_\eta=-0.1\begin{pmatrix}3/9\\4/4\end{pmatrix}
=\begin{pmatrix}-1/30\\-0.1\end{pmatrix},
$$

而普通 $L_2$ 给出 $(-0.3,-0.4)^\top$。换尺子同时改变了方向和每个坐标分到的量。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/adam-geometry-mobile.svg" /><img src="/figures/adam-geometry.svg" alt="对于固定的梯度 (3,4)，欧氏单位球是圆，D 取 diag(9,4) 时的加权单位球是椭圆。两者的最优箭头指向不同方向。" width="1080" height="480" loading="lazy" /></picture>
<figcaption>图 5. 同一个梯度，两把尺子。圆是欧氏单位球，椭圆是 D = diag(9,4) 下的单位球，箭头是各自的最优方向 d*。惩罚式更新沿同一方向，只是长度不同。</figcaption>
</figure>

#### 矩阵的谱范数

对矩阵参数，比如线性层 $y=Wx$，还可以按矩阵对输入的作用来衡量更新：

$$
\|(\Delta W)x\|_2\leq\|\Delta W\|_2\,\|x\|_2.
$$

谱范数 $\|\Delta W\|_2$ 限制的是：对任意单位输入，这一层的输出最多改变多少。这比数元素大小更接近一层网络真正关心的东西。

设 $G\neq0$，其紧凑 SVD 为 $G=U\Sigma V^\top=\sum_i\sigma_iu_iv_i^\top$（只保留非零奇异值）。两把矩阵尺子给出：

<div class="table-scroll" role="region" aria-label="两种矩阵范数下的最优方向" tabindex="0">

| 尺子 | 最优方向 $d^\star$ | 对偶范数 $\lVert G\rVert_*$ |
| :--- | :--- | :--- |
| Frobenius | $-G/\lVert G\rVert_F$ | $\lVert G\rVert_F=\sqrt{\sum_i\sigma_i^2}$ |
| 谱范数 | $-UV^\top$ | 核范数 $\sum_i\sigma_i$ |

</div>

Frobenius 把所有奇异值按同一比例缩小，保留它们的相对大小；谱范数则把所有非零奇异值**一律换成 1**，只保留奇异方向。

这其实就是向量情形在奇异值上的翻版：Frobenius 范数是奇异值的 $L_2$，谱范数是奇异值的 $L_\infty$，核范数是奇异值的 $L_1$。$L_\infty$ 把每个坐标取符号，谱范数就把每个奇异值"取符号"。

<details class="proof">
<summary>证明</summary>

Frobenius 情形就是把矩阵所有元素看成一个向量，套用 $L_2$ 的结论。谱范数情形：若 $\|\Delta W\|_2\leq1$，则对单位向量 $u_i,v_i$ 有 $u_i^\top\Delta W v_i\geq-1$，所以

$$
\langle G,\Delta W\rangle=\sum_i\sigma_i\,u_i^\top\Delta Wv_i\geq-\sum_i\sigma_i.
$$

$\Delta W=-UV^\top$ 的谱范数为一，并把每个 $v_i$ 映到 $-u_i$，于是取到下界。$G$ 秩亏时最优解不唯一。

</details>

取 $G=\operatorname{diag}(3,1)$：Frobenius 给出 $-\operatorname{diag}(3,1)/\sqrt{10}$，谱范数给出 $-I_2$。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/matrix-steps-mobile.svg" /><img src="/figures/matrix-steps.svg" alt="在对角更新切片 diag(a,b) 上，梯度 diag(3,1) 给出的 Frobenius 最优解是 (-3,-1) 除以根号十，谱范数最优解是 (-1,-1)。" width="1080" height="480" loading="lazy" /></picture>
<figcaption>图 6. 同一个矩阵梯度，两把尺子。在对角切片 ΔW = diag(a,b) 上，Frobenius 预算让各元素共享同一个平方和预算，谱范数预算允许每个奇异方向各自走满一个单位。</figcaption>
</figure>

<div class="widget" data-widget="singular"></div>

注意，两把尺子下的内积 $\langle G,\Delta W\rangle=\operatorname{tr}(G^\top\Delta W)$ 始终相同：它衡量对损失的一阶影响，尺子只决定我们在哪些步之间做比较。用 Frobenius 内积，不等于必须用 Frobenius 预算。

### 7. 对应到 SGD、Adam 和 Muon

一个优化器可以拆成四个选择：**线性信号** $s_t$（当前梯度，或它的历史平均）、**尺子**、**步长规则**（硬预算或惩罚），以及**学习率**。把第 5 节里的 $g$ 换成 $s_t$，SGD、Adam 和 Muon 就是三组不同的选择。

#### SGD：$L_2$ 尺子 + 惩罚

<div class="section-alias" id="6-sgd-a-squared-euclidean-movement-cost"></div>

取当前小批量梯度 $s_t=g_t$、$L_2$ 尺子（矩阵参数用 Frobenius）和惩罚式规则：

$$
\boxed{\Delta_t=-\eta_t\,g_t.}
$$

这就是**不带动量和权重衰减的 SGD**。"随机"说的是梯度如何估计，$L_2$ 尺子说的是这个估计如何变成一步更新。

#### Adam：加权 $L_2$ 尺子 + 惩罚

<div class="section-alias" id="7-adam-a-changing-coordinate-weighted-l2-geometry"></div>

Adam 用梯度历史同时构造信号和尺子。从 $m_0=v_0=0$ 开始：

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2},
\end{aligned}
\qquad
\widehat m_t=\frac{m_t}{1-\beta_1^t},\quad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
$$

$m_t$ 是梯度的带符号平均，$v_t$ 是逐元素平方的平均（二阶原点矩，不是方差），分母用来校正零初始化带来的偏差。然后取

$$
s_t=\widehat m_t,\qquad
D_t=\operatorname{diag}\bigl(\sqrt{\widehat v_t}+\varepsilon\bigr),\quad\varepsilon>0,
$$

代入加权 $L_2$ 的结果 $-\eta_tD_t^{-1}s_t$，逐坐标写出来就是

$$
\boxed{\Delta_{t,i}=-\eta_t\,
\frac{\widehat m_{t,i}}{\sqrt{\widehat v_{t,i}}+\varepsilon}.}
$$

这就是不带权重衰减的 Adam（[Kingma and Ba, Algorithm 1](https://arxiv.org/abs/1412.6980)）。这个解释在"一步之内把 $D_t$ 看作固定"时是精确的；但它不意味着 $D_t$ 是 Hessian，尺子本身也随训练不断变化。

它和 $L_\infty$ 也有联系。第一步有 $\widehat m_1=g_1$、$\widehat v_1=g_1^{\odot2}$，所以 $\Delta_{1,i}=-\eta_1g_{1,i}/(\lvert g_{1,i}\rvert+\varepsilon)\approx-\eta_1\operatorname{sign}(g_{1,i})$，近似 $L_\infty$ 的最优方向。之后分子和分母都汇总历史信息，就不再是简单的取符号了。

#### Muon：谱范数尺子 + 硬预算

<div class="section-alias" id="8-muon-from-a-spectral-budget-to-a-matrix-update"></div>

Muon 作用于矩阵参数，信号是矩阵动量

$$
B_t=\mu B_{t-1}+(1-\mu)G_t,\qquad B_0=0,\quad0\leq\mu<1.
$$

若 $B_t=U_t\Sigma_tV_t^\top$，谱范数尺子加硬预算给出

$$
\boxed{\Delta W_t=-r_t\,U_tV_t^\top.}
$$

也就是保留动量矩阵的奇异方向，把它的非零奇异值全部换成同一个大小 $r_t$。因为是硬预算，每一步的谱范数都固定为 $r_t$，不随梯度大小变化。

实际的 Muon 用几步 Newton–Schulz 迭代来近似 $U_tV_t^\top$，避免显式做 SVD；参见 [Keller Jordan 的原始介绍](https://kellerjordan.github.io/posts/muon/)。一个示意性的完整更新是

$$
W_t=(1-\eta_t\lambda)W_{t-1}-\eta_t\,s_{m,n}\operatorname{Ortho}(B_t),
$$

其中 $\lambda\geq0$ 是解耦权重衰减，$s_{m,n}$ 是依赖实现的形状缩放因子，理想情况下 $\operatorname{Ortho}(B_t)=U_tV_t^\top$，对应 $r_t=\eta_ts_{m,n}$。Nesterov 式动量、形状缩放、权重衰减和数值近似，都是范数论证之外的额外选择。另外，正交化的是更新，权重矩阵本身并不会因此变成正交矩阵。

#### 放在一张表里

<div class="section-alias" id="9-put-sgd-adam-and-muon-in-the-same-picture"></div>

<div class="table-scroll" role="region" aria-label="优化器对比" tabindex="0">

| 优化器 | 线性信号 | 尺子 | 步长规则 | 更新 |
| :--- | :--- | :--- | :--- | :--- |
| SGD | 当前梯度 $g_t$ | $L_2$ / Frobenius | 惩罚：长度随梯度变化 | $-\eta_tg_t$ |
| Adam | 历史平均 $\widehat m_t$ | 加权 $L_2$，$D_t$ 来自 $\widehat v_t$ | 惩罚：长度随梯度变化 | $-\eta_tD_t^{-1}\widehat m_t$ |
| Muon（理想化） | 矩阵动量 $B_t$ | 谱范数 | 硬预算：长度固定 | $-r_tU_tV_t^\top$ |

</div>

整条逻辑链是：**线性模型只在局部可信 → 用一把尺子限制步长 → 尺子决定方向，学习率决定长度 → 优化器再决定这把尺子作用在什么信号上**。这张表比较的是选择本身，不是训练效果的排名。

最后，这仍然是局部计算。上界保证只在梯度确实 $L$-光滑、且 $\eta\leq1/L$ 时成立；小批量梯度不一定降低全数据上的损失，历史动量也不一定降低当前批次的损失。范数论证解释的是一步更新从何而来，它在有限步长下的实际表现仍需实验检验。
