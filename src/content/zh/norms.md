---
tocDepth: 3
title: "从范数理解优化器"
description: "从向量范数与矩阵范数出发，推导 SGD、Adam 和 Muon 的更新规则。"
---

“沿最速下降方向走”还缺一个条件：一步的大小用什么来衡量。换一种衡量方式，最速下降的方向就会变。

本文先讲三种向量范数和几种矩阵范数，再用它们推出参数更新：固定一把衡量步长的“尺子”，在尺子允许的范围内让损失下降最多。SGD、Adam 和 Muon 分别对应不同的尺子。

文中带框的是主要结论，证明默认折叠，点开可看。

<div class="note">

**先说结论**

1. 同一个下标作用在向量和矩阵上含义不同。矩阵的诱导 $L_2$ 范数是最大奇异值，Frobenius 范数是所有奇异值的平方和开根号（[结论 1](#r1)）。
2. 一阶泰勒展开只在局部可信，范数就是限制步长的尺子；好的尺子让损失在它下面显得光滑（[结论 2](#r2)）。
3. 尺子决定方向，学习率决定长度，两者互不影响（[结论 3](#r3)）。
4. $L_2$ 给出负梯度，$L_\infty$ 给出梯度的符号，$L_1$ 只动最大的坐标；加权 $L_2$ 给出 $-\eta D^{-1}g$；谱范数把梯度的奇异值全部换成 1（[结论 4–6](#r4)）。
5. SGD、Adam、Muon 分别是“$L_2$ + 惩罚”“加权 $L_2$ + 惩罚”“谱范数 + 硬预算”（[结论 7](#r7)）。

</div>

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

它表示在单位输入预算下，输出所能达到的最大大小。输入和输出的维度可以不同，但用的是同一类向量范数。下表中，$\|A\|_p$ 是 $\|A\|_{p\to p}$ 的简写。

<div class="table-scroll" role="region" aria-label="矩阵范数" tabindex="0">

| 矩阵范数 | 公式 | 衡量的是什么 |
| :--- | :--- | :--- |
| 诱导 $L_1$: $\|A\|_1$ | $\max_j\sum_i\lvert a_{ij}\rvert$ | 各列绝对值之和的最大值。 |
| 诱导 $L_2$: $\|A\|_2$ | $\sigma_{\max}(A)$ | 对欧氏输入长度的最大放大倍数，也称为**谱范数**（spectral norm）。 |
| 诱导 $L_\infty$: $\|A\|_\infty$ | $\max_i\sum_j\lvert a_{ij}\rvert$ | 各行绝对值之和的最大值。 |
| Frobenius: $\|A\|_F$ | $\sqrt{\sum_{i,j}a_{ij}^2}$ | 把所有元素合在一起的欧氏长度。 |

</div>

<details class="proof"><summary>推导：为什么诱导 L1 是最大列和，诱导 L∞ 是最大行和</summary>

**诱导 $L_1$。** 记 $a_{:,j}$ 为第 $j$ 列，$c_j=\|a_{:,j}\|_1=\sum_i\lvert a_{ij}\rvert$ 为它的绝对值和，$c_{\max}=\max_jc_j$。

第一步，把 $Ax$ 写成各列的线性组合：

$$
Ax=\sum_{j=1}^n x_j\,a_{:,j}.
$$

第二步，对向量 $L_1$ 范数用三角不等式，再用齐次性 $\|x_ja_{:,j}\|_1=\lvert x_j\rvert\,\|a_{:,j}\|_1$：

$$
\|Ax\|_1\leq\sum_j\|x_j\,a_{:,j}\|_1=\sum_j\lvert x_j\rvert\,c_j .
$$

第三步，每个 $c_j\leq c_{\max}$，所以

$$
\sum_j\lvert x_j\rvert\,c_j\leq c_{\max}\sum_j\lvert x_j\rvert=c_{\max}\|x\|_1 .
$$

于是对任意 $\|x\|_1\leq1$ 都有 $\|Ax\|_1\leq c_{\max}$，即 $\|A\|_1\leq c_{\max}$。

第四步，这个上界取得到。设第 $j^\star$ 列的绝对值和最大，取 $x=e_{j^\star}$（第 $j^\star$ 个分量为 1，其余为 0）。这时 $\|x\|_1=1$，$Ax=a_{:,j^\star}$，$\|Ax\|_1=c_{\max}$。所以 $\|A\|_1=c_{\max}=\max_j\sum_i\lvert a_{ij}\rvert$。

**诱导 $L_\infty$。** 记 $\rho_i=\sum_j\lvert a_{ij}\rvert$ 为第 $i$ 行的绝对值和，$\rho_{\max}=\max_i\rho_i$。

第一步，任取 $\|x\|_\infty\leq1$，即每个 $\lvert x_j\rvert\leq1$。第 $i$ 个输出满足

$$
\lvert(Ax)_i\rvert=\Big\lvert\sum_ja_{ij}x_j\Big\rvert\leq\sum_j\lvert a_{ij}\rvert\,\lvert x_j\rvert\leq\sum_j\lvert a_{ij}\rvert=\rho_i ,
$$

第一个不等号是标量的三角不等式，第二个用了 $\lvert x_j\rvert\leq1$。

第二步，对 $i$ 取最大：$\|Ax\|_\infty=\max_i\lvert(Ax)_i\rvert\leq\rho_{\max}$，所以 $\|A\|_\infty\leq\rho_{\max}$。

第三步，设第 $i^\star$ 行的绝对值和最大，取 $x_j=\operatorname{sign}(a_{i^\star j})$（$a_{i^\star j}=0$ 时取 $x_j=1$）。这时 $\|x\|_\infty\leq1$，并且

$$
(Ax)_{i^\star}=\sum_ja_{i^\star j}\operatorname{sign}(a_{i^\star j})=\sum_j\lvert a_{i^\star j}\rvert=\rho_{\max},
$$

所以 $\|Ax\|_\infty\geq\rho_{\max}$。上下界相等，$\|A\|_\infty=\max_i\sum_j\lvert a_{ij}\rvert$。

诱导 $L_2$ 等于最大奇异值，见第 3 节。

</details>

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

椭圆的各半轴长度就是 $A$ 的**奇异值**（singular values）$\sigma_1\geq\sigma_2\geq\cdots\geq0$。由奇异值分解 $A=U\Sigma V^\top$（$U$、$V$ 正交，$\Sigma$ 对角）可以得到

$$
\|A\|_2=\sigma_1,\qquad
\|A\|_F^2=\operatorname{tr}(A^\top A)=\sum_k\sigma_k^2.
$$

<details class="proof"><summary>推导</summary>

先说明要用到的事实。奇异值分解 $A=U\Sigma V^\top$ 中，$U\in\mathbb R^{m\times m}$ 和 $V\in\mathbb R^{n\times n}$ 是正交矩阵（$U^\top U=I$，$V^\top V=VV^\top=I$），$\Sigma$ 是 $m\times n$ 的矩形对角矩阵，对角元为 $\sigma_1\geq\sigma_2\geq\cdots\geq0$。正交矩阵保持欧氏长度：$\|Uz\|_2^2=z^\top U^\top Uz=z^\top z=\|z\|_2^2$。

**谱范数。**

第一步，令 $y=V^\top x$。$V^\top$ 也是正交矩阵，所以 $\|y\|_2=\|x\|_2$；又因为 $V$ 可逆，$x$ 取遍所有单位向量时，$y$ 也取遍所有单位向量。

第二步，$Ax=U\Sigma V^\top x=U(\Sigma y)$。$U$ 不改变长度，所以 $\|Ax\|_2=\|\Sigma y\|_2$。

第三步，$\Sigma y$ 的第 $k$ 个分量是 $\sigma_ky_k$（超出对角线的部分为零），所以

$$
\|\Sigma y\|_2^2=\sum_k\sigma_k^2y_k^2\leq\sigma_1^2\sum_ky_k^2=\sigma_1^2\|y\|_2^2=\sigma_1^2\|x\|_2^2 ,
$$

不等号用了每个 $\sigma_k^2\leq\sigma_1^2$。于是 $\|Ax\|_2\leq\sigma_1\|x\|_2$，即 $\|A\|_2\leq\sigma_1$。

第四步，取 $y=e_1$，也就是 $x=Ve_1=v_1$（$V$ 的第一列，第一个右奇异向量），得 $\|\Sigma y\|_2=\sigma_1$。上界取得到，所以 $\|A\|_2=\sigma_1$。

**Frobenius 范数。**

第一步，$A^\top A$ 的第 $(j,j)$ 个元素是 $(A^\top A)_{jj}=\sum_ia_{ij}a_{ij}=\sum_ia_{ij}^2$，即第 $j$ 列长度的平方。对 $j$ 求和，

$$
\operatorname{tr}(A^\top A)=\sum_j\sum_ia_{ij}^2=\|A\|_F^2 .
$$

第二步，代入奇异值分解：$A^\top A=V\Sigma^\top U^\top U\Sigma V^\top=V(\Sigma^\top\Sigma)V^\top$。其中 $\Sigma^\top\Sigma$ 是 $n\times n$ 的对角矩阵，对角元为 $\sigma_k^2$。

第三步，用迹的循环性质 $\operatorname{tr}(XY)=\operatorname{tr}(YX)$：

$$
\operatorname{tr}(A^\top A)=\operatorname{tr}\big(V(\Sigma^\top\Sigma)V^\top\big)=\operatorname{tr}\big((\Sigma^\top\Sigma)V^\top V\big)=\operatorname{tr}(\Sigma^\top\Sigma)=\sum_k\sigma_k^2 .
$$

**为什么单位圆的像是以奇异值为半轴的椭圆。** 以 $2\times2$、$\sigma_2>0$ 为例。把单位输入写成 $x=Vy$，$\|y\|_2=1$，则输出 $Ax=U\Sigma y$。以 $U$ 的两列 $u_1,u_2$ 为坐标轴，输出的坐标是 $z=U^\top Ax=\Sigma y=(\sigma_1y_1,\ \sigma_2y_2)$。由 $y_1^2+y_2^2=1$ 得

$$
\frac{z_1^2}{\sigma_1^2}+\frac{z_2^2}{\sigma_2^2}=1 ,
$$

这是沿 $u_1$ 半轴长 $\sigma_1$、沿 $u_2$ 半轴长 $\sigma_2$ 的椭圆。最长的半轴对应 $y=e_1$，和谱范数取到最大值的输入是同一个。

</details>

所以，谱范数只看**最长**的半轴，Frobenius 范数看的是各半轴长度的**平方和**。由 $\sigma_1^2\leq\sum_k\sigma_k^2\leq r\sigma_1^2$（$r$ 为秩，即非零奇异值的个数）可得下面的结论。

<div class="key" id="r1">

矩阵的诱导 $L_2$ 范数（谱范数）是最大奇异值 $\sigma_1$，Frobenius 范数是 $\sqrt{\sum_k\sigma_k^2}$。对秩为 $r$ 的非零矩阵，

$$
\|A\|_2\leq\|A\|_F\leq\sqrt r\,\|A\|_2 .
$$

</div>

<details class="proof"><summary>推导：两个范数之间的不等式</summary>

设 $A\neq0$，秩为 $r$，非零奇异值为 $\sigma_1\geq\cdots\geq\sigma_r>0$，其余奇异值为零，所以 $\|A\|_F^2=\sum_{k=1}^r\sigma_k^2$。

左边：$\sum_{k=1}^r\sigma_k^2\geq\sigma_1^2$，因为右边只是左边的第一项，其余各项非负。两边开根号，$\|A\|_F\geq\sigma_1=\|A\|_2$。

右边：每一项 $\sigma_k^2\leq\sigma_1^2$，共 $r$ 项，所以 $\sum_{k=1}^r\sigma_k^2\leq r\sigma_1^2$。开根号，$\|A\|_F\leq\sqrt r\,\|A\|_2$。

左边取等号当且仅当 $r=1$，右边取等号当且仅当所有非零奇异值相等。例如 $I_n$ 的 $n$ 个奇异值都是 1，$\|I_n\|_F=\sqrt n=\sqrt n\,\|I_n\|_2$。

</details>

#### 在矩阵切片上比较二者的单位球

一个 $2\times2$ 矩阵位于由其元素构成的四维空间中。把它限制为 $A=\operatorname{diag}(a,b)$，就能画出一个二维切片：

$$
\|A\|_2=\max(|a|,|b|),\qquad
\|A\|_F=\sqrt{a^2+b^2}.
$$

<details class="proof"><summary>推导：对角矩阵的两个范数</summary>

Frobenius 范数直接按定义：非零元素只有 $a$ 和 $b$，所以 $\|A\|_F=\sqrt{a^2+b^2}$。

谱范数：对任意 $x=(x_1,x_2)^\top$，$Ax=(ax_1,\ bx_2)^\top$，所以

$$
\|Ax\|_2^2=a^2x_1^2+b^2x_2^2\leq\max(a^2,b^2)\,(x_1^2+x_2^2)=\max(a^2,b^2)\,\|x\|_2^2 .
$$

若 $\lvert a\rvert\geq\lvert b\rvert$，取 $x=e_1$ 得 $\|Ax\|_2=\lvert a\rvert$；否则取 $x=e_2$ 得 $\lvert b\rvert$。所以 $\|A\|_2=\max(\lvert a\rvert,\lvert b\rvert)$。换一种说法，$\operatorname{diag}(a,b)$ 的奇异值就是 $\lvert a\rvert$ 和 $\lvert b\rvert$。

</details>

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

$A^\top A$ 的特征多项式是 $\lambda^2-9\lambda+4$（迹为 9，行列式为 $8-4=4$），较大的根就是上式。它是最大奇异值的平方。由此可以得到一个具体的对比：

<div class="table-scroll" role="region" aria-label="矩阵范数数值对比" tabindex="0">

| 量 | 对这个 $A$ 的取值 |
| :--- | :--- |
| 诱导矩阵 $L_1$ | $4$ |
| 诱导矩阵 $L_2$ | $\sqrt{(9+\sqrt{65})/2}\approx2.921$ |
| 诱导矩阵 $L_\infty$ | $3$ |
| Frobenius | $\sqrt{1^2+2^2+0^2+2^2}=3$ |
| 逐元素 $L_1$ | $1+2+0+2=5$ |

</div>

<details class="proof"><summary>推导：表中各数逐项计算</summary>

**列和与行和。** 第 1 列 $(1,0)^\top$ 的绝对值和为 $1$，第 2 列 $(2,2)^\top$ 为 $4$，最大列和 $4$ 就是诱导 $L_1$。第 1 行 $(1,2)$ 的绝对值和为 $3$，第 2 行 $(0,2)$ 为 $2$，最大行和 $3$ 就是诱导 $L_\infty$。

**$A^\top A$。**

$$
A^\top A=\begin{pmatrix}1&0\\2&2\end{pmatrix}\begin{pmatrix}1&2\\0&2\end{pmatrix}
=\begin{pmatrix}1\cdot1+0\cdot0&1\cdot2+0\cdot2\\2\cdot1+2\cdot0&2\cdot2+2\cdot2\end{pmatrix}
=\begin{pmatrix}1&2\\2&8\end{pmatrix}.
$$

**特征值。** $2\times2$ 矩阵 $M$ 的特征多项式是 $\det(\lambda I-M)=\lambda^2-\operatorname{tr}(M)\,\lambda+\det M$。这里 $\operatorname{tr}=1+8=9$，$\det=1\cdot8-2\cdot2=4$，所以要解 $\lambda^2-9\lambda+4=0$。由求根公式，

$$
\lambda=\frac{9\pm\sqrt{81-16}}{2}=\frac{9\pm\sqrt{65}}{2},\qquad\lambda_1\approx8.531,\quad\lambda_2\approx0.469 .
$$

**奇异值。** 第 3 节的推导给出 $A^\top A=V(\Sigma^\top\Sigma)V^\top$，所以 $A^\top A$ 的特征值就是 $\sigma_k^2$。于是 $\sigma_1=\sqrt{\lambda_1}\approx2.921$，$\sigma_2=\sqrt{\lambda_2}\approx0.685$。

**两个检验。** $\sigma_1^2+\sigma_2^2=\lambda_1+\lambda_2=9$，与 $\|A\|_F^2=1+4+0+4=9$ 一致；$\sigma_1\sigma_2=\sqrt{\lambda_1\lambda_2}=\sqrt4=2$，与 $\lvert\det A\rvert=\lvert1\cdot2-2\cdot0\rvert=2$ 一致。

</details>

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

直接最小化右边，会沿 $-g$ 走到无穷远，因为线性函数没有下界。但这个近似只在 $w$ 附近可信，所以任何更新规则都要先决定：在多大范围内相信这个线性模型。

#### 两个定义

给定一个范数 $\|\cdot\|$（下文称为“尺子”），它的**对偶范数**是

$$
\|g\|_*:=\max_{\|d\|\leq1}\langle g,d\rangle ,
$$

即在单位步长内，$g$ 与步的内积最大能有多大。由定义直接得到 $\langle g,\Delta\rangle\geq-\|g\|_*\|\Delta\|$：在这把尺子下走 $\|\Delta\|$ 远，一阶下降量最多是 $\|g\|_*\|\Delta\|$。

<details class="proof"><summary>推导：对偶范数的三条性质</summary>

下文反复用到三条性质，都直接来自定义 $\|g\|_*=\max_{\|d\|\leq1}\langle g,d\rangle$。（最大值存在：单位球是有界闭集，$\langle g,d\rangle$ 关于 $d$ 连续。）

**(1) $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$。** $\Delta=0$ 时两边都是 0。$\Delta\neq0$ 时，$d=\Delta/\|\Delta\|$ 满足 $\|d\|=1$，所以 $\langle g,d\rangle\leq\|g\|_*$。两边乘以 $\|\Delta\|>0$，由内积的线性得 $\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$。

**(2) $\langle g,\Delta\rangle\geq-\|g\|_*\|\Delta\|$。** 把 (1) 用在 $-\Delta$ 上。范数满足 $\|-\Delta\|=\|\Delta\|$，所以 $\langle g,-\Delta\rangle\leq\|g\|_*\|\Delta\|$，即 $-\langle g,\Delta\rangle\leq\|g\|_*\|\Delta\|$。这就是正文里的不等式。

**(3) $\min_{\|d\|\leq1}\langle g,d\rangle=-\|g\|_*$。** 单位球关于原点对称（$\|d\|\leq1$ 当且仅当 $\|-d\|\leq1$），把变量 $d$ 换成 $-d$ 不改变可行集，所以

$$
\min_{\|d\|\leq1}\langle g,d\rangle=\min_{\|d\|\leq1}\langle g,-d\rangle=-\max_{\|d\|\leq1}\langle g,d\rangle=-\|g\|_* .
$$

另外，$g\neq0$ 时 $\|g\|_*>0$：取 $d=g/\|g\|$，则 $\langle g,d\rangle=\|g\|_2^2/\|g\|>0$。

</details>

梯度在这把尺子下 **$L$-Lipschitz**，指 $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$：参数移动 $\|a-b\|$，梯度最多变化 $L$ 倍。$L$ 越大，损失越弯曲。

#### 惩罚项替代的是被忽略的曲率

若梯度 $L$-Lipschitz，则对任意 $\Delta$，

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac{L}{2}\|\Delta\|^2.
$$

右边是真实损失的一个**上界**：线性项负责下降，二次项估计线性近似最多会错多少。最小化这个上界，就能保证真实损失下降。

<details class="proof">
<summary>证明</summary>

假设 $\mathcal L$ 可微，且梯度满足 $\|\nabla\mathcal L(a)-\nabla\mathcal L(b)\|_*\leq L\|a-b\|$。

第一步，把多元函数化成一元函数。令 $\varphi(\tau)=\mathcal L(w+\tau\Delta)$，$\tau\in[0,1]$。由链式法则，$\varphi'(\tau)=\langle\nabla\mathcal L(w+\tau\Delta),\Delta\rangle$。

第二步，用微积分基本定理：

$$
\mathcal L(w+\Delta)-\mathcal L(w)=\varphi(1)-\varphi(0)=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta),\Delta\rangle\,d\tau .
$$

第三步，减去线性项。因为 $\langle g,\Delta\rangle=\int_0^1\langle g,\Delta\rangle\,d\tau$，

$$
\mathcal L(w+\Delta)-\mathcal L(w)-\langle g,\Delta\rangle=\int_0^1\langle\nabla\mathcal L(w+\tau\Delta)-g,\,\Delta\rangle\,d\tau .
$$

第四步，逐点估计被积函数。记 $h_\tau=\nabla\mathcal L(w+\tau\Delta)-g$。由对偶范数的性质 (1)，$\langle h_\tau,\Delta\rangle\leq\|h_\tau\|_*\|\Delta\|$。由 Lipschitz 条件（取 $a=w+\tau\Delta$、$b=w$，并注意 $g=\nabla\mathcal L(w)$），$\|h_\tau\|_*\leq L\|\tau\Delta\|=L\tau\|\Delta\|$。合起来，

$$
\langle h_\tau,\Delta\rangle\leq L\tau\|\Delta\|^2 .
$$

第五步，积分：$\int_0^1L\tau\|\Delta\|^2\,d\tau=\tfrac L2\|\Delta\|^2$。代回第三步并移项，

$$
\mathcal L(w+\Delta)\leq\mathcal L(w)+\langle g,\Delta\rangle+\frac L2\|\Delta\|^2 .
$$

</details>

<div class="key" id="r2">

范数是衡量“走了多远”的尺子。在一把尺子下，若梯度 $L$-Lipschitz，则 $\langle g,\Delta\rangle+\frac L2\|\Delta\|^2$ 是损失变化的上界。好的尺子是让 $L$ 小、让损失显得光滑的那一把：同一个损失在一把尺子下可能很弯曲，在另一把下却相对平坦。

</div>

#### 学习率就是预算的大小

给定一把尺子 $\|\cdot\|$，有两种常见的方式限制步长。一种是**硬预算**，规定步长不超过半径 $r$：

$$
\min_{\|\Delta\|\leq r}\;\langle g,\Delta\rangle.
$$

另一种是**惩罚**，也就是上面的上界，把 $L$ 换成一个可调的 $1/\eta$：

$$
\min_{\Delta}\;\Bigl\{\langle g,\Delta\rangle+\frac{1}{2\eta}\|\Delta\|^2\Bigr\}.
$$

这里的 $r$ 和 $\eta$ 就是**学习率**的两种写法。它们决定走多远，范数决定往哪走。定义单位预算下的最优方向

$$
d^\star\in\underset{\|d\|\leq1}{\operatorname{argmin}}\;\langle g,d\rangle,
\qquad\langle g,d^\star\rangle=-\|g\|_*,
$$

其中第二个等式是上面对偶范数的性质 (3)。

<div class="key" id="r3">

两种写法的解都沿着同一个方向 $d^\star$：

$$
\Delta^\star_r=r\,d^\star,\qquad\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star.
$$

方向只由尺子决定，与学习率无关。硬预算的步长固定为 $r$；惩罚的步长是 $\eta\|g\|_*$，梯度越大步子越大。

</div>

<details class="proof">
<summary>证明</summary>

设 $g\neq0$（$g=0$ 时两个问题的解都是 $\Delta=0$）。由对偶范数的性质 (3)，$\langle g,d^\star\rangle=-\|g\|_*<0$。

**第一步：$\|d^\star\|=1$。** 假设 $\|d^\star\|<1$。因为 $\langle g,d^\star\rangle\neq0$，$d^\star\neq0$。令 $\tilde d=d^\star/\|d^\star\|$，它仍在单位球内，并且 $\langle g,\tilde d\rangle=\langle g,d^\star\rangle/\|d^\star\|<\langle g,d^\star\rangle$（负数除以一个小于 1 的正数会更负），这与 $d^\star$ 是最小值点矛盾。

**第二步：把一步拆成长度和方向。** 任取 $\Delta$，记 $t=\|\Delta\|\geq0$。由对偶范数的性质 (2)，

$$
\langle g,\Delta\rangle\geq-t\,\|g\|_* .
$$

而 $\Delta=t\,d^\star$ 时，$\|t\,d^\star\|=t$，且 $\langle g,t\,d^\star\rangle=t\langle g,d^\star\rangle=-t\|g\|_*$，等号成立。所以对每个固定的长度 $t$，最好的方向都是 $d^\star$，只剩下选 $t$。

**第三步：硬预算。** 约束是 $t\leq r$。目标值 $\geq-t\|g\|_*\geq-r\|g\|_*$，第二个不等号用了 $t\leq r$ 和 $\|g\|_*>0$。$\Delta=r\,d^\star$ 取到 $-r\|g\|_*$，所以 $\Delta^\star_r=r\,d^\star$。

**第四步：惩罚。** 目标值 $\geq-t\|g\|_*+\dfrac{t^2}{2\eta}$，$\Delta=t\,d^\star$ 时取等号。对右边配方：

$$
-t\|g\|_*+\frac{t^2}{2\eta}=\frac{1}{2\eta}\big(t-\eta\|g\|_*\big)^2-\frac{\eta}{2}\|g\|_*^2 ,
$$

在 $t=\eta\|g\|_*$ 时最小，最小值为 $-\tfrac\eta2\|g\|_*^2$。所以 $\Delta^\star_\eta=\eta\|g\|_*\,d^\star$。

**第五步：保证下降。** 若 $\eta\leq1/L$，则 $\tfrac L2\leq\tfrac1{2\eta}$。代入结论 2 的上界，

$$
\begin{aligned}
\mathcal L(w+\Delta^\star_\eta)&\leq\mathcal L(w)+\langle g,\Delta^\star_\eta\rangle+\frac{L}{2}\|\Delta^\star_\eta\|^2\\
&\leq\mathcal L(w)+\langle g,\Delta^\star_\eta\rangle+\frac{1}{2\eta}\|\Delta^\star_\eta\|^2\\
&=\mathcal L(w)-\frac{\eta}{2}\|g\|_*^2 ,
\end{aligned}
$$

最后一个等号就是第四步算出的最小值。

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

这里 $e_k$ 是第 $k$ 个坐标为一、其余为零的向量，$\operatorname{sign}$ 逐坐标作用。

<div class="key" id="r4">

$L_2$ 尺子的最优方向是负梯度；$L_\infty$ 是负梯度的符号；$L_1$ 只沿梯度绝对值最大的那个坐标走。

</div>

直观上：

- $L_2$ 的单位球是圆，最优方向就是负梯度本身；
- $L_\infty$ 允许每个坐标各自走满，于是每个坐标都朝下降方向走满，只留下梯度的符号；
- $L_1$ 让所有坐标共享一份预算，最划算的做法是全部花在梯度绝对值最大的那个坐标上。

<details class="proof">
<summary>证明</summary>

每种情形都分两步：先给出对所有单位步都成立的下界，再找一个取到下界的 $d$。这个下界的绝对值就是对偶范数。

**$L_2$。** 由 Cauchy–Schwarz 不等式 $\lvert\langle g,d\rangle\rvert\leq\|g\|_2\|d\|_2$，对 $\|d\|_2\leq1$ 有 $\langle g,d\rangle\geq-\|g\|_2\|d\|_2\geq-\|g\|_2$。取 $d=-g/\|g\|_2$：$\|d\|_2=1$，且 $\langle g,d\rangle=-\langle g,g\rangle/\|g\|_2=-\|g\|_2^2/\|g\|_2=-\|g\|_2$。所以对偶范数是 $\|g\|_2$。

**$L_\infty$。** 约束 $\|d\|_\infty\leq1$ 就是每个 $\lvert d_i\rvert\leq1$，各坐标互不牵连。每一项满足 $g_id_i\geq-\lvert g_i\rvert\lvert d_i\rvert\geq-\lvert g_i\rvert$，求和得 $\langle g,d\rangle\geq-\sum_i\lvert g_i\rvert=-\|g\|_1$。取 $d_i=-\operatorname{sign}(g_i)$，每一项 $g_id_i=-\lvert g_i\rvert$，取到下界。（$g_i=0$ 的坐标对内积没有贡献，$d_i$ 取 $[-1,1]$ 中任何值都一样。）所以对偶范数是 $\|g\|_1$。

**$L_1$。** 先逐项放大：$g_id_i\geq-\lvert g_i\rvert\lvert d_i\rvert\geq-\|g\|_\infty\lvert d_i\rvert$，第二步用了 $\lvert g_i\rvert\leq\max_j\lvert g_j\rvert=\|g\|_\infty$。求和得

$$
\langle g,d\rangle\geq-\|g\|_\infty\sum_i\lvert d_i\rvert=-\|g\|_\infty\|d\|_1\geq-\|g\|_\infty .
$$

取 $k$ 使 $\lvert g_k\rvert=\|g\|_\infty$，令 $d=-\operatorname{sign}(g_k)e_k$：$\|d\|_1=1$，$\langle g,d\rangle=-g_k\operatorname{sign}(g_k)=-\lvert g_k\rvert=-\|g\|_\infty$。所以对偶范数是 $\|g\|_\infty$。若有多个坐标并列最大，把预算按任意比例分给它们都能取到下界，最优解不唯一。

**例子 $g=(3,4)^\top$。** $L_2$：$\|g\|_2=\sqrt{9+16}=5$，$d^\star=(-0.6,-0.8)$，$\langle g,d^\star\rangle=-1.8-3.2=-5$。$L_\infty$：$d^\star=(-1,-1)$，$\langle g,d^\star\rangle=-3-4=-7=-\|g\|_1$。$L_1$：$\lvert g_2\rvert=4>\lvert g_1\rvert=3$，所以 $k=2$，$d^\star=(0,-1)$，$\langle g,d^\star\rangle=-4=-\|g\|_\infty$。

</details>

<div class="widget" data-widget="steepest">
<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/steepest-steps-mobile.svg" /><img src="/figures/steepest-steps.svg" alt="对于梯度 (3,4) 和半径一，L1 下的最优步为 (0,-1)，L2 下为 (-0.6,-0.8)，L-infinity 下为 (-1,-1)。一组平行的等值线分别在这些点处与三个单位球相切。" width="1200" height="460" loading="lazy" /></picture>
<figcaption>图 4. 同一个梯度，三把尺子。灰线是 3Δ₁ + 4Δ₂ 的等值线；每条彩色虚线经过对应单位球上的最优点。</figcaption>
</figure>
</div>

对 $g=(3,4)^\top$，三个最优方向分别是 $(-0.6,-0.8)$、$(-1,-1)$ 和 $(0,-1)$，一阶下降量分别为 $5$、$7$、$4$，正好是三个对偶范数。这些数不能用来给尺子排名：三个单位球大小不同，“半径为一”在三把尺子下不是同一份预算。

#### 坐标加权的 $L_2$

给每个坐标一个正的移动代价：设 $D$ 为正对角矩阵，定义 $\|\Delta\|_D:=\sqrt{\Delta^\top D\Delta}$。圆变成了椭圆，$D_{ii}$ 越大，沿第 $i$ 个坐标走就越贵。此时

$$
d^\star=-\frac{D^{-1}g}{\|g\|_{D^{-1}}},\qquad
\|g\|_*=\|g\|_{D^{-1}}=\sqrt{g^\top D^{-1}g}.
$$

代入惩罚式的解 $\Delta^\star_\eta=\eta\|g\|_*d^\star$，长度因子 $\|g\|_{D^{-1}}$ 正好抵消。

<div class="key" id="r5">

坐标加权的 $L_2$ 尺子 $\|\Delta\|_D=\sqrt{\Delta^\top D\Delta}$ 加惩罚，给出

$$
\Delta^\star_\eta=-\eta\,D^{-1}g .
$$

每个坐标的梯度除以各自的移动代价：贵的坐标少走，便宜的坐标多走。

</div>

<details class="proof">
<summary>证明</summary>

记 $D=\operatorname{diag}(D_{11},\ldots,D_{dd})$，$D_{ii}>0$，$D^{1/2}=\operatorname{diag}(\sqrt{D_{11}},\ldots,\sqrt{D_{dd}})$，$D^{-1/2}$ 为它的逆。这些矩阵都是对称的。

**第一步：换变量。** 令 $u=D^{1/2}\Delta$，即 $\Delta=D^{-1/2}u$。则

$$
\|\Delta\|_D^2=\Delta^\top D\Delta=\Delta^\top D^{1/2}D^{1/2}\Delta=(D^{1/2}\Delta)^\top(D^{1/2}\Delta)=\|u\|_2^2 ,
$$

$$
\langle g,\Delta\rangle=g^\top D^{-1/2}u=(D^{-1/2}g)^\top u=\langle\tilde g,u\rangle,\qquad\tilde g:=D^{-1/2}g .
$$

所以“在 $\|\Delta\|_D\leq1$ 中最小化 $\langle g,\Delta\rangle$”等价于“在 $\|u\|_2\leq1$ 中最小化 $\langle\tilde g,u\rangle$”。

**第二步：套用 $L_2$ 的结论。** 最优 $u^\star=-\tilde g/\|\tilde g\|_2$，最小值为 $-\|\tilde g\|_2$。其中

$$
\|\tilde g\|_2^2=g^\top D^{-1/2}D^{-1/2}g=g^\top D^{-1}g=\|g\|_{D^{-1}}^2 ,
$$

所以对偶范数 $\|g\|_*=\|g\|_{D^{-1}}$。

**第三步：换回 $\Delta$。**

$$
d^\star=D^{-1/2}u^\star=-\frac{D^{-1/2}D^{-1/2}g}{\|g\|_{D^{-1}}}=-\frac{D^{-1}g}{\|g\|_{D^{-1}}} .
$$

**第四步：惩罚式的步。** 由结论 3，

$$
\Delta^\star_\eta=\eta\,\|g\|_*\,d^\star=\eta\,\|g\|_{D^{-1}}\cdot\Big(-\frac{D^{-1}g}{\|g\|_{D^{-1}}}\Big)=-\eta\,D^{-1}g ,
$$

逐坐标写就是 $\Delta^\star_{\eta,i}=-\eta\,g_i/D_{ii}$。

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

表中的**核范数**（nuclear norm）是所有奇异值之和。

<div class="key" id="r6">

Frobenius 尺子把梯度的所有奇异值按同一比例缩小，保留相对大小；谱范数尺子把所有非零奇异值换成 1，只保留奇异方向，得到 $-UV^\top$。

</div>

这就是向量情形搬到奇异值上：Frobenius 范数是奇异值的 $L_2$，谱范数是奇异值的 $L_\infty$，核范数是奇异值的 $L_1$。$L_\infty$ 把每个坐标取符号，谱范数就把每个奇异值“取符号”。

<details class="proof">
<summary>证明</summary>

**Frobenius。** $\langle G,\Delta W\rangle=\operatorname{tr}(G^\top\Delta W)=\sum_{i,j}G_{ij}\Delta W_{ij}=\langle\operatorname{vec}G,\operatorname{vec}\Delta W\rangle$，且 $\|\Delta W\|_F=\|\operatorname{vec}\Delta W\|_2$。所以这就是 $mn$ 维向量上的 $L_2$ 问题：$d^\star=-G/\|G\|_F$，对偶范数为 $\|G\|_F$。代入 $G=\sum_i\sigma_iu_iv_i^\top$，

$$
d^\star=-\sum_i\frac{\sigma_i}{\|G\|_F}\,u_iv_i^\top ,
$$

奇异方向不变，每个奇异值都除以同一个数 $\|G\|_F=\sqrt{\sum_i\sigma_i^2}$，相对大小保持不变。

**谱范数，第一步：把内积按奇异方向展开。** 由 $G^\top=\sum_i\sigma_iv_iu_i^\top$，以及迹的线性和循环性质，

$$
\langle G,\Delta W\rangle=\operatorname{tr}\Big(\sum_i\sigma_iv_iu_i^\top\Delta W\Big)=\sum_i\sigma_i\operatorname{tr}\big(v_i\,(u_i^\top\Delta W)\big)=\sum_i\sigma_i\,u_i^\top\Delta W\,v_i ,
$$

最后一步用了 $\operatorname{tr}(v\,(u^\top M))=\operatorname{tr}((u^\top M)\,v)=u^\top Mv$（后者是一个标量）。

**第二步：每一项的下界。** 设 $\|\Delta W\|_2\leq1$。由 Cauchy–Schwarz 和谱范数的定义，

$$
\lvert u_i^\top\Delta W\,v_i\rvert\leq\|u_i\|_2\,\|\Delta W\,v_i\|_2\leq\|\Delta W\|_2\,\|v_i\|_2\leq1 ,
$$

这里用了 $\|u_i\|_2=\|v_i\|_2=1$。所以 $u_i^\top\Delta Wv_i\geq-1$，再乘以 $\sigma_i>0$ 求和，

$$
\langle G,\Delta W\rangle\geq-\sum_i\sigma_i .
$$

**第三步：取到下界。** 令 $\Delta W=-UV^\top=-\sum_ju_jv_j^\top$。$V$ 的各列正交归一，$v_j^\top v_i=\mathbb 1[i=j]$，所以 $\Delta W\,v_i=-u_i$，从而 $u_i^\top\Delta W\,v_i=-u_i^\top u_i=-1$，每一项都取到 $-1$。它也满足约束：对任意 $x$，$\|UV^\top x\|_2=\|V^\top x\|_2\leq\|x\|_2$（$U$ 的列正交归一，保持长度；$V^\top x$ 是 $x$ 在 $V$ 的列张成的子空间上的坐标，长度不超过 $\|x\|_2$），所以 $\|-UV^\top\|_2\leq1$。

**结论。** 最优方向 $d^\star=-UV^\top$，对偶范数是核范数 $\sum_i\sigma_i$。$G$ 秩亏时，可以在与 $U$、$V$ 的列都正交的方向上给 $\Delta W$ 加任意分量（只要谱范数不超过一），内积不变，所以最优解不唯一。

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

<details class="proof"><summary>推导：偏差校正，以及第一步为什么接近取符号</summary>

**展开 $m_t$。** 从 $m_0=0$ 出发，反复代入递推式：

$$
\begin{aligned}
m_t&=(1-\beta_1)g_t+\beta_1m_{t-1}\\
&=(1-\beta_1)g_t+\beta_1(1-\beta_1)g_{t-1}+\beta_1^2m_{t-2}\\
&=\cdots=(1-\beta_1)\sum_{k=1}^t\beta_1^{\,t-k}g_k .
\end{aligned}
$$

各项权重之和是等比数列求和：

$$
(1-\beta_1)\sum_{k=1}^t\beta_1^{\,t-k}=(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^{\,j}=(1-\beta_1)\cdot\frac{1-\beta_1^t}{1-\beta_1}=1-\beta_1^t .
$$

所以即使每一步的梯度都等于同一个 $g$，也只有 $m_t=(1-\beta_1^t)\,g$，比 $g$ 小；$t$ 越小差得越多（$t=1$ 时只有 $(1-\beta_1)g$）。除以 $1-\beta_1^t$ 正好把权重之和恢复为 1，这就是 $\widehat m_t$。$v_t$ 的递推形式相同，只是把 $\beta_1$ 换成 $\beta_2$、$g_k$ 换成 $g_k^{\odot2}$：$v_t=(1-\beta_2)\sum_{k=1}^t\beta_2^{\,t-k}g_k^{\odot2}$，权重之和为 $1-\beta_2^t$，所以除以 $1-\beta_2^t$ 得到 $\widehat v_t$。

**第一步。** $t=1$ 时，$m_1=(1-\beta_1)g_1$，$\widehat m_1=m_1/(1-\beta_1)=g_1$；$v_1=(1-\beta_2)g_1^{\odot2}$，$\widehat v_1=g_1^{\odot2}$，所以 $\sqrt{\widehat v_{1,i}}=\lvert g_{1,i}\rvert$。代入更新式，

$$
\Delta_{1,i}=-\eta_1\,\frac{g_{1,i}}{\lvert g_{1,i}\rvert+\varepsilon}.
$$

当 $\lvert g_{1,i}\rvert\gg\varepsilon$ 时，分式约等于 $g_{1,i}/\lvert g_{1,i}\rvert=\operatorname{sign}(g_{1,i})$。

</details>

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

<div class="key" id="r7">

SGD、Adam、Muon 是同一个框架下的三组选择：SGD 是 $L_2$ 尺子加惩罚，Adam 是由梯度历史构造的加权 $L_2$ 尺子加惩罚，Muon 是谱范数尺子加硬预算。它们的区别在于尺子、步长规则，以及尺子作用在什么信号上。

</div>

整条逻辑链是：线性模型只在局部可信 → 用一把尺子限制步长 → 尺子决定方向，学习率决定长度 → 优化器再决定这把尺子作用在什么信号上。这张表比较的是选择本身，不是训练效果的排名。

最后，这仍然是局部计算。上界保证只在梯度确实 $L$-光滑、且 $\eta\leq1/L$ 时成立；小批量梯度不一定降低全数据上的损失，历史动量也不一定降低当前批次的损失。范数论证解释的是一步更新从何而来，它在有限步长下的实际表现仍需实验检验。
