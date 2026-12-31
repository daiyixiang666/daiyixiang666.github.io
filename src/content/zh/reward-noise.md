---
title: "Judge 有 bias 时的强化学习"
description: "用会判错的 judge 给奖励，policy gradient、GRPO 和 DiffusionNFT 分别会受什么影响。"
---

用强化学习微调模型时，很多任务没有标准答案可以比对，只能让另一个模型来打分，也就是 LLM judge。但 judge 的打分并不稳定：它的输出有随机性，也有自己的偏好。

比如给它一张手的图片，问画了几根手指。同一张图问很多遍，它可能有时答五根，有时答四根或六根。这些答案构成一个概率分布，单看某一次打分，可信度并不高。

一个常见的做法是用 rubric，把打分拆成是非题。不问“这只手画得怎么样”，而是问“手指是不是五根”。judge 只回答是或否，奖励就是 1 或 0。这样一来，它只会犯两种错：

* **False positive（FP）**：手画错了，judge 说对。
* **False negative（FN）**：手画对了，judge 说错。

本文要回答的是：带着这两种错误去做 RL，模型最后会学到哪里，又会学得多快。

## 1. 设定

FP 和 FN 也用来表示这两种错误发生的概率。先假设它们是固定的，不随图片变化：

<div class="table-scroll" role="region" aria-label="judge 的两种错误" tabindex="0">

| 模型的输出 | 得 1 分的概率 | 得 0 分的概率 |
| :--- | :--- | :--- |
| 对 | $1-\mathrm{FN}$ | $\mathrm{FN}$ |
| 错 | $\mathrm{FP}$ | $1-\mathrm{FP}$ |

</div>

单次奖励时对时错，但 RL 的更新是对很多样本取平均。所以决定模型往哪走的，是平均奖励：答对平均得 $1-\mathrm{FN}$ 分，答错平均得 $\mathrm{FP}$ 分。两者的差距是

$$
\Delta=1-\mathrm{FN}-\mathrm{FP}.
$$

judge 完全准确时，$\Delta=1$。如果 $\mathrm{FP}=0.1$、$\mathrm{FN}=0.2$，答对平均得 0.8 分，答错平均得 0.1 分，差距缩小到 0.7。

## 2. Policy gradient

Policy gradient 的 loss 是用奖励加权的 log 概率：

$$
L(\theta)=-\,\mathbb E_{a\sim\pi_\theta}\big[R\,\log\pi_\theta(a)\big],
\qquad
\text{更新方向}=\mathbb E_{a\sim\pi_\theta}\big[R\,\nabla\log\pi_\theta(a)\big].
$$

求梯度时，采样到的 $a$ 和奖励 $R$ 都当作常数。

实际训练时，$R$ 通常还会减去一个 value model 的预测 $V$，用 $A=R-V$ 代替 $R$，目的是减小方差。$V$ 只看输入，不看这次采样到的 $a$，所以减去它不改变平均更新：

$$
\mathbb E_{a\sim\pi_\theta}\big[V\,\nabla\log\pi_\theta(a)\big]=V\,\nabla\sum_a\pi_\theta(a)=V\,\nabla 1=0 .
$$

因此下面算平均更新时，直接用 $R$ 就可以。现在把会出错的 $R$ 代进去。设模型答对的概率是 $p$。这个 $p$ 其实就是 $\pi$，只不过把所有答对的输出的概率加在了一起：

$$
p=\sum_{a\,\text{答对}}\pi_\theta(a).
$$

注意 $p$ 说的是**真的答对**，不管 judge 怎么判。它和得 1 分的概率不同：答对了可能被误判成 0 分，答错了也可能得 1 分。

把这个 $p$ 代进平均更新，一步一步推。

**第一步，把期望写成求和。** 模型以概率 $\pi_\theta(a)$ 输出 $a$，所以期望就是对每个 $a$ 按概率加权。judge 会出错，同一个 $a$ 的 $R$ 时而是 1、时而是 0，这里取它的平均：

$$
\mathbb E\big[R\,\nabla\log\pi_\theta(a)\big]
=\sum_a \pi_\theta(a)\cdot(a\text{ 的平均奖励})\cdot\nabla\log\pi_\theta(a).
$$

**第二步，去掉 $\log$。** 因为 $\nabla\log\pi=\dfrac{\nabla\pi}{\pi}$，所以 $\pi\,\nabla\log\pi=\nabla\pi$，上式变成

$$
\sum_a (a\text{ 的平均奖励})\cdot\nabla\pi_\theta(a).
$$

**第三步，把答对和答错的 $a$ 分开。** 答对的 $a$ 有 $\mathrm{FN}$ 的概率被误判成 0 分，平均奖励是 $1-\mathrm{FN}$。答错的 $a$ 有 $\mathrm{FP}$ 的概率被误判成 1 分，平均奖励是 $\mathrm{FP}$。它们都不随 $a$ 变化，可以提到求和外面：

$$
\underbrace{(1-\mathrm{FN})\sum_{a\,\text{答对}}\nabla\pi_\theta(a)}_{\text{答对的样本}}
+\underbrace{\mathrm{FP}\sum_{a\,\text{答错}}\nabla\pi_\theta(a)}_{\text{答错的样本}} .
$$

**第四步，把求和换成 $p$。** 答对的概率加起来是 $p$，答错的概率加起来是 $1-p$，所以

$$
\sum_{a\,\text{答对}}\nabla\pi_\theta(a)=\nabla p,
\qquad
\sum_{a\,\text{答错}}\nabla\pi_\theta(a)=\nabla(1-p)=-\nabla p .
$$

**第五步，合起来。**

$$
\begin{aligned}
\mathbb E\big[R\,\nabla\log\pi_\theta(a)\big]
&=(1-\mathrm{FN})\,\nabla p-\mathrm{FP}\,\nabla p\\
&=(1-\mathrm{FN}-\mathrm{FP})\,\nabla p\\
&=\Delta\,\nabla p .
\end{aligned}
$$

答错的样本前面是负号：答错的概率变大，答对的概率就变小。所以 FP 给错误答案的奖励，会抵消一部分正确答案的推动。

**为什么这影响的是速度？** 设学习率是 $\eta$，看参数每一步平均走多少：

$$
\text{准确的 judge：}\ \theta\leftarrow\theta+\eta\,\nabla p,
\qquad
\text{会出错的 judge：}\ \theta\leftarrow\theta+\eta\,\Delta\,\nabla p .
$$

$\nabla p$ 是让答对概率上升最快的方向，两种情况都沿着它走，只是每一步的长度变成了 $\Delta$ 倍。例如 $\Delta=0.7$，走 10 步大约相当于准确的 judge 走 7 步。什么时候停下来也一样：都要等到 $\nabla p=0$，也就是 $p$ 到 1、没有可以再提高的地方。

所以 judge 出错的影响，平均来看就是给每一步乘了一个 $\Delta$：

* **$\Delta>0$：方向不变，只是变慢。** 模型仍然朝答对的方向走，最后还是会学到全对，只是速度变成原来的 $\Delta$ 倍。
* **FP 和 FN 的代价一样。** 更新只看两者之和，多 10% 的 FP 和多 10% 的 FN 没有区别。
* **$\Delta=0$ 时学不到东西，$\Delta<0$ 时会学反。** 不过这需要 $\mathrm{FP}+\mathrm{FN}\ge1$，也就是 judge 不比随机猜更好。

## 3. GRPO

GRPO（[Shao et al. 2024](https://arxiv.org/abs/2402.03300)）只改了公式里的一项：把 $R$ 换成组内标准化之后的 $A$。对同一个输入采样一组输出，然后

$$
A=\frac{R-\text{组内均值}}{\text{组内标准差}} .
$$

组足够大时，组内均值接近一个常数 $m$，组内标准差接近一个常数 $s$。下面先把它们代进更新，再算它们是多少。

**第一步，把 $A$ 拆成两项。** $A=\dfrac{R-m}{s}$，所以

$$
\mathbb E\big[A\,\nabla\log\pi_\theta(a)\big]
=\frac1s\,\mathbb E\big[R\,\nabla\log\pi_\theta(a)\big]-\frac ms\,\mathbb E\big[\nabla\log\pi_\theta(a)\big].
$$

**第二步，分别算这两项。** 第一项里的期望就是第 2 节的结果 $\Delta\,\nabla p$。第二项是 0，原因和减去 $V$ 时一样：$\mathbb E[\nabla\log\pi]=\nabla\sum_a\pi_\theta(a)=\nabla 1=0$。所以

$$
\mathbb E\big[A\,\nabla\log\pi_\theta(a)\big]=\frac{\Delta}{s}\,\nabla p .
$$

和 policy gradient 相比，只多除了一个 $s$。

**第三步，算均值 $m$。** 奖励只有 0 和 1，所以均值就是得 1 分的比例。答对的占 $p$，其中 $1-\mathrm{FN}$ 得 1 分；答错的占 $1-p$，其中 $\mathrm{FP}$ 得 1 分：

$$
m=p\,(1-\mathrm{FN})+(1-p)\,\mathrm{FP}.
$$

**第四步，算标准差 $s$。** 方差等于平方的平均减去平均的平方。$R$ 只取 0 和 1，所以 $R^2=R$，平方的平均也是 $m$：

$$
s^2=\mathbb E[R^2]-\big(\mathbb E[R]\big)^2=m-m^2=m(1-m),
\qquad
s=\sqrt{m(1-m)} .
$$

更新仍然是一个数乘以 $\nabla p$。和第 2 节一样，只要 $\Delta>0$，方向和终点就不变，变的是每一步的长度，也就是速度。不同的是，这个数从 $\Delta$ 变成了 $\Delta/s$，而 $s$ 也受 FP 和 FN 影响。

judge 准确时，$\Delta=1$，$m=p$，标准差是 $s_0=\sqrt{p(1-p)}$，更新是 $\frac{1}{s_0}\nabla p$。两者相除，就是更新变成了原来的多少倍：

$$
\frac{\Delta/s}{1/s_0}=\Delta\cdot\frac{s_0}{s}.
$$

代入几个 $p$：

<div class="table-scroll" role="region" aria-label="GRPO 的相对更新大小" tabindex="0">

| 模型当前的 $p$ | 只有 $\mathrm{FP}=0.3$ | 只有 $\mathrm{FN}=0.3$ |
| :--- | ---: | ---: |
| 0.1 | 0.43 | 0.82 |
| 0.5 | 0.73 | 0.73 |
| 0.9 | 0.82 | 0.43 |

</div>

例如 $p=0.9$、只有 $\mathrm{FN}=0.3$ 时，$m=0.63$，$s\approx0.48$；准确的 judge 有 $s_0=0.3$，所以是 $0.7\times0.3/0.48\approx0.43$ 倍。这是组很大时的结果，每组 16 个样本时，0.43 和 0.82 变成 0.49 和 0.76，趋势相同。

Policy gradient 在这里每一格都是 0.70。GRPO 则要看模型现在答对多少，也就是 $p$ 有多大：

* **$p$ 小的时候，FP 更拖慢训练。** 大多数输出还是错的。准确的 judge 几乎全给 0 分，$s_0$ 很小，更新会被放大；有 FP 时，很多错误输出也得 1 分，$s$ 变大，就没有这种放大。
* **$p$ 大的时候，FN 更拖慢训练。** 大多数输出已经对了。准确的 judge 几乎全给 1 分，$s_0$ 也很小；有 FN 时，很多正确输出得 0 分，$s$ 降不下来。

训练中 $p$ 从小变大，所以前期是 FP 更慢，后期是 FN 更慢。这是从公式推出来的，第 6.1 节用实验核对，确实如此。

所以 FP 和 FN 的代价在 GRPO 里不再处处相同，但不加 KL 时，它们都只影响速度，不影响终点。

## 4. DiffusionNFT

Diffusion 和 flow 模型的 $\log\pi$ 不好算，所以 DiffusionNFT（[Zheng et al. 2025](https://arxiv.org/abs/2509.16117)）换了一个思路：不用 $\nabla\log\pi$，直接改模型预测的速度 $v$。

先用旧模型 $v_{\text{old}}$ 生成一批样本并打分，奖励是 $r\in[0,1]$。然后给样本加噪，算出它对应的目标速度 $u$。loss 是

$$
\ell(v)=r\,\big\|v-u\big\|^2+(1-r)\,\big\|(2v_{\text{old}}-v)-u\big\|^2 .
$$

$r=1$ 时，$v$ 被拉向这个样本；$r=0$ 时，被拉向样本的是 $v$ 关于 $v_{\text{old}}$ 的对称点，所以 $v$ 自己会被推远。论文里还有一个步长参数，这里取 1。

更新一步之后 $v$ 会到哪里？对 $v$ 求导，令其为零。第二项里 $v$ 前面是负号，所以求导后也带负号：

$$
r\,(v-u)-(1-r)\,(2v_{\text{old}}-v-u)=0 .
$$

把 $v$ 移到一边，它的系数是 $r+(1-r)=1$：

$$
v=r\,u+(1-r)(2v_{\text{old}}-u)=v_{\text{old}}+(2r-1)(u-v_{\text{old}}).
$$

这是一个样本的结果。对所有样本取平均：

$$
v^*=v_{\text{old}}+\mathbb E\big[(2r-1)(u-v_{\text{old}})\big].
$$

它和 policy gradient 的结构很像：每个样本给一个方向 $u-v_{\text{old}}$，奖励决定权重。$r=1$ 是靠近，$r=0$ 是远离，$r=\tfrac12$ 是不动。

### 把会出错的奖励代进去

在加噪后的某一点上，设来自答对样本的比例是 $q$，答对和答错样本的平均目标速度分别是 $u_{\text{对}}$ 和 $u_{\text{错}}$。

**第一步，把答对和答错的样本分开。** 答对时 $r$ 平均是 $1-\mathrm{FN}$，所以 $2r-1$ 平均是 $1-2\,\mathrm{FN}$。答错时 $r$ 平均是 $\mathrm{FP}$，所以 $2r-1$ 平均是 $2\,\mathrm{FP}-1$。于是

$$
v^*-v_{\text{old}}
=\underbrace{q\,(1-2\,\mathrm{FN})(u_{\text{对}}-v_{\text{old}})}_{\text{答对的样本}}
+\underbrace{(1-q)(2\,\mathrm{FP}-1)(u_{\text{错}}-v_{\text{old}})}_{\text{答错的样本}} .
$$

**第二步，单独拿出旧模型的误差。** 样本是旧模型自己生成的。加噪之后，这一点上所有样本的平均目标速度是

$$
\bar u=q\,u_{\text{对}}+(1-q)\,u_{\text{错}} .
$$

一个完全准确的模型，在这一点上就应该预测 $\bar u$。旧模型是训练出来的神经网络，实际预测的 $v_{\text{old}}$ 会差一点。这个差就是旧模型的误差：

$$
\text{误差}=\bar u-v_{\text{old}}=\text{应该预测的}-\text{实际预测的}.
$$

它和 judge 无关，judge 完全准确时也存在。把 $v_{\text{old}}=\bar u-\text{误差}$ 代进两个括号：

$$
\begin{aligned}
u_{\text{对}}-v_{\text{old}}&=(1-q)(u_{\text{对}}-u_{\text{错}})+\text{误差},\\
u_{\text{错}}-v_{\text{old}}&=-q\,(u_{\text{对}}-u_{\text{错}})+\text{误差} .
\end{aligned}
$$

**第三步，代回去，合并同类项。** $u_{\text{对}}-u_{\text{错}}$ 前面的系数是

$$
q(1-q)\big[(1-2\,\mathrm{FN})-(2\,\mathrm{FP}-1)\big]=2\Delta\,q(1-q).
$$

误差前面的系数是 $q(1-2\,\mathrm{FN})+(1-q)(2\,\mathrm{FP}-1)=2\bar r-1$，其中 $\bar r=q(1-\mathrm{FN})+(1-q)\mathrm{FP}$ 是这一点上的平均奖励。所以

$$
v^*-v_{\text{old}}=\underbrace{2\Delta\,q(1-q)\,(u_{\text{对}}-u_{\text{错}})}_{\text{从错的走向对的}}+\underbrace{(2\bar r-1)\cdot\text{误差}}_{\text{修正或放大误差}} .
$$

**第一项和 policy gradient 一样，只是乘了一个 $\Delta$。** 方向不变，FP 和 FN 代价相同。

**第二项是 NFT 独有的。** 旧模型总有一点误差，它是变小还是变大，取决于平均奖励 $\bar r$。例如应该预测 1，旧模型预测了 0.9，误差是 0.1。只看第二项：

* **$\bar r>\tfrac12$，误差变小。** $\bar r=0.8$ 时，更新是 $0.6\times0.1=0.06$，预测变成 0.96，误差只剩 0.04。
* **$\bar r<\tfrac12$，误差变大。** $\bar r=0.35$ 时，更新是 $-0.3\times0.1=-0.03$，预测变成 0.87，误差变成 0.13。一轮一轮累积下去，模型可能崩掉。

所以 **FN 比 FP 危险，因为它会压低平均奖励**。先忽略不同噪声点的差别，用整体的 $p$ 代替 $q$：$\mathrm{FN}=0.3$ 时 $\bar r=0.7p$，要到 $p>0.71$ 才离开危险区；$\mathrm{FP}=0.3$ 时 $\bar r=0.3+0.7p$，$p>0.29$ 就离开了。

论文的做法是先像 GRPO 那样在组内标准化，再把结果映射到 $[0,1]$。这样每组的平均 $r$ 都在 $\tfrac12$ 附近，第二项平均来看就接近零。

## 5. 加入 KL

只要训练稳定，上面三种方法的终点都是全对。实际训练常会加一个 KL 惩罚，不让模型离原来的 $\pi_{\text{ref}}$ 太远。这时有两股力：奖励往前推，KL 往回拉，终点就是两者平衡的地方。judge 出错削弱了推力，所以**现在受影响的不只是速度，还有终点**。

### Policy gradient

目标是最大化 $\mathbb E[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$，写成求和：

$$
\sum_a \pi(a)\Big[(a\text{ 的平均奖励})-\beta\log\frac{\pi(a)}{\pi_{\text{ref}}(a)}\Big].
$$

**第一步，求最优的 $\pi$。** 对每个 $\pi(a)$ 求导。因为所有概率加起来必须是 1，最优时各个 $a$ 的导数都等于同一个常数，所以

$$
(a\text{ 的平均奖励})-\beta\log\frac{\pi^*(a)}{\pi_{\text{ref}}(a)}=\text{常数}
\quad\Longrightarrow\quad
\pi^*(a)=\frac1Z\,\pi_{\text{ref}}(a)\,e^{(a\text{ 的平均奖励})/\beta},
$$

$Z$ 是让概率加起来等于 1 的常数。

**第二步，把答对和答错的分别加起来。** 答对的平均奖励都是 $1-\mathrm{FN}$，答错的都是 $\mathrm{FP}$：

$$
p^*=\frac1Z\,p_{\text{ref}}\,e^{(1-\mathrm{FN})/\beta},
\qquad
1-p^*=\frac1Z\,(1-p_{\text{ref}})\,e^{\mathrm{FP}/\beta}.
$$

**第三步，两式相除。** $Z$ 消掉，指数相减正好是 $1-\mathrm{FN}-\mathrm{FP}=\Delta$：

$$
\frac{p^*}{1-p^*}=\frac{p_{\text{ref}}}{1-p_{\text{ref}}}\;e^{\Delta/\beta}.
$$

例如 $p_{\text{ref}}=0.15$、$\beta=0.2$，准确的 judge 最后到 $p^*=0.96$；$\Delta=0.7$ 时只到 0.85。judge 出错，相当于把 KL 系数从 $\beta$ 放大到 $\beta/\Delta$。FP 和 FN 的影响仍然相同。

### GRPO

奖励的推力在第 3 节算过，是 $\frac{\Delta}{s}\nabla p$。再算 KL 的拉力。只看答对和答错两类的概率，KL 是

$$
\mathrm{KL}=p\log\frac{p}{p_{\text{ref}}}+(1-p)\log\frac{1-p}{1-p_{\text{ref}}} .
$$

对 $p$ 求导，得到

$$
\nabla\mathrm{KL}=\left(\log\frac{p}{1-p}-\log\frac{p_{\text{ref}}}{1-p_{\text{ref}}}\right)\nabla p .
$$

终点是推力等于拉力的地方，也就是 $\frac{\Delta}{s}\nabla p=\beta\,\nabla\mathrm{KL}$。两边约掉 $\nabla p$：

$$
\frac{\Delta}{s}=\beta\left(\log\frac{p^*}{1-p^*}-\log\frac{p_{\text{ref}}}{1-p_{\text{ref}}}\right).
$$

注意 $s$ 也要用终点处的 $p^*$ 来算。

第 3 节说过，后期 FN 会让 $s$ 降不下来，推力更弱，所以 **FN 让终点退得更多**。取 $p_{\text{ref}}=0.15$、$\beta=0.5$，按这个公式，$\mathrm{FN}=0.3$ 时只到 0.74，而准确的 judge 和 $\mathrm{FP}=0.3$ 时仍会学到全对。每组只有 16 个样本时，三者分别是 0.71、0.996 和 0.95，排序相同。

### NFT

NFT 的 KL 是给 loss 加一项 $\beta\|v-v_{\text{ref}}\|^2$，$v_{\text{ref}}$ 是原模型预测的速度。和第 4 节一样求导，多出一项 $\beta(v-v_{\text{ref}})$。取平均后，前两项合起来就是 $v-v^*$，其中 $v^*$ 是第 4 节不加 KL 时的结果：

$$
(v-v^*)+\beta\,(v-v_{\text{ref}})=0
\quad\Longrightarrow\quad
v=\frac{v^*+\beta\,v_{\text{ref}}}{1+\beta}.
$$

所以加了 KL，就是把 $v^*$ 和 $v_{\text{ref}}$ 做加权平均，每次更新都被往原模型拉一点。judge 出错时，$v^*$ 里从错的走向对的那一项乘了 $\Delta$，推力变小，而拉力没有变，所以终点同样会后退。这里没有像前面那样简单的 $p^*$ 公式，后退多少要看实验。

## 6. 实验

用一个小的 flow 模型在 MNIST 上验证。任务是让模型只画数字 3，画对得 1 分，再按 FP 和 FN 随机翻转奖励。一开始模型约有 15% 的概率画出 3。比较 Flow-GRPO（[Liu et al. 2025](https://arxiv.org/abs/2505.05470)）和 NFT，每组 16 个样本，都用 AdamW。

不加 KL 时，关于终点的两个预测成立：FP 和 FN 单独为 0.3 时，Flow-GRPO 和标准化的 NFT 最后仍有约 95% 以上画对；$\Delta<0$ 时则会学反，3 越画越少。下面是四个更值得注意的结果。

### 6.1 GRPO 前期 FP 更慢，后期 FN 更慢

第 3 节从公式推出了这个结论，这里看它是不是真的。把训练按画出 3 的比例 $p$ 分成三段，比较每一段用了多少次迭代。表里是准确 judge 的迭代数除以有错误时的迭代数，越小表示越慢：

<div class="table-scroll" role="region" aria-label="Flow-GRPO 每个阶段的相对速度" tabindex="0">

| Flow-GRPO 的阶段 | $\mathrm{FP}=0.3$ 理论 | $\mathrm{FP}=0.3$ 实测 | $\mathrm{FN}=0.3$ 理论 | $\mathrm{FN}=0.3$ 实测 |
| :--- | ---: | ---: | ---: | ---: |
| 前期，$p$ 从开始到 0.5 | 0.63 | 0.69 | 0.77 | 0.81 |
| 中期，$p$ 从 0.5 到 0.8 | 0.76 | 0.88 | 0.66 | 0.76 |
| 后期，$p$ 从 0.8 到 0.95 | 0.75 | 0.86 | 0.49 | 0.52 |

</div>

理论按每组 16 个样本计算，实测是两个种子的平均。前期 FP 更慢，后期 FN 更慢，两个种子都是这样。标准化的 NFT 在前期和中期也有同样的趋势，后期两个种子不一致，还不能下结论。

**Adam 有没有影响？** 实测每一格都比理论快一点，一个可能的原因是 Adam。理论假设步长和梯度大小成正比，而 Adam 会除以梯度自身的大小。它能抵消多少减速，**取决于梯度本身的噪声有多大**。

只看一个参数。设准确 judge 的平均梯度是 $g$，judge 出错后变成 $\Delta g$。每一步只用一小批样本，所以梯度还会随机波动，波动的标准差记作 $\sigma$。Adam 的步长大约是平均梯度除以梯度平方平均的根号：

$$
\text{步长}\approx\eta\,\frac{\Delta g}{\sqrt{(\Delta g)^2+\sigma^2}} .
$$

* **波动很小**，$\sigma\ll\Delta g$：分子分母里的 $\Delta g$ 约掉，步长约为 $\eta$，几乎不变慢。
* **波动很大**，$\sigma\gg\Delta g$：分母约为 $\sigma$，步长和 $\Delta$ 成正比，又回到理论的速度。

例如 $\Delta=0.7$，和准确的 judge 相比，$\sigma=0$ 时步长是 1 倍，$\sigma=g$ 时是 0.81 倍，$\sigma=3g$ 时是 0.72 倍，已经接近理论的 0.7。

实测只比理论快一点，和波动较大的情况相符。但这些实验没有记录 $\sigma$，也没有用 SGD 对比过，**所以还不能确定是 Adam 的作用**。

### 6.2 FN 会让不做标准化的 NFT 崩掉

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-curves-mobile.svg" /><img src="/figures/rn-mnist-curves.svg" alt="Flow-GRPO、标准化奖励的 DiffusionNFT 和原始奖励的 DiffusionNFT 在 300 次迭代中 3 的占比。大多数曲线升向 1，FP 和 FN 都是 0.3 时最慢。原始奖励的 DiffusionNFT 在 FN=0.3 下停在 0.6 附近，随后崩到约 0.05。" width="1300" height="400" loading="lazy" /></picture>
<figcaption>图 1. 画出 3 的比例。左：Flow-GRPO；中：标准化奖励的 NFT；右：直接用 0/1 奖励的 NFT。细线为单个种子，粗线为平均。</figcaption>
</figure>

右图里，直接用 0/1 奖励时，$\mathrm{FP}=0.3$ 没有问题，$\mathrm{FN}=0.3$ 却先升到约 0.6，然后崩成空白图像。这正是第 4 节的第二项：$\bar r$ 长时间低于 $\tfrac12$。

另外用 3 个种子单独验证：原始奖励 3 次全部崩掉；只把每组奖励的均值移到 $\tfrac12$，3 次都没有崩。

### 6.3 加 KL 后，judge 出错会让结果变差

不加 KL 时，FP 和 FN 单独为 0.3，最后都能画对约 95% 以上。加了 KL 就不一样了。下面是训练 300 次时画出 3 的比例：

<div class="table-scroll" role="region" aria-label="加 KL 后画出 3 的比例" tabindex="0">

| 加 KL，训练 300 次 | 准确的 judge | $\mathrm{FP}=0.3$ | $\mathrm{FN}=0.3$ |
| :--- | ---: | ---: | ---: |
| Flow-GRPO（$\beta=0.04$） | 0.95 | 0.86 | 0.80 |
| 标准化 NFT（$\beta=0.1$） | 0.91 | 0.71 | 0.75 |

</div>

两种方法都因为 judge 出错而变差。Flow-GRPO 里 FN 更差，和第 5 节的预测一致。不过有错误时，300 次的曲线还在缓慢上升，所以这些数还不是最终的终点，只能看出方向。

### 6.4 judge 偏爱某一种错误

前面都假设 FP 不随内容变化，也就是每种错误答案的平均奖励都一样。如果 judge 偏爱某一种错误呢？我让 judge 有 90% 的概率把 8 当成 3，其他数字都不会认错，同时 $\mathrm{FN}=0.3$。这时平均奖励是：

* 画 3 得 0.7 分；
* 画 8 得 0.9 分；
* 画其他数字得 0 分。

结果 Flow-GRPO、标准化和不标准化的 NFT 都转去画 8，最后占 83% 到 98%。

**为什么和前面的结论不一样？** 回到第 2 节推导的第二步，那里还没有用到任何假设：

$$
\sum_a (a\text{ 的平均奖励})\cdot\nabla\pi_\theta(a)=\nabla\Big[\sum_a \pi_\theta(a)\cdot(a\text{ 的平均奖励})\Big].
$$

方括号里是模型的平均得分。也就是说，policy gradient 提高的一直是**平均得分**，不是答对的概率 $p$。

**错误答案得分都一样时，两者是一回事。** 每种错误答案平均都得 $\mathrm{FP}$ 分，模型的平均得分是

$$
p\,(1-\mathrm{FN})+(1-p)\,\mathrm{FP}=\mathrm{FP}+\Delta\,p .
$$

$p$ 是真的答对的概率，这里就是画出 3 的概率，不是得 1 分的概率。式子里只有 $p$ 会随训练变化，所以想提高得分，唯一的办法是更常画出 3。例如 $\mathrm{FP}=0.1$、$\mathrm{FN}=0.3$，平均得分是 $0.1+0.6p$：画对 20% 时得 0.22 分，画对 80% 时得 0.58 分。

**judge 偏爱 8 时，两者分开了。** 多画 8 也能提高得分，不需要画对。全画 3 平均得 0.7 分，全画 8 平均得 0.9 分，得分最高的是全画 8，模型就往那里走。

训练过程也能看出来。以 Flow-GRPO 的一次训练为例：

<div class="table-scroll" role="region" aria-label="judge 偏爱 8 时 3 和 8 的比例" tabindex="0">

| 迭代次数 | 画 3 的比例 | 画 8 的比例 |
| ---: | ---: | ---: |
| 0 | 0.17 | 0.10 |
| 50 | 0.26 | 0.28 |
| 100 | 0.16 | 0.67 |
| 300 | 0.01 | 0.98 |

</div>

一开始大多数图都得 0 分，3 和 8 都比平均好，所以一起变多。等其他数字变少，就只剩 3 和 8 在比，8 的分更高，3 又被挤掉了。

反过来，如果画 8 得 0.7 分，画 3 得 1 分，三种算法最后仍然画 3。所以 judge 会不会把 RL 带偏，**关键不在于它错得多不多，而在于有没有哪种错误答案的平均分比正确答案还高**。

## 7. 小结

<div class="table-scroll" role="region" aria-label="三种方法的比较" tabindex="0">

| 方法 | 改了什么 | 不加 KL | 加 KL |
| :--- | :--- | :--- | :--- |
| Policy gradient | $R\,\nabla\log\pi$ | 终点不变，速度乘以 $\Delta$ | 终点后退，相当于 $\beta$ 变成 $\beta/\Delta$ |
| GRPO | $R$ 换成组内标准化的 $A$ | 终点不变，前期 FP 更慢，后期 FN 更慢 | 终点后退，FN 退得更多 |
| NFT | 不用 $\nabla\log\pi$，直接改速度 | 标准化后和前两者相近；不标准化时 FN 会让它崩掉 | 终点后退 |

</div>

这些实验都是 MNIST 上的小实验，在大模型上是否成立还不知道。代码和数据在 [`experiments/reward_noise_mnist`](https://github.com/daiyixiang666/daiyixiang666.github.io/tree/main/experiments/reward_noise_mnist)。

## 引用

引用本文请用：

> Dai, Yixiang. (Dec 2026). [Judge 有 bias 时的强化学习](https://daiyixiang666.github.io/zh/posts/when-the-reward-model-lies/).

```bibtex
@article{dai2026biasedjudge,
  title  = "Judge 有 bias 时的强化学习",
  author = "Dai, Yixiang",
  year   = "2026",
  month  = "Dec",
  url    = "https://daiyixiang666.github.io/zh/posts/when-the-reward-model-lies/"
}
```

## 参考

[1] Shao et al. ["DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models."](https://arxiv.org/abs/2402.03300) arXiv:2402.03300 (2024).

[2] Zheng et al. ["DiffusionNFT: Online Diffusion Reinforcement with Forward Process."](https://arxiv.org/abs/2509.16117) arXiv:2509.16117 (2025).

[3] Liu et al. ["Flow-GRPO: Training Flow Matching Models via Online RL."](https://arxiv.org/abs/2505.05470) arXiv:2505.05470 (2025).
