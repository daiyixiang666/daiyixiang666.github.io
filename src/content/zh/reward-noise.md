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

把答对和答错的样本分开算：

$$
\begin{aligned}
\mathbb E\big[R\,\nabla\log\pi_\theta(a)\big]
&=\underbrace{(1-\mathrm{FN})\,\nabla p}_{\text{答对的样本}}+\underbrace{\mathrm{FP}\,\nabla(1-p)}_{\text{答错的样本}}\\
&=(1-\mathrm{FN}-\mathrm{FP})\,\nabla p\\
&=\Delta\,\nabla p .
\end{aligned}
$$

第一行用了 $\pi\,\nabla\log\pi=\nabla\pi$，所以对答对的输出求和，得到的就是 $\nabla p$。

judge 完全准确时，更新方向是 $\nabla p$。所以 judge 出错的影响，平均来看只是给更新乘了一个 $\Delta$：

* **$\Delta>0$：方向不变，只是变慢。** 模型仍然朝答对的方向走，最后还是会学到全对，只是速度变成原来的 $\Delta$ 倍。
* **FP 和 FN 的代价一样。** 更新只看两者之和，多 10% 的 FP 和多 10% 的 FN 没有区别。
* **$\Delta=0$ 时学不到东西，$\Delta<0$ 时会学反。** 不过这需要 $\mathrm{FP}+\mathrm{FN}\ge1$，也就是 judge 不比随机猜更好。

## 3. GRPO

GRPO（[Shao et al. 2024](https://arxiv.org/abs/2402.03300)）只改了公式里的一项：把 $R$ 换成组内标准化之后的 $A$。对同一个输入采样一组输出，然后

$$
A=\frac{R-\text{组内均值}}{\text{组内标准差}} .
$$

减去组内均值，作用和减去 $V$ 一样，不改变平均更新。真正的变化来自除以标准差。组足够大时，标准差接近一个常数 $s$，可以直接提出来：

$$
\mathbb E\big[A\,\nabla\log\pi_\theta(a)\big]=\frac{\Delta}{s}\,\nabla p,
\qquad
s=\sqrt{m(1-m)} .
$$

其中 $m=p\,(1-\mathrm{FN})+(1-p)\,\mathrm{FP}$，是这组样本得 1 分的比例。

$s$ 是正数，所以只要 $\Delta>0$，方向仍然不变，最后还是会学到全对。变的是速度，因为 $s$ 本身也受 FP 和 FN 影响。把上面的公式代进去，和准确的 judge 相比，更新大小是原来的多少倍：

<div class="table-scroll" role="region" aria-label="GRPO 的相对更新大小" tabindex="0">

| 模型当前的 $p$ | 只有 $\mathrm{FP}=0.3$ | 只有 $\mathrm{FN}=0.3$ |
| :--- | ---: | ---: |
| 0.1 | 0.43 | 0.82 |
| 0.5 | 0.73 | 0.73 |
| 0.9 | 0.82 | 0.43 |

</div>

例如 $p=0.9$、只有 $\mathrm{FN}=0.3$ 时，$m=0.63$，$s\approx0.48$；准确的 judge 有 $s=0.3$，所以是 $0.7\times0.3/0.48\approx0.43$ 倍。这是组很大时的结果，每组 16 个样本时，0.43 和 0.82 变成 0.49 和 0.76，趋势相同。

Policy gradient 在这里每一格都是 0.70。GRPO 则和训练阶段有关：

* **前期 FP 更拖慢训练。** 大多数输出还是错的，FP 会让很多错误输出也得 1 分。
* **后期 FN 更拖慢训练。** 大多数输出已经对了，FN 会让很多正确输出得 0 分。准确的 judge 这时几乎全给 1 分，$s$ 很小，更新会被放大；有 FN 时 $s$ 降不下来，就没有这种放大。

所以 FP 和 FN 的代价在 GRPO 里不再处处相同，但不加 KL 时，它们都只影响速度，不影响终点。

## 4. DiffusionNFT

Diffusion 和 flow 模型的 $\log\pi$ 不好算，所以 DiffusionNFT（[Zheng et al. 2025](https://arxiv.org/abs/2509.16117)）换了一个思路：不用 $\nabla\log\pi$，直接改模型预测的速度 $v$。

先用旧模型 $v_{\text{old}}$ 生成一批样本并打分，奖励是 $r\in[0,1]$。然后给样本加噪，算出它对应的目标速度 $u$。loss 是

$$
\ell(v)=r\,\big\|v-u\big\|^2+(1-r)\,\big\|(2v_{\text{old}}-v)-u\big\|^2 .
$$

$r=1$ 时，$v$ 被拉向这个样本；$r=0$ 时，被拉向样本的是 $v$ 关于 $v_{\text{old}}$ 的对称点，所以 $v$ 自己会被推远。论文里还有一个步长参数，这里取 1。

对 $v$ 求导并令其为零，得到

$$
v^*=v_{\text{old}}+\mathbb E\big[(2r-1)(u-v_{\text{old}})\big].
$$

它和 policy gradient 的结构很像：每个样本给一个方向 $u-v_{\text{old}}$，奖励决定权重。$r=1$ 是靠近，$r=0$ 是远离，$r=\tfrac12$ 是不动。

### 把会出错的奖励代进去

在加噪后的某一点上，设来自答对样本的比例是 $q$，答对和答错样本的平均目标速度分别是 $u_{\text{对}}$ 和 $u_{\text{错}}$。答对时 $r$ 平均是 $1-\mathrm{FN}$，答错时平均是 $\mathrm{FP}$，代入后整理得到

$$
v^*-v_{\text{old}}=\underbrace{2\Delta\,q(1-q)\,(u_{\text{对}}-u_{\text{错}})}_{\text{从错的走向对的}}+\underbrace{(2\bar r-1)\,\varepsilon}_{\text{放大或修正误差}} .
$$

其中 $\bar r=q(1-\mathrm{FN})+(1-q)\mathrm{FP}$ 是这一点上的平均奖励，$\varepsilon=\mathbb E[u]-v_{\text{old}}$ 是旧模型对自己样本的拟合误差。

**第一项和 policy gradient 一样，只是乘了一个 $\Delta$。** 方向不变，FP 和 FN 代价相同。

**第二项是 NFT 独有的。** 旧模型完全准确时 $\varepsilon=0$，这一项不存在，但实际训练中总有误差：

* $\bar r>\tfrac12$ 时，更新朝着减小误差的方向走。
* $\bar r<\tfrac12$ 时，更新把误差推得更大，一轮一轮累积，模型可能崩掉。

所以 **FN 比 FP 危险，因为它会压低平均奖励**。先忽略不同噪声点的差别，用整体的 $p$ 代替 $q$：$\mathrm{FN}=0.3$ 时 $\bar r=0.7p$，要到 $p>0.71$ 才离开危险区；$\mathrm{FP}=0.3$ 时 $\bar r=0.3+0.7p$，$p>0.29$ 就离开了。

论文的做法是先像 GRPO 那样在组内标准化，再把结果映射到 $[0,1]$。这样每组的平均 $r$ 都在 $\tfrac12$ 附近，第二项平均来看就接近零。

## 5. 加入 KL

只要训练稳定，上面三种方法的终点都是全对。实际训练常会加一个 KL 惩罚，不让模型离原来的 $\pi_{\text{ref}}$ 太远。这时有两股力：奖励往前推，KL 往回拉，终点就是两者平衡的地方。judge 出错削弱了推力，所以**现在受影响的不只是速度，还有终点**。

### Policy gradient

最大化 $\mathbb E[R]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$，最优解是 $\pi^*(a)\propto\pi_{\text{ref}}(a)\,e^{\mathbb E[R\mid a]/\beta}$。把答对和答错的概率相除：

$$
\frac{p^*}{1-p^*}=\frac{p_{\text{ref}}}{1-p_{\text{ref}}}\;e^{\Delta/\beta}.
$$

例如 $p_{\text{ref}}=0.15$、$\beta=0.2$，准确的 judge 最后到 $p^*=0.96$；$\Delta=0.7$ 时只到 0.85。judge 出错，相当于把 KL 系数从 $\beta$ 放大到 $\beta/\Delta$。FP 和 FN 的影响仍然相同。

### GRPO

推力变成 $\Delta/s$，终点满足

$$
\frac{\Delta}{s}=\beta\left(\log\frac{p^*}{1-p^*}-\log\frac{p_{\text{ref}}}{1-p_{\text{ref}}}\right).
$$

第 3 节说过，后期 FN 会让 $s$ 降不下来，推力更弱，所以 **FN 让终点退得更多**。取 $p_{\text{ref}}=0.15$、$\beta=0.5$，按这个公式，$\mathrm{FN}=0.3$ 时只到 0.74，而准确的 judge 和 $\mathrm{FP}=0.3$ 时仍会学到全对。每组只有 16 个样本时，三者分别是 0.71、0.996 和 0.95，排序相同。

### NFT

NFT 的 KL 是给 loss 加一项 $\beta\|v-v_{\text{ref}}\|^2$。它同样会把终点往回拉，但还带来一个新问题。加上这一项后，最优解里 $v_{\text{old}}$ 的系数是

$$
\frac{2(1-\bar r)}{1+\beta},
\qquad
\text{它大于 1 的条件是}\quad \bar r<\frac{1-\beta}{2}.
$$

系数大于 1，旧模型的误差就会一轮轮放大。组内标准化只保证每组**平均**的 $r$ 在 $\tfrac12$ 附近，不保证每个地方都是：

* **不加 KL**，模型最后几乎全对。一组全对时，每个样本都是 $r=\tfrac12$，没有问题。
* **加较强的 KL**，总会留下少量错误样本。一组里只有一两个错的时候，它们的 $r=0$，在它们附近误差会一直放大。

所以即使 judge 完全准确，标准化的 NFT 加较强的 KL 并训练很久，也可能失控。第 6 节会看到这个现象。

## 6. 实验

用一个小的 flow 模型在 MNIST 上验证。任务是让模型只画数字 3，画对得 1 分，再按 FP 和 FN 随机翻转奖励。一开始模型约有 15% 的概率画出 3。比较 Flow-GRPO（[Liu et al. 2025](https://arxiv.org/abs/2505.05470)）和 NFT，每组 16 个样本，都用 AdamW。

不加 KL 时，两个理论预测成立：FP 和 FN 单独为 0.3 时，Flow-GRPO 和标准化的 NFT 最后仍有约 95% 以上画对；$\Delta<0$ 时则会学反，3 越画越少。下面是四个和理论不完全一样、或者更值得注意的地方。

### 6.1 Flow-GRPO 变慢得比理论少

<div class="table-scroll" role="region" aria-label="相对速度" tabindex="0">

| 相对准确 judge 的速度 | 只有 $\mathrm{FP}=0.3$ | 只有 $\mathrm{FN}=0.3$ | 两者都是 0.3 |
| :--- | ---: | ---: | ---: |
| 理论（$\Delta$） | 0.70 | 0.70 | 0.40 |
| Flow-GRPO 实测 | 0.91 | 0.90 | 0.46 |
| 标准化 NFT 实测 | 0.78 | 0.79 | 0.41 |

</div>

只有一种错误时，Flow-GRPO 只慢了约 10%，而理论是 30%。两种错误同时出现时，结果又接近理论。

一个可能的原因是 Adam。理论假设步长和梯度大小成正比，但 Adam 会除以梯度自身的大小，梯度整体乘以 $\Delta$，步长不会同比例变小。错误更多时，梯度里的噪声占了主要部分，这种补偿就变弱了。**这个解释还没有验证**，需要换成 SGD 重跑一次。

### 6.2 FN 会让不做标准化的 NFT 崩掉

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-mnist-curves-mobile.svg" /><img src="/figures/rn-mnist-curves.svg" alt="Flow-GRPO、标准化奖励的 DiffusionNFT 和原始奖励的 DiffusionNFT 在 300 次迭代中 3 的占比。大多数曲线升向 1，FP 和 FN 都是 0.3 时最慢。原始奖励的 DiffusionNFT 在 FN=0.3 下停在 0.6 附近，随后崩到约 0.05。" width="1300" height="400" loading="lazy" /></picture>
<figcaption>图 1. 画出 3 的比例。左：Flow-GRPO；中：标准化奖励的 NFT；右：直接用 0/1 奖励的 NFT。细线为单个种子，粗线为平均。</figcaption>
</figure>

右图里，直接用 0/1 奖励时，$\mathrm{FP}=0.3$ 没有问题，$\mathrm{FN}=0.3$ 却先升到约 0.6，然后崩成空白图像。这正是第 4 节的第二项：$\bar r$ 长时间低于 $\tfrac12$。

另外用 3 个种子单独验证：原始奖励 3 次全部崩掉；只把每组奖励的均值移到 $\tfrac12$，3 次都没有崩。

### 6.3 加 KL 后，NFT 训练久了会失控

这组实验用准确的 judge 和标准化奖励，$\beta=0.1$，每种设置 3 个种子。训练到几百次迭代之后，模型突然快速偏离原来的模型。画出 3 的比例仍在 93% 左右，但部分图像已经有噪点，甚至接近空白，**只看准确率发现不了**。换成 Muon 也一样，只是时间不同。

第 5 节的解释是错误样本的 $r$ 太低，分界在 $(1-\beta)/2=0.45$。为了检验它，我给 $r$ 设一个下限：

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/rn-nft-floor-mobile.svg" /><img src="/figures/rn-nft-floor.svg" alt="左为 Muon，右为 AdamW，纵轴是相对原模型的偏离，对数坐标。不设下限和下限 0.3 时偏离都会快速上升，下限 0.3 更晚。下限 0.45 和 0.5 时一直在 0.02 以下。" width="1050" height="390" loading="lazy" /></picture>
<figcaption>图 2. 模型相对原模型的偏离（对数坐标）。不设下限（红）和下限 0.3（黄）都会失控，下限 0.45（绿）和 0.5（蓝）一直稳定。不设下限的只跑了 500 次。</figcaption>
</figure>

结果符合预测：下限 0.3 全部失控，0.45 和 0.5 全部稳定。但 0.3 和 0.45 之间没有测，公式预测的失控速度也和实测对不上。抬高下限也不适合当解决办法，因为正确率会掉到 0.6 到 0.7。更实用的是把 KL 算在原模型的样本上，或者后期降低学习率，正确率约为 0.9。

DiffusionNFT 官方用的 $\beta=10^{-4}$ 跑到 500 次没有这样失控，不过这么小的 KL 也几乎不起约束作用。

### 6.4 judge 偏爱某一种错误

前面都假设 FP 和 FN 不随内容变化。如果 judge 系统性地偏爱某一种错误，情况就不同了。我让 judge 有 90% 的概率把 8 当成 3，同时 $\mathrm{FN}=0.3$。于是画 8 平均得 0.9 分，画 3 只得 0.7 分。

结果三种算法（Flow-GRPO、标准化和不标准化的 NFT）都转去画 8，占 83% 到 98%。如果画 8 只得 0.7 分，画 3 得 1 分，它们最后仍然画 3。

所以 judge 会不会把 RL 带偏，**关键不在于它错得多不多，而在于有没有哪种错误答案的平均分比正确答案还高**。随机的错误主要让训练变慢；系统性的偏好会改变模型学到的东西。

## 7. 小结

<div class="table-scroll" role="region" aria-label="三种方法的比较" tabindex="0">

| 方法 | 改了什么 | 不加 KL | 加 KL |
| :--- | :--- | :--- | :--- |
| Policy gradient | $R\,\nabla\log\pi$ | 终点不变，速度乘以 $\Delta$ | 终点后退，相当于 $\beta$ 变成 $\beta/\Delta$ |
| GRPO | $R$ 换成组内标准化的 $A$ | 终点不变，前期 FP 更慢，后期 FN 更慢 | 终点后退，FN 退得更多 |
| NFT | 不用 $\nabla\log\pi$，直接改速度 | 标准化后和前两者相近；不标准化时 FN 会让它崩掉 | 终点后退，KL 较强时训练久了可能失控 |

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
