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

因此下面算平均更新时，直接用 $R$ 就可以。现在把会出错的 $R$ 代进去。设模型答对的概率是 $p$，把答对和答错的样本分开算：

$$
\begin{aligned}
\mathbb E\big[R\,\nabla\log\pi_\theta(a)\big]
&=\underbrace{(1-\mathrm{FN})\,\nabla p}_{\text{答对的样本}}+\underbrace{\mathrm{FP}\,\nabla(1-p)}_{\text{答错的样本}}\\
&=(1-\mathrm{FN}-\mathrm{FP})\,\nabla p\\
&=\Delta\,\nabla p .
\end{aligned}
$$

第一行用了 $\pi\,\nabla\log\pi=\nabla\pi$：把所有答对的输出加起来，得到的就是 $\nabla p$。

judge 完全准确时，更新方向是 $\nabla p$。所以 judge 出错的影响，平均来看只是给更新乘了一个 $\Delta$：

* **$\Delta>0$：方向不变，只是变慢。** 模型仍然朝答对的方向走，最后还是会学到全对，只是速度变成原来的 $\Delta$ 倍。
* **FP 和 FN 的代价一样。** 更新只看两者之和，多 10% 的 FP 和多 10% 的 FN 没有区别。
* **$\Delta=0$ 时学不到东西，$\Delta<0$ 时会学反。** 不过这需要 $\mathrm{FP}+\mathrm{FN}\ge1$，也就是 judge 不比随机猜更好。

接下来看 GRPO 和 NFT。GRPO 不训练 value model，而是用同一组样本的平均奖励代替 $V$，再除以组内标准差。NFT 则不再用 $\nabla\log\pi$。这三条结论还成立吗？（后面几节正在重写。）
