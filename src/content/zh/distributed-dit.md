---
tocDepth: 3
title: "DiT 的多机多卡训练：计算怎么切，状态怎么存"
description: "DP、TP、SP、PP、EP、FSDP 各自切了什么、要传多少数据，以及视频 DiT 为什么常用 FSDP 加序列并行。用 Wan 14B 的真实尺寸算账。"
---

训练一个 14B 的视频 DiT，先撞上的是显存。参数、梯度和 Adam 的状态加起来约 225 GB，一张 80 GB 的卡放不下。这还没算中间激活：[Wan 的技术报告](https://arxiv.org/abs/2503.20314)给出的数字是，序列长到 100 万个 token、每次只训一个样本时，14B DiT 的激活超过 8 TB。

这两笔账要用不同的办法解决。Wan 用 FSDP 存参数，用序列并行切激活，没有用 LLM 训练里常见的 TP。报告给的理由是序列并行的通信更少，但没有写出具体差多少。本文把每种并行切了什么、要传什么讲清楚，再用 Wan 14B 的真实尺寸把这笔账算出来。

文中带框的是主要结论，推导默认折叠，点开可看。

## 1. 先分清两件事

### 1.1 计算和状态

多卡训练要回答两个问题：

- **计算怎么切**：一次前向和反向的活，怎么分给几张卡一起干。
- **状态怎么存**：参数、梯度、优化器状态这些长期占着显存的东西，怎么分开放。

各种并行方法的名字很多，按这两个问题就能归好类。DiT 里的中间激活可以写成一个形状为 $[B,S,H]$ 的张量：$B$ 是样本数，$S$ 是 token 数，$H$ 是每个 token 的向量长度。再加上层数和专家数，能切的地方就这几个。

<div class="table-scroll" role="region" aria-label="并行方法分类表" tabindex="0">

| 方法 | 切什么 | 要传什么 | 主要解决 |
|---|---|---|---|
| [DP](#21-dp每张卡算不同的样本) | 样本 $B$ | 梯度 | 吞吐 |
| [FSDP / ZeRO](#22-fsdp参数分开存用的时候再拼) | 状态，不切计算 | 参数和梯度 | 参数放不下 |
| [TP](#31-tp切向量维度) | 向量维度 $H$ | 激活 | 单层太大 |
| [SP / CP](#32-序列并行切-token) | token $S$ | 激活 | 序列太长 |
| [PP](#41-pp按层切) | 层 | 相邻两段之间的激活 | 层数太多 |
| [EP](#42-ep按专家切) | 专家 | 被分配走的 token | MoE 专家太多 |

</div>

### 1.2 贯穿全文的例子

后面的数字都用同一个模型来算：Wan2.1 的文生视频 14B，生成 81 帧 720p 视频。

<div class="setup">

- 40 层，$H=5120$，FFN 宽度 13824，40 个 attention head（取自[官方配置](https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_t2v_14B.py)）。
- 81 帧、720×1280 的视频经过 VAE 压缩和切块，得到 $21\times45\times80=75{,}600$ 个 token。
- 计算和通信用 BF16，每个数 2 字节。参数、梯度、Adam 的两个动量用 FP32 存，每个参数共 16 字节。
- 1 GB 按 $10^9$ 字节算。

</div>

有两个数后面会反复用到。**一份激活** $[1,S,H]$ 是 $75{,}600\times5120\times2$ 字节，约 **774 MB**。**一层的参数**约 3.51 亿个，BF16 下约 **703 MB**。

### 1.3 五种通信

卡和卡之间传数据，基本就是下面五种方式。假设有 4 张卡：

<div class="table-scroll" role="region" aria-label="五种通信" tabindex="0">

| 通信 | 做什么 | 用在哪 |
|---|---|---|
| All-reduce | 每张卡有一份数，加起来，每张卡都拿到总和 | DP 的梯度，TP 的激活 |
| All-gather | 每张卡有 1/4，拼起来，每张卡都拿到全部 | FSDP 取参数 |
| Reduce-scatter | 加起来，但每张卡只拿总和的 1/4 | FSDP 的梯度 |
| All-to-all | 每张卡给其他每张卡各发一块不同的数据 | Ulysses，EP |
| 点对点 | A 发给 B | PP，Ring Attention |

</div>

All-reduce 等于先做 reduce-scatter，再做 all-gather，所以传的数据量是它们各自的两倍。

## 2. 状态怎么存

### 2.1 DP：每张卡算不同的样本

DP（data parallelism）最直接：每张卡放一份完整的模型，各算各的样本，反向结束后把梯度加起来取平均，再各自更新。因为大家的初始参数和梯度都一样，更新后的参数也一样。

它的通信很少，每步只同步一次梯度。问题是每张卡都要存完整的状态。14B 模型的状态是 $14.05\times10^9\times16$ 字节，约 225 GB，加多少张卡都不会变少。

### 2.2 FSDP：参数分开存，用的时候再拼

FSDP（fully sharded data parallel）保留 DP 的算法，只改存法。每张卡平时只存参数、梯度和优化器状态的一小份。算到某一层时：

1. **前向**：用 all-gather 把这一层的完整参数拼出来，算完就扔掉，只留自己那份。
2. **反向**：再拼一次，算出梯度。
3. **同步梯度**：用 reduce-scatter 把各卡的梯度加起来，每张卡只拿自己负责的那份，然后更新自己那份参数。

32 张卡分摊后，每张卡的状态从 225 GB 降到约 7 GB，另外要留出一到两层完整参数的临时空间。前向后是否扔掉完整参数可以选：[PyTorch FSDP2](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fully_shard.py) 默认对中间的层扔掉、反向时重新拼，对最外层保留。保留能省一次通信，代价是多占显存。

ZeRO 是同一个思路，按分摊的东西多少分成三级：ZeRO-1 只分优化器状态，ZeRO-2 加上梯度，ZeRO-3 再加上参数。FSDP 相当于 ZeRO-3。FSDP2 里的 2 指 PyTorch 的第二代实现，和 ZeRO-2 没有关系。

### 2.3 FSDP 没有解决什么

FSDP 不切计算。每张卡仍然要完整地算自己那个样本，激活一点没少。

用我们的例子看。即使开了 activation checkpointing，也就是每层只留输入、反向时重算中间结果，40 层的输入也有 $40\times774$ MB，约 31 GB。重算某一层时还要临时放下这层的全部中间结果。视频再长一倍，这些都跟着翻倍，加再多 FSDP 的卡也没用。

要减少激活，就得让几张卡合算同一个样本。

<figure>
<img src="/figures/dd-holds.svg" alt="四种方法下，4 张卡中的一张持有什么。DP：参数和激活都是完整的。FSDP：平时存四分之一参数，计算时用完整参数，激活完整。TP：参数始终只有四分之一，激活按向量维度切成四分之一。SP：参数完整，激活按 token 切成四分之一。" width="460" height="420" loading="lazy" style="max-width:480px;margin:auto" />
<figcaption>用 4 张卡时，其中一张卡手里有什么。蓝色是它持有的部分。TP 一行的激活指层内部的中间结果，层与层之间会重新变回完整的。DP 和 FSDP 的激活虽然完整，但每张卡是不同的样本。</figcaption>
</figure>

## 3. 一个样本怎么分给几张卡

### 3.1 TP：切向量维度

TP（tensor parallelism）把每个大矩阵切开，每张卡永远只存、只算自己那块。来自 [Megatron-LM](https://arxiv.org/abs/1909.08053) 的做法是两层一组：

- **第一个矩阵按输出切。** 输入 $X$ 每张卡都有完整的一份，第 $i$ 张卡算 $XW_i$，得到输出向量的一段。这一步不用通信。Q、K、V 投影和 FFN 的第一层这样切，每张卡正好分到几个完整的 head。
- **第二个矩阵按输入切。** 每张卡拿着上一步得到的那一段，乘自己那块矩阵，得到的是**总和的一部分**。必须把所有卡的结果加起来，才是正确的输出。Attention 的输出投影和 FFN 的第二层这样切。

第二步的求和就是 all-reduce，传的是完整大小的激活。Wan 的每层有 self-attention、cross-attention 和 FFN 三个模块，所以一次前向要做三次，每次的数据都是 774 MB。

TP 的好处是参数和计算一起切，单层再大也能放下。代价是通信量随 token 数增长，而且卡加得再多，每张卡要传的量也不会减少。

### 3.2 序列并行：切 token

另一个办法是切 $S$：每张卡只管一部分 token。FFN、LayerNorm 和各种线性投影都是逐个 token 算的，切开以后互不影响，不用通信。只有 self-attention 例外，因为每个 token 都要看到所有其他 token。处理它有两种办法。

**Ulysses** 在 attention 前后各换一次切法。[它](https://arxiv.org/abs/2309.14509)利用的是不同 head 之间互不依赖：进 attention 之前，用 all-to-all 把“部分 token、全部 head”换成“全部 token、部分 head”。这样每张卡都能独立算完自己那几个 head，算完再换回来。

<figure>
<img src="/figures/dd-ulysses.svg" alt="左边的方格按行上色：attention 之外，每张卡持有一部分 token 的全部 head。经过 All-to-All，右边的方格按列上色：attention 之内，每张卡持有全部 token 的一部分 head。" width="500" height="280" loading="lazy" style="max-width:560px;margin:auto" />
<figcaption>Ulysses 只是换了数据的切法，没有把数据复制成多份，所以传得少。限制是卡数要能整除 head 数。</figcaption>
</figure>

**Ring Attention** 不换切法。每张卡的 Q 留在原地，K 和 V 沿着一个环传，每收到一块就算一部分，转完一圈就看过了全部 token。它传的数据比 Ulysses 多，但每次只和邻居通信，而且可以一边算当前这块、一边传下一块，把通信时间藏在计算时间里。

Cross-attention 不用额外处理。文本只有几百个 token，每张卡都放一份完整的就行。

<div class="note">

**名字容易混。** Megatron 说的 sequence parallelism 是 TP 的一个附加优化，只切 LayerNorm 和 dropout 附近的激活。它把完整的序列并行叫 context parallelism（CP）。Ulysses 和 DiT 社区说的 SP 通常就是后者。本文的“序列并行”都指完整的那种。

</div>

### 3.3 算一笔账：为什么视频 DiT 偏爱 SP

现在可以回答开头的问题了。下图是一层做一次前向，每张卡要发出去多少数据。

<figure>
<img src="/figures/dd-bytes.svg" alt="每层一次前向，每张卡发送的数据量：TP 8 张卡 4.06 GB，Ring 8 张卡 1.35 GB，FSDP 32 张卡 0.68 GB，Ulysses 8 张卡 0.34 GB。" width="480" height="214" loading="lazy" style="max-width:560px;margin:auto" />
<figcaption>按 1.2 节的尺寸算出，不是实测。只计数据量，没有考虑通信能否和计算重叠。</figcaption>
</figure>

<div class="key" id="r1">

用 $p$ 张卡切同一个样本时，TP 每层的通信量是 Ulysses 的 $1.5p$ 倍。8 张卡就是 12 倍。

</div>

差距来自两处。TP 要加总的是整份激活，卡再多也是这么多；Ulysses 每张卡只搬自己手里那 $1/p$。另外 TP 的三个模块都要通信，Ulysses 只有 self-attention 要。

<details class="derive"><summary>推导：每层前向的通信量</summary>

记一份激活的字节数为 $M=S\cdot H\cdot 2$，这里 $M=774$ MB。所有结果都指一张卡发出的数据量。

**第 1 步，all-reduce 的开销。** 用常见的环形算法，把 $M$ 分成 $p$ 块。先做 reduce-scatter：每张卡发 $p-1$ 次，每次 $M/p$。再做 all-gather：同样发 $p-1$ 次，每次 $M/p$。合计

$$
2\cdot\frac{p-1}{p}\,M .
$$

**第 2 步，TP。** Self-attention、cross-attention、FFN 的输出各做一次 all-reduce：

$$
C_{\mathrm{TP}}=3\cdot 2\cdot\frac{p-1}{p}M=\frac{6(p-1)}{p}M .
$$

代入 $p=8$：$6\times\frac78\times774$ MB $=4.06$ GB。

**第 3 步，Ulysses。** 每张卡手里的一份激活只有 $M/p$。做 all-to-all 时，自己留下 $1/p$，发走 $\frac{p-1}{p}$，所以搬一份激活要发 $\frac{p-1}{p}\cdot\frac Mp$。Q、K、V 各搬一次，输出搬回来一次，共 4 次：

$$
C_{\mathrm{Uly}}=\frac{4(p-1)}{p^2}M .
$$

代入 $p=8$：$\frac{4\times7}{64}\times774$ MB $=0.34$ GB。

**第 4 步，两者相除。**

$$
\frac{C_{\mathrm{TP}}}{C_{\mathrm{Uly}}}=\frac{6(p-1)/p}{4(p-1)/p^2}=\frac{6p}{4}=1.5\,p .
$$

**第 5 步，Ring。** 每张卡把一块 K 和一块 V（共 $2M/p$）传 $p-1$ 次，共 $\frac{2(p-1)}{p}M=1.35$ GB。

**第 6 步，FSDP。** 一层的参数个数是 self-attention 的 4 个 $H\times H$ 矩阵，加 cross-attention 的 4 个，再加 FFN 的两个 $H\times13824$ 矩阵：

$$
P=8\times5120^2+2\times5120\times13824\approx3.51\times10^8 .
$$

$N$ 张卡做 all-gather，每张卡发 $\frac{N-1}{N}\cdot2P$ 字节。$N=32$ 时是 $\frac{31}{32}\times703$ MB $=0.68$ GB。

</details>

TP 和 FSDP 也值得比，因为两者都能解决参数放不下。FSDP 传的是参数，大小固定；TP 传的是激活，token 越多传得越多。所以存在一个分界点。

<div class="key" id="r2">

只看前向的通信量，token 数超过约 $P/(6H)$ 时，FSDP 比 TP 传得少，其中 $P$ 是一层的参数个数。Wan 14B 的分界点约为 1.1 万个 token，而一段 5 秒的 720p 视频有 7.6 万个。

</div>

<details class="derive"><summary>推导：TP 和 FSDP 的分界点</summary>

**第 1 步，写出两边。** 由上一个推导，TP 每层发 $\frac{6(p-1)}{p}\cdot 2SH$ 字节，FSDP 发 $\frac{N-1}{N}\cdot2P$ 字节。

**第 2 步，去掉接近 1 的系数。** 卡数较多时 $\frac{p-1}{p}$ 和 $\frac{N-1}{N}$ 都接近 1，令两边相等：

$$
6\,S^*H=P\quad\Longrightarrow\quad S^*=\frac{P}{6H} .
$$

**第 3 步，代入。** $S^*=3.51\times10^8/(6\times5120)\approx11{,}400$。

**第 4 步，加上反向会怎样。** TP 的反向也要做三次 all-reduce，因为每个按输出切的矩阵，对输入的梯度是各卡之和。前后合计 $12SH$ 个数。FSDP 的反向要再拼一次参数，并同步一次梯度，合计 $3P$ 个数。分界点变成 $3P/(12H)=P/(4H)\approx17{,}200$，量级不变，7.6 万个 token 仍远在它之上。

</details>

这和 Wan 报告的说法一致：序列长的时候，FSDP 的通信比 TP 少，还能和计算重叠。报告的原话说的是推理，训练时选 FSDP 的理由还包括模型不算太大、便于扩大 DP。

数据量只是一半，另一半是走哪条线。机器内部的 GPU 之间快，机器之间慢。Wan 把两种序列并行叠起来用：**机器内用 Ulysses，机器之间用 Ring**，因为 Ring 能把慢速通信藏在计算后面。报告里的例子是 25.6 万个 token、两台机器共 16 张卡，通信开销从只用 Ulysses 的 10% 以上降到 1% 以下。

## 4. 按层切和按专家切

### 4.1 PP：按层切

PP（pipeline parallelism）让每张卡负责连续的几层，算完把激活传给下一张。通信很少，每个接缝只传一份激活。

麻烦是等待。第一个样本还在第 1 张卡上时，后面的卡都闲着。把 batch 拆成 $m$ 个小批次依次送进去，流水线才能填满。$k$ 段流水线的空闲比例是 $\frac{k-1}{m+k-1}$：4 段、只有 1 个小批次时，75% 的时间在空等；有 8 个小批次时降到 27%。

视频训练的一个样本已经很大，往往凑不出很多小批次，所以这个问题比 LLM 更突出。

推理时有一个只适合扩散模型的解法。[PipeFusion](https://arxiv.org/abs/2411.01738) 把一张图切成很多小块，当成小批次送进流水线。Attention 需要看到其他块，它就用**上一个去噪步留下的旧特征**顶替，因为相邻两步的特征很接近。这个办法是近似的，结果和单卡不完全一样，所以不适合直接搬到训练里。

### 4.2 EP：按专家切

MoE 模型的一层里有很多个专家，每个 token 只去其中几个。EP（expert parallelism）把专家分到不同的卡上，用 all-to-all 把 token 送到对应的卡，算完再送回来。额外的难点是负载均衡：如果很多 token 挤到同一个专家，其他卡就要等它。

[Wan2.2](https://github.com/Wan-Video/Wan2.2) 也叫 MoE，情况却完全不同。它有两个 14B 的专家，一个负责噪声大的阶段，一个负责噪声小的阶段。同一个去噪步里，所有 token 都去同一个专家。

<div class="key" id="r3">

Wan2.2 这种按噪声分工的 MoE 用不上 EP。把两个专家放到两组卡上，处理一个样本时总有一组闲着。

</div>

它更像两个轮流工作的模型。训练时可以当成两个独立的 14B 模型，推理时要考虑的是怎么在两者之间切换权重。

## 5. 组合起来用

### 5.1 Wan 的 128 张卡

真实的训练会同时用几种方法。做法是给每张卡一组坐标，每种并行只在自己那个方向上通信。Wan 报告给了 128 张卡的例子：

<div class="table-scroll" role="region" aria-label="Wan 的 128 卡并行配置" tabindex="0">

| 层次 | 大小 | 作用 |
|---|---:|---|
| Ulysses | 8 | 机器内切 token |
| Ring | 2 | 机器间切 token |
| FSDP | 32 | 分摊参数、梯度、优化器状态 |
| DP | 4 | 把上面这套复制 4 份，提高吞吐 |

</div>

Ulysses 和 Ring 合起来，16 张卡算一个样本。这 16 张卡**包含在** 32 张卡的 FSDP 组里，所以一个 FSDP 组同时算 $32/16=2$ 个样本，4 组共 8 个。总卡数是 $32\times4=128$，不要把四个数直接相乘。

这套组合正好对应开头的两笔账。状态由 32 张卡分摊，每张约 7 GB。激活由 16 张卡分摊：按报告的 8 TB 线性折算，7.6 万个 token 约 600 GB，每张卡约 38 GB。Wan 再把一部分激活挪到内存里，报告说挪一层的时间，可以藏在 1 到 3 层的计算后面。

### 5.2 一个容易漏掉的浪费

序列并行要求一组里的 16 张卡拿到同一个样本。如果直接照做，VAE 和文本编码器也会在 16 张卡上把同一个样本重复编码 16 遍。

Wan 的办法是让 16 张卡先**各读各的样本**，各自编码，然后轮 16 次：每次由一张卡把编码结果广播给全组，大家一起训练这个样本。编码的时间占比因此降到原来的 $1/16$。

### 5.3 也有人用 TP

[HunyuanVideo](https://arxiv.org/abs/2412.03603) 选了另一条路：TP 加 Megatron 式的 SP，再用 Ring Attention 切长序列，外面套 DP 和 ZeRO 一类的状态分摊。报告没有给出和 FSDP 方案的对比，所以看不出差多少。

按第 3 节的账，TP 在长视频上通信更重。但它让参数始终保持切开，单层特别大或者 token 不多时仍然合适，机器内的高速互联也能缓解通信压力。

### 5.4 怎么选

<div class="table-scroll" role="region" aria-label="并行方法选择" tabindex="0">

| 遇到的问题 | 先试 | 原因 |
|---|---|---|
| 参数和优化器状态放不下 | FSDP | 改动小，通信量和视频长度无关 |
| 视频太长，激活放不下 | 序列并行，再加 checkpointing | FSDP 对激活没有帮助 |
| 序列并行要跨机器 | 机器内 Ulysses，机器间 Ring | 慢速通信可以藏在计算后面 |
| 单层太大，token 不多 | TP | 在分界点以下，TP 传得更少 |
| 都放得下，只想更快 | DP | 每步只同步一次梯度 |

</div>

我的建议是从 FSDP 开始，激活不够再加序列并行，最后用 DP 扩大规模。每多加一种并行，就多一种通信和一批需要对齐的形状，够用就停。

## 6. 切法变了，结果会变吗

数学上，上面这些切法都和单卡等价（PipeFusion 除外）。在实际的浮点计算里，不一定。

原因在 3.1 节：TP 要把几张卡的部分和加起来。浮点加法每一步都要舍入，$(a+b)+c$ 和 $a+(b+c)$ 可能差最后几位。1 张卡和 4 张卡的加法顺序不同，结果就不同。

这点误差经过几十层会放大。[RL-Kernel 团队](https://github.com/RL-Align/RL-Kernel/blob/main/docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md)在 MiniMax-H3 上测过：其他条件都对齐，只把 TP 从 1 张卡改成 4 张，预测的视频速度场就差了 2.66%，和 BF16 与 FP32 之间的差距（2.98%）接近。

普通训练通常不在意这个，因为它和其他舍入误差差不多大。RL 不一样：采样和训练往往用不同的切法，同一个样本会算出两个不同的概率。这个差别什么时候要紧、怎么消除，留到下一篇讲。

## 参考

1. Wan Team. [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314). 2025。第 4.3 节。
2. Tencent. [HunyuanVideo: A Systematic Framework for Large Video Generative Models](https://arxiv.org/abs/2412.03603). 2024。第 5.3 节。
3. Shoeybi et al. [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053). 2019。
4. Rajbhandari et al. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). 2019。
5. Zhao et al. [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277). 2023。
6. Jacobs et al. [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509). 2023。
7. Liu et al. [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889). 2023。
8. Fang et al. [xDiT: an Inference Engine for Diffusion Transformers with Massive Parallelism](https://arxiv.org/abs/2411.01738). 2024。
9. Wan Team. [Wan2.2](https://github.com/Wan-Video/Wan2.2). 2025。
10. RL-Kernel Team. [Zero mismatch RL on MiniMax-H3](https://github.com/RL-Align/RL-Kernel/blob/main/docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md). 2026 年 12 月。
