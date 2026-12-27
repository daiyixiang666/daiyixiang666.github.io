---
tocDepth: 3
title: "DiT 的多机多卡训练：计算怎么切，状态怎么存"
description: "从 DP、ZeRO / FSDP 讲到 TP、序列并行、PP 和 EP：每种方法切了什么、要传多少数据，以及视频 DiT 为什么常用 FSDP 加序列并行。"
---

视频 DiT 越做越大，单张 GPU 已经放不下一次训练。以 14B 的模型为例，用现在主流的 BF16 混合精度训练，参数、梯度和 Adam 的状态加起来约 225 GB（140.5 亿个参数 × 每个参数 16 字节：BF16 的参数和梯度各 2 字节，FP32 的主权重和 Adam 的两个动量各 4 字节），而一张常见的训练卡只有 80 GB 显存。这个数取决于每一项用什么精度，[后面有对照表](#精度和显存)。

视频还会带来很长的序列。DiT 先把视频压缩成 latent，再切成小块，每块是一个 token，然后把所有时刻、所有位置的 token 排成一条序列。Wan 的一个 token 对应约 4 帧、每帧 16×16 像素，所以一段 5 秒的 720p 视频就有约 7.6 万个 token（[算法见下](#一段视频有多少个-token)）。[Wan Team 2025](https://arxiv.org/abs/2503.20314) 给出的数字是，序列有 100 万个 token、每次只训一个样本时，14B DiT 的中间激活超过 8 TB。

这篇文章整理多机多卡训练的几类方法。前半部分讲**状态怎么存**，也就是参数、梯度和优化器状态如何分摊到各张卡上；后半部分讲**计算怎么切**，也就是几张卡如何合作算一个样本。最后用 Wan 14B 的真实尺寸比较各种方法的通信量，看看它为什么选 FSDP 加序列并行，而没有用 LLM 训练里常见的张量并行。

## 记号

<div class="table-scroll" role="region" aria-label="记号表" tabindex="0">

| 符号 | 含义 |
|---|---|
| $B, S, H$ | 样本数、每个样本的 token 数、每个 token 的向量长度。层与层之间的激活形状是 $[B,S,H]$ |
| $P$ | 一层的参数个数 |
| $p$ | 合作计算同一个样本的卡数 |
| $N$ | 分摊同一份状态的卡数 |
| $M$ | 一个样本的一份激活占的字节数，$M=2SH$（BF16，每个数 2 字节） |

</div>

### 一段视频有多少个 token

文中的数字都来自同一个例子：Wan2.1 的文生视频 14B，生成 81 帧 720p 视频。它有 40 层、40 个 attention head，$H=5120$，FFN 宽度 13824（[官方配置](https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_t2v_14B.py)）。

视频变成序列要经过两步。VAE 把时间压缩 4 倍、高和宽各压缩 8 倍，其中第一帧单独编码；之后每 $2\times2$ 个 latent 位置合成一个 token。所以高和宽一共缩小 16 倍：

$$
S=\underbrace{\left(\frac{81-1}{4}+1\right)}_{\text{时间：}21}\times\underbrace{\frac{720}{16}}_{\text{高：}45}\times\underbrace{\frac{1280}{16}}_{\text{宽：}80}=75{,}600 .
$$

每个时刻有 $45\times80=3600$ 个 token。照这个算法，100 万个 token 约等于 $10^6/3600\approx278$ 个时刻，也就是约 1100 帧，按 16 帧每秒是将近 70 秒的 720p 视频。Wan 报告没有说明 100 万对应什么视频，这里只是按它的压缩比折算，方便感受长度。

由此可以算出两个后面反复用到的数：

- 一份激活：$M=2\times75{,}600\times5120$ 字节，约 **774 MB**。
- 一层的参数：$P\approx3.51\times10^8$ 个，BF16 下约 **703 MB**。40 层合计约 $1.405\times10^{10}$ 个，也就是开头的 140.5 亿。

这里 1 GB 按 $10^9$ 字节算。

## 通信原语

各种并行方法最后都落到几种固定的通信操作上。

- **Reduce**：把每张卡上的数按位置加起来，结果只放在其中一张卡上。
- **All-reduce**：同样是相加，但每张卡都拿到完整的结果。
- **Reduce-scatter**：同样是相加，但结果切成几片，每张卡只拿一片。
- **All-gather**：每张卡有一片，拼起来，每张卡都拿到全部。
- **All-to-all**：每张卡给其他每张卡各发一块不同的数据。
- **点对点**（send / recv）：一张卡发给另一张卡。

假设 GPU 0 上是 $[1,2]$，GPU 1 上是 $[3,4]$。All-reduce 之后，两张卡都是 $[4,6]$。Reduce-scatter 之后，GPU 0 只有 $4$，GPU 1 只有 $6$。如果再做一次 all-gather，两张卡又都变成 $[4,6]$。

<figure>
<img src="/figures/dd-collectives.svg?v=2" alt="两张卡上的三种通信。All-reduce：[1,2] 和 [3,4] 变成两份 [4,6]。Reduce-scatter：变成 GPU 0 上的 4 和 GPU 1 上的 6。All-gather：4 和 6 变成两份 [4,6]。" width="480" height="400" style="max-width:480px;margin:auto" />
<figcaption>图 1. 两张卡上的三种通信，虚线格表示这张卡上没有这个数。先做 reduce-scatter，再做 all-gather，结果和一次 all-reduce 相同。</figcaption>
</figure>

所以 all-reduce 可以拆成两步：

$$
\text{all-reduce}=\text{reduce-scatter}+\text{all-gather}.
$$

常用的环形算法就是这样实现的。对 $M$ 字节的数据，这两步里每张卡各发出 $\frac{p-1}{p}M$ 字节，所以一次 all-reduce 共发出 $\frac{2(p-1)}{p}M$ 字节。

## 状态怎么存

### 数据并行

**数据并行**（data parallelism，**DP**）在每张卡上放一份完整的模型，各算各的样本。反向结束后，用 all-reduce 对梯度求平均，再各自更新。各卡的初始参数相同，每步用的梯度也相同，所以更新后的参数仍然相同。

DP 每步只同步一次梯度，通信很少。它的问题是状态有大量重复：参数、梯度和优化器状态在每张卡上都有完整的一份，加多少张卡，每张卡上的这个数都不会变。

### 精度和显存

一份状态有多大，取决于每一项用什么精度。FP32 每个数 4 字节，BF16 和 FP16 每个数 2 字节。现在训练大多以 BF16 为主，但通常是**混合精度**（mixed precision）：前向和反向用 BF16，优化器仍然用 FP32 更新参数。

原因是 BF16 只有约 3 位十进制有效数字。在 1 附近，相邻两个 BF16 数至少相差约 0.004，如果一步更新只有 0.0001，加上去会被直接舍掉。所以要另外保留一份 FP32 的参数，叫**主权重**（master weights），更新都累加在它上面，再转成 BF16 给下一次前向用。Adam 的两个动量通常也用 FP32。

<div class="table-scroll" role="region" aria-label="不同精度下每个参数占用的字节数" tabindex="0">

| 做法 | 每个参数的字节数（参数 + 梯度 + 主权重 + 两个动量） | 14B 模型 |
|---|---|---|
| **BF16 混合精度** | 2 + 2 + 4 + 8 = **16** | **约 225 GB** |
| 全部 FP32 | 4 + 4 + 0 + 8 = 16 | 约 225 GB |
| 全部 BF16 | 2 + 2 + 0 + 4 = 8 | 约 112 GB |

</div>

前两行的合计恰好相同：混合精度在参数和梯度上省下的 4 字节，正好被主权重用掉。它省的是激活和通信量，计算也更快，状态并没有变小。[Rajbhandari et al. 2019](https://arxiv.org/abs/1910.02054) 用的也是每个参数 16 字节。全部用 BF16 能省一半，代价是小的更新可能丢失。

下文按 BF16 混合精度计算：状态每个参数 16 字节，激活和通信每个数 2 字节。

### ZeRO

**ZeRO**（[Rajbhandari et al. 2019](https://arxiv.org/abs/1910.02054)）保留 DP 的算法，只去掉重复的存储。它按分摊的内容分成三级：

- **ZeRO-1**：只分优化器状态。
- **ZeRO-2**：再分梯度。
- **ZeRO-3**：再分参数。

<figure>
<img src="/figures/dd-zero.svg?v=2" alt="两张卡、参数分成 A 和 B 两片。DDP：两张卡都存完整的参数、梯度和优化器状态。ZeRO-1：优化器状态各存一片。ZeRO-2：梯度也各存一片。ZeRO-3：参数也各存一片。" width="520" height="350" style="max-width:520px;margin:auto" />
<figcaption>图 2. 两张卡上长期保存的内容，每组的上面一行是 GPU 0，下面一行是 GPU 1，虚线格表示没有保存。</figcaption>
</figure>

用两张卡走一遍。把参数分成 $A$、$B$ 两片，GPU 0 负责 $A$，GPU 1 负责 $B$。

***ZeRO-1*** 的一步：

1. 两张卡都有完整的 $[A,B]$，各自做前向和反向，再同步梯度，得到完整的 $[g_A,g_B]$。
2. GPU 0 只有 $A$ 的动量，所以只更新 $A$；GPU 1 只更新 $B$。
3. 用 all-gather 交换更新后的参数，两张卡重新拥有完整的 $[A,B]$。

***ZeRO-2*** 只改梯度同步这一步。每张卡仍然会对全部参数算出自己那批样本的梯度，但求和时用 reduce-scatter：GPU 0 只留下 $g_A$，GPU 1 只留下 $g_B$。这正好是各自更新时需要的那一片。

***ZeRO-3*** 平时连参数也只存一片，GPU 0 上没有 $B$，GPU 1 上没有 $A$。所以算到每一层时，要临时把参数取回来：

1. **前向**：用 all-gather 拼出这一层完整的参数，算完就释放，只留自己那片。
2. **反向**：再拼一次，算出这一层的梯度，然后释放参数。
3. **同步梯度**：用 reduce-scatter 求和，每张卡只留自己那片。
4. **更新**：每张卡用自己那片梯度和动量，更新自己那片参数。更新后不需要交换，因为下一次前向会重新拼。

ZeRO-3 多出来的代价可以直接数出来。DP 每步对梯度做一次 all-reduce，约等于传两遍参数大小的数据。ZeRO-3 要做两次 all-gather 和一次 reduce-scatter，约等于三遍，是 DP 的 1.5 倍。

### FSDP

**FSDP**（fully sharded data parallel；[Zhao et al. 2023](https://arxiv.org/abs/2304.11277)）是 PyTorch 的实现，思路和 ZeRO-3 相同。用 32 张卡分摊后，14B 模型在每张卡上的状态从 225 GB 降到约 7 GB，另外要留出一到两层完整参数的临时空间。

混合精度下，FSDP 平时存的那一片就是 FP32 主权重，[all-gather 时才转成 BF16](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_api.py)，所以不用长期多存一份 BF16 参数，传输量也按 BF16 算。梯度那一片如果按 FP32 存，每个参数仍是 $4+4+8=16$ 字节。

前向之后是否释放完整参数可以选。[FSDP2](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fully_shard.py) 默认释放中间的层，反向时重新拼，对最外层则保留。保留能省一次通信，代价是多占显存。FSDP2 里的 2 指第二代实现，和 ZeRO-2 没有关系。

### 激活重算

ZeRO 和 FSDP 都不切计算。每张卡仍然要完整地算自己那个样本，激活一点没少。

**激活重算**（activation checkpointing；[Chen et al. 2016](https://arxiv.org/abs/1604.06174)）用时间换显存：前向时只保存少数检查点，反向需要其他激活时，再从最近的检查点算一遍。检查点的疏密决定了代价。设网络有 $n$ 层：

- 全部保存：显存 $O(n)$，计算 $O(n)$。
- 每 $\sqrt n$ 层存一个：显存 $O(\sqrt n)$，只多做约一次前向。
- 只保存最开始的输入：显存 $O(1)$，但算第 $k$ 层的梯度要从头推到第 $k$ 层，总计算量是 $1+2+\cdots+n=O(n^2)$。

Transformer 训练里常见的做法是每层存一个输入，反向时重算这一层的内部结果，代价也是多做约一次前向。即使这样，Wan 14B 的 40 个层输入也要 $40\times774$ MB，约 31 GB，重算某一层时还要临时放下它全部的内部结果。视频长一倍，这些都翻倍。

要继续减少激活，就得让几张卡合算同一个样本。

## 计算怎么切

激活的形状是 $[B,S,H]$。DP 切的是 $B$。剩下的选择是切 $H$、切 $S$，或者按层、按专家切。

<figure>
<img src="/figures/dd-holds.svg" alt="四种方法下，4 张卡中的一张持有什么。DP：参数和激活都是完整的。FSDP：平时存四分之一参数，计算时用完整参数，激活完整。TP：参数始终只有四分之一，激活按向量维度切成四分之一。SP：参数完整，激活按 token 切成四分之一。" width="460" height="420" style="max-width:480px;margin:auto" />
<figcaption>图 3. 用 4 张卡时，其中一张卡持有的内容（蓝色）。TP 一行的激活指层内部的中间结果，层与层之间会重新变回完整的。DP 和 FSDP 的激活虽然完整，但每张卡是不同的样本。</figcaption>
</figure>

### 张量并行

**张量并行**（tensor parallelism，**TP**）把每个大矩阵切开，每张卡始终只存、只算自己那块。*Megatron-LM*（[Shoeybi et al. 2019](https://arxiv.org/abs/1909.08053)）把两个相邻的矩阵配成一组：

- **第一个矩阵按输出切**（column parallel）。每张卡都有完整的输入 $X$，第 $i$ 张卡算 $XW_i$，得到输出向量的一段。Q、K、V 投影和 FFN 的第一层这样切，每张卡正好分到几个完整的 head。前向不需要通信。
- **第二个矩阵按输入切**（row parallel）。每张卡拿着上一步得到的那一段，乘自己那几行。Attention 的输出投影和 FFN 的第二层这样切。

第二个矩阵的结果需要求和。把输入和矩阵都分成两块，就能看出原因：

$$
xW=\begin{bmatrix}x_1&x_2\end{bmatrix}\begin{bmatrix}W_1\\W_2\end{bmatrix}=x_1W_1+x_2W_2 .
$$

GPU 0 只能算出 $x_1W_1$，GPU 1 只能算出 $x_2W_2$。它们的形状和最终输出一样，但都只是**部分和**，必须用 all-reduce 加起来才是正确的结果。这和 all-gather 不同：all-gather 拼接的是已经算对的片段，这里每个位置的数都还没有算完。

<figure>
<img src="/figures/dd-tp.svg?v=2" alt="GPU 0 用 1 乘 [1,0]，得到 [1,0]。GPU 1 用 2 乘 [3,1]，得到 [6,2]。All-reduce 相加后，两张卡都得到 [7,2]。" width="520" height="250" style="max-width:520px;margin:auto" />
<figcaption>图 4. 第二个矩阵按输入切，x = [1, 2]，W 的两行是 [1, 0] 和 [3, 1]。每张卡先得到部分和，相加后才是 xW = [7, 2]。</figcaption>
</figure>

如果后面的计算能直接接受切开的数据，就可以让激活保持切开，把通信推迟到真正需要的时候。上面的两层一组就是这个思路：第一个矩阵的输出不拼接，直接交给第二个矩阵。

Wan 的每层有 self-attention、cross-attention 和 FFN 三个模块，每个模块的输出都要做一次 all-reduce，每次的数据是完整的一份激活。TP 的通信因此很频繁，通常只放在一台机器内部，走 GPU 之间的高速互联。

### 序列并行

**序列并行**（sequence parallelism，**SP**）切的是 $S$，每张卡只管一部分 token。FFN、LayerNorm 和各种线性投影都是逐个 token 算的，切开以后互不影响。Cross-attention 也不用额外通信，文本只有几百个 token，每张卡放一份完整的就行。只有 self-attention 要看到所有 token，需要特别处理。

***Ulysses***（[Jacobs et al. 2023](https://arxiv.org/abs/2309.14509)）利用了不同 head 之间互不依赖这一点。进 attention 之前，它用 all-to-all 把“部分 token、全部 head”换成“全部 token、部分 head”。每张卡独立算完自己那几个 head，再换回来。限制是卡数要能整除 head 数。

<figure>
<img src="/figures/dd-ulysses.svg" alt="左边的方格按行上色：attention 之外，每张卡持有一部分 token 的全部 head。经过 All-to-All，右边的方格按列上色：attention 之内，每张卡持有全部 token 的一部分 head。" width="500" height="280" style="max-width:560px;margin:auto" />
<figcaption>图 5. Ulysses 只换了数据的切法，没有把数据复制成多份。</figcaption>
</figure>

***Ring Attention***（[Liu et al. 2023](https://arxiv.org/abs/2310.01889)）不换切法。每张卡的 Q 留在原地，K 和 V 沿着一个环传，每收到一块就算一部分，转完一圈就看过了全部 token。它传的数据比 Ulysses 多，但每次只和邻居通信，而且可以一边算当前这块、一边传下一块，把通信时间藏在计算时间里。

这里的名字容易混。Megatron 论文里的 sequence parallelism（[Korthikanti et al. 2022](https://arxiv.org/abs/2205.05198)）是 TP 的附加优化，只切 LayerNorm 和 dropout 附近的激活；把整个序列切开的做法，在 Megatron 里叫 **context parallelism**（**CP**）。DiT 社区说的 SP 通常指后者，本文也是。

### 流水线并行

**流水线并行**（pipeline parallelism，**PP**）按层切，每张卡负责连续的几层，算完把激活传给下一张。它只在相邻两段之间通信，每个接缝传一份激活，所以比 TP 更适合跨机器。

直接这样做，大部分时间只有一张卡在工作。*GPipe*（[Huang et al. 2018](https://arxiv.org/abs/1811.06965)）把一个 batch 拆成 $m$ 个小批次依次送进去，让各段同时有活干。$k$ 段流水线的空闲比例是

$$
\frac{k-1}{m+k-1}.
$$

<figure>
<img src="/figures/dd-pp.svg" alt="4 段流水线。只有 1 个小批次时，每个时刻只有一张卡在工作，75% 的格子空着。有 8 个小批次时，只有开头和结尾空着，占 27%。" width="520" height="330" style="max-width:520px;margin:auto" />
<figcaption>图 6. 4 段流水线的前向，方格里的数字是小批次的编号，灰色表示空闲。</figcaption>
</figure>

视频训练的一个样本已经很大，往往凑不出很多小批次，所以空闲的问题比 LLM 更突出。

推理时有一个只适合扩散模型的解法。*PipeFusion*（[Fang et al. 2024](https://arxiv.org/abs/2405.14430)）把一张图切成很多小块，当成小批次送进流水线。Attention 需要看到其他块时，就用**上一个去噪步留下的旧特征**顶替，因为相邻两步的特征很接近。这是近似计算，结果和单卡不完全一样，不适合直接搬到训练里。

### 专家并行

**专家并行**（expert parallelism，**EP**）用于混合专家模型（mixture-of-experts，**MoE**）。MoE 的一层里有很多个专家，每个 token 只去其中几个。EP 把专家分到不同的卡上，用 all-to-all 把 token 送过去，算完再送回来。额外的难点是负载均衡：如果很多 token 挤到同一个专家，其他卡就要等它。

[Wan2.2](https://github.com/Wan-Video/Wan2.2) 也叫 MoE，情况却不同。它有两个 14B 的专家，一个负责噪声大的阶段，一个负责噪声小的阶段。同一个去噪步里，所有 token 都去同一个专家。这时把两个专家放到两组卡上，处理一个样本时总有一组闲着，所以 EP 帮不上忙。它更像两个轮流工作的模型：训练时可以当成两个独立的 14B 模型，推理时要考虑的是怎么在两者之间切换权重。

## 通信量比较

现在比较一层做一次前向时，每张卡要发出多少数据。

**TP** 有三次 all-reduce，每次的数据都是完整的一份激活：

$$
C_{\mathrm{TP}}=3\cdot\frac{2(p-1)}{p}M=\frac{6(p-1)}{p}M .
$$

**Ulysses** 的每张卡手里只有 $M/p$。做一次 all-to-all，自己留下 $1/p$，发走其余的。Q、K、V 各搬一次，输出搬回来一次，共 4 次：

$$
C_{\mathrm{Ulysses}}=4\cdot\frac{p-1}{p}\cdot\frac Mp=\frac{4(p-1)}{p^2}M .
$$

**Ring** 把一块 K 和一块 V（共 $2M/p$）传 $p-1$ 次：

$$
C_{\mathrm{Ring}}=\frac{2(p-1)}{p}M .
$$

**FSDP** 对这一层的参数做一次 all-gather。一层的参数包括 self-attention 和 cross-attention 各 4 个 $H\times H$ 的矩阵，以及 FFN 的两个 $H\times13824$ 的矩阵，即 $P=8\times5120^2+2\times5120\times13824\approx3.51\times10^8$：

$$
C_{\mathrm{FSDP}}=\frac{N-1}{N}\cdot2P .
$$

代入 $M=774$ MB、$p=8$、$N=32$：

<figure>
<img src="/figures/dd-bytes.svg" alt="每层一次前向，每张卡发送的数据量：TP 8 张卡 4.06 GB，Ring 8 张卡 1.35 GB，FSDP 32 张卡 0.68 GB，Ulysses 8 张卡 0.34 GB。" width="480" height="214" style="max-width:560px;margin:auto" />
<figcaption>图 7. Wan 14B 的一层做一次前向，每张卡发出的数据量。按上面的公式算出，不是实测，也没有考虑通信能否和计算重叠。</figcaption>
</figure>

用同样多的卡切一个样本，TP 和 Ulysses 的通信量之比是

$$
\frac{C_{\mathrm{TP}}}{C_{\mathrm{Ulysses}}}=\frac{6(p-1)/p}{4(p-1)/p^2}=1.5\,p ,
$$

8 张卡就是 12 倍。差距来自两处：TP 每次相加的是整份激活，卡再多也是这么多，Ulysses 每张卡只搬自己手里那 $1/p$；另外 TP 的三个模块都要通信，Ulysses 只有 self-attention 要。

TP 和 FSDP 也值得比，因为两者都能解决参数放不下的问题。FSDP 传参数，大小固定；TP 传激活，token 越多传得越多。卡数较多时，$\frac{p-1}{p}$ 和 $\frac{N-1}{N}$ 都接近 1，令 $12SH=2P$，得到分界点

$$
S^*=\frac{P}{6H}\approx1.1\times10^4 .
$$

加上反向，量级不变。TP 的反向也要三次 all-reduce，因为按输出切的矩阵，对输入的梯度是各卡之和，前后共传 $12SH$ 个数。FSDP 的反向要再拼一次参数、同步一次梯度，前后共传 $3P$ 个数。分界点变成 $P/(4H)\approx1.7\times10^4$。一段 5 秒的 720p 视频有 7.6 万个 token，远在它之上。

这和 Wan 报告的说法一致：序列长的时候，FSDP 的通信比 TP 少，还能和计算重叠。报告的原话说的是推理，训练时选 FSDP 的理由还包括模型不算太大、便于扩大 DP。

## 组合使用

### Wan：FSDP 加两种序列并行

真实的训练会同时用几种方法。做法是给每张卡一组坐标，每种并行只在自己那个方向上通信。Wan 报告给了 128 张卡的例子：

<div class="table-scroll" role="region" aria-label="Wan 的 128 卡并行配置" tabindex="0">

| 方法 | 大小 | 作用 |
|---|---:|---|
| Ulysses | 8 | 机器内切 token |
| Ring | 2 | 机器间切 token |
| FSDP | 32 | 分摊参数、梯度、优化器状态 |
| DP | 4 | 把上面这套复制 4 份，提高吞吐 |

</div>

机器内部的 GPU 之间快，机器之间慢，所以 Wan 在机器内用传得少的 Ulysses，在机器之间用能把通信藏在计算后面的 Ring。报告里的例子是 25.6 万个 token、两台机器共 16 张卡，通信开销从只用 Ulysses 的 10% 以上降到 1% 以下。

Ulysses 和 Ring 合起来，16 张卡算一个样本。这 16 张卡**包含在** 32 张卡的 FSDP 组里，所以一个 FSDP 组同时算 $32/16=2$ 个样本，4 组共 8 个。总卡数是 $32\times4=128$，不要把四个数直接相乘。

这套组合正好对应开头的两个问题。状态按 BF16 混合精度算，由 32 张卡分摊，每张约 7 GB。激活由 16 张卡分摊：按报告的 8 TB 线性折算，7.6 万个 token 约 600 GB，每张卡约 38 GB。Wan 再把一部分激活挪到内存里，报告说挪一层的时间，可以藏在 1 到 3 层的计算后面。

序列并行还有一个容易漏掉的浪费。它要求一组里的 16 张卡拿到同一个样本，如果直接照做，VAE 和文本编码器也会把同一个样本重复编码 16 遍。Wan 的办法是让 16 张卡先各读各的样本、各自编码，然后轮 16 次，每次由一张卡把编码结果广播给全组。编码的时间占比因此降到原来的 $1/16$。

### HunyuanVideo：TP 加序列并行

*HunyuanVideo*（[Kong et al. 2024](https://arxiv.org/abs/2412.03603)）选了另一条路：TP 加 Megatron 式的 SP，再用 Ring Attention 切长序列，外面套 DP 和 ZeRO 一类的状态分摊。报告没有给出和 FSDP 方案的对比，所以看不出差多少。

按上一节的公式，TP 在长视频上通信更重。但它让参数始终保持切开，单层特别大或者 token 不多时仍然合适，机器内的高速互联也能缓解通信压力。

### 怎么选

<div class="table-scroll" role="region" aria-label="并行方法选择" tabindex="0">

| 遇到的问题 | 先试 | 原因 |
|---|---|---|
| 参数和优化器状态放不下 | FSDP | 改动小，通信量和视频长度无关 |
| 视频太长，激活放不下 | 激活重算，再加序列并行 | FSDP 对激活没有帮助 |
| 序列并行要跨机器 | 机器内 Ulysses，机器间 Ring | 慢速通信可以藏在计算后面 |
| 单层太大，token 不多 | TP | 在分界点以下，TP 传得更少 |
| 都放得下，只想更快 | DP | 每步只同步一次梯度 |

</div>

我的建议是从 FSDP 开始，激活不够再加序列并行，最后用 DP 扩大规模。每多加一种并行，就多一种通信和一批需要对齐的形状，够用就停。

## 切法与浮点误差

数学上，上面这些切法都和单卡等价（PipeFusion 除外）。在实际的浮点计算里，不一定。

原因就在图 4 的那次求和。浮点加法每一步都要舍入，$(a+b)+c$ 和 $a+(b+c)$ 可能差最后几位。1 张卡和 4 张卡的加法顺序不同，结果就不同，这点误差经过几十层还会放大。[RL-Kernel Team 2026](https://github.com/RL-Align/RL-Kernel/blob/main/docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md) 在 MiniMax-H3 上测过：其他条件都对齐，只把 TP 从 1 张卡改成 4 张，预测的视频速度场就差了 2.66%，和 BF16 与 FP32 之间的差距（2.98%）接近。

普通训练通常不在意这个，因为它和其他舍入误差差不多大。RL 不一样：采样和训练往往用不同的切法，同一个样本会算出两个不同的概率。这个差别什么时候要紧、怎么消除，留到下一篇讲。

## 引用

引用本文请用：

> Dai, Yixiang. (Dec 2026). [DiT 的多机多卡训练：计算怎么切，状态怎么存](https://daiyixiang666.github.io/zh/posts/distributed-dit-training/).

```bibtex
@article{dai2026distributeddit,
  title  = "DiT 的多机多卡训练：计算怎么切，状态怎么存",
  author = "Dai, Yixiang",
  year   = "2026",
  month  = "Dec",
  url    = "https://daiyixiang666.github.io/zh/posts/distributed-dit-training/"
}
```

## 参考

[1] Wan Team. ["Wan: Open and Advanced Large-Scale Video Generative Models."](https://arxiv.org/abs/2503.20314) arXiv:2503.20314 (2025). 第 4.3 节。

[2] Rajbhandari et al. ["ZeRO: Memory Optimizations Toward Training Trillion Parameter Models."](https://arxiv.org/abs/1910.02054) arXiv:1910.02054 (2019).

[3] Zhao et al. ["PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel."](https://arxiv.org/abs/2304.11277) arXiv:2304.11277 (2023).

[4] Chen et al. ["Training Deep Nets with Sublinear Memory Cost."](https://arxiv.org/abs/1604.06174) arXiv:1604.06174 (2016).

[5] Shoeybi et al. ["Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism."](https://arxiv.org/abs/1909.08053) arXiv:1909.08053 (2019).

[6] Korthikanti et al. ["Reducing Activation Recomputation in Large Transformer Models."](https://arxiv.org/abs/2205.05198) arXiv:2205.05198 (2022).

[7] Jacobs et al. ["DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models."](https://arxiv.org/abs/2309.14509) arXiv:2309.14509 (2023).

[8] Liu et al. ["Ring Attention with Blockwise Transformers for Near-Infinite Context."](https://arxiv.org/abs/2310.01889) arXiv:2310.01889 (2023).

[9] Huang et al. ["GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism."](https://arxiv.org/abs/1811.06965) arXiv:1811.06965 (2018).

[10] Fang et al. ["PipeFusion: Patch-level Pipeline Parallelism for Diffusion Transformers Inference."](https://arxiv.org/abs/2405.14430) arXiv:2405.14430 (2024).

[11] Kong et al. ["HunyuanVideo: A Systematic Framework for Large Video Generative Models."](https://arxiv.org/abs/2412.03603) arXiv:2412.03603 (2024). 第 5.3 节。

[12] Wan Team. ["Wan2.2."](https://github.com/Wan-Video/Wan2.2) GitHub (2025).

[13] RL-Kernel Team. ["Zero mismatch RL on MiniMax-H3."](https://github.com/RL-Align/RL-Kernel/blob/main/docs/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md) GitHub (Dec 2026).
