---
title: "关于 diffusion model 中 timestep reweighting 和 loss reweighting 的理解"
description: "先让每个 timestep 的 loss 差不多大，再用 timestep 的抽样分布决定在哪里多训练。"
---

训练 diffusion model 时，每一步先随机抽一个 timestep，给图像加上对应强度的噪声，让网络去预测，再算 loss。timestep 怎么抽、loss 怎么加权，不同模型的做法差别很大：

* SD3 多抽中间的 timestep，两头抽得少。
* SenseNova-U1 训练 2048² 的图像时，几乎只抽噪声很大的 timestep，有一半的样本，噪声占比超过 94%。
* EDM 不仅换了抽样分布，还给每个 timestep 的 loss 乘了一个权重。

改抽样分布叫 timestep reweighting，给 loss 乘权重叫 loss reweighting。我的理解是，两者各管一件事：

1. **Loss reweighting 让每个 timestep 的 loss 差不多大**，训练不会被某些 timestep dominate。
2. **Timestep reweighting 决定在哪里多训练。** loss 对齐以后，想让模型多学哪一段，就多抽哪一段。

## 1. 符号

用 $\sigma\in[0,1]$ 表示 timestep，也就是噪声占多少：$\sigma=0$ 是干净图像，$\sigma=1$ 是纯噪声。加噪后的图像是

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon .
$$

网络看着 $x_\sigma$ 去预测 $v=\epsilon-x$，记它的输出为 $\hat v$。一次训练抽一张图 $x$、一份噪声 $\epsilon$ 和一个 $\sigma$，算出一个 loss：

$$
w(\sigma)\,\big\|\hat v-v\big\|^2 .
$$

$\sigma$ 从抽样分布 $p(\sigma)$ 里抽，$w(\sigma)$ 是乘在 loss 上的权重。Timestep reweighting 改 $p$，loss reweighting 改 $w$。

## 2. 让每个 timestep 的 loss 差不多大

先说清楚比的是什么。固定一个 timestep，比如 $\sigma=0.5$，换很多张图、很多份噪声，每次都会算出一个 loss。假设四次分别是 0.8、1.2、0.9、1.1，平均下来是 1.0，这就是 $\sigma=0.5$ 的**平均 loss**。写成公式，就是固定 $\sigma$，对图像和噪声取平均：

$$
L(\sigma)=w(\sigma)\;\mathbb E_{x,\epsilon}\big\|\hat v-v\big\|^2 .
$$

每个 $\sigma$ 都有自己的 $L(\sigma)$。**“差不多大”是指这些 $L(\sigma)$ 在同一个量级**：$\sigma=0.1$ 是 1.2、$\sigma=0.5$ 是 2.0，没有问题；一个是 0.01、另一个是 1，就有问题。同一个 $\sigma$ 下，单次 loss 的上下波动不用管。

为什么差太多会有问题？因为总 loss 就是把各个 $\sigma$ 的平均 loss，再按抽到的概率平均一次：

$$
\text{总 loss}=\int p(\sigma)\,L(\sigma)\,d\sigma .
$$

所有 timestep 共用一个网络。假设 $\sigma=0.1$ 和 $\sigma=0.9$ 抽到的概率一样，而 $\sigma=0.9$ 的 loss 是 $\sigma=0.1$ 的 100 倍，那么 $\sigma=0.9$ 只要降低 1%，就抵得上 $\sigma=0.1$ 全部降到 0。训练自然只顾 $\sigma=0.9$，$\sigma=0.1$ 几乎学不到，这就是被 dominate。

实际训练中有两种常见的做法：

* **Flow matching：直接取 $w=1$。** 它在 $v=\epsilon-x$ 上算 loss。噪声小时，$\epsilon$ 猜不准；噪声大时，$x$ 猜不准。所以两头的 loss 都不会掉到 0，各个 timestep 本来就差不多大。Sana、HunyuanVideo-1.5、Open-Sora 2.0 的训练代码默认都不加权。
* **EDM2：除以当前的平均 loss。** 训练时另外学一个很小的网络，记录每个 $\sigma$ 现在的平均 loss，再用它去除，让每个 $L(\sigma)$ 一直在 1 附近（[Karras et al. 2024](https://arxiv.org/abs/2312.02696)）。

网络输出 $x$ 还是 $v$ 不影响这个结论，输出 $x$ 时换算到 $v$ 上算 loss 就行。

既然 $p$ 和 $w$ 是乘在一起的，为什么不用 $w$ 来强调某些 timestep？因为权重很不均匀时，少数样本的梯度会特别大，训练更抖。想多学某一段，多抽几次更稳。

## 3. 在哪里多训练：不同模型怎么抽 timestep

大多数模型的抽样分布由两步得到。先从 logit-normal 里抽一个 $\sigma$，它中间多、两头少；再做一次 shift，把整个分布推向噪声更大的一端：

$$
\sigma'=\frac{s\,\sigma}{1+(s-1)\,\sigma},\qquad s>1 .
$$

$s$ 越大，推得越远。把几个模型训练时实际用的分布放在一起看：

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-sampling-zh-mobile.svg" /><img src="/figures/tw-sampling-zh.svg" alt="九行密度曲线，横轴是 σ。抽到 σ 大于 0.7 的比例从上到下：SD3 和 LightningDiT 20%，SiT 和 BLIP3o 30%，JiT 48%，Sana 和 HunyuanVideo-1.5 60%，MAGI-1 69%，Cosmos-Predict2.5 78%，RAE 86%，SenseNova-U1 1024² 95%，2048² 99%。" loading="lazy" /></picture>
<figcaption>图 1：各模型训练时的 timestep 抽样分布，越靠右噪声越大，最下面一行是每个 σ 对应的单个像素 SNR。圆点是中位数，右边是抽到 σ > 0.7 的比例。每行的高度单独缩放，只比较位置和形状。参数来自论文和官方训练代码；SenseNova-U1 用的是放大噪声的写法，这里换算成了等价的 σ；Cosmos-Predict2.5 另外固定抽取的 5% 高噪声样本没有画。代码出处见文末。</figcaption>
</figure>

### 该看噪声水平，还是看 SNR

图里 SenseNova-U1 的 2048² 比 1024² 更靠右。要看懂为什么，得看 SNR，也就是信号和噪声的强度之比。

先看单个像素。$x_\sigma=(1-\sigma)x+\sigma\epsilon$ 里，信号的系数是 $1-\sigma$，噪声的系数是 $\sigma$。把图像和噪声的方差都当作 1，那么

$$
\text{单个像素的 SNR}=\left(\frac{1-\sigma}{\sigma}\right)^2 .
$$

它只由 $\sigma$ 决定。所以对单个像素来说，看噪声水平和看 SNR 是一回事，$\sigma$ 相同，SNR 就相同，和分辨率无关。

但网络看的是整张图。同一块画面，在高分辨率下由更多像素来画，这些像素又很像，把它们平均一下，噪声就互相抵消了。假设边长变成 $k$ 倍，原来的 1 个像素变成 $k^2$ 个：

* 平均以后，信号基本不变，系数还是 $1-\sigma$。
* $k^2$ 份独立的噪声取平均，标准差变成原来的 $1/k$，系数从 $\sigma$ 变成 $\sigma/k$。

所以

$$
\text{平均后的 SNR}=\left(\frac{1-\sigma}{\sigma/k}\right)^2=k^2\left(\frac{1-\sigma}{\sigma}\right)^2 .
$$

也就是说，**噪声水平相同，分辨率越高，实际的 SNR 越高，画面越容易看清。** 用一张照片试一下：

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-snr-zh-mobile.svg" /><img src="/figures/tw-snr-zh.svg" alt="同一张咖啡杯照片加噪后的三种情况。64² 在 σ=0.70 时几乎看不清；256² 在同样的 σ 下能看清杯子，平均成 64² 后 SNR 是 2.9；256² 把 σ 提高到 0.90，平均后 SNR 回到 0.18，和 64² 一样难看清。" loading="lazy" /></picture>
<figcaption>图 2：同一张照片加噪。左边两列的 σ 相同，单个像素的 SNR 也相同，但 256² 明显更容易看清，因为平均后的 SNR 是 64² 的 16 倍。右边把 σ 提高到 0.90，平均后的 SNR 才和 64² 一样。照片：Rachel Michetti，CC0。</figcaption>
</figure>

所以该看的是**同一块画面平均后的 SNR**。想让高分辨率和低分辨率一样难，就要抵消多出来的 $k^2$，办法就是 shift。先由 shift 公式算出 $1-\sigma'=\dfrac{1-\sigma}{1+(s-1)\sigma}$，再除以 $\sigma'$，分母约掉：

$$
\frac{1-\sigma'}{\sigma'}=\frac{1-\sigma}{s\,\sigma}=\frac1s\cdot\frac{1-\sigma}{\sigma}.
$$

SNR 是这个比值的平方，所以 shift 会让 SNR 变成原来的 $1/s^2$，取 $s=k$ 正好抵消。图 2 里 $k=4$，$\sigma$ 就从 0.70 变成 0.90。

现在把各个模型都按分辨率换算一遍。做法是把画面统一平均回 256²：边长是 256 的 $k$ 倍，就把 SNR 乘 $k^2$。比如 1024² 乘 16，2048² 乘 64。

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-snr-dist-zh-mobile.svg" /><img src="/figures/tw-snr-dist-zh.svg" alt="各模型按分辨率换算后的 SNR 分布，中位数依次是：LightningDiT 256² 1.0，Sana 512² 0.44，Sana 1024² 1.8，JiT 256² 和 1024² 都是 0.2，SenseNova-U1 1024² 和 2048² 都是 0.2，HunyuanVideo-1.5 480p 0.69，Cosmos-Predict2.5 720p 0.55，MAGI-1 720p 1.6，RAE 256² 0.021。" loading="lazy" /></picture>
<figcaption>图 3：考虑分辨率之后的抽样分布，越靠右噪声越大。虚线是换算前，也就是单个像素的 SNR；蓝色是统一平均回 256² 之后。256² 的模型不用换算，所以没有虚线。非方形的画面用面积算 k²。在 latent 上训练的模型，“单个像素”指 latent 的一个位置。相邻位置并不完全相同，实际增加的 SNR 会少于 k²，不同 VAE 之间也只能粗略比较。</figcaption>
</figure>

和图 1 对比，有三点变化：

* **SenseNova-U1 其实不极端。** 图 1 里它推得最远，换算后 1024² 和 2048² 完全重合，也和 JiT 在 256² 上的分布一样。它们用的是同一套抽样分布，只是噪声跟着边长一起放大。
* **Sana 的 1024² 比 512² 更干净。** 两个分辨率都用 $s=3$，没有跟着分辨率变，所以换算后 1024² 的 SNR 是 512² 的 4 倍。
* **大多数模型的中位数落在 0.2 到 2 之间。** 图 1 里看起来差别很大，很大一部分只是因为训练分辨率不同。

RAE 是例外。它在 256² 上训练，shift 来自 latent 的维度，按分辨率换算不会改变它的位置。

视频和高维 latent 也是同样的道理：相邻的帧很像，或者同一块画面用很多个数来表示，平均后的 SNR 都会变高，所以也要往噪声大的一端推。图 3 没有算这两部分，视频模型实际的 SNR 会比图上更高。

### 往高噪声推，有没有用

从几篇论文的结果看，是有用的，但不是越远越好：

* **SD3：多抽中间比均匀抽好。** 在 ImageNet 上，FID 从 49.70 降到 45.78（[Esser et al. 2024](https://arxiv.org/abs/2403.03206)）。
* **JiT：直接在像素上训练，要偏向噪声大的一端，但不能太偏。** 只改 logit-normal 的均值，从 0 逐步推向噪声端，FID 依次是 14.44、9.79、8.62、8.99，推过头又会变差（[Li & He 2025](https://arxiv.org/abs/2511.13720)）。
* **RAE：每个 token 的维度很高时，也要推。** 它的 latent 每个 token 有 768 维，作者按总维度来算 shift。加上以后，FID 从 23.08 降到 4.81（[Zheng et al. 2025](https://arxiv.org/abs/2510.11690)）。
* **Cosmos-Predict2.5：噪声最大的那一段练得不够，视频会出问题。** 作者看到画面在帧与帧之间突然跳变，怀疑是高噪声的样本太少。他们专门拿出 5% 的样本，放在噪声最大的 2% 里，跳变明显减少（[NVIDIA 2025](https://arxiv.org/abs/2511.00062)）。
* **MAGI-1：把约 70% 的训练量放在噪声最大的 30%。** 理由是视频里重复的信息比图像多，不过论文说这是凭经验定的（[Sand AI 2025](https://arxiv.org/abs/2505.13211)）。

### 推得远有什么代价

平均能抵消噪声，但只对大致内容有效。细节只占几个像素，没有那么多相似的像素可以平均，所以细节的难度还是看单个像素的 SNR，要在 $\sigma$ 小的时候学。

总的训练量是固定的，噪声大的一端多抽，$\sigma$ 小的一端就少抽，推得太远，细节可能练得不够。JiT 推过头后 FID 变差，和这个解释相符，但论文没有单独验证是不是细节的问题，这里只是我的推测。

按单个像素看，SenseNova-U1 是最极端的一个：2048² 时，$\sigma<0.5$ 的样本只有约 0.016%。论文给出的理由就是让不同分辨率的 SNR 保持一致，没有给出推得更近或更远的对比，所以还不能说这个位置就是最好的。

## 参考

[1] Karras et al. ["Analyzing and Improving the Training Dynamics of Diffusion Models."](https://arxiv.org/abs/2312.02696) CVPR 2024.

[2] Esser et al. ["Scaling Rectified Flow Transformers for High-Resolution Image Synthesis."](https://arxiv.org/abs/2403.03206) ICML 2024.

[3] Li & He. ["Back to Basics: Let Denoising Generative Models Denoise."](https://arxiv.org/abs/2511.13720) arXiv:2511.13720 (2025).

[4] Zheng et al. ["Diffusion Transformers with Representation Autoencoders."](https://arxiv.org/abs/2510.11690) arXiv:2510.11690 (2025).

[5] NVIDIA. ["World Simulation with Video Foundation Models for Physical AI."](https://arxiv.org/abs/2511.00062) arXiv:2511.00062 (2025).

[6] Sand AI. ["MAGI-1: Autoregressive Video Generation at Scale."](https://arxiv.org/abs/2505.13211) arXiv:2505.13211 (2025).

[7] SenseNova. ["SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture."](https://arxiv.org/abs/2605.12500) arXiv:2605.12500 (2026).

[8] Karras et al. ["Elucidating the Design Space of Diffusion-Based Generative Models."](https://arxiv.org/abs/2206.00364) NeurIPS 2022.

图 1 的参数出处：[LightningDiT](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118)、[SiT](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111)、[BLIP3o](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166)、[JiT](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63)、[Sana](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75)、[HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755)、[Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135)、[RAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181)、[SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88)。SD3 和 MAGI-1 取自论文。图 3 另外用到 [Sana 512² 的配置](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/512ms/Sana_1600M_img512.yaml#L69-L74)和 JiT 论文附录 A 的噪声倍数；HunyuanVideo-1.5 按训练脚本默认的 480p 算。
