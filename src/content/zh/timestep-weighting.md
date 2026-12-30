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

训练的总 loss 由三样东西决定：

$$
\mathcal L=\int \underbrace{p(\sigma)}_{\text{抽到的概率}}\;\underbrace{w(\sigma)}_{\text{loss 权重}}\;\underbrace{\ell(\sigma)}_{\text{平均 loss}}\;d\sigma .
$$

其中 $\ell(\sigma)$ 是固定 $\sigma$、对所有图像和噪声取平均的 loss。Timestep reweighting 改 $p$，loss reweighting 改 $w$。

## 2. 让每个 timestep 的 loss 差不多大

这里要差不多大的是 $w(\sigma)\,\ell(\sigma)$，也就是乘完权重之后的平均 loss。

所有 timestep 共用一个网络。假设 $\sigma=0.9$ 的 loss 是 $\sigma=0.1$ 的 100 倍，那么前者只要降低 1%，就抵得上后者全部降到 0。训练自然只顾 $\sigma=0.9$，$\sigma=0.1$ 几乎学不到，这就是被 dominate。

实际训练中有两种常见的做法：

* **Flow matching：直接取 $w=1$。** 它在 $v=\epsilon-x$ 上算 loss。噪声小时，$\epsilon$ 猜不准；噪声大时，$x$ 猜不准。所以两头的 loss 都不会掉到 0，各个 timestep 本来就差不多大。Sana、HunyuanVideo-1.5、Open-Sora 2.0 的训练代码默认都不加权。
* **EDM2：除以当前的平均 loss。** 训练时另外学一个很小的网络，记录每个 $\sigma$ 现在的平均 loss，再用它去除，让每个 $\sigma$ 的 loss 一直在 1 附近（[Karras et al. 2024](https://arxiv.org/abs/2312.02696)）。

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
<figcaption>图 1：各模型训练时的 timestep 抽样分布，越靠右噪声越大。圆点是中位数，右边是抽到 σ > 0.7 的比例。每行的高度单独缩放，只比较位置和形状。参数来自论文和官方训练代码；SenseNova-U1 用的是放大噪声的写法，这里换算成了等价的 σ；Cosmos-Predict2.5 另外固定抽取的 5% 高噪声样本没有画。代码出处见文末。</figcaption>
</figure>

### 为什么有的模型要推得这么远

**因为数据越冗余，同样的噪声就越遮不住它。** 高分辨率图像里相邻像素很像，视频里相邻的帧很像。加了噪声以后，把相近的位置平均一下，还是能看出大致内容。所以分辨率越高、帧数越多，就要用越大的噪声，才能让模型真正练习“从看不清的输入里搭出结构”。而生成时第一步面对的就是纯噪声，这个能力不能缺。

几篇论文里的结果都支持这一点：

* **SD3：多抽中间比均匀抽好。** 在 ImageNet 上，FID 从 49.70 降到 45.78（[Esser et al. 2024](https://arxiv.org/abs/2403.03206)）。
* **JiT：直接在像素上训练，要偏向噪声大的一端，但不能太偏。** 只改 logit-normal 的均值，从 0 逐步推向噪声端，FID 依次是 14.44、9.79、8.62、8.99，推过头又会变差（[Li & He 2025](https://arxiv.org/abs/2511.13720)）。
* **RAE：每个 token 的维度很高时，也要推。** 它的 latent 每个 token 有 768 维，信息同样很冗余。加上 shift 后，FID 从 23.08 降到 4.81（[Zheng et al. 2025](https://arxiv.org/abs/2510.11690)）。
* **Cosmos-Predict2.5：噪声最大的那一段练得不够，视频会出问题。** 作者看到画面在帧与帧之间突然跳变，怀疑是高噪声的样本太少。他们专门拿出 5% 的样本，放在噪声最大的 2% 里，跳变明显减少（[NVIDIA 2025](https://arxiv.org/abs/2511.00062)）。
* **MAGI-1：把约 70% 的训练量放在噪声最大的 30%。** 理由也是视频比图像更冗余，不过论文说这是凭经验定的（[Sand AI 2025](https://arxiv.org/abs/2505.13211)）。

### 推得远有什么代价

总的训练量是固定的，噪声大的一端多抽，噪声小的一端就少抽。噪声小的 timestep 主要负责细节，所以推得太远，细节可能练得不够。JiT 推过头后 FID 变差，和这个解释相符，但论文没有单独验证是不是细节的问题，这里只是我的推测。

SenseNova-U1 是图里最极端的一个：2048² 时，$\sigma<0.5$ 的样本只有约 0.016%。论文给出的理由是让不同分辨率的信噪比保持一致，没有给出推得更近或更远的对比，所以还不能说这个位置就是最好的。

## 参考

[1] Karras et al. ["Analyzing and Improving the Training Dynamics of Diffusion Models."](https://arxiv.org/abs/2312.02696) CVPR 2024.

[2] Esser et al. ["Scaling Rectified Flow Transformers for High-Resolution Image Synthesis."](https://arxiv.org/abs/2403.03206) ICML 2024.

[3] Li & He. ["Back to Basics: Let Denoising Generative Models Denoise."](https://arxiv.org/abs/2511.13720) arXiv:2511.13720 (2025).

[4] Zheng et al. ["Diffusion Transformers with Representation Autoencoders."](https://arxiv.org/abs/2510.11690) arXiv:2510.11690 (2025).

[5] NVIDIA. ["World Simulation with Video Foundation Models for Physical AI."](https://arxiv.org/abs/2511.00062) arXiv:2511.00062 (2025).

[6] Sand AI. ["MAGI-1: Autoregressive Video Generation at Scale."](https://arxiv.org/abs/2505.13211) arXiv:2505.13211 (2025).

[7] SenseNova. ["SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture."](https://arxiv.org/abs/2605.12500) arXiv:2605.12500 (2026).

[8] Karras et al. ["Elucidating the Design Space of Diffusion-Based Generative Models."](https://arxiv.org/abs/2206.00364) NeurIPS 2022.

图 1 的参数出处：[LightningDiT](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118)、[SiT](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111)、[BLIP3o](https://github.com/JiuhaiChen/BLIP3o/blob/41b8a90094b8d934f063bad1cf8d8f1a6a82eae9/blip3o/model/language_model/blip3o_qwen.py#L147-L166)、[JiT](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63)、[Sana](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75)、[HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755)、[Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135)、[RAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181)、[SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88)。SD3 和 MAGI-1 取自论文。
