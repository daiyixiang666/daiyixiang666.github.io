---
title: "Understanding timestep reweighting and loss reweighting in diffusion models"
description: "First make the loss about the same size at every timestep, then use the timestep sampling distribution to decide where to train more."
---

Each training step of a diffusion model draws a random timestep, adds the matching amount of noise to an image, asks the network for a prediction, and computes the loss. Models differ a lot in how they draw the timestep and how they weight the loss:

* SD3 draws middle timesteps more often and the two ends less.
* SenseNova-U1, when training on 2048² images, draws almost only very noisy timesteps. In half of its samples, noise makes up more than 94% of the input.
* EDM changes the sampling distribution and also multiplies the loss at each timestep by a weight.

Changing the sampling distribution is timestep reweighting. Multiplying the loss by a weight is loss reweighting. The way I understand it, each has its own job:

1. **Loss reweighting makes the loss about the same size at every timestep**, so that no timestep dominates training.
2. **Timestep reweighting decides where to train more.** Once the losses are aligned, draw a range more often if you want the model to learn more there.

## 1. Notation

Let $\sigma\in[0,1]$ be the timestep, meaning how much of the input is noise: $\sigma=0$ is the clean image and $\sigma=1$ is pure noise. The noisy image is

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\epsilon .
$$

The network looks at $x_\sigma$ and predicts $v=\epsilon-x$; call its output $\hat v$. One training sample draws an image $x$, a noise $\epsilon$ and a $\sigma$, and gives one loss:

$$
w(\sigma)\,\big\|\hat v-v\big\|^2 .
$$

$\sigma$ is drawn from the sampling distribution $p(\sigma)$, and $w(\sigma)$ is the weight on the loss. Timestep reweighting changes $p$, and loss reweighting changes $w$.

## 2. Make the loss about the same size at every timestep

First, what exactly is being compared? Fix one timestep, say $\sigma=0.5$, and try many images and many noises. Each try gives one loss. If four tries give 0.8, 1.2, 0.9 and 1.1, their average is 1.0, and that is the **mean loss** at $\sigma=0.5$. As a formula, fix $\sigma$ and average over images and noise:

$$
L(\sigma)=w(\sigma)\;\mathbb E_{x,\epsilon}\big\|\hat v-v\big\|^2 .
$$

Every $\sigma$ has its own $L(\sigma)$. **"About the same size" means these $L(\sigma)$ are of the same order of magnitude.** 1.2 at $\sigma=0.1$ and 2.0 at $\sigma=0.5$ is fine; 0.01 at one and 1 at the other is a problem. How much single losses fluctuate at a fixed $\sigma$ does not matter here.

Why is a large gap a problem? Because the total loss averages these mean losses once more, by how often each $\sigma$ is drawn:

$$
\text{total loss}=\int p(\sigma)\,L(\sigma)\,d\sigma .
$$

All timesteps share one network. Suppose two timesteps are drawn equally often, and the loss at $\sigma=0.9$ is 100 times the loss at $\sigma=0.1$. Then a 1% drop at $\sigma=0.9$ is worth as much as removing the loss at $\sigma=0.1$ entirely. Training looks after $\sigma=0.9$ and learns very little at $\sigma=0.1$. That is what being dominated means.

Two approaches are common in practice:

* **Flow matching: just use $w=1$.** It computes the loss on $v=\epsilon-x$. When there is little noise, $\epsilon$ is hard to guess; when there is a lot, $x$ is hard to guess. So the loss does not fall to 0 at either end, and the timesteps are already similar in size. The training code of Sana, HunyuanVideo-1.5 and Open-Sora 2.0 uses no weighting by default.
* **EDM2: divide by the current mean loss.** A very small extra network tracks the mean loss at each $\sigma$, and the loss is divided by it, which keeps every $L(\sigma)$ near 1 throughout training ([Karras et al. 2024](https://arxiv.org/abs/2312.02696)).

This holds whether the network outputs $x$ or $v$. If it outputs $x$, convert to $v$ before computing the loss.

Since $p$ and $w$ are multiplied together, why not use $w$ to emphasize some timesteps? With very uneven weights, a few samples get very large gradients and training becomes noisier. Drawing those timesteps more often is steadier.

## 3. Where to train more: how models draw timesteps

Most sampling distributions come from two steps. First draw $\sigma$ from a logit-normal, which has more mass in the middle and less at the ends. Then apply a shift, which pushes the whole distribution toward more noise:

$$
\sigma'=\frac{s\,\sigma}{1+(s-1)\,\sigma},\qquad s>1 .
$$

A larger $s$ pushes further. Here are the distributions several models actually train with. The left side shows the noise level $\sigma$, the right side shows the SNR once resolution is taken into account, and each row is one model:

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-sampling-en-mobile.svg" /><img src="/figures/tw-sampling-en.svg" alt="Each row shows two distributions for one model at one training resolution: noise level σ on the left, SNR with resolution taken into account on the right. Medians (σ, SNR): SiT 256² 0.50, 1.0; SD3 and LightningDiT 256² 0.50, 1.0; JiT 256² 0.69, 0.20; JiT 1024² 0.90, 0.20; Sana 512² 0.75, 0.44; Sana 1024² 0.75, 1.8; SenseNova-U1 1024² 0.90, 0.20; SenseNova-U1 2048² 0.95, 0.20; HunyuanVideo-1.5 480p 0.75, 0.69; MAGI-1 720p 0.75, 1.6; Cosmos-Predict2.5 720p 0.83, 0.55; RAE 256² 0.87, 0.02." loading="lazy" /></picture>
<figcaption>Figure 1: Timestep distributions used in training. On both sides, further right means more noise; dots and numbers are medians. The right side is the SNR after averaging every image back to 256², explained below. Each curve is scaled separately, so compare only position and shape. Parameters come from papers and official training code, listed at the end. JiT and SenseNova-U1 scale the noise instead of shifting, shown here as the equivalent σ. The extra 5% of high-noise samples in Cosmos-Predict2.5 is not drawn.</figcaption>
</figure>

### Noise level or SNR?

On the left of Figure 1, SenseNova-U1 at 2048² is pushed further than at 1024². On the right, the two coincide. To see why, start with the SNR, the ratio of signal power to noise power.

Start with a single pixel. In $x_\sigma=(1-\sigma)x+\sigma\epsilon$, the signal has coefficient $1-\sigma$ and the noise has coefficient $\sigma$. Taking the variance of both image and noise as 1,

$$
\text{per-pixel SNR}=\left(\frac{1-\sigma}{\sigma}\right)^2 .
$$

It depends only on $\sigma$. So for a single pixel, noise level and SNR say the same thing: the same $\sigma$ gives the same SNR at any resolution.

But the network sees the whole image. At higher resolution the same region is drawn with more pixels, and those pixels look alike, so averaging them cancels noise. Suppose each side becomes $k$ times longer, so 1 pixel becomes $k^2$ pixels:

* After averaging, the signal barely changes, and its coefficient is still $1-\sigma$.
* Averaging $k^2$ independent noises divides the standard deviation by $k$, so the coefficient goes from $\sigma$ to $\sigma/k$.

Therefore

$$
\text{SNR after averaging}=\left(\frac{1-\sigma}{\sigma/k}\right)^2=k^2\left(\frac{1-\sigma}{\sigma}\right)^2 .
$$

In other words, **at the same noise level, higher resolution has a higher effective SNR, and the content is easier to see.** Here it is on a photo:

<figure>
<picture><source media="(max-width: 560px)" srcset="/figures/tw-snr-en-mobile.svg" /><img src="/figures/tw-snr-en.svg" alt="A coffee cup photo with noise in three settings. At 64² and σ=0.70 it is barely visible. At 256² and the same σ the cup is clear, and averaging down to 64² gives SNR 2.9. At 256² with σ raised to 0.90, the averaged SNR is back to 0.18, as hard to see as 64²." loading="lazy" /></picture>
<figcaption>Figure 2: The same photo with noise. The left two columns share the same σ and the same per-pixel SNR, yet 256² is clearly easier to see, because its SNR after averaging is 16 times that of 64². On the right, σ is raised to 0.90, and only then does the averaged SNR match 64². Photo: Rachel Michetti, CC0.</figcaption>
</figure>

So the thing to look at is **the SNR after averaging the same region**. To make high resolution as hard as low resolution, the extra $k^2$ has to be cancelled, and a shift does that. The shift formula gives $1-\sigma'=\dfrac{1-\sigma}{1+(s-1)\sigma}$. Divide by $\sigma'$ and the denominators cancel:

$$
\frac{1-\sigma'}{\sigma'}=\frac{1-\sigma}{s\,\sigma}=\frac1s\cdot\frac{1-\sigma}{\sigma}.
$$

The SNR is the square of this ratio, so a shift multiplies the SNR by $1/s^2$, and $s=k$ cancels it exactly. In Figure 2, $k=4$ takes $\sigma$ from 0.70 to 0.90.

The right side of Figure 1 is converted this way. Average every image back to 256²: if the side is $k$ times 256, multiply the per-pixel SNR by $k^2$, so 16 for 1024² and 64 for 2048². For non-square frames, $k^2$ comes from the area.

Comparing the two sides shows three things:

* **SenseNova-U1 is not extreme after all.** It is pushed furthest on the left, but on the right 1024² and 2048² coincide, and both match JiT. They use the same sampling distribution and scale the noise with the side length.
* **Sana trains cleaner at 1024² than at 512².** Both use $s=3$, so the left side is identical; on the right, the SNR at 1024² is 4 times that at 512².
* **Most median SNRs fall between 0.2 and 2.** Much of the spread on the left comes only from different training resolutions.

RAE is the exception. It trains at 256², and its shift comes from the latent dimension, so converting for resolution does not move it.

The conversion is rough. Neighboring pixels are not identical, so the real gain in SNR is less than $k^2$. For models trained on latents, such as Sana, a "pixel" is one latent position, and different VAEs cannot be compared exactly.

Video and high-dimensional latents work the same way. Neighboring frames look alike, or one region is described by many numbers, so the SNR after averaging goes up, and the distribution has to move toward more noise. Figure 1 leaves these two effects out, so the real SNR of the video models is higher than shown.

### Does pushing toward high noise help?

Results from several papers say yes, but only up to a point:

* **SD3: favoring the middle beats uniform sampling.** On ImageNet, FID drops from 49.70 to 45.78 ([Esser et al. 2024](https://arxiv.org/abs/2403.03206)).
* **JiT: training directly on pixels needs more noise, up to a point.** Moving only the logit-normal mean from 0 toward more noise gives FIDs of 14.44, 9.79, 8.62 and 8.99, so pushing too far hurts again ([Li & He 2025](https://arxiv.org/abs/2511.13720)).
* **RAE: high-dimensional tokens need a shift too.** Each latent token has 768 dimensions, and the authors compute the shift from the total dimension. Adding it takes FID from 23.08 to 4.81 ([Zheng et al. 2025](https://arxiv.org/abs/2510.11690)).
* **Cosmos-Predict2.5: too little practice at the highest noise shows up in the video.** The authors saw abrupt jumps between frames and suspected too few high-noise samples. They now draw 5% of samples from the noisiest 2%, which clearly reduced the jumps ([NVIDIA 2025](https://arxiv.org/abs/2511.00062)).
* **MAGI-1: about 70% of training goes to the noisiest 30%.** The reason given is that video repeats more information than images, though the paper calls the choice heuristic ([Sand AI 2025](https://arxiv.org/abs/2505.13211)).

### What pushing far costs

Averaging cancels noise only for the rough content. A detail covers just a few pixels, with few similar ones to average, so its difficulty still depends on the per-pixel SNR, and it has to be learned at small $\sigma$.

The training budget is fixed, so more samples at high noise means fewer at small $\sigma$, and pushing too far may leave detail undertrained. JiT's worse FID at the far end fits this explanation, but the paper does not test whether detail is the cause, so this is my guess.

By per-pixel SNR, SenseNova-U1 is the most extreme: at 2048², only about 0.016% of samples have $\sigma<0.5$. The paper's reason is exactly to keep the SNR consistent across resolutions. It does not compare pushing less or more, so we cannot yet say this position is the best one.

## References

[1] Karras et al. ["Analyzing and Improving the Training Dynamics of Diffusion Models."](https://arxiv.org/abs/2312.02696) CVPR 2024.

[2] Esser et al. ["Scaling Rectified Flow Transformers for High-Resolution Image Synthesis."](https://arxiv.org/abs/2403.03206) ICML 2024.

[3] Li & He. ["Back to Basics: Let Denoising Generative Models Denoise."](https://arxiv.org/abs/2511.13720) arXiv:2511.13720 (2025).

[4] Zheng et al. ["Diffusion Transformers with Representation Autoencoders."](https://arxiv.org/abs/2510.11690) arXiv:2510.11690 (2025).

[5] NVIDIA. ["World Simulation with Video Foundation Models for Physical AI."](https://arxiv.org/abs/2511.00062) arXiv:2511.00062 (2025).

[6] Sand AI. ["MAGI-1: Autoregressive Video Generation at Scale."](https://arxiv.org/abs/2505.13211) arXiv:2505.13211 (2025).

[7] SenseNova. ["SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture."](https://arxiv.org/abs/2605.12500) arXiv:2605.12500 (2026).

[8] Karras et al. ["Elucidating the Design Space of Diffusion-Based Generative Models."](https://arxiv.org/abs/2206.00364) NeurIPS 2022.

Parameter sources for Figure 1: [LightningDiT](https://github.com/hustvl/LightningDiT/blob/f315f25b6aaad600b4d8e50a8167ce06f2e957f3/transport/transport.py#L113-L118), [SiT](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/transport.py#L111), [JiT](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L63), [Sana](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/1024ms/Sana_1600M_img1024.yaml#L68-L75), [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/60783e704160023913bee78f0b47036d393d4dfa/train.py#L751-L755), [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/schedulers/rectified_flow.py#L130-L135), [RAE](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/src/stage2/transport/transport.py#L181), [SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1/blob/d2d9bd1426670bc46b5a344b7da4b9a888b8d6df/training/shell/train_u1/U1.5_8B.sh#L75-L88). SD3 and MAGI-1 are from the papers. The resolution conversion also uses the [Sana 512² config](https://github.com/NVlabs/Sana/blob/c17cebdc05be3e3475227dacfb09ba906b6d0c3c/configs/sana_config/512ms/Sana_1600M_img512.yaml#L69-L74) and the noise scales in Appendix A of the JiT paper; HunyuanVideo-1.5 uses the 480p default of its training script.
