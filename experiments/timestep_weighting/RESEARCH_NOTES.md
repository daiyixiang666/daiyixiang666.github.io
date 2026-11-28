# Timestep reweighting vs loss reweighting：调研笔记（附录素材）

核查日期 2026-11-28。代码结论都读自固定 commit 的源码（未运行），论文结论都对过 arXiv 原文。标 **[paper]** 的只来自论文，标 **[my reading]** 的是手工追代码得出、未运行验证。

---

## 0. 记号与三个恒等式

- **时间方向不统一**，比较前务必先换算：
  - **t=1 是干净图**：Wan 论文、JiT、SenseNova、SiT、LightningDiT、Lumina-2.0、Show-o2、OmniGen2、transfusion-pytorch、Movie Gen、HunyuanVideo 论文、MAGI-1。
  - **σ=1 是噪声**：SD3、FLUX、diffusers、DiffSynth、HunyuanVideo-1.5 代码、Open-Sora 2.0、LTX、Cosmos-Predict2.5、REPA、RAE、BAGEL、BLIP3o。
- 下面统一用 σ = 噪声占比，`x_σ = (1−σ)x + σε`。shift 记为 `shift_s(σ) = sσ / (1+(s−1)σ)`。

1. **shift 就是平移 logit 均值。** 由 `logit shift_s(σ) = logit σ + ln s` 可得：logit-normal(m, std) 经 shift s 后是 logit-normal(m + ln s, std)。FLUX.1 Kontext 附录 A.2 也写明了这一点 [paper]。FLUX 的动态 shift `e^μ/(e^μ+(1/σ−1))` 就是 s = e^μ。
2. **放大噪声也是一种 shift。** 噪声乘 c（`x + cε` 型），SNR 除以 c²，等价于 odds 乘 c，也就是 logit 均值移动 ln c。区别在于网络输入的幅值也变了，所以 SenseNova 额外加了 noise-scale embedding。JiT 和 SenseNova 用的是这一种。
3. **采样与加权在期望上等价。** `E_{σ~p}[w(σ) ℓ(σ)] = Z · E_{σ~q}[ℓ(σ)]`，其中 q ∝ p·w，Z = E_p[w]。SD3 式 (18)：用 π(t) 采样等价于均匀采样再乘 `w = t/(1−t)·π(t)`（ε-loss 意义下）[paper]。

参数化本身就带权重（rectified flow，`x_t = t x + (1−t) ε`，t=1 干净）：

- ‖v̂−v‖² = ‖x̂−x‖² / (1−t)² = ‖ε̂−ε‖² / t²
- ‖ε̂−ε‖² = t²/(1−t)² · ‖x̂−x‖²

---

## 1. 一句话结论

- **主流 flow-matching 代码几乎都只做 timestep reweighting**：logit-normal 加 shift，w=1。
- **显式 loss reweighting 很少见**：
  - 默认开启的只有 EDM/EDM2、DiffSynth（钟形权重，Wan/Qwen-Image 的事实训练框架）、Open-Sora-Plan 1.3（Min-SNR-5）。
  - 其余的"权重"大多只是参数化换算：CogVideoX 的 1/(1−ᾱ) 和 Cosmos-Predict2 的 (1+σ)²/σ² **恰好抵消，等于纯 v-MSE**。另一类是隐式权重：JiT/SenseNova 的 x-pred 配 v-loss 等于 1/(1−t)²；diffusers/kohya 的 SD3 x0-precondition 等于 σ²‖Δv‖²。
- **直接对比证据**：Hang et al. 2024（arXiv 2407.03297）附录 A.6 表 9。同一个 Cosine-Ply 分布用作采样时 FID-10K 为 **7.98**，改写成 loss 权重为 **8.88**；Min-SNR 9.70，Soft-Min-SNR 9.07，cosine 10.85。已对原文核实。
- **训练和推理的 shift 经常不一致**：HunyuanVideo-1.5（3 / 5）、Show-o2（1.79 / 3.0）、BAGEL（1 / 3）、Lumina-2.0（动态 3.16 / 静态 6）、OmniGen2（两个公式）、Wan2.2 T2V（DiffSynth 训练 5 / 官方推理 12）。

---

## 2. 历史与理论（已核实）

| 年份 | 论文 | arXiv | 要点 |
|---|---|---|---|
| 2020 | DDPM (Ho et al.) | 2006.11239 | 式 14 L_simple：丢掉 ELBO 权重，t 在离散步上均匀采样，相当于降低小 t 项的权重 |
| 2021 | Improved DDPM (Nichol & Dhariwal) | 2102.09672 | §3.3 式 18：对 L_vlb 做 t 的重要性采样，p_t ∝ √E[L_t²]，用每个 t 最近 10 个 loss 估计。动机是降梯度噪声。对 L_hybrid 无帮助 |
| 2021 | Song et al., ML training of score models | 2101.09258 | §5.1：似然权重 g² 配均匀 t 方差极大。改为按 g²/α² 采样 t，loss 方差从 98.48 降到 0.068（CIFAR-10）。**最早的"把权重挪进采样分布"实证** |
| 2021 | VDM (Kingma et al.) | 2107.00630 | §5.1：连续时间 VLB 只依赖 SNR 端点，与中间调度无关。附录 I：中间调度通过最小化估计方差来学，对加权 loss 同样成立 |
| 2022 | P2 (Choi et al.) | 2204.00227 | 式 8：λ'_t = λ_t/(k+SNR)^γ。§3.3：加权与噪声调度"相关但不等价" |
| 2022 | EDM (Karras et al.) | 2206.00364 | λ(σ) = (σ²+σ_d²)/(σσ_d)² = 1/c_out²，使初始 loss 在各 σ 上均衡。ln σ ~ N(−1.2, 1.2²)，按"loss 可下降区间"拟合（图 5a） |
| 2023 | Min-SNR (Hang et al.) | 2303.09556 | 对 x0-loss 取 w = min(SNR, γ)，γ=5；对 ε 是 min(γ/SNR, 1)，对 v 是 min(SNR, γ)/(SNR+1)。多任务/帕累托视角，ViT-B 上约 3.4× 加速 |
| 2023 | Kingma & Gao | 2303.00848 | 所有目标都是 ½∫w(λ)E‖ε̂−ε‖²dλ。给定 w 时与调度无关（端点除外），但调度"仍影响 MC 估计及其梯度的方差"。式 6 把 p(λ) 当重要性分布。附录 F：自适应 p(λ) ∝ E[w‖Δε‖²] |
| 2023 | EDM2 (Karras et al.) | 2312.02696 | EDM 的均衡只在初始化成立。用可学习不确定度 u(σ) 做多任务加权，最优时 loss 被归一化。Adam β2 从 0.999 调到 0.99，以更快响应梯度幅值变化。latent 上 P_mean=−0.4 |
| 2024 | SD3 (Esser et al.) | 2403.03206 | 对比 uniform / logit-normal / mode / cosmap，rf/lognorm(0,1) 胜出。§5.3.2 用常数图像论证分辨率 shift α = √(m/n)；1024² 实际用 α=3（理论值 4，经验选 3） |
| 2024 | Improved Noise Schedule (Hang et al.) | 2407.03297 | 对 logSNR 做重要性采样等价于改噪声调度。Laplace 调度。**附录 A.6：采样 7.98 vs 加权 8.88** |
| 2024 | SpeeD (Wang et al.) | 2405.17403 | 非对称采样，压低接近纯噪声端的步，约 3× 加速 |
| 2025 | Adaptive Non-uniform Timestep Sampling (Kim et al.) | 2411.09998 | 各 t 的梯度方差相差约 100×。直接按方差采样效果差，改为在线学一个 Beta 采样器（CVPR 2025） |
| 2025 | JiT (Li & He) | 2511.13720 | x-pred 配 v-loss，等于 x-MSE/(1−t)²，1−t 下限截断 0.05。logit-normal(−0.8, 0.8)。高分辨率时放大噪声（512 ×2，1024 ×4） |

**未找到**直接分析"loss 权重 × Adam 二阶矩"的扩散论文。最接近的是：EDM2 调 β2 的理由；Kim et al. §4 的非正式论证（Adam 按梯度标准差缩放，方差大的 t 需要更多迭代）。**这是本文可以填补的空白。**

---

## 3. 代码调查总表

### 3.1 图像

| 模型 / 代码库 | 默认 p(σ) | shift | 显式 w | 预测 / 目标（隐式权重） | 备注 |
|---|---|---|---|---|---|
| diffusers SD3 脚本 | logit-normal(0,1) | 静态 3（网格上），训练和推理都用 | 无（sigma_sqrt/cosmap 可选） | v 网络，x0-precondition ⇒ σ²‖Δv‖² | `--weighting_scheme` 一个参数兼两职：logit_normal/mode 改采样，sigma_sqrt/cosmap 改权重（配均匀采样） |
| diffusers FLUX / Qwen / Sana 脚本 | uniform | **训练中无 shift**（配置为 dynamic，被忽略） | 无 | v = ε−x | [my reading] |
| diffusers Lumina2 脚本 | uniform | 静态 6，但 lerp 方向反了 ⇒ **实际推向干净端** | 无 | x−ε | 已亲自核对代码；配置值来自 agent |
| kohya sd-scripts (FLUX) | shift₃(uniform) | 静态 3；`flux_shift` 可选动态 | 仅 sigma_scaled 时 | 默认 `sigma_scaled` 用 x̂ 对 v 目标，看起来不一致；文档推荐 raw + shift 3.1582 (= e^1.15) | |
| ai-toolkit | logit-normal(0,1) 网格 | 默认无 | `weighted` 钟形，默认关 | v | |
| x-flux | 在 shift 后网格上均匀 | 固定按 1024² 的 μ（≈3.16） | 无 | v | 每个 batch 一个 t |
| Sana | logit-normal(0,1) | 静态 3（512 和 1024 都是） | `sqrt(1+σ²)/σ` 存在但默认关 | v | |
| Qwen-Image (DiffSynth) | 均匀 index | 训练固定 μ=0.8（+terminal 0.02）；推理动态 | **钟形 w，默认开** | v | 官方仓库无训练代码 |
| Lumina-Image-2.0 | logit-normal(0,1) | 训练时动态，1024 上 μ=1.15；推理静态 6 | 无 | v，t=1 干净 | 1024+256 多分辨率 loss 相加；按图平均 |
| SD3.5 / FLUX / Z-Image / HiDream / HunyuanImage | 无训练代码 | 推理：SD3.5 3；FLUX 动态 0.5→1.15；Z 6；HiDream 6/3；Hunyuan2.1 5 | — | — | |

### 3.2 视频

| 模型 | 默认 p(σ) | shift | 显式 w | 预测 / 目标 | 视频特有 |
|---|---|---|---|---|---|
| Wan 论文 | logit-normal [paper] | 未说明 | 无 [paper] | v，t=1 干净 | |
| **Wan via DiffSynth** | **均匀 index，网格经 shift 5 变形**，每步一个 t | 静态 5（官方推理 5 或 12） | **钟形 w，默认开** | v = ε−x | TI2V 首帧干净、t=0、不计 loss；2.2 MoE 两个专家分别训练，按 index 截断（T2V 0.417 ⇒ σ≈0.875） |
| HunyuanVideo-1.5 | logit-normal(0,1) | 静态 3（训练），5（验证） | 无 | v | I2V 概率 0.3，首帧仍计 loss |
| Open-Sora 2.0 | logit-normal(0,1) | **动态：res_lin(tokens)·√T**，训练和推理都用 | 无 | v | 已亲自核对代码 |
| Open-Sora-Plan 1.3 | 分层均匀整数 t | zero-terminal-SNR | **Min-SNR-5：min(SNR,5)/(SNR+1)** | DDPM v-pred | |
| Open-Sora-Plan 1.5 | logit-normal(0,1) | 动态 FLUX 式（只看空间 token） | 无 | v | |
| LTX-2 / LTX-Video | logit-normal(μ(tokens), 1)，按分位数拉伸，混 10% 均匀 | 动态 μ 0.95→2.05（≈ shift 2.6→7.8） | 无 | v | 条件 token t=0 且 mask 掉；loss 除以生成占比 |
| CogVideoX | 均匀整数 t | ZeroSNR + logSNR shift（2B 用 3） | 1/(1−ᾱ) 乘 x̂₀ 误差 ⇒ **恰好等于纯 v-MSE** | v-pred | 已亲自验算 |
| Mochi 1 微调 | uniform | 无 | 无 | x−ε | |
| Cosmos-Predict2 | log σ ~ N(0,1)（即 logit-normal） | 视频 σ×√24（≈ shift 4.9） | (1+σ)²/σ² 乘 x̂₀ ⇒ **等于纯 v-MSE** | RF v | 已亲自验算 |
| Cosmos-Predict2.5 | logit-normal(0,1) | 静态 5；代码断言不支持动态 | 断言为 uniform | v | |
| SkyReels-V2 / MAGI-1 / LongCat / Kandinsky-5 / Step-Video | 无训练代码 | Step-Video 推理 7；MAGI-1 [paper] logit-normal(0, 0.5) + shift 1/3（t=0 噪声），约 70% 算力在 t<0.3 | — | — | |

### 3.3 研究代码库与统一模型

| 模型 | 默认 p | shift | 显式 w | 预测 / 目标 | 备注 |
|---|---|---|---|---|---|
| EDM | ln σ ~ N(−1.2, 1.2²) | — | λ = 1/c_out² | D = c_skip x + c_out F ⇒ F 上无权重 | |
| EDM2 | ln σ ~ N(−0.4, 1.0)（512） | — | λ/e^{u(σ)} + u，u 可学 | 同 EDM | |
| SiT / REPA | uniform | — | 无 | v | REPA 的 `--weighting` 其实是改 p(t) |
| LightningDiT | logit-normal(0,1) | 无 | 无 | v-MSE + cos 损失 | |
| **JiT** | logit-normal(−0.8, 0.8)，t=1 干净 | 无；高分辨率放大噪声 | 无 | **x-pred 配 v-loss ⇒ x-MSE/max(1−t, 0.05)²** | 已亲自核对代码 |
| RAE | 截断 logit-normal(0,1) | s = √(CHW/4096) ≈ 6.93，训练和推理都用 | 无 | v | |
| BAGEL | logit-normal(0,1) | 代码默认训练 1、推理 3；[paper] 预训练 1、继续训练 4 | 无 | v | 代码 CE:MSE=1:1，[paper] 为 0.25:1；MSE 按 token 平均 |
| Show-o2 | logit-normal(0,1) | 训练固定 e^μ(729) ≈ 1.79；推理 3 | 无 | v | NTP 系数 0.2（阶段 1） |
| OmniGen2 | logit-normal(0,1) | 训练逐图动态（1024² 为 3.16）；推理 √tok/40 | 无 | v | |
| BLIP3o | 均匀（shift 1） | — | 无 | v | CE:扩散 = 1:1 |
| **SenseNova-U1/U1.5** | logit-normal(**−0.8, 0.8**) | **启动脚本关闭了 shift**（standard，s=1）；Flux 式动态 shift 代码在但未启用 | 无显式 w(t) | **x-pred 配 v-loss ⇒ 1/(1−t)²**（t_eps 截断） | `noise_scale_mode=resolution`，噪声 ×√(L/64)，等价于 logit 均值左移 ln c（L=4096 时 c=8，−0.8 → −2.88，中位干净占比约 0.05）；noise-scale embedding；每 token 权重 1/√L。**基本就是 JiT 的配方** |

SenseNova 启动脚本：`training/shell/train_u1/{8B,U1.5_8B}.sh` 第 75–88 行（commit d2d9bd14）。

---

## 4. 值得写进正文的细节

1. **Wan via DiffSynth：两种重加权在同一个轴上互相抵消。**
   - 均匀 index 配 shift-5 网格，得到 p(σ) ∝ 5/(5−4σ)²，σ=1 处的密度是 σ=0 处的 25 倍。钟形权重在 σ=0 和 σ=1 处为 0。
   - 我的计算：σ∈[0.9, 1.0) 拿到 **35.8% 的样本，但只占 10.1% 的有效权重**；有效分布的峰在 σ≈0.77。
   - 权重的 ESS/N = **0.69**，也就是约 31% 的 batch 被白白浪费。
   - 同样的有效分布完全可以只靠采样实现。

   代码位置：`diffsynth/diffusion/flow_match.py` L51–60（shift）、L462–472（钟形），`loss.py` L11–32，commit f690e468。

2. **"看起来是 loss 权重，其实是换参数化"**：CogVideoX、Cosmos-Predict2 的权重恰好抵消。验算（v-pred）：x̂₀ − x₀ = −√(1−ᾱ)(v̂ − v)，所以乘上 1/(1−ᾱ) 之后就是 ‖Δv‖²。

3. **diffusers 一个参数兼两职**：cosmap 在 SD3 论文里是采样分布，在 diffusers 里实现成均匀采样加权重。期望相同，方差不同。正好是本文论点的现成例子。

4. **分辨率适配有三种写法，本质都是平移 logit 均值**：
   - shift（SD3/FLUX/Open-Sora/LTX）
   - 放大噪声（JiT/SenseNova）
   - Cosmos 的 σ×√T

5. **视频把帧数也放进 shift**：Open-Sora 2.0 是 √T，Cosmos-Predict2 是 √state_t，LTX 按总 token 数。

6. **MoE 按噪声分段（Wan2.2）是 timestep reweighting 的极端形式**：每个专家的 p(t) 是截断分布。

---

## 5. 待核实 / 未覆盖

- diffusers 各模型 hub 上 scheduler 配置的取值，部分来自镜像仓库（SD3 / FLUX 原仓库需授权）。
- kohya `sigma_scaled` 是否真的与 v 目标不一致，需要运行确认。
- HunyuanImage-3.0 默认是否启用 flux shift。
- Wan、HunyuanVideo 的真实预训练配置都没有公开代码，只有论文描述。
