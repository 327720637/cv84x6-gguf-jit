# TODO.md — `cv84x6-gguf-jit` 演进路线图与模型生态适配清单

本文件维护 `cv84x6-gguf-jit` 面向多 GGML 前端与全类别模型的适配路线图。所有适配严格遵循 [AGENTS.md](AGENTS.md) 红线：**零外部编译器依赖（0 `tpu-mlir` / 0 `libbmrt.so`）、零侵入上游前端源码、纯拓扑 DAG 通用融合（0 模型名硬编码）、严格无损精度**。

> **状态图例**：`[x]` 已完成并合入 `main` · `[-]` 进行中 · `[ ]` 待启动 / 排期中 · `[~]` 暂缓（仅评估）
> **经验沉淀约定**：每完成一项算子适配、性能优化或前端接入，执行者须同步勾选本表并将实测验证的经验沉淀至 [`skills/`](skills/README.md)。

---

## 总览：模型大类覆盖目标与优先级

| 优先级 | 前端 / 生态 | 覆盖模型大类 | 目标状态 |
|---|---|---|---|
| **P0** | **`llama.cpp`** | 全 8 大模型类别（Dense LLM / Sparse MoE & Hybrid SSM-GDN / VLM 图像视频 / 因果与双向 Embedding & Rerank / 音频与 ASR 多模态 / 原生 LLM-TTS / Encoder-Decoder / Diffusion LLM） | **高优推进中** |
| **P1** | **`whisper.cpp`** | 离线语音识别 ASR（Whisper Tiny / Base / Small / Medium / Large-v3-Turbo，与 P0 共享 1D Conv + 双向 Encoder + Cross-Attention 原语） | **已完成（已合入）** |
| **P2** | **`stable-diffusion.cpp`** | AIGC 文生图 / 图生图 / 视频生成（阶段 A：DiT Transformer 主干 Flux / SD 3.5 / Qwen-Image / Z-Image / Wan，后续扩展验证 `MiniMax-H3-Image`；阶段 B：VAE / UNet 2D Conv + GroupNorm + Upsample） | **已完成（P2-A + P2-B 实硅闭环）** |
| **P3** | **非 GGML 生态桥接（`onnxruntime-ggml`）** | 基于 `ggml v0.22.0`（Backend API v2）的标准 ONNX 模型通用推理（Encoder / 语音 TTS / VAD） | **已完成兼容适配与实硅效率评估（PR #83）** |

---

## P0：`llama.cpp` 生态全类别模型深度覆盖

### P0.1 后端健壮性基座、上游自动测试入 CI 与通用兼容雷达
- [x] 修复 `execute_single_op_fallback()` 与 `supports_op()` 5 处上游单算子契约缺陷（`GGML_OP_ROPE` `op_params[3]` 对齐、`GGML_OP_IM2COL` 1D/batched 2D 支持、`GGML_OP_FLASH_ATTN_EXT` `kv_rows`/mask 步长/dim-3 广播、`SET_ROWS`/`GET_ROWS`/`MUL_MAT`/`MUL_MAT_ID` 视图与广播修复及 `SSM_CONV`/`GATED_DELTA_NET`/Host `GGML_OP_SLEEP` 补齐；PR #49，EVB 热路径零影响、G4 `fallback=0`）
- [x] 将上游 `llama.cpp v1.2.0` 6 套后端插件自动测试（`test-backend-tensor` `2/2` / `test-backend-sched` `105/107, 0 FAIL` / `test-backend-sampler` `21/21, fallback=0` / `test-backend-ops` `653/653` / `test-llama-archs` `12/12` 含 `gemma4` & `minicpm5_moe` / `test-mtmd-model` `6/6` 含 `gemma4uv` & `minicpmv4_7`）通过 `tools/run_upstream_plugin_ci.sh`（实跑 `46s`）正式并入 `.github/workflows/{ci,release-gate}.yml`，同时实现 Clang 14 严格 `-Wall -Wextra -Werror` 零告警（PR #49）
- [x] 上游化纯 Python 3 标准库、通用热门 GGUF 拓扑兼容扫描脚本 `tools/gguf_compat_radar.py`（支持离线 `--local-gguf` 与在线 HF Hub Range `<= 8 MiB` 探测；PR #49）

### P0.2 双向 Encoder 家族与首批高 ROI 通用拓扑原语
- [x] **双向 Encoder（BERT / RoBERTa / BGE / ModernBERT / Nomic / Jina / EmbeddingGemma Embedding & Reranker）**：
  - [x] 非因果全注意力（Bidirectional Flash Attention）1/2/4 核融合与 2D 动态掩码
  - [x] 标准 LayerNorm（含可选 bias）/ RMSNorm + Post-Norm / Pre-Norm / Sandwich + 绝对位置嵌入 / RoPE / 双 RoPE SWA + Plain MLP / GLU / Split-GLU 纯拓扑识别
  - [x] 句向量 `CLS` / `MEAN` / `LAST` / `RANK` 池化 + L2 归一化零回退闭环与真机实测（`bge-m3-q8_0` `B=1..8` `62.65–101.77 vec/s`、`13.5×–22.8×` vs CPU、cos `0.999400`；`nomic-embed-text-v1.5.Q8_0` `B=1..8` `127.70–207.43 vec/s`、`13.6×–19.7×` vs CPU、cos `0.999390`；均 `fallback=0` 且 `1024 MiB` 投毒逐位一致）
- [x] **首批高 ROI 通用 LLM/Hybrid/MoE 原语补齐**：
  - [x] 门控短卷积原语（Gated `shortconv`，覆盖 LFM2 / LFM2-MoE / LFM3 等轻量与 MoE 混合架构，支持 1/2/4 核与多流 `n_seq` 状态复用；PR #52 实测 `LFM2-1.2B-Q4_K_M` 4 核 `pp512=6610.18 t/s`、`tg128=120.16 t/s`；PR #102 打通 `shortconv + MoE` 统一接线与 `head_dim=64` 256B 对齐子偏移 KV 写，实测 **`LFM2.5-24B-A2B-Q4_K_M`** 4 核 `pp512=1723.38 t/s`、`pp2048=1693.89 t/s`、`tg128=58.66 t/s`、`d=8192` `52.75 t/s`、`B=8 S_TG=114.33 t/s`、`-np 8 -cb` 同质/错峰异质零串扰、`ΔPPL=-2.17%`、`fallback=0`、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致）
  - [x] 并行 Dense + Sparse MoE 双分支 FFN 融合原语与端到端多域执行器（PR #100：补齐 `pmoe_decode`/`pmoe_prefill`、`GGML_OP_MUL_MAT_ID src[3]` 专家输出缩放、MoE 广义 `GeGLU` 及 `emit_rmsnorm_4core` 双缓冲缩放修复；实测 **`Gemma-4-26B-A4B-it`** QAT `Q4_0` 峰值 ION `14.39 GiB`、`pp512=1217.68 t/s`、`tg128=41.60 t/s`、`d=2048` `36.25 t/s`、`B=8 S_TG=87.17 t/s`、`gemma4v` VQA 准确，及 **`Gemma-4-12B-it`** 零改动 `pp512=903.01 t/s`、`tg128=14.26 t/s`、`gemma4ua` 音频 `8–10 ms`，均 `fallback=0` 且 `1/2/4-core` 与 `1024 MiB` 投毒逐字节一致）
  - [x] **无权重输入归一化（`embd_norm`）+ 滑动窗口注意力（SWA）+ NoPE + 4-Norm + 缩放 `logit_softcap` 通用原语（PR #82）**：纯 DAG 拓扑支持 3:1 SWA+Full NoPE、独立 `attn_gate_w` 前置行裁剪、独立 `attn_post_norm_eps`/`ffn_post_norm_eps` 与 `logit_scale` 折叠 `softcap`；`Muse-Glimmer-1.5-30B-UD-Q4_K_XL` 单芯 4 核 `pp512=350.02–475.67 t/s`、`tg64=7.10–7.16 t/s`、`ΔPPL=-0.076%`、`fallback=0`、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致
- [x] **双芯硬件 C2C AllReduce + 单发射整图融合 `TP=2` 与 Multi-Domain `PP=2`/`TP=2`（PR #79 + PR #84）**：通过 `RTLD_LOCAL` 安全的 `tpuRtSetupTopology`/`tpuRtGetTopologyV2` 探测、CDMA 硬件片间通信与单发射融合，消除双芯 `TP=2` Host AllReduce 同步开销（`ar_pct=0.0%`）；实测 `Qwen3.5-4B` `61.21 t/s`（`1.72×` vs 单芯 / `2.23×` vs `C2C=0`）、`Qwen3.8-27B` `11.26 t/s`（`1.86×`）、`Muse-Glimmer-1.5-30B` `13.30 t/s`（`1.86×`，`16`-对齐词表列切分）、`Qwen3.6-35B-A3B` `56.29 t/s`（`2.43×` vs `C2C=0`），全部 `|ΔPPL| <= 0.115%` 且 `1024 MiB` 双卡投毒逐字节一致

### P0.3 音频多模态、TTS、Encoder-Decoder、Diffusion LLM 与剩余量化类型
- [x] **音频 / ASR 多模态投影器与声纹编码器（`llama-mtmd-cli` / `libmtmd`）**：纯拓扑 1/2/4 核融合分块 Conv2D 音频编码器（`qwen3a`）与上下文门控空洞卷积 TDNN 声纹编码器（`chatterbox_spkenc`）并提供纯 Python 转换脚本 `tools/convert_campplus_to_gguf.py`（PR #80）：
  - **`Qwen3-ASR-1.7B`（`Q8_0` + `mmproj-Q8_0`）**：音频编码器热态 `17.70–24.96 ms`（vs 8c ARM CPU **`123.5×–138.2×`**、`Cos 0.99969–0.99979`），中英 `4.2s–30s` 端到端转写 **`RTF 0.068–0.183`**、**`CER=0% / WER=0%`**、零拷贝 DQ2 复用冷启 `677 → 196 ms`、`fallback=0`、`1024 MiB` 投毒逐字节一致
  - **`CAM++` 中文声纹（`funasr/campplus` 转 GGUF + `mmproj-chatterbox-F16` 交叉校验）**：编译期冻结 BN 折叠 + 段级上下文 MLP 100× FLOP 缩减实现 4,502 节点**整网 1 Launch（`fallback=0`）**，`1s–30s` 热态 **`20.6–84.5 ms`（vs 8c CPU `7.1×–50.4×`、`Cos 0.99911–0.99986`）**，同/异说话人分离度 `0.917 vs 0.039`，`1024 MiB` 投毒逐字节一致
- [ ] **原生 LLM-TTS 管线**：验证并补齐 OuteTTS / SparkTTS / Orpheus / Kokoro-GGUF 等音频 token 生成及声学解码拓扑缺口
- [ ] **Encoder-Decoder（T5 / Flan-T5 / BART 类）**：复用 P1 Cross-Attention + 相对位置偏置（Relative Position Bias）原语，打通 `llama.cpp` 编解码器全图融合
- [ ] **Diffusion LLM（双向去噪语言模型，如 LLaDA / Dream 类）**：复用 P0.2 非因果双向注意力与掩码迭代采样路径，实现多步去噪 4 核静态命令复用
- [ ] **高频长尾量化无损支持**：按需补齐 `MXFP4`、`Q2_0`、`Q2_K` 无损在线解包与重排（遵循零二次量化原则）

### P0 8 大模型类别当前覆盖进度表

| # | 模型大类 | 代表架构 / 能力 | 状态 | 备注 |
|---|---|---|---|---|
| 1 | Dense LLM | Llama 3.x / Qwen2.5 / Qwen3 (`0.6B/8B`) / MiniCPM5-1B·2B / Gemma-4 (`E2B/E4B/12B`) / Muse-Glimmer-1.5-30B | `[x]` | 全图融合 `fallback=0`，含 `B=1..8` 连续合批、0-ION PLE、NoPE/4-Norm、MTP、`1/2/4-core` 绑核与双芯硬件 C2C `TP=2`（`1.86×`） |
| 2 | Sparse MoE & Hybrid SSM/GDN | Qwen3.5 / Qwen3.6-35B-A3B / Qwen4-35B-A3B / NemoChonk-95B / Gemma-4-26B-A4B / LFM2.5-24B-A2B / OLMoE / MiniCPM5-15B-A2.5B / LFM2 | `[x]` | 1-Launch `GDMA_gather` + 并行 Dense/MoE + GDN/`shortconv` 环缓 + QSA/HC/0-ION Host PLE + `TPU+VPP` 双堆 + MTP |
| 3 | VLM 图像 / 视频多模态 | Qwen3.5-VL / Qwen3-VL-8B (3×DeepStack) / MiniCPM-V-4.7-1B / Gemma-4 (`E2B/E4B/26B-A4B`) Vision | `[x]` | 1-Template 动态分辨率 ViT + 多分支分段 `VitStack` & 3×DeepStack（PR #99）+ 同网格 `B=4` 合批 + 非 RoPE ViT/Resampler |
| 4 | Embedding & Reranker | 因果型 Qwen3-Embedding/Reranker、WeMM-Omni；双向 BERT/BGE/ModernBERT/Nomic/Jina/EmbeddingGemma | `[x]` | 因果、多模态与双向 Encoder 均已实现 `fallback=0` 与实硅闭环 |
| 5 | 音频 / ASR 多模态 & 声纹 | `Qwen3-ASR-1.7B` (`qwen3a`) + `CAM++` (`chatterbox_spkenc` / `funasr/campplus`) + Gemma-4 Audio | `[x]` | PR #80 已合入并真机闭环（`Qwen3-ASR` Enc `123×–138×` / `RTF 0.068–0.183`；`CAM++` 1-Launch `7.1×–50.4×`） |
| 6 | 原生 TTS | LLM-TTS 声学 token 与解码管线 | `[ ]` | 排入 P0.3 |
| 7 | Encoder-Decoder | T5 / Flan-T5 等编解码器 | `[ ]` | 复用 P1 Cross-Attention 原语 |
| 8 | Diffusion LLM | 非因果双向去噪 LLM | `[ ]` | 复用 P0.2 双向注意力原语 |

---

## P1：`whisper.cpp` 对接（离线语音识别 ASR）

> 核心策略：与 `llama.cpp` 共享同一套 GGML Backend API v3 动态插件架构，**零修改上游 `whisper.cpp` 源码**，并将 1D Conv、双向 Encoder 与 Cross-Attention 沉淀为跨前端通用 JIT 原语。

- [x] **上游 `whisper.cpp` 动态插件 ABI 对齐与零侵入加载**：
  - [x] 校验 `whisper.cpp`（commit `c331e9ca`, 内嵌 `ggml 1.2.0`）与 `llama.cpp v1.2.0`（`ggml 1.3.0`）的 Backend API v3 ABI 100% 二进制兼容，同一份 `libggml-cv84x6.so` 无需重编即可跨前端加载，并保留可选 `CV84X6_GGML_*` CMake 覆盖项
  - [x] 实现零源码改动加载 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so`（`whisper-cli` / `whisper-bench` / `whisper-server` 均已 EVB 实机验证）
- [x] **共享音频编码器与编解码器通用 JIT 原语**：
  - [x] 4 核 NPU 通用 1D Convolution 原语（`emit_conv1d_4core`，零 Im2Col strided GDMA，`stride=1/2`、`padding=1`、bias + GELU 融合、任意梅尔频谱长度）
  - [x] 双向 Transformer Encoder 全图融合（LayerNorm + 任意头数非因果 Multi-Head Self-Attention + GELU MLP + 20-bit `cmd_id_dep` 深层自动分块）
  - [x] Decoder Masked Self-Attention + **Encoder-Decoder Cross-Attention**（Cross-KV 一次性计算并常驻 ION 全自回归复用 + 零拷贝 `PendingLogits` 行切片 + 无损 `Q5_0`/`Q8_0`/`FP16`）
- [x] **EVB 真机端到端验收与性能/精度闭环**：
  - [x] 验证 `ggml-tiny`（FP16/Q8_0）、`ggml-base`（FP16/Q8_0）、`ggml-large-v3-turbo`（Q5_0/Q8_0）实机推理，中英短/长音频与 CPU 参考逐词一致；`tiny`/`base` 编码器隐态与解码 logits 余弦相似度均 `> 0.999`（`0.9991–0.999999`），`large-v3-turbo` 32 层编码器 `0.971–0.973` / 解码首步 logits `0.99997`（`5/5` Top-1 一致、`0 NaN/Inf`）
  - [x] 完成 `CV84X6_POISON_ION_MIB=1024` 脏显存投毒逐位一致、`fallback=0`、`1/2/4-core` 绑核与 RTF 加速比记录（`whisper-bench` 较 8 核 ARM CPU 加速 **24x–56x**，`large-v3-turbo-q5_0` 编码加速 **202x**，稳态 30s 音频 `RTF ≈ 0.024`）
  - [x] 单一整合 `.deb` 发行：已与 `llama.cpp`、`stable-diffusion.cpp` 及双 ABI 插件统一整合至 `cv84x6-gguf-jit_<VERSION>_arm64.deb`（`v1.1.0+` 起随正式 Release 交付，含 `whisper-cli`/`whisper-server`/`whisper-bench` 自动路由包装器）

---

## P2：`stable-diffusion.cpp` 对接（AIGC 图像 / 视频生成）

> 核心策略：分两阶段推进——**先打通高复用的 DiT（Diffusion Transformer）主干**（与现有 4 核 Transformer/RoPE/GEMM 复用率最高、算力占比最大），再补齐 VAE/UNet 所需的 2D 卷积与归一化原语，实现零 CPU 瓶颈端到端生成。

### P2-A DiT Transformer 主干全图加速（Flux / SD 3.5 / Qwen-Image / Z-Image / Wan）
- [x] 对齐上游 `stable-diffusion.cpp` 的 `ggml` 动态后端加载与 ABI 边界（零修改上游源码，支持 API v4 与 `GGML_MAX_NAME=160`）
- [x] 补齐 DiT 通用原语：AdaLN-Zero（Timestep 调制 scale/shift/gate）、Gated Residual（含 `tanh` 门控）、Joint / MMDiT 双向多头与 GQA 注意力（含非 4 整除头数）、2D/3D 多轴 RoPE（交错/NeoX 半分）、RMSNorm/LayerNorm 融合（已通过 G2/G3 静默 NaN 仿真、ASan/UBSan/LSan 与实硅回归）
- [x] 多步去噪（20–50 steps）静态硬件命令与权重常驻复用（`SdRuntimeState` 1024 槽 `StaticProgram` + 2048 槽 / 4 GiB 权重常驻缓存 + `buffer_free` 自动回收 + DQ2 权重常驻）
- [x] 真机验证与 P0+P1 深度加速（`Z-Image-Turbo Q4_K_M` 6B DiT + `Qwen3-4B` TE + `Flux AE` VAE）：完成跨段片外 ION 常驻 BF16（98.0% 命中）、全 NPU 算子闭环（CPU 回退 `10310 -> 112`）、块级融合与异步流水后，4 核稳态 `256×256` 达 **`0.260 s/it`**（E2E `11.98 s`，`4c/1c=2.60×`）、`512×512` 达 **`0.840 s/it`**（4-step 采样 `6.32 s`，E2E **`12.75 s`**，`4c/1c=3.30×`），默认 `--attn-type auto` 自动开启 FlashAttention（0 告警，`max_diff=0`），`CV84X6_POISON_ION_MIB=1024` 全程逐字节一致

### P2-B VAE 与传统 UNet 通用 2D 原语（端到端零瓶颈出图）
- [x] 4 核 NPU 通用 2D Convolution 原语（支持 `1x1` 免 IM2COL / `3x3` 有界分片、`stride=1/2`、非对称 padding、稠密 BF16 与量化 DQ2、`IM2COL` + 4 核 GEMM 融合）
- [x] 通用 GroupNorm + SiLU/GELU 融合、2D Nearest/Bilinear Upsample、单发射 ResNet Block 残差融合与 UNet Cross-Attention
- [x] 打通完整文生图管线（Text Encoder + DiT/UNet + VAE Decoder 全程 NPU 加速），覆盖 `Stable Diffusion 1.5 F16` 与 `Z-Image-Turbo Q4_K_M` + `Flux AE` VAE
- [x] 完成端到端 PSNR / SSIM 与 P0+P1 空间 M-Sharding / 常驻加速验证（SD 1.5 `512×512` 4-step `cfg=7.5` UNet 稳态 **`0.568 s/it`**、`4c/1c=2.73×`、VAE `2.72 s`、E2E **`17.54 s`**，对比同板 8 核 ARM CPU **`PSNR=33.32 dB / SSIM=0.9228 / Cos=0.99894`**）、`1024 MiB` 投毒逐字节一致（`max_diff=0`）及 `4-core / 2-core [0,1] / 1-core [0]` 实硅共存验收（`0` mailbox 超时）

### P2-C 后续重点扩展验证目标
- [x] **`MiniMax-H3-Image`（文生图）与 `MiniMax-H3`（T2VA 音视频联合生成）**：基于零改动上游 `stable-diffusion.cpp`（`96eeca1`）完成 50L Qwen3-VL-32B TE + 50L DiT/FL2VA + 24L Image VAE / 36L Video VAE / BigVGAN Audio VAE 端到端 64GB EVB 实硅验证（PR #71），并完成 4 核扩展性与全 4 核 NPU 1D Audio VAE 深度加速（PR #76：BigVGAN Audio VAE `66.71 → 1.30–1.33 s` **`51.3×`**、`FusedViTBlock` 1-launch/层令 Image VAE `+57%` / Video VAE `-21.9%` 且稳态 4c **`3.39×`**、`BatchedMlpBlock` 令 T2VA FL2VA DiT 4c **`3.00×`** / 端到端 DGL **`1.60×–1.83×`**，详见 [`MODELS.md`](MODELS.md) 第 6.3–6.4 节）
- [x] **`Qwen-Image-2.1-Turbo`（文生图 + 多图编辑 + 原生透明 RGBA）与 `Qwen3-VL-8B-Instruct`（PR #99）**：纯拓扑补齐 16× 因果 RGBA VAE 融合、前缀缓存 DiT K/V `CPY` 剥离与 `MultiAxisRope` 提前融合（`512²` DiT 稳态 `8.97 → 1.27 s/it` **`7.06×` 无损加速**、`PSNR=inf`），以及 3 层 `DeepStack` LLM + 多分支分段 ViT（`Qwen3-VL-8B` 单图编码 `1.26 s` 冷 / `0.83 s` 热，`65.5×` vs CPU）；实硅实现 32GB 等效常驻 `512²` 热启 **`17.71 s`**、16GB 等效 `--offload-to-cpu` 仅 **`4.91 GiB` ION**、图像编辑与 4 通道原生透明 RGBA 全通、SD 1.5 / Z-Image-Turbo 零回归（详见 [`MODELS.md`](MODELS.md) 第 3.7、6.5 节）
- [ ] **已定位的 `sd_*` 多模态专项优化**：排查并修复 `Gemma-4-12B-it` `gemma4uv` 在默认 `cv84x6-sd` 融合路径下的视觉嵌入异常（当前 `CV84X6_NO_SD_FUSION=1` 可 100% 正常绕过），并按需补齐 `sd.cpp` 图像编辑内置 Qwen3-VL ViT 条件编码的 `VitStack` 融合加速

---

## P3：非 GGML 生态桥接（`onnxruntime-ggml` — 兼容适配与实硅效率评估）

- [x] **GGML Backend API v2 兼容与零侵入动态桥接（PR #83）**：在 `libggml-cv84x6.so` 补齐 `ggml v0.22.0`（API v2）守卫（与 API v3/v4 零回归共存）、通用 `GGML_OP_ACC` / `GGML_UNARY_OP_ELU` 及 `SegmentPlanner` RAW 延迟冒险与 `GGML_PREC_F32` 精度护栏；配合 `onnxruntime-ggml v0.2.0`（`onnxruntime v1.29.0`）最小化共享 `ggml` 桥接补丁实现原生 4 核 CV84X6 发现与调度
- [x] **实硅算子矩阵与定量效率评估（详见 [`MODELS.md`](MODELS.md) 第 7 章）**：
  - `tests/test_ops.py` **121/121（100%）通过**（90.4% 节点调度至 CV84X6 NPU）；
  - **中大计算密度 Encoder 模型收益显著**：`bge-small-en-v1.5.onnx`（12L BERT, `S=128`）热态 **`93.87 ms`**（vs ORT CPU 4T **`2.17×`** / vs ggml CPU **`3.90×`**，`Cos=0.999909`，`splits=1`，`CV84X6 100%`，`1024 MiB` 投毒逐比特一致）；
  - **流式单步 `seq=1` 小张量模型验证了预期边界**：`pocket-tts-english-fp32.onnx`（2064 nodes）已达成 `CV84X6 100%`、`splits=1` 与 84/84 张量投毒逐比特一致，但热态延迟 `264.09 ms` 为 ORT CPU（`118.24 ms`）的 `0.45×`（profiling 定位主因：非权重动态注意力 `MUL_MAT` 752 ms + 跨步 `CONT` 549 ms 主机回退）；`silero_vad.onnx`（含 `If` 控制流）`Cos=1.000000`。后续仅按需针对高频动态注意力做专项 NPU 融合。
