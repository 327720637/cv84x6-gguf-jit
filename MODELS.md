# MODELS.md — 已测开源社区模型源链接、性能与精度总表

本文档统一收录 **`cv84x6-gguf-jit`**（零改动上游 `llama.cpp v1.2.0` / `stable-diffusion.cpp` + `libggml-cv84x6.so`）在 **CV84X6（BM1684X2）64GB 四核开发板**上已实测通过的**开源社区原版 GGUF 模型**，涵盖上游源链接、文件规格、单路 Release 服务性能（512–8K）、1–8 路并发合批性能（1K+128）、多模态 ViT、Embedding/Reranking、PCIe EP / 双芯协同、图像/音视频扩散生成与官方精度基准。

> **收录口径**：
> - 代码基线：`zfsopv/cv84x6-gguf-jit`（含 PR #31 跨架构静态命令复用与调度优化、PR #32 Embedding/Rerank 4 核原生支持、PR #35 Qwen4 跨请求 KV 隔离与 256B 对齐修复、PR #40 非对齐 `lm_head`/独立 `attn_gate`/Dense+MoE 混排与通用 ViT Resampler、PR #41 GEGLU/4-Norm/零 ION Gated PLE/异构多域 KV 共享与 MTP、PR #45 Qwen4 1-Launch 并发 Decode/长上下文 QSA Prefill/LMEM 融合与冷启动优化、PR #68 多设备发现与 PCIe EP 非 `mmap` 推理优化、PR #69 拓扑无关跨卡互联与双芯 `PP=N`/`TP=N` 协同推理、PR #71 通用 Diffusion/DiT/VAE/音视频原语与 Resident BF16 内存池修复、PR #73 大型混合 Dense 跨 KV 窗口预填指令复用、固定 K 归约下投影合批、W5/W6 低位平面 LMEM 复用与 AArch64 NEON IQ4 直写重排）；上游 `llama.cpp v1.2.0`（`7b923e60`）与 `stable-diffusion.cpp`（`96eeca1`）均 0 改动。
> - **仅收录公开开源社区原版权重**（或明确标注自官方开源权重按标准 `llama.cpp` 流程转制的 `Q4_K_M`），下载后零编译直跑。
> - 全部性能数据均为 **Release 正式模式**（关闭 `CV84X6_POISON_ION_MIB`、关闭 dev 全词表校验、关闭跨请求前缀复用 `--cache-ram 0`、4 核满载、`fallback=0`）。

---

## 1. 已测模型源链接与文件规格总览

### 1.1 主力对话 / 多模态大模型（Chat / VLM）

| 模型 | 架构与参数 | 量化版本 | 确切 GGUF 文件名 | 文件大小 | NPU 静态 / 峰值 ION (`-c 9728`) | 开源社区源链接（HuggingFace / ModelScope） |
|---|---|---|---|---:|---:|---|
| **`Qwen3.5-4B`** | `qwen35` (24×GDN + 8×FA, 4B) | `Q4_K_M` | `Qwen3.5-4B-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `2.553 GiB` (`2,740,937,888 B`) | `3.60 / 4.75 GiB` | [HF: unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) |
| **`Qwen3.5-9B`** | `qwen35` (24×GDN + 8×FA, 9B) | `Q4_K_M` | `Qwen3.5-9B-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `5.290 GiB` (`5,680,522,464 B`) | `6.05 / 7.46 GiB` | [HF: unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF) |
| **`Qwen3.8-27B`** | `qwen35` (64L Dense: 48×GDN + 16×FA, 27B) | `UD-Q4_K_M` | `Qwen3.8-27B-UD-Q4_K_M.gguf` | `15.427 GiB` (`16,564,259,744 B`) | 单卡 `17.63 / 18.86 GiB`（CB `B=8` 峰值 `20.44 GiB`；双芯 `50/50` 对称分片） | [HF: unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) |
| **`Qwen3.6-35B-A3B` (UD-S)** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `UD-Q4_K_S` | `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` (+ `mmproj-BF16.gguf`) | `19.458 GiB` (`20,893,015,008 B`) | `21.68 / 22.47 GiB` | [HF: unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) |
| **`Qwen3.6-35B-A3B` (UD-M)** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `UD-Q4_K_M` | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `20.614 GiB` (`22,134,528,992 B`) | `22.84 / 23.64 GiB` | [HF: unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) |
| **`MiniCPM-V-4.7-35B-A3B`** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `Q4_K_M` | `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` | `19.713 GiB` (`21,166,255,008 B`) | `22.22 / 23.01 GiB` | [HF: openbmb/MiniCPM-V-4.7-35B-A3B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf) |
| **`Qwen4-35B-A3B`** | `qwen4exp` (HC + QSA + Host PLE + 30×GDN + 10×FA, 35B/A3B) | `UD-Q4_K_M` | `Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | `32.768 GiB` (`22.04 + 10.73 GiB`, PLE 0 B NPU ION) | `24.58 / 26.12 GiB` | [HF: unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |

### 1.2 端侧轻量多模态、MoE 与全模态家族（MiniCPM5 / MiniCPM-V-4.7-1B / Gemma-4 E2B & E4B）

| 模型 | 架构与核心特性 | 量化版本 | 确切 GGUF 文件名 | 文件大小 | NPU 权重 ION（Host 零 ION 节省） | 开源社区源链接（HuggingFace） |
|---|---|---|---|---:|---:|---|
| **`MiniCPM-V-4.7-1B`** | 混合 GDN+FA + 非对齐 `vocab=248094` + 非 RoPE ViT/Resampler | `Q4_K_M` + `F16` mmproj | `MiniCPM-V-4_7-1B-Q4_K_M.gguf` (+ `mmproj-model-f16.gguf`) | `640.9 MiB` (+ `1.03 GiB`) | `536.6 MiB`（+KV2K `24.0` + Compute `490.6 MiB`） | [HF: openbmb/MiniCPM-V-4.7-1B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) |
| **`MiniCPM5-1B`** | Dense + 独立 `attn_gate` | `Q4_K_M`（官方权重转制） | `MiniCPM5-1B-Q4_K_M.gguf` | `656.2 MiB` | `594.1 MiB`（+KV2K `48.0` + Compute `264.0 MiB`） | [HF: openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) |
| **`MiniCPM5-2B`** | Dense + 独立 `attn_gate` | `Q4_K_M`（官方权重转制） | `MiniCPM5-2B-Q4_K_M.gguf` | `1.454 GiB` | `1,470.7 MiB`（+KV2K `84.0` + Compute `267.0 MiB`） | [HF: openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) |
| **`MiniCPM5-15B-A2.5B`** | Dense + Sparse MoE (`E=160, k=16`) 混排 + 独立 `attn_gate` | `Q4_K_M` | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | `8.490 GiB` | `9,404.6 MiB`（+KV2K `56.0` + Compute `267.0 MiB`） | [HF: openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) |
| **`Gemma-4-E2B-it`** (`ggml-org`) | `gemma4` (GEGLU + 4-Norm + 零 ION Gated PLE + 异构 SWA/Full KV 共享 + Vision/Audio + MTP) | `Q4_0` / `Q8_0` (+ `BF16` mmproj, `Q4_0`/`Q8_0` MTP) | `gemma-4-E2B-it-Q4_0.gguf` / `-Q8_0.gguf` (+ `mmproj-gemma-4-E2B-it-BF16.gguf`, `mtp-gemma-4-E2B-it-{Q4_0,Q8_0}.gguf`) | `2.646 GiB` / `4.626 GiB` (+ `941.1 MiB` mmproj) | `1,435.4 MiB`（省 `1,668 MiB`） / `2,343.0 MiB`（省 `2,788 MiB`） | [HF: ggml-org/gemma-4-E2B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) |
| **`Gemma-4-E2B-it`** (`unsloth`) | 同上（兼容全部 `Q4_0`–`Q8_0` / `IQ3_S`–`IQ4_XS` / `UD-Q4..Q8_K_XL` 配方） | `Q4_K_M` | `gemma-4-E2B-it-Q4_K_M.gguf` | `2.893 GiB` | `1,541.0 MiB`（省 `1,756 MiB`） | [HF: unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) |
| **`Gemma-4-E4B-it`** (`ggml-org`) | 同上（4B 级全模态 + Assistant MTP） | `Q4_0` / `Q8_0` (+ `BF16` mmproj, `Q4_0`/`Q8_0` MTP) | `gemma-4-E4B-it-Q4_0.gguf` / `-Q8_0.gguf` (+ `mmproj-gemma-4-E4B-it-BF16.gguf`, `mtp-gemma-4-E4B-it-{Q4_0,Q8_0}.gguf`) | `4.276 GiB` / `7.480 GiB` (+ `945.6 MiB` mmproj) | `2,851.8 MiB`（省 `2,192 MiB`） / `4,788.9 MiB`（省 `3,536 MiB`） | [HF: ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) |
| **`Gemma-4-E4B-it`** (`unsloth`) | 同上（兼容全部 `Q4_0`–`Q8_0` / `IQ3_S`–`IQ4_XS` / `UD-Q4..Q8_K_XL` 配方） | `Q4_K_M` | `gemma-4-E4B-it-Q4_K_M.gguf` | `4.635 GiB` | `3,155.2 MiB`（省 `2,208 MiB`） | [HF: unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) |

### 1.3 Embedding / Reranking 专项模型

| 模型 | 任务与池化 | 量化版本 | 确切 GGUF 文件名 | 文件大小 | 开源社区源链接 |
|---|---|---|---|---:|---|
| **`Qwen3-Embedding-0.6B`** | 文本向量 (`LAST`) | `Q8_0` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | `610 MiB` (`639,150,592 B`) | [HF: Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) |
| **`Qwen3-Reranker-0.6B`** | 语义重排 (`RANK`) | `Q8_0` / `BF16` | `Qwen3-Reranker-0.6B-Q8_0.gguf` / `-bf16.gguf` | `610 MiB` / `1.12 GiB` | [HF: Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| **`WeMM-Embedding-Omni-0.9B`** | 图文全能向量 (`LAST` + 4 核 ViT) | `Q8_0` + `F16` mmproj | `language-Q8_0.gguf` + `mmproj.gguf` | `1.18 GiB` + `195 MiB` | [HF: tencent/WeMM-Embedding-Omni-0.9B-GGUF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF) |

### 1.4 跨架构通用性验证模型（零新算子直跑）

| 模型 | 架构特点 | 量化版本 | 文件大小 | 开源社区源链接 |
|---|---|---|---:|---|
| **`OLMoE-1B-7B-0924-Instruct`** | `olmoe` (16×FA + MoE E64/k8, 7B/A1B) | `Q4_K_M` | `3.924 GiB` (`4,213,512,672 B`) | [HF: allenai/OLMoE-1B-7B-0924-Instruct-GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) |
| **`Llama-3.2-3B-Instruct`** | `llama` (Normal RoPE + `rope_freqs`) | `Q4_K_M` | `1.87 GiB` | [HF: bartowski/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) |
| **`Qwen2.5-3B-Instruct`** | `qwen2` (QKV F32 Bias + `n_kv_heads=2`) | `Q4_K_M` | `1.95 GiB` | [HF: Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) |
| **`Qwen3-0.6B`** | `qwen3` (NEOX RoPE + QK-Norm, 40K) | `Q4_K_M` | `373 MiB` | [HF: unsloth/Qwen3-0.6B-GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) |

### 1.5 多模态扩散生成模型（`stable-diffusion.cpp`，文生图 / 联合音视频 T2VA）

| 模型 | 组件与架构规格 | 量化 / 精度 | 确切文件名 | 文件大小 | 峰值 ION（`--offload-to-cpu`） | 开源社区源链接（HuggingFace） |
|---|---|---|---|---:|---:|---|
| **`MiniMax-H3` 共用 Text Encoder** | 50L 截断 Qwen3-VL-32B（无末层 Norm） | `Q4_K_M` | `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | `16.97 GiB` | 分阶段复用（全程峰值 `17.37 GiB`） | [HF: unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) |
| **`MiniMax-H3-Image`** | 50L DiT (`hidden=5376, ffn=14336`) + 24L ViT Image VAE | `UD-Q4_K_XL` + `FP16` VAE | `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` + `minimax_h3_image_vae_fp16.safetensors` | `12.67 GiB` + `1.1 GiB` | `17,790.8 MiB`（`17.37 / 30.0 GiB`） | [HF: unsloth/MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) · [VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| **`MiniMax-H3` (T2VA)** | 50L FL2VA DiT + 36L ViT Video VAE + BigVGAN Audio VAE | `Q4_K` + `FP16`/`FP32` VAE | `minimax_h3_fl2va_pruned-Q4_K.gguf` + `minimax_h3_video_vae_fp16.safetensors` + `minimax_h3_audio_vae_fp32.safetensors` | `10.64 GiB` + `4.9 GiB` + `578 MiB` | `17,712.3 MiB`（`17.30 / 30.0 GiB`） | [HF: unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) |

---

## 2. 主力对话模型单路 Release 服务性能（512 – 8K，128 token 输出）

> 统一测试口径：CV84X6 4 核，Release 单路 `llama-server --backend-sampling --cache-ram 0`，模型已加载，输出 128 tokens，关闭 MTP 与跨请求提示复用。其中 `512/2K/4K/8K` 来自 PR #31 最新 Release 峰值复测，`1K (1024)` 来自 PR #35 Release `B=1` 实测；`Qwen4-35B-A3B` 同步更新为 **PR #45** 最新实测（`1K / 8K` TTFT 分别降至 `1.11 s / 9.52 s`，独立 `llama-bench` `pp512 / pp2048 / pp4096@d4096 (8K)` 升至 `989.1 / 951.1 / 783.9 tok/s`）。

### 2.1 首词延迟 TTFT（秒，越低越好）

| 模型 | 512 | 1K (1024) | 2K (2048) | 4K (4096) | 8K (8192) |
|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B` (`Q4_K_M`)** | **0.267** | **0.543** | **0.994** | **1.998** | **4.145** |
| **`Qwen3.5-9B` (`Q4_K_M`)** | 0.411 | 0.841 | 1.552 | 3.172 | 6.399 |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_S`)** | 0.475 | 0.932 | 1.725 | 3.508 | 7.077 |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_M`)** | 0.514 | 0.955 | 1.807 | 3.586 | 7.354 |
| **`MiniCPM-V-4.7-35B-A3B` (`Q4_K_M`)** | 0.472 | 0.893 | 1.693 | 3.409 | 6.930 |
| **`Qwen4-35B-A3B` (`UD-Q4_K_M`, PR #45)** | 0.721 | **1.110** | 2.434 | 5.751 | **9.520** |

### 2.2 单路解码速度 Decode TPS（tokens/s，越高越好）

| 模型 | 512 | 1K (1024) | 2K (2048) | 4K (4096) | 8K (8192) | 独立 Prefill 峰值（512 / 2K / 8K, tok/s） |
|---|---:|---:|---:|---:|---:|---:|
| **`MiniCPM-V-4.7-35B-A3B` (`Q4_K_M`)** | **41.64** | **40.70** | **40.25** | **40.17** | **38.50** | `1,351.3 / 1,695.3 / 1,559.1` |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_S`)** | **35.96** | **35.30** | **34.79** | **34.64** | **33.27** | `1,355.7 / 1,670.2 / 1,524.9` |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_M`)** | **35.13** | **34.49** | **34.08** | **33.51** | **32.60** | `1,288.8 / 1,615.7 / 1,509.7` |
| **`Qwen3.5-4B` (`Q4_K_M`)** | **34.15** | **33.46** | **32.91** | **32.81** | **31.46** | `2,194.1 / 2,067.0 / 1,924.2` |
| **`Qwen4-35B-A3B` (`UD-Q4_K_M`, PR #45)** | **28.90** | **26.69** | **25.84** | **25.68** | **25.35** | `989.1 / 951.1 / 783.9` |
| **`Qwen3.5-9B` (`Q4_K_M`)** | **19.00** | **18.95** | **18.75** | **18.73** | **18.22** | `1,370.7 / 1,321.8 / 1,261.5` |

---

## 3. 全系 1–8 路并发合批性能（`1K = 1024` 上下文 + `128` token 输出）

> 统一测试基线：`origin/main@795dd50`（含 PR #35 修复），Release 模式，`-ngl 99 -fa on -b 2048 -ub 512 -c 9728`，`--cache-ram 0`，全程 `fallback=0`。

### 3.1 引擎级全档 1–8 路并发（`llama-batched-bench -npp 1024 -ntg 128 -npl 1..8`）

表内为聚合解码吞吐 `S_TG (tok/s)`（`B=8` 括号内为单路均值 `S_TG / 8`）：

| 模型 | `B=1` | `B=2` | `B=3` | `B=4` | `B=5` | `B=6` | `B=7` | **`B=8` (`单路`)** | `B=8` `S_PP` | `B=8` `S_total` | 峰值 ION |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B` (`Q4_K_M`)** | 34.61 | 65.56 | 93.10 | 118.31 | 140.63 | 161.35 | 180.57 | **197.89** (`24.74`) | 2,215.73 | 1,038.79 | 4.57 GiB |
| **`Qwen3.5-9B` (`Q4_K_M`)** | 19.29 | 37.40 | 54.29 | 70.15 | 84.93 | 99.08 | 112.52 | **125.07** (`15.63`) | 1,404.33 | 657.30 | 7.11 GiB |
| **`MiniCPM-V-4.7-35B-A3B` (`Q4_K_M`)** | 42.22 | 59.63 | 69.20 | 75.24 | 76.15 | 86.04 | 94.21 | **101.39** (`12.67`) | 1,284.05 | 559.25 | 23.01 GiB |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_S`)** | 36.40 | 53.57 | 63.58 | 70.16 | 72.83 | 81.35 | 89.51 | **96.24** (`12.03`) | 1,266.70 | 538.70 | 22.47 GiB |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_M`)** | 35.48 | 51.84 | 61.19 | 67.32 | 71.12 | 79.50 | 86.34 | **93.58** (`11.70`) | 1,224.09 | 522.62 | 23.64 GiB |
| **`Qwen4-35B-A3B` (`UD-Q4_K_M`, PR #45)** | 28.45 | **40.13** | — | **53.71** | — | — | — | **66.18** (`8.27`) | **940.78** | **381.14** | 26.12 GiB |
| *`OLMoE-1B-7B` (`Q4_K_M`, 跨架构)* | 97.66 | 111.98 | 122.34 | 122.33 | 141.36 | 153.83 | 167.53 | **176.96** (`22.12`) | 3,335.10 | 1,118.03 | 5.94 GiB |

> 注：`Qwen4-35B-A3B` 行采用 **PR #45** 最新实测（`-c 10240 -npl 1,2,4,8`）：通过将片上 `GDMA_gather` 1-Launch 解码与多流静态计划缓存扩展至 `B=2..8`，彻底消除原 `B=2` 倒挂现象（`21.49 → 40.13 tok/s`，**`1.87×`**），`B=4 / B=8` 解码吞吐升至 **`53.71 / 66.18 tok/s`**（稳态 8 槽可达 `81.2 tok/s`），`B=8` Prefill 升至 **`940.78 tok/s`**，全测试 NPU Launch 次数由 `45,124` 降至 `5,582`（**`8.08×` 减少**）。

### 3.2 真实 Release HTTP SSE 服务并发（`llama-server -np 8 -cb --backend-sampling --cache-ram 0`，1,024 + 128）

| 模型 | 启动耗时 | `B=1` 聚合 / TTFT | `B=2` 聚合 (`单路`) / 均 TTFT | `B=4` 聚合 (`单路`) / 均 TTFT | `B=8` 聚合 (`单路`) / 均 TTFT | 并发零串扰核查 |
|---|---:|---:|---:|---:|---:|:---:|
| **`Qwen3.5-4B`** | 5.61 s | **33.46** / `0.543s` | **61.60** (`30.80`) / `1.129s` | **101.57** (`25.39`) / `2.466s` | **117.39** (`14.67`) / `4.747s` | **8/8 EXACT_MATCH** |
| **`Qwen3.5-9B`** | 7.16 s | **18.95** / `0.841s` | **36.03** (`18.02`) / `1.830s` | **65.47** (`16.37`) / `3.504s` | **79.38** (`9.92`) / `7.104s` | **8/8 EXACT_MATCH** |
| **`MiniCPM-V-4.7-35B-A3B`** | 18.41 s | **40.70** / `0.893s` | **56.60** (`28.30`) / `1.710s` | **67.22** (`16.80`) / `3.668s` | **75.14** (`9.39`) / `7.543s` | **8/8 EXACT_MATCH** |
| **`Qwen3.6-35B-A3B` (UD-M)** | 18.09 s | **34.49** / `0.955s` | **49.42** (`24.71`) / `2.019s` | **61.71** (`15.43`) / `3.805s` | **71.39** (`8.92`) / `7.695s` | 同批零串扰* |
| **`Qwen3.6-35B-A3B` (UD-S)** | 18.31 s | **35.30** / `0.932s` | **50.59** (`25.30`) / `1.984s` | **63.68** (`15.92`) / `3.789s` | **63.76** (`7.97`) / `8.376s` | 同批零串扰* |
| **`Qwen4-35B-A3B` (PR #45)** | **20.46 s** | **26.69** / `1.210s` | **40.13** (`20.07`) / `2.224s` | **53.95** (`13.49`) / `5.066s` | **47.01** (`5.88`) / `11.462s` | **8/8 EXACT_MATCH** |
| *`OLMoE-1B-7B`* | 4.09 s | **93.16** / `0.318s` | **108.78** (`54.39`) / `0.705s` | **102.29** (`25.57`) / `0.995s` | **107.80** (`13.47`) / `2.256s` | **8/8 EXACT_MATCH** |

> *`Qwen3.6-35B-A3B` `B=1` 为 `3/3` 逐位一致；同步多路内部槽位间 100% 逐字符一致且跨波次哈希集合一致，与 `B=1` 仅在个别高熵位因单 token ZeroBubble 与多 token 批处理 BF16 累加次序 1-ULP 差异产生贪心 tie-break，零槽位串扰、零跨请求残留。

---

## 4. 精度与能力评测汇总（Colab GPU 同源 CUDA + 官方 BF16/FP32 真值）

### 4.1 主力对话模型精度与 70 题客观能力评测

| 模型 | 板端 PPL (`-c 512`) | Colab T4 CUDA PPL (`Δ%`) | 相对 T4 CUDA `cos512 / cos2K` (`64 位点 Top-1`) | 相对官方 BF16 / 量化真值（32 位点） | 70 题客观能力集（代码/数学/单选/NIAH） | 1 GiB ION 投毒 & 多请求一致 |
|---|---:|---:|---:|---|---:|:---:|
| **`Qwen3.5-4B` (`Q4_K_M`)** | `13.1260` | `13.0930` (`+0.25%`) | `0.99987 / 0.99983` (**64/64**) | vs 官方 BF16: `Cos 0.9917`, `KL 0.0171`, `Top1 31/32` | **64/70 (91.4%)**（BF16 `66/70`） | PASS 逐位一致 |
| **`Qwen3.5-9B` (`Q4_K_M`)** | `10.8370` | `10.8257` (`+0.10%`) | `0.99991 / 0.99989` (**62/64**) | vs 官方 BF16: `Cos 0.9952`, `KL 0.0110`, **`Top1 32/32`** | **66/70 (94.3%)**（`==` BF16 `66/70`） | PASS 逐位一致 |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_S`)** | `7.9862` | `8.0449` (`-0.73%`) | `0.99945 / 0.99590` (**62/64**) | vs AutoRound PT: `Cos 0.9867`, `KL 0.0258`, **`Top1 32/32`** | — | PASS 逐位一致 |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_M`)** | `8.0200` | `8.0240` (`-0.05%`) | `0.99960 / 0.99836` (**62/64**) | vs AutoRound PT: `Cos 0.9871`, `KL 0.0326`, `Top1 30/32` | **68/70 (97.1%)** | PASS 逐位一致 |
| **`MiniCPM-V-4.7-35B-A3B` (`Q4_K_M`)** | `9.4088` | `9.4163` (`-0.08%`) | `0.99948 / 0.99946` (**62/64**) | vs PyTorch-AWQ: `Cos 0.9857`, `Top1 29/32` | **64/70 (91.4%)** | PASS 逐位一致 |
| **`Qwen4-35B-A3B` (`UD-Q4_K_M`)** | `6.9164` | `6.9327` (`-0.24%`) | `0.99107 / 0.98838` (**58/64**) | PR #45 60-chunk PPL 进一步改善 `-0.42%`，连续 5 次 1K/8K `100%` SHA-256 一致 | **68/70 (97.1%)** | PASS 逐位一致 |

> 跨架构验证模型对比 T4 CUDA 同源精度：`Qwen2.5-3B` PPL `18.2005 vs 18.1882 (+0.07%)` `Top1 64/64`；`Llama-3.2-3B` PPL `27.0108 vs 27.0376 (-0.10%)` `Top1 63/64`；`OLMoE-1B-7B` PPL `11.4048 vs 11.4273 (-0.20%)` `Top1 57/64`；全线 1 GiB ION 投毒逐位一致。

---

## 5. 多模态 ViT 与 Embedding / Reranking 实测

### 5.1 4 核原生融合 ViT（同网格 `B=4` 合批 + 流式加载，1.91 亿 BF16 元素零差异）

| 投影器（`mmproj`） | `224²` 单图 (ms) | `224²` `B=4` 每图 (ms) | 吞吐倍率 (`224² / 256² / 384²`) | 加载峰值 RSS（改前 → 改后） | 精度说明 |
|---|---:|---:|:---:|---:|---|
| **`Qwen3.5-4B`** (`mmproj-BF16`) | 20.24 | **17.42** | `1.16× / 1.18× / 1.15×` | `1,283 → 651 MiB` | 5 档分辨率 vs 官方 BF16 `Cos 0.99971–0.99986` |
| **`Qwen3.5-9B`** (`mmproj-BF16`) | 22.18 | **18.55** | `1.20× / 1.12× / 1.14×` | `1,758 → 887 MiB` | `B=4` vs 单图 0 差异 |
| **`Qwen3.6-35B-A3B`** (`mmproj-BF16`) | 21.93 | **18.55** | `1.18× / 1.12× / 1.12×` | `1,719 → 869 MiB` | `B=4` vs 单图 0 差异 |
| **`WeMM-Embedding-Omni-0.9B`** (`mmproj.gguf`) | 6.61 | **5.12** | **`1.29×`** `/ 1.16× / 1.17×` | `447 → 201 MiB` | 4 核 FUSED ViT，图文 `/embeddings` `28.58 ms` |

> 注：`MiniCPM-V-4.7` 的 SigLIP `mmproj-f16` 拓扑暂安全回退至 CPU 执行，不影响文本 4 核 NPU 满速运行。

### 5.2 Embedding / Reranking 4 核原生实测（`fallback=0`）

| 模型 | 量化 | 延迟（`32 / 512 / 2048` tok） | 批吞吐 | 对照 Colab 官方 FP32 真值精度 |
|---|---|---:|---:|---|
| **`Qwen3-Embedding-0.6B`** | `Q8_0` | `18.08 / 92.28 / 511.38 ms` | 统一 KV `32 tok B=8`: **`248.4 vec/s`**（`32.20 ms`）；分离 KV `b8 36.25 items/s` | **`cos_mean = 0.999586`**, `cos_min = 0.999372` |
| **`Qwen3-Reranker-0.6B`** | `Q8_0` / `BF16` | — | `Q8_0`: **`47.00 pairs/s`** (`b4`) · `BF16`: **`36.71 pairs/s`** (`b4`) | **`rank_eq = 4/4, Spearman = 1.0`**, `BF16 Pearson = 0.999990` |
| **`WeMM-Embedding-Omni-0.9B`** | `Q8_0 + F16` | `26.43 / 112.54 / 481.95 ms` | 纯文 `b8 26.05 items/s`；多模态 `/embeddings 28.58 ms`（309/309 短池化与 B1 一致） | **`cos_mean = 0.999854`**, `cos_min = 0.999804` |

---

## 6. 跨架构单流与 `1/2/4-Core` 动态绑核速览

- **跨架构零改动直跑（4 核）**：`Llama-3.2-3B-Q4_K_M`（`pp2K 2,269.1 / tg96 47.87 / B8 309.36 t/s`）、`Qwen2.5-3B-Q4_K_M`（`pp2K 2,211.7 / tg96 47.85 / B8 320.28 t/s`）、`Qwen3-0.6B-Q4_K_M`（`pp512 7,372.8 / tg128 161.05 t/s`）、`OLMoE-1B-7B-Q4_K_M`（`pp2K 3,465.5 / tg96 117.24 / 1K+128 B8 176.96 t/s`）。
- **`1/2/4-Core` 运行时切核共存（同一份 GGUF，`CV84X6_CORE_LIST`）**：`Qwen3.5-4B` `4/2/1` 核 Decode 分别达 **`34.80 / 27.74 / 15.61 t/s`**（2 核达 4 核 `79.7%`）；与 1-core CV BModel 满载混跑时，`CV84X6_CORE_LIST=2,3` 使 CV Max 尾延迟从 `255.99 ms` 收敛至 `38.64 ms`（`6.6×`），65 秒连续压测 0 死锁、0 错帧。

---

## 7. 端侧新家族全栈实测（MiniCPM5 / MiniCPM-V-4.7-1B / Gemma-4 E2B & E4B）

> 全部文本与连续合批配置均在 64GB CV84X6 EVB 上 4 核 NPU 100% 融合（`fallback=0`），通过 `CV84X6_POISON_ION_MIB=1024` 脏显存投毒逐位一致校验与多槽零串扰核验。

### 7.1 `MiniCPM5` 与 `MiniCPM-V-4.7-1B`（PR #40，单路 + `CB 1K+128` + 精度 + 多模态）

| 模型（`Q4_K_M`） | 冷加载 | `pp64 / pp512 / pp2048` (t/s) | `tg128` (t/s) | `CB 1K+128` `B=1 / 2 / 4 / 8` TG (t/s) | WikiText-2 PPL (CPU vs NPU, `ΔPPL`) | 64 步 LogitCos / Top-1 | 1024 MiB 投毒 |
|---|---:|---:|---:|---:|---|---:|:---:|
| **`MiniCPM5-1B`** | `1.20 s` | `5,932.4 / 5,939.1 / 5,332.6` | **156.18** | `146.69 / 279.51 / 489.44 /` **`785.04`** | 64c: `30.1020` vs `29.9630` (**`-0.46%`**) | `0.999448` / `62/64` | **64/64 PASS** |
| **`MiniCPM5-2B`** | `1.95 s` | `2,413.9 / 2,836.9 / 2,595.8` | **64.55** | `61.41 / 118.98 / 217.32 /` **`368.24`** | 16c: `16.6102` vs `16.5795` (**`-0.19%`**) | `0.999168` / `62/64` | **64/64 PASS** |
| **`MiniCPM-V-4.7-1B`** | `1.50 s` | `4,151.2 / 7,097.2 / 6,615.7` | **130.65** | `136.14 / 240.27 / 406.14 /` **`624.91`** | 16c: `19.6838` vs `19.6345` (**`-0.25%`**) | `0.998403`（N-tail `0.9994–0.9999`） | **64/64 PASS** |
| **`MiniCPM5-15B-A2.5B`** | `6.95 s` | `566.8 / 1,661.0 / 1,568.6` | **58.85** | `56.75 / 72.34 / 83.87 /` **`135.39`** | 32c: `8.6411` vs `8.5827` (**`-0.68%`**) | `0.994251` / `61/64`（片上 vs Host `0.99938`） | **64/64 PASS** |

- **多模态视觉编码（`MiniCPM-V-4.7-1B` + `mmproj-model-f16.gguf`，输入 `616×336`）**：8 核 ARM CPU 需 `190,506.5 ms`（190.5 s），4 核 NPU 冷启 `951.3 ms` / 热态 **`659.2 ms`**（**`289.0×` 加速**），68,608 维特征对比 CPU 余弦 **`0.999816`**（`0 NaN`）。
- **`1/2/4-Core` 动态切核**：`MiniCPM-V-4.7-1B`（`vocab=248094` 非对齐）`63.53 / 102.39 / 124.84 t/s`；`MiniCPM5-15B-A2.5B` `25.06 / 39.15 / 52.72 t/s`（全核宽 `fallback=0`）。

### 7.2 `Gemma-4-E2B-it` 与 `Gemma-4-E4B-it`（PR #41，4 仓库全栈 + CB + Vision/Audio + MTP）

#### 7.2.1 文本单路性能、零 ION Host PLE 省显存与精度（对比同源 CPU 基线）

| 仓库与量化 | 冷加载 | NPU 权重 ION / Host 零 ION 节省 | `pp64 / pp512 / pp2048` (t/s) | `tg128` (t/s) | WikiText-2 PPL (NPU vs CPU, `ΔPPL`) | 64 步全 262K 词表 Cos / Top-1 | 1024 MiB 投毒 |
|---|---:|---:|---:|---:|---|---:|:---:|
| **`ggml-org` E2B (`Q4_0`)** | `2.87 s` | `1,435.4` / 省 `1,668 MiB` | `2,448.8 / 3,703.8 / 3,538.4` | **61.88** | `65.56` vs `65.36` (**`+0.30%`**) | **`0.999655`** / `63/64` | **PASS** |
| **`ggml-org` E2B (`Q8_0`)** | `3.18 s` | `2,343.0` / 省 `2,788 MiB` | `1,871.7 / 4,076.4 / 3,947.5` | **41.16** | `205.78` vs `206.45` (**`-0.32%`**) | **`0.999932`** / `63/64` | — |
| **`unsloth` E2B (`Q4_K_M`)** | `3.00 s` | `1,541.0` / 省 `1,756 MiB` | `2,410.1 / 4,271.6 / 4,100.2` | **60.68** | `208.19` vs `209.40` (**`-0.57%`**) | **`0.999812`** / `62/64` | — |
| **`ggml-org` E4B (`Q4_0`)** | `4.13 s` | `2,851.8` / 省 `2,192 MiB` | `1,373.7 / 2,263.8 / 2,181.9` | **34.18** | `41.13` vs `41.02` (**`+0.27%`**) | **`0.999699`** / `62/64` | **PASS** |
| **`ggml-org` E4B (`Q8_0`)** | `4.77 s` | `4,788.9` / 省 `3,536 MiB` | `1,007.1 / 2,158.3 / 2,152.1` | **21.73** | `77.50` vs `77.14` (**`+0.48%`**) | **`0.999812`** / **`64/64`** | **PASS** |
| **`unsloth` E4B (`Q4_K_M`)** | `4.31 s` | `3,155.2` / 省 `2,208 MiB` | `1,323.4 / 2,233.6 / 2,157.2` | **32.07** | `80.05` vs `80.37` (**`-0.39%`**) | **`0.999506`** / `63/64` | **PASS** |

> 注：以上四仓均为 instruct 对话版，在无对话模板的纯 WikiText-2 文本上 CPU 基线 PPL 处于 41–209 区间；NPU 与同源 CPU 相对误差全部收敛在 `<= 0.48%`（64 步全 262,144 词表余弦 `0.999506–0.999932`）。对于 `unsloth` 含 `Q2_K`/`IQ1_*`/`IQ2_*`/`TQ*` 的超低比特动态配方，后端自动安全回退 CPU 执行，绝不静默错算。

#### 7.2.2 `Gemma-4` 连续批处理（`llama-batched-bench`，`1K+128`，`-c 10240`，1-Launch 4 核 NPU）

| 模型 | `B=1` TG (t/s) | `B=2` TG (t/s) | `B=4` TG (t/s) | **`B=8` TG (t/s)** | `B=8` PP (t/s) | `B=8 / B=1` 扩展比 |
|---|---:|---:|---:|---:|---:|---:|
| **`ggml-org` E2B (`Q4_0`)** | 57.96 | 107.98 | 197.99 | **342.82** | 3,248.18 | **5.91×** |
| **`unsloth` E2B (`Q4_K_M`)** | 56.92 | 105.07 | 194.89 | **335.99** | 3,130.42 | **5.90×** |
| **`ggml-org` E4B (`Q4_0`)** | 32.39 | 62.24 | 110.84 | **188.20** | 1,614.33 | **5.81×** |
| **`unsloth` E4B (`Q4_K_M`)** | 31.03 | 59.17 | 106.41 | **178.65** | 1,801.04 | **5.76×** |
| **`ggml-org` E4B (`Q8_0`)** | 21.11 | 40.02 | 76.78 | **134.47** | 1,761.08 | **6.37×** |

- **多槽零串扰 & `1/2/4-Core` 绑核**：`llama-server --parallel 4` 4 路并发独立提问 `4/4` 零串扰；`ggml-org` E2B `Q4_0` `1 / 2 / 4` 核 Decode 分别达 **`29.47 / 49.68 / 63.22 t/s`**（`pp512` `2,333 / 3,465 / 4,270 t/s`）。

#### 7.2.3 `Gemma-4` 全模态（Vision `gemma4v` + Audio `gemma4a`）与 Assistant MTP（`--spec-type draft-mtp --spec-draft-n-max 4`）

| 能力 | 组合 | 实测耗时 / 吞吐 | 加速比 / 接受率与核验说明 |
|---|---|---|---|
| **Vision (`gemma4v`)** | E2B / E4B `Q4_0` + `mmproj BF16` | 图像编码 **`2,715 ms`**（E2B） / **`2,814 ms`**（E4B） | 16 层 ViT 837 节点 100% 4 核 NPU 融合；相对 CPU（`>150 s`）**`>55×` 加速**，准确识别 IDE 源码截图 |
| **Audio (`gemma4a`)** | E2B / E4B `Q4_0` + `mmproj BF16` | 5 s 语音编码 **`14,314 ms`**（E2B） / **`16,248 ms`**（E4B） | 相对 CPU（`32,233 ms`）**`2.25×` 加速**，准确转写中文语音 |
| **Assistant MTP** | E2B `Q4_0` + MTP `Q4_0` | **`78.73 tok/s`**（`fallback=0`） | 较单模型 `61.88 t/s` **`+27.2%`**，接受率 `90/146 (61.6%)` |
| **Assistant MTP** | E2B `Q8_0` + MTP `Q8_0` | **`68.19 tok/s`**（`fallback=0`） | 较单模型 `41.16 t/s` **`+65.7%`**，接受率 `92/134 (68.7%)` |
| **Assistant MTP** | E4B `Q4_0` + MTP `Q4_0` | **`58.13 tok/s`**（`fallback=0`） | 较单模型 `34.18 t/s` **`+70.1%`**，接受率 `90/146 (61.6%)` |
| **Assistant MTP** | E4B `Q8_0` + MTP `Q8_0` | **`44.57 tok/s`**（`fallback=0`） | 较单模型 `21.73 t/s` **`+105.1% (2.05×)`**，接受率 `90/140 (64.3%)` |

---

## 8. PCIe EP 单芯与双芯协同（SoC + PCIe EP / 兼容未来 `2×/N× PCIe EP`）实测汇总

> **收录口径（PR #68 + PR #69）**：
> - **实测拓扑**：双 CV84X6 硬件平台 —— `dev 0`（`CV84X6:0`，SoC 模式，4 核、`24,320 MiB` ION）+ `dev 1`（`CV84X6:1`，PCIe Gen4 x4 EP 模式，4 核、`24,320 MiB` ION），双芯聚合可用显存 **`48,640 MiB`（`47.50 GiB`）**；宿主机仅 `2.6 GiB` Linux RAM / `0 Swap`（通过有界流式权重分块上传与 `-lm none` 全程零 OOM）；上游 `llama.cpp v1.2.0`（`7b923e60`）0 行源码改动，全项 `fallback=0`。
> - **拓扑无关跨芯互联（`DeviceLink`，严禁调用 `bm_memcpy_p2p`）**：
>   - **SoC + PCIe EP 零拷贝快路径（`DirectMmapDma`）**：`4–16 KiB` 延迟 **`28–33 us`**，`1–16 MiB` 单向 **`2.40–2.44 GB/s`**，全双工聚合 **`4.65–4.66 GB/s`**；
>   - **未来纯 `2×/N× PCIe EP` 通用路径（`HostStaging`，可通过 `CV84X6_FORCE_HOST_XFER=1` 强制走该路径实测）**：`4–16 KiB` 延迟 **`29–36 us`**，`1–16 MiB` 单向 **`1.71–1.91 GB/s`**，全双工聚合 **`3.33–3.38 GB/s`**。

### 8.1 三款核心模型单芯（SoC vs PCIe EP）与双芯协同（`PP=2` / `TP=2` / `-sm layer` / `2× EP` 模拟）实测表

| 模型（规格） | 运行模式 | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | 相对 SoC 加速比 | `llama-perplexity` (`Δ` vs SoC) | `POISON_ION_MIB=1024` 贪心 |
|---|---|---:|---:|---:|---|---:|:---:|
| **`Qwen3.5-4B-Q4_K_M`** (`2.55 GiB`, 32L Hybrid) | SoC (`dev 0`) | 2,201.54 | 2,141.54 | 35.45 | `1.00×` | `11.1139` (ref) | 基准 SHA-256 |
| | PCIe EP (`dev 1`) | 2,143.74 | 2,098.11 | 34.07 | `0.96–0.98×` | `ΔPPL = 0.0000` | **100% 逐字节一致** |
| | 原生 `-sm layer` | 2,097.77 | 2,052.04 | 34.07 | `0.96×` | — | **100% 逐字节一致** |
| | Dual `PP=2` (`-ub 2048, C=256`) | 2,967.74 | **3,176.20** | 33.59 | **`1.483×`** (`pp2048`) | `11.1140` (**`0.0009%`**) | **100% 逐字节一致** |
| | Dual `TP=2` Full / FFN-Only | 1,903.68 / 2,049.65 | 1,898.95 / 1,957.48 | 27.59 / 31.61 | `0.78–0.93×` | `11.1228` (`0.080%`) | **100% 逐字节一致** |
| **`Qwen3.8-27B-UD-Q4_K_M`** (`15.43 GiB`, 64L Dense) | SoC (`dev 0`) | 431.73 | 426.03 | 6.01 | `1.00×` | `7.3119` (ref) | 基准 SHA-256 |
| | PCIe EP (`dev 1`) | 427.68 | 422.45 | 5.83 | `0.97–0.99×` | — | — |
| | 原生 `-sm layer` | 424.43 | 418.78 | — | `0.98×` | — | — |
| | Dual `PP=2` (`-ub 2048, C=256`) | 620.28 | **730.21** | 5.86 | **`1.714×`** (`pp2048`，8 块理论上限 `96.4%`) | `7.3116` (**`0.004%`**) | **100% 逐字节一致** |
| | Dual `PP=2` (`FORCE_HOST_XFER=1`, `2× EP` 模拟) | — | **729.84** | 5.86 | **`1.713×`**（相对直连 **`-0.05%`**） | — | — |
| | Dual `TP=2` Full | 516.75 | 509.81 | **7.66** | **`1.275×`** (`tg128`) | `7.3042` (`0.105%`) | **100% 逐字节一致** |
| | Dual `TP=2` (`FORCE_HOST_XFER=1`, `2× EP` 模拟) | 302.36 | — | **6.84** | **`1.14×`** (`tg128`) | — | — |
| | Dual `TP=2` FFN-Only | **581.42** | **564.94** | 7.37 | **`1.35×`** (`pp512`) / **`1.23×`** (`tg128`) | — | — |
| **`Qwen3.6-35B-A3B-UD-Q4_K_S`** (`19.46 GiB`, 40L MoE) | SoC (`dev 0`) | 1,332.90 | 1,291.17 | 37.45 | `1.00×` | `7.1047` (ref) | 基准 SHA-256 |
| | PCIe EP (`dev 1`) | 1,228.47 | 1,202.37 | 35.96 | `0.92–0.96×`（占 EP 硅片上限 `96.6%`） | `ΔPPL = 0.0000` | **100% 逐字节一致** |
| | Dual `PP=2` (`-ub 2048, C=512`) | 1,214.38 | **1,805.61** | 34.98 | **`1.40×`** vs SoC（**`1.50×`** vs EP） | `7.1095` (`0.068%`) | **100% 逐字节一致** |
| | Dual `PP=2` (`FORCE_HOST_XFER=1`, `2× EP` 模拟) | — | **1,805.71** | 34.90 | **`1.40×`**（相对直连 **`+0.00%`**） | — | — |
| | Dual `TP=2` Full / FFN-Only | 784.82 / 866.50 | 768.13 / 809.99 | 23.26 / 26.90 | — | `7.1018` (`0.041%`) | **100% 逐字节一致** |

> 注：表中 `Qwen3.5-4B` 与 `Qwen3.6-35B-A3B` 的单芯 PCIe EP 精度已于 PR #68 同机配对验证（`wiki.test.raw` 8 chunks 分别 `10.1094` vs `10.1094`、`6.2527` vs `6.2527`，均为 `ΔPPL = 0.0000`）；`llama-server` 单卡 EP 端到端实测 `4B` `31.24 t/s`（EP ION `3,213 MiB`，`VmHWM 709 MiB`）、`35B-A3B` `31.65 t/s`（EP ION `21,777 MiB`，`VmHWM 769 MiB`），期间 `dev 0` 保持 `0 B` 触碰；双芯 `Qwen3.8-27B TP=2` `llama-server` 端到端实测 `/health` 与 `/v1/chat/completions` 全绿（`VmHWM 1.18 GiB`）。

### 8.2 多路连续合批实测（`llama-batched-bench -npp 256 -ntg 32 -lm none`，全 `fallback=0`）

表内为聚合解码吞吐 `S_TG (tok/s)`：

| 模型 | 运行模式 | `B=1` | `B=2` | `B=4` | `B=8` | 备注 |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3.8-27B`** (`UD-Q4_K_M`) | SoC (`dev 0`) | 5.90 | 11.56 | 22.10 | 40.67 | 单卡 SoC 基线 |
| | PCIe EP (`dev 1`) | 5.57 | 10.85 | 20.70 | 38.14 | 单卡 EP（`93.8%–94.4%`） |
| | **Dual `TP=2`** | **7.09** | **13.67** | **25.10** | **44.83** | 相对 SoC **`1.20× / 1.18× / 1.14× / 1.10×`**，相对 EP `B=8` **`1.18×`** |
| | Dual `PP=2` | 5.69 | 11.14 | 21.27 | — | 显存 50/50 分片 |
| **`Qwen3.5-4B`** (`Q4_K_M`) | SoC (`dev 0`) | 32.13 | 58.69 | 107.45 | 190.45 | 单卡 SoC 基线 |
| | PCIe EP (`dev 1`) | 30.66 | 56.44 | 102.93 | 179.42 | 单卡 EP（`94.2%–96.2%`） |
| | Dual `PP=2` / `TP=2` | 28.09 / 23.62 | 52.84 / 41.90 | 94.35 / 75.33 | 170.43 / 135.61 | 单卡可装下时多实例数据并行可达 `~1.94×` |
| **`Qwen3.6-35B-A3B`** (`UD-Q4_K_S`) | SoC (`dev 0`) | 34.97 | 52.43 | 68.71 | 90.17 | 单卡 SoC 基线 |
| | Dual `PP=2` / `TP=2` | 32.98 / 21.16 | 49.01 / 35.52 | 65.12 / 55.67 | 81.41 / 70.49 | 3B 活跃参数受 `~265 us/launch` 同步地板制约 |

### 8.3 双芯模式选型指南与常用复现命令

- **长上下文 Prefill 与大显存模型（`24–47.5 GiB` / 超长 KV）**：首选 **`CV84X6_MULTI_MODE=pp`**（`PP=2` 微批次重叠流水，`27B` `pp2048` 达 **`1.714×`**、随提示长度增至 `4K–8K` 逼近 `1.85×–1.90×`，且在模拟纯 `2× PCIe EP` 下几乎零衰减 `-0.05%`）。
- **大 Dense 模型（`27B+`）单路与合批 Decode**：首选 **`CV84X6_MULTI_MODE=tp`**（`27B` 单流 `tg128` 提速 **`1.275×`**、`B=8` 达 **`44.83 t/s`**，显存对称减半；受现网固件 `~265 us/launch` 同步发射地板制约，`4B` 与 `35B-A3B` 等低活跃参数模型单流 Decode 更适合单芯或 `PP=2`）。
- **高并发服务吞吐（模型单卡可容纳时）**：双卡各自独立运行 `llama-server`（`-dev CV84X6:0` 与 `-dev CV84X6:1`，零跨芯通信）可直接兑现 **`1+1 ≈ 1.94×`** 聚合吞吐（如双卡 `27B B=8` 合计 `78.81 t/s`、`4B B=8` 合计 `369.87 t/s`）。

```bash
# 1. 查看多卡设备与实时 ION（零固件初始化）
llama-cli --list-devices

# 2. 单卡 PCIe EP 运行（低内存宿主机加载大模型建议加 -lm none）
llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_S.gguf -dev CV84X6:1 -ngl 99 -fa 1 -lm none -c 2048 --cache-ram 0 --port 18082

# 3. 双芯统一虚拟设备 PP=2（推荐长文本 Prefill 与超大显存扩展）
CV84X6_MULTI_MODE=pp llama-bench -m Qwen3.8-27B-UD-Q4_K_M.gguf -dev CV84X6 -ngl 99 -ub 2048 -p 512,2048 -n 128 -r 3 -lm none

# 4. 双芯统一虚拟设备 TP=2（推荐大 Dense 模型 Decode 与合批；附加 CV84X6_FORCE_HOST_XFER=1 可模拟纯 2× PCIe EP）
CV84X6_MULTI_MODE=tp llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -dev CV84X6 -ngl 99 -fa 1 -lm none -c 4096 --cache-ram 0 --port 18083
```

### 8.4 单芯 4 核大型混合 Dense 专项优化（PR #73 同板配对实测）

> **收录口径（PR #73）**：64GB 单芯 4 核 SoC，`-ngl 99 -dev CV84X6 -lm none`，关闭投毒与跨请求前缀缓存，`fallback = 0`。单流 `llama-bench -p 512,2048 -n 128 -ub 512 -r 3`（2 轮均值）；合批 `llama-batched-bench -c 4096 -ub 512 -npp 256 -ntg 32 -npl 1,2,4,8`（5 轮独立进程均值）；冷加载驱逐文件页并经 `mincore` 确认 `0` 页驻留（2 次均值）。

| 模型与指标 | 优化前基线 | **PR #73 优化后** | 变化 |
|---|---:|---:|---:|
| **`Qwen3.8-27B-UD-Q4_K_M`** 冷加载耗时（热重开） | `69.62 s` (`29.20 s`) | **`58.58 s`** (**`19.07 s`**) | **`-15.85%`** (`-34.7%`) |
| 静态 ION / 单流峰值 ION / **合批峰值 ION** | `17.63 / 18.72 / 23.15 GiB` | `17.63 / 18.86 /` **`20.44 GiB`** | 合批峰值 **`-2.71 GiB` (`-11.70%`)** |
| 单流 `pp512` / `pp2048` / `tg128` (`tok/s`) | `431.98 / 425.06 / 5.924` | **`440.38 / 433.38 / 5.961`** | `+1.94% / +1.96% / +0.63%` |
| 合批 `B=1` `S_PP` / `S_TG` (`tok/s`) | `288.21 / 5.81` | **`347.99 / 5.88`** | **`+20.74%`** / `+1.10%` |
| 合批 `B=2` `S_PP` / `S_TG` (`tok/s`) | `304.87 / 11.36` | **`368.35 / 11.51`** | **`+20.82%`** / `+1.34%` |
| 合批 `B=4` `S_PP` / `S_TG` (`tok/s`) | `278.04 / 21.66` | **`387.84 / 22.03`** | **`+39.49%`** / `+1.70%` |
| **合批 `B=8` `S_PP` / `S_TG` (`tok/s`)** | `267.81 / 39.66` | **`390.77 / 40.58`** | **`+45.91%`** / **`+2.33%`** |
| **`Qwen3.5-4B-Q4_K_M`** 单流 `pp512` / `pp2048` / `tg128` | `2,203.60 / 2,139.68 / 34.841` | **`2,272.90 / 2,215.71 / 34.921`** | **`+3.14% / +3.55% / +0.23%`** |
| **`Qwen3.5-4B-Q4_K_M`** 合批 `B=8` `S_PP` / `S_TG` | `1,634.84 / 199.02` | **`1,906.94 / 204.06`** | **`+16.64%`** / **`+2.53%`** |

- **严格零精度退化**：`wiki.test.raw` 前 32 个 `512`-token 分块 PPL 完全一致（`Qwen3.8-27B` `5.5751 ± 0.14576`，`Qwen3.5-4B` `8.2593 ± 0.24118`，`Δ = 0%`）；`1024 MiB` 投毒贪心输出逐字节一致，固定调度下 `849/849` 行全词表 FP32 logits 逐字节一致，1/2/4 核全通过。
- **物理带宽天花板说明**：`Qwen3.8-27B-UD-Q4_K_M` 排除未执行层与按行查表词嵌入后，主投影与输出头单步逻辑权重读量高达 `17.62 GiB`（其中 FFN 占 `66.4%`、量化参数占 `2.98 GiB`），单路 `5.92–5.96 tok/s` 已对应约 `112 GB/s` 有效访存带宽（约达单芯 DDR 理论带宽 `~82%`），因此单流解码已逼近物理访存上限；多路并发与合批场景通过跨 KV 窗口复用预填指令与固定 K 归约下投影合批，充分释放了 `S_PP +45.91%` 与峰值显存 `-2.71 GiB` 收益。

---

## 9. Diffusion 多模态文生图与联合音视频生成实测（`stable-diffusion.cpp`，PR #71）

> **收录口径（PR #71）**：
> - 基于零改动上游 `stable-diffusion.cpp`（`master-1282-96eeca1`）+ `libggml-cv84x6.so`（ABI v4），全部使用纯拓扑通用原语（Partial NeoX / 多轴 RoPE、无权重/有权重 QK-Norm、解包 V 链直连 `JointAttention`、空洞 `Conv1DGemm + bias`、`Concat2D dim 0/1`、多阶段双向编码器图规划与 Resident BF16 内存池合并回收），`src/`/`include/` **0 模型名硬编码**；
> - 64GB EVB（`30.0 GiB` NPU ION、`27 GiB` Host RAM）配合 `--offload-to-cpu`（TE → DiT → VAE 分阶段显存复用）与 `--vae-tiling` 全程 **0 OOM、0 NaN/Inf、`post_ion = 0 B`**。

### 9.1 `MiniMax-H3-Image`（文生图：50L Qwen3-VL-32B TE + 50L DiT + 24L ViT Image VAE，6 步 Euler PDD，`seed=42`）

| 分辨率与配置 | TE | DiT 总耗时 / 稳态 `s/it`（加速比） | 24L Image VAE | 端到端 E2E | `peak_ion` / `peak_rss` / `post_ion` | 精度与 `1024 MiB` 投毒校验 |
|---|---:|---:|---:|---:|---:|---|
| **`1024×1024` EVB 4c** (`0,1,2,3`, `--vae-tiling`) | `66.08 s`* | `47.63 s` / **`3.76 s/it`** (`3.66–4.01`) | `47.52 s` (49 tiles) | **`166.51 s`** | `17,790.8 MiB` / `22,431.3 MiB` / `0 B` | 投毒 **`exact=True`**（`PSNR=inf dB, SSIM=1.0000, MaxDiff=0`） |
| `512×512` Host x86_64 CPU | `3.95 s` | `129.01 s` / `21.50 s/it` | `12.19 s` | `146.68 s` | — | 参考基线 |
| `512×512` EVB 1c (`0`) | `66.11 s` | `47.83 s` / `2.91 s/it` (`1.00×`) | `9.39 s` | `128.57 s` | `17,790.6 MiB` / — / `0 B` | vs 4c `Cos = 0.988206` |
| `512×512` EVB 2c (`0,1`) | `66.00 s` | `42.30 s` / `1.88 s/it` (`1.55×`) | `9.88 s` | `123.68 s` | `17,790.7 MiB` / — / `0 B` | vs 4c **`PSNR = inf dB`（逐像素一致）** |
| **`512×512` EVB 4c** (`0,1,2,3`) | `65.79 s` | `38.82 s` / **`1.51 s/it`** (`1.93×`, **`14.3×` vs CPU**) | `9.57 s` | **`119.16 s`** | `17,790.8 MiB` / — / `0 B` | 全链路 374L vs CPU `PSNR=19.47 dB, SSIM=0.8451, Cos=0.9862` |

> *TE 耗时 `66.08 s` 中冷读盘占 `55.14 s`、分片搬运占 `8.31 s`，32B 50L NPU 前向仅约 **`2.6 s`**；单模块对标 Host CPU：24L Image VAE `PSNR = 53.28 dB, Cos = 0.999992, MAE = 0.296/255`，50L DiT 单步 latent `Cos = 0.994402, MAE = 0.0665, nan = 0`。

### 9.2 `MiniMax-H3`（联合音视频 T2VA：50L TE + 50L FL2VA DiT + 36L ViT Video VAE + BigVGAN Audio VAE）

> 测试配置：`512×288`、`22` 帧 @ `24 fps` + `32 kHz` 2 声道立体声音频（`29,333` 采样 / `0.917 s`），8 步 Euler，`seed=42`，`--offload-to-cpu --attn-type flash --vae-tiling`。

| 配置 | TE | FL2VA DiT 总耗时 / 稳态 `s/it`（加速比） | 36L Video VAE (6 tiles) | Audio VAE | 端到端 E2E | `peak_ion` / `peak_rss` / `post_ion` |
|---|---:|---:|---:|---:|---:|---:|
| Host x86_64 CPU | `7.10 s` | `641.88 s` / `80.0 s/it` | `293.85 s` | `4.76 s` | `948.49 s` | — |
| EVB 1c (`0`) | `64.29 s` | `122.10 s` / **`11.17 s/it`** (`1.00×`) | `32.41 s` (`1.00×`) | `63.97 s` | `288.47 s` | `17,707.8 MiB` / `19,086.1 MiB` / `0 B` |
| EVB 2c (`0,1`) | `64.05 s` | `81.67 s` / **`6.05 s/it`** (`1.85×`) | `19.57 s` (`1.66×`) | `72.88 s` | `244.06 s` | `17,711.4 MiB` / `19,021.8 MiB` / `0 B` |
| **EVB 4c (`0,1,2,3`)** | `64.22 s` | `65.46 s` / **`4.16 s/it`** (`2.69×`, **`19.2×` vs CPU**) | **`15.10 s`** (`2.15×`, **`19.5×` vs CPU**) | `66.02 s` | **`216.72 s`** (**`4.38×` vs CPU**) | `17,712.3 MiB` / `19,035.3 MiB` / `0 B` |
| EVB 4c + `1024 MiB` Poison | `64.40 s` | `65.52 s` / `4.07 s/it` | `14.99 s` | `63.90 s` | `215.62 s` | `17,712.3 MiB` / `19,051.4 MiB` / `0 B` |

- **精度与一致性校验（486 层全链路 vs Host CPU）**：
  - **22 帧视频**：`Mean PSNR = 23.51 dB`（范围 `23.09–24.19 dB`）、`Mean Cos = 0.993709`、`Mean MAE = 8.10/255`；
  - **立体声音轨**：非静音立体声 `RMS = 0.2574`（CPU 参考 `0.2750`）、`peak = 1.0000`、`nan = 0`，单模块 Audio VAE 对标 `Cos = 0.998365`；
  - **`CV84X6_POISON_ION_MIB=1024` 一致性**：与干净 4c 运行输出 `.avi`（`746,294 B`）**SHA-256 逐字节完全一致**。
- **既有扩散模型回归**：SD 1.5 `29.89 s`（`1.77 it/s`，`PSNR = 33.86 dB, Cos = 0.999108`）、Z-Image-Turbo `16.13 s`（`1.20 it/s`）零退化通过。

### 9.3 关键 CLI 调优参数与复现命令

- **强烈建议开启 `--attn-type flash`**：`MiniMax-H3` 的 Video VAE 与 Image VAE 均采用 ViT 架构；开启全局 `--attn-type flash`（而非仅 `--attn-type off,diffusion=flash`）可将 36L Video VAE 6 tiles 耗时由 `437.79 s` 压降至 **`15.10 s`（`29×` 加速）**，且 22 帧视频精度完全一致（`23.51 dB`）。

```bash
# 1. MiniMax-H3-Image（1024x1024 文生图，6 步 Euler）
sd-cli \
  --diffusion-model minimax_h3_image_pruned-UD-Q4_K_XL.gguf \
  --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --vae minimax_h3_image_vae_fp16.safetensors \
  -W 1024 -H 1024 --steps 6 --seed 42 \
  --offload-to-cpu --vae-tiling --attn-type flash \
  -p "a silver tabby kitten holding a sign that says sd.cpp" \
  -o minimax_h3_image_1024.png

# 2. MiniMax-H3（512x288 22 帧联合音视频生成 T2VA，8 步 Euler）
sd-cli -M vid_gen \
  --diffusion-model minimax_h3_fl2va_pruned-Q4_K.gguf \
  --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --vae minimax_h3_video_vae_fp16.safetensors \
  --audio-vae minimax_h3_audio_vae_fp32.safetensors \
  -W 512 -H 288 --video-frames 22 --fps 24 --steps 8 --seed 42 \
  --offload-to-cpu --vae-tiling --attn-type flash \
  -p "a silver tabby cat surfing an ocean wave on a surfboard with sd.cpp written on it" \
  -o minimax_h3_t2va.avi
```
