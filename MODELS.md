# MODELS.md — 已测开源社区模型源链接、性能与精度总表

本文档统一收录 **`cv84x6-gguf-jit`**（零改动上游 `llama.cpp v1.2.0` + `libggml-cv84x6.so`）在 **CV84X6（BM1684X2）64GB 四核开发板**上已实测通过的**开源社区原版 GGUF 模型**，涵盖上游源链接、文件规格、单路 Release 服务性能（512–8K）、1–8 路并发合批性能（1K+128）、多模态 ViT、Embedding/Reranking 与官方精度基准。

> **收录口径**：
> - 代码基线：`zfsopv/cv84x6-gguf-jit`（含 PR #31 跨架构静态命令复用与调度优化、PR #32 Embedding/Rerank 4 核原生支持、PR #35 Qwen4 跨请求 KV 隔离与 256B 对齐修复、PR #45 Qwen4 1-Launch 并发 Decode/长上下文 QSA Prefill/LMEM 融合与冷启动优化）；上游 `llama.cpp v1.2.0`（`7b923e60`，0 改动）。
> - **仅收录公开开源社区原版权重**，可直接从对应 HuggingFace / ModelScope 仓库下载后零编译直跑。
> - 全部性能数据均为 **Release 正式模式**（关闭 `CV84X6_POISON_ION_MIB`、关闭 dev 全词表校验、关闭跨请求前缀复用 `--cache-ram 0`、4 核满载、`fallback=0`）。

---

## 1. 已测模型源链接与文件规格总览

### 1.1 主力对话 / 多模态大模型（Chat / VLM）

| 模型 | 架构与参数 | 量化版本 | 确切 GGUF 文件名 | 文件大小 | NPU 静态 / 峰值 ION (`-c 9728`) | 开源社区源链接（HuggingFace / ModelScope） |
|---|---|---|---|---:|---:|---|
| **`Qwen3.5-4B`** | `qwen35` (24×GDN + 8×FA, 4B) | `Q4_K_M` | `Qwen3.5-4B-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `2.553 GiB` (`2,740,937,888 B`) | `3.60 / 4.75 GiB` | [HF: unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) |
| **`Qwen3.5-9B`** | `qwen35` (24×GDN + 8×FA, 9B) | `Q4_K_M` | `Qwen3.5-9B-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `5.290 GiB` (`5,680,522,464 B`) | `6.05 / 7.46 GiB` | [HF: unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF) |
| **`Qwen3.6-35B-A3B` (UD-S)** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `UD-Q4_K_S` | `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` (+ `mmproj-BF16.gguf`) | `19.458 GiB` (`20,893,015,008 B`) | `21.68 / 22.47 GiB` | [HF: unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) |
| **`Qwen3.6-35B-A3B` (UD-M)** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `UD-Q4_K_M` | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (+ `mmproj-BF16.gguf`) | `20.614 GiB` (`22,134,528,992 B`) | `22.84 / 23.64 GiB` | [HF: unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) |
| **`MiniCPM-V-4.7-35B-A3B`** | `qwen35moe` (30×GDN + 10×FA, E256/k8, 35B/A3B) | `Q4_K_M` | `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` | `19.713 GiB` (`21,166,255,008 B`) | `22.22 / 23.01 GiB` | [HF: openbmb/MiniCPM-V-4.7-35B-A3B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf) |
| **`Qwen4-35B-A3B`** | `qwen4exp` (HC + QSA + Host PLE + 30×GDN + 10×FA, 35B/A3B) | `UD-Q4_K_M` | `Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | `32.768 GiB` (`22.04 + 10.73 GiB`, PLE 0 B NPU ION) | `24.58 / 26.12 GiB` | [HF: unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) |

### 1.2 Embedding / Reranking 专项模型

| 模型 | 任务与池化 | 量化版本 | 确切 GGUF 文件名 | 文件大小 | 开源社区源链接 |
|---|---|---|---|---:|---|
| **`Qwen3-Embedding-0.6B`** | 文本向量 (`LAST`) | `Q8_0` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | `610 MiB` (`639,150,592 B`) | [HF: Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) |
| **`Qwen3-Reranker-0.6B`** | 语义重排 (`RANK`) | `Q8_0` / `BF16` | `Qwen3-Reranker-0.6B-Q8_0.gguf` / `-bf16.gguf` | `610 MiB` / `1.12 GiB` | [HF: Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| **`WeMM-Embedding-Omni-0.9B`** | 图文全能向量 (`LAST` + 4 核 ViT) | `Q8_0` + `F16` mmproj | `language-Q8_0.gguf` + `mmproj.gguf` | `1.18 GiB` + `195 MiB` | [HF: tencent/WeMM-Embedding-Omni-0.9B-GGUF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF) |

### 1.3 跨架构通用性验证模型（零新算子直跑）

| 模型 | 架构特点 | 量化版本 | 文件大小 | 开源社区源链接 |
|---|---|---|---:|---|
| **`OLMoE-1B-7B-0924-Instruct`** | `olmoe` (16×FA + MoE E64/k8, 7B/A1B) | `Q4_K_M` | `3.924 GiB` (`4,213,512,672 B`) | [HF: allenai/OLMoE-1B-7B-0924-Instruct-GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) |
| **`Llama-3.2-3B-Instruct`** | `llama` (Normal RoPE + `rope_freqs`) | `Q4_K_M` | `1.87 GiB` | [HF: bartowski/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) |
| **`Qwen2.5-3B-Instruct`** | `qwen2` (QKV F32 Bias + `n_kv_heads=2`) | `Q4_K_M` | `1.95 GiB` | [HF: Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) |
| **`Qwen3-0.6B`** | `qwen3` (NEOX RoPE + QK-Norm, 40K) | `Q4_K_M` | `373 MiB` | [HF: unsloth/Qwen3-0.6B-GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) |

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
