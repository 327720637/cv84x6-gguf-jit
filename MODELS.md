# MODELS.md — 已测开源社区模型全景目录、性能与精度档案

本文档统一登记 **`cv84x6-gguf-jit`**（零改动上游 `llama.cpp v1.2.0` / `whisper.cpp` / `stable-diffusion.cpp` 及 `onnxruntime-ggml` + 外置动态插件 `libggml-cv84x6.so`）在 **CV84X6（BM1684X2）** 硬件上已正式实测通过的全部开源社区模型。

> **登记规范（同步固化于 [`AGENTS.md`](AGENTS.md)）**：
> 1. **全量登记**：凡正式完成真机性能与精度验收的开源社区模型，均按「总览表 → 模型大类分章 → 模型独立小节」结构登记于此。
> 2. **同模型 × 同条件 最多 5 条正式记录**：同一模型在同一部署条件（如 `单芯 SoC 4c`、`单芯 PCIe EP 4c`、`双芯 PP=2`、`双芯 TP=2`、`多模态 / MTP` 等；**不同条件分别独立计数、分别记录**）下，最多保留 **5 条**正式 Release 性能与精度数据；超出上限时滚动保留最新、最具代表性的正式版本。
> 3. **拒绝消融与开发临时数据**：开发期消融实验、单算子微基准与临时调试数据不录入本文档（相关工程结论归档至 [`skills/performance-optimization/SKILL.md`](skills/performance-optimization/SKILL.md) 或 `docs/`）。
> 4. **统一测试口径**：除非另行注明，均为 Release 正式模式（关闭 `CV84X6_POISON_ION_MIB`、关闭跨请求前缀缓存 `--cache-ram 0`、`fallback = 0`）；投毒一致性均在独立校验轮次以 `CV84X6_POISON_ION_MIB=1024` 实测通过。

---

<a id="glossary"></a>
## 0. 术语、缩写与测试条件说明

为避免跨模型类别与跨部署形态的指标口径产生误解，本文档中出现的所有高频缩写、计时边界与测试条件统一定义如下：

### 0.1 硬件形态、并行拓扑与内存缩写

| 缩写 / 标记 | 完整含义与测试条件说明 |
|---|---|
| **`SoC` / `PCIe EP` / `dev 0` / `dev 1`** | `SoC` 为片上直连运行模式（默认设备 `dev 0`）；`PCIe EP` 为 PCIe 加速卡 Endpoint 模式（如 `dev 1`，由主机通过 PCIe 下发任务与权重）。「双芯协同」指 `SoC dev 0 + PCIe EP dev 1` 联合推理（代码路径同时兼容纯 `2× / N× PCIe EP` 拓扑）。 |
| **`1c` / `2c` / `4c`（`1/2/4-Core`）** | 通过 `CV84X6_CORE_LIST` 指定的 CV84X6 NPU 物理运行核数。默认全 4 核（`4c` = `0,1,2,3`）；`2c` 如 `0,1`、`1c` 如 `3`，用于验证多业务拼卡与核宽扩展性。 |
| **`PP=2`（Pipeline Parallelism）** | 双芯**流水线并行**：将模型按层均分到两颗芯片，并在 Prefill 阶段按微批（`C=256/512`）重叠执行。主要提升**长上下文 Prefill 吞吐**与大权重分担，Decode 阶段仍按层串行接力。 |
| **`TP=2`（Tensor Parallelism）** | 双芯**张量并行**：将每层矩阵按列/行切分到两颗芯片同步计算，层间执行 AllReduce 汇总。可同时加速 **Prefill 与 Decode**（硬件 C2C 模式下 Decode 加速比可达 `1.7×–1.86×`）。 |
| **`C2C=1` / `C2C=0` / `ar_pct`** | 双芯 `TP=2` 的片间通信方式：`C2C=1`（默认 `CV84X6_C2C_ALLREDUCE=auto` 检测到硬件拓扑时自动启用）开启硬件 **CDMA Chip-to-Chip AllReduce + 单发射整图融合**，免去 Host 侧往返同步，`ar_pct=0.0%`（Host 侧 AllReduce 耗时占比归零）；`C2C=0` 强制关闭硬件 C2C、回退 Host 侧直连映射（`DirectMmapDma`）作为对照基线。 |
| **`FORCE_HOST_XFER=1` / `-sm layer`** | `FORCE_HOST_XFER=1` 强制经主机内存中转，用于验证无片间直连的纯 `2× PCIe EP` 通用兼容路径；`-sm layer` 为上游 `llama.cpp` 原生跨设备按层拆分模式（无微批流水线优化，仅作对照）。 |
| **`ION` / `peak_ion` / `post_ion`** | `ION` 为 CV84X6 NPU 专用设备内存池（由系统 `memory_edit` 划分）；`peak_ion` 为推理全流程 NPU 显存峰值；`post_ion = 0 B` 表示进程退出后 NPU 显存 100% 释放无泄漏。 |
| **`VmHWM` / `RSS`** | Host 侧 Linux 进程物理内存历史峰值（High-Water Mark）/ 当前常驻内存集（Resident Set Size）。 |

<a id="glossary-metrics"></a>
### 0.2 性能计时与吞吐指标口径（按前端分类）

| 适用前端 | 缩写 / 标记 | 完整含义与计时边界 |
|---|---|---|
| **LLM** (`llama.cpp`) | **`pp512` / `pp2048` / `pp2K`** | **Prompt Processing（预填充吞吐）**，单位 `t/s`（tokens/s），数字表示输入 prompt token 数。 |
| **LLM** (`llama.cpp`) | **`tg64` / `tg96` / `tg128`** | **Text Generation（逐 token 解码吞吐）**，单位 `t/s`，数字表示生成 token 数。除非表格显式标注前置上下文深度 `d=2048/4096/8192`，否则默认为 `llama-bench` 标准空历史起点（`d=0`）。 |
| **LLM** (`llama.cpp`) | **`d=0 / 2048 / 4096 / 8192`** | `llama-bench -d` 指定的**前置上下文深度**（开始 Decode 时 KV cache 中已预填充的历史 token 长度）。 |
| **LLM** (`llama.cpp`) | **`TTFT` / `TPS`** | **Time To First Token**（首字延迟，单位 `s`，含请求处理与 Prefill）/ **Tokens Per Second**（解码生成速率，`t/s`）。 |
| **LLM** (`llama.cpp`) | **`B=1/2/4/8`、`S_PP`、`S_TG`、`S`/`S_ALL`** | 并发合批路数（`-np 8 -cb` 为连续合批 Continuous Batching）；`S_PP` 为所有并发路**聚合 Prefill 吞吐**、`S_TG` 为**聚合 Decode 吞吐**、`S`/`S_ALL` 为 Prefill+Decode 合并总吞吐（单位均为 `t/s`）。 |
| **LLM** (`llama.cpp`) | **`1K+128` / `256+32` / `512/2K/8K + 128`** | 测试负载规格，表示「输入 prompt token 数 + 输出生成 token 数」。常用参数：`-ub`（微批大小）、`-fa on/1`（FlashAttention）、`-c`（上下文窗口）、`-kvu`（统一 KV 池）、`-lm none`（跳过非必要内存映射）、`--cache-ram 0`（关闭跨请求前缀缓存以测纯计算性能）。 |
| **Diffusion** (`stable-diffusion.cpp`) | **`E2E`（务必区分冷启动 vs 热启动）** | **End-to-End（端到端总耗时）**，从命令启动或收到请求到输出最终图片（`.png`）/ 音视频（`.avi`）的墙钟耗时：<br>• **`sd-cli` 冷启动 E2E**：单次进程完整执行，**包含磁盘冷读全量权重（如 MiniMax-H3 合计 `30.7–32.5 GiB`）、CPU↔ION 权重搬运、首轮 JIT 编译、TE/DiT/VAE 全部计算与文件落盘**；开启 `--offload-to-cpu` 时，读盘与阶段间搬运可占总耗时 `50%–90%`。<br>• **`sd-server` 热启动 E2E（全常驻 ION）**：服务常驻且 NPU ION 足以同时容纳全部组件（如 64GB DDR 分配 `50 GiB ION` 并关闭 `--offload-to-cpu`），第 2 轮及后续新 prompt 请求 **0 读盘、0 搬运、0 重编译**，耗时基本等同纯 NPU 计算；表格中同时区分 **DGL（推理核心墙钟）** 与 **HTTP wall（含网络与 PNG/AVI 封装）**。 |
| **Diffusion** (`stable-diffusion.cpp`) | **`DGL E2E` / `TE` / `DiT` / `FL2VA` / `UNet` / `VAE`** | `DGL` 为 Diffusion Generation Loop 纯推理链路耗时（不含冷进程启动与首轮全量读盘）；`TE` = Text Encoder（文本编码器）、`DiT` = Diffusion Transformer、`FL2VA` = 音视频联合扩散主干、`VAE` / `Audio VAE` = 图像/视频/音频变分自编码器。 |
| **Diffusion** (`stable-diffusion.cpp`) | **`s/it` / `it/s` / `tiles` / `multi_fullnet` / `cpu_fb`** | 采样或瓦片解码的稳态单步耗时（秒/步）与速率（步/秒）；`tiles`（`--vae-tiling`）为分块 VAE 解码瓦片数（如 `1024×1024` 为 49 tiles、`512×512` 为 9 tiles）；`multi_fullnet` 为整轮向 NPU 提交的整图/子图发射总次数（越低表示算子融合越彻底）；`cpu_fb` 为回退 CPU 执行的算子数或耗时。 |
| **Diffusion** (`stable-diffusion.cpp`) | **`--offload-to-cpu` / `--mmap` / `--attn-type flash` / `cfg` / `steps` / `seed`** | `--offload-to-cpu` 在各阶段结束后把闲置组件卸载回 CPU 以降低峰值 ION；`--mmap` 使用只读文件内存映射以控制 Host 匿名内存（32GB 低 RAM 设备防 OOM 必选）；`--attn-type flash` 启用 FlashAttention 加速 ViT/DiT；`cfg` = Classifier-Free Guidance 引导系数、`steps` = 采样步数、`seed` = 随机种子。 |
| **ASR / 声纹 / 向量 / ONNX** | **`RTF` / `encode` / `decode` / `batchd` / `prompt`** | **`RTF`（Real-Time Factor，实时率）** = `推理耗时 ÷ 音频时长`，越小越快（如 `RTF=0.068` 表示处理耗时仅为音频长度的 `6.8%`，即 `14.7×` 实时）；`encode/decode/batchd/prompt` 为 `whisper-bench` 四项标准子指标。 |
| **ASR / 声纹 / 向量 / ONNX** | **`vec/s` / `items/s` / `pairs/s` / `Init` / `Cold` / `Hot` / `splits=1`** | 每秒处理的向量条数 / 文档数 / 重排对数；`Init / Cold / Hot` 为 ONNX Runtime 会话初始化 / 首次推理（含首轮编译）/ 热态中位推理耗时；`CV84X6=N/0 (100%)` 与 `splits=1` 表示全部 `N` 个计算节点由 CV84X6 NPU 完整接管且合并为 1 张整图。 |

### 0.3 精度、一致性与系统健康缩写

| 缩写 / 标记 | 完整含义与判定标准 |
|---|---|
| **`PPL` / `\|ΔPPL\|` / `4c`–`584c`** | **Perplexity（困惑度，越低越好）**，在 `wiki.test.raw` 标准评测集测得；`Nc`（如 `8c`、`32c`、`584c`）表示参与评测的文本 chunk 数量（`584c` 为全量）；`\|ΔPPL\|` 为相对参考后端（同机 CPU 或 CUDA）的相对偏差百分比。 |
| **`Cos` / `cos512` / `Top1` / `EXACT_MATCH`** | 输出特征或 logits 的余弦相似度（越接近 `1.0` 越好；`cos512` 为 512 上下文长度 logits 余弦）；`Top1` 为贪心解码首候选命中率；`EXACT_MATCH` 表示多路并发或跨配置贪心输出逐 token 完全一致。 |
| **`PSNR` / `SSIM` / `MAE` / `MaxDiff`** | 图像与视频像素一致性指标：峰值信噪比（dB，`inf dB` 表示逐像素完全一致）/ 结构相似度（`0–1`）/ 平均绝对误差 / 最大单通道像素差（0–255 量化域）。 |
| **`WER` / `CER` / `RMS`** | 英文词错率（Word Error Rate）/ 中文字符错率（Character Error Rate，`0%` 为逐字一致）/ 音频波形均方根能量（校验无静音塌缩或杂音爆炸）。 |
| **`Spearman` / `Pearson` / `rank_eq`** | 重排打分的斯皮尔曼秩相关系数 / 皮尔逊线性相关系数 / 排序结果完全一致的比例。 |
| **`1024 MiB 投毒`（`CV84X6_POISON_ION_MIB=1024`）** | 独立校验轮次在分配 ION 前先用 `0x7FFF7FFF`（NaN 载荷）写满 1024 MiB 显存再释放，验证输出与干净启动**逐字节（SHA-256）完全一致**，证明无任何未初始化显存读取。 |
| **`fallback=0` / `0 NaN` / `0 OOM` / `mbox timeout = 0`** | 零算子回退 CPU / 零数值 NaN / 零内存溢出 / 零固件通信邮箱超时。 |

### 0.4 常见模型架构缩写速查

- **`GDN`**：Gated DeltaNet 线性注意力层；**`FA`**：Full Attention 全注意力层；**`SWA`**：Sliding Window Attention 滑动窗口注意力；**`NoPE`**：无位置编码注意力层；**`GQA`**：Grouped-Query Attention。
- **`MoE` / `E256/k8`**：Mixture-of-Experts 稀疏混合专家架构（如总计 256 个专家，每个 token 激活 Top-8）。
- **`HC` / `QSA` / `PLE` / `GDP` / `MXFP4`**：Hyper-Connections / Query-Key-Value 共享注意力 / Per-Layer Embeddings 逐层嵌入表（支持 0-ION Host 查表省显存）/ Gated DeltaProduct 多步 Householder 线性注意力 / Microscaling FP4（原生 4-bit 浮点专家量化，每 32 元素共享 1B E8M0 指数，CV84X6 上以紧凑 4-bit 路径运行并支持 `TPU heap 0 + VPP heap 1` 双堆联合 ION）。
- **`MTP`**：Multi-Token Prediction 投机解码辅助头；**`ViT`**：Vision Transformer 视觉编码器；**`TDNN` / `FCM` / `StatsPool`**：声纹时延神经网络 / 特征上下文模块 / 统计池化；**`T2I` / `T2VA`**：文生图 / 文生音视频。

---

## 1. 总体模型总览（共 37 款已实测模型）

> 点击「模型」列即可跳转至对应模型的独立专项小节（含各条件下的正式性能与精度记录）。

| # | 模型（点击跳转专项） | 所属大类 | 前端 | 架构与核心参数 | 已测权重文件与大小 | 开源社区源链接 | 已测条件 |
|---:|---|---|---|---|---|---|---|
| 1 | [**Qwen3.5-4B**](#model-qwen35-4b) | LLM (Hybrid) | `llama.cpp` | `qwen35` · 32L (24×GDN+8×FA) · 4B | `Qwen3.5-4B-Q4_K_M.gguf` (`2.55 GiB`) + `mmproj-BF16` | [HF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) | SoC / PCIe EP / 双芯 C2C / ViT / 切核 |
| 2 | [**Qwen3.5-9B**](#model-qwen35-9b) | LLM (Hybrid) | `llama.cpp` | `qwen35` · 32L (24×GDN+8×FA) · 9B | `Qwen3.5-9B-Q4_K_M.gguf` (`5.29 GiB`) + `mmproj-BF16` | [HF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF) | SoC / ViT |
| 3 | [**Qwen3.8-27B**](#model-qwen38-27b) | LLM (Dense Hybrid) | `llama.cpp` | `qwen35` · 64L (48×GDN+16×FA) · 27B | `Qwen3.8-27B-UD-Q4_K_M.gguf` (`15.43 GiB`) | [HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | SoC / PCIe EP / 双芯 PP=2 / 双芯 TP=2 (C2C) |
| 4 | [**Qwen3.6-35B-A3B**](#model-qwen36-35b-a3b) | LLM (Sparse MoE) | `llama.cpp` | `qwen35moe` · 40L (30×GDN+10×FA) · E256/k8 · 35B/A3B | `UD-Q4_K_S` (`19.46 GiB`) / `UD-Q4_K_M` (`20.61 GiB`) + `mmproj-BF16` | [HF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) | SoC / PCIe EP / 双芯 PP=2 / 双芯 TP=2 (C2C) / ViT |
| 5 | [**Qwen4-35B-A3B**](#model-qwen4-35b-a3b) | LLM (Sparse MoE) | `llama.cpp` | `qwen4exp` · 40L (HC+QSA+Host PLE+30×GDN+10×FA) · 35B/A3B | `Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}.gguf` (`32.77 GiB`) | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) | SoC / 双芯 TP=2 (C2C) |
| 6 | [**MiniCPM5-1B**](#model-minicpm5-1b) | LLM (Dense) | `llama.cpp` | Dense + 独立 `attn_gate` · 1B | `MiniCPM5-1B-Q4_K_M.gguf` (`656.2 MiB`, 官方转制) | [HF](https://huggingface.co/openbmb/MiniCPM5-1B) | SoC |
| 7 | [**MiniCPM5-2B**](#model-minicpm5-2b) | LLM (Dense) | `llama.cpp` | Dense + 独立 `attn_gate` · 2B | `MiniCPM5-2B-Q4_K_M.gguf` (`1.45 GiB`, 官方转制) | [HF](https://huggingface.co/openbmb/MiniCPM5-2B) | SoC |
| 8 | [**MiniCPM5-15B-A2.5B**](#model-minicpm5-15b-a25b) | LLM (Dense+MoE) | `llama.cpp` | Dense+Sparse MoE 混排 (`E160/k16`) + `attn_gate` · 15B/A2.5B | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.49 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | SoC / 切核 |
| 9 | [**OLMoE-1B-7B**](#model-olmoe-1b-7b) | LLM (Sparse MoE) | `llama.cpp` | `olmoe` · 16×FA + MoE (`E64/k8`) · 7B/A1B | `olmoe-1b-7b-0924-instruct-q4_k_m.gguf` (`3.92 GiB`) | [HF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) | SoC |
| 10 | [**LFM2-1.2B**](#model-lfm2-12b) | LLM (ShortConv) | `llama.cpp` | 16L (10×Gated `shortconv` + 6×GQA) · 1.2B | `LFM2-1.2B-Q4_K_M.gguf` (`697.0 MiB`) | [HF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF) | SoC / 切核 |
| 11 | [**Llama-3.2-3B-Instruct**](#model-llama-32-3b) | LLM (Dense) | `llama.cpp` | `llama` · Normal RoPE + `rope_freqs` · 3B | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (`1.87 GiB`) | [HF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) | SoC |
| 12 | [**Qwen2.5-3B-Instruct**](#model-qwen25-3b) | LLM (Dense) | `llama.cpp` | `qwen2` · QKV F32 Bias + `n_kv_heads=2` · 3B | `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (`1.95 GiB`) | [HF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) | SoC |
| 13 | [**Qwen3-0.6B**](#model-qwen3-06b) | LLM (Dense) | `llama.cpp` | `qwen3` · NEOX RoPE + QK-Norm · 0.6B | `Qwen3-0.6B-Q4_K_M.gguf` (`373 MiB`) | [HF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | SoC |
| 14 | [**Qwen3-8B**](#model-qwen3-8b) | LLM (Dense) | `llama.cpp` | `qwen3` · 36L · NEOX RoPE + QK-Norm · 8.19B | `Qwen3-8B-Q4_K_M.gguf` (`4.68 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-8B-GGUF) | SoC / 切核 |
| 15 | [**Muse-Glimmer-1.5-30B**](#model-muse-glimmer-15-30b) | LLM (Dense Hybrid) | `llama.cpp` | 52L · 3:1 SWA+NoPE + 4-Norm + `attn_gate` + `softcap=20` · 27.85B | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (`14.61 GiB`) | [HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Muse-Glimmer-1.5-30B-GGUF) | SoC / 双芯 PP=2 / 双芯 TP=2 (C2C) / 切核 |
| 16 | [**NemoChonk-Nano-95B-A7B-Preview**](#model-nemochonk-nano-95b-a7b) | LLM (Sparse MoE) | `llama.cpp` (PR #35028+) | 40L · Linear-HC + 32×GDP + 8×NoPE MQA/Indexer + Latent MoE (`E512/k10`, `MXFP4`, `RELU_SQR`) · 95.2B/A6.7B | `UD-Q4_K_XL-0000{1,2}.gguf` (`49.72 GiB`) | [HF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | SoC (64GB TPU+VPP 双堆 ION) |
| 17 | [**MiniCPM-V-4.7-35B-A3B**](#model-minicpm-v-47-35b-a3b) | VLM (MoE) | `llama.cpp` | `qwen35moe` · 40L (`E256/k8`) · 35B/A3B | `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` (`19.71 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf) | SoC |
| 18 | [**MiniCPM-V-4.7-1B**](#model-minicpm-v-47-1b) | VLM (Hybrid) | `llama.cpp` | GDN+FA + 非对齐 `vocab=248094` + ViT/Resampler · 1B | `MiniCPM-V-4_7-1B-Q4_K_M.gguf` (`640.9 MiB`) + `mmproj-model-f16` (`1.03 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) | SoC / ViT / 切核 |
| 19 | [**Gemma-4-E2B-it**](#model-gemma4-e2b) | Omni (V+A+T) | `llama.cpp` | `gemma4` · GEGLU + 4-Norm + 0-ION PLE + SWA/Full KV + Vision/Audio + MTP · E2B | `Q4_0` (`2.65 GiB`) / `Q8_0` (`4.63 GiB`) / `Q4_K_M` (`2.89 GiB`) + `mmproj` + `mtp` | [HF: ggml-org](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) | SoC / 多模态 / MTP / 切核 |
| 20 | [**Gemma-4-E4B-it**](#model-gemma4-e4b) | Omni (V+A+T) | `llama.cpp` | `gemma4` · 同上全模态架构 + Assistant MTP · E4B | `Q4_0` (`4.28 GiB`) / `Q8_0` (`7.48 GiB`) / `Q4_K_M` (`4.64 GiB`) + `mmproj` + `mtp` | [HF: ggml-org](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) | SoC / 多模态 / MTP |
| 21 | [**Qwen3-Embedding-0.6B**](#model-qwen3-embedding-06b) | Embedding (Causal) | `llama.cpp` | Causal Transformer + `LAST` 池化 · 0.6B | `Qwen3-Embedding-0.6B-Q8_0.gguf` (`610 MiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | SoC |
| 22 | [**Qwen3-Reranker-0.6B**](#model-qwen3-reranker-06b) | Reranker (Causal) | `llama.cpp` | Causal Transformer + `RANK` 打分 · 0.6B | `Q8_0` (`610 MiB`) / `BF16` (`1.12 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | SoC |
| 23 | [**WeMM-Embedding-Omni-0.9B**](#model-wemm-embedding-omni-09b) | Embedding (Omni) | `llama.cpp` | 图文多模态向量 (`LAST` + 4 核 ViT) · 0.9B | `language-Q8_0.gguf` (`1.18 GiB`) + `mmproj.gguf` (`195 MiB`) | [HF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF) | SoC / 图文多模态 |
| 24 | [**BGE-M3**](#model-bge-m3) | Embedding (Bidir) | `llama.cpp` | 24L 双向 BERT Post-Norm · 1024d · `CLS` · 568M | `bge-m3-q8_0.gguf` (`605.2 MiB`) | [HF](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF) | SoC / 切核 |
| 25 | [**Nomic-Embed-Text-v1.5**](#model-nomic-embed-v15) | Embedding (Bidir) | `llama.cpp` | 12L 双向 Nomic-BERT (RoPE+SwiGLU) · 768d · `MEAN` · 137M | `nomic-embed-text-v1.5.Q8_0.gguf` (`139.4 MiB`) | [HF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | SoC / 切核 |
| 26 | [**Whisper-Tiny**](#model-whisper-tiny) | ASR (Speech) | `whisper.cpp` | 4L Enc + 4L Dec · 384d · 80-mel · 39M | `ggml-tiny.bin` (`74.1 MiB`) / `ggml-tiny-q8_0.bin` (`41.5 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC |
| 27 | [**Whisper-Base**](#model-whisper-base) | ASR (Speech) | `whisper.cpp` | 6L Enc + 6L Dec · 512d · 80-mel · 74M | `ggml-base.bin` (`141.1 MiB`) / `ggml-base-q8_0.bin` (`78.0 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC |
| 28 | [**Whisper-Large-v3-Turbo**](#model-whisper-large-v3-turbo) | ASR (Speech) | `whisper.cpp` | 32L Enc + 4L Dec · 1280d · 128-mel · 809M | `ggml-large-v3-turbo-q5_0.bin` (`547.4 MiB`) / `-q8_0.bin` (`833.7 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC / 切核 |
| 29 | [**Qwen3-ASR-1.7B**](#model-qwen3-asr-17b) | ASR (Audio-LLM) | `llama.cpp` | `qwen3a` 3×Conv2D + 24L Bidir Enc + 2L MLP + Qwen3-1.7B | `Qwen3-ASR-1.7B-Q8_0.gguf` (`2.00 GiB`) + `mmproj-Q8_0` (`339.2 MiB`) | [HF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) | SoC / 切核 |
| 30 | [**CAM++**](#model-campplus) | Speaker Verification | `llama.cpp` | `chatterbox_spkenc` FCM 2D-ResNet + TDNN + 3×CAMDenseTDNN + StatsPool · 192d · ~7M | `campplus_cn_common-F16.gguf` (`13.6 MiB`) / `mmproj-chatterbox-F16.gguf` (`568 MiB`) | [HF: FunASR](https://huggingface.co/funasr/campplus) · [HF: Chatterbox](https://huggingface.co/ggml-org/chatterbox-GGUF) | SoC / 切核 |
| 31 | [**Stable Diffusion 1.5**](#model-sd-15) | Diffusion (UNet T2I) | `stable-diffusion.cpp` | CLIP TE + 2D UNet + VAE · ~0.9B | `stable-diffusion-v1-5-pruned-emaonly-f16.gguf` (`1.99 GiB`) | [HF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF) | SoC / 切核 |
| 32 | [**Z-Image-Turbo**](#model-z-image-turbo) | Diffusion (DiT T2I) | `stable-diffusion.cpp` | 6B DiT + Qwen3-4B TE + Flux AE VAE | `z-image-turbo-Q4_K_M.gguf` (`3.59 GiB`) + `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`2.33 GiB`) + `ae.safetensors` (`319.8 MiB`) | [HF: DiT](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) · [HF: VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | SoC / 切核 |
| 33 | [**MiniMax-H3-Image**](#model-minimax-h3-image) | Diffusion (DiT T2I) | `stable-diffusion.cpp` | 50L DiT (`5376d/14336ffn`) + 50L Qwen3-VL-32B TE + 24L ViT VAE | `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` (`12.67 GiB`) + `qwen3vl_32b` (`16.97 GiB`) + `image_vae` (`1.1 GiB`) | [HF: DiT](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) · [HF: TE](https://huggingface.co/unsloth/MiniMax-H3-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | SoC (冷/热/32G模拟) / 切核 |
| 34 | [**MiniMax-H3 (T2VA)**](#model-minimax-h3-t2va) | Diffusion (Audio-Video) | `stable-diffusion.cpp` | 50L FL2VA DiT + 50L TE + 36L Video VAE + BigVGAN Audio VAE | `minimax_h3_fl2va_pruned-Q4_K.gguf` (`10.64 GiB`) + `qwen3vl_32b` (`16.97 GiB`) + `video_vae` (`4.9 GiB`) + `audio_vae` (`578 MiB`) | [HF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) | SoC (冷/热/32G模拟) / 切核 |
| 35 | [**BGE-Small-en-v1.5 (ONNX)**](#model-ort-bge-small) | ONNX Encoder | `onnxruntime-ggml` | 12L BERT · 623 fused nodes · `B=1, S=128` | `bge-small-en-v1.5.onnx` (`127 MB`) | [HF](https://huggingface.co/BAAI/bge-small-en-v1.5) | SoC (F16 / Q8_0) |
| 36 | [**Pocket-TTS-English (ONNX)**](#model-ort-pocket-tts) | ONNX Speech TTS | `onnxruntime-ggml` | 2064 nodes 流式 `seq=1` 语音合成 | `pocket-tts-english-fp32.onnx` (`434 MB`) | [GH](https://github.com/thewh1teagle/onnxruntime-ggml) | SoC (F16 / Q8_0) |
| 37 | [**Silero-VAD (ONNX)**](#model-ort-silero-vad) | ONNX VAD | `onnxruntime-ggml` | 含控制流 `If` 轻量语音活动检测 | `silero_vad.onnx` (`2.2 MB`) | [GH](https://github.com/snakers4/silero-vad) | SoC |

---

## 2. 大语言模型与稀疏 MoE（LLM — Dense / Hybrid / Sparse MoE）

> **本章测试条件口径**：`llama-bench` 中 `tg64/tg96/tg128` 除显式标注 `d=2048/4096/8192`（前置上下文深度）外，均在空历史起点（`d=0`）测得；`llama-batched-bench` 与 `llama-server` 均标注了「输入长度+输出长度」（如 `1K+128`、`256+32`）与并发路数 `B`。术语详见 [§0 术语、缩写与测试条件说明](#glossary)。

<a id="model-qwen35-4b"></a>
### 2.1 Qwen3.5-4B

- **规格与来源**：`qwen35`（24×GDN + 8×FA，4B），`Qwen3.5-4B-Q4_K_M.gguf`（`2.553 GiB` / `2,740,937,888 B`）+ `mmproj-BF16.gguf`；静态 / 峰值 ION（`-c 9728`）：`3.60 / 4.75 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-ub 512 -lm none`） | `pp512 2,272.90` / `pp2048 2,215.71` / `tg128 34.92 t/s` | `wiki.test.raw` 32c PPL `8.2593`（`Δ=0%`）；1024 MiB 投毒一致 | PR #73 |
| 2 | `llama-batched-bench` 合批（`256+32`, `-c 4096`） | `B=8`: `S_PP 1,906.94` / `S_TG 204.06 t/s` | `fallback=0`，`849/849` logits 逐字节一致 | PR #73 |
| 3 | `llama-server` 单路服务（`512 / 2K / 8K + 128`） | TTFT `0.267 / 0.994 / 4.145 s`；TPS `34.15 / 32.91 / 31.46 t/s` | 70 题客观集 `64/70 (91.4%)`（BF16 `66/70`） | PR #31 |
| 4 | `llama-batched-bench` 长文合批（`1K+128`, `B=1..8`） | `S_TG 34.61 / 65.56 / 118.31 / 197.89 t/s`；`B=8 S_PP 2,215.73` | `llama-server B=8` `117.39 t/s`，`8/8 EXACT_MATCH` | PR #35 |
| 5 | 精度基准（Colab T4 CUDA & 官方 BF16 对标） | 静态 / 峰值 ION `3.60 / 4.75 GiB` | PPL `13.1260` vs CUDA `13.0930` (`+0.25%`)；`cos512 0.99987`, `Top1 64/64` | PR #31 |

#### 条件 B：单芯 PCIe EP 4 核（`dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-lm none`） | `pp512 2,143.74` / `pp2048 2,098.11` / `tg128 34.07 t/s`（占 SoC `96%–98%`） | `ΔPPL = 0.0000`（`10.1094` vs `10.1094`）；1024 MiB 投毒一致 | PR #68/#69 |
| 2 | `llama-batched-bench` 合批（`256+32`, `B=1/2/4/8`） | `S_TG 30.66 / 56.44 / 102.93 / 179.42 t/s`（占 SoC `94.2%–96.2%`） | `fallback=0`，`dev 0` 零触碰 | PR #69 |
| 3 | `llama-server` 单卡服务（低内存主机 `2.6 GiB RAM`） | `31.24 t/s`（EP ION `3,213 MiB`，`VmHWM 709 MiB`） | `0 OOM`，`/health` 与对话全绿 | PR #68 |

#### 条件 C：双芯协同（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | Dual `PP=2`（`-ub 2048, C=256`） | `pp512 2,967.74` / **`pp2048 3,176.20`**（**`1.483×`** vs SoC）/ `tg128 33.59 t/s` | PPL `11.1140` vs SoC `11.1139` (**`0.0009%`**)；双卡投毒一致 | PR #69 |
| 2 | Dual `TP=2`（Host `C2C=0`，`llama-bench`） | `pp512 1,973.32` / `pp2048 1,953.21` / `tg128 27.50 t/s` (`0.77×`) | PPL `11.1228` (`0.080%`)；`ar_pct=12.0%`；双卡投毒一致 | PR #69/#84 |
| 3 | **Dual `TP=2` 硬件 C2C（`C2C=1`，单发射整图融合）** | **`pp512 3,201.84`** (`1.39×`) / **`pp2048 3,109.39`** (`1.39×`) / **`tg128 61.21 t/s`**（**`1.72×`** vs Single / **`2.23×`** vs `C2C=0`） | `ar_pct=0.0%`（单 Launch `15.13 ms`）；8c PPL `10.0978` vs `10.1094` (**`0.115%`**)；1024 MiB 双卡投毒一致 | PR #84 |
| 4 | **Dual `TP=2` 硬件 C2C 合批（`256+32`, `B=4/8`）** | `B=4`: `S_PP 837.49` / **`S_TG 173.05 t/s`**；`B=8`: `S_PP 809.52` / **`S_TG 276.53 t/s`**（`S=666.74 t/s`） | `ar_pct=0.0%`，`fallback=0` | PR #84 |
| 5 | 原生 `-sm layer` 与 Host 双芯合批参照 | `-sm layer`: `pp512 2,097.77` / `tg128 34.07 t/s`；Host `B=8` `PP=2 170.43` / `TP=2 135.61 t/s` | `fallback=0`，双卡投毒一致 | PR #69 |

#### 条件 D：多模态 ViT 与 `1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 4 核融合 ViT（`mmproj-BF16`） | `224²` 单图 `20.24 ms` / `B=4` `17.42 ms/图`（`1.16×`）；加载 RSS `651 MiB` | 5 档分辨率 vs 官方 BF16 `Cos 0.99971–0.99986` | PR #31 |
| 2 | `CV84X6_CORE_LIST` 动态绑核 | `1 / 2 / 4` 核 Decode：`15.61 / 27.74 / 34.80 t/s` | 与 1-core CV BModel 满载混跑 65s 0 死锁 0 错帧 | PR #31 |

---

<a id="model-qwen35-9b"></a>
### 2.2 Qwen3.5-9B

- **规格与来源**：`qwen35`（24×GDN + 8×FA，9B），`Qwen3.5-9B-Q4_K_M.gguf`（`5.290 GiB` / `5,680,522,464 B`）+ `mmproj-BF16.gguf`；静态 / 峰值 ION（`-c 9728`）：`6.05 / 7.46 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-server` 单路服务（`512 / 2K / 8K + 128`） | TTFT `0.411 / 1.552 / 6.399 s`；TPS `19.00 / 18.75 / 18.22 t/s` | 独立 Prefill 峰值 `1,370.7 / 1,321.8 / 1,261.5 t/s` | PR #31 |
| 2 | `llama-batched-bench` 合批（`1K+128`, `B=1/2/4/8`） | `S_TG 19.29 / 37.40 / 70.15 /` **`125.07 t/s`**；`B=8 S_PP 1,404.33` | 峰值 ION `7.11 GiB`，`fallback=0` | PR #35 |
| 3 | `llama-server` 并发 SSE（`-np 8 -cb`, `1K+128`） | `B=1/2/4/8`: `18.95 / 36.03 / 65.47 / 79.38 t/s`；启动 `7.16 s` | `8/8 EXACT_MATCH`，零串扰 | PR #35 |
| 4 | 精度与能力基准（Colab T4 CUDA & 官方 BF16） | — | PPL `10.8370` vs CUDA `10.8257` (`+0.10%`)；`cos512 0.99991`, vs BF16 `Top1 32/32`；70 题 **`66/70 (94.3%)`**（`==` BF16）；1024 MiB 投毒一致 | PR #31 |

#### 条件 B：多模态 ViT（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 4 核融合 ViT（`mmproj-BF16`） | `224²` 单图 `22.18 ms` / `B=4` `18.55 ms/图`（`1.20×`）；加载 RSS `887 MiB` | `B=4` vs 单图 0 差异 | PR #31 |

---

<a id="model-qwen38-27b"></a>
### 2.3 Qwen3.8-27B

- **规格与来源**：`qwen35`（64L Dense Hybrid：48×GDN + 16×FA，27B），`Qwen3.8-27B-UD-Q4_K_M.gguf`（`15.427 GiB` / `16,564,259,744 B`）；单卡静态 / 单流峰值 / 合批峰值 ION：`17.63 / 18.86 / 20.44 GiB`（双芯 `50/50` 对称分片）；来源：[HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-ub 512 -lm none`） | `pp512 440.38` / `pp2048 433.38` / `tg128 5.96 t/s`（有效带宽 `~112 GB/s` ≈ `82%` 物理上限） | `wiki.test.raw` 32c PPL `5.5751`（`Δ=0%`）；1024 MiB 投毒逐字节一致 | PR #73 |
| 2 | `llama-batched-bench` 合批（`256+32`, `-c 4096`） | `B=1/2/4/8` `S_PP`: `347.99 / 368.35 / 387.84 /` **`390.77 t/s`**；`S_TG`: `5.88 / 11.51 / 22.03 /` **`40.58 t/s`** | 合批峰值 ION **`20.44 GiB`**（`-2.71 GiB`）；`849/849` logits 逐字节一致 | PR #73 |
| 3 | 冷加载与热重开（驱逐页缓存 `mincore=0`） | 冷加载 **`58.58 s`** / 热重开 **`19.07 s`**（静态 ION `17.63 GiB`） | `IQ4_XS`/`IQ4_NL` 1,048,576 块逐字节一致 | PR #73 |
| 4 | 单芯 SoC 4 核参照（双芯同机 `dev 0` 口径） | `pp512 431.73` / `pp2048 426.03` / `tg128 6.01 t/s` | `wiki.test.raw` PPL `7.3119`（双芯对照基准）；1/2/4 核 `fallback=0` | PR #69 |

#### 条件 B：单芯 PCIe EP 4 核（`dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-lm none`） | `pp512 427.68` / `pp2048 422.45` / `tg128 5.83 t/s`（占 SoC `97%–99%`） | `fallback=0` | PR #69 |
| 2 | `llama-batched-bench` 合批（`256+32`, `B=1/2/4/8`） | `S_TG 5.57 / 10.85 / 20.70 / 38.14 t/s`（占 SoC `93.8%–94.4%`） | `fallback=0` | PR #69 |

#### 条件 C：双芯协同 `PP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `PP=2`（`-ub 2048, C=256`，`DirectMmapDma`） | `pp512 620.28` / **`pp2048 730.21`**（**`1.714×`** vs SoC）/ `tg128 5.86 t/s` | PPL `7.3116` vs SoC `7.3119` (**`0.004%`**)；双卡投毒一致 | PR #69 |
| 2 | `PP=2`（`FORCE_HOST_XFER=1`，模拟纯 `2× PCIe EP`） | **`pp2048 729.84`**（**`1.713×`**，相对直连仅 `-0.05%`）/ `tg128 5.86 t/s` | 拓扑无关通用路径验证通过 | PR #69 |
| 3 | 原生 `-sm layer`（`-dev CV84X6:0,CV84X6:1`） | `pp512 424.43` / `pp2048 418.78 t/s` | `fallback=0` | PR #69 |

#### 条件 D：双芯协同 `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `TP=2`（Host `C2C=0`, `DirectMmapDma`） | `pp512 566.35` / `pp2048 557.79` / `tg128 7.67 t/s`（`1.27×` vs SoC） | PPL `7.3042` (`0.105%`)；`ar_pct=7.6%`；双卡投毒一致；`VmHWM 1.18 GiB` | PR #69/#84 |
| 2 | `TP=2`（`FORCE_HOST_XFER=1`，模拟纯 `2× PCIe EP`） | `pp512 302.36` / `tg128 6.84 t/s`（`1.14×` vs SoC） | 拓扑无关通用路径验证通过 | PR #69 |
| 3 | `TP=2`（Host `C2C=0`）连续合批（`256+32`, `B=1/2/4/8`） | `S_TG 7.09 / 13.67 / 25.10 /` **`44.83 t/s`**（`1.10×–1.20×` vs SoC / `1.18×` vs EP） | `fallback=0` | PR #69 |
| 4 | **`TP=2` 硬件 C2C（`C2C=1`，单发射整图融合 + 长上下文）** | **`pp512 701.24`** (`1.59×`) / **`pp2048 685.94`** (`1.60×`) / **`tg128 11.26 t/s`**（**`1.86×`** vs Single `6.04`）；长上下文 `d=0/2048/4096/8192`: **`11.22 / 11.12 / 11.04 / 10.81 t/s`**（`-0.9% / -1.6% / -3.7%`） | `ar_pct=0.0%`；4c PPL `5.7816` vs `5.7800` (**`+0.028%`**)；1024 MiB 双卡投毒一致 | PR #84 / v1.2.0 |
| 5 | **`TP=2` 硬件 C2C 合批（`256+32`, `B=4/8`）** | `B=4`: `S_PP 202.74` / **`S_TG 36.97`** / `S 135.32 t/s`；**`B=8`**: `S_PP 115.59` / **`S_TG 65.63 t/s`** / `S 106.57 t/s`（`1.78×` vs `B=4`，`5.85×` vs 单流） | `ar_pct=0.0%`，`fallback=0`，`dmesg mbox timeout = 0`（分层 Prefill 发射根治 `B=8` 超时） | v1.2.0 (PR #86) |

---

<a id="model-qwen36-35b-a3b"></a>
### 2.4 Qwen3.6-35B-A3B

- **规格与来源**：`qwen35moe`（30×GDN + 10×FA，E256/k8，35B/A3B）；
  - `UD-Q4_K_S`：`Qwen3.6-35B-A3B-UD-Q4_K_S.gguf`（`19.458 GiB`，静态/峰值 ION `21.68 / 22.47 GiB`）；
  - `UD-Q4_K_M`：`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`（`20.614 GiB`，静态/峰值 ION `22.84 / 23.64 GiB`）；
  - 均支持 `mmproj-BF16.gguf`；来源：[HF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `UD-Q4_K_S` `llama-server` 单路（`512 / 2K / 8K + 128`） | TTFT `0.475 / 1.725 / 7.077 s`；TPS `35.96 / 34.79 / 33.27 t/s` | PPL `7.9862` vs CUDA `8.0449` (`-0.73%`)；`cos512 0.99945`, vs AutoRound `Top1 32/32` | PR #31 |
| 2 | `UD-Q4_K_S` `llama-batched-bench`（`1K+128`, `B=1/2/4/8`） | `S_TG 36.40 / 53.57 / 70.16 /` **`96.24 t/s`**；`B=8 S_PP 1,266.70` | 峰值 ION `22.47 GiB`；`llama-server B=8` `63.76 t/s`，同批零串扰 | PR #35 |
| 3 | `UD-Q4_K_M` `llama-server` 单路（`512 / 2K / 8K + 128`） | TTFT `0.514 / 1.807 / 7.354 s`；TPS `35.13 / 34.08 / 32.60 t/s` | PPL `8.0200` vs CUDA `8.0240` (`-0.05%`)；70 题 **`68/70 (97.1%)`**；1024 MiB 投毒一致 | PR #31 |
| 4 | `UD-Q4_K_M` `llama-batched-bench`（`1K+128`, `B=1/2/4/8`） | `S_TG 35.48 / 51.84 / 67.32 /` **`93.58 t/s`**；`B=8 S_PP 1,224.09` | 峰值 ION `23.64 GiB`；`llama-server B=8` `71.39 t/s`，同批零串扰 | PR #35 |
| 5 | **`UD-Q4_K_S` 单芯 Prefill & 2K Decode 深度优化**（`-fa 1 -lm none`，1-pass 16-lane GDN + 512 宽 tile） | `-ub 512`：`pp512 1,280.65`（热态 `1,370.32`）/ `pp2048 1,306.52`；`-ub 2048`：**`pp2048 1,741.70`** / **`pp4096 1,687.99`** / **`pp8192 1,610.80 t/s`**；**`tg128@d=0 38.09`** / **`tg128@d=2048 37.92 t/s`** | `wiki.test.raw` 8c PPL `6.2600`（`ΔPPL=0.000%`）；1024 MiB 投毒 5 组 SHA-256 逐字节一致，`fallback=0` | PR #93 |

#### 条件 B：单芯 PCIe EP 4 核（`UD-Q4_K_S`, `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-lm none`） | `pp512 1,228.47` / `pp2048 1,202.37` / `tg128 35.96 t/s`（占 EP 硅片上限 `96.6%`） | `ΔPPL = 0.0000`（`6.2527` vs `6.2527`）；1024 MiB 投毒一致 | PR #68/#69 |
| 2 | `llama-server` 单卡服务（低内存主机 `2.6 GiB RAM`） | `31.65 t/s`（EP ION `21,777 MiB`，`VmHWM 769 MiB`） | `0 OOM`，`dev 0` 零触碰 | PR #68 |

#### 条件 C：双芯协同（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | Dual `PP=2`（`UD-Q4_K_S`, `-ub 2048, C=512`, `DirectMmapDma`） | `pp512 1,214.38` / **`pp2048 1,805.61`**（**`1.40×`** vs SoC / **`1.50×`** vs EP）/ `tg128 34.98 t/s` | PPL `7.1095` vs SoC `7.1047` (`0.068%`)；双卡投毒一致 | PR #69 |
| 2 | Dual `PP=2`（`UD-Q4_K_S`, `FORCE_HOST_XFER=1`, 纯 `2× EP` 模拟） | **`pp2048 1,805.71`**（相对直连 **`+0.00%`**）/ `tg128 34.90 t/s` | 拓扑无关通用路径验证通过 | PR #69 |
| 3 | Dual `TP=2`（Host `C2C=0`, `UD-Q4_K_S` / `UD-Q4_K_M`） | `Q4_K_S`: `pp512 784.82` / `tg128 23.26 t/s`；`Q4_K_M`: `pp512 680.19` / `tg64 23.17 t/s` | PPL `7.1018` (`0.041%`)；`ar_pct=11.7%`；双卡投毒一致 | PR #69/#84 |
| 4 | **Dual `TP=2` 硬件 C2C（`UD-Q4_K_M`, `C2C=1`）** | `pp512 709.14` / **`tg64 56.29 t/s`**（**`2.43×`** vs `C2C=0` `23.17 t/s`） | `ar_pct=0.0%`（`dec=18.96 ms`）；Greedy 32 tok vs `C2C=0` **EXACT_MATCH** | PR #84 |
| 5 | **Dual `TP=2` 硬件 C2C 融合 Prefill & 2K Decode**（`UD-Q4_K_S`, `C2C=1`, 512 KiB×2 乒乓 C2C AR + 3-Wave Shared-JIT） | `-ub 512`：`pp2048 1,552.78`（`2.10×`）；`-ub 2048`：**`pp2048 2,113.93`**（`2.86×`，达物理上限 `92.7%`）/ **`pp4096 2,027.09`** / **`pp8192 1,987.12 t/s`**；**`tg128@d=0 64.14`** / **`tg128@d=2048 64.42 t/s`**（稳态 `~66.3`）；**`B=8 S_TG 111.91 t/s`** | 8c PPL `6.2706`（`+0.185%`）/ 16c `7.1243`（`+0.119%`）；1024 MiB 双卡投毒 5 组逐字节一致，`fallback=0` | PR #93 |

#### 条件 D：多模态 ViT（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 4 核融合 ViT（`mmproj-BF16`） | `224²` 单图 `21.93 ms` / `B=4` `18.55 ms/图`（`1.18×`）；加载 RSS `869 MiB` | `B=4` vs 单图 0 差异 | PR #31 |

---

<a id="model-qwen4-35b-a3b"></a>
### 2.5 Qwen4-35B-A3B

- **规格与来源**：`qwen4exp`（40L：HC + QSA + 0-ION Host PLE + 30×GDN + 10×FA，35B/A3B），`Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`（`32.768 GiB`，PLE 占 0 B NPU ION）；静态 / 峰值 ION（`-c 10240`）：`24.58 / 26.12 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-server` 单路服务（`512 / 1K / 2K / 8K + 128`） | TTFT `0.721 / 1.110 / 2.434 / 9.520 s`；TPS `28.90 / 26.69 / 25.84 / 25.35 t/s` | 独立 Prefill `989.1 / 951.1 / 783.9 t/s` (`512/2K/8K`) | PR #45 |
| 2 | `llama-batched-bench` 合批（`1K+128`, `-c 10240`） | `B=1/2/4/8` `S_TG`: `28.45 /` **`40.13 / 53.71 / 66.18 t/s`**；`B=8 S_PP 940.78` | 峰值 ION `26.12 GiB`，Launch 压降 `8.08×` | PR #45 |
| 3 | `llama-server` 并发 SSE（`-np 8 -cb`, `1K+128`） | 启动 `20.46 s`；`B=1/2/4/8`: `26.69 / 40.13 / 53.95 / 47.01 t/s` | `8/8 EXACT_MATCH`，零串扰 | PR #45 |
| 4 | 精度与客观能力基准（Colab T4 CUDA 对标） | 连续 5 次 1K/8K 100% SHA-256 一致 | PPL `6.9164` vs CUDA `6.9327` (`-0.24%`)；70 题 **`68/70 (97.1%)`**；1024 MiB 投毒一致 | PR #45 |
| 5 | **`llama-bench` 单芯 Prefill & 2K Decode**（`-fa 1 -lm mmap`，HC `lane_major` + 精确因果后缀对角掩码 + 32 GiB 多堆紧边距） | `-ub 512`：`pp512 889.68` / `pp2048 876.04`；`-ub 2048`：**`pp2048 1,091.24 t/s`**（`+34.9%`，插件纯 `exec ≈ 1,306 t/s`）/ `pp4096 719.50` / `pp512@d=2048 630.66`（稳态 `~842`）；**`tg128@d=0 28.77`** / **`tg128@d=2048 24.85 t/s`** | 8c PPL `7.0914`（`ΔPPL=0.0000%`）；1024 MiB 投毒逐字节一致，`fallback=0` | PR #93 |

#### 条件 B：双芯协同 `TP=2` 硬件 C2C（SoC `dev 0` + PCIe EP `dev 1`，HC+QSA+PLE `C2C=1` 1-Launch 融合，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **`TP=2` 硬件 C2C 融合 Prefill & Decode**（`C2C=1`，乒乓 C2C AR + `direct_archive` + 单组 `join_scores`） | `-ub 512`：`pp512 940.87` / `pp2048 864.61`（稳态 `~945`，`2.16×–2.31×`）；`-ub 2048`：**`pp2048 1,261.11`**（`2.57×` vs 基线 / `3.23×` vs PR #90，达物理上限 `91.4%`）/ `pp4096 1,003.17`（稳态 `~1,150`）/ `pp8192 928.34`（稳态 `~1,055`）；**`tg128@d=0 43.12`** / **`tg128@d=2048 36.07 t/s`**（`+6.6%`） | 8c PPL `7.0662`（`+0.103%`）；`d>=2K` Sparse QSA 双卡 1024 MiB 投毒逐字节一致，`fallback=0` | PR #93 |
| 2 | **`TP=2` 硬件 C2C 连续合批（`B=4 / B=8`）** | **`B=4 S_TG 72.62`**（`1.23×` vs 单芯）/ **`B=8 S_TG 91.92 t/s`**（`1.24×` vs 单芯） | `fallback=0`，`0 OOM` | PR #90 |
| 3 | **`TP=2` 硬件 C2C 长上下文 Sparse QSA Prefill**（`-ub 2048`, `d=2048`, 零拷贝 `rope_mask_ion`） | `pp512@d=2048 640.48`（稳态 `~882 t/s`） / `pp2048@d=2048 768.86`（稳态 `~1,131 t/s`） | `fallback=0`，`0 mbox timeout` | PR #93 |

---

<a id="model-minicpm5-1b"></a>
### 2.6 MiniCPM5-1B

- **规格与来源**：Dense + 独立 `attn_gate`（1B），`MiniCPM5-1B-Q4_K_M.gguf`（`656.2 MiB`，自官方开源权重按标准流程转制）；NPU 权重 ION `594.1 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-1B)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | 冷加载 `1.20 s`；`pp64/512/2048`: `5,932.4 / 5,939.1 / 5,332.6 t/s`；**`tg128 156.18 t/s`** | `wiki.test.raw` 64c PPL `29.9630` vs CPU `30.1020` (`-0.46%`)；`Cos 0.999448` / `62/64` | PR #40 |
| 2 | `llama-batched-bench` 合批（`1K+128`） | `B=1/2/4/8` `S_TG`: `146.69 / 279.51 / 489.44 /` **`785.04 t/s`** | 1024 MiB 投毒 `64/64 PASS`，`fallback=0` | PR #40 |

---

<a id="model-minicpm5-2b"></a>
### 2.7 MiniCPM5-2B

- **规格与来源**：Dense + 独立 `attn_gate`（2B），`MiniCPM5-2B-Q4_K_M.gguf`（`1.454 GiB`，自官方开源权重按标准流程转制）；NPU 权重 ION `1,470.7 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-2B)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | 冷加载 `1.95 s`；`pp64/512/2048`: `2,413.9 / 2,836.9 / 2,595.8 t/s`；**`tg128 64.55 t/s`** | `wiki.test.raw` 16c PPL `16.5795` vs CPU `16.6102` (`-0.19%`)；`Cos 0.999168` / `62/64` | PR #40 |
| 2 | `llama-batched-bench` 合批（`1K+128`） | `B=1/2/4/8` `S_TG`: `61.41 / 118.98 / 217.32 /` **`368.24 t/s`** | 1024 MiB 投毒 `64/64 PASS`，`fallback=0` | PR #40 |

---

<a id="model-minicpm5-15b-a25b"></a>
### 2.8 MiniCPM5-15B-A2.5B

- **规格与来源**：Dense + Sparse MoE 混排（`E=160, k=16`）+ 独立 `attn_gate`（15B/A2.5B），`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（`8.490 GiB`）；NPU 权重 ION `9,404.6 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | 冷加载 `6.95 s`；`pp64/512/2048`: `566.8 / 1,661.0 / 1,568.6 t/s`；**`tg128 58.85 t/s`** | `wiki.test.raw` 32c PPL `8.5827` vs CPU `8.6411` (`-0.68%`)；`Cos 0.994251` / `61/64` | PR #40 |
| 2 | `llama-batched-bench` 合批（`1K+128`） | `B=1/2/4/8` `S_TG`: `56.75 / 72.34 / 83.87 /` **`135.39 t/s`** | 1024 MiB 投毒 `64/64 PASS`，`fallback=0` | PR #40 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核 | `1 / 2 / 4` 核 Decode：`25.06 / 39.15 / 52.72 t/s` | 全核宽 `fallback=0` | PR #40 |

---

<a id="model-olmoe-1b-7b"></a>
### 2.9 OLMoE-1B-7B-0924-Instruct

- **规格与来源**：`olmoe`（16×FA + MoE `E64/k8`，7B/A1B），`olmoe-1b-7b-0924-instruct-q4_k_m.gguf`（`3.924 GiB` / `4,213,512,672 B`）；峰值 ION `5.94 GiB`；来源：[HF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | `pp2K 3,465.5` / `tg96 117.24 t/s` | PPL `11.4048` vs CUDA `11.4273` (`-0.20%`)；`Top1 57/64`；1024 MiB 投毒一致 | PR #31 |
| 2 | `llama-batched-bench` 合批（`1K+128`, `B=1/2/4/8`） | `S_TG 97.66 / 111.98 / 122.33 /` **`176.96 t/s`**；`B=8 S_PP 3,335.10` | 峰值 ION `5.94 GiB`，`fallback=0` | PR #35 |
| 3 | `llama-server` 并发 SSE（`-np 8 -cb`, `1K+128`） | 启动 `4.09 s`；`B=1/2/4/8`: `93.16 / 108.78 / 102.29 / 107.80 t/s` | `8/8 EXACT_MATCH`，零串扰 | PR #35 |

---

<a id="model-lfm2-12b"></a>
### 2.10 LFM2-1.2B

- **规格与来源**：16L 混合门控短卷积（10×Gated `shortconv` + 6×GQA `head_dim=64`，1.2B），`LFM2-1.2B-Q4_K_M.gguf`（`697.0 MiB` / `730,893,248 B`）；来源：[HF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-fa 1 -p 512 -n 128`） | **`pp512 6,610.18 t/s`**（`196.1×` vs CPU）/ **`tg128 120.16 t/s`**（`13.4×` vs CPU） | `wiki.test.raw` 8c PPL `15.4573` vs CPU `15.5313` (`0.476%`)；1024 MiB 投毒一致 | PR #52 |
| 2 | `llama-batched-bench` 合批（`128+32`, `B=4`） | `S_PP 3,924.30` / `S_TG 119.78 t/s` | `fallback=0`，多流 Tag 偏移复用 | PR #52 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核 | `1 / 2 / 4` 核：`pp512 2,494.36 / 4,433.71 / 6,610.18`；`tg128 58.04 / 96.96 / 120.16 t/s` | 1/2/4 核贪心逐位一致，`fallback=0` | PR #52 |

---

<a id="model-llama-32-3b"></a>
### 2.11 Llama-3.2-3B-Instruct

- **规格与来源**：`llama`（Normal RoPE + `rope_freqs`，3B），`Llama-3.2-3B-Instruct-Q4_K_M.gguf`（`1.87 GiB`）；来源：[HF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流与 `B=8` 合批 | `pp2K 2,269.1` / `tg96 47.87` / `B=8 309.36 t/s` | PPL `27.0108` vs CUDA `27.0376` (`-0.10%`)；`Top1 63/64`；1024 MiB 投毒一致 | PR #31 |

---

<a id="model-qwen25-3b"></a>
### 2.12 Qwen2.5-3B-Instruct

- **规格与来源**：`qwen2`（QKV F32 Bias + `n_kv_heads=2`，3B），`Qwen2.5-3B-Instruct-Q4_K_M.gguf`（`1.95 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流与 `B=8` 合批 | `pp2K 2,211.7` / `tg96 47.85` / `B=8 320.28 t/s` | PPL `18.2005` vs CUDA `18.1882` (`+0.07%`)；`Top1 64/64`；1024 MiB 投毒一致 | PR #31 |

---

<a id="model-qwen3-06b"></a>
### 2.13 Qwen3-0.6B

- **规格与来源**：`qwen3`（NEOX RoPE + QK-Norm，40K 上下文，0.6B），`Qwen3-0.6B-Q4_K_M.gguf`（`373 MiB`）；来源：[HF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | `pp512 7,372.8` / `tg128 161.05 t/s` | `fallback=0`，1024 MiB 投毒一致 | PR #31 |

---

<a id="model-qwen3-8b"></a>
### 2.14 Qwen3-8B

- **规格与来源**：`qwen3`（36L Dense，NEOX RoPE + QK-Norm，`hidden=4096, n_head=32, n_kv=8, head_dim=128, n_ff=12288, vocab=151936`，8.19B），`Qwen3-8B-Q4_K_M.gguf`（`4.682 GiB` / `5,027,783,488 B`）；静态 / 峰值 ION（`-c 4096`）：`5.670 / 5.692 GiB`（`llama-bench` 峰值 `5.402 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-8B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`-fa 1 -ub 512 -p 512,2048 -n 128`） | **`pp512 1,320.40`** / **`pp2048 1,239.32`** / **`tg128 21.13 t/s`**（有效带宽 `~108.4 GB/s` ≈ `79.4%` 峰宽）；冷/热加载 `19.67 / 4.06 s` | `fallback=0`、`splits=1`；峰值 ION `5.402 GiB` | main (`5d09a54`) |
| 2 | `llama-batched-bench` 合批（`256+32`, `-c 4096`） | `B=1/2/4/8` `S_TG`: `20.26 / 39.57 / 74.41 /` **`136.53 t/s`**（`S_ALL 634.16`） | 峰值 ION `6.004 GiB`，`fallback=0` | main (`5d09a54`) |
| 3 | `llama-batched-bench` 长文合批（`1K+128`, `-c 10240`） | `B=1/2/4/8` `S_TG`: `19.60 / 36.60 / 65.11 /` **`121.54 t/s`**；`B=8 S_PP 1,339.74` | `llama-server -np 8 -cb` 聚合解码 **`122.68 t/s`**（总 `142.80 t/s`），**`8/8 EXACT_MATCH`**（`1024/1024` tokens 零串扰） | main (`5d09a54`) |
| 4 | 精度与确定性门禁（`wiki.test.raw` + 投毒） | PPL Prefill 相对 8 核 ARM CPU 提速 **`~197×`** | 全量 584c PPL **`10.4792`**；同机配对 16c `11.8776` vs CPU `11.8951` (**`\|ΔPPL\|=0.147%`**)；中文贪心 `64/64` 逐字节一致；1024 MiB 投毒逐字节一致 | main (`5d09a54`) |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核（`pp512 / tg128`） | `1 / 2 / 4` 核 `pp512`: `428.32 / 799.85 (1.87×) / 1,315.70 t/s (3.07×)`；`tg128`: `9.70 / 17.20 (1.77×) / 21.10 t/s (2.18×)` | 全核宽 `fallback=0`，峰值 ION `5.188 GiB` | main (`5d09a54`) |

---

<a id="model-muse-glimmer-15-30b"></a>
### 2.15 Muse-Glimmer-1.5-30B

- **规格与来源**：52L Dense Hybrid（`hidden=6656, n_ff=19968, n_head=32, n_kv=2, head_dim=128, vocab=202048`，27.85B）：3:1 SWA(`2048`, RoPE) + Full Attention NoPE + 无权重 `embd_norm` + 4-Norm（`pre=1e-5, post=1e-8`）+ 独立 `attn_gate_w` + `logit_scale=0.19611613` + `final_logit_softcapping=20.0`；`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`（`14.61 GiB` / `15,686,273,120 B`）；单芯权重 / 峰值 ION：`15.44 / 16.40 GiB`，双芯 `TP=2` 每卡权重 **`7.72 GiB`**（`16`-对齐词表列切分 `101,024/rank`）；来源：[HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Muse-Glimmer-1.5-30B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 32GB EVB `llama-bench`（`-fa 1 -p 512 -n 64 -r 3`） | **`pp512 350.02`** / **`tg64 7.10 t/s`**（vs 8 核 ARM CPU `0.49 t/s` = **`14.5×`**，Prefill **`~240×`**）；冷加载 `98.72 s` | `fallback=0`（65/65 全图融合）；8c PPL `7.6013` vs CPU `7.6071` (**`-0.076%`**)；1024 MiB 投毒逐字节一致 | PR #82 |
| 2 | 双芯板单芯 `dev 0` 对照（`-p 512,2048 -n 64 -lm none`） | **`pp512 475.67`** / **`pp2048 451.28`** / **`tg64 7.16 t/s`** | `wiki.test.raw` 4c PPL `6.2136`（双芯对照基准），`fallback=0` | PR #84 |

#### 条件 B：双芯协同 `PP=2` & `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | Dual `PP=2`（26+26 层，`-p 512,2048 -n 64 -lm none`） | **`pp512 710.31`** (`1.49×`) / **`pp2048 664.16`** (`1.47×`) / `tg64 6.96 t/s` (`0.97×`) | Greedy 64 tok vs Single `dev 0` **EXACT_MATCH**，`fallback=0` | PR #84 |
| 2 | Dual `TP=2`（Host `C2C=0`，`-p 512,2048 -n 64 -lm none`） | `pp512 350.99` (`0.74×`) / `pp2048 340.26` (`0.75×`) / `tg64 9.10 t/s` (`1.27×`) | `ar_pct=7.8%`（`dec=109.7 ms`），`fallback=0` | PR #84 |
| 3 | **Dual `TP=2` 硬件 C2C（`C2C=1`，单发射整图融合）** | **`pp512 718.11`** (`1.51×` / `2.05×` vs `C2C=0`) / **`pp2048 679.14`** (`1.50×`) / **`tg64 13.30 t/s`**（**`1.86×`** vs Single / **`1.46×`** vs `C2C=0`） | `ar_pct=0.0%`（`dec=74.8 ms`，`7,906.3 MiB/卡`）；4c PPL `6.2185` vs `6.2136` (**`+0.079%`**)；Greedy **EXACT_MATCH**；1024 MiB 双卡投毒一致 | PR #84 |
| 4 | **Dual `TP=2` 硬件 C2C 长上下文 Decode（`d=0/2048/4096`, `tg64`）** | `d=0` **`13.29`** → `d=2048` **`12.81`** (`-3.6%`) → `d=4096` **`12.71 t/s`** (`-4.4%`)；同步复测 `pp512 716.88 / pp2048 676.97 / tg64 13.28 t/s` | `ar_pct=0.0%`，`fallback=0`，`dmesg mbox timeout = 0`（4-Norm 分段路径零回退） | v1.2.0 (PR #86) |

#### 条件 C：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核（`-n 16 --temp 0`） | `1 / 2 / 4` 核 Decode：`3.10 / 5.61 / 7.06 t/s` | 1/2/4 核均 `fallback=0`，前 16 token 输出 SHA-256 **跨核数逐字节一致** | PR #82 |

---

<a id="model-nemochonk-nano-95b-a7b"></a>
### 2.16 NemoChonk-Nano-95B-A7B-Preview

- **规格与来源**：40L 稀疏混合架构（总参 `95.2B` / 激活 `6.7B`，`vocab ≈ 262K`）：多流 Linear Hyper-Connections + 32×Gated DeltaProduct（GDP）+ 8×NoPE MQA 与 Direct Lightning Indexer（`top_k=2048` 稀疏索引）+ 28×Latent Shortcut MoE（`E512/k10`，原生 `MXFP4` 路由专家 + 共享专家，`RELU_SQR` FFN）+ 4×稠密 FFN；`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`（`49.717 GiB` / `53,382,844,864 B`）；64GB 单芯通过 **TPU (`heap 0`) + VPP (`heap 1`) 双堆联合 ION**（`51,200 + 8,190 = 59,390 MiB`）实测加载 `53,212 MiB` / 峰值 **`53,554 MiB`**（`heap 0` `49,695 MiB` + `heap 1` `4,096 MiB`，余量 `~5.7 GiB`；共享 `320 MiB` Plan 缓存硬上限保护下 Host `VmHWM = 1.19 GiB`，`-ub 512/2048` 均 0 OOM）；依赖含 PR `#35028/#35206` 的零改动上游 `llama.cpp`；来源：[HF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 64GB EVB `TPU + VPP` 双堆 ION（`-ngl 99 -fa 1 -lm none`，PR #92 `-r 3` / PR #91 `-r 2`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流（`d=0`，`-ub 512`，`pp512 / pp2048 / tg128`） | **`pp512 592.83 ± 6.80`**（`12.12×`） / **`pp2048 593.21 ± 1.95`**（`11.49×`） / **`tg128 17.78 ± 0.23 t/s`**（`+21.7%`，1-launch/tok，每 token 活跃权重 `5.495 GB`，有效带宽 **`97.8 GB/s`** ≈ LPDDR5X 峰宽 `85.0%`） | `fallback=0`，`0 NaN`，`0 OOM`；2-Wave 零气泡 MoE Prefill + 4-op 有符号 INT8 MXFP4 反量化 + 融合 GDP/DQ2+ReLU² | PR #92 |
| 2 | `llama-bench` 2K 上下文稀疏路径（`d=2048`，`-ub 512`，触发 Lightning Indexer） | `pp512 376.57`（热态 `~520 t/s`，`10.8×`） / `pp2048 397.64`（热态 `~496 t/s`，`10.4×`） / **`tg128 17.19 ± 0.73 t/s`**（热态 `~18.1 t/s`，`+27.1%`） | `fallback=0`，片上 1-launch 稀疏 Bottom-K 掩码消除 `d>=2048` 同步回读；`2,316` tok 大海捞针精确命中（冷态 Prefill `299.61 t/s`） | PR #92 |
| 3 | `llama-bench` 大微批（`-ub 2048`，`d=0 / d=2048`） | `d=0`：`pp512 594.07` / `pp2048 191.16`（`3.70×`） / `tg128 17.72 t/s`；`d=2048`：`pp512 384.13` / `pp2048 167.68`（`3.51×`） / `tg128 17.17 t/s` | 单实例 `320 MiB` 共享 Plan 缓存（防止 40L `M=2048` 溢爆 ION），Host `VmHWM 1.19 GiB`，`0 OOM` | PR #92 |
| 4 | 全词表精度、贪心与 1024 MiB 投毒验证（同源 x86 CPU `-ngl 0` 严格配对） | `llama-perplexity -c 96 -b 96 -ub 96 --chunks 1`（`262,144` 全词表）+ `32`-token 贪心 + `CV84X6_POISON_ION_MIB=1024` | PPL NPU `10.0879` vs CPU `10.0906`（**`\|ΔPPL\|=0.0268%`**，`LogProb Cos=0.999999`，`Top-5 47/47`，`Top-1 46/47`）；`32/32` 贪心逐字符一致；双堆 `1024 MiB` 投毒输出 SHA-256 逐字节一致；`fallback=0` | PR #92 |
| 5 | 首跑基线对照（优化前 `d=0 / d=2048`，`-ub 512`） | `d=0`：`pp512 50.09` / `pp2048 51.86` / `tg128 14.66 ± 0.40 t/s`（`80.56 GB/s`）；`d=2048`：`pp512 47.32` / `pp2048 48.18` / `tg128 13.56 ± 0.79 t/s` | 48-token `48/48 (100%)` Top-1 一致（`\|ΔPPL\|=0.64%`）；跨 `heap 0 × heap 1` 4 核 GEMM `Cos=0.99999863` | PR #91 |

---

## 3. 多模态视觉与全模态模型（VLM / Omni）

> 注：兼备多模态 `mmproj-BF16` 的主力对话模型（[Qwen3.5-4B](#model-qwen35-4b)、[Qwen3.5-9B](#model-qwen35-9b)、[Qwen3.6-35B-A3B](#model-qwen36-35b-a3b)）其 4 核融合 ViT 实测已随各自小节「多模态 ViT 条件」登记；本章收录专职 VLM 与全模态（Vision + Audio + Text）模型。

<a id="model-minicpm-v-47-35b-a3b"></a>
### 3.1 MiniCPM-V-4.7-35B-A3B

- **规格与来源**：`qwen35moe`（30×GDN + 10×FA，E256/k8，35B/A3B），`MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf`（`19.713 GiB` / `21,166,255,008 B`）；静态 / 峰值 ION（`-c 9728`）：`22.22 / 23.01 GiB`（其 SigLIP `mmproj-f16` 暂安全回退 CPU）；来源：[HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-server` 单路服务（`512 / 2K / 8K + 128`） | TTFT `0.472 / 1.693 / 6.930 s`；TPS **`41.64 / 40.25 / 38.50 t/s`** | 独立 Prefill `1,351.3 / 1,695.3 / 1,559.1 t/s` | PR #31 |
| 2 | `llama-batched-bench` 合批（`1K+128`, `B=1/2/4/8`） | `S_TG 42.22 / 59.63 / 75.24 /` **`101.39 t/s`**；`B=8 S_PP 1,284.05` | 峰值 ION `23.01 GiB`，`fallback=0` | PR #35 |
| 3 | `llama-server` 并发 SSE（`-np 8 -cb`, `1K+128`） | 启动 `18.41 s`；`B=1/2/4/8`: `40.70 / 56.60 / 67.22 / 75.14 t/s` | `8/8 EXACT_MATCH`，零串扰 | PR #35 |
| 4 | 精度与客观能力基准（Colab T4 CUDA & PyTorch-AWQ） | — | PPL `9.4088` vs CUDA `9.4163` (`-0.08%`)；`cos512 0.99948`；70 题 `64/70 (91.4%)`；1024 MiB 投毒一致 | PR #31 |

---

<a id="model-minicpm-v-47-1b"></a>
### 3.2 MiniCPM-V-4.7-1B

- **规格与来源**：混合 GDN+FA + 非对齐 `vocab=248094` + 非 RoPE ViT/Resampler（1B），`MiniCPM-V-4_7-1B-Q4_K_M.gguf`（`640.9 MiB`）+ `mmproj-model-f16.gguf`（`1.03 GiB`）；NPU 权重 ION `536.6 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf)。

#### 条件 A：单芯 SoC 4 核文本（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `llama-bench` 单流 | 冷加载 `1.50 s`；`pp64/512/2048`: `4,151.2 / 7,097.2 / 6,615.7 t/s`；**`tg128 130.65 t/s`** | `wiki.test.raw` 16c PPL `19.6345` vs CPU `19.6838` (`-0.25%`)；`Cos 0.998403` | PR #40 |
| 2 | `llama-batched-bench` 合批（`1K+128`） | `B=1/2/4/8` `S_TG`: `136.14 / 240.27 / 406.14 /` **`624.91 t/s`** | 1024 MiB 投毒 `64/64 PASS`，`fallback=0` | PR #40 |

#### 条件 B：多模态视觉编码与 `1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 4 核融合 ViT/Resampler（`616×336` 图像） | 冷启 `951.3 ms` / 热态 **`659.2 ms`**（vs 8 核 ARM CPU `190.5 s` = **`289.0×`**） | 68,608 维特征 vs CPU `Cos 0.999816`（`0 NaN`） | PR #40 |
| 2 | `CV84X6_CORE_LIST` 动态绑核 | `1 / 2 / 4` 核 Decode：`63.53 / 102.39 / 124.84 t/s` | 非对齐词表全核宽 `fallback=0` | PR #40 |

---

<a id="model-gemma4-e2b"></a>
### 3.3 Gemma-4-E2B-it

- **规格与来源**：`gemma4`（GEGLU + 4-Norm + 零 ION Host Gated PLE + 异构 SWA/Full KV 共享 + Vision/Audio + Assistant MTP）；
  - `ggml-org`：`Q4_0`（`2.646 GiB`，NPU 权重 `1,435.4 MiB`，省 `1,668 MiB`）/ `Q8_0`（`4.626 GiB`，NPU 权重 `2,343.0 MiB`，省 `2,788 MiB`）+ `mmproj-BF16`（`941.1 MiB`）+ `mtp-{Q4_0,Q8_0}`；[HF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF)
  - `unsloth`：`Q4_K_M`（`2.893 GiB`，NPU 权重 `1,541.0 MiB`，省 `1,756 MiB`）；[HF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核文本与合批（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `ggml-org Q4_0` 单流（`llama-bench`） | 冷加载 `2.87 s`；`pp512/2048`: `3,703.8 / 3,538.4`；**`tg128 61.88 t/s`** | PPL `65.56` vs CPU `65.36` (`+0.30%`)；262K 词表 `Cos 0.999655`, `63/64`；投毒 PASS | PR #41 |
| 2 | `ggml-org Q8_0` 单流（`llama-bench`） | 冷加载 `3.18 s`；`pp512/2048`: `4,076.4 / 3,947.5`；**`tg128 41.16 t/s`** | PPL `205.78` vs CPU `206.45` (`-0.32%`)；`Cos 0.999932`, `63/64` | PR #41 |
| 3 | `unsloth Q4_K_M` 单流（`llama-bench`） | 冷加载 `3.00 s`；`pp512/2048`: `4,271.6 / 4,100.2`；**`tg128 60.68 t/s`** | PPL `208.19` vs CPU `209.40` (`-0.57%`)；`Cos 0.999812`, `62/64` | PR #41 |
| 4 | `ggml-org Q4_0` 合批（`1K+128`, `-c 10240`） | `B=1/2/4/8` `S_TG`: `57.96 / 107.98 / 197.99 /` **`342.82 t/s`**（`5.91×`）；`B=8 PP 3,248.18` | `llama-server --parallel 4` `4/4` 零串扰 | PR #41 |
| 5 | `unsloth Q4_K_M` 合批（`1K+128`, `-c 10240`） | `B=1/2/4/8` `S_TG`: `56.92 / 105.07 / 194.89 /` **`335.99 t/s`**（`5.90×`）；`B=8 PP 3,130.42` | `fallback=0` | PR #41 |

#### 条件 B：多模态（Vision / Audio）与 Assistant MTP（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | Vision 编码（`gemma4v`, `mmproj BF16`） | 图像编码 **`2,715 ms`**（vs CPU `>150 s` = **`>55×`**） | 16L ViT 837 节点 100% 4 核 NPU 融合，准确识别源码截图 | PR #41 |
| 2 | Audio 编码（`gemma4a`, 5 s 中文语音） | 语音编码 **`14,314 ms`**（vs CPU `32,233 ms` = **`2.25×`**） | 准确转写中文语音 | PR #41 |
| 3 | Assistant MTP（`Q4_0 + MTP Q4_0`, `n_max=4`） | **`78.73 t/s`**（较单模型 **`+27.2%`**） | 接受率 `90/146 (61.6%)`，`fallback=0` | PR #41 |
| 4 | Assistant MTP（`Q8_0 + MTP Q8_0`, `n_max=4`） | **`68.19 t/s`**（较单模型 **`+65.7%`**） | 接受率 `92/134 (68.7%)`，`fallback=0` | PR #41 |

#### 条件 C：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `ggml-org Q4_0` `CV84X6_CORE_LIST` | `1 / 2 / 4` 核 Decode：`29.47 / 49.68 / 63.22 t/s`；`pp512`: `2,333 / 3,465 / 4,270 t/s` | `fallback=0` | PR #41 |

---

<a id="model-gemma4-e4b"></a>
### 3.4 Gemma-4-E4B-it

- **规格与来源**：`gemma4` 全模态 4B 级 + Assistant MTP；
  - `ggml-org`：`Q4_0`（`4.276 GiB`，NPU 权重 `2,851.8 MiB`，省 `2,192 MiB`）/ `Q8_0`（`7.480 GiB`，NPU 权重 `4,788.9 MiB`，省 `3,536 MiB`）+ `mmproj-BF16`（`945.6 MiB`）+ `mtp-{Q4_0,Q8_0}`；[HF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)
  - `unsloth`：`Q4_K_M`（`4.635 GiB`，NPU 权重 `3,155.2 MiB`，省 `2,208 MiB`）；[HF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核文本与合批（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `ggml-org Q4_0` 单流（`llama-bench`） | 冷加载 `4.13 s`；`pp512/2048`: `2,263.8 / 2,181.9`；**`tg128 34.18 t/s`** | PPL `41.13` vs CPU `41.02` (`+0.27%`)；`Cos 0.999699`, `62/64`；投毒 PASS | PR #41 |
| 2 | `ggml-org Q8_0` 单流（`llama-bench`） | 冷加载 `4.77 s`；`pp512/2048`: `2,158.3 / 2,152.1`；**`tg128 21.73 t/s`** | PPL `77.50` vs CPU `77.14` (`+0.48%`)；`Cos 0.999812`, **`64/64`**；投毒 PASS | PR #41 |
| 3 | `unsloth Q4_K_M` 单流（`llama-bench`） | 冷加载 `4.31 s`；`pp512/2048`: `2,233.6 / 2,157.2`；**`tg128 32.07 t/s`** | PPL `80.05` vs CPU `80.37` (`-0.39%`)；`Cos 0.999506`, `63/64`；投毒 PASS | PR #41 |
| 4 | `ggml-org Q4_0` / `Q8_0` 合批（`1K+128`, `B=8`） | `Q4_0`: **`188.20 t/s`**（`5.81×`）；`Q8_0`: **`134.47 t/s`**（`6.37×`） | `B=8 PP`: `1,614.33` / `1,761.08 t/s`，`fallback=0` | PR #41 |
| 5 | `unsloth Q4_K_M` 合批（`1K+128`, `B=1/2/4/8`） | `S_TG 31.03 / 59.17 / 106.41 /` **`178.65 t/s`**（`5.76×`）；`B=8 PP 1,801.04` | `fallback=0` | PR #41 |

#### 条件 B：多模态（Vision / Audio）与 Assistant MTP（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | Vision 编码（`gemma4v`, `mmproj BF16`） | 图像编码 **`2,814 ms`**（vs CPU `>150 s` = **`>55×`**） | 16L ViT 100% 4 核 NPU 融合 | PR #41 |
| 2 | Audio 编码（`gemma4a`, 5 s 中文语音） | 语音编码 **`16,248 ms`** | 准确转写中文语音 | PR #41 |
| 3 | Assistant MTP（`Q4_0 + MTP Q4_0`, `n_max=4`） | **`58.13 t/s`**（较单模型 **`+70.1%`**） | 接受率 `90/146 (61.6%)`，`fallback=0` | PR #41 |
| 4 | Assistant MTP（`Q8_0 + MTP Q8_0`, `n_max=4`） | **`44.57 t/s`**（较单模型 **`+105.1% / 2.05×`**） | 接受率 `90/140 (64.3%)`，`fallback=0` | PR #41 |

---

## 4. Embedding 向量与 Reranking 重排模型

<a id="model-qwen3-embedding-06b"></a>
### 4.1 Qwen3-Embedding-0.6B

- **规格与来源**：因果文本向量（`LAST` 池化，0.6B），`Qwen3-Embedding-0.6B-Q8_0.gguf`（`610 MiB` / `639,150,592 B`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 单条延迟（`32 / 512 / 2048` tok） | `18.08 / 92.28 / 511.38 ms` | 对照 Colab 官方 FP32：`cos_mean = 0.999586`, `cos_min = 0.999372` | PR #32 |
| 2 | 批处理吞吐（统一 KV `-kvu` / 分离 KV） | 统一 KV `32 tok B=8`: **`248.4 vec/s`**（`32.20 ms`）；分离 KV `b8`: `36.25 items/s` | `fallback=0` | PR #32 |

---

<a id="model-qwen3-reranker-06b"></a>
### 4.2 Qwen3-Reranker-0.6B

- **规格与来源**：因果语义重排（`RANK` 打分，0.6B），`Qwen3-Reranker-0.6B-Q8_0.gguf`（`610 MiB`） / `-bf16.gguf`（`1.12 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `Q8_0` 批重排（`b4`） | **`47.00 pairs/s`** | vs Colab FP32：`rank_eq = 4/4, Spearman = 1.0`，`fallback=0` | PR #32 |
| 2 | `BF16` 批重排（`b4`） | **`36.71 pairs/s`** | vs Colab FP32：`rank_eq = 4/4, Spearman = 1.0, Pearson = 0.999990` | PR #32 |

---

<a id="model-wemm-embedding-omni-09b"></a>
### 4.3 WeMM-Embedding-Omni-0.9B

- **规格与来源**：图文全能多模态向量（`LAST` + 4 核融合 ViT，0.9B），`language-Q8_0.gguf`（`1.18 GiB`）+ `mmproj.gguf`（`195 MiB`）；来源：[HF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF)。

#### 条件 A：单芯 SoC 4 核（文本与图文多模态，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 纯文本向量延迟与批吞吐 | `32/512/2048 tok`: `26.43 / 112.54 / 481.95 ms`；`b8 26.05 items/s` | vs Colab FP32：`cos_mean = 0.999854, cos_min = 0.999804` | PR #32 |
| 2 | 图文多模态 `/embeddings` + 4 核 ViT | 端到端 `/embeddings` **`28.58 ms`**；`224²` ViT 单图 `6.61 ms` / `B=4` `5.12 ms/图`（`1.29×`） | 309/309 短池化与 B1 一致；加载 RSS `201 MiB` | PR #32 |

---

<a id="model-bge-m3"></a>
### 4.4 BGE-M3

- **规格与来源**：24L 双向 BERT Post-Norm（1024 维，`CLS` 池化 + L2 归一化，568M），`bge-m3-q8_0.gguf`（`605.2 MiB` / `634,553,760 B`）；来源：[HF](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 1-Launch 双向融合合批（`B=1/2/4/8`） | **`62.65 / 84.01 / 86.88 / 101.77 vec/s`**（vs 8 核 ARM CPU **`13.5× / 16.1× / 19.3× / 22.8×`**） | `4/2/1-core` `cos = 0.999400`；`B=8 min_cos = 0.999463`；1024 MiB 投毒逐位一致，`fallback=0` | PR #52 |

---

<a id="model-nomic-embed-v15"></a>
### 4.5 Nomic-Embed-Text-v1.5

- **规格与来源**：12L 双向 Nomic-BERT（RoPE + SwiGLU，768 维，`MEAN` 池化 + L2 归一化，137M），`nomic-embed-text-v1.5.Q8_0.gguf`（`139.4 MiB` / `146,146,432 B`）；来源：[HF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 1-Launch 双向融合合批（`B=1/2/4/8`） | **`127.70 / 159.39 / 195.45 / 207.43 vec/s`**（vs 8 核 ARM CPU **`17.4× / 19.7× / 13.6× / 13.8×`**） | `4/2/1-core` `cos = 0.999390`；`B=8 avg_cos = 0.999160`；1024 MiB 投毒逐位一致，`fallback=0` | PR #52 |

---

## 5. 语音识别与声纹识别模型（ASR / Speaker Verification — `whisper.cpp` & `llama.cpp`）

> 零改动上游 `whisper.cpp` 与 `llama.cpp v1.2.0`（`libmtmd`），共用同一份 GGML Backend API v3 插件 `libggml-cv84x6.so`；全系实测 `fallback=0`、`1/2/4-core` 全通、`1024 MiB` 投毒逐字节一致。

<a id="model-whisper-tiny"></a>
### 5.1 Whisper-Tiny

- **规格与来源**：4L Enc + 4L Dec，384 维，80-mel（39M），`ggml-tiny.bin`（FP16, `74.1 MiB`） / `ggml-tiny-q8_0.bin`（`41.5 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `ggml-tiny.bin` (FP16) `whisper-bench` | `encode 21.87 ms` (`118×`) / `decode 1.40 ms/tok` / `batchd 0.28 ms/tok` / 总计 **`563.2 ms`**（vs 8 核 ARM CPU **`48.9×`**） | Enc/Dec logits `Cos 0.9991–0.999999`；1024 MiB 投毒一致 | PR #51 |
| 2 | `ggml-tiny-q8_0.bin` `whisper-bench` | 总计 **`485.9 ms`**（vs 8 核 ARM CPU `11,765 ms` = **`24.2×`**） | 转写逐词一致；1024 MiB 投毒一致 | PR #51 |

---

<a id="model-whisper-base"></a>
### 5.2 Whisper-Base

- **规格与来源**：6L Enc + 6L Dec，512 维，80-mel（74M），`ggml-base.bin`（FP16, `141.1 MiB`） / `ggml-base-q8_0.bin`（`78.0 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `ggml-base.bin` (FP16) `whisper-bench` | `encode 37.99 ms` (`165×`) / `decode 2.19 ms/tok` / `batchd 0.44 ms/tok` / 总计 **`872.5 ms`**（vs 8 核 ARM CPU **`55.9×`**） | Enc/Dec logits `Cos 0.9991–0.999999`；1024 MiB 投毒一致 | PR #51 |
| 2 | `ggml-base-q8_0.bin` `whisper-bench` | 总计 **`718.0 ms`**（vs 8 核 ARM CPU `17,956 ms` = **`25.0×`**） | 转写逐词一致；1024 MiB 投毒一致 | PR #51 |

---

<a id="model-whisper-large-v3-turbo"></a>
### 5.3 Whisper-Large-v3-Turbo

- **规格与来源**：32L Enc + 4L Dec，1280 维，128-mel（809M），`ggml-large-v3-turbo-q5_0.bin`（`547.4 MiB`） / `ggml-large-v3-turbo-q8_0.bin`（`833.7 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `q5_0` `whisper-bench`（30s 音频稳态 `RTF ≈ 0.024`） | `encode` **`501.9–514.9 ms`**（vs CPU `104,075 ms` = **`202×`**）/ `decode 2.33 ms/tok` / `batchd 0.47 ms/tok` / `prompt 0.04 ms/tok` | Dec 首步 `Cos 0.99997` (`5/5 Top1`, `0 NaN`)；中英转写逐词一致；投毒一致 | PR #51/#59 |
| 2 | `q8_0` `whisper-bench` | `encode 514.3 ms` / `decode 2.69 ms/tok` / `batchd 0.54 ms/tok` / `prompt 0.04 ms/tok` | `fallback=0`，`whisper-server` HTTP `/inference` 通过 | PR #51 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `q5_0` `CV84X6_CORE_LIST` | `1 / 2 / 4` 核 `whisper-bench` 总计：`3,040 / 1,901 / 1,443 ms` | 全核宽 `0` mbox 超时、`fallback=0` | PR #51 |

---

<a id="model-qwen3-asr-17b"></a>
### 5.4 Qwen3-ASR-1.7B

- **规格与来源**：`qwen3a` 音频编码器（128-mel 分块 `3×Conv2D(s=2,2)+GELU_ERF` + 24L 双向 LayerNorm Transformer + 2L `GELU_ERF` MLP 投影）+ `Qwen3-1.7B` 解码器，`Qwen3-ASR-1.7B-Q8_0.gguf`（`2.00 GiB`）+ `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf`（`339.21 MiB`）；零拷贝复用 `Q8_0` DQ2 重排权重（冷启 `677 → 196 ms`，省 `>300 MiB` ION）；来源：[HF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF)。

#### 条件 A：单芯 SoC 4 核（`llama-mtmd-cli`，`--temp 0 --seed 42`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | 音频编码器热态延迟（`4.2s` 中文 / `11s` 英文 / `30s` 中文 chunk 0） | **`17.70 / 24.96 / 24.93 ms`**（vs 8 核 ARM CPU **`132.1× / 138.2× / 123.5×`**） | 编码特征 vs CPU `Cos = 0.999790 / 0.999729 / 0.999692`，`fallback=0`（1 launch/chunk） | PR #80 |
| 2 | 端到端短音频转写（`4.2s` 中文 / `11.0s` 英文） | 推理 `~769 ms` (**`RTF 0.183`**) / `~1,390 ms` (**`RTF 0.126`**)，vs CPU `5,869 / 13,797 ms` | **100% 逐字/逐词一致（`CER=0%` / `WER=0%`）**；1024 MiB 投毒 SHA-256 逐字节一致 | PR #80 |
| 3 | 端到端中长中文转写（`15.0s` / `30.0s`） | 推理 `~1,325 ms` (**`RTF 0.088`**) / `~2,030 ms` (**`RTF 0.068`**，vs CPU `30,922 ms` ≈ **`15.2×`**) | **100% 逐字一致（`CER=0%`）**，编码器与解码器均 `fallback=0` | PR #80 |

#### 条件 B：`1/2/4-Core` 动态切核（音频编码器热态，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核（`4.2s` / `11.0s`） | `1 / 2 / 4` 核：`32.01 / 21.54 / 17.70 ms`（`73.1× / 108.6× / 132.1×`）；`11s`: `47.46 / 30.71 / 24.96 ms`（`72.7× / 112.3× / 138.2×`） | `1c/2c/4c` 编码余弦相似度一致（`0.999790` / `0.999729`），`fallback=0` | PR #80 |

---

<a id="model-campplus"></a>
### 5.5 CAM++（中文声纹识别 / Speaker Verification）

- **规格与来源**：`chatterbox_spkenc`（80-mel Kaldi fbank → `FCM` 2D-BN-ResNet → Strided `TDNN` → 3× `CAMDenseTDNN` 上下文门控空洞卷积 → `StatsPool` → `Linear(1024→192)+BN1D`，~7M 参数，4,502 节点）；编译期冻结 BN 折叠 + 段级上下文 MLP 100× FLOP 缩减，**整网 1 Launch（`fallback=0`）**；支持 `funasr/campplus`（经 `tools/convert_campplus_to_gguf.py` 转 `campplus_cn_common-F16.gguf` `13.61 MiB` / `F32` `26.51 MiB`）与 `ggml-org/chatterbox-GGUF`（`mmproj-chatterbox-F16.gguf` `568 MiB`）；来源：[HF: FunASR](https://huggingface.co/funasr/campplus) · [HF: Chatterbox](https://huggingface.co/ggml-org/chatterbox-GGUF)。

#### 条件 A：单芯 SoC 4 核（`funasr/campplus` F16 GGUF，全时长冷/热态与精度，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `1s`（98f）/ `3s`（298f）短语音声纹提取 | 4c 冷/热 **`177.6 / 20.6 ms`**（热 **`7.1×`** vs 8c CPU `145.7 ms`）；`3s` **`187.0 / 23.4 ms`**（热 **`16.4×`** vs CPU `385.6 ms`） | vs 8c CPU 192d `Cos = 0.999691 / 0.999825`；`1 launch/inf`, `fallback=0` | PR #80 |
| 2 | `4.2s`（418f）/ `10s`（998f）常规声纹提取 | `4.2s` 4c 冷/热 **`195.4 / 24.5 ms`**（热 **`24.2×`**）；`10s` **`226.6 / 33.6 ms`**（热 **`42.4×`** vs CPU `1,424.7 ms`） | vs 8c CPU `Cos = 0.999861 / 0.999806`；Host 转换 vs PyTorch 原生 `F32 0.99999964 / F16 0.99999774` | PR #80 |
| 3 | `30s`（2998f raw fbank）长音频压测 | 4c 冷/热 `413.0 / 84.5 ms`（**`44.5×`**）；2c 热态最优 **`74.5 ms`**（**`50.4×`** vs CPU `3,758.9 ms`） | vs 8c CPU `Cos = 0.999111`（`1c/2c/4c` 逐位一致），`1 launch/inf` | PR #80 |
| 4 | 说话人区分度、Chatterbox 交叉校验与投毒 | 官方 `mmproj-chatterbox-F16.gguf` 4c 热态 **`25.15 ms`** | 同说话人 **`0.917186`** vs 异说话人 **`0.039051`**（CPU `0.9166 / 0.0378`）；FunASR F16 vs Chatterbox F16 **`Cos = 1.000000`**；1024 MiB 投毒 SHA-256 一致 | PR #80 |

#### 条件 B：`1/2/4-Core` 动态切核（热态延迟，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `CV84X6_CORE_LIST` 动态绑核（`1s / 3s / 10s / 30s`） | `1c`: `21.7 / 25.4 / 51.4 / 80.4 ms`；`2c`: `22.3 / 30.5 / 34.4 /` **`74.5 ms`**；`4c`: **`20.6 / 23.4 / 33.6`** / `84.5 ms` | 1s–10s 常规声纹 4c 最优，30s 2c 达 `50.4×`；全核宽 `fallback=0` | PR #80 |

---

## 6. 图像与音视频扩散生成模型（Diffusion — `stable-diffusion.cpp`）

> 零改动上游 `stable-diffusion.cpp`（`master-1282-96eeca1`）+ GGML Backend API v4 插件 `libggml-cv84x6.so`；全系使用纯拓扑通用 2D/DiT 原语与 Resident BF16 激活池，0 模型名硬编码。
>
> **本章计时口径说明**：表格中明确区分 **`sd-cli` 冷启动 E2E**（单次命令行进程，包含磁盘冷读全量权重 + CPU↔ION 搬运 + 首轮 JIT 编译 + 全阶段推理 + 落盘）、**`DGL E2E`**（纯推理链路耗时，不含冷读盘），以及 **`sd-server` 真热启动 E2E**（常驻服务全权重留驻 ION，0 读盘 0 搬运，关闭 `--conditioning-cache-size 0` 且每轮更换新 prompt 实算 TE）。完整定义见 [§0.2](#glossary-metrics)。

<a id="model-sd-15"></a>
### 6.1 Stable Diffusion 1.5

- **规格与来源**：CLIP Text Encoder + 2D UNet + VAE（~0.9B），`stable-diffusion-v1-5-pruned-emaonly-f16.gguf`（`1.986 GiB` / `2,132,586,944 B`）；来源：[HF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF)。

#### 条件 A：单芯 SoC 4 核（`sd-cli` 单次冷启动；E2E 含权重加载、CLIP 编码、UNet 采样与 VAE 落盘，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `512×512` 4 步 `cfg=7.5`（P1 Resident BF16 + 空间 M-Sharding） | UNet 稳态 **`0.568 s/it`**（`4c/1c = 2.73×`）/ VAE **`2.72 s`** / 冷启动 E2E **`17.54–17.66 s`** | vs 8 核 ARM CPU `PSNR=33.32 dB, SSIM=0.9228, Cos=0.99894`；1024 MiB 投毒 `max_diff=0` | PR #64 |
| 2 | `512×512` 回归复验（PR #71 基线） | UNet `1.77 it/s` / 冷启动 E2E `29.89 s`（默认参数回归口径） | vs CPU `PSNR=33.86 dB, Cos=0.999108`；0 回归 | PR #71 |
| 3 | `512×512` 20 步 `euler_a cfg=7.0`（PR #76 4c 异步高水位修复 + 规划器加速） | 采样 **`21.70 s`**（`1.79 it/s`, 较基线 `-2.9%`），`multi_fullnet 9,912 → 9,248` | 与基线 **100% SHA-256 逐字节一致**（`MaxDiff=0`），vs CPU `Cos=0.998198` | PR #76 |

#### 条件 B：`1/2/4-Core` 动态切核（`512×512` 20 步 `euler_a cfg=7.0`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `1 / 2 / 4` 核扩展复测（`euler_a cfg=7.0`） | 采样总耗时 `40.56 → 27.18 → 21.70 s` | `1c / 2c / 4c` 均与基线 **100% SHA-256 逐字节一致**（`MaxDiff=0`） | PR #76 |

---

<a id="model-z-image-turbo"></a>
### 6.2 Z-Image-Turbo

- **规格与来源**：6B DiT + `Qwen3-4B` Text Encoder + `Flux AE` VAE，`z-image-turbo-Q4_K_M.gguf`（`3.586 GiB`）+ `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`（`2.326 GiB`）+ `ae.safetensors`（`319.8 MiB`）；来源：[HF: DiT](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) · [HF: VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell)。

#### 条件 A：单芯 SoC 4 核（`sd-cli` 单次冷启动；E2E 含三组件冷加载、采样与 VAE 落盘，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `512×512` 4 步 `cfg=1.0`（`--attn-type auto`） | DiT 稳态 **`0.840 s/it`**（`4c/1c = 3.30×`）/ 4-step 采样 `6.32 s` / 冷启动 E2E **`12.75 s`** | 常驻命中率 `98.0%`；默认 auto 自动选中 flash（`max_diff=0`）；1024 MiB 投毒逐字节一致 | PR #64 |
| 2 | `256×256` 4 步 `cfg=1.0` | DiT 稳态 **`0.260 s/it`**（`4c/1c = 2.60×`）/ 冷启动 E2E **`11.98 s`** | vs ARM CPU `PSNR=25.34 dB, SSIM=0.9113, Cos=0.99235`；投毒一致 | PR #64 |
| 3 | `512×512` 4 步 `euler cfg=1.0`（PR #76 回归加速） | 4-step 采样 **`5.81–5.90 s`**（`1.25 it/s`, 较基线 `-3.2%`），`multi_fullnet 920 → 908` | 与基线 **100% SHA-256 逐字节一致**（`Cos=1.000000, MaxDiff=0`） | PR #76 |

#### 条件 B：`1/2/4-Core` 动态切核（`512×512` 4 步 `euler cfg=1.0`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `1 / 2 / 4` 核扩展复测（`euler cfg=1.0`） | 4-step 采样 `13.15 → 8.18 → 5.81–5.90 s`（`2.25×` 端到端采样加速） | 与基线 **100% SHA-256 逐字节一致** | PR #76 |

---

<a id="model-minimax-h3-image"></a>
### 6.3 MiniMax-H3-Image

- **规格与来源**：50L DiT（`hidden=5376, ffn=14336`）+ 50L Qwen3-VL-32B TE + 24L ViT Image VAE，`minimax_h3_image_pruned-UD-Q4_K_XL.gguf`（`12.67 GiB`）+ `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（`16.97 GiB`）+ `minimax_h3_image_vae_fp16.safetensors`（`1.1 GiB`），三文件合计 **`30.74 GiB`**；`--offload-to-cpu` 峰值 ION `17.37 GiB`（全常驻关闭 offload 峰值 ION `33.89 GiB`，退出 `post_ion = 0 B`）；来源：[HF: DiT](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) · [HF: TE](https://huggingface.co/unsloth/MiniMax-H3-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)。

#### 条件 A：单芯 SoC 4 核 — `sd-cli` 单次冷启动 + `--offload-to-cpu`（默认 26–30 GiB ION，6 步 Euler PDD，`seed=42`，`--vae-tiling`；含冷读 `30.74 GiB` 权重与阶段间搬运，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **`1024×1024` 4c**（首版闭环，冷启动含读盘搬运） | TE `66.08 s`（纯 NPU 前向 `~2.6 s`，冷读盘 `~55.1 s` + 搬运 `~8.3 s`）/ DiT `47.63 s`（稳态 `3.76 s/it`）/ VAE `47.52 s` (49 tiles) / **冷启动 E2E `166.51 s`** | 1024 MiB 投毒 `exact=True`（`PSNR=inf dB, MaxDiff=0`）；`peak_ion 17.37 GiB` | PR #71 |
| 2 | **`512×512` 4c**（首版闭环，冷启动含读盘搬运） | TE `65.79 s` / DiT `38.82 s`（稳态 `1.51 s/it`, `14.3×` vs x86 CPU）/ VAE `9.57 s` (9 tiles) / **冷启动 E2E `119.16 s`** | 374L 全链路 vs CPU `PSNR=19.47 dB, SSIM=0.8451, Cos=0.9862`；单模块 VAE `PSNR=53.28 dB, Cos=0.999992` | PR #71 |
| 3 | **`1024×1024` 4c**（`--attn-type flash`，`BatchedMlpBlock` + `FusedViTBlock`） | DiT 稳态 **`3.48 s/it`** / 24L Image VAE **`4.23–4.47 s`**（`15.15 it/s`, **`+57.5%`**，49 tiles 共享 1 程序）；`multi_fullnet 17,620 → 3,959` (**`-77.5%`**)；同版 `sd-cli` **冷启动 E2E `128.55 s`** | 1024 MiB 投毒 **SHA-256 逐字节一致**（`MaxDiff=0`） | PR #76 |
| 4 | **`512×512` 4c**（`--attn-type flash`，`BatchedMlpBlock` + `FusedViTBlock`） | DiT 稳态 **`1.16–1.24 s/it`**（`-17% ~ -23%`）/ 24L Image VAE **`1.44–1.54 s`**（`15.15 it/s`, **`+56.5%`**）；`multi_fullnet 8,400 → 2,459` (**`-70.7%`**)；同版 `sd-cli` **冷启动 E2E `112.05 s`** | 单模块 VAE vs CPU **`Cos=0.999617`**（`MAE=0.2965, MaxDiff=4`）；6 步 `--rng cpu` vs CPU `Cos=0.977418`（处于基线 `1c~4c` BF16 舍入敏感区间 `[0.9747, 0.9855]` 内） | PR #76 |

#### 条件 B：单芯 SoC 4 核 — `sd-server` 真热启动（64GB 全常驻 vs 32GB 低内存模拟，6 步 Euler PDD，`--attn-type flash --vae-tiling --cfg-scale 1.0`，`--conditioning-cache-size 0` 每轮换新 prompt 实算 50L TE，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **64GB 全常驻真热启动 `512×512`**（`50 GiB ION + 4 GiB VPP`，关 `--offload-to-cpu`） | TE **`215 ms`** / DiT **`7.04 s`**（`1.13–1.23 s/it`）/ VAE **`699 ms`** (9 tiles) / **热启动 E2E `7.97–8.45 s`**（HTTP wall `8.34–8.75 s`；冷启动 `112.05 s`） | `peak_ion 33.19 GiB` / 稳态 RSS `316 MiB`；全组件常驻 ION 零驱逐；较 32GB 模拟热态快 **`17.7×`** | PR #76 (`f798775`) |
| 2 | **64GB 全常驻真热启动 `1024×1024`**（`50 GiB ION + 4 GiB VPP`，关 `--offload-to-cpu`） | TE **`216 ms`** / DiT **`20.33 s`**（`3.32–3.47 s/it`）/ VAE **`3.68 s`** (49 tiles) / **热启动 E2E `24.25–25.14 s`**（HTTP wall `25.02–25.83 s`；冷启动 `128.55 s`） | `peak_ion 33.89 GiB` / 稳态 RSS `348 MiB`；较 32GB 模拟热态快 **`6.6×`** | PR #76 (`f798775`) |
| 3 | **32GB 模拟热启动 `512×512`**（`24 GiB ION + 3 GiB VPP + 1 GiB RAM / 0 Swap` + 本地 eMMC `321 MB/s`，`--offload-to-cpu --mmap`） | **热启动 E2E `141.39–142.93 s`**（HTTP wall `141.68–143.21 s`；冷启动 `148.04 s`），其中 eMMC 每轮重读 `~30 GiB` 占 **`~133.5 s`（`94%`）**，NPU 计算同 64GB | 严格 `cgroup v2 MemoryMax=1G / Swap=0` 全程零 OOM（匿名峰值 `303–504 MiB`，`oom_kill=0`） | PR #76 (`f798775`) |
| 4 | **32GB 模拟热启动 `1024×1024`**（同上 `24 GiB ION + 1 GiB RAM + eMMC`，`--offload-to-cpu --mmap`） | **热启动 E2E `159.63–159.70 s`**（HTTP wall `160.46–160.47 s`；冷启动 `162.10 s`），其中 eMMC 重读占 **`~135 s`（`85%`）** | 与 50G 全常驻出图逐像素完全一致（**`MaxDiff = 0.00`**） | PR #76 (`f798775`) |

#### 条件 C：`1/2/4-Core` 动态切核（`512×512`，`sd-cli` 冷启动，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `1 / 2 / 4` 核扩展实测（首版） | DiT 稳态 `2.91 → 1.88 → 1.51 s/it`（`1.00× / 1.55× / 1.93×`）；冷启动 E2E `128.57 → 123.68 → 119.16 s` | `4c vs 2c` 逐像素一致（`PSNR=inf dB`）；`4c vs 1c Cos=0.9882` | PR #71 |
| 2 | `1 / 2 / 4` 核扩展实测（`--attn-type flash`） | DiT 稳态 **`2.66 → 1.66 → 1.16–1.24 s/it`**（**`2.25×`**）；24L Image VAE **`1.95 → 1.78 → 1.44–1.54 s`**（`multi_fullnet -76.2%`） | 全核宽 `0` mbox 超时、`post_ion=0 B` | PR #76 |

---

<a id="model-minimax-h3-t2va"></a>
### 6.4 MiniMax-H3（T2VA 音视频联合生成）

- **规格与来源**：50L FL2VA DiT + 50L Qwen3-VL-32B TE + 36L ViT Video VAE + BigVGAN Audio VAE，`minimax_h3_fl2va_pruned-Q4_K.gguf`（`10.64 GiB`）+ `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（`16.97 GiB`）+ `minimax_h3_video_vae_fp16.safetensors`（`4.9 GiB`）+ `minimax_h3_audio_vae_fp32.safetensors`（`578 MiB`），四文件合计 **`33.07 GiB`**；`--offload-to-cpu` 峰值 ION `17.30 GiB`（全常驻关闭 offload 峰值 ION `40.46 GiB`，退出 `post_ion = 0 B`）；来源：[HF](https://huggingface.co/unsloth/MiniMax-H3-GGUF)。

#### 条件 A：单芯 SoC 4 核 — `sd-cli` 单次冷启动 + `--offload-to-cpu`（`512×288` 22 帧 @ `24 fps` + `32 kHz` 立体声，8 步 Euler，`--attn-type flash --vae-tiling`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **`512×288` 22f 4c**（首版闭环，Audio VAE 仍走 CPU，冷启动含读盘搬运） | TE `64.22 s` / DiT `65.46 s`（稳态 `4.16 s/it`, `19.2×` vs CPU）/ Video VAE `15.10 s`（`19.5×` vs CPU）/ Audio VAE `66.02 s` / **冷启动 E2E `216.72 s`**（`4.38×` vs CPU） | 22 帧 vs CPU `Mean PSNR=23.51 dB, Mean Cos=0.993709`；立体声 `RMS=0.2574, 0 NaN`（单模块 `Cos=0.998365`）；1024 MiB 投毒 `.avi` 逐字节一致 | PR #71 |
| 2 | **`512×288` 22f 4c**（全 4 核 NPU Audio VAE + `BatchedMlpBlock` + `FusedViTBlock`） | FL2VA DiT 稳态 **`3.65 s/it`**（`-11.6%`）/ 36L Video VAE **`12.41–12.81 s`**（`-21.9%`, 稳态 `1.25 s/it`）/ **Audio VAE `1.30–1.33 s`**（**`51.3×`** 加速；独立 DGL `1.54 s` = `41.5×`）/ **DGL E2E（不含 TE 冷读盘）`103.38–118.83 s`**（**`1.60×–1.83×`**，`multi_fullnet -65.8%`, `cpu_fb -98.8%`；全量 `sd-cli` **冷启动 E2E `145.40 s`**） | 22 帧 vs CPU **`Mean Cos=0.993321`**（`0.9925–0.9945`, 优于同板基线 `0.9931`）；Audio 单模块 vs CPU **`Cos=0.998733`** / E2E `0.980503`（`0 NaN`）；`.avi` 1024 MiB 投毒 **SHA-256 逐字节一致** | PR #76 |

#### 条件 B：单芯 SoC 4 核 — `sd-server` 真热启动（64GB 全常驻 vs 32GB 低内存模拟，`512×288` 22 帧 @ `24 fps` + `32 kHz` 立体声，8 步 Euler，`--attn-type flash --vae-tiling --cfg-scale 1.0`，`--conditioning-cache-size 0` 每轮换新 prompt 实算 50L TE，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **64GB 全常驻真热启动 `512×288` 22f**（`50 GiB ION + 4 GiB VPP`，关 `--offload-to-cpu`） | TE **`220 ms`** / FL2VA DiT **`27.71 s`**（`3.38–3.53 s/it`）/ Video VAE **`7.82 s`**（6 tiles, `1.25–1.36 s/it`）/ Audio VAE **`915 ms`** / **热启动 E2E `36.70–37.23 s`**（HTTP wall `37.25–37.76 s`；冷启动 `145.40 s`） | `peak_ion 40.46 GiB` / 稳态 RSS `404 MiB`；全组件常驻 ION 零驱逐；较 32GB 模拟热态快 **`4.9×`**；`0 NaN` | PR #76 (`f798775`) |
| 2 | **32GB 模拟热启动 `512×288` 22f**（`24 GiB ION + 3 GiB VPP + 1 GiB RAM / 0 Swap` + 本地 eMMC `321 MB/s`，`--offload-to-cpu --mmap`） | **热启动 E2E `180.40–181.24 s`**（HTTP wall `181.08–181.57 s`；冷启动 `184.15 s`），其中 eMMC 每轮重读 `~32 GiB` 占 **`~141.5 s`（`78%`）**，NPU 计算同 64GB | 严格 `cgroup v2 MemoryMax=1G / Swap=0` 全程零 OOM（`oom_kill=0`）；22 帧画面连贯 + 32 kHz 立体声正常 | PR #76 (`f798775`) |

#### 条件 C：`1/2/4-Core` 动态切核（`512×288` 22 帧，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `1 / 2 / 4` 核扩展实测（首版） | DiT 稳态 `11.17 → 6.05 → 4.16 s/it`（`1.00× / 1.85× / 2.69×`）；Video VAE `32.41 → 19.57 → 15.10 s`（`2.15×`）；冷启动 E2E `288.47 → 244.06 → 216.72 s` | 全核宽 `0 OOM, 0 NaN, post_ion=0 B` | PR #71 |
| 2 | `1 / 2 / 4` 核扩展实测（全 4 核 NPU Audio VAE + 块级融合） | FL2VA DiT 稳态 **`10.90 → 5.84 → 3.65 s/it`**（**`3.00×`**）；36L Video VAE **`30.24 → 17.13 → 12.41–12.81 s`**（稳态 **`3.39×`**）；Audio VAE **`1.46 → 1.37 → 1.30–1.33 s`**；DGL E2E（不含 TE 冷读盘）**`176.66 → 126.48 → 103.38–118.83 s`** | 全核宽 `0 OOM, 0 NaN, post_ion=0 B` | PR #76 |

---

## 7. ONNX Runtime 生态（`onnxruntime-ggml` — GGML Backend API v2）

> 基于 [`thewh1teagle/onnxruntime-ggml`](https://github.com/thewh1teagle/onnxruntime-ggml)（`v0.2.0`，`onnxruntime v1.29.0` + `ggml v0.22.0` Backend API v2）以共享 `libggml.so.0` + `libggml-base.so.0` 动态加载 `libggml-cv84x6.so`；实机 `tests/test_ops.py` 算子矩阵 **121/121（100%）通过**（90.4% 节点由 CV84X6 4 核 NPU 接管）。

<a id="model-ort-bge-small"></a>
### 7.1 BGE-Small-en-v1.5（ONNX）

- **规格与来源**：12 层 BERT 句向量编码器（623 fused nodes，`B=1, S=128`），`bge-small-en-v1.5.onnx`（`127 MB`）；来源：[HF](https://huggingface.co/BAAI/bge-small-en-v1.5)。

#### 条件 A：单芯 SoC 4 核（对比 ORT CPU 4T `203.85 ms` / ggml CPU 4T F16 `365.88 ms`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **CV84X6 NPU（`F16` 权重）** | Init `2,007.3 ms` / Cold `128.40 ms` / Hot 中位 **`93.87 ms`**（vs ORT CPU **`2.17×`** / vs ggml CPU **`3.90×`**）；峰值 ION `312.47 MiB` | vs ORT CPU **`Cos=0.999909`**（`max=4.92e-2`）；**`CV84X6=491/0 (100%)`**, `splits=1`；1024 MiB 投毒逐比特一致 | PR #83 |
| 2 | **CV84X6 NPU（`Q8_0` 权重）** | Init `2,271.6 ms` / Cold `128.52 ms` / Hot 中位 **`103.82 ms`**（vs ORT CPU **`1.96×`** / vs ggml CPU **`3.52×`**）；峰值 ION `229.63 MiB` | vs ORT CPU **`Cos=0.999749`**（`max=6.21e-2`）；**`CV84X6=491/0 (100%)`**, `splits=1` | PR #83 |

---

<a id="model-ort-pocket-tts"></a>
### 7.2 Pocket-TTS-English（ONNX）

- **规格与来源**：2,064 节点流式 `seq=1` 英文语音合成模型（12 帧回放 + 完整语音合成，`alba`, `temp=0.0`），`pocket-tts-english-fp32.onnx`（`434 MB`）；来源：[GH](https://github.com/thewh1teagle/onnxruntime-ggml)。

#### 条件 A：单芯 SoC 4 核（对比 ORT CPU 4T `118.24 ms` / ggml CPU 4T F16 `136.71 ms`，最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | **CV84X6 NPU（`F16` 权重）** | Cold `664.59 ms` / Hot 中位 `264.09 ms`（`0.45×` vs ORT CPU；全量 `RTF=3.764` vs ORT `1.862`）；峰值 ION `638.56 MiB` | **`CV84X6=2064/0 (100%)`**, **`splits=1`**；`latent_cos=0.999938`, `audio_cos=0.983268`；1024 MiB 投毒 **84/84 张量逐比特一致** | PR #83 |
| 2 | **CV84X6 NPU（`Q8_0` 权重）** | Cold `579.63 ms` / Hot 中位 `268.48 ms`（`0.44×` vs ORT CPU；全量 `RTF=3.802`）；峰值 ION `332.66 MiB`（省 `306 MiB`） | **`CV84X6=2064/0 (100%)`**, **`splits=1`**；`latent_cos=0.999915`, `audio_cos=0.972803`；1024 MiB 投毒 **84/84 张量逐比特一致** | PR #83 |

> **瓶颈注记**：`pocket-tts` 单步 `seq=1` 场景主要受小张量非权重动态注意力 `MUL_MAT` 与跨步 `CONT` 主机同步回退影响（12 步累计 `cpu_fb=1,786 ms`），已确认为小算子动态 JIT 预期性能边界。

---

<a id="model-ort-silero-vad"></a>
### 7.3 Silero-VAD（ONNX）

- **规格与来源**：含 `If` 控制流的轻量语音活动检测模型，`silero_vad.onnx`（`2.2 MB`）；来源：[GH](https://github.com/snakers4/silero-vad)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| # | 测试场景与口径 | 性能指标 | 精度与一致性 | 来源版本 |
|---:|---|---|---|---|
| 1 | `onnxruntime-ggml` + CV84X6 后端 | Hot `0.86 ms` vs ORT CPU `0.72 ms`（`0.84×`，由 EP 控制流解释器执行） | vs ORT CPU **`Cos=1.000000`**（`max=0.0`）；1024 MiB 投毒逐比特一致 | PR #83 |

---

## 8. 常用复现命令速查

```bash
# 1. 查看多卡设备与实时 ION（零固件初始化）
llama-cli --list-devices

# 2. 单芯 SoC 高并发服务与基准
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 16384 -np 8 -cb --backend-sampling --cache-ram 0 --port 18080
llama-bench -m Qwen3.8-27B-UD-Q4_K_M.gguf -dev CV84X6 -ngl 99 -ub 512 -p 512,2048 -n 128 -r 3 -lm none

# 3. 单芯 PCIe EP 与双芯协同（PP=2 长文 Prefill / TP=2 硬件 C2C 单发射融合）
llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_S.gguf -dev CV84X6:1 -ngl 99 -fa 1 -lm none -c 2048 --cache-ram 0 --port 18082
CV84X6_MULTI_MODE=pp llama-bench -m Qwen3.8-27B-UD-Q4_K_M.gguf -dev CV84X6 -ngl 99 -ub 2048 -p 512,2048 -n 128 -r 3 -lm none
CV84X6_MULTI_MODE=tp llama-bench -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -dev CV84X6 -ngl 99 -fa 1 -p 512,2048 -n 64 -r 2 -lm none
CV84X6_MULTI_MODE=tp llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -dev CV84X6 -ngl 99 -fa 1 -lm none -c 4096 --cache-ram 0 --port 18083

# 4. 离线语音识别与声纹识别（whisper.cpp & llama.cpp libmtmd）
whisper-cli -m ggml-large-v3-turbo-q5_0.bin -f sample.wav
llama-mtmd-cli -m Qwen3-ASR-1.7B-Q8_0.gguf --mmproj mmproj-Qwen3-ASR-1.7B-Q8_0.gguf -ngl 99 --audio sample.wav -p ""
python3 tools/convert_campplus_to_gguf.py --input campplus_cn_common.bin --output campplus_cn_common-F16.gguf --outtype f16

# 5. Diffusion 文生图与联合音视频（stable-diffusion.cpp，ViT VAE 强烈建议加 --attn-type flash）
# 5a. 默认 26–30 GiB ION 单次冷启动（32GB 低 RAM 设备请追加 --mmap 避免 OOM）
sd-cli --diffusion-model minimax_h3_image_pruned-UD-Q4_K_XL.gguf --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --vae minimax_h3_image_vae_fp16.safetensors -W 1024 -H 1024 --steps 6 --seed 42 \
  --offload-to-cpu --mmap --vae-tiling --attn-type flash -p "a silver tabby kitten holding a sign that says sd.cpp" -o out.png
sd-cli -M vid_gen --diffusion-model minimax_h3_fl2va_pruned-Q4_K.gguf --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --vae minimax_h3_video_vae_fp16.safetensors --audio-vae minimax_h3_audio_vae_fp32.safetensors \
  -W 512 -H 288 --video-frames 22 --fps 24 --steps 8 --seed 42 \
  --offload-to-cpu --mmap --vae-tiling --attn-type flash -p "a silver tabby cat surfing an ocean wave" -o out.avi

# 5b. 64GB EVB（50 GiB ION）全常驻 sd-server 真热启动（关闭 --offload-to-cpu，512² ~8s / 1024² ~24s / T2VA ~37s）
sd-server --diffusion-model minimax_h3_image_pruned-UD-Q4_K_XL.gguf --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --vae minimax_h3_image_vae_fp16.safetensors --vae-tiling --attn-type flash --conditioning-cache-size 0 --listen-port 18085
```
