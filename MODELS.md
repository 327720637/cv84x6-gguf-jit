# MODELS.md — 已测开源社区模型全景目录、性能与精度档案

本文档统一登记 **`cv84x6-gguf-jit`**（零改动上游 `llama.cpp v1.3.0` / `whisper.cpp` / `stable-diffusion.cpp` / `0xShug0/audio.cpp` / `OpenBMB/llama.cpp-omni` 及 `onnxruntime-ggml` + 外置动态插件 `libggml-cv84x6.so`）在 **CV84X6（BM1684X2）** 硬件上已正式实测通过的全部开源社区模型。

> **登记规范（同步固化于 [`AGENTS.md`](AGENTS.md) §5.4）**：
> 1. **全量登记**：凡正式完成真机性能与精度验收的开源社区模型，均按「总览表 → 模型大类分章 → 模型独立小节」结构登记于此。
> 2. **同模型 × 同条件 最多 5 条正式记录**：同一模型在同一部署条件（如 `单芯 SoC 4 核`、`单芯 PCIe EP 4 核`、`双芯 PP=2`、`双芯 TP=2`、`多模态 / MTP`、`1/2/4 核切核` 等；不同条件独立计数）下，最多保留 **5 条**正式性能与精度记录；超出时滚动保留最新、最具代表性的正式版本。
> 3. **严格多列原子化展示（禁止单格堆砌）**：禁止使用笼统的「性能指标」「精度与一致性」合并大列，禁止在一个单元格内塞入多组无关数据或长段描述；必须按大类拆分为独立数据列（一格一指标，缺失项填 `—`），架构说明与长注记统一放在小节导语或表下注记。
> 4. **拒绝消融与开发临时数据**：开发期消融实验、单算子微基准与临时调试数据不录入本文档（相关工程结论归档至 [`skills/performance-optimization/SKILL.md`](skills/performance-optimization/SKILL.md) 或 `docs/`）。
> 5. **统一测试口径**：除非另行注明，均为 Release 正式模式（关闭 `CV84X6_POISON_ION_MIB`、关闭跨请求前缀缓存 `--cache-ram 0`、`fallback = 0`）；投毒一致性均在独立校验轮次以 `CV84X6_POISON_ION_MIB=1024` 实测通过。

---

<a id="glossary"></a>
## 0. 术语、缩写与测试条件说明

### 0.1 硬件形态、并行拓扑与内存缩写

| 缩写 / 标记 | 完整名称 | 核心含义与测试条件 |
|---|---|---|
| `SoC` / `dev 0` | 片上直连模式 | 主芯片本地直连 NPU，支持零拷贝 `mmap`（默认设备 `dev 0`） |
| `PCIe EP` / `dev 1` | PCIe 加速卡模式 | 主机经 PCIe 下发任务与权重（如 `dev 1`，禁 `mmap`） |
| `1c` / `2c` / `4c` | 物理运行核数 | `CV84X6_CORE_LIST` 指定核宽（默认 `4c=0,1,2,3`、`2c=0,1`、`1c=3`） |
| `PP=2` | 流水线并行 | 按层切分两芯 + 异步微批流水，主提长文 Prefill 吞吐与大权重分担 |
| `TP=2` | 张量并行 | 层内按列/行切分两芯 + AllReduce，同时加速 Prefill 与 Decode |
| `C2C=1` / `C2C=0` | 片间通信方式 | `C2C=1` 启用硬件 CDMA C2C AllReduce 融合（`ar_pct=0.0%`）；`C2C=0` 回退 Host |
| `FORCE_HOST_XFER=1` | 强制 Host 中转 | 关闭直连映射，模拟无 C2C 的纯 `2× PCIe EP` 通用兼容路径 |
| `-sm layer` | 原生按层拆分 | 上游 `llama.cpp` 原生跨设备拆分（无微批流水线，仅作对照） |
| `ION` / `peak_ion` | NPU 设备显存 | `memory_edit` 划分的 NPU 专用内存池；`post_ion=0 B` 表示退出零泄漏 |
| `VmHWM` / `RSS` | Host 物理内存 | Linux 进程物理内存历史峰值 / 当前常驻内存集 |

<a id="glossary-metrics"></a>
### 0.2 性能计时与吞吐指标口径

| 适用前端 | 缩写 / 标记 | 单位 | 计时边界与含义 |
|---|---|---|---|
| LLM (`llama.cpp`) | `pp512` / `pp2K` / `pp4K` / `pp8K` | `t/s` | Prompt Processing 预填充吞吐，数字为输入 token 数 |
| LLM (`llama.cpp`) | `tg64` / `tg96` / `tg128` | `t/s` | Text Generation 逐 token 解码吞吐；未注 `d=` 默认空历史 `d=0` |
| LLM (`llama.cpp`) | `d=0 / 2K / 4K / 8K` | tok | `llama-bench -d` 前置上下文深度（Decode 前 KV 已有历史长度） |
| LLM (`llama.cpp`) | `TTFT` / `TPS` | `s` / `t/s` | 首字延迟（含请求处理与 Prefill）/ 解码生成速率 |
| LLM (`llama.cpp`) | `B=1..8` / `S_PP` / `S_TG` / `S` | `t/s` | 并发路数 / 聚合 Prefill / 聚合 Decode / 合并总吞吐 |
| LLM (`llama.cpp`) | `1K+128` / `256+32` | tok | 负载规格「输入长度 + 输出长度」；`-ub` 为微批大小、`-fa` 为 FlashAttention |
| Diffusion (`sd.cpp`) | `sd-cli` 冷启动 E2E | `s` | 单次冷进程总墙钟：含磁盘冷读全量权重 + 搬运 + 首轮 JIT + 推理 + 落盘 |
| Diffusion (`sd.cpp`) | `sd-server` 热启动 E2E | `s` | 常驻全权留驻 ION（关 offload）新 prompt 端到端耗时：0 读盘、0 搬运、0 重编 |
| Diffusion (`sd.cpp`) | `DGL E2E` / `HTTP wall` | `s` | 纯推理链路墙钟（不含冷读盘）/ 含网络与 PNG/AVI 封装总耗时 |
| Diffusion (`sd.cpp`) | `TE` / `DiT` / `FL2VA` / `VAE` | `s` | 文本编码器 / 图像扩散主干 / 音视频主干 / 图像、视频或音频解码器 |
| Diffusion (`sd.cpp`) | `s/it` / `it/s` / `tiles` | `s` / 步/s | 稳态单步耗时 / 单步速率 / `--vae-tiling` 分块瓦片数 |
| ASR / 声纹 / 向量 / ONNX | `RTF` | 无量纲 | 实时率 = `推理耗时 ÷ 音频时长`（越小越快，如 `0.068` ≈ `14.7×` 实时） |
| ASR / 声纹 / 向量 / ONNX | `vec/s` / `pairs/s` / `items/s` | 条/s | 每秒向量数 / 重排对数 / 文档数 |
| ONNX (`ort-ggml`) | `Init` / `Cold` / `Hot` | `ms` | 会话初始化 / 首次推理（含编译）/ 热态中位耗时；`splits=1` 表示单整图 |

### 0.3 精度、一致性与系统健康缩写

| 缩写 / 标记 | 评测依据 | 判定标准 |
|---|---|---|
| `PPL` / `ΔPPL` | `wiki.test.raw`（`Nc` 为 chunk 数） | 困惑度越低越好；相对 CPU/CUDA 的偏差百分比 |
| `Cos` / `Top1` / `EXACT` | logits 或特征向量 | 余弦相似度（越近 1.0 越好）/ 贪心首候选命中 / 多路逐 token 一致 |
| `PSNR` / `SSIM` / `MaxDiff` | 图像/视频像素域 | 峰值信噪比（`inf dB` 逐像素一致）/ 结构相似度 / 最大通道像素差 |
| `CER` / `WER` / `RMS` | 语音转写与波形 | 中文字符错率 / 英文词错率（`0%` 逐字一致）/ 音频能量均方根 |
| `Spearman` / `rank_eq` | 重排打分 | 斯皮尔曼秩相关系数 / 排序结果完全一致比例 |
| `投毒` (`1024 MiB`) | `CV84X6_POISON_ION_MIB=1024` | 预填 `0x7FFF7FFF` 脏显存后与干净启动 SHA-256 逐字节一致 |
| `fallback=0` / `0 OOM` | 全链路运行统计 | 零算子回退 CPU / 零内存溢出 / `mbox timeout=0` |

### 0.4 常见模型架构缩写速查

- **`GDN`**（Gated DeltaNet 线性注意力）、**`FA`**（Full Attention）、**`SWA`**（Sliding Window Attention）、**`NoPE`**（无位置编码）、**`GQA`**（Grouped-Query Attention）。
- **`MoE` / `E256/k8`**（稀疏混合专家，如 256 选 Top-8）、**`HC`**（Hyper-Connections）、**`QSA`**（查询共享稀疏注意力）、**`PLE`**（0-ION Host 逐层嵌入表）、**`GDP`**（Gated DeltaProduct）、**`MXFP4` / `NVFP4`**（原生 4-bit 浮点专家无损量化，`MXFP4` 支持 `TPU+VPP` 双堆 ION，`NVFP4` 为 `gs=16` E2M1 + UE4M3）、**`Loop`**（循环权重共享 Transformer + `attn_res` 深度残差混合）。
- **`MTP`**（多 token 投机解码头）、**`ViT`**（视觉编码器）、**`TDNN` / `FCM` / `StatsPool`**（声纹时延网络与统计池化）、**`T2I` / `T2VA`**（文生图 / 文生音视频）。

---

## 1. 总体模型总览（共 73 款已实测模型）

> 点击「模型」列跳转至独立专项小节。

| # | 模型 | 类别 | 前端 | 架构 | 参数量 | 已测权重与大小 | 开源源链接 | 已测形态 |
|---:|---|---|---|---|---|---|---|---|
| 1 | [**Qwen3.5-4B**](#model-qwen35-4b) | LLM (Hybrid) | `llama.cpp` | `qwen35` (24×GDN+8×FA) | 4B | `Q4_K_M` (`2.55 GiB`) + ViT | [HF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) | SoC / EP / 双芯 / ViT / 切核 |
| 2 | [**Qwen3.5-9B**](#model-qwen35-9b) | LLM (Hybrid) | `llama.cpp` | `qwen35` (24×GDN+8×FA) | 9B | `Q4_K_M` (`5.29 GiB`) + ViT | [HF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF) | SoC / ViT |
| 3 | [**Qwen3.8-27B**](#model-qwen38-27b) | LLM (Hybrid) | `llama.cpp` | `qwen35` (48×GDN+16×FA) | 27B | `UD-Q4_K_M` (`15.43 GiB`) | [HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | SoC / EP / PP=2 / TP=2 |
| 4 | [**Qwen3.6-35B-A3B**](#model-qwen36-35b-a3b) | LLM (MoE) | `llama.cpp` | `qwen35moe` (E256/k8) | 35B / A3B | `UD-Q4_K_S/M` (`19.5/20.6 GiB`) | [HF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF) | SoC / EP / PP=2 / TP=2 / ViT |
| 5 | [**Qwen4-35B-A3B**](#model-qwen4-35b-a3b) | LLM (MoE) | `llama.cpp` | `qwen4exp` (HC+QSA+PLE) | 35B / A3B | `UD-Q4_K_M` (`32.77 GiB`) | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) | SoC / PP=2 / TP=2 |
| 6 | [**MiniCPM5-1B**](#model-minicpm5-1b) | LLM (Dense) | `llama.cpp` | Dense + `attn_gate` | 1B | `Q4_K_M` (`656 MiB`) | [HF](https://huggingface.co/openbmb/MiniCPM5-1B) | SoC |
| 7 | [**MiniCPM5-2B**](#model-minicpm5-2b) | LLM (Dense) | `llama.cpp` | Dense + `attn_gate` | 2B | `Q4_K_M` (`1.45 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM5-2B) | SoC |
| 8 | [**MiniCPM5-15B-A2.5B**](#model-minicpm5-15b-a25b) | LLM (MoE) | `llama.cpp` | Dense+MoE (`E160/k16`) | 15B / A2.5B | `Q4_K_M` (`8.49 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | SoC / 切核 |
| 9 | [**OLMoE-1B-7B**](#model-olmoe-1b-7b) | LLM (MoE) | `llama.cpp` | `olmoe` (`E64/k8`) | 7B / A1B | `Q4_K_M` (`3.92 GiB`) | [HF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF) | SoC |
| 10 | [**LFM2-1.2B**](#model-lfm2-12b) | LLM (Hybrid) | `llama.cpp` | 10×ShortConv + 6×GQA | 1.2B | `Q4_K_M` (`697 MiB`) | [HF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF) | SoC / 切核 |
| 11 | [**Llama-3.2-3B-Instruct**](#model-llama-32-3b) | LLM (Dense) | `llama.cpp` | `llama` (Normal RoPE) | 3B | `Q4_K_M` (`1.87 GiB`) | [HF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) | SoC |
| 12 | [**Qwen2.5-3B-Instruct**](#model-qwen25-3b) | LLM (Dense) | `llama.cpp` | `qwen2` (QKV Bias) | 3B | `Q4_K_M` (`1.95 GiB`) | [HF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) | SoC |
| 13 | [**Qwen3-0.6B**](#model-qwen3-06b) | LLM (Dense) | `llama.cpp` | `qwen3` (QK-Norm) | 0.6B | `Q4_K_M` (`373 MiB`) | [HF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | SoC / PP=2 / TP=2 |
| 14 | [**Qwen3-8B**](#model-qwen3-8b) | LLM (Dense) | `llama.cpp` | `qwen3` (36L QK-Norm) | 8.19B | `Q4_K_M` (`4.68 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-8B-GGUF) | SoC / 切核 |
| 15 | [**Muse-Glimmer-1.5-30B**](#model-muse-glimmer-15-30b) | LLM (Hybrid) | `llama.cpp` | 52L 3:1 SWA+NoPE 4-Norm | 27.85B | `UD-Q4_K_XL` (`14.61 GiB`) | [HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Muse-Glimmer-1.5-30B-GGUF) | SoC / PP=2 / TP=2 / 切核 |
| 16 | [**NemoChonk-Nano-95B**](#model-nemochonk-nano-95b-a7b) | LLM (MoE) | `llama.cpp` | Linear-HC+GDP+MXFP4 | 95.2B / A6.7B | `UD-Q4_K_XL` (`49.72 GiB`) | [HF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | SoC (64GB 双堆) |
| 17 | [**LFM2.5-24B-A2B**](#model-lfm25-24b-a2b) | LLM (MoE) | `llama.cpp` | `lfm2moe` (30×SC+10×GQA, E64/k4) | 24.0B / A2.45B | `Q4_K_M` (`13.53 GiB`) | [HF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) | SoC / 8K 长文 / 切核 |
| 18 | [**Spark-X2.6-4B**](#model-spark-x26-4b) | LLM (Hybrid) | `llama.cpp` | `spark2_5` (36L 3:1 SWA+Full, 标量 `attn_gate`) | 4.45B | `Q4_K_M` (`3.30 GiB`) | [HF](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) | SoC / 8K 长文 / 切核 |
| 19 | [**Inkling-2-Mini**](#model-inkling-2-mini) | LLM (Loop MoE + VLM) | `llama.cpp` | `inkling2_loop` (24L×3 Loop + `attn_res` + `NVFP4 E128/k8`) | 26.1B | `UD-Q4_K_M` (`15.47 GiB`) + ViT (`0.60 GiB`) | [HF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | SoC (32G 单芯) / VQA / 切核 |
| 20 | [**Tencent Hy-MT2-7B**](#model-hy-mt2-7b) | LLM (Dense 翻译) | `llama.cpp` | `hunyuan-dense` (Post-RoPE QK-Norm) | 7.50B | `Q4_K_M` (`4.30 GiB`) | [HF](https://huggingface.co/tencent/Hy-MT2-7B-GGUF) | SoC (16G 单芯) / 8K 长文 / 切核 |
| 21 | [**Tencent Hy-MT3-30B-A3B**](#model-hy-mt3-30b-a3b) | LLM (MoE 翻译) | `llama.cpp` | `hy_v3` (`E128/k8` + BF16 共享专家/`lm_head`) | 30.06B / A3B | `Q4_K_M` (`18.16 GiB`) | [HF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy-MT3-30B-A3B-GGUF) | SoC (32G 单芯) / 8K 长文 / 切核 |
| 22 | [**LiquidAI LFM3-1.7B**](#model-lfm3-17b) | LLM (Hybrid) | `llama.cpp` | `lfm3` (13×SC `L=7` + 11×SWA/Full GQA + `attn_gate` + 4-Norm) | 1.7B | `Q4_K_M` (`1.02 GiB`) | [HF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) · [MS](https://www.modelscope.cn/models/LiquidAI/LFM3-1.7B-GGUF) | SoC / 8K 长文 / 切核 |
| 23 | [**Aion-1.0-Instruct-2.3B**](#model-aion-10-23b) | LLM (Hybrid) | `llama.cpp` | `aion` (28L 并行 ShortConv+SWA(sinks) 线性插值 + ReLU² + 4-Norm) | 2.3B | `Q4_K_M` (`1.46 GiB`) | [HF](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF) | SoC / 8K 长文 / 切核 |
| 24 | [**Quark-150M-1M-RL**](#model-quark-150m) | LLM (Hybrid) | `llama.cpp` | `quark` (16L 1M 长文跨层门控 Value Residual + 异构 RoPE) | 150M | `Q8_0`/`Q4_K_M` (`243/181 MiB`) | [HF](https://huggingface.co/empero-ai/Quark-150M-1M-RL-GGUF) | SoC / 8K 长文 / 切核 |
| 25 | [**OpenAI gpt-oss-20b**](#model-gpt-oss-20b) | LLM (MoE) | `llama.cpp` | `gpt-oss` (24L 1:1 SWA+Full + `SWIGLU_OAI` + `attn_sinks` + `E32/k4 MXFP4`) | 20.9B / A3.6B | `MXFP4` (`11.28 GiB`) | [HF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) · [MS](https://www.modelscope.cn/models/ggml-org/gpt-oss-20b-GGUF) | SoC (32G) / TP=2 / PP=2 / 8K 长文 / 切核 |
| 26 | [**MiniCPM-V-4.7-35B-A3B**](#model-minicpm-v-47-35b-a3b) | VLM (MoE) | `llama.cpp` | `qwen35moe` (`E256/k8`) | 35B / A3B | `Q4_K_M` (`19.71 GiB`) + ViT | [HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf) | SoC / TP=2 / ViT / 切核 |
| 27 | [**MiniCPM-V-4.7-1B**](#model-minicpm-v-47-1b) | VLM (Hybrid) | `llama.cpp` | GDN+FA + ViT/Resampler | 1B | `Q4_K_M` (`641 MiB`) + ViT | [HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) | SoC / ViT / 切核 |
| 28 | [**Gemma-4-E2B-it**](#model-gemma4-e2b) | Omni (V+A+T) | `llama.cpp` | `gemma4` (4-Norm+PLE) | E2B | `Q4_0/Q4_K_M/Q8_0` (`2.6–4.6G`) | [HF: ggml](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) | SoC / V+A / MTP / 切核 |
| 29 | [**Gemma-4-E4B-it**](#model-gemma4-e4b) | Omni (V+A+T) | `llama.cpp` | `gemma4` (4-Norm+PLE) | E4B | `Q4_0/Q4_K_M/Q8_0` (`4.3–7.5G`) | [HF: ggml](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) | SoC / V+A / MTP |
| 30 | [**Gemma-4-12B-it**](#model-gemma4-12b) | Omni (V+A+T) | `llama.cpp` | `gemma4` (48L 5:1 SWA+Full) | 11.9B | `Q4_K_M` (`6.63 GiB`) + `mmproj` | [HF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | SoC / V+A / 切核 |
| 31 | [**Gemma-4-26B-A4B-it**](#model-gemma4-26b-a4b) | VLM (MoE) | `llama.cpp` | `gemma4` (并行 Dense+MoE `E128/k8`) | 25.2B / A3.8B | QAT `Q4_0` (`13.45 GiB`) + ViT | [HF: google](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | SoC / TP=2 / ViT / 切核 |
| 32 | [**Gemma-4-31B-it**](#model-gemma4-31b) | VLM (Dense + MTP) | `llama.cpp` | `gemma4` (60L 5:1 SWA+Full + 4L 外部 KV MTP) | 30.7B | QAT `Q4_0` (`16.44 GiB`) + ViT + MTP | [HF: google](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) | SoC / ViT / MTP / 切核 |
| 33 | [**Qwen3-VL-8B-Instruct**](#model-qwen3-vl-8b) | VLM (Dense) | `llama.cpp` | `qwen3vl` (36L + 27L ViT + DeepStack) | 8.2B | `Q4_K_M` (`4.68 GiB`) + ViT (`1.08 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) | SoC / ViT / 切核 |
| 34 | [**Qwen3-VL-4B-Instruct**](#model-qwen3-vl-4b) | VLM (Dense) | `llama.cpp` | `qwen3vl` (36L + ViT) | 4B | `Q4_K_M` (`2.33 GiB`) + ViT (`0.42 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) | SoC / ViT / 切核 |
| 35 | [**MedGemma-2-E4B-it**](#model-medgemma-2-e4b) | Omni (V+A+T 医疗) | `llama.cpp` | `gemma4` (42L 4-Norm+PLE + `gemma4v/4a`) | E4B | `Q4_K_M` (`5.26 GiB`) + `mmproj` | [HF: ggml](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF) | SoC / V+A / 切核 |
| 36 | [**MedGemma-2-26B-A4B-it**](#model-medgemma-2-26b-a4b) | VLM (MoE 医疗) | `llama.cpp` | `gemma4` (并行 Dense+MoE `E128/k8` `Q5_0`) | 26B / A4B | `Q4_K_M` (`15.27 GiB`) + `mmproj` | [HF: ggml](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF) | SoC (32G) / TP=2 / PP=2 / ViT / 切核 |
| 37 | [**LiquidAI LFM3-VL-2B**](#model-lfm3-vl-2b) | VLM (Hybrid) | `llama.cpp` | `lfm3` + `lfm3vl` (14L Hybrid Conv2D+GQA ViT + 2×2 Merger) | 2B (1.7B+189M) | `Q4_K_M` (`1.02 GiB`) + `mmproj` (`BF16`/`Q8_0`) | [HF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) | SoC / ViT / VQA+OCR / 切核 |
| 38 | [**OpenBMB MiniCPM-o 5.5**](#model-minicpm-o-55) | Omni (1Hz 全双工) | `llama.cpp-omni` | 3D GDN MoE (`E256/k8`) + SigLIP + Whisper APM + TTS + DiT/HiFT | 35B/A3B + 全模态 | 官方 Q4 10 件套 (`23.83 GiB`) | [HF](https://huggingface.co/openbmb/MiniCPM-o-5_5) · [HF GGUF](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) · [GH](https://github.com/OpenBMB/llama.cpp-omni) | SoC (64G) / 单工 / 1Hz 全双工 / FC / 切核 |
| 39 | [**PaddlePaddle PaddleOCR-VL-1.8**](#model-paddleocr-vl-18) | VLM (文档 OCR) | `llama.cpp` | `paddleocr` (18L M-RoPE + 27L 动态 NaViT + 双 Post-LN + `2×2 pixel_unshuffle`) | 0.9B (467M+439M) | 原生 `BF16` (`893+841 MiB`) / `Q8_0` / `Q4_K_M` | [HF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF) · [MS](https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8-GGUF) | SoC / OCR·表格·公式 / 切核 |
| 40 | [**LiquidAI LFM3-Audio-2B**](#model-lfm3-audio-2b) | Omni (S2S / ASR / TTS) | `llama.cpp` | `lfm3` + `lfm3a` (17L 流式音频编码) + `lfm3a-gen` (3D Depthformer + FSQ 24kHz Codec) | 2B (1.73B+音频) | `Q4_K_M` (`1.02 GiB`) + `mmproj` (`BF16`/`Q8_0`) | [HF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | SoC (16G) / ASR / TTS / S2S / 切核 |
| 41 | [**Qwen3-Embedding-0.6B**](#model-qwen3-embedding-06b) | Embedding | `llama.cpp` | Causal `LAST` | 0.6B | `Q8_0` (`610 MiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | SoC |
| 42 | [**Qwen3-Reranker-0.6B**](#model-qwen3-reranker-06b) | Reranker | `llama.cpp` | Causal `RANK` | 0.6B | `Q8_0/BF16` (`0.61/1.12 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | SoC |
| 43 | [**WeMM-Embedding-Omni-0.9B**](#model-wemm-embedding-omni-09b) | Embedding | `llama.cpp` | Omni `LAST` + ViT | 0.9B | `Q8_0` (`1.18 GiB`) + ViT | [HF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF) | SoC / 多模态 |
| 44 | [**BGE-M3**](#model-bge-m3) | Embedding | `llama.cpp` | 24L Bidir BERT `CLS` | 568M | `Q8_0` (`605 MiB`) | [HF](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF) | SoC / 切核 |
| 45 | [**Nomic-Embed-Text-v1.5**](#model-nomic-embed-v15) | Embedding | `llama.cpp` | 12L Nomic-BERT `MEAN` | 137M | `Q8_0` (`139 MiB`) | [HF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | SoC / 切核 |
| 46 | [**Qwen3-Embedding-4B**](#model-qwen3-embedding-4b) | Embedding | `llama.cpp` | `qwen3` (36L Causal `LAST`, `d=2560`) | 4B | `Q8_0` (`3.99 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-4B-GGUF) | SoC (16G) / `-kvu` / 切核 |
| 47 | [**Qwen3-Embedding-8B**](#model-qwen3-embedding-8b) | Embedding | `llama.cpp` | `qwen3` (36L Causal `LAST`, `d=4096`) | 8B | `Q8_0` (`7.49 GiB`) | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-8B-GGUF) | SoC (16G) / `-kvu` / 切核 |
| 48 | [**BGE-Reranker-v2-M3**](#model-bge-reranker-v2-m3) | Reranker | `llama.cpp` | 24L Bidir XLM-RoBERTa `RANK` | 568M | `Q8_0` (`606 MiB`) | [HF](https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF) · [MS](https://www.modelscope.cn/models/gpustack/bge-reranker-v2-m3-GGUF) | SoC (16G) / 16 组重排 / 切核 |
| 49 | [**Whisper-Tiny**](#model-whisper-tiny) | ASR | `whisper.cpp` | 4L Enc + 4L Dec | 39M | `F16/Q8_0` (`74/42 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC |
| 50 | [**Whisper-Base**](#model-whisper-base) | ASR | `whisper.cpp` | 6L Enc + 6L Dec | 74M | `F16/Q8_0` (`141/78 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC |
| 51 | [**Whisper-Large-v3-Turbo**](#model-whisper-large-v3-turbo) | ASR | `whisper.cpp` | 32L Enc + 4L Dec | 809M | `Q5_0/Q8_0` (`547/834 MiB`) | [HF](https://huggingface.co/ggerganov/whisper.cpp) | SoC / 切核 |
| 52 | [**Qwen3-ASR-1.7B**](#model-qwen3-asr-17b) | ASR (LLM) | `llama.cpp` | `qwen3a` + Qwen3-1.7B | 1.7B+ | `Q8_0` (`2.00 GiB`) + `mmproj` | [HF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) | SoC / 切核 |
| 53 | [**CAM++**](#model-campplus) | 声纹识别 | `llama.cpp` | FCM + TDNN + StatsPool | ~7M | `F16` (`13.6 MiB`) | [HF: FunASR](https://huggingface.co/funasr/campplus) · [HF: Chatterbox](https://huggingface.co/ggml-org/chatterbox-GGUF) | SoC / 切核 |
| 54 | [**Cohere Transcribe 2.0**](#model-cohere-transcribe-2) | ASR (Enc-Dec) | `llama.cpp` | `cohere_asr_v2` (48L Conformer + 8L RoPE/QK-Norm) | 2.1B | `Q8_0` (`2.11 GiB` 合计) | [HF](https://huggingface.co/ggml-org/cohere-transcribe-2.0-GGUF) | SoC / 中英多时长 / 切核 |
| 55 | [**Stable Diffusion 1.5**](#model-sd-15) | Diffusion T2I | `sd.cpp` | CLIP + 2D UNet + VAE | ~0.9B | `F16` (`1.99 GiB`) | [HF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF) | SoC / 切核 |
| 56 | [**Z-Image-Turbo**](#model-z-image-turbo) | Diffusion T2I | `sd.cpp` | 6B DiT + Qwen3-4B + AE | 6B+ | `Q4_K_M` (`6.23 GiB` 合计) | [HF: DiT](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) · [HF: VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | SoC / 切核 |
| 57 | [**MiniMax-H3-Image**](#model-minimax-h3-image) | Diffusion T2I | `sd.cpp` | 50L DiT + 32B TE + 24L VAE | 50L+ | `UD-Q4_K_XL` (`30.74 GiB` 合计) | [HF: DiT](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) · [HF: TE](https://huggingface.co/unsloth/MiniMax-H3-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | SoC 冷/热/32G / 切核 |
| 58 | [**MiniMax-H3 (T2VA)**](#model-minimax-h3-t2va) | Diffusion T2VA | `sd.cpp` | 50L FL2VA + 36L/Audio VAE | 50L+ | `Q4_K` (`33.07 GiB` 合计) | [HF](https://huggingface.co/unsloth/MiniMax-H3-GGUF) | SoC 冷/热/32G / 切核 |
| 59 | [**Qwen-Image-2.1-Turbo**](#model-qwen-image-21-turbo) | Diffusion T2I / Edit / RGBA | `sd.cpp` | Prefix-DiT + Qwen3-VL-8B + 16×RGBA VAE | 7.1B+ | `Q4_K_M` (`10.30 GiB` 合计) | [HF: DiT](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) · [HF: TE](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | SoC 32G热/16G冷 / Edit / RGBA / 切核 |
| 60 | [**FLUX.3 Image Klein**](#model-flux3-image-klein) | Diffusion T2I / Edit | `sd.cpp` | Flow-Map DiT + Qwen3-VL-4B + FLUX.2 VAE | 6B+ | `Q4_K_M` (`6.06 GiB` 合计) | [HF: DiT](https://huggingface.co/unsloth/flux-3-image-klein-GGUF) · [HF: TE](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/flux2-dev) | SoC 16G全常驻 / Edit / 切核 |
| 61 | [**Wan2.2-TI2V-5B**](#model-wan22-ti2v-5b) | Diffusion T2V / I2V | `sd.cpp` | 5B 3D DiT + UMT5-XXL (T5 RelBias) + 3D VAE | 5B+ | `Q4_K_M` (`7.91 GiB` 合计) | [HF: DiT/VAE](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) · [HF: UMT5](https://huggingface.co/city96/umt5-xxl-encoder-gguf) | SoC 32G常驻/16G offload / T2V / I2V / 切核 |
| 62 | [**Lightricks LTX-2.5**](#model-ltx-25) | Diffusion T2VA / I2VA | `sd.cpp` | 22B 跨音视频 DiT + Gemma4-12B TE + 3D/Audio VAE | 22B+12B | `Q4_K_M` (`22.74 GiB` 合计) | [HF](https://huggingface.co/unsloth/LTX-2.5-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/LTX-2.5-GGUF) | SoC 64G全常驻/32G offload / T2VA / I2VA / 切核 |
| 63 | [**Qwen-Image-Edit-2511**](#model-qwen-image-edit-2511) | Diffusion Edit (多图指令编辑) | `sd.cpp` | 60L MMDiT (`zero_cond_t` 双分支掩码调制) + Qwen2.5-VL-7B TE/ViT + 16ch VAE | 20.4B+7B | `Q4_K_M` (`17.82 GiB` 合计) | [HF: DiT](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen-Image-Edit-2511-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) | SoC 64G常驻/32G offload / 单·双图编辑 / 切核 |
| 64 | [**Kokoro-82M**](#model-kokoro-82m) | TTS | `audio.cpp` | 轻量端到端中文 TTS (`AudioConv1D`+BiLSTM) | 82M | `Q8_0` (`0.177 GiB`) | [HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 超长句 / 切核 / 投毒 |
| 65 | [**Qwen3-TTS-12Hz-1.7B**](#model-qwen3-tts-17b) | LLM-TTS | `audio.cpp` | Qwen3 Talker + 12Hz Vocoder (`Snake1D`) | 1.7B | `Q8_0` (`2.624 GiB`) | [HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 切核 |
| 66 | [**IndexTTS-2.5**](#model-indextts-25) | Voice Clone | `audio.cpp` | GPT + `wav2vec2bert` + S2Mel DiT + BigVGAN | 3.3B | `Q8_0` (`3.262 GiB`) | [HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 零样本克隆 / 切核 |
| 67 | [**ACE-Step 1.5 Turbo**](#model-ace-step-15) | Music Diffusion | `audio.cpp` | Text + 8-Step DiT + Oobleck 48kHz Stereo VAE | ~5.8B | `Q8_0` (`5.761 GiB`) | [HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 切核 |
| 68 | [**Zyphra ZONOS3-Mini**](#model-zonos3-mini) | 44.1kHz TTS / Clone | `audio.cpp` | 11L GDN+GQA+AttnRes+10L Latent MoE (`E64/k2`) + KEEP-2 | ~1.1B | `PTQ` (`1.08 GiB` 三件套) | [HF](https://huggingface.co/Zyphra/ZONOS3-Mini) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 流式 / 克隆 / 韵律 / 切核 |
| 69 | [**Parakeet-TDT-0.6B-v3**](#model-parakeet-tdt-06b-v3) | 25-Lang ASR | `audio.cpp` | 24L FastConformer-TDT (词级时间戳) | 0.6B | `Q8_0` (`0.853 GiB`) | [HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 离线 / 长音频 / 流式 / 切核 |
| 70 | [**Nemotron-3.5-ASR-Streaming-0.6B**](#model-nemotron-35-asr) | 121-Lang 流式 ASR | `audio.cpp` | 24L Cache-Aware FastConformer + 2L RNN-T | 0.6B | `Q8_0` (`888 MiB`) | [HF](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) · [HF GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp) | SoC / 离线 / 320ms 流式 / 切核 |
| 71 | [**BGE-Small-en-v1.5 (ONNX)**](#model-ort-bge-small) | ONNX Encoder | `ort-ggml` | 12L BERT (623 nodes) | 33M | `ONNX` (`127 MB`, F16/Q8_0) | [HF](https://huggingface.co/BAAI/bge-small-en-v1.5) | SoC |
| 72 | [**Pocket-TTS-English (ONNX)**](#model-ort-pocket-tts) | ONNX TTS | `ort-ggml` | 2064-node 流式 `seq=1` | ~100M | `ONNX` (`434 MB`, F16/Q8_0) | [GH](https://github.com/thewh1teagle/onnxruntime-ggml) | SoC |
| 73 | [**Silero-VAD (ONNX)**](#model-ort-silero-vad) | ONNX VAD | `ort-ggml` | 轻量 `If` 控制流 VAD | ~0.5M | `ONNX` (`2.2 MB`) | [GH](https://github.com/snakers4/silero-vad) | SoC |

---

## 2. 大语言模型与稀疏 MoE（LLM — Dense / Hybrid / Sparse MoE）

> **口径注记**：`llama-bench` 未注 `d=` 均在空历史 `d=0` 测得；全章如无特注均为 `fallback=0`。术语定义见 [§0](#glossary)。

<a id="model-qwen35-4b"></a>
### 2.1 Qwen3.5-4B

- **规格与来源**：`qwen35`（32L：24×GDN + 8×FA，4B），`Qwen3.5-4B-Q4_K_M.gguf`（`2.553 GiB`）+ `mmproj-BF16.gguf`；单芯静态 / 峰值 ION（`-c 9728`）：`3.60 / 4.75 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与服务（最多 5 条）
| 版本 | 工具 / 口径 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (ΔPPL) | Cos / Top1 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #73 | `llama-bench` (`-ub 512 -lm none`) | 2,272.90 | 2,215.71 | 34.92 | 8.2593 (32c, 0%) | `849/849` 一致 | PASS |
| PR #31 | `llama-server` (`512+128`) | TTFT `0.267 s` | — | 34.15 | 13.1260 (+0.25% vs CUDA) | `cos512 0.99987` / `64/64` | PASS |
| PR #31 | `llama-server` (`2K+128`) | TTFT `0.994 s` | — | 32.91 | 70 题 `64/70 (91.4%)` | BF16 对照 `66/70` | PASS |
| PR #31 | `llama-server` (`8K+128`) | TTFT `4.145 s` | — | 31.46 | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（最多 5 条）
| 版本 | 工具 / 负载 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #73 | `batched-bench` (`256+32`, `-c 4096`) | — | — | — | **204.06** | 1,906.94 | `849/849` 一致 |
| PR #35 | `batched-bench` (`1K+128`, `-c 9728`) | 34.61 | 65.56 | 118.31 | **197.89** | 2,215.73 | `fallback=0` |
| PR #35 | `llama-server` (`-np 8 -cb`, `1K+128`) | — | — | — | 117.39 | — | `8/8 EXACT` |

#### 条件 B：单芯 PCIe EP 4 核（`dev 1`，最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | 占 SoC 比 | PPL / 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PR #68/#69 | `llama-bench` (`-lm none`) | 2,143.74 | 2,098.11 | 34.07 | — | — | — | 96%–98% | PPL `10.1094` (`0.00%`), 投毒 PASS |
| PR #69 | `batched-bench` (`256+32`) | — | — | 30.66 | 56.44 | 102.93 | **179.42** | 94.2%–96.2% | `dev 0` 零触碰 |
| PR #68 | `llama-server` (`2.6 GiB RAM`) | — | — | 31.24 | — | — | — | — | EP ION `3,213 MiB`, `VmHWM 709 MiB` |

#### 条件 C：双芯协同（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 / 参数 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 加速比 | PPL (ΔPPL) | 通信 / 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #69 | Dual `PP=2` (`-ub 2048, C=256`) | 2,967.74 | **3,176.20** | 33.59 | `pp2K 1.483×` | 11.1140 (`0.0009%`) | 双卡投毒 PASS |
| PR #69/#84 | Dual `TP=2` (`C2C=0` Host) | 1,973.32 | 1,953.21 | 27.50 | `tg 0.77×` | 11.1228 (`0.080%`) | `ar_pct=12.0%` |
| PR #84 | **Dual `TP=2` (`C2C=1` 单发射融合)** | **3,201.84** | **3,109.39** | **61.21** | `tg 1.72×` (`2.23×` vs C2C=0) | 10.0978 (`0.115%`) | `ar_pct=0.0%` / PASS |
| PR #84 | **Dual `TP=2` (`C2C=1` 合批 `256+32`)** | `B=4 S_PP 837.5` | `B=8 S_PP 809.5` | `B=4 173.1` / **`B=8 276.53`** | `S=666.74 t/s` | — | `ar_pct=0.0%` |
| PR #69 | 对照（`-sm layer` / Host `B=8`） | 2,097.77 | — | 34.07 (`PP/TP B=8: 170.4/135.6`) | — | — | 双卡投毒 PASS |

#### 条件 D：多模态 ViT 与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 | 1 核 / 单图 | 2 核 / B=4 | 4 核 | 加速比 | 精度 / 稳定性 |
|---|---|---|---|---|---|---|
| PR #31 | 4 核融合 ViT（`mmproj-BF16`, `224²`） | `20.24 ms` | `17.42 ms/图` | — | `1.16×` | 5 分辨率 `Cos 0.99971–0.99986`，RSS `651 MiB` |
| PR #31 | `CV84X6_CORE_LIST` Decode (`t/s`) | 15.61 | 27.74 | 34.80 | `2.23×` | 与 1c CV BModel 满载混跑 65s 零错帧 |

---

<a id="model-qwen35-9b"></a>
### 2.2 Qwen3.5-9B

- **规格与来源**：`qwen35`（32L：24×GDN + 8×FA，9B），`Qwen3.5-9B-Q4_K_M.gguf`（`5.290 GiB`）+ `mmproj-BF16.gguf`；静态 / 峰值 ION（`-c 9728`）：`6.05 / 7.46 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.5-9B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流服务与精度（最多 5 条）
| 版本 | 负载规格 | TTFT (s) | 独立 Prefill (t/s) | TPS (t/s) | PPL (ΔPPL) | 客观集 / 一致性 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #31 | `llama-server` (`512+128`) | 0.411 | 1,370.7 | 19.00 | 10.8370 (`+0.10%` vs CUDA) | `cos512 0.99991`, `Top1 32/32` | PASS |
| PR #31 | `llama-server` (`2K+128`) | 1.552 | 1,321.8 | 18.75 | — | 70 题 **`66/70 (94.3%)`** (`==` BF16) | PASS |
| PR #31 | `llama-server` (`8K+128`) | 6.399 | 1,261.5 | 18.22 | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION / 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #35 | `llama-batched-bench` | 19.29 | 37.40 | 70.15 | **125.07** | 1,404.33 | `7.11 GiB` / `fallback=0` |
| PR #35 | `llama-server` (`-np 8 -cb`) | 18.95 | 36.03 | 65.47 | 79.38 | — | 启动 `7.16 s` / `8/8 EXACT` |

#### 条件 B：多模态 ViT（最多 5 条）
| 版本 | 分辨率 | 单图 (ms) | B=4 (ms/图) | 加速比 | 加载 RSS | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #31 | `224²` (`mmproj-BF16`) | 22.18 | 18.55 | `1.20×` | `887 MiB` | `B=4` vs 单图 0 差异 |

---

<a id="model-qwen38-27b"></a>
### 2.3 Qwen3.8-27B

- **规格与来源**：`qwen35`（64L Dense Hybrid：48×GDN + 16×FA，27B），`Qwen3.8-27B-UD-Q4_K_M.gguf`（`15.427 GiB`）；单卡静态 / 单流峰值 / 合批峰值 ION：`17.63 / 18.86 / 20.44 GiB`（双芯 50/50 分片）；来源：[HF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与加载（最多 5 条）
| 版本 | 口径 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 加载耗时 (冷/热) | PPL (ΔPPL) | 投毒 / 备注 |
|---|---|---:|---:|---:|---|---|---|
| PR #153 | `llama-bench` (`d=0`, `-ub 512 -lm none`) | **449.68** | **441.22** | **6.03** | `— / 18.46 s` | 5.5769 (32c, 0%) | PASS (`1024 MiB`)；`pp1024 442.89 / pp4096 434.16` |
| PR #153 | `llama-bench` (`d=1024` 1K 上下文, `-ub 512`) | **432.38** | **433.04** | **6.00** | — | — | 实硅 3 轮均值；`pp1024 433.27 / pp4096 426.42` |
| PR #153 | 原生无损 MTP (`K=6`, `mtp-Qwen3.8-27B-Q4_0`) | — | — | **11.81–16.09** | — | `384/384` 一致 | Code `16.09 (2.74×)` / Math `12.29 (2.06×)` / Prose `11.81 (1.98×)` |
| PR #73 | `llama-bench` (`-ub 512 -lm none`) | 440.38 | 433.38 | 5.96 | `58.58 s / 19.07 s` | 5.5751 (32c, 0%) | PASS；有效带宽 `~112 GB/s` (82%) |
| PR #69 | 双芯同机 `dev 0` 单芯对照 | 431.73 | 426.03 | 6.01 | — | 7.3119 (对照基准) | 1/2/4 核 `fallback=0` |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`256+32`, `-c 4096`，最多 5 条）
| 版本 | 指标 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 (t/s) | 峰值 ION | 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #153 | `S_TG`（聚合解码，4 轮均值） | 5.93 | **11.65** | **22.37** | **41.47** | `20.29 GiB` | 1/2/4 核 & `1024 MiB` 投毒 PASS |
| PR #153 | `S_PP`（聚合预填充，4 轮均值） | 346.89 | **373.43** | **399.13** | **404.33** | `20.29 GiB` | 较基线 `+3.63%` |
| PR #73 | `S_TG`（聚合解码） | 5.88 | 11.51 | 22.03 | 40.58 | `20.44 GiB` | `849/849` 一致 |
| PR #73 | `S_PP`（聚合预填充） | 347.99 | 368.35 | 387.84 | 390.77 | `20.44 GiB` | `IQ4_XS/NL` 全块一致 |

#### 条件 B：单芯 PCIe EP 4 核（`dev 1`，最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | 占 SoC 比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PR #69 | `llama-bench` (`-lm none`) | 427.68 | 422.45 | 5.83 | — | — | — | 97%–99% |
| PR #69 | `batched-bench` (`256+32`) | — | — | 5.57 | 10.85 | 20.70 | **38.14** | 93.8%–94.4% |

#### 条件 C：双芯协同 `PP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 / 参数 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | pp2K 加速比 | PPL (ΔPPL) | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| PR #69 | `PP=2` (`-ub 2048, C=256`, `DirectMmapDma`) | 620.28 | **730.21** | 5.86 | **`1.714×`** | 7.3116 (`0.004%`) | PASS |
| PR #69 | `PP=2` (`FORCE_HOST_XFER=1`, 模拟 `2× EP`) | — | **729.84** | 5.86 | **`1.713×`** (-0.05%) | — | 通用路径 PASS |
| PR #69 | 原生 `-sm layer` 对照 | 424.43 | 418.78 | — | `0.98×` | — | `fallback=0` |

#### 条件 D：双芯协同 `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | 长文 tg128 / 合批 S_TG | 加速比 | PPL (ΔPPL) | 通信 / 稳定性 |
|---|---|---:|---:|---:|---|---|---|---|
| PR #69/#84 | `TP=2` (`C2C=0`, `DirectMmapDma`) | 566.35 | 557.79 | 7.67 | — | `tg 1.27×` | 7.3042 (`0.105%`) | `ar_pct=7.6%`, `VmHWM 1.18G` |
| PR #69 | `TP=2` (`FORCE_HOST_XFER=1`) | 302.36 | — | 6.84 | — | `tg 1.14×` | — | 模拟纯 `2× EP` PASS |
| PR #69 | `TP=2` (`C2C=0` 合批 `256+32`) | — | — | 7.09 (`B=1`) | `B=2 13.7` / `B=4 25.1` / **`B=8 44.83`** | `1.10×–1.20×` | — | `fallback=0` |
| PR #84 / v1.2.0 | **`TP=2` (`C2C=1` 单发射融合)** | **701.24** | **685.94** | **11.26** | `d=2K/4K/8K`: `11.12 / 11.04 / 10.81` | **`tg 1.86×`** | 5.7816 (`+0.028%`) | `ar_pct=0.0%` / 双卡投毒 PASS |
| v1.2.0 (PR #86) | **`TP=2` (`C2C=1` 合批 `256+32`)** | `B=4 S_PP 202.7` | `B=8 S_PP 115.6` | — | `B=4 36.97` / **`B=8 65.63`** | **`5.85×`** vs 单流 | — | `ar_pct=0.0%`, `mbox=0` |

---

<a id="model-qwen36-35b-a3b"></a>
### 2.4 Qwen3.6-35B-A3B

- **规格与来源**：`qwen35moe`（40L：30×GDN + 10×FA，`E256/k8`，35B/A3B）；
  - `UD-Q4_K_S`：`19.458 GiB`（静态/峰值 ION `21.68 / 22.47 GiB`）；
  - `UD-Q4_K_M`：`20.614 GiB`（静态/峰值 ION `22.84 / 23.64 GiB`）；
  - 均支持 `mmproj-BF16.gguf`；来源：[HF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen3.6-35B-A3B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流基准与服务（最多 5 条）
| 版本 | 量化 / 口径 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | pp8192 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #93 | **`UD-Q4_K_S` (`-ub 512`)** | 1,280.65 | 1,306.52 | — | — | **38.09** | **37.92** | 6.2600 (8c, 0%) | 5 组 PASS |
| PR #93 | **`UD-Q4_K_S` (`-ub 2048`)** | — | **1,741.70** | **1,687.99** | **1,610.80** | **38.09** | **37.92** | 6.2600 (8c, 0%) | 5 组 PASS |
| PR #31 | `UD-Q4_K_S` `server` (`512/2K/8K`) | TTFT `0.475 s` | TTFT `1.725 s` | — | TTFT `7.077 s` | 35.96 | 34.79 (`8K: 33.27`) | 7.9862 (`-0.73%`) | `cos512 0.99945` |
| PR #31 | `UD-Q4_K_M` `server` (`512/2K/8K`) | TTFT `0.514 s` | TTFT `1.807 s` | — | TTFT `7.354 s` | 35.13 | 34.08 (`8K: 32.60`) | 8.0200 (`-0.05%`) | 70 题 `68/70` / PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`，最多 5 条）
| 版本 | 量化 / 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION | server B=8 (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PR #35 | `UD-Q4_K_S` `batched-bench` | 36.40 | 53.57 | 70.16 | **96.24** | 1,266.70 | `22.47 GiB` | 63.76 |
| PR #35 | `UD-Q4_K_M` `batched-bench` | 35.48 | 51.84 | 67.32 | **93.58** | 1,224.09 | `23.64 GiB` | 71.39 |

#### 条件 B：单芯 PCIe EP 4 核（`UD-Q4_K_S`, `dev 1`，最多 5 条）
| 版本 | 工具 / 口径 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (ΔPPL) | 显存 / 备注 |
|---|---|---:|---:|---:|---|---|
| PR #68/#69 | `llama-bench` (`-lm none`) | 1,228.47 | 1,202.37 | 35.96 | 6.2527 (`0.00%`) | 占 EP 硅片上限 `96.6%`，投毒 PASS |
| PR #68 | `llama-server` (`2.6 GiB RAM`) | — | — | 31.65 | — | EP ION `21,777 MiB`, `VmHWM 769 MiB` |

#### 条件 C：双芯协同 `PP=2`（SoC `dev 0` + PCIe EP `dev 1`, `UD-Q4_K_S`，最多 5 条）
| 版本 | 参数 / 模式 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | pp8192 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 投毒 / 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #94 | **`PP=2` 异步流水 (`-b 2048 -ub 512`)** | 1,247.61 | **1,874.29** | **2,028.64** | **2,043.87** | 35.87 | 35.19 | 6.2641 (`+0.065%`) | 3 路 PASS；超 TP `+20.7%~+35.1%` |
| PR #94 | **`PP=2` 异步流水 (`-b 2048 -ub 2048`)** | — | 1,837.93 | **2,105.30** | **2,220.44** | 35.87 | 35.19 | 6.2641 (`+0.065%`) | 较基线 `+18.8% / +28.6%` |
| PR #94 | **`PP=2` 大批 + 切层 (`-b 8192 -ub 2048`)** | — | — | — | **2,272.50** (`SPLIT 2,349.45`) | 35.87 | 35.19 | — | `SPLIT=19,21` 达单芯 `1.46×` / 超 TP `+18.2%` |
| PR #94 | **`PP=2` `FORCE_HOST_XFER=1` (`-ub 2048`)** | — | 1,838.93 | **2,091.04** | **2,214.55** | — | — | — | 衰减 `<0.7%`，投毒 PASS |
| PR #94 | `PP=2` 并发合批 (`B=4 / B=8`) | `B=4 S_PP 1,240` | `B=8 S_PP 1,597` | — | — | `B=4 S_TG 65.77` | `B=8 S_TG 82.88` | — | `d=2K`: `pp512 1,130.7 / pp2K 1,671.5` |

#### 条件 D：双芯协同 `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 量化 / 模式 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | pp8192 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 通信 / 合批 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #93/#94 | **`Q4_K_S` `C2C=1` (`-ub 2048`)** | — | **2,113.93** | **2,027.09** | **1,987.12** | **64.14** | **64.42** | 6.2706 (`+0.185%`) | **`B=8 S_TG 111.91`**；PR #94 复测 `2,116 / 2,042 / 64.84` |
| PR #93 | **`Q4_K_S` `C2C=1` (`-ub 512`)** | — | 1,552.78 | 1,545.80 | 1,512.33 | 64.14 | 64.42 | 7.1243 (16c, `+0.119%`) | 5 组双卡投毒 PASS |
| PR #84 | `Q4_K_M` `C2C=1` | 709.14 | — | — | — | `tg64 56.29` | — | Greedy `EXACT` | `ar_pct=0.0%` (`2.43×` vs C2C=0) |
| PR #69/#84 | `Q4_K_S` `C2C=0` Host 对照 | 784.82 | — | — | — | 23.26 | — | 7.1018 (`0.041%`) | `ar_pct=11.7%` |

#### 条件 E：多模态 ViT（最多 5 条）
| 版本 | 分辨率 | 单图 (ms) | B=4 (ms/图) | 加速比 | 加载 RSS | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #31 | `224²` (`mmproj-BF16`) | 21.93 | 18.55 | `1.18×` | `869 MiB` | `B=4` vs 单图 0 差异 |

---

<a id="model-qwen4-35b-a3b"></a>
### 2.5 Qwen4-35B-A3B

- **规格与来源**：`qwen4exp`（40L：HC + QSA + 0-ION Host PLE + 30×GDN + 10×FA，35B/A3B），`Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`（`32.768 GiB`，PLE 占 0 B NPU ION）；静态 / 峰值 ION（`-c 10240`）：`24.58 / 26.12 GiB`；来源：[HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流基准与服务（最多 5 条）
| 版本 | 工具 / 口径 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 投毒 / 客观集 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #93 | **`llama-bench` (`-ub 512 -lm mmap`)** | 889.68 | 876.04 | — | **28.77** | **24.85** | 7.0914 (8c, 0%) | PASS |
| PR #93 | **`llama-bench` (`-ub 2048 -lm mmap`)** | `d=2K 630.7` | **1,091.24** | 719.50 | **28.77** | **24.85** | 7.0914 (8c, 0%) | 插件 `exec ≈ 1,306 t/s` |
| PR #45 | `llama-server` (`512 / 1K + 128`) | TTFT `0.721 / 1.110 s` | 独立 `989.1` | — | `28.90 / 26.69` | — | 6.9164 (`-0.24%` vs CUDA) | 70 题 **`68/70 (97.1%)`** |
| PR #45 | `llama-server` (`2K / 8K + 128`) | TTFT `2.434 / 9.520 s` | 独立 `951.1 / 783.9` | — | — | `25.84 / 25.35` | 连续 5 次 SHA-256 一致 | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`, `-c 10240`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION / 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #45 | `llama-batched-bench` | 28.45 | 40.13 | 53.71 | **66.18** | 940.78 | `26.12 GiB` / Launch 压降 `8.08×` |
| PR #45 | `llama-server` (`-np 8 -cb`) | 26.69 | 40.13 | 53.95 | 47.01 | — | 启动 `20.46 s` / `8/8 EXACT` |

#### 条件 B：双芯协同 `TP=2` 硬件 C2C（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 参数 / 场景 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | pp8192 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #93/#94 | **`TP=2 C2C=1` (`-ub 2048`)** | — | **1,261.11** | **1,125.32** | 928.34 | **43.50** | **36.07** | 7.0662 (`+0.103%`) | PR #94 缓存扩容 `pp4K +12.2%`；双卡投毒 PASS |
| PR #93 | `TP=2 C2C=1` (`-ub 512`) | **940.87** | 864.61 | 1,003.17 | 928.34 | 43.12 | 36.07 | — | 稳态 `pp2K ~945 t/s` |
| PR #93 | `TP=2 C2C=1` 长文 Sparse QSA (`d=2K`) | 640.48 | 768.86 | — | — | — | 36.07 | — | 稳态 `~882 / ~1,131 t/s` |
| PR #90 | `TP=2 C2C=1` 合批 (`B=4 / B=8`) | — | — | — | — | `B=4 72.62` | **`B=8 91.92`** | — | `1.23× / 1.24×` vs 单芯 |

#### 条件 C：双芯协同 `PP=2`（SoC `dev 0` + PCIe EP `dev 1`，原生 HC+QSA+PLE 4-Stream 异步流水，最多 5 条）
| 版本 | 参数 / 场景 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | pp8192 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL) | 投毒 / 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #94 | **`PP=2` 异步流水 (`-b 2048 -ub 512`)** | 835.59 | **1,167.94** | **1,197.61** | **1,129.87** | 26.63 | 22.73 | 7.0684 (8c) | 超 TP `+35.1% / +19.4% / +21.7%` |
| PR #94 | **`PP=2` 大批 (`-b 8192 -ub 2048`)** | — | 1,150.93 | **1,214.48** (`SPLIT 1,244.74`) | **1,129.52** | 26.63 | 22.73 | 7.0684 (8c) | `SPLIT=18,22` 单芯 `1.69×`；插件 `exec 1,705` |
| PR #94 | `PP=2` 长文 (`d=2048`) & 探针 | 718.01 | **947.78** | — | — | — | 22.73 | 2,237t 探针 4 路一致 | 冷启 Prompt `946.62 t/s` (`2.03×` TP) |
| PR #94 | `PP=2` `FORCE_HOST_XFER=1` (`-ub 2048`) | — | 1,175.70 | **1,212.64** | **1,124.44** | — | — | — | 几乎零衰减，投毒 PASS |
| PR #94 | `PP=2` 并发合批 (`B=4 / B=8`) | `B=4 S_PP 700.7` | `B=8 S_PP 806.8` | — | — | `B=4 S_TG 54.19` | `B=8 S_TG 68.38` | — | `0 mbox timeout` |

---

<a id="model-minicpm5-1b"></a>
### 2.6 MiniCPM5-1B

- **规格与来源**：Dense + 独立 `attn_gate`（1B），`MiniCPM5-1B-Q4_K_M.gguf`（`656.2 MiB`，官方开源转制）；NPU 权重 ION `594.1 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-1B)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | 冷加载 (s) | pp64 (t/s) | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #40 | `llama-bench` 单流 | 1.20 | 5,932.4 | 5,939.1 | 5,332.6 | **156.18** | — | — | — | 29.9630 (`-0.46%`), `Cos 0.9994` |
| PR #40 | `batched-bench` (`1K+128`) | — | — | — | — | 146.69 | 279.51 | 489.44 | **785.04** | 投毒 `64/64 PASS` |

---

<a id="model-minicpm5-2b"></a>
### 2.7 MiniCPM5-2B

- **规格与来源**：Dense + 独立 `attn_gate`（2B），`MiniCPM5-2B-Q4_K_M.gguf`（`1.454 GiB`，官方开源转制）；NPU 权重 ION `1,470.7 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-2B)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | 冷加载 (s) | pp64 (t/s) | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #40 | `llama-bench` 单流 | 1.95 | 2,413.9 | 2,836.9 | 2,595.8 | **64.55** | — | — | — | 16.5795 (`-0.19%`), `Cos 0.9992` |
| PR #40 | `batched-bench` (`1K+128`) | — | — | — | — | 61.41 | 118.98 | 217.32 | **368.24** | 投毒 `64/64 PASS` |

---

<a id="model-minicpm5-15b-a25b"></a>
### 2.8 MiniCPM5-15B-A2.5B

- **规格与来源**：Dense + Sparse MoE 混排（`E160/k16`）+ 独立 `attn_gate`（15B/A2.5B），`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（`8.490 GiB`）；NPU 权重 ION `9,404.6 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | 冷加载 (s) | pp64 (t/s) | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #40 | `llama-bench` 单流 | 6.95 | 566.8 | 1,661.0 | 1,568.6 | **58.85** | — | — | — | 8.5827 (`-0.68%`), `Cos 0.9943` |
| PR #40 | `batched-bench` (`1K+128`) | — | — | — | — | 56.75 | 72.34 | 83.87 | **135.39** | 投毒 `64/64 PASS` |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | fallback |
|---|---|---:|---:|---:|---:|---|
| PR #40 | Decode (`CV84X6_CORE_LIST`) | 25.06 | 39.15 | 52.72 | `2.10×` | 0 |

---

<a id="model-olmoe-1b-7b"></a>
### 2.9 OLMoE-1B-7B-0924-Instruct

- **规格与来源**：`olmoe`（16×FA + MoE `E64/k8`，7B/A1B），`olmoe-1b-7b-0924-instruct-q4_k_m.gguf`（`3.924 GiB`）；峰值 ION `5.94 GiB`；来源：[HF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与并发（最多 5 条）
| 版本 | 工具 / 负载 | pp2K / B=8 S_PP (t/s) | B=1 / tg96 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) | 投毒 / 一致性 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #31 | `llama-bench` 单流 | 3,465.5 | **117.24** | — | — | — | 11.4048 (`-0.20%` vs CUDA) | `Top1 57/64` / PASS |
| PR #35 | `batched-bench` (`1K+128`) | 3,335.10 | 97.66 | 111.98 | 122.33 | **176.96** | — | 峰值 ION `5.94 GiB` |
| PR #35 | `llama-server` (`-np 8 -cb`) | — | 93.16 | 108.78 | 102.29 | 107.80 | 启动 `4.09 s` | `8/8 EXACT` |

---

<a id="model-lfm2-12b"></a>
### 2.10 LFM2-1.2B

- **规格与来源**：16L 混合门控短卷积（10×Gated `shortconv` + 6×GQA，1.2B），`LFM2-1.2B-Q4_K_M.gguf`（`697.0 MiB`）；来源：[HF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 工具 / 负载 | pp512 / S_PP (t/s) | Prefill 加速 | tg128 / S_TG (t/s) | Decode 加速 | PPL (ΔPPL) | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| PR #52 | `llama-bench` (`-fa 1 -p 512 -n 128`) | **6,610.18** | `196.1×` vs CPU | **120.16** | `13.4×` vs CPU | 15.4573 (8c, `0.476%`) | PASS |
| PR #52 | `batched-bench` (`128+32`, `B=4`) | 3,924.30 | — | 119.78 | — | — | 多流 Tag 复用 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #52 | `pp512` | 2,494.36 | 4,433.71 | 6,610.18 | `2.65×` | 跨核贪心逐位一致 |
| PR #52 | `tg128` | 58.04 | 96.96 | 120.16 | `2.07×` | 跨核贪心逐位一致 |

---

<a id="model-llama-32-3b"></a>
### 2.11 Llama-3.2-3B-Instruct

- **规格与来源**：`llama`（Normal RoPE + `rope_freqs`，3B），`Llama-3.2-3B-Instruct-Q4_K_M.gguf`（`1.87 GiB`）；来源：[HF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 工具 | pp2K (t/s) | tg96 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) | Top1 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #31 | `llama-bench` + 合批 | 2,269.1 | 47.87 | 309.36 | 27.0108 (`-0.10%` vs CUDA) | `63/64` | PASS |

---

<a id="model-qwen25-3b"></a>
### 2.12 Qwen2.5-3B-Instruct

- **规格与来源**：`qwen2`（QKV F32 Bias + `n_kv_heads=2`，3B），`Qwen2.5-3B-Instruct-Q4_K_M.gguf`（`1.95 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 工具 | pp2K (t/s) | tg96 (t/s) | B=8 S_TG (t/s) | PPL (ΔPPL) | Top1 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #31 | `llama-bench` + 合批 | 2,211.7 | 47.85 | 320.28 | 18.2005 (`+0.07%` vs CUDA) | `64/64` | PASS |

---

<a id="model-qwen3-06b"></a>
### 2.13 Qwen3-0.6B

- **规格与来源**：`qwen3`（NEOX RoPE + QK-Norm，40K 上下文，0.6B），`Qwen3-0.6B-Q4_K_M.gguf`（`373 MiB`）；来源：[HF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 工具 | pp512 (t/s) | tg128 (t/s) | fallback | 投毒 |
|---|---|---:|---:|---:|---|
| PR #31 | `llama-bench` 单流 | 7,372.8 | 161.05 | 0 | PASS |

#### 条件 B：双芯协同 `PP=2` / `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 / 参数 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | pp2K 加速比 | PPL (ΔPPL) | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #94 | **`PP=2` 异步流水 (`-b 2048 -ub 512`)** | 9,776.79 | **10,306.94** | 140.77 | **`2.28×`** vs 1c / `+18.9%` vs TP | 22.4902 (`-0.003%`) | PASS |

---

<a id="model-qwen3-8b"></a>
### 2.14 Qwen3-8B

- **规格与来源**：`qwen3`（36L Dense，NEOX RoPE + QK-Norm，8.19B），`Qwen3-8B-Q4_K_M.gguf`（`4.682 GiB`）；静态 / 峰值 ION（`-c 4096`）：`5.670 / 5.692 GiB`（`llama-bench` `5.402 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-8B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与精度（最多 5 条）
| 版本 | 口径 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 加载 (冷/热) | PPL (ΔPPL) | 投毒 / 备注 |
|---|---|---:|---:|---:|---|---|---|
| `5d09a54` | `llama-bench` (`-fa 1 -ub 512`) | **1,320.40** | **1,239.32** | **21.13** | `19.67 / 4.06 s` | 584c `10.4792` / 16c `11.8776` (`0.147%`) | PASS；带宽 `108.4 GB/s` (79.4%)，中文 `64/64` 一致 |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（最多 5 条）
| 版本 | 工具 / 负载 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP / S (t/s) | 峰值 ION / 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| `5d09a54` | `batched-bench` (`256+32`, `-c 4096`) | 20.26 | 39.57 | 74.41 | **136.53** | `S_ALL 634.16` | `6.004 GiB` / `fallback=0` |
| `5d09a54` | `batched-bench` (`1K+128`, `-c 10240`) | 19.60 | 36.60 | 65.11 | **121.54** | `S_PP 1,339.74` | `fallback=0` |
| `5d09a54` | `llama-server` (`-np 8 -cb`, `1K+128`) | — | — | — | **122.68** | `总 142.80` | `8/8 EXACT` (`1024/1024` 零串扰) |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 峰值 ION |
|---|---|---:|---:|---:|---:|---:|
| `5d09a54` | `pp512` | 428.32 | 799.85 | 1,315.70 | `3.07×` | `5.188 GiB` |
| `5d09a54` | `tg128` | 9.70 | 17.20 | 21.10 | `2.18×` | `5.188 GiB` |

---

<a id="model-muse-glimmer-15-30b"></a>
### 2.15 Muse-Glimmer-1.5-30B

- **规格与来源**：52L Dense Hybrid（3:1 SWA+NoPE + 4-Norm + `attn_gate` + `softcap=20`，27.85B），`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`（`14.61 GiB`）；单芯权重 / 峰值 ION：`15.44 / 16.40 GiB`，双芯 `TP=2` 每卡 `7.72 GiB`；来源：[HF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Muse-Glimmer-1.5-30B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 平台 / 参数 | pp512 (t/s) | pp2048 (t/s) | tg64 (t/s) | vs CPU 加速 | PPL (ΔPPL) | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #82 | 32GB EVB (`-fa 1 -p 512 -n 64`) | **350.02** | — | **7.10** | Dec `14.5×` / PP `~240×` | 7.6013 (8c, `-0.076%`) | PASS；冷加载 `98.72 s` |
| PR #84 | 双芯板单芯 `dev 0` (`-lm none`) | **475.67** | **451.28** | **7.16** | — | 6.2136 (4c 基准) | `fallback=0` |

#### 条件 B：双芯协同 `PP=2` & `TP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 / 上下文 | pp512 (t/s) | pp2048 (t/s) | tg64 d=0 (t/s) | tg64 长文 (t/s) | 加速比 | PPL / 一致性 | 通信 / 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #84 | Dual `PP=2` (`26+26` 层) | **710.31** | **664.16** | 6.96 | — | `pp 1.49×` | Greedy `EXACT` | `fallback=0` |
| PR #84 | Dual `TP=2` (`C2C=0` Host) | 350.99 | 340.26 | 9.10 | — | `tg 1.27×` | — | `ar_pct=7.8%` |
| PR #84 | **Dual `TP=2` (`C2C=1` 融合)** | **718.11** | **679.14** | **13.30** | — | **`tg 1.86×`** | 6.2185 (`+0.079%`) | `ar_pct=0.0%` / PASS |
| v1.2.0 (PR #86) | **`TP=2` (`C2C=1` 长上下文)** | 716.88 | 676.97 | **13.29** | `d=2K 12.81` / `d=4K 12.71` | 衰减 `-3.6% / -4.4%` | `fallback=0` | `mbox timeout=0` |

#### 条件 C：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #82 | Decode (`-n 16 --temp 0`) | 3.10 | 5.61 | 7.06 | `2.28×` | 跨核 SHA-256 逐字节一致 |

---

<a id="model-nemochonk-nano-95b-a7b"></a>
### 2.16 NemoChonk-Nano-95B-A7B-Preview

- **规格与来源**：40L 稀疏混合架构（总参 `95.2B` / 激活 `6.7B`，`vocab ≈ 262K`）：Linear-HC + 32×GDP + 8×NoPE MQA/Lightning Indexer（`top_k=2048`）+ 28×Latent MoE（`E512/k10`, `MXFP4`, `RELU_SQR`）；`UD-Q4_K_XL-0000{1,2}.gguf`（`49.717 GiB`）；64GB 单芯通过 **TPU (`heap 0`) + VPP (`heap 1`) 双堆 ION**（总 `59,390 MiB`，峰值 **`53,554 MiB`**，`320 MiB` Plan 缓存上限保护下 `VmHWM=1.19 GiB`）；依赖含 PR `#35028/#35206` 的零改动上游 `llama.cpp`；来源：[HF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 64GB EVB `TPU + VPP` 双堆 ION（`-ngl 99 -fa 1 -lm none`，最多 5 条）
| 版本 | 参数 / 上下文 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 带宽 / 加速 | PPL (ΔPPL) | 一致性 / 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #92 | **`-ub 512`, `d=0`** (`-r 3`) | **592.83** | **593.21** | **17.78** | `97.8 GB/s` (`85%` 峰宽), PP `12.1×` | 10.0879 (`0.0268%` vs CPU) | `Cos 0.999999`, `32/32` 一致, 双堆投毒 PASS |
| PR #92 | **`-ub 512`, `d=2048`**（稀疏路径） | 376.57 (热 `~520`) | 397.64 (热 `~496`) | **17.19** (热 `~18.1`) | PP `10.8×`, Dec `+27.1%` | — | `2,316` tok 大海捞针精确命中 (冷 `299.6 t/s`) |
| PR #92 | `-ub 2048`, `d=0` | 594.07 | 191.16 | 17.72 | PP `3.70×` | — | `320 MiB` 共享缓存, `VmHWM 1.19 GiB` |
| PR #92 | `-ub 2048`, `d=2048` | 384.13 | 167.68 | 17.17 | PP `3.51×` | — | `0 OOM`, `0 NaN` |
| PR #91 | 首跑基线 (`-ub 512`, `d=0 / 2K`) | `50.09 / 47.32` | `51.86 / 48.18` | `14.66 / 13.56` | `80.56 GB/s` | `ΔPPL 0.64%` | `48/48` Top-1, 跨堆 GEMM `Cos 0.999999` |

---

<a id="model-lfm25-24b-a2b"></a>
### 2.17 LiquidAI LFM2.5-24B-A2B

- **规格与来源**：`lfm2moe`（40L：30×门控短卷积 `shortconv` `L_cache=3` + 10×GQA `heads=32/8, head_dim=64`，前 2 层 Dense `FFN=11776` + 38 层 Sparse MoE `E64/k4, ef=1536` `SIGMOID + exp_probs_b`，总参 `23.97B` / 激活 `~2.45B`）；`LFM2.5-24B-A2B-Q4_K_M.gguf`（`13.529 GiB`）；静态 / 单流峰值 / `B=8` 峰值 ION：`14.89 / 15.24 / 15.43 GiB`（32GB 单芯充裕运行）；冷/热加载 `55.73 / 9.40 s`；来源：[HF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -ngl 99 -fa 1 -ub 512 -r 3 -lm none`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (8c, ΔPPL vs CPU) | Top-100 Cos | 投毒 |
|---|---|---:|---:|---:|---|---:|---|
| PR #102 | `d=0` | **1,723.38–1,735.73** | **1,693.89** | **58.66** | 16.6384 (`-2.17%`, 优于 CPU `17.0078`) | `0.995` (`mean 0.9558`) | PASS |
| PR #102 | `d=2048` | — | — | **57.22** | `NO_K_OUTER`: `16.8059` (`-1.19%`) | — | PASS |
| PR #102 | `d=8192` | — | — | **52.75** (`90%` 保持率) | — | — | PASS |

> **精度注记**：深层存在约 `188×` 激活离群值（`max_abs=163.54` vs `rms=0.867`），NPU 全程 BF16 激活免受 x86 CPU `Q8_K` 256 元素分块激活量化压制，故 8/8 chunk 配对 PPL 持续优于 CPU 参考；如需在 `M=128/256/512` 之间强制跨批尺寸一致的 K 归约顺序，可设置 `CV84X6_NO_K_OUTER=1`。

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`128+32`, `-c 4096`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | B=8 S_total (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #102 | `llama-batched-bench` | 54.63 | 70.04 | 80.62 | **114.33** (`2.09×`) | 1,393.30 | **430.39** | 峰值 ION `15.43 GiB` |
| PR #102 | `llama-server` (`-np 8 -cb`) | — | — | — | — | — | — | 同质 `8/8` & 错峰异质 `4+4` 零串扰 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #102 | `pp512` | 753.60 | 1,297.75 | **1,718.22** | `2.28×` | 1/2/4c 64-tok 贪心 SHA-256 逐字节一致 |
| PR #102 | `tg128` | 27.66 | 44.83 | **58.61** | `2.12×` | 1/2/4c 64-tok 贪心 SHA-256 逐字节一致 |

---

<a id="model-spark-x26-4b"></a>
### 2.18 Spark-X2.6-4B

- **规格与来源**：`spark2_5`（36L Dense Hybrid：27×SWA `512, rdim=256` + 9×Full `rdim=64`，融合 `wqkv` + 逐头标量 `attn_gate` + `GELU_ERF`，1M 原生上下文，4.45B）；`Spark-X2.6-4B-Q4_K_M.gguf`（`3.300 GiB`）；静态 / 单流 / `B=8` 峰值 ION：`3.23 / 3.25 / 3.76 GiB`（16GB 单芯极宽松）；冷/热加载 `13.70 / 2.49 s`；来源：[HF](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -ngl 99 -fa 1 -ub 512 -r 3 -lm none`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (8c, ΔPPL vs CPU) | LogProb Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #109 | `d=0` | **2,137.39** | **1,974.44** | **35.03** | 23.6183 (`-1.12%` vs CPU `23.8847`) | `0.999992` / `96.86%` | PASS |
| PR #109 | `d=2048` | — | — | **32.85** (`93.8%` 保持) | — | — | PASS |
| PR #109 | `d=8192` | — | — | **30.50** (`87.1%` 保持) | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`256+128`, `-c 4096`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #109 | `llama-batched-bench` | 33.98 | 65.26 | 122.53 | **211.89** | `6.24×` | 2,073.93 | `server -np 4` 4/4 一致 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #109 | `pp512` | 709.27 | 1,306.17 | **2,158.12** | `3.04×` | 1/2/4c 贪心 SHA-256 逐字节一致 |
| PR #109 | `tg128` | 16.02 | 28.13 | **35.07** | `2.19×` | 1/2/4c 贪心 SHA-256 逐字节一致 |

---

<a id="model-inkling-2-mini"></a>
### 2.19 Inkling-2-Mini

- **规格与来源**：`inkling2_loop`（24 物理层、核心段 `[6, 18)` 执行 **3 轮循环权重共享**等效 48 逻辑层 + 低秩循环控制门控 + `attn_res` 深度残差混合 + 残差 `shortconv` + NoPE 索引相对位置偏置与零 sink 注意力 + SiTU 稀疏 MoE `E128/k8` 无损 **`GGML_TYPE_NVFP4`** `gs=16`，总参 26.1B，1M 上下文）+ `inkling2v` 23L ViT；`Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.470 GiB`）+ `mmproj-F16.gguf`（`0.595 GiB`）；静态 / `tg128` / `d=2048` 峰值 ION：`16.35 / 17.63 / 18.24 GiB`（32GB 单芯余量 `> 13 GiB`）；热加载初始化 `~12.1 s`；来源：[HF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与多流精度（`llama-bench -fa 1 -ngl 99`，最多 5 条）
| 版本 | 口径 / 深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 峰值 ION | PPL (ΔPPL vs CPU) | 全词表 Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| v1.4.0 | `d=0`（`-ub 512 -r 3`） | **317.72** (`4.53×`) | **297.40** (`6.98×`) | **11.80** | `~18.0 GiB` | `7.6196` (`-c 128`, 4 位小数完全一致) | `CB B=8 S_TG 20.67–24.08 t/s` (`6.9×`) | PASS |
| v1.4.0 | `d=2048`（`-ub 512 -r 3`） | — | — | **10.75** (`+24.7%`) | `~18.2 GiB` | `fallback=0` | — | PASS |
| PR #111 | `d=0`（首跑基线） | 70.20 | 42.59 | 11.04 | `18.00 GiB` (`tg 17.63G`) | 短文 `9.1285` (`+1.11%`) / 多流 `9.4399` (`+0.97%`, `15.1×`) | `0.9983–0.9997` / **`4/4 (100%)`** | PASS |
| PR #111 | `d=2048`（首跑基线） | — | — | 8.62 | `18.24 GiB` | 单流 `c=128`: `9.3941` (`+0.48%`) | — | PASS |

> **注记**：`v1.4.0`（PR #131 + #144）新增多流连续合批解码优化与 `Part A` 静态计划缓存/4 核并行 Host 预填，将 `pp512`/`pp2048` 分别提速至 **`317.72 / 297.40 t/s`（`4.53× / 6.98×`）**，`CB B=8 S_TG` 从 `3.47` 跃升至 **`20.67–24.08 t/s`（`6.94×`）**。

#### 条件 B：多模态 `inkling2v` 与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 / 备注 |
|---|---|---:|---:|---:|---:|---|
| v1.4.0 | `pp512` (`t/s`) | 98.07 | 184.86 | **312.56** | **`3.19×`** | 1/2/4c + `1024 MiB` 投毒贪心 SHA-256 逐字节一致 |
| v1.4.0 | `tg32` (`t/s`) | 5.78 | 8.76 | **10.59** | `1.83×` | 稳态 `tg128 = 11.80 t/s`，`fallback=0` |
| PR #111 | `pp128` (`t/s`) | 22.21 | 44.70 | 53.70 | `2.42×` | 1/2/4c + `1024 MiB` 投毒 800,232 FP32 Logits 100% 逐字节一致 |
| PR #111 | Vision (`mmproj-F16`, `224²`) | — | — | **`736 ms`** | — | Loop LLM `fallback=0`，VQA 准确识别 |

---

<a id="model-hy-mt2-7b"></a>
### 2.20 Tencent Hy-MT2-7B

- **规格与来源**：`hunyuan-dense`（7.50B Dense 专职多语种机器翻译，Post-RoPE QK-Norm，`n_ctx_train=262144`），`Hy-MT2-7B-Q4_K_M.gguf`（`4.30 GiB`）；Server 静态 / 单流峰值 / `d=8192` 峰值 / `B=8` 峰值 ION（含系统 256 MiB VPP 基线）：`5.60 / 5.52 / 6.39 / 6.32 GiB`（16GB 单芯宽松运行）；冷/热加载 `3.50 / 3.63 s`（wall `5.81 / 6.04 s`）；来源：[HF](https://huggingface.co/tencent/Hy-MT2-7B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -ub 512 -r 3 -lm none`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 长文保持率 | PPL (4c, ΔPPL vs CPU) | Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #126 | `d=0` | **1,342.75** | **1,273.99** | **21.76** | `100.0%` | 98.6508 (`+1.299%`, `ΔNLL 0.0129`) | `0.99949` / `30/32 (93.8%)` | PASS |
| PR #126 | `d=2048` | — | — | **20.48** | **94.1%** | — | — | PASS |
| PR #126 | `d=8192` | — | — | **17.50** | **80.4%** | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`256+128`, `-c 4096`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #126 | `llama-batched-bench` | 21.37 | 41.59 | 79.45 | **144.63** | `6.77×` | 1,213.25 | `fallback=0` |
| PR #126 | `llama-server` (`-np 8 -cb`) | — | — | — | — | — | — | 同质 `8/8` & 错峰异质 `8/8` 零串扰 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #126 | `pp512` | 435.27 | 816.00 | **1,349.39** | `3.10×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #126 | `tg128` | 9.84 | 17.67 | **21.88** | `2.22×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |

> **部署提示**：原生训练上下文为 `256K`（`n_ctx_train=262144`），运行 `llama-batched-bench` / `llama-server` 时请显式传入合理 `-c`（如 `-c 4096`），避免默认 `-c 0` 申请超额 KV Cache；中英日专业术语与商务翻译对照 CPU 逐字一致。

---

<a id="model-hy-mt3-30b-a3b"></a>
### 2.21 Tencent Hy-MT3-30B-A3B

- **规格与来源**：`hy_v3`（30.06B / A3B 专职多语种翻译 MoE：首层 Dense + 47 层 `E128/k8` 路由专家 `Q4_K/Q6_K` + 全部 47 层原生 `GGML_TYPE_BF16` 共享专家及 BF16 `lm_head`，`n_ctx_train=262144`），`Hy-MT3-30B-A3B-Q4_K_M.gguf`（`18.16 GiB`）；Server 静态 / 单流峰值 / `d=8192` 峰值 / `B=8` 峰值 ION（含 256 MiB VPP 基线）：`20.10 / 20.14 / 20.88 / 20.78 GiB`（32GB 单芯稳定部署）；冷/热加载 `14.06 / 11.84 s`（wall `16.36 / 14.15 s`）；来源：[HF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) · [MS](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy-MT3-30B-A3B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -ub 512 -r 3 -lm none`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 长文保持率 | PPL (4c, ΔPPL vs CPU) | Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #126 | `d=0` | **1,129.00** | **1,067.58** | **34.04** | `100.0%` | **26.6678** (`-0.151%` vs CPU `26.7080`) | `0.998825` / **`31/32 (96.9%)`** | PASS |
| PR #126 | `d=2048` | — | — | **31.66** | **93.0%** | — | — | PASS |
| PR #126 | `d=8192` | — | — | **26.98** | **79.3%** | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`256+128`, `-c 4096`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #126 | `llama-batched-bench` | 33.19 | 43.15 | 50.83 | **80.62** | `2.43×` | 877.29 | `fallback=0` |
| PR #126 | `llama-server` (`-np 8 -cb`) | — | — | — | — | — | — | 同质 `8/8` & 错峰异质 `7/8`（1 处 BF16 累加序同义词 tie-break，零串扰） |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #126 | `pp512` | 518.10 | 871.59 | **1,153.87** | `2.23×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #126 | `tg128` | 15.84 | 26.47 | **34.23** | `2.16×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

<a id="model-lfm3-17b"></a>
### 2.22 LiquidAI LFM3-1.7B

- **规格与来源**：`lfm3`（24L：13×门控短卷积 `shortconv` `L_cache=7` + 11×GQA `heads=16/4, head_dim=128`，SWA=256 与 Full Attention 交错、双 RoPE 基频 `1e6/1e4`、QK-Norm、逐头标量 `attn_gate` 与 Sandwich 4-Norm，16 语种、256K 上下文，1.7B）；`LFM3-1.7B-Q4_K_M.gguf`（`1.024 GiB`）；冷/热加载 `1.52 / 1.45 s`；单流 / `B=8` 净峰值 ION：`1,444.31 / 1,703.07 MiB`（16GB 端侧与单核共存极宽松）；来源：[HF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) · [MS](https://www.modelscope.cn/models/LiquidAI/LFM3-1.7B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -r 3`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 长文保持率 | PPL (4c, ΔPPL vs CPU) | Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #132 | `d=0` | **4,669.65** | **4,169.98** | **80.14** | `100.0%` | **40.1956** (`+0.25%` vs CPU `40.0972`) | `0.996245` / `25/32 (78.1%)` | PASS |
| PR #132 | `d=2048` | — | — | **79.22** | **98.9%** | — | — | PASS |
| PR #132 | `d=8192` | — | — | **73.79** | **92.1%** | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`512+128`, `-c 8192`，最多 5 条）
| 版本 | 工具 / KV 模式 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #132 | `llama-batched-bench`（每流 KV） | 79.89 | 147.54 | 258.63 | **395.89** | `4.96×` | **4,442.84** | `fallback=0` |
| PR #132 | `llama-batched-bench`（`-kvu` 统一 KV） | 75.82 | 137.36 | 232.98 | **279.09** | `3.68×` | 1,386.09 | `fallback=0` |
| PR #132 | `llama-server` (`-np 4/8 -cb`) | — | — | — | — | — | — | 同质 & 错峰异质 `4/4` & `8/8` 100% EXACT 零串扰 |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #132 | `pp512` | 1,757.20 | 3,103.80 | **4,669.65** | `2.66×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #132 | `tg128` | **39.03** | 64.01 | **80.14** | `2.05×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

<a id="model-aion-10-23b"></a>
### 2.23 Aion-1.0-Instruct-2.3B

- **规格与来源**：`aion`（28L 混合架构：并行 `ShortConv + SWA(attn_sinks)` 逐通道 `local_mix` 线性插值、逐层异构 RoPE、`ReLU^2` 门控 FFN、4-Norm 缩放残差与带权 `embd_norm_w`，`H=2048, V=200,029`，2.3B）；`Aion-1.0-Instruct-2.3B-Q4_K_M.gguf`（`1.46 GiB`）；冷/热加载 `6.87 / 1.98 s`；`-np 4 / -np 8 -cb` 峰值 ION `1,983.0 / 2,222.2 MiB`（16GB 端侧极宽松）；来源：[HF](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -r 3`，最多 5 条）
| 版本 | 上下文深度 | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | 长文保持率 | PPL (4c, ΔPPL vs CPU) | Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #163 | `d=0` | **3,637.43** | **3,226.89** | **57.45** | `100.0%` | **27.1213** (`-0.45%` vs CPU `27.2437`) | `0.998508` / `27/29 (93.1%)` | PASS |
| PR #163 | `d=2048` | — | — | **49.57** | **86.3%** | — | — | PASS |
| PR #163 | `d=8192` | — | — | **44.58** | **77.6%** | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批与服务（`128+64`，最多 5 条）
| 版本 | 工具 / 模式 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #163 | `llama-batched-bench` | 56.00 | 107.54 | 198.13 | **354.34** (`6.33×`) | **3,087.16** | — | `fallback=0` |
| PR #163 | `llama-server` (`-np 4/8 -cb`) | — | — | — | — | — | `1,983 / 2,222 MiB` | 同质 & 错峰异质 `4/4` & `8/8` 100% EXACT |

#### 条件 B：`1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #163 | `pp512` | 1,305.28 | 2,377.73 | **3,633.65** | `2.78×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #163 | `tg128` | **27.26** | 45.68 | **56.80** | `2.08×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

<a id="model-quark-150m"></a>
### 2.24 Quark-150M-1M-RL

- **规格与来源**：`quark`（16L 1M 长文轻量 RL 架构：全层接收 Layer-0 锚点跨层门控 Value Residual、异构 SWA/Full RoPE、`ReLU^2` 门控 FFN 与 F32 绑定 `lm_head`，`H=768, V=32,896`，150M）；`Quark-150M-1M-RL-Q8_0.gguf`（`242.65 MiB`）/ `Q4_K_M`（`180.71 MiB`）；`-np 8 -cb` 峰值 ION 仅 `632.1 / 585.8 MiB`；来源：[HF](https://huggingface.co/empero-ai/Quark-150M-1M-RL-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -r 3`，最多 5 条）
| 版本 | 量化 / 上下文 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | tg128 d=8K (t/s) | PPL (4c, ΔPPL vs CPU) | Logits Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| PR #163 | `Q8_0` (`243 MiB`) | **11,752.95** | **9,128.34** | **315.86** | **279.17** | **245.74** | **23.5238** (`-0.18%` vs CPU `23.5671`) | `0.999950` / **`31/31 (100%)`** | PASS |
| PR #163 | `Q4_K_M` (`181 MiB`) | **11,858.38** | **9,214.24** | **385.76** | **324.70** | **276.20** | **25.3229** (`-0.29%` vs CPU `25.3964`) | `0.999849` / `28/31 (90.3%)` | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批与动态切核（最多 5 条）
| 版本 | 量化 | B=1 S_TG (t/s) | B=2 S_TG (t/s) | B=4 S_TG (t/s) | B=8 S_TG (t/s) | 1c / 2c / 4c `tg128` (t/s) | `-np 4/8 -cb` 峰值 ION | 一致性 |
|---|---|---:|---:|---:|---:|---|---:|---|
| PR #163 | `Q8_0` | 258.49 | 404.95 | 625.70 | **891.94** | `174.43 / 245.91 / 312.59` | `499 / 632 MiB` | `4/4` & `8/8` 零串扰 + 1/2/4c & 投毒一致 |
| PR #163 | `Q4_K_M` | 295.30 | 454.35 | 704.63 | **928.68** | `211.48 / 312.47 / 371.31` | `447 / 586 MiB` | `4/4` & `8/8` 零串扰 + 1/2/4c & 投毒一致 |

---

<a id="model-gpt-oss-20b"></a>
### 2.25 OpenAI gpt-oss-20b

- **规格与来源**：`gpt-oss`（24L 1:1 交错 `SWA=128` + Full Attention 纯稀疏 `MXFP4` MoE，`H=2880, heads=64/8, head_dim=64, E32/k4, ffn_exp=2880, V=201,088`，`SWIGLU_OAI` 限幅门控 + 每头可学习 `attn_sinks` + 全套 MoE 专家偏置 `ADD_ID`，20.9B / A3.6B）；`gpt-oss-20b-MXFP4.gguf`（`11.278 GiB`）；32GB 单芯静态 / 单流峰值 / `B=8` 峰值 ION：`11.50 / 11.44–12.28 / 12.18 GiB`（`-ub 2048` 峰值 `13.52 GiB`），双芯 `TP=2` 每卡 `6.35 / 5.73 GiB`、`PP=2` 每卡 `5.89 / 6.10 GiB`（适配 32GB 单芯及 16GB 双芯）；来源：[HF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) · [MS](https://www.modelscope.cn/models/ggml-org/gpt-oss-20b-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与长上下文（`llama-bench -fa 1 -ngl 99 -r 3 -lm none`，最多 5 条）
| 版本 | 参数 / 深度 | pp512 (t/s) | pp2048 (t/s) | pp4096 (t/s) | tg128 (t/s) | 长文保持率 | Peak ION | PPL (ΔPPL vs CPU) | Logits Cos / Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #135/#164 | `d=0` (`-ub 512`) | **1,213.72** | **898.26** | **766.13** | **31.04** | `100.0%` | `11.44–12.01 GiB` | **460.6002** (`+0.52%`, 10c) | prefill `0.999909` / decode **`0.999957`** (Top-5 100%) |
| PR #135/#164 | `d=0` (`-ub 2048`) | — | **1,178.91** | — | **31.04** | — | `13.52 GiB` | — | Greedy 3 步与 CPU 精确一致 |
| PR #135/#164 | `d=2048` | — | — | — | **30.24** | **97.4%** | — | — | `fallback=0` |
| PR #135/#164 | `d=8192` | — | — | — | **28.58** | **92.1%** | `12.28 GiB` | — | `fallback=0` |

#### 条件 A2：单芯 SoC 4 核 — 并发合批与服务（`512+128`, `-c 8192`，最多 5 条）
| 版本 | 工具 / 模式 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #164 | `llama-batched-bench` | 29.58 | 37.18 | 58.93 | **93.57** (`3.16×`) | **1,045.05** | `12.18 GiB` | `fallback=0` |
| PR #164 | `llama-server` (`-np 4/8 -cb`) | — | — | `HOMO 70.69` | `HOMO 83.38–89.92` | — | `11.62 / 11.75 GiB` | 同质 & 错峰异质 `4/4` & `8/8` 零串扰（`115/115 llm_fused`） |

#### 条件 B：双芯协同 `TP=2 C2C=1` 与 `PP=2`（SoC `dev 0` + PCIe EP `dev 1`，最多 5 条）
| 版本 | 模式 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | 加速比 | 双卡 Peak ION | 精度与双卡投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #164 | **`TP=2 C2C=1`** (`-ub 512`) | **1,038.90** | **1,038.74** | **50.54 稳态** (`44.78` 含首轮 JIT) | **49.46 稳态** (`97.9%`) | **`tg 1.63×–1.64×`** / `pp2K 1.16×` | `6.35 + 5.73 GiB` | vs 单芯 `Cos 0.999931–0.999939` (Top-5 一致)，双卡投毒 SHA-256 一致 |
| PR #164 | **`PP=2`** (`-ub 512`) | **1,129.38** | **1,120.40** | 29.51 | — | **`pp2K 1.25×`** | `5.89 + 6.10 GiB` | Greedy `-n 32` 与单芯 4c SHA-256 100% 逐字节一致 |

#### 条件 C：`1/2/4-Core` 动态切核（单芯 `-p 512 -n 128`，最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #164 | `pp512` | 392.17 | 735.42 (`1.88×`) | **1,200.27** | **`3.06×`** | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #164 | `tg128` | **9.63** | 18.20 (`1.89×`) | **30.17** | **`3.13×`** | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

## 3. 多模态视觉与全模态模型（VLM / Omni）

> 注：兼备多模态 `mmproj-BF16` 的主力对话模型（[Qwen3.5-4B](#model-qwen35-4b)、[Qwen3.5-9B](#model-qwen35-9b)、[Qwen3.6-35B-A3B](#model-qwen36-35b-a3b)）的 4 核融合 ViT 实测已随各自小节登记；本章收录专职 VLM 与全模态模型。

<a id="model-minicpm-v-47-35b-a3b"></a>
### 3.1 MiniCPM-V-4.7-35B-A3B

- **规格与来源**：`qwen35moe`（30×GDN + 10×FA，`E256/k8`，35B/A3B）+ 27L SigLIP + Layer-6 窗口注意力 `vit_merger` + 2×2 `DownsampleMLP`（16× / 4× 双模式），`MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf`（`19.713 GiB`）+ `mmproj-model-f16.gguf`（16×，`1.04 GiB`）/ `mmproj-model-f16-4x.gguf`（4×）；静态 / 峰值 ION（`-c 9728`）：`22.22 / 23.01 GiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [MS](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-gguf)。

#### 条件 A：单芯 SoC 4 核 — 单流服务与精度（最多 5 条）
| 版本 | 负载规格 | TTFT (s) | 独立 Prefill (t/s) | TPS (t/s) | PPL (ΔPPL) | Cos / 客观集 | 投毒 |
|---|---|---:|---:|---:|---|---|---|
| PR #31 | `llama-server` (`512+128`) | 0.472 | 1,351.3 | **41.64** | 9.4088 (`-0.08%` vs CUDA) | `cos512 0.99948` | PASS |
| PR #31 | `llama-server` (`2K+128`) | 1.693 | 1,695.3 | **40.25** | — | 70 题 `64/70 (91.4%)` | PASS |
| PR #31 | `llama-server` (`8K+128`) | 6.930 | 1,559.1 | **38.50** | — | — | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION / 一致性 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #35 | `llama-batched-bench` | 42.22 | 59.63 | 75.24 | **101.39** | 1,284.05 | `23.01 GiB` / `fallback=0` |
| PR #35 | `llama-server` (`-np 8 -cb`) | 40.70 | 56.60 | 67.22 | 75.14 | — | 启动 `18.41 s` / `8/8 EXACT` |

#### 条件 B：单芯 SoC 多模态视觉塔（16× / 4×）与 `1/2/4-Core` 切核（PR #136，实硅，最多 5 条）
| 版本 | 模式与分辨率 | 8 核 ARM CPU (ms) | 4 核 NPU 冷态 (ms) | 4 核 NPU 热态 (ms) | vs CPU 加速比 | 2 核 / 1 核热态 (ms) | 视觉输出 Cos | 端到端 `zyxt` Logits Cos | 2c=4c 与 `1024 MiB` 投毒 |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| PR #136 | 16× `448×448` (`65 tok`) | 189,560.10 | 319.61 | **99.77** | **1,900×** | `170.49` / `252.96` | **0.999851** | **0.999301**（Top-5 100%） | 逐字节一致 |
| PR #136 | 4× `448×448` (`257 tok`) | 370,348.62 | 419.34 | **125.00** | **2,963×** | `194.20` / `385.95` | **0.999841** | **0.999134**（Top-5 100%） | 逐字节一致 |
| PR #136 | 16× HD `1280×960`（7 切片） | — | 1,073.55 | **705.71** | 亚秒级 | — | **0.999809** | `fallback=0` | PASS |
| PR #136 | 4× HD `1280×960`（7 切片） | — | 1,381.29 | **897.04** | 亚秒级 | — | **0.999788** | `fallback=0` | PASS |

> 注：PR #136 同期在 `llama-bench`（最新上游 `llama.cpp`）复测文本主干零退化：`pp512 = 1,340.84 t/s`、`tg128 = 44.48 t/s`（`B=4 S_TG = 73.58 t/s`，`fallback=0`）；`v1.4.0`（PR #142）持久化 F16→BF16 权重缓存令原生 `mmproj-model-f16.gguf`（`448×448`）实测冷态 `387 ms`、热态 **`99 ms`**（100% 追平手转 BF16）。

#### 条件 C：双芯（SoC + PCIe EP）`TP=2 C2C=1`（`v1.4.0`，最多 5 条）
| 版本 | 参数 | pp512 (t/s) | pp2048 -ub512 (t/s) | pp2048 -ub2K (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| v1.4.0 | `TP=2 C2C=1`（`Q4_K_M`） | **1,351.50** (`1,289.6`) | **1,257.62** | **1,932.61** | **73.61** (`tg64 76.52`) | **72.54** | `fallback=0`，2.6 GiB Host 零 OOM |

---

<a id="model-minicpm-v-47-1b"></a>
### 3.2 MiniCPM-V-4.7-1B

- **规格与来源**：混合 GDN+FA + 非对齐 `vocab=248094` + 非 RoPE ViT/Resampler（1B），`MiniCPM-V-4_7-1B-Q4_K_M.gguf`（`640.9 MiB`）+ `mmproj-model-f16.gguf`（`1.03 GiB`）；NPU 权重 ION `536.6 MiB`；来源：[HF](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf)。

#### 条件 A：单芯 SoC 4 核 — 文本单流（最多 5 条）
| 版本 | 冷加载 (s) | pp64 (t/s) | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (ΔPPL) | Cos | 投毒 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| PR #40 | 1.50 | 4,151.2 | **7,097.2** | **6,615.7** | **130.65** | 19.6345 (`-0.25%` vs CPU) | `0.998403` | `64/64 PASS` |

#### 条件 A2：单芯 SoC 4 核 — 文本并发合批（`1K+128`，最多 5 条）
| 版本 | 工具 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | fallback |
|---|---|---:|---:|---:|---:|---|
| PR #40 | `llama-batched-bench` | 136.14 | 240.27 | 406.14 | **624.91** | 0 |

#### 条件 B：多模态视觉编码与 `1/2/4-Core` 切核（最多 5 条）
| 版本 | 场景 | 冷启 / 1 核 | 热态 / 2 核 | 4 核 | vs CPU 加速 | 精度 / 一致性 |
|---|---|---|---|---|---:|---|
| PR #40 | ViT/Resampler (`616×336`) | `951.3 ms` | **`659.2 ms`** | — | **`289.0×`** | 68,608d `Cos 0.999816` |
| PR #40 | 文本 Decode 切核 (`t/s`) | 63.53 | 102.39 | 124.84 | — | 非对齐词表 `fallback=0` |

---

<a id="model-gemma4-e2b"></a>
### 3.3 Gemma-4-E2B-it

- **规格与来源**：`gemma4`（GEGLU + 4-Norm + 0-ION Host Gated PLE + SWA/Full KV + Vision/Audio + Assistant MTP）；
  - `ggml-org`：`Q4_0`（`2.646 GiB`, NPU `1,435.4 MiB`, 省 `1,668 MiB`）/ `Q8_0`（`4.626 GiB`, NPU `2,343.0 MiB`, 省 `2,788 MiB`）+ `mmproj-BF16`（`941.1 MiB`）+ `mtp`；[HF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF)
  - `unsloth`：`Q4_K_M`（`2.893 GiB`, NPU `1,541.0 MiB`, 省 `1,756 MiB`）；[HF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流（最多 5 条）
| 版本 | 权重源与量化 | 冷加载 (s) | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (ΔPPL) | Cos / Top1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| PR #41 | `ggml-org Q4_0` | 2.87 | 3,703.8 | 3,538.4 | **61.88** | 65.56 (`+0.30%`) | `0.999655` / `63/64` | PASS |
| PR #41 | `ggml-org Q8_0` | 3.18 | 4,076.4 | 3,947.5 | **41.16** | 205.78 (`-0.32%`) | `0.999932` / `63/64` | PASS |
| PR #41 | `unsloth Q4_K_M` | 3.00 | **4,271.6** | **4,100.2** | **60.68** | 208.19 (`-0.57%`) | `0.999812` / `62/64` | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`, `-c 10240`，最多 5 条）
| 版本 | 量化 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #41 | `ggml-org Q4_0` | 57.96 | 107.98 | 197.99 | **342.82** | `5.91×` | 3,248.18 | `server -np 4` 零串扰 |
| PR #41 | `unsloth Q4_K_M` | 56.92 | 105.07 | 194.89 | **335.99** | `5.90×` | 3,130.42 | `fallback=0` |

#### 条件 B：多模态（Vision / Audio）与 Assistant MTP（最多 5 条）
| 版本 | 子模态 / 配置 | 单模耗时 / 速率 | 对比基线 | 提速 / 倍率 | 精度 / 接受率 |
|---|---|---:|---:|---:|---|
| PR #41 | Vision (`gemma4v`, `mmproj BF16`) | **`2,715 ms`** | CPU `>150 s` | **`>55×`** | 16L ViT 837 节点 100% 融合 |
| PR #41 | Audio (`gemma4a`, 5 s 中文) | **`14,314 ms`** | CPU `32,233 ms` | **`2.25×`** | 准确转写中文语音 |
| PR #41 | Assistant MTP (`Q4_0`, `n_max=4`) | **`78.73 t/s`** | 单模 `61.88 t/s` | **`+27.2%`** | 接受率 `90/146 (61.6%)` |
| PR #41 | Assistant MTP (`Q8_0`, `n_max=4`) | **`68.19 t/s`** | 单模 `41.16 t/s` | **`+65.7%`** | 接受率 `92/134 (68.7%)` |

#### 条件 C：`1/2/4-Core` 动态切核（`ggml-org Q4_0`，最多 5 条）
| 版本 | 指标 | 1 核 (t/s) | 2 核 (t/s) | 4 核 (t/s) | 4c/1c | fallback |
|---|---|---:|---:|---:|---:|---|
| PR #41 | `pp512` | 2,333 | 3,465 | 4,270 | `1.83×` | 0 |
| PR #41 | `tg128` | 29.47 | 49.68 | 63.22 | `2.15×` | 0 |

---

<a id="model-gemma4-e4b"></a>
### 3.4 Gemma-4-E4B-it

- **规格与来源**：`gemma4` 全模态 4B 级 + Assistant MTP；
  - `ggml-org`：`Q4_0`（`4.276 GiB`, NPU `2,851.8 MiB`, 省 `2,192 MiB`）/ `Q8_0`（`7.480 GiB`, NPU `4,788.9 MiB`, 省 `3,536 MiB`）+ `mmproj-BF16`（`945.6 MiB`）+ `mtp`；[HF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)
  - `unsloth`：`Q4_K_M`（`4.635 GiB`, NPU `3,155.2 MiB`, 省 `2,208 MiB`）；[HF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流（最多 5 条）
| 版本 | 权重源与量化 | 冷加载 (s) | pp512 (t/s) | pp2048 (t/s) | tg128 (t/s) | PPL (ΔPPL) | Cos / Top1 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|---|
| v1.4.0 | `ggml-org Q8_0` (`-ub 512 / 2K`) | — | **2,587.97** (`+19.9%`) | **2,386.21** (`-ub 2K` 后端反超) | **21.97** (`d=2K 21.14`) | `51.89` (`-c 512 4c`) | `CB B=8 S_TG 152.98` (`+13.8%`) | PASS |
| PR #41 | `ggml-org Q4_0` | 4.13 | **2,263.8** | **2,181.9** | **34.18** | 41.13 (`+0.27%`) | `0.999699` / `62/64` | PASS |
| PR #41 | `ggml-org Q8_0` | 4.77 | 2,158.3 | 2,152.1 | 21.73 | 77.50 (`+0.48%`) | `0.999812` / **`64/64`** | PASS |
| PR #41 | `unsloth Q4_K_M` | 4.31 | 2,233.6 | 2,157.2 | **32.07** | 80.05 (`-0.39%`) | `0.999506` / `63/64` | PASS |

#### 条件 A2：单芯 SoC 4 核 — 并发合批（`1K+128`，最多 5 条）
| 版本 | 量化 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 扩展 | B=8 S_PP (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| v1.4.0 | `ggml-org Q8_0` | 21.50 | — | 81.62 | **152.98** | `7.12×` | **2,158.45** |
| PR #41 | `ggml-org Q4_0` | — | — | — | **188.20** | `5.81×` | 1,614.33 |
| PR #41 | `ggml-org Q8_0` | — | — | — | 134.47 | `6.37×` | 1,761.08 |
| PR #41 | `unsloth Q4_K_M` | 31.03 | 59.17 | 106.41 | **178.65** | `5.76×` | 1,801.04 |

#### 条件 B：多模态（Vision / Audio）与 Assistant MTP（最多 5 条）
| 版本 | 子模态 / 配置 | 单模耗时 / 速率 | 对比基线 | 提速 / 倍率 | 精度 / 接受率 |
|---|---|---:|---:|---:|---|
| v1.4.0 | Vision (`gemma4v 16L`, `BF16`, 热 / 冷) | **`80 ms`** (`冷 392 ms`) | PR #41 `2,814 ms` | **`35.2×`** | `fallback=0`，场景识别准确 |
| v1.4.0 | Audio (`gemma4a 12L`, `BF16`, 4.2s 中文, 热 / 冷) | **`48 ms`** (`冷 1,166 ms`) | PR #41 `16,248 ms` | **`338.5×`** (`87.5×` 实时) | `fallback=0`，中文逐字精准转写 |
| PR #41 | Assistant MTP (`Q4_0`, `n_max=4`) | **`58.13 t/s`** | 单模 `34.18 t/s` | **`+70.1%`** | 接受率 `90/146 (61.6%)` |
| PR #41 | Assistant MTP (`Q8_0`, `n_max=4`) | **`44.57 t/s`** | 单模 `21.73 t/s` | **`+105.1% (2.05×)`** | 接受率 `90/140 (64.3%)` |

---

<a id="model-gemma4-12b"></a>
### 3.5 Gemma-4-12B-it

- **规格与来源**：`gemma4`（48L Dense：5:1 SWA+Full + 4-Norm + GEGLU，`PLE=0`，11.91B），`gemma-4-12b-it-Q4_K_M.gguf`（`6.633 GiB`）+ `mmproj-BF16.gguf`（`167 MiB`，原生统一投影器 `gemma4ua`/`gemma4uv`）；静态 / 单流峰值 / `B=8` 峰值 ION：`7.30 / 8.35 / 9.27 GiB`；冷/热加载 `6.44 / 6.08 s`；来源：[HF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流与合批（零代码改动，最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL / Cos / Top1 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #100 | `llama-bench` (`-ub 512 -lm none`) | **903.01** | **840.39** | **14.26** | — | — | — | 503.61 vs CPU 539.46 (`ΔNLL -1.09%`), `Cos 0.9977` / `15/16` | PASS |
| PR #100 | `batched-bench` (`128+32`, `-c 4096`) | `B=8 S_PP 691.5` | — | 14.00 | 27.36 | 52.33 | **96.01** | `llama-server -np 4`: 4/4 一致 | PASS |

#### 条件 B：多模态与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 / 英文 | 2 核 / 中文 | 4 核 | 4c/1c | 精度 / 备注 |
|---|---|---:|---:|---:|---:|---|
| PR #100 | `pp512` (`t/s`) | 280.56 | 531.92 | **898.77** | `3.20×` | 1/2/4c 贪心 SHA-256 逐字节一致 |
| PR #100 | `tg128` (`t/s`) | 6.37 | 11.43 | **14.28** | `2.24×` | 1/2/4c 贪心 SHA-256 逐字节一致 |
| PR #100 | Audio (`gemma4ua`, NPU 4c) | `10 ms` (11s EN) | `8 ms` (4.2s ZH) | — | — | 中英文语音均准确转写，`fallback=0` |
| v1.4.0 | Vision (`gemma4uv`, 默认无环境变量融合) | `59–71 ms` (冷) | **`25 ms`** (热) | **`21.0×` / `59.5×`** | — | 较旧 `NO_SD_FUSION=1` (`1,488 ms`) 提速 `21×–59.5×`，`fallback=0`，VQA 与 `1024 MiB` 投毒逐字节一致 |

> **视觉注记（`gemma4uv`）**：`v1.4.0` 已完全修复并锁死默认 `cv84x6-sd` 融合路径，**无需设置任何环境变量**即可在单芯 NPU 4 核上以 `25 ms` 热态（`59–71 ms` 冷态）完成视觉编码与端到端看图问答（峰值 ION 净增 `12.90 GiB`，`0 NaN`）。

---

<a id="model-gemma4-26b-a4b"></a>
### 3.6 Gemma-4-26B-A4B-it

- **规格与来源**：`gemma4`（30L 异构 5:1 SWA+Full `k_eq_v` + 并行 Dense `FFN=2112` 与稀疏 MoE `E128/k8, ef=704` + GeGLU + `down_exps_scale`，总参 `25.23B` / 激活 `~3.84B`，`PLE=0`）+ `gemma4v` 27L ViT；Google 官方 QAT `gemma-4-26B_q4_0-it.gguf`（`13.448 GiB`）+ `gemma-4-26B-it-mmproj.gguf`（`1.113 GiB`）；静态 / 单流峰值 / `B=8` 峰值 ION：`13.47 / 14.39 / 15.09 GiB`（32GB 单芯充裕运行）；冷/热加载 `11.84 / 10.40 s`；来源：[HF: google (QAT Q4_0)](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) · [HF: unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（`1-Launch/token`，最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 / B=1 | tg128 d=2K / B=2 | B=4 (t/s) | B=8 S_TG (t/s) | PPL / Cos / Top1 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #100 | `llama-bench` (`-ub 512 -lm none`) | **1,217.68** | **1,215.83** | **41.60** | **36.25** (`d=2048`) | — | — | 1,292.46 vs CPU 1,371.02 (`ΔNLL -0.82%`), `Cos 0.9787` / `14/16` | PASS |
| PR #100 | `batched-bench` (`128+32`, `-c 4096`) | `B=8 S_PP 754.0` | — | 38.56 | 56.83 | 73.70 | **87.17** | `llama-server -np 4`: 4/4 一致 | PASS |

#### 条件 B：多模态 `gemma4v` 与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 / 单图 | 2 核 / 多图 | 4 核 | 4c/1c | 一致性 / 备注 |
|---|---|---:|---:|---:|---:|---|
| PR #100 | `pp512` (`t/s`) | 570.30 | 955.19 | **1,222.55** | `2.14×` | 1/2/4c 贪心 SHA-256 逐字节一致（`1c vs 4c Cos 1.000000`） |
| PR #100 | `tg128` (`t/s`) | 18.56 | 32.24 | **41.43** | `2.23×` | 1/2/4c 贪心 SHA-256 逐字节一致 |
| PR #100 | Vision (`gemma4v` 27L ViT, `780×493`) | `10,800 ms` | `10,030 / 9,121 ms` | — | — | 首跑基线；LLM `fallback=0` |
| v1.4.0 | Vision (`gemma4v` 27L ViT, 冷 / 热) | `790 ms` (冷) | — | **`190 ms`** (热) | **`56.8×`** | `fallback=0`，场景与细节精准识别 |

#### 条件 C：双芯（SoC + PCIe EP）并行协同 — `TP=2 C2C=1`（`v1.4.0`，最多 5 条）
| 版本 | 场景 | 单芯 `dev0` (t/s) | 双芯 `TP=2 C2C=1` (t/s) | 相对单芯加速 | 相对旧 TP=2 | 峰值 ION (`dev0`) / 投毒 |
|---|---|---:|---:|---:|---:|---|
| v1.4.0 | `pp512 (-ub 512)` | 1,270.77 | **1,538.86** | **`1.21×`** | **`4.26×`** | `10,464.7 MiB` / 3 路贪心+投毒逐字节一致 |
| v1.4.0 | `pp2048 (-ub 512)` | 781.53 | **1,415.13** | **`1.81×`** | — | `fallback=0`，退出归零 |
| v1.4.0 | `pp2048 (-ub 2048)` | 1,113.85 | **1,641.74** | **`1.47×`** | **`4.35×`**（彻底逆转 `0.40×` 倒挂） | `fallback=0` |
| v1.4.0 | `tg128 (d=0 / d=2048)` | `42.31 / 36.92` | **`69.49 / 59.95`** | **`1.64× / 1.62×`** | **`1.38× / 1.34×`** | `CB B=4 S_TG 69.62 t/s` |

---

<a id="model-qwen3-vl-8b"></a>
### 3.7 Qwen3-VL-8B-Instruct

- **规格与来源**：`qwen3vl`（36L Dense QK-Norm + 3 层 LLM `DeepStack` 残差注入 + 27L ViT 分段融合与 3 路 `qwen3vl_merger`，8.2B）；`Qwen3VL-8B-Instruct-Q4_K_M.gguf`（`4.682 GiB`）+ `mmproj-Qwen3VL-8B-Instruct-F16.gguf`（`1.079 GiB`）；文本与多模态全图 `fallback=0`（27/27 层 ViT 拆为 `4 VitStack + 3 DeepStack VisionMlp` 全 NPU 融合）；来源：[HF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (10c, ΔPPL vs CPU) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #99 | `llama-bench` (`-fa 1 -ub 512`) | **1,139.51** | **1,097.78** | **21.18** | — | — | — | **9.9365** vs CPU 9.9506 (`-0.142%`) | PASS |
| PR #99 | `batched-bench` (`128+64`, `-c 4096`) | `B=8 S_PP 1,024.4` | — | 20.58 | 40.24 | 78.43 | **144.73** (`7.03×`) | `S_total 338.53 t/s` | PASS |

#### 条件 B：多模态 ViT 与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 | 2 核 | 4 核 | 加速比 | 精度 / 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #99 | `pp512` (`t/s`) | 411.13 | 743.31 | **1,139.51** | `2.77×` | 文本 1/2/4c + 投毒 SHA-256 逐字节一致 |
| PR #99 | `tg128` (`t/s`) | 9.74 | 17.27 | **21.18** | `2.17×` | 多模态 1/2/4c + 投毒 SHA-256 逐字节一致 |
| PR #99 | 单图 ViT 编码（冷 / 热） | `1,945 ms` | `1,567 ms` | **`1,257 / 826 ms`** | **`65.5×`** vs CPU (`82.9 s`) | `B=4` 多图 `826–832 ms/图`；OCR 与主体 VQA 准确 |

---

<a id="model-gemma4-31b"></a>
### 3.8 Gemma-4-31B-it

- **规格与来源**：`gemma4`（60L Dense：50×SWA `1024, kv=16, d=256` + 10×Full `kv=4, d=512`，`H=5376, FFN=21504, softcap=30.0`，30.7B）+ `gemma4v` ViT + 官方 4L 外部 KV 共享 `gemma4-assistant` MTP；Google 官方 QAT `gemma-4-31B_q4_0-it.gguf`（`16.439 GiB`）+ `gemma-4-31B-it-mmproj.gguf`（`1.118 GiB`）+ `mtp-gemma-4-31B-it-Q8_0.gguf`（`0.479 GiB`）；静态 / `B=8` 峰值 ION（`-c 4096`）：`20.13 / 20.87 GiB`（32GB 单芯可装）；冷/热加载 `66.89 / 12.26 s`；来源：[HF: google (QAT Q4_0)](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) · [HF: unsloth (MTP)](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 / B=1 | tg128 d=2K / B=2 | B=4 (t/s) | B=8 S_TG (t/s) | PPL / LogProb Cos / Top-1 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #109 | `llama-bench` (`-ub 512 -lm none`) | **381.46** | **352.69** | **6.44** | **5.98** (`d=2048`) | — | — | 1,740.62 vs CPU 1,705.93 (`ΔNLL +0.0201`), `Cos 0.999959` / `96.47%` | PASS |
| PR #109 | `batched-bench` (`256+128`, `-c 4096`) | `B=8 S_PP 301.7` | — | 6.27 | 12.11 | 22.70 | **40.32** (`6.43×`) | `llama-server -np 4`: 4/4 一致 | PASS |

#### 条件 B：官方 4L 外部 KV 共享 MTP、`gemma4v` 与 `1/2/4-Core` 切核（最多 5 条）
| 版本 | 场景 / 指标 | 基线 / 1 核 | 实测 / 2 核 | 4 核 / 提速 | 接受率 / 一致性 |
|---|---|---:|---:|---|---|
| PR #109 | `gemma4-assistant` MTP（代码 / 数学 / 散文） | `6.25 / 6.09 / 6.25 t/s` | — | **`11.34 / 11.28 / 10.67 t/s`** (**`1.71×–1.85×`**) | 接受率 `29.8%–33.0%`；代码 & 数学 `greedy_eq=True`；`fallback=0` |
| PR #109 | `gemma4v` 单图 / 多图 VQA（首跑基线） | `7,995–9,765 ms` (单图) | `8,421 + 8,839 ms` (双图) | LLM 60L `fallback=0` | 卧室细节、长段文字 OCR 与双图对比均准确 |
| v1.4.0 | `gemma4v` 27L ViT（冷 / 热） | `803 ms` (冷) | — | **`191 ms`** (热，**`41.9×–51.1×`**) | `vit_fused=2/2`, `llm_fused=54/54`, `fallback=0` |
| PR #109 | `pp512` 切核 (`t/s`) | 110.85 | 214.36 | **378.10** (`3.41×`) | 1/2/4c 贪心 SHA-256 逐字节一致 |
| PR #109 | `tg128` 切核 (`t/s`) | 2.86 | 5.21 | **6.44** (`2.25×`) | 60L 单核无 `cmd_id` 溢界 |

---

<a id="model-qwen3-vl-4b"></a>
### 3.9 Qwen3-VL-4B-Instruct

- **规格与来源**：`qwen3vl`（36L Dense QK-Norm + ViT，4B），`Qwen3VL-4B-Instruct-Q4_K_M.gguf`（`2.326 GiB`）+ `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`（`0.423 GiB`）；16GB/8GB 单芯轻量 VLM 闭环且可与 `FLUX.3 Image Klein` 共用文本编码器；来源：[HF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与合批（最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (8c, ΔPPL vs CPU) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #112 | `llama-bench` (`-fa 1`) | **1,764.36** | **1,635.77** | **37.44** | — | — | — | **17.4316** vs CPU `17.3674` (`+0.37%`) | PASS |
| PR #112 | `llama-batched-bench` (`B=1..8`) | `B=8 S_PP 1,738.6` | — | 35.72 | 68.48 | 131.38 | **234.14** | `S_total 760.84 t/s` | PASS |

#### 条件 B：多模态 ViT 与 `1/2/4-Core` 动态切核（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 | 2 核 | 4 核 | 加速比 | 精度 / 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #112 | `pp512` (`t/s`) | 676.23 | 1,207.30 | **1,696.91** | `2.51×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #112 | `tg128` (`t/s`) | 17.53 | 30.26 | **37.24** | `2.12×` | 1/2/4c + `1024 MiB` 投毒 SHA-256 逐字节一致 |
| PR #112 | ViT 单图编码与 VQA (`-c 4096`) | — | — | **`1,392 ms`** | **`11.4×`** vs CPU (`15,842 ms`) | 图文问答与 CPU 100% 逐字符一致，`fallback=0` |

---

<a id="model-medgemma-2-e4b"></a>
### 3.10 MedGemma-2-E4B-it

- **规格与来源**：`gemma4`（42L 4-Norm + `shared_kv_layers=18` + `PLE=256` + GeGLU + `vocab=262144`）+ `gemma4v` 16L ViT + `gemma4a` 12L 流式医疗语音 Conformer（含幅值谱 STFT-Mel 预处理融合）；`ggml-org` `medgemma-2-E4B-it-Q4_K_M.gguf`（`5.261 GiB`）+ `mmproj-BF16.gguf`（`0.923 GiB`）/ `mmproj-Q8_0.gguf`（`0.521 GiB`）；峰值 ION（含 `pp4096`/CB）：`6,394 MB`（`NPU=6,394 MB, VPP=0 MB`，退出归零）；来源：[HF: ggml](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流（零环境变量直启，最多 5 条）
| 版本 | 量化 / 参数 | pp512 (t/s) | pp2048 -ub512 (t/s) | pp2048 -ub2K (t/s) | pp4096 -ub2K (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | PPL (ΔPPL vs CPU) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| v1.3.0 | `Q4_K_M` (`-fa 1`) | **1,026.84** | **1,362.78** | 1,024.25 | **1,199.10** | **29.61** | **28.05** | `28.8891` vs `28.9857` (`-0.333%`) | PASS |

#### 条件 A2：单芯 SoC 4 核 — 连续合批（最多 5 条）
| 版本 | 工具 / 负载 | B=1 S_TG (t/s) | B=4 S_TG (t/s) | B=8 S_TG (t/s) | B=8/B=1 扩展 | S_tot (t/s) | `fallback` |
|---|---|---:|---:|---:|---:|---:|---|
| v1.3.0 | `batched-bench` (`128+16`) | 27.69 | 97.56 | **175.34** | `6.33×` | — | `0` |
| v1.3.0 | `batched-bench` (`128+32`) | 28.23 | 99.44 | **179.09** | `6.34×` | 472.24 | `0` |

#### 条件 B：多模态（`gemma4v 16L` / `gemma4a 12L`）与动态切核（最多 5 条）
| 版本 | 模态 / 精度 | 冷启动耗时 | 热态耗时 | RTF / 实时倍数 | `fallback` | 输出准确性 / 一致性 |
|---|---|---:|---:|---|---|---|
| v1.3.0 | `gemma4v 16L` (`BF16`, 胸片 VQA) | `877–905 ms` | **`184 ms`** | — | `0` (`vit_fused=1/1`) | 准确识别右肺下野斑片状融合影 |
| v1.3.0 | `gemma4v 16L` (`Q8_0`, 胸片 VQA) | `887–897 ms` | **`206 ms`** | — | `0` (`vit_fused=1/1`) | 准确识别右肺下野浸润/实变影 |
| v1.3.0 | `gemma4a 12L` (`BF16`, 5s 医疗语音) | `1,206–1,212 ms` | **`50 ms`** | `0.010×` (`100×` 实时) | `0` (`llm_fused=2/2`) | STFT-Mel+Conformer 全融合，医疗口述逐词精准转写 |
| v1.3.0 | `gemma4a 12L` (`Q8_0`, 5s 医疗语音) | `199–200 ms` | **`49 ms`** | `0.0098×` (`102×` 实时) | `0` (`llm_fused=2/2`) | 与 BF16 转写逐词一致 |
| v1.3.0 | 动态切核 (`1c / 2c / 4c`) + `1024 MiB` 投毒 | — | — | — | `0` | `4/4` 贪心 100% 逐字节一致 |

---

<a id="model-medgemma-2-26b-a4b"></a>
### 3.11 MedGemma-2-26B-A4B-it

- **规格与来源**：`gemma4`（30L 5:1 SWA+Full `k_eq_v` + 并行 Dense `FFN=2112` 与稀疏 MoE `E128/k8, ef=704` + GeGLU + `down_exps_scale`，`ggml-org Q4_K_M` 含原生 `GGML_TYPE_Q5_0` `K=704` 专家降维矩阵、`unsloth UD-Q4_K_XL` 含原生 `Q5_1`）+ `gemma4v` 27L ViT（`head_dim=72, ffn=4304`）；`medgemma-2-26B-A4B-it-Q4_K_M.gguf`（`15.267 GiB`）+ `mmproj-BF16.gguf`（`1.113 GiB`）/ `mmproj-Q8_0.gguf`（`0.751 GiB`）；32GB 单芯零环境变量直启峰值 ION **`20,609 MB`**（`NPU=20,609 / 24,320 MB, VPP=0 MB`，余量 `> 7.6 GiB`）；来源：[HF: ggml](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF) · [HF: unsloth](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 单流与连续合批（最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 -ub512 (t/s) | pp2048 -ub2K (t/s) | pp4096 -ub2K (t/s) | tg128 d=0 / B=1 | tg128 d=2K / B=4 | B=8 S_TG (t/s) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1.3.0 | `llama-bench` (`Q4_K_M [Q5_0]`) | **868.16** | 716.23 | **952.72** | **987.84** | **30.08** | **27.14** (`d=2K`) | — | PASS |
| v1.3.0 | `batched-bench` (`128+16`, 专家并集合批) | `B=8 S_PP 654.6` | — | — | — | 27.20 (`B=1`) | **62.26** (`B=4`) | **101.35** (`3.73×`) | PASS |

> **精度注记**：`ppl_corpus.txt`（`-c 128 --chunks 2`）实测 NPU 预填 `44.3962` / `-b 1` 解码 `42.7921` vs CPU `39.3702`（`ΔNLL +3.27%`）；`wiki.test.raw`（`-c 256 --chunks 2`）实测 `1,286.22`（与基座 `Gemma-4-26B-A4B` `1,292.46` 同量级），全程 `fallback=0`。

#### 条件 B：双芯（SoC + PCIe EP）并行协同 — `TP=2` 与 `PP=2`（最多 5 条）
| 版本 | 双芯模式 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | 相对单芯加速 | 单卡峰值 ION (`dev0 / dev1`) | 贪心一致 |
|---|---|---:|---:|---:|---:|---|---|---|
| v1.3.0 | `TP=2 C2C=1`（硬件 C2C AllReduce） | 361.64 | 377.07 (`-ub 2K`) | **50.27** | **44.85** | `tg d=0 1.67×` / `d=2K 1.65×` | `11,661 / 8,190 MB` | 100% 一致 |
| v1.3.0 | `PP=2`（`-ub 2048` 异步流水） | 858.37 | **1,167.28** | 28.18 | — | `pp2K 1.23×` | `10,616 / 9,228 MB` | 100% 一致 |

#### 条件 C：多模态 `gemma4v 27L` 与动态切核（最多 5 条）
| 版本 | 场景 / 精度 | 冷启动耗时 | 热态耗时 | `fallback` | 输出准确性 / 一致性 |
|---|---|---:|---:|---|---|
| v1.3.0 | `gemma4v 27L` (`BF16`, 胸片 VQA) | `2,103–2,115 ms` | **`439 ms`** | `0` (`vit_fused=1/1`) | 精准读出胸片标注与仰卧 AP 体位特征 |
| v1.3.0 | `gemma4v 27L` (`Q8_0`, 胸片 VQA) | `2,170–2,198 ms` | **`481 ms`** | `0` (`vit_fused=1/1`) | 精准读出胸片标注与 AP 体位特征 |
| v1.3.0 | 动态切核 (`1c / 2c / 4c`) + `1024 MiB` 投毒 | — | — | `0` | `4/4` 贪心 100% 逐字节一致 |

---

<a id="model-lfm3-vl-2b"></a>
### 3.12 LiquidAI LFM3-VL-2B

- **规格与来源**：`lfm3` 24L 语言主干（13×`shortconv` + 11×SWA/Full GQA + `attn_gate` + 4-Norm，128K 上下文）+ `lfm3vl` 14L 混合视觉塔（189M：`CONV_2D_DW` 空间门控卷积块与 GQA `16/8` 块交替 + 前置 RMSNorm + 尾部 `2×2` 空间重排 Merger，`512×512 → 256` 视觉 token，整塔 **1-Launch 融合 `fallback=0`**）；`LFM3-VL-2B-Q4_K_M.gguf`（`1.024 GiB`）+ `mmproj-LFM3-VL-2B-BF16.gguf`（`0.353 GiB`）/ `mmproj-LFM3-VL-2B-Q8_0.gguf`（`0.189 GiB`）；文本 / `BF16` 视觉 / `Q8_0` 视觉净峰值 ION：`1,606.05 / 1,604.39 / 1,436.32 MiB`（16GB 端侧极宽松）；来源：[HF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本单流与连续合批（最多 5 条）
| 版本 | 工具 / 负载 | pp512 (t/s) | pp2048 (t/s) | tg128 / B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | PPL (4c, ΔPPL vs CPU) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #132 | `llama-bench` (`Q4_K_M`) | **4,669.13** | **4,165.78** | **80.98** | — | — | — | **168.3234** (`+0.54%` vs CPU `167.4271`) | PASS |
| PR #132 | `llama-batched-bench` (`512+128`) | `B=8 S_PP 4,421.27` | — | 80.18 | 142.06 | 257.46 | **418.38** (`5.22×`) | — | PASS |

#### 条件 B：单芯 SoC 4 核 — `lfm3vl` 14L 混合视觉塔编码（`512×512 → 256 tok`，1-Launch 融合，最多 5 条）
| 版本 | 投影器精度 | 4c 冷启 (ms) | 4c 热态 (ms) | B=4 多图 (ms/图) | 8c ARM CPU (ms) | 热态加速 | 嵌入 Cos (vs CPU) | `fallback` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #132 | `mmproj-BF16` (`361.4 MiB`) | 196.69 | **52.53** | **53.47** (`213.88 ms`) | 150,005.08 | **`2,855.6×`** | **`0.999791`** (`max_abs=0.0170`) | `0` (`10/10`) |
| PR #132 | `mmproj-Q8_0` (`193.6 MiB`) | 170.59 | **48.67** | **48.82** (`195.26 ms`) | 13,870.32 | **`285.0×`** | **`0.999329`** (`max_abs=0.0277`) | `0` (`10/10`) |

> **端到端 VQA/OCR 注记**：`llama-mtmd-cli`（`llm_fused=52, vit_fused=1, fallback=0`）场景描述、交通标志识别及中英数字混排发票 OCR（`BF16` 与 `Q8_0`）均逐字精准提取；文本主干、`BF16`/`Q8_0` 视觉嵌入与端到端多模态 VQA 四项全覆盖通过 `1/2/4-core` + `1024 MiB` 投毒 SHA-256 逐字节一致校验。

#### 条件 C：`1/2/4-Core` 视觉塔动态切核（`512×512` 热态编码，最多 5 条）
| 版本 | 投影器精度 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #132 | `mmproj-BF16` | 111.45 | 66.54 | **52.53** | `2.12×` | 1/2/4c + `1024 MiB` 投毒嵌入 & VQA 逐字节一致 |
| PR #132 | `mmproj-Q8_0` | 111.72 | 66.25 | **48.67** | `2.30×` | 1/2/4c + `1024 MiB` 投毒嵌入 & VQA 逐字节一致 |

---

<a id="model-minicpm-o-55"></a>
### 3.13 OpenBMB MiniCPM-o 5.5（单芯 1Hz 实时全双工全模态 Omni — `OpenBMB/llama.cpp-omni`）

- **规格与来源**：端到端全双工多模态架构（官方 Q4 全套 10 文件合计 `23.83 GiB`）：3D-state GDN + Sparse MoE 语言主干（`o5-llm-q4_k_m-dpo.gguf`, `19.71 GiB`, `E256/k8`）+ 27L SigLIP + 窗口 `vit_merger` 视觉塔（`mmproj-model-f16.gguf`）+ 24L Whisper-medium 流式语音编码器（`minicpmo-apm`, 持久化 F16 KV-Cache 单图融合）+ 20L Llama-768d 语音解码器（`o5-tts-F16.gguf`）+ 16L 流式 DiT/Conformer `Token2Mel` & `causal_hift` 24kHz 声码器；对接公开版 [`OpenBMB/llama.cpp-omni`](https://github.com/OpenBMB/llama.cpp-omni)（`7908efa4`；`v1.4.1` 独立 `cv84x6-gguf-jit-omni` `.deb` 附加包内置多切片越界读修复补丁），64GB 单芯 EVB 全 10 文件全量常驻 NPU（`-ngl 99`，未设 `OMNI_VOC_DEVICE=cpu`）峰值 ION Heap 0 **`25.85–26.00 GiB`**（`< 34 GiB`，退出 **`0 B` 泄漏**）；来源：[HF](https://huggingface.co/openbmb/MiniCPM-o-5_5) · [HF GGUF](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) · [GH](https://github.com/OpenBMB/llama.cpp-omni)。

#### 条件 A：单芯 64GB EVB 4 核 — 全 5 模块 NPU 实测（`v1.4.0` → `v1.4.1`，最多 5 条）
| 版本 | 模块 | 实硅耗时 / 速率 | NPU 接管 / 融合 | 精度与 `1/2/4` 核 + `1024 MiB` 投毒 |
|---|---|---|---|---|
| **v1.4.1** | **全双工 LLM 3-tok / 独立 LLM (`-ngl 99`)** | **全双工 3-tok `85.1 ms` (`-27%~-39%`)**；独立 `pp96 640.9 / tg32 43.55 t/s` | `ONCHIP-1LAUNCH` 扩展至无 LM-head 路径，`fallback=0` | `1/2/4c` + `1024 MiB` 投毒 greedy 逐 token 一致 |
| **v1.4.1** | **流式 `Token2Mel` + `causal_hift`** | **`unit1 1,104.4 / unit2 631.5 / final 524.3 ms`**（`-7.6%~-9.7%`）；`hift cpu_fb 145.7 ms (-35.7%)` | `628/720` `Snake1D` 融进 `AudioConv1D`，`Concat2D` `-94%`，`-892` launches (`-31.8%`) | `1/2/4c` + `1024 MiB` 投毒 WAV **bit-exact** (`cos=1.000000, max_pcm_diff=0`) |
| **v1.4.1** | **流式 APM (`minicpmo-apm`, 1s)** | `cpu_fb 30.77 → 22.24 ms` (**`-27.7%`**)；**1 图融合** `31.5–55.3 ms/s` | `UNARY` fallback `20.79 → 3.76 ms`（`120/120 JointAttention`） | 4 轮流式 KV 缓存 `Cos 0.99996–0.99972` |
| v1.4.0 | **VPM (`mmproj-model-f16`) & TTS (`o5-tts-F16`)** | VPM 单块 **`175.7–194.5 ms`** / 3 切片 **`433.5 ms`**；TTS **`201.55 t/s`** (`4.96 ms/tok`) | `vit_fused=100%`、`tts_causal=100%`，`fallback=0` | VPM 与 APM 并行隐藏 `55–69 ms`；TTS 较 CPU `16.25×` |
| v1.4.0 | **首版全 NPU 基准（PR #145）** | 全双工 LLM 3-tok `117–140 ms`；T2W `unit1 1,215.3 / unit2 683.1 / final 580.9 ms` | `240/240 FusedCfgDitBlock`, `720/720 Snake1D`, `0 NaN` | Whisper 100% 精准转写；`0 B` 泄漏 |

#### 条件 B：官方 `llama-omni-server` 端到端单工 / 1Hz 全双工 / O5 FC 实硅验证（`v1.4.0` → `v1.4.1`，最多 5 条）
| 版本 | 端到端场景 | 实硅单元耗时 | RTF | 融合统计 | 输出质量与系统健康 |
|---|---|---:|---:|---|---|
| **v1.4.1** | **1Hz 全双工 `<\|listen\|>` 稳态单元** | **`572.1–654.1 ms`**（omni `.deb` 解包均值 **`624.6 ms`**） | **`0.62`** | `llm_fused=100%`, `fallback=0`, 3-tok LLM `85.1 ms` | 无手动环境变量直跑 `cv84x6-gguf-jit-omni` `.deb` 通过 |
| **v1.4.1** | **1Hz 全双工 `<\|speak\|>` 稳态单元** | **`unit#4 667.7 ms`**（`.deb` `681.4 ms`）；**`unit#5 1,488.7 ms`**（`-273.7 ms / -15.5%`） | **`0.67`** | `tts_causal=100%`, `0 NaN` | 流式产出文本 + 24kHz WAV，Whisper 精准识别 |
| **v1.4.1** | **单工多切片 `540×960` 图文 / 语音 / TTS** | `540×960` 多切片 **`4.14–4.31 s`** / 语音 `2.49–2.58 s` / TTS 24kHz `0 NaN` | — | `vit_fused=100%`, `omni.cpp` 多切片补丁生效 | 修复 `vision_embed[i]` 越界读（`0 OOB / 0 NaN`），精准识别 16 层与运行方向；退场 `0 B` 泄漏 |
| v1.4.0 | **O5 FC 工具调用全双工** | **`805.3 ms`**（`.deb` 复验 `get_weather` 全通） | **`0.81`** | `llm_fused 52/52 (100%)` | 实时流式触发 `response.spoken.delta` 与 `tool_call` |
| v1.4.0 | **首版 1Hz 全双工基准（PR #145）** | `<\|listen\|>` 均值 `639.6 ms` / `<\|speak\|>` `771.3 ms` | `0.64 / 0.77` | 全 5 模块 100% NPU 接管，`0 B` 泄漏 | 单芯 64GB EVB 首次跑通 `< 880 ms` 实时全双工 |

---

<a id="model-paddleocr-vl-18"></a>
### 3.14 PaddlePaddle PaddleOCR-VL-1.8（0.9B 专职文档 OCR VLM）

- **规格与来源**：`paddleocr`（Apache-2.0，467M 18L GQA M-RoPE 语言主干 + 439M 27L 动态分辨率 NaViT 视觉塔 `H=1152, ff=4304, hd=72, patch=14`，含 `GGML_SCALE_FLAG_ANTIALIAS` 抗锯齿双线性位置嵌入缩放、连续双 Post-LayerNorm 与 `2×2 pixel_unshuffle` Merger）；官方原生 BF16 双文件 `PaddleOCR-VL-1.8-GGUF.gguf`（`893 MiB`）+ `PaddleOCR-VL-1.8-GGUF-mmproj.gguf`（`841 MiB`，亦实测 `Q8_0` `473 MiB` / `Q4_K_M` `284 MiB`）；总峰值 ION `< 2.2 GiB`（8GB/16GB 端侧极宽松，运行时须携带 `--jinja`）；来源：[HF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF) · [MS](https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 文本主干单流与连续合批（`llama-bench -fa 1 -r 3`，最多 5 条）
| 版本 | 精度 / 工具 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | tg128 d=2K (t/s) | tg128 d=8K (t/s) | vs 8c ARM CPU | PPL / 并发 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #165 | **原生 `BF16` (`890 MiB`)** | **7,768.12** | **7,070.40** | **136.99** | **126.31** | **112.12** | `pp 1,653× / tg 52.1×` | `ΔPPL +0.046%` (12c)；`1/2/4c` + 投毒一致 |
| PR #165 | `Q8_0` (`473 MiB`) | **9,188.68** | **8,170.52** | **226.97** | **203.87** | — | — | `fallback=0` |
| PR #165 | `Q4_K_M` (`284 MiB`) | **9,402.86** | **8,222.35** | **310.23** | **262.78** | — | — | `fallback=0` |
| PR #165 | `BF16` `batched-bench` (`256+64`) | `B=8 S_PP 10,338.8` | — | `B=1 134.89` | `B=4 488.74` | **`B=8 852.51`** (`6.32×`) | — | `-np 8 -cb` 8/8 精确一致零串扰 |

#### 条件 B：单芯 SoC — 27L NaViT 动态分辨率视觉塔编码与 `1/2/4-Core`（`vit_fused=1, fallback=0`，最多 5 条）
| 版本 | 分辨率（视觉 token 数） | 4c 冷 / 热 (ms) | 4c B=4 热均 (ms/图) | 2c 热 (ms) | 1c 热 (ms) | 8c ARM CPU (ms) | 4c 加速 | 嵌入 Cos（中位 token） | `1024 MiB` 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #165 | `512×512` (`324 tok`) | `225.31` / **`172.91`** | 172.55 | 259.66 | 477.24 | 471,733.35 | **`2,728×`** | **`0.997778`** (`0.999947`) | 0 差异逐字节一致 |
| PR #165 | A4 `768×1024` (`999 tok`) | `938.02` / **`750.17`** | 737.12 | 1,262.99 | 2,415.15 | — | — | **`0.998985`** (`0.999963`) | 0 差异逐字节一致 |
| PR #165 | `1008×1008` (`1,225 tok`) | `1,234.43` / **`1,014.08`** | 1,009.48 | 1,732.18 | 3,357.60 | — | — | **`0.998941`** (`0.999968`) | 0 差异逐字节一致（1c 零回绕） |

> **端到端文档 OCR 实效注记（`llama-mtmd-cli --jinja --temp 0 --seed 42`，全线 `fallback=0`）**：中文文档+公式+表格（`512²`, 4c `4.52 s` / 1c `6.57 s`）、A4 复杂中文文档（`768×1024`, 4c `5.93 s`）、数学公式 LaTeX 识别（4c `3.72 s`）与电子发票+红章识别（4c `3.60 s`）均与 CPU `100%` 逐字一致（`1c/2c/4c` + `1024 MiB` 投毒 SHA-256 相同）；A4 复杂 5 列表格结构识别（4c `4.82 s`）完整输出标准 OTSL 结构。

---

<a id="model-lfm3-audio-2b"></a>
### 3.15 LiquidAI LFM3-Audio-2B（16GB 18 语种实时 S2S / ASR / 24 kHz TTS）

- **规格与来源**：`lfm3` 24L 语言主干（1.73B：`13×ShortConv + 11×SWA/Full GQA + attn_gate + 4-Norm`）+ `lfm3a` 17L 流式音频编码器（3 级 Conv2D/DW2D 降采样 + 交错因果 `ShortConv`/流式 KV `SWA`）+ `lfm3a-gen` 3D 批量码本 Depthformer & 流式 FSQ 24 kHz Codec 解码器（全三模块 1-Launch 融合，`llama.cpp v1.3.0` 零修改）；`LFM3-Audio-2B-Q4_K_M.gguf`（`1.024 GiB`）+ `mmproj-LFM3-Audio-2B-BF16.gguf`（`0.532 GiB`）/ `mmproj-LFM3-Audio-2B-Q8_0.gguf`（`0.283 GiB`）；主干 / 完整 TTS 峰值 ION：`1,140 / 2,640 MB`（16GB 端侧极宽松）；来源：[HF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 主干文本与连续合批（`Q4_K_M`，最多 5 条）
| 版本 | 工具 / 口径 | pp512 (t/s) | pp2048 (t/s) | tg128 d=0 (t/s) | tg128 d=2K / 8K (t/s) | B=8 S_TG (t/s) | vs 8c ARM CPU | PPL (ΔPPL vs CPU) |
|---|---|---:|---:|---:|---|---:|---:|---|
| PR #167 | `llama-bench` (`-fa 1`) | **4,620.90** | **4,159.96** | **80.28** | `78.39` / **`73.45`** | — | `pp 479.8× / tg 16.48×` | **22.5010** (`-1.59%`, `166.8×` CPU) |
| PR #167 | `batched-bench` (`256+64`) | `1c/2c/4c pp: 1,728/3,087/4,621` | — | `B=1 77.91` | `B=2 136.83 / B=4 224.20` | **426.98** | `B=8 总吞吐 1,216.5 t/s` | 1/2/4c + 投毒 SHA-256 一致 |

#### 条件 B：单芯 SoC 4 核 — 流式音频编码与中英 ASR（`llama-mtmd-cli`，最多 5 条）
| 版本 | 投影器精度 | 样本（5s / 15s） | 4c 编码耗时 (ms) | 8c ARM CPU (ms) | 编码加速 | ASR 精度 (vs CPU) | `1/2/4c` + 投毒 |
|---|---|---|---:|---:|---:|---|---|
| PR #167 | `mmproj-Q8_0` | EN `5s` / `15s` | **97** / **196** | 871 (`5s`) | **`8.98×`** | **`WER = 0.00%`**（逐词一致） | SHA-256 逐字节一致 |
| PR #167 | `mmproj-Q8_0` | ZH `5s` / `15s` | **78** / **187** | 625 (`5s`) | **`8.01×`** | **`CER = 0.00%`**（逐字一致） | SHA-256 逐字节一致 |
| PR #167 | `mmproj-BF16` | EN `5s` / `15s` | **542** / **506** | 7,009 (`5s`) | **`12.9×–13.9×`** | **`WER = 0.00%`**（逐词一致） | PASS |
| PR #167 | `mmproj-BF16` | ZH `5s` / `15s` | **388** / **497** | — | — | **`CER = 0.00%`**（逐字一致） | PASS |

#### 条件 C：单芯 SoC 4 核 — 24 kHz TTS 与端到端 Speech-to-Speech（`llama-tts`，最多 5 条）
| 版本 | 场景 / 精度 | 产出时长 | 耗时（含冷编译） | 实时倍率 (`RTF`) | WAV 能量 (`RMS/Peak`) | 自回转 ASR / 投毒 |
|---|---|---:|---:|---|---|---|
| PR #167 | **EN TTS (`mmproj-BF16`, male)** | `5.44 s` (68f) | **3.38 s** | **`1.61×`** (`0.62`) | `0.0707 / 0.5540` | **`0.00% WER`** |
| PR #167 | **ZH TTS (`mmproj-BF16`, male)** | `6.40 s` (80f) | **3.73 s** | **`1.72×`** (`0.58`) | `0.0794 / 0.5345` | **`0.00% CER`** |
| PR #167 | **EN / ZH TTS (`mmproj-Q8_0`, female)** | `4.64 s` / `6.72 s` | **4.10 s** / **4.91 s** | **`1.13×`** / **`1.37×`** | `0.0769 / 0.0756` | **`0.00% WER/CER`**；1/2/4c + 投毒 WAV 一致 |
| PR #167 | **E2E S2S EN / ZH (`Q8_0`, 语音入→语音出)** | `3.52 s` / `3.20 s` | `S1 4.05/4.04s + S2 3.71/3.62s` | `0.95× / 0.88×` 冷态 | `0.0651 / 0.0638` | EN 回转 100% 匹配；`12f` prompt eval `31.6×` CPU |

---

## 4. Embedding 向量与 Reranking 重排模型

<a id="model-qwen3-embedding-06b"></a>
### 4.1 Qwen3-Embedding-0.6B

- **规格与来源**：因果文本向量（`LAST` 池化，0.6B），`Qwen3-Embedding-0.6B-Q8_0.gguf`（`610 MiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 模式 | 32 tok (ms) | 512 tok (ms) | 2048 tok (ms) | B=8 吞吐 | Cos 均值 | Cos 最小 | fallback |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #32 | 单条延迟 / 分离 KV `b8` | 18.08 | 92.28 | 511.38 | `36.25 items/s` | `0.999586` | `0.999372` | 0 |
| PR #32 | 统一 KV (`-kvu`, `32 tok B=8`) | `32.20` (整批) | — | — | **`248.4 vec/s`** | — | — | 0 |

---

<a id="model-qwen3-reranker-06b"></a>
### 4.2 Qwen3-Reranker-0.6B

- **规格与来源**：因果语义重排（`RANK` 打分，0.6B），`Q8_0`（`610 MiB`） / `BF16`（`1.12 GiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)。

#### 条件 A：单芯 SoC 4 核（对照 Colab FP32，最多 5 条）
| 版本 | 量化 | 批大小 | 吞吐 (pairs/s) | rank_eq | Spearman | Pearson | fallback |
|---|---|---|---:|---|---:|---:|---|
| PR #32 | `Q8_0` | `b4` | **47.00** | `4/4` | `1.0` | — | 0 |
| PR #32 | `BF16` | `b4` | **36.71** | `4/4` | `1.0` | `0.999990` | 0 |

---

<a id="model-wemm-embedding-omni-09b"></a>
### 4.3 WeMM-Embedding-Omni-0.9B

- **规格与来源**：图文全能多模态向量（`LAST` + 4 核 ViT，0.9B），`language-Q8_0.gguf`（`1.18 GiB`）+ `mmproj.gguf`（`195 MiB`）；来源：[HF](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF)。

#### 条件 A：单芯 SoC 4 核（文本与图文多模态，最多 5 条）
| 版本 | 模态 | 32 tok / 单图 (ms) | 512 tok / B=4 (ms) | 2048 tok (ms) | 批吞吐 / 端到端 | Cos / 一致性 | 备注 |
|---|---|---:|---:|---:|---:|---|---|
| PR #32 | 纯文本向量 | 26.43 | 112.54 | 481.95 | `b8 26.05 items/s` | `0.999854` (min `0.999804`) | vs Colab FP32 |
| PR #32 | 图文 `/embeddings` + ViT | `6.61` (224² ViT) | `5.12` (ms/图, `1.29×`) | — | E2E **`28.58 ms`** | `309/309` 池化一致 | 加载 RSS `201 MiB` |

---

<a id="model-bge-m3"></a>
### 4.4 BGE-M3

- **规格与来源**：24L 双向 BERT Post-Norm（1024d，`CLS` + L2 归一化，568M），`bge-m3-q8_0.gguf`（`605.2 MiB`）；来源：[HF](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF)。

#### 条件 A：单芯 SoC 4 核（1-Launch 双向融合，最多 5 条）
| 版本 | 指标 | B=1 | B=2 | B=4 | B=8 | Cos | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| PR #52 | 吞吐 (`vec/s`) | **62.65** | **84.01** | **86.88** | **101.77** | 4/2/1c `0.999400` | PASS |
| PR #52 | vs 8 核 ARM CPU 加速 | **`13.5×`** | **`16.1×`** | **`19.3×`** | **`22.8×`** | `B=8 min 0.999463` | PASS |

---

<a id="model-nomic-embed-v15"></a>
### 4.5 Nomic-Embed-Text-v1.5

- **规格与来源**：12L 双向 Nomic-BERT（RoPE + SwiGLU，768d，`MEAN` + L2 归一化，137M），`nomic-embed-text-v1.5.Q8_0.gguf`（`139.4 MiB`）；来源：[HF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)。

#### 条件 A：单芯 SoC 4 核（1-Launch 双向融合，最多 5 条）
| 版本 | 指标 | B=1 | B=2 | B=4 | B=8 | Cos | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| PR #52 | 吞吐 (`vec/s`) | **127.70** | **159.39** | **195.45** | **207.43** | 4/2/1c `0.999390` | PASS |
| PR #52 | vs 8 核 ARM CPU 加速 | **`17.4×`** | **`19.7×`** | **`13.6×`** | **`13.8×`** | `B=8 avg 0.999160` | PASS |

---

<a id="model-qwen3-embedding-4b"></a>
### 4.6 Qwen3-Embedding-4B

- **规格与来源**：36L `qwen3` 因果文本向量（`LAST` 池化，`d=2560, ff=9728, H=32/8, ctx=40960`），`Qwen3-Embedding-4B-Q8_0.gguf`（`3.986 GiB`）；冷加载 `4.92 s`，`-kvu -c 4096 -np 8` 静态 / 峰值 ION **`4,895 / 5,307 MiB`**（16GB 单芯余量约 `9 GiB`；`-no-kvu -c 16384` 为 `6,623 / 6,644 MiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-4B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 多长度延迟、批吞吐与精度（`llama-server --embeddings --pooling last`，最多 5 条）
| 版本 | KV 模式 | 32 tok (ms) | 512 tok (ms) | 2048 tok (ms) | B=1 (vec/s) | B=2 (vec/s) | B=4 (vec/s) | B=8 (vec/s) | vs 8c CPU | Cos 均值 | Cos 最小 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #177 | 统一 KV (`-kvu`, `c=4096`) | **56.77** | **321.53** | **1,358.97** | **17.61** | **24.78** | **37.36** | **39.88** | **`235.2×`** (`B=8`) | **`0.999640`** | **`0.999512`** | PASS |
| PR #177 | 分离 KV (`-no-kvu`, `c=16384`) | — | — | — | — | — | — | **18.41** | — | — | — | PASS |

> **精度与加速注记**：同板 8 核 ARM CPU（`-t 8 -kvu`）单条 `32 tok` `6,372.37 ms`（NPU **`112.2×`**）、`512 tok` `94,740.48 ms`（NPU **`294.7×`**）、`32 tok B=8` `0.17 vec/s`（NPU **`235.2×`**）；`-kvu` 相对 `-no-kvu` 批吞吐提升 **`2.17×`**，12 条中英长短句余弦对齐全程 `fallback=0`。

#### 条件 B：`1/2/4-Core` 动态切核（`-kvu -c 4096 -np 8`，最多 5 条）
| 版本 | 负载口径 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #177 | 单条 `32 tok` (`ms`) | 105.49 | 66.44 | **56.77** | `1.86×` | `2c==4c` 12 条 SHA-256 逐字节一致 |
| PR #177 | 单条 `512 tok` (`ms`) | 813.34 | 457.93 | **321.53** | **`2.53×`** | `1c vs 4c` 11/12 `Cos=1.0`（最小 `0.999858`） |
| PR #177 | 批处理 `32 tok B=8` (`vec/s`) | 17.57 | 29.34 | **39.88** | **`2.27×`** | `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

<a id="model-qwen3-embedding-8b"></a>
### 4.7 Qwen3-Embedding-8B

- **规格与来源**：36L `qwen3` 因果文本向量（`LAST` 池化，`d=4096, ff=12288, H=32/8, ctx=40960`），`Qwen3-Embedding-8B-Q8_0.gguf`（`7.494 GiB`）；冷加载 `32.58 s`，`-kvu -c 4096 -np 8` 静态 / 峰值 ION **`8,575 / 9,074 MiB`**（16GB 单芯余量约 `5 GiB`；`-no-kvu -c 16384` 为 `10,303 / 10,329 MiB`）；来源：[HF](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) · [MS](https://www.modelscope.cn/models/Qwen/Qwen3-Embedding-8B-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 多长度延迟、批吞吐与精度（`llama-server --embeddings --pooling last`，最多 5 条）
| 版本 | KV 模式 | 32 tok (ms) | 512 tok (ms) | 2048 tok (ms) | B=1 (vec/s) | B=2 (vec/s) | B=4 (vec/s) | B=8 (vec/s) | `-kvu` 增益 | Cos 均值 | Cos 最小 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #177 | 统一 KV (`-kvu`, `c=4096`) | **100.46** | **490.62** | **1,984.17** | **9.99** | **16.05** | **19.04** | **22.87** | **`2.21×`** | **`0.999667`** | **`0.999559`** | PASS |
| PR #177 | 分离 KV (`-no-kvu`, `c=16384`) | — | — | — | — | — | — | **10.33** | 1.00× | — | — | PASS |

> **精度基准注记**：受限单板 Linux OS 可用物理内存不足 `7.5 GiB`（其余划归 TPU ION），12 条中英长短句余弦精度以同版 `llama.cpp v1.3.0` Host CPU `Q8_0` 为参考对拍，全程 `fallback=0`。

#### 条件 B：`1/2/4-Core` 动态切核（`-kvu -c 4096 -np 8`，最多 5 条）
| 版本 | 负载口径 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #177 | 单条 `32 tok` (`ms`) | 178.31 | 114.74 | **100.46** | `1.77×` | `2c==4c` 12 条 SHA-256 逐字节一致 |
| PR #177 | 单条 `512 tok` (`ms`) | 1,345.18 | 745.88 | **490.62** | **`2.74×`** | `1c vs 4c` 11/12 `Cos=1.0`（最小 `0.999874`） |
| PR #177 | 批处理 `32 tok B=8` (`vec/s`) | 10.20 | 17.00 | **22.87** | **`2.24×`** | `1024 MiB` 投毒 SHA-256 逐字节一致 |

---

<a id="model-bge-reranker-v2-m3"></a>
### 4.8 BGE-Reranker-v2-M3

- **规格与来源**：24L 双向 XLM-RoBERTa Post-Norm + Cross-Encoder `BidirPoolKind::Rank` 打分头（`1024d, 568M`，PR #177 修复重排 `Q8_0` 分类头解码与奇数序列分面 QKV 激活缓冲对齐），`bge-reranker-v2-m3-Q8_0.gguf`（`606.2 MiB`）；冷加载 `4.80–6.33 s`，静态 ION **`443 MiB`**（16GB / 32GB 单芯均余量充裕）；来源：[HF](https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF) · [MS](https://www.modelscope.cn/models/gpustack/bge-reranker-v2-m3-GGUF)。

#### 条件 A：单芯 SoC 4 核 — `/v1/rerank` 多长度批吞吐与加速（`fallback=0`，最多 5 条）
| 版本 | 长度 | B=1 延迟 (ms) | B=1 (pairs/s) | B=2 (pairs/s) | B=4 (pairs/s) | B=8 (pairs/s) | vs 8c CPU | 峰值 ION (MiB) | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PR #177 | `128 tok` | **44.74** | **22.35** | **32.23** | **36.87** | **33.12** | — | `1,222` | PASS |
| PR #177 | `256 tok` | **60.58** | **16.51** | **19.14** | **17.31** | **12.54** | **`83.2×`** (`B=2`) | `2,577` | PASS |
| PR #177 | `512 tok` | **103.46** | **9.67** | **8.15** | **5.93** | **3.93** | — | `7,844` | PASS |

> **CPU 对照注记**：`256 tok` 下同板 8 核 ARM CPU 吞吐仅 `0.23–0.24 pairs/s`，4 核 NPU 在 `B=1/2/4/8` 分别加速 **`71.8× / 83.2× / 72.1× / 54.5×`**。

#### 条件 B：重排精度对齐（vs 同板 8 核 ARM CPU `Q8_0`，16 组中英正负例与难负例，最多 5 条）
| 版本 | 测试集 | 样本对 | rank_eq | Spearman | Pearson | 最大分差 | 均分差 | `1024 MiB` 投毒 |
|---|---|---:|---|---:|---:|---:|---:|---|
| PR #177 | 中文 RAG 组 (`zh_rag_arch`) | 8 | **`8/8`** | **`1.000000`** | **`0.999988`** | `0.052981` | — | PASS |
| PR #177 | 英文系统组 (`en_systems_kv`) | 8 | **`8/8`** | **`1.000000`** | **`0.999997`** | `0.113332` | — | PASS |
| PR #177 | 全部 16 组汇总 | 16 | **`16/16`** | **`0.994118`** | **`0.999982`** | `0.113332` | `0.028939` | SHA-256 逐字节一致 |

#### 条件 C：`1/2/4-Core` 动态切核（`256 tok`，最多 5 条）
| 版本 | 批大小 | 1 核 (pairs/s) | 2 核 (pairs/s) | 4 核 (pairs/s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #177 | `B=1` | 10.14 | 14.16 | **16.51** | `1.63×` | `2c==4c` SHA-256 逐字节一致 |
| PR #177 | `B=2` | 9.46 | 14.64 | **19.14** | `2.02×` | `1c vs 4c` `rank_eq=16/16`, `Pearson=0.999997` |
| PR #177 | `B=4` | 6.99 | 11.87 | **17.31** | `2.48×` | `max_abs_diff(1c,4c)=0.033611` |
| PR #177 | `B=8` | 4.74 | 7.80 | **12.54** | **`2.65×`** | `fallback=0` |

---

## 5. 语音识别与声纹识别模型（ASR / Speaker Verification — `whisper.cpp` & `llama.cpp`）

> 零改动上游 `whisper.cpp` 与 `llama.cpp v1.2.0`（`libmtmd`），共用同一份 GGML Backend API v3 插件 `libggml-cv84x6.so`；全系 `fallback=0`、`1/2/4-core` 全通、`1024 MiB` 投毒逐字节一致。

<a id="model-whisper-tiny"></a>
### 5.1 Whisper-Tiny

- **规格与来源**：4L Enc + 4L Dec，384d，80-mel（39M），`ggml-tiny.bin`（`74.1 MiB`）/ `ggml-tiny-q8_0.bin`（`41.5 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（`whisper-bench`，最多 5 条）
| 版本 | 权重 | encode (ms) | decode (ms/tok) | batchd (ms/tok) | 总耗时 (ms) | vs 8c CPU | Cos / 转写 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #51 | `FP16` | **21.87** (`118×`) | 1.40 | 0.28 | **563.2** | **`48.9×`** | `0.9991–0.999999` | PASS |
| PR #51 | `Q8_0` | — | — | — | **485.9** | **`24.2×`** | 逐词一致 | PASS |

---

<a id="model-whisper-base"></a>
### 5.2 Whisper-Base

- **规格与来源**：6L Enc + 6L Dec，512d，80-mel（74M），`ggml-base.bin`（`141.1 MiB`）/ `ggml-base-q8_0.bin`（`78.0 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（`whisper-bench`，最多 5 条）
| 版本 | 权重 | encode (ms) | decode (ms/tok) | batchd (ms/tok) | 总耗时 (ms) | vs 8c CPU | Cos / 转写 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #51 | `FP16` | **37.99** (`165×`) | 2.19 | 0.44 | **872.5** | **`55.9×`** | `0.9991–0.999999` | PASS |
| PR #51 | `Q8_0` | — | — | — | **718.0** | **`25.0×`** | 逐词一致 | PASS |

---

<a id="model-whisper-large-v3-turbo"></a>
### 5.3 Whisper-Large-v3-Turbo

- **规格与来源**：32L Enc + 4L Dec，1280d，128-mel（809M），`q5_0`（`547.4 MiB`）/ `q8_0`（`833.7 MiB`）；来源：[HF](https://huggingface.co/ggerganov/whisper.cpp)。

#### 条件 A：单芯 SoC 4 核（`whisper-bench`，30s 音频稳态 `RTF ≈ 0.024`，最多 5 条）
| 版本 | 权重 | encode (ms) | decode (ms/tok) | batchd (ms/tok) | prompt (ms/tok) | encode 加速 | 精度 / 服务 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #51/#59 | `Q5_0` | **501.9–514.9** | 2.33 | 0.47 | 0.04 | **`202×`** vs CPU | Dec `Cos 0.99997` (`5/5`)，逐词一致 | PASS |
| PR #51 | `Q8_0` | 514.3 | 2.69 | 0.54 | 0.04 | — | `whisper-server /inference` PASS | PASS |

#### 条件 B：`1/2/4-Core` 动态切核（`Q5_0` `whisper-bench` 总耗时，最多 5 条）
| 版本 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms) | 4c/1c | 稳定性 |
|---|---:|---:|---:|---:|---|
| PR #51 | 3,040 | 1,901 | **1,443** | `2.11×` | 0 mbox 超时、`fallback=0` |

---

<a id="model-qwen3-asr-17b"></a>
### 5.4 Qwen3-ASR-1.7B

- **规格与来源**：`qwen3a` 音频编码器（3×Conv2D + 24L 双向 Transformer + 2L MLP）+ `Qwen3-1.7B`，`Qwen3-ASR-1.7B-Q8_0.gguf`（`2.00 GiB`）+ `mmproj-Q8_0`（`339.2 MiB`）；零拷贝复用 `Q8_0` DQ2（冷启 `677 → 196 ms`，省 `>300 MiB` ION）；来源：[HF](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF)。

#### 条件 A：单芯 SoC 4 核（`llama-mtmd-cli`, `--temp 0 --seed 42`，最多 5 条）
| 版本 | 测试音频 | 编码器热态 (ms) | 编码器加速 | E2E 推理 (ms) | CPU E2E (ms) | RTF | 编码 Cos | CER / WER | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #80 | `4.2 s` 中文 | **17.70** | **`132.1×`** | ~769 | 5,869 | **0.183** | `0.999790` | `CER=0%` | PASS |
| PR #80 | `11.0 s` 英文 | **24.96** | **`138.2×`** | ~1,390 | 13,797 | **0.126** | `0.999729` | `WER=0%` | PASS |
| PR #80 | `15.0 s` 中文 | — | — | ~1,325 | — | **0.088** | — | `CER=0%` | PASS |
| PR #80 | `30.0 s` 中文 | **24.93** (chunk 0) | **`123.5×`** | ~2,030 | 30,922 (`15.2×`) | **0.068** | `0.999692` | `CER=0%` | PASS |

#### 条件 B：`1/2/4-Core` 动态切核（音频编码器热态，最多 5 条）
| 版本 | 测试音频 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms) | 4c vs CPU | Cos |
|---|---|---:|---:|---:|---:|---:|
| PR #80 | `4.2 s` 中文 | 32.01 | 21.54 | **17.70** | `132.1×` | `0.999790` |
| PR #80 | `11.0 s` 英文 | 47.46 | 30.71 | **24.96** | `138.2×` | `0.999729` |

---

<a id="model-campplus"></a>
### 5.5 CAM++（中文声纹识别 / Speaker Verification）

- **规格与来源**：`chatterbox_spkenc`（FCM 2D-ResNet + TDNN + 3×CAMDenseTDNN + StatsPool，~7M，整网 **1 Launch / `fallback=0`**）；支持 `funasr/campplus`（经 `tools/convert_campplus_to_gguf.py` 转 `F16` `13.61 MiB` / `F32` `26.51 MiB`）与 `ggml-org/chatterbox-GGUF`（`568 MiB`）；来源：[HF: FunASR](https://huggingface.co/funasr/campplus) · [HF: Chatterbox](https://huggingface.co/ggml-org/chatterbox-GGUF)。

> **说话人区分度与交叉校验（PR #80）**：同说话人余弦 **`0.917186`** vs 异说话人 **`0.039051`**（CPU `0.9166 / 0.0378`）；Host 转换 vs PyTorch 原生 `F32 Cos=0.99999964 / F16 Cos=0.99999774`；FunASR F16 vs Chatterbox F16（4c 热态 `25.15 ms`）**`Cos=1.000000`**；1024 MiB 投毒 SHA-256 逐字节一致。

#### 条件 A：单芯 SoC 4 核（`funasr/campplus` F16 GGUF，最多 5 条）
| 版本 | 音频时长 (帧) | 4c 冷启 (ms) | 4c 热态 (ms) | 8c CPU (ms) | 热态加速 | Cos (vs CPU) | Launch |
|---|---|---:|---:|---:|---:|---:|---:|
| PR #80 | `1 s` (98f) | 177.6 | **20.6** | 145.7 | **`7.1×`** | `0.999691` | 1 |
| PR #80 | `3 s` (298f) | 187.0 | **23.4** | 385.6 | **`16.4×`** | `0.999825` | 1 |
| PR #80 | `4.2 s` (418f) | 195.4 | **24.5** | 592.9 | **`24.2×`** | `0.999861` | 1 |
| PR #80 | `10 s` (998f) | 226.6 | **33.6** | 1,424.7 | **`42.4×`** | `0.999806` | 1 |
| PR #80 | `30 s` (2998f) | 413.0 | 84.5 (`2c 74.5`) | 3,758.9 | **`44.5×`** (`2c 50.4×`) | `0.999111` | 1 |

#### 条件 B：`1/2/4-Core` 动态切核（热态延迟，最多 5 条）
| 版本 | 音频时长 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms) | 最优加速 | fallback |
|---|---|---:|---:|---:|---:|---|
| PR #80 | `1 s` | 21.7 | 22.3 | **20.6** | `7.1×` (4c) | 0 |
| PR #80 | `3 s` | 25.4 | 30.5 | **23.4** | `16.4×` (4c) | 0 |
| PR #80 | `10 s` | 51.4 | 34.4 | **33.6** | `42.4×` (4c) | 0 |
| PR #80 | `30 s` | 80.4 | **74.5** | 84.5 | **`50.4×`** (2c) | 0 |

---

<a id="model-cohere-transcribe-2"></a>
### 5.6 Cohere Transcribe 2.0

- **规格与来源**：`cohere_asr_v2`（48L Macaron Conformer 编码器 `kernel=9` 深度卷积 + FP32 STFT-Mel 前端 + 8L RoPE/QK-Norm 自回归交叉注意力解码器，总参 2.1B）；`cohere-transcribe-2.0-Q8_0.gguf`（`0.150 GiB`）+ `mmproj-cohere-transcribe-2.0-Q8_0.gguf`（`1.961 GiB`），合计 `2.111 GiB`；静态 / 峰值 ION：`2.392 / 2.487–2.701 GiB`（16GB 端侧极宽松）；冷/热加载 `9.47 / 2.46–2.65 s`；来源：[HF](https://huggingface.co/ggml-org/cohere-transcribe-2.0-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 多时长中英端到端转写（零改动 `llama-mtmd-cli --jinja`，最多 5 条）
| 版本 | 样本 (时长) | 纯编码 Warm (ms) | 编码加速 (vs CPU) | 解码吞吐 (t/s) | 端到端 Warm (ms) | 实测 RTF | 端到端加速 | 编码 Cos | WER / CER (vs CPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PR #107 | `en_5s` (5.50s) | **57.72** | **`129.9×`** | 234.52 | **131.01** | **0.0238** | **`87.3×`** | `0.9959` | **WER `0.00%`** |
| PR #107 | `en_15s` (15.50s) | **96.85** | **`250.6×`** | 210.36 | **302.21** | **0.0195** | **`90.5×`** | `0.9964` | **WER `0.00%`** |
| PR #107 | `en_30s` (30.00s) | **165.97** | **`289.8×`** | 174.14 | **605.13** | **0.0202** | **`96.5×`** | `0.9949` | **WER `0.00%`** |
| PR #107 | `zh_5s / 15s` (4.2/15s) | **56.07 / 92.26** | **`131× / 253×`** | `256.8 / 209.7` | **156.65 / 383.90** | **0.0373 / 0.0256** | **`49.5× / 74.8×`** | `0.9998 / 0.9961` | **CER `0.00%`** |
| PR #107 | `zh_30s` (30.00s) | **158.81** | **`304.1×`** | 176.19 | **782.37** | **0.0261** | **`79.8×`** | `0.9869` | **CER `0.00%`** |

#### 条件 B：`1/2/4-Core` 动态切核与投毒（`en_15s`, `S=194`, 36 tok，最多 5 条）
| 版本 | 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 / 投毒 |
|---|---|---:|---:|---:|---:|---|
| PR #107 | 纯编码 Warm (`ms`) | 256.56 | 144.08 | **96.93** | `2.65×` | 1/2/4c + `1024 MiB` 投毒编码 F32 与转写文本 100% SHA-256 逐字节一致 |
| PR #107 | 端到端 Warm (`ms`) | 558.28 | 380.59 | **322.17** | `1.73×` | `fallback=0`，Whisper/`Qwen3-ASR` 零回归 |

---

## 6. 图像与音视频扩散生成模型（Diffusion — `stable-diffusion.cpp`）

> 零改动上游 `stable-diffusion.cpp`（`master-1282-96eeca1`）+ GGML Backend API v4 插件 `libggml-cv84x6.so`；全系纯拓扑通用 2D/DiT 原语 + Resident BF16 激活池，0 模型名硬编码。冷启动 vs 热启动口径详见 [§0.2](#glossary-metrics)。

<a id="model-sd-15"></a>
### 6.1 Stable Diffusion 1.5

- **规格与来源**：CLIP TE + 2D UNet + VAE（~0.9B），`stable-diffusion-v1-5-pruned-emaonly-f16.gguf`（`1.986 GiB`）；来源：[HF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF)。

#### 条件 A：单芯 SoC 4 核（`sd-cli` 冷启动，最多 5 条）
| 版本 | 分辨率 | 步数 / 采样器 | UNet 单步 | 采样耗时 (s) | VAE (s) | 冷启动 E2E (s) | PSNR / SSIM / Cos | 投毒 |
|---|---|---|---|---:|---:|---:|---|---|
| PR #64 | `512×512` | 4 步 `cfg=7.5` | **`0.568 s/it`** (`2.73×`) | — | **2.72** | **17.54–17.66** | `33.32 dB` / `0.9228` / `0.99894` | `MaxDiff=0` |
| PR #71 | `512×512` | 默认回归口径 | `1.77 it/s` | — | — | 29.89 | `33.86 dB` / `0.999108` | PASS |
| PR #76 | `512×512` | 20 步 `euler_a cfg=7.0` | **`1.79 it/s`** | **21.70** (`-2.9%`) | — | — | `Cos 0.998198` (`multi_fullnet 9,248`) | SHA-256 一致 |

#### 条件 B：`1/2/4-Core` 动态切核（`512×512` 20 步 `euler_a cfg=7.0`，最多 5 条）
| 版本 | 指标 | 1 核 (s) | 2 核 (s) | 4 核 (s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #76 | 采样总耗时 | 40.56 | 27.18 | **21.70** | `1.87×` | 1/2/4c SHA-256 逐字节一致 (`MaxDiff=0`) |

---

<a id="model-z-image-turbo"></a>
### 6.2 Z-Image-Turbo

- **规格与来源**：6B DiT + `Qwen3-4B` TE + `Flux AE` VAE，`z-image-turbo-Q4_K_M.gguf`（`3.586 GiB`）+ `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`（`2.326 GiB`）+ `ae.safetensors`（`319.8 MiB`）；来源：[HF: DiT](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) · [HF: VAE](https://huggingface.co/black-forest-labs/FLUX.1-schnell)。

#### 条件 A：单芯 SoC 4 核（`sd-cli` 冷启动，最多 5 条）
| 版本 | 分辨率 | 步数 / 配置 | DiT 单步 | 4 步采样 (s) | 冷启动 E2E (s) | 精度 / 命中率 | 投毒 |
|---|---|---|---|---:|---:|---|---|
| PR #64 | `512×512` | 4 步 `cfg=1.0`, `--attn-type auto` | **`0.840 s/it`** (`3.30×`) | 6.32 | **12.75** | 常驻命中 `98.0%`, `MaxDiff=0` | PASS |
| PR #64 | `256×256` | 4 步 `cfg=1.0` | **`0.260 s/it`** (`2.60×`) | — | **11.98** | `PSNR 25.34 dB`, `SSIM 0.9113`, `Cos 0.99235` | PASS |
| PR #76 | `512×512` | 4 步 `euler cfg=1.0` | **`1.25 it/s`** | **5.81–5.90** (`-3.2%`) | — | `Cos 1.000000`, `multi_fullnet 908` | SHA-256 一致 |

#### 条件 B：`1/2/4-Core` 动态切核（`512×512` 4 步 `euler cfg=1.0`，最多 5 条）
| 版本 | 指标 | 1 核 (s) | 2 核 (s) | 4 核 (s) | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #76 | 4 步采样耗时 | 13.15 | 8.18 | **5.81–5.90** | `2.25×` | 与基线 SHA-256 逐字节一致 |

---

<a id="model-minimax-h3-image"></a>
### 6.3 MiniMax-H3-Image

- **规格与来源**：50L DiT（`5376d/14336ffn`）+ 50L Qwen3-VL-32B TE + 24L ViT Image VAE，三文件合计 **`30.74 GiB`**（`12.67 + 16.97 + 1.1 GiB`）；`--offload-to-cpu` 峰值 ION `17.37 GiB`，64GB 全常驻峰值 ION `33.89 GiB`（退出 `post_ion=0 B`）；6 步 Euler PDD、`--vae-tiling`；来源：[HF: DiT](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF) · [HF: TE](https://huggingface.co/unsloth/MiniMax-H3-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)。

#### 条件 A：单芯 SoC 4 核 — `sd-cli` 冷启动 + `--offload-to-cpu`（含冷读 `30.74 GiB` 权重，最多 5 条）
| 版本 | 分辨率 / 配置 | TE (s) | DiT (s) | DiT 单步 (s/it) | VAE (s) | 冷启动 E2E (s) | 峰值 ION | 精度 / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #71 | `1024×1024` (首版) | 66.08 | 47.63 | 3.76 | 47.52 (49t) | 166.51 | `17.37 GiB` | 投毒 `MaxDiff=0` |
| PR #71 | `512×512` (首版) | 65.79 | 38.82 | 1.51 (`14.3×`) | 9.57 (9t) | 119.16 | `17.37 GiB` | 374L `Cos 0.9862` / VAE `0.999992` |
| PR #76 | **`1024×1024`** (`--attn-type flash`) | — | — | **3.48** | **4.23–4.47** (`+57.5%`) | **128.55** | `17.37 GiB` | `multi_fullnet -77.5%`, 投毒 PASS |
| PR #76 | **`512×512`** (`--attn-type flash`) | — | — | **1.16–1.24** | **1.44–1.54** (`+56.5%`) | **112.05** | `17.37 GiB` | VAE `Cos 0.999617`, E2E `0.9774` |

#### 条件 B：单芯 SoC 4 核 — `sd-server` 真热启动（64GB 全常驻 vs 32GB 模拟，换新 prompt 实算 50L TE，最多 5 条）
| 版本 | 内存配置 | 分辨率 | TE (s) | DiT (s) | DiT 单步 (s/it) | VAE (s) | 热启动 E2E (s) | HTTP wall (s) | 峰值 ION / RSS | 备注 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| PR #76 | **64GB 全常驻** (`50G ION`, 关 offload) | `512×512` | **0.215** | **7.04** | 1.13–1.23 | **0.699** | **7.97–8.45** | 8.34–8.75 | `33.19G / 316M` | 较 32GB 快 **`17.7×`** |
| PR #76 | **64GB 全常驻** (`50G ION`, 关 offload) | `1024×1024` | **0.216** | **20.33** | 3.32–3.47 | **3.68** | **24.25–25.14** | 25.02–25.83 | `33.89G / 348M` | 较 32GB 快 **`6.6×`** |
| PR #76 | **32GB 模拟** (`24G ION+1G RAM+eMMC`) | `512×512` | — | — | 同 64GB | — | 141.39–142.93 | 141.68–143.21 | `oom_kill=0` | eMMC 重读 `~133.5 s` (94%) |
| PR #76 | **32GB 模拟** (`24G ION+1G RAM+eMMC`) | `1024×1024` | — | — | 同 64GB | — | 159.63–159.70 | 160.46–160.47 | `oom_kill=0` | 与 64GB 出图 **`MaxDiff=0`** |

#### 条件 C：`1/2/4-Core` 动态切核（`512×512`，最多 5 条）
| 版本 | 阶段 / 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 |
|---|---|---:|---:|---:|---:|---|
| PR #71 | DiT 单步 (`s/it`) / 冷 E2E (`s`) | `2.91` / `128.57` | `1.88` / `123.68` | `1.51` / `119.16` | `1.93×` | 4c vs 2c `PSNR=inf dB` |
| PR #76 | DiT 单步 (`s/it`, `flash`) | 2.66 | 1.66 | **1.16–1.24** | **`2.25×`** | `0` mbox 超时, `post_ion=0 B` |
| PR #76 | 24L Image VAE (`s`, `flash`) | 1.95 | 1.78 | **1.44–1.54** | `1.31×` | `multi_fullnet -76.2%` |

---

<a id="model-minimax-h3-t2va"></a>
### 6.4 MiniMax-H3（T2VA 音视频联合生成）

- **规格与来源**：50L FL2VA DiT + 50L Qwen3-VL-32B TE + 36L Video VAE + BigVGAN Audio VAE，四文件合计 **`33.07 GiB`**；`512×288` 22 帧 @ `24 fps` + `32 kHz` 立体声，8 步 Euler；`--offload-to-cpu` 峰值 ION `17.30 GiB`，64GB 全常驻 `40.46 GiB`（退出 `post_ion=0 B`）；来源：[HF](https://huggingface.co/unsloth/MiniMax-H3-GGUF)。

#### 条件 A：单芯 SoC 4 核 — `sd-cli` 冷启动 + `--offload-to-cpu`（最多 5 条）
| 版本 | 配置 | TE (s) | FL2VA 单步 (s/it) | Video VAE (s) | Audio VAE (s) | DGL E2E (s) | 冷启动 E2E (s) | 精度 / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #71 | 首版（Audio 走 CPU） | 64.22 | 4.16 (`19.2×`) | 15.10 (`19.5×`) | 66.02 | — | 216.72 (`4.38×`) | 22f `Cos 0.9937`, `RMS 0.2574`, 投毒 PASS |
| PR #76 | **全 4c NPU + 块融合** | — | **3.65** (`-11.6%`) | **12.41–12.81** (`-21.9%`) | **1.30–1.33** (**`51.3×`**) | **103.4–118.8** | **145.40** | 22f `Cos 0.9933`, Audio `0.9987`, 投毒 PASS |

#### 条件 B：单芯 SoC 4 核 — `sd-server` 真热启动（64GB 全常驻 vs 32GB 模拟，换新 prompt 实算 50L TE，最多 5 条）
| 版本 | 内存配置 | TE (s) | FL2VA DiT (s) | DiT 单步 (s/it) | Video VAE (s) | Audio VAE (s) | 热启动 E2E (s) | HTTP wall (s) | 峰值 ION / RSS | 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| PR #76 | **64GB 全常驻** (`50G ION`) | **0.220** | **27.71** | 3.38–3.53 | **7.82** (6t) | **0.915** | **36.70–37.23** | 37.25–37.76 | `40.46G / 404M` | 较 32GB 快 **`4.9×`**, `0 NaN` |
| PR #76 | **32GB 模拟** (`24G+1G RAM+eMMC`) | — | — | 同 64GB | — | — | 180.40–181.24 | 181.08–181.57 | `oom_kill=0` | eMMC 重读 `~141.5 s` (78%) |

#### 条件 C：`1/2/4-Core` 动态切核（`512×288` 22 帧，最多 5 条）
| 版本 | 阶段 / 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 稳定性 |
|---|---|---:|---:|---:|---:|---|
| PR #71 | 首版 DiT 单步 (`s/it`) | 11.17 | 6.05 | 4.16 | `2.69×` | `0 OOM, post_ion=0 B` |
| PR #76 | FL2VA DiT 单步 (`s/it`) | 10.90 | 5.84 | **3.65** | **`3.00×`** | `0 OOM, 0 NaN` |
| PR #76 | 36L Video VAE (`s`) | 30.24 | 17.13 | **12.41–12.81** | **`3.39×`** (稳态) | `0 OOM, 0 NaN` |
| PR #76 | Audio VAE (`s`) | 1.46 | 1.37 | **1.30–1.33** | `1.12×` | 4c 全 NPU |
| PR #76 | DGL E2E（不含 TE 冷读盘，`s`） | 176.66 | 126.48 | **103.4–118.8** | `1.60×` | `post_ion=0 B` |

---

<a id="model-qwen-image-21-turbo"></a>
### 6.5 Qwen-Image-2.1-Turbo（文生图 / 多图编辑 / 原生透明 RGBA）

- **规格与来源**：7.1B 前缀缓存 DiT（`qwen-image-2.1-turbo-Q4_K_M.gguf`, `3.911 GiB`）+ `Qwen3-VL-8B-Instruct` TE/Vision（`4.682 GiB` + `mmproj 1.079 GiB`）+ 专用 16× 因果 RGBA VAE（`qwen_image_2.1_vae_bf16.safetensors`, `0.629 GiB`），全套合计 **`10.30 GiB`**（纯文生图仅 `9.22 GiB`），8 步 `--sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1.0 --sampling-method euler`；32GB 等效常驻峰值 ION **`13.91 GiB`**（稳态 `12.00 GiB`），16GB 等效 `--offload-to-cpu` 峰值 ION 仅 **`4.91 GiB`**；来源：[HF: DiT](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) · [HF: TE](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)。

#### 条件 A：单芯 SoC 4 核 — `sd-server` 32GB 等效全常驻热启（关 `--offload-to-cpu`，`--conditioning-cache-size 0`，最多 5 条）
| 版本 | 分辨率 | 阶段 | TE (s) | DiT 8 步 (s) | DiT 单步 (s/it) | 16× VAE (s) | 热启 E2E (s) | HTTP wall (s) | 峰值 ION / RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #99 | **`512×512`** | **热启实测** | **0.192** | **13.59** | **1.23–1.25** | **3.91** | **17.71** | **17.90** | `13.91 GiB` / `559 MiB` |
| PR #99 | `512×512` | 首图预热 | 3.25 | 17.54 | 1.22–1.25 | 6.45 | 29.52 | 29.71 | `13.91 GiB` / `512 MiB` |
| PR #99 | **`1024×1024`** | **热启实测** | **0.209** | **85.42** | **7.84–7.86** | **22.52** | **108.20** | **108.94** | `< 16 GiB` / `661 MiB` |
| PR #99 | `1024×1024` | 首图预热 | 0.186 | 78.74 | 7.84–7.87 | 27.33 | 106.31 | 106.97 | `< 16 GiB` / `568 MiB` |

#### 条件 B：单芯 SoC 4 核 — `sd-cli` 16GB 等效 `--offload-to-cpu`、图像编辑与原生 RGBA（最多 5 条）
| 版本 | 场景 / 分辨率 | TE / Enc (s) | DiT 8 步 (s) | DiT 单步 (s/it) | VAE (s) | E2E (s) | 峰值 ION | 精度 / 核验 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #99 | `512×512` 文生图 (`offload`) | 3.40 | 16.46 | 1.26–1.30 | 5.71 | **28.43** | **`4.91 GiB`** | vs 常驻 **`PSNR=inf / MaxDiff=0`**；投毒 SHA-256 一致 |
| PR #99 | `1024×1024` 文生图 (`offload`) | 3.32 | 89.91 | 7.92–7.95 | 28.29 | **124.42** | `~5–6 GiB` | 清晰自然输出 |
| PR #99 | `512×512` 原生透明 RGBA | 3.13 | 17.56 | 1.27–1.32 | 5.93 | **29.52** | `4.91 GiB` | 4 通道透明背景 `66.5%` / 边缘 `3.0%` / 主体 `30.5%` |
| PR #99 | `512×512` 参考图编辑 (`-r`, 首跑基线) | `84.80` (含 ViT) | 33.18 | 1.93–2.05 | `2.63 enc / 5.52 dec` | 129.10 | `~5–6 GiB` | 物体换色与文字修改精准 |
| v1.4.0 | **`512×512` 参考图编辑 (`-r`, 融合 ViT)** | **`0.826` 热 / `5.28` 冷** | — | **`1.49`** | `3.44–3.87 enc / 5.18–5.37 dec` | — | `8.51 GiB` (delta) | **ViT 热态 `102.6×` / 冷态 `16.06×`**，编辑 DiT `1.30–1.38×`，T2I DiT `1.15–1.16 s/it` 零退化；投毒 PNG 逐字节一致 |

> **精度与加速注记**：前缀缓存 K/V `CPY` 剥离与 `MultiAxisRope` 提前融合令 `512²` DiT 稳态从 `8.97 → 1.15–1.27 s/it`（**`>7×` 无损加速，`PSNR=inf / MaxDiff=0`**）；`v1.4.0`（PR #143）进一步以纯拓扑 `FusedViTBlock` 融合 `sd.cpp` 内置 27L Qwen3-VL ViT，将参考图编辑 `encode_prompt` 从 `84.80 s` 压降至 **`826.47 ms`（热态，`102.6×`）/ `5.28 s`（冷态，`16.06×`）**。

#### 条件 C：`1/2/4-Core` 动态切核（`512×512` 8 步，最多 5 条）
| 版本 | 阶段 / 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 跨核精度 |
|---|---|---:|---:|---:|---:|---|
| PR #99 | DiT 单步 (`s/it`) | 3.41–3.44 | 1.92–1.96 | **1.26–1.28** | **`2.69×`** | 1c/2c vs 4c `PSNR 40.25–43.71 dB`, `SSIM 0.995–0.997` |
| PR #99 | 冷启 E2E (`s`) | 47.56 | 34.94 | **28.84** | `1.65×` | `0` mbox 超时, `post_ion=0 B` |

---

<a id="model-flux3-image-klein"></a>
### 6.6 FLUX.3 Image Klein（文生图 / 参考图编辑）

- **规格与来源**：Flow-Map 双时间步 DiT（`flux-3-image-klein-Q4_K_M.gguf`, `3.415 GiB`）+ `Qwen3-VL-4B-Instruct` TE（`2.326 GiB`）+ `FLUX.2 VAE`（`0.313 GiB`），三文件合计仅 **`6.06 GiB`**；全常驻不启 `--offload-to-cpu`、`--diffusion-fa`、`CFG=1.0`、`euler` 16 步；`512²` 峰值 ION 仅 **`3.65 GiB`（`3,740 MiB`）**（8GB/16GB 单芯均轻松全常驻热启）；来源：[HF: DiT](https://huggingface.co/unsloth/flux-3-image-klein-GGUF) · [HF: TE](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/flux2-dev)。

#### 条件 A：单芯 SoC 4 核 — 全常驻文生图与参考图编辑（16 步 `CFG=1.0`，最多 5 条）
| 版本 | 场景 / 分辨率 | TE (s) | DiT 16 步 (s) | DiT 稳态单步 | VAE (s) | E2E (s) | 峰值 ION | 精度 / 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| v1.4.0 | **`512×512` T2I**（直连 3×3 Conv2D） | **1.75** | — | **`0.82 s/it`** | **`1.48`** (`3.84×`) | — | `< 4 GiB` | `0 NaN`；投毒 PNG SHA-256 逐字节一致 |
| v1.4.0 | **`1024×1024` T2I**（直连 3×3 Conv2D） | **1.75** | — | **`4.32 s/it`** | **`3.70`** (**`19.40×`**) | — | `< 12 GiB` | `1024²/512²` 压至 **`2.50×`**（彻底消除 `12.64×` 悬崖）；投毒 PNG 逐字节一致 |
| PR #112 | `512×512` T2I（首跑基线） | 2.29 | 15.62 | `0.84 s/it` | 5.68 | 25.52 | `3.65 GiB` | vs CPU (`256²` 4步) **`PSNR 39.18 dB / SSIM 0.9982`**；投毒一致 |
| PR #112 | `1024×1024` T2I（首跑基线） | 2.06 | 76.16 | `4.35 s/it` | 71.78 | 151.84 | `< 16 GiB` | `fallback=0` |
| PR #112 | `512×512` 参考图编辑 (`-r`) | 2.26 | 30.71 | `1.73 s/it` | `5.21 enc / 5.70 dec` | 46.03 | `< 8 GiB` | 主体与背景保真、指定配饰精准叠加 |

#### 条件 B：`1/2/4-Core` 动态切核（`256×256` 4 步，最多 5 条）
| 版本 | 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 跨核精度 |
|---|---|---:|---:|---:|---:|---|
| PR #112 | DiT 稳态速率 (`it/s`) / 采样 (`s`) | `1.37` / `5.26` | `2.21` / `3.98` | **`2.88` / `3.59`** | `2.10×` | 1c/2c vs 4c `PSNR 49.12–49.55 dB` (`mean_px_diff <= 0.53`) |

---

<a id="model-wan22-ti2v-5b"></a>
### 6.7 Wan2.2-TI2V-5B（文生视频 T2V / 图生视频 I2V + UMT5-XXL）

- **规格与来源**：5B 3D 逐帧调制视频 DiT（`Wan2.2-TI2V-5B-Q4_K_M.gguf`, `3.197 GiB`）+ 3D CausalConv3D 视频 VAE（`Wan2.2_VAE.safetensors`, `1.313 GiB`）+ `UMT5-XXL Encoder`（`umt5-xxl-encoder-Q4_K_M.gguf`, `3.404 GiB`，T5 双向相对位置偏置全图融合），三文件合计 **`7.91 GiB`**；32GB 全常驻 T2V 峰值 ION `14.36 GiB`、16GB `--offload-to-cpu` 仅 `13.26 GiB`；来源：[HF: DiT/VAE](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) · [HF: UMT5-XXL](https://huggingface.co/city96/umt5-xxl-encoder-gguf)。

#### 条件 A：单芯 SoC 4 核 — 32GB 全常驻与 16GB Offload 视频生成（`--diffusion-fa`，`CFG=5.0`，最多 5 条）
| 版本 | 模式 / 分辨率 / 帧数 / 步数 | UMT5 (s) | 3D DiT (s) | DiT 单步 | 3D VAE (s) | E2E (s) | 峰值 ION | 精度 / 备注 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PR #112 | **32G 常驻 T2V** (`512×320`, 9f, 16 步) | `9.61+7.49` | **24.74** | **`1.40 s/it`** | **16.37** | **60.53** | **`14.36 GiB`** | 9 帧光影毛发连贯清晰，`fallback=0` |
| PR #112 | **32G 常驻 I2V** (`512×512`, 9f, 16 步) | `9.40+6.71` | **39.20** | **`2.32 s/it`** | `1.63 enc / 24.14 dec` | **83.31** | **`21.20 GiB`** | 首帧主体与背景保真、时序自然 |
| PR #112 | **16G offload T2V** (`512×320`, 9f, 8 步) | `10.10+9.98` | **13.36** | **`1.42 s/it`** | **15.88** | **51.50** | **`13.26 GiB`** | `< 16 GiB` 端侧可跑，`fallback=0` |
| PR #112 | **NPU vs 8c CPU 对照** (`256²`, 5f, 4 步) | `9.54` (**`15.8×`**) | `3.81` (**`67.8×`**) | — | `6.77` (**`93.3×`**) | **`22.45`** (**`46.5×`**) | — | 全链路 5 帧均值 **`PSNR 31.45 dB / SSIM 0.9946 / Cos 0.9990`**；UMT5 隔离 `32.73–34.73 dB` |

#### 条件 B：`1/2/4-Core` 动态切核与投毒（`256×256`, 5 帧, 4 步，最多 5 条）
| 版本 | 指标 | 1 核 | 2 核 | 4 核 | 跨核精度 / 投毒 |
|---|---|---:|---:|---:|---|
| PR #112 | DiT 稳态速率 (`it/s`) / 采样 (`s`) | `1.63` / `4.83` | `2.33` / `4.01` | **`2.69` / `3.94`** | 1c/2c vs 4c `PSNR 34.74–37.64 dB`；`1024 MiB` 投毒首尾帧 SHA-256 100% 一致 |

---

<a id="model-ltx-25"></a>
### 6.8 Lightricks LTX-2.5（22B 同步音视频生成 T2VA / I2VA）

- **规格与来源**：48L 22B 跨音视频联合 DiT（`ltx-2.5-22b-dev-Q4_K_M.gguf`, `12.65 GiB`）+ 48L Gemma4-12B TE + 多层投影连接器（`gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf`, `8.45 GiB`，经 `sd-cli -M convert --type q4_K` 由 `25 GiB` BF16 无损压缩，同源对照 Video `PSNR 40.00 dB / SSIM 0.9893`、Audio `PSNR 42.54 dB / SSIM 0.9836`）+ Conv 3D Video VAE（`1.35 GiB`）+ 48 kHz Audio VAE + Vocoder（`348 MiB`），四组件合计 **`22.74 GiB`**；32GB 等效 `--offload-to-cpu --mmap --vae-tiling` 峰值 NPU ION **`15.54–15.71 GiB`**，64GB 原厂多堆（`NPU+VPP`，无需改 `/boot/boot.itb`）全常驻稳态 `29.26 GiB` / 峰值 `31.63 GiB`；来源：[HF](https://huggingface.co/unsloth/LTX-2.5-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/LTX-2.5-GGUF)。

#### 条件 A：单芯 SoC 4 核 — 32GB 等效 `sd-cli`（`--offload-to-cpu --mmap --vae-tiling`）与 64GB `sd-server` 全常驻热启（`512×288`, `17f @ 24 fps`, `16 steps`, `CFG=3.0`, `48 kHz` 立体声，最多 5 条）
| 版本 | 部署模式 / 场景 | TE (s) | 22B DiT (s) | DiT 稳态 (s/it) | Video VAE (s) | Audio VAE (s) | E2E (s) | 峰值 ION | 媒体与精度核验 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1.4.0 | **I2VA（跨步 per-token AdaLN 融合）** | — | — | **`4.98`** (`4.98–5.11`) | — | — | — | **`14.91 GiB`** | **`3.51×` 提速**（反超旧 T2VA，`I2VA/T2VA=1.236×`），`0 NaN`，投毒逐字节一致 |
| v1.4.0 | **T2VA（优化后对照）** | — | — | **`4.03`** (`4.03–4.23`) | — | — | — | **`14.69 GiB`** | **`1.35×` 提速**（零退化），`0 NaN`，投毒逐字节一致 |
| PR #127 | 32G offload T2VA (首跑基线) | `15.73+11.53` | 98.77 | 5.46 (`5.31–5.55`) | 12.55 (6t) | 2.61 | 151.36 | `15.54 GiB` | 17f 视频 + 48kHz 音频 `0 NaN`，`plan_hit 99.75%` |
| PR #127 | 32G offload I2VA (首跑基线) | `15.08+11.71` | 295.23 | 17.50 | `5.86 enc / 13.12 dec` | 2.65 | 356.94 | `15.71 GiB` | 首帧 vs 输入 `PSNR 39.65 dB / SSIM 0.9809 / Cos 0.99981` |
| PR #127 | **64G 全常驻 `sd-server` T2VA** (新 Prompt 热启) | **`6.72`** (`neg 4.35 ms`) | 87.42 | 5.31–5.59 | **8.23** | **1.30** | **`104.43`** (`1.99×`) | `31.63 GiB` | 原厂 `NPU+VPP` 双堆零改分区，`post_ion=0 B` |

#### 条件 B：精度对照、动态切核（`1/2/4-Core`）与 `1024 MiB` 投毒（`128×128, 9f, seed=42`，最多 5 条）
| 版本 | 模式 / 步数 | TE pos/neg (s) | DiT 稳态 (s/it) | E2E (s) | 峰值 NPU ION | vs FP32 CPU Video PSNR / SSIM / Cos | 一致性 / 加速 |
|---|---|---:|---:|---:|---:|---|---|
| PR #127 | 4c (`2 steps, CFG=1.0`) | `14.59` | **2.16** | **42.28** | `15.47 GiB` | **`35.47 dB` / `0.9335` / `0.99917`** | Audio `32.51 dB`；vs 8c ARM CPU `>53.5×`（vs 16T x86 `2.23×` E2E / `7.15×` DiT） |
| PR #127 | 4c (`4 steps, CFG=3.0`) | `13.32 / 11.07` | **3.80** | **69.65** | `15.47 GiB` | `23.07 dB` / — / `0.9826` | Audio `Cos 0.8010`；Clean 基线 |
| PR #127 | 4c + `1024 MiB` 投毒 | `13.99 / 10.69` | **3.79** | **66.67** | `15.47 GiB` | 同基线 | **与 Clean 4c SHA-256 100% 逐字节一致** |
| PR #127 | 2c (`0,1`, `4 steps`) | `14.29 / 11.88` | **3.97** | **66.68** | `15.47 GiB` | `22.70 dB` / — / `0.9835` | Audio `Cos 0.8362`，0 错 / 0 泄漏 |
| PR #127 | 1c (`0`, `4 steps`) | `17.62 / 14.93` | **5.39** | **78.31** | `15.48 GiB` | `23.50 dB` / — / `0.9840` | Audio `Cos 0.7810`，0 错 / 0 泄漏 |

---

<a id="model-qwen-image-edit-2511"></a>
### 6.9 Qwen-Image-Edit-2511（20.4B 多图指令编辑 Diffusion）

- **规格与来源**：60L 20.43B MMDiT（`qwen-image-edit-2511-Q4_K_M.gguf`, `12.18 GiB`，支持 `--model-args qwen_image_zero_cond_t=true` 双分支掩码调制）+ `Qwen2.5-VL-7B-Instruct` 文本/视觉条件编码器（`Q4_K_M 4.36 GiB` + `mmproj-BF16 1.04 GiB`）+ `WAN 16ch` Image VAE（`qwen_image_vae.safetensors`, `0.24 GiB`），四组件合计 **`17.82 GiB`**（锁定零修改 `stable-diffusion.cpp@96eeca1`）；32GB 等效 `--offload-to-cpu` 峰值 NPU ION **`14,578 MB`**（`VmHWM 4.31 GiB`，未改系统分区 0 OOM），64GB 常驻 `sd-server` 峰值 ION **`23,250 MB`**（`VmHWM 2.85 GiB`）；来源：[HF: DiT](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) · [MS](https://www.modelscope.cn/models/unsloth/Qwen-Image-Edit-2511-GGUF) · [HF: TE](https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF) · [HF: VAE](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI)。

#### 条件 A：单芯 SoC 4 核 — 32GB 等效 `--offload-to-cpu` 与 64GB `sd-server` 常驻单/双图编辑（`512×512`, `zero_cond_t=true`，最多 5 条）
| 版本 | 部署模式 / 场景 | 步数 / CFG | VAE Enc | TE（含视觉编码） | 20.4B DiT 稳态 (s/it) | VAE Dec | E2E (s) | Peak ION / `cpu_fb` |
|---|---|---|---:|---:|---:|---:|---:|---|
| PR #166 | **32GB 等效 `--offload-to-cpu` 冷启**（单图） | `8s / 1.0` | `1.61 s` | `116.89 s` | **`4.03–4.15`** | `1.09 s` | `202.38` | `14,578 MB` / **`0.31%`** (`75/24,231`) |
| PR #166 | **64GB 常驻 `sd-server` 冷启**（单图） | `8s / 1.0` | `1.57 s` | `119.34 s` | **`4.03–4.15`** | `1.13 s` | `197.21` | `23,250 MB` / `VmHWM 2.85 GiB` |
| PR #166 | **64GB 常驻 `sd-server` 热启**（单图，提示缓存命中） | `8s / 1.0` | **`570.9 ms`** | `3.77 ms`（未缓存 `96.26 s`） | **`3.89–3.90`** | **`798.6 ms`** | **`33.08`** | `23,250 MB` / 冷热 SHA-256 逐字节一致 |
| PR #166 | **官方高清单图编辑**（`sd-server` 热启） | `20s / 4.0` | `567.1 ms` | `96.26 + 96.19 s` | **`8.09–8.36`** (`~4.05 s/pass`) | `818.4 ms` | `360.47` | 材质/倒影/构图保真零伪影 |
| PR #166 | **官方高清双图融合编辑**（`sd-cli` 2 参考图） | `20s / 4.0` | `1.53 + 0.60 s` | `211.55 + 191.87 s` | **`13.72–14.04`** (`~6.9 s/pass`) | `1.08 s` | `727.48` | **`0.21%`** (`274/128,178`)，跨图主体融合精准 |

#### 条件 B：精度对照、`1/2/4-Core` 动态切核与 `1024 MiB` 投毒（最多 5 条）
| 版本 | 测试项 / 规格 | DiT 稳态 (s/it) | VAE Dec | Peak ION | 精度 / 加速比 | 一致性 |
|---|---|---:|---:|---:|---|---|
| PR #166 | 精度对照（`256²`, `2s`, `cfg=1.0`, EVB 4c vs CPU） | `1.77–1.78` | `511 ms` | — | **`PSNR 37.73 dB` / `SSIM 0.9988` / `Cos 0.99983`** | EVB vs 仿真 `52.32 dB`；offload vs 常驻 `53.73 dB` |
| PR #166 | `1024 MiB` 投毒（`256²`, `2s`） | `1.77–1.78` | `511 ms` | — | Clean vs Poison 0 差异 | **SHA-256 100% 逐字节一致** |
| PR #166 | `1-Core` (`512²`, `4s`, `cfg=1.0`, 常驻) | `12.45` | `1.65 s` | `14,842 MB` | `1.00×` | vs 4c `PSNR 52.58 dB / SSIM 0.99997` |
| PR #166 | `2-Core` (`512²`, `4s`, `cfg=1.0`, 常驻) | `6.44–6.55` | `1.33 s` | `14,851 MB` | **`1.93×`** | vs 4c `PSNR 54.09 dB / SSIM 0.99998` |
| PR #166 | `4-Core` (`512²`, `4s`, `cfg=1.0`, 常驻) | **`4.11–4.15`** | `1.12 s` | `14,903 MB` | **`3.03×`**（热态 `3.89 s/it` 达 **`3.20×`**） | 0 `mbox` 超时，0 泄漏 |

> **实硅剖析注记**：使用默认 `--attn-type auto` 全程走 `sd_*` 路径；未缓存时单图 TE `96.26 s`（其中 28L 7B LLM 仅 `0.36 s`）源于 `Qwen2.5-VL-7B` 32 层 ViT `mlp.down`（`BF16 [3420,1280]`）当前受 `capabilities.cpp` 的 `ne[0] % 16 == 0` 守卫拦截回退 ARM CPU，后续放宽该单行守卫即可直接命中 PR #166 已就绪的 `sd_ops` 零填充 NPU 路径（预计降至 `< 2 s`）。

---

## 7. 语音合成、声纹克隆、多语种 ASR 与音乐生成（TTS / Voice Clone / ASR / Music — `0xShug0/audio.cpp`）

> 零改动上游 [`0xShug0/audio.cpp`](https://github.com/0xShug0/audio.cpp)（`v0.9.9`，`-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON`）+ GGML Backend API v2 动态插件 `libggml-cv84x6.so`（`--backend best` 自动发现 `CV84X6`），全量补齐 27/27 扩展音频算子、3D-state GDN、1/2/4 核 `MUL_MAT_ID` / 任意 `N` 维线性层直驱、按行 ION `GET_ROWS` 及 `AudioConv1D` / `SnakeBeta1D` / `SET_ROWS` 原位更新融合；全系 `1024 MiB` 投毒 100% SHA-256 逐字节一致。

<a id="model-kokoro-82m"></a>
### 7.1 Kokoro-82M

- **规格与来源**：82M 轻量端到端中文语音合成（内置 Pinyin+Jieba 零外部依赖，`AudioConv1D` 直配命中 89 次，单算子 `77×`），`kokoro-82m-q8_0.gguf`（`0.177 GiB`）；峰值 ION / RSS：`1,573.2 MiB / 296 MB`；来源：[HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核（24kHz 中文音频，最多 5 条）
| 版本 | 音频场景 | 8 核 ARM CPU (ms) | CV84X6 4 核 NPU (ms) | 同板加速比 | NPU RTF | 声学对齐 / 多核扩展 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| v1.4.0 | 中句 (`7.18s`, 热 / 冷) | — | **`1,539.6`** (`冷 4,008.6`) | **`10.5×`** vs PR #106 | **`0.2146`** | `1c 1,818 → 2c 1,611 → 4c 1,540 ms`；`logmag_cos=0.9881` | PASS |
| v1.4.0 | 短句 (`3.95s`, 热) | 81,500 | **`735.9`** | **`110.8×`** | **`0.1864`** | `1c 864.9 → 2c 782.7 → 4c 735.9 ms`（严格单调） | PASS |
| v1.4.0 | 超长句 (`12.23s`, 60+ 字) | — | `predictor` **`177.35 ms`** | **`203.4×`**（根治 `>25k` 悬崖） | **`0.2388`** | `cpu_fallback_ops=0`，CPU 声学帧数/RMS 对齐 | PASS |
| PR #106 | 首跑基线 (`7.00s`) | 142,441 (`RTF 20.42`) | 15,846.1 | `8.99×` | 2.26 | `0.9624` / `0.0364`；Whisper 100% 一致 | PASS |

---

<a id="model-qwen3-tts-17b"></a>
### 7.2 Qwen3-TTS-12Hz-1.7B-CustomVoice

- **规格与来源**：1.7B 自回归 Talker + 12Hz `Snake1D` 声码器（Vocoder `cpu_fb` 压降 `52×`），`qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf`（`2.624 GiB`）；峰值 ION / RSS：`3,014.1 MiB / 1,390 MB`；来源：[HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核与 `1/2/4-Core` 切核（24kHz 中文音频，最多 5 条）
| 版本 | 8 核 ARM CPU (ms) | 4 核 NPU (ms) | 2 核 / 1 核 (ms) | 加速比 | NPU RTF | 质量与一致性 | 投毒 |
|---|---:|---:|---:|---:|---:|---|---|
| v1.4.0 | — (`6.16s` 中文, 热 / 冷) | **`4,386.6`** (`冷 5,935.7`) | `4,912.0 / 7,074.5` (`4c/1c=1.61×`) | **`7.09×`** RTF vs PR #106 | **`0.7121`**（突破实时） | `0 NaN`，`mt24` `1,335.7 ms`（`1c 2,104 → 4c 1,336`） | PASS |
| PR #106 | 224,487 (`4.88s`, `RTF 44.54`) | 24,630.1 | `25,058.0 / 24,616.6` | `9.11×` | 5.05 | Whisper 100% 逐字一致；2C vs 4C 逐字节一致 | PASS |

---

<a id="model-indextts-25"></a>
### 7.3 IndexTTS-2.5（零样本语音克隆）

- **规格与来源**：GPT + `wav2vec2bert` + 25 步 S2Mel CFM DiT + BigVGAN 声码器（BigVGAN **`114×`**、S2Mel DiT **`43.2×`**、`SET_ROWS` **`195.7×`**），`index-tts2_5-q8_0.gguf`（`3.262 GiB`）；峰值 ION / RSS：`5,086–5,584 MiB / 830 MB`；来源：[HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核（22.05kHz 零样本中文语音克隆，最多 5 条）
| 版本 | 音频场景 | 8 核 ARM CPU (ms) | CV84X6 4 核 NPU (ms) | 加速比 | NPU RTF | 声学与多核扩展 | 投毒 |
|---|---|---:|---:|---:|---:|---|---|
| v1.4.0 | 短句 (`2.00s`, 热 / 冷) | — | **`10,611.3`** (`冷 15,939.3`) | **`4.26×`** RTF vs PR #106 | **`5.314`** | `1c 12,750 → 2c 10,755 → 4c 10,611 ms`（`1.20×`），`0 NaN` | PASS |
| v1.4.0 | 长句 (`5.11s`, 热 / 冷) | — | **`22,719.4`** (`冷 29,618.0`) | **`4.57×`** RTF vs PR #106 | **`4.447`** | `1c 29,565 → 2c 24,245 → 4c 22,719 ms`（`1.30×`），`0 NaN` | PASS |
| PR #106 | 短句 (`1.428s`, 基线) | 606,966 (`RTF 411.65`) | 32,304.3 | `18.79×` | 22.62 | `logmag_cos=0.9755`；Whisper 100% 逐字一致 | PASS |
| PR #106 | 长句 (`4.505s`, 基线) | `> 900,000` | 91,474.9 | `> 9.8×` | 20.31 | BigVGAN `1.34 s` (`114×`)；Whisper 100% 逐字一致 | PASS |

---

<a id="model-ace-step-15"></a>
### 7.4 ACE-Step 1.5 Turbo（48kHz 立体声音乐生成）

- **规格与来源**：Text/Condition + 8 步 Turbo DiT + Oobleck 48kHz 立体声 VAE（关闭默认 CoT Planner），`ace-step-1.5-turbo-q8_0.gguf`（`5.761 GiB`）；峰值 ION / RSS：`10,856.3 MiB / 1,169 MB`；来源：[HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核与 `1/2/4-Core` 切核（`10.000s` 48kHz 立体声，最多 5 条）
| 版本 | 8 核 ARM CPU 推理 | 4 核 NPU 推理 (含加载) | 2 核 / 1 核推理 (s) | 推理加速比 | NPU RTF | 声学对齐 (`wav_cos` / `logmag_cos`) | 投毒 |
|---|---|---|---|---:|---:|---|---|
| PR #106 | `> 601.67 s` | **`13.35 s`** (`32.14 s`) | `13.81 / 13.96` | **`> 45.1×`** (DiT **`65.4×`**) | **1.34** | `0.9404` / `0.9859`，0 削波/0 NaN；1C/2C vs 4C `wav_cos >= 0.99958` | PASS |

---

<a id="model-zonos3-mini"></a>
### 7.5 Zyphra ZONOS3-Mini（44.1 kHz TTS / 流式 / 零样本音色克隆 / 3D 韵律控制）

- **规格与来源**：11L GDN+GQA+Full AttnRes + 10L Latent MoE（`E64/k2`）+ KEEP-2 MR-iSTFT（44.1 kHz 高清离线语音合成），三件套权重合计 **`1.08 GiB`**（`backbone-ptq.gguf` `663.2 MB` + `zac-keep2.gguf` `452.3 MB` + `spk-encoder.gguf` `45.4 MB`）；峰值 RSS `347.4 MiB`、峰值 ION `~1.28–1.38 GiB`（`MUL_MAT_ID` NPU 单算子 **`>990×`**、`GET_ROWS` **`45×`**）；来源：[HF](https://huggingface.co/Zyphra/ZONOS3-Mini) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核 — 离线 / 流式 / 零样本克隆与缓存声纹（`seed=7` 默认采样，最多 5 条）
| 版本 | 场景（44.1 kHz） | 音频时长 (s) | 8 核 ARM CPU (ms) | CV84X6 4 核 NPU (ms) | 同板加速比 | NPU RTF | 声学对齐 / Whisper 回译 | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---|
| PR #123 | EN 离线 TTS | 5.200 | 64,364.8 | **13,406.8** | **`4.62×`** (wall `4.80×`) | **2.578** | `logmag_cos 0.9164`，Whisper 逐词一致 | PASS |
| PR #123 | EN 流式 TTS (`--mode streaming`) | 5.200 | — | **14,193.0** | **`4.37×`** (vs CPU 离线) | **2.729** | vs 离线 `logmag_cos 0.9982 / wav_cos 0.9999` | PASS |
| PR #123 | ZH 短句 / 中句 TTS | `3.333 / 8.933` | `43,034.5 / —` | **`9,237.4 / 21,942.6`** | **`4.48× / ~5.0×`** | **`2.771 / 2.456`** | `logmag_cos 0.9624`，Whisper 逐字准确 | PASS |
| PR #123 | 零样本克隆 (`--voice-ref`) | 4.200 | 75,494.3 | **36,740.2** (含 MECT-B2) | **`2.12×`** | 8.748 | `logmag_cos 0.9877`，Whisper 逐词一致 | PASS |
| PR #123 | 缓存 `speaker_embedding` + 3D 韵律 | 3.133 | 75,494.3 (基线) | **9,966.5** | **`5.84×`** (vs CPU clone) | **3.181** | 0 clip / 0 NaN，Whisper 逐词一致 | PASS |

#### 条件 B：`1/2/4-Core` 动态切核与投毒（ZH TTS，最多 5 条）
| 版本 | 1 核 (ms / RTF) | 2 核 (ms / RTF) | 4 核 (ms / RTF) | 加速比 | 一致性 / 注记 |
|---|---|---|---|---:|---|
| v1.4.0 | `2,669.4` / `0.626` (`4.27s`) | `2,584.7` / `0.606` | **`2,553.1` / `0.598`**（突破实时！） | **`4.63×`** RTF vs PR #123（EN `mt32` vs CPU `17.0×`） | **彻底逆转 `4c < 1c` 倒挂**；`1024 MiB` 投毒 44.1 kHz WAV 逐字节一致 |
| PR #123 | `8,217.1` / `2.465` (`3.33s`) | `8,411.6` / `2.524` | `9,237.4` / `2.771` | `5.04×` (1c 基线) | 1/2/4c + `1024 MiB` 投毒 WAV 逐字节一致 |

> **使用提示**：`ZONOS3-Mini` 传 `temperature=0` 在上游 CPU 与 NPU 上均会触发自回归静音循环，请使用默认采样（`temperature=0.75`）配合固定 `seed`；Whisper `large-v3-turbo-q8_0` 6/6 全量样本回译准确。

---

<a id="model-parakeet-tdt-06b-v3"></a>
### 7.6 NVIDIA Parakeet-TDT-0.6B-v3（25 欧语离线 / 长音频 / 流式 ASR + 词级时间戳）

- **规格与来源**：24L FastConformer-TDT（`parakeet-tdt-0.6b-v3-q8_0.gguf`, `0.853 GiB` / `915.7 MB`，内嵌 `config/tokenizer/model_spec`）；峰值 RSS `1,422 MiB`、峰值 ION `~2.06 GiB`（`joint.head` 非 16 对齐 `Q8_0 [640, 8198]` NPU 单算子加速 **`59.4×`**，`GET_ROWS` `14.3×`）；来源：[HF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核 — 多语种离线 / 长音频 / 流式 ASR（最多 5 条）
| 版本 | 样本 / 模式 | 时长 (s) | 纯编码 (ms) | 解码 (ms) | 4 核 E2E (ms) | 8 核 CPU (ms) | 端到端加速 | NPU RTF | WER (vs CPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PR #123 | EN 3.51s 离线 | 3.505 | **782.9** | **62.2** | **852.0** | 15,936.2 | **`18.71×`** (Enc `20.14×`) | **0.2431** | **`0.00%`**（词+时间戳 SHA 一致） |
| PR #123 | EN 14.23s 离线 | 14.225 | **1,734.7** | **275.3** | **2,039.8** | 64,941.5 | **`31.84×`** (Enc `36.97×`) | **0.1434** | **`0.00%`**（43/43 词完全一致） |
| PR #123 | EN 31.55s `full_context` / `long_form` | 31.545 | `4,351 / 4,435` | `451 / 456` | **`4,877 / 4,965`** | 153,956.7 | **`31.57× / 31.01×`** | **`0.1546 / 0.1574`** | **`0.00%`**（72/72 词完全一致） |
| PR #123 | EN `--mode streaming` (`3.51s / 14.23s`) | `3.51 / 14.23` | `381.2 / 1,127.2` | `30.0 / 7.0` | **`1,286 / 9,455`** | `31,984 / >240s` | **`24.87×` / 实时流式** | **`0.3669 / 0.6647`** | **`0.00%`**（全量词一致） |
| PR #123 | FR 3.33s / DE 4.93s（自动语种检测） | `3.33 / 4.93` | `788.1 / 875.7` | `90.2 / 90.2` | **`884.3 / 975.7`** | `14,472 / 22,048` | **`16.36× / 22.60×`** | **`0.2653 / 0.1978`** | **`0.00%`**（词+时间戳 SHA 一致） |

#### 条件 B：`1/2/4-Core` 动态切核与投毒（离线，最多 5 条）
| 版本 | 样本 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms / RTF) | 加速比 | 一致性 / 投毒 |
|---|---|---:|---:|---|---:|---|
| v1.4.0 | EN `3.51s`（热 Enc / E2E） | `55.9 / 99.1` | `39.8 / 82.1` | **`34.5 / 79.1`** (`RTF 0.0226`) | **Enc `22.7×` / E2E `10.8×`** vs PR #123 | 逆转多核倒挂；3 核转写 SHA 100% 一致 |
| v1.4.0 | EN `11.0s` `jfk.wav`（热 Enc / E2E） | `121.3 / 243.9` | `86.0 / 207.7` | **`68.6 / 211.6`** (`RTF 0.0192`) | **vs CPU E2E `220×` / Enc `672×`** | **`WER 0.00%`**；4c/2c/1c/投毒/CPU 5 路 SHA 全同 |
| v1.4.0 | EN `30.0s`（热 Enc / E2E） | `294.8 / 662.8` | `190.6 / 513.1` | **`151.0 / 491.2`** (`RTF 0.0164`) | **Enc `28.8×` / E2E `9.93×`** vs PR #123 | 4c/1c Enc `1.95×`；3 核转写 SHA 100% 一致 |
| PR #123 | EN `3.51s`（首跑基线） | `884.6` | `814.1` | `852.0` (`RTF 0.2431`) | `19.58×` (2c) | 5 路文本与词级时间戳 SHA-256 逐字节一致 |

---

<a id="model-nemotron-35-asr"></a>
### 7.7 NVIDIA Nemotron-3.5-ASR-Streaming-0.6B（121 语种含中文 320 ms 流式 / 离线 ASR + 词级时间戳）

- **规格与来源**：24L Cache-Aware FastConformer（`d=1024, ff=4096, H=8, conv_k=9` 因果深度卷积、`8×` 下采样 128-mel、`chunked_limited` `320 ms` 步长）+ 2L LSTM RNN-T 预测与联合解码器（`pred=640, joint=640, vocab=13,088`；PR #178 在零改动 `0xShug0/audio.cpp v0.9.9` 上实现全图 1-Launch 融合、`kTagStreamState` 零主机拷贝流式状态直连与 `gallocr` 别名视口输出消歧）；`nemotron-3.5-asr-streaming-0.6b-q8_0.gguf`（`887.5 MiB`）；峰值 NPU ION `1,142–1,617 MiB`，峰值 RSS `335.7–337.3 MiB`（较 8 核 ARM CPU `1,168–1,283 MiB` 降 `3.5×`）；来源：[HF](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) · [HF GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf) · [GH](https://github.com/0xShug0/audio.cpp)。

#### 条件 A：单芯 SoC 4 核 — 多语种离线 ASR（`--words-out`，`fallback=0`，最多 5 条）
| 版本 | 样本 | 时长 (s) | 热纯编码 (ms) | 热解码 (ms) | 4 核热 E2E (ms) | 8 核 CPU (ms) | E2E 加速 | 编码加速 | NPU RTF | vs CPU CER / WER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #178 | 中文短句 `zh_5s` | 4.20 | **26.2** | **52.8** | **86.9** | 10,533.5 | **`121.2×`** | **`384.7×`** | **0.0207** | **`CER 0.00%`**（24/24 词时间戳逐字节一致） |
| PR #178 | 中文长句 `zh_15s` | 15.00 | **54.4** | **177.3** | **270.2** | 39,135.2 | **`144.8×`** | **`693.8×`** | **0.0180** | **`CER 0.00%`**（62/65 词 ≤1 帧） |
| PR #178 | 中文长段 `zh_30s` | 30.00 | **89.2** | **306.8** | **460.2** | 87,173.6 | **`189.4×`** | **`948.2×`** | **0.0153** | 1 字差异（NPU 正确输出真值“停滞”，CPU 误识“停制”） |
| PR #178 | 英文标准 `jfk` | 11.00 | **46.3** | **140.5** | **218.8** | 28,040.5 | **`128.2×`** | **`583.4×`** | **0.0199** | **`WER 0.00%`**（42/46 词 ≤1 帧） |
| PR #178 | 英文长段 `en_30s` | 30.00 | **90.4** | **307.7** | **467.1** | 90,120.4 | **`192.9×`** | **`967.5×`** | **0.0156** | **`WER 0.00%`**（110/117 词 ≤1 帧） |

> **扩展样本与回归注记**：同期还实测英文短句 `en_5s`（`5.50 s`，热编码 `30.9 ms` / `453.7×`、热 E2E `106.6 ms` / `136.0×`、`RTF 0.0194`、`WER 0.00%`）与中英混说 `zh_en_mix_10s`（`10.20 s`，热编码 `42.5 ms` / `589.9×`、热 E2E `174.2 ms` / `149.4×`、`RTF 0.0171`、`CER 0.00%`）；同版插件抽测 `Parakeet-TDT-0.6B-v3`（`jfk 11s`）热编码 `78.6 ms`（`590.7×`）、热 E2E `223.5 ms`（`RTF 0.0203`、`WER 0.00%`），零回归。

#### 条件 B：单芯 SoC 4 核 — `320 ms` 原生 Cache-Aware 真流式（`--mode streaming`，`fallback=0`，最多 5 条）
| 版本 | 样本 | 时长 (s) | 稳态块均 (ms) | 稳态 P95 (ms) | 稳态纯编码 (ms) | 稳态 RTF | 整段含冷编 (ms) | 8c CPU 流式 (ms) | 整段加速 | CER / WER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PR #178 | 中文短句 `zh_5s` | 4.20 | **34.32** | **36.21** | **20.44** | **0.107** | 1,310.9 | 48,820.6 | **`37.2×`** | **`CER 0.00%`** |
| PR #178 | 中文长句 `zh_15s` | 15.00 | **34.00** | **36.53** | **20.43** | **0.106** | 2,560.8 | 152,605.4 | **`59.6×`** | **`CER 0.00%`** |
| PR #178 | 英文短句 `en_5s` | 5.50 | **34.19** | **37.63** | **21.21** | **0.107** | 1,486.0 | 60,964.3 | **`41.0×`** | **`WER 0.00%`** |
| PR #178 | 英文长句 `en_15s` | 15.50 | **34.08** | **37.62** | **20.78** | **0.107** | 2,565.9 | 155,644.0 | **`60.7×`** | **`WER 0.00%`** |
| PR #178 | 英文标准 `jfk` | 11.00 | **33.90** | **37.22** | **20.60** | **0.106** | 2,086.8 | 123,677.1 | **`59.3×`** | **`WER 0.00%`** |

> **流式热态注记**：首会话 Chunk 0 / Chunk 1 各触发 1 次形状 JIT 冷编译（约 `400 ms/次`），自 Chunk 2 起（`hot[2:]`）稳态单块耗时稳定在 **`33.90–34.32 ms`**（近 `10×` 快于 `320 ms` 实时预算）。

#### 条件 C：`1/2/4-Core` 动态切核与 `1024 MiB` ION 投毒（最多 5 条）
| 版本 | 场景 / 指标 | 1 核 (ms) | 2 核 (ms) | 4 核 (ms) | 4c/1c | 一致性 / 投毒 |
|---|---|---:|---:|---:|---:|---|
| PR #178 | 离线 `zh_5s` 热纯编码 | 54.65 | 33.43 | **26.20** | **`2.09×`** | 4c/2c/1c/投毒/CPU 5 路文本与词级 JSON SHA-256 逐字节一致 |
| PR #178 | 离线 `zh_15s` 热纯编码 | 122.63 | 72.73 | **54.42** | **`2.25×`** | 4c/2c/1c/投毒 4 路文本与词级 JSON SHA-256 逐字节一致 |
| PR #178 | 流式 `zh_5s` 稳态单块 (`320 ms`) | 48.88 | 38.06 | **34.32** | **`1.42×`** | 4c/2c/1c/投毒/CPU 5 路流式转写 SHA-256 逐字节一致（纯编码 `1.61×`） |

---

## 8. ONNX Runtime 生态（`onnxruntime-ggml` — GGML Backend API v2）

> 基于 [`thewh1teagle/onnxruntime-ggml`](https://github.com/thewh1teagle/onnxruntime-ggml)（`v0.2.0`）动态加载 `libggml-cv84x6.so`；实机 `tests/test_ops.py` 算子矩阵 **121/121（100%）通过**（90.4% 节点由 CV84X6 4 核 NPU 接管）。

<a id="model-ort-bge-small"></a>
### 8.1 BGE-Small-en-v1.5（ONNX）

- **规格与来源**：12L BERT（623 fused nodes，`B=1, S=128`），`bge-small-en-v1.5.onnx`（`127 MB`）；对照基线：ORT CPU 4T `203.85 ms` / ggml CPU 4T F16 `365.88 ms`；来源：[HF](https://huggingface.co/BAAI/bge-small-en-v1.5)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 权重精度 | Init (ms) | Cold (ms) | Hot 中位 (ms) | vs ORT CPU | vs ggml CPU | 峰值 ION | NPU 接管 | Cos | 投毒 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| v1.4.0 | **`F16`（Post-LN 整块融合）** | 2,099.8 | **64.17** | **`10.63`** (`8.83×`) | **`19.58×`** | — | `344.5 MiB` | `623/623 (100%)` | **`0.999900`** | PASS |
| PR #83 | `F16`（首跑基线） | 2,007.3 | 128.40 | 93.87 | `2.17×` | `3.90×` | `312.5 MiB` | `491/0 (100%)`, `splits=1` | `0.999909` | PASS |
| PR #83 | `Q8_0`（首跑基线） | 2,271.6 | 128.52 | 103.82 | `1.96×` | `3.52×` | `229.6 MiB` | `491/0 (100%)`, `splits=1` | `0.999749` | PASS |

---

<a id="model-ort-pocket-tts"></a>
### 8.2 Pocket-TTS-English（ONNX）

- **规格与来源**：2,064 节点流式 `seq=1` 英文语音合成（`alba`, `temp=0.0`），`pocket-tts-english-fp32.onnx`（`434 MB`）；对照基线：ORT CPU 4T `118.24 ms` / ggml CPU 4T F16 `136.71 ms`（ORT `RTF=1.862`）；来源：[GH](https://github.com/thewh1teagle/onnxruntime-ggml)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 权重精度 | Cold (ms) | Hot 中位 (ms) | vs ORT CPU | 全量 RTF | 峰值 ION | NPU 接管 | latent Cos | audio Cos | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| v1.4.0 | **`F16`（静态计划缓存+融合）** | **261.51** | **`63.02`** (`4.19×`) | **`1.61×`**（反超同板 CPU `101.3 ms`） | — | `605.6 MiB` | `1942/1942 (100%)` | **`0.999980`** | **`0.999872`** | PASS |
| PR #83 | `F16`（首跑基线） | 664.59 | 264.09 | `0.45×` | 3.764 | `638.6 MiB` | `2064/0 (100%)`, `splits=1` | `0.999938` | `0.983268` | `84/84` PASS |
| PR #83 | `Q8_0`（首跑基线） | 579.63 | 268.48 | `0.44×` | 3.802 | `332.7 MiB` | `2064/0 (100%)`, `splits=1` | `0.999915` | `0.972803` | `84/84` PASS |

> **优化注记**：`v1.4.0`（PR #143）通过 `FusedAdaLnMlpStack`、`DirectInterleavedRope`、展开 `ConvTranspose1D` 与 LRU-8 静态图计划缓存，将 `Pocket-TTS` 热态单步从 `264.09 ms` 压降至 **`63.02 ms`（`4.19×` 提速）**，彻底扭转 `0.45×` 倒挂并反超同板 4T ORT CPU **`1.61×`**（全 7 路输出 `Cos >= 0.999872`、`1024 MiB` 投毒逐字节一致）。

---

<a id="model-ort-silero-vad"></a>
### 8.3 Silero-VAD（ONNX）

- **规格与来源**：含 `If` 控制流的轻量语音活动检测模型，`silero_vad.onnx`（`2.2 MB`）；来源：[GH](https://github.com/snakers4/silero-vad)。

#### 条件 A：单芯 SoC 4 核（最多 5 条）
| 版本 | 执行路径 | Hot (ms) | ORT CPU (ms) | 倍率 | Cos | MaxDiff | 投毒 |
|---|---|---:|---:|---:|---:|---:|---|
| PR #83 | `onnxruntime-ggml` + CV84X6 | 0.86 | 0.72 | `0.84×` | **`1.000000`** | `0.0` | PASS |

---

## 9. 常用复现命令速查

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

# 5c. Qwen-Image-2.1-Turbo（32GB 单芯全常驻热启 512² ~17.7s；16GB 机型追加 --offload-to-cpu 仅 4.91 GiB ION）
sd-server --diffusion-model qwen-image-2.1-turbo-Q4_K_M.gguf --llm Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  --vae qwen_image_2.1_vae_bf16.safetensors --conditioning-cache-size 0 --listen-port 18086
sd-cli --diffusion-model qwen-image-2.1-turbo-Q4_K_M.gguf --llm Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  --llm_vision mmproj-Qwen3VL-8B-Instruct-F16.gguf --vae qwen_image_2.1_vae_bf16.safetensors \
  --sigmas qwen-image-2.1-turbo --steps 8 --cfg-scale 1.0 --sampling-method euler \
  -W 512 -H 512 --offload-to-cpu -r ref.png -p "Change the red mug to cobalt blue" -o edited.png

# 6. Gemma-4-26B-A4B-it / Gemma-4-31B-it (MTP) / LFM2.5-24B-A2B / Spark-X2.6-4B / Inkling-2-Mini
llama-bench -m gemma-4-26B_q4_0-it.gguf -ngl 99 -fa 1 -ub 512 -p 512,2048 -n 128 -r 3 -lm none
llama-bench -m LFM2.5-24B-A2B-Q4_K_M.gguf -ngl 99 -fa 1 -ub 512 -p 512,2048 -n 128 -r 3 -lm none
llama-bench -m Spark-X2.6-4B-Q4_K_M.gguf -ngl 99 -fa 1 -ub 512 -p 512,2048 -n 128 -r 3 -lm none
llama-bench -m Inkling-2-Mini-UD-Q4_K_M.gguf -ngl 99 -fa 1 -p 512,2048 -n 128 -r 2 -lm none
llama-server -m gemma-4-31B_q4_0-it.gguf -md mtp-gemma-4-31B-it-Q8_0.gguf --spec-type draft-mtp \
  --spec-draft-n-max 4 -ngl 99 -ngld 99 -fa 1 -c 4096 -np 1 --cache-ram 0 --port 18087

# 7. Cohere Transcribe 2.0（48L Conformer + RoPE/QK-Norm Enc-Dec ASR）
llama-mtmd-cli -m cohere-transcribe-2.0-Q8_0.gguf --mmproj mmproj-cohere-transcribe-2.0-Q8_0.gguf \
  -ngl 99 --jinja --audio sample.wav -p "<__media__>" --temp 0 --top-k 1 --seed 1

# 8. FLUX.3 Image Klein（16GB 全常驻）与 Wan2.2-TI2V-5B（T2V / I2V）
sd-cli --diffusion-model flux-3-image-klein-Q4_K_M.gguf --llm Qwen3VL-4B-Instruct-Q4_K_M.gguf \
  --vae flux2-vae.safetensors --diffusion-fa -W 512 -H 512 --steps 16 --cfg-scale 1.0 --sampling-method euler \
  -p "a sunlit orange tabby cat sitting on a wooden windowsill" -o flux3_512.png
sd-cli -M vid_gen --diffusion-model Wan2.2-TI2V-5B-Q4_K_M.gguf --t5xxl umt5-xxl-encoder-Q4_K_M.gguf \
  --vae Wan2.2_VAE.safetensors --diffusion-fa -W 512 -H 320 --video-frames 9 --steps 16 \
  --cfg-scale 5.0 --flow-shift 5.0 -p "a fluffy orange cat blinking warmly in sunlight" -o wan22_t2v.avi

# 9. audio.cpp 语音合成、声纹克隆、多语种 ASR 与音乐生成（GGML Backend API v2，零改动上游）
GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so audiocpp_cli --task tts --family kokoro_tts \
  --model kokoro-82m-q8_0.gguf --backend best --voice-id zf_xiaoxiao --text "你好世界" --out kokoro.wav
GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so audiocpp_cli --task gen --family ace_step \
  --model ace-step-1.5-turbo-q8_0.gguf --backend best --duration-seconds 10 --num-inference-steps 8 \
  --request-option enable_thinking=false --request-option use_cot_metas=false \
  --request-option use_cot_caption=false --request-option use_cot_language=false \
  --text "upbeat electronic pop with bright synth melody" --lyrics "[Instrumental]" --out acestep.wav
GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so audiocpp_cli --task tts --family zonos3 \
  --model zonos3-mini/backbone-ptq.gguf --backend best --text "Hello, welcome to offline speech synthesis." \
  --request-option language=en --request-option seed=7 --out zonos3_en.wav --json
GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so audiocpp_cli --task asr --family parakeet_tdt \
  --model parakeet-tdt-0.6b-v3-q8_0.gguf --backend best --session-option offline_mode=full_context \
  --audio sample.wav --log --json

# 10. Tencent Hy-MT2-7B / Hy-MT3-30B-A3B（专职多语种翻译；256K 原生上下文需显式指定 -c）
llama-bench -m Hy-MT2-7B-Q4_K_M.gguf -ngl 99 -fa 1 -ub 512 -p 512,2048 -n 128 -r 3 -lm none
llama-bench -m Hy-MT3-30B-A3B-Q4_K_M.gguf -ngl 99 -fa 1 -ub 512 -p 512,2048 -n 128 -r 3 -lm none
llama-server -m Hy-MT3-30B-A3B-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -np 8 -cb --cache-ram 0 --port 18088

# 11. Lightricks LTX-2.5（22B 同步音视频生成；32GB offload 或 64GB 原厂双堆全常驻 sd-server 热启）
sd-cli -M vid_gen --diffusion-model ltx-2.5-22b-dev-Q4_K_M.gguf --llm gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf \
  --vae ltx-2.5-video-vae-conv-bf16.safetensors --audio-vae ltx-2.5-audio-vae-bf16.safetensors \
  -W 512 -H 288 --video-frames 17 --fps 24 --steps 16 --cfg-scale 3.0 --seed 42 \
  --offload-to-cpu --mmap --vae-tiling --attn-type off,diffusion=flash \
  -p "a red sports car driving along a sunset coastal highway with crashing ocean waves" -o ltx25_t2va.avi
sd-server --diffusion-model ltx-2.5-22b-dev-Q4_K_M.gguf --llm gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf \
  --vae ltx-2.5-video-vae-conv-bf16.safetensors --audio-vae ltx-2.5-audio-vae-bf16.safetensors \
  --vae-tiling --attn-type off,diffusion=flash --listen-port 18089
```
