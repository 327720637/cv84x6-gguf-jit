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
| **P2** | **`stable-diffusion.cpp`** | AIGC 文生图 / 图生图 / 视频与同步音视频生成（DiT 主干 Flux / SD 3.5 / Qwen-Image / Z-Image / `FLUX.3` / `Wan2.2-TI2V` / `MiniMax-H3` / `LTX-2.5`；2D/3D CausalConv3D VAE 与 UNet） | **已完成（P2-A + P2-B + P2-C 实硅闭环）** |
| **P3** | **`0xShug0/audio.cpp`** | 离线语音合成 TTS / 零样本声纹克隆 / 百语含中文 320 ms 流式 ASR / 48kHz 立体声音乐生成（GGML Backend API v2，27/27 扩展算子 + 3D-state GDN & `MUL_MAT_ID` 直驱 + 1-Launch Cache-Aware Conformer & RNN-T 融合，Kokoro / Qwen3-TTS / IndexTTS-2.5 / ACE-Step 1.5 / ZONOS3-Mini / Parakeet-TDT-0.6B-v3 / Nemotron-3.5-ASR-Streaming-0.6B） | **已完成（PR #106 + PR #123 + PR #178 实硅闭环）** |
| **P4** | **非 GGML 生态桥接（`onnxruntime-ggml`）** | 基于 `ggml v0.22.0`（Backend API v2）的标准 ONNX 模型通用推理（Encoder / 语音 TTS / VAD） | **已完成兼容适配与实硅效率评估（PR #83）** |

---

## P0：`llama.cpp` 生态全类别模型深度覆盖

### P0.1 后端健壮性基座、上游自动测试入 CI 与通用兼容雷达
- [x] 修复 `execute_single_op_fallback()` 与 `supports_op()` 5 处上游单算子契约缺陷（`GGML_OP_ROPE` `op_params[3]` 对齐、`GGML_OP_IM2COL` 1D/batched 2D 支持、`GGML_OP_FLASH_ATTN_EXT` `kv_rows`/mask 步长/dim-3 广播、`SET_ROWS`/`GET_ROWS`/`MUL_MAT`/`MUL_MAT_ID` 视图与广播修复及 `SSM_CONV`/`GATED_DELTA_NET`/Host `GGML_OP_SLEEP` 补齐；PR #49，EVB 热路径零影响、G4 `fallback=0`）
- [x] 将上游 `llama.cpp` 升级至 **`v1.3.0`**（commit `f1abd29b`，`ggml v1.4.0`，保持零源码修改与 Backend API v3），并将 6 套后端插件自动测试（`test-backend-tensor` `2/2` / `test-backend-sched` `106/108, 0 FAIL` / `test-backend-sampler` `22/22, fallback=0` / `test-backend-ops` `736/736` / `test-llama-archs` `14/14` 含 `aion|quark|gemma4|minicpm5_moe` / `test-mtmd-model` `6/6`）通过 `tools/run_upstream_plugin_ci.sh` 并入 `.github/workflows/{ci,release-gate}.yml`，同时实现 Clang 严格 `-Wall -Wextra -Werror` 零告警（PR #49 + PR #163）
- [x] 上游化纯 Python 3 标准库、通用热门 GGUF 拓扑兼容扫描脚本 `tools/gguf_compat_radar.py`（支持离线 `--local-gguf` 与在线 HF Hub Range `<= 8 MiB` 探测；PR #49）

### P0.2 双向 Encoder 家族与首批高 ROI 通用拓扑原语
- [x] **双向 Encoder（BERT / RoBERTa / BGE / ModernBERT / Nomic / Jina / EmbeddingGemma Embedding & Reranker）**：
  - [x] 非因果全注意力（Bidirectional Flash Attention）1/2/4 核融合与 2D 动态掩码
  - [x] 标准 LayerNorm（含可选 bias）/ RMSNorm + Post-Norm / Pre-Norm / Sandwich + 绝对位置嵌入 / RoPE / 双 RoPE SWA + Plain MLP / GLU / Split-GLU 纯拓扑识别
  - [x] 句向量 `CLS` / `MEAN` / `LAST` / `RANK` 池化 + L2 归一化零回退闭环与真机实测（`bge-m3-q8_0` `B=1..8` `62.65–101.77 vec/s`、`13.5×–22.8×` vs CPU、cos `0.999400`；`nomic-embed-text-v1.5.Q8_0` `B=1..8` `127.70–207.43 vec/s`、`13.6×–19.7×` vs CPU、cos `0.999390`；PR #177 修复重排量化 `BidirPoolKind::Rank` 分类头解码与奇数序列分面 QKV 激活区重叠，实硅闭环 **`BGE-Reranker-v2-M3`** `128 tok B=4` `36.87 pairs/s` / `256 tok B=2` `19.14 pairs/s`（`83.2×` CPU）、16 组中英对 `rank_eq=16/16` / `Pearson=0.999982`，以及企业级 **`Qwen3-Embedding-4B`** `-kvu B=8` `39.88 vec/s`（`235.2×` CPU、`Cos=0.999640`）与 **`Qwen3-Embedding-8B`** `-kvu B=8` `22.87 vec/s`（`Cos=0.999667`），全线 `fallback=0`、16GB 单芯可装、`1/2/4-core` 与 `1024 MiB` 投毒逐位一致）
- [x] **首批高 ROI 通用 LLM/Hybrid/MoE 原语补齐**：
  - [x] 门控短卷积原语（Gated `shortconv`，覆盖 LFM2 / LFM2-MoE / LFM3 等轻量与 MoE 混合架构，支持 1/2/4 核与多流 `n_seq` 状态复用；PR #52 实测 `LFM2-1.2B-Q4_K_M` 4 核 `pp512=6610.18 t/s`、`tg128=120.16 t/s`；PR #102 打通 `shortconv + MoE` 统一接线与 `head_dim=64` 256B 对齐子偏移 KV 写，实测 **`LFM2.5-24B-A2B-Q4_K_M`** 4 核 `pp512=1723.38 t/s`、`pp2048=1693.89 t/s`、`tg128=58.66 t/s`、`d=8192` `52.75 t/s`、`B=8 S_TG=114.33 t/s`、`-np 8 -cb` 同质/错峰异质零串扰、`ΔPPL=-2.17%`、`fallback=0`、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致；PR #132 补齐双域 `shortconv + SWA/Full GQA + QK-Norm + 逐头 attn_gate + Sandwich 4-Norm` 1-Launch 连续合批解码及 `lfm3vl` 14L 混合 `CONV_2D_DW + GQA` 视觉塔 + `2×2` 空间重排 Merger，实测 **`LFM3-1.7B-Q4_K_M`**（`pp512=4,669.65 t/s`、`tg128=80.14 t/s`、`d=8192` `73.79 t/s`、`B=8 S_TG=395.89 t/s`、`-np 8 -cb` `8/8` 零串扰、`ΔPPL=+0.25%`）与 **`LFM3-VL-2B`**（文本 `tg128=80.98 t/s` / `B=8 S_TG=418.38 t/s`；视觉塔 `BF16` 热态 `52.53 ms` `2,855.6×` / `Cos=0.999791`、`Q8_0` 热态 `48.67 ms` `285.0×` / `Cos=0.999329`，中英 OCR/VQA 精准，全线 `fallback=0` 与 `1/2/4-core`/`1024 MiB` 投毒逐字节一致）并录入 `MODELS.md`（62 款））
  - [x] 并行 Dense + Sparse MoE 双分支 FFN 融合原语与端到端多域执行器（PR #100：补齐 `pmoe_decode`/`pmoe_prefill`、`GGML_OP_MUL_MAT_ID src[3]` 专家输出缩放、MoE 广义 `GeGLU` 及 `emit_rmsnorm_4core` 双缓冲缩放修复；实测 **`Gemma-4-26B-A4B-it`** QAT `Q4_0` 峰值 ION `14.39 GiB`、`pp512=1217.68 t/s`、`tg128=41.60 t/s`、`d=2048` `36.25 t/s`、`B=8 S_TG=87.17 t/s`、`gemma4v` VQA 准确，及 **`Gemma-4-12B-it`** 零改动 `pp512=903.01 t/s`、`tg128=14.26 t/s`、`gemma4ua` 音频 `8–10 ms`，均 `fallback=0` 且 `1/2/4-core` 与 `1024 MiB` 投毒逐字节一致）
  - [x] 无损原生 `Q5_0`/`Q5_1`（`W5-g32` 任意 `K%32==0` 含 `K=704`）、并行 Dense+MoE 深化提速（`pmoe_union_decode` 合批 `B=8` `+48.5%` / `3.73×` over `B=1`、预填 `chunk_cap=2048`、`TP=2/4` & `PP=2/4`）、42L 预填 0 行裁剪防拆分、流式 12L Conformer（`gemma4a` 4 核 1-Launch + 幅值谱 STFT-Mel）与 `head_dim=72` / 任意 16 对齐 `ffn_size` / `Q8_0` ViT；已完成 **`MedGemma-2-E4B-it`**（单芯 `pp2048=1,362.78 t/s`、`tg128=29.61 t/s`、`CB B=8 S_TG=175.34 t/s`、`gemma4v 16L` 热态 `184/206 ms`、`gemma4a 12L` 5s 医疗语音热态 `49–50 ms` `100×` 实时 `fallback=0`）与 **`MedGemma-2-26B-A4B-it`**（32GB 单芯峰值 ION `20,609 MB`、`pp4096=987.84 t/s`、`tg128=30.08 t/s`、`CB B=8 S_TG=101.35 t/s`、`gemma4v 27L` 热态 `439/481 ms`、双芯 `TP=2 C2C` `tg128=50.27 t/s (1.67×)`、`PP=2` `pp2048=1,167.28 t/s (1.23×)`）实硅终验并录入 `MODELS.md`（60 款）
  - [x] **无权重输入归一化（`embd_norm`）+ 滑动窗口注意力（SWA）+ NoPE + 4-Norm + 缩放 `logit_softcap` 通用原语（PR #82）**：纯 DAG 拓扑支持 3:1 SWA+Full NoPE、独立 `attn_gate_w` 前置行裁剪、独立 `attn_post_norm_eps`/`ffn_post_norm_eps` 与 `logit_scale` 折叠 `softcap`；`Muse-Glimmer-1.5-30B-UD-Q4_K_XL` 单芯 4 核 `pp512=350.02–475.67 t/s`、`tg64=7.10–7.16 t/s`、`ΔPPL=-0.076%`、`fallback=0`、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致
  - [x] **逐头标量 `attn_gate`、融合 `wqkv` 与 60L 外部 KV 共享 MTP（PR #109）**：纯形状识别 `[head_dim, n_head, M'] * [1, n_head, M']` 广播门控并修复嵌套 `view_offs` 与外部 KV 共享 MTP 尾层裁剪；实测 **`Spark-X2.6-4B`** `pp512=2,137.39 t/s`、`tg128=35.03 t/s`、`d=8192` `30.50 t/s`（87.1%）、`B=8 S_TG=211.89 t/s`，及 **`Gemma-4-31B-it`** QAT `Q4_0`（60L）`pp512=381.46 t/s`、`tg128=6.44 t/s`、官方 4L MTP `fallback=0` 提速至 `10.67–11.34 t/s`（`1.71×–1.85×`）、`gemma4v` 单/多图 VQA 准确
  - [x] **循环权重共享 Loop Transformer + 无损 `GGML_TYPE_NVFP4`（`T40`, `gs=16`）与索引相对位置偏置 FlashAttention（PR #111）**：抽象 6 个 1/2/4 核 Loop 原语（低秩循环门控、`attn_res` 显式槽位活性追踪、残差短卷积、NoPE 索引相对偏置 + 零 sink FA、双缓冲 SiTU MoE）与无损 `NVFP4`（verbatim E2M1 + UE4M3→BF16）并打通多流非统一 KV 隔离与外提 rel-bias 加速；实测 **`Inkling-2-Mini`**（`24L×3=48` 逻辑层、`E128/k8 NVFP4`）32GB 单芯峰值 ION `17.63–18.24 GiB`、`pp512=70.20 t/s`、`pp2048=42.59 t/s`、`tg128=11.04 t/s`、`d=2048 8.62 t/s`、全词表 Logits `Top-1 4/4`、`ΔPPL +0.48%–1.11%`、`mmproj-F16` VQA 准确、`fallback=0` 与 `1/2/4-core`/`1024 MiB` 投毒逐字节一致
  - [x] **Post-RoPE QK-Norm 与原生 `GGML_TYPE_BF16` MoE 共享专家 / `lm_head` 全图融合（PR #126）**：纯拓扑匹配 `ROPE -> RMS_NORM -> MUL(norm_w)` 并在 1/2/4 核 Decode/Prefill/Split-K GQA 路径中原生支持 Post-RoPE QK-Norm；新增原生 BF16（`bits=16`）零拷贝权重解析与 DMA 直连 `sMM2_NT`/`emit_bf16_matmul_4core`，实测 **`Tencent Hy-MT2-7B`**（16GB 单芯，`pp512=1,342.75 t/s`、`tg128=21.76 t/s`、`d=8192` 保持 80.4%、`B=8 S_TG=144.63 t/s`、`Cos 0.99949`）与 **`Tencent Hy-MT3-30B-A3B`**（32GB 单芯，`pp512=1,129.00 t/s`、`tg128=34.04 t/s`、`d=8192` 保持 79.3%、`B=8 S_TG=80.62 t/s`、`ΔPPL=-0.151%`、`Top-1 96.9%`），均 `fallback=0`、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致
  - [x] **并行 `ShortConv + SWA(sinks)` 线性插值、跨层门控 Value Residual、`ReLU^2` 门控 FFN 与 `llama.cpp v1.3.0` 新架构闭环（PR #163）**：新增 `GluAct::ReluSqr`、`scale_a/b` 缩放残差、`emit_local_mix_lerp_4core` 与向量化 `emit_value_residual_4core`（单核 `M=256` BDC 指令数直降 `7.26×` 规避 20-bit `tiu_cmd_id` 回绕），并修复 `MultiDomainRequest` 非零槽位单流写 Tag 错绑与非恒等 `>4` 流分组；实硅闭环 **`Aion-1.0-Instruct-2.3B`**（`Q4_K_M` `pp512=3,637.43 t/s`、`tg128=57.45 t/s`、`B=8 S_TG=354.34 t/s`、`-np 8 -cb` 零串扰、`ΔPPL=-0.45%`）与 **`Quark-150M-1M-RL`**（`Q8_0/Q4_K_M` `pp512=11,753/11,858 t/s`、`tg128=315.86/385.76 t/s`、`B=8 S_TG=891.94/928.68 t/s`、`ΔPPL=-0.18%/-0.29%`）
  - [x] **`SWIGLU_OAI` 限幅门控、`attn_sinks` Softmax 汇点、全套 MoE 专家偏置（`ADD_ID`）与 1:1 SWA+Full 纯稀疏 `MXFP4` MoE 单/双芯实硅终验（PR #135 + PR #164）**：打通多域 MoE CB 非零槽位与 `>4` 流分组以及 64 对齐非均分 TP MoE 切分；实硅闭环 **`OpenAI gpt-oss-20b`**（`MXFP4` `11.28 GiB`，32GB 单芯 `pp512=1,213.72 t/s`、`pp2048(-ub 2048)=1,178.91 t/s`、`tg128=31.04 t/s`、`d=8192=28.58 t/s`、`B=8 S_TG=93.57 t/s`、`-np 8 -cb` 零串扰、`Cos=0.999957`、`ΔPPL=+0.52%`；双芯 `TP=2 C2C=1` 稳态 `tg128=50.54 t/s (1.63×)`、`PP=2` `pp2048=1,120.40 t/s (1.25×)`，单/双卡投毒逐字节一致）
  - [x] **纯拓扑 ViT 抗锯齿双线性位置嵌入（`GGML_SCALE_FLAG_ANTIALIAS`）、连续双 Post-LayerNorm 与 `2×2 pixel_unshuffle` Merger（PR #165）**：实硅闭环 **`PaddlePaddle PaddleOCR-VL-1.8`**（原生 BF16 双文件 `1.69 GiB`，文本 `pp512=7,768.12 t/s` `1,653×` CPU、`tg128=136.99 t/s`、`Q4_K_M tg128=310.23 t/s`、`B=8 S_TG=852.51 t/s`、`ΔPPL=+0.046%`；27L 动态分辨率 NaViT `512²` 热编码 `172.91 ms` `2,728×` CPU、A4 `750.17 ms`、`1008²` `1,014.08 ms`、`Cos=0.9978–0.9990`，5 类真实中文文档/表格/公式/发票 OCR 与 CPU 逐字一致，1c 零回绕）
- [x] **双芯硬件 C2C AllReduce + 单发射整图融合 `TP=2` 与 Multi-Domain `PP=2`/`TP=2`（PR #79 + PR #84）**：通过 `RTLD_LOCAL` 安全的 `tpuRtSetupTopology`/`tpuRtGetTopologyV2` 探测、CDMA 硬件片间通信与单发射融合，消除双芯 `TP=2` Host AllReduce 同步开销（`ar_pct=0.0%`）；实测 `Qwen3.5-4B` `61.21 t/s`（`1.72×` vs 单芯 / `2.23×` vs `C2C=0`）、`Qwen3.8-27B` `11.26 t/s`（`1.86×`）、`Muse-Glimmer-1.5-30B` `13.30 t/s`（`1.86×`，`16`-对齐词表列切分）、`Qwen3.6-35B-A3B` `56.29 t/s`（`2.43×` vs `C2C=0`），全部 `|ΔPPL| <= 0.115%` 且 `1024 MiB` 双卡投毒逐字节一致

### P0.3 音频多模态、TTS、Encoder-Decoder、Diffusion LLM 与剩余量化类型
- [x] **音频 / ASR 多模态投影器与声纹编码器（`llama-mtmd-cli` / `libmtmd`）**：纯拓扑 1/2/4 核融合分块 Conv2D 音频编码器（`qwen3a`）与上下文门控空洞卷积 TDNN 声纹编码器（`chatterbox_spkenc`）并提供纯 Python 转换脚本 `tools/convert_campplus_to_gguf.py`（PR #80）：
  - **`Qwen3-ASR-1.7B`（`Q8_0` + `mmproj-Q8_0`）**：音频编码器热态 `17.70–24.96 ms`（vs 8c ARM CPU **`123.5×–138.2×`**、`Cos 0.99969–0.99979`），中英 `4.2s–30s` 端到端转写 **`RTF 0.068–0.183`**、**`CER=0% / WER=0%`**、零拷贝 DQ2 复用冷启 `677 → 196 ms`、`fallback=0`、`1024 MiB` 投毒逐字节一致
  - **`CAM++` 中文声纹（`funasr/campplus` 转 GGUF + `mmproj-chatterbox-F16` 交叉校验）**：编译期冻结 BN 折叠 + 段级上下文 MLP 100× FLOP 缩减实现 4,502 节点**整网 1 Launch（`fallback=0`）**，`1s–30s` 热态 **`20.6–84.5 ms`（vs 8c CPU `7.1×–50.4×`、`Cos 0.99911–0.99986`）**，同/异说话人分离度 `0.917 vs 0.039`，`1024 MiB` 投毒逐字节一致
- [x] **原生 `llama.cpp v1.3.0` 端到端语音对话 S2S / ASR / 24 kHz TTS 全栈 NPU 融合（PR #167）**：纯拓扑实现流式 `ShortConv/门控 SWA` 音频编码器、3D 批量码本 Depthformer 与流式 FSQ 24 kHz Codec 解码器 1-Launch 融合，补齐 3D 重排量化 `GET_ROWS` 与 `ShortConvRequest` 隐藏态输出回填；16GB 级端侧实硅闭环 **`LiquidAI LFM3-Audio-2B`**（主干 `pp512=4,620.90 t/s`、`tg128=80.28 t/s`、`B=8 S_TG=426.98 t/s`、`ΔPPL=-1.59%`；音频编码 `Q8_0 78–97 ms` `8.0–9.0×` CPU / `BF16 388–542 ms` `12.9–13.9×` CPU、中英 ASR `0.00% WER/CER`；24 kHz TTS `BF16 1.61×–1.72×` / `Q8_0 1.13×–1.37×` 实时、自回转 ASR `0.00% WER/CER`，E2E S2S 与全线 `1/2/4-core`/`1024 MiB` 投毒逐字节一致）
- [x] **离线 TTS / 语音克隆 / 音乐生成管线（PR #106，详见 P3）**：零改动接入 `0xShug0/audio.cpp v0.9.9` 并补齐 27/27 扩展音频算子与 4 核 `AudioConv1D`/`SnakeBeta1D`/`SET_ROWS` 原位更新，实硅闭环 `Kokoro-82M`（`8.99×`）、`Qwen3-TTS-12Hz-1.7B`（`9.11×`）、`IndexTTS-2.5`（`18.79×`，BigVGAN `114×`）与 `ACE-Step 1.5 Turbo`（`>45.1×`，DiT `65.4×`）
- [x] **Encoder-Decoder（Conformer / RoPE+QK-Norm Enc-Dec 与双向 T5 相对位置偏置，PR #107 + PR #112）**：
  - **PR #107**：纯拓扑新增 48L Macaron Conformer 编码器（`kernel=9` 深度可分离卷积 + `SSM_CONV` 核宽放宽至 `<= 64`）、精确 FP32 STFT-Mel 前端与 8L RoPE/QK-Norm 交叉注意力解码器，实硅闭环 **`Cohere Transcribe 2.0`**（`fallback=0`、中英 5s–30s 纯编码 **`129.9×–304.1×`**、端到端 Warm **`RTF 0.0195–0.0373`** / **`49.5×–96.5×`** vs 8c ARM CPU、相对 CPU **`WER/CER = 0.00%`**、`1/2/4-core` 与 `1024 MiB` 投毒逐字节一致）
  - **PR #112**：在 `bidir` 与 `sd` 路径补齐分头 2D T5 相对位置偏置（`GET_ROWS` 桶表查表加性注入），实硅闭环 **`UMT5-XXL Encoder`**（`15.8×` vs CPU，隔离精度 `PSNR 32.73–34.73 dB / Cos 0.9993–0.9994`）
- [ ] **Diffusion LLM（双向去噪语言模型，如 LLaDA / Dream 类）**：复用 P0.2 非因果双向注意力与掩码迭代采样路径，实现多步去噪 4 核静态命令复用
- [ ] **剩余长尾量化无损支持**：`MXFP4`（PR #91）与 `NVFP4`（PR #111）均已无损闭环；按需补齐 `Q2_0`、`Q2_K` 无损在线解包与重排（遵循零二次量化原则）

### P0 8 大模型类别当前覆盖进度表

| # | 模型大类 | 代表架构 / 能力 | 状态 | 备注 |
|---|---|---|---|---|
| 1 | Dense LLM | Llama 3.x / Qwen2.5 / Qwen3 (`0.6B/8B`) / MiniCPM5-1B·2B / Spark-X2.6-4B / Hy-MT2-7B / Gemma-4 (`E2B/E4B/12B/31B`) / Muse-Glimmer-1.5-30B | `[x]` | 全图融合 `fallback=0`，含 `B=1..8` 连续合批、Post-RoPE QK-Norm、0-ION PLE、逐头标量 `attn_gate`、NoPE/4-Norm、外部 KV MTP（`1.71×–1.85×`）、`1/2/4-core` 与双芯硬件 C2C `TP=2`（`1.86×`） |
| 2 | Sparse MoE & Hybrid SSM/GDN/Loop | Qwen3.5 / Qwen3.6-35B-A3B / Qwen4-35B-A3B / NemoChonk-95B / OpenAI gpt-oss-20b / Hy-MT3-30B-A3B / Inkling-2-Mini (Loop) / Gemma-4-26B-A4B / LFM2.5-24B-A2B / LFM3-1.7B / Aion-1.0-2.3B / Quark-150M / OLMoE / MiniCPM5-15B-A2.5B / LFM2 | `[x]` | 1-Launch `GDMA_gather` + 并行 Dense/MoE + `SWIGLU_OAI`/`attn_sinks`/`ADD_ID` + 并行 `ShortConv+SWA` 插值 & Value Residual + 原生 BF16 共享专家/`lm_head` + Loop 权重共享 & `attn_res` + 无损 `MXFP4`/`NVFP4` + GDN/`shortconv` + QSA/HC/PLE + `TPU+VPP` 双堆 |
| 3 | VLM 图像 / 视频 / OCR 多模态 | Qwen3.5-VL / Qwen3-VL (`4B/8B` 3×DeepStack) / PaddleOCR-VL-1.8 / MiniCPM-V-4.7 (`1B/35B`) / Gemma-4 (`E2B/E4B/26B-A4B/31B`) / MedGemma-2 (`E4B/26B-A4B`) / LFM3-VL-2B / Inkling-2-Mini Vision | `[x]` | 1-Template 动态分辨率 ViT + 抗锯齿双线性位置嵌入/双 Post-LN/`2×2 pixel_unshuffle` + 1-Launch Hybrid `CONV_2D_DW+GQA` 视觉塔 + 多分支分段 `VitStack` & 3×DeepStack（PR #99）+ 同网格 `B=4` 合批 + 非 RoPE ViT/Resampler |
| 4 | Embedding & Reranker | 因果型 Qwen3-Embedding (`0.6B/4B/8B`)/Reranker、WeMM-Omni；双向 BERT/BGE/BGE-Reranker-v2-M3/ModernBERT/Nomic/Jina/EmbeddingGemma | `[x]` | 因果、多模态与双向 Encoder/Reranker 均已实硅闭环（PR #32 + PR #52 + PR #177，`fallback=0`） |
| 5 | 音频 / ASR 多模态 / S2S & 声纹 | `Nemotron-3.5-ASR-Streaming-0.6B` (`audio.cpp` 百语 320ms 流式) + `LiquidAI LFM3-Audio-2B` (`lfm3a`/`lfm3a-gen`) + `Cohere Transcribe 2.0` (`cohere_asr_v2`) + `Parakeet-TDT-0.6B-v3` (`audio.cpp`) + `Qwen3-ASR-1.7B` (`qwen3a`) + `CAM++` (`chatterbox_spkenc`) + Gemma-4 Audio | `[x]` | PR #80 + PR #107 + PR #123 + PR #167 + PR #178 已合入并真机闭环（`Nemotron-3.5-ASR` 离线 `RTF 0.015–0.021` / `121×–193×`、320ms 流式稳态 `33.9–34.3 ms` `0% CER/WER`；`LFM3-Audio-2B` 16G 端侧 ASR `0% WER/CER` & 24kHz TTS `1.61×–1.72×` 实时；`Cohere Transcribe 2.0` `RTF 0.020–0.037`；`Parakeet-TDT` `16.4×–31.8×`；`Qwen3-ASR` `123×–138×`；`CAM++` `7.1×–50.4×`） |
| 6 | 离线 TTS / 克隆 / 音乐生成 | `Kokoro-82M` / `Qwen3-TTS-1.7B` / `IndexTTS-2.5` / `ZONOS3-Mini` / `ACE-Step 1.5 Turbo`（经 `0xShug0/audio.cpp`） | `[x]` | PR #106 + PR #123 零改动接入 `audio.cpp` + 27/27 扩展算子与 3D-state GDN / `MUL_MAT_ID` 直驱（`ZONOS3-Mini` `MUL_MAT_ID >990×`、端到端 `4.48×–5.84×`；BigVGAN `114×`、DiT `65.4×`） |
| 7 | Encoder-Decoder | `Cohere Transcribe 2.0` (48L Conformer + RoPE/QK-Norm) / `UMT5-XXL` (T5 相对位置偏置) / Whisper | `[x]` | PR #51 + PR #107 + PR #112 全线闭环，覆盖 Conformer/Transformer Enc-Dec 与双向 T5 相对位置偏置 |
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
- [x] **`FLUX.3 Image Klein`（联动 `Qwen3-VL-4B-Instruct`）与 `Wan2.2-TI2V-5B`（联动 `UMT5-XXL`，PR #112）**：纯拓扑补齐 T5 分头 2D 相对位置偏置、3D 逐帧 `AdaLN/GatedResidual` 与非对称因果 `CausalConv3D` + 3D `RMSNorm`，并在 `match_linear` 修复动态 `M=1` 残差误吸为静态 bias 的根因（`FLUX.3` `PSNR 8.23 → 39.18–39.98 dB`）；实硅达成 `FLUX.3` `512²` 全常驻 `25.52 s` / 峰值 ION 仅 **`3.65 GiB`**（支持参考图编辑 `46.03 s`）、`Qwen3-VL-4B` `pp512 1,764 t/s / tg128 37.44 t/s / B=8 234.14 t/s / ViT 11.4×`、`Wan2.2-TI2V-5B` 32GB 常驻 T2V 9 帧 `60.53 s`（ION `14.36 GiB`）/ I2V `83.31 s` / 16GB offload `13.26 GiB` / 端到端相对 CPU **`46.5×`**（`PSNR 31.45 dB, SSIM 0.9946`），详见 [`MODELS.md`](MODELS.md) 第 3.9、6.6–6.7 节
- [x] **`Lightricks LTX-2.5`（22B 同步音视频生成 T2VA / I2VA，PR #127）**：基于锁定版零改动 `stable-diffusion.cpp@96eeca1` 纯拓扑补齐单头 NeoX PE RoPE Pass 1a.5 提前匹配（防 `match_gated_residual` 误抢）、4D 手动 SDPA + 原生 `GGML_OP_ROPE` 融合、Pass 1b.5 逐头门控乘与标量/列广播、`ResidentBf16Pool` 连续 `CONT` 零拷贝别名严格 range 校验及超大 `K=188160` 线性层 padding 走 K-outer（全链路仿真 `42.38 → 8.79 s` `4.82×`、`cpu_fb -88.1%`、`res_dn -95.7%`）；配合 Q4_K 无损压缩 Gemma4-12B TE（`25 → 8.45 GiB`，4 组件共 `22.74 GiB`），实硅达成 32GB 等效 T2VA `512×288, 17f, 16 步` 冷启 **`151.36 s`**（22B DiT 稳态 `5.46 s/it`，峰值 ION `15.54 GiB`）、I2VA 首帧保真 **`PSNR 39.65 dB / Cos 0.99981`**、64GB 原厂 `NPU+VPP` 双堆零改分区 `sd-server` 全常驻新 Prompt 热启 **`104.43 s`**（`1.99×`）、对照 FP32 CPU Video **`PSNR 35.47 dB / Cos 0.99917`**（vs 8c ARM CPU `>53.5×`）、`1/2/4-core` 与 `1024 MiB` 投毒 SHA-256 逐字节一致，详见 [`MODELS.md`](MODELS.md) 第 6.8 节
- [x] **`Qwen-Image-Edit-2511`（20.4B 多图指令编辑 Diffusion，PR #166）**：基于锁定版零改动 `stable-diffusion.cpp@96eeca1`（`--model-args qwen_image_zero_cond_t=true`），纯拓扑实现 LMEM 原地双分支掩码调制 `AdaLN`/`GatedResidual`（`emit_ar_bcast_c_and_w`，消除全部 `[M,H]` DDR 写回与 CPU 回退）、互逆 `SCALE` 静态偏置吸收（解锁 476 处 `FusedLinearGatedRes`）及 NaN 投毒安全 `emit_ddr_zero_rect_4core` 非 16 对齐 BF16 线性/GLU 单启动零填充路径（全链路仿真 `timing_only 2.06×`、`1/2/4-core TIU 4.05×`）；实硅达成 32GB 等效 `--offload-to-cpu` 冷启 20.4B DiT 稳态 **`4.03–4.15 s/it`**（Peak ION `14,578 MB`、`cpu_fb 0.31%`）、64GB 常驻 `sd-server` 热启 `512²` 8 步 E2E **`33.08 s`**（DiT **`3.89–3.90 s/it`**、`vae_decode 798.6 ms`，冷/热 SHA-256 逐字节一致）、20 步 CFG=4 单图/双图融合编辑精准保真、vs 上游 CPU **`PSNR 37.73 dB / SSIM 0.9988 / Cos 0.99983`**、`1/2/4-core`（`3.03×–3.20×`）与 `1024 MiB` 投毒 SHA-256 逐字节一致，详见 [`MODELS.md`](MODELS.md) 第 6.9 节
- [ ] **已定位的 `sd_*` 多模态专项优化**：① 在 `src/backend/capabilities.cpp` 将 BF16 2D `unaligned_2d` 守卫 `(w->ne[0] % 16) == 0` 放宽至 `w->ne[0] >= 16`，令 `Qwen-Image-Edit-2511` 内置 `Qwen2.5-VL-7B` 32 层 ViT `mlp.down`（`BF16 [3420,1280]`）无缝进入 PR #166 已就绪的 `sd_ops` 零填充 NPU 路径（预计未缓存单图 TE 由 `~96 s` 降至 `< 2 s`）；② 排查并修复 `Gemma-4-12B-it` `gemma4uv` 在默认 `cv84x6-sd` 融合路径下的视觉嵌入异常（当前 `CV84X6_NO_SD_FUSION=1` 可 100% 正常绕过）；③ 按需补齐 `sd.cpp` 图像编辑内置 Qwen3-VL ViT 条件编码、`Inkling-2-Mini` `inkling2v` 视觉投影器深度融合，以及 Loop Transformer 专用多流 CB 解码缓存

---

## P3：`0xShug0/audio.cpp` 对接（离线 TTS / 零样本声纹克隆 / 多语种 ASR / 音乐生成）

- [x] **零改动上游动态发现与 3-ABI 共存（PR #106）**：锁定上游 `0xShug0/audio.cpp v0.9.9`（`-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON`，`--backend best` 自动发现 `CV84X6`），在 `CMakeLists.txt` 增加特征探测与条件兼容，实现 `audio.cpp`（ABI v2）、`llama.cpp`（ABI v3）与 `sd.cpp`（ABI v4）三 ABI 零回归共存
- [x] **27/27 音频扩展算子全补齐与热点 4 核融合（PR #106）**：在 `src/backend/audio_ops.{hpp,cpp}` 实现全量 27 个音频扩展算子及 `I8_S` 解包（`test_audio_ops_parity 41/41 PASS`），并将 `AudioConv1D`、`SnakeBeta1D`、`MUL_MAT_PACK4`、`Activation1D` 与 `SET_ROWS` 原位更新接入 4 核 NPU 融合；4 款代表模型实硅闭环（详见 [`MODELS.md`](MODELS.md) 第 7 章）：`Kokoro-82M` **`8.99×`**（`15.85 s`）、`Qwen3-TTS-1.7B` **`9.11×`**（`24.63 s`）、`IndexTTS-2.5` **`18.79×`**（BigVGAN **`114×`**、S2Mel DiT **`43.2×`**）、`ACE-Step 1.5 Turbo` **`>45.1×`**（10s 48kHz 立体声推理 `13.35 s`，DiT **`65.4×`**），全部 `1024 MiB` 投毒逐字节一致
- [x] **`Zyphra ZONOS3-Mini`（44.1 kHz TTS / 流式 / 克隆）与 `Parakeet-TDT-0.6B-v3`（25 欧语流式 ASR）（PR #123）**：新增 `src/backend/audio_npu_ops.{hpp,cpp}` 实现 1/2/4 核 `MUL_MAT_ID`（`moe_sliced` 直驱）、任意 `N` 维量化/浮点线性层 NPU 直驱、3D-state `GATED_DELTA_NET` 与按行 ION `GET_ROWS`（`test_audio_ops_parity 50/50 PASS`）；实硅达成 `ZONOS3-Mini` `MUL_MAT_ID >990×`、端到端 **`4.48×–5.84×`**（Whisper 6/6 回译一致）、`Parakeet-TDT-0.6B-v3` `joint.head 59.4×`、EN/FR/DE 端到端 **`16.36×–31.84×`**（31.5s `RTF 0.1546`、流式 `24.87×`、`WER 0.00%`），均通过 `1/2/4-core` 与 `1024 MiB` 投毒 SHA-256 逐字节一致验收（详见 [`MODELS.md`](MODELS.md) 第 7.5–7.6 节）
- [x] **`NVIDIA Nemotron-3.5-ASR-Streaming-0.6B`（121 语种含中文 320 ms 原生 Cache-Aware 流式 / 离线 ASR，PR #178）**：在锁定版零改动 `0xShug0/audio.cpp v0.9.9` 上扩展因果非对称 `Conv2dDwConfig`、矩形 `S_q × S_kv` 2D 掩码 `RelPosSelfAttnConfig` 与片上 `F32↔BF16` 流式 KV 前缀原语，新增纯拓扑 1-Launch `try_execute_audio_cache_aware_conformer`（`kTagStreamState` 零主机拷贝 ION 直连）、`try_execute_audio_rnnt_joint` 与 `try_execute_audio_rnnt_predictor_joint`（含 `gallocr` 别名视口输出消歧与缓冲区释放回收，`test_audio_ops_parity 56/56 PASS`）；实硅达成全线 `fallback=0`，7 组中/英/中英混说离线热态 **`RTF 0.0153–0.0207`**（E2E **`121.2×–192.9×`** / 编码 **`384.7×–967.5×`** vs 8c ARM CPU，RSS `336–337 MiB` 降 `3.5×`）、5 组 `320 ms` 真流式稳态块均 **`33.90–34.32 ms`**（`P95 36.21–37.63 ms`，稳态 **`RTF 0.106–0.107`**，全流程 **`37.2×–60.7×`**，`0.00%` CER/WER），通过 `1/2/4-core` 严格单调扩展、`1024 MiB` 投毒 5 路 SHA-256 逐字节一致及 `Parakeet-TDT-0.6B-v3` 零回归验收（详见 [`MODELS.md`](MODELS.md) 第 7.7 节）
- [~] **`ZONOS3-Small`（61B，39.0 GB Q4_0）静态可行性评估（PR #123 附记）**：确认上游 `audio.cpp main` 维持 ABI v2 且 0 新增 `ggml_op`，仅需 3 项约 0.5–1 人日轻量增量（`COL2IM_1D CHANNELS_LAST`、`SNAKE_1D` 轴 1 广播、`disk_experts` 局部缓存失效）；默认 64GB EVB 需扩大 ION 至 `>=44 GiB` 或启用 `disk_experts`，待业务拍板后按独立子卡升版接入

---

## P4：非 GGML 生态桥接（`onnxruntime-ggml` — 兼容适配与实硅效率评估）

- [x] **GGML Backend API v2 兼容与零侵入动态桥接（PR #83）**：在 `libggml-cv84x6.so` 补齐 `ggml v0.22.0`（API v2）守卫（与 API v3/v4 零回归共存）、通用 `GGML_OP_ACC` / `GGML_UNARY_OP_ELU` 及 `SegmentPlanner` RAW 延迟冒险与 `GGML_PREC_F32` 精度护栏；配合 `onnxruntime-ggml v0.2.0`（`onnxruntime v1.29.0`）最小化共享 `ggml` 桥接补丁实现原生 4 核 CV84X6 发现与调度
- [x] **实硅算子矩阵与定量效率评估（详见 [`MODELS.md`](MODELS.md) 第 8 章）**：
  - `tests/test_ops.py` **121/121（100%）通过**（90.4% 节点调度至 CV84X6 NPU）；
  - **中大计算密度 Encoder 模型收益显著**：`bge-small-en-v1.5.onnx`（12L BERT, `S=128`）热态 **`93.87 ms`**（vs ORT CPU 4T **`2.17×`** / vs ggml CPU **`3.90×`**，`Cos=0.999909`，`splits=1`，`CV84X6 100%`，`1024 MiB` 投毒逐比特一致）；
  - **流式单步 `seq=1` 小张量模型验证了预期边界**：`pocket-tts-english-fp32.onnx`（2064 nodes）已达成 `CV84X6 100%`、`splits=1` 与 84/84 张量投毒逐比特一致，但热态延迟 `264.09 ms` 为 ORT CPU（`118.24 ms`）的 `0.45×`（profiling 定位主因：非权重动态注意力 `MUL_MAT` 752 ms + 跨步 `CONT` 549 ms 主机回退）；`silero_vad.onnx`（含 `If` 控制流）`Cos=1.000000`。后续仅按需针对高频动态注意力做专项 NPU 融合。
