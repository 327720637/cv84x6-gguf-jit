# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎与 **`llama.cpp` 零侵入外置动态后端插件（`libggml-cv84x6.so`）** 实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件、不修改上游 `llama.cpp` 源码**，在板端直接读取原生 `.gguf` 与多模态 `mmproj-BF16.gguf`，现场生成 `1/2/4` 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1 + 树外 `llama.cpp` 动态插件）

- **零改动对接上游 `ggml-org/llama.cpp v1.2.0`**：通过上游原生 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so` 机制动态加载 GGML Backend API v3 插件，原生 `llama-cli` / `llama-bench` / `llama-batched-bench` / `llama-perplexity` / `llama-mtmd-cli` / `llama-server -np 8 -cb` **0 行源码改动**直跑 CV84X6 NPU。
- **`1/2/4-Core` 运行时核宽与 `CV84X6_CORE_LIST` 物理绑核共存（PR #21）**：同一份 `.gguf` 无需离线编译多套 BModel，启动时通过 `CV84X6_CORE_LIST`（如 `3`、`0,1`、`2,3`、`0,1,2,3`，未设默认 4 核；非法值 `rc=1` 强报错绝不静默降级 CPU）现场 JIT 切换 `1/2/4` 核并经 `bm_set_core_affinity(start, count)` + `bm_thread_sync_from_core(start)` 物理绑核；1 核零全局 `MsgSync`，2 核按 `core_start` 分配专属高段 `MsgSync` 槽位（`[0,1]->[192..215]`、`[1,2]->[168..187]`、`[2,3]->[136..155]`），彻底规避 SophonSDK 2.4 固件 `set_tpu_groupset_info` `[2,3]` `base_msg_id=0` 冲突，实现与 `tpu-mlir` BModel 同板满载零死锁、零算力干扰共存。
- **全链路零拷贝 Host Buffer + Cached `mmap` ION + 全栈 NEON BF16 采样（PR #15 / #18）**：启用 `supports_buft(host)` 零拷贝输入（`set_compute_total` `23–27 MB → 0 B`）、4 线程融合直出 BF16 `GET_ROWS`、Cached ARM64 `mmap` ION（带 `copy_from`/`zero_range` DMA 缓存一致性守卫）、预计算 `RopeFreqTable` + 4B 增量因果 Mask、全栈任意顺序单行 NEON BF16 随机/贪心采样（`TopK/TopP/MinP/Temp/Dist`）+ 多行并行 `B=1..8` 贪心 `argmax`、以及 1-Template PatchTable ViT，使零改动 `llama.cpp` 在单流与高并发下全面超越独立引擎与 `tpu-mlir v0.6.76`。
- **高权重复用跨架构连续合批（Continuous Batching，`B = 1..8`，PR #13 / #18）**：
  - 16 个严格互斥的每流 KV 读写硬件 Tag（读 `{5,6,7,8,11,13,17,18}`、写 `{22..29}`）+ 保 Tag `PatchTable`（`kKeepExistingTag`）；
  - **小批量 `M <= 16` 转置 `sMM2` 满载 64 NPU Lanes**（覆盖 `dq2_matmul`、`dq2_multi_matmul`（含融合 F32 QKV Bias）、`dq2_fused_swiglu` 64-lane 转置 SwiGLU 与 `bf16_matmul` + `make_wc_ts_2d`），单次权重读取服务全批 `M = B` 激活；
  - **GDN Core 3-Slot 环形缓冲 + BF16 持久 DDR 态（LMEM 全程纯 FP32 递推，`CV84X6_GDN_FP32_STATE=1` 可一键回切）** + 多流 FA 预载 RoPE 双缓冲全重叠与 FP32 `sMM2` 一致化，全图覆盖多流 Decode、等长多流 Prefill（原生兼容默认 `llama-perplexity` `n_seq=4`）、Unified-KV（`kv_rows`）、任意混合 Prefill+Decode 与 `llama-server --cache-ram` 透明状态同步。
- **通用 Sparse MoE 1-Launch `GDMA_gather` + 2B 对称 Scale 无损压缩 + 连续合批（PR #17 / #23 / #29）**：纯拓扑匹配 `GGML_OP_MUL_MAT_ID`（支持独立/合并 `gate_up_exps`、Softmax/Sigmoid/SoftmaxWeight 门控、门控/非门控 Shared Expert 与全宽 QK-Norm）；专家主序 N 维分片布局（`plan_moe_sliced_weight_layout`）兼容 `1/2/4-core`；**Decode 端实现片上迭代 Top-K（24-bit IEEE FP32 `sSFU Rsqrt^2+2×NR`，1 ULP 精度）+ 硬件 `GDMA_gather`（`cmd_type=0x7`）全网单次 `MULTI_FULLNET` 发射**（将 41 次 Host-Route 往返压缩至 **1 次**，`launch_ovh` `9.35 ms → 0.23 ms`），结合 **2B 对称 Scale 无损压缩**（`Q4_0`/`Q8_0` 在 DDR 仅存 2B `scale_bf16`，LMEM 内 3×`sAR` 无损还原常量 `zp`），使 `Qwen3.6-35B-A3B pure-W4-Q4_0` 单流 Decode 飙升至 **`47.48 t/s`（反超 `tpu-mlir v0.6.76` `+24.9%`）**、`OLMoE-1B-7B` 飙升至 **`113.78 t/s`（`+54.4%`）**；Prefill 与 CB `B=1..8` 保持零拷贝 mapped ION + Wave-Split + 64-lane Scatter-Reduce 与 16 无冲突 KV Tag。
- **纯拓扑 DAG 图级 CMD 融合 + `O(1)` 缓存（零模型名硬编码）**：`src/ggml_graph_plan.cpp` 纯按 GGML 算子拓扑、数据流边与 `op_params` 识别通用 Transformer、混合 GDN、Sparse MoE 与 24-block ViT 子图；结合 32 槽加固探针 `cgraph` 结构指纹缓存、16 槽 Plan LRU 与 Lazy `lm_head`，稳定 **`fallback=0`**。
- **零改动原生 MTP 投机解码（`--spec-type draft-mtp`）+ GDN `rs_replay` 片上无损回滚（PR #25）**：通过 `ggml_backend_event` + 设备常驻 `h_nextn_dev`、纯 DAG `match_mtp_graph`（兼容 `-md` 外挂与内嵌 MTP、融合 `GET_ROWS`、可选 `d2t` 词表裁剪与 `top_k` 尾）实现单次 launch 4 核 NPU `graph_mtp`（`12.1 ms / step`）与 `K+1` 批量 Verify（`fallback=0`）；全部 48 层 GDN 状态在 LMEM 内完成读先于写 `rs_replay` 回滚（仅 `~1.40–1.58 ms / replay token`），实现 `draft-max = 1..4` **100.0% 逐 token 无损等价（`3,072/3,072`）**与最高 **`2.13×`** 净加速；同步支持 `Q3_K`/`IQ3_S`/`IQ4_NL`/`IQ4_XS` 零二次量化重排及 ViT `head_dim=72`（`D % 8 == 0`）split-half EU 对齐 2D NEOX RoPE。
- **零改动 `Qwen4` 通用原语族：Hyper-Connections + QSA 压缩索引 + PLE Engram（Stage 5 / PR #27）**：纯 GGML 拓扑匹配（0 模型名硬编码，兼容 `1/2/4-core`）：① Hyper-Connections（`HcInit`/`HcMix` 支持 `Q5_K`/`Q6_K` 分平面切片 + `HcCombine` 跨层融合 `grouped_rmsnorm`）；② QSA Compressed Indexer（增量 `O(1)` `kpool_packed_ion` + 缓存 `qsa_post_cmds` + `<=4096` 单次发射折叠）；③ PLE Engram（`10.73 GiB` `IQ4_NL` `per_layer_token_embd` 常驻 Host/mmap 零分配稀疏查表，**0 B NPU ION**，1/2/4-core NPU 执行 Grouped RMSNorm + Signed-Sqrt-Sigmoid 门控 + 扩张因果 Conv1d + SiLU），支持官方 `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`（`32.76 GiB`）零编译开箱直跑，`fallback=0`。
- **跨架构静态命令复用、注意力/MoE 调度、ViT 同网格合批与并发正确性加固（PR #31）**：将 `cv84x6-llm-server` / `tpu-mlir` 中可迁移的静态分档、共享系数、按依赖栅栏提交、专家输入直取与多流 GQA 分核迁移至零改动外置后端（新增 `static_program.hpp`、`layer_bindings.hpp`、`moe_program.hpp`、`attention_plan.hpp`、`qsa_pool.hpp`、`sampling_prefix.hpp` 等模块化头文件），同时修复了 `Qwen4` 2B Scale 路径、MoE 末片 scatter 覆写、Unified KV 空洞回收与混合到达切分、MTP 草稿隐藏行覆写、以及短池化随槽数变化等 6 项核心正确性问题；同板 11 种配置 55 对测点 TTFT 中位加速 **`2.32×`**、解码中位加速 **`1.14×`**，同网格 ViT 支持 **`B=4`**（每图提速 **`1.16×–1.29×`**、峰值 RSS 减半），Unified KV `Qwen3-Embedding` B=8 达 **`248.4 vec/s`**（反超 `v0.6.76` 目录 `226.6 vec/s`）；详见 [docs/cross-architecture-performance.md](docs/cross-architecture-performance.md) 与 [docs/lossless-performance.md](docs/lossless-performance.md)。
- **4 核 NPU Embedding / Reranking 池化与原生 BF16 LLM / F16 ViT（PR #32）**：支持无 `lm_head` 的 `LAST`/`CLS`/`MEAN`/`RANK` 池化模型（`output_norm` 截止直出 F32 供尾节点池化/重排，0 图回退）、原生 `GGML_TYPE_BF16` 线性权重零额外 ION 绑定及 `GGML_TYPE_F16` ViT 权重按需转 BF16 缓存，开箱跑通 `Qwen3-Embedding-0.6B`（`cos_mean=0.999586`）、`Qwen3-Reranker-0.6B`（BF16 `Pearson=0.999990 / Spearman=1.0`）与 `WeMM-Embedding-Omni-0.9B`（文本 `cos_mean=0.999854` + 4 核 `FUSED ViT`）。
- **零二次量化直通 + 通用 4 核 NPU 内核**：自定义 `CV84X6` ION 权重 buffer 8 核并行无损重排，原生直通 `Q3_K`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q4_1`/`BF16`/`F32`；全批量（`M=1..512+`）统一 16-Lane RMSNorm、层间 `ResidualAdd2 + InputRMSNorm` 融合、64 位 `_u64` ION API。
- **依赖极简**：`cv84x6_gguf_run` 仅链 `libbmlib.so.0`；`libggml-cv84x6.so` 仅链 `libggml-base.so.1` + `libbmlib.so.0` + 系统标准库（0 `libbmrt.so`，0 `tpu-mlir`，0 `libgomp.so`）。

## EVB（64GB CV84X6）真机实测结果

### 0. 全架构静态命令复用、注意力/MoE 调度与 ViT B=4 同板 A/B（PR #31 合流 `4173660`）

64GB EVB（`10.42.0.63`）在 `CV84X6_POISON_ION_MIB=1024` 投毒门禁下覆盖 11 种文本配置 × 5 档上下文（`64..8192`，55/55 全词表 FP32 哈希逐位一致），相对基线 `16c5e43`（`Qwen4` 相对已修复投毒基线 `7cfd48c`），**TTFT 中位提速 `2.32×`、Decode 中位提速 `1.14×`**；全部 11 配置经 Colab T4 CUDA 同源对照（PPL 相对差最大 `0.73%`，Top-1 `675/704`），`llama-server -np 8 -cb` 含延迟到达与混合批次 `415/415` 零串扰，MTP 重复回放 `4,096/4,096` 精确一致：

| 模型配置（4-core，1 GiB 投毒） | 2K TTFT (s，旧 → 新) | **8K TTFT (s，旧 → 新)** | 2K TG32 (t/s，旧 → 新) | **8K TG32 (t/s，旧 → 新)** | 独立热测 `PP2K` / `TG96` | 相对 `v0.6.76` 目录 8K TG |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B` (`Q4_K_M`)** | `2.38 → 1.05` | **`14.98 → 4.40`** (`3.40×`) | `29.69 → 30.22` | **`26.86 → 29.90`** | `2,064.1` / `34.80` | `0.98×` |
| **`Qwen3.5-9B` (`Q4_K_M`)** | `2.89 → 1.66` | **`17.47 → 6.74`** (`2.59×`) | `17.66 → 17.96` | **`16.96 → 17.65`** | `1,303.7` / `19.38` | `0.97×` |
| **`Qwen3.6-35B-A3B` (`pure-W4`)** | `4.70 → 2.12` | **`26.71 → 7.24`** (`3.69×`) | `35.97 → 42.47` | **`33.42 → 39.96`** | `1,729.5` / **`50.77`** | **`1.07×`** |
| **`Qwen3.6-35B-A3B` (`UD-S / UD-M`)** | `5.25 → 2.49` / `5.33 → 1.88` | **`24.83 → 7.70`** / **`25.15 → 7.94`** | `27.87 → 32.39` / `27.55 → 31.76` | **`26.67 → 28.82`** / **`25.83 → 30.19`** | `1,672.5` / `1,607.8` | `0.77× / 0.81×` |
| **`MiniCPM-V-4.7` 文本 (`Q4_K_M`)** | `4.85 → 2.29` | **`26.03 → 7.69`** (`3.38×`) | `30.86 → 36.87` | **`29.42 → 34.35`** | `1,671.9` / **`42.72`** | **`1.56×`** (`2K 1.62×`) |
| **`Qwen3.8-27B` (`UD-Q4_K_M`)** | `24.17 → 5.14` | **`123.66 → 20.77`** (**`5.95×`**) | `5.30 → 5.71` | **`5.12 → 5.55`**（MTP-6 代码 **`14.10`**） | `423.5` / `5.93` | `0.79×`（MTP-6 超目录 MTP-2） |
| **`Qwen4-35B-A3B` (`UD-Q4_K_M`)** | `5.76 → 4.61` | **`19.95 → 13.65`** (`1.46×`) | `16.07 → 21.27` | **`16.41 → 21.40`** (`+30.4%`) | 8K 48 图提交 `10,056 → 5,179` | `0.76×`（修复 PR #29 NaN 回归） |
| **`Qwen2.5-3B` / `Llama-3.2-3B`** | `3.10 → 0.96` / `2.25 → 0.89` | **`22.94 → 4.65`** / **`20.92 → 4.74`** | `38.09 → 40.38` / `39.23 → 40.08` | **`33.67 → 35.82`** / **`29.81 → 31.99`** | `2,211.7` / `2,269.1` | 跨架构普适验证 |
| **`OLMoE-1B-7B` (`Q4_K_M`)** | `2.10 → 0.74` | **`18.75 → 3.30`** (`5.69×`) | `64.58 → 78.05` | **`34.23 → 45.09`** | `3,465.5` / **`117.24`** | 跨架构普适验证 |

- **多模态 ViT 同网格合批（`B=4`）与流式加载**：5 款投影器（`Qwen3.5-4B/9B`、`Qwen3.6`、`Qwen3.8`、`WeMM 0.9B`）在 `224²/256²/384²` 下 `B=4` 与单图参考逐元素一致（`190,796,800` BF16 零差异），`224²` 每图吞吐提速 **`1.16×–1.29×`**，流式直写 ION 使加载峰值 RSS 下降 **`~50%`**（如 `Qwen3.5-9B 1,758 → 887 MiB`）。
- **Embedding Unified KV 吞吐突破与 WEMM 池化等价**：`Qwen3-Embedding-0.6B Q8_0`（32 tok, `B=8`）启用统一 KV 后热测由 `87.49 ms` 降至 **`32.20 ms`（`248.4 vec/s`，反超 `v0.6.76` 目录 `226.6 vec/s`）**；修复 `WeMM-0.9B` 短输入多槽位池化偏差后 `309/309` 向量与 `B=1` 逐位一致。
- **物理带宽边界与 `gs=32→128` 实证**：CV84X6 理论峰宽 `136.53 GB/s` 下，无损单步串行解码若追 `1.5× bmodel`，`Qwen3.5-4B/9B`、`Qwen3.6 UD-S/M`、`Qwen3.8-27B` 所需带宽分别达峰宽的 `105.6% / 115.5% / 112–114% / 151.0%`；扫描 1,838 个满足形状条件的真实 `Q4_0/Q8_0` 矩阵，`0` 个可整张无损四合一折叠 scale，故保留原分组确保零精度损失。完整消融、微秒分解与审计见 [docs/cross-architecture-performance.md](docs/cross-architecture-performance.md)。

### 1. 零改动 `llama.cpp v1.2.0` 1-Launch `GDMA_gather` MoE Decode + 2B 对称 Scale 无损压缩——单流全面反超 `tpu-mlir v0.6.76`（PR #29 合流 `a6e04c6`）

64GB CV84X6（`10155`）实测将全部 `N` 层（`Attn/GDN + Router + 片上精确迭代 Top-K + GDMA_gather ZeroBubble MoE + SharedExp`）与 `lm_head` 融合为 **1 次 `MULTI_FULLNET` 发射**（`41 → 1` 次，`launch_ovh 9.35 ms → 0.23 ms`），叠加 `Q4_0`/`Q8_0` 2B 对称 Scale 无损 DDR 压缩（全程 `fallback=0`，`1,024 MiB` 投毒逐位一致）：

| 模型 / 量化（4-core，除注明外） | 优化前 `tg128` (`HOST_ROUTE=1`) | +2B Scale 仅开 | +1-Launch `GDMA_gather` 仅开 | **默认双开 `tg128`**（提升） | 纯 1-Launch NPU | `pp512` / `CB B=8 S_total` | 精度 PPL (`Clean == 1GiB Poison`) & 对比 `tpu-mlir` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.6-35B-A3B pure-W4-Q4_0`** | `29.06 t/s` (`34.41 ms`) | `30.41` (`+4.6%`) | `44.50` (`+53.1%`) | **`47.48 t/s`** (`21.06 ms`, **`+63.4%`**) | **`18.72 ms`** (`53.4 t/s`) | `1,138.1` / **`204.30 t/s`** | **单流反超 `tpu-mlir v0.6.76` (`38.0 t/s`) `+24.9%` (`+9.48 t/s`)** |
| **`Qwen3.6-35B-A3B UD-Q4_K_S`** | `24.24 t/s` (`41.25 ms`) | — | — | **`34.90 t/s`** (`28.65 ms`, **`+44.0%`**) | **`26.26 ms`** (`38.1 t/s`) | `1,082.1` / **`190.69 t/s`** | PPL **`7.9862 == 7.9862`**（零退化，含高精度 Q5/Q6/Q8 层） |
| **`Qwen3.6-35B-A3B UD-Q4_K_M`** | `24.00 t/s` (`41.67 ms`) | `24.41` (`+1.7%`) | `33.31` (`+38.8%`) | **`34.07 t/s`** (`29.35 ms`, **`+42.0%`**) | **`26.87 ms`** (`37.2 t/s`) | `1,043.4` / **`186.24 t/s`** | PPL **`8.0200 == 8.0200`**（零退化） |
| **`OLMoE-1B-7B Q4_K_M`**（4/2/1-core） | `73.69 t/s` (`17/tok`) | — | — | **`113.78`** (`+54.4%`) / **`83.88`** / **`52.62 t/s`** | `1.00 launch/tok` | `2,883.5` / `685.28 t/s` | PPL **`10.6250 == 10.6250`**，8 路 CB **`8/8 EXACT_MATCH`** |

- **微秒瀑布（`pure-W4-Q4_0` `M=1` 1-Launch `18.72 ms`）**：`attn+gdn 9.17 ms` | `router+topk 0.42 ms` (`10.6 µs × 40`) | `moe_gather_routed 5.72 ms` (`142.9 µs × 40`) | `shexp 0.75 ms` | `lm_head 2.43 ms` | `launch_ovh 0.23 ms × 1`；同套 1-Launch `GDMA_gather` 零改动覆盖 `MiniCPM-V-4.7-35B-A3B` 达 **`tg128 40.40 t/s`（反超 `v0.6.76` `37.08` `+9.0%`、`pp512 1,084.7 t/s`、`cap70 64/70`）**；Dense `Qwen3.5-9B` 达 **`tg128 19.31 t/s` / `CB B=8 125.25 t/s` / `Top-1 32/32`（KL 低 `4.08×`）**、`Qwen3.5-4B` 同板零回归（`pp512 2,067.9 / tg128 34.46 t/s`）。
- **Embedding & Reranking 4 核 NPU 实测（PR #32 合流 `9db26e5`，`fallback=0`）**：`Qwen3-Embedding-0.6B (Q8_0)` `32/512/2048 tok = 18.1 / 92.3 / 511.4 ms`、`b=8 36.25 items/s`（`cos_mean=0.999586`）；`Qwen3-Reranker-0.6B` `Q8_0 47.00 pairs/s` / `BF16 36.71 pairs/s`（`rank_eq=4/4, Spearman=1.0, Pearson=0.999990`）；`WeMM-Embedding-Omni-0.9B` `32/512/2048 = 26.4 / 112.5 / 482.0 ms`、`cos_mean=0.999854`（含 4 核 `FUSED ViT`）。

### 2. 零改动 `llama.cpp v1.2.0` `Qwen4-35B-A3B` 通用原语（Hyper-Connections / QSA / PLE Engram）全栈实测（Stage 5 / PR #27 合流 `97a1a87`）

64GB CV84X6（`10155`）零改动直跑官方 `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` 双分片（`22.04 + 10.73 = 32.76 GiB`，`56.38 B` 总参数；`per_layer_token_embd` `10.73 GiB IQ4_NL` **0 B NPU ION**），全程 **`fallback=0`**：

| 指标 | `cv84x6-gguf-jit` (`UD-Q4_K_M`) | `cv84x6-gguf-jit` (`local-Q4_K_M`) | `tpu-mlir v0.6.76` |
|---|---:|---:|---:|
| **冷 / 热加载 & NPU ION** | `73.6 s / 28.4 s` · **`24.39 / 24.47 GiB`** | — | `19.50 / 22.25 GiB` |
| **PLE NPU ION / Host `VmRSS`** | **`0 B` NPU ION** · `627 MiB` 静态 / `1.21 GiB` 峰值 | — | — |
| **`pp64 / pp256 / pp512`** | `315.6 / 637.4 /` **`803.1 t/s`**（**`+10.1%`** 超 `v0.6.76`） | `351.3 / 671.1 /` **`817.2 t/s`** | `— / — / 729.4` |
| **`pp1024 / pp2048`** | `668.4 / 444.4 t/s` | `677.9 / —` | `— / 1,120.0` |
| **`tg128`（短上下文）** | **`18.96 ± 0.49 t/s`**（40 层 `attn/hc/shexp` 均 `Q8_0`） | **`23.93 t/s`** (`tg64 24.57`) | `33.15` |
| **QSA `tg64 @ d2048 / 4096 / 8192`** | **`13.60 / 12.54 / 11.24 t/s`** | **`17.18 / 14.99 / 12.76 t/s`** | `27.56 / 27.88 / 28.04` |
| **PPL（`ppl_corpus.txt`, 4 chunks）** | **`6.9164`**（优 CPU `7.0138` 与官方 BF16 `7.0537`） | **`7.3048`** (vs CPU `7.2962`, `+0.118%`) | — |
| **1,024 MiB 投毒 & `-np 4` CB** | **`POISON_BIT_EXACT=PASS`** · 4 路并发独立连贯回答 | Greedy `32/32` 逐 token 一致 | — |

### 3. 零改动 `llama.cpp v1.2.0` 原生 MTP 投机解码与 `Qwen3.8-27B` 全栈实测（PR #25 合流 `717137a`）

64GB CV84X6（`10160`）零改动运行上游 `llama.cpp v1.2.0` + `libggml-cv84x6.so` 直跑 `Qwen3.8-27B-UD-Q4_K_M`（`15.43 GiB`，64 层 = 48×GDN + 16×FA，含 `Q3_K`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`），全程 **`fallback=0`**：

- **无 MTP 基线全栈验证**：冷加载 `41.99 s`、NPU ION **`18,711 MB / 30,720 MB`**；`llama-bench` `pp64/256/512/1024/2048 = 262.0 / 409.0 / 412.6 / 408.2 / 403.1 t/s`、**`tg128 = 5.91 t/s`**；`llama-batched-bench` `B=1/2/4/8 = 5.82 / 11.39 / 21.71 / 40.19 t/s (6.91×)`；PPL **`6.4060`**（vs Host CPU FP32 `6.4612`，`Δ = -0.85%`）；`1,024 MiB` NaN 投毒 **`64/64 BIT_IDENTICAL`**；4 路 `-np 4 -cb` **`4/4 EXACT_MATCH`**（`16.37 t/s`）；27 层 BF16 `mmproj`（`head_dim=72`）ViT 4 核全融合 `2,667.74 ms`（`vit_fused=1, fallback=0`）。
- **原生 MTP 投机解码（`--spec-type draft-mtp -md mtp-Qwen3.8-27B-Q4_0.gguf`，`--ctx-checkpoints 0`，`temp=0, top_k=1, n_predict=256`）**：

| `draft-max (K)` | NPU ION (MB/30720) | `code` t/s (acc / 加速比) | `math` t/s (acc / 加速比) | `cn_en_qa` t/s (acc / 加速比) | 无损一致性 (`256×3`) | MTP Draft (`M=1`) NPU / Total | Verify (`K+1`) NPU (`nrep0`→`max`) |
|---:|---:|---:|---:|---:|---|---:|---:|
| **0（基线）** | `18,711` | `5.79` (`1.00×`) | `5.87` (`1.00×`) | `5.87` (`1.00×`) | BASELINE | — | `166.27 ms` (`M=1`) |
| **1** | `20,361` | `7.02` (`82.7%`, `1.21×`) | `8.34` (`91.7%`, `1.42×`) | `8.11` (`86.8%`, `1.38×`) | **3/3 EXACT (768/768)** | `12.08 / 13.15 ms` | `171.12 → 174.17 ms` |
| **2** | `20,364` | **`8.15`** (`75.7%`, **`1.41×`**) | `10.25` (`83.2%`, `1.75×`) | `10.41` (`78.8%`, `1.77×`) | **3/3 EXACT (768/768)** | `12.11 / 12.90 ms` | `174.21 → 178.43 ms` |
| **3** | `20,367` | `7.79` (`62.9%`, `1.35×`) | `12.15` (`77.7%`, `2.07×`) | `11.03` (`69.4%`, `1.88×`) | **3/3 EXACT (768/768)** | `12.07 / 12.83 ms` | `177.16 → 182.66 ms` |
| **4** | `20,371` | `7.68` (`54.7%`, `1.33×`) | **`12.50`** (`69.8%`, **`2.13×`**) | **`11.57`** (`61.8%`, **`1.97×`**) | **3/3 EXACT (768/768)** | `12.10 / 12.80 ms` | `179.83 → 186.79 ms` |

- **关键指标**：12/12 组（`3,072/3,072` tokens）**100.0% 逐 token 精确等价**；48 层 GDN `rs_replay` 回滚开销仅 **`~1.40–1.58 ms / replay token`**（约 `30 µs / layer / token`）；随机采样（`temp=0.7, top_k=40, top_p=0.9`）达 `9.07 t/s`，`/v1/chat/completions` 多轮 `stream=true` 稳定；`Qwen3.5-4B` 同板回归 `pp512 2,069.3 t/s / tg128 34.43 t/s / CB B=8 204.66 t/s` 零退化。

### 4. `1/2/4-Core` 动态物理绑核与 `tpu-mlir` BModel 同板满载共存压测（PR #21）

同一份 GGUF 零转换直切 `4/2/1` 核在 64GB EVB（`10.42.0.63`）实测全过程 **`fallback=0`**，默认 4 核相对 `main@33953e7` 零回归，`2-core` 仅用一半算力即可达到 4 核 Decode 吞吐的 **`79.7%`（`Qwen3.5-4B`）/ `92.1%`（`OLMoE`）**，且 1,024 MiB NaN 投毒逐位一致：

| 模型（同一份 GGUF） | 核心配置 | `pp512` (t/s) | `tg128` (t/s) | CB `B=4 / B=8` (t/s) | `ppl_corpus.txt` PPL (`-c 512 -b 512`) | ViT (`384²`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B-Q4_K_M`** | 4-core (unset) / **2-core (`2,3`)** / **1-core (`3`)** | `2,043.4` / **`1,255.0`** / **`672.2`** | `34.80` / **`27.74`** / **`15.61`** | `116.3/203.3` / **`94.9/160.0`** / **`54.8/94.6`** | `13.1260` / **`13.1488`** / **`13.1371`** | `136` / **`161`** / **`235 ms`** |
| **`Llama-3.2-3B-Q4_K_M`** | 4-core / **2-core (`2,3`)** / **1-core (`3`)** | `2,776.8` / **`1,704.7`** / **`929.1`** | `47.75` / **`38.49`** / **`22.17`** | — | `25.9666` / **`25.9666`** / **`25.9584`** | — |
| **`OLMoE-1B-7B-Q4_K_M`** | 4-core / **2-core (`2,3`)** / **1-core (`3`)** | `2,022.4` / **`1,516.1`** / **`1,000.5`** | `67.83` / **`62.45`** / **`44.18`** | — | `10.6270` / **`10.6270`** / **`10.6270`** | — |

**双进程 65 秒持续满载共存压测（EVB `10.42.0.63`，全量 FNV-1a 64-bit 输出校验 + 贪心逐 token 校验 + `mbox_info` 硬件计数）**：

| 共存场景 | 进程 1（`tpu-mlir` BModel / JIT） | 进程 2（`llama.cpp` `Qwen3.5-4B`） | 进程 1 吞吐 | 进程 1 延迟 P50 / P99 / **Max** (ms) | 进程 2 `pp512` / `tg128` (t/s) | 精度防串扰与硬件计数 |
|---|---|---|---:|---|---|---|
| **Solo CV** | `ppyoloe_m_int8_1core_b4` `[0]` | — | `130.93 img/s` (`100%`) | `26.69 / 26.97 / 27.14` | — | 25/25 0 mismatch, `fails=0` |
| **场景 C（对照：4 核分时）** | `ppyoloe` `[0]` (1,434 iters) | `UNSET` (4-core) | `88.14 img/s` (`67.3%`) | `41.79 / 55.39 /` **`255.99`** | `1,787–1,791` / **`19.18–19.26`** | CV 72/72, LLM 2/2 exact, `fails=0` |
| **场景 A1（物理绑核隔离）** | `ppyoloe` `[0]` (1,893 iters) | **`CV84X6_CORE_LIST=2,3`** | **`116.35 img/s`** (`88.9%`, **`+32.0%`**) | `28.26 /` **`35.80`** (`-35.4%`) / **`38.64`** (**`6.6×` 收敛**) | `1,203–1,215` / **`24.89–24.92`** (**`+29.4%`**) | CV 95/95, LLM 3/3 exact, `fails=0` |
| **场景 A2（物理绑核隔离）** | `ppyoloe` `[0]` (1,938 iters) | **`CV84X6_CORE_LIST=3`** | **`119.13 img/s`** (`91.0%`, **`+35.2%`**) | `31.08 /` **`32.20`** / **`32.68`** | `661.2–661.5` / `14.87–15.10` | CV 97/97, LLM 2/2 exact, `fails=0` |
| **场景 B（双 2 核 `MsgSync`）** | `qwen3.5-9b-2core` `[0,1]` (1,966 iters) | **`CV84X6_CORE_LIST=2,3`** | **`30.23 iter/s`** (`75.0%` of `40.28`) | `27.16 / 37.85 / 45.17` | `704.8–1,240.7` / `17.20–20.64` | BModel **984/984** 0 mismatch, LLM 3/3 exact, `fails=0` |
| **双 2 核 GGUF-JIT 并行** | `Qwen3.5-4B` `CV84X6_CORE_LIST=0,1` | `Qwen3.5-4B` `CV84X6_CORE_LIST=2,3` | 聚合 `pp512` **`2,261.6`** / `tg128` **`34.22`** | — | `[0,1]` `1,131.0/17.12`；`[2,3]` `1,130.6/17.10` | 对称偏差 `<0.05%`, `fails=0` |

### 5. 零改动 `llama.cpp v1.2.0` Sparse MoE 深度优化与连续合批——Prefill 与 CB `B=8` 全面反超 `tpu-mlir v0.6.76`（Stage 4 / PR #23 合流 `8445fc1`）

同一套零改动 `llama.cpp v1.2.0` + `libggml-cv84x6.so` 在 64GB CV84X6（`10155`）免离线编译开箱直跑，支持 `4/2/1`-core 核宽与 `B=1..8` 连续合批（`fallback=0`）：

| 模型（核配置） | `pp64 / pp256 / pp512` | `pp1024 / pp2048` | **`tg128`**（相对 PR #17） | **`CB B=1/2/4/8 S_TG`**（`B=8 S_total`） | NPU PPL + 1,024 MiB 投毒 | 对比 `tpu-mlir v0.6.76` |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3.6-35B-A3B-UD-Q4_K_M`** (`20.60 GiB`, 4-core) | `394.3 / 825.3 /` **`1,050.5`** (`+50.2%`) | `1,204.2 /` **`1,232.1`** (`+49.8%`) | **`24.92 t/s`** (`+10.4%`) | `23.3 / 36.7 / 60.5 /` **`93.13`** (**`118.16`**, `3.99×`) | **`8.0200`**（逐位一致，8/8 `EXACT_MATCH`） | **`pp512 +7.0%`、`pp2048 +0.9%`、`B=8 S_total +10.0%`**（vs `107.32`） |
| **`Qwen3.6-35B-A3B-UD-Q4_K_S`** (`19.45 GiB`, 4-core) | `411.7 / 874.3 /` **`1,087.7`** (`+43.8%`) | `1,233.4 /` **`1,255.7`** (`+45.3%`) | **`25.24 t/s`** (`+9.1%`) | `23.7 / 37.4 / 62.4 /` **`96.49`** (**`122.43`**, `4.07×`) | **`7.9862`**（逐位一致） | **`pp512 +11.1%`、`pp2048 +2.8%`、`B=8 S_total +14.1%`** |
| **`OLMoE-1B-7B-Q4_K_M`** (`3.92 GiB`, 4-core) | `1,246 / — /` **`3,127.3`** (`+41.1%`) | `— /` **`2,870.5`** (`+37.3%`) | **`75.29 t/s`** (`+11.6%`) | `70.8 / 107.6 / 166.7 /` **`254.56`** (**`349.99`**, `3.59×`) | **`11.4048`**（逐位一致，8/8 `EXACT_MATCH`） | 跨架构普适验证；`HTTP SSE B=8 163.54 t/s` |
| **`OLMoE-1B-7B-Q4_K_M`** (**2-core `2,3`** / **1-core `3`**) | **`2,303.9`** / **`1,395.0`** (`pp512`) | — | **`71.76`** (`95.3%`) / **`49.12`** (`tg64`) | `B=4`: **`140.0/242.7`** / **`91.2/162.0`** | `fallback=0` | 与 PR #21 物理绑核无缝共存 |

- **Roofline 与消融说明**：逐张量解析确认 Unsloth `UD-Q4_K_M/S` 保留 251 个 Attention/GDN/SharedExp 张量为 `Q8_0`（1,492 MB）、`lm_head` 为 `Q6_K`（417 MB），单 token 活跃读权 **`2.59–2.63 GB`**（纯 W4 ~`1.6 GB` 的 `1.6×`）。优化后纯 NPU 有效带宽已压至 **`92.2 GB/s`**（`lm_head 111.5 GB/s`，逼近 CV84X6 DDR5 硬件墙 ~90%）；`Qwen3.6` 与 `OLMoE` 在 `llama-server -np 8 -cb --backend-sampling`（`--cache-ram` ON）均 **`8/8 EXACT_MATCH`** 零串话，默认多流 `llama-perplexity`（`n_seq=4`）与 1,024 MiB 投毒全量逐位一致。

### 6. 零改动 `llama.cpp v1.2.0` 多会话连续合批——全档位反超 `tpu-mlir v0.6.76`（Stage 3A+ / PR #18 + PR #15 合流）

64GB CV84X6 真机实测原生 `llama-batched-bench`（`pp=128, tg=64, -c 4096 -b 512 -ub 512 -fa on -ngl 99`），全过程 **`fallback=0`**、每次批解码稳定 **`1.00 次 MULTI_FULLNET`**：

| 模型 / 入口（`Q4_K_M`） | `B=1` | `B=2` | `B=4` | **`B=8`**（`S_PP`） | 对比 `tpu-mlir v0.6.76` |
|---|---:|---:|---:|---:|---|
| **`Qwen3.5-4B` `llama-batched-bench`**（24×GDN+8×FA） | **`33.79 t/s`** | **`65.90 t/s`** | **`120.19 t/s`** | **`204.65 t/s`** (`1,938 t/s`) | **全档反超**（`v0.6.76`: `33.02/61.60/113.50/191.47`，`B=8 +6.9%`） |
| **`Qwen3.5-4B` `llama-server -np 8 -cb`**（默认 SSE，`--cache-ram` ON） | `33.38 t/s` | `59.11 t/s` | `101.36–104.69 t/s` | **`156.09–163.18 t/s`** | 较 PR #13 基线提升 `+23.5%` |
| **`Qwen3.5-4B` `llama-server -np 8 -cb --backend-sampling`** | **`35.11 t/s`** | **`65.24 t/s`** | **`117.20 t/s`** | **`199.42 t/s`** (`TPOT 40.9 ms`) | **大幅反超 `v0.6.76` HTTP SSE `169.18`（`+17.9%`）** |
| **`Llama-3.2-3B-Instruct` `llama-batched-bench`**（Normal RoPE） | `47.12 t/s` | `91.26 t/s` | `173.15 t/s` | **`309.36 t/s`** (`3,100 t/s`) | HTTP SSE `-bs` `B=8` 达 **`301.42 t/s`** (`TPOT 26.9 ms`) |
| **`Qwen2.5-3B-Instruct` `llama-batched-bench`**（融合 QKV Bias） | `45.41 t/s` | `88.75 t/s` | `170.89 t/s` | **`320.28 t/s`** (`2,917 t/s`) | 较 PR #13 `267.83` 提升 **`+19.6%`** |

- **零串扰、逐位等价与 1,024 MiB NaN 投毒门禁**：`Qwen3.5-4B`（`--cache-ram` ON 默认与 `--backend-sampling`）与 `Llama-3.2-3B`（+ `1,024 MiB` 投毒）均 **8/8 `EXACT_MATCH`**；错峰混合 4+4 **4/4 `EXACT_MATCH`**；256 位 logprob **`top1=256/256, max_abs_err=0.000000, nan=0`**；默认 `llama-perplexity`（`n_seq=4`）+ `1,024 MiB` 投毒零退化（`fallback=0`）。

### 7. 零改动 `llama.cpp v1.2.0` 单流、多模态与跨架构 4 模型实测（Stage 3B + 3A+ 合流）

同一套**零改动上游 `llama.cpp v1.2.0`**（commit `7b923e60`）+ `libggml-cv84x6.so` 直接加载 4 款不同架构族社区 GGUF（**零模型特化代码、`fallback=0`、全部 `1.00 MULTI_FULLNET/decode tok`**）：

| 模型（`Q4_K_M`） | 架构与特有结构 | `pp64 / pp256 / pp512` | `pp1024 / pp2048` | **`tg128`**（对比独立引擎） | EVB NPU PPL (`Δ` vs 基线) | 随机 `-bs` 端到端 (`diff=0`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** (`2.54 GiB`) | `qwen35`: 24×GDN+8×FA+Output Gate+Partial IMROPE | **`1,358.1 / 2,047.5 / 2,082–2,102`** | **`2,004.1 / 1,938.7`** | **`35.28 t/s`**（大幅超越独立引擎 `34.22` 及 `v0.6.76` `33.02`） | **`13.1262`** (`+0.06%`) | **`33.0 t/s`** (`diff=0`) |
| **`Llama-3.2-3B-Instruct`** (`1.87 GiB`) | `llama`: **Normal RoPE (`mode=0`) + `rope_freqs`** | **`1,944.5 / 2,946.4 / 2,843.0`** | **`2,625.7 / 2,415.5`** | **`47.59 t/s`** | **`25.9542`** (`-0.06%`) | **`46.1 t/s`** (`diff=0`) |
| **`Qwen2.5-3B-Instruct`** (`1.95 GiB`) | `qwen2`: **QKV F32 Bias + `n_kv_heads=2`** | **`2,048.0 / 2,682.6 / 2,598.7`** | **`2,396.4 / 2,189.1`** | **`47.29 t/s`** | **`18.1838`** (`+0.01%`) | **`43.5 t/s`** (`diff=0`) |
| **`Qwen3-0.6B`** (`372.7 MiB`) | `qwen3`: NEOX RoPE + QK-Norm（40K 上下文） | **`5,630.7 / 7,846.5 / 7,372.8`**（solo `8,307`） | **`6,514.5 / 5,680.8`**（超独立引擎） | **`161.05 t/s`**（超独立引擎 `+10 t/s`） | **`45.2534`** (`-0.38%`) | **`129.4 t/s`** (`+57.4%` vs 关) |

- **多模态 `llama-mtmd-cli` ViT（1-Template PatchTable + 4 线程 NEON）**：`Qwen3.5-4B + mmproj-BF16.gguf` `384×384` **Cold `134 ms`**（对比 `1cc4eef` `392 ms` 提速 **`2.93×`**）、**Warm `69 ms`**（`-21.6%`）、多分辨率切换 `224×224` **`45 ms`**（`vit_fused=2, fallback=0`）。
- **跨架构普适消融实测（EVB `10.42.0.63` `Llama-3.2-3B` & `Qwen2.5-3B` `pp512 / tg128`）**：

| 消融开关（逐项关闭） | `Llama-3.2-3B` `pp512` / `tg128` | `Qwen2.5-3B` `pp512` / `tg128` | 核心贡献 |
|---|---:|---:|---|
| **`ALL_ON`（默认全开）** | **`2,882.52` / `47.61`** | **`2,642.92` / `47.32`** | 全优默认配置 |
| `CV84X6_NO_HOST_BUFT=1` | `2,745.39` (`-137.1`) / `47.18` | `2,539.62` (`-103.3`) / `47.13` | 零拷贝 Host Buffer（`set_compute 23–27 MB → 0 B`） |
| `CV84X6_NO_INTERLAYER_FUSION=1` | `2,798.43` (`-84.1`) / `47.44` | `2,564.77` (`-78.2`) / `47.31` | 层间 `ResidualAdd2 + InputRMSNorm` 融合消 barrier |
| `CV84X6_NO_FUSED_GET_ROWS=1` | `2,805.79` (`-76.7`) / `47.66` | `2,605.17` (`-37.8`) / `47.59` | 融合直出 BF16 `GET_ROWS` 跳过 F32 往返 |
| `CV84X6_NO_INCR_ROPE=1` | `2,808.70` (`-73.8`) / `47.65` | `2,630.40` (`-12.5`) / `47.49` | 预计算 `RopeFreqTable` + 4 线程 Prefill RoPE |
| `CV84X6_NO_MMAP_ION=1` | `2,858.75` (`-23.8`) / `47.30` | `2,628.35` (`-14.6`) / `46.89` | Cached ARM64 `mmap` ION 消除 ioctl 往返 |
| `CV84X6_NO_STOCH_SAMPLING=1` | 随机 `-bs`: `39.6 → 46.1 t/s` (`+16.4%`) | `Qwen3-0.6B`: `82.2 → 129.4 t/s` (`+57.4%`) | 全栈 NEON BF16 随机采样（零 FP32 词表转换） |
| `CV84X6_NO_VIT_TEMPLATE=1` | — | `Qwen3.5-4B` ViT `384²` Cold: `471 → 134 ms` (**`3.51×`**) | ViT 1-Template PatchTable 消除冷启 JIT 耗时 |

### 8. 独立引擎 `cv84x6_gguf_run`：`Qwen3.5-4B` 纯文本、多模态 ViT 与双源评测（Stage 1 / Phase 4）

- **纯文本性能（`cap=4096`，EVB 同板对比 `v0.6.76 fused4`）**：冷加载 **`2.466 s`**（`-31.5%`）、Static/Peak ION **`3,200 / 3,467 MiB`**（`-38.0%`）、Prefill `64..2048` 达 **`1,352 / 2,015 / 2,085 / 2,056 / 1,994 tok/s`**、Decode 获通用 NPU 内核反哺升至 **`34.22 tok/s`**。
- **多模态 ViT（`mmproj-BF16.gguf`，动态无分桶 5 档分辨率 × 10 组图）**：纯 NPU 耗时 `23.1–428.7 ms`（`224²–1024×768`），中位单 token 余弦 **`0.99971–0.99986`**（0 NaN/Inf），5 项端到端图文问答与 Colab L4 官方 BF16 GT 100% 一致。
- **双维度精度与 70 题客观能力评测**：维度 1（vs Unsloth FP32）`Cos=0.999885 / KL=0.000450 / Top-1=32/32`；维度 2（vs 官方 `Qwen/Qwen3.5-4B` BF16 GT）2,048-token 双语 PPL **`11.649`**（优于 `fused4` `11.807`）、70 题客观自动化评测 **`66/70 (94.3%)` 且与官方 BF16 答案一致率 `70/70 (100.0%)`**。

## 代码架构一览（~64.5k 行纯 C++17 + `stb_image.h` + 评测与审计文档）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 12 类硬件描述符编码（含 `DmaGatherDesc` 0x7 与 `CmpDesc` `CMP_SE`）、`CoreTopology`/`CV84X6_CORE_LIST` 解析、`bd_id/gdma_id` 互锁、`1/2/4` 核高段分区 `MsgSync`、保 Tag 45-bit `PatchTable` 与 `append_template` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析、8 核无损分面重排、2B 对称 Scale（`Q4_0`/`Q8_0`）无损压缩与通用 `dequantize_raw_to_bf16` |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | 64 位 `_u64` `IonBuffer` RAII（Cached `mmap` + DMA 一致性）、`bm_set_core_affinity` 物理绑核、`bm_thread_sync_from_core` 与 `1/2/4` 核 `sg_api_multi_fullnet` 协议帧打包 |
| **通用算子与层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 小批量 `M<=16` 转置 `sMM2`、`MultiProj`（融合 QKV Bias）、64-Lane `FusedSwiGLU`、全批量 16-Lane RMSNorm、层间融合、多流全重叠 FP32 `sMM2` FA、3-Slot 环缓 + BF16 持久态 GDN、2B 对称 Scale LMEM `3×sAR` 无损还原 |
| **稀疏 MoE 算子族（`1/2/4` 核）** | `include/cv84x6/jit_moe.hpp`, `src/jit_moe.cpp` | `1/2/4` 核专家主序分片、片上迭代精确 Top-K + 硬件 `GDMA_gather` 1-Launch Decode、Prefill 零拷贝 mapped ION + Wave-Split + 64-lane 向量 Scatter-Reduce、MoE Continuous Batching（`B=1..8` 去重分桶 + 静态 SharedExp 异步重叠） |
| **原生 MTP 投机解码** | `include/cv84x6/jit_mtp.hpp`, `src/jit_mtp.cpp` | 纯 DAG `match_mtp_graph`（`e_in` 融合 `GET_ROWS`、`h_nextn_dev`/`h_in`、`d2t` 词表裁剪、`top_k` 尾）与单次 launch `1/2/4` 核 NPU `jit_mtp_graph_4core` |
| **Qwen4 通用原语族** | `include/cv84x6/jit_qwen4_primitives.hpp`, `src/jit_qwen4_primitives.cpp`, `src/ggml_backend_qwen4_exec.inl` | `1/2/4` 核 Hyper-Connections（`HcInit`/`HcMix`/`HcCombine`）、QSA Compressed Indexer（增量 `kpool_packed_ion` + 稀疏 KV Gather）与 PLE Engram（0 B NPU ION 稀疏查表 + Grouped RMSNorm + Signed-Sqrt-Sigmoid + 扩张因果 Conv1d） |
| **`llama.cpp` 外置后端** | `include/cv84x6/{ggml_backend,ggml_graph_plan}.hpp`, `src/{ggml_backend_cv84x6,ggml_graph_plan}.cpp` | GGML Backend API v3 动态插件 `libggml-cv84x6.so`、`ggml_backend_event` + MTP 执行器 + `K+1` Verify 快路径、零拷贝 Host Buffer、融合 BF16 `GET_ROWS`、全栈单行随机 + 多行贪心 NEON 采样、1-Template ViT（含 `D=72`）、`--cache-ram` 布局同步、3D 专家零重定量化重排与纯拓扑 DAG 图融合 |
| **视觉编码与独立引擎** | `include/cv84x6/{vision,vision_encoder,tokenizer,engine}.hpp`, `src/{vision,vision_encoder,tokenizer,engine}.cpp` | 零依赖图像解码与 Pillow 等价 Bicubic 缩放、单次 26-group ViT、独立 CLI 引擎 |
| **单测与评测/审计文档** | `tools/*.cpp`, `tests/test_*.cpp`, `tools/eval/*`, `docs/*.md` | 10 组宿主机/板端 CTest（含 `test_jit_moe`、`test_qwen4_primitives`、`test_ggml_backend` 与 `test_jit_mtp`）、32 位点 + PPL + 70 题 + 并发复核套件，及 [跨架构性能与边界报告](docs/cross-architecture-performance.md) / [量化布局审计](docs/lossless-performance.md) / [QSA 复用分析](docs/qsa-program-reuse.md) |

## 里程碑状态

- [x] **Phase 1–4**：纯 C++17 ISA/GGUF/运行时底座 → `Qwen3-0.6B` 闭环 → `Qwen3.5-4B` 混合架构 → Chunkwise WY + `Q5_K`/`Q6_K` 拆包 + 70 题双源评测（PR #1, #2, #4, #6）。
- [x] **Stage 1（多模态 ViT + 跨架构通用算子优化）**：动态分辨率 4 核 NPU ViT + 3D M-RoPE + 通用融合算子库，Prefill 突破 `2,085 tok/s`（PR #8）。
- [x] **Stage 2（零改动对接 `llama.cpp` + 跨架构复用与热路径优化）**：外置插件 `libggml-cv84x6.so` 0 行改动对接 `llama.cpp v1.2.0`，零新算子直跑 4 大架构全部 `1.00 MULTI_FULLNET/tok`（PR #10, #12）。
- [x] **Stage 3A（多会话连续合批 Continuous Batching）**：零改动支持 `llama-server -np 8 -cb` 与 `llama-batched-bench`（`B=1..8` 跨架构 GQA + Hybrid GDN + Unified KV + `--cache-ram` + 默认 `llama-perplexity`），8/8 零串扰（PR #13）。
- [x] **Stage 3B（普适性能全面超越独立引擎）**：零拷贝 Host Buffer、融合 BF16 `GET_ROWS`、Cached `mmap` ION、全栈 NEON BF16 随机/贪心采样、1-Template ViT 与层间融合/16-Lane RMSNorm（PR #15）。
- [x] **Stage 3A+（并发合批权重复用深度优化，全面反超 `tpu-mlir v0.6.76`）**：`M<=16` 转置 `sMM2` 满载 64 Lanes、GDN 3-Slot 环缓 + BF16 持久态、多流 FA FP32 全重叠与多行并行 `--backend-sampling`，`Qwen3.5-4B` `B=8` 达 **`204.65 tok/s`**（HTTP `-bs` `199.42 tok/s`）、单流 `tg128 35.28 tok/s`、`Llama-3.2-3B` `309.36 tok/s`、`Qwen2.5-3B` `320.28 tok/s`（PR #18）。
- [x] **Stage 3C（4 核 Sparse MoE 全栈支持）**：纯拓扑 `GGML_OP_MUL_MAT_ID` 稀疏路由、3D 专家零重定量化重排与 4 核分桶模板缓存，`Qwen3.6-35B-A3B` 免编译 `27.7 s` 开箱直跑 **`22.91 tok/s`**（PPL `8.0156`）、`OLMoE-1B-7B` **`69.80 tok/s` / `pp1024 2,209 tok/s`**（PR #17）。
- [x] **1/2/4-Core 物理绑核与 CV/BModel 零算力干扰共存**：`CV84X6_CORE_LIST` + `bm_set_core_affinity` + 高段 `MsgSync` 硬件分区，同一份 GGUF 现场直切 `1/2/4` 核；与 1-core CV BModel 满载混跑 CV Max 尾延迟收敛 `6.6×`（`255.99 → 38.64 ms`）且双双提速，与 2-core BModel 双 2 核并发 65s 0 死锁、984/984 零误差（PR #21）。
- [x] **Stage 4（Sparse MoE 深度性能优化与连续合批 `B=1..8`）**：Decode `ZeroBubble` + BF16 GDN + 单 `cmd_group` 压至 `92.2 GB/s` 带宽墙；Prefill 零拷贝 mapped ION + Wave-Split + 64-lane Scatter-Reduce 提速 **`+41%–50%`**；MoE CB `B=8` `Qwen3.6` 达 **`118.16–122.43 t/s`（反超 `tpu-mlir v0.6.76` `+10%–14.1%`）**、`OLMoE` `349.99 t/s` 且 8/8 零串话，完整融合 `1/2/4-core` 物理绑核（PR #23）。
- [x] **`Qwen3.8-27B` 全栈验证与零改动原生 MTP 投机解码（`--spec-type draft-mtp`）**：新增 `Q3_K`/`IQ3_S`/`IQ4_NL`/`IQ4_XS` 零二次量化直通、48 层 GDN `rs_replay` 原生片上回滚（`~1.4–1.6 ms/tok`）、4 核 NPU `graph_mtp`（`12.1 ms/step`）及 ViT `head_dim=72`；`draft-max=1..4` 实现 **`3,072/3,072` 100% 逐 token 无损等价**，净 Decode 提速至 **`8.15–12.50 t/s`（`1.41×–2.13×`）**，CB `B=8` 达 **`40.19 t/s`（`6.91×`）**（PR #25）。
- [x] **Stage 5（`Qwen4-35B-A3B` 通用原语：Hyper-Connections + QSA Compressed Indexer + PLE Engram）**：零改动直跑官方 `UD-Q4_K_M` 双分片（`32.76 GiB`），`10.73 GiB` PLE 表 **0 B NPU ION**、总 NPU ION `24.39 / 24.47 GiB`、`pp512 803.1 t/s`（`+10.1%` 超 `v0.6.76`）、`tg128 18.96 t/s`（`local-Q4_K_M 23.93 t/s`）、PPL `6.9164`（优于官方 BF16）、1,024 MiB 投毒逐位一致与 `-np 4` 并发全通（PR #27）。
- [x] **1-Launch 片上 Top-K + 硬件 `GDMA_gather` MoE Decode + 2B 对称 Scale 无损压缩**：将 MoE 41 次 Host-Route `MULTI_FULLNET` 同步发射压至 **1 次**（`launch_ovh 9.35 ms → 0.23 ms`），叠加 `Q4_0`/`Q8_0` 2B 对称 Scale 无损 DDR 压缩，`Qwen3.6-35B-A3B pure-W4-Q4_0` 飙升至 **`47.48 t/s`（`+63.4%`，反超 `tpu-mlir v0.6.76` `+24.9%`）**、`UD-Q4_K_S/M` 达 **`34.90 / 34.07 t/s`（`+42%–44%`）**、`OLMoE-1B-7B` 达 **`113.78 t/s`（`+54.4%`）**，PPL 与 `1,024 MiB` 投毒全线逐位一致（PR #29）。
- [x] **全系 Embedding / Reranking 4 核 NPU 支持与 6+3 模型双方案大评测**：新增无 `lm_head` 池化截断、原生 `BF16` 线性权重直绑及 `F16` ViT 转 BF16 缓存，4 核 NPU 零回退跑通 `Qwen3-Embedding-0.6B`、`Qwen3-Reranker-0.6B` 与 `WeMM-Embedding-Omni-0.9B`，并完成 6 款 Chat/VLM + 3 类 Embedding/Rerank 对标 `v0.6.76` 与 Colab BF16/FP32 真值评测（PR #32）。
- [x] **全栈 Code Review 与跨架构无损极限性能优化**：静态 ION 命令打包与层级地址重定位、跨窗口 GDN/MoE/QSA 复用、多流 GQA 分核与硬件专家直取、ViT 同网格 `B=4`（`1.16×–1.29×` + RSS 减半）、Unified KV Embedding `248.4 vec/s`，修复 `Qwen4` PR #29 回归与 6 项并发/MTP/池化/MoE 边界缺陷；11 配置 55 测点 TTFT 中位提速 **`2.32×`**、解码中位提速 **`1.14×`**（`Qwen3.6 pure-W4` `TG96 50.77 t/s`、`MiniCPM 8K 34.35 t/s / 1.56× bmodel`、`Qwen3.8` MTP-6 `14.10 t/s`、`Qwen4 8K +30.4%`），`415/415` 并发与 `4,096/4,096` MTP 零偏差（PR #31）。

## 构建与运行

### 1. 构建上游 `llama.cpp v1.2.0`（EVB aarch64，0 行源码改动）

```bash
# CV84X6 5.10 内核 /proc/cpuinfo Features 字段为空，需显式指定 ARMv8.2-A+FP16+DotProd
cmake -S llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
cmake --build build-llama -j8
```

### 2. 构建 `libggml-cv84x6.so` 与独立引擎（EVB aarch64）

```bash
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_ENABLE_BMLIB=ON -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp -DCV84X6_LLAMA_BUILD_DIR=/path/to/build-llama
cmake --build build-evb -j8 && ctest --test-dir build-evb --output-on-failure
```

### 3. 通过 `GGML_BACKEND_PATH` 零改动运行原生 `llama.cpp`

```bash
export GGML_BACKEND_PATH=/path/to/build-evb/libggml-cv84x6.so

# Dense 单流基准与默认参数困惑度（无需 -b 覆盖，原生支持 n_seq=4 多流 Prefill）
./build-llama/bin/llama-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -p 64,256,512,1024,2048 -n 128
./build-llama/bin/llama-perplexity -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -f tools/eval/ppl_corpus.txt

# 多会话连续合批基准与高吞吐 OpenAI 并发服务（B=1..8 硬件合批 + 多行并行后端采样）
./build-llama/bin/llama-batched-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -b 512 -ub 512 -npp 128 -ntg 64 -npl 1,2,4,8
./build-llama/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 16384 -np 8 -cb --backend-sampling --port 18080

# Sparse MoE 开箱直跑与多会话连续合批（Qwen3.6-35B-A3B / OLMoE-1B-7B 等，免离线编译）
./build-llama/bin/llama-bench -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -fa 1 -b 2048 -ub 2048 -p 512,2048 -n 128
./build-llama/bin/llama-batched-bench -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -b 512 -ub 512 -npp 128 -ntg 64 -npl 1,2,4,8
./build-llama/bin/llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -fa on -c 8192 -np 8 -cb --backend-sampling --port 18080

# 多模态图文问答与全栈 NEON BF16 贪心/随机后端采样
./build-llama/bin/llama-mtmd-cli -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-BF16.gguf -ngl 99 --image test.png -p "描述图中内容"
./build-llama/bin/llama-cli -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 --backend-sampling --temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05 -p "你好"

# CV/BModel + llama.cpp 物理绑核共存（同一份 GGUF 免重编，通过 CV84X6_CORE_LIST 现场切 1/2/4 核）
CV84X6_CORE_LIST=2,3 ./build-llama/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 8192 -np 4 -cb --backend-sampling --port 18080
CV84X6_CORE_LIST=3   ./build-llama/bin/llama-cli    -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -p "你好"

# Qwen3.8-27B 原生 MTP 投机解码（--spec-type draft-mtp，支持 K=1..4 动态切换与多模态 ViT）
./build-llama/bin/llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -md mtp-Qwen3.8-27B-Q4_0.gguf \
  --spec-type draft-mtp --draft-max 2 -ngl 99 -ngld 99 -fa on -c 4096 -np 1 --ctx-checkpoints 0 --port 18080

# Qwen4-35B-A3B 官方双分片开箱直跑（PLE 10.73 GiB 0 B NPU ION，支持 QSA 长上下文与 -np 4 并发）
./build-llama/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 -fa on -c 8192 -np 4 -cb --port 18080

# Embedding / Reranking 4 核 NPU（零改动原生 /v1/embeddings 与 /v1/rerank，PR #32）
./build-llama/bin/llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf -ngl 99 --embeddings --pooling last --port 18080
./build-llama/bin/llama-server -m Qwen3-Reranker-0.6B-bf16.gguf -ngl 99 --embeddings --pooling rank --port 18080
./build-llama/bin/llama-server -m language-Q8_0.gguf --mmproj mmproj.gguf -ngl 99 --embeddings --port 18080
```
