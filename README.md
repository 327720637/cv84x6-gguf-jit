# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎与 **`llama.cpp` 零侵入外置动态后端插件（`libggml-cv84x6.so`）** 实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件、不修改上游 `llama.cpp` 源码**，在板端直接读取原生 `.gguf` 与多模态 `mmproj-BF16.gguf`，现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1 + 树外 `llama.cpp` 动态插件）

- **零改动对接上游 `ggml-org/llama.cpp v1.2.0`**：通过上游原生 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so` 机制动态加载 GGML Backend API v3 插件，原生 `llama-cli` / `llama-bench` / `llama-batched-bench` / `llama-perplexity` / `llama-mtmd-cli` / `llama-server -np 8 -cb` **0 行源码改动**直跑 4 核 CV84X6 NPU。
- **纯拓扑 DAG 图级 CMD 融合 + `O(1)` 缓存（零模型名硬编码）**：`src/ggml_graph_plan.cpp` 纯按 GGML 算子拓扑、数据流边与 `op_params` 识别通用 Transformer（`NORMAL`/`NEOX`/`MROPE`/`IMROPE`/`VISION` RoPE + `rope_freqs` + QKV Bias + QK-Norm）、混合 GDN 线性注意力及 24-block ViT 子图；结合 8 槽 `O(1)` `cgraph` 结构指纹缓存、16 槽 Plan LRU、Lazy `lm_head` 零拷贝直出与 `--backend-sampling` BF16 NEON `argmax`，做到 **单次 `MULTI_FULLNET` 发射（`1.00 launch/decode tok`, `fallback=0`）**。
- **跨架构连续合批（Continuous Batching，`B = 1..8`）**：引入 16 个严格互斥的每流 KV 读写硬件 Tag（读 `{5,6,7,8,11,13,17,18}`、写 `{22..29}`）与保 Tag `PatchTable`（`kKeepExistingTag`），权重单次读取服务 `M = B` 路激活（`M<=16` `tn_cap=320`），全图覆盖多流 Decode、等长多流 Prefill（原生兼容默认 `llama-perplexity` `n_seq=4`）、Unified-KV（`kv_rows`）、任意混合 Prefill+Decode、Qwen3.5 多槽 Hybrid GDN 两阶段原子 D2D 同步以及 `llama-server --cache-ram` 透明状态同步。
- **零二次量化直通 + 分面在线位解包**：自定义 `CV84X6` ION 权重 buffer 在 `set_tensor` 阶段 8 核并行完成无损重排，原生直通 `Q4_K`（`W4-g32`）、`Q5_K`（`W5-g32` 分面 LMEM 在线拆包）、`Q6_K`（`W6-g16` 保留原生 `g=16` 双 BF16 scale + LMEM 在线拆包）、`Q8_0`（`W8-g32`）以及 `Q4_0`/`Q4_1`/`BF16`/`F32`。
- **全 4 核 NPU 通用跨架构融合算子库 & 64 位 ION 分配**：沉淀模型无关的融合 `emit_dq2_fused_swiglu_4core`、共享输入多投影 `emit_dq2_multi_matmul_4core`、K-Outer Resident-Y `emit_dq2_matmul_4core`、`emit_residual_rmsnorm_4core`、`emit_bias_add_4core`、双缓冲多流 GQA FlashAttention、Chunkwise WY 多槽 GDN 与融合 Patch-Embed 动态分辨率 ViT 算子族；全线升级 64 位 `bmlib` `_u64` ION API，支持 `>4 GiB` 超长上下文（如 `40,960` tokens）。
- **依赖极简**：`cv84x6_gguf_run` 仅链 `libbmlib.so.0`；`libggml-cv84x6.so` 仅链 `libggml-base.so.1` + `libbmlib.so.0` + 系统标准库（0 `libbmrt.so`，0 `tpu-mlir`）。

## EVB（64GB CV84X6）真机实测结果

### 1. 零改动 `llama.cpp v1.2.0` 多会话连续合批实测（Stage 3A / PR #13）

64GB CV84X6 真机实测原生 `llama-batched-bench`（`pp=128, tg=64, -c 4096 -b 512 -ub 512 -fa on -ngl 99`），全过程 **`fallback=0`**、每次批解码稳定 **`1.00 次 MULTI_FULLNET`**：

| 模型 / 模式（`Q4_K_M`） | Batch `B` | 总生成吞吐 `S_TG` | 相对 `B=1` 扩展比 | 单流吞吐 | 单流 TPOT | `S_PP` | 峰值 ION |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`**（24×GDN+8×FA） | `1` | `32.09 tok/s` | `1.00×` | `32.09 tok/s` | `31.16 ms` | `838.34 tok/s` | `4,296 MiB` |
| **`Qwen3.5-4B`** | `2` | `59.93 tok/s` | `1.87×` | `29.97 tok/s` | `33.37 ms` | `922.01 tok/s` | `4,296 MiB` |
| **`Qwen3.5-4B`** | `4` | `104.41 tok/s` | `3.25×` | `26.10 tok/s` | `38.31 ms` | `969.16 tok/s` | `4,296 MiB` |
| **`Qwen3.5-4B`** | **`8`** | **`165.45 tok/s`** | **`5.16×`** | **`20.68 tok/s`** | **`48.35 ms`** | **`1,834.83 tok/s`** | `4,296 MiB` |
| **`Llama-3.2-3B-Instruct`**（Normal RoPE） | `1 → 2 → 4 → 8` | **`46.00 → 88.09 → 163.74 → 288.42 tok/s`** | **`6.27×`** | **`36.05 tok/s`** (`B=8`) | **`27.74 ms`** | **`2,835.25 tok/s`** | `2,991 MiB` |
| `Llama-3.2-3B`（`-pps` 共享前缀 `seq_cp`） | `1 → 8` | `44.20 → 260.04 tok/s` | `5.88×` | `32.51 tok/s` | `30.76 ms` | `2,410.68 tok/s` | `2,991 MiB` |
| `Llama-3.2-3B`（`-kvu` Unified KV） | `1 → 8` | `43.92 → 170.77 tok/s` | `3.89×` | `21.35 tok/s` | `46.85 ms` | `1,576.34 tok/s` | `2,991 MiB` |
| **`Qwen2.5-3B-Instruct`**（QKV Bias + `n_kv=2`） | `1 → 8` | **`42.08 → 267.83 tok/s`** | **`6.36×`** | **`33.48 tok/s`** (`B=8`) | **`29.87 ms`** | **`2,730.44 tok/s`** | `2,749 MiB` |

- **原生 `llama-server -np 8 -cb` HTTP SSE 压测（默认 `--cache-ram` ON, `-c 16384`, `fallback=0`）**：
  - `Qwen3.5-4B`：`B=1→2→4→8` `decode_agg` **`30.71 → 53.59 → 85.06 → 124.97 tok/s`**（`e2e_agg 27.39 → 104.31 tok/s`，`cgraph_hits=1,444/1,546`，峰值 ION `4,846 MiB`）。
  - `Llama-3.2-3B`：`B=1→2→4→8` `decode_agg` **`42.81 → 79.20 → 139.50 → 221.25 tok/s`**（`e2e_agg 40.86 → 192.45 tok/s`）。
- **零串扰、逐位等价与默认 `llama-perplexity` 门禁**：
  - 8 路并发不同 Prompt Greedy vs 单流 `B=1`：`Qwen3.5-4B`（`--cache-ram` ON）**8/8 `EXACT_MATCH`**、`Llama-3.2-3B`（+ `1,024 MiB` NaN 投毒）**8/8 `EXACT_MATCH`**；错峰混合 Prefill+Decode（4 Decode + 4 长 Prefill）**4/4 `EXACT_MATCH`**。
  - 8 路 × 32 位点 = 256 位置 logprob 数值比对（`B=8` vs `B=1`）：**`top1=256/256`, `max_abs_err=0.000000`, `mean_abs_err=0.000000`, `nan=0`**。
  - 默认参数 `llama-perplexity`（不传 `-b`，触发 `n_seq=4` 多流 Prefill）+ `1,024 MiB` 投毒：`Qwen3.5-4B` **`13.1179`**、`Llama-3.2-3B` **`25.9687`**（与单流 `-b 512` 偏差 **`0.0000`**，`fallback=0`）。

### 2. 零改动 `llama.cpp v1.2.0` 单流性能、多模态与跨架构 4 模型实测（Stage 2 + PR #12 / #13）

同一套**零改动上游 `llama.cpp v1.2.0`**（commit `7b923e60`）+ `libggml-cv84x6.so` 直接加载 4 款不同架构族社区 GGUF（**零模型特化代码、`fallback=0`、全部 `1.00 MULTI_FULLNET/decode tok`**）：

| 模型（`Q4_K_M`） | 架构与特有结构 | `pp256` | `pp512` | `pp1024` / `pp2048` | `tg128` | EVB NPU PPL | 上游 CPU GGUF PPL | NPU vs CPU GGUF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** (`2.54 GiB`) | `qwen35`: 24×GDN+8×FA+Output Gate+Partial IMROPE | `1,891.9` | **`1,963.9–1,985.0`** | **`1,928.4` / `1,850.4`** | **`32.67–33.27`** | **`13.1179`** | `13.1633` | **`-0.34%`** |
| **`Llama-3.2-3B-Instruct`** (`1.87 GiB`) | `llama`: **Normal RoPE (`mode=0`) + `rope_freqs`** | **`2,789.2`** | `2,644.8` | — | **`46.00`** (`tg64`) | **`25.9687`** | `25.9049` | **`+0.25%`** |
| **`Qwen2.5-3B-Instruct`** (`1.95 GiB`) | `qwen2`: **QKV F32 Bias + `n_kv_heads=2`** | **`2,548.2`** | `2,492.7` | — | **`43.52`** | **`18.2155`** | `18.1959` | **`+0.11%`** |
| **`Qwen3-0.6B`** (`372.7 MiB`) | `qwen3`: NEOX RoPE + QK-Norm（40K 上下文） | **`7,311.0`** | `6,774.3` | **`6,125.3` / `4,985.4`** | **`154.79`** | **`45.4260`** | `45.4880` | **`-0.14%`** |

- **PR #12 热路径加速亮点（EVB `10.42.0.63`）**：Lazy `lm_head` + 零拷贝 `tensor_get` 将多 ubatch 长 Prefill 提升 **`+93%~+167%`**（`Qwen3.5-4B` `pp1024/2048 1,928/1,850 t/s`、`Qwen3-0.6B` `pp1024/2048 6,125/4,985 t/s`）；`O(1)` `cgraph` 缓存将 `Qwen3-0.6B` `tg128` 推至 **`154.79 t/s`**（超越独立引擎 `105.2%`）；融合 Patch-Embed + Bilinear `pos_embd` 将 `llama-mtmd-cli` ViT 热态耗时压至 **`125–133 ms`**（**`2.46×`**，0 unsupported-op 告警）；`--backend-sampling` BF16 NEON `argmax` 将 `llama-cli` 端到端提速 `+9.7%~+16.0%`。
- **跨架构优化自动复用消融（EVB `llama-bench -p 256 -n 64`）**：

| 消融开关 | `Llama-3.2-3B` `pp256` | `Llama-3.2-3B` `tg64` | `Qwen2.5-3B` `pp256` | `Qwen2.5-3B` `tg64` |
|---|---:|---:|---:|---:|
| **`ALL_ON`（默认全开）** | **`2,789.45 t/s`** | **`45.14 t/s`** | **`2,547.17 t/s`** | **`44.84 t/s`** |
| 关闭 `FusedSwiGLU` | `2,595.77` (`-6.9%`) | `44.24` (`-2.0%`) | `2,336.81` (`-8.3%`) | `43.27` (`-3.5%`) |
| 关闭 `MultiProj` | `2,573.07` (`-7.8%`) | `44.71` (`-1.0%`) | `2,397.66` (`-5.9%`) | `44.43` (`-0.9%`) |
| 关闭 `FusedResNorm` | `2,640.97` (`-5.3%`) | `44.20` (`-2.1%`) | `2,499.52` (`-1.9%`) | `43.43` (`-3.1%`) |
| 关闭 `KOuter` | `2,746.04` (`-1.6%`) | `44.97` (`-0.4%`) | `2,345.11` (`-7.9%`) | `43.28` (`-3.5%`) |

### 3. 独立引擎 `cv84x6_gguf_run`：`Qwen3.5-4B` 纯文本、多模态 ViT 与双源评测（Stage 1 / Phase 4）

- **纯文本性能（`cap=4096`，EVB 同板对比 `v0.6.76 fused4`）**：冷加载 **`2.466 s`**（较 `fused4` `3.600 s` `-31.5%`）、Static/Peak ION **`3,200 / 3,467 MiB`**（较 `fused4` `5,159 MiB` `-38.0%`）、Prefill `64/256/512/1024/2048` 达 **`1,347 / 2,010 / 2,085 / 2,054 / 1,979 tok/s`**、Decode `kv~64/512/2048` 达 **`32.67 / 32.41 / 32.03 tok/s`**（纯 NPU `29.56 ms` / `101.0 GB/s`，`cap=32768` 达 **`33.41–33.54 tok/s`**）。
- **多模态 ViT（`mmproj-BF16.gguf`，动态无分桶 5 档分辨率 × 10 组图）**：纯 NPU 耗时 `23.1 ms` (`224×224`) / `58.7 ms` (`384×384`) / `142.5 ms` (`560×560`) / `164.3 ms` (`768×512`) / `428.7 ms` (`1024×768`)，中位单 token 余弦 **`0.99971–0.99986`**（0 NaN/Inf），5 项端到端图文问答（含多轮 `ViT=0.00 ms` 追问与双图对比）与 Colab L4 官方 BF16 GT 100% 一致。
- **双维度精度与 70 题客观能力评测**：维度 1（vs Unsloth FP32）`Cos=0.999885 / KL=0.000450 / Top-1=32/32`；维度 2（vs 官方 `Qwen/Qwen3.5-4B` BF16 GT）2,048-token 双语 PPL **`11.649`**（优于 `fused4` `11.807`，GT `11.176`）、70 题客观自动化评测 **`66/70 (94.3%)` 且与官方 BF16 答案一致率 `70/70 (100.0%)`**（`fused4` `65/70` / `95.7%`）。
- **1,024 MiB `0x7FFF7FFF` NaN 投毒重载**：独立引擎（纯文本 + 多模态 ViT）与 `llama.cpp` 单流/多流合批后端均逐位一致 PASS。

## 代码架构一览（~27.3k 行纯 C++17 + `stb_image.h` + 评测套件）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与保 Tag 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析（LLM + `mmproj-BF16.gguf` + M-RoPE）、8 核无损分面重排 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | 64 位 `_u64` `IonBuffer` RAII（`copy_from`/`zero_range`/防脏显存）、`sg_api_multi_fullnet` 4 核协议帧打包与多 `cmd_group` 融合上传 |
| **通用算子与层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 通用 4 核 `dq2` / BF16 矩阵乘（`M<=16` `tn_cap=320`）、融合 `SwiGLU`、共享输入多投影、K-Outer Resident-Y、RMSNorm/LayerNorm、BiasAdd、Normal/NEOX/M-RoPE、双向 Vision FA、多流/Unified-KV/混合批 GQA FA、Chunkwise WY 多槽 GDN |
| **`llama.cpp` 外置后端** | `include/cv84x6/{ggml_backend,ggml_graph_plan}.hpp`, `src/{ggml_backend_cv84x6,ggml_graph_plan}.cpp` | GGML Backend API v3 动态插件 `libggml-cv84x6.so`、自定义 ION Buffer（含 `--cache-ram` 布局同步）、`O(1)` `cgraph` 缓存、Lazy `lm_head`、BF16 NEON `argmax` 与纯拓扑 DAG 多流图融合引擎 |
| **视觉编码与独立引擎** | `include/cv84x6/{vision,vision_encoder,tokenizer,engine}.hpp`, `src/{vision,vision_encoder,tokenizer,engine}.cpp` | 零依赖图像解码与 Pillow 等价 Bicubic 缩放、单次 26-group ViT、独立 CLI 引擎 |
| **单测与评测套件** | `tools/*.cpp`, `tests/test_*.cpp`, `tools/eval/*` | 7 组（43 用例）宿主机/板端 CTest（含 `test_ggml_backend`）、32 位点 + PPL + 70 题可复现评测套件 |

## 里程碑状态

- [x] **Phase 1–4**：纯 C++17 ISA/GGUF/运行时底座 → `Qwen3-0.6B` 闭环 → `Qwen3.5-4B` 混合架构 → Chunkwise WY + `Q5_K`/`Q6_K` 拆包 + 70 题双源评测（PR #1, #2, #4, #6）。
- [x] **Stage 1（多模态 ViT + 跨架构通用算子优化）**：动态分辨率 4 核 NPU ViT + 3D M-RoPE + 通用融合算子库，Prefill 突破 `2,085 tok/s`（PR #8）。
- [x] **Stage 2（零改动对接 `llama.cpp` + 跨架构复用与热路径优化）**：外置插件 `libggml-cv84x6.so` 0 行改动对接 `llama.cpp v1.2.0`，零新算子直跑 4 大架构全部 `1.00 MULTI_FULLNET/tok`；Lazy `lm_head`、`O(1)` 缓存、融合 ViT 与 BF16 NEON `argmax` 补齐长上下文与多模态性能（PR #10, #12）。
- [x] **Stage 3A（多会话连续合批 Continuous Batching）**：零改动支持 `llama-server -np 8 -cb` 与 `llama-batched-bench`（`B=1..8` 跨架构 GQA + Hybrid GDN + Unified KV + `--cache-ram` + 默认 `llama-perplexity`），`Qwen3.5-4B` `165.45 tok/s (5.16×)`、`Llama-3.2-3B` `288.42 tok/s (6.27×)`、8/8 零串扰（PR #13）。
- [ ] **Stage 3B（普适性能超越，进行中）**：在不改 `llama.cpp` 前提下实现全采样链后端化、零拷贝 DMA 与深层通用算子加速，跨架构全面超越独立引擎。
- [ ] **Stage 3C（MoE 模型全栈支持，进行中）**：基于 `libggml-cv84x6.so` 实现纯拓扑 `GGML_OP_MUL_MAT_ID` 稀疏路由与 Top-K 门控融合。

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
  -DLLAMA_CPP_DIR=/path/to/llama.cpp -DLLAMA_CPP_BUILD_DIR=/path/to/build-llama
cmake --build build-evb -j8 && ctest --test-dir build-evb --output-on-failure
```

### 3. 通过 `GGML_BACKEND_PATH` 零改动运行原生 `llama.cpp`

```bash
export GGML_BACKEND_PATH=/path/to/build-evb/libggml-cv84x6.so

# 单流基准与默认参数困惑度（无需 -b 覆盖，原生支持 n_seq=4 多流 Prefill）
./build-llama/bin/llama-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -p 512,1024,2048 -n 128
./build-llama/bin/llama-perplexity -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -f tools/eval/ppl_corpus.txt

# 多会话连续合批基准与 OpenAI 并发服务（B=1..8 硬件合批，默认 --cache-ram 兼容）
./build-llama/bin/llama-batched-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -b 512 -ub 512 -npp 128 -ntg 64 -npl 1,2,4,8
./build-llama/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 16384 -np 8 -cb --port 18080

# 多模态图文问答与后端贪心采样
./build-llama/bin/llama-mtmd-cli -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-BF16.gguf -ngl 99 --image test.png -p "描述图中内容"
./build-llama/bin/llama-cli -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 --backend-sampling --temp 0 -p "你好"
```
