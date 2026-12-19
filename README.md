# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎与 **`llama.cpp` 零侵入外置动态后端插件（`libggml-cv84x6.so`）** 实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件、不修改上游 `llama.cpp` 源码**，在板端直接读取原生 `.gguf` 与多模态 `mmproj-BF16.gguf`，现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1 + 树外 `llama.cpp` 动态插件）

- **零改动对接上游 `ggml-org/llama.cpp v1.2.0`**：通过上游原生 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so` 机制动态加载 GGML Backend API v3 插件，原生 `llama-cli` / `llama-bench` / `llama-batched-bench` / `llama-perplexity` / `llama-mtmd-cli` / `llama-server -np 8 -cb` **0 行源码改动**直跑 4 核 CV84X6 NPU。
- **全链路零拷贝 Host Buffer + Cached `mmap` ION + 全栈 NEON BF16 采样（PR #15）**：启用 `supports_buft(host)` 零拷贝输入（`set_compute_total` `23–27 MB → 0 B`）、4 线程融合直出 BF16 `GET_ROWS`、Cached ARM64 `mmap` ION（带 `copy_from`/`zero_range` DMA 缓存一致性守卫，消除 ioctl 往返）、预计算 `RopeFreqTable` + 4B 增量因果 Mask、全栈任意顺序 NEON BF16 随机/贪心 `--backend-sampling`（`TopK/TopP/MinP/Temp/Dist`）以及 1-Template PatchTable ViT，使零改动 `llama.cpp` 在四大架构全面超越原生独立引擎。
- **纯拓扑 DAG 图级 CMD 融合 + `O(1)` 缓存（零模型名硬编码）**：`src/ggml_graph_plan.cpp` 纯按 GGML 算子拓扑、数据流边与 `op_params` 识别通用 Transformer（`NORMAL`/`NEOX`/`MROPE`/`IMROPE`/`VISION` RoPE + `rope_freqs` + QKV Bias + QK-Norm）、混合 GDN 线性注意力及 24-block ViT 子图；结合 8 槽 `O(1)` `cgraph` 结构指纹缓存、16 槽 Plan LRU 与 Lazy `lm_head`，做到 **单次 `MULTI_FULLNET` 发射（`1.00 launch/decode tok`, `fallback=0`）**。
- **跨架构连续合批（Continuous Batching，`B = 1..8`）**：引入 16 个严格互斥的每流 KV 读写硬件 Tag（读 `{5,6,7,8,11,13,17,18}`、写 `{22..29}`）与保 Tag `PatchTable`（`kKeepExistingTag`），权重单次读取服务 `M = B` 路激活，全图覆盖多流 Decode、等长多流 Prefill（原生兼容默认 `llama-perplexity` `n_seq=4`）、Unified-KV（`kv_rows`）、任意混合 Prefill+Decode、Qwen3.5 多槽 Hybrid GDN 两阶段原子 D2D 同步以及 `llama-server --cache-ram` 透明状态同步。
- **零二次量化直通 + 分面在线位解包 + 通用 4 核 NPU 内核**：自定义 `CV84X6` ION 权重 buffer 8 核并行无损重排，原生直通 `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q4_1`/`BF16`/`F32`；沉淀模型无关的层间 `ResidualAdd2 + InputRMSNorm` 融合、`M<=8` 16-Lane 并行 RMSNorm、融合 F32 QKV Bias `MultiProj`、`FusedSwiGLU`、K-Outer Resident-Y、多流 GQA FA、Chunkwise WY GDN 与动态分辨率 ViT 算子族；全线 64 位 `_u64` ION API，支持 `>4 GiB` 超长上下文。
- **依赖极简**：`cv84x6_gguf_run` 仅链 `libbmlib.so.0`；`libggml-cv84x6.so` 仅链 `libggml-base.so.1` + `libbmlib.so.0` + 系统标准库（0 `libbmrt.so`，0 `tpu-mlir`）。

## EVB（64GB CV84X6）真机实测结果

### 1. 零改动 `llama.cpp v1.2.0` 跨架构全档位实测——全面超越独立引擎（Stage 3B / PR #15）

同一套**零改动上游 `llama.cpp v1.2.0`**（commit `7b923e60`）+ `libggml-cv84x6.so` 在 EVB `10.42.0.63` 直接加载 4 款不同架构族社区 GGUF（**零模型特化代码、`fallback=0`、全部 `1.00 MULTI_FULLNET/decode tok`**）：

| 模型（`Q4_K_M`） | 架构与特有结构 | `pp64 / pp256 / pp512` | `pp1024 / pp2048` | **`tg128`**（对比独立引擎） | EVB NPU PPL (`Δ` vs 基线) | 随机 `-bs` 端到端 (`diff=0`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** (`2.54 GiB`) | `qwen35`: 24×GDN+8×FA+Output Gate+Partial IMROPE | **`1,358.1 / 2,047.5 / 2,101.8`** | **`2,004.1 / 1,938.7`** | **`33.62 t/s`**（超独立引擎 `33.45` 及 `v0.6.76` `33.02`） | **`13.1251`** (`+0.05%`) | **`32.3 t/s`** (`29.9→32.3`) |
| **`Llama-3.2-3B-Instruct`** (`1.87 GiB`) | `llama`: **Normal RoPE (`mode=0`) + `rope_freqs`** | **`1,944.5 / 2,946.4 / 2,843.0`** | **`2,625.7 / 2,415.5`** | **`47.59 t/s`** (`+2.9%` vs PR #12) | **`25.9712`** (`+0.01%`) | **`46.1 t/s`** (`43.0→46.1`) |
| **`Qwen2.5-3B-Instruct`** (`1.95 GiB`) | `qwen2`: **QKV F32 Bias + `n_kv_heads=2`** | **`2,048.0 / 2,682.6 / 2,598.7`** | **`2,396.4 / 2,189.1`** | **`47.29 t/s`** (`+2.0%` vs PR #12) | **`18.1838`** (`+0.01%`) | **`43.5 t/s`** (`39.5→43.5`) |
| **`Qwen3-0.6B`** (`372.7 MiB`) | `qwen3`: NEOX RoPE + QK-Norm（40K 上下文） | **`5,630.7 / 7,846.5 / 7,372.8`**（solo `8,307`） | **`6,514.5 / 5,680.8`**（超独立引擎） | **`161.05 t/s`**（超独立引擎 `+10 t/s`） | **`45.2534`** (`-0.38%`) | **`129.4 t/s`** (`110.1→129.4`, `+57.4%` vs 关) |

- **多模态 `llama-mtmd-cli` ViT（1-Template PatchTable + 4 线程 NEON）**：`Qwen3.5-4B + mmproj-BF16.gguf` `384×384` **Cold `134–135 ms`**（对比 `1cc4eef` `392 ms` 提速 **`2.93×`**）、**Warm `69 ms`**（对比 `88 ms` `-21.6%`）、多分辨率切换 `224×224` **`45 ms`**（`vit_fused=3, fallback=0`）。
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

### 2. 零改动 `llama.cpp v1.2.0` 多会话连续合批实测（Stage 3A / PR #13 + PR #15 合流）

64GB CV84X6 真机实测原生 `llama-batched-bench`（`pp=128, tg=64, -c 4096 -b 512 -ub 512 -fa on -ngl 99`），全过程 **`fallback=0`**、每次批解码稳定 **`1.00 次 MULTI_FULLNET`**：

| 模型 / 模式（`Q4_K_M`） | Batch `B` | 总生成吞吐 `S_TG` | 相对 `B=1` 扩展比 | 单流吞吐 | 单流 TPOT | `S_PP` | 峰值 ION |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`**（24×GDN+8×FA，PR #13+15 合流） | `1 → 4 → 8` | **`32.53 → 104.06 → 166.72 tok/s`** | **`5.13×`**（PR #13 `5.16×`） | **`20.84 tok/s`** (`B=8`) | `48.0 ms` | **`1,878.39 tok/s`** | `4,296 MiB` |
| **`Llama-3.2-3B-Instruct`**（Normal RoPE） | `1 → 2 → 4 → 8` | **`46.00 → 88.09 → 163.74 → 288.42 tok/s`** | **`6.27×`** | **`36.05 tok/s`** (`B=8`) | **`27.74 ms`** | **`2,835.25 tok/s`** | `2,991 MiB` |
| `Llama-3.2-3B`（`-pps` 共享前缀 / `-kvu` Unified KV） | `1 → 8` | `44.20 → 260.04` / `43.92 → 170.77 tok/s` | `5.88×` / `3.89×` | `32.51` / `21.35 tok/s` | `30.8 / 46.9 ms` | `2,411 / 1,576 tok/s` | `2,991 MiB` |
| **`Qwen2.5-3B-Instruct`**（QKV Bias + `n_kv=2`） | `1 → 8` | **`42.08 → 267.83 tok/s`** | **`6.36×`** | **`33.48 tok/s`** (`B=8`) | **`29.87 ms`** | **`2,730.44 tok/s`** | `2,749 MiB` |

- **原生 `llama-server -np 8 -cb` HTTP SSE 压测（默认 `--cache-ram` ON, `-c 16384`, `fallback=0`）**：
  - `Qwen3.5-4B`：`B=1→8` `decode_agg` **`30.71 → 53.59 → 85.06 → 124.97 tok/s`**（冷启写缓存 + `--cache-ram` 命中双轮 8/8 并发 Greedy 均 **`EXACT_MATCH`**）；`Llama-3.2-3B`：`B=1→8` `decode_agg` **`42.81 → 79.20 → 139.50 → 221.25 tok/s`**。
- **零串扰、逐位等价与 1,024 MiB NaN 投毒门禁**：
  - 8 路并发 Greedy vs 单流 `B=1`：`Qwen3.5-4B`（`--cache-ram` ON）与 `Llama-3.2-3B`（+ `1,024 MiB` 投毒）均 **8/8 `EXACT_MATCH`**；错峰混合 Prefill+Decode **4/4 `EXACT_MATCH`**；256 位置 logprob 校验 **`top1=256/256, max_abs_err=0.000000, nan=0`**；默认参数 `llama-perplexity`（不传 `-b`，`n_seq=4`）+ `1,024 MiB` 投毒与单流逐位一致（`fallback=0`）。

### 3. 独立引擎 `cv84x6_gguf_run`：`Qwen3.5-4B` 纯文本、多模态 ViT 与双源评测（Stage 1 / Phase 4）

- **纯文本性能（`cap=4096`，EVB 同板对比 `v0.6.76 fused4`）**：冷加载 **`2.466 s`**（`-31.5%`）、Static/Peak ION **`3,200 / 3,467 MiB`**（`-38.0%`）、Prefill `64..2048` 达 **`1,352 / 2,015 / 2,085 / 2,056 / 1,994 tok/s`**、Decode 获 PR #15 NPU 内核反哺升至 **`33.45 tok/s`**（`102.24 GB/s`，92.0% M1 带宽）。
- **多模态 ViT（`mmproj-BF16.gguf`，动态无分桶 5 档分辨率 × 10 组图）**：纯 NPU 耗时 `23.1–428.7 ms`（`224²–1024×768`），中位单 token 余弦 **`0.99971–0.99986`**（0 NaN/Inf），5 项端到端图文问答与 Colab L4 官方 BF16 GT 100% 一致。
- **双维度精度与 70 题客观能力评测**：维度 1（vs Unsloth FP32）`Cos=0.999885 / KL=0.000450 / Top-1=32/32`；维度 2（vs 官方 `Qwen/Qwen3.5-4B` BF16 GT）2,048-token 双语 PPL **`11.649`**（优于 `fused4` `11.807`）、70 题客观自动化评测 **`66/70 (94.3%)` 且与官方 BF16 答案一致率 `70/70 (100.0%)`**。

## 代码架构一览（~30.5k 行纯 C++17 + `stb_image.h` + 评测套件）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与保 Tag 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析、8 核无损分面重排与通用 `dequantize_raw_to_bf16` |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | 64 位 `_u64` `IonBuffer` RAII（Cached `mmap` + `flush/invalidate` + `copy_from/zero_range` DMA 一致性）、`sg_api_multi_fullnet` 4 核协议帧打包 |
| **通用算子与层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 4 核 `dq2`/BF16 矩阵乘、融合 `SwiGLU`、融合 F32 QKV Bias `MultiProj`、层间 `ResidualAdd2+InputRMSNorm`、`M<=8` 16-Lane RMSNorm、多流/Unified-KV/混合批 GQA FA、Chunkwise WY 多槽 GDN |
| **`llama.cpp` 外置后端** | `include/cv84x6/{ggml_backend,ggml_graph_plan}.hpp`, `src/{ggml_backend_cv84x6,ggml_graph_plan}.cpp` | GGML Backend API v3 动态插件 `libggml-cv84x6.so`、零拷贝 Host Buffer、融合 BF16 `GET_ROWS`、全栈 NEON BF16 随机/贪心采样、1-Template ViT、`--cache-ram` 布局同步与纯拓扑 DAG 多流图融合 |
| **视觉编码与独立引擎** | `include/cv84x6/{vision,vision_encoder,tokenizer,engine}.hpp`, `src/{vision,vision_encoder,tokenizer,engine}.cpp` | 零依赖图像解码与 Pillow 等价 Bicubic 缩放、单次 26-group ViT、独立 CLI 引擎 |
| **单测与评测套件** | `tools/*.cpp`, `tests/test_*.cpp`, `tools/eval/*` | 7 组宿主机/板端 CTest（含 `test_ggml_backend` 14 项单测）、32 位点 + PPL + 70 题可复现评测套件 |

## 里程碑状态

- [x] **Phase 1–4**：纯 C++17 ISA/GGUF/运行时底座 → `Qwen3-0.6B` 闭环 → `Qwen3.5-4B` 混合架构 → Chunkwise WY + `Q5_K`/`Q6_K` 拆包 + 70 题双源评测（PR #1, #2, #4, #6）。
- [x] **Stage 1（多模态 ViT + 跨架构通用算子优化）**：动态分辨率 4 核 NPU ViT + 3D M-RoPE + 通用融合算子库，Prefill 突破 `2,085 tok/s`（PR #8）。
- [x] **Stage 2（零改动对接 `llama.cpp` + 跨架构复用与热路径优化）**：外置插件 `libggml-cv84x6.so` 0 行改动对接 `llama.cpp v1.2.0`，零新算子直跑 4 大架构全部 `1.00 MULTI_FULLNET/tok`（PR #10, #12）。
- [x] **Stage 3A（多会话连续合批 Continuous Batching）**：零改动支持 `llama-server -np 8 -cb` 与 `llama-batched-bench`（`B=1..8` 跨架构 GQA + Hybrid GDN + Unified KV + `--cache-ram` + 默认 `llama-perplexity`），8/8 零串扰（PR #13）。
- [x] **Stage 3B（普适性能全面超越独立引擎）**：零拷贝 Host Buffer、融合 BF16 `GET_ROWS`、Cached `mmap` ION、全栈 NEON BF16 随机/贪心采样、1-Template ViT 与层间融合/16-Lane RMSNorm，`Qwen3.5-4B` `tg128 33.62 t/s`、`Qwen3-0.6B` `161.05 t/s`、ViT 冷启 `2.93×`（PR #15）。
- [ ] **Stage 3A+（并发合批权重复用深度优化，进行中）**：推广小批量 `M=2..16` 转置 `sMM2` 满载 64 NPU Lanes 与服务侧批处理提速，对标超越 `tpu-mlir v0.6.76`。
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
./build-llama/bin/llama-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -p 64,256,512,1024,2048 -n 128
./build-llama/bin/llama-perplexity -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -f tools/eval/ppl_corpus.txt

# 多会话连续合批基准与 OpenAI 并发服务（B=1..8 硬件合批，默认 --cache-ram 兼容）
./build-llama/bin/llama-batched-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 4096 -b 512 -ub 512 -npp 128 -ntg 64 -npl 1,2,4,8
./build-llama/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa on -c 16384 -np 8 -cb --port 18080

# 多模态图文问答与全栈 NEON BF16 贪心/随机后端采样
./build-llama/bin/llama-mtmd-cli -m Qwen3.5-4B-Q4_K_M.gguf --mmproj mmproj-BF16.gguf -ngl 99 --image test.png -p "描述图中内容"
./build-llama/bin/llama-cli -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 --backend-sampling --temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05 -p "你好"
```
