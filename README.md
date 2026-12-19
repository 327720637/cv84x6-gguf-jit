# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取原生 `.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码（零编译栈依赖）**：基于 CV84X6 公开寄存器位域定义直接生成 4 核 BDC/TIU、GDMA、SDMA 与 `MsgSync` 硬件描述符，零 Python/LLVM/MLIR/预编译 `.bmodel` 依赖。
- **零二次量化直通 + 分面在线位解包**：利用 CV84X6 `dq2` 原生 BF16 浮点 `scale/zp`，零二次量化直通 `Q4_K`（`W4-g32`）、`Q5_K`（**`W5-g32` 分面紧致打包 + LMEM 32B EU 对齐在线位拆包**）、`Q6_K`（**`W6-g16` 原生保留 `g=16` 双 BF16 scale + LMEM 在线位拆包**）、`Q8_0`（`W8-g32`）以及 `Q4_0`/`Q4_1`/`BF16`/`F32`。
- **全 4 核 NPU 混合架构 & Chunkwise WY 矩阵化 Prefill**：同时覆盖标准 Transformer（`Qwen3` 含 QK-Norm / GQA FlashAttention）与新一代混合架构（`Qwen3.5` 24 层 **Gated DeltaNet 线性注意力** + 8 层 **Gated Full Attention / Partial RoPE**）。Prefill 采用 **4 核 Chunkwise WY 矩阵化 GDN（`C=64`，分块递归三角求逆 $A=(I+L)^{-1}$）+ 大块 `Tm`（最大 512）分块**；Decode 全网融合为 **单次 `MULTI_FULLNET`（29/33 groups）** + ARM64 NEON BF16 整型采样。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析 `sg_api_multi_fullnet`（析构仅调 `tpu_kernel_free_module`），`ldd` 零 `libbmrt.so` 依赖。

## EVB（64GB CV84X6）真机实测结果

### 1. `Qwen3.5-4B-Q4_K_M.gguf`（24 层 GDN + 8 层门控 FA）同板三列性能对比

测试对象：`unsloth/Qwen3.5-4B-GGUF`（`Qwen3.5-4B-Q4_K_M.gguf`，`2.55 GiB` / `2.74 GB`，`5.193 bpw` 混合位宽）vs `cv84x6-llm-server v0.6.76` `qwen3.5-4b-128k`（`tpu-mlir` `fused4` BModel，`Intel/Qwen3.5-4B-int4-AutoRound`，统一 `W4-g128`），同日同板 EVB `10.42.0.63`、`cap=4096` 实测：

| 指标（4 核 CV84X6，`cap=4096`） | ① 优化前基线（无 WY / `chunk64` / `W8`） | ② **优化后 `cv84x6-gguf-jit`**（WY+`chunk512`+`W5/W6`） | ③ `v0.6.76 fused4`（`tpu-mlir`） | ② vs ① 增益 | ② vs ③ 对比 |
|---|---:|---:|---:|---:|---:|
| **磁盘模型体积** | `2.55 GiB`（单 `.gguf`） | **`2.55 GiB`**（单 `.gguf`，纯文本） | `5.3 GiB`（含 `embed_bf16` & ViT） | 持平 | **`-51.9%`** |
| **冷加载总耗时** | `3.848 s` | **`2.430 s`**（repack `-50.5%`） | `3.600 s` | **`-36.9%`** | **`-32.5%`（更快）** |
| **Static ION / Peak ION** | `3,631 / 4,067 MiB` | **`3,200 / 3,470 MiB`** | `5,159 / 5,167 MiB` | **`-432 / -597 MiB`** | **`-38.0% / -32.8%`** |
| **Prefill 64**（warm p50 / cold TTFT） | `743.8 tok/s` (`86.0 / 86.3 ms`) | **`1,243.0 tok/s`** (`51.5 / 90.7 ms`) | `755.0 tok/s` (`84.8 / 83.8 ms`) | **`+67.1%`** | **`+64.6%`（反超）** |
| **Prefill 256**（warm p50 / cold TTFT） | `783.0 tok/s` (`326.9 / 596.7 ms`) | **`1,778.5 tok/s`** (`143.9 / 205.0 ms`) | `1,262.9 tok/s` (`202.7 / 204.1 ms`) | **`+127.1%`** | **`+40.8%`（反超）** |
| **Prefill 512**（warm p50 / cold TTFT） | `781.7 tok/s` (`655.0 / 785.4 ms`) | **`1,863.4 tok/s`** (`274.8 / 275.1 ms`) | `1,359.1 tok/s` (`376.7 / 381.8 ms`) | **`+138.4%`** | **`+37.1%`（反超）** |
| **Prefill 1024**（warm p50 / cold TTFT） | `778.4 tok/s` (`1315.5 / 1497.3 ms`) | **`1,856.7 tok/s`** (`551.5 / 749.6 ms`) | `1,407.1 tok/s` (`727.7 / 737.6 ms`) | **`+138.5%`** | **`+32.0%`（反超）** |
| **Prefill 2048**（warm p50 / cold TTFT） | `767.4 tok/s` (`2668.8 / 2859.3 ms`) | **`1,784.9 tok/s`** (`1147.4 / 1441.6 ms`) | `1,390.1 tok/s` (`1473.3 / 1483.2 ms`) | **`+132.6%`** | **`+28.4%`（反超）** |
| **Decode `kv~64`**（E2E / 纯 NPU） | `28.68 tok/s` (`34.87 / 33.91 ms`) | **`32.34 tok/s`** (`30.92 / 30.03 ms`) | `32.53 tok/s` (`30.74 ms`) | **`+12.8%`** | **`99.4%`（差 `0.18 ms`）** |
| **Decode `kv~512`**（E2E / 纯 NPU） | `28.40 tok/s` (`35.21 / 34.14 ms`) | **`32.21 tok/s`** (`31.04 / 30.15 ms`) | `32.44 tok/s` (`30.83 ms`) | **`+13.4%`** | **`99.3%`（差 `0.21 ms`）** |
| **Decode `kv~2048`**（E2E / 纯 NPU） | `27.64 tok/s` (`36.19 / 35.10 ms`) | **`30.87 tok/s`** (`32.40 / 30.99 ms`) | `31.79 tok/s` (`31.46 ms`) | **`+11.7%`** | **`97.1%`（差 `0.94 ms`）** |

> 独立消融证实：`Q5_K`（`-283 MB` / `-2.27 ms`）、`Q6_K` 层权重（`-98 MB` / `-0.81 ms`）、`Q6_K lm_head`（`-159 MB` / `-1.33 ms`）与 Chunkwise WY Prefill 在 Decode、Prefill、冷加载和 ION 上均为**严格正收益**，全部默认开启（优化后 Decode 权重读量降至 `2,984.8 MB/tok`，纯 NPU 有效带宽 `99.40 GB/s`）。Layer 0 GDN `M=64/256/512` 单层 Chunkwise WY 实测 `cos=0.999971–0.999977`、`state_cos=0.999981–0.999987`、`0 NaN/Inf`。

### 2. 双维度精度、2,048-token 真实 PPL 与 70 题客观能力评测

#### 维度 1：NPU 引擎相对各自上游 FP32 源的还原度（32 标准位点，全词表 `248,320`）

| 对比组（NPU vs 各自上游 FP32 源） | Mean LogitCos | Min LogitCos | Mean KL | Top-1 | Top-5 Overlap | 2048-tok ΔPPL | NaN/Inf |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0.6.76 fused4` vs `Intel AutoRound FP32` | `0.999884` | `0.999741` | `0.000529` | `32/32 (100%)` | `98.1%` | `+0.39%` | `0/0` |
| `cv84x6-gguf-jit`（优化前）vs `Unsloth Q4_K_M FP32` | `0.999877` | `0.999514` | `0.000518` | `32/32 (100%)` | `95.6%` | — | `0/0` |
| **`cv84x6-gguf-jit`（WY+W5+W6）vs `Unsloth Q4_K_M FP32`** | **`0.999885`** | **`0.999446`** | **`0.000450`** | **`32/32 (100%)`** | **`97.5%`** | **`+0.39%`** | **`0/0`** |

#### 维度 2：锚定官方 `Qwen/Qwen3.5-4B` BF16 GT 的数值精度、真实 PPL 与 70 题客观能力对比

| 模型 / 引擎 | 32-Pos Mean Cos | 32-Pos Mean KL | 32-Pos Top-1 / Top-5 | **2,048-tok 连续双语 PPL** | **70 题客观能力总分** | **与官方 BF16 答案一致率** |
|---|---:|---:|---:|---:|---:|---:|
| **官方 `Qwen/Qwen3.5-4B` BF16**（GT 标尺） | `1.000000` | `0.000000` | `32/32` / `100%` | **`11.176`**（基准） | **`66/70 (94.3%)`** | `70/70 (100.0%)` |
| `Intel/Qwen3.5-4B-int4-AutoRound`（PyTorch FP32） | `0.982331` | `0.031820` | `29/32` / `86.9%` | `11.762`（`+5.24%`） | — | — |
| `v0.6.76 fused4`（EVB NPU，`tpu-mlir`） | `0.982326` | `0.034723` | `29/32` / `86.9%` | `11.807`（`+5.65%`） | `65/70 (92.9%)` | `67/70 (95.7%)` |
| `unsloth/Qwen3.5-4B-Q4_K_M.gguf`（PyTorch FP32） | `0.991863` | `0.016673` | `31/32` / `90.0%` | `11.604`（`+3.83%`） | — | — |
| **`cv84x6-gguf-jit` 优化后（EVB NPU）** | **`0.991510`** | **`0.018310`** | **`31/32` / `91.2%`** | **`11.649`（`+4.24%`）** | **`66/70 (94.3%)`** | **`70/70 (100.0%)`** |

> 70 题客观自动评测明细（同 Greedy、同 token ID、`tools/eval/` 可一键复现）：数学推理 24 题（`gguf-jit 24/24` vs `fused4 23/24` vs `BF16 24/24`）、中英四选一 MCQ 28 题（三方均为 `24/28`，`gguf-jit` 选项与 BF16 `28/28` 完全一致，`fused4` 出现 2 题偏离）、Python 沙箱 `assert` 真执行 12 题（三方均 `12/12`）、2K/4K NIAH 6 题（三方均 `6/6`）。另通过 1,024 MiB `0x7FFF7FFF` NaN 投毒重载测试（`32/32` 位点 `max_abs_diff=0`、`bit_exact=True`）。

### 3. `Qwen3-0.6B-Q4_K_M.gguf`（28 层标准 Transformer）零回归实测

| 指标（`max_seq=2048`，受惠 `Q6_K` 在线解包） | 实测结果 | 说明 |
|---|---:|---|
| **冷加载耗时** | **`0.553 s`** | 较优化前 `0.755–0.862 s` 再降 ~27% |
| **Static ION 占用** | **`652.57 MiB`** | 较优化前 `696.83 MiB` 省 `44.3 MiB` |
| **端到端 Decode (`kv~64`)** | **`147.96 tok/s`** | 单次 29-group `MULTI_FULLNET` |
| **稳态 Prefill (`256`)** | **`5,842.8 tok/s`** | 较优化前 `5,323 tok/s` 提升 `+9.8%` |
| **全 28 层精度（6 组 Prompt）** | **`min_LogitCos=0.998394`，Greedy Top-1 `92/93 (98.92%)`** | `0 NaN/Inf`，`evb_verify_m1/m2` 全通 |

## 代码架构一览（~14.2k 行纯 C++17 + 可复现评测套件）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析（Qwen3 + Qwen3.5）、`Q4_K→W4-g32` / `Q5_K→W5-g32` / `Q6_K→W6-g16` / `Q8_0→W8-g32` 8 核并行无损分面重排 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | `IonBuffer` RAII（含 `zero()` 防脏显存）、`sg_api_multi_fullnet` 4 核协议帧打包与多 `cmd_group` 融合上传 |
| **算子与混合层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 4 核 `dq2` 矩阵乘（含 `W5/W6` 32B EU 对齐 LMEM 在线拆包、大 `Tm<=512` 单 K 优先分块）、`RMSNorm/QK-Norm`、纯 `sAR` FP32 `exp/sigmoid/softplus`、融合 `Gated FA + Partial RoPE + Online FlashAttention`、全 4 核 `GDN`（Decode 逐 token + Prefill Chunkwise WY 分块递归三角求逆）、`SwiGLU`、`lm_head` 与 28/32 层原地 Patch |
| **Tokenizer 与引擎** | `include/cv84x6/{tokenizer,engine}.hpp`, `src/{tokenizer,engine}.cpp` | 零依赖 GPT-2/Qwen BPE Tokenizer、混合 GDN+FA 持久化状态、`kv_bucket` 缓存与 NEON BF16 整型 ArgMax |
| **CLI、单测与评测套件** | `tools/*.cpp`, `tests/test_*.cpp`, `tools/eval/*` | 端到端对话/基准/PPL/批量评测 CLI、宿主机/板端单测、32 位点精度 + 2,048-tok PPL + 70 题客观自动评测套件 |

## 里程碑状态

- [x] **Phase 1（M1）**：纯 C++17 ISA 编码器 + GGUF v3 解析重排 + 裸 `bmlib` 运行时 + 任意 `(M, K, N)` 4 核 `dq2` 指令流 JIT（PR #1）。
- [x] **Phase 2（M2 + M3）**：4 核单层全算子 + 28 层 CMD Patching + 零依赖 BPE + `Qwen3-0.6B-Q4_K_M.gguf` 端到端闭环（PR #2）。
- [x] **Phase 3（`Qwen3.5-4B` 混合架构）**：全 4 核 NPU GDN + Gated FA / Partial RoPE + NEON BF16 ArgMax + EVB 同板 A/B 性能与三方精度对照（PR #4）。
- [x] **Phase 4（选项 1 性能优化 + 双源能力评测）**：4 核 Chunkwise WY 矩阵化 GDN Prefill（反超 `v0.6.76 fused4` `+28%~+65%`）+ `Q5_K`/`Q6_K` 分面 LMEM 在线位解包（Decode `32.34 tok/s`、冷加载 `2.43s`、ION `-38%`）+ 双维度 32 位点精度 / 2,048-tok PPL / 70 题客观自动化评测闭环（PR #6）。

## 构建与运行

### 宿主机单测（无 `bmlib` 依赖）

```bash
# Release
cmake -S . -B build-host-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-host-release -j8
ctest --test-dir build-host-release --output-on-failure

# Debug + ASan / UBSan / LSan
cmake -S . -B build-host-asan -DCMAKE_BUILD_TYPE=Debug -DCV84X6_ENABLE_SANITIZERS=ON
cmake --build build-host-asan -j8
ASAN_OPTIONS=detect_leaks=1:strict_string_checks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-host-asan --output-on-failure
```

### EVB（aarch64，仅链接 `libbmlib.so.0`）

```bash
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release -DCV84X6_ENABLE_BMLIB=ON
cmake --build build-evb -j8
ctest --test-dir build-evb --output-on-failure

# Qwen3.5-4B / Qwen3-0.6B 端到端对话、基准、PPL 与批量评测
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --prompt "17 * 23 + 9 等于多少？" --no-think --max-tokens 128
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --bench
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --eval-ppl tools/eval/ppl_tokens.txt
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --batch-eval tools/eval/capability_prompts.tsv out_gguf.tsv

# 消融开关（默认全部启用最优配置：WY + chunk=512 + Q5_K/Q6_K 在线解包）
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --bench --prefill-chunk 64 --no-wy-prefill --no-q5k-unpack --no-q6k-unpack --no-q6k-lmhead
```

## 后续方向

1. **更大模型与多架构扩展**：扩展 `Qwen3.5-9B`、`Qwen3-8B`、`Llama3`、MoE 架构（`Qwen3.6-35B-A3B`）及长上下文（`32K/128K`）与连续批处理。
2. **薄 `ggml-cv84x6` Graph-JIT 后端对接 `llama.cpp`**：以本仓 Graph-JIT 核心作为底层执行引擎（`libcv84x6_jit`），对外提供薄 `ggml_backend_graph_compute` 接口，兼得 `llama.cpp` / Ollama 生态与 CV84X6 4 核 `100+ GB/s` 硬件屋顶线。
3. **Prefill 深度压榨与多模态**：探索 `ffn_gate`/`ffn_up` 权重拼接单次发射与 `dq2`/`sMM2` 流水重叠，按需补齐静态/JIT ViT 视觉分支。
