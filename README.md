# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取原生 `.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码（零编译栈依赖）**：基于 CV84X6 公开寄存器位域定义直接生成 4 核 BDC/TIU、GDMA、SDMA 与 `MsgSync` 硬件描述符，零 Python/LLVM/MLIR/预编译 `.bmodel` 依赖。
- **零二次量化直通硬件 `dq2`**：利用 CV84X6 `dq2` 原生 BF16 浮点 `scale/zp` 与 `group_size=32`，零二次量化直通 `Q4_K`（`W4-g32`）、`Q5_K`/`Q6_K`/`Q8_0`（`W8-g32`）以及 `Q4_0`/`Q4_1`/`BF16`/`F32`。
- **全 NPU 混合架构支持**：同时覆盖标准 Transformer（`Qwen3` 含 QK-Norm / GQA FlashAttention）与新一代混合架构（`Qwen3.5` 24 层 **Gated DeltaNet 线性注意力** + 8 层 **Gated Full Attention / Partial RoPE**），Decode 阶段全网融合为 **单次 `MULTI_FULLNET`（29/33 groups）** + ARM64 NEON BF16 整型采样。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析 `sg_api_multi_fullnet`（析构仅调 `tpu_kernel_free_module`），`ldd` 零 `libbmrt.so` 依赖。

## EVB（64GB CV84X6）真机实测结果

### 1. `Qwen3.5-4B-Q4_K_M.gguf`（24 层 GDN + 8 层门控 FA）同板 A/B 对比 `v0.6.76 fused4`

测试模型：`unsloth/Qwen3.5-4B-GGUF`（`Qwen3.5-4B-Q4_K_M.gguf`，`2.74 GB`）vs `cv84x6-llm-server v0.6.76` `qwen3.5-4b-128k`（`tpu-mlir` `fused4` BModel，`Intel/Qwen3.5-4B-int4-AutoRound`，同板 `cap=4096`）。

| 指标（4 核 CV84X6，`cap=4096`） | `v0.6.76 fused4`（`tpu-mlir`） | `cv84x6-gguf-jit`（零 MLIR） | 差异（D1 vs `fused4`） |
|---|---:|---:|---:|
| **磁盘占用** | `5,832.1 MB`（含 ViT & `embed_bf16`） | **`2,740.9 MB`**（单 `.gguf`，纯文本） | **`-53.0%`** |
| **冷加载耗时** | `4.260 s` | **`3.791 s`**（8 核并行重排 `2.45 s` + 上传 `1.17 s` + JIT/Patch `0.17 s`） | **`-11.0%`（更快）** |
| **静态 ION 占用** | `5,133.1 MiB` | **`3,634.2 MiB`**（全套压测峰值 `4,144.2 MiB`） | **`-29.2%`（更省）** |
| **Decode (`kv≈64 / 512 / 2048`)** | `33.10 / 33.05 / 32.34 tok/s` | **`29.16 / 28.40 / 27.40 tok/s`** | **`-11.9% / -14.1% / -15.3%`** |
| **Decode Pure-NPU 有效带宽** | — | **`104.22 GB/s`**（`93.8%` M1 屋顶线，Pure-NPU 占 `98.6%`） | 读取 `3,524.4 MB/tok`（`Q5_K/Q6_K→W8` 权重多 `+57.5%`） |
| **Prefill (`64 / 256 / 512 / 2048`)** | `1,109 / 2,054 / 2,478 / 2,741 tok/s` | **`705 / 742 / 742 / 703 tok/s`** | `-36.4%` ~ `-74.4%`（GDN 逐 token 递推 vs Chunkwise WY） |

**三方精度对照（32 标准位点，全词表 `248,320`，以官方 `Qwen/Qwen3.5-4B` BF16 FP32 为统一 Ground Truth）**：

| 对比组 | Mean LogitCos | Mean KL | Top-1 | Top-5 | NaN/Inf |
|---|---:|---:|---:|---:|---:|
| 原生 GGUF FP32（`Q4_K_M` 理论上限）vs BF16 GT | `0.991863` | `0.016673` | `31/32 (96.9%)` | `32/32 (100%)` | `0` |
| **`cv84x6-gguf-jit` NPU vs BF16 GT** | **`0.991608`** | **`0.017697`（`-49.4%`）** | **`31/32 (96.9%)`** | **`32/32 (100%)`** | **`0`** |
| `v0.6.76 fused4` NPU vs BF16 GT | `0.982303` | `0.035003` | `30/32 (93.8%)` | `32/32 (100%)` | `0` |
| **NPU 还原度：`cv84x6-gguf-jit` vs 原生 GGUF FP32** | **`0.999877`** | **`0.000518`** | **`32/32 (100.0%)`** | **`32/32 (100%)`** | **`0`** |

> 另通过 1,024 MiB `0x7FFF7FFF` NaN 投毒 ION 重载测试（32/32 全通、0 NaN）、中英文 300-token 生成、`--think`/`--no-think` 切换及多轮状态记忆实测。

### 2. `Qwen3-0.6B-Q4_K_M.gguf`（28 层标准 Transformer）基线与回归

| 指标（`max_seq=2048`） | 实测结果 | 说明 |
|---|---:|---|
| **冷加载耗时** | **`0.755–0.862 s`** | 8 核并行重排 + 28 层 CMD Patching |
| **静态 ION 占用** | **`696.83 MiB`** | — |
| **端到端 Decode** | **`137.1–143.0 tok/s`** | 单次 29-group `MULTI_FULLNET`，纯 NPU 有效带宽 `76.0 GB/s` |
| **稳态 Prefill** | **`4,811–5,323 tok/s`** | `64 / 256 / 512` tokens |
| **全 28 层精度（6 组 Prompt）** | **`LogitCos avg = 0.99980`，Greedy Top-1 `92/93 (98.92%)`** | `0 NaN/Inf`，多轮与 256-token 生成流畅准确 |

## 代码架构一览（~12.8k 行纯 C++17）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析（Qwen3 + Qwen3.5）、`Q4_K→W4-g32` / `Q5_K,Q6_K,Q8_0,F32→W8-g32` 8 核并行无损重排 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | `IonBuffer` RAII（含 `zero()` 防脏显存）、`sg_api_multi_fullnet` 4 核协议帧打包与多 `cmd_group` 融合上传 |
| **算子与混合层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 4 核 `dq2` 矩阵乘、`RMSNorm/QK-Norm`、纯 `sAR` FP32 `exp/sigmoid/softplus`、融合 `Gated FA + Partial RoPE + Online FlashAttention`、全 4 核 `GDN`（因果 `conv1d` + 持久状态 + FP32 Gated Delta Rule + `RMSNormGated`）、`SwiGLU`、`lm_head` 与 28/32 层原地 Patch |
| **Tokenizer 与引擎** | `include/cv84x6/{tokenizer,engine}.hpp`, `src/{tokenizer,engine}.cpp` | 零依赖 GPT-2/Qwen BPE Tokenizer、混合 GDN+FA 持久化状态、`kv_bucket` 缓存与 NEON BF16 整型 ArgMax |
| **CLI 与单测** | `tools/{cv84x6_gguf_run,evb_verify_m1,evb_verify_m2,host_eval_ref}.cpp`, `tests/test_*.cpp` | 端到端对话/基准/对拍 CLI 与宿主机/板端全量单测 |

## 里程碑状态

- [x] **Phase 1（M1）**：纯 C++17 ISA 编码器 + GGUF v3 解析重排 + 裸 `bmlib` 运行时 + 任意 `(M, K, N)` 4 核 `dq2` 指令流 JIT（PR #1）。
- [x] **Phase 2（M2 + M3）**：4 核单层全算子 + 28 层 CMD Patching + 零依赖 BPE + `Qwen3-0.6B-Q4_K_M.gguf` 端到端闭环（PR #2）。
- [x] **Phase 3（`Qwen3.5-4B` 混合架构）**：全 4 核 NPU GDN + Gated FA / Partial RoPE + NEON BF16 ArgMax + EVB 同板 A/B 性能与三方精度对照（PR #4）。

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

# Qwen3.5-4B / Qwen3-0.6B 端到端对话、思考开关、多轮、基准与精度对拍
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --prompt "17 * 23 + 9 等于多少？" --no-think --max-tokens 128
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --prompt "17 * 23 + 9 等于多少？" --think --max-tokens 256
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --turn "记住我叫Alice，幸运质数是97。" --turn "我叫什么？幸运质数乘以2是多少？"
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --bench
```

## 后续可优化方向

1. **Prefill GDN 提速（追平 `fused4` 的 `2,000+ tok/s`）**：在不改权重格式的前提下，将 4 核 GDN Prefill 由逐 token 递推升级为 **Chunkwise WY 矩阵化形式**（支持 `chunk=256/512`）。
2. **Decode `Q5_K`/`Q6_K` 体积与带宽压缩**：为 `Q5_K`/`Q6_K` 补齐 5/6-bit LMEM 在线拆包算子，减少 `W8-g32` 展开带来的额外读取量（预计 Decode 可从 `29.2 tok/s` 进一步提升至 `~33–36 tok/s`）。
3. **更大模型与多架构扩展**：扩展 `Qwen3.5-9B`、`Qwen3-8B`、`Llama3`、`MoE`（`Qwen3.6-35B-A3B`）及多模态 ViT 分支。
