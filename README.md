# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取原生 `.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码（零编译栈依赖）**：基于 CV84X6 公开寄存器位域定义直接生成 4 核 BDC/TIU、GDMA、SDMA 与 `MsgSync` 硬件描述符，零 Python/LLVM/MLIR/预编译 `.bmodel` 依赖。
- **零二次量化直通硬件 `dq2`**：直接利用 CV84X6 `dq2` 原生 BF16 浮点 `scale/zp` 与 `group_size=32`，零二次量化运行 `Q4_K`（`W4-g32`）与 `Q6_K`（`W8-g32`）以及 `Q4_0`/`Q4_1`/`Q8_0`/`BF16`。
- **Weight-as-Input + CMD Patching 融合单发射**：仅现场生成极少层模板（~1 ms），通过 `PatchTable` 几微秒内原地改写 GDMA 45-bit 地址展开全网 28 层，Decode 阶段 **每 token 仅 1 次 `MULTI_FULLNET`（29 groups）发射**，彻底绕开逐算子 ~91 µs 发射墙。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析 `sg_api_multi_fullnet`（析构仅调用 `tpu_kernel_free_module`），`ldd` 零 `libbmrt.so` 依赖。

## EVB（64GB CV84X6）端到端实测结果

测试模型：原生 `Qwen3-0.6B-Q4_K_M.gguf`（378.3 MiB，28 层，168 个 `Q4_K` + 28 个 `Q6_K` 线性层 + tied `Q6_K` `151,936×1024` 词表，`max_seq=2048`）。

### 1. 关键指标汇总

| 指标 | 实测结果 | 说明 |
|---|---:|---|
| **冷加载总耗时** | **`0.862 s`** | mmap 解析 `3.9 ms` + 8 核 ARM 并行重排 `532.1 ms`（隐藏 Tokenizer `175.9 ms`）+ ION 上传 `297.4 ms` + JIT & 28 层 Patch **`28.5 ms`** |
| **静态 ION 占用（`max_seq=2048`）** | **`696.83 MiB`** | 28 层权重 `290.8 MiB` + `lm_head` `166.9 MiB` + KV Cache `224.0 MiB` + CMD/暂存 `15.1 MiB` |
| **端到端 Decode 速率** | **`143.03 tok/s`** | `6.99 ms/tok`，**每 token 仅 1 次 `MULTI_FULLNET`（29 groups）**，其中纯 NPU 占 `90.3%`（`6.314 ms/tok`） |
| **纯 NPU 有效权重带宽** | **`76.02 GB/s`**（0.6B 全网）<br>**`111.1 GB/s`**（`4096×12288` 大矩阵） | 0.6B 端到端有效带宽 `68.65 GB/s`；大矩阵 `4096×4096` 实测 `93.7 GB/s`、`4096×12288` 实测 `111.1 GB/s` |
| **稳态 Prefill 吞吐（TTFT）** | **`5,084 tok/s`** (`64` tok, `12.59 ms`)<br>**`5,323 tok/s`** (`256` tok, `48.10 ms`)<br>**`4,811 tok/s`** (`512` tok, `106.41 ms`) | `prefill_chunk = 64`，多块在线 FlashAttention 持久化写入 ION KV Cache |
| **全 28 层精度对齐（vs FP32/GGUF 原生参考）** | **`LogitCos avg = 0.99980`**（min `0.9953`）<br>**Greedy Top-1 = `92/93` (`98.92%`)** | 6 条中英/常识/数学/代码 Prompt 全程 `0 NaN / 0 Inf`，多轮上下文记忆与 256-token 连续生成流畅自然、正常 EOS 停机 |
| **硬件健康与单测** | **`mbox fails = 0`，退出 `ION = 0 B`** | 宿主机 GCC Release + ASan/UBSan/LSan 5/5 suites（24/24 用例）零警告零泄漏；EVB CTest 5/5 PASS |

### 2. 代码架构一览（共 ~10.6k 行纯 C++17）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析、`Q4_K→dq2 W4-g32` / `Q6_K→W8-g32` 8 核并行无损重排 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | `IonBuffer` RAII、`sg_api_multi_fullnet` 4 核协议帧打包与多 `cmd_group` 融合上传 |
| **算子与层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 4 核 `dq2` 矩阵乘、`RMSNorm/QK-Norm`、纯 `sAR` FP32 `exp`、融合 `NEOX RoPE + KV Cache + GQA Online FlashAttention`、`SwiGLU`、`Residual Add`、`lm_head` 与 28 层原地 Patch |
| **Tokenizer 与引擎** | `include/cv84x6/{tokenizer,engine}.hpp`, `src/{tokenizer,engine}.cpp` | 零依赖 GPT-2/Qwen BPE Tokenizer、动态 `kv_bucket` 缓存、持久化多轮 KV Cache 与 Greedy/Top-p 采样 |
| **CLI 与单测** | `tools/{cv84x6_gguf_run,evb_verify_m1,evb_verify_m2}.cpp`, `tests/test_*.cpp` | 端到端对话/基准/对拍 CLI 与宿主机/板端全量单测 |

## PoC 里程碑状态

- [x] **Phase 1（M1）**：纯 C++17 ISA 编码器 + GGUF v3 解析重排 + 裸 `bmlib` 运行时 + 任意 `(M, K, N)` 4 核 `dq2 W4-g32/W8-g32` 指令流 JIT（PR #1）。
- [x] **Phase 2（M2 + M3）**：4 核单层全算子融合单发射 + 8 核并行加载 + 28 层 CMD Patching（29 groups / token）+ 零依赖 BPE Tokenizer + `Qwen3-0.6B-Q4_K_M.gguf` 端到端对话闭环（PR #2）。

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

# 端到端对话 / 多轮 / 基准 / 28 层精度对拍
./build-evb/cv84x6_gguf_run Qwen3-0.6B-Q4_K_M.gguf --prompt "你好！" --max-tokens 128
./build-evb/cv84x6_gguf_run Qwen3-0.6B-Q4_K_M.gguf --turn "第一轮" --turn "第二轮" --max-tokens 128
./build-evb/cv84x6_gguf_run Qwen3-0.6B-Q4_K_M.gguf --bench
./build-evb/cv84x6_gguf_run Qwen3-0.6B-Q4_K_M.gguf --verify-ref --verify-steps 16
```

## 后续扩展方向

1. **更大参数规模与通用架构**：验证 `Qwen3-4B / 8B`、`Llama3`、`Qwen2.5`（补可选 Linear Bias `sAR::Add` 与无 QK-Norm 开关），实测大矩阵尺度下逼近 `95–110 GB/s` 的端到端 tok/s。
2. **吞吐与首字再优化**：ARM 侧 `lm_head` 改 BF16 整型/SIMD Argmax 或片上 4 核 Argmax（预计再省 ~`0.45 ms/tok`）；Prefill 跨 `(M, kv_bucket)` 单模板原地 Patch 压缩冷首包耗时；`Q6_K` 可选 6-bit LMEM 位拆包节省权重显存与带宽。
3. **前沿架构扩展**：按需补齐 `MoE`（Router Top-K + 稀疏专家权重 Patch）、`GDN` 线性注意力与 `Continuous Batching`。
