# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取 `.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码**：基于 CV84X6 公开寄存器位域定义（BDC/TIU、GDMA、SDMA、MsgSync），不依赖 Python/LLVM/MLIR 编译栈。
- **零二次量化直通 `dq2`**：直接利用 CV84X6 硬件 `dq2` 原生浮点 BF16 `scale/zp` 与 `group_size=32`，零二次量化运行 GGUF `Q4_K` / `Q4_0` / `Q4_1` / `Q8_0` 等格式。
- **Weight-as-Input + CMD Patching**：静态生成单层 4 核连续硬件指令模板，加载时仅按层 Patch GDMA 45-bit 地址展开全模型，兼顾秒级加载与高带宽利用率。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析并调用板端内置 `sg_api_multi_fullnet`。

## PoC 阶段规划（目标模型：`Qwen3-0.6B-Q4_K_M.gguf`）

- [x] **Phase 1（M1）**：纯 C++17 CV84X6 ISA 编码器 + GGUF v3 解析与 `Q4_K`/`Q6_K` 权重重排 + 裸 `bmlib` `MULTI_FULLNET` 运行时 + 任意 `(M, K, N)` 4 核 `dq2 W4-g32`（及 `W8-g32`）指令流生成器。
- [x] **Phase 2（M2 + M3）**：4 核 `RMSNorm`（含 QK-Norm）、`NEOX RoPE`、`GQA Online FlashAttention` + 持久化 ION KV Cache、`SwiGLU`、`Residual Add` 单层单发射编排；8 核 ARM 并行重排、28 层 CMD Patching 融合单发射（29 groups / token）、纯 C++17 BPE Tokenizer 与端到端 CLI `cv84x6_gguf_run`。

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
