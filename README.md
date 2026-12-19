# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取 `.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码**：基于 CV84X6 公开寄存器位域定义（BDC/TIU、GDMA、SDMA、MsgSync），不依赖 Python/LLVM/MLIR 编译栈。
- **零二次量化直通 `dq2`**：直接利用 CV84X6 硬件 `dq2` 原生浮点 BF16 `scale/zp` 与 `group_size=32`，零二次量化运行 GGUF `Q4_K` / `Q4_0` / `Q4_1` / `Q8_0` 等格式。
- **Weight-as-Input + CMD Patching**：静态生成单层 4 核连续硬件指令模板，加载时仅按层 Patch GDMA 45-bit 地址展开全模型，兼顾秒级加载与高带宽利用率。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析并调用板端内置 `sg_api_multi_fullnet`。

## PoC 阶段规划（目标模型：`Qwen3-0.6B-Q4_K_M.gguf`）

- [ ] **Phase 1（M1）**：纯 C++17 CV84X6 ISA 编码器 + GGUF v3 解析与 `Q4_K`/`Q6_K` 权重重排 + 裸 `bmlib` `MULTI_FULLNET` 运行时 + 任意 `(M, K, N)` 4 核 `dq2 W4-g32`（及 `W8-g32`）指令流生成器；EVB 实测 `Qwen3-0.6B-Q4_K_M.gguf` 真实权重矩阵 `cos >= 0.9995`、带宽 `>= 90 GB/s`。
- [ ] **Phase 2（M2 + M3）**：补齐单 Transformer Layer 全部 4 核算子生成器（RMSNorm/QK-Norm、RoPE、GQA FlashAttention + KV Cache、SwiGLU、Residual Add）→ 单次 `MULTI_FULLNET` 跑通第 0 层（`cos >= 0.999`）→ CMD Patching 展开 28 层 + `embed`/`lm_head` + 采样循环，EVB 端到端零 `tpu-mlir` 连续生成 128+ tokens（加载 `< 2 s`，与 `llama.cpp` Top-1 一致率 `>= 90%`，实测 tok/s 对比 `fused4` 基线）。
