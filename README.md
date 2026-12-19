# cv84x6-gguf-jit

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎实验仓库：**不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件**，在板端直接读取原生 `.gguf` 与多模态 `mmproj-BF16.gguf` 模型文件、现场生成 4 核 TIU/GDMA 硬件指令流并通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 本仓库为独立探索项目，与 `zzttzzmyswy/cv84x6-llm-server` 及 `zzttzzmyswy/tpu-mlir` 完全隔离。

## 核心技术路线（Route D1）

- **纯 C++17 硬件描述符编码（零编译栈依赖）**：基于 CV84X6 公开寄存器位域定义直接生成 4 核 BDC/TIU、GDMA、SDMA 与 `MsgSync` 硬件描述符，零 Python/LLVM/MLIR/预编译 `.bmodel` 依赖。
- **零二次量化直通 + 分面在线位解包**：利用 CV84X6 `dq2` 原生 BF16 浮点 `scale/zp`，零二次量化直通 `Q4_K`（`W4-g32`）、`Q5_K`（`W5-g32` 分面紧致打包 + LMEM 32B EU 对齐在线位拆包）、`Q6_K`（`W6-g16` 原生保留 `g=16` 双 BF16 scale + LMEM 在线位拆包）、`Q8_0`（`W8-g32`）以及 `Q4_0`/`Q4_1`/`BF16`/`F32`。
- **全 4 核 NPU 通用跨架构融合算子库**：
  - 通用片上 LMEM 融合双投影 `emit_dq2_fused_swiglu_4core`（`gate+up+SwiGLU` 零中间 DDR 往返）、通用共享输入多投影 `emit_dq2_multi_matmul_4core`、通用 **K-Outer Resident-Y** 多 K 分块、融合 `emit_residual_rmsnorm_4core`、双缓冲 `B_kv=256` GQA FlashAttention；
  - 4 核 **Chunkwise WY 矩阵化 GDN Prefill**（`C=64`，分块递归三角求逆 $A=(I+L)^{-1}$）+ 跨架构有界 LRU 计划缓存（支持 `cap=4096/8192/32768`）；
  - 4 核 **通用动态分辨率 Vision Transformer（ViT）算子族**：`emit_bf16_matmul_4core`（支持 FP32 累加 / Bias / `GELU(tanh)` / `GELU(erf)` / Residual Add）、`emit_layernorm_4core` / `emit_residual_layernorm_4core`、`emit_pos_embed_bilinear_4core`（2D 可分离双线性插值）、`emit_vision_attention_4core`（2D NEOX RoPE + 双向双缓冲 FlashAttention）、单次 26-group `MULTI_FULLNET` 发射与 LLM **3D 交错 M-RoPE**。
- **仅链接 `libbmlib.so.0`**：通过规范接口 `tpu_kernel_load_module_file_key(..., "libfirmware_core.so", 19)` 解析 `sg_api_multi_fullnet`（析构仅调 `tpu_kernel_free_module`），`ldd` 零 `libbmrt.so` 依赖。

## EVB（64GB CV84X6）真机实测结果

### 1. `Qwen3.5-4B-Q4_K_M.gguf`（24 层 GDN + 8 层门控 FA）同板纯文本性能对比

测试对象：`unsloth/Qwen3.5-4B-GGUF`（`Qwen3.5-4B-Q4_K_M.gguf`，`2.55 GiB`，`5.193 bpw` 混合位宽）vs `cv84x6-llm-server v0.6.76` `qwen3.5-4b-128k`（`tpu-mlir` `fused4` BModel，`Intel/Qwen3.5-4B-int4-AutoRound`，统一 `W4-g128`），EVB `10.42.0.63`、`cap=4096` 实测：

| 指标（4 核 CV84X6，`cap=4096`） | Phase 4（WY+W5/W6 基线） | **Stage 1（通用跨架构融合优化）** | `v0.6.76 fused4`（`tpu-mlir`） | Stage 1 vs Phase 4 |
|---|---:|---:|---:|---:|
| **冷加载总耗时** | `2.430 s` | **`2.466 s`** | `3.600 s` | 持平（较 `fused4` `-31.5%`） |
| **Static ION / Peak ION** | `3,200 / 3,470 MiB` | **`3,200 / 3,467 MiB`** | `5,159 / 5,167 MiB` | **`-3.4 MiB`**（较 `fused4` `-38.0%`） |
| **Prefill 64**（warm p50） | `1,243.0 tok/s` | **`1,347.3 tok/s`** | `755.0 tok/s` | **`+8.4%`** |
| **Prefill 256**（warm p50） | `1,778.5 tok/s` | **`2,009.9 tok/s`** | `1,262.9 tok/s` | **`+13.0%`** |
| **Prefill 512**（warm p50） | `1,863.4 tok/s` | **`2,085.0 tok/s`** | `1,359–1,796 tok/s` | **`+11.9%`** |
| **Prefill 1024**（warm p50） | `1,856.7 tok/s` | **`2,054.4 tok/s`** | `1,407.1 tok/s` | **`+10.6%`** |
| **Prefill 2048**（warm p50） | `1,784.9 tok/s` | **`1,978.8 tok/s`** | `1,390.1 tok/s` | **`+10.9%`** |
| **Decode `kv~64`**（E2E / 纯 NPU） | `32.34 tok/s` (`30.03 ms`) | **`32.67 tok/s`** (`29.56 ms` / `101.0 GB/s`) | `31.69–32.53 tok/s` | **`+1.0%`** |
| **Decode `kv~512`**（E2E / 纯 NPU） | `32.21 tok/s` (`30.15 ms`) | **`32.41 tok/s`** (`29.86 ms`) | `31.34–32.44 tok/s` | **`+0.6%`** |
| **Decode `kv~2048`**（E2E / 纯 NPU） | `30.87 tok/s` (`30.99 ms`) | **`32.03 tok/s`** (`30.29 ms`) | `29.89–31.79 tok/s` | **`+3.8%`** |

> 长上下文实测（有界 LRU 计划缓存，无硬编码上限）：`cap=8192` Static ION `3,336 MiB` / Decode **`33.29 tok/s`**（纯 NPU `29.55 ms`）；`cap=32768` Static ION `4,152 MiB` / Decode **`33.41 tok/s`**（纯 NPU `29.44 ms`）。

### 2. `Qwen3.5-4B` 多模态 ViT（`mmproj-BF16.gguf`）动态分辨率精度与耗时

权重：`unsloth/Qwen3.5-4B-GGUF/mmproj-BF16.gguf`（`675.6 MB`，与官方 HF BF16 `max_diff=0.0`，加载 `487 ms`，静态 ION `636.8 MiB`）；图像缩放 `pil_resize_bicubic` 与 Pillow `Image.BICUBIC` 逐像素 `100.00%` 一致（`max_abs=0`）；参考真值由 Google Colab NVIDIA L4 GPU 运行官方 `Qwen/Qwen3.5-4B` BF16 生成：

| 分辨率（动态无分桶） | Grid / Patches / VisTok | 纯 NPU ViT 耗时（热总耗时） | EVB ViT ION | 合成图 EVB vs Colab（MedTokCos） | COCO 照片 EVB vs PT BF16（MedTokCos） | NaN/Inf |
|---|---|---:|---:|---:|---:|---:|
| `224×224` (`→256×256`) | `16×16` / 256 / 64 | **`23.14 ms`** (`31.88 ms`) | `655.9 MiB` | `0.998990` (**`0.999832`**) | `0.998723` (**`0.999847`**) | `0/0` |
| `384×384` | `24×24` / 576 / 144 | **`58.67 ms`** (`69.33 ms`) | `693.9 MiB` | `0.996997` (**`0.999782`**) | `0.998883` (**`0.999799`**) | `0/0` |
| `560×560` (`→576×576`) | `36×36` / 1296 / 324 | **`142.52 ms`** (`196.11 ms`) | `806.5 MiB` | `0.997648` (**`0.999707`**) | `0.997788` (**`0.999811`**) | `0/0` |
| `768×512` | `32×48` / 1536 / 384 | **`164.25 ms`** (`192.47 ms`) | `826.7 MiB` | `0.998712` (**`0.999858`**) | `0.998312` (**`0.999811`**) | `0/0` |
| `1024×768` | `48×64` / 3072 / 768 | **`428.67 ms`** (`487.12 ms`) | `1,201.4 MiB` | `0.994256` (**`0.999712`**) | `0.998734` (**`0.999850`**) | `0/0` |

> 说明：`Qwen3.5-4B` ViT Block 10–23 原生存在高达 `4,242×` 的 register-token 离群值（BF16 ULP=32），故官方 PyTorch 自身跨 CPU BF16 / CUDA BF16 / FP32 的全局余弦天花板为 `0.993–0.999`；EVB 4 核 NPU 在 10 组测试图上中位单 token 余弦均达 **`0.99971–0.99986`**。端到端 5 项图文问答（OCR 票据、柱状图数值计算、多形状计数、中文场景描述 + `ViT=0.00 ms` 多轮追问、双图对比）与 Colab L4 官方 BF16 GT 结论 100% 一致，且通过 1,024 MiB `0x7FFF7FFF` NaN 投毒重载逐字节一致验证。

### 3. 双维度精度、2,048-token 真实 PPL 与 70 题客观能力评测（零退化验证）

| 模型 / 引擎 | 维度 1（vs 同源 FP32） | 维度 2（32-Pos vs 官方 BF16） | **2,048-tok 连续双语 PPL** | **70 题客观能力总分** | **与官方 BF16 答案一致率** |
|---|---|---|---|---:|---:|
| **官方 `Qwen/Qwen3.5-4B` BF16**（GT 标尺） | — | `Cos 1.0000 / KL 0.0000` | **`11.176`**（基准） | **`66/70 (94.3%)`** | `70/70 (100.0%)` |
| `v0.6.76 fused4`（Intel AutoRound 源，EVB） | `Cos 0.999884 · KL 0.000529 · 32/32` | `Cos 0.982326 · KL 0.034723 · 29/32` | `11.807`（`+5.65%`） | `65/70 (92.9%)` | `67/70 (95.7%)` |
| **`cv84x6-gguf-jit` Stage 1（Unsloth 源，EVB）** | **`Cos 0.999885 · KL 0.000450 · 32/32`** | **`Cos 0.991510 · KL 0.018310 · 31/32`** | **`11.649`（`+4.24%`）** | **`66/70 (94.3%)`** | **`70/70 (100.0%)`** |

### 4. `Qwen3-0.6B-Q4_K_M.gguf` 跨架构自动受益验证（零模型特化代码）

| 配置（`max_seq=2048`） | Prefill 64 | Prefill 256 | Prefill 512 | Prefill 1024 | Prefill 2048 | Decode `kv~64` | `--verify-ref` |
|---|---:|---:|---:|---:|---:|---:|---|
| 优化前基线（`All-OFF, chunk=64`） | `5,220.7` | `5,833.7` | `3,302.7` | `2,881.3` | `2,260.3` | `148.51 tok/s` | — |
| **Stage 1 默认（通用融合 + 自适应 `chunk=256`）** | **`5,751.9`** (`+10.2%`) | **`8,051.5`** (`+38.0%`) | **`7,804.8`** (`+136.3%`) | **`6,846.2`** (`+137.6%`) | **`5,401.5`** (`+139.0%`) | **`150.75 tok/s`** (`+1.5%`) | **`92/93 (98.92%)`, `0 NaN/Inf` PASS** |

## 代码架构一览（~19.5k 行纯 C++17 + `stb_image.h` + 评测套件）

| 模块 | 文件 | 职责 |
|---|---|---|
| **ISA 编码器** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 10 类硬件描述符编码、`bd_id/gdma_id` 互锁、4 核 `MsgSync` 与 45-bit GDMA `PatchTable` |
| **GGUF 加载与重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 解析（LLM + `mmproj-BF16.gguf` + M-RoPE sections）、8 核无损分面重排 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | `IonBuffer` RAII（防脏显存）、`sg_api_multi_fullnet` 4 核协议帧打包与多 `cmd_group` 融合上传 |
| **通用算子与层 JIT** | `include/cv84x6/jit_{matmul,ops,layer}.hpp`, `src/jit_{matmul,ops,layer}.cpp` | 通用 4 核 `dq2` / BF16 矩阵乘、融合 `SwiGLU`、共享输入多投影、K-Outer Resident-Y、RMSNorm/LayerNorm、GELU(tanh/erf)、2D/3D M-RoPE、双向 Vision FA、双缓冲 GQA FA、Chunkwise WY GDN |
| **视觉编码器** | `include/cv84x6/{vision,vision_encoder}.hpp`, `src/{vision,vision_encoder}.cpp` | 零依赖图像解码与 Pillow 逐像素等价 Bicubic 缩放、单次 26-group 4 核 NPU ViT 与 3D M-RoPE 坐标生成 |
| **Tokenizer 与引擎** | `include/cv84x6/{tokenizer,engine}.hpp`, `src/{tokenizer,engine}.cpp` | 零依赖 BPE、纯文本 + 多模态（单图/多图/多轮免重算 ViT）状态管理、有界 LRU `kv_bucket` 与 NEON BF16 ArgMax |
| **CLI、单测与评测套件** | `tools/*.cpp`, `tests/test_*.cpp`, `tools/eval/*` | 对话/多模态/基准/PPL/批量评测/NaN 投毒 CLI、6 组宿主机/板端 CTest 及可复现 70 题评测套件 |

## 里程碑状态

- [x] **Phase 1（M1）**：纯 C++17 ISA 编码器 + GGUF v3 解析重排 + 裸 `bmlib` 运行时 + 4 核 `dq2` JIT（PR #1）。
- [x] **Phase 2（M2 + M3）**：4 核单层全算子 + 28 层 CMD Patching + `Qwen3-0.6B-Q4_K_M.gguf` 端到端闭环（PR #2）。
- [x] **Phase 3（`Qwen3.5-4B` 混合架构）**：全 4 核 NPU GDN + Gated FA + NEON BF16 ArgMax（PR #4）。
- [x] **Phase 4（Chunkwise WY + `Q5_K`/`Q6_K` 解包 + 70 题双源评测）**：Prefill 反超 `v0.6.76 fused4`、Decode 追平、70 题与官方 BF16 100% 答案一致（PR #6）。
- [x] **Stage 1（多模态 ViT + 跨架构通用算子优化）**：`Qwen3.5-4B` 动态分辨率 4 核 NPU ViT + 3D M-RoPE + 通用融合算子库，Prefill 突破 `2,085 tok/s`、`Qwen3-0.6B` 自动提速至 `8,051 tok/s`（PR #8）。
- [ ] **Stage 2**：零/极小侵入对接 `llama.cpp`（外置插件 `libggml-cv84x6.so`）与跨架构族（`Llama 3` / `Qwen2.5`）优化复用验证。
- [ ] **Stage 3**：基于 `llama.cpp` 后端的多会话合批并行（Continuous Batching）。
- [ ] **Stage 4**：基于 `llama.cpp` 后端的 MoE 模型全栈支持（`GGML_OP_MUL_MAT_ID` + Top-K 路由）。

## 构建与运行

```bash
# 宿主机单测（Release / Debug+ASan/UBSan/LSan，无 bmlib 依赖）
cmake -S . -B build-host-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-host-release -j8 && ctest --test-dir build-host-release --output-on-failure

# EVB（aarch64，仅链接 libbmlib.so.0）
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release -DCV84X6_ENABLE_BMLIB=ON
cmake --build build-evb -j8 && ctest --test-dir build-evb --output-on-failure

# 纯文本对话 / 基准 / 长上下文 / PPL / NaN 投毒验证
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --bench --max-seq 4096
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --eval-ppl tools/eval/ppl_tokens.txt
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf --poison-ion 1024 --eval-pos ...

# 多模态图文问答（支持单图、多图及多轮免重算 ViT）
./build-evb/cv84x6_gguf_run Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj mmproj-BF16.gguf --image chart.png \
  --prompt "请读取图中四个季度的数值并计算最高与最低之差。" --no-think --max-tokens 256
```
