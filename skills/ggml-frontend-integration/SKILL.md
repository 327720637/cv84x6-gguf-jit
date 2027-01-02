---
name: ggml-frontend-integration
description: 零侵入对接多 GGML 上游前端（llama.cpp / whisper.cpp / stable-diffusion.cpp）的动态插件 ABI、共享原语复用与上游测试接入经验
---

# 多 GGML 前端零侵入对接指南

`cv84x6-gguf-jit` 的核心架构优势是：**面向 GGML Backend API 动态插件层编程，而非绑定某一个上层应用**。上游 `llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp` 均共用 GGML 张量计算图抽象，因此底层 4 核 NPU 原语可跨前端高度复用。

---

## 1. 零侵入动态插件接入标准

1. **严禁修改上游源码**：
   - 上游前端必须以 `-DGGML_BACKEND_DL=ON` 构建，运行时通过 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so` 动态 `dlopen` 加载插件（入口 `GGML_BACKEND_DL_IMPL`）。
   - 若上游某版本在动态后端发现或算子接口上存在确凿 Bug，应先核实是否可在插件侧通过图匹配/安全回退解决；确实属于上游通用缺陷时，才按上游贡献指南向上游提独立合规 PR，本仓库仍保持零源码入侵。
2. **严格遵守 22 符号 `libbmlib.so.0` ABI 白名单与 `RUNPATH` 隔离**：
   - 插件直接 `NEEDED` 仅允许 `libggml-base.so.*`、`libbmlib.so.0` 及系统标准库（0 `libbmrt.so`、0 `libgomp.so`）；
   - `packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt` 锁定全部 22 个无版本 `libbmlib` 符号，每次构建均由 `tools/ci_compliance_check.sh --plugin ...` 强制审计；
   - 发版路径严格隔离在 `/opt/sophon/cv84x6-llama-cpp/{bin,lib}`（`RUNPATH=$ORIGIN`），严禁写入系统 `/usr/lib` 或 `/etc/ld.so.conf.d/`。

---

## 2. 多 GGML 前端 ABI 对齐核查清单

对接 `whisper.cpp` 或 `stable-diffusion.cpp` 时，不同上游仓嵌入的 `ggml` 提交版本可能略有差异，开工前**必须**先核查以下 5 项：

1. 对照上游 `ggml-backend-impl.h`，在 `src/backend/registry.cpp` 核查注册结构体字段顺序与 `GGML_BACKEND_API_VERSION`，在 `src/ggml_backend_cv84x6.cpp` 核查 GGML C 导出入口。
2. **`enum ggml_op` 与 `enum ggml_type` 枚举值**：绝不硬编码枚举整数，始终通过编译期头文件枚举名引用，并检查新前端是否使用尚未在 `supports_op()` 中显式处理的算子（如 `CONV_1D`、`CONV_2D`、`GROUP_NORM`、`UPSCALE`、`REL_POS`、`TIMESTEP_EMBEDDING`）。
3. **`op_params` 字节布局**：不同 `ggml` 版本偶有调整 `op_params` 字段位置（典型案例：`llama.cpp v1.2.0` 的 `GGML_OP_ROPE` 新增 `op_params[3] = no_trunc`）。对接每个新前端必须对照目标 `ggml` 源码核验所用算子的 `op_params` 索引。
4. **自定义 Buffer Type 与权重分面重排**：
   - 在 `ggml_backend_buffer_type` 回调中透明完成权重重排（`set_tensor`），确保前端无需感知 CV84X6 私有 ION 分面布局；
   - 若前端在权重加载后仍尝试通过 `get_tensor` 读回部分元张量，必须保证反向还原或仅对只读权重启用重排布局。
5. **ARMv8.2-A CPU 回退编译标志**：CV84X6 5.10 内核 `/proc/cpuinfo` 的 `Features` 字段为空，编译任意上游前端（`llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp`）时均需显式传入：
   ```bash
   -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
   ```

---

## 3. 跨前端通用原语复用地图

新增原语时应优先放入 `src/jit_*.cpp` 通用层，禁止写成某单个前端的私有逻辑：

| 通用原语 | 复用前端与模型类别 |
|---|---|
| 4 核 `dq2`/BF16 矩阵乘 + 小批量转置 64-Lane `sMM2` | 全部前端（LLM / MoE / ViT / Whisper / DiT / VAE） |
| 1D Convolution（`stride=1/2`, GELU/SiLU） | `whisper.cpp`（Mel 编码器）、`llama.cpp`（Audio 多模态编码器 / Mamba-GDN-LFM 短卷积） |
| 双向 Transformer Encoder（非因果 FA + LayerNorm） | `llama.cpp`（BERT/BGE/ModernBERT Embedding & Rerank、Audio Encoder、Diffusion LLM）、`whisper.cpp`（Audio Encoder）、`stable-diffusion.cpp`（Text Encoder / DiT） |
| Encoder-Decoder Cross-Attention + Cross-KV 复用 | `whisper.cpp`（ASR 解码器）、`llama.cpp`（T5 / Flan-T5）、`stable-diffusion.cpp`（UNet / DiT 文本条件注入） |
| 2D Convolution（`IM2COL` + 4 核 GEMM）+ GroupNorm + Upsample | `stable-diffusion.cpp`（VAE / UNet）、`llama.cpp`（ViT Patch Embedding） |
| AdaLN-Zero + 2D/3D 多轴 RoPE + 多步静态命令复用 | `stable-diffusion.cpp`（Flux / SD 3.5 / Qwen-Image / Z-Image / Wan DiT）、`llama.cpp`（多模态 2D/3D RoPE） |

---

## 4. 上游自动测试套件与无实机 CI 流水线

- **`llama.cpp` 6 套原生后端插件测试**：
  1. `test-backend-tensor`：Buffer 生命周期与张量读写契约；
  2. `test-backend-sched`：多后端图切分与调度器协同；
  3. `test-backend-sampler`：全栈后端采样链对齐；
  4. `test-backend-ops`（`support` + `test`）：逐算子 `supports_op()` 与单算子数值一致性（抓 `op_params` 漂移与越界最有效）；
  5. `test-llama-archs`：零权重假图验证核心架构全图匹配；
  6. `test-mtmd-model`：多模态视觉/音频投影器图匹配验证。
- **扩展到 `whisper.cpp` / `stable-diffusion.cpp` 时的推荐做法**：优先在宿主机借助零硬件合成微型模型（类似 `tools/gen_synthetic_gguf.py`）先验证 `fallback=0`、G2 ISA 审计与 G3 ISA 仿真，再上 EVB 做真实社区权重精读与性能验收。

### 后端模块与对象生存期

- 新增模块先按[代码编写规范](../coding-standards/SKILL.md)确认编译目标和对象生存期。执行器接口、派发优先级、MoE 路由、图探针与跨实例失效见[后端执行与扩展指南](../coding-standards/references/ggml-backend.md)。
- `test_ggml_op_parity` 从 `capabilities.cpp` 提取支持清单。新增算子时同时检查 `fallback.cpp` 的节点入口和数值用例。会独立触发 SD 融合的卷积与 GQA 在设备上分别验证 FP32 回退和 BF16 融合。改动注册或布局后同时测试默认 ABI v3 和 SD ABI v4（`GGML_MAX_NAME=160`）。

### 区分图匹配、设备执行与节点回退

- `fallback` 只统计整图回退。通过 `execute_fallback_node` 统一记录成功执行的 CPU 计算节点，包括融合图的前后处理。元数据视图、停用分支、空张量、调度延时和设备间直拷均不计入 `cpu_fallback_ops`。
- 用 `python3 tools/check_ggml_stats.py host_mock LOG` 检查合成模型的全部上下文。实测 G4 的一组稠密图为 `graphs=6 host_mock_matched=6 llm_fused=0 fallback=0 cpu_fallback_ops=312`。真机模型使用 `npu` 参数并核实实际提交。空日志、遗漏字段或前一条记录有回退时均应失败。
- 在 EVB 构建时将本地生成模型路径列表传给 `-DCV84X6_LOGITS_TEST_MODELS`，可启用 `test_ggml_logits_readback_*`。两种实测拓扑的 32 行输出均可重复读取，288 行输出在首次全量读取后丢失早期分块。分块上限为 256 行时，最后一次提交只保留尾块。先写回完整张量再清除延迟记录，并复测切片优先、全量优先和设备间复制。
- 发布前运行 `test_release_evb_smoke`。过去空参可在无硬件主机上误报成功。G7 现在需要设备字符节点、有效的 mailbox 与 ION 计数，以及至少一项实际通过的门禁。默认提供 `--fuzz-bin`，仅执行 G7-B 时显式传 `--allow-skip-g7a`。投毒必须留下执行证据，B=8 必须同时具备有效吞吐和完整统计。

---

## 5. 增量前端对接记录（由后续 PR 自动追加）

> 每次完成新前端对接或上游版本升级，请按 `- **[日期 / 前端]** 上游提交/ABI 版本 -> 复用与新增原语 -> 踩坑与解决 -> 真机验证摘要` 追加在下方。

- **[初始基线沉淀]** 已完成零改动对接上游 `ggml-org/llama.cpp v1.2.0`（commit `7b923e60`）与 `v1.0.0` 双 `arm64` `.deb` 发行流水线；下一步推进 `whisper.cpp`（P1）与 `stable-diffusion.cpp`（P2）。
- **[2026-12-22 / PR #49 上游 `llama.cpp` 6 套官方后端测试并入无实机 CI]** 上游基线：`ggml-org/llama.cpp v1.2.0`（`7b923e60`，0 改动） -> 工程经验：① `test-backend-sched` 须早于并行套件顺序执行，防止并发线程调度干扰其断言；② `test-backend-ops`、`test-llama-archs`、`test-mtmd-model` 使用独立 `TMPDIR` 并行跑，配合纯 Host 侧 `FLASH_ATTN_EXT` 4-query tiling + SSE2/运行时分发 AVX2+FMA 加速，使全部 6 套件在 GitHub Actions 总耗时压至 `46s <= 60s`；③ 已覆盖 `llama`/`qwen2`/`qwen3`/`qwen3moe`/`qwen35`/`qwen35moe`/`gemma4`/`olmoe`/`minicpm5_moe`/`nanbeige`（`12/12 PASS`）与 `mlp`/`qwen2vl_merger`/`qwen2.5vl_merger`/`qwen3vl_merger`/`gemma4uv`/`minicpmv4_7`（`6/6 OK`）；④ 注记：`gemma4v` 在上游 `test-mtmd-model` 中存在 warmup `12.42 MiB` vs 实跑 `12.70 MiB` 的 `REALLOC` 现象，后续纳入 CI 前需先核查上游/插件缓冲区对齐。
- **[2026-12-22 / PR #51 P1 `whisper.cpp` 零侵入动态接入实证]**
  - **跨仓 ABI 零重编实证**：上游 `ggml-org/whisper.cpp`（commit `c331e9ca`, 1.9.6-dev, 内嵌 `ggml 1.2.0`）与 `llama.cpp v1.2.0`（`7b923e60`, `ggml 1.3.0`）共享完全一致的 `GGML_BACKEND_API_VERSION = 3`、`libggml-base.so.1`（`SOVERSION = 1`）、`ggml-backend-impl.h`、`enum ggml_op` 与 `struct ggml_tensor` 布局。**针对 `llama.cpp v1.2.0` 编译的同一份 `libggml-cv84x6.so` 可直接通过 `GGML_BACKEND_PATH` 被未修改的 `whisper-cli` / `whisper-bench` / `whisper-server` 动态加载，无需双编或修改上游源码**；`CMakeLists.txt` 亦保留可选 `CV84X6_GGML_{INCLUDE,SRC,LIB}_DIR` 覆盖项以便将来对接独立 `ggml` 构建。
  - **非典型权重上传时序陷阱**：`whisper_model_load()` 在把 buffer 标记为 `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` 之前就会调用 `ggml_backend_tensor_set()` 写入权重，导致 `Q8_0`/`Q5_0` 权重以原始 GGML 字节落盘在设备 buffer；动态执行器须在首次构图时从原始字节延迟打包到 256B 对齐 ION slab，而不是依赖 `set_tensor` 阶段的 `usage == WEIGHTS` 钩子。
  - **多前端图派发防碰撞与延迟控制**：音频/编解码器的 `Enc-Dec Decoder`、`Cross-KV Precompute`、`1D Conv Stem` 在拓扑上与 LLM/MTP/2D ViT 完全互斥，且可在 `<1 us` 内快速拒绝非匹配图——将其置于 O(1) LLM/MTP 缓存查找之后、重型 `plan_vision_graph_segments()` 之前，避免每次解码步空跑 O(N²) 视觉分段扫描；而双向 `Audio Encoder` 保持在 ViT / Vision 段之后，避免误匹配任何视觉编码器。
  - **非 16 倍数词表与零拷贝 `PendingLogits`**：Whisper 词表 `51865`/`51866` 非 16 倍数；打包 `lm_head` 时对齐至 `1024`（`52224`，使 1/2/4 核 `max_core_n` 均能被 `tn=256` 整除），并通过 `PendingLogitsEntry::vocab_stride` 复用零拷贝 mmap `ReadyIon` 按需行切片转换（`whisper.cpp` 仅回读 `batch.logits[i] != 0` 的行）。
- **[stable-diffusion.cpp（P2）ABI v4 零侵入接入与实硅端到端闭环]** 对接上游 `leejet/stable-diffusion.cpp`（`master-1281-b76a6c3`，内嵌 `leejet/ggml@a40bdf15`，`GGML_BACKEND_API_VERSION=4`、`GGML_MAX_NAME=160`）：
  - **ABI 边界**：`enum ggml_op`（`0..98`）、`IM2COL`/`GROUP_NORM`/`UPSCALE` `op_params` 与 `libggml-base.so.1` SONAME 完全一致；差异在 `ggml_backend_i` 尾部新增 3 个可选字段（`event_query` / `ordered_execution` / `device_event_wait`）、`ggml_backend_dev_caps` 移除 `fast_async_host_input` 及 `GGML_MAX_NAME=160`（`static_assert(GGML_MAX_NAME >= 160)`）。通过 CMake `CV84X6_GGML_DIR` / `CV84X6_GGML_LIB_DIR` / `CV84X6_GGML_MAX_NAME` 与 `#if GGML_BACKEND_API_VERSION >= 4` 实现双前端单仓共存，对 `llama.cpp` 默认构建零影响。
  - **实硅踩坑与通用修复**：
    1. `ggml_conv_2d` 展开为 `IM2COL(w, x) -> RESHAPE -> MUL_MAT(im2col_2d, RESHAPE(w))`（`src[1]` 为 `F16`/`BF16` 卷积核），须在 `supports_op()`/`offload_op()` 中显式放行，并补全 `GGML_OP_CONCAT` 的 `dim=2/3` 与 `GGML_SCALE_MODE_NEAREST`；
    2. `ggml_ext_rope_apply` 依赖 `GGML_OP_REPEAT` 广播（`[1,D/2,L,H] -> [2,D/2,L,H]`），若 `supports_op()` 宣称支持但 `execute_single_op_fallback()` 缺失实现会静默产出 32×32 patch 马赛克；现已补全 `GGML_OP_REPEAT` 与 `GGML_OP_SQRT`；
    3. `execute_single_op_fallback()` 中 `GGML_OP_ROPE` 的 `op_params` 存在历史右移 1 格缺陷（将整数 `n_ctx_orig` 误读为 `freq_base`），导致内嵌 Qwen3 Text Encoder 产生 NaN；现已与 `parse_rope_params()`（`op_params[3]=no_trunc, [4]=n_ctx_orig, [5]=freq_base`）完全对齐；
    4. `stable-diffusion.cpp` 将 LLM Text Encoder 词表（151K 行）分配在设备缓冲并重排为 DQ2，在 `GGML_OP_GET_ROWS` 中实现按行按需 DQ2 解包（仅读 `n_tok` 行而非全表 1.55 GiB），将 `Qwen3-4B` `encode_prompt` 耗时由 `10.33 s` 压降至 `3.22 s`。
  - **实硅验证摘要**：在 CV84X6 EVB 上零源码改动动态加载 `libggml-cv84x6.so`，端到端跑通 `Stable Diffusion 1.5 F16`（`512×512` 4-step 端到端 `12.95×` 加速、VAE `46.89×`、`PSNR=32.96 dB`、`SSIM=0.9200`、`Cos=0.99883`；`4c/2c/1c` 全部 0 超时）与 `Z-Image-Turbo Q4_K_M` + `Qwen3-4B` + `Flux AE`（`256×256` 4-step 端到端 `5.36×`、VAE `36.14×`、`PSNR=27.31 dB`、`SSIM=0.9326`、`Cos=0.99514`；`512×512` 全程 NPU 端到端 `275.85 s`），且两模型在 `CV84X6_POISON_ION_MIB=1024` 下输出 PNG `sha256` 100% 逐位一致。
- **[audio.cpp（v0.9.9）ABI v2 零侵入接入、扩展音频算子补齐与实硅端到端闭环]** 对接上游 `0xShug0/audio.cpp`（`v0.9.9`，commit `488cdc6f`，内嵌 `ggml 0.12.0`，`GGML_BACKEND_API_VERSION=2`、`GGML_MAX_NAME=64`、`GGML_MAX_SRC=10`）：
  - **零侵入插件加载与多 ABI 共存**：上游构建开启 `-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON` 自动启用 `GGML_BACKEND_DL=ON`；运行时零改动二进制传入 `GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so` 与 `--backend best` 即可自动选中注册为 `GGML_BACKEND_DEVICE_TYPE_GPU` 的 `CV84X6`。本仓在 `CMakeLists.txt` 中通过头文件特性探测宏（`CV84X6_GGML_HAS_AUDIO_EXT_OPS`、`CV84X6_GGML_HAS_MMAP_SUPPORT`、`CV84X6_GGML_HAS_MUL_MAT_ID_EXT` 等）实现与 `llama.cpp` v3、`stable-diffusion.cpp` v4、`audio.cpp` v2 三套 ABI 单仓零冲突编译，且保留 `src/backend/audio_ops.{hpp,cpp}` 独立模块以避免影响默认构建的 `test_ggml_op_parity`。
  - **27 个扩展音频算子与单后端整图执行纪律**：`audio.cpp` 绝大多数音频模型直接调用单后端 `ggml_backend_graph_compute()`（不经 `ggml_backend_sched` 自动切 CPU），任何未支持算子都会触发整图失败。须 100% 补齐其 27 个扩展 `ggml_op`（含 `MUL_MAT_PACK4`、`IM2COL_FAST_1D`、`IM2COL_ASYM`、`CONV_3D_CONCAT_PAD_SPATIAL_GEMM`、`RMS_NORM_CHANNELS*`、`ROPE_INTERLEAVED_PAIRS`、`SNAKE_1D`、`SSM_CONV_CAUSAL_SILU`、`SSM_SCAN_MAMBA1`、`GRU_SCAN`/`GRU_CELL`、`CONVROT_LINEAR`、`SAGE_ATTN2*`、`FLASH_ATTN_F16_HEAD40`、`AFFINE`、`CONV_2D_DW_SPARSE` 等）及 `GGML_TYPE_I8_S`（尾部 32 字节对齐 in-band FP32 scale 位于 `ggml_nbytes(base) - 32`，而非 `- 4`）与 F32-KV `FLASH_ATTN_EXT`。
  - **实硅性能踩坑与纯拓扑 NPU 融合收益**：
    1. `audio.cpp` 将权重 buffer 留在 `GGML_BACKEND_BUFFER_USAGE_ANY`（不设 `WEIGHTS`），且常在 `MUL_MAT`/`IM2COL` 前对静态权重包一层 `GGML_OP_RESHAPE`；静态权重判定需接受设备侧 `USAGE_ANY` 并穿透单消费 `RESHAPE`，且线性权重 DQ2 延迟重排须保留原始缓冲字节以兼容 `get_tensor` 读回；
    2. `audio.cpp` 的 `N==1` `ggml_conv_1d` / `ggml_conv_1d_fast_1d_im2col` 省略了冗余 `PERMUTE -> CONT`（直接 `RESHAPE_3D(OL, OC, 1)`，部分声码器再接 `RESHAPE_2D(OL, OC)` + bias `ADD`），并前置 1D 因果零 `PAD`；在 `AudioConv1D` 纯拓扑匹配中覆盖该直接形态后，Kokoro/Qwen3-TTS/BigVGAN 卷积加速 `77×–154×`；
    3. 预计算倒数 `SnakeBeta1D`（`x + sqr(sin(x * alpha_exp)) * inv_beta_exp`）及基于 `CONV_2D_DW(K=12)` 的抗混叠 `Activation1D` 复用既有 4 核 NPU 内核，使 BigVGAN 声码器总耗时由 `152.4 s` 降至 `1.34 s`（`114×` 加速），波形余弦相似度 `0.9956`；
    4. `set_rows_fallback()` 原本每次写入单行 KV 都会全量搬运整张多 MB KV Cache，改为基于 `DirectTensorView` 的逐行原位更新与局部 cacheline 刷新后，自回归解码中 `SET_ROWS` 耗时由 `27.67 s` 降至 `0.14 s`（`195×` 加速）；
    5. 勿将 `Norm2D` 匹配门槛降至 `M == 1`：单行 RMSNorm 在 NPU 上发射开销高于 CPU 且 BF16 舍入可能影响贪心解码 EOS 收敛，保持 `M >= 2` 可同时获得最优延迟与稳健收敛。
    6. AArch64 交叉编译 `audio.cpp` 开启 `-DENGINE_ENABLE_CPU_ALL_VARIANTS=ON` 时，旧版 GCC 11.3 不支持 `armv9.2-a+sme`，新版宿主交叉 GCC 又会拉高 GLIBC 符号版本；使用 `clang++` 搭配目标 sysroot GCC 11.3 工具链即可同时编过全部 8 个 ARM 变体并将动态依赖锁定在 `GLIBC_2.35` / `GLIBCXX_3.4.29`。
- **[2026-12-28 / `audio.cpp v0.9.9` `ZONOS3-Mini`（44.1kHz 流式 TTS/克隆）与 `Parakeet-TDT-0.6B-v3`（25 欧语流式 ASR）热点适配与实硅经验]**
  - **新增通用算子与多核 NPU 热点模块（`src/backend/audio_npu_ops.{hpp,cpp}`）**：
    1. **3D-state `GGML_OP_GATED_DELTA_NET` 兼容**：`audio.cpp` 的 `GatedDeltaNetModule` 使用 3D 状态张量 `[S_v*S_v*H, K, n_seqs, 1]`（`op_params[0]==0`、支持任意 `S_v` 与 `K>=1` 快照槽 `target_slot = t - (n_tokens - K)`），与 `llama.cpp` 的 4D 状态布局不同；在 `audio_ops.cpp` 中通过纯拓扑形状判别实现零冲突共存，并使用 `DirectTensorView` + NEON 融合行点积/秩-1 更新/输出计算。
    2. **重排 MoE 专家库 `GGML_OP_MUL_MAT_ID` 1/2/4 核 NPU 直驱**：`audio.cpp` 的 `MoeEngine` 将专家库置于 `USAGE_WEIGHTS`（`buffer.cpp` 自动重排为 `moe_sliced` lane-major DQ2），原 CPU 回退路径因 `repacked_map` 命中导致每次调用全量解包全部 64 专家（`510.5 ms/call`）。新增纯拓扑 `try_execute_mul_mat_id_npu` 按活跃 `eid` 分组并复用 `emit_dq2_matmul_4core`（1/2/4 核自动按 `passes = n_slices / num_cores` 切片并保持完全相同的每片计算宽度），将 `MUL_MAT_ID` 降至 `0.48 ms/call`（`>990×` 加速），且 `1/2/4` 核与 `CV84X6_POISON_ION_MIB=1024` 输出 WAV SHA-256 100% 逐字节一致。
    3. **非 16 对齐量化/浮点线性层 1/2/4 核 NPU 直驱与 RAII 缓冲挂载**：`Parakeet-TDT` 的 `joint.head`（`Q8_0 [640, 8198]`）与 `ZONOS3-Mini` 的 `output.weight`（`F16 [1024, 40980]`）及声码器输出头（`[768, 738]` / `[768, 2210]`）因 `N % 16 != 0` 绕过图段融合落入 `matmul_fallback`。在 `audio_npu_ops.cpp` 中提供 `try_execute_quant_linear_npu`（支持已重排与延迟 DQ2 重排）与 `try_execute_float_linear_npu`（零填充至 16 对齐 BF16），所有按需重排权重与复用 scratch ION 通过 `BufferContext::audio_npu_state` 独立成员 RAII 持有（随缓冲析构自动释放，0 ION 泄漏）。`Parakeet-TDT` 解码 `MUL_MAT` 由 `2354 ms` 压降至 `40 ms`（`~59×`）。
    4. **小张量 F16 GEMV 与按行 `GET_ROWS` 去冗余 ioctl**：`ZONOS3-Mini` 每步解码包含大量小尺寸 F16 投影（AttnRes `[1024, 23]`、路由 `[1024, 64]`）与嵌入查表（`[1024, 4098]`）。在 `fallback_matrix.cpp` 中新增直接映射 NEON F16×F32 GEMV 与按行 ION `GET_ROWS`（对不可变 `USAGE_WEIGHTS` 跳过逐次 `ion.invalidate` ioctl），`GET_ROWS` 由 `1.28 ms/call` 降至 `0.028 ms/call`（`45×`），小 F16 `MUL_MAT` 省下 `~1.0 s/句`。
  - **负对照与实测注意事项**：
    1. **AR 音频模型 `temperature=0` 贪心坍缩陷阱**：`ZONOS3-Mini` 默认采样参数为 `temperature=0.75, top_k=80, top_p=0.69, repetition_penalty=2.4`；强行传 `temperature=0` 在上游 x86_64 CPU 与 NPU 上均会陷入静音码本自循环（`rms=0.0000`），验收应使用默认采样 + 固定 `seed`。
    2. **`Parakeet-TDT` `perf_mode=flash_attention` 负对照**：在 31.55 s 长音频上实测默认 `perf_mode=off`（`4.54 s` / `RTF 0.144`）快于 `perf_mode=flash_attention`（`5.13 s` / `RTF 0.163`），与上游 `parakeet_tdt.json` 结论一致，保持默认 `off`。
    3. **极小张量 `M=1` 1 核 vs 4 核反超现象**：`ZONOS3-Mini` 单步解码含大量 `1024`-float 逐元素段，4 核跨核同步 barrier 开销略高于计算量，实测 1 核（`RTF 2.465`）反而略快于 4 核（`RTF 2.771`），且 1/2/4 核结果 100% 逐字节一致。
    4. **实硅验证摘要**：64GB EVB 上 `ZONOS3-Mini` 中/英离线及流式 44.1 kHz TTS 达 `4.48×–5.04×` RTF 加速（vs 8 核 ARM CPU，RSS 降 `4.2×`），Whisper 回译全项精准一致；`Parakeet-TDT-0.6B-v3` 3.5s/14.2s/31.5s 离线、长音频窗口、流式及英/法/德多语均达 `16.4×–31.8×` 加速（`RTF 0.143–0.265`），相对 CPU `WER = 0.00%`，两模型均通过 `1/2/4` 核动态切核与 `CV84X6_POISON_ION_MIB=1024` 投毒逐字节一致验收。
- **[2027-01-01 / 上游 `llama.cpp v1.3.0`（`ggml v1.4.0`）零侵入升级与多 ABI 共存验证]**：
  - `llama.cpp v1.3.0`（commit `f1abd29bce8675f9c57a8d970e8a520b37f87b2a`）仍保持 `GGML_BACKEND_API_VERSION = 3`，同步更新 `packaging/upstream.env`、`.github/workflows/ci.yml`、`CMakeLists.txt` 与 `tools/run_upstream_plugin_ci.sh`（并将 `ggml_flash_attn_ext_add_sinks` 替换为未废弃的 `ggml_flash_attn_ext_set_sinks`），零修改上游源码即可全绿通过上游 6 套插件测试（`test-backend-tensor` 2/2、`test-backend-sched` 106/108 0 FAIL、`test-backend-sampler` 22/22、`test-backend-ops` 736/736、`test-llama-archs` 14/14、`test-mtmd-model` 6/6）并与 `whisper.cpp`/`sd.cpp`/`audio.cpp` 多前端 ABI 零回归共存。
- **[2027-01-02 / `audio.cpp v0.9.9` Cache-Aware 流式 RelPos Conformer + RNN-T 纯拓扑 1-Launch 融合与 `gallocr` 输出别名消歧经验]**：
  - **1. 零主机往返 ION 直连流式状态（`kTagStreamState`）**：Cache-Aware 流式编码器每块仅增量计算极短 `S_q=4` 帧，却携带 24 层 F32 注意力 KV 前缀（`[H, S_prefix, D]`）、因果卷积左上下文（`[C, K-1]`）、下采样帧缓存及 24 层 `projected_pos_emb`。直接将 `gallocr` 计算缓冲绑定为 `kTagStreamState` 并在 NPU 芯片上以 `CastCopy2d` + `Transpose2d` 原位完成 F32↔BF16 转换与状态读写，执行完后对输出槽调用 `invalidate_writes()` 清理宿主机影副本，既实现 100% 无状态安全、与上游 `ggml_backend_tensor_copy_async` 设备内直拷完全一致，又省去大尺寸 `p_rel_ion` 显存与主机往返开销。
  - **2. 矩形相对位置注意力偏移统一公式**：当流式模式 `S_q < S_kv` 且 `P_len = 2 * S_kv - 1` 时，`relative_shift` 对应的精确相对位置索引为 `pos_idx(i, j) = (S_q - 1) - i + j`（对离线 `S_q == S_kv` 与流式 `S_q < S_kv` 统一成立），在 `RelPosSelfAttnConfig` 中扩展 `S_kv`、2D chunked-limited 注意力掩码与 F32 KV 前缀读写即可零改动复用同一套双缓冲在线 FlashAttention 内核。
  - **3. 上游 `ggml_gallocr` 视图输出别名零侵入消歧**：当上游将 `RESHAPE` 视图标记为 `ggml_set_output(view)` 而未标记其 `view_src` 时，4096B 对齐的 `gallocr` 可能把较小输出（如 `decoder_cache_out` `2560 B`）与后续较大输出（如 `logits` `52352 B`）分配在同一缓冲偏移，导致后写覆盖前写。在融合 RNN-T 执行器中检测 `dec_off == logits_off && dec_bytes < logits_bytes` 后，将完整 `logits` 写入 ION（`write_raw`）并将较小 `decoder_cache_out` 写入 `host_shadows[off]`（`record_write(..., keep_shadow=true)`），使两种不同尺寸的 `get_tensor` 读回均精准命中各自副本，零上游源码修改、零 `buffer.cpp` 改动、对任意读序及 `1024 MiB` ION 投毒均 100% 确定性通过。
