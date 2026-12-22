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

- 新增执行器放在 `src/backend/` 的私有头文件和独立编译单元中。通过 `target_sources(ggml-cv84x6 PRIVATE ...)` 显式列出源文件，设备执行路径放在 `CV84X6_ENABLE_BMLIB` 条件内。`cv84x6_core` 和 `cv84x6_ggml_plan` 保持无设备依赖。
- `DeviceContext` 持有运行时，`BufferContext` 持有 ION、重排权重和映射，`BackendContext` 持有各类计划、临时空间、计数及延迟 logits 代次。`buffer.cpp` 的注册表只借用指针。释放后端时清理其延迟读回，释放缓冲区时让各个 SD 实例的相关权重缓存失效。
- `dispatch.cpp` 负责匹配优先级，`graph_cache.cpp` 校验图探针。执行器接收 `BackendContext&` 与只读匹配结果，返回 `ggml_status`。只在当前请求中保存批次视图。计划命中后仍需重绑本次 KV、掩码和输出地址。
- LLM 依次尝试 HC、MoE、短卷积或嵌入归一化、多域、Dense。MoE 的设备 gather、单流主机路由、批量专家并集和分块预填充分别维护计划键。复用 `llm_batch.cpp`、`moe/submit.cpp`、`next_token.cpp` 与 `output_head.cpp`，保留每条路径的输出行数和同步规则。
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
