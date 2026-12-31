# AGENTS.md — `cv84x6-gguf-jit` Code Agent 开发指南与工程红线

本文件面向在 `zfsopv/cv84x6-gguf-jit` 仓库工作的自动化编码 Agent 与研发工程师。改动代码前请先通读本指南并严格遵守每条硬件、精度与仓库边界约束。

---

## 1. 项目定位与不可突破的红线

1. **零外部编译/运行框架依赖**：
   - 严禁引入 `tpu-mlir`、`libbmrt.so`、`SAIL`、`PyTorch`、`libgomp.so`（OpenMP）或任何预编译二进制指令 blob。
   - `libggml-cv84x6.so` 的 `readelf -d` 直接 `NEEDED` 仅允许包含 `libggml-base.so.1`（llama/whisper/sd）或 `libggml-base.so.0`（omni）、`libbmlib.so.0`（板端/PCIe）及系统 C/C++ 标准库（PCIe `amd64` 插件静态隐藏链接 `libstdc++`/`libgcc`）。
2. **零侵入上游 GGML 前端（`llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp`）与受控 Omni 补丁**：
   - 上游 `llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp` 均保持 **0 行源码修改**，`OpenBMB/llama.cpp-omni` 锁定版本并通过受控最小补丁 `packaging/patches/llama-cpp-omni-fixes.patch` 随包归档（正式发版锁定的 4 套上游 Release Tag 与精确 Commit 统一记录在 `packaging/upstream.env`），本仓库全部加速能力均通过 GGML Backend 外置动态插件 `libggml-cv84x6.so`（`GGML_BACKEND_PATH`）交付。
   - 严禁触碰同机其他独立仓库（`cv84x6-llm-server`、`tpu-mlir`、`llama.cpp`）。
3. **纯拓扑 DAG 图匹配（禁止模型名硬编码）**：
   - `src/ggml_graph_plan.cpp` 及所有执行器必须**仅根据 GGML 算子拓扑、张量形状、量化类型与 `op_params`** 判定快路径，严禁通过 GGUF 模型名/架构字符串写特化分支（`if (model == "qwen3.6")` 等）。
   - 不支持的算子链或异常掩码/索引必须**安全回退通用路径或上游 CPU 后端**，绝不可静默算错。
4. **严格无损原则（绝不用降精度换数字）**：
   - 保留原始 GGUF 量化编码与等价 DQ2 展开，禁止引入有损二次量化、强行合并不同 FP16 scale 的分组折叠或改变 NaN/舍入语义的指令替换。
   - 任何优化必须通过全词表 FP32 对比、PPL 零退化、`CV84X6_POISON_ION_MIB=1024` 逐位一致以及多路并发零串扰验证。

---

## 2. 整体架构框架与代码地图

本仓库按 4 个 CMake 目标明确分层：**`cv84x6_core`**（纯无设备依赖 ISA/GGUF/JIT 原语）→ **`cv84x6_ggml_plan`**（纯拓扑 GGML 图匹配与 MTP 生成，无设备依赖）→ **`cv84x6_runtime`**（`CV84X6_ENABLE_BMLIB` 裸 `bmlib`/ION/提交同步）→ **`ggml-cv84x6`**（GGML Backend API v3/v4 插件，薄 C ABI 入口 `src/ggml_backend_cv84x6.cpp` + 模块化实现目录 `src/backend/`）。

> **强制阅读**：编写、拆分或审查任何 C++17 代码前，必读 **[`skills/coding-standards/SKILL.md`](skills/coding-standards/SKILL.md)**（编译目标依赖图、模块拆分与命名、资源所有权表、RAII/并发/错误传播与提交规范）；改动后端插件必读 **[`skills/coding-standards/references/ggml-backend.md`](skills/coding-standards/references/ggml-backend.md)**（新增算子、派发优先级、MoE 拆解与缓存失效反例）。

| 模块 | 所属目标 / 关键文件 | 核心职责 |
|---|---|---|
| **ISA 与硬件描述符** | `cv84x6_core`: `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 12 类 BDC/GDMA/MsgSync/Cmp/Gather 描述符位域编码、`CoreTopology`、`CV84X6_CORE_LIST` 解析、保 Tag 45-bit `PatchTable`、`static_program.hpp` |
| **GGUF 解析与无损重排** | `cv84x6_core`: `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 读取、多线程分面重排、2B 对称 Scale（`Q4_0`/`Q8_0`）无损压缩、精确去量化参考 |
| **通用算子与多模态 JIT 原语** | `cv84x6_core`: `src/jit_{matmul,ops,layer,moe,qwen4_primitives,audio_encdec,bidir_shortconv,diffusion_2d}.cpp`, `src/vision.cpp` | `dq2`/`BF16` 矩阵、16-Lane RMSNorm、多流 FA、3-Slot 环缓 GDN、Sparse MoE `GDMA_gather` 1-Launch、Qwen4 HC/QSA/PLE、1D Conv/双向 Encoder/ShortConv、2D Diffusion/DiT 与 1-Template ViT |
| **纯拓扑图计划与 MTP** | `cv84x6_ggml_plan`: `src/ggml_graph_plan.cpp`, `src/jit_mtp.cpp` | 纯拓扑/形状/类型/`op_params` 图匹配（0 模型名分支、0 设备依赖）与 MTP 指令生成 |
| **裸 `bmlib` 运行时** | `cv84x6_runtime`: `include/cv84x6/runtime.hpp`, `src/runtime.cpp`, `src/engine.cpp`, `src/vision_encoder.cpp` | 64 位 `_u64` `IonBuffer` RAII（Cached `mmap` + DMA 一致性守卫）、`bm_set_core_affinity`、`bm_thread_sync_from_core`、`sg_api_multi_fullnet` 协议打包与独立推理引擎 |
| **GGML 后端插件模块** | `ggml-cv84x6`: `src/ggml_backend_cv84x6.cpp`（薄 C 入口）+ `src/backend/{registry,device,buffer,context,capabilities,dispatch,graph_cache,fallback*,logits,dense*,bidir*,whisper*,sd*,qwen4}.cpp`, `src/backend/{moe,hc}/` | GGML Backend API v3/v4 插件注册、设备/缓冲/实例分层所有权、纯拓扑派发与指纹缓存、延迟 logits 读回、单算子回退与各模态执行器（已彻底消除 `.inl` 文本包含） |
| **发版与双架构统一单 `.deb` 打包** | `VERSION`, `packaging/upstream.env`, `packaging/check_upstream_releases.sh`, `packaging/build_debs.sh`, `packaging/build_pcie_debs.sh`, `packaging/Dockerfile.pcie-ubuntu16`, `packaging/patches/llama-cpp-omni-fixes.patch`, `packaging/ci_bmlib_stub/`, `packaging/test_debs_qemu.sh`, `packaging/test_debs_pcie_docker.sh` | 唯一版本源、4 套上游版本锁定清单与自动探测脚本、双架构统一隔离单 `.deb`（SoC `arm64` + PCIe `amd64` GLIBC ≤ 2.23，内含 4 套上游前端 + 3 套插件 ABI v3/v4/omni）打包与静态审计、**25 符号**洁净 CI 链接桩（`packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt`，严禁入 `.deb`）、Ubuntu 22.04 ARM64 QEMU 与 PCIe Ubuntu 16.04/22.04 Docker 6 步全生命周期验收 |
| **无实机 CI 与发布门禁** | `.github/workflows/{ci,release-gate}.yml`, `tools/ci_compliance_check.sh`, `tools/gen_synthetic_gguf.py`, `tools/run_llama_e2e_ci.sh`, `tools/run_upstream_plugin_ci.sh`, `tools/cv84x6_silicon_fuzz.cpp`, `tools/release_evb_smoke.sh`, `docs/release-testing.md` | G1–G6 全自动无实机 GitHub Actions CI（编译/Sanitizers/TSan/ISA 仿真/合成 GGUF E2E/上游 6 套插件测试/全链路仿真 C1–C7/双架构 `.deb` 容器验收/25 符号 ABI 与合规门禁）与 G7 极简真机实硅 Fuzz/烟测流程 |
| **无 EVB 全链路仿真器** | `CV84X6_BUILD_SIM=ON`: `sim/hw_profile.hpp`, `sim/sim_{bmlib_c_api,topology,memory,isa_decode,executor,timing,profile}.*`, `sim/cuda/*`, `tools/run_sim_selftest.sh` | Drop-in 虚拟 `libbmlib.so.0`（覆盖单芯/双芯/双芯 PCIe SW/四芯 PCIe SW/四芯 PCIe 级联 7 拓扑）、Clang NVPTX + `libcuda.so.1` CUDA 加速后端、9 引擎离散事件实硅标定计时与一键无 EVB 自测套件（默认 `OFF`，对生产插件零影响） |
| **回归单测套件** | `tests/test_*.cpp`, `tests/test_*.py`, `tests/isa_{verifier,emulator}.{hpp,cpp}`, `sim/tests/test_sim_*.cpp` | **34 组 Host CTest**（`CV84X6_BUILD_GGML_BACKEND=ON` + `CV84X6_BUILD_SIM=ON`，含 21 组核心/Python 单测 + 7 组 GGML 后端/MTP/SD/Omni/多芯分片单测 + 6 组仿真单测；另在 Omni 扩展头文件构建时附加 `test_audio_ops_parity`，以 `CMakeLists.txt` 与 `sim/CMakeLists.txt` 为唯一清单） |
| **演进路线与经验库** | `TODO.md`, `skills/README.md`, `skills/*/SKILL.md` | P0/P1/P2/P3 多前端与全类别模型适配总表（`TODO.md`）以及面向 Code Agent 的代码编写规范、算子适配、性能优化与多前端对接知识库（`skills/`） |

---

## 3. CV84X6 硬件与运行时关键铁律（高频踩坑清单）

1. **TPU协处理器 `sg_api_multi_fullnet` Tag 基址必须 256 字节对齐**：
   - 任何传给 `TensorBinding::user_addr` 的 ION 物理基址必须满足 `(addr & 255ULL) == 0`，否则会在实硅上触发 `mbox job timeout` 进而导致 `mailbox degraded`！
   - 若子张量偏移非 256B 对齐（如 `rotary_dim=64` 奇数 `pos` 偏移 `+128B`，或 `q_norm_w`），必须将基址向下对齐 `off & ~255ULL`，把余数 `off & 255ULL` 折入描述符 offset 与缓存键（参见 `src/backend/qwen4.cpp`、`src/backend/hc/`）。
2. **`1/2/4-Core` `MsgSync` 高段分区防碰撞**：
   - SophonSDK 2.4 固件在 `[2,3]` 核组上可能使用低段 `msg_id=0`。本后端必须严格走 `CoreTopology` 映射：`1-core` 零跨核 `MsgSync`，`2-core` 按 `core_start` 隔离高段槽位（`[0,1]->[192..215]`、`[1,2]->[168..187]`、`[2,3]->[136..155]`）。
   - 多核提交统一使用 `bm_set_core_affinity(start, count)` + `tpu_kernel_launch_from_multi_cores` + `bm_thread_sync_from_core(start)`；模块卸载仅调用 `free_module`，**严禁调用 `unload` 破坏固件驻留**。
3. **64 位 ION 地址与 Cached `mmap` DMA 一致性**：
   - 一律使用 `bm_malloc_device_byte_u64` / 64 位地址运算，严禁 32 位截断（64GB EVB 存在 >4GB 物理偏移）。
   - 对 Cached `mmap` ION 写后交由 NPU 读之前必须 `bm_mem_flush_partial_device_mem`；NPU 写后 Host 读之前必须 `bm_mem_invalidate_partial_device_mem`。
4. **KV Cache 哨兵值与多流隔离**：
   - 上游 `llama_memory_hybrid_idx` 用 `sentinel == n_kv`（`k_cache_view->ne[1]`，`n_kv < max_seq`）标记空缺槽位，严禁用 `max_seq` 替代 `qsa_n_kv` 做上界判断，否则跨请求会产生 KV 泄漏。
   - 统一 KV 回收低位空洞、新到达 Prompt 与正在解码请求混批时，缓存键必须包含流序与写段信息，确保归约顺序与单流串行一致（`src/attention_plan.hpp`）。
   - 向量化 scatter 末片（`M < tile`）必须保留完整 tile 分配地址，避免下一片权重 DMA 覆写仍在回写的上一片输出（`src/jit_moe.cpp`）。
5. **图缓存探针完整性**：
   - `src/backend/graph_cache.cpp` 中 `insert_cgraph_llm_cache` 探针筛选 `GET_ROWS` 时须同时排除 `tok_embd_weight` 与 `ple_table_w`，避免漏探循环状态节点。
6. **Roofline 现实约束**：
   - CV84X6 理论峰宽 `136.53 GB/s`（128-bit × 8533 MT/s）。优化前先核算每步逻辑字节载荷与带宽下限，避免在已贴近物理带宽墙的单步路径上做无效微调或试图有损合并分组。

---

## 4. 构建、交叉编译与必过测试门禁

完整七层发布质量门禁（G1–G6 无实机 CI + G7 极简真机终审）见 **[docs/release-testing.md](docs/release-testing.md)**。

**所有代码改动提交 PR 前必须通过以下三套 `-Werror` CTest（含 `CV84X6_BUILD_SIM=ON` 全部 **34/34 Host CTest**，0 警告、0 泄漏）以及 G4/上游 6 套插件/G6 宿主机无实机门禁**：

```bash
# 1. Host Release (-Werror)（含 G2/G3 test_isa_verifier_emu 与仿真单测，共 34 组 CTest）
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_BUILD_SIM=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-rel -j"$(nproc)"
CV84X6_SIM_CUDA=0 ctest --test-dir build-rel --output-on-failure

# 2. Host Debug ASan + UBSan + LSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCV84X6_ENABLE_SANITIZERS=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_BUILD_SIM=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-asan -j"$(nproc)"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
CV84X6_SIM_CUDA=0 ctest --test-dir build-asan --output-on-failure

# 3. G4 零硬件上游 llama.cpp 合成 GGUF 端到端回归 + G6 合规/ABI 门禁
LLAMA_BUILD_DIR=/path/to/llama-build-host CV84X6_BUILD_DIR=./build-rel \
  bash tools/run_llama_e2e_ci.sh
bash tools/ci_compliance_check.sh --mode pr

# 4. Board Release (aarch64 EVB 或使用 25 符号 CI stub 交叉编译复测)
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_ENABLE_BMLIB=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-aarch64 \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-evb -j8
ctest --test-dir build-evb --output-on-failure
bash tools/ci_compliance_check.sh --mode pr --plugin build-evb/libggml-cv84x6.so
```

---

## 5. 无 EVB 仿真先行与板端真机验收纪律

### 5.1 无 EVB 全链路仿真先行验收规范（强制门禁与实硅差异边界）

当 EVB 紧缺或适配新架构/新算子走「仿真先行（`libcv84x6_sim_bmlib.so`）」路线时，必须满足以下强制门禁，并严格按仿真器与实硅的标定边界分工：

1. **仿真阶段强制必测项（上 EVB 终验前必须全部通过）**：
   - **单流功能、精度与投毒基线**：零改动上游前端全图 `fallback=0`；对照 CPU/PyTorch 参考满足 `Logits Cos >= 0.999` / `ΔPPL <= 0.5%` / `WER·CER` / `PSNR·SSIM` 基线；完成 `1/2/4-core` 动态切核及 `CV84X6_POISON_ION_MIB=1024` 脏显存投毒 100% 逐字节一致。
   - **多流与多 chunk 打包强制必测项（拦截跨流 KV 边界缺陷）**：凡涉及 LLM / MoE / Loop / 混合注意力或自定义 KV 缓存路径的适配，在仿真阶段**禁止仅测单流**，必须同步跑通：
     - **多流连续合批**：`llama-batched-bench -ngl 99 -fa 1 -npp 128 -ntg 16 -npl 1,4`（按需扩至 `8`），提前拦截非统一 KV 缓存（`k_cache->ne[2] > 1`）跨流步幅偏移与多流串扰；
     - **多 chunk 打包困惑度**：`llama-perplexity -ngl 99 -fa 1 -c 128 --chunks 2`（触发上游默认 `n_seq_max=4` 多流打包 Prefill），核验 packed 困惑度与 CPU 参考一致。
   - **性能与显存摸底**：使用 `CV84X6_SIM_EXEC_MODE=timing_only` 采集 NPU 周期预估与仿真峰值 ION 水位，完成显存封顶初筛。
2. **仿真器高置信覆盖域 vs 必须由 EVB 实硅兜底项（实测标定边界）**：
   - **仿真器可充分信任（代码基本可直接迁至 EVB）**：
     - 纯拓扑图匹配、`fallback=0`、权重在线重排、1/2/4 核切核、`1024 MiB` 投毒一致性及数值精度（指令语义与硬件对齐）；
     - **峰值 ION 显存**：与实硅偏差实测 **`< 4.5%`**（典型 `3.46%–4.35%`），可在仿真阶段可靠完成内存预算校验；
     - **NPU 主导的静态大图性能**：`timing_only` 9 引擎离散事件模型在标准 LLM 盲测集上 Prefill/Decode MAPE `2.54%–2.65%`，对深层静态编码器（如 48 层 Conformer）与实硅偏差在 **`±12%`** 内（实测 `1.07×–1.12×`）。
   - **必须由 EVB 实硅终验与调优兜底（不可仅凭仿真签发正式性能）**：
     - **ARM Cortex-A53 主机侧开销**：仿真器仅建模 NPU 9 引擎周期，不计入板端 Cortex-A53 的动态图匹配、指令打包、`ioctl/mailbox` 提交与超大词表 CPU 后处理；对极小解码器或高动态发射频率路径，实硅耗时可能高于仿真 **`1.6×–4.7×`**，必须在 EVB 上做热点剖析与主机侧调优（如常量提升、动态指令 ION 持久复用与 4 核并行发射）；
     - **硬件运行期约束与正式入库红线**：20-bit `cmd_id_dep` 溢位、实硅 `mbox` 超时边界与物理 DDR 竞争仍须在实体 EVB 闭环确认；**`MODELS.md` 严禁写入仿真预测数据**，仅登记实体 EVB 实硅终验成绩。

### 5.2 板端真机验收、基准测试与文档登记纪律

1. **区分开发校验与正式 Release 性能**：
   - **开发校验**：开启 `CV84X6_POISON_ION_MIB=1024`，执行全词表 FP32 哈希对比、同进程连续多请求一致性、8 路并发（含延迟到达）零串扰与 PPL 复核。
   - **Release 性能基准**：**务必关闭** `CV84X6_POISON_ION_MIB`、关闭全词表读回校验探针、关闭跨请求前缀缓存（`--cache-ram 0`），只测开源社区原版 GGUF（排除自转非社区权重），使用原生 `llama-server` / `llama-bench` / `llama-batched-bench` 实测并如实标注口径（首词 TTFT、解码 TPS、峰值 ION、`fallback=0`）。
2. **远程与防阻塞规范**：
   - 所有板端 SSH 命令强制加 `timeout -k` 与 `ssh -n ... < /dev/null`；交互类 CLI（`llama-cli` / `llama-completion`）强制加 `--single-turn` / `-no-cnv` 防止 `stdin` 阻塞。
   - 测试完毕彻底删除板端临时目录，回读确认 `ION used: 0 bytes (0%)`、`mbox fails=0`、无残留进程，严禁删除公共 GGUF 模型缓存目录。
3. **提交与文档规范**：
   - 代码修复/功能 PR 聚焦源码与对应回归单测（`tests/`），严禁删除或跳过已有单测；每项核心 bug 修复必须附最小可复现单测。
   - `README.md` 保持简洁实用；模型源链接、性能与精度统一维护在 `MODELS.md`；深度消融与审计报告归档至 `docs/`。
4. **`MODELS.md` 模型档案登记与多列原子化红线（强制执行）**：
   - **全量登记**：所有在 CV84X6 硬件上正式完成性能与精度验收的开源社区模型（覆盖 `llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp` 与 `onnxruntime-ggml` 全生态）均须登记到 `MODELS.md`。
   - **同模型 × 同条件 最多 5 条正式记录**：同一模型在同一部署条件（如 `单芯 SoC 4 核`、`单芯 PCIe EP 4 核`、`双芯 PP=2`、`双芯 TP=2`、`多模态 / MTP`、`1/2/4 核切核` 等；**不同条件分别独立计数、分别记录**）下，最多保留 **5 条**正式性能与精度数据；超出上限时滚动保留最新、最具代表性的正式版本，淘汰过期冗余条目。
   - **禁止单格堆砌，严格一格一指标（多列拆分红线）**：
     - **严禁使用笼统的「性能指标」「精度与一致性」合并大列**，严禁在单个单元格内堆砌多组不同维度的数值、多档上下文/并发结果或长段文字说明；
     - 必须按模型大类与子场景拆分为独立的原子数据列（缺失项统一填 `—`），标准列模板如下：
       - **LLM 单流基准**：`| 版本 | 口径 / 参数 | pp512 (t/s) | pp2048 (t/s) | [pp4096 / pp8192] | tg128 d=0 (t/s) | [tg128 d=2K] | PPL (ΔPPL) | 投毒 / 备注 |`
       - **LLM 并发合批**：`| 版本 | 工具 / 负载 | B=1 (t/s) | B=2 (t/s) | B=4 (t/s) | B=8 S_TG (t/s) | B=8 S_PP (t/s) | 峰值 ION / 一致性 |`
       - **1/2/4-Core 动态切核**：`| 版本 | 指标 | 1 核 | 2 核 | 4 核 | 4c/1c | 一致性 / 备注 |`
       - **Embedding / Reranker**：按长度（`32/512/2048 tok`）或批大小（`B=1/2/4/8`）拆列 + 独立 `Cos` / `Spearman` / `投毒` 列；
       - **ASR / 声纹**：拆分 `encode` / `decode` / `batchd` / `E2E` / `RTF` / `加速比` / `Cos` / `CER/WER` / `投毒` 列；
       - **Diffusion（T2I / T2VA）**：拆分 `场景/内存` / `分辨率` / `TE` / `DiT` / `DiT 单步` / `VAE` / `[Audio VAE]` / `E2E` / `峰值 ION` / `精度与投毒` 列；
       - **ONNX Runtime**：拆分 `权重精度` / `Init` / `Cold` / `Hot 中位` / `vs ORT CPU` / `vs ggml CPU` / `峰值 ION` / `NPU 接管率` / `Cos` / `投毒` 列；
     - 模型规格、优化原理与复现命令统一放在小节导语或表下注记，绝不塞入表格单元格；当同一部署条件下单流、合批、切核、多模态列结构不同时，拆分为独立子表（如 `条件 A` 单流、`条件 A2` 合批）以保持列对齐清晰。
   - **严禁记录消融与开发临时测试**：开发过程中的消融实验（如局部开关对照、单算子微基准、中间迭代试跑、已撤回原型）**不得写入 `MODELS.md`**，应按需沉淀至 `skills/performance-optimization/SKILL.md` 或 `docs/`。
   - **固定章节与跳转结构**：必须维持「**第 0 章 术语与口径说明** → **第 1 章 总体模型总览表**（多列展示模型、类别、前端、架构、参数量、权重大小、开源链接、已测形态与精准 `<a id="...">` 跳转锚点）→ **按模型大类分章**（LLM / VLM & Omni / Embedding & Rerank / ASR / Diffusion / ONNX）→ **大类下按模型分小节** → **小节内按硬件/部署条件分多列表记录**」的层次结构，新增或改动条目后须验证全部总览跳转锚点零死链。

---

## 6. Release 发版与双架构统一单 `.deb` 打包规范

本仓库正式发行统一采用 **双架构单一自包含 `.deb` 包模式**：SoC `arm64`（`cv84x6-gguf-jit_<VERSION>_arm64.deb`）与 PCIe `amd64`（`cv84x6-gguf-jit_<VERSION>_amd64.deb`，在 Ubuntu 16.04 容器内构建，全包 `GLIBC <= 2.23` 兼容 Ubuntu 16.04–26.04）。每架构单包一次性内置 **4 套上游套件**（零改动 `llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp` 与受控最小补丁 `OpenBMB/llama.cpp-omni`）及 **3 套插件 ABI（v3 / v4 / omni）** 的 `libggml-cv84x6.so`，支持从历史双包与旧独立 `cv84x6-gguf-jit-omni` 包通过 APT 平滑升级。所有发版必须严格遵守以下规范：

### 6.1 唯一版本源、上游清单锁定与不可覆盖原则
- 仓库根目录 **`VERSION`** 为唯一版本源（SemVer），`CMakeLists.txt` 与 `packaging/build_debs.sh` 统一从此文件读取，**严禁在源码、脚本或控制文件中多处硬编码版本号**。
- **`packaging/upstream.env`** 为 4 套上游（`ggml-org/llama.cpp`、`ggml-org/whisper.cpp`、`leejet/stable-diffusion.cpp`、`OpenBMB/llama.cpp-omni`）的唯一版本锁定清单（含仓库 URL、Tag/版本标识与精确 40 位 Commit SHA），由 `packaging/build_debs.sh`、`packaging/build_pcie_debs.sh` 与 `.github/workflows/release-gate.yml` 统一加载。`llama.cpp-omni` 最小补丁 `packaging/patches/llama-cpp-omni-fixes.patch` 随包归档至 `/usr/share/doc/cv84x6-gguf-jit/`。
  - 发版前通过 **`bash packaging/check_upstream_releases.sh`**（支持 `--json` / `--update`，纯 Python 标准库）自动对比三大上游最新正式 Release（`llama.cpp` / `whisper.cpp` 自动过滤 `pre-release` 并要求 `v*` 正式 Tag；`stable-diffusion.cpp` 跟踪官方 `master-*` 正式 Release）；如需升级上游，必须经由 PR 更新 `packaging/upstream.env` 并通过完整 CI 后再打 Tag，确保构建 100% 可复现。
- Git Tag 与 GitHub Release 统一命名为 **`v<VERSION>`**（例如 `v1.4.2`）。每次影响发布产物的新版本必须递增 `VERSION` 并创建新 Tag，**严禁使用 `gh release upload --clobber` 覆盖已发布版本的资产或重打已公开 Tag**。

### 6.2 双架构统一单 `.deb` 包结构与三套插件分流设计

| 产物文件名 | 包名与运行依赖 | 包含内容与许可 |
|---|---|---|
| `cv84x6-gguf-jit_<VERSION>_arm64.deb` | `cv84x6-gguf-jit`（`Depends: sophon-soc-libsophon \| sophon-libsophon, libc6 (>= 2.34), libstdc++6 (>= 11), libgcc-s1 (>= 3.0), libssl3 (>= 3.0.0)`） | ① 零改动 `llama.cpp`（11 个 `llama-*` + 私有库 + ABI v3 `libggml-cv84x6.so`，开启 OpenSSL HTTPS）；② 零改动 `whisper.cpp`（3 个 `whisper-*` + 私有库 + ABI v3 插件）；③ 零改动 `stable-diffusion.cpp`（2 个 `sd-*` + 私有库 + ABI v4 `GGML_MAX_NAME=160` 插件）；④ `OpenBMB/llama.cpp-omni`（2 个 `llama-omni-*` + 私有库 + Omni `libggml-base.so.0` 专用插件）；⑤ `bin/` 下 18 个极简 POSIX `exec` 路由包装器；⑥ `/usr/share/doc/cv84x6-gguf-jit/` 内附本仓 Apache-2.0 `LICENSE` & `NOTICE`、4 套上游 MIT `LICENSE.*`、`llama-cpp-omni-fixes.patch` 及 `README.upstream` |
| `cv84x6-gguf-jit_<VERSION>_amd64.deb` | `cv84x6-gguf-jit`（`Depends: sophon-libsophon \| sophon-soc-libsophon, libc6 (>= 2.23)`，不硬依赖宿主 `libstdc++6`/`libgcc-s1`/`libssl3`） | 与 `arm64` 同构的 4 套上游套件、18 个包装器与 3 套插件（`libggml-cv84x6.so` 静态隐藏链接 `libstdc++`/`libgcc`），并在 `libexec/*/lib/` 内置私有 `libstdc++.so.6`、`libgcc_s.so.1`、`libssl.so.3`、`libcrypto.so.3`，全包 ELF 强制满足 `GLIBC <= 2.23` 与 `PT_LOAD` 对齐不变量 |

- 每次 Release 必须同时附带各自的 `<deb>.sha256` 与合并 `SHA256SUMS`（覆盖 `arm64` 与 `amd64` 全部 `.deb` 文件）。
- **三套插件 ABI（v3 / v4 / omni）透明共存**：`llama.cpp` 与 `whisper.cpp` 共用 GGML Backend API v3（`GGML_MAX_NAME=64`，`libggml-base.so.1`，默认 `libexec/whisper/lib/libggml-cv84x6.so` 相对软链至 `../../llama/lib/libggml-cv84x6.so`）；`stable-diffusion.cpp` 配套独立编制的 ABI v4（`GGML_MAX_NAME=160`，`libggml-base.so.1`）插件位于 `libexec/sd/lib/libggml-cv84x6.so`；`llama.cpp-omni` 配套独立编制的 Omni（`libggml-base.so.0`）插件位于 `libexec/omni/lib/libggml-cv84x6.so`。`bin/` 下的 18 个路由包装器在 `GGML_BACKEND_PATH` 未设置或指向另一套内置插件时自动切换至本套件对应插件；若用户显式指向外部自定义测试 `.so`（或对 omni 设置 `CV84X6_OMNI_BACKEND_PATH`），则原样透传不覆盖。

### 6.3 目录隔离、全局环境与冲突互斥红线
1. **统一隔离安装根目录**：全部可执行文件、私有共享库与三套插件统一安装到 **`/opt/sophon/cv84x6-gguf-jit`** 下：
   - `bin/`：严格仅暴露 **18 个带前缀的路由包装器**（11 个 `llama-*`：`llama-cli`, `llama-server`, `llama-bench`, `llama-batched-bench`, `llama-completion`, `llama-embedding`, `llama-mtmd-cli`, `llama-perplexity`, `llama-quantize`, `llama-gguf-split`, `llama-tokenize`；3 个 `whisper-*`：`whisper-cli`, `whisper-server`, `whisper-bench`；2 个 `sd-*`：`sd-cli`, `sd-server`；2 个 `llama-omni-*`：`llama-omni-server`, `llama-omni-cli`，默认设置 `OMNI_T2W_DEVICE=gpu:0` 与 `OMNI_O5_WARMUP_SPEECH=1`）。
   - `libexec/{llama,whisper,sd,omni}/{bin,lib}`：各上游套件独立二进制与私有共享库，避免同名 `libggml.so` / `libggml-base.so` 版本与 ABI 冲突。
   - 各套件 ELF 二进制设置 `RUNPATH=$ORIGIN/../lib`，上游共享库设置 `RUNPATH=$ORIGIN`，三套插件 `libggml-cv84x6.so` 均设置 `RUNPATH=$ORIGIN:/opt/sophon/libsophon-current/lib`（严禁使用旧式 `RPATH`），`libggml.so` 静态校验已内嵌对应套件的 `GGML_BACKEND_DIR`；全部 4 套件插件 `NEEDED` 严格限制为 0 `libbmrt.so`、0 `libgomp.so`、精确 **25/25** `libbmlib.so.0` 无版本白名单符号（唯一权威来源：`packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt`）。
   - **严禁向 `/usr/bin`、`/usr/lib`、`/etc/ld.so.conf.d/` 写入任何文件**，避免污染系统库或同板 `cv84x6-llm-server`。
   - **严禁打包任何无前缀通用名命令**（如 `main`、`server`、`bench`、`quantize`、`sd`、`test-*`）。
2. **全局环境变量（均为 `conffiles`）**：
   - `/etc/profile.d/cv84x6-gguf-jit.sh` 与 `/etc/environment.d/90-cv84x6-gguf-jit.conf`：去重将 `/opt/sophon/cv84x6-gguf-jit/bin` 加入 `PATH`，默认设置 **`LLAMA_CACHE="${LLAMA_CACHE:-/data/llama-data}"`** 与 **`GGML_BACKEND_PATH="${GGML_BACKEND_PATH:-/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so}"`**（运行 `sd-*` / `llama-omni-*` 时包装器自动路由至对应插件）。
   - **`postinst` / `postrm` 数据安全约束**：`postinst` 自动创建 `/data/llama-data`（`chmod 1777`）并清理旧 `cv84x6-gguf-jit-omni` 残留 conffile；`postrm purge` 仅允许 `rmdir /data/llama-data 2>/dev/null || true` 清理空目录，**严禁 `rm -rf /data/llama-data` 删除用户已下载模型**。
3. **Ubuntu 源互斥、旧包平滑升级与命令覆盖防护**：
   - `DEBIAN/control` 声明 **`Replaces: cv84x6-llama-cpp, libggml-cv84x6, cv84x6-gguf-jit-omni`**（从历史双包或独立 omni 包直接 `apt-get install ./cv84x6-gguf-jit_*.deb` 即可自动替换并保留 `/data/llama-data`），同时声明覆盖四大生态共 **26 个关联包**的 **`Conflicts` 与 `Breaks`**（`cv84x6-gguf-jit-omni`, `cv84x6-llama-cpp`, `libggml-cv84x6`, `llama.cpp`, `llama-cpp`, `llama.cpp-tools`, `llama-cpp-tools`, `llama.cpp-examples`, `llama-cpp-server`, `libllama0`, `libllama-dev`, `libggml0`, `libggml-dev`, `libggml-cpu`, `sophon-llama-cpp`, `whisper.cpp`, `whisper-cpp`, `whisper.cpp-tools`, `whisper-cpp-tools`, `libwhisper0`, `libwhisper-dev`, `sophon-whisper-cpp`, `stable-diffusion.cpp`, `stable-diffusion-cpp`, `sd-cpp`, `sophon-sd-cpp`）。
   - `DEBIAN/preinst` 在 `install|upgrade` 前扫描 `/usr/bin`、`/usr/local/bin`、`/bin`、`/sbin`、`/usr/sbin`，若检测到指向 `/opt/sophon/cv84x6-gguf-jit/` 之外的任一同名 `llama-*` / `whisper-*` / `sd-*` / `llama-omni-*` 命令（覆盖全部 18 命令），必须明确列出冲突路径并中止安装（仅允许用户显式设置 `CV84X6_ALLOW_CMD_SHADOW=1` 绕过）。

### 6.4 标准构建与发版验收流程
```bash
# 0. 可选：探测上游是否有新正式 Release（仅查看，如需升级改 --update 并走 PR）
bash packaging/check_upstream_releases.sh

# 1. SoC arm64：按 packaging/upstream.env 锁定版本交叉编译 4 套上游（含 llama.cpp-omni 最小补丁）
#    以及本仓库 3 套严格 -Wall -Wextra -Werror 插件（v3 / v4 / omni），再调用 build_debs.sh 打包：
#    （完整 CMake 标志参见 .github/workflows/release-gate.yml）
LLAMA_CPP_DIR=/path/to/llama.cpp \
LLAMA_BUILD_DIR=/path/to/llama-build-aarch64 \
WHISPER_CPP_DIR=/path/to/whisper.cpp \
WHISPER_BUILD_DIR=/path/to/whisper-build-aarch64 \
SD_CPP_DIR=/path/to/stable-diffusion.cpp \
SD_BUILD_DIR=/path/to/sd-build-aarch64 \
OMNI_SRC_DIR=/path/to/llama.cpp-omni \
OMNI_BUILD_DIR=/path/to/omni-build-aarch64 \
CV84X6_V3_BUILD_DIR=/path/to/build-aarch64-v3 \
CV84X6_V4_BUILD_DIR=/path/to/build-aarch64-v4 \
CV84X6_OMNI_BUILD_DIR=/path/to/build-aarch64-omni \
OUT_DIR=/path/to/release-out/arm64 \
bash packaging/build_debs.sh

# 2. PCIe amd64：在 Ubuntu 16.04 (glibc <= 2.23) Docker 构建器中一键构建并执行多发行版容器验收
bash packaging/build_pcie_debs.sh --out-dir /path/to/release-out/amd64
bash packaging/test_debs_pcie_docker.sh --deb-dir /path/to/release-out/amd64
```

**正式发版前必须逐项确认以下 G1–G7 门禁全部通过（完整流程见 [docs/release-testing.md](docs/release-testing.md)）**：
1. **无实机 CI 自动门禁（G1–G6）全绿**：
   - 更新 `VERSION`（及按需更新 `packaging/upstream.env`）合并至 `main` 后，确认 `.github/workflows/ci.yml` 全绿（GCC / Clang `-Werror` + ASan/UBSan/LSan 全部 **34/34 Host CTest** 含 `test_isa_verifier_emu` 与仿真单测 + TSan `test_ggml_backend` + G4 `tools/run_llama_e2e_ci.sh` + 上游 6 套后端插件测试 `tools/run_upstream_plugin_ci.sh` + 全链路仿真 `tools/run_sim_ci.sh --tier full` + AArch64 交叉编译 + G6 **25 符号** ABI 白名单与合规检查）；
   - 推送 `v<VERSION>` Git Tag 自动触发 `.github/workflows/release-gate.yml`：并行执行 SoC `arm64` 统一单包构建与 Ubuntu 22.04 ARM64 QEMU 6 步验收（`packaging/test_debs_qemu.sh`）以及 PCIe `amd64` 统一单包构建（`packaging/build_pcie_debs.sh`）与 Ubuntu 16.04/22.04 Docker 6 步验收（`packaging/test_debs_pcie_docker.sh`），核验两架构全部 4 套件（llama/whisper/sd/omni，共 8 份）插件精确 **25/25** `libbmlib.so.0` 白名单、独立 `.deb.sha256` 与合并 `SHA256SUMS`，全部绿灯后自动创建非覆盖 **Draft GitHub Release**。
2. **板端极简终审（G7，1–5 分钟）全绿**：
   - 在真实 CV84X6 EVB（Ubuntu 22.04 `arm64`）执行 `tools/release_evb_smoke.sh`：
     - **G7-A**：`cv84x6_silicon_fuzz`（确定性种子随机算子组合实硅 Fuzz，覆盖 4 大算子族 × 5 种核宽拓扑 + 1024 MiB 投毒，`Cos >= 0.999`、`0 NaN/Inf`、`ION leak = 0 B`、`mbox fails = 0`）；
     - **G7-B**：单一整合 `.deb` 真机安装、零 env 三套件探活（`llama-cli --list-devices`、`whisper-cli --help`、`sd-cli --help`）与双 ABI ELF 审计、双架构轻量复杂真机模型（Hybrid GDN+FA + 64-Expert Sparse MoE）1024 MiB 投毒 100% 逐字节一致 + PPL + `pp512`/`tg128` + `CB B=8` `fallback=0`、同板 `:8000` 共存、保数据 `apt-get purge cv84x6-gguf-jit` 及板端清场归零。
3. **审阅发布与公网复核**：确认 G1–G7 全绿后，将 Draft GitHub Release 补充 Release Notes 并正式 Publish，最后公网回下载验证 `sha256sum -c SHA256SUMS`。

---

## 7. `skills/` 规范、经验沉淀与 `TODO.md` 持续进化契约（强制执行）

本仓库通过 `TODO.md` 与 `skills/` 目录构建面向 Code Agent 的持续自进化工程知识库。所有在本仓库执行代码编写、模块化重构、算子适配、性能优化、前端对接或核心排障的 Code Agent，必须遵守以下闭环流程：

1. **动手前先读 `TODO.md` 与对应 `skills/*/SKILL.md`**：
   - **编写、拆分或审查任何 C++17 代码前必读** [`skills/coding-standards/SKILL.md`](skills/coding-standards/SKILL.md)（4 目标架构分层、接口与拆分原则、资源所有权、RAII/并发/错误传播与提交规范），涉及 GGML 插件实现同步查阅 [`skills/coding-standards/references/ggml-backend.md`](skills/coding-standards/references/ggml-backend.md)；
   - 算子/新架构原语适配前必读 [`skills/operator-adaptation/SKILL.md`](skills/operator-adaptation/SKILL.md)；
   - 性能优化前必读 [`skills/performance-optimization/SKILL.md`](skills/performance-optimization/SKILL.md)（特别核对 Roofline 边界与负向避坑录，禁止重做已证伪方向）；
   - 对接或升级 `llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp` 等 GGML 前端前必读 [`skills/ggml-frontend-integration/SKILL.md`](skills/ggml-frontend-integration/SKILL.md)。
2. **交付时自动沉淀经验到 `skills/`（不得遗漏）**：
   - 凡涉及**新增/改动算子原语、新架构拓扑支持、性能优化（包括实测有效与实测无效/反降速的负向对照）、新前端对接或实硅硬件缺陷修复**的 PR，Code Agent 必须在同一 PR 中自动将提炼后的经验追加到对应 `skills/*/SKILL.md` 的「增量实战记录」或对应章节；
   - 若开拓全新独立专题（如 `audio-asr`、`diffusion-dit` 等），可按 `SKILL.md` 规范新建 `skills/<topic>/SKILL.md` 并在 `skills/README.md` 索引表登记；
   - 每条新增经验必须满足 [`skills/README.md`](skills/README.md) 规定的 5 项质量标准：**有实测数据/源码依据（零臆想）、写清适用边界、保留负向对照、精炼去重、严格脱敏（0 未公开模型代号、0 本机路径、0 私网 IP、0 凭据、0 内部工单号）**。
3. **同步更新 `TODO.md` 进度**：
   - 每完成或推进 `TODO.md` 中的任一子项，在合入 PR 时同步更新对应勾选状态（`[ ]` -> `[-]` -> `[x]`）与简明实测结论，确保路线图与仓库代码状态始终一致。
   - 提交前必须执行 `bash tools/ci_compliance_check.sh --mode pr`，确保 `skills/` 与 `TODO.md` 的所有新增内容 100% 通过合规与脱敏门禁。
