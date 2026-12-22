# AGENTS.md — `cv84x6-gguf-jit` Code Agent 开发指南与工程红线

本文件面向在 `zfsopv/cv84x6-gguf-jit` 仓库工作的自动化编码 Agent 与研发工程师。改动代码前请先通读本指南并严格遵守每条硬件、精度与仓库边界约束。

---

## 1. 项目定位与不可突破的红线

1. **零外部编译/运行框架依赖**：
   - 严禁引入 `tpu-mlir`、`libbmrt.so`、`SAIL`、`PyTorch`、`libgomp.so`（OpenMP）或任何预编译二进制指令 blob。
   - `libggml-cv84x6.so` 的 `readelf -d` 直接 `NEEDED` 仅允许包含 `libggml-base.so.1`、`libbmlib.so.0`（板端）及系统 C/C++ 标准库。
2. **零侵入上游 GGML 前端（`llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp`）**：
   - 上游 `llama.cpp v1.2.0`（commit `7b923e60`）及其他 GGML 前端（`whisper.cpp`、`stable-diffusion.cpp`）保持 **0 行源码修改**，本仓库所有能力必须通过 GGML Backend API v3 外置插件 `libggml-cv84x6.so`（`GGML_BACKEND_PATH`）交付。
   - 严禁触碰同机其他独立仓库（`cv84x6-llm-server`、`tpu-mlir`、`llama.cpp`）。
3. **纯拓扑 DAG 图匹配（禁止模型名硬编码）**：
   - `src/ggml_graph_plan.cpp` 及所有执行器必须**仅根据 GGML 算子拓扑、张量形状、量化类型与 `op_params`** 判定快路径，严禁通过 GGUF 模型名/架构字符串写特化分支（`if (model == "qwen3.6")` 等）。
   - 不支持的算子链或异常掩码/索引必须**安全回退通用路径或上游 CPU 后端**，绝不可静默算错。
4. **严格无损原则（绝不用降精度换数字）**：
   - 保留原始 GGUF 量化编码与等价 DQ2 展开，禁止引入有损二次量化、强行合并不同 FP16 scale 的分组折叠或改变 NaN/舍入语义的指令替换。
   - 任何优化必须通过全词表 FP32 对比、PPL 零退化、`CV84X6_POISON_ION_MIB=1024` 逐位一致以及多路并发零串扰验证。

---

## 2. 整体架构框架与代码地图

本仓库按 4 个 CMake 目标明确分层：**`cv84x6_core`**（纯无设备依赖 ISA/GGUF/JIT 原语）→ **`cv84x6_ggml_plan`**（纯拓扑 GGML 图匹配与 MTP 生成，无设备依赖）→ **`cv84x6_runtime`**（`CV84X6_ENABLE_BMLIB` 裸 `bmlib`/ION/提交同步）→ **`ggml-cv84x6`**（GGML Backend API v3 插件，薄 C ABI 入口 `src/ggml_backend_cv84x6.cpp` + 模块化实现目录 `src/backend/`）。

> **强制阅读**：编写、拆分或审查任何 C++17 代码前，必读 **[`skills/coding-standards/SKILL.md`](skills/coding-standards/SKILL.md)**（编译目标依赖图、模块拆分与命名、资源所有权表、RAII/并发/错误传播与提交规范）；改动后端插件必读 **[`skills/coding-standards/references/ggml-backend.md`](skills/coding-standards/references/ggml-backend.md)**（新增算子、派发优先级、MoE 拆解与缓存失效反例）。

| 模块 | 所属目标 / 关键文件 | 核心职责 |
|---|---|---|
| **ISA 与硬件描述符** | `cv84x6_core`: `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 12 类 BDC/GDMA/MsgSync/Cmp/Gather 描述符位域编码、`CoreTopology`、`CV84X6_CORE_LIST` 解析、保 Tag 45-bit `PatchTable`、`static_program.hpp` |
| **GGUF 解析与无损重排** | `cv84x6_core`: `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 读取、多线程分面重排、2B 对称 Scale（`Q4_0`/`Q8_0`）无损压缩、精确去量化参考 |
| **通用算子与多模态 JIT 原语** | `cv84x6_core`: `src/jit_{matmul,ops,layer,moe,qwen4_primitives,audio_encdec,bidir_shortconv,diffusion_2d}.cpp`, `src/vision.cpp` | `dq2`/`BF16` 矩阵、16-Lane RMSNorm、多流 FA、3-Slot 环缓 GDN、Sparse MoE `GDMA_gather` 1-Launch、Qwen4 HC/QSA/PLE、1D Conv/双向 Encoder/ShortConv、2D Diffusion/DiT 与 1-Template ViT |
| **纯拓扑图计划与 MTP** | `cv84x6_ggml_plan`: `src/ggml_graph_plan.cpp`, `src/jit_mtp.cpp` | 纯拓扑/形状/类型/`op_params` 图匹配（0 模型名分支、0 设备依赖）与 MTP 指令生成 |
| **裸 `bmlib` 运行时** | `cv84x6_runtime`: `include/cv84x6/runtime.hpp`, `src/runtime.cpp`, `src/engine.cpp`, `src/vision_encoder.cpp` | 64 位 `_u64` `IonBuffer` RAII（Cached `mmap` + DMA 一致性守卫）、`bm_set_core_affinity`、`bm_thread_sync_from_core`、`sg_api_multi_fullnet` 协议打包与独立推理引擎 |
| **GGML 后端插件模块** | `ggml-cv84x6`: `src/ggml_backend_cv84x6.cpp`（薄 C 入口）+ `src/backend/{registry,device,buffer,context,capabilities,dispatch,graph_cache,fallback*,logits,dense*,bidir*,whisper*,sd*,qwen4}.cpp`, `src/backend/{moe,hc}/` | GGML Backend API v3/v4 插件注册、设备/缓冲/实例分层所有权、纯拓扑派发与指纹缓存、延迟 logits 读回、单算子回退与各模态执行器（已彻底消除 `.inl` 文本包含） |
| **发版与双 `.deb` 打包** | `VERSION`, `packaging/build_debs.sh`, `packaging/ci_bmlib_stub/`, `packaging/test_debs_qemu.sh` | 唯一版本源、双 `arm64` `.deb` 隔离打包与静态审计、22 符号洁净 CI 链接桩（严禁入 `.deb`）、Ubuntu 22.04 ARM64 QEMU 容器双 `.deb` 验收 |
| **无实机 CI 与发布门禁** | `.github/workflows/{ci,release-gate}.yml`, `tools/ci_compliance_check.sh`, `tools/gen_synthetic_gguf.py`, `tools/run_llama_e2e_ci.sh`, `tools/run_upstream_plugin_ci.sh`, `tools/cv84x6_silicon_fuzz.cpp`, `tools/release_evb_smoke.sh`, `docs/release-testing.md` | G1–G6 全自动无实机 GitHub Actions CI（编译/Sanitizers/ISA 仿真/合成 GGUF E2E/上游 6 套插件测试/QEMU `.deb`/22 符号 ABI 与合规门禁）与 G7 极简真机实硅 Fuzz/烟测流程 |
| **回归单测套件** | `tests/test_*.cpp`, `tests/isa_{verifier,emulator}.{hpp,cpp}` | 18 组 Host CTest（含 G2/G3 `test_isa_verifier_emu`、49-op `test_ggml_op_parity`、`test_runtime_fault_inject`、`test_ggml_logits_readback`、`test_sd_backend_graph` 与全栈 JIT/后端回归） |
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

**所有代码改动提交 PR 前必须通过以下三套 `-Werror` CTest（Host 18/18 全绿，0 警告、0 泄漏）以及 G4/上游 6 套插件/G6 宿主机无实机门禁**：

```bash
# 1. Host Release (-Werror)（含 G2/G3 test_isa_verifier_emu）
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-rel -j"$(nproc)"
ctest --test-dir build-rel --output-on-failure

# 2. Host Debug ASan + UBSan + LSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCV84X6_ENABLE_SANITIZERS=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-asan -j"$(nproc)"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure

# 3. G4 零硬件上游 llama.cpp 合成 GGUF 端到端回归 + G6 合规/ABI 门禁
LLAMA_BUILD_DIR=/path/to/llama-build-host CV84X6_BUILD_DIR=./build-rel \
  bash tools/run_llama_e2e_ci.sh
bash tools/ci_compliance_check.sh --mode pr

# 4. Board Release (aarch64 EVB 或使用 22 符号 CI stub 交叉编译复测)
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

## 5. 板端真机验收与基准测试纪律

1. **区分开发校验与正式 Release 性能**：
   - **开发校验**：开启 `CV84X6_POISON_ION_MIB=1024`，执行全词表 FP32 哈希对比、同进程连续多请求一致性、8 路并发（含延迟到达）零串扰与 PPL 复核。
   - **Release 性能基准**：**务必关闭** `CV84X6_POISON_ION_MIB`、关闭全词表读回校验探针、关闭跨请求前缀缓存（`--cache-ram 0`），只测开源社区原版 GGUF（排除自转非社区权重），使用原生 `llama-server` / `llama-bench` / `llama-batched-bench` 实测并如实标注口径（首词 TTFT、解码 TPS、峰值 ION、`fallback=0`）。
2. **远程与防阻塞规范**：
   - 所有板端 SSH 命令强制加 `timeout -k` 与 `ssh -n ... < /dev/null`；交互类 CLI（`llama-cli` / `llama-completion`）强制加 `--single-turn` / `-no-cnv` 防止 `stdin` 阻塞。
   - 测试完毕彻底删除板端临时目录，回读确认 `ION used: 0 bytes (0%)`、`mbox fails=0`、无残留进程，严禁删除公共 GGUF 模型缓存目录。
3. **提交与文档规范**：
   - 代码修复/功能 PR 聚焦源码与对应回归单测（`tests/`），严禁删除或跳过已有单测；每项核心 bug 修复必须附最小可复现单测。
   - `README.md` 保持简洁实用；模型源链接、性能与精度统一维护在 `MODELS.md`；深度消融与审计报告归档至 `docs/`。

---

## 6. Release 发版与双 `.deb` 打包规范（`v1.0.0` 起执行）

本仓库正式发行采用 **Debian `.deb` 双包模式**，所有发版必须严格遵守以下规范：

### 6.1 唯一版本源与不可覆盖原则
- 仓库根目录 **`VERSION`** 为唯一版本源（SemVer，自 `1.0.0` 起步），`CMakeLists.txt` 与 `packaging/build_debs.sh` 统一从此文件读取，**严禁在源码、脚本或控制文件中多处硬编码版本号**。
- Git Tag 与 GitHub Release 统一命名为 **`v<VERSION>`**（例如 `v1.0.0`）。每次影响发布产物的新版本必须递增 `VERSION` 并创建新 Tag，**严禁使用 `gh release upload --clobber` 覆盖已发布版本的资产或重打已公开 Tag**。

### 6.2 双 `arm64` `.deb` 包职责拆分

| 产物文件名 | 包名与依赖 | 包含内容与许可 |
|---|---|---|
| `cv84x6-llama-cpp_<VERSION>_arm64.deb` | `cv84x6-llama-cpp`（`Depends: libc6 (>= 2.34), libstdc++6 (>= 11), libgcc-s1 (>= 3.0), libssl3 (>= 3.0.0)`） | 零改动上游 `ggml-org/llama.cpp v1.2.0`（`GGML_BACKEND_DL=ON`, `GGML_BACKEND_DIR=/opt/sophon/cv84x6-llama-cpp/lib`, `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod`, `LLAMA_OPENSSL=ON`）交叉编译的 11 个 `llama-*` 可执行文件与私有共享库；附上游 MIT `LICENSE` 与 `README.upstream` |
| `libggml-cv84x6_<VERSION>_arm64.deb` | `libggml-cv84x6`（`Depends: cv84x6-llama-cpp (>= <VERSION>), sophon-soc-libsophon, libc6 (>= 2.34), libstdc++6 (>= 11)`） | 原生 CV84X6 4 核 NPU 外置插件 `libggml-cv84x6.so`（0 `libbmrt.so`、0 `libgomp.so`）；附 Apache-2.0 `LICENSE` 与 `NOTICE` |

- 每次 Release 必须同时附带 `SHA256SUMS`（覆盖上述两个 `.deb` 文件）。

### 6.3 目录隔离、全局环境与冲突互斥红线
1. **统一隔离安装根目录**：全部可执行文件与私有共享库统一安装到 **`/opt/sophon/cv84x6-llama-cpp/{bin,lib}`**。
   - 可执行文件设置 `RUNPATH=$ORIGIN/../lib`，上游共享库设置 `RUNPATH=$ORIGIN`，插件 `libggml-cv84x6.so` 设置 `RUNPATH=$ORIGIN:/opt/sophon/libsophon-current/lib`（严禁使用 `RPATH`）。
   - **严禁向 `/usr/bin`、`/usr/lib`、`/etc/ld.so.conf.d/` 写入任何文件**，避免污染系统级 `libggml` / `libllama` 或同板 `cv84x6-llm-server`。
   - **严禁打包任何无 `llama-*` 前缀的通用名命令**（如 `main`、`server`、`bench`、`quantize`、`test-*`）。
2. **全局环境变量（均为 `conffiles`）**：
   - `cv84x6-llama-cpp` 写入 `/etc/profile.d/cv84x6-llama-cpp.sh` 与 `/etc/environment.d/90-cv84x6-llama-cpp.conf`：去重将 `/opt/sophon/cv84x6-llama-cpp/bin` 加入 `PATH`，并默认设置 **`export LLAMA_CACHE="${LLAMA_CACHE:-/data/llama-data}"`**（使 `-hf` / `-mu` 自动拉取 GGUF 默认落盘到 `/data/llama-data`）。
   - `libggml-cv84x6` 写入 `/etc/profile.d/cv84x6-gguf-jit.sh` 与 `/etc/environment.d/90-cv84x6-gguf-jit.conf`：全局配置 **`export GGML_BACKEND_PATH="/opt/sophon/cv84x6-llama-cpp/lib/libggml-cv84x6.so"`**。
   - **`postinst` / `postrm` 数据安全约束**：`postinst` 自动创建 `/data/llama-data`（`chmod 1777`）；`postrm purge` 仅允许 `rmdir /data/llama-data 2>/dev/null || true` 清理空目录，**严禁 `rm -rf /data/llama-data` 删除用户已下载模型**。
3. **Ubuntu 镜像与命令冲突互斥**：
   - 两个包均声明 APT `Conflicts` 与 `Breaks`（覆盖 `llama.cpp`、`llama-cpp`、`llama.cpp-tools`、`llama-cpp-tools`、`llama.cpp-examples`、`llama-cpp-server`、`libllama0`、`libllama-dev`、`libggml0`、`libggml-dev`、`libggml-cpu`、`sophon-llama-cpp`）。
   - `cv84x6-llama-cpp` 的 `DEBIAN/preinst` 在 `install|upgrade` 前扫描 `/usr/bin`、`/usr/local/bin`、`/bin`、`/sbin`、`/usr/sbin`，若检测到指向本安装目录之外的同名 `llama-*` 命令，必须明确列出冲突路径并中止安装（仅允许用户显式设置 `CV84X6_ALLOW_CMD_SHADOW=1` 绕过）。

### 6.4 标准构建与发版验收流程
```bash
# 1. 在交叉编译环境构建上游 llama.cpp (零改动) 与本仓库 libggml-cv84x6.so
#    上游 CMake 关键参数：
#      -DGGML_BACKEND_DL=ON -DGGML_BACKEND_DIR=/opt/sophon/cv84x6-llama-cpp/lib
#      -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod -DLLAMA_OPENSSL=ON
#
# 2. 使用仓库脚本打包并执行全部静态门禁（ELF / RUNPATH / NEEDED / OpenSSL / 隔离 / dpkg-deb / SHA256SUMS）
LLAMA_CPP_DIR=/path/to/llama.cpp \
LLAMA_BUILD_DIR=/path/to/llama-build-aarch64 \
CV84X6_BUILD_DIR=/path/to/cv84x6-build-aarch64 \
OUT_DIR=/path/to/release-out/v1.0.0 \
bash packaging/build_debs.sh
```

**正式发版前必须逐项确认以下 G1–G7 门禁全部通过（完整流程见 [docs/release-testing.md](docs/release-testing.md)）**：
1. **无实机 CI 自动门禁（G1–G6）全绿**：
   - 更新 `VERSION` 合并至 `main` 后，确认 `.github/workflows/ci.yml` 全绿（GCC 11 / Clang 14 `-Werror` + ASan/UBSan/LSan 全部 **18/18 Host CTest** 含 `test_isa_verifier_emu` + G4 `tools/run_llama_e2e_ci.sh` + 上游 6 套后端插件测试 `tools/run_upstream_plugin_ci.sh` + AArch64 交叉编译 + G6 22 符号 ABI 白名单与合规检查）；
   - 推送 `v<VERSION>` Git Tag 自动触发 `.github/workflows/release-gate.yml`：自动完成 Ubuntu 22.04 `arm64` multiarch 双 `.deb` 打包、`packaging/build_debs.sh` 静态门禁、G6 `--mode release` 校验、G5 `packaging/test_debs_qemu.sh`（ARM64 QEMU 容器内 `preinst` 冲突拦截 + `apt-get install` + 零 env + `dlopen` + 保数据 `apt-get purge`），并生成非覆盖 **Draft GitHub Release**。
2. **板端极简终审（G7，1–5 分钟）全绿**：
   - 在真实 CV84X6 EVB（Ubuntu 22.04 `arm64`）执行 `tools/release_evb_smoke.sh`：
     - **G7-A**：`cv84x6_silicon_fuzz`（确定性种子随机算子组合实硅 Fuzz，覆盖 4 大算子族 × 5 种核宽拓扑 + 1024 MiB 投毒，`Cos >= 0.999`、`0 NaN/Inf`、`ION leak = 0 B`、`mbox fails = 0`）；
     - **G7-B**：双 `.deb` 真机安装、零 env 探活、双架构轻量复杂真机模型（Hybrid GDN+FA + 64-Expert Sparse MoE）1024 MiB 投毒 100% 逐字节一致 + PPL + `pp512`/`tg128` + `CB B=8` `fallback=0`、同板 `:8000` 共存、保数据 `apt-get purge` 及板端清场归零。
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
