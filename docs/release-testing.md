# `cv84x6-gguf-jit` Release 测试流程与无实机 CI 门禁规范

本文档定义 `zfsopv/cv84x6-gguf-jit` 从日常 PR 合并到正式双架构单一整合 `.deb`（SoC `cv84x6-gguf-jit_<VERSION>_arm64.deb` + PCIe `cv84x6-gguf-jit_<VERSION>_amd64.deb`）Release 发布的**七层质量门禁（G1–G7）**。

设计核心原则：**把 90% 以上的缺陷拦截彻底脱离实机、前移至标准 GitHub Actions Linux CI（G1–G6）自动阻断**；真实 CV84X6 EVB 仅保留 **1–5 分钟极简终审（G7）**，聚焦“实硅算子随机组合 Fuzz + 单一整合 `.deb` 生命周期 + 轻量复杂模型投毒与并发回归”，防止任何重大精度、内存、并发或打包缺陷流入公开发行版。

---

## 1. 七层质量门禁全景（G1–G7）

| 门禁层 | 名称与核心防线 | 是否需要 EVB | 自动化入口 | 拦截的典型重大缺陷 |
|---|---|---|---|---|
| **G1** | 编译卫生、多编译器与内存安全 | 否（GitHub Actions） | `.github/workflows/ci.yml` | GCC 11 / Clang 14 `-Wall -Wextra -Werror` 告警、越界读写、UB、内存泄漏、AArch64 交叉编译断裂 |
| **G2** | 离线硬件描述符静态审计 | 否（CTest / CI） | `tests/isa_verifier.{hpp,cpp}` | 256B TPU协处理器 Tag 错位、256 KiB/lane LMEM 越界、1/2/4 核 `MsgSync` 槽位冲突或死锁、45-bit `PatchTable` 残缺 |
| **G3** | 开源软件 ISA 功能仿真 + 虚拟 NaN 投毒 | 否（CTest / CI） | `tests/isa_emulator.{hpp,cpp}`、`tests/test_isa_verifier_emu.cpp` | 未初始化 LMEM/ION 读脏、越界 DMA、DQ2（W4/W5/W6/W8/2B SymScale & 非 16 对齐尾列）/GLU/GQA/GDN/MoE `GDMA_gather`/HC+QSA+PLE/ViT/MTP 数值回归 |
| **G4** | 零硬件上游 `llama.cpp` 插件 E2E + 6 套官方后端测试 | 否（GitHub Actions） | `tools/gen_synthetic_gguf.py`、`tools/run_llama_e2e_ci.sh`、`tools/run_upstream_plugin_ci.sh` | 插件动态加载失败、GGML Backend API v3 符号断链、图匹配退化（`fallback>0`）、单算子 `op_params`/广播/视图回归、多后端调度器与采样链不兼容、核心架构/多模态投影器回归 |
| **G5** | 双架构容器单 `.deb` 6 步验收（`arm64` QEMU + PCIe `amd64` Ubuntu 16.04/22.04） | 否（GitHub Actions + Docker/QEMU） | `packaging/test_debs_qemu.sh`、`packaging/test_debs_pcie_docker.sh`、`packaging/build_debs.sh`、`packaging/build_pcie_debs.sh`、`packaging/upstream.env` | `.deb` 依赖缺失、`GLIBC > 2.23`（amd64）、`RUNPATH`/`OpenSSL 3.0`/`GGML_BACKEND_DIR` 断链、4 套件（llama/whisper/sd/omni）`preinst` 命令冲突拦截失效、旧双包与旧 `cv84x6-gguf-jit-omni` 平滑替换失败、零 env 环境变量丢失、三套插件（v3/v4/omni）`dlopen` 或路由/预热开关故障、`apt purge` 误删 `/data/llama-data` |
| **G6** | 仓库合规、卫生与三套插件 **25 符号**白名单 | 否（GitHub Actions） | `tools/ci_compliance_check.sh`、`packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt` | `VERSION` 与 Tag 不一致、模型名硬编码、本地路径/私网 IP/凭据/内部单号泄露、任一插件（v3/v4/omni）引入 `libbmrt.so`/`libgomp.so` 或越权 `libbmlib` 符号、损坏 `.deb` 或长清单含 CI stub 渗入 |
| **G7** | 统一单包全 4 套件实硅终审（随机算子 Fuzz + 4 套件全功能与退场核验） | **是（发版前 1–5 分钟）** | `tools/cv84x6_silicon_fuzz.cpp`、`tools/release_evb_smoke.sh`、`.github/workflows/release-gate.yml`（可选 `evb-full-silicon-gate`） | 真机固件/DMA/缓存一致性异常、1/2/4 核物理绑核实硅故障、1024 MiB 真实 ION 脏显存回归、单一 `.deb` 替换旧 `cv84x6-gguf-jit-omni` 冲突、4 套件零 env 与 25/25 ELF 退化、LLM/Embed/Rerank/OCR/Whisper/SD/Omni 单双工功能或时延回归、`:8000` 共存/ION/dmesg 退场异常 |

---

## 2. 无实机 CI 门禁详解（G1–G6）

### 2.1 G1：多编译器 `-Werror` + Sanitizers + TSan + AArch64 交叉编译

每次 PR 与推送至 `main` 均在 `ubuntu-22.04` Runner 上自动执行（完整清单以 `CMakeLists.txt` 与 `sim/CMakeLists.txt` 为准，含 `CV84X6_BUILD_SIM=ON` 共 **34 组 Host CTest**）：
1. **GCC Release（`-Wall -Wextra -Werror`）+ 全量 CTest（34/34）**；
2. **Clang Release（严格 `-Wall -Wextra -Werror`，0 告警）+ 全量 CTest（34/34）**；
3. **GCC Debug ASan + UBSan + LSan（`-Wall -Wextra -Werror`）+ 全量 CTest（34/34）** + **TSan 并发门禁（`test_ggml_backend`）**，要求 **0 泄漏、0 UB、0 数据竞争**；
4. **全链路仿真器 CI（`tools/run_sim_ci.sh --tier full`）**：开启 `CV84X6_ENABLE_BMLIB=ON` + `CV84X6_BUILD_SIM=ON`，覆盖 C1–C7（含单/双/四芯拓扑、TP/PP/C2C、SD 22/22 与 Omni 17/17 图回放）；
5. **AArch64 交叉编译（`-Wall -Wextra -Werror`）**：基于零专有代码的 **25 符号**洁净链接桩 `packaging/ci_bmlib_stub/` 构建板端 `libggml-cv84x6.so`，验证无需任何私有 SDK 即可在公网 CI 完成完整 `CV84X6_ENABLE_BMLIB=ON` 编译与链接。

> **25 符号洁净 ABI 桩约束（`packaging/ci_bmlib_stub/`）**：
> - `include/bmlib_runtime.h` 仅为最小 C ABI 声明（精确对齐目标 SDK 结构体尺寸与偏移），`bmlib_stub.c` 仅用于 CI 链接和容器 `dlopen()` 探活（所有函数返回安全失败码，使 `ggml_backend_score()` 返回 `0`）。
> - `packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt` 为 `libbmlib.so.0` 导出/引用符号的唯一权威白名单（当前精确 **25 个**无版本 C 符号）。若未来确实需要新增底层 `bmlib` 符号，必须在 PR 中同步更新白名单、桩实现与说明并经严格审校。
> - **绝对红线**：`libbmlib.so.0` 测试桩严禁进入任何发布 `.deb`（由 `build_debs.sh`、`test_debs_qemu.sh`、`test_debs_pcie_docker.sh` 和 `ci_compliance_check.sh` 多重强校验；全部通过先落盘 `dpkg-deb --contents` 清单文件并校验退出码后再扫描，避免损坏包或长清单被误放行）。

### 2.2 G2：离线硬件描述符静态审计（`tests/isa_verifier.{hpp,cpp}`）

在不启动任何硬件的前提下，对全部核心 `emit_*` 生成的 `MultiCoreCmdBuffer` 描述符流做静态结构校验：
- **256B TPU协处理器 Tag 对齐检查**：校验所有 `GDMA` 外部 DDR 偏移及动态基址绑定满足 256 字节对齐约束；
- **LMEM 容量边界检查**：校验每个 core 16-lane × 256 KiB LMEM 读写无越界、无非法重叠；
- **多核 `MsgSync` 拓扑检查**：验证 `1-core`（0 跨核同步）、`2-core`（`[0,1]` / `[2,3]` 物理 `msg_id` 硬件槽隔离）与 `4-core`（`[0,1,2,3]`）的 Send/Wait 配对完整且无死锁环路；
- **45-bit `PatchTable` 完整性**：验证所有需要动态重绑的 Tag 偏移完整登记，避免静默写错 DDR 地址。

### 2.3 G3：开源软件 ISA 功能仿真与虚拟 NaN 投毒（`tests/isa_emulator.{hpp,cpp}`）

`test_isa_verifier_emu` 在纯 C++17 宿主机环境中执行：
- 构建虚拟 ION 地址空间与每核 16-lane × 256 KiB LMEM，并在每次运行前用 `0x7FC07FC0`（FP32/BF16 NaN 载荷）全量投毒，同时启用严格 DMA 边界拦截；
- 使用确定性种子生成随机化尺寸/量化/核宽组合，逐一驱动实际 JIT 生成器并通过软件仿真器执行，与独立 FP32 CPU 参考比对：
  - DQ2 矩阵乘（W4 / W5 / W6 / W8 / 2B 对称 Scale 及 `N % 16 != 0` 非对齐尾列）
  - BF16 矩阵乘 + 后激活、Residual RMSNorm + Softcap、Fused SwiGLU / GEGLU
  - GQA（含无权重 V-Norm 与独立 Attention Gate）、GDN 连续合批
  - 片上 Sparse MoE `GDMA_gather` + Bucketed Prefill、HC + QSA + PLE、ViT、OutputHead Softcap、MTP Prologue
- 门禁阈值：全部用例 `Cos >= 0.999`、`0 NaN/Inf`、`0 OOB DMA`；在 GCC Release / Clang Release 均 `< 2s`，在 ASan+UBSan+LSan 下 `< 10s`。

### 2.4 G4：零硬件上游 `llama.cpp` 插件 E2E 回归（`tools/run_llama_e2e_ci.sh`）

使用纯 Python 标准库脚本 `tools/gen_synthetic_gguf.py` 动态生成 7 个微型合法 GGUF v3 模型（每模型仅数十至数百 KiB，总耗时 `< 10s`），驱动零改动上游 `llama.cpp` 二进制动态加载 `libggml-cv84x6.so`：
1. **G4.1 设备发现**：`llama-cli --list-devices` 必须成功识别 `CV84X6`；
2. **G4.2 5 种合成 LLM 拓扑匹配**：`dense_gqa`、`hybrid_gdn_fa`（`vocab=523` 非 16 对齐）、`sparse_moe`、`mixed_dense_moe`、`dense_qkv_bias` 全部满足 `llm_fused > 0` 且 `fallback = 0`；
3. **G4.3 跨请求确定性**：同一提示词连续两次贪心推理输出 100% 字节一致；
4. **G4.4 基准与连续合批工具链**：`llama-bench` 与 `llama-batched-bench (B=4)` 全部 `fallback = 0`；
5. **G4.5 向量池化工具链**：`llama-embedding` 在 `embedding_pool` 拓扑上正常产出向量且 `fallback = 0`；
6. **G4.6 负向安全门禁**：
   - `CV84X6_CORE_LIST=99` 必须非零退出并打印清晰错误（绝不静默降级 CPU）；
   - 不支持的超低比特量化 `unsupported_q2k` 必须安全回退上游 CPU 执行且不崩溃。

本地复现命令：
```bash
LLAMA_BUILD_DIR=/path/to/llama-build-host \
CV84X6_BUILD_DIR=./build-rel \
bash tools/run_llama_e2e_ci.sh

# 上游 llama.cpp v1.2.0 6 套官方后端插件自动测试（约 36–46s）
LLAMA_BUILD_DIR=/path/to/llama-build-host \
CV84X6_BUILD_DIR=./build-rel \
bash tools/run_upstream_plugin_ci.sh
```

**上游 6 套官方后端插件自动测试（`tools/run_upstream_plugin_ci.sh`，CI 实测 `~46s`）**：
1. `test-backend-tensor`：Buffer/对齐/拷贝契约（`2/2 backends passed`）；
2. `test-backend-sched`：多后端图切分与调度器协同（`105/107 PASS, 0 FAIL`，优先于并行测试运行避免线程争用）；
3. `test-backend-sampler`：在合成 `sampler_gqa`（`vocab=4096`）上跑全 21 项采样链测试（`21/21 PASS, llm_fused > 0, fallback = 0`）；
4. `test-backend-ops`：`support` 全矩阵 + 轻量核心算子白名单（`RMS_NORM,ROPE,SOFT_MAX,SWIGLU,GEGLU,GEGLU_ERF,GET_ROWS,SET_ROWS`，`653/653 PASS`）；
5. `test-llama-archs`：12 款核心 LLM 架构零权重假图验证（覆盖 `llama` Dense/MoE、`qwen2`/`qwen3`/`qwen3moe`/`qwen35`/`qwen35moe`、`gemma4` Dense/MoE、`olmoe`、`minicpm5_moe`、`nanbeige`，`12/12 PASS`）；
6. `test-mtmd-model`：6 款多模态视觉投影器图匹配验证（覆盖 `mlp`、`qwen2vl_merger`、`qwen2.5vl_merger`、`qwen3vl_merger`、`gemma4uv`、`minicpmv4_7`，`6/6 OK`）。

### 2.5 G5：双架构统一单 `.deb` 6 步全生命周期容器验收（`arm64` QEMU + PCIe `amd64` Docker）

在隔离容器内端到端验证双架构统一单包 `cv84x6-gguf-jit_<VERSION>_arm64.deb`（`ubuntu:22.04 --platform linux/arm64`，`packaging/test_debs_qemu.sh`）与 `cv84x6-gguf-jit_<VERSION>_amd64.deb`（`ubuntu:16.04` 与 `ubuntu:22.04 --platform linux/amd64`，`packaging/test_debs_pcie_docker.sh`）：
1. **完整性、便携依赖与零桩泄露**：校验 `<deb>.sha256` / `SHA256SUMS` 与目录仅含对应架构的 1 份统一 `.deb`，对完整 `dpkg-deb --contents` 清单文件审计零 `libbmlib.so` / `bmlib_runtime.h` / `ci_bmlib_stub` 渗入（PCIe `amd64` 额外验证不硬依赖宿主 `libstdc++6`/`libgcc-s1`/`libssl3`）；在测试容器内安装虚拟 `sophon-soc-libsophon` / `sophon-libsophon` 元包提供 **25 符号**桩至 `/opt/sophon/libsophon-current/lib/`；
2. **4 套件 `preinst` 命令冲突拦截**：依次人工放置 `/usr/local/bin/llama-cli`、`/usr/local/bin/whisper-cli`、`/usr/local/bin/sd-cli`、`/usr/local/bin/llama-omni-server` 并尝试安装，验证 `preinst` 均拒绝安装并精确点名冲突路径；清理后继续；
3. **旧双包与旧独立 Omni 包平滑升级验证**：先在容器内安装模拟旧包（含 `cv84x6-gguf-jit-omni` 及旧 conffile，arm64 同步覆盖历史 `cv84x6-llama-cpp` + `libggml-cv84x6`）并写入 `/data/llama-data/user_keep_test.gguf` 哨兵文件，随后直接执行 `apt-get install ./cv84x6-gguf-jit_*.deb`，验证 APT 自动替换/卸载旧包、清理旧 omni conffile 且哨兵文件 SHA-256 100% 完好；
4. **零手动环境变量验证（`env -i ... bash -lc`）**：
   - `bin/` 下精确存在 **18 个**前缀路由包装器；`which llama-cli` / `whisper-cli` / `sd-cli` / `llama-omni-server` / `llama-omni-cli` 均命中 `/opt/sophon/cv84x6-gguf-jit/bin/*`
   - `GGML_BACKEND_PATH == /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so`
   - `LLAMA_CACHE == /data/llama-data`（目录存在且权限 `1777`）
   - `/etc/environment.d/90-cv84x6-gguf-jit.conf` 与 `/usr/share/doc/cv84x6-gguf-jit/{LICENSE.llama-cpp-omni,llama-cpp-omni-fixes.patch,README.upstream}` 完整存在
   - 4 套上游 CLI（`llama-cli`、`whisper-cli`、`sd-cli`、`llama-omni-server`、`llama-omni-cli`）在目标容器内均正常退出 0；
5. **三套插件（v3 / v4 / omni）4 套件 `dlopen` 与路由/预热开关验证**：
   - 对 4 套件插件（`libexec/llama/lib/libggml-cv84x6.so`、`libexec/whisper/lib/libggml-cv84x6.so`、`libexec/sd/lib/libggml-cv84x6.so`、`libexec/omni/lib/libggml-cv84x6.so`）分别执行 `dlopen(RTLD_NOW)` 解析全部依赖与 **25 符号**，核验导出 `ggml_backend_init` / `ggml_backend_cv84x6_reg` / `ggml_backend_score` 且 `ggml_backend_score()` 安全返回 `0`；
   - 验证 `bin/` 路由包装器多向自动切换（v3 ↔ v4 ↔ omni），`llama-omni-*` 默认设置 `OMNI_T2W_DEVICE=gpu:0` 与 `OMNI_O5_WARMUP_SPEECH=1` 且支持 `=0` 与 `CV84X6_OMNI_BACKEND_PATH` 覆盖，用户显式传入自定义外部 `GGML_BACKEND_PATH` 时严格透传不覆写；
6. **保数据卸载验证**：执行 `apt-get purge -y cv84x6-gguf-jit`，验证 `/opt/sophon/cv84x6-gguf-jit` 与 `/etc/{profile.d,environment.d}` 配置彻底清空、且 `/data/llama-data/user_keep_test.gguf` 哨兵文件 SHA-256 100% 完好保留。

本地复现命令：
```bash
# SoC arm64 QEMU 验收
bash packaging/test_debs_qemu.sh --deb-dir /path/to/out/deb-arm64

# PCIe amd64 Ubuntu 16.04 + 22.04 Docker 验收
bash packaging/test_debs_pcie_docker.sh --deb-dir /path/to/out/deb-amd64
```

### 2.6 G6：仓库合规、卫生与三套插件 25 符号白名单门禁（`tools/ci_compliance_check.sh`）

```bash
# PR 模式（可重复传 --plugin 同时核验 v3、v4 与 omni 全部插件）
bash tools/ci_compliance_check.sh --mode pr \
  --plugin build-aarch64-v3/libggml-cv84x6.so \
  --plugin build-aarch64-v4/libggml-cv84x6.so \
  --plugin build-aarch64-omni/libggml-cv84x6.so

# Release 模式（强制校验 Tag == v<VERSION>、全部插件 25/25 白名单与双架构 .deb 零 stub 泄露）
bash tools/ci_compliance_check.sh --mode release --tag v1.4.2 \
  --plugin unpacked-arm64/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so \
  --plugin unpacked-arm64/opt/sophon/cv84x6-gguf-jit/libexec/whisper/lib/libggml-cv84x6.so \
  --plugin unpacked-arm64/opt/sophon/cv84x6-gguf-jit/libexec/sd/lib/libggml-cv84x6.so \
  --plugin unpacked-arm64/opt/sophon/cv84x6-gguf-jit/libexec/omni/lib/libggml-cv84x6.so \
  --deb-dir out/release
```

强检 6 项红线：`VERSION` SemVer（Release 模式下严格匹配 `v<VERSION>`）、Apache-2.0 `LICENSE` & `NOTICE`、`src/`/`include/` 零违规模型名/架构字符串硬编码、全仓零本地路径/私网 IP/凭据/内部单号泄露（无路径例外，并在 PR 模式下附带提交说明内部单号检查提示）、所有传入插件（v3 / v4 / omni）`NEEDED`（0 `libbmrt.so` / 0 `libgomp.so`）与 **25 符号**无版本 `libbmlib.so.0` 白名单（`packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt`）精确匹配、`.deb` 完整清单退出码校验与零 CI stub 渗入。

---

## 3. GitHub Actions 双 Workflow 运行机制

1. **`.github/workflows/ci.yml`（日常 PR 与 `main` 推送自动触发）**：
   - `changes`（Stage 0 智能路径路由）→ 按改动类型调度：
     - `compliance-fast`：文档类改动零编译快速 G6 合规门禁；
     - `evb-smoke-contract`：每次 PR/推送自动执行 `tools/release_evb_smoke.sh` 的 `bash -n` 语法检查、`shellcheck -S error`（0 error）、`--help` 与 `--dry-run --all-suites` 4 套件契约校验及 `tools/test_release_evb_smoke.sh` 干跑自测；
     - `host-gcc-g4-upstream`：GCC Release（`-Werror`, `SIM=ON`）34/34 CTest → G4 `tools/run_llama_e2e_ci.sh` → 上游 6 套后端插件测试 `tools/run_upstream_plugin_ci.sh`；
     - `host-clang`：Clang Release（`-Werror`, `SIM=ON`）34/34 CTest；
     - `host-sanitizers`：GCC Debug ASan+UBSan+LSan（`-Werror`, `SIM=ON`）34/34 CTest + TSan `test_ggml_backend`；
     - `sim-fullstack-e2e`：基于 25 符号宿主机桩的真实 NPU ISA 全链路仿真 CI（C1–C7，含 SD 22/22 与 Omni 17/17）；
     - `aarch64-cross-compliance`：构建 25 符号桩 → AArch64 交叉编译 `libggml-cv84x6.so`（`SIM=OFF`, `-Werror`）→ G6 25 符号 ABI 与合规门禁；
     - `ci-gate`：汇总所有必跑 Job 结果（含 `evb-smoke-contract`）。
2. **`.github/workflows/release-gate.yml`（推送 `v*` Tag 或手动 `workflow_dispatch` 触发）**：
   - `host-gates`：读取 `packaging/upstream.env` 锁定版本执行全套宿主机门禁（34/34 CTest + G4 + 6 套上游插件测试）、Release Tag 与 `VERSION` 一致性校验，以及 `tools/release_evb_smoke.sh --dry-run --all-suites` 全 4 套件检查项清单与 `shellcheck` 强校验；
   - `sim-fullstack-e2e`：真实 NPU ISA 全链路仿真 CI（C1–C7）；
   - `package-and-qemu-gate`（SoC `arm64` 前置门禁）：
     - 校验目标 Tag 不存在既有 Release（严禁覆盖）；
     - 配置 Ubuntu 22.04 `arm64` multiarch（`libssl-dev:arm64`），按 `packaging/upstream.env` 拉取并交叉编译 4 套上游：`llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp` 及应用最小补丁后的 `OpenBMB/llama.cpp-omni`；
     - 基于 25 符号洁净桩严格 `-Wall -Wextra -Werror` 分别交叉编译 3 套插件（v3、v4 `GGML_MAX_NAME=160`、omni）；
     - 向 `packaging/build_debs.sh` 传入全部 4 套上游与 3 套插件构建目录（含 `OMNI_SRC_DIR`、`OMNI_BUILD_DIR`、`CV84X6_OMNI_BUILD_DIR`），生成 `cv84x6-gguf-jit_<VERSION>_arm64.deb`、`.sha256` 与 `SHA256SUMS`；
     - 解包 `.deb` 对全部 4 套件插件执行 G6 25/25 符号白名单与零 stub 校验，随后执行 G5 `packaging/test_debs_qemu.sh` 6 步 QEMU 容器验收并上传产物；
   - `package-pcie-amd64-gate`（PCIe `amd64` 前置门禁）：
     - 运行 `packaging/build_pcie_debs.sh` 在 Ubuntu 16.04（`GLIBC <= 2.23`）Docker 构建器中构建 `cv84x6-gguf-jit_<VERSION>_amd64.deb`、`.sha256` 与 `SHA256SUMS`；
     - 解包 `.deb` 对全部 4 套件插件执行 G6 25/25 符号白名单与零 stub 校验，随后执行 G5 `packaging/test_debs_pcie_docker.sh`（`ubuntu:16.04` + `ubuntu:22.04` 双发行版 6 步容器验收）并上传产物；
   - `draft-release`（双架构合流终检与草稿发布）：
     - 待 `host-gates`、`sim-fullstack-e2e`、`package-and-qemu-gate`、`package-pcie-amd64-gate` 全部通过后，汇合双架构 `.deb` 与 `.sha256`，生成统一 `SHA256SUMS`，复核两架构全部 8 份打包插件精确 25/25 `libbmlib` 与零 stub 泄露；若为 `v*` Tag 触发，则自动创建非覆盖 **`Draft` GitHub Release**，等待 G7 真机终审后人工 Publish；
   - `evb-full-silicon-gate`（可选实机 EVB Gate）：
     - 仅在手动 `workflow_dispatch` 显式勾选 `run_evb_live: true` 时激活，调度到可配置 `evb_runner_label`（默认 `self-hosted-evb`）的 self-hosted EVB Runner；
     - 自动下载本轮 `package-and-qemu-gate` 产出的 `arm64` 统一 `.deb` Artifact，全部 SSH 目标/口令与 EVB 模型路径均通过 GitHub Secrets / Repository Variables 注入（零硬编码），运行 `tools/release_evb_smoke.sh` 并将结构化 JSON/Markdown 报告上传为 Artifact 且写入 `GITHUB_STEP_SUMMARY`。

---

## 4. G7 统一单包全 4 套件实硅终审（EVB 发版最后一道闸）

G1–G6 全部绿灯后，在真实 CV84X6 EVB（Ubuntu 22.04 `arm64`）上运行 `tools/release_evb_smoke.sh` 完成发版前全 4 套件实硅终审，并支持通过 `--report-json` / `--report-md` 输出结构化验收报告，以及通过 `--dry-run` 在无硬件宿主机/CI 上做契约自检。

### 4.1 G7-A：确定性随机算子组合实硅 Fuzz（`cv84x6_silicon_fuzz`，零模型下载）
- 以固定种子（默认 `--seed 20261222 --iters 20 --poison-mib 1024`）在真实 NPU 上执行随机化算子与拓扑组合，覆盖 4 大算子族（DQ2 全位宽含尾列、BF16+PostAct/Fused GLU、GQA+GDN CB B=4、Sparse MoE `GDMA_gather`+PLE）与 5 种核宽拓扑（`[0]`、`[3]`、`[0,1]`、`[2,3]`、`[0,1,2,3]`）；
- 分配前对 1024 MiB ION 写入 `0x7FFF7FFF` NaN 投毒载荷，强制断言：`Cos >= 0.999`、`0 NaN/Inf`、`ION leaked_delta = 0 B`、`mbox fails = 0`。

### 4.2 G7-B & G7-C：统一单包 4 套件全生命周期与全功能实测
在完全兼容既有 `G7-B`（`--model-hybrid` / `--model-moe`、`--deb-dir`）的基础上，统一覆盖全部 4 套件 8 项实硅门禁（支持显式传参或 `--auto-discover` / `--model-dir` 自动发现板端模型）：
1. **统一单包 4 套件零环境与 25/25 ELF 检查（`suite_zero_env`）**：
   - 校验 `SHA256SUMS` 与 `.deb` 控制字段对旧 `cv84x6-gguf-jit-omni` 的无冲突替换声明，安装后确认旧独立 omni 包及 `/etc/{profile.d,environment.d}` 残留已清除；
   - 在全新 `env -i ... bash -lc` 零手动环境变量下核查 `llama-cli` / `llama-bench` / `llama-embedding` / `llama-server` / `llama-mtmd-cli`、`whisper-cli`、`sd-cli`、`llama-omni-server` / `llama-omni-cli` 包装器均命中 `/opt/sophon/cv84x6-gguf-jit/bin/*`，`GGML_BACKEND_PATH` 与 `LLAMA_CACHE=/data/llama-data` 生效，且 `llama-omni-server` 默认导出 `OMNI_O5_WARMUP_SPEECH=1` 与 `OMNI_T2W_DEVICE=gpu:0`；
   - 对全部 4 套件插件（`libexec/{llama,whisper,sd,omni}/lib/libggml-cv84x6.so`）逐一核验精确 **25/25 无版本 `libbmlib.so.0` 符号**与 **0 `libbmrt.so` / 0 `libgomp.so`**；
2. **LLM 常规 + 上下文基准（`--model-llm`）**：实测 `d=0` 与 `d=1024` `pp512`/`tg128` 吞吐 + `1024 MiB` ION 投毒与干净内存贪心输出 100% 逐字节一致（`fallback=0`）；同时完整保留 `--model-hybrid` / `--model-moe`（PPL、`pp512`/`tg128`、CB `B=8`）；
3. **Embedding & Rerank（`--model-embed` / `--model-rerank`）**：
   - `llama-embedding` 校验向量维度合法、全元素有限（0 NaN/Inf）、L2 范数非零且正样本余弦相似度严格高于无关负样本（`fallback=0`）；
   - `llama-server --reranking`（`/v1/rerank`）校验打分有限且相关文档排名严格领先无关文档（`fallback=0`）；
4. **专职文档 OCR（`PaddleOCR-VL-1.8`，`--model-ocr` + `--mmproj-ocr`）**：通过 `llama-mtmd-cli --jinja` 依次验证文字（`OCR:`）、表格（`Table Recognition:`）与公式（`Formula Recognition:`）识别（未提供样例图时自动生成纯标准库高对比度测试 PNG），断言 0 NaN、非空输出、`vit_fused > 0`、`fallback=0`；
5. **Whisper ASR（`--model-whisper`）**：通过 `whisper-cli` 验证音频转写完成、0 NaN/Inf 且确认命中 `CV84X6` 后端（支持 `--whisper-wav` 传入真实语音或自动生成 16 kHz PCM WAV）；
6. **Diffusion（`sd-cli`，`--model-sd`）**：验证输出合法非空 PNG、尺寸与 `--sd-width`/`--sd-height` 一致、图像载荷非恒定且 0 NaN/Inf（多组件 DiT 可通过 `--sd-extra-args` 传入 `--llm`/`--vae`）；
7. **Omni 全双工 & 单工 TTS（`llama-omni-server`，`--model-omni-dir`）**：在默认预热 `OMNI_O5_WARMUP_SPEECH=1` 下启动 `llama-omni-server`，通过纯标准库 WebSocket 客户端依次验证：
   - **Simplex TTS**：产出合法 24 kHz WAV、`0 NaN/Inf`、`peak <= 1.0`、`rms > 0`；
   - **1 Hz Full-Duplex**：6 单元流式会话，硬门禁断言 `unit#5 < 880 ms`（可通过 `--omni-unit5-max-ms` 调整）；
   - **`540×960` 多切片图文**：无越界崩溃、非空输出、`fallback=0`（`fb=0`）；
8. **完整退场核验（`cleanup_readback`）**：
   - 保数据 `apt-get purge -y cv84x6-gguf-jit` 校验 `/opt/sophon/cv84x6-gguf-jit` 与 `/etc` 配置清空且 `/data/llama-data` 哨兵完好；
   - 清理临时测试目录、核验 `--coexist-url` 服务 HTTP 200、`ION == 0 B`、`mbox fails == 0`、`dmesg` 无新增严重硬件报错且无残留测试进程。

### 4.3 参数化执行示例（零硬编码主机/口令/私有路径）

```bash
# 方式 0：无硬件宿主机 / CI 干跑与契约自测（零 SSH、零板卡访问）
bash tools/release_evb_smoke.sh \
  --dry-run --all-suites --allow-skip-g7a \
  --report-json /tmp/evb_dry_run.json \
  --report-md /tmp/evb_dry_run.md
bash tools/test_release_evb_smoke.sh --require-shellcheck

# 方式 1：直接在 EVB 本机执行统一单包全 4 套件实测
bash tools/release_evb_smoke.sh \
  --mode local \
  --fuzz-bin /path/to/cv84x6_silicon_fuzz \
  --deb-dir /path/to/out/deb-arm64 \
  --model-llm /data/llama-data/Qwen3-4B-Q4_K_M.gguf \
  --model-embed /data/llama-data/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --model-rerank /data/llama-data/Qwen3-Reranker-0.6B-Q8_0.gguf \
  --model-ocr /data/llama-data/PaddleOCR-VL-1.8-GGUF.gguf \
  --mmproj-ocr /data/llama-data/PaddleOCR-VL-1.8-GGUF-mmproj.gguf \
  --model-whisper /data/llama-data/ggml-large-v3-turbo-q5_0.bin \
  --model-sd /data/llama-data/sd-model.gguf \
  --model-omni-dir /data/llama-data/minicpm-o-5_5 \
  --coexist-url http://127.0.0.1:8000/ \
  --report-json ./evb_smoke_report.json \
  --report-md ./evb_smoke_report.md

# 方式 2：从宿主机通过 SSH 调度到 EVB（亦支持 --auto-discover / --model-dir 自动发现模型）
export EVB_SSH_PASS='***'
export EVB_SUDO_PASS='***'
bash tools/release_evb_smoke.sh \
  --mode ssh \
  --ssh-target linaro@<evb-host> \
  --ssh-port 22 \
  --ssh-pass-env EVB_SSH_PASS \
  --sudo-pass-env EVB_SUDO_PASS \
  --fuzz-bin /path/to/cv84x6_silicon_fuzz \
  --deb-dir ./out/deb-arm64 \
  --model-dir /data/llama-data \
  --coexist-url http://127.0.0.1:8000/ \
  --report-json ./evb_smoke_report.json \
  --report-md ./evb_smoke_report.md
```

### 4.4 通过 GitHub Actions `release-gate.yml` 触发实硅 EVB Gate

在 GitHub 仓库 **Actions → Release Gate → Run workflow**（或 `gh workflow run release-gate.yml`）中手动触发时：

| 输入参数 | 默认值 | 说明 |
|---|---|---|
| `tag` | `""` | 可选发布 Tag（如 `v1.5.0`），留空则按 PR 模式校验合规 |
| `run_evb_live` | `false` | 勾选 `true` 后在 `package-and-qemu-gate` 产物构建完成时激活 `evb-full-silicon-gate` Job |
| `evb_runner_label` | `self-hosted-evb` | 绑定到实机 EVB（或可直连 EVB 宿主机）的 self-hosted Runner 标签 |
| `evb_smoke_mode` | `ssh` | `ssh`（由 Runner 通过 SSH 调度至 EVB）或 `local`（Runner 直接运行于 EVB 本机） |

运行前在仓库 **Settings → Secrets and variables → Actions** 配置注入项（仓库源码零硬编码）：
- **Secrets**：`EVB_SSH_TARGET`（`user@host`，`ssh` 模式必填）、`EVB_SSH_PASS`（可选）、`EVB_SUDO_PASS`（可选）；
- **Variables**：`EVB_SSH_PORT`（默认 `22`）、`EVB_WORK_DIR`（默认 `/data/gguf_jit_rel_test`）、`EVB_FUZZ_BIN`、`EVB_MODEL_DIR`（或按需单独指定 `EVB_MODEL_LLM` / `EVB_MODEL_HYBRID` / `EVB_MODEL_MOE` / `EVB_MODEL_EMBED` / `EVB_MODEL_RERANK` / `EVB_MODEL_OCR` / `EVB_MMPROJ_OCR` / `EVB_MODEL_WHISPER` / `EVB_WHISPER_WAV` / `EVB_MODEL_SD` / `EVB_SD_EXTRA_ARGS` / `EVB_MODEL_OMNI_DIR` / `EVB_OMNI_ASSETS_DIR` / `EVB_COEXIST_URL`）。

执行完成后，`evb-full-silicon-gate` 会自动将 Markdown 验收表写入 `GITHUB_STEP_SUMMARY`，并将完整 JSON + Markdown 报告打包上传为 `cv84x6-gguf-jit-evb-report-<ref>` Artifact。

---

## 5. 标准发版操作 CheckList

1. **上游探测与升版 PR**：执行 `bash packaging/check_upstream_releases.sh` 核对上游最新正式 Release（按需更新 `packaging/upstream.env`），递增根目录 `VERSION`（SemVer），确认所有代码与文档变更已合入 `main`，且 `.github/workflows/ci.yml`（G1/G2/G3/G4/G6 + 全链路仿真）全部绿灯。
2. **打 Tag 触发 Release Gate**：基于最新绿灯 `main` 创建并推送 `v<VERSION>` Tag，自动触发 `.github/workflows/release-gate.yml`（G1–G6 + 双架构 4 套件与三套插件单 `.deb` 构建 + ARM64 QEMU 与 PCIe Ubuntu 16.04/22.04 Docker 6 步容器验收 + 创建 Draft Release）。
3. **执行 G7 极简真机终审**：从 Draft Release / Workflow Artifact 下载双架构 `cv84x6-gguf-jit_<VERSION>_{arm64,amd64}.deb`、`.sha256` 与 `SHA256SUMS`，在 CV84X6 EVB 上运行 `tools/release_evb_smoke.sh`，确认 `ALL RELEASE EVB SMOKE GATES PASSED` 且板端清场归零。
4. **正式发布与回检**：在 GitHub 将 Draft Release 补充完整 Release Notes 后正式 Publish（禁止 `--clobber` 覆盖已发布资产），公网回下载验证 `sha256sum -c SHA256SUMS`。
5. **异常处理**：若 G1–G6 任一红灯或 G7 发现回归，立即中止发布、删除未公开的 Draft Release，修复合入并递增新版本号重走完整门禁。
