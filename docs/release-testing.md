# `cv84x6-gguf-jit` Release 测试流程与无实机 CI 门禁规范

本文档定义 `zfsopv/cv84x6-gguf-jit` 从日常 PR 合并到正式单一整合 `.deb`（`cv84x6-gguf-jit_<VERSION>_arm64.deb`）Release 发布的**七层质量门禁（G1–G7）**。

设计核心原则：**把 90% 以上的缺陷拦截彻底脱离实机、前移至标准 GitHub Actions Linux CI（G1–G6）自动阻断**；真实 CV84X6 EVB 仅保留 **1–5 分钟极简终审（G7）**，聚焦“实硅算子随机组合 Fuzz + 单一整合 `.deb` 生命周期 + 轻量复杂模型投毒与并发回归”，防止任何重大精度、内存、并发或打包缺陷流入公开发行版。

---

## 1. 七层质量门禁全景（G1–G7）

| 门禁层 | 名称与核心防线 | 是否需要 EVB | 自动化入口 | 拦截的典型重大缺陷 |
|---|---|---|---|---|
| **G1** | 编译卫生、多编译器与内存安全 | 否（GitHub Actions） | `.github/workflows/ci.yml` | GCC 11 / Clang 14 `-Wall -Wextra -Werror` 告警、越界读写、UB、内存泄漏、AArch64 交叉编译断裂 |
| **G2** | 离线硬件描述符静态审计 | 否（CTest / CI） | `tests/isa_verifier.{hpp,cpp}` | 256B TPU协处理器 Tag 错位、256 KiB/lane LMEM 越界、1/2/4 核 `MsgSync` 槽位冲突或死锁、45-bit `PatchTable` 残缺 |
| **G3** | 开源软件 ISA 功能仿真 + 虚拟 NaN 投毒 | 否（CTest / CI） | `tests/isa_emulator.{hpp,cpp}`、`tests/test_isa_verifier_emu.cpp` | 未初始化 LMEM/ION 读脏、越界 DMA、DQ2（W4/W5/W6/W8/2B SymScale & 非 16 对齐尾列）/GLU/GQA/GDN/MoE `GDMA_gather`/HC+QSA+PLE/ViT/MTP 数值回归 |
| **G4** | 零硬件上游 `llama.cpp` 插件 E2E + 6 套官方后端测试 | 否（GitHub Actions） | `tools/gen_synthetic_gguf.py`、`tools/run_llama_e2e_ci.sh`、`tools/run_upstream_plugin_ci.sh` | 插件动态加载失败、GGML Backend API v3 符号断链、图匹配退化（`fallback>0`）、单算子 `op_params`/广播/视图回归、多后端调度器与采样链不兼容、核心架构/多模态投影器回归 |
| **G5** | Ubuntu 22.04 `arm64` QEMU 容器单一 `.deb` 6 步验收 | 否（GitHub Actions + Docker QEMU） | `packaging/test_debs_qemu.sh`、`packaging/build_debs.sh`、`packaging/upstream.env` | `.deb` 依赖缺失、`RUNPATH`/`OpenSSL 3.0`/`GGML_BACKEND_DIR` 断链、三套件 `preinst` 命令冲突拦截失效、旧双包平滑替换失败、零 env 环境变量丢失、双 ABI（v3/v4）`dlopen` 或路由切换故障、`apt purge` 误删 `/data/llama-data` |
| **G6** | 仓库合规、卫生与双 ABI 22 符号白名单 | 否（GitHub Actions） | `tools/ci_compliance_check.sh`、`packaging/ci_bmlib_stub/` | `VERSION` 与 Tag 不一致、模型名硬编码、本地路径/私网 IP/凭据/内部单号泄露、任一 ABI（v3/v4）插件引入 `libbmrt.so`/`libgomp.so` 或越权 `libbmlib` 符号、CI stub 渗入 `.deb` |
| **G7** | 极简实硅终审（随机算子 Fuzz + 轻量双架构真机冒烟） | **是（发版前 1–5 分钟）** | `tools/cv84x6_silicon_fuzz.cpp`、`tools/release_evb_smoke.sh` | 真机固件/DMA/缓存一致性异常、1/2/4 核物理绑核实硅故障、1024 MiB 真实 ION 脏显存回归、单一 `.deb` 真机安装/三套件零 env 探活与 `:8000` 服务共存回归、性能断崖 |

---

## 2. 无实机 CI 门禁详解（G1–G6）

### 2.1 G1：多编译器 `-Werror` + Sanitizers + AArch64 交叉编译

每次 PR 与推送至 `main` 均在 `ubuntu-22.04` Runner 上自动执行：
1. **GCC 11 Release（`-Wall -Wextra -Werror`）+ 全量 CTest（18/18）**；
2. **Clang 14 Release（严格 `-Wall -Wextra -Werror`，0 告警）+ 全量 CTest（18/18）**；
3. **GCC 11 Debug ASan + UBSan + LSan（`-Wall -Wextra -Werror`）+ 全量 CTest（18/18）**，要求 **0 泄漏、0 UB**；
4. **AArch64 交叉编译（`-Wall -Wextra -Werror`）**：基于零专有代码的 22 符号洁净链接桩 `packaging/ci_bmlib_stub/` 构建板端 `libggml-cv84x6.so`，验证无需任何私有 SDK 即可在公网 CI 完成完整 `CV84X6_ENABLE_BMLIB=ON` 编译与链接。

> **22 符号洁净 ABI 桩约束（`packaging/ci_bmlib_stub/`）**：
> - `include/bmlib_runtime.h` 仅为最小 C ABI 声明（精确对齐 AArch64 AAPCS64 结构体尺寸与偏移），`bmlib_stub.c` 仅用于 CI 链接和 QEMU `dlopen()` 探活（所有函数返回安全失败码，使 `ggml_backend_score()` 返回 `0`）。
> - `allowed_bmlib_symbols.txt` 为 `libbmlib.so.0` 导出/引用符号的唯一权威白名单（当前精确 22 个无版本 C 符号）。若未来确实需要新增底层 `bmlib` 符号，必须在 PR 中同步更新白名单、桩实现与说明并经严格审校。
> - **绝对红线**：`libbmlib.so.0` 测试桩严禁进入任何发布 `.deb`（由 `build_debs.sh`、`test_debs_qemu.sh` 和 `ci_compliance_check.sh` 三重强校验）。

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

### 2.5 G5：Ubuntu 22.04 `linux/arm64` QEMU 容器单一整合 `.deb` 6 步全生命周期验收（`packaging/test_debs_qemu.sh`）

在隔离的 `ubuntu:22.04`（`--platform linux/arm64`）Docker 容器内端到端验证单一整合包 `cv84x6-gguf-jit_<VERSION>_arm64.deb`：
1. **完整性与零桩泄露**：校验 `SHA256SUMS` 与目录仅含 1 份 `cv84x6-gguf-jit_*_arm64.deb`，并审计包内无任何 `libbmlib.so` / `bmlib_runtime.h` / `ci_bmlib_stub` 渗入；安装虚拟 `sophon-soc-libsophon` 元包（仅在测试容器内提供 22 符号桩至 `/opt/sophon/libsophon-current/lib/`）；
2. **三套件 `preinst` 命令冲突拦截**：依次人工放置 `/usr/local/bin/llama-cli`、`/usr/local/bin/whisper-cli`、`/usr/local/bin/sd-cli` 并执行 `apt-get install`，验证 `preinst` 均拒绝安装并精确点名冲突路径；清理后继续；
3. **旧双包平滑升级验证**：先在容器内安装模拟旧版 `v1.0.0` 双包（`cv84x6-llama-cpp` + `libggml-cv84x6`）并写入 `/data/llama-data/user_keep_test.gguf` 哨兵文件，随后直接执行 `apt-get install ./cv84x6-gguf-jit_*_arm64.deb`，验证 APT 自动替换/卸载两个旧包、单一新包就绪且哨兵文件 SHA-256 100% 完好；
4. **零手动环境变量验证（`env -i ... bash -lc`）**：
   - `which llama-cli` / `whisper-cli` / `sd-cli` 均命中 `/opt/sophon/cv84x6-gguf-jit/bin/*`
   - `GGML_BACKEND_PATH == /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so`
   - `LLAMA_CACHE == /data/llama-data`（目录存在且权限 `1777`）
   - `/etc/environment.d/90-cv84x6-gguf-jit.conf` 配置准确
   - `llama-cli --version`、`whisper-cli --help`、`sd-cli --help` 在 ARM64 QEMU 下均返回 0；
5. **双 ABI（v3/v4）`dlopen` 与双向路由验证**：
   - 对 ABI v3（`libexec/llama/lib/libggml-cv84x6.so` 及 `libexec/whisper/lib/libggml-cv84x6.so`）与 ABI v4（`libexec/sd/lib/libggml-cv84x6.so`）分别执行 `dlopen(RTLD_NOW)` 解析全部依赖与 22 符号，核验导出 `ggml_backend_init` / `ggml_backend_cv84x6_reg` / `ggml_backend_score` 且 `ggml_backend_score()` 安全返回 `0`；
   - 验证 `bin/` 路由包装器双向自动切换（默认 v3 下调用 `sd-*` 自动切 v4；设为 v4 时调用 `llama-*`/`whisper-*` 自动切回 v3），且用户显式传入自定义外部 `GGML_BACKEND_PATH` 时严格透传不覆写；
6. **保数据卸载验证**：执行 `apt-get purge -y cv84x6-gguf-jit`，验证 `/opt/sophon/cv84x6-gguf-jit` 与 `/etc/{profile.d,environment.d}` 配置彻底清空、且 `/data/llama-data/user_keep_test.gguf` 哨兵文件 SHA-256 100% 完好保留。

本地复现命令：
```bash
bash packaging/test_debs_qemu.sh --deb-dir /path/to/out/deb
```

### 2.6 G6：仓库合规、卫生与双 ABI 22 符号白名单门禁（`tools/ci_compliance_check.sh`）

```bash
# PR 模式（可重复传 --plugin 同时核验 v3 与 v4 两个交叉编译插件）
bash tools/ci_compliance_check.sh --mode pr \
  --plugin build-aarch64-v3/libggml-cv84x6.so \
  --plugin build-aarch64-v4/libggml-cv84x6.so

# Release 模式（强制校验 Tag == v<VERSION>、双 ABI 22 符号白名单与单一 .deb 零 stub 泄露）
bash tools/ci_compliance_check.sh --mode release --tag v1.1.0 \
  --plugin build-aarch64-v3/libggml-cv84x6.so \
  --plugin build-aarch64-v4/libggml-cv84x6.so \
  --deb-dir out/deb
```

强检 6 项红线：`VERSION` SemVer（Release 模式下严格匹配 `v<VERSION>`）、Apache-2.0 `LICENSE` & `NOTICE`、`src/`/`include/` 零违规模型名/架构字符串硬编码、全仓零本地路径/私网 IP/凭据/内部单号泄露、所有传入插件（v3 & v4）`NEEDED`（0 `libbmrt.so` / 0 `libgomp.so`）与 22 符号无版本 `libbmlib.so.0` 白名单精确匹配、`.deb` 零 CI stub 渗入。

---

## 3. GitHub Actions 双 Workflow 运行机制

1. **`.github/workflows/ci.yml`（日常 PR 与 `main` 推送自动触发）**：
   - Job 1 `G1/G2/G3/G4 Host GCC + Clang + Sanitizers`：构建/复用缓存的上游 `llama.cpp`（含 5 个 CLI/基准工具 + 6 个上游后端插件测试目标）→ GCC Release `-Werror` 18/18 CTest → Clang 14 严格 `-Werror` 18/18 CTest → GCC Debug ASan/UBSan/LSan `-Werror` 18/18 CTest → G4 `tools/run_llama_e2e_ci.sh` → 上游 6 套后端插件测试 `tools/run_upstream_plugin_ci.sh`。
   - Job 2 `G1/G6 AArch64 Cross-Compile (-Werror) + ABI & Compliance Gate`：构建 22 符号桩 → 交叉编译 `libggml-cv84x6.so` → 执行 `tools/ci_compliance_check.sh --mode pr --plugin`。
2. **`.github/workflows/release-gate.yml`（推送 `v*` Tag 或手动 `workflow_dispatch` 触发）**：
   - Job 1 `G1–G4 + G6 Host Build, Sanitizers & Compliance`：读取 `packaging/upstream.env` 锁定版本执行全套宿主机门禁（18/18 CTest + G4 + 6 套上游插件测试）+ Release Tag 与 `VERSION` 一致性校验。
   - Job 2 `G5/G6 AArch64 Unified Single-.deb Build, QEMU Container Gate & Draft Release`：
     - 校验目标 Tag 不存在已发布或草稿 Release（**严禁覆盖既有版本资产**）；
     - 配置 Ubuntu 22.04 `arm64` multiarch（`libssl-dev:arm64` OpenSSL 3.0），依据 `packaging/upstream.env` 自动拉取并零改动交叉编译三大上游正式 Release：`llama.cpp`（11 工具 + 共享库 + OpenSSL）、`whisper.cpp`（3 工具 + 共享库）、`stable-diffusion.cpp`（2 工具 + 共享库 + OpenSSL）；
     - 基于 22 符号洁净桩分别交叉编译 ABI v3（`GGML_MAX_NAME=64`）与 ABI v4（`GGML_MAX_NAME=160`）两份 `libggml-cv84x6.so`；
     - 运行 `packaging/build_debs.sh` 生成单一整合 `cv84x6-gguf-jit_<VERSION>_arm64.deb` 与 `SHA256SUMS`，运行 G6 Release 双 `--plugin`（v3 + v4）合规与零 stub 泄露门禁；
     - 启动 QEMU `arm64` binfmt 并执行 G5 `packaging/test_debs_qemu.sh` 6 步全生命周期容器验收；
     - 上传 Workflow Artifact；若为 `v*` Tag 触发，则自动创建 **`Draft`（草稿）GitHub Release**，等待完成 G7 极简真机终审后由维护者人工点击发布。

---

## 4. G7 极简真机终审（EVB 发版最后一道闸）

G1–G6 全部绿灯后，在真实 CV84X6 EVB（Ubuntu 22.04 `arm64`）上运行 `tools/release_evb_smoke.sh` 完成发版前最后确认（全程通常 **1–3 分钟**，目标 `<= 5 分钟`）：

### 4.1 G7-A：确定性随机算子组合实硅 Fuzz（`cv84x6_silicon_fuzz`，约 1.5s，零模型下载）
- 以固定种子（默认 `--seed 20261222 --iters 20 --poison-mib 1024`）在真实 NPU 上执行 **220 组随机化算子与拓扑组合**，覆盖 4 大算子族（DQ2 全位宽含尾列、BF16+PostAct/Fused GLU、GQA+GDN CB B=4、Sparse MoE `GDMA_gather`+PLE）与 5 种核宽拓扑（`[0]`、`[3]`、`[0,1]`、`[2,3]`、`[0,1,2,3]`）；
- 分配前对 1024 MiB ION 写入 `0x7FFF7FFF` NaN 投毒载荷，强制断言：`Cos >= 0.999`、`0 NaN/Inf`、`ION leaked_delta = 0 B`、`mbox fails = 0`。

### 4.2 G7-B：单一整合 `.deb` 生命周期 + 轻量复杂真机模型（约 65s）
- 校验 `SHA256SUMS` 并执行 `apt-get install` 安装单一候选包 `cv84x6-gguf-jit_<VERSION>_arm64.deb`；
- 在全新 `env -i bash -lc` 零手动环境变量下核查三套件 `PATH`（`llama-cli`、`whisper-cli`、`sd-cli`）、`GGML_BACKEND_PATH`、`LLAMA_CACHE=/data/llama-data`、双 ABI 插件 `readelf -d`（0 `libbmrt.so` / 0 `libgomp.so`）与 `llama-cli --list-devices` 发现 `CV84X6`、`whisper-cli --help`、`sd-cli --help`；
- 在两类轻量且结构复杂的真实开源模型上执行真机端到端回归（推荐 **Hybrid GDN+FA**：`Qwen3.5-0.8B-Q4_K_M` 或 `Qwen3.5-4B-Q4_K_M`，叠加 **64-Expert Sparse MoE**：`OLMoE-1B-7B-0924-Instruct-Q4_K_M`）：
  - 干净内存 vs `CV84X6_POISON_ION_MIB=1024` 贪心输出 **100% 逐字节一致**、`fallback = 0`；
  - 短语料 PPL 无异常、`pp512` / `tg128` 吞吐达标（不低于预设防退化阈值）；
  - `llama-batched-bench B=8` 连续合批 `fallback = 0`；
- 校验同板既有服务（如 `--coexist-url http://127.0.0.1:8000/`）存活正常；
- 写入 `/data/llama-data` 哨兵文件并执行 `apt-get purge -y cv84x6-gguf-jit`，核查 `/opt/sophon/cv84x6-gguf-jit` 与配置彻底清空、用户数据保留、临时目录删除、`ION used = 0 B`、`mbox fails = 0`。

### 4.3 参数化执行示例（无任何硬编码主机/口令）

```bash
# 方式 1：直接在 EVB 本机执行
bash tools/release_evb_smoke.sh \
  --mode local \
  --fuzz-bin /path/to/build-evb/cv84x6_silicon_fuzz \
  --deb-dir /path/to/out/deb \
  --model-hybrid /path/to/Qwen3.5-4B-Q4_K_M.gguf \
  --model-moe /path/to/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --coexist-url http://127.0.0.1:8000/

# 方式 2：从宿主机通过 SSH 调度到 EVB（凭据仅通过环境变量传入，绝不落盘）
export EVB_SSH_PASS='***'
export EVB_SUDO_PASS='***'
bash tools/release_evb_smoke.sh \
  --mode ssh \
  --ssh-target linaro@<evb-host> \
  --ssh-port 22 \
  --ssh-pass-env EVB_SSH_PASS \
  --sudo-pass-env EVB_SUDO_PASS \
  --fuzz-bin /path/to/build-evb/cv84x6_silicon_fuzz \
  --deb-dir /path/to/out/deb \
  --model-hybrid /path/to/Qwen3.5-4B-Q4_K_M.gguf \
  --model-moe /path/to/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --coexist-url http://127.0.0.1:8000/
```

---

## 5. 标准发版操作 CheckList

1. **上游探测与升版 PR**：执行 `bash packaging/check_upstream_releases.sh` 核对三大上游最新正式 Release（按需更新 `packaging/upstream.env`），递增根目录 `VERSION`（SemVer），确认所有代码与文档变更已合入 `main`，且 `.github/workflows/ci.yml`（G1/G2/G3/G4/G6）全部绿灯。
2. **打 Tag 触发 Release Gate**：基于最新绿灯 `main` 创建并推送 `v<VERSION>` Tag，自动触发 `.github/workflows/release-gate.yml`（G1–G6 + 三上游与双 ABI 单一 `.deb` 构建 + ARM64 QEMU G5 6 步容器验收 + 创建 Draft Release）。
3. **执行 G7 极简真机终审**：从 Draft Release / Workflow Artifact 下载 `cv84x6-gguf-jit_<VERSION>_arm64.deb` 与 `SHA256SUMS`，在 CV84X6 EVB 上运行 `tools/release_evb_smoke.sh`，确认 `ALL RELEASE EVB SMOKE GATES PASSED` 且板端清场归零。
4. **正式发布与回检**：在 GitHub 将 Draft Release 补充完整 Release Notes 后正式 Publish（禁止 `--clobber` 覆盖已发布资产），公网回下载验证 `sha256sum -c SHA256SUMS`。
5. **异常处理**：若 G1–G6 任一红灯或 G7 发现回归，立即中止发布、删除未公开的 Draft Release，修复合入并递增新版本号重走完整门禁。
