# FAQ — 常见报错、排障指南与使用问答

本文档汇总 **`cv84x6-gguf-jit`**（CV84X6 原生硬件描述符 JIT 引擎与外置 GGML 动态后端插件 `libggml-cv84x6.so`）在**安装部署、驱动固件、ION 显存、模型加载、精度异常、多芯协同（TP/PP/C2C）、性能调优、多模态前端、源码编译及无 EVB 仿真器**中最常见的报错与问题，并给出可直接落地的排查步骤与解决方案。

> 所有报错关键字、环境变量及解决方式均核对自当前仓库源码与实测基线。使用 `Ctrl+F` 搜索终端中的英文报错关键字即可快速定位。

---

## 快速导航

- [0. 报错关键字速查索引](#0-报错关键字速查索引)
- [1. 安装、升级与环境配置（`.deb` / PATH / 插件发现 / ABI）](#1-安装升级与环境配置deb--path--插件发现--abi)
- [2. 设备初始化、驱动固件与 `libbmlib` 底层报错](#2-设备初始化驱动固件与-libbmlib-底层报错)
- [3. NPU ION 显存与主机内存（Host RAM / OOM）](#3-npu-ion-显存与主机内存host-ram--oom)
- [4. 模型加载、GGUF 解析与量化兼容](#4-模型加载gguf-解析与量化兼容)
- [5. 推理报错、精度偏差、NaN / HTTP 500 与乱码](#5-推理报错精度偏差nan--http-500-与乱码)
- [6. 多芯协同（双芯 / 四芯 `TP` & `PP` / `C2C` / `PCIe EP`）](#6-多芯协同双芯--四芯-tp--pp--c2c--pcie-ep)
- [7. 性能不及预期、长上下文与并发调优](#7-性能不及预期长上下文与并发调优)
- [8. 多模态、语音、向量与文生图前端专项问题](#8-多模态语音向量与文生图前端专项问题)
- [9. 源码构建、交叉编译与 CI 合规门禁](#9-源码构建交叉编译与-ci-合规门禁)
- [10. 无 EVB 全链路仿真器（`libcv84x6_sim_bmlib.so`）](#10-无-evb-全链路仿真器libcv84x6_sim_bmlibso)
- [11. 问题反馈与一键诊断信息采集模板](#11-问题反馈与一键诊断信息采集模板)

---

## 0. 报错关键字速查索引

| 终端报错或典型现象 | 对应章节 | 一句话排查方向 |
| :--- | :---: | :--- |
| `detected conflicting llama-*/whisper-*/sd-* binaries in system PATH` | [Q1.1](#q11) | 清理 `/usr/local/bin` 等同名旧二进制，或临时设 `CV84X6_ALLOW_CMD_SHADOW=1` |
| `llama-cli --list-devices` 看不到 `CV84X6`（仅显示 `CPU`） | [Q1.3](#q13) | 执行 `source /etc/profile`、核对 `GGML_BACKEND_PATH` 与 `libbmlib.so.0` |
| `sd-cli` / `whisper-cli` 插件加载失败或 ABI 报错 | [Q1.4](#q14) | 通过 `/opt/sophon/cv84x6-gguf-jit/bin/` 包装器启动，勿混用 v3/v4 插件 |
| `BareRuntime init failed` / `bm_dev_request(...) failed` | [Q2.1](#q21) | 检查 `/dev/bm-sophon*`、驱动加载状态、`CV84X6_DEVICE_ID` 与设备权限 |
| `tpu_kernel_load_module_file_key failed` / `sg_api_multi_fullnet failed` | [Q2.2](#q22) | 检查 `sophon-soc-libsophon` 与 `libfirmware_core.so` 完整性 |
| `mbox job timeout` / `mailbox not ready` / `bm_thread_sync_from_core failed` | [Q2.3](#q23) | 核查 `dmesg` 与同板冲突进程；SoC 邮箱锁死需重启板卡恢复 |
| `FATAL: Invalid CV84X6_CORE_LIST` / `bm_set_core_affinity failed` | [Q2.4](#q24) | 仅支持 `[0..3]` 内严格递增连续的 `1/2/4` 核（如 `3`、`0,1`、`2,3`、`0,1,2,3`） |
| `buffer allocation (...) failed: ION alloc (...) failed` | [Q3.1](#q31) | 释放占用 ION 的旧进程、确认 TPU+VPP 双堆可用、调小 `-c`/`-np` 或调整 `memory_edit` |
| `CV84X6_ION_HEAP_MASK=... selects no valid heap` | [Q3.2](#q32) | 掩码按位指定（`1`=TPU、`2`=VPP、`3`/`0x3`=双堆），不可为 `0` 或超堆数 |
| 进程被 Linux `Killed`（OOM Killer） | [Q3.3](#q33) | 降低并发下载/缓存与 `-np`，检查主机 RAM 余量与 `CV84X6_LOOKUP_WARM_MIB` |
| `mmap failed for GGUF file` / `Tensor size exceeds file` | [Q4.1](#q41) | 权重下载不完整或多分片缺失，校验 `sha256sum` 并补齐所有分片 |
| `unsupported fallback op=...` / `fallback > 0` | [Q4.2](#q42) / [Q4.3](#q43) | 检查是否漏传 `-ngl 99` / `-fa on`，以及量化格式是否在原生 12 种支持列表内 |
| `non-finite on-chip MoE route` / `llama-server` 返回 `HTTP 500` | [Q5.1](#q51) | 升级至 `v1.2.1+` 根治单芯短对话问题，并用 `CV84X6_MOE_HOST_ROUTE=1` 排查 |
| `QSA selection exceeds ... capacity` / `Context length exceeds ...` | [Q5.4](#q54) | 调大 `-c` 上下文或控制单次提示词长度不超过引擎上限 |
| 双芯/四芯默认未加速，或 `CV84X6_MULTI_DEVICES` 报错 | [Q6.1](#q61) / [Q6.4](#q64) | 多芯默认 `none`，需显式设 `CV84X6_MULTI_MODE=tp\|pp` 且勿与 `CV84X6_DEVICE_ID` 混用 |
| `PpAsyncScheduler: upstream pipeline error` | [Q6.5](#q65) | 开启 `CV84X6_GGML_DEBUG=1` 定位异常卡，按需调整 `CV84X6_PP_SPLIT` |
| 实测速度远低于 [MODELS.md](MODELS.md) | [Q7.1](#q71) | 逐项核对 `-fa on`、`-ngl 99`、关闭投毒/调试开关、`-ub` 大小与口径差异 |
| 超长上下文（32K–84K）很慢或排队阻塞 | [Q7.2](#q72) | 保持 Prefix Cache 开启且前缀稳定，合理分配 `-c` / `-np`，长文优先双芯 |
| SSH/脚本执行 `llama-cli` 卡住不退出 | [Q7.5](#q75) | 必加 `--single-turn`（`llama-completion` 加 `-no-cnv`）与 `< /dev/null` |
| `CV84X6_SIM_CUDA=1 forced CUDA init failed` | [Q10.1](#q101) | 检查宿主机 NVIDIA 驱动与 PTX 编译，无 GPU 时用 `CV84X6_SIM_CUDA=0` 或 `auto` |
| 仿真器 `timing_only` 模式输出乱码或全零 | [Q10.4](#q104) | `timing_only` 仅跑计时不计算数值，功能/文本验证请改用 `full_cuda` 或 `full_cpu` |

---

## 1. 安装、升级与环境配置（`.deb` / PATH / 插件发现 / ABI）

<a id="q11"></a>
### Q1.1：安装 `.deb` 报错 `ERROR: cv84x6-gguf-jit detected conflicting llama-*/whisper-*/sd-* binaries in system PATH`

**原因**：
`cv84x6-gguf-jit` 的 `DEBIAN/preinst` 会扫描 `/usr/bin`、`/usr/local/bin`、`/bin`、`/sbin`、`/usr/sbin`，只要发现指向 `/opt/sophon/cv84x6-gguf-jit/` 之外的同名 `llama-*` / `whisper-*` / `sd-*` 可执行文件或软链接，就会主动中止安装，防止旧版本命令抢占 `PATH` 导致用户误跑 CPU 版或旧版插件。

**解决方案**：
1. 优先卸载或删除报错中列出的冲突包或手工编译残留文件：
   ```bash
   # 查看冲突文件归属的软件包（如有则用 apt-get remove 卸载）
   dpkg -S /usr/local/bin/llama-cli || true

   # 若为手工拷贝/make install 遗留文件，确认无用后移除
   sudo rm -f /usr/local/bin/llama-* /usr/local/bin/whisper-* /usr/local/bin/sd-*

   # 重新安装
   sudo apt-get install -y ./cv84x6-gguf-jit_<VERSION>_arm64.deb
   ```
2. 若因特殊原因必须保留系统路径中的旧二进制，可显式放行（安装后务必确认 `which llama-cli` 指向 `/opt/sophon/cv84x6-gguf-jit/bin/llama-cli`）：
   ```bash
   sudo CV84X6_ALLOW_CMD_SHADOW=1 apt-get install -y ./cv84x6-gguf-jit_<VERSION>_arm64.deb
   ```

<a id="q12"></a>
### Q1.2：`apt-get install` 报依赖缺失或包冲突，如何从旧版 `v1.0.0` 双包升级？

**原因**：
- 单一整合包依赖 `sophon-soc-libsophon`、`libc6 (>= 2.34)`、`libstdc++6 (>= 11)`、`libgcc-s1 (>= 3.0)`、`libssl3 (>= 3.0.0)`（面向 Ubuntu 22.04 `arm64`）；
- 为避免同机多套 `libggml` / `libllama` 冲突，`DEBIAN/control` 声明了 25 个关联包的 `Conflicts` / `Breaks`。

**解决方案**：
1. **缺少 `sophon-soc-libsophon`**：请先安装算能官方板端驱动与运行库包 `sophon-soc-libsophon`（确认 `/opt/sophon/libsophon-current/lib/libbmlib.so.0` 存在）。
2. **缺少 `libssl3`**：联网更新索引并自动补齐依赖（务必使用 `apt-get install ./xxx.deb`，不要只用 `dpkg -i`）：
   ```bash
   sudo apt-get update
   sudo apt-get install -y ./cv84x6-gguf-jit_<VERSION>_arm64.deb
   ```
3. **从 `v1.0.0` 旧双包（`cv84x6-llama-cpp` + `libggml-cv84x6`）升级**：直接执行 `sudo apt-get install -y ./cv84x6-gguf-jit_<VERSION>_arm64.deb`，APT 会按 `Replaces` 自动平滑替换旧双包并**完整保留 `/data/llama-data` 下的已有模型**。
4. **若系统中装有其他来源的 `llama.cpp` / `whisper.cpp` / `sd-cpp` 包**：先 `sudo apt-get remove` 卸载冲突包后再安装。

<a id="q13"></a>
### Q1.3：装完 `.deb` 后提示 `command not found`，或 `llama-cli --list-devices` 看不到 `CV84X6`（只看到 `CPU`）

**原因**：
1. 当前终端尚未重新加载 `/etc/profile.d/cv84x6-gguf-jit.sh`；
2. 非登录 Shell（如 `ssh host "cmd"`、`cron`、`systemd` 服务、容器入口）默认不会加载 `/etc/profile.d/`；
3. `GGML_BACKEND_PATH` 被旧配置覆盖为不存在或错误版本的 `.so`；
4. 板端设备驱动异常或 `libbmlib.so.0` 不可访问，导致插件 `ggml_backend_score()` 返回 `0`。

**解决方案**：
```bash
# 1. 交互终端立即生效环境
source /etc/profile
which llama-cli
echo "GGML_BACKEND_PATH=${GGML_BACKEND_PATH:-<unset>}"
echo "LLAMA_CACHE=${LLAMA_CACHE:-<unset>}"

# 2. 检查插件动态库依赖是否全部解析（不应出现 "not found"）
ldd /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so

# 3. 检查设备列表与底层调试日志
CV84X6_GGML_DEBUG=1 llama-cli --list-devices
```
- 若在 **`systemd` 服务**中启动 `llama-server`，请使用绝对路径 `/opt/sophon/cv84x6-gguf-jit/bin/llama-server`，并在 `[Service]` 中显式添加：
  ```ini
  Environment="PATH=/opt/sophon/cv84x6-gguf-jit/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  Environment="LLAMA_CACHE=/data/llama-data"
  Environment="GGML_BACKEND_PATH=/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so"
  ```
- 若 `ldd` 显示 `libbmlib.so.0 => not found`，检查 `/opt/sophon/libsophon-current/lib/libbmlib.so.0` 是否存在及软链是否完整。

<a id="q14"></a>
### Q1.4：运行 `sd-cli` / `whisper-cli` / `llama-cli` 提示插件加载失败、段错误或 ABI 不兼容

**原因**：
三大上游套件对应不同的 GGML Backend API 版本与结构体布局：
- `llama.cpp` 与 `whisper.cpp`：GGML Backend API **v3**（`GGML_MAX_NAME=64`，位于 `libexec/llama/lib/libggml-cv84x6.so`）；
- `stable-diffusion.cpp`：GGML Backend API **v4**（`GGML_MAX_NAME=160`，位于 `libexec/sd/lib/libggml-cv84x6.so`）；
- `0xShug0/audio.cpp`（源码自建场景）：GGML Backend API **v2**。

如果直接运行 `libexec/sd/bin/sd-cli` 且环境变量里仍残留指向 v3 插件的 `GGML_BACKEND_PATH`，就会触发 ABI 不匹配。

**解决方案**：
1. 始终通过 `/opt/sophon/cv84x6-gguf-jit/bin/` 下的 16 个路由包装器（`llama-*`、`whisper-*`、`sd-*`）调用，包装器会自动为当前套件切换对应 ABI 插件；
2. 若在开发调试时手动设置了外部测试插件路径 `export GGML_BACKEND_PATH=/path/to/custom/libggml-cv84x6.so`，包装器会**尊重并原样透传**你的设置——跨套件测试前请先 `unset GGML_BACKEND_PATH` 或切换对应 ABI 构建的 `.so`。

<a id="q15"></a>
### Q1.5：模型下载慢/中断怎么办？卸载 `.deb` 会不会误删已下载的模型？

**解决方案**：
1. **更改模型缓存目录**：默认 `LLAMA_CACHE=/data/llama-data`，若其他分区空间更大，可导出 `export LLAMA_CACHE=/data/models`（或在命令行通过 `-m /your/dir/model.gguf` 指定任意路径）。
2. **断点续传与限速下载**：使用 `curl -fL -C -` 断点续传；带宽受限或低 RAM 设备建议加 `--limit-rate 3M` 防止打满网口或撑爆页缓存：
   ```bash
   curl -fL -C - --limit-rate 3M -o /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf "<下载直链>"
   ```
   国内网络优先选用 [MODELS.md](MODELS.md) 中标注的 ModelScope（`MS`）直链。
3. **保数据卸载**：执行 `sudo apt-get purge -y cv84x6-gguf-jit` 会彻底清理 `/opt/sophon/cv84x6-gguf-jit` 与 `/etc/{profile.d,environment.d}` 配置，但 `postrm` 仅对空目录执行 `rmdir`，**绝不会删除 `/data/llama-data` 中已有模型文件**。

---

## 2. 设备初始化、驱动固件与 `libbmlib` 底层报错

<a id="q21"></a>
### Q2.1：`[cv84x6-ggml] BareRuntime init failed on dev=0: bm_dev_request(0) failed` 或 `CV84X6_DEVICE_ID=... out of range`

**原因**：
- NPU 内核驱动（`bmtpu` / `bmsophon`）未加载或设备节点 `/dev/bm-sophon*` 不存在；
- 当前用户缺少访问 `/dev/bm-sophon*` 的读写权限；
- 环境变量 `CV84X6_DEVICE_ID` 设置为负数、非数字或超出当前实际设备数（如单卡机器设了 `CV84X6_DEVICE_ID=1`）。

**解决方案**：
```bash
# 1. 检查内核设备节点与驱动状态
ls -l /dev/bm-sophon* /dev/bmdev-ctl 2>/dev/null || true
bm-smi

# 2. 检查是否残留错误的 CV84X6_DEVICE_ID
env | grep '^CV84X6_'
unset CV84X6_DEVICE_ID
```
- 若 `bm-smi` 不可用或无设备节点，需先检查板端 BSP / `sophon-soc-libsophon` 驱动服务；
- 若普通用户权限不足，将用户加入对应设备组或使用具备设备权限的账户运行。

<a id="q22"></a>
### Q2.2：`tpu_kernel_load_module_file_key failed for: .../libfirmware_core.so` 或 `tpu_kernel_get_function(sg_api_multi_fullnet) failed`

**原因**：
- `/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so` 文件缺失、软链断裂或 SDK 版本过旧不含 `sg_api_multi_fullnet`；
- 同板其他异常程序曾对原厂驻留固件调用过破坏性的 `tpu_kernel_unload_module`，导致 TPU协处理器侧固件符号表损坏。

**解决方案**：
1. 检查原厂固件文件及软链是否存在且非空：
   ```bash
   ls -lh /opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so
   dpkg -l | grep sophon
   ```
2. 确认运行环境为原厂 SophonSDK 2.4（`sophon-soc-libsophon`）；
3. 若此前有第三方程序异常卸载了驻留固件，重启设备重新加载驱动与固件即可恢复。

<a id="q23"></a>
### Q2.3：`Safe d2d warmup failed`、`bm_thread_sync_from_core(...) failed`、`tpu_kernel_launch_from_multi_cores failed`，或 `dmesg` 出现 `mbox job timeout` / `mailbox not ready`

**现象与原因**：
NPU 底层硬件邮箱（Mailbox）提交或等待同步超时，常见诱因包括：
1. **同板并发核冲突**：另一个进程（如旧推理服务或 CV 任务）正占用相同物理核并出现挂死，或第三方旧程序占用了冲突的 `MsgSync` 槽位；
2. **此前某异常任务触发驱动超时**：一旦 SoC 模式下的 `bm-sophon0` 发生不可恢复的 `mbox job timeout`，驱动会将其标记为 degraded 并拒绝后续提交（`mailbox not ready, reject send api`）；
3. **开发期自改代码违反 256B Tag 对齐或 LMEM/DMA 越界**（常见于自研改动未跑 G2/G3/仿真器验证直接上真机）。

**解决方案**：
1. 先收集现场证据，定位故障设备与冲突进程：
   ```bash
   dmesg | grep -iE 'bm|mbox|timeout|tpu|ion' | tail -n 50
   bm-smi
   ps aux | grep -E 'llama|whisper|sd-|cv84x6|bmodel' | grep -v grep
   ```
2. 结束可能卡死的推理进程；若为多服务同板运行，通过 `CV84X6_CORE_LIST` 做物理核隔离（见 [Q2.5](#q25)）。
3. **邮箱已锁死（`mailbox not ready`）时的恢复**：
   - **SoC 主芯片（`bm-sophon0`）**：`bm-smi --opmode=recovery` 不支持 SoC 模式，**必须执行 `sudo reboot` 重启板卡**才能彻底复位硬件邮箱；
   - **PCIe EP 加速卡（如 `bm-sophon1`）**：可先尝试官方驱动恢复工具，若仍报错则重启宿主机。
4. 若是在二次开发后复现，务必先在宿主机通过 `ctest`（G2/G3）与 `tools/run_sim_ci.sh` 全链路仿真拦截 256B 对齐和越界问题后再上实机。

<a id="q24"></a>
### Q2.4：`[cv84x6-ggml] FATAL: Invalid CV84X6_CORE_LIST (...)` 或 `bm_set_core_affinity(...) failed`

**原因**：
CV84X6 硬件 `bm_set_core_affinity(start, count)` 要求核组必须满足：**核号在 `0..3` 内、严格递增、无重复、物理连续，且核宽只能为 `1`、`2` 或 `4`**。
- 合法值：`0`、`1`、`2`、`3`、`0,1`、`1,2`、`2,3`、`0,1,2,3`（也允许加方括号如 `[2,3]`）；
- 非法值：`3` 核（如 `0,1,2`）、跳核（如 `0,2`）、倒序（如 `1,0`）、重复（如 `0,0`）、越界（如 `4`、`99`）。

为防止生产环境在绑核配错时静默退化到 CPU 或错误抢占其他业务核心，本插件对非法 `CV84X6_CORE_LIST` **强制报错退出（`exit(1)`）**。

**解决方案**：
修正为上述合法连续核组之一，或取消该变量恢复默认 4 核 `0,1,2,3`：
```bash
export CV84X6_CORE_LIST=2,3   # 绑定物理核 2 与 3
# 或恢复默认全 4 核
unset CV84X6_CORE_LIST
```

<a id="q25"></a>
### Q2.5：如何与同板已有 `.bmodel` 服务 / CV 视觉服务安全共存？

**解决方案**：
1. **物理核隔离**：将本引擎限制在空闲核组，例如已有服务占用 `0,1` 核时，本引擎设置 `CV84X6_CORE_LIST=2,3`（2 核）或 `CV84X6_CORE_LIST=3`（1 核）。本插件对 2-core 拓扑自动使用高段 `MsgSync` 槽位（`[0,1]->[192..215]`、`[1,2]->[168..187]`、`[2,3]->[136..155]`），1-core 零发射 `MsgSync`，与传统 `tpu-mlir` 低段槽位零碰撞。
2. **显存与端口隔离**：提前用 `bm-smi` 确认剩余 ION 大于本模型峰值需求（权重 + KV Cache + 约 1–2 GiB 工作缓冲），并在 `llama-server` 上使用独立端口（如 `--port 18080`）。
3. **禁止动态库污染**：`.deb` 已完全隔离在 `/opt/sophon/cv84x6-gguf-jit`，切勿手动把该目录加入 `/etc/ld.so.conf.d/` 或 `LD_LIBRARY_PATH`。

---

## 3. NPU ION 显存与主机内存（Host RAM / OOM）

<a id="q31"></a>
### Q3.1：`[cv84x6-ggml] buffer allocation (...) failed: ION alloc (... B, heap_mask=...) failed`

**原因**：
NPU ION 设备显存池空间不足，或存在大片显存碎片/其他进程未释放显存，无法满足当前权重或 KV Cache 分配请求。

**解决方案（按优先级依次排查）**：
1. **查看实时 ION 余量与占用进程**：
   ```bash
   bm-smi
   ps aux | grep -E 'llama|whisper|sd-|cv84x6-llm' | grep -v grep
   ```
   若同板旧服务（例如默认常驻的 `:8000` 服务）占着大部分 ION，先停止不需要的服务释放显存。
2. **确认已启用 TPU + VPP 双堆协同**：
   默认情况下，运行时会自动探测设备全部可用 ION 堆（如 SoC 上的 Heap 0 TPU + Heap 1 VPP），优先从 Heap 0 分配并在不足时透明溢出至 Heap 1。检查环境中是否误设了限制单堆的 `CV84X6_ION_HEAP_MASK=1`：
   ```bash
   unset CV84X6_ION_HEAP_MASK
   CV84X6_GGML_DEBUG=1 llama-cli --list-devices   # 查看各堆 avail / total
   ```
3. **调低上下文长度 `-c` 与并发槽位 `-np`**：
   KV Cache 占用随 `-c` 与全注意力层数线性增长。显存吃紧时先适当收紧 `-c`（如 `4096` / `8192`）或降低 `-np`。
4. **选择更合适量化档位或启用多芯切分**：
   - 16GB 机型：推荐 0.6B–9B 模型或 `OLMoE-1B-7B`（`Q4_K_M`）；
   - 32GB 机型：可流畅运行 `Qwen3.6-35B-A3B`、`MiniCPM-V-4.7-35B-A3B`、`Qwen4-35B-A3B`（建议通过算能 `memory_edit` 工具合理增大 NPU ION 池，例如为 `Qwen4-35B-A3B` 划分约 27.5–28 GiB NPU ION + ~2.6 GiB Linux RAM，并务必在修改前备份 `/boot/boot.itb`）；
   - 64GB 单芯机型：结合 TPU + VPP 双堆可运行高达 95B 参数模型（如 `NemoChonk-Nano-95B-A7B-UD-Q4_K_XL`）；
   - 双芯/四芯机型：开启 `CV84X6_MULTI_MODE=tp` 或 `pp` 将权重分摊到多张卡上。

<a id="q32"></a>
### Q3.2：`CV84X6_ION_HEAP_MASK=... selects no valid heap` 或 `Invalid CV84X6_ION_HEAP_MASK`

**原因**：
`CV84X6_ION_HEAP_MASK` 是按位表示的 ION 堆选择掩码（支持十进制或 `0x` 十六进制），设为 `0`、非法字符，或置位的 bit 超出设备实际 `total_heaps` 时会直接拒绝。

**解决方案**：
- 常规使用建议**不要设置**该变量（默认自动启用全部可用堆）；
- 如需手动指定：
  - `CV84X6_ION_HEAP_MASK=1`：仅使用 Heap 0（TPU）；
  - `CV84X6_ION_HEAP_MASK=2`：仅使用 Heap 1（VPP）；
  - `CV84X6_ION_HEAP_MASK=3`（或 `0x3`）：同时使用 Heap 0 + Heap 1（TPU + VPP 双堆）。

<a id="q33"></a>
### Q3.3：大模型加载或运行时进程被 Linux 杀死（终端仅显示 `Killed`）

**原因**：
触发了 Linux 内核 OOM Killer（主机侧 **Host RAM** 耗尽，而非 NPU ION 耗尽）。在 32GB 机型把大部分内存划给 NPU ION（Linux 仅剩 2–3 GiB RAM）时最容易发生，常见诱因包括：
1. 后台同时开多个大文件下载/解压进程吃光剩余 RAM 与页缓存；
2. 含超大 Host 嵌入表的模型（如 Qwen4 PLE）手动把 `CV84X6_LOOKUP_WARM_MIB` 设得过大；
3. 权重加载重排阶段临时缓冲与系统其他服务叠加超出剩余 RAM。

**解决方案**：
1. 通过 `dmesg | grep -i -E 'oom|killed process' | tail -n 20` 确认是否为主机 RAM OOM；
2. 保持 `CV84X6_LOOKUP_WARM_MIB=0`（默认按需查表，零预热暴涨）；
3. 推理期间避免同机运行高内存消耗任务或多路并发大模型下载（下载请单路限速 `--limit-rate 3M`）；
4. 检查 `free -h`，确保 Linux 侧保留至少 **2.5–3.0 GiB** 可用 RAM 供操作系统、页缓存与主机侧前/后处理使用。

<a id="q34"></a>
### Q3.4：进程退出后发现 ION 显存未归零怎么办？

**原因与解决方案**：
- 正常退出或 `Ctrl+C`（`SIGINT`/`SIGTERM`）退出时，RAII `IonBuffer` 会在排空在途任务后自动归还 100% ION（`ION used: 0 B`）。
- 若此前进程异常挂起并被残留子进程持有句柄，执行：
  ```bash
  ps aux | grep -E 'llama-|whisper-|sd-' | grep -v grep
  # 优雅终止残留进程后再查 bm-smi
  kill <PID>
  bm-smi
  ```
- 仅在进程完全无响应时才使用 `kill -9`；若内核驱动在极端异常后未回收，重启设备即可完全归零。

---

## 4. 模型加载、GGUF 解析与量化兼容

<a id="q41"></a>
### Q4.1：`mmap failed for GGUF file`、`Tensor size exceeds file` 或模型加载失败

**原因**：
1. `.gguf` 文件下载中断、截断或磁盘写满导致损坏；
2. 多分片大模型（如 `*-00001-of-00002.gguf`、`*-00002-of-00002.gguf`）缺失后续分片，或分片文件名被改动；
3. 文件路径无读权限，或所在文件系统不支持 `mmap`。

**解决方案**：
```bash
# 1. 检查磁盘余量与文件完整性（对比官方仓库字节数或 SHA-256）
df -h /data/llama-data
ls -lh /data/llama-data/*.gguf
sha256sum /data/llama-data/<model>.gguf

# 2. 多分片模型只需传第 1 片，其余分片必须同目录、保持原名
llama-server -m /data/llama-data/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 99 -fa on
```
若文件大小短缺，使用 `curl -fL -C -` 续传或删除重下。

<a id="q42"></a>
### Q4.2：哪些 GGUF 量化格式原生支持 NPU 加速？为什么 `Q2_K` / `IQ1_S` / `IQ2_XXS` 会回退 CPU？

**原因**：
本引擎采用**无损原生重排 + CV84X6 硬件 `dq2` 分组反量化直通**，不进行有损二次量化。当前原生支持以下 **12 种量化格式 + BF16 / F16**（及对应的输入维度 `K` 对齐约束，见 `src/backend/weights.cpp`）：

| 原生支持类型 | 维度 `K` 对齐要求 | 推荐场景 |
| :--- | :--- | :--- |
| `Q4_K`（含 `Q4_K_S` / `Q4_K_M` / `UD-Q4_K_*`）、`Q4_0`、`Q4_1`、`IQ4_NL` | `K % 32 == 0` | **通用首选**（速度、显存与精度最均衡） |
| `Q8_0` | `K % 32 == 0` | 高精度小模型 / Embedding / Reranker / ASR |
| `MXFP4`、`NVFP4` | `MXFP4: K % 32 == 0`；`NVFP4: K % 64 == 0` | 原生 4-bit 浮点 MoE 大模型 |
| `Q5_K`、`Q6_K` | `K % 128 == 0` | 高精度关键层 / 中等显存预算 |
| `Q3_K`、`IQ3_S`、`IQ4_XS` | `K % 256 == 0` | 极限显存压缩场景 |
| `BF16`、`F16` | 通用 | 视觉编码器 `mmproj`、扩散模型 VAE、小型 Reranker |

对于 `Q2_K`、`IQ1_*`、`IQ2_*`、`TQ*` 等超低比特非原生格式，为确保不静默算错，插件会将其安全回退到上游 CPU 后端执行。

**解决方案**：
下载开源社区 GGUF 时，优先选择 **`Q4_K_M`**、**`UD-Q4_K_S`**、**`UD-Q4_K_M`**、**`UD-Q4_K_XL`**、**`Q8_0`** 或 **`MXFP4`**（具体已测优质权重链接见 [MODELS.md](MODELS.md)）。

<a id="q43"></a>
### Q4.3：日志出现 `fallback > 0`、`fallback graph compute` 或 `unsupported fallback op=...`

**原因**：
1. **最常见**：启动命令漏传 `-ngl 99`，导致全部或部分模型层被留在 CPU；
2. 模型属于尚未覆盖的新架构拓扑、或触发了某种非标准算子参数/视图形状，安全回退到了逐算子回退路径或 CPU 后端。

**解决方案**：
1. 确认启动命令包含 `-ngl 99 -fa on`（`llama-bench` 为 `-ngl 99 -fa 1`）；
2. 开启统计与调试日志定位具体回退原因：
   ```bash
   CV84X6_GGML_STATS=1 CV84X6_GGML_DEBUG=1 \
     llama-cli -m <model.gguf> -ngl 99 -fa on -n 16 --single-turn -p "Hello"
   ```
   - 正常全融合运行时，退出统计应显示 `llm_fused > 0` 且 **`fallback=0`**；
   - 若出现特定 `unsupported fallback op=...`，对照 [MODELS.md](MODELS.md) 与 [TODO.md](TODO.md) 确认该架构是否已适配，并携带该日志行反馈问题。

<a id="q44"></a>
### Q4.4：为什么一定要加 `-fa on`（或 `llama-bench` 的 `-fa 1`）？

**原因**：
`llama.cpp` 开启 FlashAttention（`-fa on` / `-fa 1`）后，计算图会生成统一的 `FLASH_ATTN_EXT` 算子，本插件据此触发全图融合与多流 KV 优化；关闭 `-fa` 时上游会拆成零散 `MUL_MAT + SOFT_MAX` 图节点，无法命中主力融合快路径，导致明显降速与额外显存开销。

**解决方案**：
所有 `llama-cli` / `llama-server` / `llama-batched-bench` 命令均加上 **`-fa on`**；`llama-bench` 加上 **`-fa 1`**。

---

## 5. 推理报错、精度偏差、NaN / HTTP 500 与乱码

<a id="q51"></a>
### Q5.1：MoE 模型报错 `non-finite on-chip MoE route` / `non-finite batched MoE route`（`llama-server` 返回 `HTTP 500`）

**原因**：
片上 MoE 路由守卫（`check_route_guard`）检测到路由分数或专家权重出现 `NaN` / `Inf`，主动中止该步并返回错误，防止向用户输出乱码或污染 KV 状态。
- **已知历史 Bug**：在 **`v1.1.1` 及更早版本** 中，单芯 MoE 短对话（`M <= 8`）路径存在片上路由异常触发 `non-finite on-chip MoE route` 的缺陷，已在 **`v1.2.1` 及更新版本中彻底修复**。

**解决方案**：
1. **首先检查并升级 `.deb` 版本至 `v1.2.1` 及以上**：
   ```bash
   dpkg -s cv84x6-gguf-jit | grep '^Version:'
   ```
2. 若在最新版本上对某新模型仍偶发触发，按以下 3 步定位：
   - 校验 GGUF 权重文件 SHA-256 排除文件损坏；
   - 设置 **`CV84X6_MOE_HOST_ROUTE=1`** 临时切换为 Host 侧 MoE 路由验证是否恢复正常（若是，说明命中片上路由边界条件，请附上复现提示词与模型信息反馈）；
   - 设置 `CV84X6_POISON_ION_MIB=1024` 排查是否存在未初始化脏显存读入。

<a id="q52"></a>
### Q5.2：混合 GDN 模型（如 `Qwen3.5` / `Qwen3.6` / `Qwen3.8`）长对话精度异常或复读

**原因与解决方案**：
1. 确认已升级至最新版本 `.deb`；
2. 默认情况下 GDN 持久循环状态采用高吞吐 BF16 存储。若怀疑特定超长对话受 BF16 舍入累积影响，可开启 FP32 持久态做 A/B 对照：
   ```bash
   CV84X6_GDN_FP32_STATE=1 llama-server -m <model.gguf> -ngl 99 -fa on -c 8192
   ```
3. 核对客户端采样参数（避免 `temperature=0` 下无惩罚的开放式超长续写，或 `repeat_penalty` 配置极端）；检查多轮对话是否传递了正确的 chat template。

<a id="q53"></a>
### Q5.3：生成乱码、胡言乱语，或怀疑结果与 CPU 不一致

**标准 4 步排查法**：
1. **脏显存投毒自检**：固定贪心解码（`--temp 0`），对比干净启动与 `CV84X6_POISON_ION_MIB=1024` 启动的输出是否 100% 逐字节一致：
   ```bash
   llama-cli -m <model.gguf> -ngl 99 -fa on --temp 0 -n 64 --single-turn -p "介绍一下人工智能"
   CV84X6_POISON_ION_MIB=1024 llama-cli -m <model.gguf> -ngl 99 -fa on --temp 0 -n 64 --single-turn -p "介绍一下人工智能"
   ```
   若两者不一致，说明存在未初始化显存读取，请保留复现命令立即提单。
2. **与 CPU 参考对比**：用 `-ngl 0`（纯 CPU）运行相同提示词或 `llama-perplexity` 对比 `ΔPPL`（正常应 `|ΔPPL| <= 0.5%`）。
3. **核查量化与模板**：确认未误用损坏的第三方重打包 GGUF，多模态模型确认 `--mmproj` 与主模型完全同源同代。
4. **排查特殊架构调试开关**：如使用 `CV84X6_DISABLE_SYM_SCALE_2B=1`、`CV84X6_MOE_HOST_ROUTE=1`、`CV84X6_GDN_FP32_STATE=1` 可分别隔离 2B 对称 Scale、片上路由与 GDN 持久态，快速缩小根因范围。

<a id="q54"></a>
### Q5.4：`QSA selection exceeds gather capacity` / `QSA dense mask overflow` / `Context length exceeds engine max_seq`

**原因**：
当前请求的实际 token 序列长度超出了启动时 `-c` 设定的上下文容量，或超出了 QSA 稀疏注意力的预分配池/掩码容量上限。

**解决方案**：
1. 在 ION 显存允许的前提下调大 `-c`（多并发服务注意总上下文 `-c` 由 `-np` 个槽位平分，单路可用长度约为 `c / np`）；
2. 在应用侧对超长历史对话做滑动裁剪或摘要压缩，避免单请求突破部署配置的上下文上限。

---

## 6. 多芯协同（双芯 / 四芯 `TP` & `PP` / `C2C` / `PCIe EP`）

<a id="q61"></a>
### Q6.1：双芯/四芯加速默认开启吗？如何切换单芯、双芯 `TP` 或 `PP`？

**结论**：**默认不开启多芯协同**（`CV84X6_MULTI_MODE` 默认为 `none`，各物理卡以 `CV84X6:0`、`CV84X6:1` 独立暴露）。

**切换方式**：
```bash
# 1. 单芯模式（默认，或指定单卡编号）
CV84X6_DEVICE_ID=0 llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 512 -n 128

# 2. 双芯 / 四芯张量并行 TP（同时加速 Prefill 与 Decode，推荐默认多芯模式）
CV84X6_MULTI_MODE=tp CV84X6_MULTI_DEVICES=0,1 \
  llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 512 -n 128

# 3. 双芯 / 四芯异步流水线并行 PP（长上下文 Prefill 与低带宽互联场景优势大）
CV84X6_MULTI_MODE=pp CV84X6_MULTI_DEVICES=0,1 \
  llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 2048 -n 128
```
> **避坑提示**：启用 `CV84X6_MULTI_MODE=tp|pp` 时，**不要同时设置 `CV84X6_DEVICE_ID`**！源码逻辑中一旦设置了 `CV84X6_DEVICE_ID`，会优先按单卡索引选取，导致多芯虚拟设备不会生效。

<a id="q62"></a>
### Q6.2：多芯 `TP` 和 `PP` 有什么区别？如何选择？

| 维度 | `TP`（张量并行，`CV84X6_MULTI_MODE=tp`） | `PP`（流水线并行，`CV84X6_MULTI_MODE=pp`） |
| :--- | :--- | :--- |
| **切分方式** | 层内按列/行切分权重到多张卡，每层通过 AllReduce 汇总 | 按模型层数分段分配到不同卡，按微批异步流水接力执行 |
| **核心优势** | **同时加速 Decode（单流 TPS 最高接近 1.8×–2×/双芯）与 Prefill**，单路延迟最优 | 通信频次极低，**长上下文 Prefill（4K–8K）吞吐极高**，且对无 C2C 的纯 PCIe 互联极友好 |
| **典型短板** | 依赖低延迟片间通信；无 C2C 时 AllReduce 开销相对增大 | 单流 `B=1` Decode 存在跨卡串行接力，Decode 提速明显小于 `TP` |
| **推荐场景** | 有硬件 C2C 的双芯/四芯实时对话、追求单流最高生成 TPS 与低延迟 | 无 C2C 互联、超大上下文文档处理、高吞吐批量 Prefill 或跨卡装大权重 |

**`PP` 异构均衡调优**：当设备为 `SoC + PCIe EP` 异构双芯，或末卡因承载 `lm_head` 显存/算力略重时，可通过 `CV84X6_PP_SPLIT` 微调每卡层数（总和须等于模型总层数，例如 40 层模型设 `CV84X6_PP_SPLIT=19,21` 或 `18,22`）。

<a id="q63"></a>
### Q6.3：如何确认双芯/四芯是否支持并启用了硬件 C2C？无 C2C 设备能跑 `TP` 吗？

**原理**：
- `CV84X6_C2C_ALLREDUCE` 默认为 **`auto`**：启动多芯 `TP` 时，引擎自动探测硬件 C2C 拓扑矩阵（要求 2 卡或 4 卡、4 核满配且存在双向有效 C2C 链路）。
- **无物理 C2C 链路的设备**（例如两张插在普通 PCIe 槽上的独立 EP 加速卡）：**依然可以正常跑 `TP=2` / `PP=2`**，引擎会自动无感回退至 `DeviceLink`（`DirectMmapDma` 或 `HostStaging`），不会崩溃；只是 `TP` 通信带宽低于硬件 C2C，建议同步对比 `PP=2` 选优。

**核查方法**：
```bash
# 1. 查看驱动层 C2C 拓扑与插件实际探测结果
CV84X6_GGML_DEBUG=1 CV84X6_MULTI_MODE=tp CV84X6_MULTI_DEVICES=0,1 \
  llama-bench -m <model.gguf> -ngl 99 -fa 1 -p 128 -n 16 -r 1

# 2. 对照排查：强制关闭 C2C 走 Host/DMA 路径（支持 auto | 1 | 0）
CV84X6_C2C_ALLREDUCE=0 CV84X6_MULTI_MODE=tp ...

# 3. 如报 Invalid CV84X6_C2C_ALLREDUCE：仅接受 auto / 1 / 0（或 on / off）
```
> 注意：开启硬件 C2C 必须使用满 4 核（不要设 `CV84X6_CORE_LIST` 缩核）。

<a id="q64"></a>
### Q6.4：`MultiDeviceGroup init failed` / `CV84X6_MULTI_DEVICES id=... out of range` / `Duplicate device id`

**原因**：
- `CV84X6_MULTI_DEVICES` 填写了重复卡号（如 `0,0`）或超出实际识别卡数（如仅检测到 2 张卡却写了 `0,1,2,3`）；
- 其中某一张卡的 `BareRuntime` 初始化失败（驱动异常、邮箱锁死或权限不足）。

**解决方案**：
1. 先用 `bm-smi` 确认实际可见卡号与健康状态；
2. 保证 `CV84X6_MULTI_DEVICES` 为无重复、合法的逗号分隔列表（如 `0,1`）；
3. 分别用 `CV84X6_DEVICE_ID=0` 和 `CV84X6_DEVICE_ID=1` 单卡探活，定位哪张卡异常并按 [Q2.1](#q21)–[Q2.3](#q23) 恢复。

<a id="q65"></a>
### Q6.5：`PpAsyncScheduler: upstream pipeline error` 或 `cv84x6-pp: ... failed`

**原因**：
`PP` 异步流水线中某一阶段（某张卡）在执行过程中抛出异常（最常见为某卡 ION 不足、或 C2C/Host 交接异常），调度器立即排空并向上游传播原始错误。

**解决方案**：
1. 开启 `CV84X6_GGML_DEBUG=1` 查看首个抛错的真实根因（而非最后一条 `upstream pipeline error` 汇总信息）；
2. 若为某卡（通常是末卡）ION 不足，使用 `CV84X6_PP_SPLIT` 减少该卡分配的层数；
3. 如需判断是否为异步流水线调度问题，可临时设 `CV84X6_NO_PP_ASYNC=1` 退回同步串行 `PP` 做对比定位；若怀疑双芯 `PP` 硬件 C2C 交接异常，可设 `CV84X6_PP_C2C=0` 做对照。

---

## 7. 性能不及预期、长上下文与并发调优

<a id="q71"></a>
### Q7.1：实测性能比 [MODELS.md](MODELS.md) 低很多，为什么对不上？

请按以下 **7 点清单**逐一核对（95% 以上的“速度对不上”均源于其中 1–2 项）：

1. **未开启 FlashAttention**：漏传 `-fa on`（`llama-bench` 为 `-fa 1`），导致未命中融合快路径；
2. **未全量卸载到 NPU**：漏传 `-ngl 99`，部分层落回 ARM CPU；
3. **遗留了调试/投毒环境变量**：`CV84X6_POISON_ION_MIB`、`CV84X6_GGML_DEBUG`、`CV84X6_GGML_PROFILE`、`CV84X6_MOE_HOST_ROUTE=1`、`CV84X6_GDN_FP32_STATE=1` 都会显著拉低吞吐——正式测速前务必 `env | grep CV84X6_` 清场确认；
4. **统计口径不一致**：
   - `E2E`（冷启动端到端）包含读盘、首次权重重排和首轮 JIT 编译，远慢于稳态 `tg128` / `pp512`；
   - `tg128 d=0`（空历史解码）与 `tg128 d=2K/8K`（深上下文解码）存在带宽差异，对比时须核对 `-d` 深度；
5. **微批大小 `-ub` 偏小**：长上下文 MoE Prefill（如 `pp2048`/`pp4096`）在默认 `-ub 512` 下专家聚合度有限，适当调大 `-b 2048 -ub 2048`（显存充裕时）可显著提升 Prefill 吞吐；
6. **意外限核或单卡跑**：核对是否设置了 `CV84X6_CORE_LIST`（1 核/2 核），或多芯环境下忘了设置 `CV84X6_MULTI_MODE=tp|pp`；
7. **量化版本不同**：例如 `Q8_0` 权重体积约为 `Q4_K_M` 的 1.8×，受 LPDDR5X 内存带宽物理上限（Roofline）约束，Decode TPS 天然成比例低于 `Q4_K_M`。

<a id="q72"></a>
### Q7.2：超长上下文（32K–84K）首字慢、解码降速或排队阻塞怎么办？

**根因解析**：
1. **Prefill 算力/带宽墙**：84K token 全量 Prefill 的计算量极高，若每次请求都不命中前缀缓存（Prefix Cache），每次都要重算整段 84K 文本，TTFT 会拉长至数十秒甚至分钟级；
2. **Prefix Cache 0 命中常见陷阱**：在 System Prompt 或文档前缀头部插入了每次都会变化的字段（如当前秒级时间戳、请求 UUID、动态序号），导致 KV 前缀比对在开头就失配；
3. **槽位争用排队**：`llama-server` 仅开 `-np 1` 时，一个超长 Prefill 会彻底阻塞后续短请求；而 `-np` 设过大又会切碎 `-c`（单槽可用上下文 = `-c / -np`）或耗尽 ION。

**优化方案**：
1. **最大化 Prefix Cache 命中**：不要在生产服务中传 `--cache-ram 0`，将稳定不变的系统提示词与背景知识放在 prompt 最前面，把动态时间/问题放在末尾；
2. **合理配置槽位与上下文**：根据业务并发度与 ION 余量平衡 `-c` 与 `-np`，例如长文低并发场景设 `-np 2` 或 `-np 4` 并开启 `-cb`（连续合批）+ `--backend-sampling`；
3. **调大微批 `-ub`**：在 `llama-server` 中将 `-b 2048 -ub 2048`（显存充足时）以拉高 MoE 长文 Prefill 效率；
4. **双芯加速长文**：有双芯环境时，长上下文高吞吐优先使用 `CV84X6_MULTI_MODE=pp` 或 `tp`。

<a id="q73"></a>
### Q7.3：`llama-server` 并发部署推荐参数是什么？

```bash
# 通用高并发生产模板（根据板卡 ION 容量调整 -c 与 -np）
llama-server \
  -m /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 16384 -np 8 -cb --backend-sampling \
  --host 0.0.0.0 --port 18080
```
- `-cb`：开启连续合批（Continuous Batching），支持 `B=1..8` 跨架构并发与 16 无冲突 KV Tag；
- `--backend-sampling`：启用后端采样加速；
- **35B MoE（32GB 机型）参考**：`-c 8192`～`10240`、`-np 2`～`4`，避免多路同时把 ION 撑满。

<a id="q74"></a>
### Q7.4：`Qwen3.5-4B` 等模型目前默认开启 MTP（多 token 投机解码）吗？

**说明**：
本后端具备原生 MTP 指令生成与图匹配能力，但**仅对 GGUF 权重本身内置 MTP 预测头且满足纯拓扑条件的模型生效**。标准社区版 `Qwen3.5-4B` 等普通 GGUF 不包含原生 MTP 权重头，因此**不会默认开启 MTP**，无需为此做额外配置；常规部署直接按标准参数运行即可。

<a id="q75"></a>
### Q7.5：在 SSH 远程命令或自动化脚本中运行 `llama-cli` 卡住不退出

**原因**：
上游 `llama-cli` / `llama-completion` 默认启用交互式多轮对话模式，在生成完第一轮回复后会继续阻塞等待 `stdin` 输入下一句。

**解决方案**：
- `llama-cli` 务必添加 **`--single-turn`**；
- `llama-completion` 务必添加 **`-no-cnv`**；
- 远程 SSH 调用建议统一加 `-n`、`< /dev/null` 与 `timeout`：
  ```bash
  timeout 120 llama-cli -m /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
    -ngl 99 -fa on -n 64 --single-turn -p "你好" < /dev/null
  ```

---

## 8. 多模态、语音、向量与文生图前端专项问题

<a id="q81"></a>
### Q8.1：多模态 VLM（`llama-mtmd-cli`）报错 `Vision embedding dim mismatch` 或 `Image decode failed`

**原因与解决方案**：
1. **`Vision embedding dim mismatch`**：`--mmproj` 视觉投影权重与 `-m` 语言主模型版本不匹配（例如混用了不同尺寸或不同系列的 `mmproj`），请从同一开源仓库下载成对文件；
2. **`Image decode failed`**：输入图片损坏、为空或为不支持的编码格式，建议先用 `file test.png` 确认其为标准 PNG / JPEG；
3. **图文输入报上下文不足**：高分辨率图片会展开为数百至上千个视觉 token，启动时请确保 `-c` 足够大（如 `-c 4096` 或 `-c 8192`）。

<a id="q82"></a>
### Q8.2：Embedding / Reranking 服务无法调用或吞吐偏低

**解决方案**：
- 启动 `llama-server` 必须显式指定 `--embeddings` 及模型对应的池化模式：
  - 向量模型（如 `Qwen3-Embedding`）：`--embeddings --pooling last -kvu`；
  - 重排模型（如 `Qwen3-Reranker`）：`--embeddings --pooling rank`；
- 强烈建议加 **`-kvu`** 启用 Unified KV，可大幅提升批量请求吞吐并降低显存碎片。

<a id="q83"></a>
### Q8.3：`stable-diffusion.cpp`（`sd-cli` / `sd-server`）生图慢、显存不足或出图异常

**解决方案**：
1. **区分冷热启动**：`sd-cli` 每次运行都包含整套模型（Text Encoder + DiT/UNet + VAE）冷读盘与首次重排；生产环境推荐使用 **`sd-server`** 常驻服务，权重量驻 ION 后热出图无读盘与重编开销；
2. **高分辨率 OOM**：512×512 以上或 16GB/32GB 显存受限时，开启 `--vae-tiling` 分块解码 VAE；
3. **马赛克 / 异常输出**：确保直接调用安装包提供的 `/opt/sophon/cv84x6-gguf-jit/bin/sd-cli`（自动路由至 ABI v4 插件），勿强行指向 v3 插件。

<a id="q84"></a>
### Q8.4：`whisper-cli` 无法读取音频文件或识别为空

**原因与解决方案**：
上游 `whisper.cpp` 默认要求 **16 kHz、单声道、16-bit PCM WAV**。若输入为 MP3 / M4A / 48 kHz 立体声，请先转码：
```bash
ffmpeg -y -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le sample_16k.wav
whisper-cli -m ggml-large-v3-turbo-q5_0.bin -f sample_16k.wav -l zh
```

---

## 9. 源码构建、交叉编译与 CI 合规门禁

<a id="q91"></a>
### Q9.1：在 CV84X6 板端自行编译 `llama.cpp` 后 CPU 算子奇慢，或未启用 FP16/DotProd

**原因**：
CV84X6 5.10 Linux 内核的 `/proc/cpuinfo` 中 `Features` 字段为空，导致 `llama.cpp` 默认的 `-DGGML_NATIVE=ON` 无法自动探测 ARMv8.2-A FP16 和 DotProd 扩展。

**解决方案**：
编译任意上游 GGML 前端（`llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp`）时，必须显式传入：
```bash
cmake -S /path/to/llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
```

<a id="q92"></a>
### Q9.2：宿主机交叉编译找不到 `bmlib_runtime.h` 或 `libbmlib.so.0`

**解决方案**：
- **宿主机纯编译/CI 验证（无板端 SDK）**：使用本仓自带的 25 符号洁净链接桩 `packaging/ci_bmlib_stub/`（执行 `bash packaging/ci_bmlib_stub/build_stub.sh` 后通过 CMake 指向该目录），参考 `.github/workflows/ci.yml` 中的 AArch64 Job；
- **板端本机编译**：确认已安装 `sophon-soc-libsophon`（头文件与库位于 `/opt/sophon/libsophon-current/{include,lib}`）；
- **红线提醒**：`ci_bmlib_stub` 仅用于无硬件链接与 QEMU `dlopen` 验收，**严禁将其打入任何发布 `.deb` 或拷贝到真实 EVB 上覆盖原厂 `libbmlib.so.0`**。

<a id="q93"></a>
### Q9.3：`tools/ci_compliance_check.sh` 合规门禁报错怎么办？

执行 `bash tools/ci_compliance_check.sh --mode pr` 时常见拦截项与处理方法：

| 门禁报错 | 原因 | 修复方式 |
| :--- | :--- | :--- |
| `Disallowed model-architecture / model-type string branching` | `src/` 或 `include/` 中新增了 `architecture == "..."`、`model_type` 等模型名字符串分支 | 改为基于 GGML 算子拓扑、张量形状、量化类型或 `op_params` 的纯拓扑判断 |
| `local user-home path leaked` / `local mount path leaked` | 文档、注释或脚本中写入了本机用户目录或本地盘挂载路径 | 改为 `/path/to/...`、`/data/...` 或相对路径 |
| `private IPv4 address leaked` | 提交内容中残留了私网 IPv4 地址 | 替换为 `<evb-host>` / `<板卡IP>` 或回环地址 `127.0.0.1` |
| `internal ticket identifier '...' leaked` | 写入了非白名单前缀的内部工单编号 | 去除内部单号或改用语义描述 |
| `disallowed coprocessor codename detected` | 出现内部禁用的协处理器代号 | 统一改写为 `TPU协处理器` / `TPU coprocessor` |
| `Forbidden NEEDED library` / `libbmlib UND symbols diverge` | 插件引入了 `libbmrt.so`、`libgomp.so` 或超出 25 符号白名单的 `libbmlib` 符号 | 禁止引入 OpenMP/BMRuntime；若确需新 `bmlib` 符号须走专门评审并同步更新 `packaging/ci_bmlib_stub/` |

---

## 10. 无 EVB 全链路仿真器（`libcv84x6_sim_bmlib.so`）

<a id="q101"></a>
### Q10.1：`CV84X6_SIM_CUDA=1 forced CUDA init failed` 或 `CUDA sMM2 failed`

**原因**：
1. 宿主机缺少 NVIDIA 驱动（`libcuda.so.1`）或无可用 CUDA GPU，但用户强制设置了 `CV84X6_SIM_CUDA=1`；
2. 构建时未检测到支持 `nvptx64` 目标的 Clang（导致未编入内置 PTX 内核）；
3. 虚拟多芯 ION 体积大于宿主机单张 GPU 物理显存（例如 4GB T400 尝试 `vram_resident` 装入大模型）。

**解决方案**：
1. 无 GPU 机器改为 **`CV84X6_SIM_CUDA=0`** 或默认的 **`auto`**（自动回退多线程 CPU 执行，精度等价）；
2. GPU 显存较小（如 4GB/8GB）运行中大模型时，显式使用流式分块显存模式（或保持默认 `auto`）：
   ```bash
   CV84X6_SIM_CUDA=auto CV84X6_SIM_CUDA_MEM_MODE=streaming ...
   ```
3. 确认构建日志中 CUDA PTX 已启用（需安装 `clang` 与对应 `nvptx` 工具链）。

<a id="q102"></a>
### Q10.2：`Invalid CV84X6_SIM_TOPO` / `Invalid CV84X6_SIM_EXEC_MODE` / `Invalid CV84X6_SIM_MEM_TIER`

请核对以下合法环境变量取值（不区分大小写，短横线 `-` 自动等价于下划线 `_`）：

| 环境变量 | 合法取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `CV84X6_SIM_TOPO` | `single_soc`、`single_ep`、`dual_c2c`、`dual_pcie`、`quad_pcie_sw`、`quad_pcie_cascade` | `single_soc` | 6 种硬件与多芯互联拓扑 |
| `CV84X6_SIM_EXEC_MODE` | `full_cuda`、`full_cpu`、`timing_only` | `full_cuda` | 全功能 CUDA / 全功能 CPU / 秒级纯计时 |
| `CV84X6_SIM_CUDA` | `auto`、`1`、`0` | `auto` | CUDA 加速开关（`1` 失败即硬报错） |
| `CV84X6_SIM_CUDA_MEM_MODE` | `auto`、`resident`、`streaming` | `auto` | 全显存驻留 vs Pinned Host 分块流式 |
| `CV84X6_SIM_MEM_TIER` | `16g`、`32g`、`64g` | `32g` | 单卡虚拟内存档位 |
| `CV84X6_SIM_POISON` | `0`、`1` | `0` | 虚拟 ION/LMEM 脏内存 NaN 投毒自检 |

<a id="q103"></a>
### Q10.3：加了仿真器参数但没有生效（依然报错找不到板卡或直接跑 CPU）

**原因**：
1. 构建时未开启 `-DCV84X6_BUILD_SIM=ON`（默认 `OFF`）；
2. 遗漏了 `LD_PRELOAD`（未劫持 `libbmlib.so.0`）或遗漏了 `GGML_BACKEND_PATH`（未加载带 BMLIB 开关的仿真插件）。

**标准启动模板**：
```bash
LD_PRELOAD=./build-sim/sim/libcv84x6_sim_bmlib.so \
GGML_BACKEND_PATH=./build-sim/libggml-cv84x6.so \
CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_SIM_CUDA=auto \
  /path/to/llama-build-host/bin/llama-completion \
  -m <model.gguf> -ngl 99 -fa 1 -no-cnv -n 16 -p "Hello"
```

<a id="q104"></a>
### Q10.4：为什么 `CV84X6_SIM_EXEC_MODE=timing_only` 输出乱码、全零或固定 token？

**原因**：
这是**预期设计行为**。`timing_only` 模式会完整解码全部 BDC/GDMA/CDMA 硬件指令流并运行 9 引擎离散事件计时器（可在数秒内预测 35B/95B 模型的 Prefill/Decode 性能与峰值 ION），但会刻意跳过真实浮点算术计算。

**解决方案**：
- 测性能预测与指令计数器：用 `CV84X6_SIM_EXEC_MODE=timing_only`（搭配 `llama-bench`）；
- 验证真实文本输出、logits 精度、PPL 或脏显存投毒一致性：改用 `CV84X6_SIM_EXEC_MODE=full_cuda`（或 `full_cpu`）。

<a id="q105"></a>
### Q10.5：仿真器预测结果与真机 EVB 会有多大误差？能否替代真机验收？

**实测标定边界**（详见 [AGENTS.md §5.1](AGENTS.md)）：
- **高置信度覆盖**：纯拓扑图匹配、`fallback=0`、多核切核、脏显存投毒一致性、数值精度、峰值 ION（误差 `< 4.5%`）以及标准 LLM 大图性能预测（盲测集 Prefill MAPE `2.54%` / Decode MAPE `2.65%`）；
- **必须由真机 EVB 终验**：极小动态图或超高频发射路径受板端 ARM CPU 主机侧构图与邮箱开销影响，实硅耗时可能高于纯 NPU 计时模型；同时 20-bit `cmd_id_dep` 极限与驱动邮箱边界须在实机确认。正式写入 [MODELS.md](MODELS.md) 的数据一律以实体 EVB 实测为准。

---

## 11. 问题反馈与一键诊断信息采集模板

若上述方案仍未能解决您的问题，提交 Issue 前请在板端执行以下命令收集脱敏诊断信息（**请勿上传私网 IP、SSH 密码或访问令牌**）：

```bash
{
  echo "=== 1. Package & Binary ==="
  dpkg -s cv84x6-gguf-jit 2>/dev/null | grep -E '^(Package|Version|Status):' || true
  which llama-cli whisper-cli sd-cli 2>/dev/null || true
  ldd /opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so 2>/dev/null || true

  echo "=== 2. Environment ==="
  env | grep -E '^(GGML_|LLAMA_|CV84X6_)' | sort

  echo "=== 3. Hardware & Memory ==="
  free -h
  df -h /data/llama-data 2>/dev/null || true
  bm-smi 2>/dev/null || true

  echo "=== 4. Kernel Messages (tail) ==="
  dmesg | grep -iE 'bm|mbox|timeout|tpu|ion|oom|killed' | tail -n 30 || true
} > cv84x6_diag.txt 2>&1
```

同时附上：
1. 完整启动命令、模型来源与具体量化文件名（如 `Qwen3.5-4B-Q4_K_M.gguf`）；
2. 开启 `CV84X6_GGML_DEBUG=1 CV84X6_GGML_STATS=1` 后的完整报错日志；
3. 是否在 `CV84X6_POISON_ION_MIB=1024` 或 `-ngl 0`（纯 CPU）下可复现。
