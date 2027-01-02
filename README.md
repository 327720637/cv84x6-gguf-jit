# cv84x6-gguf-jit

## ⚠️ 本项目为99% AI自维护，仅能对CI测试覆盖到的内容负责，如需要长期部署使用，请进行充分的测试以确保业务稳定！

CV84X6（BM1684X2）原生硬件描述符 JIT 推理引擎与 **零侵入外置 GGML 动态后端插件（`libggml-cv84x6.so`）**，统一支持上游 **`llama.cpp`**、**`whisper.cpp`**、**`stable-diffusion.cpp`**、**`0xShug0/audio.cpp`**、**`OpenBMB/llama.cpp-omni`** 与 **`onnxruntime-ggml`**，已在真机实测通过 **73 款开源社区模型**（覆盖 LLM / MoE / VLM / 文档 OCR / 语音 S2S / 全双工 Omni / Embedding / Rerank / 离线与 320ms 流式 ASR / TTS / Diffusion 编辑与音视频生成 / ONNX）。

**核心定位**：不依赖 `tpu-mlir`、不依赖 `libbmrt.so`、不修改内核驱动与 TPU协处理器固件、**0 行修改三大上游 GGML 前端源码**（并兼容 GGML Backend API v2/v3/v4），在板端直接读取开源社区原生 `.gguf`（及多模态 `mmproj.gguf`、Whisper 语音模型、Diffusion 权重与 ONNX 模型），现场 JIT 生成 `1/2/4` 核 TIU/GDMA/CDMA 硬件指令流，通过 `libbmlib` 直驱 `sg_api_multi_fullnet` 运行。

> 文档导航：
> - **常见报错、排障指南与使用问答（安装 / 驱动 / ION / 多芯 / 精度 / 调优 / 仿真器）** → [FAQ.md](FAQ.md)
> - **非系统依赖全景清单（`libbmlib` 25 符号 / 固件协议 / TPU 硬件指令集）** → [docs/dependencies.md](docs/dependencies.md)
> - **演进路线图与 P0/P1/P2/P3 模型生态适配清单** → [TODO.md](TODO.md)
> - **已测社区模型源链接、单路 / 1–8 路并发性能与精度汇总** → [MODELS.md](MODELS.md)
> - **给 Code Agent 的架构导览、硬件红线、构建测试与经验沉淀契约** → [AGENTS.md](AGENTS.md)
> - **面向 Code Agent 的算子适配 / 性能优化 / 多前端对接实战经验库** → [skills/README.md](skills/README.md)
> - **深度跨架构性能分析与带宽边界审计** → [docs/cross-architecture-performance.md](docs/cross-architecture-performance.md) · [docs/lossless-performance.md](docs/lossless-performance.md)

---

## 核心特性

- **零改动对接多代上游 GGML 前端**：通过原生 `GGML_BACKEND_PATH` 动态加载 GGML Backend API v2/v3/v4 外置插件 `libggml-cv84x6.so`，直接运行零改动上游 `llama-*`（LLM/VLM/Embedding/Rerank）、`whisper-*`（语音识别）、`sd-*`（文生图与音视频联合生成 Diffusion/DiT）、`0xShug0/audio.cpp`（TTS/ASR/音乐）、`OpenBMB/llama.cpp-omni`（`MiniCPM-o 5.5` 单芯 64GB 实硅 `1Hz` 实时全双工 `<|listen|> ~557–627 ms` / `<|speak|> ~652–767 ms` 全程 `< 880 ms`，提供独立零冲突 `cv84x6-gguf-jit-omni` `.deb` 附加包）及 `onnxruntime-ggml`（ONNX Runtime GGML EP）。
- **纯拓扑通用图融合（零模型名硬编码）**：按 GGML DAG 拓扑自动识别 Dense / Hybrid 3D&4D GDN+FA / 3:1 SWA+NoPE 4-Norm / Sparse MoE / Qwen4（HC + QSA + 0-ION Host PLE）/ Linear-HC + GDP + Latent MoE（`MXFP4`）/ Loop Transformer（`NVFP4`）/ 2D&3D ViT & 流式 F16 KV-Cache 音频编码器 / 流式 DiT+Conformer+HiFT 声码器 / 跨步 per-token AdaLN & 直连 3×3 Conv2D / 音频分块 Conv2D & TDNN 声纹编码器 / Embedding & Rerank 池化图，稳定 `fallback=0`。
- **双芯硬件 C2C AllReduce 与异步流水协同**：支持 SoC + PCIe EP 及多 PCIe EP 双芯 `TP=2` / `PP=2`；`TP=2` 具备硬件 CDMA C2C BF16 AllReduce + 单发射整图融合（实测 `Qwen3.5-4B 61.21 t/s`、`Qwen3.8-27B 11.26 t/s (1.86×)`、`Muse-Glimmer-1.5-30B 13.30 t/s (1.86×)`、`Qwen3.6-35B-A3B` `tg128 64.84 t/s / pp2048 2,116 t/s`、`Qwen4-35B-A3B` `tg128 43.50 t/s / pp2048 1,261 t/s`，`ar_pct=0.0%`）；`PP=2` 具备常驻双线程异步乒乓流水线与原生 HC+QSA+PLE 4-stream 支持（实测 `Qwen3.6` `pp8192 2,272.5 t/s` / `SPLIT=19,21` **`2,349.5 t/s`**、`Qwen4` `pp4096 1,214.5 t/s` / `SPLIT=18,22` **`1,244.7 t/s`**、`Qwen3-0.6B` `pp2048 10,306.9 t/s (2.28×)`），无 C2C 拓扑下无感回退 `DeviceLink`（`FORCE_HOST_XFER=1` 衰减 `<0.7%`）。
- **零二次量化直通与 TPU+VPP 双堆协同**：自定义 CV84X6 ION 权重缓冲区支持 `Q4_0` / `Q4_1` / `Q4_K` / `Q5_0` / `Q5_1` / `Q5_K` / `Q6_K` / `Q8_0` / `Q3_K` / `IQ3_S` / `IQ4_NL` / `IQ4_XS` / `MXFP4` / `NVFP4` / `BF16` / `F16` 原生无损重排与 `TPU + VPP` 双 ION 堆无缝扩展（64GB 单芯实测 95B `NemoChonk-Nano-95B-A7B` `pp512 592.8 t/s / tg128 17.78 t/s`），全栈通过 `CV84X6_POISON_ION_MIB=1024` 脏显存投毒逐位一致校验。
- **高并发连续合批与极速 MoE**：支持 `B=1..8` 跨架构 Continuous Batching（16 无冲突 KV Tag、小批量转置 64-Lane `sMM2`、Unified KV 零串扰），Sparse MoE 具备片上迭代 Top-K + 硬件 `GDMA_gather` 1-Launch 解码与静态命令复用。
- **`1/2/4-Core` 运行时物理绑核共存**：同一份 `.gguf` 免离线重编，启动时设置 `CV84X6_CORE_LIST`（如 `3`、`0,1`、`2,3`）即可现场切核并隔离硬件 `MsgSync`，与传统 BModel 同板满载零干扰共存。
- **极简运行依赖**：`libggml-cv84x6.so` 仅直接链接 `libggml-base.so.1`、`libbmlib.so.0` 与系统标准库（0 `libbmrt.so`、0 `tpu-mlir`、0 `libgomp.so`）。

---

## 快速上手：下载安装 `.deb` → 跑通 2B–4B 模型

> **前置环境**：CV84X6 开发板（Ubuntu 22.04 `arm64`，已预装 `sophon-soc-libsophon`），可用 NPU ION `>= 4 GiB`（以 4B 模型 `Qwen3.5-4B-Q4_K_M` 为例，静态占用约 `3.6 GiB` ION，16GB / 32GB / 64GB 机型均可直接运行）。

### 第 1 步：下载并校验单一整合 `.deb` 包

从 **[GitHub Releases](https://github.com/zfsopv/cv84x6-gguf-jit/releases)** 获取最新版本号（以下以当前正式版 `v1.4.2` 为例，升级新版只需替换 `VER`）：

```bash
VER=1.4.2
BASE_URL="https://github.com/zfsopv/cv84x6-gguf-jit/releases/download/v${VER}"

curl -fL -C - -O "${BASE_URL}/cv84x6-gguf-jit_${VER}_arm64.deb"
curl -fL -O "${BASE_URL}/SHA256SUMS"
sha256sum -c SHA256SUMS
```

### 第 2 步：安装 `.deb` 并确认识别 CV84X6 NPU

单包已完整内置零改动上游 `llama.cpp`、`whisper.cpp`、`stable-diffusion.cpp`（锁定版本见 [`packaging/upstream.env`](packaging/upstream.env)）及双 ABI（GGML Backend API v3/v4）`libggml-cv84x6.so` 插件：

```bash
# 一条命令安装（自动处理依赖、互斥检查及旧双包平滑替换）
sudo apt-get install -y "./cv84x6-gguf-jit_${VER}_arm64.deb"

# 生效全局环境变量（或重新打开登录终端）
source /etc/profile

# 零手动环境变量验证识别 CV84X6 4 核 NPU（输出应包含 CV84X6:0）
llama-cli --list-devices
```

### 第 3 步：下载一个 2B–4B 模型权重（以 `Qwen3.5-4B-Q4_K_M` 为例，`2.55 GiB`）

默认模型缓存目录为 `/data/llama-data`（也可改为任意剩余空间充足的目录；如需更轻量的 2B 模型如 `MiniCPM5-2B`、`Gemma-4-E2B` 等，完整源链接见 [MODELS.md](MODELS.md)）：

```bash
mkdir -p /data/llama-data

# 国内推荐：ModelScope 直链下载（支持断点续传）
curl -fL -C - -o /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
  "https://www.modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF/resolve/master/Qwen3.5-4B-Q4_K_M.gguf"

# 海外网络也可使用 Hugging Face 直链（或直接通过 llama-cli -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M 自动拉取）：
# curl -fL -C - -o /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
#   "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
```

### 第 4 步：跑通模型（对话 / 测速 / OpenAI 服务任选其一）

```bash
# 方式 A：命令行单轮快速对话验证（实测生成速率约 ~35 tokens/s）
llama-cli -m /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 4096 -n 128 --single-turn -p "用三句话介绍一下你自己"

# 方式 B：一键基准测速（参考实测值：pp512 ~2,285 t/s，tg128 ~35 t/s）
llama-bench -m /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -p 512 -n 128

# 方式 C：启动 OpenAI 兼容 HTTP 服务（浏览器打开 http://<板卡IP>:18080 即可使用内置 Web 对话页）
llama-server -m /data/llama-data/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 8192 --host 0.0.0.0 --port 18080
```

若使用**方式 C** 启动了服务，可在另一终端通过标准 OpenAI 接口验证：

```bash
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"你好，用一句话介绍 CV84X6"}],"max_tokens":128}'
```

> **如何确认已跑在 NPU 上**：启动日志中出现 `loaded CV84X6 backend` 与 `offloaded 33/33 layers to GPU`（全部权重已卸载至 CV84X6 NPU），且生成速率达到 `~35 t/s` 即表明 4 核 NPU 正常运行。同包内置的语音与文生图工具亦可零配置直接运行：`whisper-cli -m ggml-large-v3-turbo-q5_0.bin -f sample.wav`、`sd-cli -m model.gguf -p "a photo of a mountain lake at sunrise" -o out.png`。

> **包管理与卸载说明**：
> - **版本演进**：首个历史发行版 `v1.0.0` 采用双 `.deb` 模式（`cv84x6-llama-cpp` + `libggml-cv84x6`）；自 `v1.1.0+` 起统一为上述单一整合包 `cv84x6-gguf-jit_<VERSION>_arm64.deb`。已装 `v1.0.0` 双包的设备直接 `apt-get install ./cv84x6-gguf-jit_*.deb` 即可自动平滑替换并保留 `/data/llama-data` 下的已有模型。
> - **隔离安装路径**：所有文件独立安装在 `/opt/sophon/cv84x6-gguf-jit`（`bin/` 下提供 16 个带前缀的 `llama-*` / `whisper-*` / `sd-*` 路由包装器，自动为每个套件切换对应 ABI v3/v4 插件；真实二进制与私有共享库隔离在 `libexec/{llama,whisper,sd}/{bin,lib}`，私有 `$ORIGIN` `RUNPATH`，不写入 `/usr/bin`、`/usr/lib` 或 `/etc/ld.so.conf.d/`）。
> - **自动全局配置**：安装后自动通过 `/etc/profile.d/cv84x6-gguf-jit.sh` 与 `/etc/environment.d/90-cv84x6-gguf-jit.conf` 配置 `PATH`、默认 `GGML_BACKEND_PATH=/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so` 与 **`LLAMA_CACHE=/data/llama-data`**。
> - **冲突保护与保数据卸载**：通过 APT `Conflicts`/`Breaks`（覆盖三大生态 25 个关联包）与 `preinst` 自动拦截系统中可能命令重合的其他包或同名 `llama-*` / `whisper-*` / `sd-*` 文件；卸载命令 `sudo apt-get purge -y cv84x6-gguf-jit` 会彻底清理安装目录与全局配置，同时**安全保留 `/data/llama-data` 中用户已下载的模型文件**。

### 可选独立附加包：安装 `cv84x6-gguf-jit-omni` 运行 `MiniCPM-o 5.5` 全双工

自 **`v1.4.1`** 起，Release 同步提供独立的 **`cv84x6-gguf-jit-omni_${VER}_arm64.deb`** 附加包，内置 `OpenBMB/llama.cpp-omni`（`7908efa4` + 多切片越界读修复与默认 `OMNI_O5_WARMUP_SPEECH=1` 首帧语音预热补丁）的 `llama-omni-server` / `llama-omni-cli` 以及配套 ABI 的 `libggml-cv84x6.so`。该包完全隔离安装于 `/opt/sophon/cv84x6-gguf-jit-omni/`，**与主包 `0` 文件重叠，可单独安装也可与主包并存互不干扰**：

```bash
VER=1.4.2
BASE_URL="https://github.com/zfsopv/cv84x6-gguf-jit/releases/download/v${VER}"

# 1. 下载校验并安装独立 omni 附加包（不覆盖主包全局 GGML_BACKEND_PATH）
curl -fL -C - -O "${BASE_URL}/cv84x6-gguf-jit-omni_${VER}_arm64.deb"
curl -fL -O "${BASE_URL}/SHA256SUMS.omni"
sha256sum -c SHA256SUMS.omni
sudo apt-get install -y "./cv84x6-gguf-jit-omni_${VER}_arm64.deb"
source /etc/profile

# 2. 零手动环境变量探活（包装脚本自动路由至 omni 配套插件并默认 OMNI_T2W_DEVICE=gpu:0 与 OMNI_O5_WARMUP_SPEECH=1）
llama-omni-server --list-devices

# 3. 单独卸载 omni 附加包（不影响主包与模型数据）
# sudo apt-get purge -y cv84x6-gguf-jit-omni
```

> 64GB 单芯 CV84X6 EVB 从 Hugging Face 下载官方公开 [`openbmb/MiniCPM-o-5_5-gguf`](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) 全套 10 文件（`23.83 GiB`，需可用 ION `>= 26.5 GiB`）后，即可直接运行 `llama-omni-server` 实现单芯 1Hz 实时全双工（详参 [MODELS.md §3.13](MODELS.md#model-minicpm-o-55)）。

---

## 从源码构建

### 1. 构建上游 `llama.cpp v1.3.0`（EVB aarch64，0 行源码改动）

> CV84X6 5.10 内核 `/proc/cpuinfo` 的 `Features` 字段为空，需显式开启 `ARMv8.2-A + FP16 + DotProd`。

```bash
cmake -S /path/to/llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod
cmake --build build-llama -j8
```

### 2. 构建外置插件 `libggml-cv84x6.so` 与单测（EVB aarch64）

```bash
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_ENABLE_BMLIB=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/build-llama
cmake --build build-evb -j8
ctest --test-dir build-evb --output-on-failure
```

### 3. 宿主机开发与回归测试（x86_64，无板卡可跑全部 34 组单测）

```bash
# Release (-Werror)
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-host -j"$(nproc)"
ctest --test-dir build-host --output-on-failure

# Debug ASan + UBSan + LSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCV84X6_ENABLE_SANITIZERS=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host
cmake --build build-asan -j"$(nproc)"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure
```

---

## 使用说明

若通过上文 Release `.deb` 包安装，重新登录（或 `source /etc/profile`）后 `PATH`、`GGML_BACKEND_PATH` 与 `LLAMA_CACHE=/data/llama-data` 均已自动配置，可直接执行 `llama-*` / `whisper-*` / `sd-*` 命令（包装器自动为各套件切换对应 ABI v3/v4 插件）。若从源码自行构建，请先指定插件路径：

```bash
export GGML_BACKEND_PATH=/path/to/build-evb/libggml-cv84x6.so
```

### 1. OpenAI 兼容高并发推理服务（推荐生产用法）

```bash
# Dense / MoE 通用高并发连续合批服务（支持 1-8 路并发与全栈 NEON BF16 后端采样）
./build-llama/bin/llama-server \
  -m Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 16384 -np 8 -cb --backend-sampling \
  --host 0.0.0.0 --port 18080

# 35B MoE 模型（Qwen3.6-35B-A3B / MiniCPM-V-4.7-35B-A3B / Qwen4-35B-A3B 双分片传 00001 即可）
./build-llama/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_S.gguf \
  -ngl 99 -fa on -c 10240 -np 8 -cb --backend-sampling \
  --host 0.0.0.0 --port 18080
```

### 2. 多模态图文问答、语音转写与声纹编码（4 核原生融合）

```bash
# 图文问答（ViT 4 核原生融合）
./build-llama/bin/llama-mtmd-cli \
  -m Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj Qwen3.5-4B-mmproj-BF16.gguf \
  -ngl 99 --image test.png -p "请描述图片中的主要内容"

# 语音识别（Qwen3-ASR-1.7B，编码器 4 核融合加速 123×–138×）
./build-llama/bin/llama-mtmd-cli \
  -m Qwen3-ASR-1.7B-Q8_0.gguf \
  --mmproj mmproj-Qwen3-ASR-1.7B-Q8_0.gguf \
  -ngl 99 --audio sample.wav -p ""

# FunASR CAM++ 中文声纹权重转换为 llama.cpp 原生 chatterbox_spkenc GGUF（1-Launch 加速 7.1×–50.4×）
python3 tools/convert_campplus_to_gguf.py \
  --input campplus_cn_common.bin --output campplus_cn_common-F16.gguf --outtype f16
```

### 3. Embedding 与 Reranking 服务（4 核原生零回退）

```bash
# 文本向量（推荐加 -kvu 启用 Unified KV；0.6B/4B/8B 均原生零回退，0.6B B=8 达 248.4 vec/s、4B 达 39.88 vec/s、8B 达 22.87 vec/s）
./build-llama/bin/llama-server \
  -m Qwen3-Embedding-4B-Q8_0.gguf \
  -ngl 99 -fa on --embeddings --pooling last -c 4096 -b 4096 -ub 2048 -np 8 -kvu --port 18080

# 语义重排（支持因果 Qwen3-Reranker 与双向 Cross-Encoder BGE-Reranker-v2-M3）
./build-llama/bin/llama-server \
  -m bge-reranker-v2-m3-Q8_0.gguf \
  -ngl 99 -fa on --embeddings --reranking --pooling rank -c 8192 -b 8192 -ub 4096 -np 8 --port 18080

# 多模态全能向量（WeMM-Embedding-Omni-0.9B）
./build-llama/bin/llama-server \
  -m language-Q8_0.gguf --mmproj mmproj.gguf \
  -ngl 99 --embeddings --port 18080
```

### 4. 性能基准测试与困惑度校验

```bash
# 单流 Prefill / Decode 基准
./build-llama/bin/llama-bench -m Qwen3.6-35B-A3B-UD-Q4_K_S.gguf \
  -ngl 99 -fa 1 -b 2048 -ub 512 -p 512,2048,4096,8192 -n 128

# 1–8 路并发合批吞吐基准（1K 上下文 + 128 输出）
./build-llama/bin/llama-batched-bench -m Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -fa on -b 2048 -ub 512 -c 9728 -npp 1024 -ntg 128 -npl 1,2,3,4,5,6,7,8

# 困惑度验证（原生兼容默认 n_seq=4 多流 Prefill）
./build-llama/bin/llama-perplexity -m Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -f tools/eval/ppl_corpus.txt
```

### 5. 无 EVB 全链路仿真器（支持 CUDA 加速与性能预测）

无 CV84X6 EVB 硬件时，可启用可选目标 `-DCV84X6_BUILD_SIM=ON` 构建 Drop-in 虚拟 `libbmlib.so.0`（`sim/libcv84x6_sim_bmlib.so`，默认 `OFF` 对生产 `libggml-cv84x6.so` 零影响），通过 `LD_PRELOAD` 直接运行零改动 `llama-cli` / `llama-bench` / `llama-completion`，完整仿真 **单芯（`single_soc` / `single_ep`）、双芯（`dual_c2c` / `dual_pcie`）、四芯 PCIe Switch（`quad_pcie_sw`）与四芯 PCIe 级联（`quad_pcie_cascade`）** 的全链路执行结果与 9 引擎微架构性能预测（标定集 Decode MAPE `1.84%` / Prefill MAPE `2.65%`；7 模型盲测核心集 Prefill MAPE `2.54%` / Decode MAPE `2.65%`）：

```bash
# 1. 宿主机编译仿真器（自动探测 Clang nvptx64 / libcuda.so.1 启用 CUDA 加速，无 GPU 自动回退多线程 CPU）
cmake -S . -B build-sim -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_BUILD_GGML_BACKEND=ON -DCV84X6_BUILD_SIM=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-host
cmake --build build-sim -j"$(nproc)"

# 2. 无 EVB 端到端功能仿真（支持 vram_resident 与 pinned_host_tile_streaming 双显存模式）
LD_PRELOAD=./build-sim/sim/libcv84x6_sim_bmlib.so \
GGML_BACKEND_PATH=./build-sim/libggml-cv84x6.so \
CV84X6_SIM_TOPO=quad_pcie_sw CV84X6_MULTI_MODE=tp CV84X6_SIM_CUDA=auto \
  /path/to/llama-build-host/bin/llama-completion -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -no-cnv -n 16 -p "Hello"

# 3. 多流与多 chunk 打包仿真校验（提前拦截非统一 KV k_cache->ne[2] > 1 跨流偏移）
LD_PRELOAD=./build-sim/sim/libcv84x6_sim_bmlib.so \
GGML_BACKEND_PATH=./build-sim/libggml-cv84x6.so \
CV84X6_SIM_CUDA=auto \
  /path/to/llama-build-host/bin/llama-batched-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -npp 128 -ntg 16 -npl 1,4
LD_PRELOAD=./build-sim/sim/libcv84x6_sim_bmlib.so \
GGML_BACKEND_PATH=./build-sim/libggml-cv84x6.so \
CV84X6_SIM_CUDA=auto \
  /path/to/llama-build-host/bin/llama-perplexity -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -c 128 --chunks 2 -f tools/eval/ppl_corpus.txt

# 4. 秒级性能预测（timing_only：完整解码硬件指令流并运行 9 引擎离散事件计时）
LD_PRELOAD=./build-sim/sim/libcv84x6_sim_bmlib.so \
GGML_BACKEND_PATH=./build-sim/libggml-cv84x6.so \
CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_SIM_EXEC_MODE=timing_only \
  /path/to/llama-build-host/bin/llama-bench -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 1

# 5. 一键无 EVB 全模式自测套件（6 拓扑 + CUDA 对齐 + 1/2/4 芯投毒一致 + <5% 标定回归）
bash tools/run_sim_selftest.sh --build-dir ./build-sim --llama-bin /path/to/llama-build-host/bin --model-dir /path/to/gguf_models
```

> **仿真与实硅边界提示**：仿真器在功能、`fallback=0`、精度、投毒一致性、峰值 ION（实测误差 `< 4.5%`）及 NPU 主导的静态大图（误差 `±12%`）上高度可信；`timing_only` 仅建模 NPU 9 引擎周期、不含 EVB 端 ARM Cortex-A53 主机侧动态构图/邮箱提交/大词表后处理开销（小解码器或高频动态图实硅可能慢 `1.6×–4.7×`），正式性能标定须以实体 EVB 实测为准（详见 [AGENTS.md §5.1](AGENTS.md)）。

### 6. 常用运行时环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `GGML_BACKEND_PATH` | `.deb` 安装后默认 `/opt/sophon/cv84x6-gguf-jit/libexec/llama/lib/libggml-cv84x6.so` | 指向 `libggml-cv84x6.so` 的绝对路径（`.deb` 下 `sd-*` 包装器自动路由至 `libexec/sd/lib/libggml-cv84x6.so`；用户显式指定外部测试 `.so` 时原样透传） |
| `LLAMA_CACHE` | `.deb` 安装后默认 `/data/llama-data` | `llama.cpp` 使用 `-hf` / `-mu` 自动拉取 GGUF 模型的默认本地缓存目录 |
| `CV84X6_CORE_LIST` | 未设（4 核 `0,1,2,3`） | 运行时指定物理绑核与核宽，如 `3`（1 核）、`0,1` / `2,3`（2 核）、`0,1,2,3`（4 核）；非法配置强报错不静默回退 CPU |
| `CV84X6_MULTI_MODE` | `none`（默认关闭） | 多卡协同模式：`tp`（张量并行，支持硬件 C2C 单发射融合）、`pp`（异步双缓冲流水线微批并行，原生支持标准 LLM/MoE 与 HC+QSA+PLE），用于双芯/多芯推理 |
| `CV84X6_PP_SPLIT` | 自动加权切分 | `PP=2` 自定义各阶段层数分配（如 `19,21` 或 `18:22`），用于微调 SoC + PCIe EP 异构芯片或含 `lm_head` 的末阶段负载均衡 |
| `CV84X6_C2C_ALLREDUCE` | `auto` | 双芯 `TP=2` 硬件 CDMA C2C AllReduce 开关：`auto`（检测到 C2C 拓扑自动启用，否则无感回退 `DeviceLink`）、`1`（强制开启）、`0`（强制走 Host/DirectMmap 对照） |
| `CV84X6_POISON_ION_MIB` | `0`（关闭） | 开发/验收期脏显存投毒自检（如设 `1024` 在分配 ION 前写入 NaN 载荷验证零未初始化读取）；生产基准测试保持关闭 |
| `CV84X6_GDN_FP32_STATE` | `0`（BF16 持久态） | 设为 `1` 将 GDN 持久 DDR 状态强制切回 FP32（用于精度对照排查） |
| `CV84X6_MOE_HOST_ROUTE` | `0`（1-Launch 片上路由） | 设为 `1` 回退 Host 侧 MoE 路由（用于消融与调试） |
| `CV84X6_LOOKUP_WARM_MIB` | `0`（按需查表） | 预热 Host 侧大嵌入表（如 Qwen4 PLE）的页缓存上限（MiB） |

---

## 目录结构速览

```text
include/cv84x6/   公共头文件（ISA、GGUF、运行时、通用/MoE/MTP/Qwen4/ViT/语音/扩散 JIT、GGML 后端接口）
src/              纯 C++17 核心实现与模块化后端目录（src/backend/）
sim/              可选无 EVB 全链路仿真器（Drop-in libcv84x6_sim_bmlib.so：6 拓扑、CUDA 加速核、9 引擎离散事件计时与实硅标定档位 sim/hw_profile.hpp）
tests/            34 组宿主机/板端 CTest 回归测试（含 G2 离线 ISA 静态审计、G3 开源软件 ISA 仿真器、C2C AllReduce 双/四 Rank 仿真、HC PP=2/4 切分仿真、Q5_0/Q5_1/NVFP4/MXFP4、流式 Conformer/ShortConv 与 50-op 奇偶校验）
tools/            独立 CLI、G4 合成 GGUF E2E CI、上游 6 套插件测试、G6 合规门禁、G7 实硅 Fuzz/终审、无 EVB 仿真自测（run_sim_selftest.sh / run_sim_ci.sh）与评测工具
docs/             Release 测试与无实机 CI 流程手册（docs/release-testing.md）及深度性能消融/审计报告
.github/workflows GitHub Actions 无实机 CI（ci.yml）与发版门禁/ARM64 QEMU 单一 .deb 打包流水线（release-gate.yml）
VERSION           唯一版本源（SemVer，当前 1.4.2）
packaging/        上游锁定清单（upstream.env）、自动探测（check_upstream_releases.sh）、单一 arm64 .deb 打包（build_debs.sh）、25 符号洁净 CI stub（ci_bmlib_stub/）与 QEMU 验收（test_debs_qemu.sh）
AGENTS.md         给 Code Agent 的仓库开发提示词、工程红线、经验沉淀契约与发版规范
TODO.md           P0/P1/P2/P3 多前端与全类别模型生态适配路线图
skills/           面向 Code Agent 的代码编写规范、算子适配、性能优化与多 GGML 前端对接实战经验库（随 PR 持续自动沉淀）
MODELS.md         已测开源社区模型源链接、性能（单路 + 1-8 路并发）与精度总表
FAQ.md            常见报错、排障指南与使用问答（安装 / 驱动 / ION / 多芯 / 精度 / 调优 / 仿真器）
LICENSE / NOTICE  Apache-2.0 开源协议与第三方许可声明
```

---

## 开源协议

本项目基于 **[Apache License 2.0](LICENSE)** 开源（Copyright 2026 zetao.zhang `<zetao.zhang@sophgo.com>`）。第三方组件许可声明见 [NOTICE](NOTICE)（含内嵌 `stb_image.h` MIT / Public Domain 声明与树外对接 `ggml-org/llama.cpp` MIT 说明）。
