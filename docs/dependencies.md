# `cv84x6-gguf-jit` 非系统依赖全景清单

本文档梳理 `zfsopv/cv84x6-gguf-jit` 在除去 `glibc` / `libstdc++` / `libm` / `libpthread` / `libgcc_s` 等常规 Linux 系统基础库之外的**全部外部与自研底层依赖**，重点明确本项目依赖了哪些**算能（Sophgo）自有软件、固件协议与 CV84X6 芯片硬件指令集**，以及与开源生态的清晰边界。

> 所有条目均直接核对自仓库源码（`CMakeLists.txt`、`src/runtime.cpp`、`include/cv84x6/{types,isa,runtime}.hpp`、`src/isa.cpp`、`packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt`、`packaging/build_debs.sh`、`packaging/upstream.env`），并由 CI 合规门禁 `tools/ci_compliance_check.sh` 持续强制校验。

---

## 一、依赖分层总览

| 依赖层级 | 归属 | 核心依赖项 | 耦合程度与可替换性 |
|---|---|---|---|
| **1. 动态库（`.so`）** | 算能自有 | 仅 1 个：**`libbmlib.so.0`**（来自 `sophon-soc-libsophon`） | 强依赖；唯一直接链接的算能运行库，完全隔离在 `src/runtime.cpp` |
| **2. `libbmlib` 符号面** | 算能自有 | 精确 **24 个无版本 C 符号**（见第三节） | 强约束；由 `allowed_bmlib_symbols.txt` 与 G6 CI 锁死，不可隐式扩张 |
| **3. TPU协处理器固件与协议** | 算能自有 | `libfirmware_core.so` 内的 **`sg_api_multi_fullnet`** 入口及线协议、256B Tag 对齐、`MsgSync` 分区 | 强依赖；零固件魔改，直接复用原厂 SophonSDK 2.4 驻留固件 |
| **4. TPU 硬件指令集** | CV84X6 芯片硬件 | 实际发射 **11 类描述符**（3 类 GDMA + 8 类 BDC/TIU）及 45-bit Tag / 4 MiB LMEM 微架构 | 核心绑定；由 `src/isa.cpp` 与 `src/jit_*.cpp` 纯 C++17 现场生成 |
| **5. 开源前端与运行时** | 开源社区 | `libggml-base.so.1`（GGML Backend API v3/v4）、零改动三大上游前端、`libssl3`、`stb_image.h` | 松耦合外置插件接口，上游 0 行源码改动 |

---

## 二、动态库（`.so`）与软件包依赖（不含系统基础库）

| 依赖对象 | 归属 | 所在位置 / 来源包 | 谁依赖它 | 依赖它做什么 |
|---|---|---|---|---|
| **`libbmlib.so.0`** | **算能自有** | `/opt/sophon/libsophon-current/lib/libbmlib.so.0`（板端 `sophon-soc-libsophon`） | `libggml-cv84x6.so`、`cv84x6_runtime` 及板端工具 | **唯一直接链接的算能运行库**：负责打开 TPU 设备、64 位 ION 显存分配/映射/DMA 缓存一致性、物理绑核、挂载固件模块并向多核发射 `sg_api_multi_fullnet` 任务 |
| **`libfirmware_core.so`** | **算能自有（TPU协处理器固件）** | `/opt/sophon/libsophon-current/lib/tpu_module/libfirmware_core.so`（非 ARM64 ELF `NEEDED`，由运行时通过 `libbmlib` 按 key 挂载） | `BareRuntime`（`src/runtime.cpp`） | 运行在芯片 TPU协处理器侧的原厂固件模块，提供 `sg_api_multi_fullnet` 入口以解析多核 BDC/GDMA 指令流地址、配置硬件 Tag 基址并驱核执行 |
| **`libggml-base.so.1`** | 开源（GGML） | 随零改动上游前端构建并隔离部署于 `/opt/sophon/cv84x6-gguf-jit/libexec/{llama,whisper,sd}/lib/` | `libggml-cv84x6.so` | 提供 GGML 张量元数据、类型尺寸、图遍历及动态后端注册辅助函数（`libggml-cv84x6.so` 的 `NEEDED` 中唯一的开源非系统库） |
| **`libssl.so.3` / `libcrypto.so.3`** | 开源（OpenSSL 3.0） | Ubuntu 22.04 `libssl3` | 仅整合 `.deb` 中内置的上游 `llama-*` / `sd-*`（**插件本身不链接**） | 支持上游 `llama-cli -hf` / `-mu` 与 `sd-cli` 通过 HTTPS 自动拉取模型权重 |
| **上游前端私有 `.so`** | 开源（MIT） | `libggml.so`、`libggml-cpu.so`、`libllama.so`、`libllama-common.so`、`libmtmd.so`、`libwhisper.so`（均私有隔离，不写入 `/usr/lib`） | 仅整合 `.deb` 中内置的 16 个上游前端二进制 | 承载零改动上游 `llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp` 的词表、采样、HTTP 服务、多媒体前后处理与 CPU 回退能力 |

> **说明**：`packaging/ci_bmlib_stub/` 下的 24 符号桩仅用于公网无硬件 CI 交叉编译和 QEMU `dlopen` 符号检查，**严禁进入任何发布 `.deb`**（由构建脚本、QEMU 验收脚本和 G6 合规门禁三重阻断）。

---

## 三、算能 `libbmlib.so.0` 动态库符号清单（精确 24 个）

以下 24 个符号是本仓库全部 `libbmlib.so.0` 外部调用的**完整闭合集合**（全部集中封装于 `src/runtime.cpp`，与 `packaging/ci_bmlib_stub/allowed_bmlib_symbols.txt` 逐项一致）：

| 类别 | 符号名 | 调用位置 | 依赖它做什么 |
|---|---|---|---|
| **多设备发现与拓扑** | `bm_dev_getcount` | `src/runtime.cpp` | 枚举当前主机上全部可见 CV84X6 设备数量（支持单卡 SoC、SoC + PCIe EP 及多卡 PCIe EP 拓扑） |
| **多设备发现与拓扑** | `bm_get_misc_info` | `src/runtime.cpp` | 查询各设备运行模式（`pcie_soc_mode`：SoC vs PCIe EP）、PCI BDF 与 `mmap` 能力，避免对未选中卡加载固件 |
| **设备生命周期** | `bm_dev_request` | `src/runtime.cpp` | 打开指定 `dev_id`（默认 0）的 CV84X6 设备句柄 `bm_handle_t` |
| **设备生命周期** | `bm_dev_free` | `src/runtime.cpp` | 析构 `RuntimeDevice` 时释放设备句柄 |
| **64 位 ION 分配/释放** | `bm_malloc_device_byte_u64` | `src/runtime.cpp` | 按 4 KiB 对齐分配 64 位长度 ION 设备显存（突破 32 位 4 GiB 上限，支撑 64GB EVB 大权重与长上下文 KV Cache） |
| **64 位 ION 分配/释放** | `bm_free_device_u64` | `src/runtime.cpp` | `IonBuffer::release()` 中先同步排空在途 NPU 任务后再安全归还 ION 显存 |
| **64 位 ION 分配/释放** | `bm_mem_get_device_addr_u64` | `src/runtime.cpp` | 读取 ION 句柄对应的 64 位物理设备地址，用于填入 `TensorBinding::user_addr` 与 256B 对齐计算 |
| **64 位 ION 分配/释放** | `bm_mem_from_device` | `src/runtime.cpp` | 将 64 位 ION 大缓冲切分为 256 MiB 分片描述符，供 `bm_memset_device` 安全清零 >4 GiB 缓冲 |
| **ION 堆查询** | `bm_get_gmem_total_heap_num` | `src/runtime.cpp` | 查询设备全局显存堆数量（用于 GGML 后端上报可用显存与内存体检） |
| **ION 堆查询** | `bm_get_gmem_heap_stat_byte_by_id` | `src/runtime.cpp` | 查询 Heap 0（NPU ION 堆）总量与实时剩余字节数（`BareRuntime::query_ion_memory`） |
| **零拷贝 `mmap` 与 DMA 一致性** | `bm_mem_mmap_device_mem_u64` | `src/runtime.cpp` | 将 ION 物理显存做 Cached 映射至 ARM64 用户态虚拟地址，消除大张量反复拷贝 |
| **零拷贝 `mmap` 与 DMA 一致性** | `bm_mem_unmap_device_mem_u64` | `src/runtime.cpp` | 释放 ION 缓冲前解除用户态虚拟地址映射 |
| **零拷贝 `mmap` 与 DMA 一致性** | `bm_mem_flush_partial_device_mem_u64` | `src/runtime.cpp` | ARM CPU 写入 Cached `mmap` ION 后，按 64B 缓存行对齐刷回 DDR，确保 NPU GDMA 读到最新数据 |
| **零拷贝 `mmap` 与 DMA 一致性** | `bm_mem_invalidate_partial_device_mem_u64` | `src/runtime.cpp` | NPU 写完 DDR 后，按 64B 缓存行对齐失效 ARM CPU 缓存行，确保 Host 读到最新输出 |
| **显存搬运与清零** | `bm_memcpy_s2d_partial_offset_u64` | `src/runtime.cpp` | 非 `mmap` 路径下的 Host → Device 64 位偏移拷贝（`IonBuffer::upload`） |
| **显存搬运与清零** | `bm_memcpy_d2s_partial_offset_u64` | `src/runtime.cpp` | 非 `mmap` 路径下的 Device → Host 64 位偏移拷贝（`IonBuffer::download`） |
| **显存搬运与清零** | `bm_memcpy_d2d_byte_u64` | `src/runtime.cpp` | ① Device ↔ Device 显存拷贝（`IonBuffer::copy_from`）；② 初始化阶段执行 64B 安全预热以激活固件 key-table |
| **显存搬运与清零** | `bm_memset_device` | `src/runtime.cpp` | 大块 ION（>64 MiB 或未 `mmap`）设备侧硬件清零（按 256 MiB 分片防 32 位溢出） |
| **核亲和与同步** | `bm_set_core_affinity` | `src/runtime.cpp` | 将当前句柄绑定到 `CV84X6_CORE_LIST` 指定的物理连续核区间 `[core_start, core_start + num_cores)`（支持 1/2/4 核，保障多进程同板隔离共存） |
| **核亲和与同步** | `bm_thread_sync_from_core` | `src/runtime.cpp` | 等待本线程在 `core_start` 上提交的在途核任务全部完成（替代全局同步，支撑水位节流、真实 `synchronize()` 与释放前排空） |
| **TPU协处理器固件与多核发射** | `tpu_kernel_load_module_file_key` | `src/runtime.cpp` | 以 19 字节 key `"libfirmware_core.so"` 安全获取原厂驻留固件模块句柄（避免破坏同板其他进程） |
| **TPU协处理器固件与多核发射** | `tpu_kernel_free_module` | `src/runtime.cpp` | 析构时仅释放用户态模块引用计数（**严禁调用 `unload`**，保证原厂固件常驻 TPU协处理器） |
| **TPU协处理器固件与多核发射** | `tpu_kernel_get_function` | `src/runtime.cpp` | 解析固件导出函数 **`"sg_api_multi_fullnet"`** 的函数 ID（`func_id_`） |
| **TPU协处理器固件与多核发射** | `tpu_kernel_launch_from_multi_cores` | `src/runtime.cpp` | 将序列化好的多核指令流参数载荷提交至 `[core_start, core_start + num_cores)` 并发启动硬件执行（`group_num=1, block_num=num_cores`） |

---

## 四、算能 TPU协处理器固件、内核驱动与运行时协议契约

除上述 `.so` 与 C 符号外，本项目还隐式依赖以下 **7 项算能软件栈与固件的二进制/行为契约**（全部兼容原厂 SophonSDK 2.4，不要求任何内核或固件魔改）：

| 协议 / 契约项 | 所属组件 | 源码位置 | 依赖它做什么与关键约束 |
|---|---|---|---|
| **唯一固件入口 `sg_api_multi_fullnet`** | TPU协处理器固件（`libfirmware_core.so`） | `src/runtime.cpp:362`、`include/cv84x6/runtime.hpp` | 本项目驱动 TPU 的**唯一固件 RPC 函数**；TPU协处理器收到后为每个参与核配置硬件地址 Tag 表并向各核 BDC/GDMA FIFO 下发指令流地址 |
| **`sg_api_multi_fullnet` 线协议与 8192B 上限** | TPU协处理器固件 msgfifo | `include/cv84x6/runtime.hpp:18,63-136` | 按核拼接 `inputs[]` / `outputs[]`（每项 20B：`user_addr(u64) + compiled_addr(u64) + bytes(u32)`）、`bdc_cmd_addrs`/`gdma_cmd_addrs`、`cmd_groups[]`、`coeff/neuron/io_start_addr` 及 2 个置零 CDMA 字段；单次多核调用总载荷严格 `<= 8192 B` |
| **Tag 基址 256 字节硬对齐** | TPU协处理器 `sg_api_multi_fullnet` 地址映射 | `src/backend/hc/sparse_attention.cpp:186`、`src/backend/sd_transformer.cpp` 等 | 传给 `TensorBinding::user_addr` 的每个 ION 物理基址必须满足 `(user_addr & 255) == 0`，否则实硅触发 `mbox job timeout`；非对齐子张量须向下对齐基址并将 `off & 255` 折入描述符偏移 |
| **安全 d2d 预热与模块引用纪律** | `libbmlib` + TPU协处理器固件 | `src/runtime.cpp:58-59,336-359` | 通过一次 64B `bm_memcpy_d2d_byte_u64` + `bm_thread_sync_from_core` 安全初始化固件 key-table；仅调用 `tpu_kernel_load_module_file_key` 与 `tpu_kernel_free_module`，严禁 `unload` 导致同板固件卸载 |
| **`MsgSync` 高段硬件槽位避让规则** | TPU协处理器固件 + 同板 BModel 共存 | `include/cv84x6/types.hpp:44-49`、`src/isa.cpp:774-797` | TPU协处理器固件在 2-core `[2,3]` 上存在 `base_msg_id=0` 历史行为且 `tpu-mlir` 静态 BModel 占用低段 `[0..63]`；本引擎按核拓扑将 2-core 逻辑 `msg_id` 分区至高段 `[192..215]`（`[0,1]`）、`[168..187]`（`[1,2]`）、`[136..155]`（`[2,3]`），1-core 零发射 `MsgSync`，4-core 使用 `[24..47]` |
| **Mailbox 异步队列深度与水位节流** | `bmtpu.ko` 内核驱动 | `include/cv84x6/runtime.hpp:242`、`src/runtime.cpp:503-529` | 底层 `bmtpu.ko` 硬件 Mailbox 队列深度 `MBOX_DEPTH = 16`；`BareRuntime::kMaxInflight = 8` 在达到水位前主动 `bm_thread_sync_from_core`，避免触发内核驱动 `usleep_range` 阻塞 |
| **内核驱动与 ION 设备节点（间接）** | `bmtpu.ko` & Linux ION 驱动 | 经 `libbmlib.so.0` 间接访问 | 本项目**不直接 `open("/dev/bm-tpu0")` 或发裸 `ioctl`**，全部设备控制、Mailbox 中断、DMA 缓存维护与 ION 内存分配均经由 `libbmlib.so.0` 完成 |

---

## 五、CV84X6（BM1684X2）芯片 TPU 硬件指令（描述符）与微架构依赖

本项目的核心 JIT 引擎（`cv84x6_core`）不经由 `tpu-mlir`，而是直接按 CV84X6 硬件寄存器位域规范编码二进制指令描述符流。经全仓源码核对，实际依赖如下：

### 5.1 实际发射的 TPU 硬件指令（描述符）全表

`include/cv84x6/isa.hpp` 共定义了 12 个硬件描述符编码器，其中**实际运行时发射 11 类**（3 类 GDMA + 8 类 BDC/TIU），另有 1 类（`DMA_matrix`）仅保留编码器定义、当前运行路径 0 次调用：

| 引擎 | 指令 / 描述符名称 | 主操作码与实际子码 | 单条长度 | 在本项目中依赖它做什么 | 主要生成源码 |
|---|---|---|---|---|---|
| **GDMA** | **`DMA_tensor`** | `cmd_type = 0`（含 `fill_constant_en` 常量填充模式，4D stride） | 96 B | 主力数据搬运指令：DDR(ION) ↔ LMEM、LMEM ↔ LMEM、DDR ↔ DDR 张量搬运、步幅切分/转置、常数清零/填充（支持 45-bit Tag 地址与 `PatchTable` 运行时重定位） | 全 8 个 `src/jit_*.cpp` |
| **GDMA** | **`DMA_gather`** | `cmd_type = 7`, `sp_func = 0`（`gdma.gather`） | 96 B | 硬件按索引间接收集：Sparse MoE 片上专家路由 1-Launch 权重/激活抓取、Embedding/KV 索引查表、Qwen4 稀疏索引搬运 | `jit_moe.cpp`、`jit_matmul.cpp`、`jit_ops.cpp`、`jit_bidir_shortconv.cpp`、`jit_qwen4_primitives.cpp` |
| **GDMA** | **`sDMA_sys`** | `cmd_type = 6`, `sp_func ∈ {0:ChainEnd, 3:SendMsg, 4:WaitMsg}` | 16 B | GDMA 侧跨核硬件 `MsgSync` 同步收发（`emit_msg_sync`）及每条 GDMA 指令流尾部 `ChainEnd` 终止标记（`finalize`） | `src/isa.cpp`（各多核 JIT 统一调用） |
| **GDMA** | *`DMA_matrix`（预留）* | *`cmd_type = 1`* | *96 B* | *仅在 `isa.hpp`/`isa.cpp` 保留编码器定义，当前 `src/` 实际运行路径 **0 次发射*** | `src/isa.cpp` |
| **BDC / TIU** | **`sRQ_sDQ`（仅 `Dq2`）** | `tsk_typ = 4`, **`tsk_eu_typ = 5` (`Dq2`)** | 48 B | **GGUF 零二次量化直通核心指令**：芯片原生分组反量化，将 LMEM 中的 W4/W5/W6/W8 量化权重（`gsize ∈ {32,64,128,256}`）结合打包 `[scale_bf16, zp_bf16]` 现场反量化为 BF16 供矩阵乘使用 | `src/jit_matmul.cpp` |
| **BDC / TIU** | **`sMM2`** | `tsk_typ = 2`, **`tsk_eu_typ ∈ {4:NN, 5:NT}`** | 32 B | 主力矩阵乘指令（支持 BF16/FP32、`opt_res_add` 累加、`opt_opd2_const` 偏置与 ReLU）：驱动全部线性层（Dense/MoE/LM Head）、Attention `QK^T`/`PV`、1D/2D 卷积与线性投影 | 7 个 `src/jit_*.cpp` |
| **BDC / TIU** | **`sCW_sBC`** | `tsk_typ = 5`, **`tsk_eu_typ ∈ {1:WcTs, 3:LBc}`** | 32 B | 片上 LMEM 数据排布指令：`WcTs` 做 `W↔C` 转置适配 16-lane 硬件排布；`LBc` 将单 Lane 标量/统计量（如 RMS/Softmax 归一化因子）广播至全 16 Lane | 7 个 `src/jit_*.cpp` |
| **BDC / TIU** | **`sAR`** | `tsk_typ = 3`, **实际用 15 种子码**：`Add(2)`, `Sub(3)`, `Mul(0)`, `Div(12)`, `Mac(18)`, `Max(4)`, `Min(5)`, `Abs(26)`, `Clamp(17)`, `Copy(19)`, `Cast(14)`, `And(7)`, `Or(8)`, `LogicShift(6)`, `FuseMulCast(31)` | 64 B | 通用向量算术与位运算指令：残差加减、门控乘、激活函数多项式近似（SiLU/GELU/Tanh/Exp/Softplus）、RoPE 旋转、5/6-bit 权重位面解包拼接（`And`/`Or`/`LogicShift`）、BF16↔FP32/INT 类型转换与融合乘转换 | 全 8 个 `src/jit_*.cpp`、`src/pointwise.hpp` |
| **BDC / TIU** | **`sSFU`（仅 `Rsqrt`）** | `tsk_typ = 9`, **`tsk_eu_typ = 17` (`Rsqrt`)** | 64 B | 硬件特殊函数单元倒数平方根：驱动 RMSNorm、LayerNorm、GroupNorm 与 L2 归一化的 $1/\sqrt{x}$ 计算 | 6 个 `src/jit_*.cpp` |
| **BDC / TIU** | **`sREDUCE`** | `tsk_typ = 11`, **`tsk_eu_typ ∈ {0:Max, 2:Min, 3:Sum, 4:PowerSum}`** | 48 B | 硬件片上归约指令：`PowerSum`/`Sum` 用于各类归一化与 Softmax 归一化分母；`Max`/`Min` 用于 Softmax 数值稳定最大值及 MoE 片上 Top-K 极值查找 | 6 个 `src/jit_*.cpp` |
| **BDC / TIU** | **`sCMP`（仅 `Se`）** | `tsk_typ = 13`, **`tsk_eu_typ = 24` (`Se`)** | 64 B | 硬件比较与条件选择指令：用于 Sparse MoE 片上迭代 Top-K 专家筛选、已选专家分数屏蔽（置 $-\infty$）与路由索引生成 | `src/jit_moe.cpp` |
| **BDC / TIU** | **`SYS`** | `tsk_typ = 15`, **`tsk_eu_typ ∈ {8:SendMsg, 9:WaitMsg, 31:End}`** | 16 B | BDC 侧跨核硬件 `MsgSync` 同步收发（`emit_msg_sync`）及每条 BDC 指令流尾部 `End` 终止标记（`finalize`） | `src/isa.cpp`（各多核 JIT 统一调用） |

### 5.2 CV84X6 芯片硬件微架构常量与机制依赖

| 硬件特性 / 常量 | 具体规格（`include/cv84x6/{types,isa}.hpp`） | 依赖它做什么 |
|---|---|---|
| **多核拓扑** | `kCoreNum = 4`（支持 `1 / 2 / 4` 个连续物理核 `[0..3]`） | 决定多核分片策略、核亲和绑定以及跨核同步引擎计数（`total_engines = num_cores * 2`，每核 BDC+GDMA 各 1 引擎） |
| **片上本地存储（LMEM）** | `kNpuNum = 16` Lane × `kBankNum = 16` Bank × `16 KiB` = **`256 KiB / Lane`（`4 MiB / Core`）**，`kEuBytes = 32 B` | 决定所有 JIT 算子的 Tiling 分块尺寸、双缓冲流水线排布及 G2 静态审计器的 LMEM 越界校验边界 |
| **指令流对齐** | `kCmdAlignBytes = 128 B` | 每条 BDC / GDMA 指令流在 `finalize()` 后按 128 字节零填充对齐，满足硬件指令预取引擎要求 |
| **45-bit Tag 地址空间** | `bits[44:40]` 为 5-bit 硬件 Tag（`1`: Coeff、`2`: Neuron、`4..29`: User Tensor、`30`: L2 SRAM、`31`: LocalMem），`bits[39:0]` 为 40-bit 偏移 | 将编译期相对偏移与运行时实际 ION 物理基址解耦，实现跨层/跨步静态指令模板复用与零重新 JIT |
| **双引擎依赖互锁（`cmd_id_dep`）** | bit 20（`kCmdIdDepEnable`）+ 低 20-bit 对端引擎指令 ID | 硬件级保障单核内 BDC 与 GDMA 并行流水（`parallel_begin/end`）时的数据先后依赖，无须软件轮询 |
| **跨核 `MsgSync` 硬件表** | 256 个全局同步槽位（`hw_id = base_msg_id + cmd_msg_id`） | 实现 2 核/4 核并行计算后的跨核数据归约与栅栏同步（`emit_all_cores_barrier`） |
| **硬件数据精度格式** | TIU 实际使用：`INT4` / `INT8` / `INT16` / `INT32` / `BF16` / `FP32`；GDMA 实际使用：`INT8` / `INT16` / `INT32` / `FP8` / `FP16` / `BF16` / `FP32` | 匹配 `dq2` 硬件权重解包、BF16 脉动乘、FP32 精度敏感规约/Softmax、INT32 索引及 2B 对称 Scale 压缩搬运 |
| **`dq2` 量化参数布局** | 32-bit `pack_dq2_scale_zp`：`zp_bf16` 在 `[15:0]`，`scale_bf16` 在 `[31:16]`；分组大小 `gsize ∈ {32, 64, 128, 256}` | 决定 GGUF 权重在线无损重排的 `scale/zp` 内存布局与 2B 对称 Scale 压缩还原方式 |

---

## 六、开源社区依赖（非算能自有）

| 依赖项 | 许可协议 | 锁定版本 / 接口 | 依赖它做什么 |
|---|---|---|---|
| **GGML Backend API v3 / v4** | MIT | 插件导出 `ggml_backend_cv84x6_reg` + `GGML_BACKEND_DL_IMPL`；引用 29 个 `ggml_*` 辅助函数（`libggml-base.so.1`）；兼容 v3（`GGML_MAX_NAME=64`）与 v4（`GGML_MAX_NAME=160`） | 让零改动上游前端通过 `GGML_BACKEND_PATH` 动态发现 `CV84X6` 设备、分配 ION 权重缓冲并派发 `ggml_cgraph` 计算图 |
| **上游 `ggml-org/llama.cpp`** | MIT | `packaging/upstream.env` 锁定（当前 `v1.2.0` @ `7b923e60`） | 零源码改动提供 LLM / VLM / Embedding / Rerank 前端、Tokenizer、Sampler、OpenAI 兼容服务及 6 套官方后端测试 |
| **上游 `ggml-org/whisper.cpp`** | MIT | `packaging/upstream.env` 锁定（当前 `v1.9.6` @ `96ec4d98`） | 零源码改动提供 Whisper 语音识别前端（Mel 特征提取、Beam/Greedy 解码、CLI/Server） |
| **上游 `leejet/stable-diffusion.cpp`** | MIT | `packaging/upstream.env` 锁定（当前 `master-1282-96eeca1` @ `96eeca11`） | 零源码改动提供 Diffusion / DiT 文生图前端（调度器、Tokenizer、采样与图像编码，使用 GGML ABI v4） |
| **`stb_image.h`** | MIT / Public Domain | 内嵌单头文件 `include/cv84x6/third_party/stb_image.h` | 仅用于独立验证工具 `cv84x6_gguf_run` 读取本地测试图片（GGML 插件主路径不依赖） |

---

## 七、明确「零依赖 / 刻意剥离」清单

为便于评估迁移成本与系统边界，下列常见的算能或第三方组件在本项目中均被**彻底剥离（0 依赖）**：

| 组件 | 当前状态 | 核验方式 |
|---|---|---|
| **`tpu-mlir`（离线编译器）** | **0 依赖** | 全部 BDC/GDMA 指令在板端由 C++17 现场 JIT 生成，无需离线转换 `.bmodel` |
| **`libbmrt.so`（BMRuntime）** | **0 依赖** | `readelf -d libggml-cv84x6.so` 与 `tools/ci_compliance_check.sh` 强阻断 |
| **`SAIL` / `sophon-sail`** | **0 依赖** | 无任何头文件或库引用 |
| **`.bmodel` 静态模型与预编译指令 blob** | **0 依赖** | 直接读取开源社区原始 `.gguf` / Whisper / Diffusion 权重文件 |
| **`sg_api_launch_cache_multicore`** | **0 依赖（已禁用）** | 实硅验证存在挂死缺陷，已全仓移除，统一仅调用 `sg_api_multi_fullnet` |
| **`bm_memcpy_p2p` / `bm_memcpy_c2c`** | **0 依赖（已禁用）** | SoC + PCIe EP 拓扑下 `bm_memcpy_p2p` 不可用且存在驱动空指针风险；跨卡搬运统一经由 `DeviceLink`（`DirectMmapDma` / 有界 `HostStaging`）使用标准 `bm_memcpy_s2d/d2s` 完成 |
| **`libgomp.so`（OpenMP）** | **0 依赖** | Host 并行统一采用纯 C++17 `std::thread` 线程池，避免与板端服务线程库冲突；CI 强阻断 |
| **Python / PyTorch / ONNX Runtime** | **0 运行时依赖** | 运行态为纯 C++17 原生二进制（Python 仅用于离线 CI 脚本与测试工具） |
| **定制内核驱动 / 定制 TPU协处理器固件补丁** | **0 依赖** | 100% 运行在原厂标准 SophonSDK 2.4 内核驱动与固件之上 |

### 自动化审计复核命令

每次构建与 PR 均可通过以下命令自动验证上述 `.so` 与 24 符号依赖边界未被突破：

```bash
# 核查插件 NEEDED 列表、0 libbmrt / 0 libgomp 以及 libbmlib.so.0 精确 24 符号白名单
bash tools/ci_compliance_check.sh --mode pr --plugin build-evb/libggml-cv84x6.so
```
