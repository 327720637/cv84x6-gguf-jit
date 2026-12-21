# AGENTS.md — `cv84x6-gguf-jit` Code Agent 开发指南与工程红线

本文件面向在 `zzttzzmyswy/cv84x6-gguf-jit` 仓库工作的自动化编码 Agent 与研发工程师。改动代码前请先通读本指南并严格遵守每条硬件、精度与仓库边界约束。

---

## 1. 项目定位与不可突破的红线

1. **零外部编译/运行框架依赖**：
   - 严禁引入 `tpu-mlir`、`libbmrt.so`、`SAIL`、`PyTorch`、`libgomp.so`（OpenMP）或任何预编译二进制指令 blob。
   - `libggml-cv84x6.so` 的 `readelf -d` 直接 `NEEDED` 仅允许包含 `libggml-base.so.1`、`libbmlib.so.0`（板端）及系统 C/C++ 标准库。
2. **零侵入上游 `llama.cpp`**：
   - 上游 `llama.cpp v1.2.0`（commit `7b923e60`）保持 **0 行源码修改**，本仓库所有能力必须通过 GGML Backend API v3 外置插件 `libggml-cv84x6.so`（`GGML_BACKEND_PATH`）交付。
   - 严禁触碰同机其他独立仓库（`cv84x6-llm-server`、`tpu-mlir`、`llama.cpp`）。
3. **纯拓扑 DAG 图匹配（禁止模型名硬编码）**：
   - `src/ggml_graph_plan.cpp` 及所有执行器必须**仅根据 GGML 算子拓扑、张量形状、量化类型与 `op_params`** 判定快路径，严禁通过 GGUF 模型名/架构字符串写特化分支（`if (model == "qwen3.6")` 等）。
   - 不支持的算子链或异常掩码/索引必须**安全回退通用路径或上游 CPU 后端**，绝不可静默算错。
4. **严格无损原则（绝不用降精度换数字）**：
   - 保留原始 GGUF 量化编码与等价 DQ2 展开，禁止引入有损二次量化、强行合并不同 FP16 scale 的分组折叠或改变 NaN/舍入语义的指令替换。
   - 任何优化必须通过全词表 FP32 对比、PPL 零退化、`CV84X6_POISON_ION_MIB=1024` 逐位一致以及多路并发零串扰验证。

---

## 2. 代码地图与模块职责

修改前优先定位所属模块，保持模块化边界清晰（不要把所有逻辑堆回单一大函数）：

| 模块 | 关键文件 | 核心职责 |
|---|---|---|
| **ISA 与硬件描述符** | `include/cv84x6/{types,bitpack,isa}.hpp`, `src/isa.cpp` | CV84X6 全 12 类 BDC/GDMA/MsgSync/Cmp/Gather 描述符位域编码、`CoreTopology`、`CV84X6_CORE_LIST` 解析、保 Tag 45-bit `PatchTable`、`static_program.hpp` |
| **GGUF 解析与无损重排** | `include/cv84x6/gguf.hpp`, `src/gguf.cpp` | `mmap` GGUF v2/v3 读取、多线程分面重排、2B 对称 Scale（`Q4_0`/`Q8_0`）无损压缩、精确去量化参考 |
| **裸 `bmlib` 运行时** | `include/cv84x6/runtime.hpp`, `src/runtime.cpp` | 64 位 `_u64` `IonBuffer` RAII（Cached `mmap` + `copy_from`/`zero_range` DMA 一致性守卫）、`bm_set_core_affinity`、`bm_thread_sync_from_core`、`sg_api_multi_fullnet` 协议打包 |
| **通用算子与层 JIT** | `src/jit_{matmul,ops,layer}.cpp`, `src/{attention_mask,attention_plan,dma_binding,layer_bindings,pointwise,recurrent_move}.hpp` | `dq2` / `BF16` 矩阵（含小批量 `M<=16` 转置 64-Lane `sMM2`）、16-Lane RMSNorm、层间融合、多流全重叠 FP32 FA、3-Slot 环缓 GDN |
| **Sparse MoE JIT** | `include/cv84x6/jit_moe.hpp`, `src/jit_moe.cpp`, `src/{expert_gather,moe_program}.hpp` | `1/2/4` 核专家主序 N 维分片、片上精确迭代 Top-K + 硬件 `GDMA_gather` 1-Launch 解码、Prefill 零拷贝 + 64-Lane Scatter-Reduce、MoE 连续合批 |
| **Qwen4 通用原语** | `src/jit_qwen4_primitives.cpp`, `src/ggml_backend_qwen4_exec.inl`, `src/{qsa_pool,lookup_warmup}.hpp` | Hyper-Connections、QSA 压缩索引（Dense/Sparse 严格排除 `sentinel == qsa_n_kv`）、0-ION Host PLE Engram + 扩张因果 Conv1d |
| **MTP 与多模态 ViT** | `src/jit_mtp.cpp`, `src/vision.cpp`, `src/vision_encoder.cpp`, `src/vision_device.hpp` | `match_mtp_graph`、48L GDN `rs_replay` 片上无损回滚、动态分辨率 1-Template ViT（含同网格 `B=4` 合批与流式 ION 加载） |
| **GGML 后端插件入口** | `src/ggml_graph_plan.cpp`, `src/ggml_backend_cv84x6.cpp`, `src/{sampling_prefix,bf16_neon,bounded_cache,embedding_rows,parallel}.hpp` | GGML Backend API v3 插件注册、纯拓扑图匹配与 32 槽指纹缓存、Embedding/Rerank 池化截断、全栈 NEON BF16 采样、多流调度与 `--cache-ram` 同步 |
| **回归单测套件** | `tests/test_*.cpp` | 10 组 CTest（覆盖 ISA 位域、GGUF 重排、MatMul/Ops/Layer、MoE、Qwen4 原语、ViT、GGML 后端与 MTP） |

---

## 3. CV84X6 硬件与运行时关键铁律（高频踩坑清单）

1. **TPU协处理器 `sg_api_multi_fullnet` Tag 基址必须 256 字节对齐**：
   - 任何传给 `TensorBinding::user_addr` 的 ION 物理基址必须满足 `(addr & 255ULL) == 0`，否则会在实硅上触发 `mbox job timeout` 进而导致 `mailbox degraded`！
   - 若子张量偏移非 256B 对齐（如 `rotary_dim=64` 奇数 `pos` 偏移 `+128B`，或 `q_norm_w`），必须将基址向下对齐 `off & ~255ULL`，把余数 `off & 255ULL` 折入描述符 offset 与缓存键（参见 PR #35 `src/ggml_backend_qwen4_exec.inl`）。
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
   - `insert_cgraph_llm_cache` 探针筛选 `GET_ROWS` 时须同时排除 `tok_embd_weight` 与 `ple_table_w`，避免漏探循环状态节点。
6. **Roofline 现实约束**：
   - CV84X6 理论峰宽 `136.53 GB/s`（128-bit × 8533 MT/s）。优化前先核算每步逻辑字节载荷与带宽下限，避免在已贴近物理带宽墙的单步路径上做无效微调或试图有损合并分组。

---

## 4. 构建、交叉编译与必过测试门禁

**所有代码改动提交 PR 前必须通过以下三套 `-Werror` CTest（10/10 全绿，0 警告、0 泄漏）**：

```bash
# 1. Host Release (-Werror)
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

# 3. Board Release (aarch64 EVB 或交叉编译推板复测)
cmake -S . -B build-evb -DCMAKE_BUILD_TYPE=Release \
  -DCV84X6_ENABLE_BMLIB=ON \
  -DCV84X6_BUILD_GGML_BACKEND=ON \
  -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp \
  -DCV84X6_LLAMA_BUILD_DIR=/path/to/llama-build-aarch64 \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Werror"
cmake --build build-evb -j8
ctest --test-dir build-evb --output-on-failure
readelf -d build-evb/libggml-cv84x6.so | grep NEEDED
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
