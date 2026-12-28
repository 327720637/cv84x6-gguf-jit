---
name: operator-adaptation
description: CV84X6 原生 ISA 算子与新架构拓扑原语适配经验库（硬件对齐、LMEM 布局、纯拓扑图匹配、量化无损解包、fallback 契约与多流隔离）
---

# CV84X6 算子与新架构原语适配指南

本技能总结 `cv84x6-gguf-jit` 在 CV84X6（BM1684X2）4 核 NPU 上新增原生硬件算子、适配新模型拓扑以及修复实硅/回退缺陷的一手工程经验。

新增原语时按[代码编写规范](../coding-standards/SKILL.md)区分指令生成、图匹配和插件执行。能力声明、节点回退与数值验证见[后端执行与扩展指南](../coding-standards/references/ggml-backend.md)。

---

## 1. 纯拓扑图匹配设计原则（绝不硬编码模型名）

- **只看图结构，不看架构字符串**：`src/ggml_graph_plan.cpp` 的所有模式识别必须完全基于 GGML 节点序列（`ggml_op`）、张量维度（`ne[0..3]`）、量化类型（`ggml_type`）与 `op_params`。严禁读取 `general.architecture` 或模型名做分支（G6 CI 会自动拦截）。
- **指纹必须包含全部影响语义的参数**：图计划缓存（`32` 槽指纹缓存）键必须覆盖：
  - 形状（`M, K, N, n_head, n_head_kv, n_kv`）、核宽拓扑（`core_start, num_cores`）；
  - 全部非默认偏移余数（例如 256B 对齐向下取整后的 `off & 255ULL`）；
  - 掩码/流序/写段标志（特别是 Unified KV 混批时的新旧流顺序，见 `src/attention_plan.hpp`）；
  - 算子模式位（如 RoPE `mode`/`freq_base`/`sections`、是否因果掩码、归一化是否有 `weight`/`bias`、激活类型 `SiLU`/`GELU`/`GEGLU`）。
- **安全回退优先于勉强匹配**：一旦检测到不支持的视图步长、非预期广播、罕见 `op_params` 或维度越界，必须干净退出模式匹配并交由通用路径或上游 CPU，绝不可静默丢弃参数导致算错。
- **图缓存探针防漏检**：`insert_cgraph_llm_cache` 在筛选 `GET_ROWS` 状态节点时，必须显式排除 `tok_embd_weight` 与 `ple_table_w`，否则可能漏探需要复位的循环状态张量。

---

## 2. CV84X6 硬件描述符与运行时铁律

### 2.1 TPU协处理器 `sg_api_multi_fullnet` 256B Tag 基址对齐
- **现象**：传给 `TensorBinding::user_addr` 的任意 ION 物理基址若未满足 `(addr & 255ULL) == 0`，在实硅上不会报错而是触发 `mbox job timeout`，进而导致内核进入 `mailbox degraded`。
- **通用解法**：对一切可能出现非 256B 对齐子切片的张量（例如 `rotary_dim=64` 奇数 `pos` 产生 `+128B` 偏移，或小权重切片 `q_norm_w`），统一将绑定基址向下对齐 `base_aligned = addr & ~255ULL`，把余数 `rem = addr & 255ULL` 折入描述符内嵌偏移，并将 `rem` 纳入指令缓存键（参考 `src/backend/hc/sparse_attention.cpp` 与 `src/dma_binding.hpp`）。
- **静态自检**：所有新发射指令流均需经过 G2 `tests/isa_verifier.cpp` 对齐/范围审计。

### 2.2 `1/2/4-Core` `MsgSync` 高段分区与多核生命周期
- **硬件坑**：SophonSDK 2.4 固件在 `[2,3]` 核组上可能内部占用低段 `msg_id=0`，若 JIT 随意从 `0` 开始分配跨核同步 ID，在双 2-core 共存时会死锁或串扰。
- **通用解法**：严格通过 `CoreTopology` 映射同步槽位：
  - `1-core`：**严禁发射跨核 `MsgSync`**（0 条同步指令）；
  - `2-core`：按 `core_start` 隔离高段槽位（`[0,1] -> [192..215]`、`[1,2] -> [168..187]`、`[2,3] -> [136..155]`）；
  - `4-core`：使用独立安全段位。
- **提交与卸载**：多核统一调用 `bm_set_core_affinity(start, count)` -> `tpu_kernel_launch_from_multi_cores` -> `bm_thread_sync_from_core(start)`；释放句柄仅调用 `free_module`，**严禁调用 `unload`** 破坏 TPU协处理器固件驻留。

### 2.3 64 位 ION 寻址与 Cached `mmap` DMA 一致性
- **64 位寻址**：64GB EVB 上 ION 物理地址普遍大于 4GB，所有地址算术与 `PatchTable`（保 Tag 45-bit）必须使用 `uint64_t` 与 `bm_malloc_device_byte_u64`。
- **DMA 一致性守卫**：使用 Cached `mmap` 加速 Host 读写时（`IonBuffer`）：
  - Host 写入后、NPU 读取前必须调用 `bm_mem_flush_partial_device_mem`；
  - NPU 写入后、Host 读取前必须调用 `bm_mem_invalidate_partial_device_mem`；
  - 优先复用 `IonBuffer::copy_from` / `zero_range` 守卫方法，避免手写裸 `memcpy` 漏刷缓存。

**异常路径也要验证释放顺序**。`BareRuntime` 构造中途抛异常时不会调用其析构函数。申请句柄后立即交给成员持有，让仍在使用的 `IonBuffer` 共享所有权。先解除映射并释放 ION，再调用 `tpu_kernel_free_module`，最后 `bm_dev_free`。旧版第二次分配失败会泄漏句柄，D2D 或同步失败会提前释放句柄。`test_runtime_fault_inject` 用独立驱动桩检查调用顺序、存活状态及资源计数，补足 Sanitizer 无法直接观测硬件句柄的盲区。

---

## 3. LMEM 布局、无损量化与边界保护

- **16-Lane × 256 KiB LMEM 规划**：
  - 按 `NPU_NUM = 16` Lane 均衡切分，确保每个 tile 的权重 + 输入 + 累加器 + 临时缓冲严格落入 `256 KiB/lane` 且无 bank/overlap 冲突；
  - 使用 G2 `isa_verifier` 校验所有 LMEM 读写区间，避免隐蔽覆盖。
- **严格无损量化重排**：
  - 保留 GGUF 原始量化块与精确去量化公式（`Q4_0`/`Q4_1`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q3_K`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`/`BF16`/`F16`）；
  - `Q5_K` / `Q6_K` 采用 LMEM 内在线 5/6-bit 位拆包，`Q4_0` / `Q8_0` 采用无损 2B 对称 Scale（去掉常量 zero-point 冗余，0 数值偏差）；
  - **绝对禁止**为压带宽而跨分组强行合并不同 FP16 scale（例如把 `gs=32` 粗化为 `gs=128`），此类有损操作会导致 PPL 明显劣化。
- **末片分配与越界写防护**：
  - 向量化 scatter 或分块写出在末片 `M < tile` 时，仍须为输出区预留完整 tile 空间（参考 `src/jit_moe.cpp`），防止下一片权重 DMA 提前覆写正在回写的上一片输出。
- **KV Cache 哨兵与跨请求隔离**：
  - 上游混合/稀疏索引使用 `sentinel == n_kv`（`k_cache_view->ne[1]`，`n_kv < max_seq`）表示空位，**严禁用 `max_seq` 代替 `n_kv`** 做有效边界检查，否则会读到上一请求的残留 KV。

---

## 4. `supports_op()` 与单算子 Fallback 契约清单

来自上游 `llama.cpp` 6 套后端插件自动测试（`test-backend-{tensor,sched,sampler,ops}`、`test-llama-archs`、`test-mtmd-model`）暴露的真实高频坑点，新增任何算子声明时必须逐项自查：

1. **`op_params` 布局随上游版本对齐**：例如 `llama.cpp v1.2.0` 的 `GGML_OP_ROPE` 在 `op_params[3]` 新增了 `no_trunc` 字段，后续 `n_ctx_orig`/`freq_base`/`sections` 全部右移 1 格。融合路径与 `execute_single_op_fallback()` 必须共用同一解析结构体，杜绝两处手写偏移漂移。
2. **多维度 / 多模式变体严禁一刀切放行**：
   - `GGML_OP_IM2COL` 需明确区分 1D（`op_params[6] == 0`）与 2D（`op_params[6] == 1`），未实现 1D 之前必须在 `supports_op()` 拒绝，否则音频投影器触发越界 `SIGSEGV`；
   - `GGML_OP_FLASH_ATTN_EXT` 需显式检查可选输入 `src[5]`（`kv_rows`）及掩码类型；
   - `MUL_MAT` / `MUL_MAT_ID` / `GET_ROWS` / `SET_ROWS` 必须校验连续性（`ggml_is_contiguous`）与高维广播（`ne[2]/ne[3]`），`supports_op()` 只能对**真正实现且测试通过的输入形态**返回 `true`。
3. **收紧声明后复测融合图**。运行 G4 与 `test_ggml_backend`。合成模型在 `mode=host_mock` 下应满足 `host_mock_matched == graphs > 0`、`fallback=0` 和 `llm_fused=0`。真机 LLM 还需单独核对 `mode=npu`、融合次数、实际提交与节点回退数。
4. **Host Mock 指针语义**：`#ifndef CV84X6_ENABLE_BMLIB` 宿主机 mock 缓冲区不可对非零大小返回 `nullptr` 基址，否则上游调度器（`test-backend-sched`）会误判分配失败。
5. **用上游 CPU 验证回退结果**。`test_ggml_op_parity` 按 CMake 从声明中提取的 op、UNARY 和 GLU 清单检查覆盖率。给两端输出写入不同且远离零的哨兵，按元素比较浮点值，对整数和保留区逐字节检查。对未支持算子强制执行，断言失败并检查诊断中的 op、dtype 和形状。输入 `[4,9]` 的 SQRT 与 REPEAT 能复现漏写仍返回成功的问题。
6. **按逻辑索引访问视图**。源和目标分别使用 `view_offs` 与四维 `nb[]`，I64 直接搬运，保留超过 `2^53` 的低位。写回底层缓冲并使重叠的主机副本失效，再用设备复制核对。对照上游 CPU 时，`MUL_MAT_ID` 仅对专家 ID `-1` 的行写零，其余越界值报错。用偏移视图同时测试跳过、重复和广播。

---

## 5. 新算子适配最小验收闭环

每完成一个新算子或拓扑原语，必须走完以下 6 步再提 PR（无板开发可先完成第 1–4 步仿真闭环，再上 EVB 执行第 5 步极速实硅终验）：
1. **G2 静态 ISA 审计**：确保新生成指令通过 `tests/isa_verifier`（0 地址越界、0 256B 对齐违规、0 MsgSync 冲突）。
2. **G3 开源软件 ISA 仿真 + 虚拟 NaN 投毒**：在 `tests/test_isa_verifier_emu.cpp` 补充指令语义仿真覆盖（先在宿主机零板卡捕获未初始化读/偏移错位）。
3. **Host Release + ASan/UBSan/LSan（`-Wall -Wextra -Werror`）全绿**：在 `tests/` 中新增针对新原语的最小回归单测（含边界尺寸、非对齐偏移、`1/2/4-core`）。
4. **无 EVB 全链路仿真先行（强制多流门禁，详见 [AGENTS.md §5.1](../../AGENTS.md)）**：使用 `libcv84x6_sim_bmlib.so` 跑通零改动前端 `fallback=0`、单流 `Logits/PPL`、1/2/4 核切核、`CV84X6_POISON_ION_MIB=1024` 逐字节一致与 `timing_only` 峰值 ION（`< 4.5%` 误差）；**凡涉及 LLM/MoE/Loop/自定义 KV 路径，必须加跑多流 `llama-batched-bench`（`-npl 1,4[,8]`）与多 chunk 打包 `llama-perplexity`（`-c 128 --chunks 2`，覆盖 `k_cache->ne[2] > 1` 非统一 KV 跨流偏移）**，避免单流漏检带到 EVB 返工。
5. **实硅 EVB 终验与主机侧调优**：在实体 CV84X6 EVB 上复验 `CV84X6_POISON_ION_MIB=1024` 逐位一致、CPU/PyTorch FP32 参考余弦 `>= 0.999` / `ΔPPL <= 0.5%`、多流零串扰，并针对仿真未覆盖的 ARM Cortex-A53 主机侧构图/发射/大词表后处理开销（小模型或高频动态图可能与 `timing_only` 存在 `1.6×–4.7×` 偏差）完成实硅剖析、调优与正式基准采数。
6. **跨架构零回归与经验回写**：验证既有代表架构无回退，并将本轮新发现的硬件/拓扑坑点与实测数据补充到本文件。

---

## 6. 增量实战记录（由后续 PR 自动追加）

> 新适配完成并合入 `main` 时，按 `- **[日期 / 主题]** 现象 -> 根因 -> 通用解法 -> 验证` 格式追加在下方。

- **[初始基线沉淀]** 涵盖 Dense / Hybrid GDN+FA / Sparse MoE / Qwen4（HC + QSA + 0-ION Host PLE）/ 1-Template ViT / 因果 Embedding & Rerank / MTP 与 `1/2/4-core` 物理绑核全套实硅经验。详细模块索引见 [AGENTS.md](../../AGENTS.md) 第 2 节。
- **[2026-12-22 / PR #49 单算子 Fallback 与 `supports_op()` 契约加固]** 现象：直跑上游 `llama.cpp v1.2.0` 6 套后端插件测试暴露 5 处单 op fallback 缺陷 -> 根因与通用解法：① `GGML_OP_ROPE` 须对齐 `v1.2.0` `op_params[3]=no_trunc` 右移 1 格、`GGML_ROPE_TYPE_VISION` 取 `rot_dim=ne0` 并保证原地旋转安全；② `GGML_OP_IM2COL` 须读 `op_params[6]==1` 区分 1D 与 batched 2D，杜绝音频投影器越界 `SIGSEGV`；③ `GGML_OP_FLASH_ATTN_EXT` 须支持 `src[5]`（`kv_rows`）、使用 `src[3]->ne[0]` 作为 mask 行步长、dim-3 K/V 广播用整除 `b / rk3` 替代取模，并拒绝未实现的 `src[6]/src[7]` 与非 F16/BF16 V；④ `SET_ROWS`/`GET_ROWS`/`MUL_MAT`/`MUL_MAT_ID` 严格校验连续性与广播并保留 Host 原始量化字节；⑤ 补齐 `SSM_CONV`/`GATED_DELTA_NET` fallback 及纯 Host（`#ifndef CV84X6_ENABLE_BMLIB`）`GGML_OP_SLEEP` 支持（原 `test-backend-sched` 跳过 50 项系缺少 `GGML_OP_SLEEP` 而非基址空指针） -> 验证：GitHub Actions 全绿（`test-backend-ops` `653/653` + `FLASH_ATTN_EXT` `1292/1292`、`test-backend-sched` `105/107, 0 FAIL`、`test-llama-archs` `12/12`、`test-mtmd-model` `6/6`、G4 `fallback=0`）。
- **[2026-12-22 / PR #51 P1 跨前端 1D Conv / 双向 Encoder / Cross-Attention / `Q5_0` 通用原语实硅经验]**
  - **零 Im2Col Strided-GDMA 1D 卷积（`emit_conv1d_4core`）**：采用 `stride * C_in` 步进 2D GDMA 直接读取多时间步滑窗并按 tap 累加 FP32（支持 `kernel=3`、`stride=1/2`、`padding=1`、F32 bias + 融合 GELU + 自动零填充边界行 + `out_row_offset` 直接串联 Conv1→Conv2），免去外部 Im2Col 显存膨胀与带宽拷贝，端到端 `fallback=0`。
  - **任意头数双向 / Cross / Masked 注意力（`emit_audio_attn_4core`）**：通过 `split_range_across_cores` 均衡切分任意 `n_heads`（如 `n_heads=6` 在 4 核拆为 `2/2/1/1`、`n_heads=20` 拆为 `5/5/5/5`）；LMEM 在线 FlashAttention 支持长序列 `S >= 1500` 零溢出，并对尾部填充行执行硬件零填充 + `-1e9f` 掩码，确保 `CV84X6_POISON_ION_MIB=1024` 脏显存下逐位一致。
  - **Cross-KV 常驻与 256B 对齐自回归 Self-KV 写入**：Cross-KV 在编码阶段经 `emit_cross_kv_pack_4core` 一次性预计算并以 head-major `[n_heads, S_pad, D]` 常驻 ION，全自回归/Beam Search 步零重算；Self-KV 写入将 `kv_head * D * 2` 拆分为 256B 对齐的 Tag 7/8 偏移 + 残余 `kv_write_rem_bytes`（`D=64` 仅 2 种奇偶态 × 4 桶静态程序覆盖 448 token）。
  - **20-bit `cmd_id_dep` 硬件上限与深层编码器自动分块（实硅排障教训）**：CV84X6 硬件 `cmd_id_dep` 为 20-bit（上限 `1,048,575`）。32 层 1280-dim 20-head 音频编码器在 4 核下每核约 `~384k` 条 BDC 指令可单次启动，但单核（`CV84X6_CORE_LIST=0`）超 `1.5M` 条会触发 20-bit 计数器回绕导致 TPU协处理器死锁与 mailbox 超时。在编码器构图循环中按 `400k` 阈值自动切分 `std::vector<StaticProgram>`（共享常驻 `act_ion`，小模型与 4 核保持 1-Launch 零开销，单核深层编码器自动分 4–6 段安全执行），实硅验证 1/2/4 核 `mbox timeout = 0`。
  - **无损 `Q5_0` 在线重排（`repack_q5_0_to_dq2`）**：`K % 256 == 0` 时无损打包为 5-bit split-plane `W5-g32`（`K % 256 != 0` 如 `K=384` 时无损回退 `W8-g32` + 2B 对称 scale），并多线程并行重排；`ggml_conv_1d` 产生的双 `F16` 输入 `MUL_MAT(IM2COL, F16)` 与 `GGML_OP_CPY`（`ggml_cast`）均须在 `supports_op()` 显式放行。实硅 `large-v3-turbo-q5_0` 32 层编码器 + 4 层解码器与 CPU 参考逐词/时间戳完全一致，`fallback=0`。
- **[2026-12-22 / PR #52 P0.2 双向 Encoder + 门控 `shortconv` + 并行 Dense+MoE + `embd_norm`/SWA 双 RoPE]**
  - **双向 Encoder 图切分与末层裁剪**：上游 `bert.cpp` 存在两类易触发回退的结构——(1) 1D F32 宿主常量权重 `token_types.weight` 经 `VIEW` 与词嵌入相加；(2) 末层注意力残差 `ADD` 的双输入被对称包在 `GGML_OP_GET_ROWS(..., inp_out_ids)` 中提前裁剪。在 `supports_op()` 精确放行极小 1D F32 `ADD` 并在 `match_bidir_encoder_graph` 剥离对称 `inp_out_ids` 裁剪后，BGE-M3 与 Nomic-Embed-v1.5 实现全图 `fallback=0`，涵盖非因果 2D 掩码 1/2/4-core FlashAttention、LayerNorm/RMSNorm、Post-Norm/Pre-Norm/Sandwich、绝对位置嵌入/RoPE/双 RoPE SWA、Plain MLP/GLU/Split-GLU 及 `CLS`/`MEAN`/`LAST`/`RANK` 池化 + L2 归一化（`B=1..8` 实硅余弦 `>= 0.999`、`1024 MiB` 投毒逐位一致）。
  - **`head_dim=64` 奇数 KV 槽位 256B Tag 对齐陷阱**：LFM2 等 `head_dim=64` 架构的 BF16 单槽位跨度为 `128 B`，奇数槽位 `raw_shift % 256 == 128`；若直接传入 `MultiFullnetRequest` 绑定基址会触发 TPU协处理器 `mbox job timeout hwq 7`。统一将绑定基址向下对齐 `raw_shift & ~255ULL`，把余数 `sub_256_off = raw_shift & 255ULL`（仅 `0`/`128` 两种状态）折入 KV 写偏移并纳入指令缓存键，彻底消除挂死并支持任意 `n_seq` 多流 Tag 偏移复用。
  - **并行 Dense + Sparse MoE 双分支 FFN 与单 Norm 共享专家优先级**：纯 DAG 拓扑匹配器 `match_parallel_dense_moe_ffn`（独立 4-norm + scaled router norm + SwiGLU/GeGLU，覆盖 Gemma 4 / MiniCPM5 / MiniCPM-V-4.7-1B 类并行双分支结构）必须排在传统单 Norm `match_moe_ffn` 之后，确保既有 MoE + Shared Expert 架构零回归；配套 1/2/4-core 发射器 `emit_parallel_dense_moe_4core` 通过 G2 `verify_cmd_buffer` 与 G3 虚拟 NaN 投毒仿真验证。
  - **无权重 `embd_norm` + SWA 双 RoPE 协同**：扩展图结构指纹覆盖 `embd_norm`/`logit_scale`、RoPE 全参数（`mode`/`n_dims`/`freq_base`/`freq_scale`/`ext_factor`/`attn_factor`）与非共享 `kq_mask` 域区分，杜绝 SWA/Global 混合注意力与 EmbeddingGemma/Gemma 4 类结构的缓存键冲突。
- **[DiT 与 VAE/UNet 2D 通用原语（`jit_diffusion_2d`）]** 新增 10 项 1/2/4 核通用原语（AdaLN-Zero、Gated Residual 含 `tanh` 变体、2D/3D 多轴 RoPE 含交错与 NeoX 半分、任意头数 Joint/Cross Attention、GroupNorm2D+SiLU/GELU、NCHW↔NHWC 布局变换、硬件 3D 跨步 GDMA 2D IM2COL、稠密 BF16/量化 DQ2 Conv2D、Nearest/Bilinear Upsample2D、单发射 Fused ResNet2D）：
  - **任意头数与 1-Head VAE 切分**：DiT 存在非 4 整除头数（如 30-head 按 `[8,8,7,7]` 分核），VAE `AttnBlock` 为 `n_heads=1, S=4096`；当 `n_heads < num_cores` 时自动切换为 Query 序列分片，统一复用在线 FP32 Softmax FlashAttention 与精确尾部 `-1e9` 掩码（且将输入 `-inf` 掩码钳位到 `-1e9f`，杜绝全掩蔽 tile 出现 `(-inf)-(-inf)=NaN`）。
  - **2D IM2COL 硬件步幅与非对称 Padding**：每核用 9 条 3D 跨步 `GDMA_tensor`（3×3 每 tap 1 条）直接从 NHWC 写到目标列偏移，配合前置零填充防脏显存 NaN；`1×1` 卷积自动绕过 IM2COL 直连 4 核 GEMM；大分辨率按 `tile_oh` 分片将 ION 临时显存严格封顶在低水位。
  - **实硅多核 `MsgSync` 轮转与大序列 Q 分块发射铁律**：在 `2-core [0,1]` 实硅测试中定位到两类多核硬件死锁/超时根因：（1）复合原语（`emit_conv2d_4core` / `emit_resnet_block_2d_4core`）在相邻阶段间连续发射相同 `msg_id` 的背靠背 `MsgSync` 屏障会触发计数器竞态，须在单次复合发射流内使用轮转槽位 `next_msg()` 并移除无间隔冗余首屏障；（2）大空间序列双向 FlashAttention（如 `S=4096, H=8` 在 2 核单次全展开会产生 `797K` 条 BDC 描述符、1 核 `1.6M` 条并触发 `cmd_id` 溢位与 10 秒 `mbox job timeout`），通用解法是在分发层按 `heads_per_core × q_tiles × kv_tiles <= 3072` 自动对 Query 维分块发射（将单次发射严格封顶在 `< 145K` BDC / `< 1 s`，对 `S <= 1056` 仍保持 1-Launch 零开销），同时在 `launch_sync` 捕获上严格区分参数异常与硬件运行期异常，做到 `fail-fast` 零重试雪崩。
  - **权重缓存与缓冲释放联动**：`--offload-to-cpu` 场景下后端缓冲会被频繁释放复用，须在 `buffer_free` 钩子中按 `owner_buf` 立即回收 `SdRuntimeState::weight_cache`，既杜绝地址复用命中旧权重，也防止跨模型切换时 ION 累积驻留。
  - **全量验证**：全部 10 项原语已通过 G2 `isa_verifier`、G3 `IsaEmulator` 静默 NaN 投毒、Host Release/ASan 13/13 与实硅 13/13 验收；实硅端到端跑通 SD 1.5 F16（`4c/2c/1c` 全部 0 超时）与 Z-Image-Turbo Q4_K_M + Qwen3-4B + Flux AE（`4c/2c`），且均通过 `CV84X6_POISON_ION_MIB=1024` 逐位一致验证。
- **[2026-12-26 / 多层深层特征注入 VLM（DeepStack）与前缀缓存 DiT + 16× RGBA VAE 通用适配及无损加速]**
  - **VLM 多层特征注入（LLM + 分段 ViT）**：(1) LLM 端匹配 post-FFN `ADD(l_out, VIEW_2D(inp_embd_root, H, M, stride, off>0))`，在 `unwrap_single_view` 保留改变宽度的跨步 `VIEW_2D` 并自动识别纯文本右侧零填充 `GGML_OP_PAD`（零开销短路），文本与多模态全图 `fallback=0`；(2) ViT 端在 `match_vision_vit_graph` 遇到多分支特征引出点（`ext_uses > 2`）时自动切分 `VitStack`（避免跨分支收集失败导致后段注意力回退 CPU），并将 `try_match_mlp` 的行数 `M` 固定取自 `RESHAPE` 后张量（`ggml_nelements(inp_shaped) / in_dim`）且仅剥离零偏移连续 `RESHAPE/VIEW`（杜绝跨形状重排引起的行数翻倍越界），实现 27 层 ViT + 3 路深层投影全融合（单图编码 `17.2 s → 1.26 s` 冷 / `0.83 s` 热）。
  - **前缀缓存 DiT 与 16× 因果 RGBA VAE 通用融合及三大防坑铁律**：(1) `FusedConv2D` 吸收互逆 `SCALE(1/s)→CONV_2D→SCALE(s)`、非对称空间零 `PAD` 与 `[W,H,1,C]→[W,H,C,1]` `RESHAPE`，`sd_weights` 补齐 `BF16` 快速打包，`match_adaln` 支持 `SCALE_BIAS(s,1,1)` 与无权重 `LayerNorm`；(2) `has_deferral_hazard` 在 `merge_all()` 中做基于实际已认领 NPU 生产者的不动点校验（消除过严判定导致的 UNet `FLASH_ATTN_EXT` 退化）；(3) 凡 `sd_ops`/`sd_transformer` 通过 `fetch_tensor_as_f32_flat` 读取可能由上游 NPU 算子动态生成的 1D 调制张量（`norm_w`/`adaln_scale`/`gres_gate`）前，必须先调用 `pool.prepare_cpu_read()`，根除读取脏 `ResidentBf16Pool` 未物化缓冲造成的静默错算；(4) `JointAttention` 剥离 `K/V` 临时 `GGML_OP_CPY(F32→F16/BF16)` 须校验非 `OUTPUT`/持久化缓存，并支持剥离 `V` 端 `RESHAPE←CPY←PERMUTE(0,2,1,3)` 直读 token-major 常驻 BF16；(5) `match_standalone_rope` 必须排在 Pass 1c（`LayoutTransform2D`/`Elementwise2D`）之前且吸收前置 `CONT(PERMUTE(0,2,1,3))`，实现 `512×512` 稳态步耗时 `8.97 → 1.23 s/it`（`7.1×` 逐像素无损加速，`PSNR=inf`），并通过 `CV84X6_POISON_ION_MIB=1024` 逐字节一致验证。
- **[2026-12-26 / 异构 SWA + 并行 Dense/Sparse MoE 端到端接线与双缓冲 RMSNorm 缩放排障]** 现象：并行 Dense+MoE 架构（如 5:1 SWA+Full、E128/k8、`ef=704`、`FFN=2112`、`GeGLU`、`MUL_MAT_ID src[3]` 专家输出缩放与 `1/sqrt(H)` 路由前归一化）在首次实硅验收中出现 `1-core` `M>=8` 输出损坏且 `4-core` `M=512` 困惑度偏高近 2 倍，但 `M=6` 跨核完全一致 -> 根因：`emit_rmsnorm_4core` 在 `max_m >= 8` 时切入双缓冲 16-lane 快速路径，该路径遗漏了 `weight_scale != 1.0f`（导致路由输入被放大 `sqrt(H)` 倍、Softmax 退化为近似硬 one-hot）、`has_weight=false` 与 `out_row_stride_elems` -> 通用解法：① 在 `src/backend/multidomain_moe.cpp` 补齐 `pmoe_decode`（1-Launch 片上路由，Tag 30 `kTagPmoeAux` + 路由有限性守卫）与 `pmoe_prefill`（波次切分 + `select_k` + `post_cmds` 尾部融合，Tag 16 `kTagPmoeRouter`）；② 在 `ggml_graph_plan` / `capabilities` / `fallback_matrix` / `moe/weights` / `jit_moe` 全链路支持 `GGML_OP_MUL_MAT_ID` `src[3]`（per-expert/标量 F32 缩放无损折入归一化路由权重）、`GluAct`（`Silu`/`GeluTanh`/`GeluErf`）转置 LMEM 计算及面向 `704`/`2816` 维度的整除优先 tile-N 选择；③ 补齐 `emit_rmsnorm_4core` 双缓冲路径对 `weight_scale`、`has_weight=false` 与自定义输出步幅的处理，并在 `test_jit_bidir_shortconv` 新增 `max_m >= 8` 1/2/4 核 G2+G3 回归单测 -> 验证：Host GCC/Clang/ASan+UBSan+LSan（23/23）、G4 E2E、上游 6 套件插件 CI 与实硅 `1/2/4-core` 逐字节 SHA-256、`1024 MiB` 投毒、配对 PPL 与 `fallback=0` 全部通过。
- **[2026-12-26 / 门控 `shortconv` + 稀疏 MoE 混合架构统一接线与 `head_dim=64` 256B KV 写对齐]** 现象：40 层门控短卷积（`L_cache=3`）与 GQA（`head_dim=64`，单 KV 槽位 `128 B`）交替、前导 Dense + 38 层 `E64/k4` `SIGMOID + exp_probs_b` 稀疏 MoE 混合模型，原先因 MoE 执行器未接 `is_shortconv`、`MoeProgramKey::relative` 仅按 64B 对齐以及 MoE 路径未拆分奇数 KV 槽位 `+128 B` 余数，无法进入单启动融合路径 -> 根因与通用解法：① 将 `shortconv` 统一接入 `TransformerLayerConfig`（`emit_layer_inputs` 发射 `in_proj -> emit_gated_shortconv_4core -> out_proj` 并跳过 FA/O-proj）、`MoeAuxPack` Tag 13（转置 time-major `shortconv.conv.weight`）与 `RecurrentBatch::prepare_shortconv`（校验 256B 槽位步幅并复用 `RecurrentMove` 同步多流状态），在 `MoeRequest::run()` 的 `eligible_moe_cb_decode` 守卫中要求 `sc_n_seqs == g.M`（防止单序列 `M=2..8` 提示词误入 CB Decode），并保持 `SingleMoeMetaCacheEntry` 的 `shortconv` 快路径与 GDN 对称（仅 `!shortconv_s_copy` 时命中且对单槽 `cell=0` 回退完整清零）；② 将 `MoeProgramKey::relative` 对齐提升至 256B，并在 `GqaAttentionConfig` / `TransformerLayerConfig` / MoE `gather`/`expert_union`/`prefill`/`profile` 全路径将 KV 写绑定基址按 `& ~255ULL` 向下对齐、余数 `kv_write_sub256_offs[s]` 折入描述符偏移与缓存键；③ 实硅深度 `E64/k4` `SIGMOID + exp_probs_b` MoE 存在约 `188×` 激活离群值（`max_abs≈163.5` vs `rms≈0.87`），BF16 激活无 256 元素分块压制，在 WikiText-2 配对评测中 NPU 困惑度持续优于 x86 `Q8_K` 激活参考（`16.64` / `NO_K_OUTER 16.81` vs CPU `17.01`），且经实硅独立验证 `K=11776, N=2048, W6` `k_outer` 开关余弦 `0.999996`（1-ULP BF16） -> 验证：Host GCC/Clang/ASan+UBSan+LSan（23/23）、G4 E2E、上游 6 套件插件 CI、G6 合规与实硅 40 层 `24B-A2B`（`fallback=0`、`pp512 1723 t/s`、`tg128 58.66 t/s`、`B=8 S_TG 114.33 t/s`、`llama-server -np 8 -cb` 8 路同质/错峰异质零串扰、`1/2/4-core` 与 `1024 MiB` 投毒 100% SHA-256 一致）全部通过。
- **[2026-12-26 / 四芯 TP=4 低 KV 头数（`n_kv_heads < n_ranks`）、K-quant 亚超块 RowSplit 与 MoE `C2C=0` 路由缓冲修复]** 现象：4 芯 `TP=4` 在 `n_kv_heads=2, head_dim=256`、`ffn_exp=512` 且 `ffn_down_exps=Q5_K` 的稀疏 MoE/HC 架构上出现 3 处缺陷：① HC+QSA 路径直接抛出 `GqaAttentionConfig: n_kv_heads must be > 0 and divide n_heads`，普通 MoE 路径则静默用默认 `n_kv_heads=4` 越界读；② `ffn_gate_exps`/`ffn_up_exps` 被 4 路 `ColSplit` 至 `128`，而 `ffn_down_exps` 因 `K/4=128 < 256` 回退 `Replicated`（`512`），导致 `gate.N != down.K` 静默越界与单卡权重翻倍；③ MoE `TP` `C2C=0` Prefill 中所有 rank 发射了 `emit_router_with_select`，但仅 rank 0 分配了 `router_ion`，非 0 rank 向物理地址 `0x0` 写入路由分数 -> 通用解法：① 在 `MultiBufferState::finalize_layout` 与 `DeviceContext::tp_kv_group_rep` 实现通用 GQA KV 头组复制（`kv_group_rep = n_ranks / n_kv_heads`，如 `n_kv_heads=2, n_ranks=4` 时 rank 0/1 共享 KV head 0、rank 2/3 共享 KV head 1，权重与 KV 缓存同步映射）；② 在 `sharding_rules.cpp` 与 `weights.cpp` 新增 `k_divisible_for_sub_block_row_split` 与 `repack_and_upload_row_k_slices`，对 `K % 256 == 0 && K/n_ranks % 32 == 0` 的 `Q4_K`/`Q5_K`/`Q6_K`/`IQ3_S` 单次解包至单平面无损 `DQ2`（`W4-g32` / 无损 `W8-g32`）后按 rank 切分，并在 `finalize_layout` 增加 `ffn_down` 与 `ffn_gate`/`ffn_up` 成对回退不变量；③ 在 `tp_exec.cpp` 的 `!use_c2c_prefill` 路径将 `emit_router_with_select` 收敛至 `r == 0u` -> 验证：Host Release `-Werror`、ASan/UBSan/LSan、G4 E2E、G6 合规与 25 符号 ABI、`test_multi_sharding` 以及 `n_kv_heads=2 + Q5_K K=512` 合成 MoE `full_cpu` 6 拓扑（含 64 MiB 投毒与 `TP=4 C2C=0`）PPL 零回退全部通过。
- **[2026-12-26 / 逐头标量 `attn_gate`、融合 `wqkv` 嵌套 `view_offs` 与 KV-shared MTP 尾层裁剪匹配]** 现象：① 独立 `attn_gate_w` 原匹配仅接受 `{H, n_head * head_dim}`，且 `wqkv` 经 `ggml_view_2d(ggml_view_3d(qkv, off), 0)` 写入 KV 时，若沿 `src[0]` 累加 `view_offs` 会将 `ggml` 已扁平化到根的 `view_offs` 重复累加两次导致失配；② 外部 KV 共享 MTP 草稿图在 `M > 1` 尾层 `inp_out_ids` 裁剪（如服务预热 `M=2, n_out=1`）时，`match_mtp_graph` 调 `match_transformer_llm_graph(..., max_node_idx)` 前缀切片中 `has_lm_head/has_output_norm` 均为 `false`（`out.n_outputs == 0`），导致尾层裁剪检查失败并被独立 LLM 路径误收且因全层 `kv_owner_layer < 0` 崩溃 -> 通用解法：① 纯 DAG 形状识别 `[head_dim, n_head, M'] * [1, n_head, M']` 广播门控，经 `emit_ar_bcast_w` 融进 decode/split-K/prefill 全路径，并在 `view_offset_to_producer` 中对 view 节点优先沿 `view_src` 追溯避免 `view_offs` 重复计数；② 在 `match_transformer_llm_graph` 前缀切片下按 `crop_attn->ne[0]` 校验（同时保留 `expected_out == 0` 以兼容 `n_outputs == 0` 的多 ubatch 预填充），并对 `max_node_idx < 0` 拒绝存在未解析外部 `kv_shared`（`kv_owner_layer < 0`）的独立匹配 -> 验证：G2/G3 NaN 投毒仿真、`test_ggml_backend`、`test_jit_mtp`、Host 三套构建 + G4/上游 6 套件 + G6 合规及双款实硅（36L 融合 QKV 逐头门控 3:1 SWA 与 60L 30.7B + 4L 外部 KV 共享 MTP，1.71x–1.85x 加速）全项零回退通过。
- **[2026-12-26 / Conformer 编码器 + RoPE/QK-Norm 交叉注意力解码器 + 精确 FP32 STFT-Mel 前端零回退融合]** 现象：48 层 Macaron Conformer 编码器（5 级 Conv2D/DW2D 下采样 + `kernel=9` 深度可分离卷积 `GGML_OP_SSM_CONV` + QK-Norm/NeoX RoPE 自注意力）与 8 层 RoPE/QK-Norm 交叉注意力解码器接入时暴露 4 类通用问题：① `capabilities.cpp` 将 `GGML_OP_SSM_CONV` 核宽硬限制在 `<= 8`，导致 `kernel=9` 被拆成 97 段回退 CPU；② 绑定词表 `token_embd.weight`（`Q8_0`）加载时已被原地重排入 `repacked_map`，解码器若直接 `read_raw` 会读到 DQ2 重排字节；③ 上游音频预处理 9 节点 STFT 功率谱 + Mel 滤波器组图（`VIEW->CONT->MUL_MAT->SQR->ADD->MUL_MAT->SCALE`）与 `llama_encode` 含死分支的 `CONT` 透传图会产生 2 个小图回退；④ 16-lane NPU（`kNpuNum=16`）上 `c=32` 的 FP32 LMEM 张量占 `div_up(32, 16) = 2` 行/lane，必须用 `lmem_tensor_bytes()` 计算偏移防覆盖 -> 通用解法：① 将 `GGML_OP_SSM_CONV` 支持宽度放宽至 `<= 64` 并补充 `width=2..9, 15` 奇偶性单测；② 新增纯拓扑匹配器 `match_stft_mel_graph` / `match_conformer_encoder_graph` / `match_rope_encdec_decoder_graph`，以及 1/2/4 核原语 `emit_conv2d_dw_4core`、`emit_conformer_dw_conv_4core`、`emit_scaled_residual_add_4core`、`emit_permute_chw_to_hcw_4core`、`emit_stft_mel_f32_4core`（精确 FP32 `MM2_NT` + `AR_MUL/ADD` 零中间写回）；③ 解码器词表查找统一走 `fetch_tensor_as_f32_flat` 透明兼容重排权重，并对 `embd_enc` 做全内容 128-bit 哈希持久化复用 Cross-KV 缓存；④ 48 层长音频程序自动触发 20-bit `cmd_id_dep` 分段发射 -> 验证：GCC/Clang/ASan 23/23 CTest、G4 E2E、上游 6 套件、AArch64 `-Werror` 与 G6 合规全绿；CUDA 全链路仿真器中英 5s/15s/30s 6 组样本 `fallback=0`，编码器 Cos `0.9986–0.9998`，端到端相对 CPU 参考 `WER/CER = 0.00%`，1/2/4 核动态切核与 1024 MiB ION 投毒 100% SHA-256 逐字节一致。
- **[2026-12-26 / 双向 T5 相对位置偏置、3D 逐帧调制与 CausalConv3D、以及 `match_linear` 动态 `M=1` 残差误吸为静态偏置修复]** 现象：① 轻量 Flow-Map DiT 在双时间步嵌入（`image_vec = time_in(t) + ref_time_in(target)`）场景下，输出图像呈周期网格失真（vs CPU 仅 8–11 dB）；根因在于 `match_linear` 吸收单行 `GGML_OP_ADD` 时未校验 `src[1]->op == GGML_OP_NONE && is_static_weight_buf(src[1]->buffer)`，将动态计算出的 `M=1` 激活张量 `ref_vec` 误判为静态 bias，而 `SegmentRun::linear()` 读取 `seg.bias` 前未调用 `pool.prepare_cpu_read`，直接从 GGML 缓冲读出未物化脏数据污染全部 AdaLN 调制向量；② T5 双向编码器使用分头二维相对位置偏置（`[S, S, H, 1]` 经 `ADD` 注入注意力 logits）、视频 3D DiT 使用逐帧 3D AdaLN/GatedResidual（`[H, S_f, T, 1]`）、视频 3D VAE 使用非对称因果填充 `PAD + IM2COL_3D + MUL_MAT + bias + SiLU` -> 通用解法：① 在 `sd_plan.cpp`（`match_linear` / `match_conv_transpose_1d`）严格约束偏置吸收仅匹配 `op == GGML_OP_NONE && is_static_weight_buf(buffer)`，并在 `sd_transformer.cpp` 偏置读取前补充 `pool.prepare_cpu_read(seg.bias)` 防御；② 在 `jit_bidir_shortconv` / `bidir_plan` / `sd_plan` / `sd_ops` / `sd_convolution` 补齐双向 2D 相对位置偏置注意力、逐帧 3D AdaLN/GatedResidual 与 CausalConv3D 纯拓扑融合原语 -> 验证：Host GCC/Clang `-Werror`、ASan+UBSan+LSan、G4、上游 6 插件与双 ABI 交叉编译全绿；双星实硅验收全链路 `fallback=0`，图像/视频输出对照同板 CPU 分别达 `39.18–39.98 dB` / `31.45 dB`（SSIM `0.9946–0.9983`），`1024 MiB` ION 投毒与 `1/2/4-Core` 切核一致。
- **[2026-12-26 / 循环权重共享 Loop Transformer、无损 NVFP4（`group_size=16`）、深度残差混合槽位活性与长上下文指令缓存]** 现象：① `GGML_TYPE_NVFP4`（`T40`，64 权重 / 4 个 UE4M3 缩放子块，即 `group_size=16`）在 `emit_dq2_matmul_4core` 启用 `preload_all_scale_zp && sym_zp_bf16` 时误进入 2B->4B `(scale<<16)|zp` 展开分支，导致 FP4 LUT 缩放步长错位（余弦骤降至 `0.50`）；② 循环权重共享图的深度残差混合（`attn_res` / 跨轮 `msg_query`）做物理隐状态槽位复用时，若按历史生产者列表重复检查 `last_use[p] < iv`，已死亡旧生产者会误释放被新生产者复用的同一槽位，造成原地覆盖；③ 无 RoPE 索引相对位置偏置注意力（`src[4]` 零 sink + `src[6]` 偏置表 + `src[7]` 索引）与 `n_outputs=0` 首半块 PPL 预填需要全图融合执行器同时支持多 KV 域（SWA/Full）与可选输出头跳过；④ 长序列多块预填（如 `pp2048`）中若对每个 `(visit, kv_bucket)` 一次性预填程序分配独立 `StaticProgram` ION 并使用小 `max_bucket_tm=16`，会导致每专家权重重复加载反量化且仿真器/固件按 `phys_addr` 索引的指令解码缓存持续累积（内存线性攀升直至 OOM） -> 通用解法：① 无损复用 `kSymZpMxfp4` 4-bit FP4 LUT 与 2B BF16 缩放通道（`group_size=16`），在 `emit_dq2_matmul_4core` 中屏蔽 `is_nvfp4` 的 4B 预展开并保持 `q_elem_b = 2`；② 在 `match_loop_transformer_graph` 中改用显式 `slot_owner[s]` 记录每个物理槽位当前占用者，仅当 `last_use[slot_owner[s]] < iv` 时释放，并在单测中做生产者 ID 活跃性不变量断言；③ 抽象 6 个纯拓扑 1/2/4 核 JIT 原语（`emit_l2_clip_4core`、`emit_depth_mix_4core`、`emit_loop_control_blend_4core`、`emit_residual_shortconv_4core`、`emit_rel_bias_fa_4core`、`emit_situ_moe_{decode,prefill}_4core`）及 `src/backend/loop/execute.cpp` 模型级去重辅包，支持 `n_out=0` 状态更新与 `timing_only` Tag-11 路由器合成；④ MoE 解码与预填启用 `(w_addr[2], q_addr[2])` 双缓冲 `parallel_begin/end` 重叠 GDMA 与 TIU，预填 `max_bucket_tm=128` 配合 `u8q/dq` 与 `SiTU` 暂存复用、批处理 `emit_loop_control_blend_4core`（`c = tb * 16`）以及固定槽位复用动态指令 ION 缓冲（`launch_dynamic_cmd`），使解码速度与长预填内存占用同步最优（`pp2048` 内存恒定 O(1)） -> 验证：`test_jit_loop`（含 G2/G3 投毒、1/2/4 核逐字节一致与 `MatchLoopGraph` 槽位活性单测）、GCC/Clang `-Werror`、ASan+UBSan+LSan、G4、上游 6 套插件、AArch64 交叉编译、G6 合规门禁与真模型全链路仿真验收全部通过。
- **[2026-12-27 / 仿真先行多流门禁固化：非统一 KV 多流打包越界修复、实硅 A53 发射调优与仿真/实硅误差边界标定]** 现象：采用「无 EVB 全链路仿真先行」完成单流闭环（`fallback=0`、Logits/单流 PPL、`1024 MiB` 投毒、`1/2/4-core` 全过）后迁至实体 CV84X6 EVB，暴露两类共性差异：① `inkling2_loop` 在多 chunk 打包 `llama-perplexity`（上游默认 `n_seq_max=4`、非统一 KV `k_cache->ne[2] > 1`）中困惑度骤升至 `2067.75`（CPU 参考 `9.3489`）；② 实硅 `pp512` 初始仅 `27.06 t/s`（低于仿真 `timing_only` `126.9 t/s` 达 `4.7×`），而同步实硅对照 48L Conformer `encode` 仿真误差仅 `1.07×–1.12×`、8L 小解码器存在 `1.6×–1.7×` 偏差，且两类架构峰值 ION 仿真误差均 `< 4.5%`（`3.46%–4.35%`） -> 根因与通用解法：① 多流打包时 `k_idxs` 编码为 `strm * max_seq + loc`，原 `emit_rel_bias_fa_4core` 未按 `max_seq` 拆回 `(strm, loc)` 并叠加 `kv_read_stream_stride_b` 导致跨流 KV 寻址错位，在 `src/backend/loop/execute.cpp` 与 `src/jit/jit_loop.cpp` 补齐流偏移拆分与隔离校验后彻底修复；② 仿真器 `timing_only` 仅建模 NPU 9 引擎周期、不含板端 ARM Cortex-A53 动态构图/重复申请指令 ION/串行发射开销，经将静态相对偏置表提升、持久化复用 `dyn_cmd_ion` 并改为 4 核并行发射后，实硅 `pp512` 提升 `2.60×`（`27.06 → 70.20 t/s`）；③ 将**多流 `llama-batched-bench`（`-npl 1,4[,8]`）与多 chunk 打包 `llama-perplexity`（`-c 128 --chunks 2`）**正式固化为仿真阶段强制门禁（[AGENTS.md §5.1](../../AGENTS.md)），并明确仿真器信任域（功能/精度/`fallback=0`/投毒/峰值 ION `< 4.5%`/静态大图 `±12%`）与 EVB 终验兜底域（A53 主机侧瓶颈与最终性能标定） -> 验证：修复后实硅打包 `llama-perplexity` 恢复 `9.4399`（vs CPU `9.3489`），`llama-batched-bench` 多流零串扰，文档与规则更新通过 `git diff --check` 与 `tools/ci_compliance_check.sh --mode pr`。
- **[2026-12-28 / 纯拓扑 Post-RoPE QK-Norm 与 MoE BF16 共享专家 / BF16 `lm_head` 全图融合]** 现象：① 部分 GQA 模型在注意力子图中先执行 `ROPE(Q/K)` 再对旋转后的 Q/K 执行 `RMS_NORM * attn_{q,k}_norm`（对角缩放权重与 RoPE 不交换），原有图匹配仅识别 Pre-RoPE QK-Norm 导致整图回退；② 部分量化 MoE 模型（如首层 Dense + 47 层 E128/k8 MoE）将路由专家保持为 `Q4_K/Q6_K`，而把 `shexp` 共享专家与 `output.weight` 保持为原生 `GGML_TYPE_BF16`，原有 `resolve_moe_layer_weights` 与 `lm_head` 解析仅查询 `repacked_map` 且 `jit_moe` / `emit_dq2_fused_swiglu_4core` 假定 `bits <= 8` -> 通用解法：① 在 `src/ggml_graph_plan.cpp` 按纯拓扑匹配 `ROPE -> RMS_NORM -> MUL(norm_w)` 置位 `qk_norm_post_rope`，并在 `emit_gqa_attention_4core`（含 Decode/Prefill/Split-K 路径）按标志位将 Q/K RMSNorm 切至 RoPE 之后执行；② 新增 `resolve_head_weight_meta` 与 `resolve_moe_layer_weights` 的原生 BF16 分支（`bits = 16`，直接取统一权重 Buffer 偏移）；在 `jit_matmul.cpp`（`emit_dq2_fused_swiglu_4core`）与 `jit_moe.cpp`（`plane0_k_bytes`、`emit_moe_routed_rows`、On-Chip/Zero-Bubble/EP/Legacy Decode、Prefill 桶模板与独立共享专家路径）当 `bits == 16` 时直接以 `2*K` 字节 DMA 载入 BF16 权重、跳过 `scale_zp` DMA 与反量化并直接送入 `sMM2_NT` / `emit_bf16_matmul_4core`（0 模型名硬编码） -> 验证：新增 `test_isa_verifier_emu` 中 `post_rope_qk_norm_gqa_124_core` 与 `bf16_shared_expert_moe_124_core`（1/2/4 核 + 虚拟 NaN 投毒）及 `test_ggml_backend` 图匹配单测；GCC/Clang `-Werror`、ASan+UBSan+LSan 25/25、G4、上游 6 套插件、G6 合规门禁与两款多语种翻译模型实硅验收（`fallback=0`、`1/2/4-core` 及 `1024 MiB` 投毒逐字节一致、`pp512=1342.75 / 1129.00 t/s`、`tg128=21.76 / 34.04 t/s`）全部通过。
