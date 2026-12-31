---
name: performance-optimization
description: CV84X6 4 核 NPU 性能优化方法论、已验证正向提速范式与已证伪负向对照避坑录
---

# CV84X6 性能优化实战指南

本技能沉淀 `cv84x6-gguf-jit` 在 CV84X6（BM1684X2）上达成单流、1–8 路连续合批、Sparse MoE、多模态 ViT 与 Hybrid 长上下文极致性能的实战打法，以及**实测无效/反降速的负向教训**。

优化提交、同步或缓存时，按[代码编写规范](../coding-standards/SKILL.md)确认资源生存期和失败处理，再用[后端执行与扩展指南](../coding-standards/references/ggml-backend.md)中的反例验证失效与重绑。

---

## 1. 铁律：先算 Roofline，再看微秒瀑布，最后写代码

1. **物理带宽上限**：CV84X6 理论 DDR 峰宽 **`136.53 GB/s`**（128-bit × 8533 MT/s）。
2. **先算理论极限**：优化任意 Decode/Prefill 路径前，先按每步实际读取的权重字节 + KV 字节 + 激活读写字节计算理论带宽时间下限 `T_bw = Bytes / 136.53 GB/s`：
   - 若实测带宽利用率已达 `75%–85%+`，继续压单算子微指令收益极低，应立刻把重心转向**降低每次发射的同步往返次数**、**提高小批量权重复用**或**减少无谓 DDR 中间落盘**；
   - 若实测远低于带宽墙，用微秒级分段打点（Host 填指 / `MULTI_FULLNET` 发射同步 / 单层 Attention / FFN / MoE 路由 / 采样）定位真正大头，绝不拍脑袋盲改。
3. **正式基准测试纪律**：
   - 性能数据必须在**关闭 `CV84X6_POISON_ION_MIB`**、关闭调试回读探针、明确标注 `--cache-ram 0` 与原生二进制版本的前提下测得；
   - 严禁以有损降精度换取吞吐数字。

---

## 2. 已验证的高收益通用正向优化范式

### 2.1 消除 Host-NPU 同步发射往返（Launch Overhead 压榨）
- **背景**：每次 `sg_api_multi_fullnet` 同步提交往返开销约 `~200–250 us`。在 40 层 MoE 模型上，若每层回 ARM 侧读取路由 ID 再重发一次，仅 41 次同步往返就会吃掉 `~9.35 ms/tok`（占整步 30%！）。
- **通用解法**：
  - **片上精确迭代 Top-K + 硬件 `GDMA_gather` 1-Launch 解码**：在 NPU 侧直接完成路由器 Top-K 选择、专家地址查表与权重搬运，将整步发射次数从 `L+1` 次压降至 `1` 次（参见 `src/jit_moe.cpp`、`src/expert_gather.hpp`）；
  - **静态命令复用（`PatchTable` + `StaticProgram`）**：多步/多层结构相同但仅变地址或步长的子图，预编一次指令模板，运行期仅 patch 45-bit 地址与偏移，将 Host JIT 准备时间趋近于 `0`（参见 `src/static_program.hpp`、`src/moe_program.hpp`）；
  - **多步/长序列合并发射**：在 Qwen4 优化中将连续合批 NPU 发射次数压缩 **`8.08×`**，直接带来 `B=2/4/8` 连续合批 **`1.87× / 1.54× / 1.22×`** 净提速。

### 2.2 小批量（`M = 2..16`）权重复用与 64-Lane 转置 `sMM2`
- **背景**：Continuous Batching（`B=2..8`）或短窗口校验（MTP `K+1`）处于 Memory-Bound 到 Compute-Bound 的过渡区；若沿用 `M=1` 向量矩阵路径逐行循环，会重复读权重 `B` 次，吞吐几乎无法随并发线性放大。
- **通用解法**：对 `M <= 16` 的小批量矩阵乘采用**转置 64-Lane `sMM2` 分块策略**，单次加载权重同时服务全部 `B` 条流，配合 16 无冲突 KV Tag 与多流全重叠 FP32 Flash Attention，让 `B=8` 总吞吐相比单流实现数倍放大。

### 2.3 LMEM 原地融合与 DDR 往返消减
- **层间与算子内融合**：将 `RMSNorm -> QKV/GateUp`、`Residual Add -> RMSNorm`、`SiLU * Up -> Down`、RoPE + KV 写入尽可能留在 LMEM 内闭环完成，消除中间张量回写 DDR 再读回的 2 倍带宽浪费。
- **零 F32 往返输入与全栈 NEON BF16 采样**：直接承接 `GET_ROWS` 嵌入输出与采样链（`top_k`/`top_p`/`min_p`/`temp`/`dist`），避免 `llama.cpp` 在后端边界做多余的 `BF16 -> FP32 -> D2S -> S2D` 往返（参见 `src/sampling_prefix.hpp`、`src/bf16_neon.hpp`、`src/embedding_rows.hpp`）。
- **循环态紧凑化**：GDN/SSM 持久状态采用 3-Slot 环缓 + BF16 持久态（保留环境变量 `CV84X6_GDN_FP32_STATE=1` 作精度对照开关），兼顾无损精度与状态读写带宽减半。

### 2.4 量化无损压缩与多线程冷加载优化
- **2B 对称 Scale（`Q4_0` / `Q8_0`）**：对称量化零点恒为 0，重排时省略冗余常量 zero-point，在不改变任何 1 bit 数学结果的前提下直接削减 DDR 带宽读取量。
- **Prefill 零拷贝 + 64-Lane Scatter-Reduce（MoE）**：Prefill 阶段按激活专家分桶批处理，避免对每个 token 重复加载同一专家权重，同时在回写聚合时使用 64-Lane Scatter-Reduce。
- **Host 侧 0-ION 查表与冷加载**：
  - 超大低频嵌入表（如 PLE Engram）留在 Host 侧 `mmap` 0-ION 查表，使用 **8 线程排序去重查表 + 零分配 LUT 重排** 避免多线程随机页缺页竞争；
  - 配合 `CV84X6_LOOKUP_WARM_MIB` 与多线程分面重排，可将 35B MoE 冷加载时间从 `~33.6s` 压降至 `~20.5s`。

### 2.5 多模态 ViT 动态分辨率 1-Template 与同网格合批
- 将任意分辨率 ViT 统一为单一可 Patch 指令模板（1-Template），避免分辨率变化触发反复重编译；
- 多图同网格输入自动按 `B=4` 合批执行并流式加载 ION，显著压低多图 VLM 首字延迟。

---

## 3. 已验证负向对照避坑录（切勿重踩！）

以下方向均已在 CV84X6 真机上实测并被数据证伪，后续开发请直接绕行：

1. **SFU `Rsqrt` + 1-Step Newton-Raphson 替代现有归一化路径**：
   - **实测结果**：单步反而**变慢 `+18.9 us`**，且增加指令链复杂度与数值微漂风险；
   - **结论**：保留现有 16-Lane 精确 RMSNorm 融合实现，不改走 SFU 手写 NR。
2. **MoE Wave 0 并行切分不均导致 `/8` 气泡**：
   - **实测结果**：若专家分桶未按负载均衡调度或首波同步点设置过密，8 个激活专家在 4 核上会出现显著尾延迟气泡；
   - **结论**：MoE 优化务必核查 4 核实际工作量均衡度与同步屏障密度，切勿把串行小算子夹在专家 GEMM 之间。
3. **跨分组强行合并不同 FP16 Scale（如 `gs=32 -> gs=128` 有损折叠）**：
   - **实测结果**：虽可减少 Scale 字节，但本质是有损二次量化，会破坏无损底线与 PPL；
   - **结论**：**严格禁止**。仅允许零误差无损压缩（如对称格式省去常量零点）。
4. **对极小固定形状模型硬套动态 JIT**：
   - **架构判断**：当单模型计算量极小且固定形状时（例如极轻量 CV/OCR 小网络），图匹配 + 指令下发与同步往返占比远高于 NPU 实际计算收益；此类场景应先测算 Launch 占比再决定是否采用动态 JIT。
5. **固件入口 `sg_api_launch_cache_multicore`（真机 No-Go）**：
   - **实硅证伪**：在现网 CV84X6 固件（`SophonSDK 2.4` `libfirmware_core.so`）上，即使最小 1 核、`bdc_cmd_num=0`（单条 GDMA `DMA_tensor` + `chain_end`、无 `MsgSync`、间隔 10 ms）探测程序，第 0 次调用逐位通过，第 1–3 次即确定性卡死（`GDMA_id=0`、`GDMA_ctrl=0x4000`、10 s mbox 超时）；同一组描述符走 `sg_api_multi_fullnet` 连续运行零失败。
   - **固件反汇编根因**：`sg_api_launch_cache_multicore_ext` 无条件调用 `tpu_poll()` → `reset_rvti_state()`（软复位 `0x24509004` bit 7）后落回旧版 `nodechip_multi_fullnet_ext`，且遗漏 `tpu_set_base_msg_id`（破坏非零 `base_msg_id` 拓扑）；现网 `libbmrt.so.1.0` 对该符号亦零引用。
   - **结论**：**严格禁止**接入 `sg_api_launch_cache_multicore`；所有多核发射统一走标准 `sg_api_multi_fullnet`（`0x90000003`），通过零堆分配 `PreparedLaunch`、合并 ION `flush` 与 `kMaxInflight=8` 异步水位线压榨 Host/提交开销。

---

## 4. 增量性能优化记录（由后续 PR 自动追加）

> 每次完成性能优化（无论正收益还是负向证伪），请按 `- **[日期 / 主题]** 瓶颈定位 -> 优化手段 -> 同板 A/B 实测结果（含精度/投毒校验） -> 适用范围` 追加在下方。

- **[初始基线沉淀]** 汇总 PR #12–#45 跨 Dense / Hybrid GDN+FA / Sparse MoE / Qwen4 / ViT / 连续合批的实硅 Roofline 与消融结论。完整历史数据见 [docs/cross-architecture-performance.md](../../docs/cross-architecture-performance.md) 与 [docs/lossless-performance.md](../../docs/lossless-performance.md)。
- **[2026-12-22 / 全链路 TPU 指令发射效率根因剖析与避坑定论]** 瓶颈定位：单次 4 核 `sg_api_multi_fullnet` 同步往返 `~181–245 us` 并非 JIT 独有缺陷，而是 CV84X6 `ARM → bmlib → bmtpu.ko → TPU协处理器 Linux /bin/bmcpu → sg_api_multi_fullnet` 全栈固有架构税（静态 `bmrt` 100% 走同一 `0x90000003` 动态通道），量化构成约为：① TPU协处理器 `/bin/bmcpu` + `sg_api_multi_fullnet` 纯软件税 `~95–115 us`（`poll/read` + 无条件 `memset 8200B` + 10× 无条件 `vsnprintf` + 链表扫 + `2× malloc/free`）；② ARM SPI 213 线程化中断与睡眠唤醒 `~50–65 us`；③ 驱动非缓存 `ioremap` 逐 4B 写 shmem（`101 ns/word ≈ 39.5 MB/s`）`~15–55 us`；④ Host/驱动杂项与细粒度 `flush` `~18–37 us` -> 已证伪误区（切勿重查）：GDMA `DMA_tensor` 在 `tpu-mlir` 下同样是 `cmd_short=0`（96 B），CMD DDR 流量仅 `<0.1%` 权重；`bm_set_core_affinity` 仅初始化调 1 次；TPU协处理器固件无静态 `BM_API_ID_MULTI_FULLNET` 路径 -> 用户态零驱动改动的有效优化抓手：① 尽量减少同步切图并用 `launch_async()` 复用 `MBOX_DEPTH=16` 环形队列（可将连续发射从 `~230 us` 压至 `~103 us`）；② 合并 3× `rope_mask_ion.flush` 为 1 次、全路径复用 `payload_tpl` 并预留 8B 头部直调 `bm_send_api_to_multi_core` 绕过 `a53lite` 堆分配（单次稳省 `~8–20 us`）；③ 对 Qwen4 QSA 等动态多段路由可探索独立 `tpu_kernel_load_module_file_key` 控制 `.so` 或实硅评估固件内置零 `malloc` 入口 `sg_api_launch_cache_multicore`。
- **[2026-12-22 / PR #51 P1 `whisper.cpp` 实硅剖析与三项数据驱动优化（EVB 实测 A/B）]**
  - **优化 1：图派发顺序消除 O(N²) 视觉扫描空转（Decoder 提速 8.3x–10.9x）**：初版 `whisper-bench` 中 `base FP16` 解码高达 `23.92 ms/tok`，但 `CV84X6_WHISPER_PROFILE=1` 实测 NPU 仅 `1.58 ms/call`、`LD_PRELOAD` 插桩定位到 `22.2 ms/call`（93%）全部消耗在 `cv84x6_backend_graph_compute()` 中先于音频匹配运行的 `plan_vision_graph_segments()` O(N²) BFS 扫描。将严格互斥、`<1 us` 拒绝的 `Enc-Dec Decoder` / `Cross-KV` / `1D Conv` 匹配提前后：`tiny FP16` `decode` `11.67 → 1.40 ms/tok`、`base FP16` `decode` `23.92 → 2.19 ms/tok`、`batchd (B=5)` `4.96 → 0.44 ms/tok`。
  - **优化 2：零拷贝 `PendingLogits`（`vocab_stride`）消除 Prompt 全行回读（Prompt 提速 10x）**：`whisper-bench` `M=256` 提示处理中，`whisper.cpp` 仅通过 `ggml_backend_tensor_get` 读取最后一行 logits，全量下载 256 行耗去 `41.2 ms/call`（NPU 仅 `5.2 ms`）。复用 `PendingLogitsKind::ReadyIon` + `vocab_stride = align_up(vocab, 1024)` 按需 mmap NEON 切片后，`host_out` 降至 `0.005 ms/call`，`tiny`/`base` `prompt` 从 `0.22/0.30 ms/tok` 降至 `0.02/0.03 ms/tok`（较 8 核 ARM CPU 提速 **226x–263x**）。
  - **优化 3：`vocab_pad` 1024 对齐避开质数因子 `tn=16` 退化 + `Q5_0` 多线程重排**：Whisper 词表 `51865` 若仅按 64 对齐（`51904`），4 核切分为 `12976 = 16 × 811`（811 为质数），导致 `emit_bf16_matmul_4core` 退化为 `chosen_tn=16`（811 个微型 DMA tile/核）；改为 `1024` 对齐（`52224 = 4 × 51 × 256`）后全拓扑命中 `tn=256`（仅 +0.6% padding）。同时多线程化 `repack_q5_0_to_dq2` 使 `large-v3-turbo-q5_0` 冷启动编码从 `5.78 s` 降至 `3.26 s`（稳态 4 核 `encode = 514.9 ms` vs 8 核 CPU `104,075 ms` = **202x 加速**，30s 音频稳态 `RTF ≈ 0.024`）。
  - **实硅总收益（4 核 CV84X6 vs 8 核 ARM CPU，`whisper-bench`）**：`tiny FP16` `27,550 → 563 ms`（**48.9x**）、`tiny Q8_0` `11,765 → 486 ms`（**24.2x**）、`base FP16` `48,785 → 873 ms`（**55.9x**）、`base Q8_0` `17,956 → 718 ms`（**25.0x**）；`large-v3-turbo-q5_0` 4 核 `encode=514.9 ms / decode=2.33 ms / batchd=0.47 ms / prompt=0.04 ms`（`fallback=0`）。
- **[2026-12-22 / PR #52 P0.2 双向 Encoder 合批与门控 `shortconv` 混合架构实硅吞吐]**
  - **双向 Encoder 全图 1-Launch 融合与 `B=1..8` 连续合批**：在 CV84X6 4 核上将双向 2D 掩码 FlashAttention、Post/Pre-Norm、Plain MLP/SwiGLU 与 `CLS`/`MEAN` 池化 + L2 归一化融合为单次 NPU 发射（`fallback=0`），避免逐层回退与 Host 侧池化往返。实硅对比纯 CPU（8 线程，未加载 NPU 插件）：
    - `bge-m3-q8_0`（24L BERT，1024 维，CLS）：`B=1/2/4/8` 达 **`62.65 / 84.01 / 86.88 / 101.77 vec/s`**，较 CPU（`4.63 / 5.23 / 4.49 / 4.47 vec/s`）加速 **`13.5× / 16.1× / 19.3× / 22.8×`**，4/2/1 核余弦 `0.999400`、`B=8` `min_cos=0.999463`、`1024 MiB` 投毒逐位一致；
    - `nomic-embed-text-v1.5.Q8_0`（12L Nomic-BERT，768 维，RoPE+SwiGLU+MEAN）：`B=1/2/4/8` 达 **`127.70 / 159.39 / 195.45 / 207.43 vec/s`**，较 CPU（`7.35 / 8.09 / 14.37 / 15.08 vec/s`）加速 **`17.4× / 19.7× / 13.6× / 13.8×`**，4/2/1 核余弦 `0.999390`、`B=8` `avg_cos=0.999160`、`1024 MiB` 投毒逐位一致。
  - **门控 `shortconv` 原生发射与多流 Tag 偏移计划复用**：将转置卷积权重常驻 `wbuf0->transposed_conv_w`（0 重复分配、0 ION 泄漏），并在多流（`n_seq > 1`）下按流执行 256B 对齐 Tag 偏移复用同一编译计划（`plan_hits=129`），实测 `LFM2-1.2B-Q4_K_M`（10 `shortconv` + 6 GQA）：
    - 4 核 `llama-bench`（`-fa 1 -p 512 -n 128`）达 **`pp512 = 6610.18 t/s`**（vs CPU `33.70 t/s`，**`196.1×`**）、**`tg128 = 120.16 t/s`**（vs CPU `8.97 t/s`，**`13.4×`**）；2 核 `4433.71 / 96.96 t/s`；1 核 `2494.36 / 58.04 t/s`；
    - `llama-batched-bench`（`B=4`，`-npp 128 -ntg 32 -npl 4`）达 `S_PP = 3924.30 t/s`、`S_TG = 119.78 t/s`（`fallback=0`）；
    - `llama-perplexity`（`wiki.test.raw`，`-c 512 --chunks 8`，默认 `n_seq=4`）：NPU `15.4573` vs CPU `15.5313`（`|ΔPPL| = 0.476% <= 0.5%`，耗时 `3.6s` vs `134.7s`），1/2/4 核贪心与 `1024 MiB` 投毒 100% 逐位一致。
- **[Diffusion 多步去噪与 2D 视觉融合（`sd_exec`）]** 针对多步迭代去噪与 UNet/VAE 密集卷积的四大实硅提速杠杆：
  1. **防权重缓存抖动（FIFO 扩容 + 4 GiB 字节预算 + 多线程重排）**：SD 1.5 UNet 单步含 ~297 个活跃卷积/线性权重，若权重缓存槽位过小（如 256 槽）会引发每步全量 FIFO 抖动（`23.35 s/it`）；扩容至 `2048` 槽（`4 GiB` 总预算 + `buffer_free` 精准回收）并启用 4 线程 F16->BF16 并行重排与 `mmap` 零 ioctl 激活搬运后，稳态单步直接砍半至 **`11.83–12.10 s/it`**（同板 8 核 ARM CPU `131.28 s/it` -> **`11.06×`** 单步加速，端到端 `789.18 s -> 60.95 s` **`12.95×`**）。
  2. **ResNet2D 单发射超级融合与 VAE 极速解码**：纯拓扑自动将连续 `GN1+SiLU -> Conv3x3 [+temb] -> GN2+SiLU -> Conv3x3 + skip/1x1_shortcut` 升级为单次 `MultiFullnetRequest` 发射，配合 `Upsample2D` 硬件融合，实硅 `512×512` SD 1.5 VAE 解码由 `241.03 s` 压降至 **`5.14 s`**（**`46.89×`**），Flux AE VAE `256×256` 解码由 `60.00 s` 压降至 **`1.66 s`**（**`36.14×`**，`512×512` 仅 **`5.25 s`**）。
  3. **设备驻留词表按行 DQ2 查表**：`stable-diffusion.cpp` 将 LLM Text Encoder 词表（如 `Qwen3-4B` 151K 行）放在设备缓冲；`GGML_OP_GET_ROWS` 直接按 token 索引读取目标行（40 KB 替代 1.55 GiB 全表下载），将 `Qwen3-4B` `encode_prompt` 由 `10.33 s` 压降至 **`3.22 s`**（相对同板 CPU `7.01 s` 提速 **`2.18×`**）。
  4. **CPU 基准参数对照提醒**：在 ARM CPU 上测 `stable-diffusion.cpp` 基准时必须使用默认 `--conv-direct auto`（关闭隐式 GEMM），否则手动强制 `--conv-direct on` 会令 CPU 慢 ~2× 导致加速比虚高；NPU 侧开启 `--conv-direct on` 可令后端直配 `GGML_OP_CONV_2D` 取得最优融合效率。
- **[2026-12-22 / Tier 1 发射效率基础设施（零堆分配 `PreparedLaunch` + 9 类 ION `flush` 合并 + `inflight_` 异步水位线）与 `sg_api_launch_cache_multicore` 真机证伪]**
  - **优化手段**：① `PreparedLaunch` / `build_multi_fullnet_payload_into()` + `MultiFullnetRequest::reset_keep_capacity()` 消除热路径 `std::vector` 堆分配；② 合并 9 类拆分 ION `flush` ioctl（Dense/MoE 增量 `rope_mask` 3→1/2、Qwen4 `cos+sin` 2→1、SD ResNet `aux_ion` 8→1 & GroupNorm 2→1 & AdaLN-Zero 4→1 & GatedRes/Attn `act_ion` 2→1、MTP/Assistant-MTP `e_in+h_in` 2→1、Vision MLP/Resampler 2–3→1）；③ `BareRuntime` 维护 `inflight_` 状态机（`kMaxInflight=8 < MBOX_DEPTH=16`）+ `AsyncScopeGuard` + 真实 `cv84x6_backend_synchronize()` + `IonBuffer::release()` / `try_materialize_pending_logits()` / Buffer 读写前同步屏障，并在 Whisper `plan.progs` 启用多段异步流水。
  - **实硅微基准（EVB 200 次连续 `sg_api_multi_fullnet`，同步 vs `kMaxInflight=8` 异步水位线）**：`1-core [0]`（144 B）`160.37 → 77.12 us/op`（**`2.08×`**）、`2-core [0,1]`（288 B）`154.54 → 86.32 us/op`（**`1.79×`**）、`2-core [2,3]`（288 B）`160.44 → 89.63 us/op`（**`1.79×`**）、`4-core [0,1,2,3]`（576 B）`180.89 → 106.95 us/op`（**`1.69×`**）；双 `2-core` 并发 1,000 次压测零失败（`mbox fails=0`）。
  - **同板交替 A/B 与 `CV84X6_POISON_ION_MIB=1024` 校验**：跨 Dense（`Qwen3.5-4B` `tg32 34.74 t/s`）、Sparse MoE `B=8`（`OLMoE-1B-7B`、`Qwen3.6-35B-A3B` `S_TG 89.45 t/s`）、Whisper（`large-v3-turbo-q5_0` 4 核 `encode 501.9 ms`、1 核 `batchd 315.16 → 302.59 ms` `-4.0%`）与 SD 1.5（`256×256 --conv-direct on` 稳态 `6.11–6.25 s/it`，`vae_decode 1.94 s`）端到端零回退，全部 5 类模型在 `1024 MiB` ION 投毒下输出与基线 SHA-256 100% 逐字节一致；同时于实硅彻底证伪并剔除 `sg_api_launch_cache_multicore`（详见第 3 节第 5 条）。
- **[2026-12-22 / Diffusion P1 跨段设备常驻 BF16 激活池 + 全 NPU 算子闭环 + 块级超级融合与空间 M-Sharding]**
  - **瓶颈定位**：基线 Diffusion 执行器（P0）存在三大架构墙：① 跨段零常驻导致每步产生 `6.3–23.1 GiB` 的 Host↔ION `F32↔BF16` 往返搬运与逐段 `launch_sync` 停顿；② DiT 3D PE RoPE、QK-RMSNorm、反溢出缩放、UNet `B=2` `PERMUTE/CONT`、以及 `LayerNorm`/`RMSNorm`/`SwiGLU`/`GEGLU`/`NCHW↔NHWC`/`CONCAT`/`ADD`/`MUL`/`SCALE` 均回退单线程 CPU（SD 1.5 `4324` 次、Z-Image `10310` 次 CPU 回退），将 4 核加速比锁死在 `1.27×`；③ 高分辨率 VAE `Conv2D` 沿 `OC` 切分导致 `im2col` DDR 读放大 4×。
  - **优化手段**：① 引入图级生命周期管理的 `ResidentBf16Pool`（256B 对齐 Tag 偏移模板复用 + `ggml_gallocr` 地址复用下的安全 GGML 范围解绑 + 延迟 slot 回收 + 连续 `RESHAPE`/`VIEW` 零开销别名传播 + 严格 CPU 回退按需落盘与范围失效），全段接入 `BareRuntime::launch_async()`（`sg_api_multi_fullnet`，`kMaxInflight=8`）；② 端到端 NPU 闭环：`JointAttention` 原生融合打包 QKV 切片 + QK-RMSNorm + 3D PE RoPE + 反溢出缩放，UNet `B=2` 直接 token-major 旁路消除 `[H,S,D]↔[S,H,D]` 转置，`Linear2D` 折叠成对反溢出缩放，全覆盖轻量算子与 7 类块级融合（`FusedResNet2D`、`FusedDualLinearGlu`、`FusedAdaLnDualLinearGlu`、`FusedLinearGlu`、`FusedLinearResidual`、`FusedAdaLnLinear`、`FusedLinearNormGatedRes`）；③ `Conv2D` 在 `OH*OW >= 4*oc_pad` 时切换空间 M-Sharding（将 4 核 `im2col` DDR 读流量降为 1× 并消除 tile 间同步屏障）。
  - **同板交替 A/B 实测结果（4 核 CV84X6 vs P0 基线，全部在 `CV84X6_POISON_ION_MIB=1024` 下 SHA-256 逐字节一致）**：
    - **SD 1.5 F16 `512×512`（4 步, cfg=7.5）**：UNet 稳态 `3.55 → 0.568 s/it`（**`6.25×`**，`4c/1c` 缩放 `1.27× → 2.73×`）、`512×512` VAE 解码 `4.26 → 2.72 s`（**`1.57×`**）、E2E `36.51 → 17.66 s`（**`2.07×`**），CPU 回退 `4324 → 374`（UNet 单步仅剩 2 个算子）、常驻命中率 `96.6%`（`2519/2608`）；对比 ARM CPU 参考 `PSNR=33.32 dB, SSIM=0.9228, Cos=0.99894`。
    - **Z-Image-Turbo Q4_K_M `256×256` / `512×512`（4 步, cfg=1.0）**：DiT 稳态分别从 `4.52 → 0.260 s/it`（**`17.38×`**，`4c/1c = 2.60×`）与 `16.10 → 0.840 s/it`（**`19.16×`**，`4c/1c = 3.30×`），`512×512` E2E `75.16 → 12.75 s`（**`5.90×`**），`multi_fullnet` `1531 → 900`（`-41.2%`），CPU 回退 `10310 → 112`（**`92.1×`** 削减），常驻命中率 `98.0%`（`1416/1445`）；`256×256` vs CPU 参考 `PSNR=25.34 dB, SSIM=0.9113, Cos=0.99235`（vs P0 `PSNR=31.54 dB, Cos=0.99817`），`512×512` vs P0 `PSNR=36.91 dB, SSIM=0.9901, Cos=0.99946`。
    - **默认 `--attn-type auto`**：零告警自动选中 `flash`（`3.54–3.57 ms` vs `143–220 ms`），与显式 `--flash-attn on` 像素完全逐位一致（`max_diff=0`）。
    - **负向对照（Text Encoder `bidir` 精度剖析）**：在 Z-Image `256×256` 上对照全 NPU `bidir` BF16 TE（`~0.28 s` 计算，`PSNR=25.34 dB, Cos=0.99235`）与 ARM FP32 `--clip-on-cpu` TE（`7.62 s` 计算，慢 27×，`PSNR=25.13 dB, Cos=0.99196`），FP32 TE 并未提升端到端 `Cos`（二者互比 `Cos=0.99685, PSNR=29.18 dB`）；结论：保持 `bidir` 轻量路径不变，不为零端到端收益引入 36 层 FP32 残差带宽税。
- **[2026-12-22 / PCIe EP（`pcie_soc_mode == 0`）多设备支持与非 `mmap` 路径无损调优]**
  - **硬件特性与瓶颈定位**：CV84X6 PCIe EP 设备禁用主机直映 `bm_mem_mmap_device_mem_u64`（返回 `BM_ERR_PARAM`），所有权重/指令/激活需经 `bm_memcpy_s2d`/`d2s` 走 PCIe DMA（`1M/16M` `~2.65–2.91 GB/s`，单次 4 核 `sg_api_multi_fullnet` 往返较 SoC 仅高 `~18–28 us`）。此外现网 `libsophon` 在 PCIe 模式下 `bm_get_gmem_heap_stat_byte_by_id` 虽已由 ioctl 正确回填 `mem_total`/`mem_avail`，但存在源码缺大括号导致恒返失败的已知问题（需先清零结构体再在 `mem_total > 0 && mem_avail <= mem_total` 时容错采信）。原有非 `mmap` 路径存在五处隐性退化：① 权重上传按全量张量在 Host 堆分配重排缓冲（大模型 OOM）；② `upload_moe_routes()` 仅在 `mapped` 为真时启用硬件 `GDMA_gather`/`GDMA_scatter`；③ `MoeRequest::assemble_wave()` 非 `mmap` 分支遗漏 `tail` 阶段且按逐核 8 次零散 `s2d` 发射；④ 非 `mmap` 跳过快速 RoPE 查表与 BF16 logits 回读；⑤ `rope_mask_ion` 每次发射拆分为 3 次独立 `s2d`。
  - **正向优化手段**：① 权重重排改为有界主机内存分块并行流式上传（`E==1` `<= 8 MiB` 分块、`E>1` 按 `g_thread_pool()` 并行分批 `<= 16 MiB`），配 `-lm none` 在 2.6 GiB Host RAM / 0 Swap 下流畅加载 20 GiB MoE（`VmHWM = 716 MiB`，`MemAvailable >= 1.20 GiB`）；② 增量 `rope_mask_ion` 按 1 次（`<= 64 KiB`）或 2 次合并 `s2d`；③ 打通非 `mmap` 硬件 `GDMA_gather`/`GDMA_scatter`、`pair_cb` tail、快速 RoPE 与 BF16 logits 回读；④ `MoeRequest::assemble_wave()` 改为多核并行紧致打包**精确实际发射的 `b_sz + g_sz` 字节**后单次 `s2d` 上传（`8 → 1` 次 DMA）。
  - **负向对照（切勿重踩）**：尝试将 MoE `cmd_tmp` 直接绑定进按上界 `estimate_moe_ffn_prefill_bytes()` 预分配的单块 slab 做零拷贝单次 `s2d`，反而导致 35B MoE `pp512`/`pp2048` 从 `1202 / 1171 t/s` 暴跌至 `1000 / 979 t/s`（**`-17%`**）——因上界估算约为实际指令长度的 `2.5×`，把大量未使用的空洞字节一并经 PCIe DMA 搬运。改为按精确 `b_sz + g_sz` 并行紧致打包后，实测反超至 `1230.47 / 1196.64 t/s`。
  - **同机 SoC (`dev 0`) vs PCIe EP (`dev 1`) 实测结果（`fallback=0`，`ΔPPL = 0.0000`）**：
    - Dense（4B Q4_K_M）：`pp512` `643.12 vs 644.05 t/s`（**`99.9%`**）、`pp2048` `1730.98 vs 1764.61 t/s`（**`98.1%`**）、`tg128` `33.89 vs 35.38 t/s`（**`95.8%`**），`PPL = 10.1094` 逐块一致、`1024 MiB` 投毒 SHA-256 逐字节一致；
    - Sparse MoE（35B-A3B Q4_K_S）：`pp512` `1230.47 vs 1329.17 t/s`（**`92.6%`**）、`pp2048` `1196.64 vs 1291.68 t/s`（**`92.6%`**）、`tg128` `35.94 vs 37.47 t/s`（**`95.9%`**），`PPL = 6.2527` 逐块一致；`B=8` `S_TG` 差距（`78.13 vs 92.21 t/s`）经微秒级实测确认由 `dev 1` 单芯片基线 `-4.1%`（`3.6 ms`）+ `120×` 发射与动态路由/指令 `20 MB/step` PCIe `s2d/d2s` 物理极限（`12.3 ms`）共同决定；
    - **双芯互联避坑（供后续多卡并行参考）**：SoC + PCIe EP 拓扑下严禁调用 `bm_memcpy_p2p`（`0->1` 返回 `-EOPNOTSUPP`，`1->0` 触发内核 `bmdev_memcpy_p2p` 空指针解引用）；推荐直接以 SoC `dev 0` `mmap` 虚拟地址作为 `dev 1` `bm_memcpy_s2d/d2s` 主机端指针零拷贝直传（实测 `1M/16M` 单向 **`2.40–2.44 GB/s`**、全双工聚合 **`4.65–4.66 GB/s`**，较 Host 中转 `1.72 / 3.38 GB/s` 提升 `1.38×`）。
- **[2026-12-22 / 双芯协同推理（拓扑无关 `DeviceLink` + 统一虚拟设备 `PP=N` / `TP=N`）实硅 Roofline 与消融结论]**
  - **架构与拓扑无关互联**：引入 `DeviceLink`（`DirectMmapDma` 零拷贝直传 + 有界 `HostStaging` 通用回退 + `CV84X6_FORCE_HOST_XFER=1` 强制 `2× PCIe EP` 模拟，严禁调用 `bm_memcpy_p2p`/`bm_memcpy_c2c`）与 `MultiDeviceGroup`，统一虚拟设备在设置 `CV84X6_MULTI_MODE=pp|tp|auto` 时暴露聚合显存（`2× 24320 = 48640 MiB`）并与原生 `-dev CV84X6:0,CV84X6:1 -sm layer`（`fallback=0`）并存；同步将 `StaticProgram::upload()` 非 `mmap` 分支改为 4 MiB 有界流式上传以消除低内存主机 OOM。
  - **已验证正向关键抓手**：
    1. **`PP=2` 单发射整段融合 + 按架构分块（Dense vs Sparse MoE）**：每阶段保持 1 次整段融合发射（`share_recurrent_runs=false`）+ 图级共享 `kv_bucket` 消除计划抖动，并以 `weight_soc=1.01` 实现 `16/16`、`32/32`、`20/20` 均衡切层。Dense（`27B` `pp2048 -ub 2048`）选 `C=256`（8 块、64 tok/核满算力）达 **`730.21 ± 0.29 t/s`**（单芯 `426.03 t/s` 的 **`1.714×`**，达 8 块理论流水上限 `1.778×` 的 **`96.4%`**；`4B` `pp2048` 达 **`3176.20 t/s` = `1.483×`**）；256-专家 Sparse MoE（`35B-A3B`）必须选 `C=512`（维持 `16 tok/expert` 零权重读放大与原发射次数 `2572`），实测 `pp2048` 从 `1044.19` 跃升至 **`1805.61 ± 14.65 t/s`**（较 SoC **`1.40×`**、较 PCIe EP **`1.50×`**）。且在 `CV84X6_FORCE_HOST_XFER=1` 下 `27B`（`729.84 t/s`，`-0.05%`）与 `35B-A3B`（`1805.71 t/s`，`+0.00%`）几乎零衰减，证明 `PP=2` 在纯 `2× PCIe EP` 拓扑下同样兑现全部加速比。
    2. **`TP=2` 原生权重/KV/GDN 分片 + 4 核 NEON AllReduce + 零 Futex `PreparedLaunch`**：针对 GDN `V-head` 交错排布（`vh = rep * num_k_heads + kh`）按 `gdn_ratio` 分片全部 6 类 GDN 张量；AllReduce 对 `<= 2 MiB` 走零线程创建单发通道并由常驻 4 核线程池并行 NEON 规约（`640 KiB` 从 `2.51 → 1.49 ms`），Decode 循环使用零堆分配 `PreparedLaunch` + 直连 `launch_async/sync` 与分片词表并行 `argmax_bf16_neon`。实测 `27B` 全-TP `tg128` 达 **`7.66 ± 0.09 t/s`**（较 SoC `6.01` 提速 **`1.275×`**，`ar_pct=7.6%`；`CV84X6_FORCE_HOST_XFER=1` 下仍达 `6.84 t/s` = `1.14×`），`batched-bench B=1/2/4/8` 分别达 **`7.09 / 13.67 / 25.10 / 44.83 t/s`**（较 SoC 提速 `1.20× / 1.18× / 1.14× / 1.10×`，较 PCIe EP `B=8` `1.18×`）；`FFN-ONLY` 消融（`CV84X6_TP_FFN_ONLY=1`）在 `27B` 上将 `ar_pct` 压至 `3.7%`，`pp512` 达 **`581.42 t/s`（`1.35×`）**、`pp2048` 达 **`564.94 t/s`（`1.33×`）**。
  - **已证伪负向对照与物理边界（切勿重踩）**：
    1. **小块 `PP` 切分在 Dense 与 Sparse MoE 上均反降速**：`27B PP=2` 在 `C=128` 降至 `695.32 t/s`（`-4.8%`，32 tok/核 W4A16 效率下降抵消气泡收益）、`C=64` 退化更剧；`35B-A3B PP=2` 在 `C=128` 时 256 专家命中率使权重总读量与发射次数均暴涨 `4×`（`multi_fullnet 2572 → 10252`），吞吐反跌至 `1044.19 t/s`（`0.81×`）；开启 `share_recurrent_runs=true` 会触发逐层发射爆炸（`multi_fullnet 5132`）并损耗 `+320 ms`。
    2. **固件同步发射地板（`~265 us/launch`）决定 TP 加速比天花板**：实测 64 层 `27B` Full-TP 128 次串行发射的固件往返地板约 `~34 ms`，小模型（`4B` 32L、`35B-A3B` 3B 活跃参数）在 `B=1` 单流下计算时间接近该地板，故 `B=1` Decode 适合单芯或 `PP=2`，而大密集模型（`27B+`）Decode 与并发合批（`B=2..8`）应选 `TP=2`，长上下文 Prefill（`-ub 2048`）全模型首选 `PP=2`。
    3. **AllReduce 临时线程开销与 MoE 动态命令重复分配**：每轮 AllReduce 临时创建 `std::thread` 导致 `640 KiB` 耗时从 `1.49 ms` 恶化至 `2.51 ms`（`+68%`）；MoE `TP=2` Prefill 每层新建 `StaticProgram::upload` 触发 80 次 `bm_malloc/bm_free` ioctl，须复用常驻 `moe_prefill_cmd_packed` 缓冲。
  - **无损精度与投毒一致性**：`4B` / `27B` / `35B-A3B` 三模型在 `dev 0`、`PP=2`、`TP=2` 全部达成 `fallback=0`，`wiki.test.raw` 困惑度 `|ΔPPL|` 分别低至 `0.0009%–0.080%`（4B）、`0.004%–0.10%`（27B）、`0.041%–0.068%`（35B-A3B），且全模型在 `CV84X6_POISON_ION_MIB=1024` 双芯投毒下贪心输出 SHA-256 100% 逐字节一致。
- **[2026-12-22 / 四核混合 Dense，64 层，隐藏维 5120，FFN 维 17408]**
  - **先核算实际读量。** 按执行图排除未使用的预测层和按行读取的词嵌入。主投影和输出头每步至少读 `17.62 GiB`，其中 FFN 占 `66.4%`。单流 `5.92 t/s` 已对应约 `112 GB/s`。Q6_K 的每个 32 位参数字装两个独立的 g16 BF16 scale，合成单个 g32 scale 会丢信息。
  - **加载。** AArch64 上将完整的 IQ4_XS / IQ4_NL 块按行直接写入映射的 W5 三个平面。逐组保留两次 BF16 舍入和乘加顺序，非有限值回到原打包器重写整片。分段计时中 IQ4_XS 重排 `13.62 → 3.83 s`，IQ4_NL `1.02 → 0.29 s`，不含 flush。初版自动向量化查表改变了乘加舍入，在 65,536 个块中出现 7 个差异，须逐字节比较高位、低位和量化参数。
  - **矩阵分块。** 先锁定单请求的 K 分块和累加路径，再利用当前低位平面的空闲区。W5/W6 左右交替放置 BF16 结果，与下一块预取隔离。多投影按每张矩阵实际占用的 lane 组数计算槽大小。短 W8 辅助投影与宽 W5 投影混排时，8 行输入的投影耗时 `599 → 587 µs`。若在选 K 时就计入复用空间，7 路各 37 行的 W6 尾块会从两次 K=8704 的部分积变成一次全 K 计算，改变 logits。
  - **预填计划。** 等长多流仅共享与窗口无关的程序，每次提交仍用当前请求的 KV 标签和状态地址。以公共的 256 B 对齐偏移平移所有活跃 KV 标签，保留 K/V 间距。8 路、每路 256 个输入、微批 512 时，KV 长度 64、128、256 的三次构建与上传合计从 2242 降到 199 ms，指令分配从 1626 降到 109 MiB。后续窗口只需上传约 `1 MiB` 的注意力指令。单流长提示在 ION 预算允许时合并连续的固定部分，单块从 160 次提交降至 33 次，`pp512` 从 `433.88` 提至 `440.40 t/s`。对多流强制合并使峰值多约 `1 GiB`，B=8 预填 `367.0 → 366.5 t/s`，保留按层复用。
  - **合批下投影。** 先以每路行数确定归约顺序，再把相邻独立行拼成能容纳的最大面板。8 路共 512 行、K=17408、N=5120 时，W5 保持 TK=8704，TM 从 64 调至 128，TN 从 64 调至 32。权重读取轮数从 8 降至 4，单次下投影中位数由 `5.79` 降至 `4.29 ms`，合批预填从 `367.00` 升至 `390.59 t/s`。用 259 行的尾块检查末片写回和非整齐分路。
  - **未采用的方案。** 在 g32 参数可用 12+12 位差值精确表示的合成 W5 双投影上，3 B 打包令单行耗时 `1162 → 1107 µs`，但 512 行 `7.23 → 7.42 ms`，实权重另有越界组。将高位逐片移位改成广播移位也令 512 行耗时增至 `7.31 ms`。保持双缓冲和原有跨核屏障，避免为减少描述符增加解包成本。
  - **分开验证地址隔离和微批划分。** 保持 ID 排序，只改一路提示词，逐行检查其余流的全词表输出。另测循环移动序列 ID 的情况。在分离 KV 下，上游按连续 ID 划分微批，8 路各 101 个输入从 `8×64 + 8×37` 变为 `7×73 + 7×28 + 1×101`。两种划分之间的 logits 在原始实现上已有差异，做优化前后比较时须固定到达顺序、微批上限和 ID 布局。
  - **加载和内存用独立口径。** 对测试副本调用 `POSIX_FADV_DONTNEED`，用 `mincore` 确认模型文件驻留页为零，再计时到模型加载返回。同板一组冷加载为 `69.69 → 58.60 s`。静态权重占用均为 `17.63 GiB`。单流长提示合并指令后基准峰值从 `18.72` 升至 `18.86 GiB`，多流复用指令后合批峰值从 `23.15` 降至 `20.44 GiB`。空闲 ION 不足时单流保留按层提交。
- **[2026-12-25 / 35B-A3B Sparse MoE（GDN+FA 与 HC+QSA+PLE）2K 长上下文与双芯硬件 C2C `TP=2` 无损加速及 Roofline 实硅剖析]**
  - **精确字节级 Roofline（35B-A3B Hybrid GDN+FA MoE，40L = 30 GDN + 10 FA，E256/k8，`d=2048` `kv_bkt=2304`，双芯 `TP=2` 单卡读量）**：按 GGUF 实量化类型核算每步每卡 DDR 权重+KV+状态读量合计 **`1,369.1 MB`**（30×GDN `570.6 MB` + 10×FA `168.5 MB` + 40×MoE `423.4 MB` + OutputHead `206.6 MB`），理论 `136.53 GB/s` 纯带宽下限 `10.03 ms`；按实硅连续顺序 DRAM 峰值 `~115 GB/s`（`84.4%`）核算为 `11.91 ms`，叠加不可消除的非带宽底噪（80×C2C AR `0.19 ms` + 发射/同步 `0.32 ms` + GDN/FA/TopK/Norm TIU 计算 `0.92 ms` + Host 准备 `0.50 ms` + 随机专家行切换 `0.65 ms`）得真实物理地板 **`14.58 ms`（`68.6 TPS`）**；优化后实测 `npu_attn = 14.65 ms`（稳态 **`~67.6 TPS`**，达真实物理地板 **`98.5%`**）。
  - **已验证高收益正向优化（全部 100% 无损、支持环境变量开关消融）**：
    1. **16-Lane 连续布局（`lane_major`）切片 MoE 权重（`CV84X6_NO_MOE_LANE_MAJOR=1` 可关）**：将每个专家 `[slice_n, row_bytes]` 重排为 `[16, (slice_n/16)*row_bytes]`，令硬件 `GDMA_gather` 与 MoE Prefill 以 16× 1–4 KB 连续突发取代 512× 32–128 B 碎片突发（`down_exps` 突发长度放大 32×，逐位等价），单层 `moe_r` 由 `91.0 → 80.3 us`（40 层省 `0.43 ms`，TP=2 `d=2048` 净提 **`+1.30 TPS`**）。
    2. **硬件 `CdmaReduceOp::Nop` 双芯输入广播与 2 芯分片路由器（`CV84X6_NO_C2C_BCAST=1` / `CV84X6_NO_SHARDED_ROUTER=1`）**：在 `M<=8` C2C 1-Launch 计划内由 Rank 0 经 C2C 直广 `hidden` / `ple_emb` / `rope_mask` 至 Rank 1（省去 Rank 1 PCIe H2D，`write_rm 191.3 → 32.8 us`，净提 **`+0.43 TPS`**），并将 40 层全量复制的 256-专家路由器（`42 MB`）按 128+128 分片至双芯再经 `emit_c2c_exchange_halves_f32_2chip` 拼合（`rtk 14.9 → 8.2 us`，净提 **`+1.14 TPS`**）。
    3. **16-Lane 向量化 GDN `M=1` + Split-K Decode FlashAttention + Core 1..3 `shexp` 阶段 1 与 Core 0 Top-K 重叠 + `shexp_early_n=64`（1 tile/core）+ Core 3 DDR↔L2 C2C AR + 512 对齐 KV 桶 + 静态指针索引 `MoeAuxPack`**：将单芯 `d=2048` 从 `36.41 → 38.10–38.22 t/s`（**`+4.6%`**，稳态 `39.0 t/s`），双芯 `TP=2 C2C=1` `d=2048` 从 `54.81 → 64.73 t/s`（**`+18.1%`**，`80×C2C_AR` 仅 `193.3 us` = `2.42 us/AR`），`B=8` 合批 `S_TG` 从 `65.41 → 110.91 t/s`（**`+69.6%`**）。
    4. **HC+QSA+PLE（Qwen4）原生 `TP=2 C2C=1`（含 Sparse QSA 分段 + C2C 广播 9 KiB 掩码）**：新增 `tp_hc.cpp` 与合并 GDN/MoE 分片规则，将单芯 `28.57 / 24.58 t/s`（`d=0 / d=2048`）提升至单芯 `29.06 / 24.93 t/s`、双芯 `TP=2 C2C=1` **`43.33 / 33.85 t/s`**（较单芯基线 **`1.52× / 1.38×`**；较 `TP=2 C2C=0` `4.78 t/s` 提速 **`9.06×`**），`B=4/8 S_TG` 达 **`72.62 / 91.92 t/s`**（较单芯 `1.23× / 1.24×`）。
    5. **无损精度与投毒门禁**：`wiki.test.raw` 困惑度 `35B-A3B` 单芯 `6.2527 vs 6.2527`（`Δ=0.000%`）、`TP=2` `6.2274 vs 6.2298`（`|Δ|=0.038%`），`Qwen4` 单芯 `7.0914 vs 7.0914`（`Δ=0.000%`）、`TP=2` `7.0589`；Dense `0.6B` `22.4909 vs 22.4909` 且 1/2/4 核贪心逐字节一致；全部 4 组单/双芯配置在 `CV84X6_POISON_ION_MIB=1024` 投毒下输出 SHA-256 100% 逐字节一致。
  - **已证伪负向对照（切勿重踩）**：
    1. **GDN `M=1` FP32 树形归约替代标量累加**：因指令链与寄存依赖拉长，反慢 `+2.2 us/L`（已回退）。
    2. **在行主序权重上把 `GDMA_gather` 强改 `src_csize=16`**：未重排为 `lane_major` 时触发跨行碎片突发，反慢 `+6.3 us/L`；必须与 `lane_major` 布局成对启用。
    3. **将 MoE Phase 2 `P2_TN` 从 512 缩小至 128 或在 `ffn_shexp=256` 下设 `shexp_early_n=128` 多 tile**：分别反慢 `+0.31 ms` 与 `+4 us/L`（`shexp_early_n=64` 每核恰好 1 tile 最优）。
    4. **首 token 同步全量预热 `10+ GiB` PLE 表至双芯 ION（默认开启）**：在低主机内存板上触发 >80 s 冷启动阻塞与存储队列超时；改为 `CV84X6_PLE_ION_CACHE=1` 按需 opt-in 并省去 Host-only 映射分片的无谓 NPU `flush`。
- **[2026-12-25 / 35B-A3B（GDN+FA 与 HC+QSA+PLE）单芯 4 核与双芯硬件 C2C `TP=2` 长上下文 Prefill（`-ub 512/2048`）及 2K Decode 无损调优与 Roofline 实硅剖析]**
  - **已验证高收益正向优化（全部 100% 无损、保留环境变量回退开关）**：
    1. **1-Pass 16-Lane GDN 深度卷积 + 双缓冲 RMSNorm/ResidualRmsNorm + `try_plan_cb_down_lmem` 512 宽 tile + Router `x_lmem` 提环 + 单遍历嵌入查表与并行 `RecurrentBatch::prepare`**：单芯 4 核 `35B-A3B`（`-ub 2048`）实测 **`pp512 1,370.32 / pp2048 1,741.70 / pp4096 1,687.99 / pp8192 1,610.80 t/s`**（全面超越静态 BModel `1,563.5 / 1,552.1 / 1,561.8 t/s`，且 `wiki.test.raw` PPL `6.2600 vs 6.2600` `Δ=0.000%`）。
    2. **双芯硬件 C2C `TP=2` 全融合 MoE/HC Prefill 引擎（`CV84X6_NO_TP_C2C_PREFILL=1` 可退回 Host AllReduce）**：① 512 KiB×2 L2 SRAM 乒乓双缓冲硬件 C2C AllReduce（`CV84X6_NO_C2C_PINGPONG=1` 可关），严格交替 `0x2B / 0x2A` GDMA 屏障且所有全核屏障严格限幅于 `[0x18, 0x2A)`，根除大块 C2C 屏障 ID 碰撞；② 图内融合 `C2C_AR_ffn + ResidualRmsNorm/HcCombine + HcMix + Attn + C2C_AR_attn + PostAttn + Router(Rank0)/SharedExp(Rank1)`；③ 单次编译共享指令 3-Wave 异步流水线（`CV84X6_NO_TP_SHARED_JIT=1` / `CV84X6_NO_TP_3WAVE=1` 可关），在 `35B-A3B` 上将 `TP=2 C2C=1` `pp2048` 从 `739.59` 飙升至 **`2,113.93 t/s`（`2.86×`）**，`pp4096/8192` 达 **`2,027.09 / 1,987.12 t/s`**（`-ub 512` `pp2048` 亦从 `739.53 → 1,552.78 t/s` = `2.10×`）。
    3. **HC+QSA+PLE 合并 `gate_up` `lane_major`（`slice_mult=8`）+ 精确因果后缀对角掩码（`is_qsa_dense_causal_suffix`，`CV84X6_NO_HC_CAUSAL_MASK=1` 可关）+ `TP=2` Sparse QSA `direct_archive` 与单组融合 `join_scores` + 多堆 ION `64 MiB` 紧边距分配**：① 修复 32 GB 机型双堆最大缓冲上限扣减 2 GiB 导致 23.6 GiB HC 权重误拆两块退化 OOM 的问题，同时预检堆余量避免溢出噪音；② 精确校验 `host_pool_idxs/pool_mask/tail_idxs` 启用 `causal_suffix + diagonal_mask`（16 MiB → 16 KiB 掩码并跳过 FA 上三角半数计算）；③ 单芯 HC `-ub 2048 pp2048` 提至 **`1,091.24 t/s`**（插件内 `exec=1,568 ms ≈ 1,306 t/s`，相对 PR #90 `809.00` 提速 **`+34.9%`**，PPL `7.0914 vs 7.0914` `Δ=0.000%`）；双芯 `TP=2 C2C=1` `-ub 2048 pp2048` 从基线 `490.51`（PR #90 `390.92`）飙升至 **`1,261.11 t/s`**（**`2.57×` / `3.23×`**），`pp4096/8192` 达 `1,003.17 / 928.34 t/s`（稳态 `~1,150 / 1,055 t/s`），`d=2048` Decode 由 `33.85 → 36.07 t/s`（**`+6.6%`**，PPL `7.0662 vs 7.0589` `+0.103%`）。
  - **实硅物理 Roofline 与不可缩放地板（`M=2048, TP=2 C2C=1`）**：
    - `35B-A3B`：`llama-bench` 总耗时 `968.8 ms`（`2,114 t/s`）= 上游 `llama.cpp` 插件外 `83.5 ms` + 插件内 `885 ms`（含 80×C2C AR `118.1 ms` + Host 准备/路由/同步不可缩放地板 `~482 ms`），理论物理上限 **`~2,280 t/s`**，实测达 **`92.7%`**。
    - `HC+QSA+PLE`：`llama-bench` 总耗时 `1,624 ms`（`1,261 t/s`）= 上游 `llama.cpp` 5,409 节点建图与 QSA 池准备 **`~309 ms`**（单/双芯恒定）+ 插件内 `~1,315 ms`（含双芯全量复制的 80×`HcMix`/`HcCombine` + 1×PLE + 10×QSA `~420 ms` + 80×C2C AR `118 ms` + Host `~92 ms`），理论物理上限 **`~1,380 t/s`**，实测达 **`91.4%`**。
  - **已证伪负向对照与硬件铁律（切勿重踩）**：
    1. **GDN Stage 5 WY 融合输出（`CV84X6_GDN_FUSE_OUT=1`）默认关闭**：虽省 `o_buf` DDR 往返，但在双芯长上下文 `wiki.test.raw` 上引入累积 BF16 舍入漂移；保持 opt-in，默认走非融合 Stage 5。
    2. **多堆（TPU+VPP）下 C2C 与 QSA 屏障/组约束**：① C2C 命令缓冲内所有全核屏障 ID 必须严格位于 `[0x18, 0x2A)`，禁止越界撞击 `kC2cGdmaBarrierBase (0x2A..0x2B)` 或 `kC2cCdmaSyncBase (0x2C..0x2F)`，且乒乓双缓冲连续 GDMA 屏障须严格交替 `0x2B / 0x2A` 不得同 ID 连发；② 含 CDMA 的 `StaticProgram` 禁止拆分为 2 个 `cmd_groups`（否则触发 `mbox timeout`），`join_scores` 须单组内联发射并在构造 `PreparedLaunch` 前确保 `qsa_scores_ion` 已分配非零地址。
- **[2026-12-25 / 双芯 `PP=2` 异步双缓冲乒乓、跨微批异步流水与原生 HC+QSA+PLE 无损优化]**
  - **瓶颈定位**：旧版 `PP=2` 存在四大结构性瓶颈：① 同步锁步（`parallel_run` 栅栏）在每个微块结束都等待最慢芯片并串行做 `copy_d2d`，且在微批边界强制排空 Stage 1，令 `llama-bench`（每批 `n_outputs=1`）退化为单芯串行；② 双阶段共享同一全局 `g_thread_pool()` / `get_moe_4core_pool()` 产生互斥锁竞争；③ HC+QSA+PLE（4-stream `[M, 4*H]` 残差）尚无原生 `PP=2` 执行器，且 `M=2048` Sparse QSA 计划缓存预算 `128 MiB` 不足触发每层重编（`s0` 由 `943 ms` 恶化至 `2,037 ms`）；④ 上游 `llama.cpp` 每次 `llama_decode` 建图与 QSA 池准备耗去固定 CPU 开销（35B MoE `~105 ms/ubatch`、HC+QSA `~540 ms/ubatch`）。
  - **已验证高收益正向优化（全部 100% 无损、保留环境变量消融/回退开关）**：
    1. **常驻 2 线程双缓冲异步流水（`PpAsyncPipeline`）+ `.get_tensor_async` 延迟 Head 落盘（`CV84X6_NO_PP_ASYNC=1` / `CV84X6_NO_PP_INTER_UBATCH=1` 可关）**：分离常驻搬运线程（`xfer_thr_`）与 Stage 1 执行线程（`stage1_thr_`），配合双缓冲 `stage_out_ion`/`stage_out_ion_b` 与 `stage_in_ion`/`stage_in_ion_b` 重叠 `Stage 0 (k+1) || D2D (k) || Stage 1 (k)`；同时实现 `ggml_backend_get_tensor_async`，在 `n_outputs > 0` 微批将 `hc_head`/`lm_head` 打包为 `kTailSlot` FIFO 尾任务挂在 `stage1_thr_` 后执行，无需阻塞 Stage 0，从而把上游 `llama.cpp` CPU 建图时间完全掩盖在 Stage 1 并行窗口内。同步实现 `Stage1Packet` 深拷贝与 `has_prestaged_scopy` 预取，彻底隔离瞬态 cgraph 指针。
    2. **无锁双阶段隔离线程池（`MoeWorkerPoolSlotGuard`，`CV84X6_NO_PP_SPLIT_POOL=1` 可关）**：为 Stage 0 / Stage 1 分配互斥的 4 核 `g_thread_pool()` 与 `get_moe_4core_pool()` 槽位，零锁竞争并行 JIT 组装。
    3. **原生 HC+QSA+PLE `PP=2` 引擎（`pp_hc.cpp`）+ 惰性缓存扩容 + `CV84X6_PP_SPLIT`**：① 原生 4-stream `[M, 4*H]` 阶段交接、`output_hc_*` 归属末阶段、跨任意切层转发 PLE 嵌入并支持 `stage_g[1].layers[0].ple.active`；② `partition_qsa_new_pools_for_chunks` 精确按成员最后落块归属切分新池，并严格按 GGML MRoPE SoA 布局 `[4, n_new]` 切片 `new_pool_pos`（修复 `K > 1` 时 AoS 误切导致 `d>=2K` Sparse QSA 错乱的隐患）；③ 将 `sparse_gdn_plans` / `sparse_stage_plans` 惰性 `BoundedCache` 预算从 `128 MiB` 升至 `384 MiB`（`sparse_shexp_plans` `64→128 MiB`，`kMaxPrefillPlans` `16→48`），彻底消除 `M=2048` Sparse QSA 重编抖动并令 `TP=2` `pp4096` 一并受益 `+12.2%`。
  - **同板实硅实测与消融结果（双芯 SoC + PCIe EP，零额外环境变量，`fallback=0`）**：
    - **35B-A3B Hybrid MoE（`-lm none -fa 1`）**：`-b 2048 -ub 512` `pp2048 = 1,874.29 t/s`（较基线 `1,191.44` **`+57.3%`**、超 `TP=2` `+20.7%`）、`pp4096/8192 = 2,028.64 / 2,043.87 t/s`（超 `TP=2` **`+31.2% / +35.1%`**）；`-b 2048 -ub 2048` `pp4096/8192 = 2,105.30 / 2,220.44 t/s`（较基线 `1,771.91 / 1,727.07` **`+18.8% / +28.6%`**，`CV84X6_NO_PP_ASYNC=1` 退回 `1,790.70 / 1,713.42`）；`-b 8192 -ub 2048` `pp8192 = 2,272.50 t/s`（`CV84X6_PP_SPLIT=19,21` 达 **`2,349.45 t/s`** = 单芯 `1.46×`、超 `TP=2` `+18.2%`）；`FORCE_HOST_XFER=1` 衰减 `<0.7%`；PPL `6.2641 vs 6.2600`（`+0.065%`），2,197-tok 5-ubatch 及 `1024 MiB` 投毒贪心 SHA-256 100% 逐字节一致。
    - **HC+QSA+PLE 35B-A3B（`-lm mmap -fa 1`）**：`-b 2048 -ub 512` `pp2048/4096/8192 = 1,167.94 / 1,197.61 / 1,129.87 t/s`（超 `TP=2` **`+35.1% / +19.4% / +21.7%`**）；`-b 8192 -ub 2048` `pp2048/4096/8192 = 1,150.93 / 1,214.48 / 1,129.52 t/s`（`CV84X6_NO_PP_ASYNC=1` 退回 `1,030.95 / 931.46`，`CV84X6_PP_SPLIT=18,22` 达 `1,244.74 t/s`），`tg128 = 26.63 t/s`；`-c 512` PPL `7.0684`（vs `TP=2 7.0481` / 单芯 `7.0914`）；2,237-tok `d>=2K` Sparse QSA 探针检索精确命中且 Async / Sync `K=1` / Sync `K=2` / `FORCE_HOST_XFER=1` 在 `1024 MiB` 投毒下四路 SHA-256 100% 逐字节一致（冷启动 Prompt 提速至 `946.62 t/s`，为 `TP=2` `465.21 t/s` 的 `2.03×`）。
    - **Dense 0.6B 回归**：`-b 2048 -ub 512` `pp2048 = 10,306.94 t/s`（单芯 `2.28×`、超 `TP=2` `+18.9%`），PPL `22.4902 vs 22.4909`（`-0.003%`），`1024 MiB` 投毒 SHA-256 逐字节一致；`TP=2` 路径零回归（35B MoE `2,116.33 / 2,042.37 / 64.84`，HC+QSA `1,222.53 / 1,125.32 / 43.50`）。
  - **已证伪负向对照与注意事项（切勿重踩）**：
    1. **独立单向硬件 C2C 阶段交接（`emit_c2c_send_recv_2chip`，`CV84X6_PP_C2C=1`）默认关闭**：在 `M=1` Decode（4–16 KiB 小负载）上，单独发起 2-rank C2C `sg_api_multi_fullnet` 往返（`~210 us`）反而略慢于零拷贝 `DeviceLink`（`35.60 vs 35.87 t/s`，`-0.75%`）；在大块 Prefill 上 `xfer_thr_` 已将 `DeviceLink` 搬运（`2–8 ms`）完全掩盖在双阶段计算内。因此保持 `CV84X6_PP_C2C=1` 为 opt-in 实验开关，默认走零拷贝 `DeviceLink` + `PpAsyncPipeline`。
    2. **GGML MRoPE `new_pool_pos` 必须是 `[4, n_new]` SoA 切片**：若误按 `[n_new, 4]` AoS 切片，在 `K=1` 单块时被短路掩盖，但在 `K > 1` 微块或同步回退路径下会破坏全部 QSA 池化键的 IMRoPE 角度，进入 `d >= 2K` Sparse QSA 后立刻输出退化。
- **[2026-12-28 / 22B 跨音视频 DiT + 12B 文本编码器全链路 4 核纯拓扑加速与多堆常驻热启]**
  - **瓶颈定位**：全链路基线仿真剖析定位四大热点（总预测 `42.38 s`、`cpu_fb=8,384`）：① 文本编码器 48 层手动 SDPA + 原生 `GGML_OP_ROPE` 全部回退 CPU（`96 MUL_MAT` 占 `13.44 s` + `96 ROPE` 占 `2.2 s`）；② 800 处单头 NeoX PE RoPE 被 `match_gated_residual` 误抢碎裂回退；③ 逐头门控注意力 `MUL(A, 2*SIGMOID(B))` 与标量缩放回退 CPU；④ 已连续张量 `GGML_OP_CONT` 造成 `res_dn=3,873` 同步落盘。此外原版 BF16 文本编码器高达 `25 GiB`，经上游 `sd-cli -M convert --type q4_K`（注意大写 `K`）无损压至 `8.5 GiB`（BF16 vs Q4_K TE 视频 `PSNR=40.00 dB / Cos=0.99973`、音频 `PSNR=42.54 dB / Cos=0.9789`），使 4 组件总权重降至 `22.74 GiB`。
  - **优化结果（全链路仿真 + 实硅验收）**：① 仿真 `timing_only` 预测耗时由 `42.38 → 8.79 s`（**`4.82×`**）、`cpu_fb` 由 `8,384 → 998`（`-88.1%`、`MUL_MAT` 回退 `99 → 3`）、`res_dn` 由 `3,873 → 166`（`-95.7%`），峰值 ION 仿真 `15,856 MiB` 与实硅 `15,843 MiB` 偏差仅 **`0.08%`**；② 32GB 等效 `--offload-to-cpu --mmap --vae-tiling` `512×288, 17 帧, 16 步, CFG=3.0` T2VA 实硅冷启 E2E **`151.36 s`**（TE `15.73+11.53 s`、22B DiT 稳态 **`5.31–5.55 s/it`**、Video VAE `12.55 s`、Audio VAE `2.61 s`，峰值 NPU ION **`15,912 MiB`**）；③ 64GB 多堆（NPU+VPP）`sd-server` 无 offload 全常驻峰值 `31.63 GiB`（稳态 `29.26 GiB`），冷启 `207.76 s` → 新 prompt 热启 **`104.43 s`**（新 prompt TE `6.72 s`、DiT `87.42 s`、Video VAE `8.23 s`、Audio VAE `1.30 s`）；④ `128×128, 9 帧, 2 步` 对比 FP32 CPU 参考达视频 `PSNR=35.47 dB / SSIM=0.9335 / Cos=0.99917`（同板 8 核 ARM CPU 仅 TE 即超 `780 s`，NPU 加速 `>53×`），`1/2/4-Core` 全通且 `1024 MiB` 投毒 SHA-256 100% 逐字节一致。
  - **I2VA 后续优化观察**：I2VA 首帧保真度达 `PSNR=39.65 dB / SSIM=0.9809 / Cos=0.99981`，因视频流逐 token 时间步调制形状为 `[H, S, 1, 1]`（非广播 `[H, 1, 1, 1]`），当前跳过 `match_adaln` 走独立 `gres` 与回落（稳态 `17.5 s/it` vs T2VA `5.46 s/it`），后续可按纯拓扑扩展 per-token AdaLN 进一步提速 3×。
- **[2026-12-28 / 并行 Dense+MoE（`pmoe`）合批与预填深度提速、多芯 `TP=2/4` & `PP=2/4` 及多模态 ViT/Conformer 全融合优化（全链路仿真验证）]**
  - **瓶颈剖析**：① `pmoe` 在 `B=2..8` 并发解码中原先走逐 token `GDMA_gather`，导致 `B=8` 同层重复加载共享专家权重（扩展比仅 `2.26×`）；② `pmoe` 预填默认按 `chunk=512` 切分令 `pp2048`/`pp4096` 发射波次翻 4 倍，且 `Dense` 共享分支与稀疏 MoE 路由串行等待；③ 42L Shared-KV+PLE 文本在多 ubatch 预填中因 0 行裁剪 `FLASH_ATTN_EXT` 触发 38+ 段整图拆分，且默认 `CV84X6_MD_PREFILL_CHUNK=256` 产生冗余波次；④ 27L/16L ViT（`head_dim=72, ffn=4304, Q8_0`）与 12L 流式 Conformer 原先存在逐投影独立 `CLAMP` 屏障或未融合路径。
  - **已验证高收益无损优化**：
    1. **并行 Dense+MoE 专家并集合批解码（`pmoe_union_decode`，`CV84X6_NO_PMOE_UNION=1` 可关）**：在 `B=2..8` 先收集批内路由专家并集并复用单次读取的专家权重，与共享 Dense FFN 分支同步汇总；仿真消融下 26B `B=4` 解码吞吐由 `44.33 → 51.28 t/s`（`+15.7%`），**`B=8` 解码由 `53.33 → 78.89 t/s`（`+47.9% / 1.48×`，相对 `B=1` 达 `3.49×`，总耗时 `3,196.2 → 2,418.8 ms`）**。
    2. **`pmoe` 预填 `chunk_cap=2048` + 异步 Dense/MoE 重叠 + 通用多芯 `TP=2/4` & `PP=2/4`**：大微批 `pp2048 -ub 2048` 由 `1,237.46 → 1,466.22 t/s`（`+18.5%`，发射数 `962 → 242`）、`pp4096 -ub 2048` 由 `1,100.27 → 1,289.82 t/s`（`+17.2%`），`pp512` 4c/1c 扩展达 **`2.54×`**（`1,353.29 vs 533.75 t/s`）；补齐 `sharding_rules`/`tp_exec_pmoe`/`pp_exec` 对 `is_parallel_dense_moe`、`down_exps_scale`、`k_eq_v`、非对称 64 对齐切分与 `GeGLU` 的通用支持，`TP=2 C2C` Decode 达 `42.50 t/s`（`1.61×`）、`TP=4` 达 `64.06 t/s`（`2.42×`）、`PP=4` Prefill 达 `1,550.11 t/s`（`1.15×`），全部 5 拓扑与单芯 100% 逐 token 一致。
    3. **Multi-Domain 42L 预填零拆分与分块扩容**：修复 0 行裁剪 `FLASH_ATTN_EXT` 并将 `CV84X6_MD_PREFILL_CHUNK` 默认提至 `512`，4B 文本 `pp512` `+12.3%`（`3,216 → 3,613 t/s`）、`pp2048 -ub 512` **`18.16×`**（`126.2 → 2,291.5 t/s`）、`pp4096 -ub 2048` **`5.44×`**（`407.2 → 2,214.3 t/s`）、`B=8` CB **`3.01×`**（`3,316 → 1,102 ms`）。
    4. **ViT 与流式 Conformer 1-Launch 全融合**：融合 `in_clamp`、`AvgPool2D+RMSNorm`、`head_dim=72` 与任意 16 对齐 `ffn_size` 后，27L ViT `BF16` **`13,198 → 171.9 ms`（`76.76×`）** / `Q8_0` **`13,194 → 204.8 ms`（`64.42×`）**，16L ViT `BF16` `98.1 → 70.4 ms`（`1.39×`） / `Q8_0` **`4,414 → 90.2 ms`（`48.91×`）**；12L 流式语音 Conformer（5s 音频）达 **`16.72 ms`（BF16, `43.69×`） / `19.70 ms`（Q8_0, `37.37×`）**，均为整网 `1 Launch`。
- **[2026-12-31 / 64 层混合 GDN+FA 27B Dense 双芯 SoC+EP `TP=2` 纯拓扑深度调优（Decode / Prefill `d=0 & d=1024` / CB `B=1..8` / `MTP K=6`）]**
  - **瓶颈定位**：一主一从双芯实硅 Roofline 与 `CV84X6_TP_PROFILE=1` 拆解定位四大主因：① `d=0` `pp512..4096` 单卡 NPU 计算已达 ~90.5% BF16 TIU 利用率，但 `d=1024` 新 `kv_bucket` 下 16 层 FA 因权重与 norm 分居不同区域无法 `rebase`，冷编译抖动导致 `pp512 @ d1024` 均值跌至 `588.31 ± 303.68 t/s`；② `MTP K=6` 校验因混合动态量化（Q4_K/Q5_K/Q6_K）叠加多 `nrep0`（1..7）+ 细粒度 `kv_bucket`，触发大量重复全层编译，`prep` 高达 `110.8–128.3 ms/轮`（占整轮 >55%）；③ 单流/小批（`M<=8`）在 ARM Cortex-A55 上每次 `group.parallel_run` 条件变量唤醒约耗 `~250 us`，且非 Rank 0 重复执行 3 次 PCIe D2S 元数据回读；④ 隐藏维 `H=5120` 超出 `kSingleCoreCopyMaxElems=4096` 触发每步 256 次 4 核 GDMA 屏障，且多 `M` `ProjectionExchange` 与 `M=256` 合批下投影仍有 `~19 ms` 计算重叠空间。
  - **已验证纯拓扑正向优化**：
    1. **跨计划拆分 Attn/GDN 与 FFN 模板池（`TpDecodeHalfTpl`）+ `AppendableCoreTemplate` 精确 `cmd_id_dep` 重定位**：将 C2C 融合 Decode 按 Attn/GDN 与 FFN 半层解耦缓存，FA/FFN 跨 `nrep0` 100% 命中，仅按需编译少量唯一 GDN 量化规格；同时在 Prefill `count == 1` FA 段启用 `AppendableCoreTemplate` + `LayerBindings::apply` 模板去重，并令 GDN replay 使用 512 对齐粗粒度 `kv_bucket`；
    2. **Multi-M `ProjectionExchange`（合并半 L2 条带 + 重叠 `drain(s-1)`）+ `tm = M/2` multi-K `ffn_down` + `kSingleCoreCopyMaxElems = 8192`（2/4 芯）**：将合批 `pp compute_overlapped` 由 `654.29 → 635.29 ms`（`-19.0 ms`），并消除 `H=5120..8192` 的冗余 4 核 GDMA 屏障；
    3. **Rank 0 单侧 Attention/Output 元数据回读（`mirror_attention_from`）+ 热路径 `M<=8` 内联 rank prep + `M>=2` C2C 输入广播**：砍半单流 Decode Host 准备耗时并维持 `TP=4` 扩展单调性；
    4. **双芯 MTP 全链路加速**：`CachedMtpPlan` `PreparedLaunch` 零分配复用（O(1) patch `kv_w_input_idx`）、2 芯 `c2c_bcast_inputs` 免除 Rank 1 3 次 PCIe H2D、粗粒度 512 对齐 `kv_bucket` 与分片词表并行本地 TopK/Argmax。
  - **同板实硅 A/B 实测结果（64L 27B 混合 GDN+FA Q4_K_M + Q4_0 MTP，一主一从双芯 SoC+EP，`d=0 & d=1024`）**：
    - `TP=2 C2C=1` `d=0`：`pp512..4096` `744.58/754.79/762.12/756.10 → 750.29/761.33/769.41/764.44 t/s`（`+0.8%..+1.1%`），`tg128` `11.48 ± 0.14 → 11.54 ± 0.03 t/s`（`prep 1.79 → 0.89 ms`，`-50.6%`）；
    - `TP=2 C2C=1` `d=1024`：`pp512..4096` `588.31/610.86/651.39/676.98 → 678.90/668.80/700.33/714.46 t/s`（**`+15.4% / +9.5% / +7.5% / +5.5%`**，方差大幅收敛 `-34%..-44%`），`tg128` `11.46 ± 0.17 → 11.52 ± 0.05 t/s`（`prep 1.67 → 0.76 ms`，`-54.7%`）；
    - `CB (npp=256, ntg=32)`：`B=1/4/8` `S_TG` `10.40/38.94/71.02 → 10.97/40.80/74.54 t/s`（**`+5.5% / +4.8% / +5.0%`**，`dec prep 10.80 → 5.74 ms` `-46.8%`），总吞吐 `S` 全部正收益；
    - **`TP=2 C2C=1 + MTP K=6`**：Code `10.7 → 16.1 t/s`（**`+50.5%`**）、Math `11.7 → 15.7 t/s`（**`+34.2%`**）、Prose `10.1 → 14.6 t/s`（**`+44.6%`**），`prep` 暴降 `-64.7%..-72.9%`（相对单芯 `tg128 6.09 t/s` 达 `2.40×–2.64×`）；
    - **零回退与无损门禁**：`C2C=0`（0 `-EMFILE`）与单芯 4c 零回退；`TP=2 C2C=1` / `POISON=1024 MiB` / `C2C=0` / 单芯 4c 四路贪心输出 100% 逐词一致，退场双芯 ION 精确归零 `0 B`，`dmesg` 零 AER/DPC/报错。
  - **已证伪负向对照（切勿重踩）**：
    1. **Grouped-N K-outer 重排用于 `M=512 ffn_down`**：触发 821 MB 额外 DDR 流量，单层反慢 `2.724 → 5.420 ms`（`2×` 退化）；
    2. **`tm=128 single_k` 用于 `M=512` W5 `ffn_down`**：带宽受限下反慢 `2.462 → 2.680 ms`；
    3. **热路径 `M<=8` Decode 使用 `group.parallel_run` 派发轻量 prep**：ARM Cortex-A55 条件变量唤醒每次增加 `~250 us`（两处叠加 `+0.52 ms/tok`），必须内联执行；
    4. **2 芯 `M=1` Decode 开启全量 `c2c_bcast_inputs`**：相比增量 4B 掩码更新反而多搬 16–32 KiB 完整 `rope_mask`，且会破坏 `TP=2/4` 扩展单调性，仅应对 `n_ranks == 4 || (n_ranks == 2 && M >= 2)` 启用。
