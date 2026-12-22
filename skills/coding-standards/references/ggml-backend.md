# 修改 GGML 后端时从哪里开始

先按[代码编写规范](../SKILL.md)确认编译目标和所有者。下文未带目录的实现文件都在 [src/backend/](../../../src/backend/)。[插件入口](../../../src/ggml_backend_cv84x6.cpp)只导出 C ABI。注册与回调表在 `registry.cpp`，设备在 `device.cpp`，分配与传输在 `buffer.cpp`。

## 增加一个算子

1. 在 [capabilities.cpp](../../../src/backend/capabilities.cpp) 限定输入、输出、布局和参数。只接受能正确完成的组合。用一个只改了类型、步长或参数的反例验证拒绝行为。单算子支持和整图融合分别判断。
2. 在 [fallback.cpp](../../../src/backend/fallback.cpp) 接入节点执行，复杂实现移到对应的 `fallback_*.cpp`。融合图的前后处理也走 `execute_fallback_node`，让 `cpu_fallback_ops` 只统计成功执行的 CPU 计算节点。
3. 在 [test_ggml_op_parity.cpp](../../../tests/test_ggml_op_parity.cpp) 和上游 CPU 结果对照。以 `SCALE + bias` 为例，`7 × 2` 的 F32 输入使用 `scale = -2.5`、`bias = 0.375`。若只做乘法，结果会漏掉 `0.375` 的偏置，零偏置用例无法发现这个错误。
4. 重新配置 CMake，检查测试清单。[CMakeLists.txt](../../../CMakeLists.txt) 从 `cv84x6_dev_supports_op` 到 `cv84x6_dev_offload_op` 之间的源码提取 `case GGML_OP_*` 和 UNARY、GLU 子操作。若移动这段声明，同步更新提取规则，核对主机和设备各自的清单。

## 增加或拆分执行器

从 [dispatch.cpp](../../../src/backend/dispatch.cpp) 的 `GraphDispatch::run` 追踪实际选路。新增模式先在 [ggml_graph_plan.cpp](../../../src/ggml_graph_plan.cpp) 依拓扑匹配，禁止按模型名分支。用一对可能同时匹配的图验证优先级，分别跑首次匹配和缓存命中。

- **设备路径**先查 MTP 图缓存，未命中再查 LLM。MTP 命中时跳过音频前置匹配，LLM 命中时还跳过 MTP 全图搜索。两者均未命中时依次尝试音频前置图（解码、Cross-KV、Conv1D）、MTP、LLM、双向编码、ViT、视觉分段、音频编码、SD/2D，最后整图回退。
- **LLM 内部**依次选择 HC（`qwen4.cpp` 与 `hc/`）、`moe/`、短卷积或嵌入归一化、多域、Dense。保留前缀、采样尾部和已写回行的边界，避免重复执行 `SET_ROWS`。主机 `host_mock` 匹配后仍可在 CPU 上执行，`fallback=0` 单独无法证明设备执行。
- **返回值**看 `try_*` 边界。`std::nullopt` 允许继续搜索，有值的 `ggml_status` 直接返回。内部执行器的非成功状态可能被调用方当作拒绝。已经提交或写过状态时，错误必须终止此请求。LLM 异常路径调用 [BackendContext::drain_after_error](../../../src/backend/context.cpp) 尝试同步，再返回失败。

新增实现用私有头声明接口，在 `target_sources(ggml-cv84x6 PRIVATE ...)` 中登记。主机与设备共用的回退、匹配和 SD 规划可在无设备配置下编译。只在 `CV84X6_ENABLE_BMLIB` 条件内加入设备执行器。

### 以 MoE 为例

[moe/execute.hpp](../../../src/backend/moe/execute.hpp) 中的执行器借用后端实例和只读匹配结果。

```cpp
#pragma once

#include "cv84x6/ggml_graph_plan.hpp"

namespace cv84x6::backend {

struct BackendContext;

ggml_status execute_matched_moe_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g);

} // namespace cv84x6::backend
```

[moe/execute.cpp](../../../src/backend/moe/execute.cpp) 在栈上组装 `MoeRequest`。`moe/layers.cpp` 和 `moe/weights.cpp` 解析层与权重分片，`llm_batch.cpp` 准备 KV、掩码、RoPE 和输出，`sequence.cpp` 管理循环状态。扩展路径时先看 `MoeRequest::run` 的完整条件。

| 修改点 | 实现 | 重点核对 |
|---|---|---|
| 设备 Top-K 与 GDMA gather | `moe/gather.cpp` | 权重分片、单流与符合条件的合批、验证阶段 |
| 单流主机路由 | `moe/host_route.cpp` | `M=1`、固定步长寻址、分片条件与回放限制 |
| 合批专家并集 | `moe/expert_union.cpp` | 符合条件的 2 至 8 行解码、流顺序、输出行映射 |
| 分块及混合预填充 | `moe/prefill*.cpp` | 首尾块、历史状态只回放一次、最后一块保留状态 |

各路径独立维护计划键。复用 `moe/submit.cpp` 和 `moe/request.hpp` 中的提交与同步逻辑，按需使用 `next_token.cpp` 的 `NextTokenRows` 与 `output_head.cpp`。改变路由时同时验证 `match_moe_cb_multi_stream_gdn_and_sampled_rows` 和 `match_multi_stream_fa_and_unified_kv_rows`，见 [test_ggml_backend.cpp](../../../tests/test_ggml_backend.cpp)。

## 修改缓存或延迟读回

| 状态 | 修改时要成对检查的操作 | 能揭示错误的用例 |
|---|---|---|
| [图匹配缓存](../../../src/backend/graph_cache.cpp) | 同步维护 `insert_*` 和 `lookup_*` 的探针。LLM、MTP 都检查节点、形状和视图累计偏移。LLM 还检查来源与部分操作参数 | 复用图对象，只改变一个影响匹配的视图偏移或操作参数 |
| 指令计划 | 键覆盖会改变指令的尺寸、核拓扑、模式、掩码、流序和编码进指令的偏移余数（如 `off & 255`）。命中后重绑本批 KV、掩码和输出地址 | 相同形状换地址应读到新数据。改变流序或对齐余数时验证旧指令是否仍适用 |
| [SD 权重](../../../src/backend/sd.cpp) | 注册表借用实例状态。释放缓冲区时 `on_buffer_freed` 遍历存活实例并淘汰相关权重。在途提交持有自己的资源句柄 | [sd_weight_lifetime_across_backend_instances](../../../tests/test_sd_backend_graph.cpp) 在同一内存区交替使用 `+I / -I / +I` 权重，先销毁分配方再验证另一实例 |
| [延迟 logits](../../../src/backend/logits.cpp) | `buffer.cpp` 的注册表只借用指针。`BufferContext::pending_logits` 借用生产方的临时区，读取前核对 `pending_logits_gen`。销毁后端时用 `clear_pending_for_backend` 撤销借用 | [test_ggml_logits_readback.cpp](../../../tests/test_ggml_logits_readback.cpp) 覆盖跨块重复读取。具体复现与统计口径见 [GGML 接入指南](../../ggml-frontend-integration/SKILL.md) |

## 快速复测

按 [AGENTS.md](../../../AGENTS.md) 构建后，将 `CV84X6_BUILD_DIR` 指向对应主机构建目录。先查已注册测试，再运行相关子集。使用完整 llama.cpp 构建的默认 ABI v3 应选中以下三项。单独使用 SD ABI v4（`GGML_MAX_NAME=160`）时仅选中 `test_sd_backend_graph`。未选中测试时先核对构建选项和依赖，不能记为通过。

```bash
ctest --test-dir "$CV84X6_BUILD_DIR" -N
ctest --test-dir "$CV84X6_BUILD_DIR" --output-on-failure -R '^(test_ggml_backend|test_ggml_op_parity|test_sd_backend_graph)$'
```
