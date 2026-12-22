---
name: coding-standards
description: 在 cv84x6-gguf-jit 中编写、拆分或审查 C++17 代码时使用。确定编译目标、模块接口、资源归属、失败处理和回归测试，覆盖 ISA、JIT、GGML 图计划、运行时与插件。
---

# CV84X6 代码编写规范与整体架构

**哪一层能独立验证这段逻辑？谁拥有它读写的状态？失败时哪些操作已经生效？** 用答案决定文件位置、接口和测试。仓库红线与发布流程见 [AGENTS.md](../../AGENTS.md)，构建边界以 [CMakeLists.txt](../../CMakeLists.txt) 为准。

## 1. 按职责选择编译目标

图中箭头从使用方指向直接依赖。只画项目目标与设备库，省略 GGML 和系统库。

```mermaid
flowchart LR
    plugin["ggml-cv84x6"] --> plan["cv84x6_ggml_plan"]
    plugin -->|Host| core["cv84x6_core"]
    plugin -->|BMLIB| runtime["cv84x6_runtime"]
    plan --> core
    runtime --> core
    runtime --> lib["libbmlib"]
```

| 需要做的事 | 写在哪里 | 保持的边界 |
|---|---|---|
| 编码指令、计算布局、解析或重排权重、实现可复用原语 | `cv84x6_core` 的 `src/isa.cpp`、`src/gguf.cpp`、`src/jit_matmul.cpp`、`src/jit_moe.cpp` 等 | 输入为参数、布局和数据。可离线发射、仿真，不依赖 GGML 图或设备句柄 |
| 识别 GGML 节点、提取结构参数、生成 MTP 指令 | `cv84x6_ggml_plan` 的 `src/ggml_graph_plan.cpp`、`src/jit_mtp.cpp` | 按拓扑、形状、类型、步长与 `op_params` 匹配。保持无设备依赖 |
| 管理设备、ION、DMA、提交与同步，运行独立推理引擎 | `cv84x6_runtime` 的 `src/runtime.cpp`、`src/engine.cpp` 和 `src/vision_encoder.cpp` | 仅在 `CV84X6_ENABLE_BMLIB` 下构建。封装设备资源，调用者通过 `BareRuntime` 和 `IonBuffer` 操作 |
| 接入 GGML、声明能力、调度图、绑定本次请求、回退与读回 | `ggml-cv84x6` 的 `src/ggml_backend_cv84x6.cpp` 和 [src/backend/](../../src/backend/) | C 入口只做导出。公共路径和 NPU 专用文件分组编译。上游前端保持不变 |

以一次 LLM 推理为例，插件接收 GGML 图，匹配器返回 `MatchedLlmGraph`。执行器选择路径、准备本批数据，构建或复用指令计划，绑定本次地址后交给运行时提交。执行器负责输出写回或登记延迟读回。匹配器和指令生成器都不持有设备资源。

派发顺序、缓存失效、MoE 分路和新增算子的步骤见[后端执行与扩展指南](references/ggml-backend.md)。硬件约束查[算子适配](../operator-adaptation/SKILL.md)，跨前端布局查 [GGML 接入](../ggml-frontend-integration/SKILL.md)，吞吐测量查[性能优化](../performance-optimization/SKILL.md)。

## 2. 写出能独立编译和审阅的模块

- **接口按使用范围放置。** 供多个目标使用的库接口放在 `include/cv84x6/`。后端私有类型留在 `src/backend/` 的 `cv84x6::backend` 命名空间中，单文件辅助函数放在匿名命名空间。头文件用 `#pragma once`，直接包含所需声明，只用指针或引用时优先前置声明。实现文件先包含对应私有头。
- **按变化原因拆分。** 入口负责校验、选路和组织阶段。把可单测的布局计算、计划构建、提交和结果写回分开。只有语义和失效条件相同的逻辑才共用。一个可变注册表只在一处定义。新 `.cpp` 显式加入所属目标，不用 `#include` 拼接实现文件。
- **遵循相邻 C++17 代码。** 默认四空格缩进，左花括号同行。文件、函数、变量用 `snake_case`，类型用 `PascalCase`，具名常量用 `kMaxProbes` 这类形式。保留 GGML 回调名。注释解释限制、单位、同步原因或反例，避免大范围重排无关代码。
- **让类型表达约束。** 小标量按值传递，只读大对象传 `const T&`，可选借用用可空指针。将容易传反的位置参数和布尔开关收进具名配置或 `enum class`。区分字节偏移、元素个数与行跨度，设备地址保留 64 位。乘加和窄化前检查范围。校验字节区间时先判断 `offset > total`，再判断 `size > total - offset`，避免加法回绕。

**何时该拆？** 如果改选路就要改指令生成，先划清职责。函数超过约 200 行、实现文件超过约 500 行时建议复核。[模块化重构](https://github.com/zfsopv/cv84x6-gguf-jit/pull/56) 后，`src/backend/` 下 432 个函数定义和 91 个 `.cpp` 文件的第 90 百分位分别为 176、495 行。函数按 BMLIB 配置下 libclang 识别的定义首尾行统计，含私有头，按源位置去重。连续的指令发射序列可保持完整，行数不作为 CI 失败条件。

## 3. 先确定资源寿命和失败语义

| 存活范围 | 所有者 | 设计时要说明 |
|---|---|---|
| 设备 | [`DeviceContext`](../../src/backend/device.hpp) | 拓扑和运行时由设备持有。缓冲区和后端实例借用设备 |
| GGML 分配 | [`BufferContext`](../../src/backend/buffer.hpp) | ION 或主机存储、重排权重、映射、影子副本与 KV 位置随分配存活。覆盖或释放时使相关缓存失效 |
| 后端实例 | [`BackendContext`](../../src/backend/context.hpp) | 图匹配缓存、各类计划、临时区、统计与延迟 logits 代次按实例隔离。销毁时撤销对该实例的借用 |
| 一次图计算 | [`LlmBatch`](../../src/backend/llm_batch.hpp)、[`RecurrentBatch`](../../src/backend/sequence.hpp)、各执行器的请求对象 | 本批地址、行选择与中间视图只在有效期内使用。异步提交所借用的数据须存活到同步完成 |

- 资源获取和释放用 RAII 配对。独占资源优先值对象或 `std::unique_ptr`，为 C 句柄指定对应的释放函数。只在需要共享所有权时使用 `std::shared_ptr`，例如让在途提交在权重缓存淘汰后仍能访问原分配。查表取到的裸指针不延长对象寿命。
- 共享状态标清保护锁和获取顺序。锁内完成查找、发布或失效，持有有效句柄后再做昂贵的打包与提交。工作线程退出、异常展开和正常返回都要保证捕获对象仍有效。
- 区分不支持、执行失败和成功。提交前可按既有协议拒绝不支持的输入。提交后出错要处理在途任务，保留原始错误，防止重复写 KV 或输出。C 回调按接口返回错误状态或空句柄，不能让 C++ 异常穿过 ABI。

## 4. 用行为证明改动

按 [仓库测试要求](../../AGENTS.md) 和 [CI 工作流](../../.github/workflows/ci.yml) 执行适用门禁。下表用于选择补充用例。修复缺陷先保留最小复现，重构用相同输入对照基线。不得通过跳过测试或统一放宽容差掩盖差异。

| 改动 | 首选验证 | 需要覆盖的反例 |
|---|---|---|
| ISA、布局、JIT | `test_isa_verifier_emu` 和相应 `test_jit_*` | 边界尺寸、非对齐偏移、不同核宽、未初始化读 |
| 图匹配、能力与回退 | `test_ggml_backend`、`test_ggml_op_parity`、G4 和上游插件套件 | 仅改变一个参数的近似拓扑、非连续视图、不支持的输入、融合图前后 CPU 节点 |
| 资源与并发 | `test_runtime_fault_inject`、`test_sd_backend_graph`、ASan/UBSan/LSan，改动并发时另跑 TSan | 分配或同步失败、先销毁一个实例、同地址换权重 |
| 缓存、输出、热路径 | 计划命中与失效对照、实机读回、同板交错测速 | 换批次或流顺序、切片与整读顺序互换、投毒前后输出、隐藏回退 |

## 5. 提交与审查

- 提交按行为组织，纯搬移和语义变化分开，每个提交保持可编译。改动模块边界时同步维护本指南和相关专题。
- PR 说明改动动机、依赖或所有权变化、失败处理、基线、运行命令与结果。区分通过、跳过、未运行和基线已有失败。性能结论附相同输入、构建选项、预热与重复次数。
- 提交前检查 `git diff --check` 和 `git diff --cached --check`，执行 `bash tools/ci_compliance_check.sh --mode pr`。涉及插件链接时用 `--plugin` 传入交叉编译产物。另查分支、提交信息与 PR 文本，确保没有本机路径、私网地址、凭据或内部编号。
