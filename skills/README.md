# `skills/` — `cv84x6-gguf-jit` 工程经验与实战技能库

编写或审查 C++ 代码时，先按[代码编写规范](coding-standards/SKILL.md)确定模块边界、资源归属和验证范围。改动插件时可直接查阅[后端执行与扩展指南](coding-standards/references/ggml-backend.md)。算子、性能与前端的实测经验见下表。

所有在本仓库工作的 Code Agent 与工程师均须遵守 [AGENTS.md](../AGENTS.md) 第 7 节契约：**动手前先读对应 Skill，交付时自动把新验证的有效方法与负向对照结论沉淀回本目录。**

---

## 目录索引

| Skill 目录 | 覆盖主题 | 何时必须阅读 / 更新 |
|---|---|---|
| [`coding-standards/SKILL.md`](coding-standards/SKILL.md) | C++17 编写规范、编译目标依赖、模块拆分、所有权与错误传播、回归测试和提交要求 | 新增或拆分模块、调整接口、缓存或生命周期、审查 C++ 改动时 |
| [`operator-adaptation/SKILL.md`](operator-adaptation/SKILL.md) | 算子与新架构原语适配、纯拓扑 DAG 识别、CV84X6 ISA/LMEM/256B 对齐/MsgSync 铁律、`supports_op` 契约与验证闭环 | 新增任何算子、量化格式、新架构拓扑（如双向 Encoder / ShortConv / Cross-Attention / DiT / Conv1d-2d）或修复硬件/精度 Bug 时 |
| [`performance-optimization/SKILL.md`](performance-optimization/SKILL.md) | `136.53 GB/s` Roofline 建模、微秒级瀑布剖析、已验证的高效 4 核优化范式、**已证伪的负向对照避坑录** | 执行任何单流/多流合批/MoE/ViT/前端性能调优、消除发射开销或带宽瓶颈时 |
| [`ggml-frontend-integration/SKILL.md`](ggml-frontend-integration/SKILL.md) | GGML Backend API v3 动态插件机制、零侵入对接 `llama.cpp` / `whisper.cpp` / `stable-diffusion.cpp`、ABI 白名单与上游自动测试 | 对接新 GGML 前端、升级上游版本、排查图切分/回退或扩充跨前端共用原语时 |

---

## 沉淀质量标准（硬约束）

向 `skills/` 追加或更新任何条目时，必须满足以下 5 条标准：

1. **有实测依据，零臆想**：每条经验必须基于真实源码、G2/G3 ISA 仿真器或 CV84X6 实硅测试结果；给出具体源码模块路径、量化指标（如延迟/吞吐/带宽/余弦/PPL）或明确复现条件，绝不凭直觉猜测硬件行为。
2. **正向与负向同等重要**：不仅记录“什么有效”，更要清晰记录“试过什么但没效/变慢/掉精度以及根因”，避免后续 Agent 重复踩坑或重做无效优化。
3. **写清适用边界**：明确指出经验适用的张量形状、核宽（`1/2/4-core`）、量化格式或前端版本边界，防止盲目套用。
4. **结构精炼、可检索**：优先按 `现象/问题 -> 根因与依据 -> 通用做法/禁区 -> 验证手段` 组织，合并重复条目，保持文档可读性；若开辟独立新领域（例如 `diffusion-dit`、`audio-asr`），可新建 `skills/<topic>/SKILL.md` 并在上表登记。
5. **严格公网脱敏**：公开仓库严禁写入任何未公开模型代号、本机用户路径、私网 IP、凭据或内部工单编号，提交前必须通过 `bash tools/ci_compliance_check.sh --mode pr`。
