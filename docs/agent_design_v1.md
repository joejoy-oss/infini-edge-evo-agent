# InfiniEvo：赛题二边端推理引擎自主进化智能体整体设计方案（v1）

> 对应赛题：2026 秋季启元人工智能大赛 Agent 赛道 · 赛题二（边端推理引擎自主进化智能体）
> 目标引擎：`InfiniTensor/InfiniLM`（基于 `InfiniCore`）
> 设计定位：面向开源基座模型、异构/边端硬件与自主性审计的受控进化系统

---

## 1. 设计目标与第一性原理

本系统的核心不是做一个“自由对话写代码的通用 Coding Agent”，而是做一个**以真实硬件 Profiling 为驱动、以受保护端到端准入平面为裁决、以可审计账本为副产物的推理引擎进化机器**。

设计围绕赛题二的四个硬约束展开：
1. **模型约束**：Agent 大脑必须跑在 `InfiniLM` + 组委会指定的开源模型上，上下文窗口和长程 C++ 规划能力有限，必须靠外围工程框架帮模型减负。
2. **自主性审计约束**：所有优化改动必须能从执行日志、代码 diff 和独立复现中证明由 Agent 自主推导产出，杜绝人工硬编码补丁。
3. **正确性一票否决约束**：严禁通过降精度、跳算、缓存作弊或删边界检查换取虚假加速。
4. **云边一致性约束**：云端开发与边端评测硬件不同，必须兼顾代理指标防过拟合与边端真机异步裁决。

---

## 2. 总体三平面架构

系统严格划分为一个离线前置层（Layer 0）和三个运行时权限平面（Plane A / B / C）：

### Layer 0：离线前置知识基座（一次构建，随 commit 增量更新）
- **九层 `InfiniLM` 语义索引**（借鉴 `EngineAgent`）：将 `InfiniLM` 与 `InfiniCore` 映射到 L1–L9（Tokenizer/输入 -> 模型配置/图/权重加载 -> KV Cache/Attention/算子层 -> `InfiniOps` 硬件内核），让 Agent 一眼定位跨层依赖，避免在全仓盲搜。
- **最小完整目标切片定义**（借鉴 `EngineTailor`）：面向当前注册目标 $c = (\text{model}, \text{device}, \text{workload}, \text{dtype})$，明确可编辑靶点白名单与只读外围边界。
- **按需 4 粒度硬件与算子知识包**（借鉴 `KernelEvolve` / `MultiKernelBench` / `ATRL`）：按 `Constraints / Guidance / Hardware + index.md` 组织，含按算子类别分类的可编译范例（GEMV/RMSNorm/RoPE/Attention/KV/Sampling），禁止整本塞进 Prompt，由 Agent 按需读取。
- **低资源后端 Rewind 自举模块（可选）**（借鉴 `AscendOptimizer`）：若最终边端芯片为昇腾/沐曦/寒武纪等语料稀缺国产卡，先对 `InfiniOps` 现有优质算子跑一轮逆向退化自举，产出真机实证经验库。

### Plane A：优化提议平面（运行于云端 `InfiniLM` + 指定开源模型）
包含四个解耦角色（避免单智能体既当运动员又当裁判）：
- **Profiler Summarizer（剖析摘要器）**：运行原生采样剖析与逐阶段计时，将原始海量火焰图/日志压缩为 ≤30 行的结构化瓶颈摘要（按占比排序的热点模块、kernel launch 次数、host-device 同步次数、峰值显存、Roofline 带宽/算力瓶颈归因）。
- **Manager Agent（主控规划器）**：读取最新瓶颈摘要、历史账本 `ledger.jsonl`、正负经验记忆库和剩余预算，选择单一最高价值瓶颈，签发有界任务契约（Task Contract：目标模块、瓶颈证据、禁止修改区、最低涨幅门槛 `win_bar`）。
  - **两阶段防锚定调度**（借鉴 `EvoEngineer`）：每个新瓶颈的前 2 轮采用 `Free` 模式（只喂任务契约、瓶颈摘要和硬件画像，不喂历史旧代码，防信息锚定）；后续轮次切入 `Insight/Full` 模式注入独立提炼的优化洞察和精英补丁收敛正确性。
  - **平台期跨层质询器（Questioner）**（借鉴 `KernelSeek`）：当连续 2 轮无 `WIN` 或 Worker 宣称“已达硬件极限”时，强制按“先外围后内核”10 步问题树触发诊断提问（优先排查 host-device 同步拷贝、Python/pybind11 边界穿越、图捕获失效、动态 alloc/free、小核发射开销），防止死磕单层循环。
- **Worker Agent（隔离执行器）**：在独立 `git worktree` 中拿到干净上下文 + 有界任务契约，产出精准 `SEARCH/REPLACE` diff 补丁。多轮长链路中通过 **7 段式 `<compact_result>` 轨迹压缩**（借鉴 `ATRL`）在验证边界折叠历史，永久保留已学到的编译/硬件约束、丢弃过期代码快照。
- **Pre-Build Filter（编译前过滤器）**：
  - 代码 Embedding 余弦相似度拒绝采样（$\eta = 0.95$，借鉴 `ShinkaEvolve`），拦截语义雷同补丁，省去无效编译与边端测速。
  - 静态 AST/diff 预检，拒绝修改裁判、测试、参考实现或引入隐式降精度开关。

### Plane B：受保护串行准入平面（物理只读边界，Worker 无权修改）
所有候选补丁串行通过四级门禁（借鉴 `EngineTailor`、`KernelOPT`、`ATRL`、`SWE-Perf`）：
- **Gate 1（完整性与精度政策门禁）**：校验 diff 仅触达白名单路径；静态扫描禁止悄悄切换 FP16/BF16/TF32 或偷调非目标外部库绕过引擎。
- **Gate 2（增量构建与算子级单测）**：执行封装好的 `xmake` 增量构建（只返回精简错误行）与多 shape（含非对齐边界）算子单元测试。
- **Gate 3（整模型精确正确性门禁）**：以冻结基线实现为参考，执行 **Teacher Forcing 逐 token 比对**（要求 top-1 一致率 ≥ 98%）、分 dtype 严格 logits 容差校验，并附带常驻错误对照（standing broken control）验证门禁有效。
- **Gate 4（统计学抗噪端到端性能门禁）**：子进程隔离执行，固定覆盖短/长 prefill 与 batch=1/小 batch decode 多场景；采用 **Warm-up（3–5 次）+ 重复采样（15–20 次）+ IQR 去离群值 + Mann-Whitney U 显著性检验**，并检查峰值显存/内存不回退。
  - 达到 `win_bar` 且独立重跑复现 → 判 **`WIN`**，合入主分支，未测兄弟分支标 `stale` 需 rebase 重验。
  - 正确且非回退的基础铺垫改动（如使能图捕获接口）→ 判 **`ENABLE`**，合入但不计入性能胜场。
  - 正确但未达涨幅门槛或局部快/端到端慢 → 判 **`STOP`**，回退主分支但留存证据。
  - 任一前置门禁失败 → 判 **`REJECT`**，回退并提取失败教训。
- **确定性外层 Stop-Hook**（借鉴 `PerfAgent` + `KernelSeek`）：绝不用 LLM Judge 决定收工；强行拦截 Worker 的早停请求，由外层控制器按预算与连续无提升轮次决定何时结束，并由 Best-Patch Selector 兜底返回全程最快且正确的版本。

### Plane C：共享演化基座与审计账本（Append-Only）
- **演进账本 `runs/ledger.jsonl`**：每轮追加一条结构化记录（`episode_id`, `base_commit`, `profile_summary`, `manager_hypothesis`, `questioner_prompt`, `worker_diff_path`, `gate_verdict`, `metrics_before_after`, `lessons`），天然满足赛题二提交物第 6 项和自主性复核要求。
- **正负双收优化记忆库 + `AVOID` 黑名单**（借鉴 `AccelOpt` + `KernelOPT`）：同时沉淀提速 ≥ 5% 的正向改写与降速 ≥ 20% 或编译/精度失败的负向改写；将连续尝试 ≥ 3 次且成功率 < 30% 的策略方向自动标为 `AVOID`。

---

## 3. InfiniLM 优化推进顺序（按确定性与跨硬件通用性排序）

Agent 的 Manager 规划默认遵循四级优先级阶梯（所有阶段均须由实际 Profile 证据触发，不硬编码补丁）：

1. **P0 — 图捕获与 Python/C++ 边界下沉**：`csrc/execution/graph`、`csrc/engine`、`csrc/pybind11`。重点消除单 batch decode 逐 token 穿越 Python 的调度开销与小核 launch 开销。跨 NVIDIA 与国产芯片均有效。
2. **P1 — 内存池与 KV Cache 管理**：`csrc/runtime`、`csrc/cache`、`python/infinilm/cache`、`_safetensors_mmap.py`。消除推理期动态分配碎片、优化 PagedAttention 布局与零拷贝权重加载，同时优化延迟和显存/内存两项评分指标。
3. **P2 — 小算子融合与长尾 CPU 回退消除**：`csrc/layers`、`csrc/models`。融合 RMSNorm+Residual、RoPE、SwiGLU、Sampling，消灭同步 host copy，直接改善边端访存受限瓶颈。
4. **P3 — 后端特化算子与自动调优**：启用并搜索 `INFINI_OPS_ENABLE_AUTO_TUNING` / `tuning.json`，在明确目标边端真机后针对其架构做 kernel 结构重构与 tiling 搜索。

---

## 4. 三阶段迭代交付计划

- **Phase 1（当前，Kaggle T4×2 基线打通）**：验证 `InfiniCore + InfiniLM` 在 T4 上编译运行，产出可复用编译缓存包 + `Qwen2.5-0.5B-Instruct` 基线 Profile 热点报告。
- **Phase 2（MVP Demo v0，Kaggle T4×2 双卡隔离闭环）**：实现 `harness/profiler.py`、`harness/eval_gate.py`、`agent/evo_loop.py`、`runs/ledger.jsonl`（GPU 0 跑 Agent 模型服务，GPU 1 跑目标 `InfiniLM` 优化与评测），跑出首批真实自主优化 commit。
- **Phase 3（赛题完整版 + 边端真机适配）**：补齐九层索引自动生成、Embedding 去重、7 段压缩、平台期质询器与 FaaS 边端执行器，对接组委会云端机器与边端目标硬件冲刺终审。
