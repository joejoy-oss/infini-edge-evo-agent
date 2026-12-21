# InfiniEvo MVP 规格说明（v2 — 采纳 GPT-6.3-Astra 红队整改版）

> 对应红队评审：`docs/codex_astra63_review.md`
> 实验契约：`experiment.json`

## 1. 核心整改决策

根据 `GPT-6.3-Astra` 的红队评审，我们将 v1 中全部尚未经过实验验证的重型组件全部推迟，只保留一条最窄、最硬、可回放、可审计的真实闭环：

- **保留**：冻结契约 `experiment.json`、受保护确定性评测与正确性门禁、最小白名单编辑面、前后可量化 Perf 剖析面板、单模型 + 确定性控制器、完整来源链 `runs/ledger.jsonl` 与独立重放命令 `mvp/replay.py`。
- **推迟/砍掉**：多角色 Manager/Worker/Summarizer、九层语义索引、Embedding 拒绝采样、7 段轨迹压缩、自动质询器、Optimization Rewind、FaaS 队列、Mann-Whitney 重型统计框架、预设 P0–P3 路线、正负记忆/AVOID/UCB/岛屿进化。

## 2. MVP 五大确定性模块与统一设备接口

所有模块围绕 `experiment.json` 运行，模型无权执行任意 shell、修改测试代码或自行宣判通过：

1. `mvp/profile_once.py`：在固定契约下跑基线/候选推理，输出可量化 Before/After Perf 数值（短/中/长三档 TTFT、TPOT、E2E、吞吐、allocated/reserved 显存、host RSS、单步 decode kernel launch 次数、CPU/CUDA 耗时拆分、Top-15 Python/C++ 热点函数）。
2. `mvp/propose_patch.py`：控制器调用 `codex exec -m gpt-6.2-sol --sandbox read-only`，仅输入基线/最新 Perf 数值摘要、白名单源码片段与历史轮次结果，只接受结构化 JSON `{hypothesis, target_files, patches: [{file, search, replace}]}`。
3. `mvp/build_candidate.py`：在隔离副本/worktree 中校验白名单路径（硬拒越权修改与隐式降精度）、精确应用补丁并增量构建，失败立即非零退出。
4. `mvp/check_candidate.py`：先校验固定 prompts 逐 token 一致率（≥ 98%）、边界非对齐 shape（17→11）及常驻损坏对照（故意扰动输入/参数必触发报错），再在独立子进程执行 Warmup + 8 次重复 + 独立 5 次重跑，输出 Before vs After 数值对照与确定性 `WIN` / `STOP` / `REJECT`。
5. `mvp/record_run.py` 与 `mvp/replay.py`：将每次候选的完整来源链（模型名、Prompt 哈希、目标源码 SHA、候选 diff、构建日志、Before/After 数值对照表、裁决结果）追加写入 `runs/ledger.jsonl`，并支持从账本一键恢复补丁并在 Kaggle/本地重放验证。

## 3. 云控解耦执行拓扑（方案 2）

- **控制机（本机）**：维护 `experiment.json`、调用 `codex exec -m gpt-6.2-sol` 提出补丁、做静态白名单校验、生成候选评测 Kernel 推送 Kaggle、拉回轻量结果 JSON/日志并写入 `runs/ledger.jsonl`。
- **计算与评测节点（Kaggle T4×2）**：挂载已缓存编译产物 Dataset（`x1ngyu/infinilm-t4-baseline-cache`），在隔离环境下打补丁、增量编译、跑完整正确性门禁与数值 Perf 对比，输出结构化 `eval_result.json`。
