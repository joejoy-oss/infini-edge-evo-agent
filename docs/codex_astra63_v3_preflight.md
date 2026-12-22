# InfiniEvo v3 起飞前共识审查

审查日期为 2026-12-23。审查对象是当前工作树中的 `experiment_v3_l4.json`、`mvp/modal_backend.py`、`mvp/repo_query.py`、`mvp/guard.py`、`mvp/evo_loop.py`、`mvp/replay_v3.py` 和 `docs/codebase_teardown_and_v3_blueprint.md`。我做了逐段代码检查，并执行了五个 v3 Python 文件的 `py_compile`，结果通过。本文只新增本文件，没有改动其他已有文件。

## 裁决

### 达成共识

- 迁移到 Modal L4、只读源码树、Volume 上的 ccache 和远端模型，方向正确，解决了本地磁盘和 Kaggle 排队的现实瓶颈。
- `--focus-hint`、外部 `--files` 已从 v3 控制器接口中移除，查询动作也有路径穿越保护和基本预算机制。
- 候选树使用独立 `/tmp/work_base` 与 `/tmp/work_cand`，patch 应用采用单次 SEARCH 匹配，成对交替运行和边界用例设计比 v2 更接近可审计评测。
- 纯 Python 静态语法检查通过，`guard.py` 自测通过。

### 需先修这几处再跑

**当前结论是有条件否决。不要按现状启动通宵 3–5 轮。** 至少修复下列 P0 项并做一次小规模烟测后，才可启动无人值守闭环。

## P0 阻断项

### 1. A/A 只产出数字，没有成为硬门禁

- `mvp/evo_loop.py:420-430` 无论 A/A 结果如何都会进入搜索循环。
- `mvp/modal_backend.py:1115-1118` 在 `aa_calibrate` 模式直接返回 `AA_CALIBRATED`，没有噪声阈值、重复性阈值或失败状态。

这意味着同一基线若出现异常抖动，后续候选仍会被接受为 WIN。A/A 现在是报告字段，不是验收前置条件。必须在 `experiment_v3_l4.json` 增加明确的 A/A 最大 TPOT、TTFT、VRAM 波动阈值，并在控制器中 fail-closed。A/A 失败时应写入 ledger 的失败记录并停止后续轮次。

### 2. Modal 函数总超时小于最坏路径，C++ 候选可能被平台直接杀死

- `mvp/modal_backend.py:545-552` 将 `eval_on_l4` 的函数超时设为 1800 秒。
- `mvp/modal_backend.py:657-668` 基线树和候选树各自可能执行一次 900 秒 xmake 构建。
- `mvp/modal_backend.py:991-1006` 最多顺序执行 3 组、共 6 个 worker，每个又可占用 300 秒。

最坏路径是 900 + 900 + 6×300，远大于 1800 秒。失败时可能没有完整 `eval_result.json`，控制器也无法得到可解释 verdict。必须把外层 timeout 设为覆盖最坏路径的值，并在函数内部增加硬总时限。更稳妥的做法是先做构建阶段预算检查，超过剩余时间直接返回结构化 `TIMEOUT`，绝不能让 Modal 以平台超时结束。

### 3. 控制器没有顶层故障恢复，夜间任务会在任意一次网络或 Modal 异常处中断

- `mvp/evo_loop.py:456-684` 外层没有 `try/except/finally`。
- `call_codex_readonly` 在 `mvp/evo_loop.py:60-79`、`run_modal_eval` 在 `mvp/evo_loop.py:400-405`、初始两个 Modal 查询在 `mvp/evo_loop.py:432-437` 都能直接抛出异常。

Codex 超时、Modal 临时错误、返回非 JSON、磁盘写入失败都会直接结束主进程，且不写本轮失败 ledger。无人值守运行必须保证每轮至少落盘 `round_status.json` 和 `ledger` 失败收据。建议在每轮外包一层 `try/finally`，对可重试错误只重试一次，对不可重试错误写 `INFRA_ERROR` 后停止，避免半轮结果被误当成缺失数据。

### 4. `research_plan` 不是强制状态机，proposal 可在没有计划和取证的情况下直接通过

- Prompt 只在 `mvp/evo_loop.py:321-323` 文字要求首轮 query。
- 控制器在 `mvp/evo_loop.py:536-545` 收到 `decision == "propose"` 后直接调用 guard，没有检查 `research_plan` 是否存在，也没有检查首轮是否执行过 `read_ranges`。
- `mvp/guard.py:81-88` 只检查 proposal 自带的 `evidence_citations` 字段，未验证这些引用来自真实查询。

模型只需自填一串 citation 就能绕过“先研究、后提案”的审计条件。这是自主性证明的硬伤。必须实现状态机：第一有效响应只能是 query，proposal 只能在已有 `research_plan.json`、至少一条成功 `read_ranges`、且查询结果哈希被引用后进入 guard。proposal 必须携带 query 序号和结果哈希，guard 对 `tool_trace.jsonl` 做存在性和文件/行号一致性校验。

### 5. 初始事实查询绕过预算和工具轨迹

- `mvp/evo_loop.py:435-437` 直接调用 `rq_fn.remote("inspect_build_capability", {})` 和 `rq_fn.remote("list_files", {})`。
- 这两次调用不经过 `BudgetedRepoQueryClient`，不计入 `max_queries_per_round`，也不会写入 `round_xx/tool_trace.jsonl`。

因此模型看到的首批源码事实没有审计收据，预算统计也不真实。必须把所有 repo query 包括 capability 和 inventory 统一送入本轮 query client，或者在 ledger 中记录同等强度的固定事实收据并计入预算。

### 6. 回放器的 `integrity_verified` 不是独立完整性证明

- `mvp/replay_v3.py:62-83` 只在 ledger 中已有 `tool_trace_sha256` 时检查 trace，缺少 trace 的 round 会被放过。
- 没有核验 `contract_sha256` 对应文件的实际哈希，没有核验 `research_plan_sha256`，也没有核验 prompt、Codex 原始回复、repair 回复和 eval 文件的哈希链。
- `mvp/replay_v3.py:69` 固定用 `REPO_ROOT / proposal_path`，传入独立 `--runs-dir` 时会读当前仓库路径而不是该 runs 目录，不能作为独立归档审计器。
- 空 ledger 和空 memory 文件在当前逻辑下可以得到无错误状态，缺少“至少一轮且 round 集合一致”的门禁。

在未修复前，不应把输出称为完整 `integrity_verified`。必须要求每个 round 都有且仅有对应的 contract、research plan、prompt/reply、tool trace、proposal、eval 和 memory 收据，并逐一核对哈希。`--re-eval-round` 也必须重放该轮之前的全部 accepted patches，当前 `mvp/replay_v3.py:109` 传入 `accepted_patches=[]` 会在错误基线上复测。复测 verdict 与原始 verdict 不一致时必须返回非零退出码，而不是只打印 `experiment_replayed`。

### 7. 自主性字段是控制器自报，不能证明“零人工、零提示”

- `mvp/evo_loop.py:643-646` 直接填写 `autonomy_mode="closed_autonomous_search"`、`manual_intervention=False`、`external_focus_hint=None` 和 `external_files_list=None`。
- `mvp/replay_v3.py:62-67` 只检查这些自填字段。
- `mvp/evo_loop.py:60-75` 给 Codex 的工作目录仍是整个本地仓库，且“只能使用 query interface”只是 prompt 文本，没有系统层强制。模型能否调用本地 `rg`、读取额外文件，当前没有机械证据。

这会让评委认为 v3 仍是“声明自主”，而不是“可验证自主”。起飞前最低限度要把 controller 输入、所有 prompt/reply 哈希、query 序号和 CLI 环境快照写入收据，并在 replay 中扫描 prompt 是否出现外部文件列表、人工 focus 词和未授权路径。若 Codex 运行环境无法做到工具白名单隔离，就必须在报告中明确写成“控制器约束的零提示闭环”，不能写成已证明的系统级封闭自主。

### 8. 后端声称有符号检查和 smoke test，实际候选路径只有 import

- `mvp/modal_backend.py:682-701` 注释写着“symbol sanity check”，实际只执行 `import infinilm, _infinilm`。
- 候选路径没有 `nm -D` 的未定义符号检查，也没有最小推理 smoke test。真正的 smoke 只在 bootstrap 的 `mvp/modal_backend.py:312-358` 运行。

这会把动态链接问题和运行期错误推迟到 3×A/B worker，浪费整轮时间，并且与蓝图中的验真承诺不一致。必须在 import 后执行固定的 `nm -D --undefined-only` 检查，再跑一个极短、固定 seed 的单请求 smoke，失败时在 `build.stage` 中明确区分 `symbol_check` 和 `smoke_inference`。

### 9. 正确性 oracle 会随 accepted patch 链逐轮漂移

- `mvp/modal_backend.py:952-976` 每轮 base 使用 `accepted_patches`，candidate 使用 `accepted_patches + proposal`。
- `mvp/modal_backend.py:999-1000` 只把本轮 base 的输出写成 oracle。
- `experiment_v3_l4.json:74-79` 对普通用例允许 0.98 token match，而不是 exact match。

因此每个 WIN 允许最多 2% 输出漂移，下一轮又把漂移后的 base 当真值，误差可以累积且永远通过相对 base 的检查。必须在 bootstrap 阶段冻结永久的 original oracle，candidate 和每一个 accepted base 都要对 original oracle 验证。若确实要允许 0.98 比例，也必须限制累计漂移并在 ledger 中记录相对 original 的总偏差。

## P1 高风险项

### 10. profiler 反查仍漏掉最关键的 InfiniOps 目录

`mvp/modal_backend.py:514-516` 的 `map_profile_event` 只在 `csrc` 和 `python/infinilm` 中搜索，不搜 `third_party/InfiniCore/submodules/InfiniOps/src`。语义索引虽然包含该目录，但 profiler 事件到算子实现的关键反查会失败，Agent 可能被迫在错误层次重复搜索。应把 InfiniOps 纳入固定搜索根，并在 trace 中记录每个根的命中数。

### 11. 允许编辑范围与“突破底层算子”的目标不一致

`experiment_v3_l4.json:100-117` 明确禁止 `third_party/`，所以 v3 当前不能修改 InfiniOps/CUDA 算子，只能修改 `csrc` 和 Python 调度层。这是可以接受的首夜安全边界，却不能同时宣称已经打开“局部 InfiniOps/CUDA 融合”搜索空间。建议本次先保持禁区，等审计和回放收据稳定后，再以单独 Tier 2/3 合同开放隔离目录，禁止直接改原始 third-party 树。

### 12. 查询预算统计会把被拒绝调用也算入使用量

`mvp/repo_query.py:76-85` 在预算耗尽后仍调用 `_log`，而 `_log` 在 `mvp/repo_query.py:100-105` 再次递增 `queries_used` 和 `bytes_used`。这会让 `queries_used` 超过上限，且把“实际查询”和“预算拒绝”混在一起。应让拒绝事件单独使用 `blocked_seq` 或不消耗实际预算，并在 ledger 中分别记录 attempted/accepted/blocked。

### 13. guard 的证据和静态防作弊能力仍偏弱

- `mvp/guard.py:77-79` 使用 `max_unique_files or default`，传入 0 时不能表达零文件上限。
- `mvp/guard.py:116-124` 只扫描 unified diff 的新增行。通过移动或复用已有危险代码，候选有机会绕过新增行扫描。
- `mvp/guard.py:132-143` 只和历史 proposal 文本做相似度，不和当前 accepted 状态做结构冲突检查。

这些不是首轮启动的绝对阻断项，但在允许 C++ 编辑前应修好。最少要对最终 `work_cand` 做一次完整 forbidden pattern 扫描、拒绝符号链接逃逸，并把 accepted patch 合并结果纳入重复/冲突检查。

## 关于 Modal Volume 与磁盘风险的核查

本次没有把“候选树污染 Volume”列为确定性阻断。候选源码树位于 `/tmp/work_base` 和 `/tmp/work_cand`，`vol.commit()` 主要持久化 ccache，代码没有把候选树复制回 `src_ro`。不过 ccache 与 bootstrap 共用同一 Volume，若未来并发运行 evaluator 或手工 replay，可能出现提交竞争。通宵脚本必须保持单并发，并在启动前检查是否有其他 Modal job 使用同一 Volume。

另一个先前提出的“评测结果泄露完整环境变量”风险，经逐行核对后不成立。`_prepare_tree` 虽然临时构造了 `env`，但成功返回前由 `base_build.pop("env")` 和 `cand_build.pop("env")` 移除，当前返回结果不会序列化该字典。仍建议未来显式白名单化环境，以免异常路径改变这一性质。

## 12 月 25 日前的最小修复清单

按优先级只做以下改动，砍掉额外框架和华丽组件。

1. 在 `experiment_v3_l4.json` 增加 `aa_gate`、`controller_timeout_s`、`worker_timeout_s` 和 `original_oracle` 配置。先用 3 对 A/A 实测出阈值，再把阈值写死。
2. 在 `mvp/modal_backend.py` 把 original oracle 独立存放到 Volume 的只读 manifest，候选和 accepted base 每次都对它做 correctness check。补 `nm`、最小 inference smoke，并把 `eval_on_l4` 外层 timeout 调到覆盖最坏序列。
3. 在 `mvp/evo_loop.py` 实现严格状态机。无 `research_plan`、无成功 `read_ranges`、无 citation-to-trace 绑定时禁止 proposal。所有 capability/inventory 查询经 `BudgetedRepoQueryClient`，并为每轮加 `try/finally` 失败收据。
4. 在 `mvp/repo_query.py` 修正 blocked query 的计数，保留 `attempted` 与 `accepted` 两组计数。增加 `tool_trace` 的真实结果归档或可重放的固定结果文件，不能只留不可逆 hash。
5. 在 `mvp/replay_v3.py` 完成逐文件哈希校验，使用 `--runs-dir` 下的相对路径，检查 round/memory 对齐，重放时恢复此前 accepted patches，并在 verdict 不一致时退出码为 1。
6. 在 `mvp/modal_backend.py:514-516` 把 InfiniOps 源目录加入 `map_profile_event`。本次仍保持 `third_party/` 禁止编辑，避免在审计收据尚未稳定时扩大搜索空间。

## 可接受的启动验真标准

完成以上 P0 修复后，先不要跑 3–5 轮。只做一条短链验收：

1. bootstrap smoke 成功，manifest 中 pinned SHA、SM 8.9、模型和 ccache 状态齐全。
2. A/A 通过硬门禁，且失败时控制器确实停止。
3. 运行一轮故意无效 proposal，确认 guard、ledger、replay 都能给出可定位失败，而不是进程退出或假报完整性。
4. 运行一轮真实 proposal，确认 round 目录包含 prompt/reply/research plan/tool trace/proposal/eval 全套收据，`replay_v3.py` 在原目录和复制后的独立 runs 目录都能复核。
5. 只在上述验真通过后再启动 3–5 轮盲搜。所有结果继续标注为 Modal L4 proxy，不能外推为组委会边端实机成绩。

**最终裁决：方向达成共识，代码尚未达成起飞条件。先修 P0-1 至 P0-9，再跑通一次短链实证，之后才同意通宵无人值守。**

## 二次复核与起飞共识签字

复核日期：2026-12-23。五个 Python 文件 `py_compile` 通过，`guard.py` 自测通过。

- P0-1 A/A 硬门禁：**已关闭**。`aa_gate`、`AA_FAILED` fail-closed 路径已实现。
- P0-2 评测总时限：**未关闭**。`timeout=3600`，但 2×900 秒构建加 6×300 秒 worker 仍可越界，最后一组没有剩余时间截断。
- P0-3 夜间故障恢复：**未关闭**。若首个 Codex/query 在写入 `tool_trace.jsonl` 前抛错，`finally` 仍直接 `sha256_file(trace_path)`，可能掩盖原异常并丢失 ledger 收据。
- P0-4 research-plan/trace 绑定：**已关闭**。首轮状态机、`read_ranges` 绑定和 guard 门禁已生效，citation 语义校验仍可后续增强。
- P0-5 初始查询审计：**已关闭**。capability/inventory 已经由 `BudgetedRepoQueryClient` 记录。
- P0-6 独立 replay：**已关闭**。相对 `--runs-dir` 的哈希、归档结果、accepted patches 重建和 verdict mismatch 退出码均已补齐。
- P0-7 零提示/零人工旁路：**未关闭**。空目录与 MCP 禁用已实现，但没有 OS 级网络/命令白名单，仍主要依赖控制器自声明和 prompt 扫描。
- P0-8 编译验真：**已关闭**。import、`ldd -r` 未解析符号检查和最小 inference smoke 已接入。
- P0-9 永久 correctness oracle：**已关闭**。原始 oracle 持久化并用于每个 base/candidate pair。
- P1：InfiniOps 反查和预算区分已修复，third-party 禁止编辑是有意保守边界，继续保持。

**裁决：NO-GO。** 我同意在修复 P0-2、P0-3、P0-7 后先跑短链验真，但当前不同意直接进入 3–5 轮通宵盲搜。短链必须证明超时截断、首 query 异常收据和旁路隔离均可复现通过，之后才可转为 GO。

### 最终起飞签字

- P0-2：**已关闭**。外层 4200 秒、内部 3600 秒、动态 clamp 与 `TimeoutExpired -> TIMEOUT` 均已实现。
- P0-3：**已关闭**。safe hash 和缺失 trace 的完整 INFRA_ERROR 收据路径已实现。
- P0-7：**已关闭**。stdout/stderr 已分离，双端对非空行执行 JSON、对象、顶层事件和 `item.*` 白名单 fail-closed 校验。
- 非 JSON、损坏 JSON、非 dict、非法顶层事件和非法 item 类型都会形成审计错误并导致失败。
- **最终裁决：GO。** 同意按“短链验真 → 3–5 轮盲搜”执行通宵任务。
