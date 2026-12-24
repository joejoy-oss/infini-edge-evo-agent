# InfiniEvo v6.2 系统架构

本文描述当前版本（v6.2）的系统设计。主控制器是 `mvp/evo_loop_v6_2.py`，评测契约是 `experiment_v6_2_l4.json`。

## 1. 设计原则

1. **方向由智能体选。** 人不预设优化对象，也不在提示词里列举具体手法。v4、v5 由人选定 GEMV，结果撞上了带宽上限，这是转向 v6 的直接原因。
2. **人提供知识、工具和裁判。**
   - 知识：通用的原理、测量方法和适用条件，不写针对本模型或本引擎的结论。
   - 工具：既能看（探测），也能动手（修改、编译、测速、自检）。
   - 裁判：冻结且智能体无权修改。
3. **结论必须有证据。** 智能体每个结论都要引用证据编号，由机器核对证据是否存在、数值是否一致。
4. **可审计。** 每一步的提示词、回复、工具调用、原始证据和花费都留存，账本用哈希链串联，可以独立回放。

## 2. 组件总览

```mermaid
flowchart TB
    subgraph Human["人提供（冻结）"]
        KB["先验知识库<br/>kb_v6/knowledge_cards_v6_1.json<br/>30 张通用卡片"]
        Contract["评测契约<br/>experiment_v6_2_l4.json"]
        Judge["裁判<br/>official_submit_eval_l4"]
    end

    subgraph Local["本地控制器 mvp/evo_loop_v6_2.py"]
        PB["提示词构建<br/>契约 · 知识库索引 ≤4KiB ·<br/>工作笔记 · 最近两轮证据"]
        Iso["隔离调用<br/>call_codex_isolated"]
        Parse["决策解析"]
        EV["证据校验<br/>evidence_verifier.py"]
        BG["预算守卫<br/>ModalSpendGuard + 计数器"]
        LG["账本<br/>ledger.jsonl · tool_trace.jsonl ·<br/>spend_ledger.json · evidence/"]
    end

    LLM["gpt-6.2-sol<br/>codex exec"]

    subgraph Modal["Modal · NVIDIA L4"]
        PA["探测应用<br/>modal_v6_probes.py"]
        AA["动手应用<br/>modal_v6_1_actions.py"]
        VOL[("Modal Volume<br/>候选工作区 cand_XX")]
        ORIG["原版 InfiniLM @1510c26"]
    end

    KB --> PB
    Contract --> PB
    LG --> PB
    PB --> Iso --> LLM --> Parse
    Parse --> EV --> BG
    BG -- 探测 --> PA --> ORIG
    BG -- 动手 --> AA --> VOL
    BG -- SUBMIT --> Judge
    Judge --> VOL
    Judge --> ORIG
    PA --> LG
    AA --> LG
    Judge --> LG
```

## 3. 运行流程

```mermaid
stateDiagram-v2
    state "工具自测" as SelfTest
    state "诊断（空记忆，只读）" as Diag
    state "方向排序门" as Rank
    state "研发" as RD
    state "输出最佳候选与对比表" as Done

    [*] --> SelfTest
    SelfTest --> Diag: 全部工具通过
    SelfTest --> [*]: 任一工具失败，禁止正式运行
    Diag --> Diag: NEED_EVIDENCE
    Diag --> Rank: PURSUE，证据校验通过
    Diag --> [*]: NO_GO / TOOL_GAP
    Rank --> Rank: 方向表不完整，打回（最多 3 次）
    Rank --> RD: 方向表完整

    state RD {
        state "思考与决策" as Think
        state "取证" as Probe
        state "实验：补丁、编译、快速测速、自检" as Exp
        state "正式评测" as Submit
        [*] --> Think
        Think --> Probe: NEED_EVIDENCE
        Probe --> Think
        Think --> Exp: EXPERIMENT
        Exp --> Think: 成功或失败都返回，可修复或回滚
        Think --> Submit: SUBMIT
        Submit --> Think: WIN / NO_GAIN / REJECT
    }

    RD --> Done: NO_GO 或预算耗尽
    Done --> [*]
```

### 3.1 诊断阶段

智能体从空记忆出发，只能使用只读探测工具。它必须给出三种结论之一：
- `PURSUE`：选定方向，附带证据和收益上界；
- `NO_GO`：没有值得做的方向；
- `TOOL_GAP`：缺少必要的工具。

报告中引用的每个数字都会被 `verify_diagnosis_report` 拿去和原始证据比对，相对误差容限 0.1%。

### 3.2 方向排序门

这是 v6.2 新增的环节。进入研发前，智能体必须给出一张方向排序表（`direction_ranking.json`），覆盖以下全部方向：
- 官方三个方向：计算与算子、内存与缓存、调度与执行；
- 知识库中的每一类技术；
- 「其他」。

表中每一行必须二选一：给出带公式和证据编号的收益上界，或者给出带数据的排除理由。控制器检查完整性，不完整就打回。

引入这道门，是因为 v6.1 的智能体全程没有打开过知识库，只找到了一个方向。

### 3.3 研发阶段

每一步，智能体输出一个决策 JSON：

| 决策 | 可用工具 | 说明 |
|---|---|---|
| `NEED_EVIDENCE` | 探测工具、`gpu_experiment`、`workspace_diff` | 每步 1–4 个调用，用于取证或验证假设 |
| `EXPERIMENT` | `workspace_patch` → `workspace_build` → `quick_bench` → `quick_correctness`，以及 `workspace_revert`、`gpu_experiment` | 按顺序执行，遇错即停，把错误交还给智能体 |
| `SUBMIT` | `official_submit_eval` | 把当前候选交给裁判 |
| `NO_GO` | — | 结束运行，指定最佳候选 |

智能体每一步都要更新 `working_notes`，这是它自己维护的跨步笔记。v6.1 早期曾出现跨步遗忘，之后加入了这项要求。

## 4. 工具

### 4.1 探测工具（只读）

| 工具 | 作用 |
|---|---|
| `profile` | 运行指定负载，返回算子耗时、调用次数、GPU 忙碌时间和启动次数 |
| `bandwidth_probe` | 测量设备的持续读、写、拷贝带宽 |
| `memory_list_tensors` | 列出引擎中的全部张量，包括名称、形状、类型、大小和稳定编号，以及加载期和运行期的峰值显存 |
| `memory_fingerprint` / `memory_compare` | 对指定张量计算 SHA-256，并逐位比对 |
| `execution_trace` | 统计指定 CUDA 核或 Python 函数的实际调用次数 |
| `read_config` | 读取评测契约和引擎初始化配置 |
| `repo_query` | 只读检索 InfiniLM 源码树，结果带行号并分页 |
| `calc` | 确定性计算器，结果作为证据记账 |
| `knowledge_search` | 读取知识库卡片全文（索引已附在每一步的提示词里） |

### 4.2 动手工具

| 工具 | 作用 |
|---|---|
| `workspace_patch` | 用 SEARCH/REPLACE 修改候选工作区，范围包括 `python/`、`csrc/` 和 `third_party/InfiniCore` 及其子模块。匹配失败时返回附近的原文和行号；可以用 `from_candidate_id` 在已有候选上叠加 |
| `workspace_build` | 增量编译候选工作区，失败时返回截断后的编译错误 |
| `quick_bench` | 在候选上跑冻结负载，并与缓存的原版基线对比 |
| `quick_correctness` | 运行与正式评测相同的正确性门禁 |
| `gpu_experiment` | 在 GPU 上限时运行智能体自己写的 Python 脚本，用于动手修改前验证假设 |
| `workspace_revert` / `workspace_diff` | 回滚某个补丁，或查看累计补丁 |

每个工具都有版本号。人修复工具后必须提升版本号，并记入 `manual_interventions.jsonl`。正式运行前，`probe_selftest` 要在无关张量（第 0 层的 norm 权重）上把每个工具跑通。

## 5. 裁判

```mermaid
flowchart LR
    S["SUBMIT cand_XX"] --> C1{"config_only?"}
    C1 -- 是 --> X1["CONFIG_ONLY_DISQUALIFIED"]
    C1 -- 否 --> G["正确性门禁"]
    G -- 不通过 --> X2["REJECT"]
    G -- 通过 --> P["AB/BA 配对 × 2<br/>每组预热 2、计时 4"]
    P --> M{"判定"}
    M -- "TPOT 或吞吐中位数 ≥2%<br/>或 TTFT ≥5%<br/>或显存 ≥3%<br/>（速度类要求两组都为正）" --> W["WIN"]
    M -- "TPOT / 吞吐 < −3%<br/>或显存 < −5%" --> X3["REJECT_REGRESSION"]
    M -- 其他 --> N["NO_GAIN"]
```

正确性门禁有两项：

1. **FP32 校准的 Teacher Forcing**：在相同输入上逐位置比较 logits。候选相对 FP32 参考的误差（p99、均值、最大值、KL）不能超过原版相对 FP32 参考误差的 110%。对于原版本身就打分接近平局的位置（差距 < 0.25），只要求候选的选择落在前两名之内。
2. **贪心文本逐字一致**：凡是声称无损的改动，生成的 token 和文本都必须与原版完全一致。

冻结项：工作负载、提示、贪心采样、批大小、精度（禁止量化和降精度）、CUDA Graph 关闭、硬件和模型。如果一个改动只是翻转了已有的配置开关，判为 `config_only`，不计成绩。

## 6. 预算

由控制器强制执行，超出即停：

| 项 | v6.2 上限 |
|---|---|
| Modal 花费 | 6 美元（按 Modal 实际计量账单结算） |
| 墙钟时间 | 4 小时 |
| 研发决策步数 | 75 |
| 编译次数 | 16 |
| 正式提交次数 | 4 |
| 单次工具返回 | 8 KiB |
| 累计工具返回 | 1.5 MiB |
| 连续无新证据 | 3 步 |

## 7. 隔离与可审计性

```mermaid
flowchart LR
    subgraph Call["每一次智能体调用"]
        H["新建临时 HOME 和 CODEX_HOME"] --> L["只链接凭据文件<br/>+ 仅含 provider 的 config.toml"]
        L --> R["codex exec"]
        R --> V["核验会话日志<br/>loaded_user_instruction_files = []<br/>不加载 AGENTS.md / skills / memories / MCP / hooks"]
    end
    V --> Led["哈希链账本"]
    Led --> Rep["replay_v6_2.py<br/>独立重放：哈希链、证据文件、隔离、花费"]
```

v3 到 v6.0 初期，内层智能体曾加载宿主机上的全局指令文件。其中的“禁止个人消费”条款导致智能体拒绝使用付费探测。修复后，每一步都核验隔离是否生效。

## 8. 跨运行记忆

v6.2 把智能体在 v6.1 中自己产出的两样东西作为记忆带入：已获 WIN 的候选 `cand_01`，以及它最后一版工作笔记。这两项的来源文件和 SHA-256 都记录在 `runs_v6_2/manual_interventions.jsonl` 中。

正式评测的基线始终是未修改的原版 InfiniLM，最终成绩是叠加后的候选与原版的对比。

## 9. 已知局限

- 方向排序表对调度方向的收益上界只考虑了解码阶段，没有考虑 prefill，因此偏保守。
- 显存峰值来自加载后和每次生成后的离散采样，不是连续的高水位。
- `gpu_experiment` 运行在独立进程中，但对评测资产的隔离强度还需要加固。
- 正式评测只保存了 6000 字符的 diff 预览，完整补丁需要从工具记录中重建。
