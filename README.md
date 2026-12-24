# InfiniEvo · 边端推理引擎自主进化智能体

2026 秋季启元人工智能大赛 · 智能体赛道 · 赛题二「边端推理引擎自主进化智能体」。

InfiniEvo 是一个能自主优化 [InfiniLM](https://github.com/InfiniTensor/InfiniLM) 推理引擎的智能体。人只提供三样东西：通用的先验知识、完备的探测与动手工具，以及智能体无权修改的评测裁判。优化方向、修改方案、实验和取舍都由智能体自己决定，它通过测量、阅读源码、改代码、编译、自检，最后提交正式评测。

## 当前成绩

下表是智能体自主研发的候选 `cand_03` 与原版 InfiniLM 的对比。测试条件：Modal NVIDIA L4、Qwen3-1.7B BF16、静态 KV 缓存、CUDA Graph 关闭。数据来自正式 AB/BA 配对评测，两组，取中位数。

| 负载 | 指标 | 原版 | cand_03 | 变化 |
|---|---|---|---|---|
| 并发四请求 | 首 token 延迟 TTFT（批内中位数） | 48.58 ms | 26.96 ms | **−44.5%** |
| | 每 token 延迟 TPOT | 16.69 ms | 16.58 ms | −0.6% |
| | 端到端延迟 E2E | 594.98 ms | 541.10 ms | **−9.05%** |
| | 总吞吐 | 215.1 tok/s | 236.6 tok/s | **+9.96%** |
| | 运行阶段峰值显存 | 4577 MB | 3983 MB | **−13.0%** |
| 单请求 | TTFT | 22.19 ms | 22.07 ms | −0.5% |
| | TPOT | 15.79 ms | 15.73 ms | −0.4% |
| | E2E | 511.45 ms | 509.60 ms | −0.4% |
| | 吞吐 | 62.57 tok/s | 62.80 tok/s | +0.4% |
| | 运行阶段峰值显存 | 4225 MB | 3631 MB | **−14.1%** |
| 正确性 | 贪心输出逐字一致 | — | 192/192 token | 全部一致 |

智能体完成的三项优化，正好覆盖赛题的三个方向：

| 赛题方向 | 智能体的改动 | 主要收益 |
|---|---|---|
| 内存管理与缓存 | 加载时校验输入嵌入层与 `lm_head` 逐位相同，确认后共享一份存储 | 显存 −594 MiB |
| 推理调度与执行 | 把同时到达的等长请求的 prefill 由串行四次合并为一次矩形批处理，条件不满足时回退 | TTFT −44.5%，吞吐 +9.96% |
| 推理计算与算子 | prefill 只对每个请求的最后一个位置做词表投影（256 行降到 4 行） | 消除合并带来的约 128 MiB 额外显存 |

适用范围：速度收益只在等长、同时到达的并发请求上出现；单请求的解码速度基本持平，因为 GEMV 已接近显存带宽上限。补充验证和局限见 [docs/results.md](docs/results.md)。

## 系统架构

```mermaid
flowchart TB
    subgraph Human["人提供（智能体无权修改）"]
        KB["先验知识库 kb_v6<br/>赛题规则 · roofline · Amdahl<br/>投机解码 · 权重共享 · 融合 · 启动开销 …"]
        Contract["评测契约 experiment_v6_x.json<br/>冻结的负载 / 精度 / 配置 / 预算"]
        Judge["裁判<br/>正式 AB/BA 配对评测 + 正确性门禁"]
    end

    subgraph Controller["控制器 mvp/evo_loop_v6_2.py"]
        Prompt["每步提示词<br/>契约 + 知识库索引 + 工作笔记 + 最近证据"]
        Budget["预算守卫<br/>花费 · 墙钟 · 编译 · 提交 · 工具输出"]
        Verifier["证据校验器<br/>引用的证据编号必须存在且一致"]
        Ledger["哈希链账本<br/>ledger.jsonl · spend_ledger.json"]
    end

    Agent["智能体大脑<br/>gpt-6.2-sol（codex exec，隔离环境）"]

    subgraph Tools["工具注册表 probe_registry"]
        Probe["探测工具<br/>profile · bandwidth_probe · memory_* ·<br/>execution_trace · read_config · repo_query · calc · knowledge_search"]
        Action["动手工具<br/>workspace_patch · workspace_build · quick_bench ·<br/>quick_correctness · gpu_experiment · revert · diff"]
    end

    subgraph Cloud["Modal NVIDIA L4"]
        WS["候选工作区<br/>InfiniLM 全源码树（Modal Volume，可叠加）"]
        Base["原版 InfiniLM<br/>@1510c26"]
    end

    KB --> Prompt
    Contract --> Prompt
    Prompt --> Agent
    Agent -- "决策 JSON：NEED_EVIDENCE / EXPERIMENT / SUBMIT / NO_GO" --> Verifier
    Verifier --> Budget
    Budget --> Probe
    Budget --> Action
    Probe --> Base
    Action --> WS
    Probe -- 证据 --> Ledger
    Action -- 证据 --> Ledger
    Ledger --> Prompt
    Budget -- SUBMIT --> Judge
    Judge --> WS
    Judge --> Base
    Judge -- "WIN / REJECT" --> Ledger
```

一次完整运行分三个阶段：

```mermaid
flowchart LR
    D["① 诊断<br/>空记忆，只读探测<br/>输出 PURSUE / NO_GO / TOOL_GAP"] --> R["② 方向排序门<br/>覆盖官方三方向 + 每类知识库技术 + 其他<br/>每项给上界公式或排除理由"]
    R --> E["③ 研发<br/>改源码 → 编译 → 快速测速 → 自检<br/>失败则自修或回滚，可叠加多个改动"]
    E -- SUBMIT --> J{"正式评测<br/>AB/BA × 2<br/>FP32 门禁 + 逐字一致"}
    J -- WIN --> E
    J -- REJECT --> E
    E -- NO_GO / 预算耗尽 --> F["输出最佳候选<br/>与对比表"]
```

各组件的细节、决策协议、预算、正确性门禁和防作弊措施见 [docs/architecture.md](docs/architecture.md)。

## 演进历程

| 版本 | 做法 | 结果 |
|---|---|---|
| v2（Kaggle T4） | 外部脚本指定源码范围和方向，智能体只出补丁 | TPOT 最好 +3.04%；属于受控代码生成 |
| v3（L4） | 去掉人工提示，智能体自己检索源码 | 合并重复 RoPE 调用，端到端 +0.04% |
| v4 | 内外双循环，人选定 GEMV | 新 GEMV 核快于 cuBLAS，TPOT −4.57%（旧门禁未计入成绩） |
| v5 | 补全指标、改进门禁、部分开放方向 | 没有有效成绩，并确认 GEMV 已接近带宽上限 |
| v6.0 | 只做诊断，智能体自己选方向 | 自主发现嵌入层与输出层权重重复 |
| v6.1 | 加入动手工具 | 权重共享 WIN，显存 −14% |
| v6.2 | 主动注入知识库索引，加方向排序门，跨运行记忆 | 合并 prefill + 末位置投影 WIN，并发吞吐 +9.96% |

## 仓库结构

```
mvp/                     智能体系统代码
  evo_loop_v6_2.py       当前主控制器（诊断 → 排序门 → 研发 → 提交）
  evo_loop_v6.py         隔离调用、诊断提示词、公共工具函数
  probe_registry.py      工具注册表（名称、版本、描述、成本估计）
  modal_v6_probes.py     探测工具的 Modal 实现
  modal_v6_1_actions.py  动手工具与正式评测的 Modal 实现
  evidence_verifier.py   证据校验与花费守卫
  probe_selftest_v6_2.py 运行前的工具自测
  replay_v6_2.py         独立回放与完整性校验
  verify_v6_2_*.py       评测侧补充验证（不计入成绩）
  evo_loop_v4.py 等      历史版本
kb_v6/                   通用先验知识库（卡片 JSON）
experiment_v*_l4.json    各版本的评测契约
runs_archive/            每次运行打成一个 .tar.gz（提示词、回复、证据、账本），索引见其中 README.md
reports/                 中期报告（Markdown / HTML / PDF）
docs/                    架构、结果和历史评审文档，索引见 docs/README.md
papers/                  17 篇相关文献的精读笔记
dashboard/               进度管理页的数据导出
scripts/pack_runs.sh     把运行目录打包进 runs_archive/
scripts/md_to_pdf.py     Markdown 转 PDF
```

## 运行方式

需要 Modal 账号（profile `modal2`）和可用的 `codex` CLI。

```bash
# 1. 工具自测：每个工具在无关张量上跑通才允许正式运行
python3 mvp/probe_selftest_v6_2.py --contract experiment_v6_2_l4.json --runs-dir runs_v6_2

# 2. 正式运行：诊断 → 方向排序 → 研发 → 正式评测
python3 mvp/evo_loop_v6_2.py --contract experiment_v6_2_l4.json --runs-dir runs_v6_2

# 3. 独立回放：核对账本哈希链、证据文件、隔离性与花费
python3 mvp/replay_v6_2.py --runs-dir runs_v6_2

# 4. 评测侧补充验证（泛化场景、批处理路径 logits 对照）
python3 mvp/verify_v6_2_hardening.py --candidate-id cand_03
```

运行目录 `runs_v6_2/` 不进 git。运行结束后用 `scripts/pack_runs.sh runs_v6_2` 打包进 `runs_archive/`。要回放历史运行，先解压对应的包，例如 `tar -xzf runs_archive/runs_v6_2.tar.gz`。

每次运行目录 `run_XX/` 下，包括：
- 每一步的提示词（`prompt_step_*.txt`）、回复（`reply_step_*.txt`）和隔离校验日志；
- `evidence/` 下的全部原始证据；
- `tool_trace.jsonl`、`spend_ledger.json`、`run_status.json`、`direction_ranking.json`。

## 实验条件与披露

- **智能体大脑**：使用外部商用模型 gpt-6.2-sol，不是组委会指定的模型。正式成绩将在指定模型公布后重新取得。
- **平台**：Modal L4 云端代理环境，不是组委会算力，也不是最终的边端设备。Modal 用量约 15.7 美元，全部由免费额度抵扣。
- **评测负载**：评测时会把提示文本重复截断到指定长度，因此并发负载总是等长、同时到达。
- **人工干预**：人修过若干工具缺陷，均记录在各运行目录的 `manual_interventions.jsonl` 中。v6.2 继承了智能体在 v6.1 中自己产出的候选和工作笔记，因此成绩属于跨运行的自主迭代。
- **运行环境污染（已修复）**：从 v3 到 v6.0 初期，内层智能体会加载宿主机上的全局指令文件。从 v6.0 起，每次调用都使用干净的隔离环境，并逐步核验。

## 关联资源

- 目标推理引擎：[InfiniTensor/InfiniLM](https://github.com/InfiniTensor/InfiniLM)（固定在 `1510c26`）
- 底层异构架构：[InfiniTensor/InfiniCore](https://github.com/InfiniTensor/InfiniCore)
- 赛题文档：[2026 秋季人工智能大赛 Agent 赛道](https://gxtctab8no8.feishu.cn/wiki/FyuWwTtz8iwE8CkszTQcV7KNnkf)
