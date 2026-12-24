# 文档索引

## 当前版本

- [architecture.md](architecture.md)：v6.2 系统架构，包括组件、运行流程、工具、裁判、预算、隔离和已知局限。
- [results.md](results.md)：v6 的正式评测结果、补充验证、智能体的方向排序表和花费。
- [track2_spec_summary.md](track2_spec_summary.md)：赛题二原文的摘录与要点。

## 历史设计

以下文档按时间顺序排列，记录了从多角色设计到双循环的演进，部分内容已被 v6 取代。

| 文档 | 阶段 | 内容 |
|---|---|---|
| [agent_design_v1.md](agent_design_v1.md) | v1 | 最初的多角色整体设计，后因范围过大收缩为最小闭环 |
| [mvp_spec_v2.md](mvp_spec_v2.md) | v2 | 最小闭环规格 |
| [codebase_teardown_and_v3_blueprint.md](codebase_teardown_and_v3_blueprint.md) | v3 | 5 个开源实现的拆解，以及 v3 蓝图 |
| [opus55_two_loop_proposal.md](opus55_two_loop_proposal.md) | v4 | 内外双循环提案 |
| [v4_three_dimensions_plan.md](v4_three_dimensions_plan.md) | v4→v5 | 开放三大优化方向的方案草案 |

## 红队评审（Astra，gpt-6.3-astra）

| 文档 | 评审对象 |
|---|---|
| [codex_astra63_review.md](codex_astra63_review.md) | v1 设计 |
| [codex_astra63_review_v2.md](codex_astra63_review_v2.md) | v2 五轮结果 |
| [codex_astra63_v3_preflight.md](codex_astra63_v3_preflight.md) | v3 起飞前 |
| [codex_astra63_two_loop_consensus.md](codex_astra63_two_loop_consensus.md) | 双循环共识 |
| [codex_astra63_v4_review.md](codex_astra63_v4_review.md) | v4 三方向 |
| [codex_astra63_v4_speedup_review.md](codex_astra63_v4_speedup_review.md) | v4 第 1–2 轮提速 |

v6 阶段的评审结论（v6 设计评审、v6.2 WIN 红队审查）已经汇总进 [results.md](results.md) 和 [architecture.md](architecture.md) 的局限部分。

## 其他

- `../papers/`：17 篇相关文献的精读笔记。
- `../reports/`：中期报告和文献综述。
