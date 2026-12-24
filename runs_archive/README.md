# 运行记录归档

每次运行的完整记录打成一个包。包里有：
- 每一步的提示词、回复、codex 会话日志；
- `evidence/` 原始证据；
- 账本：`tool_trace.jsonl`、`spend_ledger.json`、`ledger.jsonl`；
- `run_status.json` 和 `manual_interventions.jsonl`。

解压后，就可以用对应版本的 `mvp/replay_*.py` 独立回放：

```bash
tar -xzf runs_archive/runs_v6_2.tar.gz      # 解压出 runs_v6_2/
python3 mvp/replay_v6_2.py --runs-dir runs_v6_2
```

新运行结束后，用 `scripts/pack_runs.sh runs_vX` 打包。解压出来的 `runs*/` 目录不进 git。

| 包 | 阶段 | 结果 |
|---|---|---|
| `runs.tar.gz` | v2，Kaggle T4，Qwen2.5-0.5B | 5 轮，TPOT 最好 +3.04% |
| `runs_v3.tar.gz` | v3.0，L4，零提示 | 4 轮，合并重复 RoPE 调用 |
| `runs_v3_1.tar.gz` | v3.1，L4，零提示 | 3 轮，端到端 +0.04% |
| `runs_v4.tar.gz` | v4，内外双循环（GEMV） | TPOT −4.57%（旧门禁下未计成绩） |
| `runs_v5_val.tar.gz` | v5 验证 | 回退到 0.97×，原因是第一版核偏弱且没有继承 |
| `runs_v5_1.tar.gz` | v5.1 | GEMV 1.0117×，被门禁否决；调度方向的补丁失败 |
| `runs_v5_2.tar.gz` | v5.2，FP32 校准门禁 | 选了 batch4 GEMM 方向，因 third_party 不可改而中止 |
| `runs_v6_0.tar.gz` | v6.0，只做诊断 | diag_04 自主发现嵌入层与 lm_head 权重重复 |
| `runs_v6_1.tar.gz` | v6.1 第一次 | 研发步数上限（28）太小，刚定位到目标代码就耗尽，NO_GO；随后调高上限 |
| `runs_v6_1_official.tar.gz` | v6.1 第二次 | 智能体跨步遗忘、反复重读源码，人工中止；随后加入工作笔记 |
| `runs_v6_1_v2.tar.gz` | v6.1 第三次 | 网络重连日志被误判为隔离违规，中止 |
| `runs_v6_1_v3.tar.gz` | v6.1 正式运行 | cand_01 权重共享 WIN，显存 −14% |
| `runs_v6_2.tar.gz` | v6.2 正式运行与补测 | cand_03 WIN：batch4 吞吐 +9.96%，E2E −9.05%，显存 −13% |
