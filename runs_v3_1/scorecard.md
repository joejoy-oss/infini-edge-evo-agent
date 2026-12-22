# InfiniEvo v3 零提示闭环自主演化记分板（Modal NVIDIA L4）

> 代理验证声明：所有 Modal L4 (SM 8.9) 数据均为 `proxy_only`，`autonomy_mode = controller_constrained_zero_hint_loop`（零人工 `--files`、零 `--focus-hint`、隔离空目录沙箱 + 全量工具轨迹与 prompt/reply 哈希链）。

- **A/A 硬门禁校准（AA_CALIBRATED）**：paired TPOT `[-0.47, -0.06, 0.08]%` (med `-0.06%`), paired TTFT `[-0.3, -0.43, 0.52]%` (med `-0.3%`), paired Peak VRAM `[0.0, 0.0, 0.0]%`。

| Round | Mode | Verdict | Queries (Acc/Blk) | Unique Files / Diff Lines | Paired Med TTFT Δ% | Paired Med TPOT Δ% (Pairs) | Peak VRAM Δ% | RSS Δ% | Correctness |
|---|---|---|---|---|---:|---|---:|---:|---|
| R1 | `controller_constrained_zero_hint_loop` | STOP | 23/0 | 1f / 7L | -0.85% | 0.04% (`[-0.06, 0.64, 0.04]`) | 0.0% | 0.57% | PASS |
| R2 | `controller_constrained_zero_hint_loop` | REJECT | 24/0 | 0f / 0L | -% | -% (`-`) | -% | -% | FAIL |
| R3 | `controller_constrained_zero_hint_loop` | STOP | 23/0 | 1f / 4L | -1.01% | -0.1% (`[0.27, -0.1, -0.27]`) | 0.0% | 0.3% | PASS |

## Round 1 — STOP
- Entry SHA256: `16740aeb9ac497b2` | Trace SHA256: `980b67b603f90951` | Patch SHA256: `20ecdc8162a917bb` | Oracle SHA256: `90dd9eccd483e84b`
- Target: `csrc/models/qwen3/qwen3_attention.cpp::Qwen3Attention::forward_static_` | Touched: `['csrc/models/qwen3/qwen3_attention.cpp']`
- Hypothesis: Static Qwen3 attention launches RotaryEmbedding separately for Q and K. The profiler reports 896 RotaryEmbedding launches consuming 2.018 ms over the 16-token profile. The verified paired RoPE API accepts Q and K outputs together and submits one RotaryEmbedding operation, so using it for the static path should remove one launch per layer and preserve in-place results.
- Reasons: Correct but below paired win bar (median TPOT 0.04% [pairs=[-0.06, 0.64, 0.04]], TTFT -0.85%, VRAM 0.0%)

## Round 2 — REJECT
- Entry SHA256: `3556da050f101532` | Trace SHA256: `2be5af9f4cb3085d` | Patch SHA256: `None` | Oracle SHA256: `None`
- Target: `none` | Touched: `[]`
- Hypothesis: aborted_or_guard_rejected
- Reasons: No valid proposal produced within budget ()

## Round 3 — STOP
- Entry SHA256: `49472f937e856e10` | Trace SHA256: `8e5466c81c1fe5d7` | Patch SHA256: `98ceb8d4764c7199` | Oracle SHA256: `90dd9eccd483e84b`
- Target: `csrc/models/qwen3/qwen3_attention.cpp::Qwen3Attention::Qwen3Attention` | Touched: `['csrc/models/qwen3/qwen3_attention.cpp']`
- Hypothesis: Qwen3 executes separate Q and K RMSNorm launches in the non-fused path, accounting for 912 RmsNorm CUDA launches and 4.007 ms, with 840 recurring norm-to-GEMV and GEMV-to-norm adjacent pairs. The verified FusedQkNorm and FusedQkRmsNorm CUDA kernels dispatch ReducedFloatTypes with FP32 accumulation, so enabling the existing fused path for the float16 target can remove the two per-layer normalization launches without lowering precision.
- Reasons: Correct but below paired win bar (median TPOT -0.1% [pairs=[0.27, -0.1, -0.27]], TTFT -1.01%, VRAM 0.0%)
