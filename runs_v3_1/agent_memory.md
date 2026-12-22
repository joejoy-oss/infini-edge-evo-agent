# InfiniEvo v3 Research Memory (Auto-Rendered View)

> Authoritative source: `agent_memory.jsonl` (append-only hash chain). Advisory only; never grants acceptance.

## Round 1 — CONDITIONAL (STOP)
- Category: `runtime_dispatch` | Target: `csrc/models/qwen3/qwen3_attention.cpp::Qwen3Attention::forward_static_` | Files: `['csrc/models/qwen3/qwen3_attention.cpp']`
- Hypothesis: Static Qwen3 attention launches RotaryEmbedding separately for Q and K. The profiler reports 896 RotaryEmbedding launches consuming 2.018 ms over the 16-token profile. The verified paired RoPE API accepts Q and K outputs together and submits one RotaryEmbedding operation, so using it for the static path should remove one launch per layer and preserve in-place results.
- Observed delta: `{'tpot_median_pct': 0.04, 'tpot_pairs': [-0.06, 0.64, 0.04], 'ttft_median_pct': -0.85, 'vram_median_pct': 0.0}`
- Distilled lesson: Correct but insufficient magnitude: Correct but below paired win bar (median TPOT 0.04% [pairs=[-0.06, 0.64, 0.04]], TTFT -0.85%, VRAM 0.0%)

## Round 2 — ANTI (REJECT)
- Category: `other_cpp` | Target: `none` | Files: `[]`
- Hypothesis: aborted_or_guard_rejected
- Observed delta: `{'tpot_median_pct': None, 'tpot_pairs': None, 'ttft_median_pct': None, 'vram_median_pct': None}`
- Distilled lesson: Rejected (No valid proposal produced within budget ()): ['No valid proposal']

## Round 3 — CONDITIONAL (STOP)
- Category: `operator_fusion` | Target: `csrc/models/qwen3/qwen3_attention.cpp::Qwen3Attention::Qwen3Attention` | Files: `['csrc/models/qwen3/qwen3_attention.cpp']`
- Hypothesis: Qwen3 executes separate Q and K RMSNorm launches in the non-fused path, accounting for 912 RmsNorm CUDA launches and 4.007 ms, with 840 recurring norm-to-GEMV and GEMV-to-norm adjacent pairs. The verified FusedQkNorm and FusedQkRmsNorm CUDA kernels dispatch ReducedFloatTypes with FP32 accumulation, so enabling the existing fused path for the float16 target can remove the two per-layer normalization launches without lowering precision.
- Observed delta: `{'tpot_median_pct': -0.1, 'tpot_pairs': [0.27, -0.1, -0.27], 'ttft_median_pct': -1.01, 'vram_median_pct': 0.0}`
- Distilled lesson: Correct but insufficient magnitude: Correct but below paired win bar (median TPOT -0.1% [pairs=[0.27, -0.1, -0.27]], TTFT -1.01%, VRAM 0.0%)
