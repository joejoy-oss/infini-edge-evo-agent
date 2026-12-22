# InfiniEvo v3 Research Memory (Auto-Rendered View)

> Authoritative source: `agent_memory.jsonl` (append-only hash chain). Advisory only; never grants acceptance.

## Round 1 — CONDITIONAL (STOP)
- Category: `runtime_dispatch` | Target: `csrc/layers/linear/dense.hpp::dense_projection` | Files: `['csrc/layers/linear/dense.hpp']`
- Hypothesis: The dominant GEMV-like kernels consume 69.6% and 17.3% of CUDA time across 1,696 launches. Dense projections currently force Gemm::DefaultConfig, bypassing the verified implicit tuning path. Routing these Gemm submissions through implicit_config can preserve identical arithmetic while allowing the runtime tuning manager to select a faster batch-size-1 implementation.
- Observed delta: `{'tpot_median_pct': 0.04, 'tpot_pairs': [0.04, -2.41, 0.64], 'ttft_median_pct': -0.99, 'vram_median_pct': 0.0}`
- Distilled lesson: Correct but insufficient magnitude: Correct but below paired win bar (median TPOT 0.04% [pairs=[0.04, -2.41, 0.64]], TTFT -0.99%, VRAM 0.0%)

## Round 2 — ANTI (REJECT)
- Category: `other_cpp` | Target: `none` | Files: `[]`
- Hypothesis: aborted_or_guard_rejected
- Observed delta: `{'tpot_median_pct': None, 'tpot_pairs': None, 'ttft_median_pct': None, 'vram_median_pct': None}`
- Distilled lesson: Rejected (No valid proposal produced within budget (Static guard rejected your proposal: ['Patch[0] file outside allowed prefixes: csrc/models/qwen3/qwen3_attention.cpp', 'Patch[1] file outside allowed prefixes: csrc/models/qwen3/qwen3_attention.cpp']. Fix and resubmit (or read missing files)): ['No valid proposal']

## Round 3 — ANTI (REJECT)
- Category: `other_cpp` | Target: `none` | Files: `[]`
- Hypothesis: aborted_or_guard_rejected
- Observed delta: `{'tpot_median_pct': None, 'tpot_pairs': None, 'ttft_median_pct': None, 'vram_median_pct': None}`
- Distilled lesson: Rejected (No valid proposal produced within budget ()): ['No valid proposal']

## Round 4 — ANTI (REJECT)
- Category: `other_cpp` | Target: `none` | Files: `[]`
- Hypothesis: aborted_or_guard_rejected
- Observed delta: `{'tpot_median_pct': None, 'tpot_pairs': None, 'ttft_median_pct': None, 'vram_median_pct': None}`
- Distilled lesson: Rejected (No valid proposal produced within budget ()): ['No valid proposal']
