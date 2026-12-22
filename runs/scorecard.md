# InfiniEvo MVP 演化审计与 Before/After 性能记分板

> 代理验证声明：所有 Kaggle Tesla T4 + Qwen2.5-0.5B-Instruct 数据均为 `proxy_only`，仅用于验证自主优化闭环与端到端数值门禁，不冒充最终边端成绩。

| Round | Verdict | Model | Target Hotspot | TTFT Before->After (Δ%) | TPOT Before->After (Δ%) | Tok/s Before->After | VRAM Resv MB (Δ%) | RSS MB (Δ%) | Correctness |
|---|---|---|---|---|---|---|---|---|---|
| R1 | STOP | `gpt-6.2-sol` | `python/infinilm/infer_engine.py::Inf` | 78.204 -> 79.429 (-2.06%) | 6.784 -> 6.811 (-0.93%) | 147.95 -> 147.33 | 1482.88 -> 1482.88 (0.0%) | 1188.18 -> 1180.42 (-0.65%) | PASS |
| R2 | REJECT | `gpt-6.2-sol` | `csrc/layers/attention/backends/stati` | - -> - (-%) | - -> - (-%) | - -> - | - -> - (-%) | - -> - (-%) | FAIL |
| R3 | STOP | `gpt-6.2-sol` | `csrc/layers/attention/backends/stati` | 81.706 -> 80.475 (1.18%) | 6.863 -> 6.756 (1.05%) | 146.23 -> 148.54 | 1482.88 -> 1482.88 (0.0%) | 1187.58 -> 1177.12 (-0.88%) | PASS |
| R4 | STOP | `gpt-6.2-sol` | `csrc/runtime/tensor/tensor.cc::Tenso` | 78.177 -> 77.746 (-0.54%) | 6.804 -> 6.627 (2.18%) | 147.5 -> 151.45 | 1482.88 -> 1482.88 (0.0%) | 1188.21 -> 1174.99 (-1.11%) | PASS |
| R5 | STOP | `gpt-6.2-sol` | `Static attention and its tensor layo` | 78.779 -> 77.554 (0.67%) | 6.807 -> 6.6 (2.63%) | 147.44 -> 152.14 | 1482.88 -> 1482.88 (0.0%) | 1188.44 -> 1173.82 (-1.23%) | PASS |

## Round 1 — STOP
- Timestamp: `2026-12-21T23:56:27Z` | Entry SHA256: `a29dd2fd20e1fb59`
- Hypothesis: Decode metadata is rebuilt through six from_list calls on every generation step. The profiler records 192 from_list calls across 32 steps and repeated scheduler/input construction, so reusing host-backed metadata buffers for single-token decode can reduce per-step allocation and pybind dispatch overhead without changing tensor values or precision.
- Touched files: `['python/infinilm/infer_engine.py', 'python/infinilm/infer_engine.py']` | Patch SHA256: `8b307665964ca60c`
- Reasons: Correct but below win bar (TPOT -0.93%, TTFT -2.06%, VRAM +0.00%)
- Kaggle run: https://www.kaggle.com/code/x1ngyu/infinilm-t4-candidate-eval

## Round 2 — REJECT
- Timestamp: `2026-12-22T00:19:22Z` | Entry SHA256: `68548cf9f11e9aa3`
- Hypothesis: On T4, unsupported FlashAttnVarlenFunc prefill still materializes contiguous Q/K/V tensors before CanMake, creating redundant CopyKernel launches and allocations. The profiler shows 1,608 CopyKernel launches across 384 layer-steps.
- Touched files: `['csrc/layers/attention/backends/static_attn.cpp']` | Patch SHA256: `04e0b7f00030c678`
- Reasons: Candidate crashed during execution
- Kaggle run: https://www.kaggle.com/code/x1ngyu/infinilm-t4-candidate-eval

## Round 3 — STOP
- Timestamp: `2026-12-22T00:40:07Z` | Entry SHA256: `3c8f1f2fb53679c9`
- Hypothesis: StaticAttentionImpl launches 1,608 CopyKernel operations across 16 tokens and 24 layers because singleton decode dimensions are permuted and materialized, while unsupported prefill FlashAttnVarlen paths allocate contiguous Q/K/V tensors and offset buffers before CanMake rejects them.
- Touched files: `['csrc/layers/attention/backends/static_attn.cpp', 'csrc/layers/attention/backends/static_attn.cpp', 'csrc/layers/attention/backends/static_attn.cpp']` | Patch SHA256: `b9b7c6ed8dff9e1f`
- Reasons: Correct but below win bar (TPOT +1.05%, TTFT +1.18%, VRAM +0.00%)
- Kaggle run: https://www.kaggle.com/code/x1ngyu/infinilm-t4-candidate-eval

## Round 4 — STOP
- Timestamp: `2026-12-22T01:05:45Z` | Entry SHA256: `19a500a4e8fab6b0`
- Hypothesis: Profiler data shows 1,176 remaining CopyKernel launches and about 92.3 ms CPU dispatch overhead across 16 decode tokens. Singleton-dimension stride checks force q_rope materialization, while repeated DeviceGuard construction adds roughly 9,000 GetDevice/SetDevice pairs. Treating size-1 and zero dimensions as contiguous, canonicalizing with zero-copy views, and reusing one worker-thread device guard removes those redundant copies and guard transitions without changing tensor values.
- Touched files: `['csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.cc', 'csrc/runtime/runtime.cc', 'csrc/execution/submit.hpp', 'csrc/engine/rank_worker.cpp', 'csrc/runtime/tensor/tensor.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/tensor/copy.cc']` | Patch SHA256: `c9550043a740a482`
- Reasons: Correct but below win bar (TPOT +2.18%, TTFT -0.54%, VRAM +0.00%)
- Kaggle run: https://www.kaggle.com/code/x1ngyu/infinilm-t4-candidate-eval

## Round 5 — STOP
- Timestamp: `2026-12-22T01:40:23Z` | Entry SHA256: `a60bdabd094c1dba`
- Hypothesis: Static attention can avoid the 720 decode copies and 72 rejected-prefill copies identified in prior rounds. Reusing the worker's device guard also targets roughly 9,000 redundant device-selection pairs, while cached dtype maps target 1.15 ms of conversion time over 32 calls.
- Touched files: `['csrc/runtime/tensor/tensor.cc', 'csrc/runtime/tensor/tensor.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/tensor/copy.cc', 'csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.hpp', 'csrc/runtime/runtime.cc', 'csrc/runtime/runtime.cc', 'csrc/execution/submit.hpp', 'csrc/engine/rank_worker.cpp', 'csrc/layers/attention/backends/static_attn.cpp', 'csrc/layers/quantization/none_quantization.hpp', 'csrc/layers/quantization/none_quantization.hpp', 'csrc/layers/quantization/none_quantization.cpp', 'csrc/layers/quantization/none_quantization.cpp', 'csrc/layers/quantization/none_quantization.cpp', 'python/infinilm/_core/utils.py', 'python/infinilm/_core/utils.py', 'python/infinilm/_core/utils.py', 'python/infinilm/_core/utils.py', 'python/infinilm/_core/tensor.py', 'python/infinilm/_core/tensor.py', 'python/infinilm/_core/tensor.py', 'python/infinilm/processors/basic_llm_processor.py', 'python/infinilm/processors/basic_llm_processor.py', 'python/infinilm/processors/basic_llm_processor.py', 'python/infinilm/processors/basic_llm_processor.py', 'python/infinilm/processors/basic_llm_processor.py']` | Patch SHA256: `db18eae95eb65391`
- Reasons: Correct but below win bar (TPOT +2.63%, TTFT +0.67%, VRAM +0.00%)
- Kaggle run: https://www.kaggle.com/code/x1ngyu/infinilm-t4-candidate-eval
