# InfiniEvo v4 方案草案：全面开放赛题二三大优化方向（供 Astra 6.3 共识审查）

日期：2026-12-23  
背景：v3.0（4 轮）与 v3.1（3 轮）在 Modal NVIDIA L4（SM 8.9 + `Qwen/Qwen3-1.7B`，总计花费 `$2.59` / `$30` 余额 `$27.41`）上已完成端到端零提示闭环、A/A 硬门禁、永久冻结 `original_oracle.json`、`codex_*.jsonl` 严格 fail-closed 零旁路审计与 `replay_v3.py` 独立回放验真（`v3.1 R1` 自主发现并修复 Qwen3 双次 RoPE 融合，RoPE 启动 896→448，-50.0%，总 CUDA 启动 -6.43%，正确性 100%）。但由于 `third_party/InfiniCore`（`InfiniOps`/`InfiniRT`）被完全锁死且无独立 CUDA kernel 编译通道、图捕获也未开放，L4 上占 86.9% GPU 时间的 `internal::gemvx::kernel`（`InfiniOps/src/native/cuda/ops/gemm/blas.h` 调用的 `cublasGemmStridedBatchedEx`）成为物理天花板，导致端到端 TPOT 仅 +0.04%（STOP）。

---

## 一、论文（17 篇）与 5 个代码库如何处理赛题二三大优化方向

赛题二第 3 项明确要求 Agent 自主完成三类优化：**(1) 推理计算及算子实现优化**、**(2) 内存管理与缓存机制优化**、**(3) 推理调度与执行流程优化**。

### 1. 推理计算及算子实现优化（Compute & Operator/Kernel）
- **同源基线 `EngineTailor`**：把高占比算子与相邻短核融合（GEMV 定制核、Norm+RoPE+KV 融合、SwiGLU 融合）直接纳入可编辑平面，并强制经过永久冻结 oracle 与端到端成对验收。
- **`KernelOPT`（`TorchedHat/KernelOPT`）+ `ModelBlaster`（`ucb-bar/ModelBlaster`）**：在剖析层输出中性的相邻算子序列与时间份额，让 Agent 自主选择单算子特化（如 batch=1 decode GEMV）或融合（prologue/epilogue/pointwise chain），并强制用**端到端模型评测**拦截“局部微基准快、整模型持平或倒退”的 29% 组合鸿沟。
- **`Astra`（SGLang CUDA）+ `EvoEngineer` + `KernelSeek`**：允许 Agent 直接编写/修改生产级 `.cu/.cuh` 核函数（向量化 `half2`/`bfloat162` 访存、warp 归约、split-K、LICM），并用 `Free -> Full` 去锚定探索与编译前相似度去重节省编译成本。
- **对比我们 v3 的差距**：v3 把整个 `third_party/` 一刀切禁掉，又没有给 `InfiniLM` 开放 `.cu` 编译通道，导致占 86.9% 时间的 `gemvx` 算子完全不可动。

### 2. 内存管理与缓存机制优化（Memory & KV Cache）
- **`EngineTailor` + `EngineAgent` + `ModelBlaster`**：允许 Agent 动用三类抓手：(a) KV Cache 布局/紧凑存储与原地写入（消除中间拷贝缓冲）；(b) 静态工作区（scratchpad）与非重叠激活张量复用；(c) 内存池热路径优化（`InfiniRT/src/reusable_memory_pool.cc` 中按 size-class 分配、降低 `std::mutex` 与重复 `DeviceGuard` 争用、减少碎片与峰值显存）。
- **对比我们 v3 的差距**：v3 只开了 `csrc/cache/` 与 `csrc/runtime/`，锁死了 `InfiniRT/src/reusable_memory_pool.cc`，且原始 Fact Sheet 尚未提供内存分配热点（每步 `allocateMemory` 次数、最大单次分配字节、KV Cache 实际占用 vs 总显存拆分）。

### 3. 推理调度与执行流程优化（Scheduling, Graph Capture & Execution Flow）
- **`EngineTailor` + `ModelBlaster`（`graph_hints/v1`）**：跨 7 个云/边端硬件，第一步最高收益往往来自**消除框架与发射开销**（CUDA Graph / 静态执行图捕获与回放、下沉逐 token 循环与采样、消灭 host-device 隐式同步）。
- **`KernelSeek`（先外围后内核）+ `PerfAgent`（防早停）**：在平台期强制检查 host 侧隐式同步（如 `to_numpy`、`from_list`、逐层 `BlasSetStream`/`SetDevice`），并记录“某算子更快但破坏 Graph Capture”的反面 `ANTI` 经验。
- **对比我们 v3 的差距**：`InfiniLM` 本身已有 `csrc/execution/graph/graph.cc`（459 行），但 `experiment_v3_l4.json` 写死了 `enable_graph: false`（且评测器固定传入 `enable_graph=False`），Agent 若想在不破坏外部接口和正确性的前提下启用或改进引擎内部 decode 图捕获或调度链路，既看不到图捕获相关的剖析事实，也可能在默认参数下无法发挥收益。

---

## 二、InfiniEvo v4 全面放开三大方向的工程方案（安全、快速增量、零作弊）

核心原则：**保持 v3 全部已通过 Astra 6.3 签字的审计底座（A/A 硬门禁、永久冻结 `original_oracle`、Codex 禁用工具 + 纯 JSONL 白名单 fail-closed、`replay_v3.py` 独立回放）一字不松**，仅在编辑面、快速增量构建面和中性剖析事实上做精准升级：

### 1. 分层开放编辑白名单（全面覆盖赛题三大方向，绝不污染只读源码树）
所有编辑均只作用于 `/tmp/work_cand` 临时副本，`src_ro` 永不修改：
- **方向一（推理计算及算子实现）**：
  - 放开 `csrc/layers/`、`csrc/models/`
  - 新增**第一方隔离 CUDA 算子扩展区 `csrc/agent_kernels/`**（允许 Agent 新增或修改 `.cu/.cuh/.cpp/.hpp`，通过 `xmake.lua` 预留的通配规则自动编入 `infinilm_runtime`，单核增量编译仅 ~10–20 秒！）
  - 放开 `third_party/InfiniCore/submodules/InfiniOps/src/native/cuda/ops/`（聚焦 CUDA 算子实现，如 `gemm/blas.h`、`matmul/`、`rms_norm/`、`rope/`、`swiglu/`、`fused_*`；后端在 Volume 持久化 `build_cache/InfiniOps` 的 Ninja 构建目录，改单文件增量重编 `libinfiniops.so` 预计仅 ~20–45 秒，绝不重编 35 分钟全量 FlashAttn！）
- **方向二（内存管理与缓存机制）**：
  - 放开 `csrc/cache/`、`csrc/runtime/`
  - 放开 `third_party/InfiniCore/submodules/InfiniRT/src/`（`reusable_memory_pool.cc` 等，仅 3 个源文，Ninja 增量重编 `libinfinirt.so` 仅 ~5 秒！）
- **方向三（推理调度与执行流程）**：
  - 放开 `csrc/execution/`（含 `graph/graph.cc`、`submit.hpp`）、`csrc/engine/`、`python/infinilm/`
  - 契约评测配置保持对外统一接口不变，同时在中性 Fact Sheet 中新增“执行开销与显存拆解”事实（不给人工提示，仅给客观测量值：CUDA Graph 当前状态、GPU/CPU 时间比、显存拆解：权重 vs KV/缓冲 vs 峰值、`allocateMemory`/同步事件计数）。

### 2. 严格保留且加强的安全与公平红线
- 仍硬禁：`test/`、`tests/`、`examples/`、`scripts/`、`mvp/`、`experiment*.json`、`xmake.lua`、`CMakeLists.txt`、`third_party/json/`、`third_party/spdlog/`、`third_party/InfiniCore/submodules/InfiniOps/cmake/`。
- `guard.py` 增强：
  - 新增对 `.cu/.cuh` 补丁的防作弊扫描：严禁精度降级（`__nv_fp8`、`FP8`、`INT8`、`INT4`、`CUBLAS_COMPUTE_32F_FAST_TF32`、`CUBLAS_COMPUTE_16F` 替代 FP32 累加若引发漂移——注意：标准 `CUBLAS_COMPUTE_32F` 保持不变，禁止 TF32/FP8/INT8 捷径）、禁止跳过计算、禁止内联 `system/popen/dlopen`；
  - 放宽单轮 diff 预算以适配真实 CUDA kernel 编写：从 `120` 行适度提升到 `max_unique_files: 4`, `max_diff_lines: 260`（且支持在 `csrc/agent_kernels/` 创建新文件，经 `guard.py` 校验路径和内容，不再被 `file not found` 卡死）。
- 正确性门禁零妥协：仍由 Volume 永久冻结的 `original_oracle.json`（6 组标准 + 边界/隐藏用例）一票否决，任何精度漂移或边界不匹配立即 `REJECT`！

### 3. 强化自主性防盲搜卡死机制（吸收 `KernelOPT` + `ModelBlaster` + `EvoEngineer`）
- **中性 Execution Fact Sheet v2**：除 Top-12 CUDA 算子和相邻算子对外，新增：(1) CPU vs GPU 时间占比；(2) `memory_breakdown`（加载前/加载后/推理峰值显存与 Host RSS）；(3) 标注每个 Top CUDA 热点对应的精确源码目录归属（纯中性映射，覆盖 `InfiniOps/src/native/cuda/ops/`、`InfiniRT/src/`、`csrc/`），帮助 Agent 在首轮即精准下钻。
- **三方向 Move-Set 覆盖追踪**：在 `agent_memory.jsonl` 中自动追踪三大方向（`compute_kernel` / `memory_cache` / `execution_schedule`）的尝试与收益，连续 2 轮在同一方向未过线时发出中性方向切换提示（不指定具体改法），避免 4 轮全卡在同一条路。
- **编译前预检**：新增或修改 `.cu/.cpp` 后，按 `InfiniRT -> InfiniOps -> InfiniLM` 最小依赖链增量重编，沿用 `import_smoke -> ldd -r symbol_check -> 4-token smoke_inference -> 3× paired A/B` 漏斗，外层 4200s + 动态 worker clamp 不变。

---

## 三、待与 Astra 6.3 确认的关键风险与完整 TODO 清单

希望 Astra 6.3 重点审查以下 4 个潜在风险点并给出修改意见：
1. **增量重编 `InfiniOps` 的稳定性与耗时**：在 Volume 上持久化 `build_cache/InfiniOps`（Ninja 目录）后拷贝/增量重编是否会因路径变化（`/tmp/InfiniLM_build` vs `/tmp/work_cand`）导致 Ninja 触发全量 35 分钟重编？是否应改用固定构建路径（例如 `/tmp/work_build` 顺序建完 base 再建 cand）或优先通过第一方 `csrc/agent_kernels/`（xmake `add_files("csrc/agent_kernels/*.cu")` + `ccache`）来承载自定义 CUDA kernel，避免触碰 35 分钟 Ninja 树？
2. **自定义 CUDA 核（`csrc/agent_kernels/`）与 `InfiniOps` 内部修改如何权衡**：如果允许直接改 `InfiniOps/src/native/cuda/ops/gemm/blas.h`（纯头文件！）是否也会触发大面积 `.cu` 重编？如何验证增量编译时间一定可控在 60 秒以内？
3. **精度与 `CUBLAS` 计算类型红线**：在 BF16/FP16 GEMM/GEMV 中，什么是合法的同精度优化（如自定义 FP16/BF16 输入 + FP32 累加的 warp GEMV kernel、cuBLASLt heuristic/algo 选择、消除冗余 `cublasSetStream`、CUDA Graph 捕获），什么是非法降精度（FP8/INT8/TF32 或跳过累加精度）？`guard.py` 应如何精确界定？
4. **单轮放开 `create_file`（新建 `.cu` 文件）对 `guard.py`、`modal_backend.py`、`replay_v3.py` 的审计影响**：如何保证新建文件同样 100% 经过 trace 证据绑定、哈希链与独立回放校验？

### 拟定完整 TODO 实施计划（达成共识后按序执行）
1. **TODO-1（后端增量编译验证，预计 15 分钟）**：实测固定路径增量重编 `InfiniRT`（~5s）、`InfiniOps` 单文件（验证是否 <60s，否则采用 `csrc/agent_kernels/*.cu` 独立快速 CUDA 扩展通道 + `InfiniRT` 增量），并接入 `xmake` CUDA 编译支持。
2. **TODO-2（契约与守卫升级，预计 10 分钟）**：新增 `experiment_v4_l4.json` 开放三大方向（算子实现、内存/缓存、调度/执行图），升级 `guard.py`（支持受控 `create_file` + CUDA 核防作弊规则 + 260 行 diff 预算）与 `replay_v3.py`（兼容 `create_file` 审计）。
3. **TODO-3（中性 Fact Sheet v2 + 短链验真，预计 15 分钟）**：补充显存拆解与 CPU/GPU 占比中性事实；先做 1 次短链验真（验证增量编 `.cu` / `InfiniRT` / `InfiniOps` 耗时、符号检查、永久 oracle 校验与独立 `replay_v3.py` 全过）。
4. **TODO-4（正式 4–6 轮全开放零提示自主演化，预计 35–50 分钟，预算 ~$1.5–$2.5）**：在 Modal L4（`modal2`）上让 `gpt-6.2-sol` 自主横跨三大方向（算子/内存/调度）进行 4–6 轮零提示演化，力争打出经永久 oracle + 3× 成对 A/B 验证的真实端到端 `WIN`（TPOT / TTFT / VRAM 实质性改善）。
5. **TODO-5（独立复测、汇总 PERF 对比表与推送 GitHub，预计 10 分钟）**：对最优轮次执行 `replay_v3.py --re-eval-round` 产出 `experiment_replayed` 收据，更新中期报告草稿并推送 GitHub，在终端输出完整前后 PERF 对比表。
