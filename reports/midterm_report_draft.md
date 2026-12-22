# 2026 秋季启元人工智能大赛 · 赛题二中期技术报告（初稿）

> **项目名称**：InfiniEvo — 面向 InfiniLM 的边端推理引擎自主进化智能体  
> **目标引擎**：`InfiniTensor/InfiniLM`（固定提交 `1510c26127cefce87056cab15386e75e135e4aad` 及 4 个固定子模块）  
> **仓库地址**：`https://github.com/joejoy-oss/infini-edge-evo-agent`  
> **代理验证声明（`proxy_only = true`）**：本中期报告中所有性能数据均在 **Kaggle Tesla T4（SM 7.5）+ `Qwen/Qwen2.5-0.5B-Instruct`** 代理平台上实测获得，严格用于验证自主研发闭环、端到端编译评测、正确性门禁与可复现审计链，不冒充组委会最终边端目标硬件成绩。

---

## 1. 阶段目标与整体架构

针对“2026 秋季启元人工智能大赛 · Agent 赛道赛题二（边端推理引擎自主进化智能体）”的四项核心评审维度（Agent 自主研发能力、边端运行与正确性一票否决门禁、推理性能优化效果、完整可复现性），本阶段在接收组委会正式边端硬件前，完成了从文献调研、架构红队评审、云端代理平台全栈编译、数值基线剖析，到 **5 轮真实自主演化闭环**的端到端建设。

### 1.1 云控解耦极简架构（经红队评审定型）

在前期 17 篇系统级自主优化核心文献精读（见仓库 `reports/infini_edge_evo_agent_17papers_survey.md`）与 Codex `gpt-6.3-astra` 红队架构审查（见 `docs/codex_astra63_review.md`）基础上，团队摒弃了重型多 Agent 编排与虚拟仿真器，采用 **“云端控制面 + 隔离编译评测面 + 不可篡改审计账本”** 三层解耦极简 MVP 架构（仅 5 个核心脚本，约 1,000 行代码）：

1. **实验契约冻结层（`experiment.json`）**：冻结 `InfiniLM` 及 `InfiniCore` / `InfiniRT` / `InfiniOps` / `InfiniCCL` 全部 5 仓 commit SHA、固定测试负载（`short_32_32`、`med_128_32`、`long_512_32` 及非对齐边界用例 `boundary_17_11`）、确定性贪婪采样参数（`temperature=1.0, top_k=1, top_p=1.0, seed=42, enable_prefix_caching=False`）、严格编辑白名单（仅允许修改 `csrc/` 与 `python/infinilm/`）、禁止降精度静态门禁与保守胜出门槛（TPOT ≥ 3% 或 TTFT ≥ 5% 或 VRAM ≥ 10%，且非目标项回退 ≤ 2%、显存/内存增幅 ≤ 5%）。
2. **自主研发控制面（`mvp/propose_patch.py`）**：运行于轻量级控制机，调用 Codex CLI（`gpt-6.2-sol`，`--sandbox read-only`，推理强度 `high`），向其注入真实采集的 Before/After 性能剖析数据、历史轮次成败账本与固定版本的源码切片，强制输出结构化 JSON 的精确 `SEARCH/REPLACE` 补丁，并执行白名单校验、降精度正则拦截与单点唯一匹配校验。
3. **隔离编译与评测面（`mvp/kaggle_eval_driver.py` + `build_candidate.py` + `check_candidate.py` + `profile_once.py`）**：挂载预编译缓存数据集 `x1ngyu/infinilm-t4-prebuilt-cache`（31.6 MB，纯 Python 补丁 0 秒编译、C++ 补丁自动 `xmake` 全量重编），在同一会话、同一 GPU 上以独立子进程依次执行同会话 Before 基线剖析（含 `torch.cuda.mem_get_info()` 真实显存、`psutil` Host RSS、`cProfile` 与 `torch.profiler`）、候选补丁应用与编译、After 主评测与独立冷启动复测（核对 4 组用例 100% 贪婪 Token 一致性与常驻破坏对照组 `standing_broken_control`），并取主评测与独立冷复测中的保守值进行 `WIN / STOP / REJECT` 仲裁，杜绝噪声导致的虚假胜出。
4. **哈希链审计与独立重放（`mvp/record_run.py` + `mvp/replay.py`）**：每轮评测结果、提示词 SHA256、输入源码哈希、补丁哈希、差异 diff 与完整前后数值追加写入哈希链账本 `runs/ledger.jsonl`，并自动生成 `runs/scorecard.md`；任何评审方均可运行 `python3 mvp/replay.py` 独立核验全链路无篡改。

---

## 2. 代理平台构建与基线性能深度剖析

### 2.1 固定版本全栈构建与 SM 7.5 适配

在 Kaggle Tesla T4（CUDA 13.0，Compute Capability 7.5）环境中，团队从源码完整构建了固定版本的 `InfiniRT` + `InfiniOps` + `InfiniCCL` + `InfiniLM` 全栈，并打包为私有复现数据集 `x1ngyu/infinilm-t4-prebuilt-cache`。构建阶段解决了 4 项关键工程阻塞：

- **CUDA Driver Stub 缺失**：Kaggle 容器内 `/usr/local/cuda/lib64/stubs` 为空，通过 `ldconfig` 定位真实驱动 `libcuda.so.1` 并软链传入 `CUDA_cuda_driver_LIBRARY` 完成 `InfiniOps` 链接。
- **T4 SM 7.5 可选 SM80+ 算子符号兜底**：`FlashAttnWithKvcache`、`FlashAttnVarlenFunc`、`W4MarlinParameters` 等 SM80+ 算子未在 SM 7.5 编译，通过在 `operator.h` 与 `infini/ops.h` 为未编译算子添加受限主模板抛错兜底，完整保留了所有已编译算子（`nm -D` 精确校验），确保无运行时误触发。
- **确定性贪婪解码基准**：修正 `temperature=0.0` 无固定种子与前缀缓存导致的边界用例漂移，统一锁定 `temperature=1.0, top_k=1, top_p=1.0, seed=42, enable_prefix_caching=False`，使全部 4 组用例在跨进程复测中达到 **100.0% Token 一致性**。
- **真实显存采集修正**：发现 `InfiniLM` 通过 `InfiniRT` 直接调用 `cudaMalloc` 绕过了 PyTorch 分配器（导致 `torch.cuda.max_memory_allocated()` 恒为 0 MB），在 `mvp/profile_once.py` 中升级为 `torch.cuda.mem_get_info()` 实时读取设备已用显存，准确捕获到基线真实显存占用为 **1482.88 MB**。

### 2.2 基线性能数据与三大真实热点发现

表 1 汇总了固定基线 `Qwen/Qwen2.5-0.5B-Instruct`（`batch_size=1`, `static_eager` 与 `static_graph`）在 Kaggle Tesla T4 上的实测数值（详见 `runs/baseline/baseline_perf.json`）：

| 配置 | 用例（输入/输出） | TTFT 中位数 (ms) | TTFT p95 (ms) | TPOT 中位数 (ms/tok) | 解码吞吐 (tok/s) | E2E 中位数 (ms) | 真实 GPU 显存 (MB) | Host RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `static_eager` | `short_32_32` | 29.903 | 30.680 | 6.443 | 155.21 | 230.003 | 1482.88 | 1185.37 |
| `static_eager` | `med_128_32` | 44.909 | 45.707 | 6.811 | 146.82 | 256.287 | 1482.88 | 1185.37 |
| `static_eager` | `long_512_32` | 177.154 | 178.252 | 7.486 | 133.58 | 411.697 | 1482.88 | 1185.37 |
| `static_eager` | `boundary_17_11` | 29.527 | 29.892 | 6.478 | 154.37 | 94.078 | 1482.88 | 1185.37 |
| `static_graph` | `med_128_32` | 45.421 | 45.800 | 6.975 | 143.36 | 262.725 | — | 1207.89 |

结合 `cProfile` 与 `torch.profiler`（`med_128_32` 16 tokens × 24 layers = 384 层步），剖析发现以下三项直接指导自主优化的核心性能瓶颈：

1. **97% 耗时位于 C++ 后端与极高的算子启动/拷贝开销**：32 步总耗时约 253 ms 中，`InferEngine.forward()` 占 246.9 ms（97.5%）。16 个 token 触发高达 **6,536 次 CUDA Kernel 启动**（约 408 次/token），其中 **CPU 侧调度耗时达 97.3 ms**（接近 CUDA GPU 执行时间 129.3 ms）。
2. **`CopyKernel<__nv_bfloat16>` 高频异常（1,608 次 / 16 tokens，占比 24.6%）**：精确定位其全部来源为：(a) `TensorImpl::is_contiguous()` 未忽略 `shape[i] == 1` 的单维步长，导致单步解码时从融合 `[Q, K, V]` 切片的 `q_rope` 与注意力输出 `out` 每次均判定非连续，每层每步额外触发 2 次 GPU `CopyKernel` 与显存分配（共 720 次/16 tokens）；(b) `StaticAttentionImpl::forward` 在不支持 `FlashAttnVarlenFunc` 的设备上仍先完成 `Q/K/V` 连续化拷贝与 H2D 偏移分配再调用 `CanMake` 失败丢弃（共 72 次冗余拷贝/prefill）；(c) 其余 768 次为静态 KV Cache 更新拷贝。
3. **高频 `DeviceGuard` 往返与 SM 7.5 架构约束**：`submit()` 与 `allocateMemory()` 每 16 tokens 构造约 9,000 次 `infini::rt::DeviceGuard`，而底层 `DeviceGuard` 即便已在目标设备上仍在析构时重复调用 `SetDevice`，造成约 18,000 次冗余 CUDA Runtime API 调用。同时，`static_graph` 因 SM 7.5 无 `FlashAttnWithKvcache` 退回 eager（同为 6,536 次启动），且模型按配置权重以 `__nv_bfloat16` 运行并回退 `magma_sgemmEx_kernel`——根据公平性契约，Agent 严禁通过修改模型精度谋取虚假提速。

---

## 3. 五轮真实自主演化实验与 Before/After 数值对比

本阶段由 `gpt-6.2-sol` 完全自主生成补丁，在 Kaggle Tesla T4 上执行了 **5 轮端到端编译与双进程同会话 Before/After 评测**（全部过程人工零手写优化代码，完整记录于 `runs/ledger.jsonl` 与 `runs/scorecard.md`）。

### 3.1 跨轮次总览与单调演进轨迹

| 轮次 | 仲裁 | 修改范围与核心机制 | TTFT Δ% (主/保守) | TPOT Δ% (主/保守) | 吞吐 (tok/s) | CUDA 启动 / CopyKernel | 正确性 |
|---|---|---|---:|---:|---:|---:|---|
| **R1** | `STOP` | Python（1 文件）：复用 `InferEngine.generate` 解码元数据缓冲 | -1.57% / -2.06% | -0.40% / -0.93% | 147.95→147.33 | 6,536 / 1,608 | PASS (4/4) |
| **R2** | `REJECT` | C++（1 文件）：调用 `FlashAttnVarlenFunc::active_implementation_indices` | —（导入期缺失符号） | — | — | — | FAIL（拦截） |
| **R3** | `STOP` | C++（1 文件，3 处）：`static_attn.cpp` 元数据 `CanMake` 探测 + `seq_len==1` 零拷贝 | +1.51% / +1.18% | +1.56% / +1.05% | 146.23→148.54 | 6,104 / 1,176 (-26.9%) | PASS (4/4) |
| **R4** | `STOP` | C++（6 文件，11 处）：`is_contiguous()` 忽略 size=1 维 + `ActiveDeviceScope` 复用 | +0.55% / -0.54% | +2.60% / +2.18% | 147.50→151.45 | 5,816 / 888 (-44.8%) | PASS (4/4) |
| **R5** | `STOP` | C+++Python（12 文件，31 处）：综合 R3+R4 + 无锁原子快路径 + dtype 字典缓存 | **+1.55%** / +0.67% | **+3.04% / +2.63%** | **147.44→152.14** | **5,744 / 816 (-49.3%)** | PASS (4/4) |

### 3.2 Round 5（当前最优自主演化候选）逐用例 Before vs After 详细指标

Round 5 补丁由 `gpt-6.2-sol` 自主生成并跨越 12 个 C++/Python 文件（共 31 处改动），一次通过 `xmake` 全量编译（710.9 s）与全部 4 组用例 100% 贪婪 Token 精确匹配校验：

| 测试用例 | TTFT Before (ms) | TTFT After (ms) | TTFT 提升 | TPOT Before (ms/tok) | TPOT After (ms/tok) | TPOT 提升 | 吞吐 Before (tok/s) | 吞吐 After (tok/s) | 贪婪 Token 匹配 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_32_32` | 28.393 | 28.297 | +0.34% | 6.356 | 6.125 | **+3.63%** | 157.34 | **163.26** | 100.0% |
| `med_128_32` | 42.276 | 41.917 | +0.85% | 6.720 | 6.517 | **+3.02%** | 148.80 | **153.44** | 100.0% |
| `long_512_32` | 165.669 | 162.449 | **+1.94%** | 7.344 | 7.158 | **+2.53%** | 136.17 | **139.71** | 100.0% |
| `boundary_17_11` | 27.834 | 27.260 | **+2.06%** | 6.333 | 6.181 | **+2.40%** | 157.90 | **161.77** | 100.0% |
| **3 常规用例均值（主评测）** | **78.779** | **77.554** | **+1.55%** | **6.807** | **6.600** | **+3.04%** | **147.44** | **152.14 (+3.19%)** | **PASS** |
| **独立冷启动复测均值** | 78.779 | 78.255 | +0.67% | 6.807 | 6.628 | **+2.63%** | 147.44 | 151.48 (+2.74%) | **PASS** |

微架构级指标印证了端到端提速的真实物理来源：
- `CopyKernel<__nv_bfloat16>` 启动次数从 **1,608 次降至 816 次（-49.25%）**，GPU 执行时间从 **5.84 ms 降至 3.136 ms（-46.3%）**；
- 16 tokens 总 CUDA Kernel 启动次数从 **6,536 次降至 5,744 次（-12.12%）**；
- Python `cProfile` Top-5 热点中原本耗时 1.15 ms 的 `infinicore_to_numpy_dtype` 彻底消失；
- 设备显存占用零增长（`1482.88 MB -> 1482.88 MB`，冷复测 `1470.88 MB`），Host RSS 峰值下降 **1.23%**（`1188.44 -> 1173.82 MB`）。

### 3.3 自主反馈学习与严谨门禁的价值体现

这 5 轮实验完整展示了真实工业级自主优化系统的三个关键闭环特性：

1. **从失败中定位真实热路径（R1 → R3）**：R1 尝试优化 `InferEngine.generate`，剖析数据立即证伪该路径未被 `LLM.generate` 调用；R2 在 C++ 中误用了 SM 7.5 未导出的 `active_implementation_indices` 符号，隔离评测面捕获 `ImportError` 判为 `REJECT` 并把报错回灌账本；R3 随即切换至 `CanMake` 零分配元数据探测，实现首次全用例一致提速。
2. **由浅入深的跨层协同演化（R3 → R4 → R5）**：Agent 依据 R3 剩余 1,176 次拷贝的线索，进一步穿透到底层 `csrc/runtime/tensor/` 与 `csrc/execution/submit.hpp`，推动保守 TPOT 提升沿 `-0.93% → +1.05% → +2.18% → +2.63%`（主评测达 `+3.04%`）单调爬升。
3. **拒绝放松门槛的工程诚实性**：尽管 R5 主评测平均 TPOT 提升（+3.04%）以及 `short_32_32`（+3.63%）、`med_128_32`（+3.02%）均已越过 3.0% 线，但独立冷启动复测结果为 +2.63%，保守仲裁引擎严格判定为 `STOP` 而未放宽阈值。这证明我们的评估与仲裁面能够有效防止噪声驱动的“伪胜出”。

---

## 4. 可复现性与独立审计验证

全部 5 轮实验产物均已按统一契约归档并支持一键复验：

- **独立哈希链校验**：执行 `python3 mvp/replay.py`，对 `runs/ledger.jsonl` 中的全部 5 条记录（`ep-001-r1` 至 `ep-005-r5`）执行逐条 `prev_entry_sha256`、`entry_sha256`、`contract_sha256`（`a60e72c7c26402ec`）以及对应 `proposal.json` 补丁哈希核验，结果为 **0 错误通过**。
- **一键复现命令**：
  ```bash
  python3 mvp/replay.py
  python3 mvp/kaggle_eval_driver.py --proposal runs/round_05/proposal.json --push
  ```
- **常驻破坏对照组**：全部通过正确性检验的轮次均同步验证了 `standing_broken_control`（故意注入错误输出），匹配率恒为 `0.0`、`caught = true`，确保正确性门禁从未失效。

---

## 5. 下阶段（12 月 25 日后）边端实机迁移与交付对照

一旦收到组委会指定的正式边端硬件平台与评测模型，现有系统无需重构架构，仅需 3 步即可平滑切换为真实边端自主进化闭环：

1. **替换契约与执行后端（1 天）**：更新 `experiment.json` 中的 `target`（边端芯片/NPU/GPU 架构、组委会指定模型、`proxy_only: false`）与执行驱动（由 Kaggle Kernel 切换为边端板卡 SSH/Docker 执行器），直接复用全部白名单门禁、正确性核验、保守复测与哈希链账本代码。
2. **冲刺高收益底层算子、图捕获与内存优化（核心发力点）**：在支持设备计算图或实现静态 KV 捕获路径的边端平台上消除剩余 ~5,744 次/16 tok 启动与 ~96 ms CPU 调度瓶颈（在 CPU 相对较弱的边端 SoC 上预计可带来 **10%–25%** TPOT 提升）；同时针对 `SoftmaxInfinilmKernel`（7.03 ms）、`AddKernel`（408 次）与 `StaticKVCache` 预分配策略推进算子融合与同精度显存压缩。
3. **最终交付打包与对照核验**：按赛题二 6 项提交材料清单完成最终归档，当前各交付项就绪状态如下表所示：

| 赛题二提交材料要求 | 当前已完成仓库对应物 | 阶段状态 |
|---|---|---|
| 1. Agent 源代码及部署配置 | `mvp/propose_patch.py`、`mvp/common.py`、`experiment.json` | 已就绪（代理验证完成） |
| 2. 经 Agent 优化的 InfiniLM 补丁及构建记录 | `runs/round_01..05/proposal.json` 与 `eval_result.json`（含完整 `git diff`） | 已完成 5 轮真实演化 |
| 3. 自动化运行与复现脚本 | `mvp/kaggle_eval_driver.py`、`mvp/build_candidate.py`、`mvp/check_candidate.py`、`mvp/replay.py` | 已通过端到端复现校验 |
| 4. 边端部署材料 | 已抽象 `experiment.json` 契约与预编译缓存流程，待接入组委会板卡镜像 | 等待实机规格接入 |
| 5. 技术报告 | `reports/infini_edge_evo_agent_17papers_survey.md`、`reports/midterm_report_draft.md` | 中期初稿已完成 |
| 6. 研发过程与测试记录 | `runs/baseline/`、`runs/ledger.jsonl`（SHA256 哈希链）、`runs/scorecard.md` | 5 轮全链路零篡改归档 |
