# 2026 秋季启元人工智能大赛 · 赛题二中期技术报告（v2 + v3 实证修订版）

> **项目名称**：InfiniEvo — 面向 InfiniLM 的边端推理引擎自主进化智能体  
> **目标引擎**：`InfiniTensor/InfiniLM`（固定提交 `1510c26127cefce87056cab15386e75e135e4aad` 及 4 个固定子模块）  
> **仓库地址**：`https://github.com/joejoy-oss/infini-edge-evo-agent`  
> **代理验证声明（`proxy_only = true`）**：本报告中所有性能数据均在云端代理环境实测获得——阶段 A（v2）为 **Kaggle Tesla T4（SM 7.5）+ `Qwen/Qwen2.5-0.5B-Instruct`**，阶段 B（v3.0 / v3.1）为 **Modal NVIDIA L4（SM 8.9）+ `Qwen/Qwen3-1.7B`**。两套环境严格用于验证研发闭环、端到端编译评测、正确性门禁与可复现审计链，不外推为组委会正式边端目标硬件成绩。

---

## 1. 阶段目标、诚实边界披露与架构演进

针对“2026 秋季启元人工智能大赛 · Agent 赛道赛题二（边端推理引擎自主进化智能体）”的四项评审维度（Agent 自主研发能力、正确性一票否决门禁、边端推理性能优化、完整可复现性），本阶段经历了两轮 Codex `gpt-6.3-astra` 红队对抗审查（`docs/codex_astra63_review.md`、`docs/codex_astra63_review_v2.md`、`docs/codex_astra63_v3_preflight.md`）与 5 个真实开源代码库拆解（`docs/codebase_teardown_and_v3_blueprint.md`），完成了从 **v2 引导式补丁基线** 到 **v3 控制器约束零提示闭环** 的完整演进。

### 1.1 两阶段自主性边界如实披露

| 维度 | 阶段 A：InfiniEvo v2（Kaggle T4） | 阶段 B：InfiniEvo v3.0 / v3.1（Modal L4） |
|---|---|---|
| 自主性模式标识 | `guided_patch_synthesis`（引导式补丁合成） | `controller_constrained_zero_hint_loop`（控制器约束零提示闭环） |
| 外部 `--files` / `--focus-hint` | **存在**（R1–R5 由外部命令行指定源码切片与聚焦方向） | **完全移除（0 提示、0 外部文件列表）** |
| 源码获取方式 | 外部脚本截取指定文件拼接进 Prompt | Agent 仅通过受预算控制的只读远端查询接口 `BudgetedRepoQueryClient` 自主检索 |
| Codex 运行时隔离 | 读取本地仓库目录 | 空目录沙箱 `/tmp/infinievo_agent_sandbox` + 硬禁用 `shell_tool/unified_exec/apps/browser_use/MCP` + 纯 JSONL 顶层/item 白名单 fail-closed 审计 |
| A/A 噪声校准与正确性基线 | 单次 Before + After/冷复测；未冻结永久原始 oracle | 3× 成对交替隔离 A/A 硬门禁（TPOT ≤ 1.5%、TTFT ≤ 2.5%、VRAM ≤ 2.0%）+ Volume 永久冻结 `original_oracle.json`（每轮基线与候选均对原始真值校验） |
| 独立审计与回放 | `python3 mvp/replay.py`（哈希链校验） | `python3 mvp/replay_v3.py --runs-dir <任意独立拷贝目录>`（`integrity_verified` + `--re-eval-round` `experiment_replayed` 严格一致校验） |

---

## 2. 阶段 B：InfiniEvo v3 零提示闭环实测结果（Modal NVIDIA L4 + Qwen3-1.7B）

### 2.1 SM 8.9 全栈原生编译与 A/A 噪声硬门禁

在 Modal NVIDIA L4（SM 8.9，CUDA 12.4.1，24 GB 显存）上，团队从 pinned 源码构建并持久化了含原生 FlashAttention（`-DBUILD_NVIDIA_FLASH_INFERENCE=ON`）与 W4 Marlin（`-DBUILD_NVIDIA_W4_MARLIN=ON`）的 `InfiniCore`（导出 93 个原生 SM 8.9 算子，仅对 3 个非 NVIDIA/Ascend 算子保留抛错兜底）及 `InfiniLM` + `ccache` 增量编译缓存，并冻结永久正确性基准 `original_oracle.json`（SHA256 前缀 `90dd9eccd483e84b`，覆盖 3 条标准用例 + 3 条边界/隐藏用例）。

两套独立契约启动前均严格通过 A/A 硬门禁：
- **v3.0（`runs_v3/`，锁定 `csrc/models/`）**：3 组成对 A/A 噪声为 TPOT `[0.46, 0.23, -0.27]%`（中位数 `0.23%`）、TTFT `[-0.77, -0.28, 0.37]%`（中位数 `-0.28%`）、Peak VRAM `[0.0, 0.0, 0.0]%`（`AA_CALIBRATED`）。
- **v3.1（`runs_v3_1/`，开放第一方 `csrc/models/` 与 7 轮探索）**：3 组成对 A/A 噪声为 TPOT `[-0.47, -0.06, 0.08]%`（中位数 `-0.06%`）、TTFT `[-0.30, -0.43, 0.52]%`（中位数 `-0.30%`）、Peak VRAM `[0.0, 0.0, 0.0]%`（`AA_CALIBRATED`）。

### 2.2 零提示闭环演化总览与 Before / After PERF 对比

| 实验批次与轮次 | 仲裁 | 查询数 | 自主定位目标与机制 | TTFT Before→After (中位 Δ%) | TPOT Before→After (中位 Δ%) | 吞吐 (tok/s) | 16-tok CUDA 启动 / 目标算子变化 | 峰值显存 (MB) | 正确性（永久 Oracle） |
|---|---|---:|---|---:|---:|---:|---|---:|---|
| **v3.0 R1** | `STOP` | 20 | `csrc/layers/linear/dense.hpp`：将 `Gemm::DefaultConfig` 路由到 `implicit_config<Gemm>` | 28.060→28.267 ms (-0.99%) | 15.791→15.881 ms (+0.04%) | 63.33→62.98 | 6,972→6,972（0%） | 4268.6→4268.6 | PASS (6/6×3) |
| **v3.0 R2** | `REJECT` | 20 | 自主发现 `qwen3_attention.cpp` 双次 RoPE 可融合，被未开放 `csrc/models/` 的白名单拦截 | — | — | — | 静态门禁拦截 | — | N/A |
| **v3.0 R3** | `REJECT` | 18 | 探索 GateUp / MLP 激活复用，5 轮探索预算用尽未提交 | — | — | — | 未进入编译 | — | N/A |
| **v3.0 R4** | `REJECT` | 18 | 自主核验已融合算子后主动选择 `abort`，拒绝编造无依据补丁 | — | — | — | 主动中止 | — | N/A |
| **v3.1 R1** | `STOP` | 23 | `csrc/models/qwen3/qwen3_attention.cpp`：自主发现并融合双次 Q/K RoPE（含 1 次自主修复 `apply_patch`） | 28.335→28.517 ms (-0.85%) | 15.820→15.787 ms (+0.04%) | 63.22→63.35 | **6,972→6,524 (-6.43%)；RoPE 896→448 (-50.0%，1.997→1.535 ms)** | 4268.5→4268.5 | PASS (6/6×3) |
| **v3.1 R2** | `REJECT` | 24 | 继续探索线性/归一化路径，查询预算触顶未提交 | — | — | — | 未进入编译 | — | N/A |
| **v3.1 R3** | `STOP` | 23 | `csrc/models/qwen3/qwen3_attention.cpp`：只读核查 `InfiniOps` 后尝试接入融合 Q/K RMSNorm 构造路径 | 28.009→28.283 ms (-1.01%) | 15.812→15.817 ms (-0.10%) | 63.25→63.23 | 6,972→6,972（未触发融合分支） | 4268.9→4268.9 | PASS (6/6×3) |

### 2.3 关键科学发现：零提示能力实证与阿姆达尔定律定量诊断

1. **端到端零提示发现与自修复能力**：在零外部提示、零本地工具旁路下，Agent 在 `v3.1 R1` 中通过 23 次只读查询，自行将 `torch.profiler` 中的 `RotaryEmbeddingKernel`（896 次启动）映射到 `csrc/models/qwen3/qwen3_attention.cpp`，并在 `rope.cpp` 中核实双张量 `forward(q, k, q, k, pos_ids)` 重载；首版补丁命中 `apply_patch` 失败后，Agent 在同一轮内自主完成修复，一次性通过 SM 8.9 增量编译、`ldd -r` 符号检查、4-token 冒烟和全部 3×6 永久基准校验，将 `RotaryEmbeddingKernel` 启动次数真实减半（**896 → 448，-50.0%**）、总 CUDA 启动减少 **448 次（-6.43%）**。
2. **诚实中止与零幻觉纪律**：在 `v3.0 R4` 中，当 Agent 核查确认允许编辑目录内已无可突破 3% 门槛的未融合算子时，主动输出 `decision: "abort"` 并给出定量理由，未为迎合目标而降精度或伪造补丁。
3. **L4 上受限于 86.9% GEMV 的阿姆达尔天花板**：原始剖析显示 `internal::gemvx::kernel`（位于禁区 `third_party/InfiniCore/submodules/InfiniOps` 内的 BF16 GEMV 算子）占用了 L4 总 CUDA 时间的 **86.9%**（209.4 ms / 241.0 ms），而 RoPE 与 RmsNorm 合计仅占 **2.6%**。因此，仅修改第一方 C++ 调度/模型层即使将 RoPE 减半，端到端 TPOT 理论上限也不超过 ~0.5%——我们的成对门禁严格判为 `STOP` 而非放宽标准。这从定量上证明：下一阶段必须在保持可审计隔离的前提下，开放受控 Tier-2/3 算子/图捕获空间（如 CUDA Graph 捕获、InfiniOps GEMV/融合算子扩展或边端目标芯片的专用 kernel 调优），才可能在真实边端硬件上取得显著端到端收益。

### 2.4 独立完整性审计与远端实验复测收据

- `runs_v3`（4 轮）在原目录与独立拷贝目录 `/tmp/audit_copy_v3` 上均通过 `mvp/replay_v3.py` 校验（`Status=integrity_verified`），并对 R1 执行 `--re-eval-round 1` 完成独立远端复测（`Status=experiment_replayed`，`orig_verdict=STOP`，`replay_verdict=STOP`）。
- `runs_v3_1`（3 轮）在原目录与独立拷贝目录 `/tmp/audit_copy_v3_1` 上均通过 `mvp/replay_v3.py` 校验（`Status=integrity_verified`），并对 R1 执行 `--re-eval-round 1` 完成独立远端复测。
- 所有轮次的 `codex_*.jsonl` 均通过严格顶层/item 白名单 fail-closed 审计，确认零本地 shell/file/MCP 旁路调用。

---

## 3. 阶段 A：InfiniEvo v2 引导式补丁基线（Kaggle Tesla T4 + Qwen2.5-0.5B-Instruct）

为保持历史记录透明，保留阶段 A 在 Kaggle Tesla T4（SM 7.5）上完成的 5 轮引导式补丁合成基线（完整账本见 `runs/ledger.jsonl` 与 `runs/scorecard.md`，独立哈希链校验 `python3 mvp/replay.py` 0 错误通过）。需明确说明：**阶段 A 的 R1–R5 均使用了外部 `--files` 与 `--focus-hint` 引导**，属于验证编译/评测/账本链路与 C++ 补丁生成能力的引导式基线，不作为零提示自主性证明。

| 轮次 | 自主模式 | 仲裁 | 修改范围与核心机制 | TTFT Δ% (主/保守) | TPOT Δ% (主/保守) | 吞吐 (tok/s) | CUDA 启动 / CopyKernel | 正确性 |
|---|---|---|---|---:|---:|---:|---:|---|
| **R1** | `guided` | `STOP` | Python（1 文件）：复用 `InferEngine.generate` 缓冲（未命中主路径） | -1.57% / -2.06% | -0.40% / -0.93% | 147.95→147.33 | 6,536 / 1,608 | PASS (4/4) |
| **R2** | `guided` | `REJECT` | C++（1 文件）：误用 SM 7.5 未导出符号，导入期被隔离评测面拦截 | — | — | — | — | FAIL |
| **R3** | `guided` | `STOP` | C++（1 文件，3 处）：`static_attn.cpp` 元数据 `CanMake` + `seq_len==1` 零拷贝 | +1.51% / +1.18% | +1.56% / +1.05% | 146.23→148.54 | 6,104 / 1,176 (-26.9%) | PASS (4/4) |
| **R4** | `guided` | `STOP` | C++（6 文件，11 处）：`is_contiguous()` 忽略 size=1 维 + `ActiveDeviceScope` | +0.55% / -0.54% | +2.60% / +2.18% | 147.50→151.45 | 5,816 / 888 (-44.8%) | PASS (4/4) |
| **R5** | `guided` | `STOP` | C+++Python（12 文件，31 处）：综合 R3+R4 + 无锁原子快路径 + dtype 缓存 | +1.55% / +0.67% | +3.04% / +2.63% | 147.44→152.14 | 5,744 / 816 (-49.3%) | PASS (4/4) |

---

## 4. 下阶段（12 月 25 日后）边端实机迁移路线

1. **接入组委会正式边端硬件与评测模型**：替换契约中的 `target` 与执行驱动（设置 `proxy_only: false`），直接沿用 v3 的 A/A 硬门禁、永久冻结 oracle、零旁路 JSONL 审计与 `replay_v3.py` 独立回放体系。
2. **受控开放高收益底层优化空间**：针对本阶段在 L4 上定量定位的 86.9% GEMV 与图执行瓶颈，在保持 `third_party/` 原始树只读隔离的前提下，设计受控的 Tier-2/3 优化边界（CUDA/边端算子图捕获、可集成核心算子模块与同精度 KV Cache 内存布局优化），在真实边端硬件上开展多轮零提示自主进化，以实测数据为准，不预先承诺固定提速幅度。
