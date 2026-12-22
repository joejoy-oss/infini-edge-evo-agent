# 开源代码库深度拆解与超越同源基线（EngineTailor）的 InfiniEvo v3 架构蓝图

> 调研对象：5 个真实开源代码库（`qhy991/EngineTailor`、`TorchedHat/KernelOPT`、`zhang677/AccelOpt`、`SakanaAI/ShinkaEvolve`、`ucb-bar/ModelBlaster`）+ 17 篇核心文献 + Codex `gpt-6.3-astra` 二次红队审查（`docs/codex_astra63_review_v2.md`）  
> 目标：以同源基线 `EngineTailor`（无问芯穹 / EvoInf-EvoEngine）为参照，吸收其余 4 个代码库与 17 篇文献的差异化优势，设计出更轻、更自主、更适配 C++ `InfiniLM` 与国产边端硬件的 **InfiniEvo v3**。

---

## 一、同源基线 `qhy991/EngineTailor` 深度源码拆解

`qhy991/EngineTailor`（Apache 2.0，1,713 个文件）与 `InfiniLM` 同属无问芯穹生态，面向单模型/单硬件推理引擎自主优化。通过直接阅读其源码，提炼出它的 **4 项必留精髓** 与面向赛题二时的 **4 项明显短板**。

### 1.1 必须吸收的 4 项硬核设计（EngineTailor 精髓）

1. **三态严格隔离（`docs/EVIDENCE-DRIVEN-EVOLUTION.md`）**：
   - `Original Reference`：永久冻结的正确性裁判与原始基线，永不被优化替换；
   - `Verified Best`：只有经独立验收收据（receipt）背书的提交才能推进，杜绝 Agent 自报提速；
   - `Research Memory`：仅指导下一轮假设选择，永无验收授予权。
2. **机械化防作弊守卫与环境净化（`orchestrate/guard.py`、`orchestrate/acceptance_runner.py`）**：
   - `guard.py` 不仅检查受保护目录的整文件 diff，还对可编辑文件里的 oracle 函数做 **AST 级冻结校验**，并采用 fail-closed 策略拦截未提交脏改；
   - `acceptance_runner.py` 在子进程启动前主动剥离候选可能注入的环境变量，再重新注入契约固定环境，杜绝环境变量旁路。
3. **A/A 噪声底校准 + 成对 A/B 验收（`.agents/skills/enginetailor-e2e-pipeline/SKILL.md`）**：
   - 在第一轮源码改动之前，强制用基线对比基线自身跑 **A/A 校准** 与正负对照组，确认验收器不会误拒基线或误放错误输出；之后采用成对 A/B 重测（直接修复我们 v2 基线/候选重跑不对称的缺陷）。
4. **结构化 `WIN / ANTI / CONDITIONAL` 经验卡片（`recipes/PRINCIPLES.md` + `enginetailor/recipe_browser.py`）**：
   - 每条经验按 `op / bottleneck / hardware / regime / preconditions / verdict / failure-modes` 组织，特别强调记录“算子级更快但破坏 Graph Capture”这类 `ANTI` 反面机制，供 Agent 按前置条件自主检索，而不是在 prompt 里人工剧透答案。

### 1.2 面向赛题二 `InfiniLM` 暴露的 4 项短板（我们超越它的切入点）

1. **单链贪心爬山（`enginetailor-hillclimb`），缺乏搜索树与回溯探索**：始终从单一当前 best 线性推进，面对局部最优或平台期缺乏树状分叉、UCB 探索/利用平衡与低成本防重复机制。
2. **依赖大量人工预写的 `recipes/*.md`（上百篇）与独立重写小引擎**：EngineTailor 的主要战绩来自脱离大框架重写 3K 行独立 Python/Triton/MLX 小引擎；其面向既有生产引擎的 `SGLANG-E2E-OPTIMIZATION.md` 和 `CROSS-ENGINE-TRANSFER.md`（仍标注 DRAFT）仍较沉重，且**没有自动化的算子融合数据流检测器**，也没有面向 C++ `xmake` 12 分钟高昂重编的样本效率保护。
3. **无自动化失败蒸馏与国产低资源芯片冷启动机制**：现有 `recipes/` 高度偏向 NVIDIA SM87/SM100 与 Apple Metal/ANE，面对赛题二可能出现的国产边端 NPU/异构芯片，缺少自动化的逆向经验自举。
4. **控制面过重（1,713 文件、tmux 多守护进程 + supervisor + broker + hmz_worker）**：在控制机（2 vCPU / 1.9 GB RAM / 剩余 390 MB 磁盘）+ 远程 Kaggle / 单块边端板卡的竞赛环境中过于臃肿，难以一键复现给评委审计。

---

## 二、其余 4 个开源代码库的差异化亮点横评

| 开源代码库 | 核心模块（实读源码） | 相对 `EngineTailor` 的独特亮点 | 引入 InfiniEvo v3 的具体落点 |
|---|---|---|---|
| **KernelOPT** (`TorchedHat/KernelOPT`) | `fusion/detect.py`、`search_tree.py`、`optimization_memory.py` | 1. 基于张量缓冲依赖图自动识别 5 类可融合模式（`pointwise_chain`、`gemm_prologue/epilogue`、`full_gemm_fusion`、`reduction_prologue`），以**中性结构事实**触发 Agent 自主融合创意；2. UCB **SearchTree** 支持从任意叶子回溯分叉；3. `strategies.json` 按算子类别统计 `success_rate × avg_speedup` 自动排序 + `AVOID` 黑名单 | 新增轻量 **Trace-to-Fusion / Bottleneck 归因分析器**，自动从 profiler 序列标注高频连续算子对与时间预算份额；用轻量 **UCB 搜索树** 替代单链爬山 |
| **AccelOpt** (`zhang677/AccelOpt`) | `accelopt/`（仅 8 文件）、`prompts/{planner,executor,summarizer}` | 极简的 **Planner → Executor → Summarizer** 三段闭环；Summarizer 自动消费 `(slow, fast, speedup)` 对与失败记录蒸馏出可迁移规则，体量仅数千行却用开源模型追平 Sonnet 4 | 作为 `mvp/evo_loop.py` 的极简控制循环骨架，每轮评测后由 Summarizer 自动写入追加式哈希链 `runs/agent_memory.jsonl` |
| **ShinkaEvolve** (`SakanaAI/ShinkaEvolve`) | `shinka/embed/`、`shinka/database/`、`shinka/core/novelty_judge.py` | **编译前新颖性/相似度拒绝采样（η=0.95）** + 岛屿多样性采样 + 元总结（Meta-Scratchpad）；把昂贵编译评测的无效重复率大幅压低 | 在触发 12 分钟 Kaggle C++ 编译前，用零依赖本地文本/AST/token 相似度门禁拦截与历史 `STOP/REJECT` 高度雷同的候选补丁 |
| **ModelBlaster** (`ucb-bar/ModelBlaster`) | `pipeline/round_controller.py`、`harness_*/`、`pipeline/build_cache.py` | **零 LLM 的确定性 Move-Set 预算守卫（`RoundController.decide_auto`）**：根据未融合小算子时间占比、上两轮同方向边际收益是否枯竭，自动切换移动集（如从微清理切向融合/图捕获或停机），防止 Agent 在已耗尽的瓶颈（如 CopyKernel）上死磕；同时通过多硬件 harness 抽象平滑跨板卡 | 在 `mvp/evo_loop.py` 中内置确定性 **Move-Set Budget Guard**：当某类热点（如 CopyKernel）已下降且连续 2 轮未过线，自动向 Agent 发出中性的“预算耗尽/需切换瓶颈类别”信号（不指定具体改法） |

---

## 三、结合 17 篇论文与 Astra 6.3 审查的 InfiniEvo v3 综合超越方案

将同源基线 `EngineTailor` 的严谨验证底座 + 上述 4 个代码库的差异化机制 + 17 篇论文中尚未被上述仓库完全覆盖的 4 项核心思想（`EngineAgent` 九层引擎语义索引、`EvoEngineer` Free→Full 去锚定探索、`ATRL` 7 段轨迹压缩与 Fail-Fast 符号门禁、`KernelSeek` 平台期外围→内核质询、`AscendOptimizer` 国产 NPU 逆向自举）融合为一个 **约 1,500 行、零人工提示、全链路可审计** 的 **InfiniEvo v3**：

### 3.1 相比 `EngineTailor` 的五大核心超越点

1. **原生面向 C++17 `InfiniLM` 的只读预算检索与九层语义地图（超越 EngineTailor 独立重写小引擎）**：
   - 不删改原有 `InfiniLM` 架构，也不把 334 个 C++ 文件全灌进上下文；
   - 通过只读离线预建的轻量 **九层引擎语义索引**（输入/调度/图编译/运行时/张量视图/KV Cache/注意力/线性层/算子提交，仅几 KB JSON，纯客观目录与符号映射，无任何人工优化剧透）+ 受限预算的 **`mvp/repo_query.py`**（`list_files`、`find_text`、`read_ranges`、`find_symbols`、`map_profile_event`、`inspect_build_capability`），所有工具调用与哈希写入 `runs/round_xx/tool_trace.jsonl`；
   - 适配本地 390 MB 剩余磁盘：完整只读源码树与对象编译缓存驻留远端（Kaggle Dataset 或外置目录），控制机仅存索引、按需查询摘要与压缩轨迹。
2. **两阶段强制取证 + 确定性融合/瓶颈事实表（让 Agent 真正自主诞生融合/图/显存想法）**：
   - 彻底删除 `--files` 和 `--focus-hint`；
   - 评测脚本自动产出中性的 **Execution Fact Sheet**：包含各算子 GPU/CPU 时间占比、重复调用序列（如相邻 `Gemm -> Add`、`Copy -> Gemm -> Softmax -> Gemm -> Copy`、高频 `DeviceGuard` 分布）、步进采样真实显存峰值与内存分配分布；
   - 强制 **Stage A（`research_plan.json`）→ 只读工具取证 → Stage B（`proposal.json`）**：Agent 必须独立绑定至少 1 个 profiler 事件、1 处自查源码位置、1 个反证条件与预期指标，才允许产出补丁（单轮限制聚焦机制，首轮盲搜限 ≤ 2 文件、≤ 80 行 diff）。
3. **UCB 搜索树 + 去锚定探索 + 编译前去重 + Move-Set 预算守卫（超越单链爬山，专治 12 分钟 C++ 编译昂贵痛点）**：
   - `runs/search_tree.json` 维护树状候选，允许从基线或任一历史优质节点分叉探索；
   - 前期探索分支采用 `EvoEngineer-Free`（不喂旧候选补丁代码，只喂失败原因与机制摘要，防止思维锚定），收敛分支再用精英代码叠加；
   - 编译前执行轻量相似度去重与 `guard.py` 静态/白名单检查，拦截雷同或违规补丁（节省 12 分钟 C++ 编时）；
   - 引入 `ModelBlaster` 风格的零 LLM **Budget Guard** + `KernelSeek` 风格的平台期外围→内核中性自检清单，避免在收益耗尽的单一热点死磕。
4. **对称成对评测 + A/A 校准 + 编译后符号烟测（全面修复 v2 评测漏洞）**：
   - 上线前先跑 1 次 **A/A 基线自校准**，量化环境真实噪声底；
   - `check_candidate.py` 改为 **成对对称独立子进程重跑**（如 3 组 Baseline × 3 组 Candidate 交替运行），报告成对中位数差、p95 差与最差用例；
   - `profile_once.py` 改为每步采样真实显存峰值（`gpu_device_used_peak_mb` + `gpu_device_used_end_mb`），彻底纠正快照误标；
   - `build_candidate.py` 在 `xmake install` 后立即执行 `python3 -c 'import infinilm, _infinilm'`、`nm -D` 未定义符号检查与最小推理 smoke test，提前 100% 拦截 R2 类缺符号崩溃。
5. **自动蒸馏正负经验账本 + 面向国产边端芯片的无缝扩展（`ATRL` + `AscendOptimizer`）**：
   - 每轮结束后由 Summarizer 自动提炼结构化 `WIN / ANTI / CONDITIONAL` 条目写入追加式哈希链 `runs/agent_memory.jsonl`（自动渲染只读 `runs/agent_memory.md`），采用 `ATRL` 7 段式压缩控制上下文膨胀；
   - `replay.py` 明确区分 `integrity_verified`（哈希链完整）与 `experiment_replayed`（复编复测一致），并按 `autonomy_mode`（`guided_patch_synthesis` vs `closed_autonomous_search`）诚实分级审计；
   - 接入组委会正式边端硬件后，可按分层编辑面（Tier 0 Python → Tier 1 `InfiniLM csrc/` → Tier 2 隔离 `csrc/agent_generated/` → Tier 3 目标芯片局部 `InfiniOps`）开放，并在国产低资源芯片上按需启用 `AscendOptimizer` 逆向退化自举。

---

## 四、12 月 25 日前分阶段实施顺序（克制、可验证、零空谈）

1. **Phase A（今天立即可做）**：提交 `docs/codex_astra63_review_v2.md` 与本文档；落地最小 v3 核心闭环（`mvp/repo_query.py`、去提示化的 `mvp/propose_patch.py`、`mvp/evo_loop.py`、`runs/agent_memory.jsonl`），并同步修复评测对称性、真实峰值显存采样和动态导入符号烟测。
2. **Phase B（12 月 23 日）**：在 Kaggle T4 上先跑 1 次 A/A 校准，再跑 **1–2 轮 100% 零人工提示、零外部 `--files` 的纯盲搜（`closed_autonomous_probe`）**，完整落盘 `tool_trace.jsonl` 与 `research_plan.json`。
3. **Phase C（12 月 24 日）**：按 Astra 6.3 红队审查要求修订 `reports/midterm_report_draft.md`（诚实区分前 5 轮受控闭环与新补跑的纯盲搜证据、补齐外部引导披露表、删除无实机支撑的夸大预测），重新生成 PDF 并同步 Zotero 与 GitHub，稳稳交出经得起最严苛评委核查的中期材料。
