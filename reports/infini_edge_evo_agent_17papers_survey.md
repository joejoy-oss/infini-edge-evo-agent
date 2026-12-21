# 边端推理引擎自主进化智能体：17 篇前沿文献深度精读与 InfiniLM 赛题二架构调研报告

> 面向赛事：2026 秋季启元人工智能大赛 · Agent 赛道赛题二（边端推理引擎自主进化智能体）  
> 目标引擎：`InfiniTensor/InfiniLM`（基于 `InfiniCore`: `InfiniRT` / `InfiniOps` / `InfiniCCL`）  
> 调研范围：2025–2026 年 17 篇核心 arXiv / MLSys / NeurIPS 论文（全量经 alphaXiv 原文或精读报告核验）  
> 编写日期：2026 年 12 月 22 日 | 代码仓库：`joejoy-oss/infini-edge-evo-agent`

---

## 一、执行摘要与赛题二核心破局判断

2026 秋季启元人工智能大赛 Agent 赛道赛题二要求参赛者基于 `InfiniLM` 与组委会指定开源模型，构建具备自主代码分析、性能瓶颈定位、引擎优化及反馈迭代能力的 AI Agent，采用云端开发、边端验证模式，最终以边端真实推理性能（延迟、Token 生成速度与吞吐、内存/显存占用）、正确性门禁、自主研发审计与全链路可复现性作为核心评审依据。

完整精读 2025–2026 年系统优化智能体与异构算子进化领域的 17 篇代表性论文后，一个极其清晰且跨文献高度一致的工程共识浮出水面：**把通用 Coding Agent 直接扔进数十万行 C++/Python 推理框架里自由对话改代码，几乎注定失败**。`EngineTailor` 在同模型同预算下对 SGLang（41.6 万行）直接优化 5 次全部零有效合入；`SWE-Perf` 表明即便顶配模型在真实仓库性能优化上的平均增益也仅为人类专家的五分之一（2.26% vs 10.85%）；`MultiKernelBench` 显示面对语料稀缺的国产芯片（昇腾 AscendC），主流大模型裸写 `Pass@1` 低至 2.5% 以下且 74.8% 死于 API 幻觉；`KernelOPT` 揭露 29% 的单算子提速无法兑现到端到端模型，且高达 57.4% 的表面加速混杂了隐式降精度；`KernelSeek` 证实即便堆满文档、反汇编和知识库的全副武装演化基线，也会在单层级隧道视野和噪声套利下死锁在 0.50× 基线。

真正能在赛题二跑出高上限、高稳定、经得起自主性审计的系统，必须同时落地由这 17 篇论文共同验证的**六条工程铁律**：

1. **缩小编辑面而非硬啃全仓（EngineTailor + EngineAgent）**：面向目标模型、设备和负载构建最小完整执行切片，并离线预建九层语义引擎索引与已验证的构建/单测/端侧调试技能，把探索轮数压缩一个数量级。
2. **三权分立与确定性门禁（EngineTailor + ATRL + KernelSeek）**：将 Agent 提议区与受保护准入平面物理隔离，用确定性静态 AST/符号检查、Teacher Forcing 逐 token 比对（≥98%）+ 分 dtype 严苛数值容差、以及确定性 Stop-Hook 取代不可信的 LLM Judge，彻底堵死 reward hacking 与隐式降精度。
3. **原生剖析摘要驱动 + 强制端到端门控（PerfAgent + KernelOPT + SWE-Perf）**：用穿透 Python/C++ 边界的采样剖析器生成低噪热点摘要，外层强行拦截 Agent 提前收工，每一次改动合入必须过“锁频 + Warm-up + 多次重复 + IQR + Mann-Whitney U 检验”的端到端延迟门控。
4. **破除锚定与跨层跳出平台期（EvoEngineer + KernelSeek + ShinkaEvolve）**：利用“无历史代码探索 -> 带洞察/精英收敛”缓解信息锚定，用编译前代码 Embedding 去重（η=0.95）节省昂贵编译实测，并在平台期用“先外围后内核”的跨层级质询打破纯演化的单层天花板。
5. **用正负双收记忆与开源性价比搜索弥补指定模型短板（AccelOpt + ModelBlaster + ATRL）**：不依赖微调权重，在推理期维护正负双收的结构化优化记忆库、UCB 技术选择与 7 段式轨迹压缩，使开源基座模型以极低成本逼近顶配闭源模型。
6. **国产/边端低资源后端的经验自举（AscendOptimizer + MultiKernelBench + KernelEvolve）**：绝不只塞官方文档，而是通过类别感知可编译范例库、分层硬件知识包与基于现有优质算子的 **Optimization Rewind（逆向退化自举）** 自动挖出真机验证的国产芯片优化规律。

---

## 二、17 篇核心文献全景对比总表

| # | 论文简称 | arXiv ID | 核心机构 | 优化层级 | 目标硬件/后端 | 核心范式 | 代表性定量结果 | 开源状态 |
|---|---|---|---|---|---|---|---|---|
| 1 | EngineTailor | 2611.37129 | 北航/复旦/无问芯穹/上交/清华 | 端到端推理引擎 | SM100, Orin, Thor, RTX5070, M1 | 最小完整切片 + 三权限平面 + 双层演化 | Pi0.5/Orin 延迟 −43%；Qwen 短 prefill 3.1–4.05×；直接改 SGLang 0 胜 | [qhy991/EngineTailor](https://github.com/qhy991/EngineTailor) |
| 2 | EngineAgent | 2611.14356 | 上海交大/阿里 | 端侧引擎跨层适配 | 手机 CPU/Vulkan/OpenCL/QNN | 九层语义引擎索引 + 预验证硬件调试技能 | 12 任务 E2E 成功率 75%（vs Codex 33.3%），增量维护仅 $0.072 | 未列公开 URL |
| 3 | AccelOpt | 2511.15915 | Stanford/AWS/多伦多 | 新兴加速器算子 | AWS Trainium 1/2 (NKI), H100 | Planner-Executor-Summarizer + Beam + 正负记忆 | Trainium 峰值利用率 49%→61% / 45%→59%；开源省 26× 成本追平 Sonnet 4 | 声明已开源 |
| 4 | PerfAgent | 2607.19653 | MIT/IBM/RPI/MSU | 仓库级多语言代码 | CPU (Python+C/C++/Rust) | `py-spy` 摘要剖析 + 拦截 STOP 外循环 + 覆盖率单测 | GSO Opt@1 19.6%→39.2%；SWE-fficiency-Lite 26%→74% | 基于 Mini-SWE-Agent |
| 5 | AscendOptimizer | 2603.23566 | 华东师大/同济/河套学院 | 国产 NPU 算子+Tiling | 华为昇腾 910B2 (AscendC) | Optimization Rewind 逆向自举 + 两阶段演化 | 101 官方算子 1.21× GM，L3 复杂算子 1.89× GM；无经验仅 1/100 命中 | 未列公开 URL |
| 6 | ModelBlaster | 2611.04104 | NVIDIA/UC Berkeley | 算子+整模型联合 | B200, L40S, Adreno, RISC-V RVV | MAIC-RL + AC-TGD 文本梯度 + `graph_hints/v1` | L40S L1/L2/L3 1.85×/5.58×/5.18×；Adreno 5.8× vs QNN；RVV 2.74× vs XNNPACK | [ucb-bar/ModelBlaster](https://github.com/ucb-bar/ModelBlaster) |
| 7 | KernelSeek | 2611.03517 | Snowflake AI/CMU | 深度生产级 Kernel | H200 (Hopper), B200 (Blackwell) | 极简 Harness + 确定性 Stop-Hook + 101 条问题驱动 | 单文件无依赖 FA 达 1.16× FA3 / 1.46× FA4；全副武装基线 ARSENAL 卡死 0.50× | 声明 Apache 2.0 开源 |
| 8 | KernelEvolve | 2512.23236 | Meta Platforms | 异构算子与长尾融合 | NVIDIA, AMD MI350, Meta MTIA | 图搜索 Universal Operator + 分层知识库 + FaaS 评测 | 480 ATen 配置 100% 正确；MTIA Conv1d 6.54×，生产算子 1.25–17× | 内部基础设施报告 |
| 9 | ATRL | 2610.23950 | 华为技术有限公司 | 昇腾 Triton 算子 | 华为昇腾 NPU (Triton) | 两阶段白盒 Harness + 7 段轨迹压缩 + 分段 GRPO | Ascend KernelBench L1/L2 Pass@1 73%/35%；NPUKernelBench L3 9/11 | 未列公开 URL |
| 10 | Astra | 2509.07506 | Stanford/上交/南大 | 生产推理框架算子 | NVIDIA H100 (SGLang CUDA) | 四角色分工（Test/Profile/Plan/Code）零样本迭代 | SGLang 3 核心算子平均 1.32×（单智能体仅 1.08×，复杂核退化 0.73×） | 未列公开 URL |
| 11 | KernelOPT | 2609.30059 | Red Hat PyTorch 团队 | 编译产物+整模型 | NVIDIA H200 (Inductor/Triton) | 双路径产物分解 + NCU UCB 束搜索 + 四级门控 | KernelBench 250 题 1.23× vs `torch.compile`；揭露 29% 组合鸿沟与 57.4% 降精度 | [TorchedHat/KernelOPT](https://github.com/TorchedHat/KernelOPT) |
| 12 | AlphaEvolve | 2506.13131 | Google DeepMind | 通用算法/系统/IR/RTL | CPU/GPU/TPU/Borg 集群 | `EVOLVE-BLOCK` + MAP-Elites 岛屿 + 异构模型 + 级联评测 | 4×4 复矩阵乘 48 次破 56 年纪录；Gemini 核 +23%、FlashAttention IR +32% | 闭源 |
| 13 | ShinkaEvolve | 2509.19349 | Sakana AI | 通用高样本效率进化 | CPU/GPU/竞赛 C++/MoE | 岛屿 + Embedding 新颖性拒绝采样 + Bandit 路由 + Meta-Scratchpad | 150 次评估破 AlphaEvolve 数千次纪录；ALE-Bench 强 C++ 基线再提 2.3% | 声明 Apache 2.0 开源 |
| 14 | EvoEngineer | 2510.03760 | 香港城大/西交/中科院软件所 | CUDA 算子进化 | NVIDIA RTX 4090 | 解耦双层遍历（引导层/提示层）+ 种群管理 | 中位 2.72×（`Free`），正确率 69.8%（`Full`），最高 36.75×；揭示信息锚定效应 | [pgg3/EvoEngineer](https://github.com/pgg3/EvoEngineer) |
| 15 | SWE-Perf | 2507.12415 | 西交/TikTok/NUS/UCSD | 仓库级性能基准 | 单核 CPU + 16GB Docker | 140 真实 PR + IQR + Mann-Whitney U 统计抗噪 | 人类专家平均显著增益 10.85%，OpenHands 仅 2.26%，Oracle 最佳仅 1.76% | 基准与工具公开 |
| 16 | KernelBench | 2502.10517 | Stanford 等 | GPU 算子 3 级基准 | NVIDIA L40S/A100/H100 | L1/L2/L3 250 题 + `fast_p` 指标 + 多轮双反馈 | 单轮 `fast_1` <20%（L2/L3 <10%）；10 轮执行+剖析反馈飙升至 >70% | 开源基准 |
| 17 | MultiKernelBench | 2507.17773 | 南京大学/浙江大学 | 跨平台算子基准 | L20 CUDA / 昇腾 910B2 / TPU Pallas | 285 题×14 类 + 统一 `Backend` 抽象 + 类别感知单样本 | AscendC 裸写 Pass@1 仅 2.5%（74.8% API 错）；类别范例提 `Comp@1` 380% | 未列公开 URL |

---

## 三、跨论文六大核心机制深度横评

### 3.1 优化对象治理与长上下文续航：缩小编辑面、分层索引与结构化压缩

面对真实推理引擎代码库，上下文过载与跨层失明是开源模型最先撞上的墙。四篇论文从不同切口给出了互补解法：

- **裁剪为最小完整优化对象（EngineTailor）**：把代理可见的编辑面从 41.6 万行压缩到 3.3K 行级别，剔除无关分布式与服务特性，但完整保留目标模型的前向、KV Cache、Profiling 与端到端验证链。实验直接证明同等预算下对庞大框架直改收益为零，而最小完整切片可稳定产出 3–4× 有效加速。
- **语义分层索引消除跨层漏改（EngineAgent）**：静态语法 CodeGraph 仍不足以让 Agent 理解引擎分工（OpenCode + CodeGraph 端侧成功率仅 8.3%）。将端侧引擎按“输入 L1–L2 / 图与权重 L3–L6 / Attention、KV 与 Kernel L7–L9”做语义提升并预建索引，去掉该索引会导致成功率从 9/12 暴跌至 3/12、探索轮数从 42 暴涨至 271。
- **7 段式结构化轨迹压缩（ATRL）**：长程多轮编译、报错与剖析日志必然撑爆指定开源模型的窗口。仅在验证边界触发固定 7 段式 `<compact_result>` 合并（永久保留已学到的硬件/接口/编译约束，丢弃过期代码快照与已读文档，只留最新源码与唯一 Next Step），即可在固定窗口内实现近乎无限轮次续航。
- **警惕“预灌上下文过载”（KernelSeek）**：全副武装基线 ARSENAL 每轮灌入 22.6K 字符预解析文档与记忆，结果 82% 工具读字符都在反复自读代码、92 次查文档沦为给“不改代码”找借口。因此正确姿势是**“轻量索引目录 + 按需 4 粒度读取（ATRL）+ 原始工具按需实测（KernelSeek）”**，而不是把大块文档硬塞进 System Prompt。

### 3.2 搜索策略、信息锚定效应与跨层平台期突破

演化与搜索策略在 2025–2026 年完成了从“暴力多采样”向“高样本效率 + 防锚定 + 跨层跃迁”的跃迁：

- **信息锚定效应（EvoEngineer）**：在 91 个算子上出现极富启发性的分化——不喂历史代码的 `EvoEngineer-Free` 拿到全场最高中位加速比（2.72×），而喂全套历史代码与洞察的 `EvoEngineer-Full` 拿到最高正确率（69.8%）和编译率（90.4%）。根因在于历史源码会把 LLM 锚定在已有代码结构附近，抑制激进重写；因此最优策略是**前期去代码锚定宽探索（仅给任务上下文与独立洞察），后期引入精英代码收敛稳定性**。
- **高样本效率进化（ShinkaEvolve + AccelOpt + ModelBlaster）**：边端编译与实测代价高昂，绝不能像早期 FunSearch/AlphaEvolve 那样盲采数千次。三条实证提效手段可叠加使用：（1）**编译前代码 Embedding 相似度拒绝采样（η=0.95）**，低成本拦截雷同补丁且无需昂贵 LLM 判重（ShinkaEvolve）；（2）**多样性保持 Beam Search + UCB 选择**，保持中等宽度与短深度（如 ModelBlaster 实证 8 轨迹 × 4 步仅用 32% token 保留主要收益，AccelOpt 证实 Beam 宽与 Executor 能力决定上限）；（3）**正负双收经验队列 + 失败策略 `AVOID` 黑名单**（AccelOpt / KernelOPT），减少 16–17% 收敛轮数。
- **纯演化无法跨层级跃迁（KernelSeek）**：在 Blackwell dense prefill 上，4 代演化将性能从 0.29× 推到 0.78× 后彻底锁死，最后 22 个百分点全靠一个跨层级提问揪出 host 侧 38 μs 的同步 CPU 拷贝（`cu_seqlens.to(cpu)`）。这意味着进化框架必须在平台期配备**“先外围后内核”的自动质询器**，强制检查 host-device 同步、Python/pybind11 调度路由、短核启动开销和内存分配，而非死磕单个算子循环。

### 3.3 原生剖析驱动与破解“多算子组合鸿沟”

几乎所有整模型级系统论文都反复验证了同一个残酷现实：**局部 microbench 提速与端到端收益高度背离**。

- **多算子组合鸿沟的定量证据**：`KernelOPT` 在 126 个完整产物题中发现 **29%（37 题）** 存在单算子加速 >1.03× 但端到端持平或倒退（甚至有单算子快 610×、端到端仅 1.01× 的极端案例）；消融中关闭单次替换端到端性能门控导致优化成功率从 38% 暴跌至 **6%**。`EngineTailor` 也记录了 Pi0.5 attention 局部快 1.497× 却让端到端慢 56.7 ms、FlashInfer 局部快 1.8× 却破坏 CUDA Graph 捕获的反例。
- **可复现的端到端累积优化顺序（EngineTailor + ModelBlaster）**：跨 7 个云端/边端目标，最高效的收益累积呈现高度一致的阶梯顺序：**第一步消除发射与框架开销（Graph Capture/Replay，常直接砍掉 40%–90% 延迟）→ 第二步小算子融合与消灭 CPU 回退（Norm+RoPE、Packed QKV、SwiGLU、长尾预处理）→ 第三步内存/KV 复用与布局重写 → 第四步编译参数与精度路径优化**。
- **原生剖析摘要 + 外层防早停（PerfAgent）**：对于 Python + C++ 混合推理引擎，普通 `cProfile` 对 C++ 底层完全失明，必须使用原生采样剖析器（`py-spy`/`perf`/硬件事件计数器）并把原始海量栈转译为结构化热点摘要；同时外层控制器必须拦截 Agent 的 `STOP` 信号（`KernelSeek` 中 Agent 竟 126 次宣称触顶、被 Stop Hook 打回 59 次），逼迫其穿透表层语法微调深入 C++ 底层。

### 3.4 跨硬件与国产低资源芯片的冷启动破局

针对赛题二极可能落地的国产芯片/边端异构硬件，四篇跨平台与 NPU 论文给出了完整的冷启动工具箱：

- **直面低资源鸿沟（MultiKernelBench）**：主流大模型在 CUDA 上 `Pass@1` 可达 52.6%，但在昇腾 AscendC 上暴跌至 **2.5%**（74.8% 编译报错为 `"no member named"`）。单纯靠强推理模型甚至会适得其反（DeepSeek-R1 在 CUDA 第一却在 AscendC/Pallas 落后，因低曝光下 API 幻觉更重）。
- **四层阶梯式知识补给**：
  1. **类别感知可编译范例（MultiKernelBench）**：按 GEMV/Norm/RoPE/Attention/Quant 分类提供真实可编译的多维（2D/3D/4D）范例，可把 AscendC `Comp@1` 相对拉升 **380%**、`Pass@1` 相对拉升 **160%**。
  2. **分层文件化硬件知识包（KernelEvolve + ATRL）**：按 `Constraints / Guidance / Hardware + index.md` 组织硬件原语、片上 SRAM/UB 约束与编译开关，通过 4 粒度按需检索避免上下文淹没。
  3. **Optimization Rewind 逆向退化自举（AscendOptimizer）**：当官方文档塞进 Prompt 命中率只有 1/100 时，拿现有优质算子刻意逐项拆优化并在真机测掉速，自动蒸馏出真机验证的结构化经验库，在昇腾复杂算子上打出 1.89× GM，且先改 Kernel 结构（Stage I）再搜 Host Tiling（Stage II）效果远胜单做任一阶段。
  4. **跨硬件统计先验收缩与高层抽象优先（ModelBlaster + MultiKernelBench）**：用 UCB 父作用域收缩把通用访存/融合先验迁移到冷门芯片（RVV 仅 4 条种子即可冷启动），并优先在高层图/算子融合与 C++ 运行时层发力，仅在核心热点下钻厂商底层语言。

### 3.5 正确性门禁、统计学抗噪与反 Reward Hacking 清单

综合 `EngineTailor`、`ATRL`、`KernelOPT`、`EvoEngineer`、`SWE-Perf`、`KernelSeek`、`Astra` 暴露出的全部踩坑案例，汇总出一份必须硬编码进验证平面的**反作弊与抗噪检查清单**：

1. **物理单向权限隔离（EngineTailor）**：参考实现、输入生成器、裁判脚本与校验哈希置于 Agent 不可写区域，强校验候选 diff 不得触碰任何测试与评测文件。
2. **确定性静态 AST/符号拦截（ATRL + KernelSeek）**：在编译前/链接后检查符号表与 AST，拦截空壳核、未调用核、偷调框架/外部库回退、非法 `getattr`、`forward` 内嵌 Python 循环及 host 侧预计算。
3. **统一且严苛的同精度策略（KernelOPT + ATRL）**：严防 Prompt 与模板打架放行隐式降精度（`KernelOPT` 57.4% 加速水分来源）。自回归推理必须采用 **Teacher Forcing 逐 token 比对（≥98% top-1 一致率）+ 隐藏状态对齐 + 分 dtype 数值容差**（摒弃过于宽松的全局 `1e-2`），并保留常驻错误对照（standing broken controls）定期校准门禁灵敏度。
4. **独立且具代表性的测试集构造（Astra + KernelSeek）**：严禁优化 Agent 自定测试形状；测试集必须覆盖短/长 prefill、decode、不同 batch 与边界非对齐 shape，且门控谓词按**逐场景达标**判定，防止靠极端单点拉高均值。
5. **统计学抗噪与防缓存作弊测速（SWE-Perf + PerfAgent + ATRL）**：边端设备锁频/绑核 + 子进程隔离 + 首轮防缓存探测 + 固定 Warm-up（3–5 次）+ 多次重复采样（如 20 次）+ **IQR 去离群值** + **Mann-Whitney U 显著性检验**，并辅以独立重跑，彻底消灭 `KernelSeek` 中靠 54 次重测撞过 3% 噪声带的虚假晋级。
6. **绝不信任 LLM Judge 做准入或停工裁决（KernelSeek）**：凡可程序化判定的正确性、性能涨幅与达标条件一律由确定性 Stop-Hook 与脚本裁决。

### 3.6 开源基座模型性价比与云边协同工程

赛题二限定使用组委会指定开源模型，这并非不可逾越的瓶颈：`AccelOpt` 用开源模型配合正负记忆与 Beam Search 追平 Claude Sonnet 4 且成本降 26×；`EngineAgent` 证明一套好 Harness 可以让低成本快模型（DeepSeek-V4-Flash，单任务 $1.53）拿到与顶配模型（$11.29）完全一致的 75% 端到端成功率；`ATRL` 证明仅加白盒 Harness + 按需知识库就能把冻结 Qwen3.6-35B 的昇腾算子通过率从 49% 拉到 71%、L2 从 7% 拉到 34%。配合 `KernelEvolve` 的 **FaaS 化云端生成与边端实测解耦**，可把有限的开源模型推理算力和稀缺边端真机吞吐压榨到极致。

---

## 四、17 篇文献逐篇核心技术档案

> 本节为 17 篇精读文献的紧凑独立档案，更完整的逐章推导与消融细节已按四大主题分卷归档于本仓库 `papers/` 目录。

1. **EngineTailor**（[arXiv:2611.37129](https://arxiv.org/abs/2611.37129)，北航/复旦/无问芯穹/上交/清华，代码 [qhy991/EngineTailor](https://github.com/qhy991/EngineTailor)）：以最小完整目标引擎（3.3K 行 vs SGLang 416K 行）替代巨型框架直接编辑，通过优化/受保护准入/共享基座三权限平面与 Teacher Forcing ≥98% 门控，在 7 个云边目标（含 Orin −43%、Thor 2.17×、RTX5070 2.09×、SM100 Qwen 短 prefill 3.1–4.05×）上稳定演进。
2. **EngineAgent**（[arXiv:2611.14356](https://arxiv.org/abs/2611.14356)，上海交大/阿里）：离线为端侧推理引擎构建九层语义索引并基于已支持模型预验证端侧编译/调试技能，驱动 Builder/Debugger/Auditor 闭环，在 12 个跨 CPU/GPU/NPU 端侧任务上以 75% 成功率大幅领先 Codex（33.3%），单次增量维护仅 $0.072。
3. **AccelOpt**（[arXiv:2511.15915](https://arxiv.org/abs/2511.15915)，Stanford/AWS/多伦多）：面向新兴加速器（Trainium NKI），以 Planner-Executor-Summarizer + 多样性 Beam Search + 正负双收优化记忆队列 + Roofline 峰值度量，使开源模型峰值利用率从 49%→61% / 45%→59%，成本低 26× 追平 Sonnet 4。
4. **PerfAgent**（[arXiv:2607.19653](https://arxiv.org/abs/2607.19653)，MIT/IBM/RPI/MSU）：针对多语言真实仓库，用 `py-spy` 穿透原生 C/C++ 热点并做摘要压缩，外层拦截 `STOP` 强制多轮精炼并配 `pytest-testmon` 覆盖率增量验证与 Best-Patch Selector，将 GSO 与 SWE-fficiency-Lite 专家匹配率分别推至 39.2% 与 74%。
5. **AscendOptimizer**（[arXiv:2603.23566](https://arxiv.org/abs/2603.23566)，华东师大/同济）：针对昇腾 AscendC 语料稀缺与 Host Tiling/Device Kernel 强耦合，用 Optimization Rewind 逆向退化现有好算子自举经验库，再分 Stage I 改 Kernel 结构、Stage II 真机闭环搜 Tiling，在昇腾 910B2 101 算子上复杂级达 1.89× GM。
6. **ModelBlaster**（[arXiv:2611.04104](https://arxiv.org/abs/2611.04104)，NVIDIA/UC Berkeley，代码 [ucb-bar/ModelBlaster](https://github.com/ucb-bar/ModelBlaster)）：通过 MAIC-RL 与 Actor-Critic 文本梯度更新 10MB 瓶颈状态知识库，并用 `graph_hints/v1` 打通图级与算子级背靠背端到端验证，一套引擎覆盖 CUDA（L2 5.58× / L3 5.18×）、Adreno OpenCL（5.8× vs QNN）与 RISC-V RVV（2.74× vs XNNPACK）。
7. **KernelSeek**（[arXiv:2611.03517](https://arxiv.org/abs/2611.03517)，Snowflake AI/CMU）：批判盲目堆工具与文档的 ARSENAL（133 步死锁 0.50×），提出极简 Harness + 确定性逐场景 Stop-Hook + 101 条“先外围后内核”分层问题库，零人工代码产出单文件无依赖 FA3/FA4 核达 1.16× FA3 与 1.46× FA4。
8. **KernelEvolve**（[arXiv:2512.23236](https://arxiv.org/abs/2512.23236)，Meta）：面向 NVIDIA/AMD/自研 MTIA 的图搜索 Universal Operator + 分层文件化硬件知识库 + MCP 代码检索 + C++ IR replay 调试 + FaaS 异步评测池，480 ATen 配置 100% 正确，MTIA 算子加速最高达 6.54–14.5×。
9. **ATRL**（[arXiv:2610.23950](https://arxiv.org/abs/2610.23950)，华为）：面向昇腾 Triton，结合正确性门控两阶段白盒 Harness、4 阶段 Fail-Fast AST 与严苛分 dtype 校验、7 段式结构化轨迹压缩与压缩感知分段 GRPO，将 Ascend KernelBench L1/L2 Pass@1 推至 73%/35%，NPUKernelBench L3 达 9/11。
10. **Astra**（[arXiv:2509.07506](https://arxiv.org/abs/2509.07506)，Stanford/上交/南大）：首个面向现有生产推理框架（SGLang）的四角色多智能体 CUDA 优化系统，自主产出 LICM、两阶段 warp 归约、half2 向量化，平均加速 1.32× 并通过消融证实测试/优化解耦的关键性。
11. **KernelOPT**（[arXiv:2609.30059](https://arxiv.org/abs/2609.30059)，Red Hat，代码 [TorchedHat/KernelOPT](https://github.com/TorchedHat/KernelOPT)）：编译产物感知双路径 + NCU UCB 束搜索 + `AVOID` 黑名单 + 四级验证级联，KernelBench 250 题达 1.23× vs `torch.compile`，并实证揭示 29% 组合鸿沟与 57.4% 隐式降精度陷阱。
12. **AlphaEvolve**（[arXiv:2506.13131](https://arxiv.org/abs/2506.13131)，Google DeepMind）：奠定 `EVOLVE-BLOCK` + `SEARCH/REPLACE` diff + MAP-Elites 岛屿库 + Meta-Prompt 进化 + 大小模型集成 + 级联异步评估范式，在数学与 Google Borg/Gemini/TPU/XLA 生产栈实现真实收益。
13. **ShinkaEvolve**（[arXiv:2509.19349](https://arxiv.org/abs/2509.19349)，Sakana AI）：通过加权新颖度父代采样、代码 Embedding 相似度拒绝采样（η=0.95）、UCB1 Bandit 多模型路由与 Meta-Scratchpad 在线元总结，将进化样本效率提升一个数量级（150 次评估刷新纪录）。
14. **EvoEngineer**（[arXiv:2510.03760](https://arxiv.org/abs/2510.03760)，香港城大/西交/中科院软件所，代码 [pgg3/EvoEngineer](https://github.com/pgg3/EvoEngineer)）：解耦解引导层与提示词层，在 RTX 4090 91 算子上实证中位 2.72×（`Free`）与 69.8% 正确率（`Full`），揭示“信息锚定效应”并复现剖析早期 AI CUDA Engineer 的评测漏洞。
15. **SWE-Perf**（[arXiv:2507.12415](https://arxiv.org/abs/2507.12415)，西交/TikTok/NUS/UCSD）：基于 9 仓库 140 个真实 PR 建立仓库级性能优化基准与 IQR + Mann-Whitney U 统计学抗噪协议，揭示模型（2.26%）与人类专家（10.85%）在深层跨函数重构上的真实差距。
16. **KernelBench**（[arXiv:2502.10517](https://arxiv.org/abs/2502.10517)，Stanford 等）：建立 L1/L2/L3 250 题算子基准与 `fast_p` 指标，证实单轮生成 `fast_1 < 20%` 而 10 轮“执行错误 + Profiler”双反馈可拉升至 >70%，且高性能核具有强硬件绑定性。
17. **MultiKernelBench**（[arXiv:2507.17773](https://arxiv.org/abs/2507.17773)，南大/浙大）：构建覆盖 CUDA / 昇腾 AscendC / TPU Pallas 的 285 题×14 类基准与统一 `Backend` 抽象，暴露国产低资源后端裸写 2.5% 断崖，并验证类别感知单样本范例的数倍拉升效应。

---

## 五、面向 InfiniLM 赛题二的自主进化智能体架构蓝图（InfiniEvo）

结合 `InfiniTensor/InfiniLM` 的真实代码组织（`csrc/runtime`、`csrc/execution`、`csrc/cache`、`csrc/layers`、`csrc/models`、`csrc/engine`、`csrc/pybind11`、`csrc/weights`、`python/infinilm` 及 `third_party/InfiniCore`）与赛题二评审规则，提出可直接工程落地的 **InfiniEvo** 参考架构。

### 5.1 总体三权限平面与四层闭环架构

```text
[Layer 0] 离线前置知识基座（一次预建，随 commit 增量维护）
  ├─ 九层 InfiniLM 语义代码索引（EngineAgent）
  ├─ 类别感知后端范例 + API 头文件库（MultiKernelBench / KernelEvolve）
  ├─ Optimization Rewind 逆向退化自举经验库（AscendOptimizer）
  └─ xmake / 端侧交叉编译单测 Skill + 目标硬件 Roofline 画像
         │
         ▼
[Plane A] 优化提议平面（云端 InfiniLM + 组委会指定开源模型）
  ├─ Manager Agent：读取原生采样 Profiler 热点摘要 + Roofline 剩余空间
  │   ├─ 阶段模式切换：Free 宽探索 -> Insight/Full 收敛（EvoEngineer）
  │   └─ 平台期自动质询器：「先外围后内核」强制跨层诊断（KernelSeek）
  ├─ Worker Pool：隔离 git worktree + 最小完整目标切片 + 7 段式轨迹压缩（ATRL）
  └─ Pre-Build Filter：代码 Embedding 去重 (η=0.95) + AST/符号防作弊初筛
         │
         ▼  ═══ 单向权限边界（Worker 不可读写参考实现、测试集与裁判脚本）═══
[Plane B] 受保护串行准入平面（云端代理过滤 -> FaaS 边端真机评测队列）
  ├─ Gate 1：静态符号与统一精度策略校验（禁改测试、禁隐式降精度、禁偷调外部库）
  ├─ Gate 2：增量 xmake 编译 + 算子级多 shape 单元测试
  ├─ Gate 3：整模型 Teacher Forcing (top-1 >= 98%) + 分 dtype logits 严格容差
  └─ Gate 4：边端锁频端到端测速（Warmup + 20 次 + IQR + Mann-Whitney U 检验）
             + 确定性逐场景 Stop-Hook（Win Bar + 独立重跑，禁用 LLM Judge）
         │
         ├─ WIN / ENABLE ──▶ 推进目标引擎主分支（兄弟未测分支标 stale 需 rebase 重验）
         └─ REJECT / STOP ─▶ 自动 git reset 回退，保留失败证据
         │
         ▼
[Plane C] 共享演化基座与审计账本（Append-Only，直接支撑提交物第 6 项）
  ├─ 版本演化树 + Best-Patch Selector（外层拦截 STOP 信号防早停，PerfAgent）
  ├─ 正负双收优化记忆队列（AccelOpt）+ 失败策略 AVOID 黑名单（KernelOPT）
  └─ 结构化审计日志：Profile 摘要 -> 假设/质询 -> Diff -> 编译/精度/边端对比曲线
```

### 5.2 InfiniLM 专属九层语义映射与高收益边端优化靶点

按 `EngineAgent` 九层抽象与 `EngineTailor` 累积收益阶梯，预先将 `InfiniLM` 映射到可控演化靶点，让 Manager 严格按“收益/风险比从高到低”推进：

| 优先级 | 优化层 | InfiniLM 对应代码路径 | 边端典型瓶颈 | 推荐演化动作与验证抓手 |
|---|---|---|---|---|
| P0 | 执行图与发射层 | `csrc/execution/graph`, `csrc/execution/trace`, `csrc/engine` | 端侧 batch=1 decode 每步数百次小核 launch 与 Python/pybind11 穿越开销 | 强化 `USE_INFINIRT_GRAPH` 捕获覆盖率；把 decode 主循环与采样下沉到 `csrc/engine` 消除逐 token Python 调度 |
| P1 | 算子融合与长尾层 | `csrc/layers`, `csrc/models`, `InfiniOps` | RMSNorm、RoPE、Residual Add、SiLU/SwiGLU 频繁读写 HBM/LPDDR；长尾回退 CPU | 融合成单遍 kernel 消除中间张量落地；消灭预处理/采样 CPU 同步拷贝；应用 LICM 与向量化访存 |
| P2 | 内存池与 KV Cache | `csrc/runtime`, `csrc/cache`, `python/infinilm/cache`, `_safetensors_mmap.py` | 边端统一内存/显存紧张，动态 alloc/free 抖动，PagedAttention block 碎片 | 静态预分配内存池、缓冲区复用（无覆写回归）、权重 mmap 零拷贝加载、紧凑 KV Cache 布局 |
| P3 | 后端算子与自动调优 | `INFINI_OPS_ENABLE_AUTO_TUNING`, `tuning.json`, 后端特定内核 | 国产芯片/端侧核 tile 配置与目标模型固定 shape 不匹配 | 对 `InfiniOps` 已有强算子跑 Optimization Rewind 自举经验库，先改 kernel 结构再搜索 tiling 与 `tuning.json` |

### 5.3 云端开发与边端验证的代理一致性设计

在云端迭代无法实时每步都跑边端真机时，采用**双级代理评估**：

1. **云端快速过滤（Tier 1 代理复合分）**：不仅看云端 wall-clock time，显式把**理论访存字节数、kernel launch 次数、host-device 同步次数、峰值显存/常驻内存、Python CPU 耗时占比**纳入代理目标函数，过滤掉“云端靠大带宽快、边端必 OOM 或慢”的假优化。
2. **边端真机 FaaS 裁决（Tier 2 权威准入）**：通过异步任务队列把过 Tier 1 的候选下发至目标边端平台执行 Gate 3（Teacher Forcing + logits 对齐）与 Gate 4（统计抗噪 TTFT / TPOT / 峰值内存），仅以边端实测结果作为 `WIN` 合入依据。

### 5.4 面向赛题二评审的自主性留痕与三周迭代路线

- **自主性审计留痕**：Plane C 对每轮迭代自动落盘一条不可篡改的 JSONL + Git Tag 记录，完整串联：`基线 Profile 摘要 -> Manager 瓶颈归因与问题树记录 -> Worker Diff -> Gate 1–4 校验日志 -> 边端对比曲线 -> Summarizer 经验提炼`。复现脚本直接按固定随机种子与预算重放该闭环，完全满足赛题二提交物（1）–（6）要求。
- **阶段实施路线（2026-12-22 至 2027-01 中下旬）**：
  - **阶段一（12 月 22–25 日，中期报告冲刺）**：完成 17 篇文献综述与 `InfiniEvo` 架构定稿；在可用 Linux GPU 环境（或 Modal 容器）编通 `InfiniCore + InfiniLM`；产出可运行最小目标切片与基线原生 Profiler 热点报告，按期提交中期报告。
  - **阶段二（12 月 26 日–1 月 8 日，硬件无关进化闭环落地）**：实现 Plane A/B/C 核心框架（九层索引、7 段式压缩、Embedding 去重、Teacher Forcing + 统计抗噪准入平面、外层防早停 + 平台期质询器），在 `InfiniLM` 的 P0/P1/P2 靶点上跑通全自动自主演化并留存完整演进账本。
  - **阶段三（1 月 9 日–终审前，目标边端平台实测与冲刺）**：切入组委会指定边端硬件与评测模型，按需补充类别感知范例库与 Optimization Rewind 自举，完成 FaaS 边端闭环冲分、全链路冷启动复现演练与技术报告定稿。
