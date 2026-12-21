# 第一组精读笔记：端侧/推理引擎进化、剖析闭环与国产 NPU 优化（5 篇）

本组涵盖与赛题二（边端推理引擎自主进化智能体）贴合度最高的 5 篇核心论文，均基于 alphaXiv 全文 Markdown 或完整精读报告深读整理。

---

## 1. EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization

- arXiv ID: [2611.37129](https://arxiv.org/abs/2611.37129) | [alphaXiv](https://alphaxiv.org/abs/2611.37129)
- 作者与机构: Haiyan Qin（北航）, Rui Wan（复旦）, Jinchen Han & Shulin Zeng（无问芯穹 Infinigence AI）, Guohao Dai（上海交大）, Yu Wang（清华）, Wang Kang（北航）
- 开源仓库: [qhy991/EngineTailor](https://github.com/qhy991/EngineTailor)

### 核心问题与动机

生产级推理框架（如 SGLang 41.6 万行 Python、vLLM 68.4 万行 Python）横跨大量模型、后端、调度策略和分布式组件，耦合面极大。Coding Agent 仅凭代码检索拉取局部片段时，无法形成对端到端执行路径的连贯视野，也无法判断修改对全链路的真实影响。实验证明在同等模型和预算（约 $81）下，直接让 Agent 优化 SGLang 的 5 次尝试全部未能产生任何可合入的默认路径收益。

### 核心方法与架构细节

1. **最小完整优化对象（Minimal Complete Engine）**：按单一注册目标 $c = (m, h, s)$（模型、硬件、负载与 SLO）裁剪出最小但完整的引擎切片（如初始 Qwen 目标仅 28 个文件、3.3K 行），剔除无关的分布式和服务模式，但完整保留执行路径、KV Cache、可替换算子/路径契约、Profiler、参考实现和端到端校验。
2. **三权限平面分离架构**：
   - **Optimization Plane（优化平面）**：Manager Agent 读取当前状态、Profile、可回收 headroom、历史账本和剩余预算，选择单一瓶颈并下发有界任务契约；多个干净上下文的 Worker Agent 在隔离的 git worktree 中并行提出 candidate diff。
   - **Protected Acceptance Plane（受保护准入平面）**：候选改动串行跨过单向权限边界，Worker 无法篡改参考实现和裁判脚本。准入采用四步流水线（Guard -> Correctness -> Independent Rerun -> Admit）。针对自回归 LLM，使用 **Teacher Forcing 逐 token 比对**，要求 top-1 一致率 ≥ 98%，辅以语义/批处理探针及常驻错误对照（standing broken controls）；只有同时通过正确性门禁、预先声明的 win bar 涨幅门槛及独立重跑，才判为 `WIN`（或非回退的 `ENABLE`）并推进引擎状态，其余同代未测兄弟分支标为 stale 需 rebase 重验；失败判为 `REJECT`（正确性/完整性失败）或 `STOP`（正确但未达涨幅门槛）。
   - **Shared Substrate Plane（共享基座平面）**：双层演化机制。内层演化当前目标引擎 $E_{c,t} \to E_{c,t+1}$；外层通过只追加（append-only）账本沉淀所有可运行变体、证据和适用条件配方 $S_k \to S_{k+1}$，后续跨模型/跨硬件复用时只需检索并重新经过目标侧门禁认证。

### 关键实验结果与消融发现

- **同任务对比审计（Qwen3-4B / SM100, strict BF16）**：相同 Codex 代理与约 $81 预算下，直接改 SGLang 5 次零有效合入；EngineTailor 在追平 decode 后实现短 prefill 3.10–4.05×、长 prefill 1.25–1.41× 加速且无损 decode。
- **7 个目标（含 4 个边端目标）端到端表现**：
  - Jetson AGX Orin（Pi0.5 VLA, strict BF16）：延迟从 866.2 ms 降至 190.3 ms，比 PhyAI（333.9 ms）低 43.0%。
  - NVIDIA Thor（Wall-OSS-0.5, BF16）：610.3 ms -> 280.7 ms（2.17× 加速）。
  - RTX 5070（Qwen3.5-2B, BF16 @4k）：32.8 -> 68.4 tok/s（2.09×）。
  - Apple M1 Pro（Qwen3-0.6B, W8）：8.303 -> 7.173 ms/tok（−13.6%）。
  - SM100（Qwen3-4B @4k decode）：2.669 vs. SGLang 3.533 ms/tok（−24.4%）；跨工作负载复用固定图边界后 c16 吞吐 3078.6 -> 4654.8 tok/s（+51.2%）。
  - SM100（Oasis-500M 世界模型）：612.5 -> 26.31 ms/frame（23.3×）。
- **累积规律与局部/全局背离**：所有目标几乎都呈现一致的收益累积顺序——先用 Graph Capture/Replay 吃掉最大结构红利（如 Thor −43.8%、Pi0.5 866->446 ms），再叠加原生/融合算子（GQA、SwiGLU、RMSNorm+RoPE、packed QKV）、编译、精度选择与去重计算。同时局部 microbench 与端到端存在明显背离：Pi0.5 某 attention 替换局部快 1.497×，端到端反而慢 56.7 ms；FlashInfer decode 局部快 1.2–1.8×，但破坏 CUDA Graph 捕获；因此必须以完整引擎准入平面为唯一裁决者。

### 局限性与踩坑点

- 初始最小切片目前仍依赖人工配合 Coding Agent 预先抽离，尚非全自动从巨型框架抽取。
- Llama-3.1-8B 高并发 c16 服务吞吐（3465 tok/s）仍落后 SGLang（4171 tok/s）16.9%，说明极端并发调度仍需深层系统工程。

### 对赛题二的直接借鉴点

1. 直接采用**三平面架构**，把 `InfiniLM` 的裁判、参考实现（Teacher Forcing ≥ 98% + logits 误差）与 Agent 的编辑区彻底物理隔离，天然防 reward hacking 并生成满足评审复核的只追加演进账本。
2. 优先把 `InfiniLM` 面向指定评测模型和边端硬件的最小执行路径整理成清晰编辑面，并将优化优先级按“图执行/发射开销 -> 算子融合 -> 内存与 KV 复用 -> 调度”编排进 Manager 策略。

---

## 2. EngineAgent: Agentizing On-Device LLM Inference Engines with Inference Stack Hierarchy Awareness and Hardware Abilities

- arXiv ID: [2611.14356](https://arxiv.org/abs/2611.14356) | [alphaXiv](https://alphaxiv.org/abs/2611.14356)
- 作者与机构: Zhengxiang Huang, Yujie Sun, Shengheng Chen, Chaoyue Niu, Zeyu Zhao, Fan Wu, Guihai Chen（上海交通大学）; Zhaode Wang, Chengfei Lv（阿里巴巴集团）
- 开源仓库: 未在正文前段给出明确公开链接

### 核心问题与动机

端侧 LLM 推理引擎（MNN、llama.cpp、MLC-LLM、ExecuTorch）夹在快速演进的模型架构与高度碎片化的端侧硬件（CPU、Vulkan/OpenCL GPU、QNN NPU）之间。通用 Coding Agent 面对这类跨层系统常出现两类致命失败：一是缺乏全局抽象层次认知导致漏改跨层依赖，二是端侧交叉编译、部署和调试链路本身不稳定，Agent 无法分辨是模型改错了还是构建部署链路坏了。

### 核心方法与架构细节

1. **知识与任务解耦（两阶段工作流）**：在具体任务到来前，先针对固定引擎快照离线构建两类可复用资产：
   - **九层语义引擎索引（Hierarchy-Aware Engine Index）**：先构建静态 CodeGraph（文件、符号、import/call/extend 关系），再由建图 Agent 与只读 Auditor 将静态图语义提升为两阶段（离线导出 L1–L8、在线执行 L1–L9）共九层抽象视图：输入层（L1 Chat Template/Tokenizer、L2 多模态预处理）、图级（L3 模型配置、L4 I/O 张量契约、L5 模块映射、L6 权重与 KV 共享）、算子级（L7 Attention & KV Cache、L8 算子封装、L9 硬件特定 Kernel），且对 CPU/Vulkan/OpenCL/QNN 分别实例化。
   - **硬件感知调试与验证技能（Hardware-Aware Verify-Debug Skills）**：用引擎已支持的成熟模型，预先走通并固化特定后端的编译、交叉编译、ADB/端侧部署、算子级单测和 few-shot debug 技能。
2. **三角色主循环（Builder + Debugger + Independent Auditor）**：Builder 按九层索引逐层实施跨层改动；独立 Auditor 挑战每一层的完整性；Debugger 调用已验证的宿主机-端侧技能定位失败，直到单测和端侧真机 logits 一致性校验全部通过。

### 关键实验结果与消融发现

- **12 个端侧任务（3 个端侧大模型 × 4 组引擎-后端，覆盖 CPU/GPU/NPU）**：
  - 使用 DeepSeek-V4-Flash 或 GPT-5.6 Sol，EngineAgent 均达到 **9/12（75.0%）** 端到端成功，而最强基线 Codex 仅 4/12（33.3%），OpenCode + CodeGraph + AgenTracer 仅 1/12（8.3%），SWE-Agent 为 0/12。
  - 耗时与成本双降：DeepSeek-V4-Flash 下单任务均耗 3.82h / $1.53（对比基线 4.78–4.91h / $2.11–$2.44）。
- **构建与维护成本极低**：一次性预建九层索引仅需 $0.66–$1.25，硬件技能 $1.83–$2.68；随引擎 commit 增量更新平均每次仅需 $0.072（初始成本的 2.5%）。
- **关键消融**：
  - 去掉九层语义索引：成功率从 9/12 暴跌至 3/12，平均探索轮数从 42 暴涨至 271。
  - 去掉硬件验证技能：成功率跌至 5/12，编译/调试失败次数从 11 暴涨至 83。

### 局限性与踩坑点

- 剩余 3 个失败案例集中在深层图级改造（2 例）和极端底层硬件 Kernel 实现（1 例），说明九层索引能彻底消除“漏改”和“部署失败”，但极难 Kernel 的算法实现仍需更强单测引导。

### 对赛题二的直接借鉴点

1. 赛前先用 `InfiniLM` 已支持模型（如 TinyLlama/Qwen）把 `InfiniCore + InfiniLM` 的九层语义代码索引（覆盖 `python/infinilm` 到 `csrc/models`、`csrc/layers`、`csrc/cache`、`csrc/execution`、`csrc/runtime`）和 `xmake` 编译/单测/端侧验证技能一次性固化，能极大弥补组委会指定开源模型的上下文短板。
2. 强制引入**算子级单测 + 端侧 logits 数值比对**，不要只靠端到端黑盒运行来 debug 底层 C++ 改动。

---

## 3. AccelOpt: A Self-Improving LLM Agentic System for AI Accelerator Kernel Optimization

- arXiv ID: [2511.15915](https://arxiv.org/abs/2511.15915) | [alphaXiv 精读](https://alphaxiv.org/overview/2511.15915)
- 作者与机构: Genghan Zhang, Anjiang Wei, Kunle Olukotun（Stanford University）; Shaowei Zhu, Zhenyu Song, Allen Nie, Zhen Jia, Yida Wang（AWS）; Nandita Vijaykumar（University of Toronto / AWS）
- 开源仓库: 论文声明已开源（见原文链接）

### 核心问题与动机

新兴 AI 加速器（如 Amazon Trainium 及其 NKI 编程接口）缺乏 CUDA 那样成熟的优化手册与经验直觉。传统方法依赖昂贵人工专家或闭源顶尖模型暴力采样。AccelOpt 探索能否完全不依赖人工硬件优化秘籍，让开源 LLM Agent 自主探索高维优化空间并在推理期持续积累优化记忆。

### 核心方法与架构细节

1. **三角色 Agentic 工作流**：
   - **Planner**：结合上轮 profiling 数据和现有优化记忆，为每个候选生成 $N$ 个不同方向的优化计划。
   - **Executor**：按计划对基线 Kernel 生成 $K$ 个具体代码变体（循环变换、张量布局、内建指令融合等）。
   - **Summarizer**：对比评测结果，从慢-快代码对中提炼可泛化的优化策略和伪代码片段。
2. **多样性保持 Beam Search**：每轮从 $B$ 个候选扩展出 $B \times N \times K$ 个新内核；选择函数先在每个 Plan 组内取最快正确解以保方向多样性，再全局取 Top-$B$ 进入下一轮。
3. **正负双收优化记忆队列（Optimization Memory）**：同时收录提速超过阈值 $t_{\text{pos}}$ 的**正向改写**与降速超过 $1/t_{\text{neg}}$ 的**负向改写**，以固定容量队列 `ExpN`（每轮最多追加 `TopK`）维护，跨轮次注入 Planner。
4. **Roofline 绝对峰值度量（NKIBench）**：计算每个算子的理论硬件峰值（综合 HBM 流量、Tensor/Vector/Scalar 引擎算力），以“占理论峰值百分比”而非单纯相对加速比来判断剩余优化空间。

### 关键实验结果与消融发现

- **开源模型追平闭源且省 26 倍成本**：使用开源模型（Qwen3-Coder-480B 作 Executor + gpt-oss-120b 作其余角色），将 NKIBench 平均峰值利用率在 Trainium 1 上从 49% 提至 61%，Trainium 2 上从 45% 提至 59%，追平 Claude Sonnet 4 thinking 重复采样效果，成本低 26×。
- **跨平台泛化**：迁移到 H100 Triton（FlashInfer-Bench）实现 1.27× 平均加速，GQA decode 峰值加速 3.19×；Mamba 块从人类基线 28.4% 提到 54.6% 峰值（超过人类专家 52.7%）。
- **核心消融结论**：
  - Beam Search 显著优于简单重复采样，能形成累积型多步全局优化（如先重计算消内存溢出，再删多余重计算与外循环）。
  - 优化记忆队列能在达到同等加速时减少 16%–17% 迭代轮数；增大记忆容量 `ExpN` 比提高更新频度 `TopK` 更具性价比；且优于 Reflexion 风格基线。
  - **Executor 能力与 Beam 宽度 `B` 决定上限**，Planner 模型强弱影响反而小于 Executor。

### 局限性与踩坑点

- 当算子已逼近硬件理论峰值（如 ≥ 82%）或问题规模极小（全放片上、归约维不对齐）时容易陷入探索饱和或频繁写出错误内核。

### 对赛题二的直接借鉴点

1. 赛题二限定使用组委会指定的开源模型，`AccelOpt` 的 **Beam Search + 正负双收优化记忆队列**是提升开源模型优化上限的经验证配方。
2. 引入 **Roofline 理论峰值分析**作为 Manager 选题依据：优先打那些峰值利用率低（如 10%–30%）的瓶颈模块，避开已接近带宽极限的算子浪费算力。

---

## 4. PerfAgent: Profiler-Guided Iterative Refinement for Repository-Level Code Optimization

- arXiv ID: [2607.19653](https://arxiv.org/abs/2607.19653) | [alphaXiv 精读](https://alphaxiv.org/overview/2607.19653)
- 作者与机构: Ryan Deng, Tim Kaler（MIT）; Yuanzhe Liu, Yao Ma（RPI）; Bastian Lipka, Jatin Ganhotra（IBM Research）; Xuhao Chen（MSU）
- 开源仓库: 基于 Mini-SWE-Agent 的框架无关工作流

### 核心问题与动机

现有 Coding Agent 在真实多语言代码库（Python + C/C++/Cython/Rust 扩展）做性能优化时存在三大结构性失败：
1. **看不到底层真实热点**：不用 Profiler 或只用 `cProfile`，只能看到 Python 层，完全忽略 C/C++ 原生扩展里的内存分配或循环热点。
2. **过早终止（Premature Termination）**：刚拿到一点浅层提速且通过单测就自动结束，远未触及专家级上限。
3. **测试不足导致静默回归**：核心库改动大，跑太少测漏边界条件，全量跑单测又慢到不可接受。

### 核心方法与架构细节

1. **低开销原生采样剖析与摘要管线**：用 `py-spy` 替代 `cProfile` 穿透 Python 与原生扩展边界，固定采样 10 秒，过滤启动开销并聚合成带文件/函数/行号/调用栈/self-time/total-time 的热点列表（标记外部库防误改），再由一次独立 LLM 调用压成高信噪比自然语言摘要喂给 Agent。
2. **目标驱动外层循环与防早停控制器**：强行拦截底层 Agent 的 `STOP` 信号，进入外循环自动打补丁、重编译、跑选择性单测、重剖析，把新的实测加速比与新热点摘要塞回 Agent 逼它“继续优化”（最多 $\theta=5$ 轮），最终由 **Best-Patch Selector** 从所有正确历史补丁中挑最快的一个，避免后期改坏。
3. **覆盖率驱动增量测试与防作弊机制**：用 `pytest-testmon` 只跑受改动影响的测试集（提前过滤 flaky 用例）；计时阶段只计首次运行耗时并结合 LLM-as-a-judge + 调用栈自省检测器，堵死在 benchmark 循环里缓存结果等 reward hacking。

### 关键实验结果与消融发现

- **GSO 与 SWE-fficiency-Lite 基准（GPT-5.1）**：
  - GSO 专家匹配率（hack-adjusted Opt@1）从 OpenHands 的 19.6% 翻倍至 **39.2%**，正确率 88.2% -> 96.1%。
  - SWE-fficiency-Lite 从 26% 飙升至 **74%**（2.8×），正确率 82% -> 90%。
  - 跨抽象层深入修改原生 C/C++/Cython/Rust 代码的比例从 31% 提升至 48%；案例中成功把 Python 优化推进到专用 C 内核实现 5.87× 加速。
- **反直觉消融**：
  - 仅在 Prompt 里教 Agent 怎么用 Profiler 效果远不如外层自动运行并给它喂**摘要后的热点清单**。
  - 只加测试不加 Profiler 甚至会拉低性能分；必须“Profiler 引导 + 选择性测试”并用。
  - 显著击败 Oracle Best-of-5 并省 2–3× 成本，证明**高质量反馈比盲目多采样更值钱**。

### 局限性与踩坑点

- 当预算受限时外循环轮数不够会导致提速受限；原生 C++ 代码覆盖率精细映射仍需针对构建系统定制。

### 对赛题二的直接借鉴点

1. `InfiniLM` 正是典型的 Python + `csrc`（pybind11 / C++ / InfiniOps）双层混合仓库，务必用支持原生栈的 Profiler（如 `perf` / `nsys` / `py-spy` + `InfiniRT` 事件打点）并做**热点结构化摘要**，绝对不能只给 Agent 原始大日志或纯总耗时。
2. 外层必须**拦截早停并保留 Best-Patch Selector**，逼 Agent 在首轮浅层改动之后继续往下挖 C++ 底层。

---

## 5. AscendOptimizer: Episodic Agent for Ascend NPU Operator Optimization

- arXiv ID: [2603.23566](https://arxiv.org/abs/2603.23566) | [alphaXiv 精读](https://alphaxiv.org/overview/2603.23566)
- 作者与机构: Jiehao Wu, Zixiao Huang, Junjie Sheng, Xiangfeng Wang（华东师范大学 / 深圳河套学院）; Wenhao Li（同济大学）; Chuyun Shen（上海对外经贸大学）
- 开源仓库: 未在精读报告中列出公开 URL

### 核心问题与动机

国产芯片（以华为昇腾 NPU / AscendC 为代表）面临两大独特壁垒：一是**知识稀缺**（公开高质量 AscendC 算子库极少，大模型预训练几乎没学过），二是**两段强耦合**（Host 侧 Tiling 数据切分/搬运程序 $T$ 与 Device 侧计算流水线 Kernel $K$ 相互制约，且 Host Tiling 搜索空间高度不连续）。

### 核心方法与架构细节

将算子优化形式化为求 $(T^*, K^*)$ 最小化真机延迟 $L(\text{Exec}(T, K, S) \mid H)$，设计无训练两阶段框架：

1. **离线自举：逆向退化挖经验（Optimization Rewind）**：把现有优秀算子本身当成隐式知识矿。用逆向 Agent 每次刻意移除一个优化模式（如删双缓冲、拆向量化路径、加多余同步），只要在真机实测造成显著降速（超过噪声阈值 $\tau_{\text{noise}}$），就将这对“优-劣”代码反向蒸馏成结构化经验元组 $M = \langle\text{Title}, \text{Bottleneck}, \text{Applicability}, \text{Expected Effect}, \text{Code Diff}\rangle$，存入共享经验库 $B$。
2. **在线 Stage I：检索引导的 Kernel 结构重构**：分析编译器诊断和 Profiling 轨迹形成瓶颈查询 $q$，稠密检索 Top-$k$ 经验元组指导 LLM 改写 Device Kernel，真机编译 + 数值校验 + 实测提速才接收。
3. **在线 Stage II：硬件在环 Tiling 搜索**：固定优化后的 Kernel，先由 Agent 合成带变异标记的 Host Tiling 可演化模板（暴露 `tileM`、`blockDim`、UB/L1 缓存策略与搬运分支），再逐轮变异、真机编译评测、优胜劣汰。

### 关键实验结果与消融发现

- **昇腾 910B2 + CANN 8.3（101 个官方 `cann-ops` 算子，DeepSeek-V3.2，230 次预算）**：
  - 总体几何平均加速 **1.21×**，超越 Best-of-N 与 OpenEvolve；在最难的 Level 3 复杂算子上达到 **1.89× GM**（53.85% 超过 1.2×，30.77% 超过 2.0×）。
- **震撼的反事实与消融数据**：
  - 仅 Stage I（带经验）1.16×，去掉经验库掉至 1.09×（`fast_2.0` 腰斩：7.92% -> 3.88%）；仅 Stage II 仅 1.02×，两者组合达 1.21×（`fast_2.0` 升至 9.90%），证明必须**先改结构、再搜参数**。
  - **跨算子迁移反事实实验**：从 `clip_by_value_v2` 逆向挖出的“合并主循环与尾块处理”模式迁移到 `upsample_nearest_exact3d` 把延迟从 156 μs 压到 145 μs；不带该经验时，即便把官方 AscendC 最佳实践文档全塞给 LLM，100 次采样也仅命中 1 次。

### 局限性与踩坑点

- 离线 Rewind 依赖初始代码库中已经存在若干质量不错的可挖掘算子；且跨芯片代际或 CANN 大版本迁移时经验需要重新真机校准。

### 对赛题二的直接借鉴点

1. 如果赛题二最终落到昇腾、沐曦、天数、摩尔线程等语料稀缺的国产芯片上，**千万不要指望把官方开发手册塞进 Prompt 就完事**；可以直接对 `InfiniOps` / 厂商库里已有高性能算子跑一轮小规模 **Optimization Rewind**，低成本自举出一个针对该国产后端的真机实证经验库。
2. 明确分离“结构性代码重构（Stage I）”与“参数/分块/缓存策略搜索（Stage II）”，先改结构再搜配置。
