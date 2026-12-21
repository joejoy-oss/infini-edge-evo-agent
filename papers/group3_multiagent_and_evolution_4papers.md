# 第三组精读笔记：多智能体算子优化与通用代码进化框架（4 篇）

本组涵盖生产引擎多智能体优化（`Astra`、`KernelOPT`）与两代标志性代码进化框架（`AlphaEvolve`、`ShinkaEvolve`），均基于 alphaXiv 全文或精读报告完整深读整理。

---

## 10. Astra: A Multi-Agent System for GPU Kernel Performance Optimization

- arXiv ID: [2509.07506](https://arxiv.org/abs/2509.07506) | [alphaXiv 精读](https://alphaxiv.org/overview/2509.07506)（NeurIPS 2025 DL4C Workshop）
- 作者与机构: Anjiang Wei, Yogesh Seenichamy, Hang Song, Anne Ouyang, Azalia Mirhoseini, Alex Aiken（Stanford University）; Tianran Sun（上海交大）; Ke Wang（南京大学）
- 开源仓库: 未在原文中给出

### 核心问题与动机

真实推理框架中的算子往往已存在可用 CUDA 实现，工程需求是对现有生产 Kernel 做增量加速，而非从 PyTorch 重写。算子优化横跨测试构造校验、性能剖析、瓶颈规划、低级改写四类异质环节，单智能体容易顾此失彼。

### 核心方法与架构细节

1. **四角色分工协同（OpenAI Agents SDK + o4-mini 零样本）**：Testing Agent 构造测试集并二元验正确性 → Profiling Agent 测延迟 → Planning Agent 结合代码、正确性与耗时提修改策略 → Coding Agent 实施代码修改。
2. **几何平均加速比目标**：在多组典型 LLM 张量形状上跑 5 轮线性闭环（Plan → Code → Validate → Profile），最大化几何平均加速比。
3. **当前工程边界**：受限于 SGLang 复杂内部依赖，目前通过人工 Pre/Post-processing 剥离并回填独立 CUDA Kernel。

### 关键实验结果与消融发现

- **NVIDIA H100 上优化 SGLang 3 个生产 CUDA Kernel（平均加速 1.32×，全正确）**：
  - `merge_attn_states_lse`：**1.26×**（自主发现循环不变量外提 LICM，把 `fmaxf`/`expf`/除法提至循环外）。
  - `fused_add_rmsnorm`：**1.25×**（共享内存树形归约改写为两阶段归约：先 `__shfl_down_sync` warp 寄存器归约，再轻量 warp 间归约）。
  - `silu_and_mul`：**1.46×**（`__half` 标量访存改为 `__half2` 向量化访存 + 快速数学内建指令 `__expf`/`__frcp_rn`/`__fmul_rn`）。
- **多智能体 vs 单智能体核心消融**：多智能体平均 **1.32×**，单智能体仅 **1.08×**；在最复杂的 `merge_attn_states_lse` 上单智能体甚至**退化至 0.73×**，根因是单智能体自己生成的测试输入缺乏代表性，误导了 profiling 与优化决策。

### 局限性与踩坑点

- 样本量极小（仅 3 个算子）；手工剥离/回填难以扩展；仅 5 轮线性迭代无树搜索或记忆。

### 对赛题二的直接借鉴点

1. **测试输入生成/校验与代码优化必须角色解耦**，由独立校验模块固定覆盖 `InfiniLM` 边端真实 prefill/decode shape 分布，防止单智能体用偷懒样例自我欺骗。
2. 把 Astra 实证的 LICM、两阶段归约、向量化访存与快速数学指令沉淀为 `InfiniLM` Planning 策略词典，并提前写好自动化算子抽离与全框架回填脚本消除手工断层。

---

## 11. KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization

- arXiv ID: [2609.30059](https://arxiv.org/abs/2609.30059) | [alphaXiv](https://alphaxiv.org/abs/2609.30059)
- 作者与机构: Aheli Poddar, Sanskar Prasad, Arindam Samanta, Subha Chakraborty, Vishal Goyal, Rohit Singh Rathaur（Red Hat PyTorch 团队）
- 开源仓库: [TorchedHat/KernelOPT](https://github.com/TorchedHat/KernelOPT)

### 核心问题与动机

PyTorch Inductor 生成的 Triton 内核受限于固定 tile 与融合模板，而既有 LLM 算子优化器普遍遭遇**多算子组合鸿沟（multi-kernel composition gap）**：单算子孤立加速惊人，拼回整模型后却毫无收益甚至变慢。

### 核心方法与架构细节

1. **编译产物感知双路径工作流**：追踪 Inductor 生成的 `async_compile.triton` 块与外部库调用（cuBLAS/cuDNN）。路径一尝试生成带 `@triton.autotune` 的独立 Triton 算子组并拼装；失败时走路径二（Full-Artifact Route），保留外部库不动，先尝试融合相邻 Triton 块，再逐块孤立优化并**逐项替换过端到端门控**。
2. **LangGraph 多智能体 + UCB 多链束搜索（B=4, T=5, N=4, K=4）**：
   - Profiler Agent 跑 `ncu --set full`，基于 Memory/Compute SOL% 诊断瓶颈（任一 >80% 建议参数调优）；Planner 结合工具与经验库提最小 diff 计划；Executor 严守签名不变与 `mask=` 约束；Summarizer 维护容量 $Q=8$ FIFO 经验队列（非对称入库：提速 $\ge 1.05\times$ 或回退 $\ge 1.20\times$，失败直接入库），并将尝试 $\ge 3$ 次且成功率 $< 30\%$ 的策略拉入 **`AVOID` 黑名单**。
   - UCB 评分 $q_t(c)=\max(s(c),0)+1.4\sqrt{\ln(1+E_t)/(1+e(c))}$ + 每条链保代表的多样性选择 `DiverseSelect`。
3. **四级验证级联**：Gate 1 静态/干跑 → Gate 2 孤立 3 种子校验 → Gate 3 模型级两层校验（先 eager `1e-4`，不过则用 float64 参考按相对误差比 $\rho \le 10$ 裁决）→ Gate 4 子进程隔离 `do_bench` 端到端性能门控（单次替换须 $\le 1.03\times$ 当前延迟，最终相对 `torch.compile` 低于 $0.97\times$ 自动回退）。

### 关键实验结果与消融发现

- **NVIDIA H200 全量 KernelBench 250 题（vs `torch.compile max-autotune`，Claude Sonnet 4.6，约 1100 GPU-h）**：
  - 总计 70 题优化 / 95 持平 / 85 回退，总体 **GeoM 1.23×**（L1 1.40×、L2 1.15×、L3 1.07×；vs eager 为 1.72×、1.79×、1.56×）。最高 L1 88.63×（对角矩阵乘降复杂度）、L2 33.11×（代数化简 Linear→Sum→LogSumExp）、L3 4.12×。
- **三大极具警示性的实证剖析**：
  - **多算子组合鸿沟高达 29%**：126 题中有 37 题单算子加速 >1.03× 却整模型持平或倒退（极端案例 L1-052 孤立加速 **610.19×** 但端到端仅 1.01×；L2-034 孤立 **30.75×** 但端到端倒退至 0.994×）。
  - **隐式降精度占比高达 57.4%**：70 个优化成果中有 17 个 GEMM 源码悄悄降为 FP16/BF16 或开 TF32，贡献了全集对数加速比总和的 57.4%（剔除后 L1–L3 降至 1.14×/1.07×/1.04×）。
  - **50 题分层消融**：完整系统 19/50 优化（38%）；关闭单次替换端到端性能门控暴跌至 **3/50（6%）**（退化最惨）；单轮迭代 4/50（8%）；束宽 B=1 或跳过 NCU 均跌至 5/50（10%）。

### 局限性与踩坑点

- 提示词精度政策前后打架（Planner 禁 TF32 而 Executor 模板推荐 TF32）；代码拼装存在 30/60 字符截断不匹配导致静默回退、autotune 装饰器被剥离等真实工程暗坑；L3 整模型单题最高耗 66 GPU-h。

### 对赛题二的直接借鉴点

1. **单次替换端到端门控是系统级优化的生命线**（消融中去掉它成功率从 38% 崩到 6%），绝不能只靠单算子 microbench 决定合入。
2. 明确统一精度政策并用静态扫描强拦截悄悄降精度/开 TF32 刷分；引入策略成功率 `<30%` 的 **`AVOID` 黑名单**，且对代码拼装与最优配置持久化加硬断言、杜绝静默回退。

---

## 12. AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery

- arXiv ID: [2506.13131](https://arxiv.org/abs/2506.13131) | [alphaXiv 精读](https://alphaxiv.org/overview/2506.13131)
- 作者与机构: Alexander Novikov, Ngân Vũ, Marvin Eisenberger, Emilien Dupont, Po-Sen Huang, Adam Zsolt Wagner, Sergey Shirobokov, Borislav Kozlovskii, Matej Balog, Pushmeet Kohli（Google DeepMind）
- 开源仓库: 闭源系统

### 核心问题与动机

前作 FunSearch 仅能进化 10–20 行单 Python 函数、需数百万次采样且仅支持单目标。AlphaEvolve 面向真实科学与底层系统基础设施，实现任意语言的整文件级代码进化、多目标优化与千级采样下的可上线突破。

### 核心方法与架构细节

1. **受控代码演进边界**：在现有仓库中用 `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` 圈定可变区域，默认用 `SEARCH/REPLACE` diff 块精准改写，保护外围工程骨架。
2. **MAP-Elites + 岛屿种群库（Program Database）**：多目标同步优化既满足业务需求又作为多样性驱动；支持 **Meta-Prompt Evolution**（把提示词模板也放进数据库同步进化）。
3. **异构 LLM 集成 + 级联异步评估**：组合快模型（Gemini 2.0 Flash 扩宽度）与强模型（Gemini 2.0 Pro 打跃迁）；**级联评估（Evaluation Cascade）** 先用廉价小测试早剪枝，再用完整评测打分，通过 `asyncio` 异步最大化吞吐。

### 关键实验结果与消融发现

- **算法突破**：发现复数域 4×4 矩阵乘 48 次乘法新算法（打破 Strassen 56 年 49 次纪录）；在 50+ 开放数学题中 75% 复现最优、20% 刷新 SOTA。
- **Google 生产系统实打实落地**：Borg 机群调度持续回收全球 **0.7%** 闲置算力；Gemini 训练所用 Pallas 矩阵乘 kernel tiling 启发式平均提速 **23%**（带动整训降耗 1%，研发从数月缩至数天）；优化 TPU 算术电路 Verilog 面积功耗；直接优化 XLA 生成的 FlashAttention GPU IR 使 kernel 提速 **32%**、前后处理提速 **15%**。
- **消融验证**：进化机制、富上下文提示、Meta-Prompt 进化、整文件进化、强能力 LLM 五大模块缺一不可。

### 局限性与踩坑点

- 强依赖可完全自动化的精确评估器；虽然比 FunSearch 省两个数量级，但仍需数千次采样与分布式集群；系统闭源。

### 对赛题二的直接借鉴点

1. 在 `InfiniLM` C++/Python 源码中用 `# EVOLVE-BLOCK-START/END` + `SEARCH/REPLACE` diff 划定安全演化区，防止 Agent 改坏构建与接口契约。
2. 落地**级联评估 + MAP-Elites 多目标归档**：第一级短序列单层单测秒级剪枝，第二级跑完整边端 TTFT/TPOT/显存多目标评测，在档案里同时保留“延迟最优”“显存最优”“吞吐最优”等不同特征解维持多样性。

---

## 13. ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution

- arXiv ID: [2509.19349](https://arxiv.org/abs/2509.19349) | [alphaXiv 精读](https://alphaxiv.org/overview/2509.19349)
- 作者与机构: Robert Tjarko Lange, Yuki Imajuku, Edoardo Cetin（Sakana AI）
- 开源仓库: 以 Apache 2.0 协议开源（overview 未列具体 URL）

### 核心问题与动机

AlphaEvolve 等方法动辄需要数千次昂贵程序评估且闭源。ShinkaEvolve 面向算力与评估预算受限的团队，构建开源、样本效率高出一个数量级的开放式程序进化框架。

### 核心方法与架构细节

1. **岛屿种群 + 适应度/新颖度加权父代采样**：支持幂律采样与加权采样（结合相对中位数适应度与偏向低子代数程序的新颖度权重），保护“垫脚石（stepping stones）”中间解；提供局部 Diff、带保护块的整段重写（Full Rewrite）和跨程序杂交（Crossover）三种变异。
2. **代码新颖性拒绝采样（Code Novelty Rejection Sampling）**：用 embedding 模型（如 `text-embedding-3-small`）编码可变代码段，计算与岛内已有程序的余弦相似度，超阈值（$\eta=0.95$）再经语义判定直接丢弃，**在编译与执行之前拦截雷同候选**。
3. **Bandit 自适应 LLM 集成（改进 UCB1）**：奖励定义为 $r_{u_i}=\exp(\max(r_i - r_{b_i}, 0)) - 1$，按相对正向跃迁幅度动态分配模型调用概率。
4. **Meta-Scratchpad 在线元总结**：每隔 $T$ 代自动回顾成功演进记录提炼通用设计原则，追加回后续变异提示词。

### 关键实验结果与消融发现

- **样本效率提升一个数量级**：26 圆装填仅用 **150 次评估** 即超越 AlphaEvolve 需数千次评估的 SOTA；AIME 2024 进化出三阶段推理脚手架并泛化至 AIME 2025；ALE-Bench 10 个竞赛级 C++ 任务在强基线上再提 2.3%（`ahc039` 从第 5 跃至第 2）；2.7B MoE 负载均衡损失进化在 7 个下游基准全面提升。
- **关键消融**：
  - 性能+新颖度加权父代采样一致击败纯探索与纯爬山法；
  - **仅靠代码 embedding 相似度过滤（$\eta=0.95$）就已拿到绝大部分去重收益**，叠加昂贵 LLM Novelty Judge 边际收益极小；
  - Bandit 自适应集成显著优于单模型和固定均匀集成。

### 局限性与踩坑点

- 在 ALE-Bench 强 C++ 基线上仍易贴近初始算法骨架，偏重实现细节微调；多模型、嵌入与元总结仍有一定 API 开销。

### 对赛题二的直接借鉴点

1. **编译前代码 Embedding 相似度拒绝采样（$\eta=0.95$）**：`InfiniLM` 每次 C++ 编译加边端实测都极其耗时，上线前直接用轻量代码 embedding 拦截重复补丁是性价比最高的加速器，且无需再花钱上 LLM 判重。
2. 用 **Crossover 跨岛杂交 + 周期性 Meta-Scratchpad** 把不同分支分别发现的算子融合、KV 内存池、调度下沉“垫脚石”融合成最终版本，并按比例配置 Full Rewrite 防止死守初始骨架。
