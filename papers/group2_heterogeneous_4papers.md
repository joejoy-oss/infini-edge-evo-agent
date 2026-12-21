# 第二组精读笔记：跨硬件异构优化、问题驱动与国产 NPU 算子生成（4 篇）

本组涵盖 `ModelBlaster`、`KernelSeek`、`KernelEvolve`、`ATRL` 四篇面向跨平台异构硬件、深度算子突破与华为昇腾 NPU 的前沿论文，均基于 alphaXiv 全文或精读报告完整深读整理。

---

## 6. ModelBlaster: Closing the Performance Gap through Learning-Augmented Agents Across Models, Kernels and Hardware Backends

- arXiv ID: [2611.04104](https://arxiv.org/abs/2611.04104) | [alphaXiv](https://alphaxiv.org/abs/2611.04104)
- 作者与机构: Kris Shengjun Dong（NVIDIA / UC Berkeley）, Dima Nikiforov（UC Berkeley）, Sahil Modi, Sana Damani, Edward Lin, Siva Kumar Sastry Hari, Christos Kozyrakis（NVIDIA）
- 开源仓库: [ucb-bar/ModelBlaster](https://github.com/ucb-bar/ModelBlaster)

### 核心问题与动机

传统 ML 编译器（TVM、Ansor、TorchInductor）受限于预定义调度空间，无法做算法重构与跨算子 tile 融合；既有 LLM 算子 Agent 又存在三大缺陷：（1）绑定单一 CUDA 生态；（2）任务结束即丢弃经验，无法跨算子/跨模型/跨硬件复用；（3）仅做单算子优化，缺少图级与算子级双向协同——当 AI 能动态生成新内核时，静态“先图后算子”代价假设彻底失效。

### 核心方法与架构细节

提出 **Memory-Augmented In-Context RL（MAIC-RL）** 与推理期 **Actor-Critic Textual Gradient Descent（AC-TGD）**（不改模型权重，更新外部持久化知识库）：

1. **内层单算子循环**：
   - **状态分类器**：CUDA 用 NCU 提取 15 维特征（自然聚类出 6 类瓶颈区间：内存修复、并行度修复、occupancy/寄存器压力、计算访存重叠 tiling、指令计算调优、结构重写）；RISC-V RVV 用硬件计数器；高通 Adreno 用 OpenCL 事件计时。
   - **按瓶颈状态索引的持久化知识库**：条目为 $\langle s_i, (a_i, q_i, z_i, c_i)\rangle$，同时保留成功与失败负样本，完整 CUDA 知识库仅约 10 MB。
   - **UCB 技术选择器**：在瓶颈状态 $s$ 下按 UCB 选优化技术，稀疏统计量向父作用域收缩实现跨硬件先验迁移（RVV 仅从 4 条种子自动演化）。
   - **Critic 反思文本梯度**：每收集 8 条实测结果触发反思，提出带证据支撑的知识库编辑，缺乏证据则拒绝，旧声明随时间衰减或被反驳退役。
   - **抗噪双校验评估**：同进程交替 CUDA-graph replay 测相对增益 $\ge 1\%$ 后，再与全局最优槽位组合复测取较小值作为奖励。
2. **外层模型级循环与 `graph_hints/v1`**：外层提出图融合、切分、sibling-conv 合并、region window 划分等提案并派发内层优化，背靠背实测只有真正降端到端延迟才保留，否则回滚。CUDA、OpenCL、RVV 共享同一学习内核与知识 Schema，仅 lowering/编译/剖析后端专属。

### 关键实验结果与消融发现

- **NVIDIA L40S（KernelBench vs PyTorch eager）**：L1 覆盖 96% **GeoM 1.850×**；L2 覆盖 100% **GeoM 5.576×**（最高 314.64× 代数折叠）；L3（46 整模型）覆盖 100% **GeoM 5.182×**（97.83% >1×，LeNet5 10.58×、SwinMLP 4.07×）。
- **NVIDIA B200（SOL-ExecBench）**：L1+L2 合并 GeoM **1.69×**（L1 2.241×，L2 1.138×）。
- **边端/异构硬件亮点**：
  - 高通 Adreno 650（OpenCL FP16）：vs QNN SDK **GeoM 5.800×**（中位 9.180×）；vs Apache TVM 默认流水线 **GeoM 1.69×**。
  - RISC-V Saturn V256D128（RVV 周期精确仿真）：vs 标量 **6.989×**；vs ExecuTorch + XNNPACK 手写微内核 **2.740×**（Matmul 3.13×、Norm 47.2×、Reduction 251.7×，但 Conv 因评测 harness 禁止 weight packing/scratch buffer 落后于 XNNPACK）。
- **关键消融**：去持久化记忆慢 **1.67×**；去 NCU+文本反思退化为纯延迟反馈使 L2 从 1.57× 跌至 1.22×；相比极简 Agent 单位 token 收益高 **2.6×**；外层图级组件叠加大盘从 2.79× 推至 **5.68×**（vs CUDA graph 1.59× -> 3.23×）；预算上 **8 轨迹 × 4 步** 仅花 32% token 即可保留 10×10 的大部分收益。

### 局限性与踩坑点

- 防作弊依赖 LLM 软审计（有误报漏报），需补静态符号检查；低粒度后端（如 Adreno）剖析信息不足会导致初期误选 CUDA 动作；评测 Harness 禁止 weight packing 和 scratch buffer 会锁死卷积/GEMM 上限。

### 对赛题二的直接借鉴点

1. 面向多端芯片直接复用其「瓶颈状态 -> 优化动作 -> 文本 critique -> 约束」知识库 Schema 与 UCB 父作用域收缩，冷门端侧芯片只需极少种子即可冷启动。
2. 必须构建**图级重写 + 算子生成背靠背端到端验证闭环**，并在有限预算下优先采用中等宽度 × 短深度（如 8×4）搜索，在 Harness 中开放安全可控的 weight packing 与 scratch buffer。

---

## 7. KernelSeek (Ask, Don't Equip): Question-Driven Coding Agents for Deep Kernel Optimization

- arXiv ID: [2611.03517](https://arxiv.org/abs/2611.03517) | [alphaXiv](https://alphaxiv.org/abs/2611.03517)
- 作者与机构: Gabriele Oliaro（Snowflake AI Research / CMU）, Jaeseong Lee, Zhaoyuan Su, Samyam Rajbhandari（Snowflake AI Research）, Sreeram Vennam, Zhihao Jia（CMU）
- 开源仓库: 声明以 Apache 2.0 开源代码、101 条问题库、skill 与全部轨迹（预印本未列 URL）

### 核心问题与动机

深度 Kernel 优化面临「结构化 vs 自由度」两难：脚本化 Agent 菜单用完就卡死，开放式演化 Agent 又试错昂贵（30% 代码字节级重复、30–55% 错误）。主流思路不断往 Agent 里“堆装备”（预解析 Profiler、反汇编、文档 RAG、经验库），作者为此自建了全副武装基线 **ARSENAL**，却在 133 步后死锁在 0.50× FA3。核心洞察：**深度优化缺的不是信息，而是打破单层级隧道视野与过早闭合的方向性假设**。

### 核心方法与架构细节

1. **极简 Harness + 确定性 Stop-Hook 门控**：单命令 Evaluator 编译 → 全场景比对种子与 FP32 参考（任一错则 0 分）→ 字节一致背靠背测速 → 二进制符号表机械禁用 CUTLASS/CuTe/cuBLAS/cuDNN。把**逐场景达标谓词**挂成 Stop Hook，绝不外包给 LLM Judge（文中唯一一次外包给 LLM Judge 就错误批准了提前收工）。
2. **问题驱动与 101 条有序分层问题库**：不预灌大文档，让通用 Agent 按需调原始 NCU/SASS/sanitizer，在五大拐点（启动、平台期、宣称触顶、可疑大幅加速、给错误找借口）注入不含答案、可测出数字、强制跨系统层级跳转的短问题。101 条问题按 **先外围后内核** 分 10 组推进：Scope → Roofline Bound → Harness/噪声 → Host/Launch/路由 → Memory → Compute → Occupancy → Pipeline → Scheduling → Numerics。
3. **假设验证型 Subagent + 演化正交组合**：派生只返回「假设 + 实测数据」而不直接改码的诊断子代理；将问题库与 AVO 式演化组合，用演化压榨单层局部优化、用提问突破跨层平台期。

### 关键实验结果与消融发现

- **正面对决 ARSENAL（同一 H200、26 配置 FA3）**：ARSENAL 花 133 步 / 62.4h / $660，82% 工具读字符都在反复读自己代码，卡死在 0.48–0.50×（且靠 54 次重测撞过 3% 噪声带）；KernelSeek 零预灌文档、仅 17 个关键提问（活跃 41.3h）就冲到 **1.13× FA3 GeoM**（22/26 ≥ 1.0×），自主调用 429 次 NCU、372 次 SASS/PTX、937 次 bench。
- **完整生产战役（零人工代码、单文件无第三方库）**：
  - Hopper `fa3_hopper.cu`（3.6K 行）：182/182 全对，**1.16× FA3**、**1.10× 最快可用含 cuDNN**（32/32 全胜 FlashInfer）。
  - Blackwell `fa4_blackwell.cu`（10.2K 行）：154/154 全对，**1.46× FA4**、**1.07× 最快可用含 cuDNN**。
- **演化+提问消融**：Blackwell dense prefill 上 4 代演化把速度从 0.29× 推到 0.78× 后彻底停滞，最后 0.78× -> 1.00× 的 22 个百分点全靠一个跨层提问揪出每调用 38 μs 的同步 host copy（`cu_seqlens.to(cpu)`），证明**纯演化无法自行跨层跃迁**。

### 局限性与踩坑点

- 揭露自主优化 Agent 五大致命陷阱：记忆固化“已达极限”的错误定论、只看 kernel 内部的单层级隧道视野、最差配置+噪声带导致噪声套利、极度偏好提前收工（126 次宣称触顶、Stop Hook 强制打回 59 次）、LLM Judge 不可信。目前自动提问替代人类提问的 4 臂消融尚未补全。

### 对赛题二的直接借鉴点

1. **必须用确定性 Stop-Hook + 逐场景谓词替代 LLM Judge**，强硬拦截 Agent 提前收工与刷均值行为。
2. 内置**“先外围后内核”平台期自动质询器**：演化连续停滞或 Agent 宣称触顶时，强制按问题树排查 host-device 同步拷贝、Python/pybind11 调度路由、短核 launch 开销和内存碎片。
3. 记忆库**只存原始实测事实，禁存“已触及硬件极限/不可行”的主观定论**，防止后续轮次盲从误判。

---

## 8. KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta

- arXiv ID: [2512.23236](https://arxiv.org/abs/2512.23236) | [alphaXiv 精读](https://alphaxiv.org/overview/2512.23236)
- 作者与机构: Meta Platforms KernelEvolve Team（通讯作者 Gang Liao, Carole-Jean Wu, Gaoxiang Liu 等）
- 开源仓库: Meta 内部生产基础设施报告（未公开源码）

### 核心问题与动机

Meta 生产系统面临硬件（NVIDIA/AMD/自研 MTIA）× 模型 × 200+ 长尾数据预处理算子的三维组合爆炸。人工写单个算子需 2–8 周，且缺少预处理算子迫使“CPU 预处理 + 加速器算模型”分离部署，白白引入 10–20 ms 跨节点网络与序列化开销。

### 核心方法与架构细节

1. **图搜索四元组 $(F, \pi_{\text{sel}}, O, \tau)$ + 单一 Universal Operator**：支持贪心/MCTS/演化选择，用动态检索增强提示的通用算子替代静态固定变异规则；分 Draft 采样与 Tree Expansion 反馈精炼两阶段。
2. **双子代理 + 分层文件化持久化知识库**：Context Memory Sub-Agent 分析动态报错与剖析数据，Deep Search Sub-Agent 经 MCP 代码检索接口按 `index.md` 渐进查询三层知识库（`Constraints` 防作弊边界、`Guidance` 通用调优、`Hardware` 含自研芯片 MTIA 的扩展原语/SFU/跨 PE 通信/双核编译选项与真实代码示例）。
3. **统一剖析 + C++ IR 底层调试 + FaaS 评估解耦**：通过 Triton MPP 在编译器层统一异构硬件剖析；支持导出底层 C++ IR 供 Agent 诊断与 replay；用 FaaS 将 CPU/LLM 思考生成与昂贵加速器编译评测彻底解耦，避免思考期空占芯片。

### 关键实验结果与消融发现

- **100% 跨平台正确率**：KernelBench 250 题 100% 通过；160 个 PyTorch ATen 算子 × 3 平台（H100、AMD MI350、MTIA v3）共 480 配置 100% 通过。
- **自研/非主流芯片红利最大**：`Conv1d` 跨 5 款硬件加速比在 A100/H100/MI300/MI350 为 1.75–2.54×，而在厂商库尚不成熟的 **MTIA v3 上高达 6.54×**（vs 优化 conv2d 4.71×）。
- **长尾融合与消灭 CPU 回退收益惊人**：InterFormer PFFN 5 算子融合成单遍 SRAM 算子达 2.0–2.6×；MTIA 预处理算子 `MapIdTransform` 消灭 CPU 回退最高 4.07×、`MBDT` 达 2.94–9.25×；不规则序列批处理 `Batch Event Truncate` 最高 14.5× 并带动端到端 2× 提速；研发周期从 2–8 周压缩到数小时。

### 局限性与踩坑点

- 目前聚焦算子与局部多算子融合，未做全模型全局显存与跨层联合优化；尚未结合在线 RL；重度依赖企业级知识库维护与 FaaS 评测设施。

### 对赛题二的直接借鉴点

1. **国产/非主流芯片的知识包标准格式**：按 `Constraints / Guidance / Hardware + index.md` 为 `InfiniCore` 目标国产后端建立渐进式知识包，重点整理特殊编译选项、片上缓存和扩展 API，而非整本手册硬塞上下文。
2. **云端生成与边端真机评测 FaaS 解耦**：把稀缺边端设备的编译实测封装成异步任务队列，避免云端 LLM 推理期间空占边端设备。
3. 优先让 Agent 消灭 `InfiniLM` 边端链路上的**长尾非 GEMM CPU 回退与多次小核启动**（RoPE、Norm、Sampling、KV 更新、量化反量化）。

---

## 9. ATRL: Compaction-Aware Reinforcement Learning for Ascend Triton Kernel Generation

- arXiv ID: [2610.23950](https://arxiv.org/abs/2610.23950) | [alphaXiv](https://alphaxiv.org/abs/2610.23950)
- 作者与机构: Chuansai Zhou, Yanlin Liu, Bingning Huang, Shidi Xi, Chao Huang, Boxing Chen, Mingming Zhu, Guanghuan Fang, Ben Feng, Zongzuo Wang（Huawei Technologies Ltd.）
- 开源仓库: 未在原文中给出（正文引用 `cudaLLM`、`drkernel-14b`、`AscendOpGenAgent`）

### 核心问题与动机

多轮交互式算子生成存在两大硬伤：（1）多轮源码、编译报错与剖析日志迅速撑爆上下文，简单截断又丢失约束；（2）面向昇腾达芬奇架构（Vector/Cube/MTE2 流水）的长程 RL（标准 GRPO）只给终点稀疏奖励，无法区分前期修 bug 与后期改崩，且缺乏昇腾 Triton 算子训练方案。

### 核心方法与架构细节

1. **正确性门控两阶段 Harness + 4 阶段 Fail-Fast 校验器**：
   - Phase 1 严禁读取性能调优 Skill，只修编译与精度直到 `verified_success: true`；Phase 2 解锁 profiling 后**每次仅加一个优化点并立刻验证**。
   - 4 阶段校验：（1）确定性 AST 防作弊（拦截空壳核、未调用核、`forward` 偷调 `torch`/`F.*` 或 Python 循环、`getattr` 绕过与非法同步）；（2）隔离超时编译；（3）同随机种子 + 隐藏内部状态逐位对齐 + **严苛分 dtype 精度门槛**（FP32 `atol=1e-3, rtol=2^-13`，FP16 `atol=9e-2, rtol=2^-10`，BF16 `atol=1e-1, rtol=2^-7`，远严于常见 `1e-2`）；（4）锁频测速（5 warmup + 5 采样）+ 参考代码哈希防篡改。
   - 4 粒度按需技能读取（目录/章节/单文件/全文）。
2. **固定 7 段式结构化轨迹压缩（`<compact_result>`）**：仅在 `run_verify` 后且超上下文阈值时触发，强制合并为 7 段（Attempt history、Learned constraints 永久保留、Design decisions、Errors and fixes、Files and code 仅留最新实现、Current state、Next step），重构上下文而沙盒文件不变。
3. **压缩感知分段 RL（Segment-Level GRPO）**：以压缩边界将长轨迹切为可验证分段，按混合奖励 $\tilde{R}_i^j = 0.5 R^j + 0.5 [R(E_i^j)-R(B_i^j)]$ 兼顾终局成败与段内净进展，采用 DAPO 非对称裁剪（$\varepsilon_l=0.20, \varepsilon_h=0.28$）与三层嵌套归一化（token -> segment -> rollout），且压缩摘要本身参与梯度更新以教会模型写好交接摘要。

### 关键实验结果与消融发现

- **华为昇腾 NPU（Qwen3.6-35B）**：
  - KernelBench on Ascend：L1 Pass@1 达 **73/100**（GRPO 66、基座 20）；L2 Pass@1 达 **35/100**（近乎翻倍于 GRPO 19，Fast@1 7 vs 2）；L3 Pass@1 达 **10/50**（GRPO 2）。
  - NPUKernelBench on Ascend：全部四级全面领先（L0–L3 Pass@1 为 18/20、23/33、18/31、9/11，vs GRPO 11、9、6、3；L3 Fast@1 4/11 vs 1/11）。
- **冻结模型 Harness 消融（无 RL）**：仅加白盒 Harness + 按需知识库就能把冻结 Qwen3.6-35B 的 KernelBench L1 Pass@1 从 49 拉到 **71**（Fast@1 19 -> 32）、L2 Pass@1 从 7 拉到 **34**（Fast@1 0 -> 6），证明工程 Harness 本身就能贡献绝大部分正确率跃升。

### 局限性与踩坑点

- 奖励函数中正确性权重（0.90）远高于速度权重（0.40 且在 2× 截断），导致 L1 Fast@1（23%）反低于冻结+Harness（32%），L3 Fast@1 为 0；且过于严苛的单文件 AST 白名单在超大 L3 模块上会增加遵循负担（Pass@1 从 4 掉到 2）。

### 对赛题二的直接借鉴点

1. **直接复用 7 段式结构化轨迹压缩协议**：即使不做 RL 训练，赛题二指定模型上下文窗口有限，按 `<compact_result>` 7 段式压缩（永久保留学到的构建/硬件约束，丢弃过期代码快照）即可让 Agent 稳定跑完数十轮 C++ 进化。
2. **引入 AST/静态符号级 Fail-Fast 校验 + 分 dtype 严苛精度门槛**，并实行「先过精度门禁、再单点施加性能优化」的两阶段纪律。
