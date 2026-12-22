# Codex Astra63 对 v2-mvp-5rounds-checkpoint 的二次红队审查

## 结论先行

审查对象是提交 `f2ecd415175631501186f0de31abaa3f79e7a70d`，标签为 `v2-mvp-5rounds-checkpoint`。我直接读取了以下当前文件。

- `experiment.json`
- `mvp/*.py`
- `runs/ledger.jsonl`
- `runs/scorecard.md`
- `runs/round_01..05/prompt.txt`
- `runs/round_01..05/proposal.json`
- `runs/round_01..05/kaggle_out/eval_result.json`
- `reports/midterm_report_draft.md`

`python3 mvp/replay.py` 可以通过五条账目的 SHA256 链完整性检查。这证明归档文件没有被账本哈希链检测到篡改，不能证明优化想法是 Agent 自主发现的，也不能证明性能结论已经达到统计学意义。

**v2 已经是一个真实可运行的补丁生成与验收流水线，但还不是“自我封闭、自主诞生优化想法”的进化 Agent。** 当前最优 R5 是一个真实、正确、可复现的候选，主测量 TPOT 提升 `+3.04%`，独立复测后的保守值只有 `+2.63%`，所以按自己冻结的 `3.0%` 门槛判为 `STOP` 是正确的。它不能在报告中被写成 WIN，也不能被写成已经达到稳定的 3% 加速。

自主性方面，当前五轮属于以下更准确的分类。

> **外部指定热点、外部选择文件、外部注入修复路线，Agent 负责生成 SEARCH/REPLACE 补丁，确定性脚本负责构建和验收。**

这有竞赛价值，但和完全自主的根因发现仍有明显距离。若评委看到当前 `prompt.txt`，很可能只给“受控代码生成与工程闭环”的部分自主性分数，不会接受“Agent 自主发现算子融合、图捕获或显存优化”的表述。

## 一、v2 的自主性审计风险

### 1. `--files` 让 Agent 没有真正检索仓库

`mvp/run_round.py` 将 `--files` 定义为必填参数，并把这些文件继续传给 `propose_patch.py`。`propose_patch.py` 通过 `fetch_pinned_source_file()` 从 GitHub raw URL 拉取指定文件，把完整文件片段塞进 Prompt。Agent 实际拿到的是控制器挑选的源码切片。

当前仓库也没有被提交的完整 InfiniLM/InfiniCore 源码树。`.src_cache/` 被 `.gitignore` 忽略，只存了约 31 个手工挑选文件。Codex 虽然以 `read-only` 运行，但在当前工作目录里没有可供它自主搜索的 334 个以上 C++ 文件和完整算子树。

因此 R1 至 R5 中的“代码定位”不是 Agent 从仓库检索出来的结果，而是控制器先做了定位，再把结果交给 Agent。

### 2. `prompt.txt` 逐轮包含人工级别的方向剧透

以下内容直接出现在已归档 Prompt 中。

| 轮次 | 外部注入内容 | 审计含义 |
|---|---|---|
| R1 | 指定 `python/infinilm/infer_engine.py`、`basic_llm_processor.py`、`_core/tensor.py` | Agent 只在三个 Python 文件中搜索 |
| R2 | 明确指出 `InferEngine.forward()` 不是主耗时，给出 `6536` launches、`93.8 ms` CPU、`1608` 个 CopyKernel，并要求检查 `static_attn.cpp` | 根因和目标目录由外部先决定 |
| R3 | 明确写出 `seq_len == 1`、`q_rope`、`out` 的形状、每层每步两次 copy、`CanMake` 方案，以及禁止调用 `active_implementation_indices` | 已经接近实现说明，不是开放式发现 |
| R4 | 直接给出 `is_contiguous()`、零拷贝 canonical view、`ActiveDeviceScope`、`submit()`、`allocateMemory()` 和 `rank_worker.cpp` 的具体改法 | Agent 主要执行一份技术设计 |
| R5 | 直接要求合并四个“verified wins”，列出 12 个文件、无锁快路径、dtype 缓存、输入 offset 缓存和预期机制 | 是外部编排的 patch synthesis，不是自主搜索 |

R2 的 Prompt 还明确写入了“只允许使用 `CanMake`”，R3、R4、R5 则把下一轮的根因和解决方向逐项写好。尤其 R4 和 R5，评委看到后会合理判断，重要优化思想来自控制器或人工研究者，而不是 Agent 自主从 profiler 反查得到。

### 3. 中期报告的表述过度

`reports/midterm_report_draft.md` 使用了以下高风险表述。

- “5 轮真实自主演化闭环”
- “由 `gpt-6.2-sol` 完全自主生成补丁”
- “全部过程人工零手写优化代码”
- “从失败中定位真实热路径”
- “由浅入深的跨层协同演化”

“没有人工直接手写最终补丁”可以由当前材料部分支持。“完全自主生成”“从失败中定位”不能由当前材料支持，因为 R2 至 R5 的失败解释和下一步具体路线已经由外部 Prompt 注入。

中期报告必须改成下面这种可审计表述。

> 五轮实验验证了一个受控 Agent 补丁生成、编译、正确性验收、性能测量和哈希链留痕闭环。R1 至 R5 使用了控制器提供的源码文件列表和 profiler 指引，因此本阶段证明的是“外部证据引导下的 Agent 优化执行能力”，尚未证明 Agent 在完整源码树中自主发现热点和提出优化方向的能力。

还应在报告中加入一张“外部引导披露表”，列出每轮的 `--files`、`--focus-hint` 或等价 Prompt 内容、控制器生成的 profiler 摘要，以及 Agent 自己新增的假设。不能把外部提示隐藏在“真实测量数据”名下。

### 4. 12 月 25 日前的补跑证据

不要删除现有五轮。它们可以保留为“受控闭环证据”。中期前至少补跑一轮真正的盲检索实验，最好补跑两轮。

- 删除 `--files` 和 `--focus-hint` 两个输入路径。
- 给 Agent 一个固定 SHA 的只读完整源码树或受控源码查询工具。
- 初始输入只包括实验契约、原始 profile 事实、预算和安全规则。
- 要求 Agent 先输出检索计划、证据引用、候选根因和预计可测指标，再允许提出补丁。
- 账本记录每一次 `rg`、符号查询、文件读取、工具输出、模型消息和停止原因。
- 报告中单独标注该轮为 `closed_autonomous_probe`。如果它没有找到有效补丁，也必须如实报告。

只有这种补跑，才可以在中期报告中说“开始验证自闭环自主发现”。五轮旧结果不能被重新包装成这一结论。

## 二、为什么五轮全部停在 STOP

### 1. 五轮裁决本身是正确的

实际结果如下。

| 轮次 | 结果 | 保守 TTFT | 保守 TPOT | 主要原因 |
|---|---|---:|---:|---|
| R1 | STOP | `-2.06%` | `-0.93%` | 目标是 Python 元数据，但主耗时在 C++ |
| R2 | REJECT | 无 | 无 | 编译成功后导入失败，缺失 `active_implementation_indices` 符号 |
| R3 | STOP | `+1.18%` | `+1.05%` | 消除一部分 CopyKernel，但仍低于门槛 |
| R4 | STOP | `-0.54%` | `+2.18%` | TPOT 接近但 TTFT 回退，仍低于保守门槛 |
| R5 | STOP | `+0.67%` | `+2.63%` | 主测量过线，独立复测未过线 |

R5 的 `+3.04%` 是主评测数值，不是稳健成绩。当前契约要求 `+3.0%`，保守值 `+2.63%`，所以 STOP 没有问题。降低门槛来把 R5 改成 WIN 会损害审计可信度。

### 2. CopyKernel 已经接近它能贡献的上限

R5 把 CopyKernel 从 `1608` 降到 `816`，下降约 `49.3%`，CUDA 总启动从 `6536` 降到 `5744`。但保守 TPOT 只提高 `2.63%`。这不是矛盾，而是说明 CopyKernel 不是完整的时间预算。

R5 之前的 profiler 显示主耗时还包括大量 `gemv2T`、`magma_sgemmEx`、Softmax 和剩余的 `AddKernel`。在每 token 约 `6.8 ms` 的 TPOT 中，移除约 `2.7 ms` 的 16-token CopyKernel 总时间，理论上也只能贡献大约 `0.17 ms/token`，对应约 `2.5%`。当前结果与这个数量级一致。

所以五轮停止的首要原因是搜索目标确实吃到了可见的低风险收益，但剩余瓶颈已转移到 GEMV、BF16/MAGMA 路径、Softmax、小 kernel 发射和 CPU 调度。继续围绕 CopyKernel 做细小清理，很难自然跨过 3%。

### 3. T4 代理硬件限制了可见收益

报告记录了 T4 SM 7.5 上缺少部分 SM80+ FlashAttention 能力，并出现 `magma_sgemmEx_kernel<float, __nv_bfloat16,...>`。这意味着当前代理不是一个能直接展示现代 fused attention 或高效 BF16 Tensor Core 路径的设备。

不能把以下推断写成事实。

- T4 上没启用的 FlashAttention 一定在边端存在。
- T4 上的 MAGMA/BF16 回退一定是组委会设备的瓶颈。
- T4 上剩余的 5744 次启动一定能在边端通过图捕获消除。

T4 结果只能说明当前 CUDA 代理上的一组可复现收益。它无法证明边端会有 10% 至 25% 的收益。

### 4. C++ 编译成本直接限制了搜索深度

R2 至 R5 的 C++ 构建时间约为 `747.93 s`、`757.80 s`、`762.55 s`、`747.93 s`，约 12 至 13 分钟。R5 一次包含 12 个唯一文件、31 个 SEARCH/REPLACE 操作。这个补丁规模已经从“一个受控假设”膨胀成全栈合并，搜索次数却被编译成本压缩到很少几轮。

更严重的是，R2 暴露出“编译成功不等于可加载”。`active_implementation_indices` 在链接和 xmake 阶段通过，却在 Python 导入时出现 undefined symbol。每次 C++ 候选至少需要经过符号导出检查、动态加载检查和最小 smoke test，不能只看 build rc。

### 5. win_bar 与评测方法都有问题，但不是把 STOP 改成 WIN 的理由

当前 `win_bar` 是一个明确的工程门槛，保守 TPOT 3% 是合理的防噪声规则。问题在于测量协议还不够对称。

- baseline 在同一会话中测一次，候选测主评测一次，再做 5 次候选独立复测。没有独立的 baseline 重跑。
- `compute_before_after_and_verdict()` 对候选取主评测和独立复测的较差值，却没有对 baseline 做相同的重测。这个“保守”不是成对统计协议。
- 结果按三个常规用例的中位数简单平均，没有报告跨进程分布、置信区间或每用例的稳定性阈值。
- warmup 只有 2 次。T4 的频率、缓存和后台噪声可能让 0.5% 至 2% 的差异漂移。
- `profile_once.py` 在末尾只调用一次 `torch.cuda.mem_get_info()`，然后把它写成 `gpu_reserved_peak_mb`。这不是峰值显存。它是测量结束时的设备已用显存快照，不能支撑“峰值显存没有增长”的结论。
- 正确性 oracle 是固定基线输出序列。当前 token 序列覆盖很窄，缺少随机 prompt、不同 batch、更多非对齐 shape、长上下文和边端特有路径。

因此，当前五轮 STOP 的结论应是“候选未达到预先声明的稳健门槛”，而不是“评测过严导致真实胜利被错判”。先修正成对测量，再决定门槛是否需要校准。

## 三、对 v3 升级方案的严苛审查

### 1. 直接删掉提示和文件列表是必要条件，不是完整方案

删除 `--focus-hint` 和 `--files` 会消除当前最明显的外部剧透，但如果把一个模型直接扔进完整的 334 个 C++ 文件和 InfiniOps 树，它大概率会出现以下行为。

- 先读大量头文件和重复实现，无法建立热点和调用路径的对应关系。
- 看到 `CopyKernel`、`FlashAttn`、`KV` 等关键词后反复在相似文件间跳转。
- 生成没有对应 profiler 证据的融合或图捕获假设。
- 在 API 和模板错误之间反复编译，浪费 12 分钟一次的候选预算。
- 把编译器错误当成性能反馈，最后得到一堆无法归因的失败。

所以“让 Agent 自己用 rg”本身不是自主性设计。它只是把人工文件选择换成无预算的盲搜。

### 2. 真正自主但可控的最小脚手架

v3 应提供中性的研究工具，而不是向模型透露答案。

#### `mvp/repo_query.py`

只允许以下查询类型，并记录每次调用。

- `list_files`。返回固定 SHA 下的文件清单和大小。
- `find_text`。封装 `rg`，限制查询次数、输出行数和总字节数。
- `read_ranges`。只读取指定文件的行区间，禁止一次返回整个仓库。
- `find_symbols`。从编译数据库、ctags 或 clang AST 返回定义和引用。
- `map_profile_event`。把 profiler 的 kernel 名、调用栈和事件计数映射到源码位置。映射规则由工具自动产生，不由人工指定热点文件。
- `inspect_build_capability`。读取编译器、CUDA 架构、已导出符号和后端能力清单。

工具不得执行任意 shell、写源码、联网下载、改变环境或调用编译器。每次查询写入 `runs/round_xx/tool_trace.jsonl`，包含参数、返回码、输出哈希和截断原因。

#### `mvp/evo_loop.py`

控制器只给模型以下事实。

- 固定实验契约和安全边界。
- 原始 profile 事件、调用栈、计时和资源快照。
- 剩余时间、编译次数和磁盘预算。
- 上轮结构化失败结果。

第一轮必须先输出 `research_plan.json`，字段包含查询目标、查询命令、预计证据、候选根因、反证条件和预计影响指标。控制器执行只读查询后再把结果返回模型。模型只有在证据闭合时才能输出 `proposal.json`。

每轮最多允许 20 次查询、200000 字节返回、5 分钟探索时间、1 个主补丁和 1 个编译尝试。编译失败后只允许一次由错误日志驱动的修正，不得无限循环。

#### `runs/agent_memory.jsonl` 与渲染的 `runs/agent_memory.md`

Markdown 不是证据账本。模型可编辑的研究笔记应落到追加式 JSONL，带前一条哈希、episode、查询输入输出哈希、模型消息哈希和控制器签名。`agent_memory.md` 只是从 JSONL 生成的阅读视图，不是自主性的来源。

笔记只能保存假设、证据、被证伪的路径和可复现的 API 事实，不能保存整份源码，也不能自动修改安全规则或实验契约。

### 3. 如何让 Agent 自己产生融合、图捕获或显存优化想法

不要在初始 Prompt 中写“检查融合、图捕获、KV 压缩”。这仍然是剧透。应要求模型从自动采集的事实中进行分类。

- 观察到大量同形状小 kernel 和高 CPU launch 时间时，模型可以提出“发射合并或图捕获”假设。
- 观察到相邻算子反复读写同一中间张量时，模型可以提出“融合或就地复用”假设。
- 观察到 allocator、KV block 和峰值内存增长时，模型可以提出“池化或布局复用”假设。
- 观察到 GEMV/MAGMA 占据 GPU 时间时，模型应先承认 Python 清理没有杠杆，再检索对应算子实现和后端能力。

系统只需提供事实和查询能力。模型必须提交“证据到假设”的链条，并由 profile 反证。这样既保留自主性，又避免漫无目的搜索。

## 四、硬件与工程约束

### 1. 本地磁盘已经不适合承载 v3

当前机器实际可用空间约为 390 MB，已经低于用户估计的 600 MB。它只有 2 vCPU 和约 1.9 GB 内存。不要在这台机器上克隆完整源树、安装新工具链、保存全量 profiler 或做 C++ 编译。

v3 的控制机应只保留以下小文件。

- `experiment.json`
- 当前 round 的 prompt、研究计划、工具摘要和 proposal
- 账本、哈希和压缩日志
- 源码树的 SHA、文件索引和按需读取缓存

完整源码和构建缓存应放在已授权的 ECS 或 Kaggle Dataset。若 ECS 目前关机，应先启动它，再把源码缓存放在 `/root/<project>-shared/` 下按 SHA 分目录。不要把凭据写进源码或日志。

### 2. 只读源码探索区的设计

固定提交的源树需要一个不可写目录，例如 `/kaggle/input/infinilm-source/<infinilm_sha>/`。Agent 只能通过 `repo_query.py` 读取它。候选补丁在另一个临时副本应用，并由 `build_candidate.py` 重新计算树哈希。

控制机不应把 334 个文件复制到本地。可采用以下两种方式之一。

- 在 ECS 上维护 `git clone --filter=blob:none` 的完整对象缓存，控制机只获取索引和按需文件片段。
- 把固定源树打成带 SHA 的 Kaggle Dataset，Agent 研究工具直接在 Kaggle 侧读取，控制机只接收查询结果摘要和哈希。

源树、模型和 `INFINI_ROOT` 必须分开版本化。不能用 `INFINI_ROOT` bundle 代替源码证明。

### 3. 增量编译缓存不能只打包 `.xmake`

`.xmake` 目录和对象文件只有在以下字段全部一致时才可复用。

- InfiniLM 与子模块 SHA
- 编译器、nvcc、CUDA、驱动版本
- `CMAKE_CUDA_ARCHITECTURES` 或 xmake 架构参数
- CXX11 ABI、编译模式、编译选项和 include 路径
- `INFINI_ROOT` 内容哈希
- 候选源码树哈希

建议使用带签名 manifest 的 `ccache` 或对象缓存 Dataset。缓存键不匹配就拒绝复用。每个 Dataset 只保留固定基线和最近少量缓存版本，超过配额自动清理。不要让每一轮 Kaggle kernel 都从网络重新拉取源代码和依赖。

对 v3 更有效的做法是一次 Kaggle kernel 内批量测试多个候选。每个候选从同一个只读基线复制到独立目录，复用已经编译好的不变对象，单独运行正确性和性能。不能让候选 A 的进程状态、模型缓存或 accepted patch 影响候选 B。

### 4. 轨迹落盘必须轻量化

不要把完整源码和全量 shell 输出重复写入 `agent_memory.md`。每轮保留以下内容即可。

- 原始 prompt 和模型输出的压缩文件及 SHA
- 查询参数、输出摘要和输出 SHA
- proposal、diff、构建 manifest、eval JSON
- 失败日志最后若干 KB，以及完整日志的远端对象地址或哈希

本地只保留一个上限明确的压缩包。超过上限立即截断并记录，而不是继续撑爆磁盘。

## 五、追求真实 10% 提速时的搜索边界

先明确一个坏消息。当前 T4 证据只能支持约 2.6% 的保守 TPOT 改善，不能支持“自然会达到 10%”。要追求 10%，必须找到主时间预算中的大块，而不是继续清理已经下降一半的 CopyKernel。

### 1. T4 代理期的分层编辑面

#### Tier 0

允许编辑 `python/infinilm/` 中经过 profile 证明的调度和边界代码。目标是减少重复 Python/C++ 转换、请求调度和小对象创建。不得改变模型配置和测试协议。

#### Tier 1

在 profile 证明存在对应收益后，允许编辑以下 InfiniLM 运行时目录。

- `csrc/runtime/`
- `csrc/execution/`
- `csrc/engine/`
- `csrc/cache/`
- `csrc/layers/attention/backends/`
- `csrc/layers/normalization/`
- `csrc/layers/mlp/`
- `csrc/layers/linear/`

每个候选必须只解决一个可度量机制。比如减少同形状小 kernel 的启动、复用已验证的 workspace 或合并同一数据流中的算子。不能把多个未经验证的模块一次性合并成 R5 这种 31 处大补丁。

#### Tier 2

只有在 T4 或正式边端设备明确显示 InfiniOps 后端 kernel 是主要瓶颈时，才允许新建隔离的 Agent 生成 kernel 目录，例如 `csrc/agent_generated/`，并由人工维护的稳定接口注册。Agent 不能直接改整个后端目录。

#### Tier 3

只有目标边端 SDK、编译器和真实设备已确认后，才开放局部 `InfiniOps` 后端源文件和 tiling。T4 代理上的结果不能自动授权国产后端修改。

### 2. 永久红线

以下内容必须保持只读或由确定性脚本掌管。

- `experiment.json`
- `mvp/` 评测脚本和门禁
- 测试、参考 oracle、基准输入和评分脚本
- 模型权重、模型配置、tokenizer 和采样契约
- dtype、精度、量化、TF32、FP8、INT8、INT4 和自动降精度开关
- `third_party/` 的整体替换、外部依赖、xmake/CMake 构建规则和动态库加载
- 网络下载、`system()`、任意 shell、`dlopen`、修改环境变量绕过评测
- 通过跳过计算、缓存跨请求结果、特殊处理测试 shape 或改变输出长度获取加速

如果需要新增 CUDA/C++ kernel，必须通过固定入口、显式 dtype 和 shape 断言、同精度数值校验、编译符号检查、隐藏 shape 测试和边端独立复测。Agent 不得直接修改评测底线来换取 10%。

## 六、12 月 25 日前的最小 v3 改造清单

下面这份清单刻意砍掉研究性组件，只保留能够在三天内给出真假证据的部分。

### 1. 修改 `mvp/propose_patch.py`

- 删除 `--files` 和 `--focus-hint` 参数。
- 不再从 GitHub raw URL 拉取人工选定文件。
- 新增 `--source-root`，要求固定 SHA 的只读源树。
- Prompt 初始只放实验契约、原始 profile JSON、预算和安全规则。
- 模型必须先输出 `research_plan`，再通过只读查询工具取证，最后输出 proposal。
- 记录完整工具调用序列和每个读取文件的 SHA。

### 2. 新增 `mvp/repo_query.py`

只实现 `list_files`、`find_text`、`read_ranges`、`find_symbols`、`map_profile_event` 和 `inspect_build_capability`。所有命令限时、限输出、只读、无网络，并将调用写入 `tool_trace.jsonl`。

### 3. 新增 `mvp/evo_loop.py`

- 固定一个 round 的总时限、查询次数、输出字节数和编译次数。
- 不替 Agent 选择目标文件。
- 在 proposal 前强制检查“至少一个 profiler 事件、一个源码位置、一个反证条件和一个预期指标”。
- 每轮只允许一个主补丁。
- 编译失败最多允许一次修正。
- STOP、REJECT 和超时都写入账本，不自动扩大权限。

### 4. 修改 `mvp/build_candidate.py`

- 在应用补丁前计算只读源树 SHA。
- 拒绝任何非白名单文件和任何新增依赖。
- 进行 `py_compile`、动态库导入、`nm -D` 符号检查和最小 smoke test。
- 给 C++ 构建设置硬超时，记录完整编译 manifest 和缓存命中情况。
- 对 csrc 候选检查实际 diff 的唯一文件数和行数。首轮限制为不超过 2 个唯一文件、80 个新增或删除行。

### 5. 修改 `mvp/profile_once.py`

- 将 `gpu_reserved_peak_mb` 改名为真实含义。若要报告峰值，必须在每个 step 采样或接入 NVML/InfiniRT allocator 计数器。
- 固定并保存设备时钟、驱动、CUDA、编译器和环境变量。
- 增加多种 batch、seq_len 和随机 prompt 的隐藏正确性集。
- 保留 TTFT、TPOT、p95、E2E 和 launch 计数，并把每次样本写出，而不是只写中位数。

### 6. 修改 `mvp/check_candidate.py` 与 `mvp/common.py`

- baseline 和 candidate 使用完全相同数量的独立进程重跑。
- 至少做三组 baseline、三组 candidate，每组固定 warmup 和 timed repeats。
- 用成对样本报告中位数差、p95 差、最差场景和 bootstrap 区间。
- 继续保留 3% TPOT 门槛。没有稳定区间时只能 `STOP`，不能用一次主测量升级为 WIN。
- 正确性除了 token 序列，还要覆盖不同 shape、不同 prompt、dtype 和关键 logits 误差。

### 7. 修改 `mvp/record_run.py` 与 `mvp/replay.py`

新增字段 `autonomy_mode`、`controller_inputs`、`tool_trace_sha256`、`source_tree_sha256`、`research_plan_sha256`、`manual_intervention`、`budget_used` 和 `cache_manifest_sha256`。重放工具必须区分以下两种结果。

- `integrity_verified`，只表示文件和哈希链一致。
- `experiment_replayed`，表示重新构建、重新正确性验证和重新性能测量成功。

当前五轮只能标为 `guided_patch_synthesis`，不能标为 `closed_autonomous_search`。

### 8. 修改 `reports/midterm_report_draft.md`

在 12 月 25 日版本中必须完成以下修正。

- 把“完全自主生成补丁”改为“控制器提供源码切片和 profiler 指引下的 Agent 补丁生成”。
- 明确 R2 至 R5 的外部焦点和文件列表。
- 把 R3、R4 的“verified wins”改为“correct but below win bar 的候选收益”。
- 把 R5 写成主测量 `+3.04%`、保守独立复测 `+2.63%`，结论为 `STOP`。
- 删除“无需重构架构，仅需 1 天即可平滑切换”和“预计 10%–25%”等没有实机证据的承诺。
- 增加盲检索补跑结果。如果补跑失败，明确写成自主发现能力尚未证明。

## 最终裁决

v2 的确定性门禁、补丁哈希、失败留痕和 T4 端到端候选测量值得保留。`R2` 的 undefined symbol 也证明了隔离评测确实抓住了一个真实工程错误。`R3` 至 `R5` 证明了 Agent 可以在外部指定的技术路线下写出可编译、保持 token 正确性并带来约 2.6% 保守 TPOT 改善的补丁。

它们没有证明 Agent 能从完整 InfiniLM 源码中自主发现优化方向。当前中期报告若按“完全自主进化”提交，最大的风险不是性能分数，而是自主性叙述被评委抓住后整体可信度下降。

**v3 的正确方向不是把完整源码一次性塞给模型，而是删除人工焦点输入，提供有预算、有审计、只读的源码查询工具，让 Agent 先提出检索计划和可证伪假设，再允许一次受限补丁。**

在 2026 年 12 月 25 日之前，优先完成一轮真实盲检索和评测协议对称化。不要先做 `agent_memory.md` 的漂亮展示、FaaS、复杂知识库或大规模底层开放。若盲检索仍不能在有限预算内找到可验证热点，就应诚实地把项目定位为“受控优化执行器”，而不是继续扩大自主性宣传。

本报告只写入 `docs/codex_astra63_review_v2.md`，没有修改其他已有文件。
