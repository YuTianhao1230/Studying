# 研究索引与方法比较

<a id="t-16fde46e2a"></a>
<a id="t-ccd91dbba5"></a>
<a id="t-069d6c0967"></a>


核验截至 2026-12-31，精选 23 篇。15 篇有正式会议或期刊发表依据，8 篇按预印本收录；False Success 的 Workshop 信息仅按作者声明记录。论文原文、作者版本与正式发表状态分别标注，不以目录名判断发表。本地最新版本包含 EvoMemBench v4（2026-12-29）、DejaVuBench（2026-12-07）和 CoworkerBench（2026-11-26）。

每篇仅保留一份精读 Markdown，配完整题名原文 PDF、精读 PDF、来源记录与真实附件。精读 PDF 附原文证据页；所有实验是作者报告，未本地复现。下表同时承担资料导航与方法比较，“不足”包含原文局限及本次阅读提出的待验证问题。

## 按当前缺口选择研究

| 当前问题 | 阅读路线 | 优先迁移的机制 |
| --- | --- | --- |
| 检索失败或缺少支持证据 | CompactDS → RAT → Interact-RAG → Q-RAG | 先检查资料与排名，再决定是否训练或多步探索 |
| 上下文膨胀、经验反复丢失 | AgentFold → ACE → MemoryAgentBench | 区分当前任务轨迹、长期经验与增量更新 |
| 长期记忆提升不稳定 | EvoMemBench → DejaVuBench | 同骨干、同协议比较；同时计成功、更新与总成本 |
| Agent 声称成功但任务未完成 | False Success → Agent Reliability → AgentIF | 独立验收、重复运行、硬约束与评价器校准 |
| 多角色共同改变环境 | τ²-bench → CoworkerBench | 共享状态、权限、承诺、交接与时间 |
| 代码交付或文档视觉证据难核验 | SWE-bench Goes Live / ViDoRe V3 | 固定环境、回归测试、页与区域证据 |
| 想通过 Skill 或自动修复改善系统 | SkillsBench → ADIAS | 成对对照、稳定问题身份与干预历史 |
| 产品收益只有演示没有价值证据 | Generative AI at Work | 真实结果、异质性、识别假设与完整人力成本 |

## 23 篇方法比较与文件入口

| 方法名称 | 发表期刊／会议（年份） | 创新性 | 不足 |
| --- | --- | --- | --- |
| [ReAct](<2023_ReAct/精读.md>) · [原文](<2023_ReAct/ReAct： Synergizing Reasoning and Acting in Language Models.pdf>) · [精读PDF](<2023_ReAct/精读.pdf>) | ICLR（2023） | 推理、动作、观察交替，组织工具交互 | 搜索失败与循环；可读推理不等于真实证据或权限保证 |
| [Self-RAG](<2024_SelfRAG/精读.md>) · [原文](<2024_SelfRAG/Self-RAG： Learning to Retrieve, Generate, and Critique through Self-Reflection.pdf>) · [精读PDF](<2024_SelfRAG/精读.pdf>) | ICLR（2024） | 特殊 token 学习按需检索、相关性和支持度；候选解码可控 | 有训练与解码成本；自评及错误来源仍需外部校准 |
| [RAGAS](<2024_RAGAS/精读.md>) · [原文](<2024_RAGAS/RAGAS： Automated Evaluation of Retrieval Augmented Generation.pdf>) · [精读PDF](<2024_RAGAS/精读.pdf>) | EACL System Demonstrations（2024） | 无参考答案的忠实、回答相关和上下文相关代理 | 评价器与粒度偏差；不能替代世界事实和任务成功 |
| [GraphRAG](<2024_GraphRAG/精读.md>) · [原文](<2024_GraphRAG/From Local to Global： A GraphRAG Approach to Query-Focused Summarization.pdf>) · [精读PDF](<2024_GraphRAG/精读.pdf>) | arXiv（2024；本地 v2 更新于 2025） | 实体关系图、层级社区摘要及全局回答 | 建图、更新、撤权成本；全局偏好不能外推为单点准确率 |
| [SWE-bench Goes Live](<2025_NeurIPS_SWEBenchLive/精读.md>) · [原文](<2025_NeurIPS_SWEBenchLive/SWE-bench Goes Live!.pdf>) · [精读PDF](<2025_NeurIPS_SWEBenchLive/精读.pdf>) | NeurIPS D&B（2025） | 动态问题与自动执行环境构建 | 环境可重建及测试真值依旧需要核验；不代表全部研发任务 |
| [AgentIF](<2025_NeurIPS_AgentIF/精读.md>) · [原文](<2025_NeurIPS_AgentIF/AGENTIF： Benchmarking Instruction Following of Large Language Models in Agentic Scenarios.pdf>) · [精读PDF](<2025_NeurIPS_AgentIF/精读.pdf>) | NeurIPS D&B（2025） | 长指令中的条件、工具和语义约束测量 | 语义评价偏差；约束合格不代表业务结果成功 |
| [τ²-bench](<2025_tau2bench/精读.md>) · [原文](<2025_tau2bench/τ²-Bench： Evaluating Conversational Agents in a Dual-Control Environment.pdf>) · [精读PDF](<2025_tau2bench/精读.pdf>) | arXiv（2025；本地 v2 更新于 2026） | Agent 与用户共享状态的双控制、可组合任务 | 模拟用户误差和受控领域；真实协作仍需目标场景验证 |
| [CompactDS](<2026_ICLR_CompactDS/精读.md>) · [原文](<2026_ICLR_CompactDS/Frustratingly Simple Retrieval Improves Challenging, Reasoning-Intensive Benchmarks.pdf>) · [精读PDF](<2026_ICLR_CompactDS/精读.pdf>) | ICLR（2026） | 多源高质量语料及内存召回、磁盘精排 | 资源量大；广域推理收益不能直接外推为小知识库收益 |
| [Interact-RAG](<2026_ICLR_InteractRAG/精读.md>) · [原文](<2026_ICLR_InteractRAG/Interact-RAG： Reason and Interact with the Corpus, Beyond Black-Box Retrieval.pdf>) · [精读PDF](<2026_ICLR_InteractRAG/精读.pdf>) | ICLR Poster（2026） | 暴露检索过程中的细粒度动作，包含训练与无训练流程 | 工具预算、轨迹和语料依赖；多动作不必然提高稳定性 |
| [Q-RAG](<2026_ICLR_QRAG/精读.md>) · [原文](<2026_ICLR_QRAG/Q-RAG： Long Context Multi-Step Retrieval via Value-Based Embedder Training.pdf>) · [精读PDF](<2026_ICLR_QRAG/精读.pdf>) | ICLR Oral（2026） | 用价值函数训练双编码器进行多步检索 | 依赖支持事实监督与环境；不是零训练的生成模型插件 |
| [MemoryAgentBench](<2026_ICLR_MemoryAgentBench/精读.md>) · [原文](<2026_ICLR_MemoryAgentBench/Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions.pdf>) · [精读PDF](<2026_ICLR_MemoryAgentBench/精读.pdf>) | ICLR Poster（2026） | 增量输入，拆分四项记忆能力 | 受控顺序和新旧规则；回答遗忘不等于物理删除 |
| [ViDoRe V3](<2026_ACL_ViDoReV3/精读.md>) · [原文](<2026_ACL_ViDoReV3/ViDoRe V3： A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios.pdf>) · [精读PDF](<2026_ACL_ViDoReV3/精读.pdf>) | ACL Long Papers（2026） | 真实多模态文档的页、答案、区域三层评测 | 区域与评审存在误差，含私有保留集；部分语言覆盖有限 |
| [RAT](<2026_EMNLP_RAT/精读.md>) · [原文](<2026_EMNLP_RAT/The RAT： A Unified Bayesian Model for RAG Evaluation.pdf>) · [精读PDF](<2026_EMNLP_RAT/精读.pdf>) | EMNLP Main（2026） | 联合建模检索、拒答与正确行为，分析标注预算 | 真值、模型假设和校准依赖；无法消除源资料错误 |
| [Agent Reliability](<2026_arXiv_AgentReliability/精读.md>) · [原文](<2026_arXiv_AgentReliability/Towards a Science of AI Agent Reliability.pdf>) · [精读PDF](<2026_arXiv_AgentReliability/精读.pdf>) | ICML（2026；主精读为 arXiv v3） | 四维十二项指标与重复、扰动实验，修订早期结果一致性公式 | 任务和尾部事件覆盖有限；经验一致性仍需与成功率同看 |
| [False Success](<2026_arXiv_FalseSuccess/精读.md>) · [原文](<2026_arXiv_FalseSuccess/From Confident Closing to Silent Failure： Characterizing False Success in LLM Agents.pdf>) · [精读PDF](<2026_arXiv_FalseSuccess/精读.pdf>) | arXiv／FAGEN Workshop 作者声明（2026） | 跨环境分析误报完成，比较轻量检测与 LLM 评审 | 显式声明过滤、标签和领域迁移边界；筛查不能作最终验收 |
| [EvoMemBench](<2026_arXiv_EvoMemBench/精读.md>) · [原文](<2026_arXiv_EvoMemBench/EvoMemBench： Benchmarking Agent Memory from a Self-Evolving Perspective.pdf>) · [精读PDF](<2026_arXiv_EvoMemBench/精读.pdf>) | arXiv（2026；本地 v4） | 四类记忆演化协议，同骨干比较多种记忆方法 | 重构数据、预算和任务匹配影响收益；没有统一最优架构 |
| [CoworkerBench](<2026_arXiv_CoworkerBench/精读.md>) · [原文](<2026_arXiv_CoworkerBench/CoworkerBench： Evaluating AI Agents as Coworkers in a Living Organization.pdf>) · [精读PDF](<2026_arXiv_CoworkerBench/精读.pdf>) | arXiv（2026） | 动态组织、角色权限和运行健康检查，结合人工验证 | 模拟同事与时钟；作废和未评分规则需随成功率报告 |
| [DejaVuBench](<2026_arXiv_DejaVuBench/精读.md>) · [原文](<2026_arXiv_DejaVuBench/DejaVuBench： Do Agents Learn from Experience over Ultra-Long Horizons？.pdf>) · [精读PDF](<2026_arXiv_DejaVuBench/精读.pdf>) | arXiv（2026） | 超长任务流、政策更新、跨任务和跨尝试记忆 | 少量种子与统一 harness；省 token 不等于稳定成功 |
| [ACE](<2026_ACE/精读.md>) · [原文](<2026_ACE/Agentic Context Engineering： Evolving Contexts for Self-Improving Language Models.pdf>) · [精读PDF](<2026_ACE/精读.pdf>) | ICLR Poster（2026；本地 arXiv v3） | Generator/Reflector/Curator，按 ID 增量维护 playbook，减少整体重写造成的知识丢失 | 反馈质量与更新污染；需验证旧任务回归、例外保留与失效策略 |
| [AgentFold](<2026_ICLR_AgentFold/精读.md>) · [原文](<2026_ICLR_AgentFold/AgentFold： Long-Horizon Web Agents with Proactive Context Folding.pdf>) · [精读PDF](<2026_ICLR_AgentFold/精读.pdf>) | ICLR（2026；正式论文集） | 多尺度工作摘要、主动折叠动作与经过筛选轨迹的 SFT | 训练与推理协议共同变化；须保留原证据并验证信息损失 |
| [ADIAS](<2026_ADIAS/精读.md>) · [原文](<2026_ADIAS/ADIAS： Automated Design of Interactive Agentic Systems.pdf>) · [精读PDF](<2026_ADIAS/精读.pdf>) | arXiv（2026-10-17 v2；预印本） | 持续维护问题身份、证据和修复历史，问题指导父候选与聚焦修订 | 问题关联与因果归因可能出错；固定任务子集结果需目标域验证 |
| [SkillsBench](<2026_SkillsBench/精读.md>) · [原文](<2026_SkillsBench/SkillsBench： Benchmarking How Well Agent Skills Work Across Diverse Tasks.pdf>) · [精读PDF](<2026_SkillsBench/精读.pdf>) | arXiv（2026-06-14 v4；预印本） | 87 题、8 域、18 配置的匹配 Skill 评测，分析模块规模与异质性 | 筛选任务与公开 verifier 有边界；需评估真实分布、权限和完整成本 |
| [Generative AI at Work](<2025_QJE_AIAtWork/精读.md>) · [原文](<2025_QJE_AIAtWork/Generative AI at Work.pdf>) · [精读PDF](<2025_QJE_AIAtWork/精读.pdf>) | QJE（2025，140(2):889–942；本地作者 v2） | 真实客服分批采用 AI，观察生产率、学习与不同熟练度的收益 | 辅助客服情境和识别假设；不能外推全自动 Agent 或所有行业 |

## 六个可检验的新设计方向

1. 用可委托任务集合描述产品边界：同时满足任务质量、授权、恢复和净价值，再讨论范围扩大。
2. 把知识维护当成持续交付：原证据、派生索引、有效期和删除闭包一起版本化。
3. 分别保存执行账本与经验账本：未知交易结果不能被经验摘要改写为成功。
4. 从候选分数转向持续问题状态：每个修复关联证据、干预和回归，减少重复诊断。
5. 让评价器成为被检验的组件：记录版本、误判、样本覆盖和失效，避免用自动分数自证正确。
6. 用完整成功任务成本组织预算：计入等待、复核、重试、索引维护和错误恢复，再比较方案。

这些是综合论文与工程材料提出的设计假设。它们分别进入八个核心章节，并附适用条件；没有在本仓库开展对应实验，不作为已证实的 SOTA 方法宣称。

## 官方技术文章的具体贡献

| 文章与日期 | 可直接迁移的思想 | 证据边界 |
| --- | --- | --- |
| [Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)，2025-09-29 | 上下文选择、压缩、外部笔记与按需取回 | 官方工程经验，需要目标任务对照 |
| [Writing effective tools](https://www.anthropic.com/engineering/writing-tools-for-agents)，2025-09-11 | 工具描述、响应设计、命名与评测迭代 | 不能代替真实工具鉴权和业务验收 |
| [Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)，2025-11-24 | 按需发现、程序化工具调用、示例与上下文开销 | 产品与 API 随版本变化，固定配置后验证 |
| [Harness design for long-running apps](https://www.anthropic.com/engineering/harness-design-long-running-apps)，2026-03-24 | 拆分任务、持久状态、浏览器验证与跨轮接续 | 文中 6h/$200 与 20min/$9 不是等预算单因素实验 |

## 附件、来源与复现边界

CompactDS、Interact-RAG、Q-RAG 的独立作者补充 ZIP 和 ViDoRe V3 的独立检查清单继续保留。23 篇原文内附录按原始页序摘录，可能含分界页参考文献；它们属于原文，不冒充独立附件。新增五篇未取得独立作者附件，核对范围与实际代码/模型入口写入各自来源记录。

原文文件名使用完整题名，冒号和问号使用全角便于保存。来源记录包含固定版本、页数、大小、SHA-256 和下载/发表入口。复算表格、实现机制小实验、在论文环境中重跑结果是不同层级；整理 PDF 与精读不等于完成复现。论文最佳结果只在对应数据、模型、harness 与预算下成立。
