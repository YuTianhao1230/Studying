# Agent 基础概念

本目录专门搭建 Agent 的通用知识框架。每张卡片都回答定义、组成、运行机制、设计边界、常见失败和面试应对；业务场景的操作步骤、实现原则映射和生产排障统一放在 [实战落地](<../实战落地/README.md>)。

## 内容索引

| 卡片 | 核心内容 |
| --- | --- |
| [Agent](<Agent.md>) | Agent 的定义、组成、Agent Loop、从 0 到 1 的开发流程和系统概念地图。 |
| [Workflow](<Workflow.md>) | Workflow 与 Agent 的边界、Prompt Chaining、Routing、Parallelization、Planning、ReAct 和质量回路。 |
| [Tool Call 与 Function Calling](<Tool_Call与Function_Calling.md>) | 工具调用机制、Schema、MCP 的基础关系、Tools/Resources/Prompts 和 Code Execution。 |
| [Context Engineering](<Context_Engineering.md>) | 上下文组织、信息筛选、渐进加载，以及短期、工作、长期、情节和语义记忆。 |
| [Skill](<Skill.md>) | Skill 的定位、触发路由、目录结构、渐进式加载、评测、发布和维护。 |
| [SubAgent 与 Multi-Agent](<SubAgent与Multi_Agent.md>) | Orchestrator-Workers、Specialist Agents、Debate/Voting、分工、协作和冲突控制。 |
| [Guardrails 与 Human-in-the-Loop](<Guardrails与Human_in_the_Loop.md>) | 输入输出校验、权限、预算、人工确认、敏感信息保护和高风险动作控制。 |
| [Computer Use](<Computer_Use.md>) | GUI 感知与操作、grounding、状态验证、浏览器自动化和人工确认。 |
| [Agent Eval、Trajectory 与 Harness](<Agent_Eval.md>) | Agent 评测维度、执行轨迹、可观测性、评测脚手架、回归和 bad case 诊断。 |
| [Self-Refine 自反馈迭代修正](<Self-Refine 自反馈迭代修正.md>) | 冻结模型的生成、反馈与修订循环，停止条件、成本和输出退化。 |
| [Reflexion 语言反思与情节记忆](<Reflexion 语言反思与情节记忆.md>) | Actor、Evaluator、自反思、跨尝试记忆，以及与参数强化学习的区别。 |
| [DGM 达尔文哥德尔机](<DGM 达尔文哥德尔机.md>) | Agent 程序自修改、档案演化、父代与后继、独立评估和递归边界。 |
| [Hyperagents 自修改元智能体](<Hyperagents 自修改元智能体.md>) | 任务与元 Agent 联合自修改、DGM-H、元机制复用、迁移验证与固定外层边界。 |
| [Agentic RL 智能体强化学习](<Agentic RL 智能体强化学习.md>) | 用环境反馈和轨迹级 reward 优化 Agent 的规划、工具调用、状态更新与任务完成能力。 |
| [Jev 与 System One 决策模型](<Jev与System_One决策模型.md>) | `state + typed questions` 的结构化决策模型、三种原语、Agent 路由与风险门控、校准和能力边界。 |
| [Agentic RAG](<Agentic_RAG.md>) | 检索规划、多轮检索、查询改写、证据验证、结果融合和噪声控制。 |
| [Hermes](<Hermes.md>) | 任务调度、消息分发、模型服务编排、Agent 编排、重试、幂等和扩缩容。 |
| [生产级 Agent 案例](<生产级Agent案例.md>) | Code Agent、Search/Deep Research Agent、数据分析 Agent、GUI Agent 和生产架构。 |
