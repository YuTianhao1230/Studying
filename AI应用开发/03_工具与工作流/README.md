# 工具与工作流

本目录练习将文件读取等能力变成受控工具，并通过显式状态组织调用顺序、失败处理和恢复。

## 内容索引

| 入口 | 内容说明 |
| --- | --- |
| [工具契约与 MCP 接入](<工具契约与MCP接入.md>) | 工具参数、结果、资源范围、本地调用和协议适配。 |
| [工作流状态与失败恢复](<工作流状态与失败恢复.md>) | 节点职责、状态语义、终止条件、持久化与幂等恢复。 |
| [异步任务与请求状态机](<异步任务与请求状态机.md>) | 执行器、终态、取消竞态、总截止时间、重试与重启收敛。 |
| [Agent 循环与规划执行](<Agent循环与规划执行.md>) | 观察、动作、计划、预算、停止与真实完成证据。 |
| [人工介入与多 Agent 协作](<人工介入与多Agent协作.md>) | 持久化交接、并行分工、冲突合并、权限与成本。 |
| [工具执行与副作用一致性](<工具执行与副作用一致性.md>) | 稳定动作身份、未知结果、幂等、Outbox 与补偿。 |
| [浏览器自动化与 Computer Use](<浏览器自动化与ComputerUse.md>) | 语义与视觉定位、观察动作验证、坐标、接管与恢复。 |
| [Agent](<Agent.md>) | 决策、执行、观察、状态、终止与开发流程。 |
| [Agentic RL 智能体强化学习](<Agentic RL 智能体强化学习.md>) | 轨迹、奖励、环境反馈与多步行为优化。 |
| [Computer Use](<Computer_Use.md>) | 界面定位、动作反馈、状态变化与恢复边界。 |
| [Hermes](<Hermes.md>) | Agent 系统的记忆、工具、Skill 与运行结构。 |
| [Jev 与 System One 决策模型](<Jev与System_One决策模型.md>) | 类型化问题、概率决策、路由门控、校准与规则分工。 |
| [SubAgent 与 Multi-Agent](<SubAgent与Multi_Agent.md>) | 独立上下文、并行分工、共享状态与结果合并。 |
| [Tool Call 与 Function Calling](<Tool_Call与Function_Calling.md>) | 参数生成、真实执行、工具结果和协议适配。 |
| [Tool 与 MCP 链路、授权和治理](<Tool与MCP链路、授权和治理.md>) | 能力契约、身份、资源鉴权、错误和链路诊断。 |
| [Workflow](<Workflow.md>) | 固定流程、规划、分支、循环和编排模式。 |
| [Workflow 与 LangGraph 编排](<Workflow与LangGraph编排.md>) | State、节点、reducer、条件边、检查点与恢复。 |
