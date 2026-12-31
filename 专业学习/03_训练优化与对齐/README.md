# 训练优化与对齐

本目录回答“模型参数如何被训练、更新并稳定收敛”。内容覆盖训练路线、训练工程、后训练对齐、参数体系和训练稳定性，按训练阶段、训练系统、优化目标和故障排查组织。

本目录只维护优化器、超参数、并行训练、稳定性和通用后训练方法；模型结构见[大模型](<../02_大模型/README.md>)，数据与评测见[评测实验与数据质量](<../04_评测实验与数据质量/README.md>)，推理部署见[推理部署与系统](<../05_推理部署与系统/README.md>)，个人项目事实见[实习工作整理](<../09_实习工作整理/README.md>)。

## 内容索引

| 入口 | 内容说明 |
| --- | --- |
| [模型训练路线](<模型训练学习手册_预训练到后训练.md>) | 总入口，按任务定义、底座、数据、SFT、偏好、RLVR、评测和部署串联完整训练流程。 |
| [超参数微调](<超参数微调/README.md>) | 学习率、batch、warmup、optimizer、weight decay、gradient clipping、PEFT、Adapter 和 LoRA 参数。 |
| [训练框架与并行](<训练框架与并行/README.md>) | DeepSpeed、ZeRO、FSDP、Megatron-LM、verl、JAX/XLA、混合精度与通信排查。 |
| [训练稳定性](<训练稳定性/README.md>) | Loss 异常、收敛排查、梯度爆炸和梯度消失等训练故障。 |
| [后训练与对齐](<后训练与对齐/README.md>) | SFT、RFT、STaR、RLHF、DPO、PPO、GRPO、DAPO、Dr. GRPO、GSPO、RLVR与蒸馏。 |
