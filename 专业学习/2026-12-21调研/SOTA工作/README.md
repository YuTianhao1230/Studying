# SOTA工作：2025—2026多模态模型训练论文调研

阅读目标：从近两年视觉语言模型训练工作中发现可验证的新研究问题，重点关注视觉证据利用、后训练、视频时序、蒸馏与样本选择、理解生成统一。

- [返回两部分总目录](../README.md)
- [查看奠基工作](../奠基工作/README.md)

## 总调研报告

- [总调研 PDF](2025-2026多模态训练A会刊调研.pdf)
- [总调研 Markdown](2025-2026多模态训练A会刊调研.md)
- [逐篇文件、来源与校验清单](论文资料清单.json)
- [文件验收记录](资料验收记录.json)

本目录包含 31 个独立论文文件夹，原文合计 547 页；保存 14 份原始补充材料，并提取 297 个正文图表／原文案例页、50 个补充材料图表页。正文原文件完整保存，不因图表筛选减少内容。

每篇包含原文 PDF、中文内容梳理 Markdown/PDF、图表原页 PDF、原文页面图片和来源记录。梳理重点为解决的问题、方法与训练目标、创新点、实验依据、遗留问题及面向后续训练研究的建议。图表页以原文完整页面保留，避免遗漏图注和实验条件；图表页 PDF 保留原有矢量内容。

## 发表状态与阅读边界

按总调研原先的核验口径，01—26 为正式会刊条目；27—30 为前沿候选；31 为 CVPR Findings。年末候选的作者声明与官方录用复核是不同证据，不把预印本自动计作正式 A 会刊主会。期刊下载如采用作者公开版本，会在该篇的来源记录和笔记中明确标注。

论文 PDF 页码按阅读器从 1 开始的页序标注，不一定等于页脚出版页码。实验数字为论文报告，未独立复现。“选题分析”是阅读后的判断，不能写成作者已经证实的缺陷；本文不保证所提研究方向原创。

## 逐篇目录

| 编号／论文 | 会刊或状态 | 原文 | 中文梳理 | 图表原页 |
|---|---|---|---|---|
| 01 CLOC | ICML 2025 | [PDF](01_CLOC/原文.pdf) | [Markdown](01_CLOC/内容梳理.md)／[PDF](01_CLOC/内容梳理.pdf) | [PDF：7页](01_CLOC/图表原页.pdf) |
| 02 TIPSv2 | CVPR 2026 | [PDF](02_TIPSv2/原文.pdf) | [Markdown](02_TIPSv2/内容梳理.md)／[PDF](02_TIPSv2/内容梳理.pdf) | [PDF：8页](02_TIPSv2/图表原页.pdf) |
| 03 OpenVision_2 | CVPR 2026 | [PDF](03_OpenVision_2/原文.pdf) | [Markdown](03_OpenVision_2/内容梳理.md)／[PDF](03_OpenVision_2/内容梳理.pdf) | [PDF：7页](03_OpenVision_2/图表原页.pdf) |
| 04 SWIM | CVPR 2026 | [PDF](04_SWIM/原文.pdf) | [Markdown](04_SWIM/内容梳理.md)／[PDF](04_SWIM/内容梳理.pdf) | [PDF：8页](04_SWIM/图表原页.pdf) |
| 05 LFPC | CVPR 2026 | [PDF](05_LFPC/原文.pdf) | [Markdown](05_LFPC/内容梳理.md)／[PDF](05_LFPC/内容梳理.pdf) | [PDF：7页](05_LFPC/图表原页.pdf) |
| 06 SenseSearch | CVPR 2026 | [PDF](06_SenseSearch/原文.pdf) | [Markdown](06_SenseSearch/内容梳理.md)／[PDF](06_SenseSearch/内容梳理.pdf) | [PDF：5页](06_SenseSearch/图表原页.pdf) |
| 07 Hallucination-as-Cue | CVPR 2026 | [PDF](07_Hallucination-as-Cue/原文.pdf) | [Markdown](07_Hallucination-as-Cue/内容梳理.md)／[PDF](07_Hallucination-as-Cue/内容梳理.pdf) | [PDF：6页](07_Hallucination-as-Cue/图表原页.pdf) |
| 08 Reason-RFT | NeurIPS 2025 | [PDF](08_Reason-RFT/原文.pdf) | [Markdown](08_Reason-RFT/内容梳理.md)／[PDF](08_Reason-RFT/内容梳理.pdf) | [PDF：31页](08_Reason-RFT/图表原页.pdf) |
| 09 Video-R1 | NeurIPS 2025 | [PDF](09_Video-R1/原文.pdf) | [Markdown](09_Video-R1/内容梳理.md)／[PDF](09_Video-R1/内容梳理.pdf) | [PDF：9页](09_Video-R1/图表原页.pdf) |
| 10 PeRL | NeurIPS 2025 | [PDF](10_PeRL/原文.pdf) | [Markdown](10_PeRL/内容梳理.md)／[PDF](10_PeRL/内容梳理.pdf) | [PDF：10页](10_PeRL/图表原页.pdf) |
| 11 TempR1 | CVPR 2026 | [PDF](11_TempR1/原文.pdf) | [Markdown](11_TempR1/内容梳理.md)／[PDF](11_TempR1/内容梳理.pdf) | [PDF：6页](11_TempR1/图表原页.pdf) |
| 12 VOLD | CVPR 2026 | [PDF](12_VOLD/原文.pdf) | [Markdown](12_VOLD/内容梳理.md)／[PDF](12_VOLD/内容梳理.pdf) | [PDF：5页](12_VOLD/图表原页.pdf) |
| 13 GTR-Turbo | CVPR 2026 | [PDF](13_GTR-Turbo/原文.pdf) | [Markdown](13_GTR-Turbo/内容梳理.md)／[PDF](13_GTR-Turbo/内容梳理.pdf) | [PDF：6页](13_GTR-Turbo/图表原页.pdf) |
| 14 Beta-KD | CVPR 2026 | [PDF](14_Beta-KD/原文.pdf) | [Markdown](14_Beta-KD/内容梳理.md)／[PDF](14_Beta-KD/内容梳理.pdf) | [PDF：6页](14_Beta-KD/图表原页.pdf) |
| 15 DC-SFT | CVPR 2026 | [PDF](15_DC-SFT/原文.pdf) | [Markdown](15_DC-SFT/内容梳理.md)／[PDF](15_DC-SFT/内容梳理.pdf) | [PDF：6页](15_DC-SFT/图表原页.pdf) |
| 16 ARDS | NeurIPS 2025 | [PDF](16_ARDS/原文.pdf) | [Markdown](16_ARDS/内容梳理.md)／[PDF](16_ARDS/内容梳理.pdf) | [PDF：17页](16_ARDS/图表原页.pdf) |
| 17 SPIDER | ICML 2025 | [PDF](17_SPIDER/原文.pdf) | [Markdown](17_SPIDER/内容梳理.md)／[PDF](17_SPIDER/内容梳理.pdf) | [PDF：6页](17_SPIDER/图表原页.pdf) |
| 18 AMSS | TPAMI 2025 | [PDF](18_AMSS/原文.pdf) | [Markdown](18_AMSS/内容梳理.md)／[PDF](18_AMSS/内容梳理.pdf) | [PDF：7页](18_AMSS/图表原页.pdf) |
| 19 PEFT-MetaR | IJCV 2026 | [PDF](19_PEFT-MetaR/原文.pdf) | [Markdown](19_PEFT-MetaR/内容梳理.md)／[PDF](19_PEFT-MetaR/内容梳理.pdf) | [PDF：8页](19_PEFT-MetaR/图表原页.pdf) |
| 20 MiniCPM-V_4.5 | CVPR 2026 | [PDF](20_MiniCPM-V_4.5/原文.pdf) | [Markdown](20_MiniCPM-V_4.5/内容梳理.md)／[PDF](20_MiniCPM-V_4.5/内容梳理.pdf) | [PDF：4页](20_MiniCPM-V_4.5/图表原页.pdf) |
| 21 Cornstarch | ICML 2026 | [PDF](21_Cornstarch/原文.pdf) | [Markdown](21_Cornstarch/内容梳理.md)／[PDF](21_Cornstarch/内容梳理.pdf) | [PDF：8页](21_Cornstarch/图表原页.pdf) |
| 22 MUSE-VL | ICCV 2025 | [PDF](22_MUSE-VL/原文.pdf) | [Markdown](22_MUSE-VL/内容梳理.md)／[PDF](22_MUSE-VL/内容梳理.pdf) | [PDF：7页](22_MUSE-VL/图表原页.pdf) |
| 23 Harmon | ICCV 2025 | [PDF](23_Harmon/原文.pdf) | [Markdown](23_Harmon/内容梳理.md)／[PDF](23_Harmon/内容梳理.pdf) | [PDF：7页](23_Harmon/图表原页.pdf) |
| 24 Show-o2 | NeurIPS 2025 | [PDF](24_Show-o2/原文.pdf) | [Markdown](24_Show-o2/内容梳理.md)／[PDF](24_Show-o2/内容梳理.pdf) | [PDF：10页](24_Show-o2/图表原页.pdf) |
| 25 MMaDA | NeurIPS 2025 | [PDF](25_MMaDA/原文.pdf) | [Markdown](25_MMaDA/内容梳理.md)／[PDF](25_MMaDA/内容梳理.pdf) | [PDF：21页](25_MMaDA/图表原页.pdf) |
| 26 Bifrost-1 | NeurIPS 2025 | [PDF](26_Bifrost-1/原文.pdf) | [Markdown](26_Bifrost-1/内容梳理.md)／[PDF](26_Bifrost-1/内容梳理.pdf) | [PDF：10页](26_Bifrost-1/图表原页.pdf) |
| 27 Scaling_Laws | arXiv；作者声明 NeurIPS 2026 spotlight，官方未复核 | [PDF](27_Scaling_Laws/原文.pdf) | [Markdown](27_Scaling_Laws/内容梳理.md)／[PDF](27_Scaling_Laws/内容梳理.pdf) | [PDF：14页](27_Scaling_Laws/图表原页.pdf) |
| 28 PORTAL | arXiv；作者声明 NeurIPS 2026 camera-ready，官方未复核 | [PDF](28_PORTAL/原文.pdf) | [Markdown](28_PORTAL/内容梳理.md)／[PDF](28_PORTAL/内容梳理.pdf) | [PDF：15页](28_PORTAL/图表原页.pdf) |
| 29 DISCOVER | arXiv；作者声明 NeurIPS 2026，官方未复核 | [PDF](29_DISCOVER/原文.pdf) | [Markdown](29_DISCOVER/内容梳理.md)／[PDF](29_DISCOVER/内容梳理.pdf) | [PDF：12页](29_DISCOVER/图表原页.pdf) |
| 30 BlinkOPD | arXiv；未核验 A 会刊录用 | [PDF](30_BlinkOPD/原文.pdf) | [Markdown](30_BlinkOPD/内容梳理.md)／[PDF](30_BlinkOPD/内容梳理.pdf) | [PDF：17页](30_BlinkOPD/图表原页.pdf) |
| 31 Beyond_Accuracy | CVPR Findings 2026 | [PDF](31_Beyond_Accuracy/原文.pdf) | [Markdown](31_Beyond_Accuracy/内容梳理.md)／[PDF](31_Beyond_Accuracy/内容梳理.pdf) | [PDF：7页](31_Beyond_Accuracy/图表原页.pdf) |

## 推荐精读路线

细粒度视觉证据与 UI 场景：SWIM → LFPC → Hallucination-as-Cue → BlinkOPD。重点检验目标对象、属性、文字、关系是否真正被使用，以及错误前缀如何影响视觉事实。

视频与关键帧：Video-R1 → TempR1 → PeRL → MiniCPM-V 4.5。重点检验时序奖励、最早状态变化、跨帧对象一致性和视觉压缩是否保留短事件。

训练数据与蒸馏：DC-SFT → ARDS → DISCOVER → VOLD → GTR-Turbo → Beta-KD。重点检验学习难度、视觉必要性、技能覆盖及教师可靠性，并计入全部额外打分成本。

预训练与统一模型：CLOC → TIPSv2 → OpenVision 2 → MUSE-VL／Harmon／Show-o2／MMaDA／Bifrost-1。重点比较表征、训练目标与任务冲突，而非直接比较不同设置的榜单总分。

上面的路线是针对阅读目标的建议。论文方法、结果和局限的证据以各文件夹的原文页码为准。
