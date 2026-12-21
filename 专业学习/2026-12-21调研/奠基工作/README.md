# 奠基工作：多模态模型训练高引用与基础文献

本目录包含刚整理的20篇训练基础工作，与“SOTA工作”部分的31篇近两年论文一起阅读。原文合计462页，保留295个图表/案例完整原页；中文梳理PDF合计40页正文，另附295页矢量原文。每篇梳理包含解决的问题、架构与训练目标、数据配方、创新和实验依据、遗留问题及后续训练建议。

## 总报告与清单

- [总报告PDF](高引用与奠基文献调研.pdf)
- [总报告Markdown](高引用与奠基文献调研.md)
- [逐篇文件/来源/哈希清单](论文资料清单.json)
- [资料验收记录](资料验收记录.json)
- [返回全部51篇总目录](../README.md)
- [查看SOTA工作](../SOTA工作/README.md)

## 引用与版本边界

7篇取得2026-12-21查询的Crossref登记计数，13篇留空。“—”表示当前未取得严格匹配计数，不是0。Crossref覆盖不等于Google Scholar、Semantic Scholar或OpenAlex总引用数，不能据此给所有20篇排完整影响力名次。方法选择同时依据训练范式的重要性，奠基意义属于有原文依据的阅读判断。

所有原文为作者公开完整PDF；初稿年份与正式会刊年份分别说明。CoCa已按原文页眉确认TMLR 2022；MiniGPT-4已找到ICLR 2024官方出版入口；Qwen-VL和DALL-E 2不推定正式会刊。实验数字是论文报告，未独立复现。

## 逐篇目录

| 论文 | 会刊/状态 | 原文 | 中文梳理 | 图表原页 | Crossref计数 |
|---|---|---|---|---|---|
| 01 ViLBERT | NeurIPS 2019 | [PDF：11页](01_ViLBERT/原文.pdf) | [MD](01_ViLBERT/内容梳理.md)／[PDF](01_ViLBERT/内容梳理.pdf) | [PDF：6页](01_ViLBERT/图表原页.pdf) | — |
| 02 LXMERT | EMNLP-IJCNLP 2019 | [PDF：14页](02_LXMERT/原文.pdf) | [MD](02_LXMERT/内容梳理.md)／[PDF](02_LXMERT/内容梳理.pdf) | [PDF：8页](02_LXMERT/图表原页.pdf) | 1,645 |
| 03 UNITER | ECCV 2020 | [PDF：26页](03_UNITER/原文.pdf) | [MD](03_UNITER/内容梳理.md)／[PDF](03_UNITER/内容梳理.pdf) | [PDF：14页](03_UNITER/图表原页.pdf) | 1,409 |
| 04 CLIP | ICML 2021 | [PDF：48页](04_CLIP/原文.pdf) | [MD](04_CLIP/内容梳理.md)／[PDF](04_CLIP/内容梳理.pdf) | [PDF：31页](04_CLIP/图表原页.pdf) | — |
| 05 ALIGN | ICML 2021 | [PDF：14页](05_ALIGN/原文.pdf) | [MD](05_ALIGN/内容梳理.md)／[PDF](05_ALIGN/内容梳理.pdf) | [PDF：9页](05_ALIGN/图表原页.pdf) | — |
| 06 ViLT | ICML 2021 | [PDF：12页](06_ViLT/原文.pdf) | [MD](06_ViLT/内容梳理.md)／[PDF](06_ViLT/内容梳理.pdf) | [PDF：7页](06_ViLT/图表原页.pdf) | — |
| 07 ALBEF | NeurIPS 2021 | [PDF：16页](07_ALBEF/原文.pdf) | [MD](07_ALBEF/内容梳理.md)／[PDF](07_ALBEF/内容梳理.pdf) | [PDF：9页](07_ALBEF/图表原页.pdf) | — |
| 08 BLIP | ICML 2022 | [PDF：12页](08_BLIP/原文.pdf) | [MD](08_BLIP/内容梳理.md)／[PDF](08_BLIP/内容梳理.pdf) | [PDF：9页](08_BLIP/图表原页.pdf) | — |
| 09 CoCa | TMLR 2022 | [PDF：19页](09_CoCa/原文.pdf) | [MD](09_CoCa/内容梳理.md)／[PDF](09_CoCa/内容梳理.pdf) | [PDF：11页](09_CoCa/图表原页.pdf) | — |
| 10 Flamingo | NeurIPS 2022 | [PDF：54页](10_Flamingo/原文.pdf) | [MD](10_Flamingo/内容梳理.md)／[PDF](10_Flamingo/内容梳理.pdf) | [PDF：27页](10_Flamingo/图表原页.pdf) | 1,788 |
| 11 BLIP-2 | ICML 2023 | [PDF：13页](11_BLIP-2/原文.pdf) | [MD](11_BLIP-2/内容梳理.md)／[PDF](11_BLIP-2/内容梳理.pdf) | [PDF：9页](11_BLIP-2/图表原页.pdf) | — |
| 12 LLaVA | NeurIPS 2023 | [PDF：25页](12_LLaVA/原文.pdf) | [MD](12_LLaVA/内容梳理.md)／[PDF](12_LLaVA/内容梳理.pdf) | [PDF：18页](12_LLaVA/图表原页.pdf) | 3,127 |
| 13 InstructBLIP | NeurIPS 2023 | [PDF：17页](13_InstructBLIP/原文.pdf) | [MD](13_InstructBLIP/内容梳理.md)／[PDF](13_InstructBLIP/内容梳理.pdf) | [PDF：12页](13_InstructBLIP/图表原页.pdf) | 838 |
| 14 MiniGPT-4 | ICLR 2024（初稿2023） | [PDF：15页](14_MiniGPT-4/原文.pdf) | [MD](14_MiniGPT-4/内容梳理.md)／[PDF](14_MiniGPT-4/内容梳理.pdf) | [PDF：7页](14_MiniGPT-4/图表原页.pdf) | — |
| 15 Qwen-VL | arXiv 2023（未确认正式会刊） | [PDF：24页](15_Qwen-VL/原文.pdf) | [MD](15_Qwen-VL/内容梳理.md)／[PDF](15_Qwen-VL/内容梳理.pdf) | [PDF：13页](15_Qwen-VL/图表原页.pdf) | — |
| 16 InternVL | CVPR 2024（初稿2023） | [PDF：25页](16_InternVL/原文.pdf) | [MD](16_InternVL/内容梳理.md)／[PDF](16_InternVL/内容梳理.pdf) | [PDF：17页](16_InternVL/图表原页.pdf) | 1,009 |
| 17 DDPM | NeurIPS 2020 | [PDF：25页](17_DDPM/原文.pdf) | [MD](17_DDPM/内容梳理.md)／[PDF](17_DDPM/内容梳理.pdf) | [PDF：18页](17_DDPM/图表原页.pdf) | — |
| 18 DALL-E | ICML 2021 | [PDF：20页](18_DALL-E/原文.pdf) | [MD](18_DALL-E/内容梳理.md)／[PDF](18_DALL-E/内容梳理.pdf) | [PDF：14页](18_DALL-E/图表原页.pdf) | — |
| 19 LDM | CVPR 2022（初稿2021） | [PDF：45页](19_LDM/原文.pdf) | [MD](19_LDM/内容梳理.md)／[PDF](19_LDM/内容梳理.pdf) | [PDF：36页](19_LDM/图表原页.pdf) | 19,473 |
| 20 DALL-E_2 | arXiv 2022 | [PDF：27页](20_DALL-E_2/原文.pdf) | [MD](20_DALL-E_2/内容梳理.md)／[PDF](20_DALL-E_2/内容梳理.pdf) | [PDF：20页](20_DALL-E_2/图表原页.pdf) | — |

## 推荐阅读路线

训练主线：CLIP → ALBEF → BLIP → BLIP-2 → LLaVA → InstructBLIP → Qwen-VL。

局部证据/UI：UNITER／ViLT → Qwen-VL → MiniGPT-4／DALL-E 2，再对照SOTA工作中的SWIM、LFPC、CLOC、TIPSv2等。

视频：Flamingo → InstructBLIP／Qwen-VL的采帧协议，再对照SOTA工作中的Video-R1、TempR1、PeRL与MiniCPM-V 4.5。

生成与统一：DDPM → LDM，与DALL-E／DALL-E 2交叉阅读，再对照SOTA工作中的Show-o2、MMaDA、Harmon等。

图表保留完整原页，避免裁掉图注、表头和实验条件。原文图表目录中的PNG便于直接浏览；图表原页.pdf与内容梳理.pdf附录保留矢量内容。页码按本地PDF从1开始的页序，未必等于出版页脚。
