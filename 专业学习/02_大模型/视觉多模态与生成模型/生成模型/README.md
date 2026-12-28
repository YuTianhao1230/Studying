# 生成模型

本目录整理图像生成、扩散与连续流方法，分别理解表示空间、网络结构、训练目标和采样过程。

## 内容索引

| 文件 | 内容说明 |
| --- | --- |
| [UNet.md](<UNet.md>) | UNet 的编码器-解码器结构、跳连和视觉生成任务中的作用。 |
| [DDPM 去噪扩散概率模型.md](<DDPM 去噪扩散概率模型.md>) | 累计加噪系数、噪声预测、反向分布和采样成本。 |
| [Latent Diffusion Models.md](<Latent Diffusion Models.md>) | 在 latent space 中做扩散建模的思路和效率优势。 |
| [DiT 扩散Transformer.md](<DiT 扩散Transformer.md>) | latent patch、adaLN-Zero、原始模型配置及计算缩放。 |
| [Flow Matching 流匹配.md](<Flow Matching 流匹配.md>) | 条件速度回归、边缘速度、概率路径与ODE采样。 |
| [Rectified Flow 整流流.md](<Rectified Flow 整流流.md>) | 端点耦合、直线插值、Reflow和少步生成边界。 |
