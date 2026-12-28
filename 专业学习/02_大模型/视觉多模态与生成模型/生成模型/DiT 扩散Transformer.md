# DiT 扩散Transformer

## 知识点解析

### 定义与设计轴

DiT（Diffusion Transformer，扩散Transformer）用 Transformer 替代扩散模型常见的 U-Net 去噪骨干。原始工作 Scalable Diffusion Models with Transformers 是 ICCV 2023 论文，研究的是类别条件的潜在空间图像扩散模型。

DiT 主要回答“用什么网络预测去噪信息”，[DDPM](<DDPM 去噪扩散概率模型.md>) 与 [Flow Matching](<Flow Matching 流匹配.md>) 回答“用什么路径与训练目标建模生成”。Transformer 骨干可以服务不同目标，原始 DiT 不能直接等同于所有后续文本图像或视频生成模型。

### 输入输出与 token 数

图像经预训练自编码器得到潜变量 $z_0\in\mathbb R^{B\times C\times H_z\times W_z}$，加噪后 $z_t$ 是网络输入。将潜变量按 $p\times p$ patch 切分，每个 patch 展平为 $p^2C$ 维，再投影到隐藏维度 $h$：

$$
N=(H_z/p)(W_z/p),\qquad X\in\mathbb R^{B\times N\times h}.
$$

假定空间尺寸可被 $p$ 整除。原论文使用二维位置编码，另将时间步与类别嵌入作为条件。最终线性层把 token 投影回空间 patch，再 unpatchify 重排成噪声与方差相关预测。

例：输入图像256×256，空间压缩倍数8，则潜变量空间32×32；若 $C=4,p=2$，得到256个 token，每个原始 patch 为16维。DiT-XL/2 的“/2”是潜变量 patch 边长，不是图像下采样倍数或模型层数。

### adaLN-Zero 条件注入

adaLN（Adaptive Layer Normalization，自适应层归一化）通过条件 $c$ 生成缩放和偏移：

$$
\operatorname{adaLN}(x,c)=(1+\gamma(c))\operatorname{LN}(x)+\beta(c).
$$

原始 adaLN-Zero 还为注意力和前馈残差支路预测门控 $g(c)$，结构可概括为：

$$
x'=x+g_{attn}(c)\odot\operatorname{Attention}(\operatorname{adaLN}_{attn}(x,c)),
$$

$$
x''=x'+g_{mlp}(c)\odot\operatorname{MLP}(\operatorname{adaLN}_{mlp}(x',c)).
$$

条件包含时间与类别嵌入。调制与门控相关输出采用零初始化，使残差块初始接近恒等映射，帮助稳定训练；它不是把注意力或整个模型永久置零。上述是机制表达，具体张量广播和投影以实现为准。

原论文还比较了把条件作为 token、交叉注意力和普通 adaLN 等方案。adaLN 对所有空间 token 施加由条件得到的同一组逐维调制，机制不同于每个位置单独检索文本 token 的交叉注意力。

### 原论文架构配置

| 模型规模 | Transformer层数 | 隐藏维度 | 注意力头数 |
| --- | --- | --- | --- |
| DiT-S | 12 | 384 | 6 |
| DiT-B | 12 | 768 | 12 |
| DiT-L | 24 | 1024 | 16 |
| DiT-XL | 28 | 1152 | 16 |

表中配置来自原论文表1。patch 大小是另外一条变化轴，不能仅凭 S/B/L/XL 推断 token 数。原论文 decoder 每个 token 输出 $p^2\times2C$ 个值，对应噪声和对角协方差相关预测，而不是直接输出 RGB 图像。

### 训练与生成流程

```text
训练：图像 -> 冻结自编码器编码 -> 随机时间步加噪
      -> latent patch embedding + 位置与条件
      -> DiT blocks -> 噪声/方差预测 -> 扩散损失

生成：随机latent -> 多次DiT预测与采样器更新
      -> 最终latent -> 自编码器解码 -> 图像
```

原始 DiT 采用扩散噪声预测及学习方差的相关训练设定。采样器、噪声调度、CFG（Classifier-Free Guidance，无分类器引导）和自编码器都影响生成；网络结构没有单独决定采样步数。

### 缩放规律与复杂度

单层稠密 Transformer 的计算包含投影与前馈的 $O(Nh^2)$，以及注意力的 $O(N^2h)$。增大层数或隐藏维度增加模型计算；patch 边长减半时，二维 token 数增至4倍，注意力二次项约增至16倍，其他线性项约增至4倍。

这仅比较固定潜变量尺寸、隐藏维度和层数下的项，不等于总时延必然16倍。FlashAttention 能降低中间读写，但不会消除稠密注意力的二次算术量。

原论文在类别条件 ImageNet 256×256 上报告 DiT-XL/2 的 FID为2.27，结果包含特定训练与引导设置。FID（Fréchet Inception Distance，弗雷歇Inception距离）受样本数、参考统计与协议影响，不能把该数字用于文本条件生成或其他数据集。

### 边界与方法比较

| 设计轴 | 示例 | 回答的问题 |
| --- | --- | --- |
| 表示空间 | 像素、LDM潜变量 | 在什么空间生成 |
| 网络骨干 | U-Net、DiT | 如何参数化预测网络 |
| 路径与目标 | DDPM、Flow Matching | 预测什么、如何训练 |
| 采样方法 | 随机反向采样、ODE求解等 | 如何从初始噪声获得样本 |

DiT 的扩展性依赖计算预算和数据，也受到自编码器信息损失、token 数、条件注入与采样成本约束。不能把 Transformer 架构本身当成细节保真或少步生成的保证。

### 原始来源

- [DiT 原论文v2](https://arxiv.org/html/2212.09748v2)，第3节设计空间、表1配置、第4节训练与实验。
- [DiT 作者仓库](https://github.com/facebookresearch/DiT)，官方实现入口。

## 面试应对

### 常考点与易错点

常考潜变量 patch、adaLN-Zero、层数维度与扩散目标的区别。易错点是将 /2 解释为下采样倍数、说 DiT 一步输出 RGB，或把 DiT 与 Flow Matching 当成同一概念。

### DiT 相比 U-Net 的核心变化是什么？

回答思路：骨干替换、patch token、条件调制。

回答模板：DiT 把带噪潜变量切成 patch 并投影为 token，用 Transformer 建模，再还原为噪声和方差相关预测。原始工作用时间和类别条件调制网络，adaLN-Zero 通过零初始化残差门控帮助训练稳定。它替换的是去噪骨干，仍需扩散训练目标、采样器和自编码器完成生成。

### adaLN-Zero 为什么能稳定训练？

回答思路：条件缩放偏移与残差初始恒等映射。

回答模板：adaLN 根据时间和条件生成归一化后的缩放与偏移，adaLN-Zero 还生成残差门控，并把相关调制输出零初始化，使块在开始时近似恒等映射。模型再逐渐学会使用注意力和前馈残差，减少初始扰动。零初始化是起点设计，不表示网络一直没有有效更新。

### patch 变小有什么收益与代价？

回答思路：细粒度表示与 token 二次成本。

回答模板：patch 变小让模型保留更细的空间表示，但二维 token 数快速增加。边长减半时 token 数约四倍，稠密注意力的二次项约十六倍，其他线性项也增加。所以要结合分辨率、质量、计算和采样预算选择，不能只以 token 更多判断更好。

### DiT 能和 Flow Matching 结合吗？

回答思路：明确不同设计轴与需要改变的目标。

回答模板：可以在 Transformer 骨干上训练流匹配速度场，但这需要使用对应的路径、目标和采样器。DiT 是网络结构，Flow Matching 是训练连续流的方式，二者处在不同设计轴。原始 DiT 论文使用扩散噪声与方差预测，不能直接把后来的流模型配置归入原始 DiT。
