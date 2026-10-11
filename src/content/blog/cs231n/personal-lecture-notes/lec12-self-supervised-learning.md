---
title: "CS231n : Lec 12 — 自监督学习（Self-Supervised Learning）"
description: CS231n Lecture 12 学习笔记，覆盖自监督学习、基于图像变换的 pretext task（旋转 / 拼图 / Inpainting / 着色 / MAE），以及对比表示学习（SimCLR / MoCo / CPC / DINO）等内容
pubDate: 2026-10-10
series: cs231n
subSeries: personal-lecture-notes
order: 12
categories:
  - CS231n
  - Self-Supervised Learning
  - Contrastive Learning
  - SimCLR
  - MoCo
  - CPC
  - DINO
  - MAE
---

## 引子

Lec 9 讲完 CV 的检测、分割、可视化之后，本讲转入一种新的学习范式——**自监督学习（Self-Supervised Learning）**。它的核心问题是：**在没有人工标签的情况下，如何让模型学到有用的视觉表示？**

这一讲分成两大块：

- **基于图像变换的 pretext task（Pretext Tasks from Image Transformations）**
  - 旋转预测 / 拼图 / Inpainting / 图像着色 / 视频着色
  - 基于重建的学习：MAE

- **对比表示学习（Contrastive Representation Learning）**
  - 直观与形式化（Intuition & Formulation）
  - 实例级对比学习：SimCLR、MoCo
  - 序列级对比学习：CPC
  - 无标签自蒸馏：DINO

---






## 自监督学习总览

自监督学习的目标是：

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_self-supervised_learning_goal.webp" alt="self-supervised learning goal" width="100%" loading="lazy" decoding="async" />
  <figcaption>self-supervised learning goal</figcaption>
</figure>


**Pretext task（前置任务）**：基于数据本身定义一个任务，**不需要人工标注**。可以看成一种无监督任务，但我们用监督学习的目标（如分类或回归）来训练。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_self-supervised_learning_pretext_task.webp" alt="self-supervised learning pretext task" width="100%" loading="lazy" decoding="async" />
  <figcaption>self-supervised learning pretext task</figcaption>
</figure>

完成 pretext task 之后，我们就可以用学到的**编码器（encoder）**去学习下游任务的表示了。



**Downstream task（下游任务）**：我们真正关心的应用，但**没有大规模数据集**，只有少量标注数据。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_self-supervised_learning_downstream_task.webp" alt="self-supervised learning downstream task" width="100%" loading="lazy" decoding="async" />
  <figcaption>self-supervised learning downstream task</figcaption>
</figure>


**Pretext task 例子**：让模型去预测图像的变换 / 补全被遮挡的图像。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_pretext_tasks_eg.webp" alt="pretext task examples" width="100%" loading="lazy" decoding="async" />
  <figcaption>pretext task examples</figcaption>
</figure>

1. 完成 pretext task 能让模型学到好的特征。
2. pretext task 的标签可以**自动生成**。




### 如何评估自监督学习方法？

**① Pretext Task Performance**  
衡量模型在没有标签的 pretext task 上表现得多好。


**② Representation Quality**  
评估所学到的表示的质量：

- (i) **Linear Evaluation Protocol（线性评估协议）**：在所学到的表示上训练一个线性分类器（如冻结编码器，只训练线性层）；
- (ii) **Clustering（聚类）**：用聚类性能衡量；
- (iii) **t-SNE**：可视化表示，看可分性。


**③ Robustness and Generalization（鲁棒性与泛化性）**  
测试模型在不同数据集上的泛化能力和对各种变化的鲁棒性。


**④ Computational Efficiency（计算效率）**  
评估方法的训练时间与资源消耗。


**⑤ Transfer Learning and Downstream Task Performance（迁移学习与下游任务性能）**（**关键**！）  
通过把所学表示迁移到下游有监督任务上，评估这些表示的实用性。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_self-supervised_learning_process.webp" alt="self-supervised learning process illustration" width="100%" loading="lazy" decoding="async" />
  <figcaption>self-supervised learning process illustration</figcaption>
</figure>

---








## 1. Pretext Tasks from Image Transformations

### 1.1 常见的 Pretext Task

#### ① Predict Rotations（预测旋转）

> **Hypothesis（假设）**：一个模型只有在掌握了"物体未被扰动时看起来应该是什么样"这种**视觉常识**时，才能识别出物体的正确旋转角度。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_predict_rotations_process_figure.webp" alt="predict rotations process figure" width="100%" loading="lazy" decoding="async" />
  <figcaption>predict rotations process figure</figcaption>
</figure>

将四种旋转角度旋转的图像输入 CNN 特征提取器，得到特征向量后输入全连接层，最终进行四分类问题：模型需要预测四个图像分别对应哪个旋转角度。

最终训练得到的是 **CNN 特征提取器**（之后可以冻结它，然后在目标数据集上进行 fine-tuning，最终得到一个较好的模型）。

如果我们可视化学到的视觉注意力，会发现自监督模型的注意力更广，而有监督模型的注意力更聚焦。


#### ② Predict Relative Patch Locations（预测图块的相对位置）

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_predict_relative_patch_locations.webp" alt="predict relative patch locations" width="100%" loading="lazy" decoding="async" />
  <figcaption>predict relative patch locations</figcaption>
</figure>


#### ③ Solving "Jigsaw Puzzles"（拼图）

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_solve_jigsaw_puzzles.webp" alt="solving jigsaw puzzles" width="100%" loading="lazy" decoding="async" />
  <figcaption>solving "jigsaw puzzles"</figcaption>
</figure>

因为 $9!$ 种排列顺序过多，所以只使用 **64 种**特殊挑选的相互之间具有巨大差异的打乱方式（每一种对应一个排列类别）。

将 9 个图块分别输入到 9 个独立的、但权重完全共享的 CNN 分支中。每个分支输出一个 512 维的特征向量。9 个特征向量被**拼接（Concatenate）**成一个 $9 \times 512 = 4608$ 维的长向量，这个长向量依次通过两个全连接层（例如，维度为 4096 和 4096），最后通过一个 64 维的 Softmax 分类器，输出预测的排列类别（也是分类问题！）。

设计目的：强制每个分支只能看到自己负责的那个图块，杜绝了在低层网络直接拼接图块信息来"作弊"的可能。



#### ④ Predict Missing Pixels / Inpainting（修复缺失像素）

把图像的一部分遮挡掉，让模型根据周围上下文预测缺失的像素。

**Auto Encoder Architecture：**

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_inpainting_model_architecture.webp" alt="inpainting architecture" width="100%" loading="lazy" decoding="async" />
  <figcaption>inpainting architecture</figcaption>
</figure>

将原始图像（被遮挡的地方用 mask 置零）输入 **Encoder（卷积网络）**，逐步下采样，提取特征；输出一个低维特征向量（瓶颈层）；这个特征向量应该包含整个图像的语义信息，包括遮挡区域的内容。

然后再用 **Decoder**（一系列反卷积/转置卷积或上采样层）从特征向量逐步恢复空间分辨率，最后输出重建图像。

$$
\text{Loss} = L_{\text{recon}} + \lambda L_{\text{adv}}
$$

**重建损失**就是还原部分与真实图像之间的像素差异（通常用 $L2$ 损失）（注意下面损失式前面那个 $M$ 意味着我们只对之前遮盖的部分求损失）：

$$
L_{\text{recon}}(x) = \left\| M \odot (x - F_\theta((1 - M) \odot x)) \right\|_2^2 \qquad M = \begin{cases} 0 & \text{not masked} \\ 1 & \text{masked} \end{cases}
$$

**对抗损失**则使用 GAN 的思想：判别器 $D$ 试图区分真实图像和重建图像；生成器（Encoder-Decoder）试图骗过判别器（现在的对抗损失就是让判别器最大化以区分真实图像和重建图像）。

$$
L_{\text{adv}} = \max_D \mathbb{E}\left[\log(D(x)) + \log(1 - D(F((1 - M) \odot x)))\right]
$$

为什么需要对抗损失？因为仅用 L2 损失会导致重建结果模糊；对抗损失让生成的缺失区域更真实、更清晰。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_inpainting_evaluation_comparison.webp" alt="inpainting evaluation" width="100%" loading="lazy" decoding="async" />
  <figcaption>inpainting evaluation</figcaption>
</figure>


#### ⑤ Image Coloring（图像着色）

颜色信息是天然的监督信号。把彩色图的一部分通道拿掉，让模型预测缺失的通道，就能自动生成标签。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_image_coloring.webp" alt="image coloring" width="100%" loading="lazy" decoding="async" />
  <figcaption>image coloring</figcaption>
</figure>

- **输入**：灰度图像（或 Lab 颜色空间中的 L 通道）；
- **输出**：预测颜色（Lab 中的 a、b 通道，或 RGB 中的彩色）。常用 Lab：Lab 把亮度和颜色解耦（L 通道包含结构信息，a、b 通道包含颜色信息），更方便定义任务；
- **标签**：原始彩色图像的颜色信息；
- **自监督**：颜色信息是图像本身自带的，不需要人工标注。

##### Split-brain Autoencoder（分脑自编码器）

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_split_brain_autoencoder.webp" alt="split-brain autoencoder" width="100%" loading="lazy" decoding="async" />
  <figcaption>split-brain autoencoder</figcaption>
</figure>

经典配置：

- $F_1$：输入 L，预测 ab；
- $F_2$：输入 ab，预测 L。

这个做法核心思想是一个**跨通道预测任务（cross-channel predictions）**，与上面的 image colorization 任务相似，只是多了 $F_2$ 的一个反向预测，是其推广形式。


#### ⑥ Video Coloring（视频着色）

**Idea**：建模视频中颜色的时间相干性。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_video_coloring.webp" alt="video coloring" width="100%" loading="lazy" decoding="async" />
  <figcaption>video coloring</figcaption>
</figure>

> **Hypothesis（假设）**：学习给视频帧着色能让模型学会**无标签地追踪区域或物体**（视频着色要求模型追踪物体，才能保持颜色在时间上一致）。

---






### 1.2 Masked Autoencoders（MAE）

用更大的遮挡比例做图像重建任务。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_MAE_basic_architecture.webp" alt="MAE architecture" width="100%" loading="lazy" decoding="async" />
  <figcaption>MAE architecture</figcaption>
</figure>

随机遮挡图像的大部分 patch，让编码器只看可见 patch，再用轻量解码器重建被遮挡的 patch。


#### 详细步骤

① 把图像分成多个 patch（e.g. $16 \times 16 \times 3$，一张图像分成 196 个 patch）。

② 随机 Mask：对 196 个 patch，每个独立地以 75% 概率被遮挡，剩下约 49 个可见 patch 将被送入编码器（Encoder），被遮挡的不送入。

③ 可见的这些 patch 被展平为 768 维向量后，先 embedding 到 $D$ 维并加上 positional encoding，然后送入 Encoder。

④ 使用 transformer block（包括：LayerNorm、Multi-Head Self-Attention、MLP、残差连接），将这个长度为 49 的序列送入，最终编码器输出 49 个可见 patch 的特征（注意：由于可见的 patch 占小部分，所以 Encoder 可以做得很大）。

⑤ 把这 49 个特征放回它们在原图中的位置；在被遮挡的 147 个位置，填入一个共享的 **mask token**；得到一个长度为 196 的序列（mask token 作用是占位，让 Decoder 知道这里还有一个 patch 需要重建）。

⑥ 对所有 196 个 token 加位置编码（包括可见 patch 和 mask token）；位置编码告诉解码器每个 token 在原图中的位置。

⑦ 使用解码器自己的 Transformer Blocks（比编码器轻量得多，如 8 层、512 维）处理这个长度为 196 的序列。

⑧ 最后将每个 token 的输出通过线性投影，映射回 patch 的像素值（768 维）；输出 $196 \times 768$，reshape 成 $224 \times 224 \times 3$，就是重建后的原图。


> **注**：MAE Decoder 只负责用于图像重建，这意味着它在 self-supervised learning 之后将不再被使用，且与 Encoder 相互独立。正因如此，MAE 的 Encoder、Decoder 具有**不对称设计（asymmetrical design）**，而与传统自编码器（AE、VAE、U-Net）通常的对称设计不同。


#### Loss Function

在像素空间计算 MSE 损失（$L2$ 范数），且只在遮挡 patch 上计算损失。



#### Evaluation

**① Linear Probing（线性探测）**

冻结预训练好的 MAE 编码器（Encoder），只加一个线性分类器（one linear layer is added at the end），用标注数据训练这个线性层。可以用来评估预训练特征提取模型所提取的特征表示的质量。

**② Full Fine-tuning（全量微调）**

解冻整个预训练编码器，加一层或多层（可含非线性），用标注数据继续训练整个网络。微调允许编码器根据新任务调整内部表示，通常能取得比 Linear Probing 更好的性能，用来发挥 MAE 模型的全部潜力。



#### Ablation Studies（消融实验）

**逐一改变某个设计选择，其他保持不变，看性能如何变化。**

So many modeling / hyperparameter choices：

- Masking ratio
- Decoder depth
- Decoder width
- Mask token（used or not in encoder）
- Reconstruction target
- Data augmentation
- Mask sampling method
- Training schedule





#### 小结：Pretext Tasks from Image Transformations

① **定义与范畴**：关注"视觉常识"（visual common sense），这些任务都是利用图像本身的结构或属性来构造监督信号，不需要人工标注。

② **学习机制**：模型为了完成这些 pretext tasks，被迫学习自然图像的好特征，例如语义表示、语义信息、上下文结构、信息等。

③ **评估重点**：通常不关心 pretext task 本身的表现；真正关心的是学到的特征对下游任务是否有用。

④ **问题**：
- (i) 设计单个 pretext task 很繁琐：每个任务都需要精心设计，旋转角度、拼图块数、遮挡比例、着色空间等需要大量实验和直觉；
- (ii) 学到的表示可能**不通用（general）**：某个 pretext task 学到的特征可能只对该任务或其变体有效，迁移到其他任务时效果有限。

那么我们能否想出一个更加**通用**的 pretext task？

---









## 2. Contrastive Representation Learning（对比表示学习）

### 2.1 直观与形式化（Intuition & Formulation）

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_contrastive_representation_learning_figure.webp" alt="contrastive representation learning" width="100%" loading="lazy" decoding="async" />
  <figcaption>contrastive representation learning</figcaption>
</figure>

> **What we want**：
>
> - $x$：参考样本；
> - $x^+$：正样本；
> - $x^-$：负样本。
>
> 给定一个选定的**打分函数 $s$**，我们的目标是学习一个**编码器函数 $f$**，使得正样本对 $(x, x^+)$ 的得分高，负样本对 $(x, x^-)$ 的得分低。
>
> （直觉：编码器应该把同一物体的不同视图映射到相近的表示，把不同物体映射到远离的表示。）


现在我们定义如下的损失函数（给定 1 个正样本和 $N - 1$ 个负样本）：

$$
L = - \mathbb{E}_X \left[ \log \frac{\exp(s(f(x), f(x^+)))}{\exp(s(f(x), f(x^+))) + \sum_{j=1}^{N-1} \exp(s(f(x), f(x_j^-)))} \right]
$$

其中 $f$ 是 Encoder（$f(x)$ 是 Encoder 的输出），$s(\cdot, \cdot)$ 是打分函数，通常取余弦相似度：

$$
s(u, v) = \frac{u^\top v}{\|u\| \|v\|}
$$

改进版的损失函数引入**温度参数 $\tau$**：$\tau$ 越小 softmax 越锐利，模型更关注最难区分的负样本；$\tau$ 越大，分布越平滑，训练更稳定。它控制对比学习的"难度"。

$$
L = - \mathbb{E}_x \left[ \log \frac{\exp(s(f(x), f(x^+)) / \tau)}{\exp(s(f(x), f(x^+)) / \tau) + \sum_{j=1}^{N-1} \exp(s(f(x), f(x_j^-)) / \tau)} \right]
$$

> **这个损失函数形式与 $N$ 路 softmax 分类器的交叉熵损失完全一样！**（回忆：Softmax 是要最大化某一个分类对应的得分，与此处最大化那一个正样本的得分一样！）


我们可以把 **Contrastive learning** 看成一个 $N$ 分类问题，即学习：给定一个参考样本，从 $N$ 个候选中找出它的正样本。

该损失函数称为 **InfoNCE（Information Noise Contrastive Estimation）**：可以证明，最小化 InfoNCE 损失等价于最大化 $f(x)$ 和 $f(x^+)$ 的互信息；互信息越大，说明学到的表示越能捕捉 $x$ 和 $x^+$ 的共同信息。

$$
\mathrm{MI}[f(x), f(x^+)] - \log(N) \geq -L
$$

下面的章节会看到，这个 InfoNCE 损失被很多对比学习框架所采用。

---






### 2.2 SimCLR：A Simple Framework for Contrastive Learning

**Step 1**：通过对数据增强函数采样生成正样本对。

取一张图像 $x$，随机采样两个数据增强函数 $t_1, t_2$，得到两个视图 $\tilde{x}_i = t_1(x)$，$\tilde{x}_j = t_2(x)$，$\tilde{x}_i, \tilde{x}_j$ 就是一对正样本。

（注：数据增强函数方法：之前讲的 crop、resize、color distort、rotate、cutout、Gaussian noise/blur … 都可以使用。）


**Step 2**：InfoNCE loss。把 batch 内所有非正样本作为 $x^-$。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_SimCLR_pseudocode.webp" alt="SimCLR Pseudocode" width="100%" loading="lazy" decoding="async" />
  <figcaption>SimCLR Pseudocode</figcaption>
</figure>


#### SimCLR 评估

**① 使用 Linear Probing 评估**

在 ImageNet（整个训练集）上用 SimCLR 训练特征编码器。冻结特征编码器，再在标注数据上训练一个线性分类器。

由于 Encoder 被冻结，可以公平地检测是否获得好的特征。


**② 使用 Semi-supervised Learning 评估**

编码器不冻结，可以调整；用 1% 或 10% 的标注数据继续训练整个网络，评估下游任务性能：评估模型在少量标注数据下的迁移能力。



#### SimCLR 的设计选择

**① Projection head**

SimCLR 的实际步骤：

输入 $x$ → 编码器 $f$ → 表示 $h = f(x)$ → 投影头 $g$ → 表示 $z = g(h)$ → 对比损失在 $z$ 上计算。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_SimCLR_process.webp" alt="SimCLR basic steps" width="80%" loading="lazy" decoding="async" />
  <figcaption>SimCLR basic steps</figcaption>
</figure>

> 即**对比学习的损失在 $z$（投影后的表示）上计算；但下游任务用 $h$，不用 $z$。**

原因解释：

- (i) 对比学习只关心"区分正负样本"，其学习目标可能丢弃对下游任务有用的信息。
- (ii) 对比学习要求同一图像的不同增强映射到相近的 $z$；所以 $z$ 被训练成对数据增强不变。这种不变性正是对比学习追求的目标。
- (iii) 通过投影头 $g$ 承担了"对增强不变"的任务；编码器 $f$ 可以保留更丰富的信息在 $h$ 中；下游任务用 $h$，可以获得更好的表示。


**② Large Training Batch Size**

为什么大批量重要？因为对比学习使用的负样本来自同一 batch；batch 越大（4096+），负样本越多，InfoNCE 下界越紧，对比学习效果越好。

（解决方案：使用 TPU 分布式训练。）

---







### 2.3 Momentum Contrastive Learning（MoCo）

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_MoCo_basic_illustration.webp" alt="MoCo basic illustration" width="80%" loading="lazy" decoding="async" />
  <figcaption>MoCo basic illustration</figcaption>
</figure>

#### 关于 Query、Key 的基本概念

在对比学习中，我们把样本分为两种角色：

- **Query（查询）**：当前用来做参考的表示。
- **Key（键）**：数据库中的候选表示，用来和 query 比较。

Key 又分为：

- **正样本（Positive Key）**：和 query 来自同一物体的另一个表示。
- **负样本（Negative Key）**：和 query 来自不同物体的表示。

> **目标**：让 query 和正样本的相似度尽可能高，和负样本的相似度尽可能低。



#### SimCLR 中的 Query 与 Key

**流程：**

一张原始图像 $x$ → 数据增强 → 视图 $x_1$ 和 $x_2$ → 同一个编码器 $f$ → $z_1$ 和 $z_2$。

e.g.：取 $z_1$ 作为 query，则 $z_2$ 将作为它的**正样本**；同一个 batch 里其他图像的表示作为负样本。

**负样本数量**：假设 batch size $= N$，每张图生成 2 个视图，总共有 $2N$ 个表示。对于某个 query，去掉自己和一个正样本，负样本数量为 $2N - 2 = 2(N - 1)$。

**编码器**：只有一个编码器 $f$；两个视图都通过同一个编码器；两个视图地位对称，可以互换 query 和正样本的角色。编码器 $f$ 通过梯度下降，学会把同一图的不同视图映射到相近的表示。query 和正样本都来自同一个编码器，都有计算图，都可以反向传播。



#### MoCo 中的 Query 与 Key

**MoCo 使用两个编码器**：

- **Query Encoder $f_q$**：处理 query 视图，输出 $q$，通过梯度下降更新。
- **Key Encoder $f_k$**：处理 key 视图，输出 $k$，通过动量更新。

**流程：**

取一个 batch 的图像 → 对每张图做两次数据增强 → 一个视图给 Query Encoder，得到 $q$；另一个视图给 Key Encoder，得到 $k$。

对于一张图像：$q = f_q(x_q)$ 是 query；$k^+ = f_k(x_k)$ 是它的**正样本**。


**负样本来源：队列（Queue）**

维护一个固定大小的队列，存储历史 batch 的 key。对于当前 query，负样本是队列中的所有 key。当前 batch 的所有 key（包括 $k^+$ 和其他图像的 $k$）在迭代结束后入队，成为未来迭代的负样本。

**队列操作**：每次迭代，当前 batch 的所有 key 入队；如果队列超过固定大小 $K$，最旧的 key 出队；队列大小 $K$ 独立于 batch size，可以很大（如 $65536$）。

**$f_k$ 的动量更新公式**：

$$
\theta_k \leftarrow m \theta_k + (1 - m) \theta_q
$$

MoCo 中，队列里存储的是历史 key 表示，它们没有计算图，无法进行反向传播，所以 key encoder 不能通过梯度下降更新；而 query encoder 则可以进行实时的梯度下降，所以 key encoder 使用简单的动量更新法，缓慢跟随 query encoder。目的是保证队列中的旧 key 和当前 query 在同一表示空间。

我们最终得到的是 Query encoder（通过学习 $q$ 与 $k^+$ 相似度高而与 $k^-$ 相似度低）；key encoder 与队列只是辅助学习的工具而已。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_MoCo_pseudocode.webp" alt="MoCo Pseudocode" width="80%" loading="lazy" decoding="async" />
  <figcaption>MoCo Pseudocode</figcaption>
</figure>


#### MoCo V2

> **MoCo V2 = MoCo 的队列机制 + SimCLR 的强增强和投影头**

**Improved designs**：

- (i) a substantially larger batch（4k or 8k）that can provide more negative samples；
- (ii) replacing the output FC projection head with an MLP head；
- (iii) stronger data augmentation。

**注**：对于第 (ii) 点：原先 MoCo V1 的设计中，输入图像的数据增强后的一个视图输入 query / key encoder 的骨干网络中（如 ResNet），输入隐层 $h$ 后再输入一个单层全连接层（FC），最后做 L2 归一化得到 q / k；现在把那个单层全连接层（FC）换为一个多层 MLP（中间有非线性），这样效果更好！

---








### 2.4 Instance vs. Sequence Contrastive Learning

前面讲的 SimCLR、MoCo 都属于 **instance contrastive learning（实例级对比学习）**；现在进入 **sequence contrastive learning（序列级对比学习）**。

- 对于**实例级对比学习**：同一张图做两次数据增强 → 两个视图 → 同一个编码器 → 两个表示，这两个表示构成正样本对。对比是以整张图（实例）为单位。
- **序列级对比学习**：
  ① 正样本：把输入（图像/音频/文本）切成片段，排成序列 → 用前面的片段去预测后面的片段 → "正确的后续片段"就是正样本；
  ② 负样本：从别的位置、别的序列里随便取一段片段，当作"错误的后续"。
  
  此时"对比"以序列中的片段（step）为单位。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_2_contrastive_learning_comparison.webp" alt="instance vs. sequence" width="100%" loading="lazy" decoding="async" />
  <figcaption>instance vs. sequence</figcaption>
</figure>

注意：两者都以 InfoNCE 为损失函数！




> **补充总结一下自监督学习分类思路：**
>
> 1. **生成式方法**：e.g. AutoEncoder、MAE、…
> 2. **判别式任务**：
>    - ① **代理任务（pretext task）**：jigsaw、colorization…
>    - ② **对比学习（contrastive learning）**：
>      - (i) **Instance contrastive learning（实例级）**：SimCLR、MoCo；
>      - (ii) **Sequence contrastive learning（序列级）**：CPC。

---







### 2.5 Contrastive Predictive Coding（CPC）

预测序列的未来天生就是一个对比学习任务：**正确的未来 vs. 错误的未来**。

**Step 1**：编码所有样本

把序列中的每个样本 $x_t$ 编码成向量：

$$
z_t = g_{\text{enc}}(x_t)
$$

其中 $g_{\text{enc}}$ 是编码器。对音频：每段波形过一个 CNN；对图像：每个 patch 过一个 CNN；对文本：每个 token 过一个 embedding。最后得到一串表示：

$$
z_1, z_2, \dots, z_t, z_{t+1}, \dots
$$


**Step 2**：用自回归模型总结上下文

把过去的 $z_{\leq t}$ 聚合成一个上下文表示 $c_t$：

$$
c_t = g_{\text{ar}}(z_{\leq t})
$$

$g_{\text{ar}}$ 是自回归模型；原论文用的是 GRU-RNN；也可以用 Transformer 等。关键是：只用过去，不看未来。



**Step 3**：用 InfoNCE 损失对比上下文和未来

用上下文 $c_t$ 去预测未来第 $k$ 步的表示 $z_{t+k}$：

$$
\hat{z}_{t+k} = W_k c_t
$$

其中 $W_k$ 是可训练的矩阵，每个预测步 $k$ 有自己的 $W_k$。

然后计算 InfoNCE 损失：

$$
L = -\log \frac{\exp(s(c_t, z_{t+k}))}{\exp(s(c_t, z_{t+k})) + \sum_j \exp(s(c_t, z_j^-))}
$$

其中打分函数是时间相关的：

$$
s(c_t, z_{t+k}) = c_t^\top W_k z_{t+k}
$$

正样本是正确的未来 $z_{t+k}$；负样本是从别处取的 $z_j^-$；$W_k$ 让不同时间步可以用不同的打分方式。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_CPC_for_audio_figure.webp" alt="CPC for audio sequence" width="100%" loading="lazy" decoding="async" />
  <figcaption>CPC for audio sequence</figcaption>
</figure>

对于图像我们同样可以人为构造 sequence 来使用 CPC 架构：思路是：把图像切成一块块 patch，把 patch 按行从上到下排成序列，用上面的行作为上下文，去预测下面的行。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_CPC_for_image_to_sequence.webp" alt="visual context to sequence" width="100%" loading="lazy" decoding="async" />
  <figcaption>visual context to sequence</figcaption>
</figure>

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_CPC_for_image_figure.webp" alt="CPC for image sequence" width="100%" loading="lazy" decoding="async" />
  <figcaption>CPC for image sequence</figcaption>
</figure>

---







### 2.6 Self-Distillation with No Labels（DINO：无标签蒸馏）

**核心思想**：不用负样本，不用队列，用**自蒸馏**来学习表示。

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_DINO_basic_figure.webp" alt="DINO basic figure" width="70%" loading="lazy" decoding="async" />
  <figcaption>DINO basic figure</figcaption>
</figure>

SimCLR 和 MoCo 等对比学习方法都依赖大量负样本来防止模型"坍缩"（即把所有输入都映射到同一个无意义的表示上）。SimCLR 需要超大 batch，MoCo 则需要维护一个负样本队列。

DINO 的目标是：能否在不使用任何负样本的情况下，也能学到高质量的表示？

DINO 的答案是**自蒸馏**：让一个"学生"网络去模仿一个"教师"网络的输出，而教师网络是学生网络历史版本的**指数移动平均（EMA）**。由于教师网络是学生网络平滑后的版本，它提供了一个稳定且高质量的学习目标，从而避免了模型坍缩。


#### Teacher–Student Architecture

① 学生网络 $g_{\theta_s}$：$\theta_s$ 通过梯度下降来更新，是主要的学习者。

② 教师网络 $g_{\theta_t}$：$\theta_t$ 不通过梯度下降来更新，其参数是学生网络参数的指数移动平均（EMA）：

$$
\theta_t \leftarrow \lambda \theta_t + (1 - \lambda) \theta_s
$$

这意味着教师网络缓慢地跟随学生网络的进步，提供了一个稳定且高质量的优化目标。这两个网络结构完全相同（如 ViT 或 ResNet），初始时参数也相同。



#### Steps

① 用 **Multi-crop** 生成 2 个**全局视图**（分辨率 $224 \times 224$，覆盖原图大于 50% 的区域）与若干**局部视图**（分辨率 $96 \times 96$，覆盖原图小于 50% 的区域）。

② **Student 处理所有视图；Teacher 只处理全局视图**：

这样设计的目的：鼓励 **local-to-global** 对应关系。Teacher 看到的是全局视图，输出的是全局语义；Student 看到的是局部视图，但它的目标是匹配 Teacher 的全局输出；所以 Student 必须学会从局部推断全局。

③ 损失函数：

$$
\min_{\theta_s} \sum_{x \in \{x_1^g, x_2^g\}} \sum_{x' \in V, x' \neq x} H\left(P_t(x), P_s(x')\right)
$$

每一项是 Teacher 对全局视图 $x$ 的输出与 Student 对视图 $x'$ 的输出之间的交叉熵。



#### Network Details

<figure style="text-align: center;">
  <img src="/My-Blog/blog-images/cs231n/Lec12_DINO_teacher-srudent_network_architecture.webp" alt="DINO teacher-student architecture" width="100%" loading="lazy" decoding="async" />
  <figcaption>DINO teacher-student architecture</figcaption>
</figure>


#### Avoiding Collapse

DINO 使用 **centering + sharpening** 都只作用在 Teacher 的 logits 上，且位置在 Softmax 之前。（这样 Teacher 可以成为 Student 的一个好的学习目标，Student 自身则不需要做这两个防坍缩处理。）

① **Centering**：减去均值 $c$，防止某一维度主导，但会导致输出趋向均匀分布（坍缩到均匀分布）。中心向量 $c$ 的 EMA 更新公式：

$$
c \leftarrow m c + (1 - m) \frac{1}{B} \sum_{i=1}^{B} g_{\theta_t}(x_i)
$$

② **Sharpening**：用低温 $\tau_t$，让输出分布更尖锐，但可能导致某一维度主导。

最终的输出形式：

$$
P_t(x) = \mathrm{softmax}\!\left(\frac{g_t(x) - c}{\tau_t}\right)
$$

（这样 Softmax 输出的概率分布 $P_t(x)$ 更尖锐！）

两者互相平衡可以有效防止坍缩。

---







## 参考资料

- [CS231n Lecture 12 — Self-Supervised Learning](https://cs231n.stanford.edu/slides/2026/lecture_12.pdf) — 2026 slide PDF
- [CS231n 2025 spring](https://www.bilibili.com/video/BV1YJ3PzLEiW) — CS231n Spring 2025 视频
- [A Simple Framework for Contrastive Learning of Visual Representations (Chen et al., 2020)](https://arxiv.org/abs/2002.05709) — SimCLR 原始论文
- [Momentum Contrast for Unsupervised Visual Representation Learning (He et al., 2019)](https://arxiv.org/abs/1911.05722) — MoCo 原始论文
- [Contrastive Predictive Coding (van den Oord et al., 2018)](https://arxiv.org/abs/1807.03748) — CPC 原始论文
- [DINO: Emerging Properties in Self-Supervised Vision Transformers (Caron et al., 2021)](https://arxiv.org/abs/2104.14294) — DINO 原始论文
- [Masked Autoencoders Are Scalable Vision Learners (He et al., 2021)](https://arxiv.org/abs/2111.06377) — MAE 原始论文