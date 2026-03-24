# Hi-GITA 论文详细分析

> **论文标题**：Zero-Shot Chinese Character Recognition with Hierarchical Multi-Granularity Image-Text Aligning  
> **作者**：Yinglian Zhu, Haiyang Yu, Qizao Wang, Wei Lu, Xiangyang Xue, Bin Li  
> **单位**：复旦大学计算机学院，上海智能信息处理重点实验室  
> **ArXiv**：2505.24837v1 [cs.CV] 30 May 2025

本文档供项目复现 Hi-GITA 时参考使用。

---

## 一、核心结论与贡献

### 1.1 核心价值

把**零样本汉字识别**从传统的单粒度分类/自回归解码问题，改造成**多粒度图文对齐检索**问题，并将笔画、部首、结构三层语义同时纳入建模。

### 1.2 主要贡献

1. **Hi-GITA 框架**：基于对比学习的层级多粒度图文对齐框架
2. **MGFM 模块**：图像端与文本端的多粒度融合模块，实现笔画-部首双向交互
3. **FDC Loss**：细粒度解耦图文对比损失，多层级语义对齐
4. **零样本能力**：在手写/艺术字零样本场景下显著优于现有方法（约 20% 提升）

---

## 二、问题与动机

### 2.1 任务背景

- **零样本汉字识别**：测试集字符在训练集中完全不可见
- **难点**：汉字类别多、分布不均衡、内部结构复杂

### 2.2 汉字结构（GB18030-2005）

| 层级 | 定义 | 规模 |
|------|------|------|
| 笔画 | 最细粒度单元 | 5 种基本笔画（横竖撇捺折） |
| 部首 | 语义部件 | 约 401 个 |
| 结构 | 空间布局 | 12 种（上下、左右、包围等） |

### 2.3 现有方法局限

| 类型 | 代表方法 | 问题 |
|------|----------|------|
| 自回归 | SD, RAN, STAR | 误差累积、计算开销大、单粒度 |
| 检索式 | CCR-CLIP | 单粒度、未利用笔画-部首互补性 |

---

## 三、方法架构

### 3.1 整体流程

```
图像 x → 多粒度图像编码器 → F^s, F^r, F^u
                              ↓
                         MGFM-I 融合
                              ↓
                     F̃^s, F̃^r, F^u (refined)

部首序列 + 笔画序列 → 多粒度文本编码器 → Q^r, Q^s
                              ↓
                         MGFM-T 融合
                              ↓
                     Q̂^r, Q̂^s (refined)

F̃^s, F̃^r, F^u 与 Q^s, Q^r 通过 TS-D + FCC-M 做细粒度对比对齐
```

### 3.2 图像端：多粒度编码器

**Backbone**：ResNet-50 前 3 层

| 特征 | 分辨率 | 语义 |
|------|--------|------|
| F^s | H/8 × W/8 | 笔画级 |
| F^r | H/16 × W/16 | 部首级 |
| F^u | H/32 × W/32 | 结构级 |

**MGFM-I**：
- 上采样 F^r 与 F^s 融合 → refined stroke F̂^s
- 下采样 refined stroke → refined radical F̂^r
- 部首提供语义指导，笔画提供细粒度修正

### 3.3 文本端：多粒度编码器

- **输入**：部首序列 `Seq^r`、笔画序列 `Seq^s`
- **编码器**：两个 L=3 层 Transformer
- **MGFM-T**：
  - SCAB：对称交叉注意力（部首↔笔画）
  - GSAB：全局自注意力

### 3.4 关键模块

#### TS-D（Text Sequence Decoupling）

将文本表示拆分为：
- **D***：细节描述成分（笔画/部首序列）
- **U***：结构成分

#### FCC-M（Fine-Grained Character Component Matching）

- Token 级相似度匹配
- 注意力权重：α_{n,m} = softmax(λ · Norm(sim*_{n,m}))
- 相似度：Sim* = (ψ(F*, D*) + ψ(F^u, U*)) / E

#### 改进的对比损失

- 排除同一 batch 中相同字符的“假负例”
- 多层级对齐：stroke, radical, refined stroke, refined radical, structure

### 3.5 损失函数

```
L^mul = α [L(Sim^s) + L(Sim^ŝ)] + β [L(Sim^r) + L(Sim^r̂)]
```

- α = 1.0（笔画/refined stroke 权重）
- β = 0.1（部首/refined radical 权重）

### 3.6 推理阶段

- **文本侧**：refined stroke 序列表示 Q̂^s
- **图像侧**：refined stroke F̃^s + structure F^u
- **原因**：笔画更细粒度、零样本更可靠；结构提供布局约束

---

## 四、实验设置（复现参考）

### 4.1 数据集

| 数据集 | 用途 | 规模/类别 |
|--------|------|-----------|
| HWDB1.0-1.1 | 手写训练 | 2,678,424 图，3,881 类 |
| ICDAR2013 | 手写测试 | 224,419 图，3,755 类 |
| Printed Artistic | 艺术字 | 394,275 图，105 字体，3,755 类 |
| CTW | 场景文字 | 812,872 图，3,650 类 |

### 4.2 零样本设置

**Character Zero-Shot**：训练前 m 类，测试后 k 类  
- 手写：m ∈ {500, 1000, 1500, 2000, 2755}, k=1000  
- 场景：m ∈ {500, 1000, 1500, 2000, 3150}, k=500  

**Radical Zero-Shot**：部首出现次数 < n 的字符进入测试集  
- n ∈ {10, 20, 30, 40, 50}

### 4.3 实现细节

| 参数 | 值 |
|------|-----|
| 框架 | PyTorch |
| GPU | NVIDIA RTX 4090 (24GB) |
| 图像尺寸 | 128×128 |
| 优化器 | Adam, lr=1e-4 |
| Batch Size | 80 |
| 笔画/部首序列最大长度 | 50 |
| Radical/Stroke Encoder 层数 | L=3 |
| MGFM-I / MGFM-T 层数 | O=3 |

---

## 五、主要结果

### 5.1 零样本识别

- 手写：Character 零样本 +18.92%，Radical 零样本 +23.79%
- 艺术字：Character +15.07%，Radical +9.73%
- 场景(CTW)：提升较小（背景复杂）

### 5.2 闭集识别（HWDB）

- Ours：**97.40%**（U & R & S）
- CCR-CLIP：97.04%（U & R）
- 优于 DenseNet、ViT、RAN、RSST 等方法

### 5.3 消融实验

| 组件 | Character Zero-shot | Radical Zero-shot |
|------|---------------------|-------------------|
| 无 | 22.15 | 11.15 |
| +MGFM-T | 31.77 | 13.99 |
| +FCC-M | 43.59 | 30.14 |
| +MGFM-I | 45.10 | 30.57 |
| +TS-D（完整） | **45.34** | **31.13** |

### 5.4 推理表示排序

refined stroke + structure > refined radical + structure > radical + structure > stroke + structure

- 去掉 structure：约 -10.97% accuracy
- 仅用 structure：约 1.31%（崩溃）

---

## 六、与 CCR-CLIP 对比（本项目基线）

| 维度 | CCR-CLIP | Hi-GITA |
|------|----------|---------|
| 粒度 | U & R（结构+部首） | U & R & S（+笔画） |
| 融合 | 无 | MGFM-I/T 笔画-部首交互 |
| 对齐 | 全局 | FCC-M 细粒度 token 匹配 |
| 文本解耦 | 无 | TS-D 细节/结构分离 |
| 零样本 | 较强 | 显著更强 |

---

## 七、复现要点清单

### 7.1 数据准备

- [ ] 获取 HWDB1.0-1.1、ICDAR2013、Printed Artistic、CTW
- [ ] 准备部首/笔画序列标注（参考 decompose、radical 相关文件）
- [ ] 构建 character/radical zero-shot 划分

### 7.2 模型实现

- [ ] 图像编码器：ResNet-50 前 3 层 + 多尺度下采样 → F^s, F^r, F^u
- [ ] MGFM-I：上采样/下采样 + 融合
- [ ] 部首编码器、笔画编码器（各 3 层 Transformer）
- [ ] MGFM-T：SCAB + GSAB
- [ ] TS-D：从 Q* 中分离 D* 与 U*
- [ ] FCC-M：token 级相似度 + 注意力加权
- [ ] FDC Loss：多层级对比 + 排除 duplicate positives

### 7.3 训练配置

- [ ] α=1.0, β=0.1
- [ ] 输入 128×128
- [ ] Batch 80, Adam lr=1e-4

### 7.4 推理

- [ ] 使用 refined stroke + structure 表示
- [ ] 检索：计算 Sim^ŝ 匹配字符

---

## 八、局限与扩展方向

### 8.1 局限

- 依赖预定义笔画/部首/结构分解
- 中文汉字先验较强，迁移到日韩古文字需额外工作
- 场景文本（CTW）提升有限
- 推理需与词表逐字匹配，大词表效率待优化

### 8.2 可扩展方向

1. 引入可学习的树结构/图结构表示
2. 更强视觉 backbone（如 ViT）
3. 大词表检索加速（ANN、层次检索）
4. 检测-识别联合建模
5. 扩展到古文字、日文汉字等

---

## 九、参考文献

```
Zero-Shot Chinese Character Recognition with Hierarchical Multi-Granularity Image-Text Aligning
Yinglian Zhu, Haiyang Yu, Qizao Wang, Wei Lu, Xiangyang Xue, Bin Li
arXiv:2505.24837v1 [cs.CV] 30 May 2025
```

---

*文档生成于项目复现规划阶段，供 image-ids-CTR 扩展至 Hi-GITA 时参考。*
