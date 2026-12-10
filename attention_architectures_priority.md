# 注意力架构总览：压缩 / 稀疏 / 线性三条正交路线 · 兼 MLA 章节论文优先级

> 本文原来只是「DeepSeek/MLA 章节 14 篇论文的优先级排序」，但随着对前沿模型（DeepSeek / GLM / Qwen / Kimi / MiniMax）架构演进的梳理，范围已扩展到**注意力架构的三条正交技术路线**。因此改名为「注意力架构总览」，结构如下：
>
> - 第一部分：三条正交技术路线（压缩 / 稀疏 / 线性）——概念框架
> - 第二部分：三路线 × 五厂商 版本对照与演进轨迹
> - 第三部分：历史发展进程（时间线）
> - 第四部分：MLA 章节 14 篇论文优先级排序（原内容）

---

# 第一部分：三条正交技术路线

注意力优化的本质，是让「注意力更便宜」。而「贵」有三种来源，对应三条**正交、可组合**的技术轴：

| 轴 | 攻击的成本因子 | 旗舰代表 | 同族其他 | 何时划算 |
|:---:|------|------|------|------|
| **压缩** | 缩小每个 KV 的**体积**（容量 + 解码带宽） | **MLA**（低秩潜变量） | GQA / MQA、KV 量化 | 任何上下文长度都受益，是基座 |
| **稀疏** | 减少**保留 / 读取**的条目数（有效序列长度） | **DSA**（DeepSeek Sparse Attention） | CSA / HCA、SWA、NSA、MiniMax-MSA、Qwen-QSA | 只有长上下文才划算 |
| **线性** | 把「序列长度」项换成**固定大小状态** | **KDA**（Kimi Delta Attention） | Gated DeltaNet、Lightning Attention、SSM/Mamba | 超长 / 流式最值，需混合补精度 |

## 关键概念澄清

- **总成本公式**：`显存 ≈ 批次 B × 序列长度 L × 层数 l × 每 token 每层字节`
  - 压缩轴 → 打「每 token 每层字节」
  - 稀疏轴 → 打「有效保留 / 读取的条目数」
  - 线性轴 → 直接把「序列长度 L」换成 O(1) 状态
- **注意**：不是「都要存 KV Cache」。压缩、稀疏仍保留随序列增长的 KV Cache；**线性注意力根本不存增长型缓存**，只维护固定大小的循环状态。
- **正交不代表等价**：三条轴可叠加，但叠加机制不同：
  - 压缩 × 稀疏：同一份 cache 上层内直接叠（DSA 在 MLA 的 latent 上做选择）→ DeepSeek V3.2 / V4
  - 线性 × 全注意力：层间混合，不是层内叠加（KDA 层与 MLA/GQA 层交替）→ Kimi K3、Qwen3.8
- **补充第四轴（正在工程化）**：跨层 / 深度共享（YOCO、CLA、MiniCache：多层共用 KV）。DeepSeek-V4.1-Flash 的 `CSA2` 已用「跨层复用 global KV 与 Top-K 索引」把它落地，与稀疏、压缩叠加使用。

---

# 第二部分：三路线 × 五厂商 版本对照

| 厂商 | 压缩路线（缩每 token 体积） | 稀疏路线（省保留 / 读取） | 线性路线（消增长缓存） | 最新主力 |
|------|------|------|------|------|
| **DeepSeek** | V2 `MLA` → V3 `MLA+MoE` | V3.2 `DSA` → V4 `CSA+HCA` | 无（V4.1-Flash 用 `SWA` 滑窗，非线性） | V4.1-Flash（2026.09，SWA+CSA2+跨层复用）/ V4-Pro（1M ctx） |
| **GLM 智谱** | GLM-5 `MLA` + Muon Split | GLM-5.2/5.3 `DSA` → GLM-5.4 `DSA` | GLM-5.3-Flash `KDA` | GLM-5.4（2026，Loop Transformer + DSA，无线性） |
| **Kimi 月之暗面** | K2/2.5/2.6 `MLA` → K3 `Gated MLA`（24 层） | K3.1 给这 24 层加 `DSA` | K3/K3.1 `KDA`（69 层） | K3.1 Pro（2026.10，线性+压缩+稀疏三轴） |
| **Qwen 阿里** | 从未用 MLA（Qwen3 起是 `GQA`） | Qwen3.8 `QSA`/`GQA` → Qwen4 `QSA`（1/4 层） | Qwen3-Next→3.5→3.8 `GDN` → Qwen4 `GDN`（3/4 层） | Qwen4-Max（2026.11，GDN+QSA） |
| **MiniMax** | M2 `GQA` → M4 `MQA`（共享 KV，粗粒度，非 MLA 低秩） | M3 `MSA` → M4 `MSA2` | MiniMax-01/M1 `Lightning`（M2 起弃用） | M4（2026.12，纯稀疏，无线性） |

> 注：压缩这一列把 GQA 也算进来，因为它和 MLA 是同一根轴（都在「缩每 token 体积」）。

## 最新旗舰版本三轴速查（2026 末）

| 模型 | 线性 | 稀疏 | 单 token 压缩（MLA 式潜变量） | 额外结构 | 定位 |
|------|:---:|:---:|:---:|------|------|
| **Qwen4-Max**（2.4T，2026.11） | ✅ GDN 3/4 层 | ✅ QSA 1/4 层 | ❌ 无（GDN 固定态 + QSA 块稀疏，非低秩） | Gated Residual 四路残差 | 线性 + 稀疏 |
| **GLM-5.4**（2026） | ❌ 无 | ✅ DSA | ◑ 承自 DSA/MLA 血统，本代无新增 | Loop Transformer（28 层循环复用、索引复用） | 稀疏 + 循环深度 |
| **Kimi K3.1 Pro**（2026.10） | ✅ KDA 69 层 | ✅ DSA（加到 24 个注意力层） | ✅ Gated MLA 24 层（真·低秩 latent） | AttnRes | 线性 + 压缩 + 稀疏（三轴全占） |
| **DeepSeek V4.1 Flash**（2026.09） | ❌ 无 | ✅ CSA2 + 前 2 层 SWA | ✅ CSA2 压缩 KV（latent + 跨层复用） | Causal-Encoder-Decoder、单趟 mHC | 稀疏 + 压缩 + 跨层复用 |
| **MiniMax-M4**（2026.12） | ❌ 无 | ✅ MSA2（16-token 块，选 128 块≈2048 token） | ◑ MQA 共享 KV（粗粒度，非低秩） | MFlashKV（KV 卸载 SSD）、2 层 lookahead | 纯稀疏 + MQA 式压缩 |

> 关键区分：「线性 + 稀疏」只精确描述 **Qwen4 / Kimi K3.1**；GLM-5.4、DeepSeek V4.1、MiniMax-M4 都**没有线性层**，是「稀疏（+压缩）」为主。而「单 token 低秩压缩」这条 MLA 特征——**Kimi（Gated MLA）与 DeepSeek（CSA2 latent）保留，Qwen 用 GDN/QSA 替代，GLM 是继承、MiniMax 只做到 MQA 粒度**。

## 每家演进轨迹（一句话一条）

- **DeepSeek**：`GQA → MLA(V2) → MLA+MoE(V3) → +DSA(V3.2) → CSA+HCA(V4) → SWA+CSA2+跨层复用(V4.1-Flash)` —— 始终在压缩血统上叠稀疏，最「纯种 MLA 派」，且不引入线性层。
- **GLM**：`GQA(4/4.5/4.6) → MLA(5) → DSA(5.2/5.3) → KDA+DSA(5.3-Flash) → DSA+Loop(5.4)` —— 中途补上 MLA，再稀疏、再线性，最新用 Loop Transformer 换「免费加深」，路径最「补课」。
- **Kimi**：`MLA(K2/2.5/2.6) → KDA+GatedMLA(K3) → KDA+GatedMLA+DSA(K3.1)` —— MLA 起家，转向「线性为主 + MLA 保底 + 稀疏」三轴叠加。
- **Qwen**：`GQA(Qwen3) → GDN混合(3-Next) → GDN+QSA/GQA(3.8) → GDN+QSA(Qwen4)` —— 从未走 MLA，从 GQA 直接跳到线性 + 稀疏混合。
- **MiniMax**：`Lightning混合(01/M1) → GQA(M2) → MSA(M3) → MSA2+MQA(M4)` —— 线性起家却中途放弃，M3/M4 走纯稀疏 + MQA 粗压缩，五家里唯一始终不碰 MLA。

---

# 第三部分：历史发展进程

| 阶段 | 时间 | 标志事件 |
|------|------|---------|
| **GQA 时代** | 2023 – 2024 上半 | 全行业 GQA 标配；KV Cache 压缩靠「减 head」 |
| **MLA 诞生** | 2024.05 | DeepSeek-V2 提出 MLA，低秩压缩 + 解耦 RoPE，性能反超 MHA |
| **MLA 扩散验证** | 2024.12 – 2025 | DeepSeek-V3（MLA+MoE+MTP）规模化；Kimi K2（2025.07）、GLM-5（2026.02）跟进 MLA |
| **稀疏注意力登场** | 2025 下半 | NSA 论文（2025.02）→ DeepSeek-V3.2-Exp 落地 `DSA`（2025.09）；MiniMax-01 早用 Lightning |
| **线性 / 混合爆发** | 2025.09 – 2026 | Qwen3-Next 首创 `GDN` 3:1 混合（2025.09）；Kimi Linear（KDA+MLA）；GLM-5.3-Flash `KDA+DSA` |
| **全线混合 + 百万上下文** | 2026 | DeepSeek V4 `CSA+HCA` / V4.1-Flash `SWA+CSA2`；Kimi K3.1 `KDA+GatedMLA+DSA`；Qwen4 `GDN+QSA`；GLM-5.4 `Loop+DSA`；MiniMax-M4 `MSA2`；全部冲 1M ctx |

## 三条规律（本质结论）

1. **起点两极**：DeepSeek、Kimi 从**压缩（MLA）**起家；Qwen、MiniMax 从**GQA / 线性**起家；GLM 半路补 MLA。所以「是不是 MLA 派」从一开始就分了两拨。
2. **收敛同向**：无论起点如何，2026 全都在做**「线性层 + 稀疏/全注意力」混合**——压缩、稀疏、线性三条轴被组合使用，没有一家是单条路线。
3. **组合的演进顺序**普遍是：`压缩 → 压缩+稀疏 → 再加线性`。先解决「每个 KV 多大」，再解决「读几个」，最后用线性层处理「要不要按 token 存」。

> ⚠️ 说明：2026 年这些模型迭代极快，个别 Flash / 小尺寸版本的层配比和确切发布日期可能微调，具体以各家官方技术报告 / 模型卡为准。

## 三轴选型：线性是否必要？各轴的边界与最优场景

**一句话结论**：不是「线性不必要、稀疏+压缩更好」，而是——**稀疏+压缩是保证质量与工程成熟度的「主力底座」；线性是唯一能把 KV Cache 从 O(L) 降到 O(1) 的「加速器」，非必需，但只在极致内存/吞吐场景作为混合的一环使用。**

### 为什么「线性少」≠「线性差」（三条原因）

1. **质量**：纯线性会掉点（有限状态存不下全部历史），必须配全/稀疏注意力补精度——所以它只能当**配角，不能当主角**（Qwen4 = 3 GDN + 1 QSA，Kimi = 69 KDA + 24 MLA/DSA，纯线性从不单独出现）。
2. **场景**：它只在最吃内存/吞吐的地方（Flash 效率型号、1M 流式）才划算，门槛高、不普适。
3. **工程路径依赖**（最易忽略）：换线性 = 重建 serving / 内核 / prefix-cache 栈，沉没成本高；而稀疏+压缩可直接复用现有 MLA 基础设施。**「没采用」很大程度是「迁移成本高」，不等于「效果差」。**

反例佐证：MiniMax M1 用线性，**M2 又退回纯 GQA**，之后才转稀疏——说明纯线性在旗舰质量线上顶不住；GLM 的 KDA 只放在 5.3-**Flash** 小号，旗舰 5.3/5.4 是纯 DSA。

### 选型判据表（按目标挑轴）

| 目标 | 稀疏 + 压缩 | 线性 |
|------|------|------|
| 长上下文**精确召回**（检索/代码/推理） | ✅ 优（选中块上精确注意力） | ⚠️ 弱（有限状态丢细节） |
| **O(1) 内存 / 极端吞吐 / 流式** | ❌ 仍 O(L) 存储（可 offload 到 SSD） | ✅ 优（固定状态，不增长） |
| **工程成熟度**（serving / prefix cache / 内核） | ✅ 成熟（vLLM/SGLang 原生） | ⚠️ 复杂（混合内核、缓存难管） |
| **旗舰质量下限** | ✅ 高 | ⚠️ 需混全注意力才达标 |

### 一句话判据

> 只要 KV Cache 仍允许随长度增长（哪怕堆 SSD），线性就**非必需**；一旦要真正去掉这种增长（无限流式、极致成本），就**绕不开**线性。所以「稀疏+压缩更普适」对，「线性不必要」则过头——需要 O(1) 时没有别的轴能替代它。

---

# 第四部分：MLA 章节论文优先级排序

基于**对 MLA 机制的原创性贡献、思想突破性、工业落地价值**三个维度，将 Awesome-LLM-Inference 中 MLA 章节的 14 篇论文/项目按 **MLA 理论演进 → MLA 生态迁移 → MLA 工程落地** 三大脉络分为三级。

> 该章节是 Awesome-LLM-Inference 中唯一以**单一架构创新**命名的专题，反映了 MLA 已成为大模型注意力机制的新范式。14 篇作品构成 DeepSeek 全栈工程能力（算法-算子-通信-存储）的完整剖面。

## 一、必读（6 篇）— MLA 奠基 / 思想突破 / 工业落地标杆

| 序号 | 论文/项目 | 时间 | 类型 | 机构 | 理由 |
|:---:|------|:---:|:---:|------|------|
| 1 | **DeepSeek-V2** | 2024.05 | 论文 | DeepSeek-AI | **MLA 的原始论文**，提出低秩 KV 联合压缩 + 解耦 RoPE，KV cache 减少 93.3% 同时性能反超 MHA，是后续所有 MLA 工作的源头 |
| 2 | **DeepSeek-V3 Technical Report** | 2024.12 | 论文 | deepseek-ai | MLA 在 **671B 参数 / 14.8T tokens** 规模上的工业级验证，引入 MTP（多 token 预测）、FP8 训练、DualPipe 等工程优化，证明 MLA 可大规模落地 |
| 3 | **DeepSeek-NSA** | 2025.02 | 论文 | deepseek-ai + PKU | **ACL 2025 最佳论文**，提出原生可训练 + 硬件对齐的稀疏注意力，与 MLA **正交互补**（MLA 压缩 KV 表示，NSA 选择参与计算的 KV），解码 11.6× 加速且性能反超全注意力 |
| 4 | **TransMLA** | 2025.02 | 论文 | PKU + 小米 | **NeurIPS 2025 Spotlight**，构造性证明 MLA 表达能力严格强于 GQA，并提出 RoRoPE + FreqFold + BKV-PCA 的 GQA→MLA 迁移方案，转换后直接兼容 DeepSeek 推理生态 |
| 5 | **MHA2MLA** | 2025.02 | 论文 | 复旦大学 | **ACL 2025**，首个 MHA→MLA 迁移方案，提出 partial-RoPE 贡献度分析 + 联合 SVD 初始化，仅需 0.6%~1% 预训练数据即可恢复性能，与 KV 量化叠加可达 96.87% 压缩 |
| 6 | **FlashMLA** | 2025.02 | 代码仓库 | deepseek-ai | MLA 的**官方算子实现**，H800 上达 660 TFlops，支持 FP8 KV cache 与稀疏注意力，是 MLA 从论文走向生产级性能的关键工程 |

### 核心阅读路径

```
DeepSeek-V2 → DeepSeek-V3 → DeepSeek-NSA
(MLA 奠基)    (规模验证)     (稀疏化互补)
                                ↓
                TransMLA ← MHA2MLA
                (GQA→MLA)   (MHA→MLA)
                    ↓
                FlashMLA
                (算子落地)
```

### 三条主题阅读路线

#### 路线 1：MLA 演进脉络（3 篇）

适合人群：想理解 MLA 从提出到规模化的完整演进。

```
阅读顺序：
  DeepSeek-V2 → DeepSeek-V3 → DeepSeek-NSA

路线特点：
  从 MLA 的原始定义（低秩 KV 压缩 + 解耦 RoPE）
  → 在 671B 规模上的工程化验证（FP8、MTP、DualPipe）
  → 与稀疏注意力 NSA 的正交叠加（DSA = NSA 工程化版）
  → 完整覆盖 "架构定义 → 规模验证 → 稀疏化扩展" 的演进链
```

| 顺序 | 论文 | 核心看点 |
|:---:|------|---------|
| 1 | **DeepSeek-V2（必读）** | 低秩 KV 联合压缩 $c_t^{KV} = W^{DKV} h_t$，解耦 RoPE 解决位置编码与矩阵吸收的冲突，KV cache 压缩 93.3% |
| 2 | **DeepSeek-V3（必读）** | 671B MoE + MLA 的工业级实践，FP8 训练 + MTP + DualPipe 三大工程优化协同 |
| 3 | **DeepSeek-NSA（必读）** | 三分支稀疏（压缩-选择-滑窗）+ 硬件对齐内核，原生可训练破解"理论加速≠实测加速"困局 |

#### 路线 2：MLA 生态迁移（2 篇）

适合人群：已有 MHA/GQA 预训练模型，想低成本迁移到 MLA 享受推理红利。

```
阅读顺序：
  MHA2MLA → TransMLA

路线特点：
  从 MHA→MLA 的 SVD 初始化 + partial-RoPE 迁移
  → GQA→MLA 的 RoRoPE + BKV-PCA 迁移（理论证明 MLA 严格强于 GQA）
  → 理解两种迁移范式的技术差异与适用场景
```

| 顺序 | 论文 | 核心看点 |
|:---:|------|---------|
| 1 | **MHA2MLA（必读）** | 2-norm 贡献度选择保留哪些 RoPE 频率，联合 SVD 初始化上下投影矩阵，仅需 0.6%~1% 数据微调 |
| 2 | **TransMLA（必读）** | 构造性证明 GQA ⊂ MLA；RoRoPE 把位置信息聚合到单 Head，FreqFold 折叠相邻频率维度，BKV-PCA 对激活做均衡低秩近似 |

#### 路线 3：MLA 算子工程（1 篇）

适合人群：关注 MLA 在 GPU 上的高效实现与生产部署。

```
阅读顺序：
  FlashMLA

路线特点：
  MLA 官方算子库
  → 稀疏 + 稠密两类内核，支持 FP8 KV cache
  → 理解 MLA 矩阵吸收（Absorb）机制如何转化为 GPU 内核优化
```

## 二、补充（4 篇）— 生态扩展 / 工程支撑 / 系统视角

| 序号 | 论文/项目 | 时间 | 类型 | 机构 | 理由 |
|:---:|------|:---:|:---:|------|------|
| 7 | **DeepSeek-R1 Technical Report** | 2025.01 | 论文 | deepseek-ai | R1 模型沿用 MLA 架构，但报告重点在 RL（GRPO + 冷启动 + 拒绝采样），对 MLA 本身无新增内容，作为 MLA 在推理模型上的应用案例补充 |
| 8 | **X-EcoMLA** | 2025.03 | 论文 | AMD | **COLM 2025**，第三种 MHA→MLA 迁移方案，用 SVD 初始化 + 大 teacher 知识蒸馏 + DPO 三件套，6.4×~10.6× 压缩近乎零损失，与 MHA2MLA/TransMLA 形成迁移方法对比谱系 |
| 9 | **DeepEP** | 2025.02 | 代码仓库 | deepseek-ai | 专家并行 All-to-All 通信库，0 SM 占用实现计算-通信重叠，支撑含 MLA 的 MoE 模型（V3/R1）训练与推理，是 DeepSeek 工程栈通信层核心 |
| 10 | **推理系统概览（博客）** | 2025.03 | 博客 | deepseek-ai | DeepSeek 官方对 V3/R1 推理系统的顶层说明，串联 EP 部署、双 batch 重叠、三层负载均衡，是理解 MLA 如何嵌入完整推理栈的**系统视角入口** |

### 补充篇主题阅读路线

#### 路线 4：MLA 迁移方法对比（3 篇）

适合人群：想横向对比三种 MHA/GQA→MLA 迁移方案的技术路线与适用场景。

```
阅读顺序：
  MHA2MLA（必读）→ TransMLA（必读）→ X-EcoMLA

路线特点：
  从 MHA→MLA 的 partial-RoPE + SVD 路线
  → GQA→MLA 的 RoRoPE + PCA 路线（理论最强）
  → MHA→MLA 的 SVD + 蒸馏 + DPO 路线（压缩比最激进）
  → 三种方法各有侧重，构成完整的迁移方法谱系
```

| 顺序 | 论文 | 核心看点 |
|:---:|------|---------|
| 1 | **MHA2MLA（必读）** | 数据效率最高（<1% 数据），partial-RoPE 贡献度分析 head-wise 自适应 |
| 2 | **TransMLA（必读）** | 理论最严（GQA ⊂ MLA 证明），转换后直接兼容 DeepSeek 推理生态，压缩率最高（93%） |
| 3 | **X-EcoMLA** | 压缩比最激进（6.4×~16×），用大 teacher 的 dark knowledge 弥补压缩损失，工程成本最低（70~140 GPU 小时） |

#### 路线 5：MLA 工程栈系统视角（2 篇）

适合人群：想理解 MLA 如何与 MoE 通信、负载均衡、系统调度协同工作。

```
阅读顺序：
  DeepEP → 推理系统概览（博客）

路线特点：
  从 MoE 专家并行通信库的工程实现
  → 到 DeepSeek 官方对完整推理系统的顶层说明
  → 理解 MLA 在 EP 部署、双 batch 重叠、三层负载均衡中的角色
```

| 顺序 | 论文/项目 | 核心看点 |
|:---:|------|---------|
| 1 | **DeepEP** | 高吞吐低延迟 All-to-All 内核，0 SM 占用实现计算-通信重叠，支持 EP2048 规模 |
| 2 | **推理系统概览（博客）** | Prefill EP32 / Decode EP144 部署配置，双 batch 重叠掩盖通信，三层负载均衡（Prefill/Decode/Expert-Parallel） |

#### 时间有限推荐（3 篇）

从补充篇中选最有代表性的：

| 推荐 | 论文/项目 | 理由 |
|:---:|------|------|
| 1 | **DeepSeek-R1 Technical Report** | MLA 在推理模型上的应用案例，与 V3 对照阅读 |
| 2 | **X-EcoMLA** | 第三种迁移方案，补全迁移方法对比谱系 |
| 3 | **推理系统概览（博客）** | 系统视角，快速理解 MLA 在完整推理栈中的定位 |

## 三、非必要（4 篇）— 与 MLA 关联度低 / 纯基础设施

> 这四个项目虽列于 MLA 章节，但实为 DeepSeek 开源周的通用基础设施，与 MLA 机制本身无直接技术关联，对理解 MLA 帮助有限。建议在「Multi-GPUs/Multi-Nodes Parallelism」「GEMM/Tensor Cores」等章节交叉阅读。

| 序号 | 项目 | 时间 | 类型 | 与 MLA 关联度 | 理由 |
|:---:|------|:---:|:---:|:---:|------|
| 11 | **DualPipe** | 2025.02 | 代码仓库 | 间接 | 双向流水线并行算法，解决 PP 气泡与计算-通信重叠，属训练并行策略层，与 MLA 算子无直接关系，应去「Multi-GPUs Parallelism」章节 |
| 12 | **DeepGEMM** | 2025.02 | 代码仓库 | 间接 | FP8/FP4/BF16 GEMM 库 + MoE 融合 + MQA 打分内核，是底层计算原语，支撑 MLA 的矩阵运算但不针对 MLA |
| 13 | **EPLB** | 2025.02 | 代码仓库 | 间接 | 专家并行负载均衡器，层级/全局两种策略复制专家到 GPU，属 MoE 部署优化层，与 MLA 无直接技术关联 |
| 14 | **3FS** | 2025.02 | 代码仓库 | **无关** | 分布式文件系统，提供 6.6 TiB/s 聚合读吞吐，是独立存储基础设施，与 MLA 注意力机制无任何技术关联 |

### 非必要篇说明

这四个项目对理解 MLA 本身价值有限，但在 DeepSeek 全栈工程能力中各有定位：

```
计算层：DeepGEMM（矩阵原语）  ← 支撑 MLA 的投影矩阵运算
通信层：DeepEP（专家并行）    ← 间接支撑含 MLA 的 MoE 模型
并行层：DualPipe（流水线）    ← 训练并行策略，与 MLA 解耦
存储层：3FS（文件系统）       ← 完全独立的基础设施
```

若关注 DeepSeek 完整工程栈，可结合「推理系统概览博客」一并阅读；若仅关注 MLA 机制本身，可跳过。

## 总览

```
必读    ██████ 6 篇   ── MLA 奠基 + 思想突破 + 工业落地，构建核心知识体系
补充    ████ 4 篇     ── 生态扩展 + 工程支撑 + 系统视角
非必要  ████ 4 篇     ── 与 MLA 关联度低，属通用基础设施
```

### 精简阅读建议

- **只读 3 篇**：DeepSeek-V2 → DeepSeek-NSA → TransMLA（覆盖 MLA 定义 + 稀疏化扩展 + 迁移理论）
- **只读 5 篇**：再加 DeepSeek-V3 → MHA2MLA（补全规模验证 + 迁移实践）
- **只读 6 篇**：补全 FlashMLA（覆盖 MLA 算子工程落地）
- **跟上 2025 前沿**：DeepSeek-NSA + TransMLA + MHA2MLA（三大 2025 突破性工作）

### MLA 知识体系构建建议

工业部署的最优解是**三层栈**，而非单点突破：

```
架构层：MLA（DeepSeek-V2/V3）           ── 低秩 KV 压缩，精度无损
稀疏层：NSA/DSA（DeepSeek-NSA）         ── 原生稀疏选择，与 MLA 正交叠加
迁移层：TransMLA / MHA2MLA / X-EcoMLA  ── 已有模型低成本升级为 MLA
```

### 与其他章节的交叉阅读

- **架构级 KV 缩减**：MQA / GQA（位于「IO/FLOPs-Aware Attention」章节）是 MLA 的前身，理解 GQA 有助于理解 MLA 的优势
- **KV Cache 调度**：PagedAttention / vLLM（位于「KV Cache Scheduling」章节）是 MLA 推理部署的内存管理基座
- **流水线并行**：DualPipe 应去「Multi-GPUs Parallelism」章节与 Ring Attention / Megatron-LM 对照阅读
- **GEMM 优化**：DeepGEMM 应去「GEMM/Tensor Cores」章节与 CUTLASS / MARLIN 对照阅读
