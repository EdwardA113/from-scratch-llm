# 从零构筑超小 GPT —— CPU-only 严格单变量实验存档

> **English**: A CPU-only (i5-10210U, no GPU), strictly single-variable ablation archive of ~1.35M-param
> GPTs trained from scratch on TinyStories. Headline results: (1) document-boundary attention masking
> **helps undertrained models (+1.8% @8k steps) but hurts trained-enough ones (−0.42% @16k steps)**, with
> a closed 2×2 attribution (EOS +0.43%, mask +0.42%); (2) a parameter-matched modern stack
> (RoPE+GQA+SwiGLU+RMSNorm) beats the classic GPT-2 stack by **−3.53% story-isolated loss** (paired
> bootstrap, 95% CI excludes 0). All claims carry confidence intervals; engineering discipline includes
> SHA256-bucketed splits, bit-exact resume tests, and adversarial mask verification. See `EXPERIMENTS.md`.
>
> **Keywords**: small language models · TinyStories · CPU training / CPU-only LLM · ablation study ·
> document-boundary attention masking (doc_mask) · cross-contamination · RoPE / GQA / SwiGLU / RMSNorm ·
> paired bootstrap · 8k/16k/32k-step training-amount scaling · story-isolated evaluation

> 依据 Sebastian Raschka《Build a Large Language Model (From Scratch)》(rasbt/LLMs-from-scratch)。
> 目的：验证在本机（无独显 CPU 笔记本）能否真正从零训练出可用的小语言模型，并用既有的融合经验检验"能否把两个个体合起来"。

## 定位与相关工作（2026-12-01 调研）

本仓库不打"首个发现"，打的是 **CPU 规模 × 严格单变量 × 统计严谨（CI 不跨 0 才算数）** 的执行质量：

- **`arshiafreen090/llm-from-scratch`**（GPU/11M，逐组件消融，"RoPE 贡献大头"）——与本仓库 TS-h 同题。
  差异：我们 CPU-only / 1.35M / state_dict 参数配平（+0.10%）/ 故事隔离口径 / 配对 bootstrap 显著性；
  他们逐组件拆开、规模更大。两者互补。
- **`zskyai/tiny-llm-ablation-lab`**——消融菜单相同，但截至调研日只有框架、未跑正式结果。
- **Ai2 Olmicro**（2026-12 发布，275M/450M/810M/1.4B/2.7B 五个全开源基座，含中间 checkpoint、
  训练数据与代码，主打"小算力可复现研究"，并验证了小规模实验结果可外推预测更大模型）——同方向
  标杆、尺度互补：本仓库是再小三个数量级（1.35M / CPU / 8k–32k 步）的"极限小算力"样本，结论
  是否随尺度保持，恰可用 Olmicro 这类 scaling ladder 检验。
- **doc_mask × 训练量反转**（8k 档赢 → 16k 档亏，2×2 归因闭环）：大模型侧文献（Ding et al. 2024、
  Llama-3 技术报告、arXiv 2512.14427 等）口径均为"mask 有益或中性"，未检索到在小模型上报告该
  交互效应的工作——这是本仓库目前独有的一条。
- 其余 TinyStories CPU 仓库（MicroMind、tiny-llm、FlashLM 等）为展示型项目，无受控变量设计。

权重不进 git 历史；TS 系与 P0/P1 系全部 checkpoint 见 GitHub Release 附件。数据（TinyStories /
WikiText-2 衍生）用 `scripts/prepare_data.py`、`scripts/tiny_prepare.py` 复现。

## 一、硬件账（实测，非估算）

| 项 | 值 |
|---|---|
| CPU | Intel i5-10210U，4C8T，2.1 GHz（2019 低压 U） |
| GPU | 无独显，Intel UHD，无 CUDA |
| 内存 | 16.5 GB 物理 / commit 上限 15.8 GB |
| 训练框架 | torch 2.14.0+cpu，4 线程 |

**吞吐实测（`scratch/bench2.py`）**——决定可行性的不是参数量，是词表大小：

| 配置 | 参数 | tok/s | 10 epoch |
|---|---|---|---|
| char 级 V=65 | 0.83M | 10,860 | 0.63 h |
| 小 BPE V=4096 | 1.34M | 1,949 | 3.5 h |
| BPE V=32768 | 5.01M | 244 | 27.8 h |
| BPE V=50257（书里原版 GPT-2 small） | 124M | 未跑完（单步 >35 s） | 不可行 |

瓶颈是输出层 `B×T×V` 的 softmax：V 从 65 涨到 32768，参数只多 6 倍，速度慢 44 倍。

## 二、实际配置

- 分词：**char 级，V=129**（高频 128 字符 + unk，覆盖 99.97% 字符出现量；WikiText-2 混有德/法语 unicode，全收会让 V 涨到 1118）
- 数据：WikiText-2 raw，训练取前 3,000,000 字符，验证集 1,145,909 字符（214 MB 级内存，无压力）
- 架构：pre-LN、GELU FFN、causal self-attention、tied embedding，d=128 / L=4 / H=4 / block=256
- 参数量：**842,624**（含解绑后的 lm_head 副本时 859,136）
- 训练：AdamW lr 1e-3、cosine + warmup、grad clip 1.0、batch 16×256、600 步/epoch、8 epoch
- **state_dict 键名与 HF `GPT2LMHeadModel` 完全一致** → 可直接进 mergekit 流水线
- 单个体耗时：约 29 分钟（1751 s）

## 三、个体考卷（同一 held-out 切片，64×256 token，seed 固定）

**跨分词体系必须看 bits/char，不能直接比 ppl**（`bpc = val_loss / ln2 / (每 token 字符数)`）。BPE 的 ppl 天然高出两个数量级，因为每个 token 装的信息更多。

| 个体 | 来历 | 参数 | val_loss | ppl | bits/char | 判定 |
|---|---|---|---|---|---|---|
| **P0-a** | 随机初始化 seed=1，语料 A 段 | 859K | 1.5782 | 4.85 | 2.277 | 健康 |
| **P0-b** | 随机初始化 seed=2，语料 A 段 | 859K | 1.5616 | 4.77 | 2.253 | 健康 |
| **P0-c** | 继承 P0-a，续训语料 A 段（seed=3, lr 4e-4） | 859K | 1.5129 | 4.54 | 2.183 | 健康 |
| **P0-d** | 继承 P0-a，续训语料 B 段（3–6M，seed=4） | 859K | 1.5012 | 4.49 | 2.166 | char 级最优 |
| **P1** | SLERP(P0-a, P0-b)，t=0.5 | 859K | **3.8559** | **47.27** | **5.563** | **崩坏** |
| **P1c** | SLERP(P0-a, P0-c)，t=0.5 | 859K | 1.5434 | 4.68 | 2.227 | 合格，无增益 |
| **P1d** | SLERP(P0-c, P0-d)，t=0.5 | 859K | 1.4995 | 4.48 | 2.163 | 合格，微弱增益 |
| **P1-bpe** | 小 BPE V=4096，独立训练 seed=11 | 1.87M | 4.9930 | 147.37 | 2.052 | 曾为本代最优 |
| **TS-a** | TinyStories V=2048，SHA256 分桶，8000 步 / 33.8 tok-per-param | 1.35M | 2.2656 | 9.64 | 0.895 | 基线 |
| **TS-b** | 同 TS-a，训练量翻倍到 16000 步 / 67.6 tok-per-param | 1.35M | **2.0882** | **8.07** | **0.825** | **bpc 最优** |
| **TS-c** | 同 TS-a 配方，但数据加 `<eos>` 故事边界（8000 步） | 1.35M | 2.3221 | 10.20 | 0.918 | 会停笔（80%），bpc 略差 |
| **TS-d** | 同 TS-c，唯一变量＝开文档级注意力掩码 `--doc_mask`（8000 步） | 1.35M | 2.4735 | 11.86 | 0.978 | 切片口径变差属预期；**故事隔离口径最优同代**（见下节） |
| **TS-e** | 同 TS-d 全配方，唯一变量＝**形状**：d96/L8 深窄（参数配平 0.97×） | 1.31M | 2.4919 | 12.10 | 0.985 | **深窄全线更差**：故事隔离 2.3308、停笔 0%、耗时 1.53× |
| **TS-f** | 对齐 TS-b 的 16k 步档，但用 EOS 数据 + `--doc_mask` | 1.35M | （切片口径对 mask 模型无效） | — | — | 故事隔离 **2.0583**；对 TS-b **显著差 +0.85%**（CI 不跨 0）；停笔 90% |
| **TS-g** | 对齐 TS-b 的 16k 步档，EOS 数据、不开 mask（补齐 16k 档 2×2） | 1.35M | — | — | — | 故事隔离 **2.0497**；EOS 代价仅 +0.43%（CI 不跨 0）；停笔 96.7% |
| **TS-h** | modern 架构（RoPE+GQA+SwiGLU+RMSNorm），参数量配平 +0.10% | 1.35M | — | — | — | 故事隔离 **1.9772**，对 TS-g −3.53%（CI 不跨 0），**破全系纪录** |
| **TS-i** | TS-h 训练量续推 16k→32k | 1.35M | — | — | — | 故事隔离 **1.9008**，对 TS-h −3.86%（CI 不跨 0），**再破纪录，训练量未饱和** |
| **TS-h-s23** | TS-h 同配方仅换 seed 23（seed 稳定性复核） | 1.35M | — | — | — | 故事隔离 **1.9691**，对 TS-h −0.41%（CI 不跨 0）：TS-h 结论 seed 稳定 |

> **切片口径对 TS-d 不公平**：验证切片是连续 256-token 窗口，平均跨 1 个以上故事边界。TS-d 被训练成不许跨故事看上下文，遇到这种窗口只能"看不到"，所以分数必降。比较 TS-c/TS-d 必须用**故事隔离口径**（`scripts/eval_by_story.py`：按 `<eos>` 切篇、逐篇前向、token 加权 CE，2128 篇 / 412,157 个预测位）：TS-a 2.2111、TS-b 2.0408、TS-c 2.2693、TS-d **2.2281**、TS-e **2.3308**（深窄对照）、TS-f **2.0583**（16k 档，见再下节）、TS-g **2.0497**、TS-h **1.9772**（modern，破纪录）、TS-i **1.9008**（32k，再破纪录）、TS-h-s23 **1.9691**（seed 23 复核）。

> bpc 统一按每 token 3.65 字符换算。早期记录的 0.916 / 0.844 是按 3.5 字符/token 算的，两种口径差约 2%，不影响任何结论。

char 级随机基线 ln(129) = 4.86；BPE 随机基线 ln(4096) = 8.32。两者都远低于各自基线。

**BPE 版本的生成样例**（同一 prompt；这是它最直观的胜利）：

> "The history of the British fleet , with the British Empire , and was a slight of the fleet . The maintenance of the battle and the Brone . After the Germans had been a fuel to be…"

对照 char 级最优（P0-d）：

> "The history of the Australian Familie 's chartering . The MacLeod of Manter was mercribed to the simple a frondnal renational ."

char 级的"词"是伪造的拼写（`mercribed`、`frondnal`），BPE 级是真实的英文短语（`British Empire`、`the maintenance of the battle`）。

## 四、融合结论（本代最重要的产出）

**跨 seed 融合（P1）失败，loss 翻 2.5 倍，生成退化为 `tttttede thien tffffffttidemeo`。**
根因：两个个体只是架构相同，**随机初始化不同 → 神经元排列不同（permutation symmetry）→ 不在同一 loss basin**，线性插值直接把功能打散。这正是 Fisher 定理说的"merge 仅限同 base 同族"，"同架构"不等于"同族"。

**Re-Basin 复测（2026-12-01，`scripts/rebasin_p0.py`，明细 `evidence/rebasin_p0.json`）**：
按 Entezari(2110.06296)/Ainsworth(2209.04836) 的方法做激活匹配 + Hungarian 排列对齐
（残差流全局 128 维 + 逐层注意力头 4 维 + MLP 隐层 512 维，排列应用后 loss 逐位不变 ✓），
再测线性插值屏障：**朴素屏障 1.98 → 对齐后 1.45，只消掉 26.5%，远未归零**。
结论修正：P1 崩坏**主要不是排列错位**——跨 seed 独立训练的语言模型解完排列对称性仍不在同一盆地
（与 2404.06498"强连通证据不足"一致；Re-Basin 的零屏障结论来自视觉 ResNet，不外推到 LM）。
上述"同架构≠同族"的判据因此更硬：不是没对齐，是本来就不同 basin。

**同 base 融合（P1c）成功但无增益。**
P0-c 由 P0-a 权重初始化续训，两者同 basin，SLERP 后 loss 1.5434 落在双亲（1.5129 / 1.5782）之间——**能力被完整保全，但没有 1+1>2**。对小模型、同数据、短训练而言，融合的作用是"保底平均"，不是"增强"。猪肉分两锅炖再合，不会更香。

**多样性融合（P1d）也只换来 0.0004 的微弱增益。**
P0-c 训 A 段（0–3M）、P0-d 训 B 段（3–6M），两者都由 P0-a 初始化——这是"同 base + 不同数据"的理想对照组。P1d = SLERP(P0-c, P0-d) 得到 1.4995，仅优于最好的双亲 P0-d（1.5012）0.0004（0.03%），在评估噪声范围内。
原因不是"多样性融合理论不成立"，而是**这里的多样性太弱**：A/B 两段是同源同分布的相邻文本，各自学到的据本相同，互补空间几乎没有。要让多样性融合真正发力，需要分布上有差异的语料（例如代码 + 散文），而不是同一本书的不同页码。

**对后续的指令**：
1. 要融合，先造同 base 的后代（续训/不同数据配比/不同 lr），不要指望跨 seed 平均
2. 报分必须用同一 held-out 切片，不能只看命令退出码——本次 `mergekit-yaml` 退出码 0、产物 3.3 MB 非空，但个体已经死了
3. 验活三件套：参数非零（`|w|` 校验）+ held-out loss + 生成样例，缺一不可
4. 融合的增益上限由亲本间的**真实多样性**决定：同数据续训只能保底，不同分布才有互补；本代 A/B 段同源，所以增益为零

## 五、与书章节的对应

| 书章节 | 本项目 |
|---|---|
| 第 2 章 文本处理 | `scripts/prepare_data.py`（char 级 + 频次截断 + unk） |
| 第 3/4 章 注意力与 GPT 架构 | `scripts/train.py` 的 `CausalSelfAttention` / `Block` / `GPT` |
| 第 5 章 无标签预训练 | `scripts/train.py` 训练循环 + `logs/*.log` |
| 融合（书外） | `recipes/p0_slerp.yaml`、`recipes/p0c_slerp.yaml` |
| 考核（书外） | `scripts/evaluate.py`，产物 `evidence/exam_p0.json` |

## 六、复现

```bash
cd projects/from-scratch-llm

# char 级（V=129）：数据 → 双亲 → 同 base 后代 → 融合
python scripts/prepare_data.py            # 写 data/train_a.bin、train_b.bin、val.bin
python -u scripts/train.py --tag P0-a --seed 1 --epochs 8 --steps_per_epoch 600
python -u scripts/train.py --tag P0-b --seed 2 --epochs 8 --steps_per_epoch 600
python -u scripts/train.py --tag P0-c --seed 3 --epochs 8 --steps_per_epoch 600 \
       --init_from P0-a --lr 4e-4                                   # 同数据续训
python -u scripts/train.py --tag P0-d --seed 4 --epochs 8 --steps_per_epoch 600 \
       --init_from P0-a --lr 4e-4 --train_bin data/train_b.bin      # 换语料 B 段
PATH="projects/little-life/mergeenv/Scripts:$PATH" mergekit-yaml recipes/p0c_slerp.yaml models/P1c
PATH="projects/little-life/mergeenv/Scripts:$PATH" mergekit-yaml recipes/p0d_slerp.yaml models/P1d
python scripts/evaluate.py P0-a P0-b P0-c P0-d P1 P1c P1d

# 小 BPE（V=4096）：约 24 分钟，bpc 优于 char 级
python scripts/bpe_prepare.py
python -u scripts/train.py --tag P1-bpe --seed 11 --epochs 8 --steps_per_epoch 250 \
       --data_dir data_bpe --lr 1e-3
python scripts/evaluate.py --data_dir data_bpe --cpt 3.51 P1-bpe

# 书第 6 章：GPT-2 124M + 分类头微调（SMS spam）
python scripts/ch06_classify.py
```

融合配方注意：mergekit 需要 `config.json` 里有 `architectures: ["GPT2LMHeadModel"]`，`train.py` 现已自动写入。

## EOS 与停笔实验（TS-c）

原始 TinyStories 的 tokenizer 只有 `<pad>` 和 `<unk>`，故事之间直接拼接，模型不知道"故事结束"这个事件存在。TS-a/TS-b 写到两三百 token 后自己开新故事——这不是训练不足，是**结构性缺失**。

修复：逐故事编码后插入 `<eos>`（id=2），另建 `data_tiny_eos/`，旧数据原封不动。用同 TS-a 配方重训一个 TS-c。

| 指标 | TS-a（无 EOS） | TS-c（有 EOS） |
|---|---|---|
| 主动停笔率 | 0% | **80%** |
| 平均长度 | 152.5 词 | 90.8 词 |
| 4-gram 重复 | 0.003 | 0.003 |

**但学会停笔不等于内容变好。** 抽查的样例都在该结束处停下，停下之前的句子依然语义漂移、主谓错位、指代混乱。EOS 解决的是"知道何时停"，不是"讲得好"——后者是 1.35M 参数的容量问题。

顺带查清三件事：

1. `<eos>` 并不难学：EOS 位置 loss 1.1969，比正文 2.3714 还低，只占总 loss 的 0.2%。所以 TS-c 整体 loss 略高（2.3221 vs 2.2656）**不是** EOS 造成的。
2. 也**不是** tokenizer 的问题：新词表切分效率只差 +0.01%，内容实质一致，只是 id 整体 +1（多了 eos 插在 special 区）。
3. 真正的原因是**实验设计缺陷**：加 EOS 后训练集从 36,813,410 变成 36,669,575 tokens，总长度变化导致随机采样序列整体不同，两轮训练看到的 token 顺序并不一致。

要严格回答"EOS 标记本身的影响"，需要另建一份同 tokenizer、不插 EOS 的对照数据。现有证据足以支持"EOS 修复了停笔"，不足以支持"EOS 损害了语言建模"。

## 跨文档污染与文档隔离（TS-d）

`BinLoader` 从连续故事流里均匀随机取 256-token 块，实测平均每块跨 **1.38 个故事边界**，且没有文档掩码——模型被迫学会"看着上一篇的结尾去猜下一篇的开头"。这是读论文后唯一被结构性证实的缺陷（此前"容量不够""1,800 篇重复""语义漂移=文本退化"三条假设都已被数据推翻或降级）。

修法：不新建数据、不加 padding。从块内 `<eos>` 位置推出 doc id（`cum = cumsum(eos) - eos`，EOS 归属它结束的那一篇，下一个 token 起新 doc），构造 `doc_mask = 同篇 & 因果` 的布尔掩码传给 SDPA（有 mask 时 `is_causal=False`）。开关 `--doc_mask` 已进 `RESUME_KEYS`，防止带掩码/不带掩码的 checkpoint 互相续训。

对抗性验证（`scripts/test_doc_mask.py`，全项通过）：

- 改动文档 A，**文档 B 的 logits 逐位不变（max|Δ| = 0）**；关掉掩码时 max|Δ| = 9.3e-2 —— 缺陷确实存在且被彻底切断
- 文档内因果、B 内部注意力未被误屏蔽；真实块里 doc id 只在 eos 后递增
- 微基准开销 +4%；实跑 8000 步 TS-c 3569s → TS-d 3960s（+11%，掩码走的是非 flash 路径）

**结果（TS-c → TS-d，严格单变量）：**

| 指标 | TS-c | TS-d | 变化 |
|---|---|---|---|
| 故事隔离 loss / ppl | 2.2693 / 9.67 | **2.2281 / 9.28** | −1.8% loss，−3.9% ppl |
| 配对 bootstrap（2128 篇） | — | −0.0411 nats/token，95% CI [−0.0437, −0.0386] | 显著，1622 篇更好 / 506 篇更差 |
| 主动停笔率 | 80% | **90%** | +10pp |
| 平均篇幅 | 90.8 词 | **129.0 词** | +42% |
| 4-gram 重复 / 重开故事 | 0.003 / 0.00 | 0.004 / 0.00 | 基本持平 |

诚实的判读：**增益真实但温和**，没到预设的"loss 降 3%"门槛（实际 1.8%）。跨文档污染影响的位置本来就少（每 250 token 才一个边界），指望它翻盘不现实；它的价值在于"停笔之后还能多写 40% 的篇幅而不跑偏"，以及把一个已证实的缺陷从系统里删掉。另外它在切片口径上分数更差（2.4735 vs 2.3221）——这不是退步，是它不再利用跨故事上下文，而这个口径本身已经没有意义了。


## 深度对照（TS-e）：同预算加深，全线更差

问题来自 TinyStories 原文的结论「宽度管词义、深度管上下文一致性」——我们 TS 系的一致性一直不好，所以怀疑 4 层太浅。做法是把参数预算配平后**只换形状**：`d96/L8` 的 state_dict 参数 1,312,704，对 TS-d 的 1,350,400 是 0.97×（注意按 `parameters()` 会因 tied embedding 少算 196,608，得到 1,116,096 —— 这是错的配平法）。其余全同：seed 11、8×1000 步、lr 8e-4、`data_tiny_eos`、`--doc_mask`。

| 指标 | TS-d（d128/L4） | TS-e（d96/L8） | 判定 |
|---|---|---|---|
| state_dict 参数 | 1,350,400 | 1,312,704 | 0.97×，配平 |
| 故事隔离 loss / ppl | **2.2281 / 9.28** | 2.3308 / 10.29 | +4.61% loss，显著更差 |
| 按故事配对 bootstrap | — | +0.1026 nats/token，95% CI [0.0999, 0.1054] | 不跨 0，非噪声 |
| 逐篇胜负 | — | 2017 篇更差 / 111 篇更好（2128 篇） | 全面劣化 |
| 主动停笔率 | 90% | **0%** | 8k 步内根本没学会 `<eos>` |
| 训练耗时（8000 步） | 3960s | 6058s | **1.53×**（深度是串行的，时间买不到东西） |

**结论：在本机这一档（8k 步、V=2048 子集、CPU），深度不换收益，只换时间。** 宽度优先；原文的"深度管一致性"至少不适用于 1.3M 参数 8k 步这种规模。

限制：单 seed；只测了 8k 步档（16k 档 TS-f 未测深度）；`d96/4head` 的 head_dim 24 比 TS-d 的 32 窄，属"形状差异"的一部分而非纯深度；数据是 147k 篇子集。

## 16k 步档对照（TS-f）：doc_mask 收益没有随训练量放大

TS-b（16k 步、无 EOS 无 mask）故事隔离 **2.0408**（当时的全系最优；11-23 被 TS-h 1.9772 打破、12-02 被 TS-i 1.9008 再刷新，见 EXPERIMENTS.md §2a/§2b）；TS-f（16k 步、EOS+mask）**2.0583**，配对 bootstrap **+0.0174 nats、95% CI [0.0146, 0.0203]**、1288/2128 篇更差——**显著更差**。和 TS-d（8k 同配方 2.2281）比，2× 步数带来 −7.6%。

解读：8k 档 doc_mask 是单变量赢的（−1.8%），16k 档 TS-f 是 **EOS+mask 打包**，缺"仅 EOS 无 mask"对照，+0.85% 无法归因。EOS 位在故事隔离口径里近乎免费（近乎必中），跨有无-EOS 比 loss 还略有口径差。**下一步：TS-g（16k、EOS 数据、不开 mask）补齐 16k 档 2×2**——如果 TS-g ≈ TS-b，说明 mask 在 16k 档真的变拖累；如果 TS-g 也差，锅在 EOS。

生成侧：停笔 90%、restarts 0、rep4 0.004、均篇 107 词——健康，比 TS-b（没学过 `<eos>`，只能靠 token 上限硬停）更像"会写完"的模型。⚠ 测生成时 `gen_metrics.py` 必须 `--data_dir data_tiny_eos`，默认 `data_tiny` 词表无 eos_id，**停笔率会恒为 0**（假象，已踩过）。

---

## 七、本代已完成 / 剩余候选

已完成（2026-11-09 ～ 11-10，全部在本机 CPU 上）：

- char 级 5 个体（P0-a/b/c/d）+ 两组融合（P1c 同数据、P1d 多样性）
- 跨 seed 融合反例（P1），证明"同架构 ≠ 同族"
- 小 BPE V=4096（P1-bpe），bits/char 2.052
- **TinyStories V=2048（TS-a），bits/char 0.916，能写完整童话（11-12）**
- 书第 6 章分类微调（见 `models/GPT2-spam-cls/`、`evidence/ch06_spam.json`）

剩余候选：

- 书第 7 章指令微调（需 instruction-data.json，GitHub raw/jsdelivr 在本机被 SSL 重置，未取到；可换 HF 镜像上的等价数据集）
- 真多样性融合：一个亲本训英文散文、另一个训代码/数学，再由 P0-a 同 base 派生，检验"互补"是否真能增益
- BPE 词表继续放大到 8192/16384 的收益曲线（需先测吞吐）

---

## 工程纪律（对照 Eric Mey《Build a Tiny Language Model》Day 1–5）

这套教程的模型规格不算强（V=4096、10M token、ppl 5.9），真正值得抄的是流程。
下面每一条都已在本项目落地并实测，不是"计划做"。

| 纪律 | 落地方式 | 实测 |
|---|---|---|
| 验证集按内容分桶切分 | `tiny_prepare.py` 用归一化文本的 SHA256 取桶，同一篇故事永远在同一侧 | 取代原来"切尾部 2%"——TinyStories 模板化，按位置切会让验证集考自己的作业 |
| 数据指纹 | `tiny_prepare.py` 写 `FROZEN.json`（train/val/tokenizer/vocab 的 SHA256） | `preflight.py` 开训前校验，指纹变了就报 |
| 单 batch 过拟合 | `preflight.py` 固定 4 个窗反复背 150 步 | loss 4.8575 → **0.0035**（下降 99.9%） |
| 完整 checkpoint | `train.py` 存权重 + AdamW 优化器状态 + 步数 + numpy/torch 双 RNG + 数据指纹 | 见下 |
| 原子写入 | 临时文件 + `os.replace`，每个 eval 点落盘 | 写一半不会顶掉上一个好档 |
| 严格 resume | `--resume` 校验配方字段与数据指纹，不符就 `SystemExit` | 改 `lr` 后续训被拒：`--resume 拒绝：这些设置与存档不符 ['lr']` |
| 续训无损一致性 | `test_resume.py`：400 步连续 vs 200 步存档再续 | 最终权重**逐位相同**，最大偏差 `0.000e+00`，loss 偏差 0 |
| 逐 epoch 落盘 | `ch06_classify.py` 每个 epoch 存 adapter + 优化器 + RNG | 修掉"epoch 3 被打断就全丢"的根因 |
| unigram baseline | `unigram_baseline.py`（训练集频率 +1 平滑，不看上下文） | 见下 |

### unigram baseline：模型到底比"背字频"强多少

Eric Mey 的判据是 trained ≤ 0.70 × unigram。

| 模型 | 均匀 | unigram | 模型 | 比值 | bits/char 改善 |
|---|---|---|---|---|---|
| P0-d（char, V=129） | 4.860 | 3.170（ppl 23.8） | 1.5012 | **0.474 ✅** | 4.57 → 2.166（−52.6%） |
| P1-bpe（V=4096） | 8.318 | 6.871（ppl 964） | 4.9930 | 0.727 ❌ | 2.824 → 2.052（−27.3%） |
| **TS-a（TinyStories V=2048, 8000步）** | 7.625 | 5.964（ppl 389） | 2.2656 | **0.380 ✅** | 2.41 → **0.916（−62.0%）** |
| **TS-b（同上, 16000步）** | 7.625 | 5.964（ppl 389） | 2.0882 | **0.350 ✅** | 2.41 → **0.844（−65.0%）** |

结论比数字本身重要：**BPE 的 bpc 优势主要来自输出空间更小，不是学到了更多上下文。**
按相对词频的改善看，char 模型（−52.6%）反而学得更多。

但 **TS-a 换掉了这个结论的前提**：同样是 BPE、同样量级，只要数据干净 + 词表降到 2048 + 训练量喂饱，
相对改善就从 −27.3% 拉到 −62.0%。真正的杠杆是**数据和 V=2048**，不是分词方式本身。
还说明 4096 词表配 86 万 token 明显开大了——支持 TinyStories 走 V=2048。

### 复现命令

```bash
# 开训前预检（数据完整性、单 batch 过拟合、存档往返、生成）
python scripts/preflight.py --data_dir data --train_bin data/train_b.bin

# 续训无损一致性
python scripts/test_resume.py

# 词频基线
python scripts/unigram_baseline.py --train_bin data/train_b.bin --val_bin data/val.bin \
    --vocab 129 --model_loss 1.5012
```

