# Changelog

## v1.1 — 2026-12-09

**modern 架构收官 + seed 复核**

- 新 checkpoint：**TS-i**（modern RoPE+GQA+SwiGLU+RMSNorm @ 32k 步，story-iso **1.9008**，全系纪录，训练量未饱和）；**TS-h-s23**（TS-h 同配方 seed 23 复跑，story-iso **1.9691**）
- **TS-h-s23 seed 复核**：对 TS-h −0.0082 nats（−0.41%），CI95 [−0.0109, −0.0054]；对 TS-g −3.93%（CI 不跨 0）——modern 对 legacy 的优势在第二 seed 完整复现，**TS-h 结论 seed 稳定**
- EXPERIMENTS.md 新增 §2c（seed 复核）；开放问题"单 seed"按实证更新；下一步候选按已完项销账
- README 修正过期总账："TS-b 2.0408 至今全系最优" → TS-h 1.9772（11-23）→ TS-i 1.9008（12-02）；个体考卷表补齐 TS-g/h/i/h-s23
- 论文笔记 10 篇：`evidence/papers_notes.md`（merge 判据/任务向量/模型汤等，口径已吸收进 §2a 解读）

## v1.0 — 2026-11-23

- TS-a~h + P0/P1 全系 checkpoint 存档（16 枚 zip：P0-a~d、P1-bpe/P1/P1c/P1d、TS-a~h）
- 三大结论：欠训→训足（−7.6%）、EOS 净赚（+0.43% 换停笔 0→96.7%）、doc_mask 收益随训练量反转（8k 赢 −1.8% → 16k 亏 +0.42%）
- TS-h（modern 架构）：−3.53% vs TS-g，打破全系纪录
