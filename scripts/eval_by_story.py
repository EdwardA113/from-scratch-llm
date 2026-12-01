"""按故事隔离的验证指标：每篇故事单独前向，上下文里绝不混入别的故事。

为什么需要它：`val_batches()` 取的是连续 256-token 切片（平均跨 1 个以上故事边界），
带跨故事上下文，任何模型都被迫在别人的语境里预测本篇开头。
本脚本把 val.bin 按 <eos> 切成单篇，逐篇算 CE 再按 token 加权汇总 —— 这是"故事可信上限"口径，
且对 TS-a/b/c/d 完全同口径，可跨代比较。

用法：python -u scripts/eval_by_story.py TS-c TS-d
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from train import GPT

torch.set_num_threads(1)
BLOCK = 256
VAL = os.path.join(BASE, "data_tiny_eos", "val.bin")
EOS = 2


def load_stories(legacy_ids=False):
    """legacy_ids：TS-a/TS-b 用的是 EOS 之前那版词表，id 整体差 1（新增 special token 插在 id=2）。
    这里把 eos 版 id 映射回旧词表（>=3 减 1，末位 <eos> 去掉），保证对照的是同一批故事、同一批位置。"""
    data = np.fromfile(VAL, dtype=np.uint16).astype(np.int64)
    ends = np.nonzero(data == EOS)[0]
    stories, start = [], 0
    for e in ends:
        stories.append(data[start:e])  # 去掉结尾的 <eos>
        start = e + 1
    if start < len(data):
        stories.append(data[start:])
    if legacy_ids:
        mapped = []
        for s in stories:
            m = s.copy()
            sel = m >= 3
            m[sel] = m[sel] - 1
            mapped.append(m)
        stories = mapped
    keep = [s for s in stories if len(s) >= 8 and len(s) <= BLOCK]
    dropped = len(stories) - len(keep)
    return keep, len(stories), dropped


def eval_story(model, tok):
    x = torch.from_numpy(tok[:-1])[None]
    y = torch.from_numpy(tok[1:])[None]
    logits, _ = model(x)
    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
    return float(ce), len(tok) - 1


def main():
    args = sys.argv[1:]
    legacy = "--legacy-ids" in args
    dump = "--dump" in args
    tags = [a for a in args if not a.startswith("--")] or ["TS-c", "TS-d"]
    stories, total, dropped = load_stories(legacy)
    n_tok = sum(len(s) - 1 for s in stories)
    print(f"验证集 {total} 篇 -> 可用 {len(stories)} 篇（丢弃 <8 或 >{BLOCK} token 的 {dropped} 篇），"
          f"共 {n_tok:,} 个预测位", flush=True)

    out = {}
    for tag in tags:
        d = os.path.join(BASE, "models", tag)
        ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if cfg.get("arch") == "modern":
            from model_modern import ModernGPT
            model = ModernGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_layer"], cfg["n_head"],
                              cfg["n_positions"], 0.0,
                              kv_heads=cfg.get("kv_heads"), mlp_h=cfg.get("mlp_h"))
        else:
            model = GPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_layer"], cfg["n_head"],
                        cfg["n_positions"], 0.0)
        model.load_state_dict(ck["model"])
        model.eval()
        tot, cnt = 0.0, 0
        per = []
        with torch.no_grad():
            for s in stories:
                a, b = eval_story(model, s)
                tot += a
                cnt += b
                per.append([round(a, 6), b])
        loss = tot / max(cnt, 1)
        out[tag] = {"story_iso_loss": round(loss, 4), "ppl": round(float(np.exp(loss)), 2),
                    "tokens": cnt}
        print(f"  {tag}: 故事隔离 loss {loss:.4f}  ppl {np.exp(loss):.2f}", flush=True)
        if dump:
            dp = os.path.join(BASE, "evidence", "per_story")
            os.makedirs(dp, exist_ok=True)
            json.dump({"tag": tag, "legacy_ids": legacy, "stories": len(stories),
                       "per_story_ce_n": per},
                      open(os.path.join(dp, f"{tag}.json"), "w", encoding="utf-8"))

    p = os.path.join(BASE, "evidence", "story_iso_eval.json")
    old = {}
    if os.path.exists(p):
        old = json.load(open(p, encoding="utf-8"))
    old.update(out)
    old["_metric"] = "val.bin 按 <eos> 切篇、逐篇前向、token 加权 CE；上下文不含别的故事"
    json.dump(old, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"-> {p}")


if __name__ == "__main__":
    main()
