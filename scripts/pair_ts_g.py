# -*- coding: utf-8 -*-
"""TS-g 配对 bootstrap：与 TS-f（EOS+mask）、TS-b（旧数据）按故事配对比较。
token 加权，2000 次重采样，口径同 ts_f_vs_ts_b_paired.json。"""
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tag):
    d = json.load(open(os.path.join(BASE, "evidence", "per_story", f"{tag}.json"), encoding="utf-8"))
    return np.array([x[0] for x in d["per_story_ce_n"]]), np.array([x[1] for x in d["per_story_ce_n"]])


def paired(x, xn, y, yn, name_x, name_y):
    delta = (x - y) / yn  # 每 token nats（两篇 token 数相同）
    l_x, l_y = x.sum() / xn.sum(), y.sum() / yn.sum()
    rng = np.random.default_rng(11)
    idx = rng.integers(0, len(delta), size=(2000, len(delta)))
    bt = (delta[idx] * yn[idx]).sum(axis=1) / yn[idx].sum(axis=1)  # token 加权
    lo, hi = np.percentile(bt, [2.5, 97.5])
    out = {
        "pair": f"{name_x} vs {name_y}",
        "delta_nats_per_token": round(float(l_x - l_y), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "stories_better": int((x < y).sum()),
        "stories_worse": int((x > y).sum()),
        "n_stories": len(delta),
        f"loss_{name_x.lower()}": round(float(l_x), 4),
        f"loss_{name_y.lower()}": round(float(l_y), 4),
        "delta_pct": round(float((l_x - l_y) / l_y * 100), 2),
        "note": f"正数={name_x} 更差；按故事配对重采样 2000 次，token 加权",
    }
    fn = os.path.join(BASE, "evidence", f"paired_{name_x.lower()}_vs_{name_y.lower()}.json")
    json.dump(out, open(fn, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(fn)
    print(f"  {name_x} {l_x:.4f} vs {name_y} {l_y:.4f}  delta={out['delta_nats_per_token']} "
          f"({out['delta_pct']}%)  CI95 {out['ci95']}  better/worse {out['stories_better']}/{out['stories_worse']}")


if __name__ == "__main__":
    tags = sys.argv[1:] or ["TS-g", "TS-f", "TS-b"]
    ces, nns = {}, {}
    for t in tags:
        ces[t], nns[t] = load(t)
    base = tags[0]
    for other in tags[1:]:
        paired(ces[base], nns[base], ces[other], nns[other], base, other)
