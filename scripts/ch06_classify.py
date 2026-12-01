"""书第 6 章：预训练 GPT-2 124M + 分类头微调（SMS spam 二分类），纯 CPU。

遵循书里的做法：冻结全部参数，只解冻最后一个 transformer block、最终 LayerNorm 和分类头。
关键省时点：用 GPT2Model 取 hidden state，绕开 50257 维输出层（那是 CPU 上最贵的一步）。
"""
import json
import os
import time

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import GPT2Model, GPT2Tokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
torch.manual_seed(42)

MAX_LEN = 128
BATCH = 16
EPOCHS = 3
LR = 5e-5

tok = GPT2Tokenizer.from_pretrained("gpt2", cache_dir=os.environ.get("HF_HOME"))
tok.pad_token = tok.eos_token

ds = load_dataset("ucirvine/sms_spam")["train"]
data = [{"text": r["sms"].strip(), "label": int(r["label"])} for r in ds]
print(f"SMS spam: {len(data)} 条  (0=ham/正常, 1=spam/垃圾)")
n_train = int(len(data) * 0.8)
train_d, val_d = data[:n_train], data[n_train:]
print(f"train={len(train_d)}  val={len(val_d)}")

def batchify(rows):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=MAX_LEN,
              padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor([r["label"] for r in rows])

class SpamClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt = GPT2Model.from_pretrained("gpt2", cache_dir=os.environ.get("HF_HOME"))
        for p in self.gpt.parameters():
            p.requires_grad = False
        for p in self.gpt.h[-1].parameters():      # 只解冻最后一个 block
            p.requires_grad = True
        for p in self.gpt.ln_f.parameters():
            p.requires_grad = True
        self.head = nn.Linear(self.gpt.config.n_embd, 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, mask):
        h = self.gpt(input_ids=ids, attention_mask=mask).last_hidden_state
        idx = mask.sum(dim=1) - 1                  # 取最后一个真实 token
        pooled = h[torch.arange(h.size(0)), idx]
        return self.head(pooled)

model = SpamClassifier()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"总参数 {total:,}，可训练 {trainable:,}（{trainable/total:.1%}）")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.1)

def evaluate():
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for i in range(0, len(val_d), BATCH):
            ids, mask, y = batchify(val_d[i:i + BATCH])
            pred = model(ids, mask).argmax(-1)
            correct += (pred == y).sum().item()
            n += len(y)
    model.train()
    return correct / n

t0 = time.time()
HIST = []
out = os.path.join(BASE, "models", "GPT2-spam-cls")
os.makedirs(out, exist_ok=True)


def save_epoch(ep):
    """每个 epoch 落盘，而不是等全跑完——CPU 上 34 分钟/epoch，中断就什么都没了。"""
    trainable_sd = {k: v for k, v in model.state_dict().items()
                    if not k.startswith("gpt.") or k.startswith("gpt.h.11") or k.startswith("gpt.ln_f")}
    path = os.path.join(out, "adapter.pt")
    tmp = path + ".tmp"
    torch.save({"adapter": trainable_sd, "optimizer": opt.state_dict(), "epoch": ep,
                "hist": HIST, "rng": torch.get_rng_state()}, tmp)
    os.replace(tmp, path)


for ep in range(EPOCHS):
    perm = torch.randperm(len(train_d))
    for i in range(0, len(perm), BATCH):
        rows = [train_d[j] for j in perm[i:i + BATCH]]
        ids, mask, y = batchify(rows)
        opt.zero_grad(set_to_none=True)
        logits = model(ids, mask)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    acc = evaluate()
    HIST.append({"epoch": ep + 1, "val_acc": acc, "train_loss": loss.item()})
    print(f"epoch {ep+1}/{EPOCHS}  loss {loss.item():.4f}  val_acc {acc:.2%}  "
          f"{(time.time()-t0)/60:.1f} min", flush=True)
    save_epoch(ep + 1)

final_acc = evaluate()
with open(os.path.join(BASE, "evidence", "ch06_spam.json"), "w", encoding="utf-8") as f:
    json.dump({"final_val_acc": final_acc, "trainable_params": trainable, "total_params": total,
               "epochs": EPOCHS, "hist": HIST,
               "minutes": round((time.time() - t0) / 60, 1)}, f, indent=2)
print(f"完成：val_acc {final_acc:.2%}，产物 models/GPT2-spam-cls/adapter.pt")
