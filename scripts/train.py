"""从零构筑超小 GPT（nanoGPT/GPT-2 同构，CPU 训练）。

架构与 rasbt《Build a Large Language Model (From Scratch)》一致：
pre-LN、GELU FFN、causal self-attention、tied embeddings。
state_dict 键名与 HF GPT2LMHeadModel 完全对应，训练完可直接交给 mergekit 融合。
"""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_ckpt(out_dir, payload):
    """临时文件 + 原子重命名：写一半的文件不会顶掉上一个完成的好档。"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "ckpt.pt")
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


# 恢复时必须一致的配方字段：改了其中任何一个，就不是同一次实验
RESUME_KEYS = ("d", "layers", "heads", "block", "batch", "lr", "epochs",
               "steps_per_epoch", "dropout", "data_dir", "train_bin", "doc_mask",
               "arch", "kv_heads", "mlp_h")


def doc_isolation_mask(doc_ids):
    """(B,T,T) bool：同一篇文档且因果可见。None 位置不跨文档，防跨故事注意力污染。"""
    T = doc_ids.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
    same = doc_ids[:, :, None] == doc_ids[:, None, :]
    return same & causal[None]


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, block, dropout=0.0):
        super().__init__()
        assert d % n_head == 0
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.n_head = n_head
        self.d = d
        self.dropout = dropout

    def forward(self, x, doc_mask=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        if doc_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        else:
            # doc_mask: (B,T,T) bool，True=可见；已含因果，故 is_causal=False
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=doc_mask[:, None], dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, d, dropout=0.0):
        super().__init__()
        self.c_fc = nn.Linear(d, 4 * d)
        self.c_proj = nn.Linear(4 * d, d)
        self.dropout = dropout

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, d, n_head, block, dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head, block, dropout)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = MLP(d, dropout)

    def forward(self, x, doc_mask=None):
        x = x + self.attn(self.ln_1(x), doc_mask)
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, block, dropout=0.0):
        super().__init__()
        self.block = block
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(vocab, d),
            wpe=nn.Embedding(block, d),
            h=nn.ModuleList([Block(d, n_head, block, dropout) for _ in range(n_layer)]),
            ln_f=nn.LayerNorm(d),
        ))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        self.cfg = dict(vocab_size=vocab, n_embd=d, n_layer=n_layer, n_head=n_head, n_positions=block)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, doc_ids=None):
        B, T = idx.shape
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(T, device=idx.device))
        doc_mask = None
        if doc_ids is not None:
            doc_mask = doc_isolation_mask(doc_ids)
        for blk in self.transformer.h:
            x = blk(x, doc_mask)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.8, top_k=None):
        for _ in range(max_new):
            idx_cond = idx[:, -self.block:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, 1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


class BinLoader:
    def __init__(self, path, block, batch, seed, eos_id=None):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block, self.batch = block, batch
        self.rng = np.random.default_rng(seed)
        self.eos_id = eos_id

    def doc_ids(self, x):
        """由块内 <eos> 位置推导 doc id（独占累计计数）：eos 归属其结束的那一篇。

        只依赖块内相对序号，无需另存 doc_id 数组，也不浪费算力在 padding 上。
        """
        if self.eos_id is None:
            return None
        eos = (x == self.eos_id).astype(np.int64)
        cum = np.cumsum(eos, axis=1) - eos
        return torch.from_numpy(cum)

    def get(self, split="train"):
        idx = self.rng.integers(0, len(self.data) - self.block - 1, size=self.batch)
        x = np.stack([self.data[i:i + self.block] for i in idx]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.block] for i in idx]).astype(np.int64)
        d = self.doc_ids(x)
        return torch.from_numpy(x), torch.from_numpy(y), d

    def val_batches(self, n=40):
        """取验证集尾部固定切片，保证不同 seed 可比。"""
        stride = self.block
        start = max(0, len(self.data) - (n * stride) - 1)
        for j in range(n):
            i = start + j * stride
            x = self.data[i:i + self.block].astype(np.int64)
            y = self.data[i + 1:i + 1 + self.block].astype(np.int64)
            yield torch.from_numpy(x)[None], torch.from_numpy(y)[None], self.doc_ids(x[None])

    def len_tokens(self):
        return len(self.data)


@torch.no_grad()
def eval_loss(model, loader):
    model.eval()
    total, n = 0.0, 0
    for x, y, d in loader.val_batches():
        _, loss = model(x, y, d)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def lr_at(it, max_it, base_lr, warmup):
    if it < warmup:
        return base_lr * (it + 1) / warmup
    prog = (it - warmup) / max(1, max_it - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps_per_epoch", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="P0-a")
    ap.add_argument("--init_from", type=str, default="", help="从已有个体权重初始化（同 base 派生）")
    ap.add_argument("--data_dir", type=str, default="data", help="数据目录（含 vocab.json / *.bin）")
    ap.add_argument("--train_bin", type=str, default="", help="覆盖训练集路径（相对项目根）")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="从 models/<tag>/ckpt.pt 续训同一次实验")
    ap.add_argument("--doc_mask", action="store_true",
                    help="文档级注意力隔离（需数据含 <eos>；由 eos 位置推导 doc id）")
    ap.add_argument("--save_every", type=int, default=0, help="每 N 步额外存一次（0=只在每个 eval 点存）")
    ap.add_argument("--arch", type=str, default="gpt", choices=["gpt", "modern"],
                    help="gpt=vanilla pre-LN GPT-2（默认）；modern=RoPE+GQA+SwiGLU+RMSNorm（TS-h）")
    ap.add_argument("--kv_heads", type=int, default=0, help="modern：KV 头数（0=同 q 头数，即 MHA）")
    ap.add_argument("--mlp_h", type=int, default=0, help="modern：SwiGLU 中间维（0=8d/3 取整，配平用显式值）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    dd = os.path.join(BASE, args.data_dir)
    with open(os.path.join(dd, "vocab.json"), encoding="utf-8") as f:
        voc = json.load(f)
    V = voc["vocab_size"]
    tpath = os.path.join(BASE, args.train_bin) if args.train_bin else os.path.join(dd, "train_a.bin")
    vpath = os.path.join(dd, "val.bin")

    eos_id = voc.get("eos_id") if args.doc_mask else None
    if args.doc_mask and eos_id is None:
        raise SystemExit("--doc_mask 需要含 <eos> 的数据（vocab.json 无 eos_id）")
    train_loader = BinLoader(tpath, args.block, args.batch, args.seed, eos_id)
    val_loader = BinLoader(vpath, args.block, args.batch, args.seed, eos_id)

    if args.arch == "modern":
        from model_modern import ModernGPT
        model = ModernGPT(V, args.d, args.layers, args.heads, args.block, args.dropout,
                          kv_heads=args.kv_heads or None, mlp_h=args.mlp_h or None)
    else:
        model = GPT(V, args.d, args.layers, args.heads, args.block, args.dropout)
    if args.init_from and not args.resume:
        src = os.path.join(BASE, "models", args.init_from, "ckpt.pt")
        sd = torch.load(src, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(sd)
        print(f"[{args.tag}] 权重继承自 {args.init_from}（同 base 派生）", flush=True)
    print(f"[{args.tag}] seed={args.seed} params={model.n_params():,} V={V} "
          f"train_tokens={train_loader.len_tokens():,} doc_mask={args.doc_mask} "
          f"eos_id={eos_id} cfg={model.cfg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    max_it = args.epochs * args.steps_per_epoch
    warmup = max(20, max_it // 50)
    out = os.path.join(BASE, "models", args.tag)
    data_fp = {"train": file_sha256(tpath), "val": file_sha256(vpath),
               "vocab": file_sha256(os.path.join(dd, "vocab.json"))}

    it, hist = 0, []

    def payload():
        """存档不只是权重：优化器动量、进度、RNG、数据指纹缺一续训就是另一个实验。"""
        return {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "it": it,
            "config": model.cfg,
            "hist": hist,
            "args": vars(args),
            "rng": {"np": train_loader.rng.bit_generator.state,
                    "torch": torch.get_rng_state()},
            "data": data_fp,
        }

    if args.resume:
        ck = torch.load(os.path.join(out, "ckpt.pt"), map_location="cpu", weights_only=False)
        diff = [k for k in RESUME_KEYS if str(getattr(args, k, None)) != str(ck["args"].get(k))]
        if diff:
            raise SystemExit(f"--resume 拒绝：这些设置与存档不符 {diff}")
        if ck.get("data") != data_fp:
            raise SystemExit("--resume 拒绝：训练数据文件已改变，这不是同一次实验")
        if V != ck["config"]["vocab_size"]:
            raise SystemExit("--resume 拒绝：词表大小不符")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        it, hist = ck["it"], ck["hist"]
        train_loader.rng.bit_generator.state = ck["rng"]["np"]
        torch.set_rng_state(ck["rng"]["torch"])
        print(f"[{args.tag}] 从 step {it} 恢复（权重+优化器+进度+RNG+指纹一并还原）", flush=True)

    t_start = time.time()
    stage = ((it // args.steps_per_epoch) + 1) * args.steps_per_epoch
    while it < max_it:
        lr = lr_at(it, max_it, args.lr, warmup)
        for gp in opt.param_groups:
            gp["lr"] = lr
        x, y, d = train_loader.get()
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y, d)
        if not torch.isfinite(loss):
            save_ckpt(out, payload())
            raise SystemExit(f"step {it}: loss 非有限，已保存到 step {it} 供检查")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        it += 1
        if it % 100 == 0 or it == 1:
            print(f"  it {it:>5}/{max_it}  lr {lr:.2e}  loss {loss.item():.4f}", flush=True)
        if args.save_every and it % args.save_every == 0:
            save_ckpt(out, payload())
        if it >= stage or it == max_it:
            vl = eval_loss(model, val_loader)
            hist.append({"epoch": it // args.steps_per_epoch, "step": it,
                         "val_loss": vl, "train_loss": loss.item()})
            print(f"[{args.tag}] step {it}/{max_it}  val_loss {vl:.4f}  "
                  f"ppl {math.exp(min(vl, 20)):.1f}  {time.time()-t_start:.0f}s", flush=True)
            save_ckpt(out, payload())
            stage += args.steps_per_epoch

    # 导出 HF GPT-2 格式（键名天然一致，仅 Conv1D 需要转置）；modern 架构键名不兼容，跳过
    if args.arch != "modern":
        sd = {}
        for k, v in model.state_dict().items():
            if k == "lm_head.weight":
                v = v.clone()  # tied 权重需断开共享内存，safetensors 才肯写
            if k.endswith("c_attn.weight") or k.endswith("c_proj.weight") or k.endswith("c_fc.weight"):
                sd[k] = v.t().contiguous()  # HF Conv1D 是 [in, out]
            else:
                sd[k] = v
        hf = dict(model.cfg)
        hf.update(dict(model_type="gpt2", architectures=["GPT2LMHeadModel"],
                       n_ctx=hf["n_positions"], n_embd=hf["n_embd"],
                       n_layer=hf["n_layer"], n_head=hf["n_head"], n_positions=hf["n_positions"],
                       vocab_size=hf["vocab_size"], resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                       activation_function="gelu", layer_norm_epsilon=1e-5, initializer_range=0.02,
                       tie_word_embeddings=False, bos_token_id=0, eos_token_id=0))
        with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
            json.dump(hf, f, indent=2)
        from safetensors.torch import save_file
        save_file(sd, os.path.join(out, "model.safetensors"))
    else:
        print(f"[{args.tag}] modern 架构：跳过 HF 导出（gen/eval 走 ckpt.pt 原生路径）", flush=True)
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "hist": hist, "params": model.n_params(),
                   "total_s": round(time.time() - t_start, 1)}, f, indent=2)
    print(f"[{args.tag}] saved -> {out}  total {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
