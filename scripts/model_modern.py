"""TS-h 现代组件变体：RoPE + GQA + SwiGLU + RMSNorm，pre-Norm，tied embeddings。

设计约束：与 TS-g（vanilla pre-LN GPT-2，state_dict 1,350,400）参数量配平（±0.2%）。
配平账（d=128, L=4, heads=4, kv_heads=2, mlp_h=410, bias=False）：
  - vanilla 块：LN×2(512) + attn(66,048) + MLP(131,712) = 198,272
  - modern 块：RMSNorm×2(256) + GQA attn(q16,384+k8,192+v8,192+o16,384=49,152)
              + SwiGLU(3×128×410=157,440) = 206,848 → ×4 = 827,392
  - 顶层：wte 262,144 + ln_f 128（RoPE 无 wpe，省 32,768）
  - parameters() = 1,089,664（+1,408 / +0.13% vs TS-g 的 1,088,256）
  - state_dict（含 tied head）= 1,351,808（+0.10%）
RoPE/GQA 省的参数由 SwiGLU 加宽吃回，块级配平。

与 train.py 的 GPT 保持同接口：forward(idx, targets=None, doc_ids=None) -> (logits, loss)，
generate(idx, max_new, temperature, top_k) 同签名，cfg 里 arch="modern" 供下游分发。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def doc_isolation_mask(doc_ids):
    """(B,T,T) bool：同一篇文档且因果可见。与 train.py 同逻辑（独立副本避免循环 import）。"""
    T = doc_ids.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
    same = doc_ids[:, :, None] == doc_ids[:, None, :]
    return same & causal[None]


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def rope_tables(head_dim, max_pos, base=10000.0):
    """cos/sin: (max_pos, head_dim/2)，half-split 式旋转。"""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_pos).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    """x: (B, nh, T, hd)；cos/sin: (T, hd/2)。"""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class GQAAttention(nn.Module):
    def __init__(self, d, n_head, kv_heads, dropout=0.0):
        super().__init__()
        assert d % n_head == 0 and n_head % kv_heads == 0
        self.n_head = n_head
        self.kv_heads = kv_heads
        self.hd = d // n_head
        self.q_proj = nn.Linear(d, n_head * self.hd, bias=False)
        self.k_proj = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d, kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.dropout = dropout

    def forward(self, x, doc_mask, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_head // self.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        dp = self.dropout if self.training else 0.0
        if doc_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=doc_mask[:, None], dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ModernBlock(nn.Module):
    def __init__(self, d, n_head, kv_heads, mlp_h, dropout):
        super().__init__()
        self.rms_1 = RMSNorm(d)
        self.attn = GQAAttention(d, n_head, kv_heads, dropout)
        self.rms_2 = RMSNorm(d)
        self.mlp = SwiGLU(d, mlp_h)

    def forward(self, x, doc_mask, cos, sin):
        x = x + self.attn(self.rms_1(x), doc_mask, cos, sin)
        return x + self.mlp(self.rms_2(x))


class ModernGPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, block, dropout=0.0, kv_heads=None, mlp_h=None):
        super().__init__()
        kv_heads = kv_heads or n_head
        mlp_h = mlp_h or (d * 8 // 3)
        assert d % n_head == 0 and n_head % kv_heads == 0
        self.block = block
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(vocab, d),
            h=nn.ModuleList([ModernBlock(d, n_head, kv_heads, mlp_h, dropout) for _ in range(n_layer)]),
            ln_f=RMSNorm(d),
        ))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied
        cos, sin = rope_tables(d // n_head, block)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("o_proj.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        self.cfg = dict(vocab_size=vocab, n_embd=d, n_layer=n_layer, n_head=n_head,
                        n_positions=block, arch="modern", kv_heads=kv_heads, mlp_h=mlp_h)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, doc_ids=None):
        T = idx.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.transformer.wte(idx)
        doc_mask = doc_isolation_mask(doc_ids) if doc_ids is not None else None
        for blk in self.transformer.h:
            x = blk(x, doc_mask, cos, sin)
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
