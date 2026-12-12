"""Converts Model from MLX to Torch"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
 
PAD = 0
VOCAB = 257
 
 
class Attention(nn.Module):
    def __init__(self, dims, heads):
        super().__init__()
        self.heads = heads
        self.query_proj = nn.Linear(dims, dims, bias=False)
        self.key_proj = nn.Linear(dims, dims, bias=False)
        self.value_proj = nn.Linear(dims, dims, bias=False)
        self.out_proj = nn.Linear(dims, dims, bias=False)
 
    def forward(self, x, mask):
        B, T, D = x.shape
        H = self.heads
        q = self.query_proj(x).view(B, T, H, D // H).transpose(1, 2)
        k = self.key_proj(x).view(B, T, H, D // H).transpose(1, 2)
        v = self.value_proj(x).view(B, T, H, D // H).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(D // H)) + mask
        o = torch.matmul(torch.softmax(s, dim=-1), v)
        return self.out_proj(o.transpose(1, 2).reshape(B, T, D))
 
 
class Block(nn.Module):
    def __init__(self, dims, heads, mlp):
        super().__init__()
        self.ln1 = nn.LayerNorm(dims, eps=1e-5)
        self.attn = Attention(dims, heads)
        self.ln2 = nn.LayerNorm(dims, eps=1e-5)
        self.ff1 = nn.Linear(dims, mlp)
        self.ff2 = nn.Linear(mlp, dims)
 
    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
 
 
class Sentinal(nn.Module):
    def __init__(self, window=1024, dims=256, heads=4, layers=6, mlp=1024, classes=3):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, dims)
        self.pos = nn.Embedding(window, dims)
        self.blocks = nn.ModuleList([Block(dims, heads, mlp) for _ in range(layers)])
        self.ln = nn.LayerNorm(dims, eps=1e-5)
        self.feat = nn.Linear(3, dims)
        self.health = nn.Sequential(nn.Linear(dims, dims), nn.GELU(), nn.Linear(dims, classes))
        self.eta = nn.Sequential(nn.Linear(dims, dims), nn.GELU(), nn.Linear(dims, 1))
        self.register_buffer("vocab_ids", torch.arange(VOCAB, dtype=torch.int32), persistent=False)
 
    def forward(self, x, elapsed, span, gap):
        keep = (x != PAD).to(self.tok.weight.dtype)
        onehot = (x[..., None] == self.vocab_ids).to(self.tok.weight.dtype)
        h = torch.matmul(onehot, self.tok.weight) + self.pos.weight[None]
        mask = ((1.0 - keep) * -1e4)[:, None, None, :]
        for b in self.blocks:
            h = b(h, mask)
        h = self.ln(h)
        w = keep[..., None]
        pooled = (h * w).sum(1) / torch.clamp(w.sum(1), min=1.0) + h[:, -1]
        feats = torch.stack([torch.log(torch.clamp(v, min=0.0) + 1.0) for v in (elapsed, span, gap)], dim=-1)
        z = pooled + self.feat(feats)
        probs = torch.softmax(self.health(z), dim=-1)
        eta_seconds = torch.clamp(torch.exp(self.eta(z).squeeze(-1)) - 1.0, min=0.0)
        return probs, eta_seconds
 
 
def from_mlx(path, **cfg):
    from safetensors.numpy import load_file
    model = Sentinal(**cfg)
    state = {}
    for k, v in load_file(path).items():
        if k.startswith("mlm."):
            continue
        k = k.replace("health.layers.", "health.").replace("eta.layers.", "eta.")
        state[k] = torch.from_numpy(v.astype("float32"))
    missing, extra = model.load_state_dict(state, strict=False)
    if missing or extra:
        raise ValueError(f"weights don't match: missing {missing}, extra {extra}")
    return model.eval()