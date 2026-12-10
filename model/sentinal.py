"""Main Model Arch"""

from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

PAD = 0
MASK = 256
VOCAB = 257


@dataclass
class Config:
    window: int = 1024
    dims: int = 256
    heads: int = 4
    layers: int = 6
    mlp: int = 1024
    dropout: float = 0.1
    classes: int = 3


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.dims)
        self.attn = nn.MultiHeadAttention(c.dims, c.heads)
        self.ln2 = nn.LayerNorm(c.dims)
        self.ff1 = nn.Linear(c.dims, c.mlp)
        self.ff2 = nn.Linear(c.mlp, c.dims)
        self.drop = nn.Dropout(c.dropout)

    def __call__(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, mask))
        h = self.ln2(x)
        return x + self.drop(self.ff2(nn.gelu(self.ff1(h))))


class Sentinal(nn.Module):
    def __init__(self, c: Config = Config()):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(VOCAB, c.dims)
        self.pos = nn.Embedding(c.window, c.dims)
        self.blocks = [Block(c) for _ in range(c.layers)]
        self.ln = nn.LayerNorm(c.dims)
        self.mlm = nn.Linear(c.dims, 256)
        self.feat = nn.Linear(2, c.dims)
        self.health = nn.Sequential(nn.Linear(c.dims, c.dims), nn.GELU(), nn.Linear(c.dims, c.classes))
        self.eta = nn.Sequential(nn.Linear(c.dims, c.dims), nn.GELU(), nn.Linear(c.dims, 1))

    def encode(self, x):
        """x: int [B, T] byte ids. Returns hidden states [B, T, D] and pad mask [B, T]."""
        T = x.shape[1]
        keep = x != PAD
        h = self.tok(x) + self.pos(mx.arange(T))
        attn_mask = mx.where(keep[:, None, None, :], 0.0, -1e9).astype(h.dtype)
        for b in self.blocks:
            h = b(h, attn_mask)
        return self.ln(h), keep

    def pretrain_logits(self, x):
        h, _ = self.encode(x)
        return self.mlm(h)

    def __call__(self, x, elapsed, span):
        h, keep = self.encode(x)
        w = keep[..., None].astype(h.dtype)
        pooled = (h * w).sum(1) / mx.maximum(w.sum(1), 1.0)
        # the newest bytes matter most: mix in the final position too
        pooled = pooled + h[:, -1]
        feats = mx.stack([mx.log1p(elapsed), mx.log1p(span)], axis=-1)
        z = pooled + self.feat(feats)
        return self.health(z), self.eta(z).squeeze(-1)


def count_params(model):
    from mlx.utils import tree_flatten
    return sum(v.size for _, v in tree_flatten(model.parameters()))