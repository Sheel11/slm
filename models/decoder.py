import torch
import torch.nn as nn
class DecoderBlock(nn.Module):

    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):

        attn_out, _ = self.attn(
            x, x, x,
            attn_mask=mask
        )

        x = self.norm1(x + self.dropout(attn_out))

        ff_out = self.ff(x)

        x = self.norm2(x + self.dropout(ff_out))

        return x