import torch
import torch.nn as nn
import math
from models.positionalencoding import PositionalEncoding
from models.decoder import DecoderBlock

class OdiaTransformerLM(nn.Module):

    def __init__(self,
                 vocab_size,
                 embed_dim,
                 num_heads,
                 num_layers,
                 ff_dim,
                 max_seq_len,
                 dropout):

        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.pos_encoding = PositionalEncoding(embed_dim, max_seq_len)

        self.layers = nn.ModuleList([
            DecoderBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.fc_out = nn.Linear(embed_dim, vocab_size)

        self.dropout = nn.Dropout(dropout)

    def generate_mask(self, seq_len):

        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))

        return mask

    def forward(self, x):

        seq_len = x.size(1)

        mask = self.generate_mask(seq_len).to(x.device)

        x = self.embedding(x)

        x = self.pos_encoding(x)

        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, mask)

        logits = self.fc_out(x)

        return logits