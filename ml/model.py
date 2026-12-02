"""โมเดล LSTM สำหรับจำแนกหมวดหมู่ค่าใช้จ่ายจากชื่อรายการสินค้า

Embedding -> (Bi)LSTM -> Dropout -> Fully Connected -> logits (Classification Output)
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ExpenseLSTM(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 1, dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, num_classes=num_classes, embed_dim=embed_dim,
                           hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                           bidirectional=bidirectional)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)       # 4. Embedding
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,         # 5. LSTM
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)                                        # 6. Dropout
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, num_classes)                                 # 7. Fully Connected

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        if self.lstm.bidirectional:
            feat = torch.cat([h[-2], h[-1]], dim=1)
        else:
            feat = h[-1]
        return self.fc(self.dropout(feat))  # 8. logits; argmax = หมวดที่ทำนาย


def collate(batch):
    """รวม batch ของ (ids, label) เป็น tensor ที่ pad แล้ว"""
    ids, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in ids], dtype=torch.long)
    x = torch.zeros(len(ids), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, lengths, torch.tensor(labels, dtype=torch.long)
