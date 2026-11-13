"""Transformer encoder that maps 3 seasons of stats to next-season fantasy points."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import SEQ_LEN


class FantasyTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        seq_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()

        # Project statistical features into the model dimension
        self.embedding = nn.Linear(input_dim, d_model)

        # Learned positional embedding for the historical seasons
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        self.regressor = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x.mean(dim=1)  # pool across seasons
        return self.regressor(x)
