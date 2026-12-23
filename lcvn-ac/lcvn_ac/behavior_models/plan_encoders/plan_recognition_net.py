#!/usr/bin/env python3

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from lcvn_ac.utils.distributions import Distribution, State


class PlanRecognitionTransformersNetwork(nn.Module):
    def __init__(
        self,
        num_heads: int,
        num_layers: int,
        encoder_hidden_size: int,
        fc_hidden_size: int,
        plan_features: int,
        in_features: int,
        latent_goal_features: int,
        action_space: int,
        encoder_normalize: bool,
        positional_normalize: bool,
        position_embedding: bool,
        max_position_embeddings: int,
        dropout_p: float,
        dist: Distribution,
        d_model: int = 128,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.latent_goal_features = int(latent_goal_features)
        self.plan_features = int(plan_features)
        self.action_space = int(action_space)
        self.d_model = int(d_model)
        self.padding = False
        self.dist = dist
        self.hidden_size = int(fc_hidden_size)
        self.position_embedding = position_embedding
        self.encoder_normalize = encoder_normalize
        self.positional_normalize = positional_normalize

        concat_dim = self.in_features + self.action_space + self.latent_goal_features
        self.input_proj = nn.Linear(concat_dim, self.d_model)

        mod = self.d_model % num_heads
        if mod != 0:
            self.padding = True
            self.pad = num_heads - mod
            self.d_model += self.pad

        if position_embedding:
            self.position_embeddings = nn.Embedding(max_position_embeddings, self.d_model)
        else:
            self.positional_encoder = PositionalEncoding(self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            self.d_model,
            num_heads,
            dim_feedforward=encoder_hidden_size,
            dropout=dropout_p,
            batch_first=True,
        )
        encoder_norm = nn.LayerNorm(self.d_model) if encoder_normalize else None
        if self.positional_normalize:
            self.layernorm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(p=dropout_p)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=encoder_norm
        )
        self.fc = nn.Sequential(
            nn.Linear(in_features=self.d_model, out_features=fc_hidden_size),
            nn.LayerNorm(fc_hidden_size),
            nn.SiLU(),
        )
        self.fc_state = self.dist.build_state(fc_hidden_size, self.plan_features)

    def forward(
        self,
        perceptual_emb: torch.Tensor,
        gt_acts: torch.Tensor,
        latent_goal: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[State, torch.Tensor]:
        seq_len, batch_size = perceptual_emb.shape[0], perceptual_emb.shape[1]
        latent_goal_exp = latent_goal.unsqueeze(0).expand(seq_len, batch_size, -1)
        x = torch.cat([perceptual_emb, gt_acts, latent_goal_exp], dim=-1)
        x = self.input_proj(x)

        if self.padding:
            x = torch.cat(
                [x, torch.zeros((seq_len, batch_size, self.pad), device=x.device, dtype=x.dtype)],
                dim=-1,
            )

        if self.position_embedding:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
            position_embeddings = self.position_embeddings(position_ids).permute(1, 0, 2)
            x = x + position_embeddings
        else:
            x = self.positional_encoder(x)

        if self.positional_normalize:
            x = self.layernorm(x)

        x = x.permute(1, 0, 2)  # [B, T, d_model]
        x = self.dropout(x)

        pad_mask = None
        if valid_mask is not None:
            pad_mask = (~valid_mask.transpose(0, 1).bool()).clone()
            all_pad = pad_mask.all(dim=1)
            if all_pad.any():
                pad_mask[all_pad, 0] = False

        x = self.transformer_encoder(x, src_key_padding_mask=pad_mask)
        if valid_mask is not None:
            w = valid_mask.transpose(0, 1).unsqueeze(-1).to(dtype=x.dtype)
            x = (x * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        else:
            x = torch.mean(x, dim=1)

        x = self.fc(x)
        my_state = self.fc_state(x)
        state = self.dist.forward_dist(my_state)
        return state, x


class PositionalEncoding(nn.Module):
    """Implementation from: https://pytorch.org/tutorials/beginner/transformer_tutorial.html"""

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term) if d_model % 2 == 0 else torch.cos(position * div_term[:-1])
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[: x.size(0), :]
        return x
