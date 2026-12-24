import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageGoalEncoder(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        latent_goal_features: int,
        l2_normalize_goal_embeddings: bool,
        word_dropout_p: float,
        activation_function: str,
    ):
        super().__init__()
        self.l2_normalize_output = l2_normalize_goal_embeddings
        self.act_fn = getattr(nn, activation_function)()
        layers = []
        if word_dropout_p > 0.0:
            layers.append(nn.Dropout(word_dropout_p))
        layers.extend(
            [
                nn.Linear(in_features=in_features, out_features=hidden_size),
                self.act_fn,
                nn.Linear(in_features=hidden_size, out_features=latent_goal_features),
            ]
        )
        self.mlp = nn.Sequential(*layers)
        self.ln = nn.LayerNorm(latent_goal_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        if self.l2_normalize_output:
            x = F.normalize(x, p=2, dim=1)
        x = self.ln(x)
        return x
