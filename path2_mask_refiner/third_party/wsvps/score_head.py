"""Score head, clip-shared channel dropout, and top-k MIL pooling (Sec. III-B)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .medsam2 import EMBED_CHANNELS


class ScoreHead(nn.Module):
    """A single 3x3 convolution on frozen MedSAM2 embeddings -> dense logits.

    The attribute name ``score_head`` is kept so that checkpoints store the
    weights under ``score_head.weight`` / ``score_head.bias``.
    """

    def __init__(self, channels: int = EMBED_CHANNELS, kernel_size: int = 3, top_k_percent: float = 0.05) -> None:
        super().__init__()
        self.score_head = nn.Conv2d(channels, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True)
        self.top_k_percent = top_k_percent

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        """(T, C, 32, 32) embeddings -> (T, 32, 32) logit maps S_t (Eq. 1)."""
        device = self.score_head.weight.device
        return self.score_head(embed.to(device)).squeeze(1)

    def pool(self, score_map: torch.Tensor) -> torch.Tensor:
        """Top-k MIL pooling over all T*H*W cells -> one video logit z (Eq. 3)."""
        flat = score_map.flatten()
        k = max(1, round(flat.numel() * self.top_k_percent))
        return flat.topk(k).values.mean().reshape(1)


def channel_dropout(embed: torch.Tensor, p: float) -> torch.Tensor:
    """Clip-shared channel dropout (Eq. 2): one Bernoulli mask per video,
    broadcast over frames and spatial positions."""
    if p <= 0:
        return embed
    keep = torch.rand((1, embed.shape[1], 1, 1), device=embed.device).ge(p).to(embed.dtype) / (1.0 - p)
    return embed * keep


def load_score_head(checkpoint: str, device: torch.device) -> ScoreHead:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    args = payload.get("args", {})
    model = ScoreHead(kernel_size=args.get("head_kernel_size", 3),
                      top_k_percent=args.get("top_k_percent", 0.05)).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
