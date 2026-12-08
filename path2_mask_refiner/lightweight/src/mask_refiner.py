"""Path 2 -- lightweight mask refinement (yhpark, 2026-11-30).

Predicts the current frame's mask from features that the pipeline has already computed for the
evidence (MIL) head plus the previous frame's mask, without memory attention or the SAM decoder:

  inputs   embed_t      (B, 256, 32, 32)   MedSAM2 image embedding = the score head's input
           score_t      (B, 1, 32, 32)     score-head logit map S_t (MIL evidence)
           high_res_t   [(B, 32, 128, 128), (B, 64, 64, 64)]  encoder skip features (free)
           prev_logits  (B, 1, 128, 128)   previous frame's mask logits (SAM low-res space)
  output   logits_t     (B, 1, 128, 128)   = prev_logits (clamped) + predicted residual

All tensors are in the 512x512 letterboxed model space (128 = 512 / 4, 32 = 512 / 16), like the
SAM decoder's low-res masks, so the output is upsampled to 512 exactly as the pipeline does.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGIT_CLAMP = 20.0          # SAM marks "no object" with -1024; clamp before using a mask as input


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class MaskRefiner(nn.Module):
    def __init__(self, width: int = 64, use_score: bool = True, use_high_res: bool = True,
                 residual: bool = True) -> None:
        super().__init__()
        self.use_score, self.use_high_res, self.residual = use_score, use_high_res, residual
        self.config = {"width": width, "use_score": use_score, "use_high_res": use_high_res, "residual": residual}
        half = width // 2
        self.embed_proj = nn.Conv2d(256, width, 1)
        cin32 = width + 2 + (1 if use_score else 0)          # + prev prob (avg, max pooled to 32)
        self.enc32 = nn.Sequential(_block(cin32, width), _block(width, width))
        self.skip64 = nn.Conv2d(64, width, 1) if use_high_res else None
        self.dec64 = _block(width, half)
        self.skip128 = nn.Conv2d(32, half, 1) if use_high_res else None
        self.dec128 = nn.Sequential(_block(half + 1, half), nn.Conv2d(half, 1, 1))
        nn.init.zeros_(self.dec128[-1].weight)                # starts as "copy the previous mask"
        nn.init.zeros_(self.dec128[-1].bias)

    def forward(self, embed: torch.Tensor, score: torch.Tensor | None, high_res: list[torch.Tensor] | None,
                prev_logits: torch.Tensor) -> torch.Tensor:
        prev_logits = prev_logits.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
        prev = torch.sigmoid(prev_logits)
        parts = [self.embed_proj(embed), F.avg_pool2d(prev, 4), F.max_pool2d(prev, 4)]
        if self.use_score:
            parts.append(score)
        x = self.enc32(torch.cat(parts, 1))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if self.use_high_res:
            x = x + self.skip64(high_res[1])
        x = self.dec64(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if self.use_high_res:
            x = x + self.skip128(high_res[0])
        delta = self.dec128(torch.cat([x, prev], 1))
        if self.residual:
            return prev_logits + delta
        return delta


def frame_inputs(curr: torch.Tensor, no_mem_embed: torch.Tensor, head: nn.Module | None):
    """Seq-first current-frame feature (1024, B, 256) from the pipeline -> image embedding
    (B, 256, 32, 32) as the image predictor / score head sees it, and the score map S_t."""
    tokens, batch, channels = curr.shape
    side = int(round(tokens ** 0.5))
    embed = curr.permute(1, 2, 0).reshape(batch, channels, side, side)
    embed = embed + no_mem_embed.reshape(1, channels, 1, 1).to(embed)
    score = head.score_head(embed.float()).to(embed.dtype) if head is not None else None
    return embed, score


def save_refiner(path, model: MaskRefiner, meta: dict) -> None:
    torch.save({"config": model.config, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": meta}, path)


def load_refiner(path, device) -> tuple[MaskRefiner, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = MaskRefiner(**payload["config"])
    model.load_state_dict(payload["state"], strict=True)
    return model.to(device).eval(), payload
