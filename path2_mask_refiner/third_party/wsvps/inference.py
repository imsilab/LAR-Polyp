"""Evidence-guided temporal segmentation (Sec. III-D, Algorithm 1).

Final pipeline (mode="default_seed", no fallback, video gate 0.5, frame gate 0.5):
  evidence maps -> seed frame -> top-5 evidence peaks on it -> one multi-output
  point mask per peak (the output overlapping the evidence region best) ->
  bidirectional MedSAM2 propagation of each -> keep the track with the most
  evidence -> largest connected component per frame -> erase every mask of a
  video whose probability (top-k pooled score, sigmoid) is below 0.5, and the
  mask of every frame whose peak score-map probability (inside the image, not
  the letterbox padding) is below 0.5.

mode="box_consensus" (union-box seed refinement) and the frame-wise fallback are
kept for the ablations only.

All geometry is in the 512x512 letterboxed model space; masks are mapped back
to native resolution only for evaluation.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .medsam2 import INPUT_SIZE, encode
from .score_head import ScoreHead

ATTENTION_TEMPERATURE = 0.5   # tau in Eq. 11
SMOOTHING_SIGMA = 4.0         # Gaussian s for the heat map
TOP_K_CANDIDATES = 5          # control-path candidate peaks
MIN_PEAK_DISTANCE = 16        # NMS radius (pixels)
TOP1_MARGIN = 0.2             # track selection margin
VIDEO_GATE = 0.5              # video probability below which a video gets no mask (score-head decision boundary)
FRAME_GATE = 0.5              # frame peak probability below which a frame gets no mask (same boundary)


# --------------------------------------------------------------------------- #
# Evidence map (Eq. 11) and heat maps
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evidence_maps(head: ScoreHead, predictor: Any, frames_rgb: list[np.ndarray],
                  return_logits: bool = False):
    """A_t = resample(softmax_u(S_t / tau) * sigmoid(S_t)), shape (T, 512, 512), and
    the video probability sigmoid(z) of the top-k pooled logit (Eq. 3); with
    ``return_logits`` also the raw score maps S_t (T, 32, 32) for the frame gate."""
    logits = head(encode(predictor, frames_rgb)).unsqueeze(0)            # (1, T, 32, 32)
    probability = float(torch.sigmoid(head.pool(logits[0])).item())
    weights = torch.softmax(logits.flatten(2) / ATTENTION_TEMPERATURE, dim=2).reshape_as(logits)
    evidence = weights * torch.sigmoid(logits)
    resized = F.interpolate(evidence.unsqueeze(1), size=(logits.shape[1], INPUT_SIZE, INPUT_SIZE),
                            mode="trilinear", align_corners=False)[0, 0]
    if return_logits:
        return resized.cpu().numpy(), probability, logits[0].float().cpu().numpy()
    return resized.cpu().numpy(), probability


def frame_peak_probabilities(logits: np.ndarray, transforms: list[tuple[int, int, int, int]]) -> dict[int, float]:
    """Frame gate input: sigmoid of the largest score-map logit among the cells whose
    centre lies inside the resized image (letterbox padding cells excluded)."""
    grid = logits.shape[-1]
    centres = (np.arange(grid) + 0.5) * INPUT_SIZE / grid
    peaks = {}
    for index, (left, top, width, height) in enumerate(transforms):
        xs = (centres >= left) & (centres < left + width)
        ys = (centres >= top) & (centres < top + height)
        cells = logits[index][ys[:, None] & xs[None, :]]
        peaks[index] = float(1.0 / (1.0 + np.exp(-float(cells.max()))))
    return peaks


def normalized_heat(raw_map: np.ndarray, sigma: float = SMOOTHING_SIGMA) -> np.ndarray:
    """Min-max normalization followed by Gaussian smoothing."""
    heat = np.asarray(raw_map, dtype=np.float32)
    low, high = float(heat.min()), float(heat.max())
    heat = np.zeros_like(heat) if high <= low else (heat - low) / (high - low)
    return cv2.GaussianBlur(heat, (0, 0), sigma) if sigma else heat


def reference_region(raw_map: np.ndarray) -> np.ndarray:
    """Thresholded evidence region used to pick among multi-output masks."""
    resized = cv2.resize(raw_map.astype(np.float32), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return resized >= 0.5


def nms_peaks(heat: np.ndarray, max_peaks: int, min_distance: int) -> list[tuple[int, int, float]]:
    scores = np.asarray(heat, dtype=np.float64).copy()
    peaks: list[tuple[int, int, float]] = []
    yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
    for _ in range(max_peaks):
        index = int(np.argmax(scores))
        score = float(scores.flat[index])
        if not np.isfinite(score):
            break
        y, x = np.unravel_index(index, scores.shape)
        peaks.append((int(x), int(y), score))
        scores[(xx - x) ** 2 + (yy - y) ** 2 < min_distance ** 2] = -np.inf
    return peaks


def clamp_point(x: float, y: float) -> tuple[float, float]:
    return min(max(float(x), 0.0), INPUT_SIZE - 1.0), min(max(float(y), 0.0), INPUT_SIZE - 1.0)


# --------------------------------------------------------------------------- #
# Mask utilities
# --------------------------------------------------------------------------- #
def largest_component(mask: np.ndarray | None) -> np.ndarray | None:
    """LCC(.): keep the largest 8-connected foreground component."""
    if mask is None:
        return None
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if count <= 2:
        return binary
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Exclusive xyxy box of a binary mask."""
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0


def union_box(boxes: list[tuple[float, float, float, float] | None]) -> tuple[float, float, float, float] | None:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    return (min(b[0] for b in valid), min(b[1] for b in valid),
            max(b[2] for b in valid), max(b[3] for b in valid))


# --------------------------------------------------------------------------- #
# MedSAM2 prompting
# --------------------------------------------------------------------------- #
def point_mask_by_reference(predictor: Any, frame_bgr: np.ndarray, point: tuple[float, float],
                            reference: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Multi-output point prompt; keep the mask overlapping ``reference`` best
    (or the highest predicted-quality mask when ``reference`` is empty)."""
    predictor.set_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    masks, scores, _ = predictor.predict(point_coords=np.asarray([point], dtype=np.float32),
                                         point_labels=np.ones(1, dtype=np.int64),
                                         box=None, multimask_output=True)
    masks = np.asarray(masks, dtype=bool)
    if reference is None or not reference.any():
        best = int(np.argmax(scores))
    else:
        ious = []
        for candidate in masks:
            union = np.logical_or(candidate, reference).sum()
            ious.append(np.logical_and(candidate, reference).sum() / union if union > 0 else 0.0)
        best = int(np.argmax(ious))
    return masks[best], float(scores[best])


def propagate(video_model: Any, frames_bgr: list[np.ndarray], seed_index: int,
              seed_mask: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Bidirectional memory propagation of a seed mask (Eq. 14).

    Returns per-frame masks M^prop_t and confidences c_t (mean foreground
    probability inside the mask; 0 for an empty mask)."""
    masks: dict[int, np.ndarray] = {}
    confidences: dict[int, float] = {}
    with tempfile.TemporaryDirectory(prefix="wsvps_") as temporary:
        for index, image in enumerate(frames_bgr):
            path = Path(temporary) / f"{index:05d}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                raise RuntimeError(f"failed to stage frame {path}")
        state = video_model.init_state(temporary, offload_video_to_cpu=True, offload_state_to_cpu=False,
                                       async_loading_frames=False)
        video_model.add_new_mask(state, seed_index, obj_id=1, mask=seed_mask)

        def retain(index: int, mask_logits: torch.Tensor) -> None:
            logits = mask_logits[0]
            while logits.ndim > 2 and logits.shape[0] == 1:
                logits = logits[0]
            mask = (logits > 0).detach().cpu().numpy()
            masks[int(index)] = mask
            confidences[int(index)] = float(torch.sigmoid(logits[logits > 0]).mean().item()) if mask.any() else 0.0

        for reverse in (False, True):
            for index, _, logits in video_model.propagate_in_video(state, start_frame_idx=seed_index, reverse=reverse):
                retain(index, logits)
        video_model.reset_state(state)
    if len(masks) != len(frames_bgr):
        raise RuntimeError("propagation missed frames")
    return masks, confidences


def box_consensus_seed(predictor: Any, frame_bgr: np.ndarray, heat: np.ndarray,
                       fallback_mask: np.ndarray | None) -> np.ndarray:
    """Box-consensus seed refinement (Eq. 13)."""
    peak_y, peak_x = np.unravel_index(int(np.argmax(heat)), heat.shape)
    stride = INPUT_SIZE / heat.shape[0]
    point = ((peak_x + 0.5) * stride, (peak_y + 0.5) * stride)
    with torch.no_grad():
        predictor.set_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        masks, _, _ = predictor.predict(point_coords=np.asarray([point], dtype=np.float32),
                                        point_labels=np.ones(1, dtype=np.int64), box=None, multimask_output=True)
        box = union_box([bbox(m) for m in np.asarray(masks, dtype=bool)])
        if box is None:
            return largest_component(np.asarray(fallback_mask, dtype=bool))
        refined, _, _ = predictor.predict(point_coords=None, point_labels=None,
                                          box=np.asarray([box], dtype=np.float32), multimask_output=False)
    return largest_component(np.asarray(refined[0], dtype=bool))


# --------------------------------------------------------------------------- #
# Full video inference
# --------------------------------------------------------------------------- #
@dataclass
class VideoPrediction:
    seed_index: int
    video_probability: float
    framewise_masks: dict[int, np.ndarray] = field(default_factory=dict)
    framewise_confidences: dict[int, float] = field(default_factory=dict)
    temporal_masks: dict[int, np.ndarray] = field(default_factory=dict)
    temporal_confidences: dict[int, float] = field(default_factory=dict)
    frame_peaks: dict[int, float] = field(default_factory=dict)

    def gated(self, gate: float | None) -> bool:
        return gate is not None and self.video_probability < gate

    def frame_gated(self, index: int, frame_gate: float | None) -> bool:
        if frame_gate is None:
            return False
        if index not in self.frame_peaks:
            raise ValueError("frame gate needs predict_video(..., transforms=...)")
        return self.frame_peaks[index] < frame_gate

    def select(self, index: int, fallback: float | None = None, gate: float | None = VIDEO_GATE,
               frame_gate: float | None = FRAME_GATE) -> np.ndarray | None:
        """Mask of frame ``index``: None (no mask) in a gated video or a gated frame;
        otherwise the propagated mask, replaced by the frame-wise mask where its
        confidence is below ``fallback`` (no replacement when ``fallback`` is None), then LCC."""
        if self.gated(gate) or self.frame_gated(index, frame_gate):
            return None
        temporal = self.temporal_masks.get(index)
        if fallback is None:
            return largest_component(temporal)
        confidence = float(self.temporal_confidences.get(index, 0.0))
        use_framewise = temporal is None or not bool(np.asarray(temporal).any()) or confidence < fallback
        return largest_component(self.framewise_masks.get(index) if use_framewise else temporal)


def _candidate_tracks(predictor: Any, frames_bgr: list[np.ndarray], maps: np.ndarray,
                      seed_index: int) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Default seed: point-seeded candidate tracks from the top-k peaks of the
    seed frame, ranked by mean evidence inside each mask's box; the first
    (strongest-peak) track is kept unless another has TOP1_MARGIN more evidence."""
    heat = normalized_heat(maps[seed_index])
    reference = reference_region(maps[seed_index])
    tracks, confidences, scores = [], [], []
    for x, y, _ in nms_peaks(heat, TOP_K_CANDIDATES, MIN_PEAK_DISTANCE):
        seed_mask, _ = point_mask_by_reference(predictor, frames_bgr[seed_index], clamp_point(x, y), reference)
        track, confidence = propagate(predictor.model, frames_bgr, seed_index, seed_mask)
        tracks.append(track)
        confidences.append(confidence)
    for track in tracks:
        frame_scores = []
        for t, frame_map in enumerate(maps):
            box = bbox(track[t])
            if box is None:
                frame_scores.append(0.0)
                continue
            left, top = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
            right, bottom = min(int(np.ceil(box[2])), INPUT_SIZE - 1), min(int(np.ceil(box[3])), INPUT_SIZE - 1)
            region = frame_map[top:bottom + 1, left:right + 1] if right >= left and bottom >= top else frame_map[:0]
            frame_scores.append(float(region.mean()) if region.size else 0.0)
        scores.append(float(np.mean(frame_scores)) if frame_scores else 0.0)
    selected = 0
    if len(scores) > 1:
        alternative = 1 + int(np.argmax(scores[1:]))
        if scores[alternative] > scores[0] * (1.0 + TOP1_MARGIN):
            selected = alternative
    return tracks[selected], confidences[selected]


@torch.inference_mode()
def _framewise(predictor: Any, frames_bgr: list[np.ndarray], maps: np.ndarray) -> tuple[dict, dict]:
    masks, confidences = {}, {}
    for index, frame_map in enumerate(maps):
        heat = normalized_heat(frame_map)
        peak_y, peak_x = np.unravel_index(int(np.argmax(heat)), heat.shape)
        masks[index], confidences[index] = point_mask_by_reference(
            predictor, frames_bgr[index], clamp_point(int(peak_x), int(peak_y)), reference_region(frame_map))
    return masks, confidences


def predict_video(head: ScoreHead, predictor: Any, frames_bgr: list[np.ndarray], mode: str = "default_seed",
                  framewise: bool = False, transforms: list[tuple[int, int, int, int]] | None = None,
                  skip_below: float | None = None) -> VideoPrediction:
    """Run Algorithm 1 on letterboxed BGR frames.

    mode="default_seed": the final pipeline's seed (point-seeded candidate tracks).
    mode="box_consensus": union-box seed refinement (ablation; needs the frame-wise masks).
    ``framewise`` also computes the per-frame point masks (needed only for a fallback).
    ``transforms`` (the letterbox of each frame) enables the frame gate.
    ``skip_below``: when the video probability is below it, MedSAM2 is not run at all;
    pass the video gate here -- the gate erases every mask of such a video anyway.
    """
    if mode not in ("default_seed", "box_consensus"):
        raise ValueError(f"unknown mode {mode!r}")
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]
    with torch.inference_mode():
        maps, probability, logits = evidence_maps(head, predictor, frames_rgb, return_logits=True)
    seed_index = int(np.argmax(maps.max(axis=(1, 2))))                         # Eq. 12
    autocast = dict(device_type="cuda", dtype=torch.bfloat16)
    prediction = VideoPrediction(seed_index, probability)
    if transforms is not None:
        prediction.frame_peaks = frame_peak_probabilities(logits, transforms)
    if skip_below is not None and probability < skip_below:
        return prediction
    if mode == "default_seed":
        with torch.inference_mode(), torch.autocast(**autocast):
            prediction.temporal_masks, prediction.temporal_confidences = _candidate_tracks(
                predictor, frames_bgr, maps, seed_index)
    if framewise or mode == "box_consensus":
        with torch.autocast(**autocast):
            prediction.framewise_masks, prediction.framewise_confidences = _framewise(predictor, frames_bgr, maps)
    if mode == "default_seed":
        return prediction
    seed = box_consensus_seed(predictor, frames_bgr[seed_index], normalized_heat(maps[seed_index]),
                              prediction.framewise_masks[seed_index])
    prediction.temporal_masks, prediction.temporal_confidences = propagate(
        predictor.model, frames_bgr, seed_index, seed)
    return prediction
