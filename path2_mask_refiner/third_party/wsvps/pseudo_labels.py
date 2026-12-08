"""Annotation-free pseudo-labels and decoder teacher masks (Sec. III-B, III-C).

For each frame, a 32x32 grid of point prompts is decoded independently by the
pretrained MedSAM2. Masks passing the confidence / stability / area filters
are max-fused into a 32x32 soft target Q_t and support Omega_t (Eq. 5). On
negative videos, the same accepted masks mark confuser cells C_t.

Positive videos also store the decoder's pixel teacher: the 512x512 union of the
accepted masks that produced the cell teacher B_t (peak confidence, touching B_t),
restricted to B_t's cells.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.ndimage import label as connected_components

from .medsam2 import INPUT_SIZE, MAP_SIZE

CONFIDENCE_THRESHOLD = 0.8
STABILITY_THRESHOLD = 0.7
MAX_AREA_FRACTION = 0.5
GRID_SIZE = 32
PEAK_TOLERANCE = 2e-3       # accepted masks within this of the frame peak form the pixel teacher
_CONNECTIVITY_8 = np.ones((3, 3), dtype=int)


def grid_points(size: int = INPUT_SIZE, grid: int = GRID_SIZE) -> list[tuple[float, float]]:
    """grid x grid points evenly spaced with a margin, (x, y) in pixels."""
    coords = [round((i + 1) / (grid + 1) * size) for i in range(grid)]
    return [(float(x), float(y)) for y in coords for x in coords]


def mask_to_cell(mask: np.ndarray, map_size: int = MAP_SIZE) -> np.ndarray:
    """A cell is covered if any of its (512/32)^2 pixels lies inside the mask."""
    block = mask.shape[0] // map_size
    return mask.reshape(map_size, block, map_size, block).any(axis=(1, 3))


@torch.no_grad()
def decode_points(predictor: Any, points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Decode every point as its own single-output prompt in one batched call.
    Requires ``predictor.set_image`` to have been called on the frame."""
    coords = torch.as_tensor(np.asarray(points, dtype=np.float32), device=predictor.device)
    in_points = predictor._transforms.transform_coords(coords, normalize=True, orig_hw=predictor._orig_hw[-1])
    in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=in_points.device)
    masks, ious, _ = predictor._predict(in_points[:, None, :], in_labels[:, None],
                                        multimask_output=False, return_logits=True)
    logits = masks.squeeze(1).float()
    return (logits > 0).cpu().numpy(), ious.squeeze(1).float().cpu().numpy(), logits


def stability_scores(logits: torch.Tensor) -> np.ndarray:
    """SAM2 stability score: IoU of masks binarized at logit offsets +-1."""
    from sam2.utils.amg import calculate_stability_score
    return calculate_stability_score(logits, 0.0, 1.0).cpu().numpy()


def frame_pseudo_map(predictor: Any, frame_rgb: np.ndarray, points: list[tuple[float, float]],
                     pixel_teacher: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """One frame -> (target Q_t float32 [32,32], support Omega_t bool [32,32],
    pixel teacher bool [512,512] when ``pixel_teacher`` else None)."""
    predictor.set_image(frame_rgb)
    target = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float32)
    valid = np.zeros((MAP_SIZE, MAP_SIZE), dtype=bool)
    masks, confidences, logits = decode_points(predictor, points)
    stability = stability_scores(logits)
    area = masks.reshape(masks.shape[0], -1).mean(axis=1)
    accepted = (stability >= STABILITY_THRESHOLD) & (area <= MAX_AREA_FRACTION) & (confidences >= CONFIDENCE_THRESHOLD)
    cells = {}
    for index in np.flatnonzero(accepted):
        cells[index] = cell = mask_to_cell(masks[index])
        target = np.where(cell & (float(confidences[index]) > target), float(confidences[index]), target)
        valid |= cell
    if not pixel_teacher:
        return target, valid, None
    pixels = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=bool)
    teacher = teacher_masks(torch.from_numpy(target[None]), torch.from_numpy(valid[None]))[0].numpy()
    touching = [i for i, cell in cells.items() if (cell & teacher).any()]
    if teacher.any() and touching:
        peak = float(confidences[touching].max())
        chosen = [i for i in touching if confidences[i] >= peak - PEAK_TOLERANCE]
        block = INPUT_SIZE // MAP_SIZE
        pixels = masks[chosen].any(axis=0) & np.kron(teacher, np.ones((block, block), dtype=bool))
    return target, valid, pixels


def video_pseudo_labels(predictor: Any, frames_rgb: list[np.ndarray], label: int) -> dict[str, Any]:
    """Pseudo-label payload for one training video.

    Positive: {'target': Q, 'valid': Omega, 'teacher_pixels': packed 512x512 pixel
    teacher per frame, 'teacher_shape'}. Negative: target 0 and all cells valid,
    plus 'confuser' = cells covered by accepted masks.
    """
    points = grid_points()
    maps = [frame_pseudo_map(predictor, frame, points, pixel_teacher=label == 1) for frame in frames_rgb]
    targets = np.stack([m[0] for m in maps]).astype(np.float32)
    valids = np.stack([m[1] for m in maps])
    if label == 1:
        pixels = np.stack([m[2] for m in maps])
        return {"target": torch.from_numpy(targets), "valid": torch.from_numpy(valids),
                "teacher_pixels": torch.from_numpy(np.packbits(pixels, axis=-1)),
                "teacher_shape": tuple(pixels.shape)}
    shape = (len(frames_rgb), MAP_SIZE, MAP_SIZE)
    return {
        "target": torch.zeros(shape, dtype=torch.float32),
        "valid": torch.ones(shape, dtype=torch.bool),
        "confuser": torch.from_numpy(valids),
    }


# --------------------------------------------------------------------------- #
# Decoder teacher (Eq. 9)
# --------------------------------------------------------------------------- #
def keep_largest_component(target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per frame, keep the largest 8-connected component of Omega_t; the other
    components are reassigned to background (target 0)."""
    target = target.copy()
    for t in range(valid.shape[0]):
        if not valid[t].any():
            continue
        labels, count = connected_components(valid[t], structure=_CONNECTIVITY_8)
        if count <= 1:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        target[t] = np.where(valid[t] & (labels != int(np.argmax(sizes))), 0.0, target[t])
    return target


def teacher_masks(target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """B_t: cells of the component-filtered target that attain the frame-wise
    maximum confidence, i.e. the region of the most confident MedSAM2 mask."""
    filtered = torch.from_numpy(keep_largest_component(target.numpy(), valid.numpy().astype(bool)))
    binary = filtered > 0.5
    scores = torch.where(binary, filtered, torch.zeros_like(filtered))
    peak = scores.flatten(1).max(dim=1).values.view(-1, 1, 1)
    return binary & (peak > 0) & (filtered >= peak)


def pixel_teacher_masks(payload: dict[str, Any]) -> np.ndarray:
    """Unpack the stored pixel teacher, shape (T, 512, 512) bool."""
    if "teacher_pixels" not in payload:
        raise KeyError("pseudo-label file has no pixel teacher; regenerate it with generate_pseudo_labels.py")
    shape = tuple(int(v) for v in payload["teacher_shape"])
    packed = payload["teacher_pixels"].numpy()
    return np.unpackbits(packed, axis=-1, count=shape[-1]).astype(bool).reshape(shape)
