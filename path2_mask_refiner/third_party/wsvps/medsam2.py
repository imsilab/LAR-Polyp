"""MedSAM2 loading, letterboxing, and frozen image encoding.

Two letterbox implementations are kept on purpose. Training-side artifacts
(cached embeddings, pseudo-labels) were produced with the PIL letterbox, and
inference with the OpenCV letterbox, as in the experiments reported in the
paper. Using the matching variant at each stage reproduces the reported
numbers exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

INPUT_SIZE = 512       # sam2.1_hiera_t512 native resolution
MAP_SIZE = 32          # 512 / 16 (image-embedding stride)
EMBED_CHANNELS = 256
ENCODER_CHUNK = 32     # frames per encoder call (long videos exceed kernel limits otherwise)


def load_predictor(repo: str | Path, checkpoint: str | Path, config: str, device: torch.device) -> Any:
    """Return a SAM2ImagePredictor wrapping the MedSAM2 video model.

    The same underlying model serves single-frame prompting
    (``predictor.predict``) and video propagation (``predictor.model``).
    """
    repo = Path(repo).resolve()
    if not (repo / "sam2" / "__init__.py").is_file():
        raise FileNotFoundError(f"MedSAM2 repository not found: {repo}")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"MedSAM2 checkpoint not found: {checkpoint}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    video_model = build_sam2_video_predictor(
        config_file=config, ckpt_path=str(checkpoint), device=str(device), apply_postprocessing=False,
    )
    return SAM2ImagePredictor(video_model)


def load_decoder(predictor: Any, checkpoint: str | Path, device: torch.device) -> int | None:
    """Load an adapted mask decoder into the (shared) MedSAM2 model."""
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    predictor.model.sam_mask_decoder.load_state_dict(payload["mask_decoder"])
    return payload.get("epoch")


# --------------------------------------------------------------------------- #
# Letterboxing
# --------------------------------------------------------------------------- #
def letterbox_pil(image: Image.Image, size: int = INPUT_SIZE) -> np.ndarray:
    """Fit the long side to ``size`` and pad with black (RGB uint8)."""
    width, height = image.size
    scale = size / max(width, height)
    resized = (round(width * scale), round(height * scale))
    left, top = (size - resized[0]) // 2, (size - resized[1]) // 2
    canvas = Image.new("RGB", (size, size))
    canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), (left, top))
    return np.asarray(canvas).copy()


def letterbox_cv2(frame_bgr: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """OpenCV letterbox. Returns the BGR canvas and (left, top, width, height)."""
    height, width = frame_bgr.shape[:2]
    scale = size / max(width, height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    left, top = (size - resized_width) // 2, (size - resized_height) // 2
    resized = cv2.resize(frame_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas, (left, top, resized_width, resized_height)


def undo_letterbox(mask: np.ndarray | None, transform: tuple[int, int, int, int],
                   native_hw: tuple[int, int]) -> np.ndarray:
    """Map a model-space mask back to the native frame resolution."""
    height, width = native_hw
    if mask is None:
        return np.zeros((height, width), dtype=bool)
    left, top, resized_width, resized_height = transform
    cropped = np.asarray(mask, dtype=bool)[top:top + resized_height, left:left + resized_width]
    return cv2.resize(cropped.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def frame_paths(directory: str | Path) -> list[Path]:
    paths = sorted(Path(directory).glob("frame*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frame*.jpg in {directory}")
    return paths


def load_frames_pil_letterbox(directory: str | Path) -> list[np.ndarray]:
    """Frames of one video as letterboxed RGB arrays (training-side preprocessing)."""
    return [letterbox_pil(Image.open(path).convert("RGB")) for path in frame_paths(directory)]


# --------------------------------------------------------------------------- #
# Frozen encoder
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode(predictor: Any, frames_rgb: list[np.ndarray]) -> torch.Tensor:
    """Frozen MedSAM2 image embeddings, shape (T, 256, 32, 32)."""
    chunks = []
    for start in range(0, len(frames_rgb), ENCODER_CHUNK):
        predictor.set_image_batch(frames_rgb[start:start + ENCODER_CHUNK])
        chunks.append(predictor._features["image_embed"])
    return torch.cat(chunks, dim=0)
