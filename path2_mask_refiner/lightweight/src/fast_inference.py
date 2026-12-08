"""Training-free speed-ups of the TMI final pipeline (lightweight follow-up, steps 1-2).

The final pipeline (``third_party/wsvps/inference.py``) propagates
5 candidate tracks per video in both directions.  Every propagation builds a new
MedSAM2 inference state, and MedSAM2 caches the image features of only the most
recent frame, so the image encoder runs ~7.5 times per input frame.  The release
code is left untouched; ``enable(mode, predictor)`` patches it at run time.

mode "none"          the release pipeline as is.
mode "cache"         (step 1) one image-feature cache per video, shared by all 5
                     tracks and both directions, and the seed frame's
                     ``set_image`` computed once instead of once per candidate.
                     Same inputs, same autocast -> expected bit-identical masks
                     (verified by ``lightweight/scripts/eval_fast_modes.py``).
mode "cache_nojpeg"  (steps 1+2) as "cache", and the frames are handed to MedSAM2
                     as a tensor instead of being written as JPEG (quality 100) to
                     a temporary folder and re-read for every track.  JPEG is
                     lossy even at quality 100, so masks may differ slightly ->
                     accuracy must be re-measured.  (Measured 2026-11-10: SUN all-frame
                     Dice 0.7876 -> 0.7830.)
mode "cache_memjpeg" as "cache_nojpeg", but each frame still goes through the same
                     JPEG (quality 100) encode -> PIL decode, in memory and once per
                     video: the MedSAM2 input is byte-identical to the release
                     pipeline -> expected bit-identical masks without the disk round trip.

The evidence pass (fp32 ``set_image_batch``) is not shared with propagation (bf16
autocast, video-predictor preprocessing): reusing it would change the numbers.
"""
from __future__ import annotations

from typing import Any

import io

import cv2
import numpy as np
from PIL import Image
import torch

import wsvps.inference as inf

MODES = ("none", "cache", "cache_nojpeg", "cache_memjpeg")
TENSOR_SOURCE = "__lightweight_tensor_frames__"
IMG_MEAN = (0.485, 0.456, 0.406)   # sam2.utils.misc.load_video_frames defaults
IMG_STD = (0.229, 0.224, 0.225)

_VIDEO: dict | None = None          # per-video cache, alive only inside _candidate_tracks
_VIDEO_SOURCE: dict[str, torch.Tensor | None] = {"images": None}   # tensor handed to init_state
_ORIGINAL: dict[str, Any] = {}
_SETTINGS = {"jpeg_in_memory": False}


def frames_to_tensor(frames_bgr: list[np.ndarray], image_size: int, jpeg_in_memory: bool = False) -> torch.Tensor:
    """What ``load_video_frames_from_jpg_images`` builds, minus the disk round trip:
    RGB, /255 in float64 (as ``_load_img_as_tensor``), stored float32, mean/std normalised.
    ``jpeg_in_memory``: first the release staging (``cv2.imwrite`` quality 100 -> PIL open,
    convert RGB, resize) done on an in-memory buffer, so the values match the release input."""
    images = torch.zeros(len(frames_bgr), 3, image_size, image_size, dtype=torch.float32)
    for index, frame in enumerate(frames_bgr):
        if frame.shape[:2] != (image_size, image_size):
            raise ValueError(f"frame {index} is {frame.shape[:2]}, expected letterboxed {image_size}x{image_size}")
        if jpeg_in_memory:
            ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
            if not ok:
                raise RuntimeError(f"failed to JPEG-encode frame {index}")
            with Image.open(io.BytesIO(buffer.tobytes())) as image:
                rgb = np.array(image.convert("RGB").resize((image_size, image_size))) / 255.0
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255.0
        images[index] = torch.from_numpy(rgb).permute(2, 0, 1)
    images -= torch.tensor(IMG_MEAN, dtype=torch.float32)[:, None, None]
    images /= torch.tensor(IMG_STD, dtype=torch.float32)[:, None, None]
    return images


def _propagate_from_tensor(video_model: Any, frames_bgr: list[np.ndarray], seed_index: int,
                           seed_mask: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """``inf.propagate`` without the temporary JPEG folder (same state options, same retain rule)."""
    jpeg = _SETTINGS["jpeg_in_memory"]
    if _VIDEO is not None and _VIDEO["images"] is None:
        _VIDEO["images"] = frames_to_tensor(frames_bgr, video_model.image_size, jpeg)
    images = _VIDEO["images"] if _VIDEO is not None else frames_to_tensor(frames_bgr, video_model.image_size, jpeg)
    _VIDEO_SOURCE["images"] = images
    masks: dict[int, np.ndarray] = {}
    confidences: dict[int, float] = {}
    state = video_model.init_state(TENSOR_SOURCE, offload_video_to_cpu=True, offload_state_to_cpu=False,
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



def enable(mode: str, predictor: Any) -> None:
    """Patch ``wsvps.inference`` (and the MedSAM2 model instance) for ``mode``.  Call once per process."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if mode == "none":
        return
    if _ORIGINAL:
        raise RuntimeError("fast_inference.enable() was already called in this process")
    import sam2.sam2_video_predictor as video_predictor_module

    model = predictor.model
    _ORIGINAL.update(candidate_tracks=inf._candidate_tracks, point_mask=inf.point_mask_by_reference,
                     propagate=inf.propagate, image_feature=model._get_image_feature,
                     load_video_frames=video_predictor_module.load_video_frames)

    def candidate_tracks(predictor_, frames_bgr, maps, seed_index):
        global _VIDEO
        _VIDEO = {"features": {}, "seed_frame": None, "images": None}
        try:
            return _ORIGINAL["candidate_tracks"](predictor_, frames_bgr, maps, seed_index)
        finally:
            _VIDEO = None
            _VIDEO_SOURCE["images"] = None

    def image_feature(inference_state, frame_idx, batch_size):
        if _VIDEO is None:
            return _ORIGINAL["image_feature"](inference_state, frame_idx, batch_size)
        hit = _VIDEO["features"].get(frame_idx)
        if hit is not None:
            inference_state["cached_features"] = {frame_idx: hit}
        features = _ORIGINAL["image_feature"](inference_state, frame_idx, batch_size)
        if hit is None:
            _VIDEO["features"][frame_idx] = inference_state["cached_features"][frame_idx]
        return features

    def point_mask(predictor_, frame_bgr, point, reference):
        if _VIDEO is None or _VIDEO["seed_frame"] is not frame_bgr:
            if _VIDEO is not None:
                _VIDEO["seed_frame"] = frame_bgr
            return _ORIGINAL["point_mask"](predictor_, frame_bgr, point, reference)
        # same seed frame as the previous candidate: its embedding is still set
        predictor_.set_image = lambda _image: None
        try:
            return _ORIGINAL["point_mask"](predictor_, frame_bgr, point, reference)
        finally:
            del predictor_.set_image          # back to the class method

    inf._candidate_tracks = candidate_tracks
    inf.point_mask_by_reference = point_mask
    model._get_image_feature = image_feature

    if mode in ("cache_nojpeg", "cache_memjpeg"):
        _SETTINGS["jpeg_in_memory"] = mode == "cache_memjpeg"
        def load_video_frames(video_path, image_size, offload_video_to_cpu, **kwargs):
            if isinstance(video_path, str) and video_path == TENSOR_SOURCE:
                images = _VIDEO_SOURCE["images"]
                if images is None or images.shape[-1] != image_size:
                    raise RuntimeError("tensor frames requested but none staged")
                return images, image_size, image_size      # letterboxed frames: height = width = image_size
            return _ORIGINAL["load_video_frames"](video_path=video_path, image_size=image_size,
                                                  offload_video_to_cpu=offload_video_to_cpu, **kwargs)
        video_predictor_module.load_video_frames = load_video_frames
        inf.propagate = _propagate_from_tensor
