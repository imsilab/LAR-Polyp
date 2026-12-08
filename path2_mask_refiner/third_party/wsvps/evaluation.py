"""Frame-level evaluation on SUN-SEG clips (positive and polyp-free)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .data import auroc, dice, mask_paths, read_mask
from .inference import FRAME_GATE, VIDEO_GATE, predict_video
from .medsam2 import frame_paths, letterbox_cv2, undo_letterbox
from .score_head import ScoreHead


def evaluate_rows(head: ScoreHead, predictor: Any, rows: list[dict[str, str]], mode: str = "default_seed",
                  fallback: float | None = None, gate: float | None = VIDEO_GATE,
                  frame_gate: float | None = FRAME_GATE, log_every: int = 10) -> tuple[list[dict], list[dict]]:
    """Per-frame records and per-video records.

    Every frame of every clip is scored. Frames of polyp-free clips, and frames
    of positive clips whose GT mask is empty, have an empty target: their Dice is
    1 when nothing is predicted and 0 otherwise. ``gt_positive`` marks the frames
    with a non-empty GT mask (the positive-frame Dice).

    Videos below the video gate are not segmented at all (the gate erases them);
    the frame gate empties frames whose peak score-map probability is below it.
    """
    records: list[dict] = []
    videos: list[dict] = []
    for clip_index, row in enumerate(rows, 1):
        frames = frame_paths(row["source_path"])
        masks = mask_paths(row) if row["label"] == "1" else [None] * len(frames)
        if len(frames) != len(masks):
            raise ValueError(f"frame/mask count mismatch in {row['sample_id']}")
        native = [cv2.imread(str(path)) for path in frames]
        boxed = [letterbox_cv2(frame) for frame in native]
        prediction = predict_video(head, predictor, [b[0] for b in boxed], mode=mode, framewise=fallback is not None,
                                   transforms=[b[1] for b in boxed], skip_below=gate)
        gated = prediction.gated(gate)
        videos.append({"split": row["split"], "case_id": row["case_id"], "sample_id": row["sample_id"],
                       "label": int(row["label"]), "frames": len(frames),
                       "probability": prediction.video_probability, "gated": int(gated)})
        for index, (frame_path, mask_path, frame, (_, transform)) in enumerate(zip(frames, masks, native, boxed)):
            target = (read_mask(mask_path, frame.shape[:2]) if mask_path is not None
                      else np.zeros(frame.shape[:2], dtype=bool))
            predicted = undo_letterbox(prediction.select(index, fallback, gate, frame_gate), transform, frame.shape[:2])
            records.append({"split": row["split"], "case_id": row["case_id"], "sample_id": row["sample_id"],
                            "label": int(row["label"]), "frame": frame_path.stem,
                            "gt_positive": int(target.any()), "pred_nonempty": int(predicted.any()),
                            "dice": dice(predicted, target), "target_area": float(target.mean()),
                            "pred_area": float(predicted.mean()), "video_gated": int(gated),
                            "frame_peak": prediction.frame_peaks[index],
                            "frame_gated": int(prediction.frame_gated(index, frame_gate))})
        if log_every and clip_index % log_every == 0:
            print(f"  [{clip_index}/{len(rows)}] frames={len(records)}", flush=True)
    return records, videos


# Share of polyp-free frames in the reported SUN-SEG set (val + test): 734 of 1,923 frames.
NEGATIVE_WEIGHT = 734 / 1923


def selection_score(records: list[dict], negative_weight: float = NEGATIVE_WEIGHT) -> dict:
    """Checkpoint-selection score on the validation split: the reported all-frame Dice
    estimated from validation alone,
        (1 - w) * Dice over GT-positive frames + w * (1 - share of polyp-free-video frames with a mask),
    with w the polyp-free share of the reported set.  The raw validation all-frame Dice would
    weight polyp-free frames ~2x more (the validation split is 84% polyp-free frames)."""
    positive = [r["dice"] for r in records if r["gt_positive"]]
    negative = [r["pred_nonempty"] for r in records if r["label"] == 0]
    if not positive or not negative:
        raise ValueError("selection needs GT-positive frames and polyp-free videos")
    positive_dice, false_positive = float(np.mean(positive)), float(np.mean(negative))
    return {"score": (1 - negative_weight) * positive_dice + negative_weight * (1 - false_positive),
            "positive_dice": positive_dice, "negative_frame_fp": false_positive}



def video_summary(videos: list[dict], gate: float = VIDEO_GATE) -> dict:
    positives = [v for v in videos if v["label"] == 1]
    negatives = [v for v in videos if v["label"] == 0]
    return {
        "positive_videos": len(positives), "negative_videos": len(negatives),
        "positive_detected": float(np.mean([v["probability"] >= gate for v in positives])) if positives else float("nan"),
        "negative_false_positive": float(np.mean([v["probability"] >= gate for v in negatives])) if negatives else float("nan"),
        "auroc": auroc([v["label"] for v in videos], [v["probability"] for v in videos]),
    }
