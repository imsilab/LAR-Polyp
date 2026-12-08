"""Manifest I/O, ground-truth masks, and metrics."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

TEST_SPLITS = ("test_easy_seen", "test_easy_unseen", "test_hard_seen", "test_hard_unseen")


def read_manifest(path: str | Path, splits: set[str] | None = None, label: str | None = None) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if splits is not None:
        rows = [r for r in rows if r["split"] in splits]
    if label is not None:
        rows = [r for r in rows if r["label"] == label]
    return rows


def mask_paths(row: dict[str, str]) -> list[Path]:
    return sorted(Path(row["mask_path"]).glob("frame*.png"))


def read_mask(path: Path, native_hw: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != native_hw:
        mask = cv2.resize(mask, (native_hw[1], native_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def dice(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction, target = prediction.astype(bool), target.astype(bool)
    total = int(prediction.sum()) + int(target.sum())
    return 2.0 * int(np.logical_and(prediction, target).sum()) / total if total else 1.0


def auroc(labels: list[int], scores: list[float]) -> float:
    labels_np, scores_np = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    positive, negative = scores_np[labels_np == 1], scores_np[labels_np == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    return float((positive[:, None] > negative).mean() + 0.5 * (positive[:, None] == negative).mean())
