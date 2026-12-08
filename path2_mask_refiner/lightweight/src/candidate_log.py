"""Record which candidate track the final pipeline keeps (2026-11-15).

``wsvps.inference._candidate_tracks`` propagates up to TOP_K_CANDIDATES point-seeded tracks
(the strongest evidence peaks of the seed frame, in peak order) and keeps track 0 unless
another track's mean in-box evidence beats it by TOP1_MARGIN.  It returns only the kept
track.  ``install()`` swaps in a copy of that function that behaves identically (same
calls, same order, every helper looked up on the module at call time so the
``fast_inference`` patches still apply) and also stores, per video, the candidates' evidence
scores and the kept index in ``RECORDS[current_id]``.  Install *before*
``fast_inference.enable`` so its wrapper wraps this one.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import wsvps.inference as inf

RECORDS: dict[str, dict] = {}
CURRENT = {"id": None}


def _instrumented(predictor: Any, frames_bgr: list[np.ndarray], maps: np.ndarray, seed_index: int):
    heat = inf.normalized_heat(maps[seed_index])
    reference = inf.reference_region(maps[seed_index])
    tracks, confidences, scores, peaks = [], [], [], []
    for x, y, value in inf.nms_peaks(heat, inf.TOP_K_CANDIDATES, inf.MIN_PEAK_DISTANCE):
        seed_mask, _ = inf.point_mask_by_reference(predictor, frames_bgr[seed_index], inf.clamp_point(x, y),
                                                   reference)
        track, confidence = inf.propagate(predictor.model, frames_bgr, seed_index, seed_mask)
        tracks.append(track)
        confidences.append(confidence)
        peaks.append(float(value))
    for track in tracks:
        frame_scores = []
        for t, frame_map in enumerate(maps):
            box = inf.bbox(track[t])
            if box is None:
                frame_scores.append(0.0)
                continue
            left, top = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
            right, bottom = min(int(np.ceil(box[2])), inf.INPUT_SIZE - 1), min(int(np.ceil(box[3])), inf.INPUT_SIZE - 1)
            region = frame_map[top:bottom + 1, left:right + 1] if right >= left and bottom >= top else frame_map[:0]
            frame_scores.append(float(region.mean()) if region.size else 0.0)
        scores.append(float(np.mean(frame_scores)) if frame_scores else 0.0)
    selected = 0
    if len(scores) > 1:
        alternative = 1 + int(np.argmax(scores[1:]))
        if scores[alternative] > scores[0] * (1.0 + inf.TOP1_MARGIN):
            selected = alternative
    RECORDS[CURRENT["id"]] = {"candidates": len(tracks), "selected": selected, "evidence_scores": scores,
                              "peak_values": peaks, "seed_index": int(seed_index)}
    return tracks[selected], confidences[selected]


def install() -> None:
    inf._candidate_tracks = _instrumented
