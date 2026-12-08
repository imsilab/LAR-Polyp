#!/usr/bin/env python3
"""KD plan step 3: record the 4-layer memory-attention teacher on SUN-SEG train (yhpark, 2026-11-25).

The final TMI pipeline (``cache_memjpeg``, default seed, up to 5 candidate tracks, both
directions) is run on the train recordings exactly as at inference.  No ground truth is read:
the seed and the candidate tracks come from the evidence head.  Every memory-attention call
of every candidate track is recorded, i.e. what a student memory attention must reproduce:

  per video   curr_pos                       (1024, 1, 256)  position encoding of the current frame
  per frame   curr                           (1024, 1, 256)  current frame feature (input)
              high_res                       [(1,32,128,128), (1,64,64,64)]  decoder skip features
  per call    track, t, reverse              candidate index, frame index, propagation direction
              memory, memory_pos             (N, 1, 64)      memory bank tokens (N = spatial + pointer)
              num_obj_ptr_tokens             int             object-pointer tokens at the end of memory
              out                            (1024, 1, 256)  teacher output (normed, seq-first)
              low_res_multimasks, ious,      teacher decoder outputs on ``out`` (mask KD target)
              low_res_masks, object_score_logits

Frame features are shared by all candidate tracks (the image encoder is cached per video), so
they are stored once per frame.  Tensors are stored in bfloat16 (the pipeline runs the
propagation under bf16 autocast).  Intermediate layer outputs are not stored: they can be
recomputed from ``curr``/``memory`` with the frozen teacher during training.

By default only recordings that pass the video gate are propagated (as at inference);
``--all-videos`` propagates every train recording.  One file per recording in
``<output-dir>/videos/<sample_id>.pt``; existing files are skipped (resume).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# wsvps (TMI pipeline, copied from imsilab/Polyp-Segmentation minjae/tmi_polyp_seg) = ../third_party
RELEASE = Path(os.environ.get("WSVPS_ROOT", ROOT / "third_party"))
for path in (ROOT, RELEASE, RELEASE / "scripts"):
    sys.path.insert(0, str(path))

MB = 1024 ** 2


def to_store(x):
    import torch
    return x.detach().to("cpu", torch.bfloat16).clone() if torch.is_tensor(x) else x


def nbytes(obj) -> int:
    import torch
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(v) for v in obj)
    return 0


class TeacherRecorder:
    """Hooks on ``model._track_step`` and ``model.memory_attention`` (forward with kwargs)."""

    def __init__(self, model) -> None:
        self.on = False
        self.track = -1
        self.ctx: dict | None = None
        self.reset()
        original = model._track_step

        def track_step(*args, **kwargs):
            if not self.on:
                return original(*args, **kwargs)
            frame_idx = kwargs.get("frame_idx", args[0] if args else None)
            reverse = kwargs.get("track_in_reverse", args[9] if len(args) > 9 else False)
            self.ctx = {"t": int(frame_idx), "reverse": bool(reverse)}
            result = original(*args, **kwargs)
            current_out, sam_outputs, high_res_features, _pix_feat = result
            ctx, self.ctx = self.ctx, None
            if "memory" in ctx:                              # a memory-conditioned frame (not the seed)
                t = ctx["t"]
                if t not in self.frames:
                    self.frames[t] = {"curr": ctx.pop("curr"),
                                      "high_res": [to_store(h) for h in (high_res_features or [])]}
                else:
                    ctx.pop("curr")
                low_res_multimasks, _hr_multi, ious, low_res_masks, _hr, _ptr, object_score_logits = sam_outputs
                ctx.update({"track": self.track, "low_res_multimasks": to_store(low_res_multimasks),
                            "ious": to_store(ious), "low_res_masks": to_store(low_res_masks),
                            "object_score_logits": to_store(object_score_logits)})
                self.calls.append(ctx)
            return result
        model._track_step = track_step

        def pre(_module, _args, kwargs):
            if self.on and self.ctx is not None:
                curr = kwargs["curr"][0] if isinstance(kwargs["curr"], list) else kwargs["curr"]
                curr_pos = kwargs["curr_pos"][0] if isinstance(kwargs["curr_pos"], list) else kwargs["curr_pos"]
                if self.curr_pos is None:
                    self.curr_pos = to_store(curr_pos)
                self.ctx.update({"curr": to_store(curr), "memory": to_store(kwargs["memory"]),
                                 "memory_pos": to_store(kwargs["memory_pos"]),
                                 "num_obj_ptr_tokens": int(kwargs.get("num_obj_ptr_tokens", 0))})

        def post(_module, _args, _kwargs, output):
            if self.on and self.ctx is not None:
                self.ctx["out"] = to_store(output)

        model.memory_attention.register_forward_pre_hook(pre, with_kwargs=True)
        model.memory_attention.register_forward_hook(post, with_kwargs=True)

    def reset(self) -> None:
        self.frames: dict[int, dict] = {}
        self.calls: list[dict] = []
        self.curr_pos = None
        self.track = -1


def run(args) -> None:
    import cv2
    import torch
    import wsvps.inference as inf
    from wsvps.data import read_manifest
    from wsvps.inference import VIDEO_GATE
    from wsvps.medsam2 import frame_paths, letterbox_cv2, load_decoder, load_predictor
    from wsvps.score_head import load_score_head
    from lightweight.src import candidate_log
    from lightweight.src.fast_inference import enable

    device = torch.device("cuda")
    predictor = load_predictor(args.medsam2_repo, args.medsam2_checkpoint, args.medsam2_config, device)
    decoder_epoch = load_decoder(predictor, args.decoder, device)
    head = load_score_head(args.score_head, device)
    candidate_log.install()                                  # records the kept candidate per video
    enable(args.mode, predictor)
    model = predictor.model
    layers = len(model.memory_attention.layers)
    if layers != 4:
        raise SystemExit(f"★실패★ teacher must have 4 memory-attention layers, found {layers}")
    recorder = TeacherRecorder(model)

    original_propagate = inf.propagate                        # numbers the candidate tracks

    def numbered_propagate(*a, **k):
        recorder.track += 1
        return original_propagate(*a, **k)
    inf.propagate = numbered_propagate

    rows = read_manifest(args.manifest, set(args.splits))
    if args.max_videos:
        rows = rows[:args.max_videos]
    out_dir = Path(args.output_dir)
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.jsonl"
    print(f"teacher: 4 layers, decoder epoch {decoder_epoch}, mode {args.mode}, "
          f"{len(rows)} recordings ({', '.join(args.splits)}), gate {'off' if args.all_videos else VIDEO_GATE}",
          flush=True)

    total_mb, total_calls, started = 0.0, 0, time.perf_counter()
    for number, row in enumerate(rows, 1):
        target = out_dir / "videos" / f"{row['sample_id']}.pt"
        if target.exists():
            continue
        boxed = [letterbox_cv2(cv2.imread(str(p))) for p in frame_paths(row["source_path"])]
        frames, transforms = [b[0] for b in boxed], [b[1] for b in boxed]
        recorder.reset()
        candidate_log.CURRENT["id"] = row["sample_id"]
        recorder.on = True
        prediction = inf.predict_video(head, predictor, frames, mode="default_seed", transforms=transforms,
                                       skip_below=None if args.all_videos else VIDEO_GATE)
        recorder.on = False
        gated = prediction.gated(VIDEO_GATE)
        entry = {"sample_id": row["sample_id"], "split": row["split"], "label": int(row["label"]),
                 "frames": len(frames), "video_probability": float(prediction.video_probability),
                 "passes_video_gate": int(not gated), "seed_index": int(prediction.seed_index),
                 "calls": len(recorder.calls), "tracks": recorder.track + 1}
        if recorder.calls:
            info = candidate_log.RECORDS.get(row["sample_id"], {})
            payload = {**entry, "selected_track": info.get("selected"), "evidence_scores": info.get("evidence_scores"),
                       "decoder_epoch": decoder_epoch, "mode": args.mode, "curr_pos": recorder.curr_pos,
                       "frame_feats": recorder.frames, "calls": recorder.calls}
            torch.save(payload, target)
            size = nbytes(payload) / MB
            entry.update({"selected_track": info.get("selected"), "mb": round(size, 1)})
            total_mb += size
            total_calls += len(recorder.calls)
        with index_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        print(f"  [{number}/{len(rows)}] {row['sample_id']} T={len(frames)} p={prediction.video_probability:.2f} "
              f"tracks={entry['tracks']} calls={entry['calls']} {entry.get('mb', 0):.0f} MB "
              f"(total {total_mb / 1024:.2f} GB, {time.perf_counter() - started:.0f}s)", flush=True)
    print(f"recorded {total_calls} memory-attention calls, {total_mb / 1024:.2f} GB in {out_dir}/videos", flush=True)
    print("DUMP_DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--score-head", required=True)
    parser.add_argument("--decoder", required=True)
    parser.add_argument("--medsam2-repo", required=True)
    parser.add_argument("--medsam2-checkpoint", required=True)
    parser.add_argument("--medsam2-config", default="configs/sam2.1_hiera_t512.yaml")
    parser.add_argument("--mode", default="cache_memjpeg")
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--all-videos", action="store_true", help="propagate recordings below the video gate too")
    parser.add_argument("--max-videos", type=int, default=0, help="0 = all (smoke test: e.g. 2)")
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
