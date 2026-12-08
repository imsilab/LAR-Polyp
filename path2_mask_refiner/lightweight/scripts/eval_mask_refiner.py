#!/usr/bin/env python3
"""Path 2: evaluate the mask refiner on SUN-SEG val+test against GT and the teacher (yhpark, 2026-11-30).

Input: teacher recordings of the val/test videos that pass the video gate (dump_kd_teacher.py
--splits val test_*), the manifest (GT masks, read only here), and refiner checkpoints.
Only the selected track is used (= the final pipeline's masks).  Along each propagation
direction the frames are numbered i = 1, 2, ... by their distance from the seed; the seed frame
itself is not recorded and is left out of every protocol (same frames for all rows).

Protocols (which mask each non-seed frame gets):
  teacher       teacher mask everywhere (= the current pipeline, Path 3 on every frame)
  copy1         previous frame's teacher mask unchanged (one step, teacher-forced)
  refine1       refiner on the previous frame's teacher mask (one step, teacher-forced)
  chainK        frames i = 1, 1+K, 1+2K, ... keep the teacher mask (Path 3); the K-1 frames in
                between are refined from the previous output, refined or not (Path 2 chain)
  chainall      only i = 1 keeps the teacher mask; every later frame is refined in a chain
  copyall       only i = 1 keeps the teacher mask; every later frame copies it
Post-processing as in the pipeline: 128 -> 512 bilinear, > 0, largest component, frame gate
(score-map peak probability < 0.5 -> empty), undo letterbox, Dice against GT at native size.

Reported per protocol: Path 2 share of frames, D_all (negative frames: 1 if empty), D+ (GT-positive
frames), FP (GT-negative frames with a mask), Dice vs teacher.  Timing: refiner vs 4-layer memory
attention + SAM decoder on the same recorded calls (B = 1, bf16, CUDA events).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# wsvps (TMI pipeline, copied from imsilab/Polyp-Segmentation minjae/tmi_polyp_seg) = ../third_party
RELEASE = Path(os.environ.get("WSVPS_ROOT", ROOT / "third_party"))
for path in (ROOT, RELEASE, RELEASE / "scripts"):
    sys.path.insert(0, str(path))


def protocol_masks(name, order, teacher, refine):
    """order: frame indices along one direction (i = 1, 2, ...); returns {t: logits or None}."""
    out, prev = {}, None
    for i, t in enumerate(order, 1):
        if name == "teacher":
            m = teacher[t]
        elif name in ("copy1", "refine1"):
            if i == 1:
                m = teacher[t]                                  # its previous frame is the seed
            else:
                p = teacher[order[i - 2]]
                m = p if name == "copy1" else refine(t, p)
        else:
            k = {"chainall": 10 ** 9, "copyall": 10 ** 9}.get(name) or int(name[5:])
            if (i - 1) % k == 0:
                m = teacher[t]
            else:
                m = prev if name == "copyall" else refine(t, prev)
        out[t], prev = m, m
    return out


def is_path2(name, i, k_map):
    if name == "teacher" or i == 1:
        return False
    if name in ("copy1", "refine1"):
        return True
    k = k_map[name]
    return (i - 1) % k != 0


def run(args) -> None:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from wsvps.data import dice, mask_paths, read_manifest, read_mask
    from wsvps.inference import FRAME_GATE, frame_peak_probabilities, largest_component
    from wsvps.medsam2 import frame_paths, letterbox_cv2, load_decoder, load_predictor, undo_letterbox
    from wsvps.score_head import load_score_head
    from lightweight.src.mask_refiner import frame_inputs, load_refiner

    device = torch.device("cuda")
    predictor = load_predictor(args.medsam2_repo, args.medsam2_checkpoint, args.medsam2_config, device)
    load_decoder(predictor, args.decoder, device)
    model = predictor.model
    no_mem = model.no_mem_embed.detach().float()
    head = load_score_head(args.score_head, device)
    rows = {r["sample_id"]: r for r in read_manifest(args.manifest)}
    files = sorted(Path(args.data, "videos").glob("*.pt"))
    if args.max_videos:
        files = files[:args.max_videos]
    refiners = {Path(p).stem if len(args.refiners) == 1 else f"{Path(p).parent.name}/{Path(p).stem}":
                load_refiner(p, device)[0] for p in args.refiners}
    chain_names = [f"chain{k}" for k in args.chains]
    k_map = {**{f"chain{k}": k for k in args.chains}, "chainall": 10 ** 9, "copyall": 10 ** 9}
    protocols = [("teacher", None), ("copy1", None), ("copyall", None)]
    for r in refiners:
        protocols += [(f"refine1", r)] + [(c, r) for c in chain_names] + [("chainall", r)]

    records = {f"{p}|{r or ''}": [] for p, r in protocols}
    timing_calls = []
    for number, path in enumerate(files, 1):
        d = torch.load(path, map_location="cpu", weights_only=False)
        row = rows[d["sample_id"]]
        native = [cv2.imread(str(p)) for p in frame_paths(row["source_path"])]
        transforms = [letterbox_cv2(f)[1] for f in native]
        gts = ([read_mask(m, f.shape[:2]) for m, f in zip(mask_paths(row), native)] if row["label"] == "1"
               else [np.zeros(f.shape[:2], bool) for f in native])
        sel = d["selected_track"]
        feats = {t: v for t, v in d["frame_feats"].items()}
        cache = {}

        def inputs(t):
            if t not in cache:
                curr = feats[t]["curr"].to(device).float()
                embed, score = frame_inputs(curr, no_mem, head)
                cache[t] = (embed, score, [h.to(device).float() for h in feats[t]["high_res"]])
            return cache[t]

        scores = {t: inputs(t)[1][0].float().cpu().numpy() for t in feats}
        peaks = {t: p for t, p in zip(sorted(scores), frame_peak_probabilities(
            np.stack([scores[t][0] for t in sorted(scores)]), [transforms[t] for t in sorted(scores)]).values())}
        directions = {False: [], True: []}
        teacher = {}
        for c in d["calls"]:
            if c["track"] == sel:
                directions[c["reverse"]].append(c["t"])
                teacher[c["t"]] = c["low_res_masks"].to(device).float().reshape(1, 1, 128, 128)
            if len(timing_calls) < args.timing_calls and c["track"] == sel:
                timing_calls.append({"call": c, "curr": feats[c["t"]]["curr"], "curr_pos": d["curr_pos"],
                                     "high_res": feats[c["t"]]["high_res"]})

        for proto, rname in protocols:
            refiner = refiners.get(rname)

            def refine(t, prev):
                embed, score, high_res = inputs(t)
                with torch.no_grad():
                    return refiner(embed, score, high_res, prev)
            for reverse, order in directions.items():
                order = sorted(order, reverse=reverse)
                masks = protocol_masks(proto, order, teacher, refine)
                for i, t in enumerate(order, 1):
                    logit512 = F.interpolate(masks[t].clamp(-20, 20), size=(512, 512), mode="bilinear",
                                             align_corners=False)[0, 0]
                    tm512 = F.interpolate(teacher[t].clamp(-20, 20), size=(512, 512), mode="bilinear",
                                          align_corners=False)[0, 0]
                    gated = peaks[t] < FRAME_GATE
                    pred = None if gated else largest_component((logit512 > 0).cpu().numpy())
                    tpred = None if gated else largest_component((tm512 > 0).cpu().numpy())
                    pred_n = undo_letterbox(pred, transforms[t], native[t].shape[:2])
                    teach_n = undo_letterbox(tpred, transforms[t], native[t].shape[:2])
                    records[f"{proto}|{rname or ''}"].append({
                        "video": d["sample_id"], "t": t, "i": i, "label": int(row["label"]),
                        "gt_positive": int(gts[t].any()), "pred_nonempty": int(pred_n.any()),
                        "dice": dice(pred_n, gts[t]), "vs_teacher": dice(pred_n, teach_n),
                        "path2": int(is_path2(proto, i, k_map))})
        print(f"  [{number}/{len(files)}] {d['sample_id']} frames {len(native)} seed {d['seed_index']}", flush=True)
        del d, cache

    def summarize(rs):
        pos = [r["dice"] for r in rs if r["gt_positive"]]
        neg = [r["pred_nonempty"] for r in rs if not r["gt_positive"]]
        return {"frames": len(rs), "path2_share": float(np.mean([r["path2"] for r in rs])),
                "D_all": float(np.mean([r["dice"] for r in rs])), "D_pos": float(np.mean(pos)) if pos else float("nan"),
                "FP": float(np.mean(neg)) if neg else float("nan"),
                "vs_teacher": float(np.mean([r["vs_teacher"] for r in rs]))}
    table = [{"protocol": k.split("|")[0], "refiner": k.split("|")[1], **summarize(v)} for k, v in records.items()]

    # timing on recorded calls: refiner vs memory attention + decoder (B = 1, bf16)
    timing = {}
    if timing_calls:
        autocast = dict(device_type="cuda", dtype=torch.bfloat16)

        def measure(fn, reps=3):
            for tc in prepared[:5]:
                fn(tc)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(reps):
                for tc in prepared:
                    fn(tc)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / (reps * len(prepared))

        prepared = []
        for tc in timing_calls:
            c = tc["call"]
            prepared.append({"curr": tc["curr"].to(device), "curr_pos": tc["curr_pos"].to(device),
                             "memory": c["memory"].to(device), "memory_pos": c["memory_pos"].to(device),
                             "n_ptr": c["num_obj_ptr_tokens"], "high_res": [h.to(device) for h in tc["high_res"]],
                             "prev": c["low_res_masks"].to(device).float().reshape(1, 1, 128, 128)})

        @torch.no_grad()
        def full(p):
            with torch.autocast(**autocast):
                out = model.memory_attention(curr=[p["curr"]], curr_pos=[p["curr_pos"]], memory=p["memory"],
                                             memory_pos=p["memory_pos"], num_obj_ptr_tokens=p["n_ptr"])
                pix = out.permute(1, 2, 0).reshape(1, out.shape[-1], 32, 32)
                model._forward_sam_heads(backbone_features=pix, point_inputs=None, mask_inputs=None,
                                         high_res_features=p["high_res"], multimask_output=True)
        timing["memory_attention_4L+decoder_ms"] = measure(full)
        for rname, refiner in refiners.items():
            @torch.no_grad()
            def light(p, refiner=refiner):
                with torch.autocast(**autocast):
                    embed, score = frame_inputs(p["curr"], no_mem, head)
                    refiner(embed, score, [h for h in p["high_res"]], p["prev"])
            timing[f"refiner[{rname}]_ms"] = measure(light)
        timing["calls"] = len(timing_calls)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"table": table, "timing": timing, "refiners": args.refiners, "videos": len(files)},
              open(out_dir / "summary.json", "w"), indent=1)
    json.dump(records, open(out_dir / "records.json", "w"))
    print(f"\n{'protocol':<10} {'refiner':<28} {'frames':>6} {'Path2':>6} {'D_all':>7} {'D+':>7} {'FP':>6} {'vs-T':>6}")
    for r in table:
        print(f"{r['protocol']:<10} {r['refiner']:<28} {r['frames']:>6} {r['path2_share']:>6.2f} {r['D_all']:>7.4f} "
              f"{r['D_pos']:>7.4f} {r['FP']:>6.3f} {r['vs_teacher']:>6.3f}")
    print("timing per frame (ms):", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in timing.items()}))
    print("EVAL_REFINER_DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="dump_kd_teacher.py output for val/test")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--score-head", required=True)
    parser.add_argument("--decoder", required=True)
    parser.add_argument("--medsam2-repo", required=True)
    parser.add_argument("--medsam2-checkpoint", required=True)
    parser.add_argument("--medsam2-config", default="configs/sam2.1_hiera_t512.yaml")
    parser.add_argument("--refiners", nargs="+", required=True)
    parser.add_argument("--chains", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--timing-calls", type=int, default=100)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
