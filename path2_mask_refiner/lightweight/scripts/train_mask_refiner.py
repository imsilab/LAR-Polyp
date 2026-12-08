#!/usr/bin/env python3
"""Path 2: train the lightweight mask refiner on the step-3 teacher recordings (yhpark, 2026-11-30).

Weak supervision is kept: no ground truth is read.  The targets are the teacher pipeline's own
propagated masks (4-layer memory attention + adapted decoder, as recorded by dump_kd_teacher.py).

One training pair = consecutive frames of one candidate track in one propagation direction:
  input   frame t's image embedding and score map S_t (MIL head input / output),
          frame t's encoder skip features, the teacher mask of the previous frame (t-1 forward,
          t+1 backward) of the same track
  target  the teacher mask of frame t on that track (low-res logits, 128 x 128)
The first frame after the seed has no recorded previous mask (the seed mask is not dumped) and
is skipped.  The previous mask is randomly shifted / dilated / eroded during training so that the
module also learns to correct an imperfect previous mask (at inference the previous mask may come
from the refiner itself).

Held out: every 10th recording (same rule as train_ma_kd.py).  Reported on it each epoch:
  dice_vs_teacher       refiner mask vs teacher mask (128 x 128, > 0)
  copy_prev             the trivial Path 2 "reuse the previous mask unchanged" (printed once)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# wsvps (TMI pipeline, copied from imsilab/Polyp-Segmentation minjae/tmi_polyp_seg) = ../third_party
RELEASE = Path(os.environ.get("WSVPS_ROOT", ROOT / "third_party"))
for path in (ROOT, RELEASE, RELEASE / "scripts"):
    sys.path.insert(0, str(path))


def load_pairs(files, all_tracks: bool, device):
    """Frames (embedding inputs) and pairs (frame key, prev logits, target logits) of the given files."""
    import torch
    frames, pairs = {}, []
    for number, path in enumerate(files):
        d = torch.load(path, map_location="cpu", weights_only=False)
        for t, feats in d["frame_feats"].items():
            frames[(number, t)] = {"curr": feats["curr"].to(device),
                                   "high_res": [h.to(device) for h in feats["high_res"]]}
        sequences = {}
        for c in d["calls"]:
            if not all_tracks and c["track"] != d["selected_track"]:
                continue
            sequences.setdefault((c["track"], c["reverse"]), {})[c["t"]] = c["low_res_masks"]
        for (track, reverse), masks in sequences.items():
            step = 1 if reverse else -1                       # previous frame index in this direction
            for t, target in masks.items():
                prev = masks.get(t + step)
                if prev is not None:
                    pairs.append({"key": (number, t), "prev": prev.to(device), "target": target.to(device),
                                  "selected": int(track == d["selected_track"])})
        del d
    return frames, pairs


def augment(prev, max_shift: int):
    import torch
    import torch.nn.functional as F
    out = []
    for p in prev:                                            # (1, 128, 128) each
        p = p.clamp(-20, 20)
        if max_shift:
            dy, dx = random.randint(-max_shift, max_shift), random.randint(-max_shift, max_shift)
            p = torch.roll(p, shifts=(dy, dx), dims=(-2, -1))
        r = random.random()
        k = random.choice([3, 5])
        if r < 0.25:
            p = F.max_pool2d(p[None], k, 1, k // 2)[0]        # dilate
        elif r < 0.5:
            p = -F.max_pool2d(-p[None], k, 1, k // 2)[0]      # erode
        out.append(p)
    return torch.stack(out)


def batch_inputs(batch, frames, no_mem_embed, head):
    import torch
    from lightweight.src.mask_refiner import frame_inputs
    curr = torch.cat([frames[p["key"]]["curr"] for p in batch], 1).float()        # (1024, B, 256)
    embed, score = frame_inputs(curr, no_mem_embed.float(), head)
    high_res = [torch.cat([frames[p["key"]]["high_res"][i] for p in batch], 0).float() for i in range(2)]
    return embed, score, high_res


def soft_dice_loss(logits, target_bin):
    import torch
    prob = torch.sigmoid(logits).flatten(1)
    target = target_bin.flatten(1)
    return (1 - (2 * (prob * target).sum(1) + 1) / (prob.sum(1) + target.sum(1) + 1)).mean()


def dice_bin(a, b) -> list[float]:
    a, b = a.flatten(1).bool(), b.flatten(1).bool()
    inter = (a & b).sum(1).float()
    total = (a.sum(1) + b.sum(1)).float()
    return [1.0 if s == 0 else float(2 * i / s) for i, s in zip(inter.tolist(), total.tolist())]


def evaluate(model, pairs, frames, no_mem_embed, head, batch_size):
    import torch
    scores, copy = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            embed, score, high_res = batch_inputs(batch, frames, no_mem_embed, head)
            prev = torch.stack([p["prev"].float() for p in batch]).reshape(len(batch), 1, 128, 128)
            target = torch.stack([p["target"].float() for p in batch]).reshape(len(batch), 1, 128, 128)
            out = model(embed, score, high_res, prev)
            scores += dice_bin(out > 0, target > 0)
            copy += dice_bin(prev > 0, target > 0)
    return sum(scores) / len(scores), sum(copy) / len(copy)


def run(args) -> None:
    import torch
    import torch.nn.functional as F
    from wsvps.medsam2 import load_predictor
    from wsvps.score_head import load_score_head
    from lightweight.src.mask_refiner import MaskRefiner, save_refiner

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    predictor = load_predictor(args.medsam2_repo, args.medsam2_checkpoint, args.medsam2_config, device)
    no_mem_embed = predictor.model.no_mem_embed.detach()
    head = load_score_head(args.score_head, device) if args.use_score else None
    del predictor

    files = sorted(Path(args.data, "videos").glob("*.pt"))
    if args.max_videos:
        files = files[:args.max_videos]
    hold = [f for i, f in enumerate(files) if i % 10 == 9] or files[-1:]
    train = [f for f in files if f not in hold] or files
    t0 = time.perf_counter()
    train_frames, train_pairs = load_pairs(train, args.all_tracks, device)
    hold_frames, hold_pairs = load_pairs(hold, True, device)
    print(f"data: {len(train)} train / {len(hold)} held-out recordings, {len(train_pairs)} / {len(hold_pairs)} pairs "
          f"({len(train_frames)} train frames), loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    model = MaskRefiner(width=args.width, use_score=args.use_score, use_high_res=not args.no_high_res,
                        residual=not args.no_residual).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"refiner: {params:,} params, config {model.config}", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hold_dice, copy_dice = evaluate(model, hold_pairs, hold_frames, no_mem_embed, head, args.batch_size)
    print(f"epoch 0 held-out dice_vs_teacher {hold_dice:.4f} | copy_prev {copy_dice:.4f}", flush=True)
    history = [{"epoch": 0, "holdout_dice": hold_dice, "copy_prev": copy_dice}]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train_pairs) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best = -1.0
    meta = {"args": vars(args), "params": params}
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_pairs)
        losses = []
        for start in range(0, len(train_pairs), args.batch_size):
            batch = train_pairs[start:start + args.batch_size]
            embed, score, high_res = batch_inputs(batch, train_frames, no_mem_embed, head)
            prev = torch.stack([p["prev"].float().reshape(1, 128, 128) for p in batch])
            prev = augment(prev, args.max_shift) if args.augment else prev
            target = torch.stack([p["target"].float().reshape(1, 128, 128) for p in batch]).clamp(-20, 20)
            out = model(embed, score, high_res, prev)
            loss = F.binary_cross_entropy_with_logits(out, torch.sigmoid(target)) + \
                args.w_dice * soft_dice_loss(out, (target > 0).float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss))
        hold_dice, _ = evaluate(model, hold_pairs, hold_frames, no_mem_embed, head, args.batch_size)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "holdout_dice": hold_dice})
        print(f"epoch {epoch}/{args.epochs} loss {history[-1]['train_loss']:.4f} held-out dice_vs_teacher "
              f"{hold_dice:.4f} (copy_prev {copy_dice:.4f})", flush=True)
        if hold_dice > best:
            best = hold_dice
            save_refiner(out_dir / "refiner_best.pt", model, {**meta, "epoch": epoch, "holdout_dice": hold_dice})
    save_refiner(out_dir / "refiner_last.pt", model, {**meta, "epoch": args.epochs})
    json.dump({"meta": meta, "history": history}, open(out_dir / "history.json", "w"), indent=1)
    print(f"best held-out dice_vs_teacher {best:.4f} -> {out_dir}/refiner_best.pt", flush=True)
    print("TRAIN_REFINER_DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="dump_kd_teacher.py output (train)")
    parser.add_argument("--score-head", required=True)
    parser.add_argument("--medsam2-repo", required=True)
    parser.add_argument("--medsam2-checkpoint", required=True)
    parser.add_argument("--medsam2-config", default="configs/sam2.1_hiera_t512.yaml")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--use-score", type=int, default=1, help="1 = feed the score map S_t")
    parser.add_argument("--no-high-res", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--all-tracks", type=int, default=1, help="1 = train on every candidate track")
    parser.add_argument("--augment", type=int, default=1)
    parser.add_argument("--max-shift", type=int, default=6, help="pixels at 128 x 128")
    parser.add_argument("--w-dice", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
