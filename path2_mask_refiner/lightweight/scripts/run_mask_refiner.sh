#!/usr/bin/env bash
# Path 2 (lightweight mask refinement), yhpark 2026-11-30.
#   -) record the teacher on SUN train if not there yet
#   0) smoke: 4 train recordings, 2 epochs; eval on 3 val/test videos
#   1) record the teacher on SUN val+test (videos that pass the video gate; resumable)
#   2) train 3 refiners on the step-3 train recordings (no GT):
#        R_full     embedding + score map S_t + encoder skip features + previous mask
#        R_noscore  without S_t
#        R_nohr     without the skip features (32 x 32 only, upsampled)
#   3) evaluate on SUN val+test against GT and the teacher (copy / one-step / chain protocols, timing)
# Run on a GPU node (torch 2.6).  WORK holds data/, checkpoints/, outputs/ (see README):
#   WORK=/path/to/work nohup bash path2_mask_refiner/lightweight/scripts/run_mask_refiner.sh > mask_refiner.log 2>&1 &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."          # -> path2_mask_refiner
LM="${WORK:?set WORK to the work directory (data/, checkpoints/, outputs/)}"

MEDSAM2_REPO="${MEDSAM2_REPO:-$LM/MedSAM2}"
MEDSAM2_CKPT="${MEDSAM2_CKPT:-$LM/checkpoints/MedSAM2_latest.pt}"
MANIFEST="${MANIFEST:-$LM/data/medsam2_encoder_sunseg/manifest_1fps_seed42_local.csv}"
TRAIN_DATA="${KD_DATA:-$LM/data/kd_teacher_train}"
EVAL_DATA="${EVAL_DATA:-$LM/data/kd_teacher_valtest}"
EPOCHS="${EPOCHS:-30}"
O="$LM/outputs/refiner"; S="$LM/outputs/refiner_smoke"
SCORE="$LM/checkpoints/score_head_epoch_024.pt"; DECODER="$LM/checkpoints/decoder_d13_nobox_epoch_004.pt"
BASE=(--score-head "$SCORE" --medsam2-repo "$MEDSAM2_REPO" --medsam2-checkpoint "$MEDSAM2_CKPT")
SPLITS=(val test_easy_seen test_easy_unseen test_hard_seen test_hard_unseen)

fail() { echo "★실패★ $*"; exit 1; }
echo "host $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || fail "GPU 없음 (GPU 노드에서 실행)"
python3 -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.6') else 1)" || fail "torch 2.6이 아님"
# train teacher recordings (SUN train, no GT read); skipped if they already exist
if ! ls "$TRAIN_DATA"/videos/*.pt >/dev/null 2>&1; then
  python3 -u lightweight/scripts/dump_kd_teacher.py --manifest "$MANIFEST" --score-head "$SCORE" --decoder "$DECODER" \
    --medsam2-repo "$MEDSAM2_REPO" --medsam2-checkpoint "$MEDSAM2_CKPT" --splits train \
    --output-dir "$TRAIN_DATA" || fail "train dump"
fi

# 0) smoke
rm -rf "$S"
python3 -u lightweight/scripts/train_mask_refiner.py "${BASE[@]}" --data "$TRAIN_DATA" --max-videos 4 \
  --epochs 2 --output-dir "$S/R_full" || fail "smoke train"
python3 -u lightweight/scripts/dump_kd_teacher.py --manifest "$MANIFEST" --score-head "$SCORE" --decoder "$DECODER" \
  --medsam2-repo "$MEDSAM2_REPO" --medsam2-checkpoint "$MEDSAM2_CKPT" --splits "${SPLITS[@]}" --max-videos 12 \
  --output-dir "$S/valtest" || fail "smoke dump"
python3 -u lightweight/scripts/eval_mask_refiner.py "${BASE[@]}" --decoder "$DECODER" --manifest "$MANIFEST" \
  --data "$S/valtest" --refiners "$S/R_full/refiner_best.pt" --timing-calls 10 --output-dir "$S/eval" \
  || fail "smoke eval"
echo SMOKE_OK

# 1) teacher on val+test (no GT read; same pipeline as at inference)
python3 -u lightweight/scripts/dump_kd_teacher.py --manifest "$MANIFEST" --score-head "$SCORE" --decoder "$DECODER" \
  --medsam2-repo "$MEDSAM2_REPO" --medsam2-checkpoint "$MEDSAM2_CKPT" --splits "${SPLITS[@]}" \
  --output-dir "$EVAL_DATA" || fail "val+test dump"
echo "val+test recordings: $(ls "$EVAL_DATA"/videos/*.pt | wc -l)"

# 2) train
train() { local name=$1; shift
  python3 -u lightweight/scripts/train_mask_refiner.py "${BASE[@]}" --data "$TRAIN_DATA" --epochs "$EPOCHS" \
    --output-dir "$O/$name" "$@" || fail "train $name"; }
train R_full
train R_noscore --use-score 0
train R_nohr --no-high-res
echo TRAIN_DONE

# 3) evaluate
python3 -u lightweight/scripts/eval_mask_refiner.py "${BASE[@]}" --decoder "$DECODER" --manifest "$MANIFEST" \
  --data "$EVAL_DATA" --refiners "$O"/R_full/refiner_best.pt "$O"/R_noscore/refiner_best.pt "$O"/R_nohr/refiner_best.pt \
  --output-dir "$O/eval" || fail "eval"
echo MASK_REFINER_ALL_OK
