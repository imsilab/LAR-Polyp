# Path 2 — 경량 Mask 보정 모듈 (Lightweight Mask Refinement)

담당: 영현 · 2026-12-08

이전 프레임의 마스크와 **Encoder가 이미 계산한 feature**만으로 현재 프레임의 마스크를 만듭니다.
Memory Attention과 SAM Mask Decoder를 실행하지 않습니다. 학습에 GT를 쓰지 않습니다(weak supervision 유지).

- 추천 checkpoint: **`checkpoints/R_nohr_best.pt`** (12만 파라미터, 1.24 ms). 정확도가 가장 높고 가장 빠릅니다.
- 의존: MedSAM2, torch 2.6, opencv, numpy. TMI 파이프라인 코드(`wsvps`)는 `third_party/wsvps`에 같이 들어 있습니다(imsilab/Polyp-Segmentation `minjae/tmi_polyp_seg` bb8e92e 복사본). 다른 위치를 쓰려면 `WSVPS_ROOT`로 바꿉니다.

## 폴더

```
path2_mask_refiner/
├── lightweight/src/mask_refiner.py          보정 모듈 (MaskRefiner, frame_inputs, load_refiner)
├── lightweight/src/candidate_log.py         teacher 기록 시 선택된 track 저장 (dump용)
├── lightweight/src/fast_inference.py        파이프라인 캐시 모드 (dump용, 결과는 기존과 같음)
├── lightweight/scripts/dump_kd_teacher.py   teacher(기존 파이프라인) feature·마스크 기록
├── lightweight/scripts/train_mask_refiner.py 학습
├── lightweight/scripts/eval_mask_refiner.py  평가 (SUN val+test, 정확도 + 속도)
├── lightweight/scripts/run_mask_refiner.sh   기록 → 학습 → 평가 전체 실행
├── checkpoints/R_{full,noscore,nohr}_best.pt
├── results/  summary.json, records.json, R_*_history.json
└── third_party/wsvps/                       TMI 파이프라인 (score head, MedSAM2 로딩, 평가 함수)
```

## 모듈

| 입력 | 크기 | 출처 (추가 연산) |
|---|---|---|
| image embedding E_t | 256 × 32 × 32 | MedSAM2 encoder 출력 + `no_mem_embed` = score head 입력 (없음) |
| score map S_t | 1 × 32 × 32 | score head(MIL) 출력 (없음) |
| 고해상도 skip feature | 32 × 128 × 128, 64 × 64 × 64 | encoder가 decoder용으로 이미 계산 (없음). R_nohr는 안 씀 |
| 이전 마스크 logit M_{t−1} | 1 × 128 × 128 | 직전 프레임 결과 (SAM low-res 마스크 공간) |

- **출력:** M_t = clamp(M_{t−1}, ±20) + Δ_t, 크기 1 × 128 × 128. SAM decoder의 low-res 마스크와 같은 공간이라 후처리는 기존 그대로입니다(512 bilinear → `> 0` → 최대 연결 성분 → frame gate → letterbox 해제).
- **구조:** 작은 U-Net 형태 CNN(width 64)입니다.
  - 32×32에서 E_t(1×1 conv로 64채널), S_t, 이전 마스크(avg/max pool)를 합쳐 conv 블록 2개를 지납니다.
  - 64, 128로 올리면서 skip feature를 더합니다(R_nohr는 생략).
  - 128에서 이전 마스크를 다시 붙여 보정량 Δ_t를 냅니다.
- **초기화:** 마지막 층을 0으로 초기화해서, 학습 전에는 "이전 마스크 복사"와 같습니다.

| checkpoint | 입력 | 파라미터 | 선택 epoch |
|---|---|---|---|
| R_full | E_t + S_t + skip + 이전 마스크 | 125,473 | 5 |
| R_noscore | S_t 제외 | 124,897 | 8 |
| **R_nohr** | skip feature 제외 | **120,257** | 12 |

## 학습 (GT 없음)

- **정답:** 기존 파이프라인(teacher: score head e24 + Memory Attention 4층 + adapted decoder e4)의 propagation 마스크입니다.
- **데이터:** SUN train에서 video gate를 통과한 녹화 148개의 teacher 기록입니다(`dump_kd_teacher.py`).
- **학습 쌍:** 같은 후보 track, 같은 전파 방향의 연속 프레임 (t−1 → t)입니다. 후보 track 5개를 모두 씁니다. seed 다음 프레임은 seed 마스크가 기록되지 않아 제외합니다. 학습 2,070쌍, held-out 225쌍입니다.
- **증강:** 이전 마스크를 무작위로 이동(±6 px), 팽창, 침식합니다.
- **손실:** L = BCE(M_t, σ(M_t^teacher)) + SoftDice(σ(M_t), 1[M_t^teacher > 0])
- **설정:** AdamW (lr 1e-3, wd 0.01), OneCycle, 30 epoch, batch 32. 10번째 녹화마다 held-out으로 떼고, teacher와의 Dice가 가장 높은 epoch를 저장합니다.

## 결과 (SUN val+test, 1fps, video gate 통과 203개 영상, seed 제외 1,011프레임, R_nohr)

| 프로토콜 | 의미 | Path 2 비율 | D+ | teacher와 Dice |
|---|---|---|---|---|
| teacher | 모든 프레임 Path 3 (기존 모델) | 0 % | 0.743 | 1.000 |
| copy1 | 직전 teacher 마스크 그대로 (= Path 1) | 67 % | 0.468 | 0.623 |
| refine1 | 직전 teacher 마스크를 보정 | 67 % | 0.675 | 0.836 |
| chain2 | 2프레임마다 Path 3, 나머지 보정 이어 쓰기 | 42 % | 0.699 | 0.894 |
| chain3 | 3프레임마다 Path 3 | 54 % | 0.684 | 0.863 |
| chainall | seed 옆 한 프레임만 Path 3 | 67 % | 0.660 | 0.815 |

- 세 checkpoint 비교 (refine1 / chain2 / chainall D+): R_full 0.655 / 0.689 / 0.642, R_noscore 0.671 / 0.700 / 0.654, R_nohr 0.675 / 0.699 / 0.660
- **속도** (A100, batch 1, bf16, 같은 100개 호출 평균): Memory Attention 4층 + decoder 13.8 ms vs 보정 모듈 1.44 / 1.43 / **1.24 ms**. 보정 모듈 시간에는 S_t 계산(score head)이 들어 있습니다. Encoder, 후처리, Memory Encoder는 양쪽 모두 빠져 있습니다.
- `results/records.json`: 키 `"<프로토콜>|<checkpoint>"` → 프레임별 목록 `{video, t, i(seed에서 거리), label, gt_positive, pred_nonempty, dice, vs_teacher, path2}`. Oracle Routing 분석과 Router label 만들 때 쓸 수 있습니다.

## 사용 예 (파이프라인에 넣을 때)

```python
import sys
sys.path[:0] = ["path2_mask_refiner", "path2_mask_refiner/third_party"]
import torch.nn.functional as F
from lightweight.src.mask_refiner import load_refiner, frame_inputs
from wsvps.score_head import load_score_head

refiner, info = load_refiner("path2_mask_refiner/checkpoints/R_nohr_best.pt", device)
head = load_score_head("score_head_epoch_024.pt", device)   # R_noscore만 None 가능 (refiner.use_score)

# curr: 현재 프레임 encoder feature, seq-first (1024, 1, 256) = SAM2의 current_vision_feats[-1]
# high_res: [(1, 32, 128, 128), (1, 64, 64, 64)] = _track_step의 high_res_features (R_nohr는 None 가능)
# prev: 직전 프레임 low-res 마스크 logit (1, 1, 128, 128) = 이전 출력의 pred_masks
embed, score = frame_inputs(curr, model.no_mem_embed, head)       # MIL head와 같은 embedding / S_t
logits = refiner(embed, score, high_res, prev)                    # (1, 1, 128, 128)
mask512 = F.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False) > 0
```

## 다시 실행

```bash
# GPU 노드, torch 2.6. WORK 아래에 아래 파일이 있어야 합니다.
#   checkpoints/MedSAM2_latest.pt, checkpoints/score_head_epoch_024.pt, checkpoints/decoder_d13_nobox_epoch_004.pt
#   MedSAM2/ (MedSAM2 저장소), data/medsam2_encoder_sunseg/manifest_1fps_seed42_local.csv
#   (manifest는 Polyp-Segmentation 저장소 minjae/tmi_polyp_seg/scripts/prepare_sunseg.py 출력. 경로는 MANIFEST로 바꿀 수 있음)
WORK=/path/to/work nohup bash path2_mask_refiner/lightweight/scripts/run_mask_refiner.sh > mask_refiner.log 2>&1 &
grep -E "★실패★|Traceback|SMOKE_OK|recordings:|best held-out|TRAIN_DONE|MASK_REFINER_ALL_OK" mask_refiner.log
```

- 순서: train teacher 기록(없을 때만) → smoke → val+test teacher 기록(약 9 GB) → 학습 3개 → 평가
- 출력: `$WORK/outputs/refiner/R_*/refiner_best.pt`, `$WORK/outputs/refiner/eval/{summary,records}.json`

## 주의

- **1fps:** 연속 프레임 간격이 1초라 Path 2에 불리한 조건입니다. 5/10 fps 평가는 진행 중입니다.
- **메모리:** 지금은 Path 2 마스크를 메모리에 넣지 않습니다. chain 프로토콜의 Path 3 프레임은 teacher 메모리 기준 결과를 써서 약간 낙관적입니다. Path 2 마스크로 메모리를 갱신하는 방법은 진행 중입니다.
- **Encoder 의존:** 입력이 MedSAM2 Hiera-T encoder feature입니다. 다른 encoder로 바꾸면 다시 학습해야 합니다.
- **seed 프레임**은 기록되지 않아 모든 프로토콜에서 평가에서 빠집니다.
- 평가의 FP는 gate를 통과한 영상의 GT 음성 프레임만 센 값이라 논문의 FP와 다릅니다.
