# Ablation Study Plan

Checkpoint used unless stated otherwise: `epoch_020_E.pt` (Setting E, epoch 20).
All eval uses `val` split, `min_frames=10`, `max_frames=40`, `grid_size=50`.

Status legend: ⬜ todo · 🔄 running · ✅ done

---

## 1. Pose Source  *(eval-only, no retraining)*

Tests whether the train-test pose mismatch (trained with GT, inferred with predicted) degrades quality.

| # | Condition | Checkpoint | Status | Notes |
|---|-----------|------------|--------|-------|
| 1.1 | GT pose (upper bound) | epoch_020_E | 🔄 | `pose_ablation_eval.py`, condition=gt_pose |
| 1.2 | DA3 ray-predicted pose | epoch_020_E | 🔄 | `pose_ablation_eval.py`, condition=pred_pose |

Script: `script/pose_ablation_eval.py`
Results: `eval_results/pose_ablation/`

---

## 2. Training Loss Ablation  *(requires separate training runs)*

Goal: understand the contribution of each loss term to final normal quality.
All runs: `w_normal=10`, same architecture, same hyperparams as Setting E.

### Currently trained
| # | Config | `w_mask` | `w_physics` | `w_divergence` | `w_weingarten` | `w_integrability` | Checkpoint | Status |
|---|--------|----------|-------------|----------------|----------------|-------------------|------------|--------|
| 2.1 | Normal only (Setting A) | 0 | 0 | 0 | 0 | 0 | `best_A.pt` | ✅ trained |
| 2.2 | Full (Setting E) | 0.1 | 2.0 | 2.0 | 0 | 0 | `best.pt` / `epoch_020_E.pt` | ✅ trained |

### Still needs training
| # | Config | `w_mask` | `w_physics` | `w_divergence` | `w_weingarten` | `w_integrability` | Status |
|---|--------|----------|-------------|----------------|----------------|-------------------|--------|
| 2.3 | + mask only | 0.1 | 0 | 0 | 0 | 0 | ⬜ |
| 2.4 | + physics only | 0 | 2.0 | 0 | 0 | 0 | ⬜ |
| 2.5 | + divergence only | 0 | 0 | 2.0 | 0 | 0 | ⬜ |
| 2.6 | + weingarten only | 0 | 0 | 0 | 2.0 | 0 | ⬜ |
| 2.7 | + integrability only | 0 | 0 | 0 | 0 | 2.0 | ⬜ |
| 2.8 | + physics + divergence (no mask) | 0 | 2.0 | 2.0 | 0 | 0 | ⬜ |
| 2.9 | + weingarten + integrability (no mask) | 0 | 0 | 0 | 2.0 | 2.0 | ⬜ |
| 2.10 | Full + weingarten + integrability | 0.1 | 2.0 | 2.0 | 2.0 | 2.0 | ⬜ |

> Note: 2.3–2.10 each requires ~30–40 epochs of training to be comparable to 2.1/2.2.
> Priority order: 2.3 → 2.4 → 2.5 → 2.8 (these answer the most distinct questions).
> 2.6, 2.7, 2.9, 2.10 are lower priority — weingarten/integrability losses need tuning.

---

## 3. Architecture Ablation  *(requires code change + retraining)*

Goal: justify each architectural component.

| # | Config | Change | Status | Notes |
|---|--------|--------|--------|-------|
| 3.1 | No fusion module | Replace FusionModule with identity; decoder reads raw DA3 feats | ⬜ | Tests if cross-attention to tracks helps |
| 3.2 | No track encoder | Pass zero track tokens into fusion | ⬜ | Tests if temporal tracks help at all |
| 3.3 | No temporal self-attention | Remove temporal attn layer in `TrajectoryTokenEncoder` | ⬜ | Tests if cross-frame context in tracks helps |
| 3.4 | No sinusoidal pos encoding | Remove xy sinusoidal embed in `TrajectoryTokenEncoder` | ⬜ | Tests if spatial position of tracks matters |
| 3.5 | DA3 backbone vs VGGT backbone | Retrain with `VGGTVisualEncoderWrapper` | ⬜ | Needs full VGGT training run |

---

## 4. Inference-Time Ablation  *(eval-only, no retraining)*

### 4a. Frame count
Does more temporal context improve normals?

| # | Frames | Status |
|---|--------|--------|
| 4.1 | 5 frames | ⬜ |
| 4.2 | 10 frames | ⬜ |
| 4.3 | 20 frames | ⬜ |
| 4.4 | 40 frames | ⬜ |

### 4b. Track grid size
Does denser tracking improve fusion quality?

| # | Grid size | Status |
|---|-----------|--------|
| 4.5 | 25×25 (625 pts) | ⬜ |
| 4.6 | 50×50 (2500 pts) | ⬜ |
| 4.7 | 75×75 (5625 pts) | ⬜ |

Script to write: `script/frame_grid_ablation_eval.py` (loop over configs, report metrics table)

---

## 5. Convergence / Checkpoint Comparison  *(eval-only)*

| # | Checkpoint | Epoch | Status |
|---|------------|-------|--------|
| 5.1 | epoch_010_E | 10 | ⬜ |
| 5.2 | epoch_020_E | 20 | ⬜ |
| 5.3 | epoch_030_A | 30 (Setting A) | ⬜ |
| 5.4 | best_A | 36 | ⬜ |
| 5.5 | best (Setting E) | TBD | ⬜ |

---

## 6. Real-World Generalization  *(qualitative)*

| # | Task | Status |
|---|------|--------|
| 6.1 | Capture photos of real curved mirror (multi-view, hand-held) | ⬜ |
| 6.2 | Run `DA3_infer.py` with best checkpoint | ⬜ |
| 6.3 | Qualitative: do predicted normals look geometrically plausible? | ⬜ |
| 6.4 | Check if mask correctly segments mirror from background | ⬜ |

---

## Priority Order

1. ✅/🔄 **1.1, 1.2** — pose ablation (running)
2. ⬜ **2.1 vs 2.2 eval** — compare Setting A and E on same eval script
3. ⬜ **5.2 vs 5.5** — confirm best checkpoint before reporting numbers
4. ⬜ **4.1–4.4** — frame count (cheap, eval-only, high signal)
5. ⬜ **6.1–6.4** — real-world test
6. ⬜ **2.3–2.8** — per-loss training ablations (expensive, run in parallel if possible)
7. ⬜ **3.1–3.4** — architecture ablations (expensive)
