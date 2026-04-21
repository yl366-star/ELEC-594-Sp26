# Project Roadmap

Research plan, ablation schedule, known issues, and future directions for the mirror surface reconstruction project.

Status legend: ⬜ todo · 🔄 running · ✅ done

Default eval config (unless stated): checkpoint `epoch_020_E.pt`, `val` split, `min_frames=10`, `max_frames=40`, `grid_size=50`.

---

## Part A — Current Experiments

### A.1 Pose Source Ablation *(running, eval-only)*

Tests whether the train (GT pose) / test (predicted pose) mismatch degrades normal quality.
Script: `script/pose_ablation_eval.py` · Results: `eval_results/pose_ablation/`

| # | Condition | Checkpoint | Status |
|---|-----------|------------|--------|
| A.1.1 | GT pose (upper bound) | epoch_020_E | 🔄 |
| A.1.2 | DA3 ray-predicted pose | epoch_020_E | 🔄 |

---

## Part B — Evaluation & Ablation Plan

### B.1 Training Loss Ablation *(requires separate training runs)*

Goal: isolate the contribution of each loss term. All runs use `w_normal=10`, same architecture and hyperparams as Setting E. Each run needs ~30–40 epochs.

| # | Config | `w_mask` | `w_physics` | `w_divergence` | `w_weingarten` | `w_integrability` | Checkpoint | Status |
|---|--------|----------|-------------|----------------|----------------|-------------------|------------|--------|
| B.1.1 | Normal only (Setting A) | 0 | 0 | 0 | 0 | 0 | `best_A.pt` | ✅ trained |
| B.1.2 | Full (Setting E) | 0.1 | 2.0 | 2.0 | 0 | 0 | `best.pt` | ✅ trained |
| B.1.3 | + mask only | 0.1 | 0 | 0 | 0 | 0 | — | ⬜ |
| B.1.4 | + physics only | 0 | 2.0 | 0 | 0 | 0 | — | ⬜ |
| B.1.5 | + divergence only | 0 | 0 | 2.0 | 0 | 0 | — | ⬜ |
| B.1.6 | + physics + divergence, no mask | 0 | 2.0 | 2.0 | 0 | 0 | — | ⬜ |
| B.1.7 | + weingarten only | 0 | 0 | 0 | 2.0 | 0 | — | ⬜ |
| B.1.8 | + integrability only | 0 | 0 | 0 | 0 | 2.0 | — | ⬜ |
| B.1.9 | + weingarten + integrability, no mask | 0 | 0 | 0 | 2.0 | 2.0 | — | ⬜ |
| B.1.10 | Everything | 0.1 | 2.0 | 2.0 | 2.0 | 2.0 | — | ⬜ |

Priority order: B.1.3 → B.1.4 → B.1.5 → B.1.6. B.1.7–B.1.10 lower priority (weingarten/integrability need weight tuning first; see Part C).

### B.2 Architecture Ablation *(requires code change + retraining)*

| # | Config | Change | Status |
|---|--------|--------|--------|
| B.2.1 | No fusion module | Replace FusionModule with identity; decoder on raw DA3 feats | ⬜ |
| B.2.2 | No track encoder | Pass zero track tokens into fusion | ⬜ |
| B.2.3 | No temporal self-attention | Remove temporal attn in `TrajectoryTokenEncoder` | ⬜ |
| B.2.4 | No sinusoidal pos encoding | Remove xy embed in `TrajectoryTokenEncoder` | ⬜ |
| B.2.5 | DA3 vs VGGT backbone | Retrain with `VGGTVisualEncoderWrapper` | ⬜ |

### B.3 Inference-Time Ablation *(eval-only, no retraining)*

Script to write: `script/frame_grid_ablation_eval.py`

| # | Variable | Values to test | Status |
|---|----------|----------------|--------|
| B.3.1 | Frame count | 5 / 10 / 20 / 40 | ⬜ |
| B.3.2 | Track grid size | 25×25 / 50×50 / 75×75 | ⬜ |

### B.4 Convergence / Checkpoint Comparison *(eval-only)*

| # | Checkpoint | Epoch | Status |
|---|------------|-------|--------|
| B.4.1 | epoch_010_E | 10 | ⬜ |
| B.4.2 | epoch_020_E | 20 | ⬜ |
| B.4.3 | epoch_030_A | 30 (Setting A) | ⬜ |
| B.4.4 | best_A | 36 | ⬜ |
| B.4.5 | best (Setting E) | TBD | ⬜ |

### B.5 Real-World Generalization *(qualitative)*

| # | Task | Status |
|---|------|--------|
| B.5.1 | Capture multi-view photos of a real curved mirror | ⬜ |
| B.5.2 | Run `DA3_infer.py` with best checkpoint | ⬜ |
| B.5.3 | Qualitative: are predicted normals geometrically plausible? | ⬜ |
| B.5.4 | Check mirror mask quality on real-world images | ⬜ |

---

## Part C — Known Issues & Pending Fixes

### C.1 Model misses small bumps / fine curvature detail

**Observation**: model captures overall mirror curvature correctly but fails on small local bumps.

**Root causes**:
- DA3 ViT-Large 14×14 patches average out sub-patch geometry
- 50×50 track grid too sparse to capture inter-point curvature variation
- Cosine normal loss is spatially uniform — large flat regions dominate gradient signal
- DPT decoder bilinear upsampling biases toward smooth outputs

**Planned fixes** (blocked on GPU availability):
1. **Setting F**: enable Weingarten + integrability (`w_weingarten=1.0`, `w_integrability=1.0`) — penalises errors in the *rate of change* of normals, directly targeting curvature detail
2. **Normal gradient loss**: L1 penalty on `∇pred_n − ∇gt_n` (finite differences); re-weights supervision toward high-frequency errors
3. **Denser tracking**: try 75×75 or 100×100 grid (check memory with eval-only first)
4. **Multi-scale normal loss**: cosine loss at full, ½, and ¼ resolution

**Implementation checklist**:
- [ ] Add `normal_gradient_loss` to `Model/Loss.py`
- [ ] Add `--w_normal_grad` argument to `script/train.py`
- [ ] Set up `train_F.sh` with `w_weingarten=1.0`, `w_integrability=1.0`, `w_normal_grad=1.0`

---

## Part D — Future Research Directions

### D.1 Reconstruct geometry of the reflected scene

**Goal**: given accurate normals, depth, pose, and raymap, recover the 3D geometry of objects reflected in the mirror.

**Key insight**: for each mirror surface point, the reflected ray direction is `r = d - 2(d·n)n` where `d` is the incoming camera ray. Across multiple frames this gives sets of rays from different angles that can be triangulated to recover scene geometry.

**Why a simple virtual camera does not work**: for a curved mirror there is no single virtual camera — each surface point has a different normal, so the reflection creates a spatially-varying distortion that cannot be undone with a single viewpoint transform.

**Recommended starting point — multi-view triangulation (no learning required)**:
1. For each frame, compute reflected ray origin (`p` from depth + pose) and direction `r`
2. Establish correspondences in the reflected image across frames (feature matching or CoTracker3)
3. Triangulate matched ray pairs → sparse 3D point cloud of the reflected scene
4. No ground truth scene depth needed; purely geometric

**Longer-term options** (after triangulation baseline is validated):
- **NeRF with reflected rays**: treat reflected rays as camera rays for a NeRF; reconstruct a dense novel-view-synthesisable model of the reflected scene
- **Learning-based depth from virtual image**: once a geometric point cloud exists, use it as pseudo-supervision to train a depth predictor for the reflected scene

**Prerequisites**: fine curvature quality (Part C fixes), real-world validation (B.5).

---

## Priority Order

1. 🔄 **A.1** — pose ablation (running)
2. ⬜ **B.1.1 vs B.1.2 eval** — compare Setting A and E under same eval script
3. ⬜ **B.4** — confirm best checkpoint before reporting final numbers
4. ⬜ **B.3.1** — frame count sweep (cheap, high signal)
5. ⬜ **B.5** — real-world capture and qualitative test
6. ⬜ **C.1** — fix fine curvature detail (needs GPU)
7. ⬜ **B.1.3–B.1.6** — loss ablation training runs (needs GPU, run in parallel)
8. ⬜ **B.2** — architecture ablations (expensive)
9. ⬜ **D.1** — reflected scene reconstruction (after normals are good)
