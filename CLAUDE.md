# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

3D mirror surface reconstruction from multi-frame video. The model predicts per-frame surface normals and mirror masks using VGGT as a frozen visual encoder, with temporal point tracking to enforce geometric consistency (Weingarten/curvature constraints) across frames.

## Commands

### Training
```bash
bash train.sh        # Full training (multi-GPU, nohup)
bash debug.sh        # Quick debug run (--debug_subset 20)
```

### Direct training script
```bash
python script/train.py \
  --data_root /path/to/processed_dataset_merged/ \
  --epochs 200 --batch_size 4 \
  --max_frames 40 --min_frames 10 \
  --lr 5e-5 \
  --w_mask 0.1 --w_normal 10.0 --w_physics 2.0 --w_divergence 2.0 \
  --use_gt_camera \
  --save_every_epochs 1 \
  --ckpt_to_load /path/to/checkpoint.pt
```

### Evaluation / Inference
```bash
bash eval.sh
bash infer.sh
python script/VGGT_eval.py   # VGGT-specific evaluation
```

## Architecture

### Data flow
1. Multi-frame RGB (B, F, 3, H, W) at 336×336 → VGGT encoder
2. VGGT outputs: per-frame tokens, camera poses, 2D point tracks, depth maps
3. Track encoder embeds point trajectories → track tokens (B, F, P, 128) with:
   - Pairwise motion features (dx, vis, conf, relative camera pose via SE(3) log map)
   - **Sinusoidal spatial position encoding** on each track's pixel (x, y) coordinates
   - **Temporal self-attention** across the F frame axis per track point (B*P, F, C) — gives each token full cross-frame context before fusion
4. FusionModule: cross-attention between image features (4 intermediate VGGT layers) and track tokens — each frame's image patches attend to that frame's track tokens (which already carry cross-frame context from step 3)
5. Decoder heads produce: mask (B, F, 1, H, W) and normals (B, F, 3, H, W)

### Key modules
- **`Model/model.py`** — `WholeModel`: top-level model. Coordinates VGGT encoder, fusion, and decoder heads. Uses a 50×50 grid of query points for tracking.
- **`Model/VGGT.py`** — `VGGTVisualEncoderWrapper`: loads `facebook/VGGT-1B` from HuggingFace; aggregator frozen, only some heads unfrozen.
- **`Model/fusion.py`** — `FusionModule` + `CrossAttentionFusion`: 4 fusion blocks (VGGT layer indices [4, 11, 17, 23]), each with 2-layer cross-attention. Image patches (query) attend to track tokens (key/value).
- **`Model/track_encoder.py`** — `TrajectoryTokenEncoder`: encodes temporal tracks with pairwise motion features, sinusoidal xy position encoding, and a temporal self-attention layer across frames. `RelPoseEmbed`: embeds relative camera pose from SE(3) Lie algebra (6D).
- **`Model/Normal.py`** — `DPTNormalHead`: DPT-style multi-scale normal decoder. Outputs are already L2-normalised per pixel on the flat (B*S, 3, H, W) tensor — do **not** re-normalise after reshaping to 5D.
- **`Model/Mask.py`** — `MaskDecoderHead`: segmentation decoder with GroupNorm.
- **`Model/Dataset.py`** — `Mirror3DDataset`: loads HDF5 scenes; `DynamicFrameBatchSampler` handles variable frame counts per batch. Normals stored as `(n+1)/2` float16 in [0,1] — decoded by `_clean_normal` via `* 2 - 1`.
- **`Model/Loss.py`** — `combined_mirror_geometry_loss`: composites normal (cosine), mask (BCE+Dice), Weingarten/integrability, curvature ranking, and flow divergence losses.
- **`Model/geometry_utils.py`** — quaternion ↔ rotation matrix conversions, 7D ↔ 4×4 pose transforms.

### Known pitfalls
- **Do not add `F.normalize(normal, dim=1)` after `normal_head` in `model.py`**: `dim=1` on `(B, S, 3, H, W)` normalises across the frame axis, not xyz. `Normal.py` already normalises correctly.
- **`CrossAttentionFusion` had `squeeze(0)` on k/v** (removed): was a no-op for batch>1 but would crash at batch=1.
- **HDF5 normals are `(n+1)/2` encoded** (float16, values in [0,1]): the `* 2 - 1` decode in `_clean_normal` is correct.

### Loss weights (typical)
| Loss | Weight | Notes |
|------|--------|-------|
| Normal (cosine) | 10.0 | Primary supervision |
| Mask (BCE+Dice) | 0.1 | Segmentation |
| Physics (curvature ranking) | 2.0 | `curvature_flow_ranking_loss` |
| Divergence (flow sign) | 2.0 | `flow_divergence_sign_loss` |
| Pose | 0.0 | Usually disabled |

### Pose representation
- 7D format: `[qw, qx, qy, qz, tx, ty, tz]`
- Relative to first frame's camera; conversions in `geometry_utils.py`

## Dataset
- HDF5-packed Mirror3D scenes; per-frame: RGB, mask, surface normals (GT), cam2world 4×4 pose
- 90/10 train/val split; variable frame sampling (min_frames–max_frames per scene)
- `--use_gt_camera` passes ground-truth poses to VGGT instead of its predicted poses

## Training Details
- **Optimizer**: AdamW, `weight_decay=1e-4`
- **Scheduler**: CosineAnnealingLR, `eta_min = 0.05 * lr`
- **Gradient clipping**: norm 1.0
- **Precision**: bfloat16 mixed precision (disable with `--disable_amp`)
- **Multi-GPU**: DataParallel auto-enabled when `torch.cuda.device_count() > 1`
- Checkpoints saved to `ckpts/train_<timestamp>/`; TensorBoard logs written alongside
- On crash, bad batch tensors are saved to `bad_batch_*.pt` for debugging

## External Dependencies
- **`external/vggt/`** — VGGT source (Meta AI / Facebook Research, CVPR 2025); loaded via HuggingFace `facebook/VGGT-1B`
- Key libraries: PyTorch, h5py (dataset I/O), TensorBoard (logging), torchvision
