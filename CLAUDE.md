# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

3D mirror surface reconstruction from multi-frame video. The model predicts per-frame surface normals and mirror masks using **Depth-Anything-V3 (DA3)** as a frozen visual encoder with **CoTracker3** for point tracking, enforcing geometric consistency (Weingarten/curvature constraints) across frames.

## Commands

### Training
```bash
bash train_E.sh      # Full model (normal + mask + physics losses)
bash train_A.sh      # Normal loss only (faster, ablation setting A)
bash debug.sh        # Quick debug run (--debug_subset 20)
```

### Direct training script
```bash
python script/train.py \
  --data_root /path/to/processed_dataset_merged/ \
  --epochs 100 --batch_size 1 \
  --max_frames 40 --min_frames 10 \
  --lr 5e-5 \
  --w_mask 0.1 --w_normal 10.0 --w_physics 2.0 --w_divergence 2.0 \
  --use_gt_camera \
  --save_every_epochs 10 \
  --ckpt_to_load /path/to/checkpoint.pt
```

### Evaluation / Inference
```bash
bash eval.sh
python script/DA3_eval.py    # DA3 evaluation (current)
python script/DA3_infer.py   # DA3 inference (current)
python script/VGGT_eval.py   # Legacy VGGT evaluation
```

## Architecture

### Data flow
1. Multi-frame RGB (B, F, 3, H, W) at 504×504 → DA3 encoder (frozen ViT-Large/DinoV2)
2. DA3 outputs: 4-scale feature maps (dim=2048 each), CoTracker3 point tracks, optional ray-based camera poses
3. Track encoder embeds point trajectories → track tokens (B, F, P, 128) with:
   - Pairwise motion features (dx, vis, conf, relative camera pose via SE(3) log map)
   - **Sinusoidal spatial position encoding** on each track's pixel (x, y) coordinates
   - **Temporal self-attention** across the F frame axis per track point (B*P, F, C) — gives each token full cross-frame context before fusion
4. FusionModule: cross-attention between image features (4 intermediate DA3 layer outputs at indices [4, 11, 17, 23]) and track tokens — each frame's image patches attend to that frame's track tokens (which already carry cross-frame context from step 3)
5. Decoder heads produce: mask (B, F, 1, H, W) and normals (B, F, 3, H, W)

### Key modules
- **`Model/model.py`** — `WholeModel`: top-level model. Supports both DA3 and VGGT via `backbone_type` parameter (`"da3"` default). Uses a 50×50 grid of query points for tracking.
- **`Model/DA3.py`** — `DA3VisualEncoderWrapper`: frozen Depth-Anything-V3 Large (ViT-Large, 2048-dim) + frozen CoTracker3. Outputs `feat_maps` (4 tensors), `tracks`, `visibility`, optional `pose_pred` (7D). Optional ray-pose head via `use_ray_pose=True`.
- **`Model/VGGT.py`** — `VGGTVisualEncoderWrapper`: legacy VGGT-1B encoder; kept for reference but no longer used in training.
- **`Model/fusion.py`** — `FusionModule` + `CrossAttentionFusion`: 4 fusion blocks (layer indices [4, 11, 17, 23]), each with 2-layer cross-attention. Image patches (query) attend to track tokens (key/value).
- **`Model/track_encoder.py`** — `TrajectoryTokenEncoder`: encodes temporal tracks with pairwise motion features, sinusoidal xy position encoding, and a temporal self-attention layer across frames. `RelPoseEmbed`: embeds relative camera pose from SE(3) Lie algebra (6D).
- **`Model/Normal.py`** — `DPTNormalHead`: DPT-style multi-scale normal decoder. Outputs are already L2-normalised per pixel on the flat (B*S, 3, H, W) tensor — do **not** re-normalise after reshaping to 5D.
- **`Model/Mask.py`** — `MaskDecoderHead`: segmentation decoder with GroupNorm.
- **`Model/Dataset.py`** — `Mirror3DDataset`: loads HDF5 scenes; `DynamicFrameBatchSampler` handles variable frame counts per batch. Normals stored as `(n+1)/2` float16 in [0,1] — decoded by `_clean_normal` via `* 2 - 1`.
- **`Model/Loss.py`** — `combined_mirror_geometry_loss`: composites normal (cosine), mask (BCE+Dice), Weingarten/integrability, curvature ranking, and flow divergence losses.
- **`Model/geometry_utils.py`** — quaternion ↔ rotation matrix conversions, 7D ↔ 4×4 pose transforms.
- **`Model/blocks.py`** — helper blocks: `ConvGNAct`, `ResBlock`, `CameraWeightedFusion`, `CameraFiLM`, `TokenMapProjector`, `ScaleFusion`, `UpsampleHead`.

### Known pitfalls
- **Do not add `F.normalize(normal, dim=1)` after `normal_head` in `model.py`**: `dim=1` on `(B, S, 3, H, W)` normalises across the frame axis, not xyz. `Normal.py` already normalises correctly.
- **`CrossAttentionFusion` had `squeeze(0)` on k/v** (removed): was a no-op for batch>1 but would crash at batch=1.
- **HDF5 normals are `(n+1)/2` encoded** (float16, values in [0,1]): the `* 2 - 1` decode in `_clean_normal` is correct.
- **DA3 vs VGGT output format differs**: DA3 returns `encoder_outputs["feat_maps"]` directly; VGGT returns `aggregated_tokens_list` requiring `_build_multiscale_feats`. The branching is in `model.py` around the `backbone_type == "da3"` check.

### Loss weights (typical)
| Loss | Weight | Notes |
|------|--------|-------|
| Normal (cosine) | 10.0 | Primary supervision |
| Mask (BCE+Dice) | 0.1 | Segmentation |
| Physics (curvature ranking) | 2.0 | `curvature_flow_ranking_loss` |
| Divergence (flow sign) | 2.0 | `flow_divergence_sign_loss` |
| Pose | 0.0 | Usually disabled |

### Training configurations (current runs)
- **Setting A** (`train_A.sh`): normal loss only (`w_mask=0, w_physics=0, w_divergence=0`). Faster, ablation baseline. Checkpoints named `*_A.pt`.
- **Setting E** (`train_E.sh`): full model with all losses active. Checkpoints named `*_E.pt`. Setting E achieves better val normal loss than A even at fewer epochs (0.0031 @ ep26 vs 0.0036 @ ep36).

### Pose representation
- 7D format: `[qw, qx, qy, qz, tx, ty, tz]`
- Relative to first frame's camera; conversions in `geometry_utils.py`

### Coordinate conventions
| Component | Convention | Notes |
|-----------|-----------|-------|
| **Mirror3D dataset** (`cam2world` in HDF5) | **OpenGL** — camera Y = up, Z = backward | Column 1 of c2w ≈ `[0, 0, 1]` (camera "up" = world +Z) |
| **DA3 ray pose / depth output** | **OpenCV** — camera Y = down, Z = forward | Confirmed by `glb.py` export which explicitly flips Y,Z to convert to glTF |
| **`get_extrinsic_from_camray`** | Returns **w2c** | DA3 internally calls `affine_inverse` to get c2w: `output.extrinsics = affine_inverse(pred_extrinsic)` (ray branch) |
| **`output.extrinsics` (ray branch)** | **c2w**, 3×4 | Set after the `affine_inverse` call in `_process_ray_pose_estimation` |
| **`output.extrinsics` (cam_dec branch)** | **w2c**, 3×4 | Set as `affine_inverse(c2w)` in `_process_gs_head` — opposite convention from ray branch |
| **Surface normals (HDF5)** | OpenGL world space | Stored as `(n+1)/2` float16; decode via `* 2 - 1` |

### Camera pose quality (DA3 ray pose on Mirror3D)
Validated in `script/validate_ray_pose.py` (20 scenes, 10 frames each):

- **Umeyama-aligned absolute errors are ~178°** — this is a **measurement artifact**, not bad predictions. Mirror3D camera trajectories are near-planar (camera circling a mirror), which makes Sim(3) alignment degenerate: it solves the correct scale/translation but can flip the global orientation 180°.
- **Frame-0-relative errors are accurate**: mean rotation ~3.7°, consistent across all scenes.
- **Mirror mask suppression (soft, hard, eroded) has no effect** on pose quality — the ray-map geometry is robust to mirror regions.
- **CamDec MLP is worse for rotation** (64.5° f0-relative) but slightly better for translation scale.
- **For inference**: use the ray-based predicted poses in **frame-0-relative form** (`torch.inverse(poses[0:1]) @ poses`). Do not rely on Umeyama-aligned absolute errors as a quality metric on this dataset.

## Dataset
- HDF5-packed Mirror3D scenes; per-frame: RGB, mask, surface normals (GT), cam2world 4×4 pose
- 90/10 train/val split; variable frame sampling (min_frames–max_frames per scene)
- `--use_gt_camera` passes ground-truth poses to DA3 instead of its predicted poses
- GT `cam2world` is in **OpenGL convention** (camera Y = up); DA3 predicted poses are in **OpenCV convention** — apply a YZ-flip (`c2w[:, :3, 1:3] *= -1`) if you need them in the same frame for downstream use

## Training Details
- **Optimizer**: AdamW, `weight_decay=1e-4`
- **Scheduler**: CosineAnnealingLR, `eta_min = 0.05 * lr`
- **Gradient clipping**: norm 1.0
- **Precision**: bfloat16 mixed precision (disable with `--disable_amp`)
- **Multi-GPU**: DataParallel auto-enabled when `torch.cuda.device_count() > 1`
- Checkpoints saved to `ckpts/train_<timestamp>/`; TensorBoard logs written alongside
- On crash, bad batch tensors are saved to `bad_batch_*.pt` for debugging
- Two runs may share a single `train_log.txt` (interleaved output); epoch summary lines are prefixed `epoch=N/100 time=...`

## External Dependencies
- **`external/Depth-Anything-3/`** — DA3 source (Hugging Face); ViT-Large backbone, 2048-dim features
- **`external/vggt/`** — VGGT source (Meta AI / Facebook Research, CVPR 2025); legacy, no longer used in training
- **`external/RAFT/`** — RAFT optical flow (utility)
- Key libraries: PyTorch, h5py (dataset I/O), TensorBoard (logging), torchvision
