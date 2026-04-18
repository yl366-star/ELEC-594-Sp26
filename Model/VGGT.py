import torch
import torch.nn as nn
from typing import Optional, Tuple, Union

import os


class VGGTVisualEncoderWrapper(nn.Module):
    def __init__(
        self,
        vggt: nn.Module,
        checkpoint_path: Optional[str] = None,
        freeze_encoder: bool = True,
        unfreeze_last_n_blocks: int = 0,
        unfreeze_camera_head: bool = False,
        unfreeze_point_head: bool = False,
        unfreeze_depth_head: bool = False,
        unfreeze_track_head: bool = False,
        strict_load: bool = False,
    ):
        super().__init__()
        self.vggt = vggt

        if checkpoint_path is not None:
            self._load_pretrained(checkpoint_path, strict=strict_load)

        
        if freeze_encoder and unfreeze_last_n_blocks > 0:
            self._unfreeze_last_n_blocks(self.vggt.aggregator, unfreeze_last_n_blocks)

        self._set_module_requires_grad(self.vggt.aggregator, not freeze_encoder)
        self._set_module_requires_grad(self.vggt.camera_head, unfreeze_camera_head)
        self._set_module_requires_grad(self.vggt.point_head, unfreeze_point_head)
        self._set_module_requires_grad(self.vggt.depth_head, unfreeze_depth_head)
        self._set_module_requires_grad(self.vggt.track_head, unfreeze_track_head)

    
    def _unfreeze_last_n_blocks(self, module: Optional[nn.Module], n: int):
        blocks = None
        if hasattr(module, "blocks"):
            blocks = module.blocks
        elif hasattr(module, "layers"):
            blocks = module.layers
        
        if blocks is not None and len(blocks) >= n:
            for block in blocks[-n:]:
                self._set_module_requires_grad(block, True)
            
            if hasattr(module, "norm") and module.norm is not None:
                self._set_module_requires_grad(module.norm, True)
                
            


    @staticmethod
    def _set_module_requires_grad(module: Optional[nn.Module], requires_grad: bool):
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = requires_grad

    def _load_pretrained(self, checkpoint_path, strict=False, map_location="cpu"):
        ckpt = torch.load(checkpoint_path, map_location=map_location)

        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt

        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[len("module."):]
            if k.startswith("vggt."):
                k = k[len("vggt."):]
            new_state_dict[k] = v

        missing, unexpected = self.vggt.load_state_dict(new_state_dict, strict=strict)

        print("=== Load VGGT Checkpoint ===")
        print(f"Loaded from: {checkpoint_path}")
        print(f"Missing keys: {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")

    @staticmethod
    def _to_2tuple(x: Union[int, Tuple[int, int]]):
        if isinstance(x, int):
            return (x, x)
        return x

    @staticmethod
    def build_grid_query_points(
        height: int,
        width: int,
        grid_size: Union[int, Tuple[int, int]],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        gy, gx = VGGTVisualEncoderWrapper._to_2tuple(grid_size)

        ys = (torch.arange(gy, device=device, dtype=dtype) + 0.5) * (height / gy)
        xs = (torch.arange(gx, device=device, dtype=dtype) + 0.5) * (width / gx)

        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        query_points = torch.stack([xx, yy], dim=-1).reshape(1, gy * gx, 2)
        query_points = query_points.expand(batch_size, -1, -1).contiguous()
        return query_points

    def _split_aggregated_tokens(self, aggregated_tokens_list, patch_start_idx: int):
        camera_tokens_list = []
        register_tokens_list = []
        patch_tokens_list = []

        return {
            "aggregated_tokens_list": aggregated_tokens_list,
            "camera_tokens_list": camera_tokens_list,
            "register_tokens_list": register_tokens_list,
            "patch_tokens_list": patch_tokens_list,
            "patch_start_idx": patch_start_idx,
        }

    def forward(
        self,
        images: torch.Tensor,
        query_points: Optional[torch.Tensor] = None,
        grid_size: Optional[Union[int, Tuple[int, int]]] = None,
        run_camera_head: bool = True,
        run_point_head: bool = False,
        run_depth_head: bool = False,
        run_track_head: bool = True,
    ):
        if images.dim() == 4:
            images = images.unsqueeze(0)

        B, S, _, H, W = images.shape
        device = images.device

        if query_points is None and run_track_head:
            if grid_size is None:
                raise ValueError("grid_size must be provided when query_points is None")
            query_points = self.build_grid_query_points(
                height=H,
                width=W,
                grid_size=grid_size,
                batch_size=B,
                device=device,
                dtype=images.dtype,
            )
        elif query_points is not None and query_points.dim() == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.vggt.aggregator(images)

        outputs = {
            "aggregated_tokens_list": aggregated_tokens_list,
            "patch_start_idx": patch_start_idx,
            "query_points": query_points,
        }

        with torch.cuda.amp.autocast(enabled=False):
            if run_camera_head and self.vggt.camera_head is not None:
                pose_enc_list = self.vggt.camera_head(aggregated_tokens_list)
                outputs["pose_enc"] = pose_enc_list[-1]
                outputs["pose_enc_list"] = pose_enc_list

            if run_depth_head and self.vggt.depth_head is not None:
                depth, depth_conf = self.vggt.depth_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                outputs["depth"] = depth
                outputs["depth_conf"] = depth_conf

            if run_point_head and self.vggt.point_head is not None:
                world_points, world_points_conf = self.vggt.point_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                outputs["world_points"] = world_points
                outputs["world_points_conf"] = world_points_conf

        if run_track_head and self.vggt.track_head is not None:
            track_list, vis, conf = self.vggt.track_head(
                aggregated_tokens_list,
                images=images,
                patch_start_idx=patch_start_idx,
                query_points=query_points,
            )
            outputs["track"] = track_list[-1]
            outputs["vis"] = vis
            outputs["conf"] = conf

        return outputs