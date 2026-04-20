import os
import json
import glob
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import random

import torchvision.transforms as T

import os
import json
import glob
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import random
import torchvision.transforms as T



from torch.utils.data import Sampler, DataLoader


class TupleSafeSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx_info):
        if isinstance(idx_info, tuple):
            idx, target_num_frames = idx_info
            real_idx = self.indices[idx]
            return self.dataset[(real_idx, target_num_frames)]
        else:
            real_idx = self.indices[idx_info]
            return self.dataset[real_idx]

class DynamicFrameBatchSampler(Sampler):
    def __init__(self, dataset_len, batch_size, min_frames, max_frames, shuffle=True, drop_last=False, seed=42):
        self.dataset_len = dataset_len
        self.batch_size = batch_size
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        self.seed = seed
        self.rng = random.Random()

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.rng.seed(self.epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        if self.shuffle:
            indices = torch.randperm(self.dataset_len).tolist()
        else:
            indices = list(range(self.dataset_len))

        batch = []
        for idx in indices:
            batch.append(idx)
            if len(batch) == self.batch_size:
                current_num_frames = self.rng.randint(self.min_frames, self.max_frames)
                yield [(i, current_num_frames) for i in batch]
                batch = []

        if len(batch) > 0 and not self.drop_last:
            current_num_frames = self.rng.randint(self.min_frames, self.max_frames)
            yield [(i, current_num_frames) for i in batch]

    def __len__(self):
        if self.drop_last:
            return self.dataset_len // self.batch_size
        else:
            return (self.dataset_len + self.batch_size - 1) // self.batch_size

class Mirror3DDataset(Dataset):
    def __init__(self, processed_dir, target_size=(336, 336), is_train=True, min_frames=20, max_frames=20):
        super().__init__()
        self.processed_dir = processed_dir
        self.target_size = target_size
        self.is_train = is_train
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


        json_file = "train.json" if is_train else "test.json"
        with open(os.path.join(processed_dir, json_file), "r") as f:
            self.object_names = set(json.load(f))

        all_files = glob.glob(os.path.join(processed_dir, "*_packed.hdf5"))
        self.file_map = []
        for path in all_files:
            scene_id = os.path.basename(path).replace("_packed.hdf5", "")
            parts = scene_id.split("_")
            if len(parts) < 2:
                continue
            obj_name = "_".join(parts[1:])
            if obj_name not in self.object_names:
                continue
            self.file_map.append((obj_name, path))

        self.fixed_num_frames = min_frames if min_frames == max_frames else None

    def __len__(self):
        return len(self.file_map)

    def _clean_normal(self, normal_np):
        normal = torch.from_numpy(normal_np.astype(np.float32)).permute(2, 0, 1)
        normal = normal * 2.0 - 1.0  # decode (n+1)/2 storage convention back to [-1, 1]
        normal = torch.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
        norm = torch.linalg.norm(normal, dim=0, keepdim=True)
        valid = norm > 1e-6
        normal = torch.where(valid, normal / norm.clamp_min(1e-6), torch.zeros_like(normal))
        normal = torch.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
        return normal
    
    def _sample_keys(self, valid_keys, target_num_frames=None, frame_stride=4):
        n = len(valid_keys)
        # print(f"Sampling keys: total={n}, target_num_frames={target_num_frames}, frame_stride={frame_stride}")
        # return random.sample(valid_keys, min(n, target_num_frames if target_num_frames is not None else self.max_frames))
        if target_num_frames is not None:
            num_frame = target_num_frames
        elif self.fixed_num_frames is not None:
            num_frame = self.fixed_num_frames
        else:
            actual_min = min(self.min_frames, n)
            actual_max = min(self.max_frames, n)
            num_frame = random.randint(actual_min, actual_max)

        max_start = n - 1 - (num_frame - 1) * frame_stride
        if max_start < 0:
            frame_stride = max(1, (n - 1) // max(1, num_frame - 1))
            max_start = n - 1 - (num_frame - 1) * frame_stride

        if self.is_train:
            start_idx = random.randint(0, max(0, max_start))
        else:
            start_idx = max(0, max_start // 2)

        # print(f"sampled keys: num_frame={num_frame}, frame_stride={frame_stride}, start_idx={start_idx}, max_start={max_start}")

        sampled = [valid_keys[start_idx + i * frame_stride] for i in range(num_frame)]
    
        
        return sampled

    def _resize_rgb(self, x):
        if x.shape[-2:] == self.target_size:
            return x
        return F.interpolate(x.unsqueeze(0), size=self.target_size, mode="bilinear", align_corners=False).squeeze(0)

    def _resize_mask(self, x):
        if x.shape[-2:] == self.target_size:
            return x
        return F.interpolate(x.unsqueeze(0).unsqueeze(0), size=self.target_size, mode="nearest").squeeze(0).squeeze(0)

    def _resize_normal(self, x):
        if x.shape[-2:] != self.target_size:
            x = F.interpolate(x.unsqueeze(0), size=self.target_size, mode="bilinear", align_corners=False).squeeze(0)
        norm = torch.linalg.norm(x, dim=0, keepdim=True)
        valid = norm > 1e-6
        x = torch.where(valid, x / norm.clamp_min(1e-6), torch.zeros_like(x))
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, target_num_frames = idx
        else:
            target_num_frames = None
        obj_name, h5_path = self.file_map[idx]
        rgb_list, mask_list, normal_list, pose_list = [], [], [], []

        with h5py.File(h5_path, "r") as f:
            frame_keys = sorted(
                [k for k in f.keys() if k.startswith("frame_")],
                key=lambda x: int(x.split("_")[1])
            )

            valid_keys = [k for k in frame_keys if not int(k.split("_")[1]) == 40]
            if not valid_keys:
                valid_keys = frame_keys

            sampled_keys = self._sample_keys(valid_keys, target_num_frames=target_num_frames)

            for f_key in sampled_keys:
                grp = f[f_key]

                rgb = torch.from_numpy(grp["colors"][:]).permute(2, 0, 1).float() / 255.0
                mask = torch.from_numpy(grp["mask"][:]).float()
                normal = self._clean_normal(grp["normals"][:])

                pose = torch.from_numpy(grp["cam2world"][:].astype(np.float32))

                rgb = self._resize_rgb(rgb)
                mask = self._resize_mask(mask)
                normal = self._resize_normal(normal)

                rgb = self.normalize(rgb)

                rgb_list.append(rgb)
                mask_list.append(mask)
                normal_list.append(normal)
                pose_list.append(pose)

        rgb_frames = torch.stack(rgb_list, dim=0)
        masks = torch.stack(mask_list, dim=0)
        poses = torch.stack(pose_list, dim=0)
        normals = torch.stack(normal_list, dim=0)

        return {
            "rgb_frames": rgb_frames,
            "mask": masks,
            "pose": poses,
            "gt_normals": normals,
            "item_id": obj_name,
        }
    

import matplotlib.pyplot as plt
import numpy as np


def visualize_sample(sample, save_path="dataset_vis_check.png"):
    rgb_tensor = sample["rgb_frames"]
    mask_tensor = sample["mask"]
    normal_tensor = sample["gt_normals"]
    
    N = rgb_tensor.shape[0]
    display_N = N
    
    fig, axes = plt.subplots(display_N, 3, figsize=(12, 4 * display_N))
    fig.suptitle(f"Object: {sample['item_id']}", fontsize=14)
    
    for i in range(0, N):
        rgb_img = rgb_tensor[i].permute(1, 2, 0).numpy()
        mask_img = mask_tensor[i].numpy()
        
        normal_img = normal_tensor[i].permute(1, 2, 0).numpy()
        normal_img = np.clip((normal_img + 1.0) / 2.0, 0, 1)

        ax_rgb = axes[i, 0] if display_N > 1 else axes[0]
        ax_mask = axes[i, 1] if display_N > 1 else axes[1]
        ax_norm = axes[i, 2] if display_N > 1 else axes[2]
        
        ax_rgb.imshow(rgb_img)
        ax_rgb.axis('off')
        
        ax_mask.imshow(mask_img, cmap='gray')
        ax_mask.axis('off')
        
        ax_norm.imshow(normal_img)
        ax_norm.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)

if __name__ == "__main__":
    PROCESSED_DIR = '/rhf/yl366/Mirror3D/processed_dataset_merged/'
    dataset = Mirror3DDataset(PROCESSED_DIR, is_train=True, min_frames=1, max_frames=1)
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        idx = random.randint(0, len(dataset) - 1)
        data = dataset[idx]
        
        print("RGB:", data['rgb_frames'].shape)
        print("Mask:", data['mask'].shape)
        print("Pose:", data['pose'].shape)
        print("Normals:", data['gt_normals'].shape)
        print("Item ID:", data['item_id'])

        print("Dtype and Min/Max values:")
        print(f"RGB dtype: {data['rgb_frames'].dtype}, min: {data['rgb_frames'].min().item()}, max: {data['rgb_frames'].max().item()}")
        print(f"Mask dtype: {data['mask'].dtype}, min: {data['mask'].min().item()}, max: {data['mask'].max().item()}")

        print(f"mask ratio: {data['mask'].mean().item()}")
        
        visualize_sample(data)
    train_dataset = Mirror3DDataset(PROCESSED_DIR, is_train=True, min_frames=2, max_frames=8)
    batch_sampler = DynamicFrameBatchSampler(len(train_dataset), batch_size=4, min_frames=2, max_frames=8, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, num_workers=4)
    # for batch in train_loader:
    #     print("Batch RGB shape:", batch['rgb_frames'].shape)
        # print("Batch Mask shape:", batch['mask'].shape)
        # print("Batch Pose shape:", batch['pose'].shape)
        # print("Batch Normals shape:", batch['gt_normals'].shape)
        # print("Batch Item IDs:", batch['item_id'])