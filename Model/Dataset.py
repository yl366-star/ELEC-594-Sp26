import os
import glob
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import random
import json
import cv2
# from depth_anything_3.utils.geometry import affine_inverse
# from depth_anything_3.utils.io.input_processor import InputProcessor


class Mirror3DDataset(Dataset):
    def __init__(self, DIR, target_size=(336, 336), is_train=True, min_frames=2, max_frames=10):
        super().__init__()
        self.scene_dirs = DIR
        self.target_size = target_size
        self.is_train = is_train
        self.datas = []
        if self.is_train:
            with open(os.path.join(DIR, 'train.json'), 'r') as f:
                train_dirs = json.load(f)
                self.scene_dirs = [os.path.join(DIR, d) for d in train_dirs]
            for scene_dir in self.scene_dirs:
                # generate random frame indices
                num_frame = np.random.randint(min_frames, max_frames+1)
                frame_indices = sorted(random.sample(range(0, 40), num_frame)) 
                self.datas.append((scene_dir, frame_indices))
            # shuffle the data
            random.shuffle(self.datas)
            
        else:
            with open(os.path.join(DIR, 'test.json'), 'r') as f:
                test_dirs = json.load(f)
                self.scene_dirs = [os.path.join(DIR, d) for d in test_dirs]
            
            for scene_dir in self.scene_dirs:
                # use all frames for testing
                frame_indices = list(range(15, 25))
                self.datas.append((scene_dir, frame_indices))
        
        

    def __len__(self):
        return len(self.datas)

    def _so3_log(self, R, eps=1e-8):
        tr = np.trace(R)
        cos_theta = (tr - 1.0) * 0.5
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        theta = np.arccos(cos_theta)

        if theta < 1e-5:
            return 0.5 * np.array([
                R[2,1]-R[1,2],
                R[0,2]-R[2,0],
                R[1,0]-R[0,1]
            ], dtype=np.float64)

        s = np.sin(theta)
        if abs(s) < eps:
            s = eps

        w_hat = (theta/(2.0*s)) * (R - R.T)
        return np.array([w_hat[2,1], w_hat[0,2], w_hat[1,0]], dtype=np.float64)

    def _relative_se3(self, T0, T1):
        T0 = np.asarray(T0, dtype=np.float64)
        T1 = np.asarray(T1, dtype=np.float64)
        T_01 = np.linalg.inv(T0) @ T1
        R = T_01[:3,:3]
        t = T_01[:3,3]
        w = self._so3_log(R)
        return torch.from_numpy(np.concatenate([w,t], axis=0).astype(np.float32))

    def _resize(self, tensor, mode="bilinear", is_flow=False):
        if tensor.ndim < 2:
            raise ValueError(f"tensor.ndim must be >= 2, got {tensor.ndim}")

        orig_h, orig_w = tensor.shape[-2:]
        tgt_h, tgt_w = self.target_size

        if (orig_h, orig_w) == (tgt_h, tgt_w):
            return tensor

        if tensor.ndim == 2:
            x = tensor[None, None, ...]
            num_channels = 1
            prefix_shape = ()
        else:
            num_channels = tensor.shape[-3]
            prefix_shape = tensor.shape[:-3]
            x = tensor.reshape(-1, num_channels, orig_h, orig_w)

        if mode == "nearest":
            x = F.interpolate(x, size=self.target_size, mode="nearest")
        else:
            x = F.interpolate(x, size=self.target_size, mode="bilinear", align_corners=False)

        if is_flow:
            if num_channels < 2:
                raise ValueError("flow tensor must have at least 2 channels")
            x[:, 0] *= tgt_w / orig_w
            x[:, 1] *= tgt_h / orig_h

        if tensor.ndim == 2:
            return x[0, 0]

        return x.reshape(*prefix_shape, num_channels, tgt_h, tgt_w)
    def _parse_cam2world(self, cam_states):
        if isinstance(cam_states, np.ndarray):
            cam_states = cam_states.item()

        if isinstance(cam_states, bytes):
            cam_states = cam_states.decode("utf-8")

        if isinstance(cam_states, str):
            cam_states = json.loads(cam_states)

        return np.array(cam_states["cam2world"], dtype=np.float32)

    def __getitem__(self, idx):
        scene_dir = self.datas[idx][0]
        # files = sorted(
        #     glob.glob(os.path.join(scene_dir, "*.npz")),
        #     key=lambda x: int(os.path.basename(x).split(".")[0])
        # )

        # if len(files) < 2:
        #     raise IndexError("Need at least 2 frames per scene")


        # start_idx = random.randint(0, len(files)-self.num_frames - 1)

        files = sorted(
            glob.glob(os.path.join(scene_dir, "*.npz")),
            key=lambda x: int(os.path.basename(x).split(".")[0])
        )

        
        def load_rgb(data):
            img = cv2.imdecode(data["colors"], cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.target_size[1], self.target_size[0]))
            return torch.from_numpy(img).permute(2,0,1).float()/255.0

        data = []
        print(f"Loading scene {scene_dir} with frames {self.datas[idx][1]}")
        for idx in self.datas[idx][1]:
            file = files[idx]
            with np.load(file, allow_pickle=True) as d:
                data.append(d)

        I = [load_rgb(d) for d in data]

        rgb_frames = torch.cat(I, dim=0)

        # Mask (id == 10)
        seg = [torch.from_numpy(d["instance_segmaps"].astype(np.int64)).unsqueeze(0) for d in data]
        seg = torch.cat(seg, dim=0)  # (num_frames,H,W)
        mask = (seg == 10).float()  # (num_frames,H,W)
        mask = self._resize(mask, mode="nearest")

        # Normal GT (current frame)
        normal = [torch.from_numpy(d["normals"].astype(np.float32)).unsqueeze(0) for d in data]
        normal = torch.cat(normal, dim=0)  # (num_frames,H,W,3)
        # print(normal.shape)         
        normal = normal.permute(0, 3, 1, 2)        # (num_frames, 3, H, W)
        normal = self._resize(normal, mode="bilinear")
        normal = F.normalize(normal, p=2, dim=1)
        normal = normal.reshape(normal.shape[0] * normal.shape[1], normal.shape[2], normal.shape[3])

        # Flow (prev -> curr)
        flow = [torch.from_numpy(d["flow_fwd"].astype(np.float32)).unsqueeze(0) for d in data[:-1]]
        flow = torch.cat(flow, dim=0)  # (num_frames,H,W,2)
        flow = self._resize(flow, mode="bilinear", is_flow=True)
        flow = flow.reshape(flow.shape[0] * flow.shape[1], flow.shape[2], flow.shape[3])

        T = [self._parse_cam2world(d["cam_states"]) for d in data]
        # print(len(T))
        pose = [self._relative_se3(T[i], T[i+1]) for i in range(len(T)-1)]
        pose = torch.stack(pose, dim=0)

        return {
            "rgb_frames": rgb_frames,   # (3*N,H,W)
            "mask": mask,               # (N,H,W)
            "pose": pose,               # (N-1, 6)
            "flow": flow,               # (2 * N,H,W)
            "gt_normals": normal,       # (N,H,W)
            "item_id": os.path.basename(scene_dir)
        }

if __name__ == "__main__":
    ROOT_DIR = '/rhf/yl366/Mirror3D'
    dataset = Mirror3DDataset(ROOT_DIR, is_train=True)
    for i in range(len(dataset)):
        data = dataset[i]
        print(f"Item {i}:")
        print("  RGB Frames:", data['rgb_frames'].shape)
        print("  Mask:", data['mask'].shape)
        print("  Pose:", data['pose'].shape)
        print("  Flow:", data['flow'].shape)
        print("  GT Normals:", data['gt_normals'].shape)

        exit(0)

