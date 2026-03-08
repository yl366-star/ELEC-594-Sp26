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
    def __init__(self, DIR, target_size=(336, 336), is_train=True, window_size=2):
        super().__init__()
        self.scene_dirs = sorted(
            [os.path.join(DIR, d) for d in os.listdir(DIR) if os.path.isdir(os.path.join(DIR, d))]
        )
        self.target_size = target_size
        self.is_train = is_train
        self.window_size = window_size

    def __len__(self):
        return len(self.scene_dirs)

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
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)

        orig_h, orig_w = tensor.shape[-2:]
        tgt_h, tgt_w = self.target_size

        if (orig_h, orig_w) == (tgt_h, tgt_w):
            return tensor

        x = tensor.unsqueeze(0)

        if mode == "nearest":
            x = F.interpolate(x, size=self.target_size, mode="nearest")
        else:
            x = F.interpolate(x, size=self.target_size, mode="bilinear", align_corners=False)

        x = x.squeeze(0)

        if is_flow:
            x[0] *= tgt_w / orig_w
            x[1] *= tgt_h / orig_h

        return x
    def _parse_cam2world(self, cam_states):
        if isinstance(cam_states, np.ndarray):
            cam_states = cam_states.item()

        if isinstance(cam_states, bytes):
            cam_states = cam_states.decode("utf-8")

        if isinstance(cam_states, str):
            cam_states = json.loads(cam_states)

        return np.array(cam_states["cam2world"], dtype=np.float32)

    def __getitem__(self, idx):
        scene_dir = self.scene_dirs[idx]
        files = sorted(
            glob.glob(os.path.join(scene_dir, "*.npz")),
            key=lambda x: int(os.path.basename(x).split(".")[0])
        )

        if len(files) < 2:
            raise IndexError("Need at least 2 frames per scene")

        if self.is_train:
            i = random.randint(0, len(files)-2)
        else:
            i = 0

        data0 = np.load(files[i], allow_pickle=True)
        data1 = np.load(files[i+1], allow_pickle=True)

        # RGB
        def load_rgb(data):
            img = cv2.imdecode(data["colors"], cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.target_size[1], self.target_size[0]))
            return torch.from_numpy(img).permute(2,0,1).float()/255.0

        I0 = load_rgb(data0)
        I1 = load_rgb(data1)

        rgb_frames = torch.cat([I0, I1], dim=0)  # 6ch

        # Mask (id == 10)
        seg = torch.from_numpy(data1["instance_segmaps"].astype(np.int32))
        mask = (seg == 10).float()
        mask = self._resize(mask, mode="nearest")

        # Normal GT (current frame)
        normal = torch.from_numpy(data1["normals"].astype(np.float32))
        normal = normal.permute(2,0,1)
        normal = self._resize(normal, mode="bilinear")
        normal = F.normalize(normal, p=2, dim=0)

        # Flow (prev -> curr)
        flow = torch.from_numpy(data0["flow_fwd"].astype(np.float32))
        if flow.ndim == 3 and flow.shape[-1] == 2:
            flow = flow.permute(2,0,1)
        flow = self._resize(flow, mode="bilinear", is_flow=True)

        # Pose prev -> curr
        T0 = self._parse_cam2world(data0["cam_states"])
        T1 = self._parse_cam2world(data1["cam_states"])
        
        # exit(0)
        pose = self._relative_se3(T0, T1)

        return {
            "rgb_frames": rgb_frames,   # (6,H,W)
            "mask": mask,               # (1,H,W)
            "pose": pose,               # (6,)
            "flow": flow,               # (2,H,W)
            "gt_normals": normal,       # (3,H,W)
            "item_id": os.path.basename(scene_dir)
        }

# class Mirror3DDataset(Dataset):
#     def __init__(self, root_dir, min_sample=2, max_sample=20,target_size=(336, 336), is_train=True, to_opencv=True):
#         """
#         Args:
#             root_dir (str): Path to the dataset root (containing scene folders).
#             min_sample (int): Number of frames to sample per scene.
#             target_size (tuple): Input size for the model (H, W).
#             is_train (bool): Train or Validation mode.
#             to_opencv (bool): If True, converts Pose from OpenGL (Z-back) to OpenCV (Z-fwd).
#         """
#         self.root_dir = root_dir
#         self.min_sample = min_sample
#         self.max_sample = max_sample
#         self.target_size = target_size
#         self.is_train = is_train
#         self.to_opencv = to_opencv
        
#         # Standard ImageNet normalization for ViT models
#         self.normalize = transforms.Normalize(
#             mean=[0.485, 0.456, 0.406], 
#             std=[0.229, 0.224, 0.225]
#         )
        
#         # Get list of scene folders
#         if not os.path.exists(root_dir):
#             print(f"Warning: Root dir {root_dir} does not exist.")
#             self.items = []
#         else:
#             self.items = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)) and "large" not in d])
#             print(f"Found {len(self.items)} scenes in {root_dir}")
        
#         split_idx = int(len(self.items) * 0.8)
#         if self.is_train:
#             self.items = self.items[:split_idx]
#         else:
#             self.items = self.items[split_idx:]

#     def __len__(self):
#         return len(self.items)

#     def _convert_pose_to_opencv(self, c2w):
#         """
#         Converts OpenGL camera convention (Y-up, -Z forward) to 
#         OpenCV camera convention (Y-down, +Z forward).
#         Rotation around X-axis by 180 degrees.
#         """
#         # Flip Y and Z axes
#         convert_mat = np.array([
#             [1,  0,  0, 0],
#             [0, -1,  0, 0],
#             [0,  0, -1, 0],
#             [0,  0,  0, 1]
#         ], dtype=np.float32)
#         return c2w @ convert_mat

#     def _read_hdf5_frame(self, file_path):
#         """Reads a single HDF5 file and extracts necessary raw data."""
#         try:
#             with h5py.File(file_path, 'r') as f:
#                 # 1. Image & Depth
#                 image = np.array(f['colors']) # Shape: (H, W, 3)
#                 depth = np.array(f['depth'])  # Shape: (H, W) or (H, W, 1)
#                 depth = np.clip(depth, 0.0, 4.0) # Clip depth to reasonable range

#                 # select mask index = 10
#                 mask = np.array(f['instance_segmaps'])
#                 mask = (mask == 10).astype(np.float32) # Binary mask for the object of interest


#                 # 2. Pose & Intrinsics Parsing
#                 # The data is stored as a bytes string representing JSON
#                 cam_states_raw = np.array(f['cam_states'])

#                 normal = np.array(f['normals']) 
                
#                 # Handle case where h5py returns a scalar dataset for the string
#                 if cam_states_raw.shape == ():
#                     cam_states_bytes = cam_states_raw.item()
#                 else:
#                     cam_states_bytes = cam_states_raw[0] # Take first if list

#                 # Decode bytes to string
#                 if isinstance(cam_states_bytes, bytes):
#                     json_str = cam_states_bytes.decode('utf-8')
#                 else:
#                     json_str = str(cam_states_bytes)

#                 # Parse JSON
#                 state_dict = json.loads(json_str)
                
#                 # Extract C2W Pose (4x4)
#                 pose = np.array(state_dict['cam2world'], dtype=np.float32)
                
#                 # Extract Intrinsics K (3x3)
#                 K = np.array(state_dict['cam_K'], dtype=np.float32)

#             return image, depth, mask, normal, pose, K
            
#         except Exception as e:
#             print(f"Error reading {file_path}: {e}")
#             return None, None, None, None

#     def _preprocess(self, image, depth, mask, normal, pose, K):
#         """Resizes and normalizes data for the model."""
        
#         # --- Image Processing ---
#         # Convert to PIL for easy resizing
#         img_pil = Image.fromarray(image.astype(np.uint8))
#         orig_w, orig_h = img_pil.size
        
#         # Resize image
#         img_resized = img_pil.resize(self.target_size, Image.BICUBIC)
        
#         # Convert to Tensor (C, H, W) and scale to [0, 1]
#         img_tensor = transforms.ToTensor()(img_resized)
        
#         # Normalize
#         img_tensor = self.normalize(img_tensor)

#         # --- Depth Processing ---
#         # Resize depth map (Needs Nearest or Bilinear, NOT Bicubic to avoid artifacts)
#         depth_tensor = torch.from_numpy(depth.astype(np.float32))
        
#         # Handle dimensions: Ensure (1, H, W) before interpolation
#         if depth_tensor.ndim == 2:
#             depth_tensor = depth_tensor.unsqueeze(0)
#         elif depth_tensor.ndim == 3 and depth_tensor.shape[2] == 1:
#             depth_tensor = depth_tensor.permute(2, 0, 1) # (H,W,1) -> (1,H,W)

#         # Interpolate expects (B, C, H, W)
#         depth_resized = F.interpolate(
#             depth_tensor.unsqueeze(0), 
#             size=self.target_size, 
#             mode='nearest' # 'nearest' preserves depth edges better for raw depth
#         ).squeeze(0)

#         # --- Normal Processing ---
#         normal_tensor = torch.from_numpy(normal.astype(np.float32))
#         if normal_tensor.ndim == 3 and normal_tensor.shape[2] == 3:
#             normal_tensor = normal_tensor.permute(2, 0, 1)

#         normal_resized = F.interpolate(
#             normal_tensor.unsqueeze(0), 
#             size=self.target_size, 
#             mode='bilinear', 
#             align_corners=False
#         ).squeeze(0)

#         normal_resized = F.normalize(normal_resized, p=2, dim=0)

#         # --- Mask Processing ---
#         mask_tensor = torch.from_numpy(mask)
#         if mask_tensor.ndim == 2:
#             mask_tensor = mask_tensor.unsqueeze(0) 
            
#         mask_resized = F.interpolate(
#             mask_tensor.unsqueeze(0), 
#             size=self.target_size, 
#             mode='nearest' 
#         ).squeeze(0)

#         # --- Pose Processing ---
#         # Optional: Convert coordinate system from OpenGL to OpenCV
#         if self.to_opencv:
#             pose = self._convert_pose_to_opencv(pose)
            
#         pose_tensor = torch.from_numpy(pose)

#         # --- Intrinsics Scaling ---
#         # IMPORTANT: Since we resized the image, we must scale K matrix
#         scale_x = self.target_size[1] / orig_w
#         scale_y = self.target_size[0] / orig_h
        
#         K_scaled = K.copy()
#         K_scaled[0, 0] *= scale_x # fx
#         K_scaled[0, 2] *= scale_x # cx
#         K_scaled[1, 1] *= scale_y # fy
#         K_scaled[1, 2] *= scale_y # cy
        
#         K_tensor = torch.from_numpy(K_scaled)

#         return img_tensor, depth_resized, mask_resized, normal_resized, pose_tensor, K_tensor

#     def __getitem__(self, idx):
#         item_id = self.items[idx]
#         item_path = os.path.join(self.root_dir, item_id)

#         # 1. Get list of all hdf5 files
#         all_files = sorted(glob.glob(os.path.join(item_path, "*.hdf5")), key=lambda x: int(os.path.basename(x).split('.')[0]))
        
#         if len(all_files) == 0:
#             return self.__getitem__((idx + 1) % len(self))

#         # 2. Sample frames
#         total_frames = len(all_files)
#         if self.is_train:
#             # random.shuffle(all_files)
#             sample_num = random.randint(self.min_sample, self.max_sample)
#             start_idx = random.randint(0, max(0, total_frames - sample_num))
#             indices = list(range(start_idx, start_idx + sample_num))
#         else:
#             sample_num = min(self.max_sample, total_frames)
#             step = total_frames // sample_num
#             indices = list(range(0, total_frames, step))[:sample_num]


#         images, depths, masks, poses, intrinsics, normals = [], [], [], [], [], []


#         for i in indices:
#             img, dep, mask, normal, pose, K = self._read_hdf5_frame(all_files[i])
            
#             if img is None: continue 
            
#             p_img, p_dep, p_mask, p_normal, p_pose, p_K = self._preprocess(img, dep, mask, normal, pose, K)
            
#             images.append(p_img)
#             depths.append(p_dep)
#             poses.append(p_pose)
#             intrinsics.append(p_K)
#             masks.append(p_mask)
#             normals.append(p_normal)

#         # 3. Stack
#         if len(images) == 0: # Handle extreme case where all frames failed
#              return self.__getitem__((idx + 1) % len(self))

#         return {
#             'image': torch.stack(images),       # [N, 3, H, W]
#             # 'depth': torch.stack(depths),       # [N, 1, H, W]
#             'normal': torch.stack(normals),       # [N, 3, H, W]
#             'mask': torch.stack(masks),        
#             'pose': torch.stack(poses),         # [N, 4, 4]
#             # 'intrinsics': torch.stack(intrinsics), # [N, 3, 3]
#             'item_id': item_id
#         }

if __name__ == "__main__":
    ROOT_DIR = '/rhf/yl366/Mirror3D'
    dataset = Mirror3DDataset(ROOT_DIR, is_train=True, window_size = 1)
    for i in range(len(dataset)):
        data = dataset[i]
        print(f"Item {i}:")
        print("  RGB Frames:", data['rgb_frames'].shape)
        print("  Mask:", data['mask'].shape)
        print("  Pose:", data['pose'].shape)
        print("  Flow:", data['flow'].shape)
        print("  GT Normals:", data['gt_normals'].shape)

        exit(0)

