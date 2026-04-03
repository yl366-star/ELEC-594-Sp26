import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.interpolate import griddata
import imageio.v2 as imageio
import os
import glob
import json
import cv2



def _load_rgb_from_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    img = cv2.imdecode(data["colors"], cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def normal_to_rgb(normals):
    normals = normals.astype(np.float32)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / (norm + 1e-8)
    rgb = (normals + 1.0) / 2.0
    return np.clip(rgb, 0.0, 1.0)


def visualize_normals(data_path, idx=0, split="test", save_dir=None):
    json_path = os.path.join(data_path, f"{split}.json")
    with open(json_path, "r") as f:
        scene_names = json.load(f)

    scene_name = scene_names[idx]
    scene_dir = os.path.join(data_path, scene_name)
    npz_files = sorted(
        glob.glob(os.path.join(scene_dir, "*.npz")),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )

    if len(npz_files) == 0:
        raise FileNotFoundError(f"No .npz files found in {scene_dir}")

    normals_rgb = []

    for i, npz_file in enumerate(npz_files):
        data = np.load(npz_file, allow_pickle=True)
        normals = data["normals"]  # 应该是 [H, W, 3]

        rgb = normal_to_rgb(normals)
        rgb = (rgb * 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if save_dir is None:
            save_dir = os.path.join(data_path, "normal_visualizations")
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, f"{split}_scene_{idx:03d}_normal_{i:03d}.png")
        cv2.imwrite(save_path, bgr)

        normals_rgb.append(rgb)

    # save all normals as a gif
    gif_path = os.path.join(save_dir, f"{split}_scene_{idx:03d}_normals.gif")
    imageio.mimsave(gif_path, normals_rgb, fps=15, loop=0)

    
    



def visualize_scene(data_path, idx=0, split="test", frame_indices=None, save_dir=None, fps=15, resize=None, save_pngs=False):
    json_path = os.path.join(data_path, f"{split}.json")
    with open(json_path, "r") as f:
        scene_names = json.load(f)

    scene_name = scene_names[idx]
    scene_dir = os.path.join(data_path, scene_name)

    npz_files = sorted(
        glob.glob(os.path.join(scene_dir, "*.npz")),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )

    if len(npz_files) == 0:
        raise FileNotFoundError(f"No .npz files found in {scene_dir}")

    if frame_indices is None:
        frame_indices = list(range(len(npz_files)))

    frames = []
    for i in frame_indices:
        if i < 0 or i >= len(npz_files):
            continue
        img = _load_rgb_from_npz(npz_files[i])
        if resize is not None:
            w, h = resize
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        frames.append(img)

    if len(frames) == 0:
        raise ValueError("No valid frames were loaded")

    if save_dir is None:
        save_dir = os.path.join(data_path, "scene_gifs")
    os.makedirs(save_dir, exist_ok=True)

    if save_pngs:
        png_dir = os.path.join(save_dir, f"{split}_scene_{idx:03d}_frames")
        os.makedirs(png_dir, exist_ok=True)
        for i, frame in enumerate(frames):
            png_path = os.path.join(png_dir, f"frame_{i:03d}.png")
            cv2.imwrite(png_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    gif_path = os.path.join(save_dir, f"{split}_scene_{idx:03d}.gif")
    imageio.mimsave(gif_path, frames, fps=fps, loop=0)
    return gif_path


def visualize_scene_inference(
    model_path, 
    data_path, 
    target_scene_id=0, 
    img_h=512, 
    img_w=512
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 1. 加载数据 ---
    print(f"Loading dataset from {data_path}...")
    dataset = SpecularPatchDataset(data_path)
    
    # 我们不使用 DataLoader 的 shuffle，因为我们要找特定场景
    # 直接操作 dataset 的内部数据会更方便
    
    # 获取所有数据的 Scene ID
    # all_scene_ids = dataset.scene_ids_cache # 假设你在 Dataset 里存了这个，如果没有，见下方修改建议
    # 如果 Dataset 类里没存 scene_ids，我们需要重新加载一下 npz 来筛选
    raw_data = np.load(data_path)
    scene_ids = raw_data['scene_ids']
    
    # 筛选出属于 target_scene_id 的所有索引
    indices = np.where(scene_ids == target_scene_id)[0]
    
    if len(indices) == 0:
        print(f"Error: Scene ID {target_scene_id} not found in dataset!")
        return

    print(f"Found {len(indices)} points for Scene {target_scene_id}.")
    
    # --- 2. 准备 Batch 数据 ---
    # 我们把这个场景的所有点打包成一个大 Batch 一次性推理
    batch_flow = []
    batch_cam = []
    batch_gt = []
    # batch_coords = [] # 需要这个来知道画在哪里
    
    # 收集数据
    for idx in indices:
        f, c, g = dataset[idx] # 调用 __getitem__
        batch_flow.append(f)
        batch_cam.append(c)
        batch_gt.append(g)
        # batch_coords.append(coord) # [K, 2]
        
    # Stack tensors
    batch_flow = torch.stack(batch_flow).to(device) # [N, K, F*2]
    batch_cam = torch.stack(batch_cam).to(device)   # [N, 6]
    
    # --- 3. 模型推理 ---
    print("Running inference...")
    # 加载模型
    model = SpecularFlowNet().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    with torch.no_grad():
        # [N, K, 2]
        preds = model(batch_flow, batch_cam)
        
    # --- 4. 数据后处理 (取 Patch 的中心点) ---
    # 我们只关心 Patch 的中心点 (index 0) 用于可视化
    # Preds
    pred_center = preds[:, 0, :].cpu().numpy() # [N, 2]
    
    # GT
    gt_center = torch.stack(batch_gt)[:, 0, :].numpy() # [N, 2]
    
    # Coords (Absolute Pixel Coordinates)
    # dataset[idx] 返回的是相对坐标，我们需要 dataset 里的原始绝对坐标
    # 方法：直接从 npz 读取对应索引的 absolute coords
    abs_coords = raw_data['coords'][indices] # [N, 2] (y, x)
    
    # Input Trajectories (Visualizing movement)
    # batch_flow 是 [N, K, F*2]。我们取中心点 (0) 的轨迹
    # reshape to [N, F, 2]
    input_trajs = batch_flow[:, 0, :].reshape(len(indices), -1, 2).cpu().numpy()
    
    # --- 5. 可视化绘图 ---
    print("Plotting results...")
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    
    # 画布网格 (用于插值)
    grid_x, grid_y = np.meshgrid(np.arange(img_w), np.arange(img_h))
    
    # 坐标反转注意: matplotlib plot用 (x, y), 但 data['coords'] 通常存 (row, col) 即 (y, x)
    # 假设 raw_data['coords'] 是 (y, x)
    pts_y = abs_coords[:, 0]
    pts_x = abs_coords[:, 1]
    
    # === Subplot 1: Inputs (Trajectories) ===
    axes[0].set_title("Input: CoTracker Trajectories")
    axes[0].set_xlim(0, img_w)
    axes[0].set_ylim(img_h, 0) # 图像坐标系 y 向下
    axes[0].set_facecolor('black')
    
    # 画轨迹
    # input_trajs 是相对位移，需要加上绝对坐标
    for i in range(len(indices)):
        # 降采样：如果点太多，每 5 个画一个
        if i % 5 != 0: continue
            
        # 轨迹 = 起点 + 相对位移
        # 注意：input_trajs 里的顺序通常是 (x, y) 还是 (y, x) 取决于你的 preprocess
        # 假设 flow 是 (dx, dy)
        traj_x = pts_x[i] + input_trajs[i, :, 0]
        traj_y = pts_y[i] + input_trajs[i, :, 1]
        
        axes[0].plot(traj_x, traj_y, color='cyan', alpha=0.3, linewidth=1)
        axes[0].scatter(traj_x[0], traj_y[0], c='white', s=2) # 起点
        
    # === Subplot 2: Ground Truth Normal (Dense Interpolation) ===
    # 将稀疏的 GT 法向插值成一张图
    gt_rgb = (normal_to_rgb(gt_center) + 1) / 2.0 # [0, 1] for display
    
    # 插值 (linear interpolation)
    # griddata points: (x, y), values: rgb
    dense_gt = griddata((pts_x, pts_y), gt_rgb, (grid_x, grid_y), method='linear', fill_value=0)
    
    axes[1].imshow(dense_gt)
    axes[1].set_title(f"Ground Truth Normals (Scene {target_scene_id})")
    
    # === Subplot 3: Predicted Normal (Dense Interpolation) ===
    pred_rgb = (normal_to_rgb(pred_center) + 1) / 2.0
    
    dense_pred = griddata((pts_x, pts_y), pred_rgb, (grid_x, grid_y), method='linear', fill_value=0)
    
    axes[2].imshow(dense_pred)
    axes[2].set_title(f"Predicted Normals (Scene {target_scene_id})")
    
    plt.tight_layout()
    # save three subplots as one image
    plt.savefig(f"scene_{target_scene_id}_visualization.png")


# --- 运行 ---
if __name__ == "__main__":
    data_path = '/rhf/yl366/Mirror3D/'
#    gif1 = visualize_scene(data_path, idx=0, split="test", save_dir="./gifs", resize=(512, 512), save_pngs=True)
#    gif2 = visualize_scene(data_path, idx=1, split="test", save_dir="./gifs", resize=(512, 512), save_pngs=True)
#    gif3 = visualize_scene(data_path, idx=2, split="test", save_dir="./gifs", resize=(512, 512), save_pngs=True)
    visualize_normals(data_path, idx=0, split="test", save_dir="./normal_visualizations")
    visualize_normals(data_path, idx=1, split="test", save_dir="./normal_visualizations")
    visualize_normals(data_path, idx=2, split="test", save_dir="./normal_visualizations")