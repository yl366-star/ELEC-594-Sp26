import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.interpolate import griddata

# 引入之前的定义 (确保这些类在当前文件中可见，或者import进来)
from train import SpecularPatchDataset, SpecularFlowNet

def normal_to_rgb(normals):
    """
    将 [-1, 1] 的法向转换为 [0, 1] 的 RGB 颜色用于显示
    """
    # 1. 归一化 (防止预测出的向量长度不为1)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / (norm + 1e-8)
    
    # 2. 映射: (-1, 1) -> (0, 1)
    # y轴反转通常会让可视化更符合直觉 (Green up)
    rgb = (normals + 1) / 2.0
    
    # 3. 补齐 Z 轴 (如果你预测的是 2D nx, ny)
    # nz = sqrt(1 - nx^2 - ny^2)
    nx = normals[:, 0]
    ny = normals[:, 1]
    nz = np.sqrt(np.maximum(1 - nx**2 - ny**2, 0))
    
    return np.stack([nx, ny, nz], axis=1) # [-1, 1]
    # return np.stack([(nx+1)/2, (ny+1)/2, nz], axis=1) # [0, 1] RGB visualization

def visualize_scene_inference(
    model_path, 
    data_path, 
    target_scene_id=0, # 你想看第几个场景的结果？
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
    # 确保你有训练好的模型权重
    model_path = "model_epoch_wc_49.pth" 
    data_path = "/shared/yl366/Mirror3D/mirror3d_test_data.npz"
    
    # 只要改这里的 ID 就能看不同镜子的效果
    visualize_scene_inference(model_path, data_path, target_scene_id=0)
