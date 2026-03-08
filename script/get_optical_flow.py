import torch
import os
import sys
import glob
import h5py
import numpy as np
import cv2
import tqdm
import argparse
from collections import OrderedDict
from PIL import Image
import multiprocessing as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '../external/RAFT/core'))
from raft import RAFT 

ROOT_DIR = "/shared/yl366/Mirror3D/3dmodels/output"
output_DIR = "/rhf/yl366/Mirror3D/"

parser = argparse.ArgumentParser()
parser.add_argument('--model', default="/home/yl366/refl-geom-NN/Weingartenmap_patch/external/RAFT/models/raft-things.pth")
parser.add_argument('--small', action='store_true')
parser.add_argument('--mixed_precision', action='store_true')
parser.add_argument('--alternate_corr', action='store_true')
args = parser.parse_args()

# enable logging
import logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def process_chunk_on_gpu(gpu_id, scenes_chunk, root_dir, output_dir):
    # 1. 物理隔离：让当前这个进程只能看到分配给它的那块 GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 2. 极其关键：在这里重新加载你的 RAFT 模型！
    # （把原来在主程序里的 model = ... to('cuda') 的代码搬到这里）
    print(f"[GPU {gpu_id}] 正在加载 RAFT 模型...")
    raw_model = RAFT(args)
    state_dict = torch.load(args.model, map_location='cpu')
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    raw_model.load_state_dict(new_state_dict)

    raft_model = raw_model

    raft_model.to(device)
    raft_model.eval()
    
    for scene in tqdm.tqdm(scenes_chunk, desc=f"GPU {gpu_id}", position=gpu_id):
        scene_path = os.path.join(root_dir, scene)
        output_path = os.path.join(output_dir, scene)
        process_and_compress_scene(scene_path, raft_model, output_path, device)

def process_and_compress_scene(scene_path, raft_model, output_path, device):
    all_hdf5 = glob.glob(os.path.join(scene_path, "*.hdf5"))
    old_files = [f for f in all_hdf5 if not f.endswith("_slim.hdf5") and "_flow" not in f]
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    if len(old_files) == 0:
        return

    existing_npz = glob.glob(os.path.join(scene_path, "*.npz"))
    print(f"Scene {os.path.basename(scene_path)}: Found {len(old_files)} hdf5 files, {len(existing_npz)} npz files.")
    # copy existing npz to output path
    if len(existing_npz) != 0:
        os.system(f"cp {scene_path}/*.npz {output_path}/")

        
    old_files = sorted(old_files, key=lambda x: int(os.path.basename(x).split('.')[0]))
    N = len(old_files)
    
    flow_files = glob.glob(os.path.join(scene_path, "*_flow.h5")) + glob.glob(os.path.join(scene_path, "*_flow.hdf5"))
    needs_flow = len(flow_files) < N

    print(len(flow_files), N)

    print(needs_flow)
    # exit(0)
    needs_flow = True
    if needs_flow:
        images_tensor = []
        for f_path in old_files:
            with h5py.File(f_path, 'r') as f:
                img_np = np.array(f['colors'])
                img_pil = Image.fromarray(img_np.astype(np.uint8))
                # img_resized = img_pil.resize((512, 336), Image.BICUBIC)
                images_tensor.append(torch.from_numpy(np.array(img_pil)).permute(2, 0, 1).float())
                
        rgb_seq = torch.stack(images_tensor).to(device)
        flow_fwd = torch.zeros((N, 2, 336, 336), device=device)
        flow_bwd = torch.zeros((N, 2, 336, 336), device=device)
        
        num_gpus = max(1, torch.cuda.device_count())
        chunk_size = min(N - 1, 8 * num_gpus) 
        
        for i in range(0, N - 1, chunk_size):
            end_idx = min(i + chunk_size, N - 1)
            img1_chunk = rgb_seq[i : end_idx]
            img2_chunk = rgb_seq[i + 1 : end_idx + 1]
            
            with torch.no_grad():
                _, fwd = raft_model(img1_chunk, img2_chunk, iters=20, test_mode=True)
                _, bwd = raft_model(img2_chunk, img1_chunk, iters=20, test_mode=True)
                
            flow_fwd[i : end_idx] = fwd
            flow_bwd[i + 1 : end_idx + 1] = bwd

        flow_fwd_np = flow_fwd.cpu().numpy().astype(np.float16)
        flow_bwd_np = flow_bwd.cpu().numpy().astype(np.float16)

    for i, old_file_path in enumerate(old_files):
        base_name = os.path.basename(old_file_path).replace('.hdf5', '')
        npz_file_path = os.path.join(output_path, f"{base_name}.npz")
        
        save_dict = {}
        
        try:
            with h5py.File(old_file_path, 'r') as f_in:
                for key in f_in.keys():
                    data = f_in[key][...]
                    if key == 'colors':
                        bgr_img = data[..., ::-1] 
                        _, img_encoded = cv2.imencode('.jpg', bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        save_dict[key] = img_encoded
                    elif isinstance(data, np.ndarray) and data.dtype == np.float32:
                        save_dict[key] = data.astype(np.float16)
                    else:
                        save_dict[key] = data
                        
            flow_file_h5 = os.path.join(scene_path, f"{base_name}_flow.h5")
            flow_file_hdf5 = os.path.join(scene_path, f"{base_name}_flow.hdf5")
            
            if needs_flow:
                save_dict['flow_fwd'] = flow_fwd_np[i]
                save_dict['flow_bwd'] = flow_bwd_np[i]
            else:
                target_flow = flow_file_h5 if os.path.exists(flow_file_h5) else flow_file_hdf5
                if os.path.exists(target_flow):
                    with h5py.File(target_flow, 'r') as f_flow:
                        if 'flow_fwd' in f_flow:
                            save_dict['flow_fwd'] = f_flow['flow_fwd'][...].astype(np.float16)
                        if 'flow_bwd' in f_flow:
                            save_dict['flow_bwd'] = f_flow['flow_bwd'][...].astype(np.float16)

            np.savez_compressed(npz_file_path, **save_dict)
                        
        except Exception as e:
            print(f"Error processing {old_file_path}: {e}")
            pass

def main():

    mp.set_start_method('spawn', force=True)
    list_path = '/home/yl366/refl-geom-NN/Weingartenmap_patch/script/sanity_check_errors.txt'
    with open(list_path, 'r') as f:
        scenes = [line.strip() for line in f.readlines() if line.strip()]
    available_gpus = [1,2,4,5]
    num_gpus = 4

    chunk_size = int(np.ceil(len(scenes) / num_gpus))
    chunks = [scenes[i:i + chunk_size] for i in range(0, len(scenes), chunk_size)]

    
    processes = []
    # 启动 4 个独立进程
    for i, gpu_id in enumerate(available_gpus):
        if i < len(chunks): 
            p = mp.Process(
                target=process_chunk_on_gpu, 
                args=(gpu_id, chunks[i], ROOT_DIR, output_DIR)
            )
            
            p.start()
            processes.append(p)
        
    # 等待 4 块 GPU 全部完工
    for p in processes:
        p.join()

if __name__ == '__main__':
    main()