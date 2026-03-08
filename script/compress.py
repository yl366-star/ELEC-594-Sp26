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


def process_chunk_on_cpu(cpu_id, scenes_chunk, root_dir, output_dir):
    for scene in tqdm.tqdm(scenes_chunk, desc=f"cpu {cpu_id}", position=cpu_id):
        scene_path = os.path.join(root_dir, scene)
        output_path = os.path.join(output_dir, scene)
        process_and_compress_scene(scene_path, output_path)

def process_and_compress_scene(scene_path, output_path):
    all_hdf5 = glob.glob(os.path.join(scene_path, "*.hdf5"))
    old_files = [f for f in all_hdf5 if not f.endswith("_slim.hdf5") and "_flow" not in f]
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    

    existing_npz = glob.glob(os.path.join(output_path, "*.npz"))
    # print(f"Scene {os.path.basename(scene_path)}: Found {len(old_files)} hdf5 files, {len(existing_npz)} npz files.")
    # copy existing npz to output path
    # if len(existing_npz) != 0:
    #     os.system(f"cp {scene_path}/*.npz {output_path}/")

    if len(existing_npz) == len(old_files):
        return

    if len(old_files) == 0:
        return

        
    old_files = sorted(old_files, key=lambda x: int(os.path.basename(x).split('.')[0]))
    N = len(old_files)
    
    flow_files = glob.glob(os.path.join(scene_path, "*_flow.h5")) + glob.glob(os.path.join(scene_path, "*_flow.hdf5"))
    needs_flow = len(flow_files) < N


    # print(len(flow_files), N)

    # print(needs_flow)
    if needs_flow:
        return
    # exit(0)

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
    scenes = sorted([d for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d)) and "large" not in d])
    
    total_cores = mp.cpu_count()
    num_workers = max(1, total_cores // 2) 

    chunk_size = int(np.ceil(len(scenes) / num_workers))
    chunks = [scenes[i:i + chunk_size] for i in range(0, len(scenes), chunk_size)]
    
    processes = []
    for i in range(num_workers):
        if i < len(chunks): 
            p = mp.Process(
                target=process_chunk_on_cpu, 
                args=(i, chunks[i], ROOT_DIR, output_DIR)
            )
            p.start()
            processes.append(p)
        
    for p in processes:
        p.join()

if __name__ == '__main__':
    main()