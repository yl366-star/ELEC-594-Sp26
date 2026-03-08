import os
import numpy as np
import tqdm


DIR = '/rhf/yl366/Mirror3D/'



def sanity_check():
    '''
    Each scene should have 40 .npz file, and each .npz file should contain 'flow' and 'mask' keys.
    '''
    error_list = set()
    scenes = sorted(os.listdir(DIR))
    for scene in tqdm.tqdm(scenes):
        scene_path = os.path.join(DIR, scene)
        if not os.path.isdir(scene_path):
            continue
        
        npz_files = sorted([f for f in os.listdir(scene_path) if f.endswith('.npz')])
        if len(npz_files) != 40:
            print(f"Scene {scene} has {len(npz_files)} .npz files instead of 40.")
            error_list.add(scene)
            continue
        
        for npz_file in npz_files:
            npz_path = os.path.join(scene_path, npz_file)
            try:
                data = np.load(npz_path, allow_pickle=True)
                if 'flow_fwd' not in data or 'flow_bwd' not in data:
                    # print(f"File {npz_file} in scene {scene} is missing 'flow' or 'mask' keys.")
                    error_list.add(scene)
                    break
            except Exception as e:
                print(f"Error loading {npz_file} in scene {scene}: {e}")
                error_list.add(scene)
                break
    return error_list
            

if __name__ == "__main__":
    print("Starting sanity check...")
    errors = sanity_check()
    if errors:
        print(f"Scenes with errors: {len(errors)}")
        # save error list to a text file
        with open('sanity_check_errors.txt', 'w') as f:
            for scene in errors:
                f.write(scene + '\n')
    else:
        print("All scenes passed the sanity check!")