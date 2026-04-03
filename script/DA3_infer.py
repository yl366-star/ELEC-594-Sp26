import glob, os, torch
from depth_anything_3.api import DepthAnything3
import numpy as np
from PIL import Image

device = torch.device("cuda")
model = DepthAnything3.from_pretrained("depth-anything/da3-large")
model = model.to(device=device)
example_path = "/rhf/yl366/realdata/Group1"
images = sorted(glob.glob(os.path.join(example_path, "*.JPG")))
prediction = model.inference(
    images,
)
# prediction.processed_images : [N, H, W, 3] uint8   array
print(prediction.processed_images.shape)
# prediction.depth            : [N, H, W]    float32 array
print(prediction.depth.shape)  
# prediction.conf             : [N, H, W]    float32 array
print(prediction.conf.shape)  
# prediction.extrinsics       : [N, 3, 4]    float32 array # opencv w2c or colmap format
print(prediction.extrinsics.shape)
# prediction.intrinsics       : [N, 3, 3]    float32 array
print(prediction.intrinsics.shape)

# save as image

for i in range(prediction.depth.shape[0]):
    depth_i = prediction.depth[i]
    depth_i_norm = (depth_i - depth_i.min()) / (depth_i.max() - depth_i.min() + 1e-8)
    depth_i_uint8 = (depth_i_norm * 255).astype('uint8')
    save_path = os.path.join(f"pred_depth_{i}.png")
    Image.fromarray(depth_i_uint8).save(save_path)

