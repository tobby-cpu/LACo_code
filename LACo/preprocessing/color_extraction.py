import json

import numpy as np
import torch
from skimage import measure
from torchvision.io import read_image


def get_seg_idx_image(seg_image_path):
    
    seg_image = read_image(seg_image_path)
    seg_idx_image = (seg_image[0] << 16) + (seg_image[1] << 8) + seg_image[2]
    seg_list = torch.unique(seg_idx_image[seg_idx_image != 0])

    return seg_idx_image, seg_list


def extract_color(color_image_path, seg_image_path, save_path):
    color_image = read_image(color_image_path)
    
    if isinstance(color_image, torch.Tensor):
        color_image = color_image.permute(1, 2, 0).cpu().numpy()

    if color_image.shape[2] == 3:
        alpha = np.full((color_image.shape[0], color_image.shape[1], 1), 255, dtype=np.uint8)
        color_image = np.concatenate([color_image, alpha], axis=-1)
    
    seg_idx_image, _ = get_seg_idx_image(seg_image_path)
    if hasattr(seg_idx_image, "cpu"):
        seg_idx_image = seg_idx_image.cpu().numpy().astype(np.int32)

    color_dict = {}
    props = measure.regionprops(seg_idx_image)

    for i in range(1, seg_idx_image.max() + 1):
        coords = props[i - 1].coords
        region_colors = color_image[coords[:,0], coords[:,1], :]
        
        unique_colors, counts = np.unique(region_colors, axis=0, return_counts=True)
        most_common_color = unique_colors[np.argmax(counts)]
        color_dict[str(i)] = most_common_color.tolist()

    with open(save_path, "w") as f:
        json.dump(color_dict, f, indent=2)
