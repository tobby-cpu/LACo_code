import json

import torch
import torch.nn.functional as F
from torchvision.io import read_image


def get_image(image_path):
    
    image_tensor = read_image(image_path).float()
    image_tensor /= 255.0
    
    return image_tensor


def get_seg_info_new(seg_image_path, json_colors_path, seg_size, json_vcomp_path=None):
    seg_image = read_image(seg_image_path)

    if not(seg_size == None):
        seg_image = F.interpolate(seg_image.unsqueeze(0), size=seg_size, mode='nearest').squeeze(0)

    if not(json_colors_path == None):
        with open(json_colors_path, 'r') as file:
            color_data = json.load(file)
    
    if not(json_vcomp_path == None):
        with open(json_vcomp_path, 'r') as file:
            vcomp_data = json.load(file)

    C, H, W = seg_image.shape
    seg_image = seg_image.long()

    seg_idx_image = (seg_image[0] << 16) + (seg_image[1] << 8) + seg_image[2]
    seg_list = torch.unique(seg_idx_image[seg_idx_image != 0])
    
    seg_num = len(seg_list)
    seg_colors = torch.empty((seg_num, 4), dtype=torch.float32)
    seg_coordinates = torch.empty((seg_num, 4), dtype=torch.int64) 
    seg_sizes = torch.empty((seg_num), dtype=torch.float32) 
    seg_v_comps = torch.empty((seg_num, 4), dtype=torch.float32)

    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')

    new_seg_image = torch.zeros_like(seg_idx_image, device=seg_idx_image.device) 

    for idx, seg_idx in enumerate(seg_list):
        mask = seg_idx_image == seg_idx

        if not(json_colors_path == None):
            rgba_value = color_data.get(str(seg_idx.item()), [-1, -1, -1, -1])
            seg_colors[idx] = torch.tensor(rgba_value, dtype=torch.float32)
        
        if not(json_vcomp_path == None):
            v_comp_value = vcomp_data.get(str(seg_idx.item()), [1.0, 0.0, 0.0, 0.0])
            seg_v_comps[idx] = torch.tensor(v_comp_value, dtype=torch.float32)

        seg_sizes[idx] = mask.sum()
        
        xs = xx[mask]
        ys = yy[mask]
        x_min = xs.min()
        x_max = xs.max()
        y_min = ys.min()
        y_max = ys.max()
        
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        width = x_max - x_min + 1
        height = y_max - y_min + 1
        mask_coordinate = [center_y, center_x, height, width]
        seg_coordinates[idx] = torch.tensor(mask_coordinate, dtype=torch.int64)

        new_seg_image = torch.where(mask, idx+1, new_seg_image)
  
    return seg_num, seg_sizes, seg_colors, seg_coordinates, new_seg_image, seg_v_comps


def normalize_color(color):

    return color / 255


def normalize_coordinate(coords, seg_size):
    
    H, W = seg_size

    norm_factors = torch.tensor([H, W, H, W], 
                              dtype=torch.float32)
    coordinate_tensor = coords / norm_factors

    return coordinate_tensor
