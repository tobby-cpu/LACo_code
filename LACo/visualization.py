import json
import os

import torch
from torchvision.utils import save_image


def colorize_target_image(color_list_pred, image_tgt, seg_image_tgt):

    image_tgt = image_tgt.permute(1,2,0)
    combined_image = torch.zeros_like(image_tgt, device=image_tgt.device) 

    for i, color in enumerate(color_list_pred):
        mask = seg_image_tgt == i+1
        
        mask = mask.unsqueeze(-1).expand(-1, -1, 4).bool()
        combined_image = torch.where(mask, color/255, combined_image)
    
    black_mask = (image_tgt == torch.tensor([0, 0, 0, 1], device=image_tgt.device)).all(dim=-1)
    combined_image[black_mask] = image_tgt[black_mask]

    return combined_image


def save_image_pred(image_pred, char_name, frame_name, save_path):

    if isinstance(frame_name, int):
        frame_name = str(frame_name).zfill(4)

    folder_path = os.path.join(save_path, "images", char_name)
    os.makedirs(folder_path, exist_ok=True)
    file_path  = os.path.join(folder_path, f"{frame_name}.png")

    image_pred = image_pred.permute(2, 0, 1)

    save_image(image_pred, file_path)
    
    return


def save_json_pred(color_list_pred, char_name, frame_name, save_path):
    
    if isinstance(frame_name, int):
        frame_name = str(frame_name).zfill(4)
    
    folder_path = os.path.join(save_path, "json", char_name)
    os.makedirs(folder_path, exist_ok=True)
    json_file_path  = os.path.join(folder_path, f"{frame_name}.json")
    
    color_dict = {str(idx + 1): [int(value) for value in color.tolist()] for idx, color in enumerate(color_list_pred)}
    
    with open(json_file_path, "w") as json_file:
        json.dump(color_dict, json_file)

    return
