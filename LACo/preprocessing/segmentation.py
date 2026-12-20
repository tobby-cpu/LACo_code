import json

import numpy as np
from PIL import Image
from skimage import measure
from skimage.morphology import binary_dilation, footprint_rectangle


def compute_v_comp(base_label_image, line_rgba):
    line_mask = line_rgba[:, :, 3] > 0
    r, g, b = line_rgba[:, :, 0], line_rgba[:, :, 1], line_rgba[:, :, 2]
    
    is_black = line_mask & (r == 0) & (g == 0) & (b == 0)
    is_red   = line_mask & (r == 255) & (g == 0) & (b == 0)
    is_green = line_mask & (r == 0) & (g == 255) & (b == 0)
    is_blue  = line_mask & (r == 0) & (g == 0) & (b == 255)
    
    footprint = footprint_rectangle((3, 3))
    dilated_black = binary_dilation(is_black, footprint)
    dilated_red   = binary_dilation(is_red, footprint)
    dilated_green = binary_dilation(is_green, footprint)
    dilated_blue  = binary_dilation(is_blue, footprint)
    
    labels_black = base_label_image[dilated_black]
    labels_red   = base_label_image[dilated_red]
    labels_green = base_label_image[dilated_green]
    labels_blue  = base_label_image[dilated_blue]
    
    max_label = base_label_image.max()
    count_black = np.bincount(labels_black, minlength=max_label + 1)
    count_red   = np.bincount(labels_red, minlength=max_label + 1)
    count_green = np.bincount(labels_green, minlength=max_label + 1)
    count_blue  = np.bincount(labels_blue, minlength=max_label + 1)
    
    unique_labels = np.unique(base_label_image)
    unique_labels = unique_labels[unique_labels != 0]
    
    v_comp_dict = {}
    
    for lbl in unique_labels:
        b_black = count_black[lbl]
        b_red   = count_red[lbl]
        b_green = count_green[lbl]
        b_blue  = count_blue[lbl]
        
        total = b_black + b_red + b_green + b_blue
        
        if total > 0:
            v_comp_dict[str(lbl)] = [
                float(b_black / total), float(b_red / total), 
                float(b_green / total), float(b_blue / total)
            ]
        else:
            v_comp_dict[str(lbl)] = [1.0, 0.0, 0.0, 0.0] 
            
    return v_comp_dict


def convert_to_line_rgba(image_path):
    image = Image.open(image_path)
    image_np = np.array(image)

    h, w = image_np.shape[:2]
    line_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    
    if image.mode == "RGBA":
        line_rgba[:, :, :3] = image_np[:, :, :3]
        line_rgba[:, :, 3] = np.where(image_np[:, :, 3] > 0, 255, 0)
    
    elif image.mode == "RGB":
        line_rgba[:, :, :3] = image_np
        mask = np.any(image_np[:, :, :3] < 255, axis=2)
        line_rgba[:, :, 3] = np.where(mask, 255, 0)

    return line_rgba


def extract_color_line(line_rgba):
    mask = (line_rgba[:, :, 3] > 0) & (~np.all(line_rgba[:, :, :3] == [0, 0, 0], axis=2))

    filtered_image = np.ones_like(line_rgba, dtype=np.uint8) * 255
    filtered_image[:, :, 3] = 0

    filtered_image[mask] = line_rgba[mask]
    filtered_image[mask, 3] = 255

    label_image = np.zeros(filtered_image.shape[:2], dtype=np.int32)
    current_label = 1

    mask_alpha = filtered_image[:, :, 3] > 0
    colored_pixels = filtered_image[mask_alpha][:, :3]

    unique_colors = np.unique(colored_pixels, axis=0)

    for color in unique_colors:
        color_mask = np.all(filtered_image[:, :, :3] == color, axis=-1) & mask_alpha
        labeled = measure.label(color_mask, connectivity=2)
        labeled_nonzero = labeled > 0
        label_image[labeled_nonzero] = labeled[labeled_nonzero] + current_label - 1

        current_label += labeled.max()

    return label_image


def label_closed_regions(line_rgba):
    line_mask = line_rgba[:, :, 3] > 0

    region_mask = ~line_mask
    label_image = measure.label(region_mask, connectivity=1) 

    return label_image


def merge_color_line_to_region(label_image, color_line_label_image):
    updated_label_image = label_image.copy()
    current_max_label = updated_label_image.max()

    color_labels = np.unique(color_line_label_image)
    color_labels = color_labels[color_labels != 0]

    for lbl in color_labels:
        line_mask = color_line_label_image == lbl
        dilated_mask = binary_dilation(line_mask, footprint_rectangle((3, 3)))

        surrounding_labels = updated_label_image[dilated_mask]
        surrounding_labels = surrounding_labels[surrounding_labels != 0]

        if len(surrounding_labels) > 0:
            target_label = np.bincount(surrounding_labels).argmax()
        else:
            current_max_label += 1
            target_label = current_max_label

        updated_label_image[line_mask] = target_label

    return updated_label_image


def save_seg_label(label_image, save_path):
    if save_path is None:
        return

    h, w = label_image.shape
    output_img = np.zeros((h, w, 3), dtype=np.uint8)

    label_uint = label_image.astype(np.int32)
    output_img[:, :, 0] = (label_uint >> 16) & 255
    output_img[:, :, 1] = (label_uint >> 8) & 255
    output_img[:, :, 2] = label_uint & 255

    Image.fromarray(output_img).save(save_path)


def extract_segments(line_image_path, save_path, vcomp_save_path=None):
    line_rgba = convert_to_line_rgba(line_image_path)
    color_line_label_image = extract_color_line(line_rgba)
    label_image_base = label_closed_regions(line_rgba)
    if vcomp_save_path is not None:
        v_comp_dict = compute_v_comp(label_image_base, line_rgba)
        with open(vcomp_save_path, 'w') as f:
            json.dump(v_comp_dict, f)
    label_image = merge_color_line_to_region(label_image_base, color_line_label_image)
    save_seg_label(label_image, save_path)
    return


def decode_seg_image(seg_image_path):
    img = Image.open(seg_image_path).convert('RGB')
    img_np = np.array(img, dtype=np.int32)
    label_image = (img_np[:, :, 0] << 16) + (img_np[:, :, 1] << 8) + img_np[:, :, 2]
    return label_image
