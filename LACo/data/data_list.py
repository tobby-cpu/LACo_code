import os
import random


def get_folder_names(path):
    folder_names = [name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))]
    return folder_names


def get_file_count(path):
    file_names = [name for name in os.listdir(path) if os.path.isfile(os.path.join(path, name))]
    return len(file_names)


def make_train_data_list(data_root):
    data_list = []
    char_names = get_folder_names(data_root)
    for char_name in char_names:
        frame_num = get_file_count(os.path.join(data_root, char_name, "line"))

        for i in range(frame_num):

            value = random.choice([0, 1, 2, 3, 5, 7])
            sign = random.choice([-1, 1])
            src_idx = i + value * sign

            if src_idx >= frame_num:
                src_idx %= frame_num
            elif src_idx < 0:
                src_idx = frame_num + src_idx

            data_list.append([char_name, [src_idx], [i]]) 
    
    return data_list


def make_val_data_list(data_root, colorize_type, clip_interval):

    data_list = []
    char_names = get_folder_names(data_root)
    max_clip = False
    if clip_interval == "max":
        max_clip = True

    for char_name in char_names:
        frame_num = get_file_count(os.path.join(data_root, char_name, "line"))

        if max_clip:
            clip_interval = frame_num
        
        for i in range(frame_num):
            if colorize_type == "keyframe":
                data_list.append([char_name, [0], [i]])
                    
            elif colorize_type == "consecutive_frame":
                if (i+1)%clip_interval != 0:
                    data_list.append([char_name, [i], [i+1]])

    return data_list


def make_single_data_list(data_root, char_name, ref_shot, is_ref):
    
    data_list = []

    if is_ref:
        if ref_shot == "max":
            frame_num = get_file_count(os.path.join(data_root, char_name, "ref", "gt"))
        else:
            frame_num =ref_shot
    else:
        frame_num = get_file_count(os.path.join(data_root, char_name, "line"))

    for i in range(frame_num):
        data_list.append([char_name, i])

    return data_list
