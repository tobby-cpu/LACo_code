import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from LACo.data import get_file_count, get_folder_names
from LACo.preprocessing import compute_v_comp, convert_to_line_rgba, decode_seg_image


def process_single_image(args):
    line_image_path, seg_image_path, json_save_path = args
    
    if not os.path.exists(line_image_path) or not os.path.exists(seg_image_path):
        return False, f"Missing file: {line_image_path}"
        
    try:
        line_rgba = convert_to_line_rgba(line_image_path)
        label_image = decode_seg_image(seg_image_path)
        v_comp_dict = compute_v_comp(label_image, line_rgba)
        
        with open(json_save_path, 'w') as f:
            json.dump(v_comp_dict, f)
            
        return True, json_save_path
    except Exception as e:
        return False, str(e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute boundary color composition (vcomp_json) for a dataset split.")
    parser.add_argument('--data_root', type=str,
                        default=os.path.join('data', 'PaintBucket_Char_v2', 'test', 'PaintBucket_Char_v2'),
                        help='Dataset split root containing one folder per character.')
    args = parser.parse_args()
    data_root = args.data_root
    char_names = get_folder_names(data_root)
    
    tasks = []
    for char_name in char_names:
        base_dir = os.path.join(data_root, char_name)
        line_dir = os.path.join(base_dir, "line")
        seg_dir = os.path.join(base_dir, "seg")
        json_save_dir = os.path.join(base_dir, "vcomp_json")
        
        os.makedirs(json_save_dir, exist_ok=True)
        
        frame_num = get_file_count(line_dir)
        for idx in range(frame_num):
            idx_str = str(idx).zfill(4)
            tasks.append((
                os.path.join(line_dir, f"{idx_str}.png"),
                os.path.join(seg_dir, f"{idx_str}.png"),
                os.path.join(json_save_dir, f"{idx_str}.json")
            ))
            
    print(f"Found {len(tasks)} images to process.")
    
    max_workers = max(1, os.cpu_count() - 1)
    
    processed_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_image, task): task for task in tasks}
        
        for future in as_completed(futures):
            success, msg = future.result()
            processed_count += 1
            
            if processed_count % 200 == 0 or processed_count == len(tasks):
                print(f"  Progress: [{processed_count}/{len(tasks)}]")
                
            if not success:
                print(f"\n[Error] {msg}")

    print("-" * 40)
    print("Done.")
