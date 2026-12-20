import argparse
import datetime
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader

from LACo.data import DiftDataset, get_file_count, get_folder_names, make_val_data_list, pad_collate_fn
from LACo.engine import validate, validate_interval_frame, validate_multi_ref
from LACo.losses import CombinedLoss
from LACo.models import FusedDINOSDModel
from LACo.utils import format_time, load_config, set_global_seed, setup_logger


def main(args): 
    config = load_config(args.config)
    model_path = args.model

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

  
    colorize_type = config['colorize_type']
    ref_shot = config['ref_shot']

    val_data_root = config['datasets']['val']['root']
    num_workers_val = config['datasets']['val']['num_worker']
    clip_interval = config['datasets']['clip_interval']

    val_batch_size = config['val']['batch_size']
    save_images = config['val']['save_images']
    save_json = config['val']['save_json']
    save_path = config['val']['save_path']

    category = config['dift']['prompt']
    interval = config['val']['interval']
    if colorize_type == "keyframe":
        save_path = os.path.join(save_path, "val", f"{colorize_type}_{ref_shot}")
    elif colorize_type == "consecutive_frame":
        save_path = os.path.join(save_path, "val", colorize_type)
    elif colorize_type == "interval_frame":
        save_path = os.path.join(save_path, "val", colorize_type)
    os.makedirs(save_path, exist_ok=True)
    
    seed_num = config['manual_seed']
    torch.manual_seed(seed_num)
    torch.cuda.manual_seed(seed_num)
    
    logger = setup_logger(save_path, current_time, log_name="dift_test")
    logger.info(f"Testing Dift with category {category}.")
    logger.info("\n===== Config =====\n" + yaml.dump(config, default_flow_style=False, sort_keys=False))

    device = torch.device("cuda" if torch.cuda.is_available() and config['num_gpu'] > 0 else "cpu")
    logger.info(f"Using device: {device}")

    model = FusedDINOSDModel(config['network']).to(device)
    criterion = CombinedLoss().to(device)
    logger.info("\n===== Model Architecture =====\n" + str(model))

    if model_path is not None:
        logger.info(f"Loading checkpoint {os.path.basename(model_path)}")
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=False)

    model.eval()


    
    logger.info(f"Loss function initialized.")

    total_training_start_time = time.time()
    logger.info("--- Start Testing ---")

    if colorize_type == "keyframe":
        char_names = get_folder_names(val_data_root)
        val_data_num = 0
        for char_name in char_names:
            val_data_num += get_file_count(os.path.join(val_data_root, char_name, "gt"))
        logger.info(f"  Evaluating on {val_data_num} samples.")
        val_results = validate_multi_ref(model, config, device, save_images, save_json, save_path)

    elif colorize_type == "interval_frame":
        char_names = get_folder_names(val_data_root)
        val_data_num = 0
        for char_name in char_names:
            frame_num = get_file_count(os.path.join(val_data_root, char_name, "gt"))
            if frame_num >= 3:
                ref_indices = list(range(0, frame_num, interval))
                if ref_indices[-1] != frame_num - 1:
                    ref_indices.append(frame_num - 1)
                ref_indices = sorted(set(ref_indices))
                for w in range(len(ref_indices) - 1):
                    val_data_num += ref_indices[w + 1] - ref_indices[w] - 1
        logger.info(f"  Evaluating on {val_data_num} samples (interval={interval}, sliding window: each pair of consecutive ref frames colorizes frames in between).")
        val_results = validate_interval_frame(model, config, device, save_images, save_json, save_path)

    else:
        val_data_list = make_val_data_list(val_data_root, colorize_type, clip_interval)
        val_dataset = DiftDataset(val_data_list, val_data_root, mode = "val_cf")
        val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, num_workers=num_workers_val, collate_fn=pad_collate_fn)
        logger.info(f"  Evaluating on {len(val_dataset)} samples.")
        val_results = validate(model, config, criterion, val_dataloader, device, save_images, save_json, save_path)

    peak_memory = 0.0
    if device.type == 'cuda':
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)  
        logger.info(f" Peak = {peak_memory:.2f} GB")
        
    if colorize_type == "keyframe":
        logger.info(f"\n  Evaluation Results for KerFrame Colorization with Ref shot {ref_shot}:")
    elif colorize_type == "consecutive_frame":
        logger.info(f"\n  Evaluation Results for Consecutive Frame Colorization:")
    elif colorize_type == "interval_frame":
        logger.info(f"\n  Evaluation Results for Interval Frame Colorization:")

    eval_summary = (
        f"\n  Segment Accuracy: {val_results['seg_acc']:.4f} (Threshold: {val_results['seg_acc_thres']:.4f})\n"
        f"  Pixel Accuracy: {val_results['pix_acc']:.4f} (Foreground: {val_results['pix_fg_acc']:.4f})\n"
        f"  Pixel Background MIoU: {val_results['pix_bg_miou']:.4f}\n"
        f"----------------------------------------------------\n"
        f"  Avg Inference Time: {val_results['avg_inference_time']*1000:.2f} ms/batch\n"
        f"  Peak GPU Memory: {peak_memory:.2f} GB"
    )
    logger.info(eval_summary)

    del val_results
    torch.cuda.empty_cache()

    print("\n--- Test complete! ---")
    total_finish_time = time.time()
    print(f"\nTotal time: {format_time(total_finish_time - total_training_start_time)}")


if __name__ == "__main__":
    set_global_seed(42)

    parser = argparse.ArgumentParser(description="Test the fused model.")
    parser.add_argument('--config', type=str,
                        default='configs/test.yaml',
                        help='Path to the YAML configuration file.')
    parser.add_argument('--model', type=str,
                        default='checkpoints/LACo.pt',
                        help='Path to the fused model weights.')
    args = parser.parse_args()

    main(args)
