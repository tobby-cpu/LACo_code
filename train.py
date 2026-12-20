import argparse
import datetime
import os
import time

import torch
import torch.optim as optim
import yaml
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from LACo.data import DiftDataset, make_train_data_list, make_val_data_list, pad_collate_fn
from LACo.engine import validate
from LACo.losses import CombinedLoss
from LACo.models import FusedDINOSDModel
from LACo.utils import (
    find_latest_checkpoint,
    format_time,
    load_config,
    move_data_to_device,
    set_global_seed,
    setup_logger,
)


def main(args):
    config = load_config(args.config)

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    colorize_type = config['colorize_type']

    train_data_root = config['datasets']['train']['root']
    val_data_root = config['datasets']['val']['root']
    num_workers_train = config['datasets']['train']['num_worker']
    num_workers_val = config['datasets']['val']['num_worker']
    clip_interval = config['datasets']['clip_interval']

    num_epochs = config['train']['num_epochs']
    train_batch_size = config['train']['batch_size']
    learning_rate = float(config['train']['scheduler']['learning_rate'])
    model_save_path = config['train']['model_save_path']
    os.makedirs(model_save_path, exist_ok=True)

    val_batch_size = config['val']['batch_size']
    save_images = config['val']['save_images']
    save_json = config['val']['save_json']
    save_path = config['val']['save_path']
    
    loss_scale_ce = config['losses']['loss_scale_ce']
    loss_scale_mae = config['losses']['loss_scale_mae']

    image_size = config['dift']['image_size']
    prompt = config['dift']['prompt']
    ensemble_size = config['dift']['ensemble_size'] 

    if colorize_type == "keyframe":
        save_path = os.path.join(save_path, "train", f"{colorize_type}_1")
    elif colorize_type == "consecutive_frame":
        save_path = os.path.join(save_path, "train", colorize_type)
    os.makedirs(save_path, exist_ok=True)

    seed_num = config['manual_seed']
    torch.manual_seed(seed_num)
    torch.cuda.manual_seed(seed_num)

    logger = setup_logger(save_path, current_time, log_name="train")
    logger.info("Training Stable Diffusion-based Colorization Network")
    logger.info("\n===== Config =====\n" + yaml.dump(config, default_flow_style=False, sort_keys=False))

    device = torch.device("cuda" if torch.cuda.is_available() and config['num_gpu'] > 0 else "cpu")
    logger.info(f"Using device: {device}")

    model = FusedDINOSDModel(config['network']).to(device)
    logger.info("\n===== Model Architecture =====\n" + str(model))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"===== Model Parameters =====")
    logger.info(f"Total Parameters: {total_params:,} ({total_params / 1e6:.2f} M)")
    logger.info(f"Trainable Parameters: {trainable_params:,} ({trainable_params / 1e6:.2f} M)")

    val_data_list = make_val_data_list(val_data_root, colorize_type, clip_interval)
    if colorize_type == "keyframe":
        val_dataset = DiftDataset(val_data_list, val_data_root, mode = "val_kf")
    elif colorize_type == "consecutive_frame":
        val_dataset = DiftDataset(val_data_list, val_data_root, mode = "val_cf")
    val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, num_workers=num_workers_val, collate_fn=pad_collate_fn)

    criterion = CombinedLoss(loss_scale_ce=loss_scale_ce, loss_scale_mae=loss_scale_mae).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    logger.info("Loss function and Optimizer initialized.")

    latest_ckpt = find_latest_checkpoint(model_save_path)
    start_epoch = 0
    losses = []

    if latest_ckpt is not None:
        logger.info(f"Loading checkpoint {latest_ckpt}")
        checkpoint = torch.load(latest_ckpt, map_location=device)
        model_state = model.state_dict()
        filtered_state = checkpoint['model_state_dict']
        model_state.update(filtered_state)
        model.load_state_dict(model_state)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        losses = checkpoint['losses']
        start_epoch = checkpoint['epoch']

    total_training_start_time = time.time()
    logger.info("--- Start Training ---")

    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0

        train_data_list = make_train_data_list(train_data_root)
        train_dataset = DiftDataset(train_data_list, train_data_root, seg_size = config['datasets']['train']['seg_size'],  mode = "train")
        train_dataloader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=config['datasets']['train']['use_shuffle'], num_workers=num_workers_train, collate_fn=pad_collate_fn)

        num_train_batches = len(train_dataloader)
        logger.info(f"--- Epoch {epoch + 1}/{num_epochs} ---")
        logger.info(f"  Training on {len(train_dataset)} samples ({num_train_batches} batches) with batch size {train_batch_size}.")
        accumulation_steps = 1
        accumulated_loss_for_display = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}", unit="batch", leave=False)

        for i, data in enumerate(pbar):
            data = move_data_to_device(data, device)

            with autocast('cuda', dtype=torch.bfloat16):
                seg_sim_map, raw_seg_sim_map = model(image_size, data, prompt, ensemble_size) 
                seg_sim_map = seg_sim_map.float()
                raw_seg_sim_map = raw_seg_sim_map.float()
                
                loss, _, _ = criterion(data, seg_sim_map, raw_seg_sim_map)
                scaled_loss = loss / accumulation_steps

            scaled_loss.backward()
            accumulated_loss_for_display += loss.item()
            running_loss += loss.item()

            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_dataloader):

                optimizer.step()
                optimizer.zero_grad()
                step_avg_loss = accumulated_loss_for_display / accumulation_steps
                pbar.set_postfix({"Step Loss": f"{step_avg_loss:.4f}"})
                accumulated_loss_for_display = 0.0

            del data, seg_sim_map, loss, scaled_loss
            torch.cuda.empty_cache() 

        pbar.close()

        if device.type == 'cuda':
            allocated_memory = torch.cuda.memory_allocated(device) / (1024 ** 3)
            peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            logger.info(f"  GPU Memory Usage: Allocated = {allocated_memory:.2f} GB | Peak = {peak_memory:.2f} GB")
            torch.cuda.reset_peak_memory_stats(device) 

        average_loss = running_loss / len(train_dataloader)
        losses.append(average_loss)
        logger.info(f"  Epoch {epoch + 1} Training Average Loss: {average_loss:.4f}")

        del average_loss, running_loss
        torch.cuda.empty_cache() 

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        total_elapsed_time = epoch_end_time - total_training_start_time
        avg_epoch_duration = total_elapsed_time / (epoch + 1)
        estimated_remaining_time_seconds = avg_epoch_duration * (num_epochs - (epoch + 1))

        logger.info(f"  Epoch Duration: {format_time(epoch_duration)} | "
                    f"Total Elapsed: {format_time(total_elapsed_time)} | "
                    f"Estimated Remaining: {format_time(estimated_remaining_time_seconds)}")

        if (epoch + 1) % 1 == 0:
            model.eval()
            with torch.no_grad():
                logger.info(f"  Validating on {len(val_dataloader)} samples ({len(val_dataloader)} batches) with batch size {val_batch_size}.")
                val_results = validate(model, config, criterion, val_dataloader, device, save_images, save_json, save_path)
    
            logger.info(
                        f"Validation Results (Epoch {epoch + 1}):\n"
                        f"  Val Average Loss: {val_results['loss']:.4f}\n"
                        f"  Val Segment Accuracy: {val_results['seg_acc']:.4f} (Threshold: {val_results['seg_acc_thres']:.4f})\n"
                        f"  Val Pixel Accuracy: {val_results['pix_acc']:.4f}"
                        )

            del val_results
            torch.cuda.empty_cache()
            full_state_dict = model.state_dict()
            filtered_state_dict = {
                k: v for k, v in full_state_dict.items() 
                if not (k.startswith('sd_model.featurizer.') or k.startswith('dino_model.dino.'))
            }
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': filtered_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'losses': losses
            }
            
            model_save_filepath = f'{model_save_path}/model_epoch_{epoch+1}.pt'
            torch.save(checkpoint, model_save_filepath)
            logger.info(f"  Model checkpoint saved to {model_save_filepath}")

    total_finish_time = time.time()
    logger.info(f"\n--- Training complete! ---"
                f"\nTotal training time: {format_time(total_finish_time - total_training_start_time)}")

    final_full_state_dict = model.state_dict()
    final_filtered_state_dict = {
        k: v for k, v in final_full_state_dict.items() 
        if not (k.startswith('sd_model.featurizer.') or k.startswith('dino_model.dino.'))
    }
    final_model_path = os.path.join(model_save_path, f"fused_{current_time}.pth")
    torch.save(final_filtered_state_dict, final_model_path) 

    logger.info(f"Final model saved to {final_model_path}")


if __name__ == "__main__":
    set_global_seed(42)
    parser = argparse.ArgumentParser(description="Train the fused model.")
    parser.add_argument('--config', type=str,
                        default='configs/train.yaml',
                        help='Path to the YAML configuration file.')
    args = parser.parse_args()

    main(args)
