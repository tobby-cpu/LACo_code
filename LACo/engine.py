import os
import time

import torch
from torch.utils.data import DataLoader

from .data import DiftSingleDataset, get_file_count, get_folder_names, make_single_data_list, single_pad_collate_fn
from .metrics import calculate_metrics, calculate_metrics_multi_ref
from .utils import move_data_to_device


def validate(model, config, criterion, val_dataloader, device, save_images, save_json, save_path):

    model.eval()

    total_loss = 0.0
    total_seg_acc = 0.0
    total_pix_acc = 0.0
    total_seg_acc_thres = 0.0
    total_pix_fg_acc = 0.0
    total_pix_bg_miou = 0.0
    total_seg_bg_miou = 0.0
    total_inference_time = 0.0
    metrics_data_num = 0
    num_val_batches = len(val_dataloader)

    ensemble_size = config['dift']['ensemble_size']
    image_size = config['dift']['image_size']
    category = config['dift']['prompt']
    
    with torch.no_grad():
        for i, data in enumerate(val_dataloader):
            data = move_data_to_device(data, device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.time()

            with torch.autocast('cuda', dtype=torch.bfloat16):
                seg_sim_map, fused_seg_sim_map = model(image_size, data, category, ensemble_size)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            inference_time = time.time() - start_time
            total_inference_time += inference_time
            seg_sim_map = seg_sim_map.float()
            fused_seg_sim_map = fused_seg_sim_map.float()
            loss, _, _ = criterion(data, seg_sim_map, fused_seg_sim_map)
            loss = loss.item()
           
            metrics  = calculate_metrics(seg_sim_map, data, save_images, save_json, save_path)
            total_loss += loss * metrics["metrics_data_num"]
            total_seg_acc += metrics["total_seg_acc"]
            total_pix_acc += metrics["total_pix_acc"]
            total_seg_acc_thres += metrics["total_seg_acc_thres"]
            total_pix_fg_acc += metrics["total_pix_fg_acc"]
            total_pix_bg_miou += metrics["total_pix_bg_miou"]
            total_seg_bg_miou += metrics["total_seg_bg_miou"]
            metrics_data_num += metrics["metrics_data_num"]

            print(f"  Batch {i+1}/{num_val_batches} - Current Loss: {loss:.4f}", end='\r')

    loss = total_loss / metrics_data_num
    seg_acc = total_seg_acc / metrics_data_num
    seg_acc_thres = total_seg_acc_thres / metrics_data_num
    pix_acc = total_pix_acc / metrics_data_num
    pix_fg_acc = total_pix_fg_acc / metrics_data_num
    pix_bg_miou = total_pix_bg_miou / metrics_data_num
    seg_bg_miou = total_seg_bg_miou / metrics_data_num
    avg_inference_time = total_inference_time / num_val_batches
    
    val_results = {
        "loss": loss,  
        "seg_acc": seg_acc,
        "seg_acc_thres": seg_acc_thres,
        "pix_acc": pix_acc,
        "pix_fg_acc": pix_fg_acc,
        "pix_bg_miou": pix_bg_miou,
        "seg_bg_miou": seg_bg_miou,
        "avg_inference_time": avg_inference_time
    }

    return val_results


def validate_multi_ref(model, config, device, save_images, save_json, save_path):
    model.eval()

    total_loss = 0.0
    total_seg_acc = 0.0
    total_pix_acc = 0.0
    total_seg_acc_thres = 0.0
    total_pix_fg_acc = 0.0
    total_pix_bg_miou = 0.0
    total_seg_bg_miou = 0.0
    total_inference_time = 0.0

    metrics_data_num = 0

    ref_shot = config['ref_shot']
    val_data_root = config['datasets']['val']['root']
    val_batch_size = config['val']['batch_size']
    val_num_workers = config['datasets']['val']['num_worker']
    image_size = config['dift']['image_size']
    ensemble_size = config['dift']['ensemble_size'] 
    prompt = config['dift']['prompt'] 
    char_names = get_folder_names(val_data_root)

    val_data_num = 0
    for char_name in char_names:
        val_data_num += get_file_count(os.path.join(val_data_root, char_name, "gt"))

    sample_idx = 0
    with torch.no_grad():
        for char_name in char_names:
            ref_data_list = make_single_data_list(val_data_root, char_name, ref_shot, is_ref=True)
            ref_dataset = DiftSingleDataset(ref_data_list, val_data_root, is_ref=True, mode = "val_kf")
            ref_dataloader = DataLoader(ref_dataset, batch_size=val_batch_size, shuffle=False, num_workers=val_num_workers, collate_fn=single_pad_collate_fn)


            all_seg_feats_ref = torch.empty(0, device=device)
            all_seg_colors_ref = torch.empty(0, device=device)

            for i, ref_data in enumerate(ref_dataloader):
                ref_data = move_data_to_device(ref_data, device)
                seg_colors_ref = ref_data['seg_colors']
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    seg_feats_ref = model._process_single(image_size, ref_data['line_image'],
                                                           ref_data['seg_image'], ref_data["seg_num"],
                                                           ref_data["seg_v_comps"], prompt, ensemble_size)

                for b in range(len(seg_feats_ref)):
                    all_seg_feats_ref = torch.cat((all_seg_feats_ref, seg_feats_ref[b]), dim = 0)
                    all_seg_colors_ref = torch.cat((all_seg_colors_ref, seg_colors_ref[b]), dim = 0)
                        
                del ref_data, seg_colors_ref, seg_feats_ref
                torch.cuda.empty_cache()

            val_data_list = make_single_data_list(val_data_root, char_name, ref_shot, is_ref=False)
            val_dataset = DiftSingleDataset(val_data_list, val_data_root, is_ref=False, mode = "val_kf")
            val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, num_workers=val_num_workers, collate_fn=single_pad_collate_fn)

            all_seg_feats_ref = all_seg_feats_ref.unsqueeze(0)
            all_seg_feats_ref = all_seg_feats_ref.repeat(val_batch_size, 1, 1)

            for i, data in enumerate(val_dataloader):
                data = move_data_to_device(data, device)

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                start_time = time.time()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    seg_feats_tgt = model._process_single(image_size, data['line_image'],
                                                           data['seg_image'], data["seg_num"],
                                                           data["seg_v_comps"], prompt, ensemble_size)
                    
                seg_sim_map = model.get_seg_cos_sim(all_seg_feats_ref.unsqueeze(1), seg_feats_tgt.unsqueeze(1))
                seg_sim_map = seg_sim_map.squeeze(1)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                inference_time = time.time() - start_time
                total_inference_time += inference_time

                metrics  = calculate_metrics_multi_ref(data, seg_sim_map, all_seg_colors_ref, save_images, save_json, save_path)

                total_seg_acc += metrics["total_seg_acc"]
                total_pix_acc += metrics["total_pix_acc"]
                total_seg_acc_thres += metrics["total_seg_acc_thres"]
                total_pix_fg_acc += metrics["total_pix_fg_acc"]
                total_pix_bg_miou += metrics["total_pix_bg_miou"]
                total_seg_bg_miou += metrics["total_seg_bg_miou"]
                metrics_data_num += metrics["metrics_data_num"]

                sample_idx += 1
                print(f"  Sample {sample_idx}/{val_data_num}", end='\r')

                del data, seg_feats_tgt, seg_sim_map
                
            del all_seg_feats_ref, all_seg_colors_ref
            torch.cuda.empty_cache()

    loss = total_loss / metrics_data_num
    seg_acc = total_seg_acc / metrics_data_num
    seg_acc_thres = total_seg_acc_thres / metrics_data_num
    pix_acc = total_pix_acc / metrics_data_num
    pix_fg_acc = total_pix_fg_acc / metrics_data_num
    pix_bg_miou = total_pix_bg_miou / metrics_data_num
    seg_bg_miou = total_seg_bg_miou / metrics_data_num
    avg_inference_time = total_inference_time / len(val_dataloader) if len(val_dataloader) > 0 else 0.0

    val_results = {
        "loss": loss,
        "seg_acc": seg_acc,
        "seg_acc_thres": seg_acc_thres,
        "pix_acc": pix_acc,
        "pix_fg_acc": pix_fg_acc,
        "pix_bg_miou": pix_bg_miou,
        "seg_bg_miou": seg_bg_miou,
        "avg_inference_time": avg_inference_time
    }

    return val_results


def validate_interval_frame(model, config, device, save_images, save_json, save_path):
    model.eval()

    total_seg_acc = 0.0
    total_pix_acc = 0.0
    total_seg_acc_thres = 0.0
    total_pix_fg_acc = 0.0
    total_pix_bg_miou = 0.0
    total_seg_bg_miou = 0.0
    total_inference_time = 0.0
    metrics_data_num = 0

    interval = config['val']['interval']
    val_data_root = config['datasets']['val']['root']
    val_batch_size = config['val']['batch_size']
    val_num_workers = config['datasets']['val']['num_worker']
    image_size = config['dift']['image_size']
    ensemble_size = config['dift']['ensemble_size']
    prompt = config['dift']['prompt']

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

    sample_idx = 0

    with torch.no_grad():
        for char_name in char_names:
            frame_num = get_file_count(os.path.join(val_data_root, char_name, "gt"))
            if frame_num < 3:
                continue

            ref_indices = list(range(0, frame_num, interval))
            if ref_indices[-1] != frame_num - 1:
                ref_indices.append(frame_num - 1)
            ref_indices = sorted(set(ref_indices))

            windows = [(ref_indices[w], ref_indices[w + 1]) for w in range(len(ref_indices) - 1)
                       if ref_indices[w + 1] - ref_indices[w] > 1]
            if not windows:
                continue

            key_indices = sorted({k for win in windows for k in win})
            key_neighbors = {k: set() for k in key_indices}
            for a, b in windows:
                key_neighbors[a].add(b)
                key_neighbors[b].add(a)

            key_data_list = [[char_name, idx] for idx in key_indices]
            key_dataset = DiftSingleDataset(key_data_list, val_data_root, is_ref=False, mode="val_kf")
            key_dataloader = DataLoader(key_dataset, batch_size=1, shuffle=False,
                                        num_workers=val_num_workers, collate_fn=single_pad_collate_fn)
            key_iter = zip(key_indices, key_dataloader)
            key_pending, key_seg_num, key_feats, key_colors = {}, {}, {}, {}

            def _fetch_key(k):
                while k not in key_seg_num:
                    idx, kd = next(key_iter)
                    key_pending[idx] = kd
                    key_seg_num[idx] = int(kd['seg_num'][0].item())

            def _pad_rows(x, L):
                if x.shape[1] >= L:
                    return x
                pad = x.new_full((x.shape[0], L - x.shape[1]) + tuple(x.shape[2:]), -1.0)
                return torch.cat((x, pad), dim=1)

            def _compute_key(k):
                if k in key_feats:
                    return
                _fetch_key(k)
                for j in key_neighbors[k]:
                    _fetch_key(j)
                L = max([key_seg_num[k]] + [key_seg_num[j] for j in key_neighbors[k]])
                kd = move_data_to_device(key_pending.pop(k), device)
                seg_num_pad = torch.full_like(kd['seg_num'], L)
                seg_v_comps_pad = _pad_rows(kd['seg_v_comps'], L)
                seg_feats_ref = model._process_single(image_size, kd['line_image'],
                                                      kd['seg_image'], seg_num_pad,
                                                      seg_v_comps_pad, prompt, ensemble_size)
                key_feats[k] = seg_feats_ref[0]
                key_colors[k] = _pad_rows(kd['seg_colors'], L)[0]
                del kd, seg_feats_ref

            for ref_start, ref_end in windows:
                tgt_indices = list(range(ref_start + 1, ref_end))

                _compute_key(ref_start)
                _compute_key(ref_end)
                L = max(key_seg_num[ref_start], key_seg_num[ref_end])
                all_seg_feats_ref = torch.cat((torch.empty(0, device=device),
                                               key_feats[ref_start][:L], key_feats[ref_end][:L]), dim=0)
                all_seg_colors_ref = torch.cat((torch.empty(0, device=device),
                                                key_colors[ref_start][:L], key_colors[ref_end][:L]), dim=0)
                del key_feats[ref_start], key_colors[ref_start]
                torch.cuda.empty_cache()

                tgt_data_list = [[char_name, idx] for idx in tgt_indices]
                tgt_dataset = DiftSingleDataset(tgt_data_list, val_data_root, is_ref=False, mode="val_kf")
                tgt_dataloader = DataLoader(tgt_dataset, batch_size=val_batch_size, shuffle=False,
                                             num_workers=val_num_workers, collate_fn=single_pad_collate_fn)

                all_seg_feats_ref = all_seg_feats_ref.unsqueeze(0)
                all_seg_feats_ref = all_seg_feats_ref.repeat(val_batch_size, 1, 1)

                for i, data in enumerate(tgt_dataloader):
                    data = move_data_to_device(data, device)

                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    start_time = time.time()
                    
                    seg_feats_tgt = model._process_single(image_size, data['line_image'],
                                                           data['seg_image'], data["seg_num"],
                                                           data["seg_v_comps"], prompt, ensemble_size)

                    seg_sim_map = model.get_seg_cos_sim(all_seg_feats_ref.unsqueeze(1), seg_feats_tgt.unsqueeze(1))
                    seg_sim_map = seg_sim_map.squeeze(1)

                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    inference_time = time.time() - start_time
                    total_inference_time += inference_time
                    
                    metrics = calculate_metrics_multi_ref(data, seg_sim_map, all_seg_colors_ref,
                                                           save_images, save_json, save_path)

                    total_seg_acc += metrics["total_seg_acc"]
                    total_pix_acc += metrics["total_pix_acc"]
                    total_seg_acc_thres += metrics["total_seg_acc_thres"]
                    total_pix_fg_acc += metrics["total_pix_fg_acc"]
                    total_pix_bg_miou += metrics["total_pix_bg_miou"]
                    total_seg_bg_miou += metrics["total_seg_bg_miou"]
                    metrics_data_num += metrics["metrics_data_num"]

                    sample_idx += 1
                    print(f"  Sample {sample_idx}/{val_data_num}", end='\r')

                    del data, seg_feats_tgt, seg_sim_map

                del all_seg_feats_ref, all_seg_colors_ref
                torch.cuda.empty_cache()

            del key_iter, key_dataloader, key_dataset, key_pending, key_feats, key_colors

    seg_acc = total_seg_acc / metrics_data_num if metrics_data_num > 0 else 0.0
    seg_acc_thres = total_seg_acc_thres / metrics_data_num if metrics_data_num > 0 else 0.0
    pix_acc = total_pix_acc / metrics_data_num if metrics_data_num > 0 else 0.0
    pix_fg_acc = total_pix_fg_acc / metrics_data_num if metrics_data_num > 0 else 0.0
    pix_bg_miou = total_pix_bg_miou / metrics_data_num if metrics_data_num > 0 else 0.0
    seg_bg_miou = total_seg_bg_miou / metrics_data_num if metrics_data_num > 0 else 0.0
    avg_inference_time = total_inference_time / sample_idx if sample_idx > 0 else 0.0
    
    val_results = {
        "seg_acc": seg_acc,
        "seg_acc_thres": seg_acc_thres,
        "pix_acc": pix_acc,
        "pix_fg_acc": pix_fg_acc,
        "pix_bg_miou": pix_bg_miou,
        "seg_bg_miou": seg_bg_miou,
        "avg_inference_time": avg_inference_time
    }

    return val_results
