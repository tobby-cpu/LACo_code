import torch
import torch.nn.functional as F


def segment_pooling(feats_maps, seg_images, seg_num, pool_size):
    B, S, C, H_feat, W_feat = feats_maps.shape
    _, _, H_seg, W_seg = seg_images.shape
    L = int(seg_num.max().item())

    H, W = pool_size

    pooled_seg_feats = torch.zeros((B, S, L, C), device=feats_maps.device)
    pool_k_h = max(1, H_seg // H)
    pool_k_w = max(1, W_seg // W)
    H_out = H_seg // pool_k_h
    W_out = W_seg // pool_k_w
    
    skip_upscale = (H_feat == H_out) and (W_feat == W_out)

    for s in range(S):
        seg_image = seg_images[:, s]
        feats_map = feats_maps[:, s]
        max_seg_num = int(seg_num[:, s].max().item())

        masks = torch.stack([(seg_image == (i + 1)) for i in range(max_seg_num)])
        masks = masks.permute(1, 0, 2, 3).reshape(B * max_seg_num, 1, H_seg, W_seg).float()

        masks_pooled = F.max_pool2d(masks, kernel_size=(pool_k_h, pool_k_w))
        masks_pooled = masks_pooled.view(B, max_seg_num, H_out, W_out).bool()

        if not skip_upscale:
            feats_map = F.interpolate(
                feats_map, size=(H_out, W_out), mode='bilinear', align_corners=False
            )

        feats_flat = feats_map.view(B, C, -1)
        masks_flat = masks_pooled.view(B, max_seg_num, -1).float()

        mask_sum = masks_flat.sum(dim=2, keepdim=True).clamp(min=1e-6)

        pooled = torch.matmul(masks_flat, feats_flat.transpose(1, 2)) / mask_sum
        pooled_seg_feats[:, s, :max_seg_num] = pooled

    return pooled_seg_feats
