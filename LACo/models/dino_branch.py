import torch
import torch.nn as nn
import torch.nn.functional as F

from .aggregation import ConvMLP
from .segment_pooling import segment_pooling


class DINOModel(nn.Module):
    def __init__(self, config):
        super(DINOModel, self).__init__()

        model_type = config["dino_model_type"]

        try:
            print(f"Loading DINOv2 model '{model_type}' from PyTorch Hub...")
            self.dino = torch.hub.load('facebookresearch/dinov2', model_type)
            print(f"DINOv2 model '{model_type}' loaded successfully.")
        except Exception as e:
            raise ImportError(
                f"Failed to load DINOv2 model '{model_type}' from PyTorch Hub. "
                f"Please check your internet connection or ensure the model exists. Error: {e}"
            )
        for param in self.dino.parameters():
            param.requires_grad = False

        self.dino_dim = self.dino.embed_dim
        self.dino_input_size = config["dino_input_size"]
        self.feats_dim = config["feats_dim"]
        self.dino_reduction = ConvMLP(self.dino_dim, self.feats_dim*2, self.feats_dim)

    def get_dino_feats_map(self, images, ensemble_size=1):
        B, S, C, H, W = images.shape
        images = images.view(B * S, C, H, W)
        images = images.repeat(ensemble_size, 1, 1, 1).cuda()
        images = images[:, 0:3, :, :]
        images = F.interpolate(images, size=self.dino_input_size, mode='bilinear', align_corners=False)

        dino_output = self.dino.get_intermediate_layers(images, n=1, return_class_token=False)
        patch_tokens = dino_output[0]

        patch_tokens = patch_tokens.view(ensemble_size, B * S, patch_tokens.size(1), patch_tokens.size(2))
        patch_tokens = patch_tokens.mean(dim=0)

        feat_H = self.dino_input_size[0] // 14
        feat_W = self.dino_input_size[1] // 14

        return patch_tokens.permute(0, 2, 1).view(B, S, self.dino_dim, feat_H, feat_W)
        
    
    def get_segment_feats(self, feats_map, seg_image, seg_num):
        H, W = seg_image.shape[-2:]
        seg_feats_src = segment_pooling(feats_map, seg_image, seg_num, (H, W))

        return  seg_feats_src


    def get_seg_cos_sim(self, seg_feats_src, seg_feats_tgt):
        
        seg_feats_src = F.normalize(seg_feats_src, p=2, dim=-1)
        seg_feats_tgt = F.normalize(seg_feats_tgt, p=2, dim=-1)

        B, S_src, L_src, C = seg_feats_src.shape
        seg_feats_src = seg_feats_src.view(B, S_src*L_src, C)

        B, S_tgt, L_tgt, C = seg_feats_tgt.shape
        seg_feats_tgt = seg_feats_tgt.view(B, S_tgt*L_tgt, C)
        
        seg_cos_sim = torch.matmul(seg_feats_tgt, seg_feats_src.transpose(-1, -2))

        return seg_cos_sim

    def _process_single(self, line_image, seg_image, seg_num):
        line_images = line_image.unsqueeze(1)
        seg_images = seg_image.unsqueeze(1)
        seg_nums = seg_num.unsqueeze(1)

        seg_feats = self._process_multi(line_images, seg_images, seg_nums)

        return seg_feats.squeeze(1)
        
    def _process_multi(self, line_images, seg_images, seg_nums):
        
        dino_feats_map = self.get_dino_feats_map(line_images)
        B, S, _, H, W = dino_feats_map.shape
        dino_feats = dino_feats_map.reshape(B*S, self.dino_dim, H, W)
        dino_feats = self.dino_reduction(dino_feats)
        dino_feats = dino_feats.reshape(B, S, self.feats_dim, H, W)
        dino_feats = self.get_segment_feats(dino_feats, seg_images, seg_nums)

        return dino_feats

    def forward(self, data):

        seg_dino_feats_src = self._process_multi(data['line_images_src'], data['seg_images_src'], data["seg_nums_src"])
        seg_dino_feats_tgt = self._process_multi(data['line_images_tgt'], data['seg_images_tgt'], data["seg_nums_tgt"])
        dino_seg_cos_sim = self.get_seg_cos_sim(seg_dino_feats_src, seg_dino_feats_tgt)

        return dino_seg_cos_sim, dino_seg_cos_sim
