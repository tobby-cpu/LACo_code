import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import Adapter, FiLMInjector
from .boundary_encoder import BoundaryCompositionEncoder
from .dino_branch import DINOModel
from .sd_branch import DiftModel_aggregation
from .segment_pooling import segment_pooling


class FusedDINOSDModel(nn.Module):
    def __init__(self,
                 config,
                 sd_id='stablediffusion-2-1'):
        super(FusedDINOSDModel, self).__init__()

        # Optional: override the Stable Diffusion weights path via config['sd_id'];
        # falls back to the default 'stablediffusion-2-1' when not set.
        sd_id = config.get("sd_id", sd_id)

        self.dino_model = DINOModel(config)
        self.sd_model = DiftModel_aggregation(sd_id=sd_id)
        self.feats_dim = config["feats_dim"]

        self.adapter = Adapter(in_channels=4)
        self.film_injector = FiLMInjector(cnn_dim=64, sd_dim=self.feats_dim*2)

        self.dino_gate = nn.Sequential(
            nn.Linear(self.feats_dim*2, self.feats_dim),
            nn.Sigmoid()
        )
        self.sd_gate = nn.Sequential(
            nn.Linear(self.feats_dim*2, self.feats_dim),
            nn.Sigmoid()
        )
        self.boundary_encoder = BoundaryCompositionEncoder()  
        
    def get_segment_feats(self, feats_map, seg_image, seg_num):
        H, W = seg_image.shape[-2:]
        seg_feats_src = segment_pooling(feats_map, seg_image, seg_num, (H, W))
        return seg_feats_src

    def _process_single(self, target_size, line_image, seg_image, seg_num, v_comp, prompt=' ', ensemble=4):
        sd_feat = self.sd_model._segment_diftfeat(target_size, line_image, seg_image, seg_num, prompt, ensemble)
        dino_feat = self.dino_model._process_single(line_image, seg_image, seg_num)
        sd_feats = sd_feat.unsqueeze(1)
        dino_feats = dino_feat.unsqueeze(1)
        line_images = line_image.unsqueeze(1)
        seg_images = seg_image.unsqueeze(1)
        seg_nums = seg_num.unsqueeze(1)
        v_comps = v_comp.unsqueeze(1)
        seg_feats_sd, _ = self._process_multi(sd_feats, dino_feats, line_images, seg_images, seg_nums, v_comps)

        return seg_feats_sd.squeeze(1)

    def _process_multi(self, sd_feats, dino_feats, line_images, seg_images, seg_nums, v_comp):

        B, S, L, sd_dim = sd_feats.shape
        _, _, _, dino_dim = dino_feats.shape

        _, _, C_img, H, W = line_images.shape
        line_image = line_images.view(B*S, C_img, H, W)
        line_image = F.interpolate(line_image, size=(1024, 1024), mode='bilinear', align_corners=False)
        line_ft_flat = self.adapter(line_image) 
        _, c_line, h_l, w_l = line_ft_flat.shape
        line_ft = line_ft_flat.view(B, S, c_line, h_l, w_l)
        
        line_ft = self.get_segment_feats(line_ft, seg_images, seg_nums)
        line_ft = line_ft.view(B*S, L, c_line)
        v_comp = v_comp.view(B*S, L, 4)
        line_ft = self.boundary_encoder(v_comp, line_ft)

        gate_input = torch.cat([sd_feats, dino_feats], dim=-1)
        dino_gate = self.dino_gate(gate_input)
        sd_gate = self.sd_gate(gate_input)

        sd_weighted = sd_feats * sd_gate
        dino_weighted = dino_gate * dino_feats

        concat_feats = torch.cat([sd_weighted, dino_weighted], dim=-1) 

        concat_feats_flat = concat_feats.view(B*S, L, sd_dim+dino_dim)

        modulated_feats = self.film_injector(sd_feat=concat_feats_flat, cnn_feat=line_ft)
        fused_node_feats = modulated_feats.view(B, S, L, sd_dim+dino_dim)

        return fused_node_feats, concat_feats
    
    def get_seg_cos_sim(self, seg_feats_src, seg_feats_tgt):

        seg_feats_src = F.normalize(seg_feats_src, p=2, dim=-1)
        seg_feats_tgt = F.normalize(seg_feats_tgt, p=2, dim=-1)

        B, S_src, L_src, C = seg_feats_src.shape
        seg_feats_src = seg_feats_src.view(B, S_src * L_src, C)

        B, S_tgt, L_tgt, C = seg_feats_tgt.shape
        seg_feats_tgt = seg_feats_tgt.view(B, S_tgt * L_tgt, C)
        
        seg_cos_sim = torch.matmul(seg_feats_tgt, seg_feats_src.transpose(-1, -2))
        return seg_cos_sim

    def forward(self, target_size, data, prompt = '', ensemble = 1):

        dino_feats_src = self.dino_model._process_multi(
            data['line_images_src'], data['seg_images_src'], data["seg_nums_src"]
        )
        dino_feats_tgt = self.dino_model._process_multi(
            data['line_images_tgt'], data['seg_images_tgt'], data["seg_nums_tgt"]
        )

        sd_feats_src = self.sd_model._segment_muti_diftfeat(
            target_size, data['line_images_src'], data['seg_images_src'], data["seg_nums_src"], prompt=prompt, ensemble=ensemble
        )
        sd_feats_tgt = self.sd_model._segment_muti_diftfeat(
            target_size, data['line_images_tgt'], data['seg_images_tgt'], data["seg_nums_tgt"], prompt=prompt, ensemble=ensemble
        )

        fused_feats_src, concat_feats_src = self._process_multi(
            sd_feats_src, 
            dino_feats_src, 
            data['line_images_src'], 
            data['seg_images_src'], 
            data["seg_nums_src"], 
            data['seg_v_comps_src'],
        )
        fused_feats_tgt, concat_feats_tgt = self._process_multi(
            sd_feats_tgt,  
            dino_feats_tgt, 
            data['line_images_tgt'], 
            data['seg_images_tgt'], 
            data["seg_nums_tgt"], 
            data['seg_v_comps_tgt'],
        )
        
        fused_seg_cos_sim = self.get_seg_cos_sim(fused_feats_src, fused_feats_tgt)
        raw_seg_cos_sim = self.get_seg_cos_sim(concat_feats_src, concat_feats_tgt)

        return fused_seg_cos_sim, raw_seg_cos_sim
