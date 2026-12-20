import gc
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel

from .aggregation import AggregationNetwork
from .segment_pooling import segment_pooling


class MyUNet2DConditionModel(UNet2DConditionModel):
    def forward(
        self,
        sample: torch.FloatTensor,
        timestep: Union[torch.Tensor, float, int],
        up_ft_indices,
        encoder_hidden_states: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        timestep_cond: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None):
        default_overall_up_factor = 2**self.num_upsamplers

        forward_upsample_size = False
        upsample_size = None

        if any(s % default_overall_up_factor != 0 for s in sample.shape[-2:]):
            forward_upsample_size = True

        if attention_mask is not None:
            attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        if self.config.center_input_sample:
            sample = 2 * sample - 1.0

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            is_mps = sample.device.type == "mps"
            if isinstance(timestep, float):
                dtype = torch.float32 if is_mps else torch.float64
            else:
                dtype = torch.int32 if is_mps else torch.int64
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        timesteps = timesteps.expand(sample.shape[0])

        t_emb = self.time_proj(timesteps)

        t_emb = t_emb.to(dtype=self.dtype)

        emb = self.time_embedding(t_emb, timestep_cond)

        if self.class_embedding is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when num_class_embeds > 0")

            if self.config.class_embed_type == "timestep":
                class_labels = self.time_proj(class_labels)

            class_emb = self.class_embedding(class_labels).to(dtype=self.dtype)
            emb = emb + class_emb

        sample = self.conv_in(sample)

        down_block_res_samples = (sample,)

        for downsample_block in self.down_blocks:
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample, res_samples = downsample_block(hidden_states=sample, temb=emb)

            down_block_res_samples += res_samples

        if self.mid_block is not None:
            sample = self.mid_block(
                sample,
                emb,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
                cross_attention_kwargs=cross_attention_kwargs,
            )
        up_ft = {}
        for i, upsample_block in enumerate(self.up_blocks):
            if i > np.max(up_ft_indices):
                break

            is_final_block = i == len(self.up_blocks) - 1

            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]

            if not is_final_block and forward_upsample_size:
                upsample_size = down_block_res_samples[-1].shape[2:]

            if hasattr(upsample_block, "has_cross_attention") and upsample_block.has_cross_attention:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    encoder_hidden_states=encoder_hidden_states,
                    cross_attention_kwargs=cross_attention_kwargs,
                    upsample_size=upsample_size,
                    attention_mask=attention_mask,
                )
            else:
                sample = upsample_block(
                    hidden_states=sample, temb=emb, res_hidden_states_tuple=res_samples, upsample_size=upsample_size
                )

            if i in up_ft_indices:
                up_ft[i] = sample.detach()

        output = {}
        output['up_ft'] = up_ft
        return output


class OneStepSDPipeline(StableDiffusionPipeline):
    @torch.no_grad()
    def __call__(
        self,
        img_tensor,
        t,
        up_ft_indices,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: int = 1,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None
    ):

        device = self._execution_device
        latents = self.vae.encode(img_tensor).latent_dist.sample() * self.vae.config.scaling_factor
        t = torch.tensor(t, dtype=torch.long, device=device)
        noise = torch.randn_like(latents).to(device)
        latents_noisy = self.scheduler.add_noise(latents, noise, t)
        unet_output = self.unet(latents_noisy,
                               t,
                               up_ft_indices,
                               encoder_hidden_states=prompt_embeds,
                               cross_attention_kwargs=cross_attention_kwargs)
        return unet_output


class SDFeaturizer(nn.Module):
    def __init__(self, sd_id='stablediffusion-2-1', null_prompt=''):
        super().__init__()
        unet = MyUNet2DConditionModel.from_pretrained(sd_id, subfolder="unet")
        onestep_pipe = OneStepSDPipeline.from_pretrained(sd_id, unet=unet, safety_checker=None)
        onestep_pipe.vae.decoder = None
        onestep_pipe.scheduler = DDIMScheduler.from_pretrained(sd_id, subfolder="scheduler")
        gc.collect()
        onestep_pipe = onestep_pipe.to("cuda")
        null_prompt_embeds = onestep_pipe.encode_prompt(
            prompt=null_prompt,
            device='cuda',
            num_images_per_prompt=1,
            do_classifier_free_guidance=False)

        self.register_buffer('null_prompt_embeds', null_prompt_embeds[0])
        self.null_prompt = null_prompt
        self.pipe = onestep_pipe

        self.sd_unet = onestep_pipe.unet
        self.sd_vae = onestep_pipe.vae
        self.sd_text_encoder = onestep_pipe.text_encoder

        for p in self.sd_unet.parameters():
            p.requires_grad = False
        for p in self.sd_vae.parameters():
            p.requires_grad = False
        for p in self.sd_text_encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self,
                img_tensor,
                prompt='',
                t=150,
                up_ft_index=[0, 1, 2, 3],
                ensemble_size=1,
                ):
        original_bs = img_tensor.shape[0]
        img_tensor = img_tensor.repeat(ensemble_size, 1, 1, 1).cuda()
        actual_batch_size = img_tensor.shape[0]

        if prompt == self.null_prompt:
            prompt_embeds = self.null_prompt_embeds
        else:
            prompt_embeds = self.pipe.encode_prompt(
                prompt=prompt,
                device='cuda',
                num_images_per_prompt=1,
                do_classifier_free_guidance=False)
            
        prompt_embeds = prompt_embeds[0].repeat(actual_batch_size, 1, 1)
        unet_ft_all = self.pipe(
            img_tensor=img_tensor,
            t=t,
            up_ft_indices=up_ft_index,
            prompt_embeds=prompt_embeds
            )
  
        unet_fts = []
        for idx in up_ft_index:
            ft = unet_ft_all['up_ft'][idx] 
            _, c, h, w = ft.shape
            ft = ft.view(ensemble_size, original_bs, c, h, w)
            ft = ft.mean(dim=0)
            unet_fts.append(ft)
        return unet_fts


class DiftModel_aggregation(nn.Module):
    def __init__(self, 
                 sd_id='stablediffusion-2-1', 
                 null_prompt=' '
                ):
        super(DiftModel_aggregation, self).__init__()
        self.featurizer = SDFeaturizer(sd_id, null_prompt)
        self.in_channels_list = [1280, 1280, 640, 320]
        self.aggregation = AggregationNetwork(
            feature_dims=self.in_channels_list, 
            device='cuda',
            projection_dim=128
        ).to('cuda')

    def _prepare_muti_images(self, images, target_size):
        B, S, C, H, W = images.shape
        images = images.view(B*S, C, H, W)
        images = images[:, 0:3, :, :]
        return F.interpolate(images, size=target_size, mode='bilinear', align_corners=False)

    def get_segment_feats(self, feats_map, seg_image, seg_num):
        _, _, H, W = seg_image.shape
        seg_feats_src = segment_pooling(feats_map, seg_image, seg_num, (H, W))
        return  seg_feats_src

    def _segment_diftfeat(self, target_size, line_image, seg_image, seg_num, prompt=' ', ensemble=4):
        line_images = line_image.unsqueeze(1)
        seg_images = seg_image.unsqueeze(1)
        seg_nums = seg_num.unsqueeze(1)
        seg_feats_sd = self._segment_muti_diftfeat(target_size, line_images, seg_images, seg_nums,
                                                   prompt=prompt, ensemble=ensemble)

        return seg_feats_sd.squeeze(1)
        
    def _segment_muti_diftfeat(self, target_size, line_image, seg_image, seg_num, prompt='', ensemble=4):
        B, S, C_img, H, W = line_image.shape
        line_image_resized = self._prepare_muti_images(line_image, target_size)
        unet_fts = self.featurizer.forward(line_image_resized, prompt=prompt, ensemble_size=ensemble) 
        target_feat_size = unet_fts[-1].shape[-2:]
        interpolated_fts = []
        for ft in unet_fts:
            if ft.shape[-2:] != target_feat_size:
                ft = F.interpolate(ft, size=target_feat_size, mode='bilinear', align_corners=False)
            interpolated_fts.append(ft)
        concat_feats = torch.cat(interpolated_fts, dim=1)
        agg_outputs = self.aggregation(concat_feats)
        _, c_dim, h_f, w_f = agg_outputs.shape
        unet_ft = agg_outputs.view(B, S, c_dim, h_f, w_f)
        seg_feats_sd = self.get_segment_feats(unet_ft, seg_image, seg_num)
       
        return seg_feats_sd

    def get_seg_cos_sim(self, seg_feats_src, seg_feats_tgt):
        seg_feats_src = F.normalize(seg_feats_src, p=2, dim=-1)
        seg_feats_tgt = F.normalize(seg_feats_tgt, p=2, dim=-1)

        B, S_src, L_src, C = seg_feats_src.shape
        seg_feats_src = seg_feats_src.view(B, S_src*L_src, C)

        B, S_tgt, L_tgt, C = seg_feats_tgt.shape
        seg_feats_tgt = seg_feats_tgt.view(B, S_tgt*L_tgt, C)
        
        seg_cos_sim = torch.matmul(seg_feats_tgt, seg_feats_src.transpose(-1, -2))

        return seg_cos_sim

    def forward(self, target_size, data, prompt='', ensemble=2):
        seg_feats_src = self._segment_muti_diftfeat(target_size, data['line_images_src'], data['seg_images_src'], data["seg_nums_src"], prompt=prompt, ensemble=ensemble)
        seg_feats_tgt = self._segment_muti_diftfeat(target_size, data['line_images_tgt'], data['seg_images_tgt'], data["seg_nums_tgt"], prompt=prompt, ensemble=ensemble)
        
        seg_cos_sim = self.get_seg_cos_sim(seg_feats_src, seg_feats_tgt)

        return seg_cos_sim
