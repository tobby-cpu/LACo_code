# LACo

Official implementation of **LACo** for reference-based line art colorization.

## Installation

```bash
pip install -r requirements.txt
```

- Put the Stable Diffusion 2.1 weights (diffusers format) in `stablediffusion-2-1/`. Use the 768 model [stabilityai/stable-diffusion-2-1](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1).

  ```bash
  pip install modelscope
  modelscope download --model stabilityai/stable-diffusion-2-1 \
    --local_dir ./stablediffusion-2-1 \
    --exclude "*.ckpt" "v2-1_768*" "*.bin" "*fp16*"
  ```
  
- DINOv2 (ViT-L/14) is downloaded automatically via `torch.hub` on first run.

## Data

Download the PaintBucket_Char dataset to `data/PaintBucket_Char_v2/`. Then generate the boundary color composition for each split:

```bash
python -m tools.compute_vcomp --data_root data/PaintBucket_Char_v2/train/PaintBucket_Char_v2
python -m tools.compute_vcomp --data_root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2
```

## Training

```bash
python train.py --config configs/train.yaml
```

## Evaluation

```bash
python test.py --config configs/test.yaml --model checkpoints/LACo.pt
```

`checkpoints/LACo.pt` is the checkpoint used for the results reported in the paper.

Set `colorize_type` in `configs/test.yaml` to `keyframe`, `consecutive_frame` or `interval_frame`. Results are saved to `outputs/val/`.
