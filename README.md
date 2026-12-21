# LACo

Official implementation of **LACo** for reference-based line art colorization.

## Usage

- [Setup](#setup)
- [Train](#train)
- [Test](#test)

## Setup

Clone the repository:

```bash
git clone https://github.com/tobby-cpu/LACo_code.git
```

Move to the project directory:

```bash
cd LACo_code
```

To set up the environment, run:

```bash
conda create -n laco python=3.10
conda activate laco
pip install -r requirements.txt
```

Download the Stable Diffusion 2.1 weights (diffusers format) from [stabilityai/stable-diffusion-2-1](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1). Use this 768 model, not `stable-diffusion-2-1-base`.

```bash
pip install modelscope
modelscope download --model stabilityai/stable-diffusion-2-1 \
    --local_dir ./stablediffusion-2-1 \
    --exclude "*.ckpt" "v2-1_768*" "*.bin" "*fp16*"
```

DINOv2 (ViT-L/14) is downloaded automatically via `torch.hub` on first run.

## Train

First, you have to download the PaintBucket-Character dataset from [BasicPBC](https://github.com/ykdai/BasicPBC) ([Google Drive](https://drive.google.com/file/d/12fSGMcLsJZdrnAL9JOt8FfRnbLXItaGm/view) / [Baidu Netdisk](https://pan.baidu.com/s/1nduYppkGyzY1e7VWFGBFbA?pwd=bpbc), code: `bpbc`). Place the dataset as follows:

```
├──data
    ├──PaintBucket_Char_v2/
        ├──test/
            ├──PaintBucket_Char_v2/
        ├──train/
            ├──PaintBucket_Char_v2/
```

Then generate the boundary color composition for each split:

```bash
python -m tools.compute_vcomp --data_root data/PaintBucket_Char_v2/train/PaintBucket_Char_v2
python -m tools.compute_vcomp --data_root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2
```

Once the data is ready, run the following command to train LACo from scratch:

```bash
python train.py --config configs/train.yaml
```

The checkpoints are saved under:

```
├──checkpoints
    ├──fused_<STARTTIME>.pth
    ├──model_epoch_1.pt
    ├──model_epoch_2.pt
    ├──...
```

Note:

- If `model_epoch_*.pt` files exist in this folder, training will resume from the latest checkpoint instead of starting from scratch.

## Test

You can download the pretrained checkpoint from the following link and put it under the `checkpoints` folder.

| Model | Download | Description |
|---|---|---|
| LACo | [link](https://drive.google.com/drive/folders/1YfDpGD113g2IiNRF8db9HuH0746HuC4f?usp=drive_link) | Checkpoint used for the results reported in the paper |

On a server without a browser:

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1YfDpGD113g2IiNRF8db9HuH0746HuC4f -O checkpoints
```

You can evaluate the model using the following command:

```bash
python test.py \
    --config configs/test.yaml \
    --model checkpoints/LACo.pt
```

You can control the following behaviors via the YAML configuration (`test.yaml`):

- Colorization type (`colorize_type`): `keyframe`, `consecutive_frame` or `interval_frame`
- Number of reference images used for keyframe colorization (`ref_shot`)
- Reference frame interval for interval-frame colorization (`val.interval`)

Results are saved to `outputs/val/`.
