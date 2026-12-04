# Mirai: Autoregressive Visual Generation Needs Foresight

<div align="center">

[![CVPR 2026](https://img.shields.io/badge/CVPR-2026-blue)](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Mirai_Autoregressive_Visual_Generation_Needs_Foresight_CVPR_2026_paper.html)
[![arXiv](https://img.shields.io/badge/arXiv-2601.14671-b31b1b.svg)](https://arxiv.org/abs/2601.14671)
[![Project Page](https://img.shields.io/badge/Project-Website-green)](https://y0uroy.github.io/Mirai/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E)](https://huggingface.co/y0urOy/Mirai)

</div>

<p align="center">
  <img src="assets/sample.png" width="800">
</p>

This is the official PyTorch implementation of the paper **"Mirai: Autoregressive Visual Generation Needs Foresight"** (CVPR 2026).

> Our study highlights that visual autoregressive models need foresight.

<!-- > **Abstract:** *Autoregressive (AR) visual generators model images as sequences of discrete tokens... We propose Mirai, a general framework that injects future information into AR training...* -->

<!-- ## 📅 News
* **[2025-12-14]** Codes are released!
* **[2025-XX-XX]** Paper is available on arXiv. -->


## Installation

For inference and sample generation, use Python 3.10 and a CUDA GPU with bfloat16 support.

```bash
git clone https://github.com/y0urOy/Mirai.git
cd Mirai
conda create -n mirai python=3.10 -y
conda activate mirai
python -m pip install torch==2.6.0 torchvision==0.21.0 safetensors tqdm "huggingface_hub>=0.34"
```

The training environment is listed in [environment.yml](environment.yml).

## Pretrained weights

The six ImageNet 256×256 checkpoints are available on [Hugging Face](https://huggingface.co/y0urOy/Mirai). Select a size to download its inference weights.

| Model | B (111M) | L (343M) | XL (775M) |
| --- | --- | --- | --- |
| Mirai-I | [B](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-I-B.safetensors) | [L](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-I-L.safetensors) | [XL](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-I-XL.safetensors) |
| Mirai-E | [B](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-E-B.safetensors) | [L](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-E-L.safetensors) | [XL](https://huggingface.co/y0urOy/Mirai/resolve/main/Mirai-E-XL.safetensors) |

Run these commands from the repository root to download Mirai-I-B and the VQ-16 tokenizer shared by all six models.

```bash
hf download y0urOy/Mirai Mirai-I-B.safetensors --local-dir pretrained_models
hf download FoundationVision/LlamaGen vq_ds16_c2i.pt \
  --revision 81e41139272c038412e4fe8f1c52a51ebbf95b8b --local-dir pretrained_models
```

## Inference

Generate one image of ImageNet class 250 (class IDs range from 0 to 999).

```bash
python autoregressive/sample/sample_c2i.py \
  --gpt-model GPT-B --gpt-ckpt pretrained_models/Mirai-I-B.safetensors \
  --vq-ckpt pretrained_models/vq_ds16_c2i.pt --image-size 256 \
  --cfg-scale 2.0 --top-k 0 --top-p 1.0 --temperature 1.0 \
  --class-id 250 --num-samples 1 --seed 0
```

The sampler prints the directory containing the PNG. For another checkpoint, download its file and pass the matching `--gpt-model` and `--cfg-scale`. Use `GPT-B` with 2.0, `GPT-L` with 1.75, or `GPT-XL` with 1.75, for both Mirai-I and Mirai-E.

## Evaluation

[Evaluate a released checkpoint on ImageNet 256×256](evaluations/README.md). The guide covers sampling 50,000 images on one or more GPUs, downloading the ImageNet reference batch, and computing FID, sFID, Inception Score, precision, and recall.

## 🧠 Dataset and preprocessing

We mainly on ImageNet 256x256:

```bash
python autoregressive/train/extract_codes.py \
  --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
  --data-path ImageNet/train \
  --code-path imagenet_code_c2i_flip_ten_crop \
  --ten-crop \
  --crop-range 1.1 \
  --image-size 256
```

## 🚀 Training

To train Mirai-I on ImageNet 256x256:

```bash
torchrun --nnodes=1 --nproc_per_node=8    --node_rank=0 --master_addr=127.0.0.1 --master_port=12345 \  
  autoregressive/train/train_c2i_Mirai_I.py \
  --gpt-model="GPT-B" \
  --image-size=256 \
  --downsample-size=16 \
  --resolution 256 \
  --global-batch-size=256 \
  --lr=1e-4 \
  --epochs=300 \
  --ema \
  --results-dir="" \
  --cloud-save-path="results_cloud" \
  --dataset="imagenet_json" \
  --code-path="imagenet_code_c2i_flip_ten_crop" \
  --raw-image-path="/ImageNet/train" \
  --json-path "imagenet_code_c2i_flip_ten_crop/imagenet_256_manifest.json" \
  --teacher-depth=8 \
  --student-depth=8 \
  --enc-type="dinov2-vit-b" \
  --report-to-wandb \
  --proj-coeffs 2 \
  --warmup-epochs 0 \
  --num-heads=1 \
  --ckpt-every 100000
```

To train Mirai-E on ImageNet 256x256:

```bash
torchrun --nnodes=1 --nproc_per_node=8  --node_rank=0 --master_addr=127.0.0.1 --master_port=12345 \   
  autoregressive/train/train_c2i_Mirai_E.py \
  --gpt-model="GPT-B" \
  --image-size=256 \
  --downsample-size=16 \
  --global-batch-size=256 \
  --lr=1e-4 \
  --epochs=80 \
  --ema \
  --results-dir="results" \
  --cloud-save-path="results_cloud" \
  --dataset="imagenet_code" \
  --code-path="imagenet_code_c2i_flip_ten_crop" \
  --teacher-depth=8 \
  --student-depth=8 \
  --report-to-wandb \
  --proj-coeffs 2 2 2 \
  --use-prev-iter-ema \
  --warmup-epochs 15 \
  --num-heads=3 \
  --ckpt-every 100000
```

## 🎓 Citation
If you find our work helpful, please cite:

```bibtex
@InProceedings{Yu_2026_CVPR,
    author    = {Yu, Yonghao and Huang, Lang and Wang, Zerun and Li, Runyi and Yamasaki, Toshihiko},
    title     = {Mirai: Autoregressive Visual Generation Needs Foresight},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {30511-30520}
}

```

## Acknowledgements
This codebase is built upon [LlamaGen](https://github.com/FoundationVision/LlamaGen). We thank the authors for their open-source contribution.

## License

See [LICENSE](LICENSE) and the license headers of vendored files. The website retains its
[Creative Commons Attribution-ShareAlike 4.0 attribution](website/README.md#website-license).

## 🎬 Follow-up work: Video-Mirai

Our NeurIPS 2026 paper [**Video-Mirai: Autoregressive Video Diffusion Models Need Foresight**](https://y0uroy.github.io/Video-Mirai/) brings foresight to autoregressive video generation. During training, a frozen bidirectional encoder supervises the causal hidden state with future-aware feature targets; at inference, the generator keeps its causal architecture, FLOPs and KV-cache behavior unchanged.

[Project page](https://y0uroy.github.io/Video-Mirai/) · [arXiv](https://arxiv.org/abs/2606.03971) · [Code](https://github.com/y0urOy/Video-Mirai) · [Weights](https://huggingface.co/y0urOy/Video-Mirai)
