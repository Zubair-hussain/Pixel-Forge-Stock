---
license: mit
pipeline_tag: image-to-image
tags: [pytorch, diffusion, image-restoration, text-to-image]
---
# PixelForge Stock-Mini (smoke)
Created by **Syed Zubair Hussain Shah** (https://huggingface.co/zubairH123).

Custom pixel-space conditional DDPM. 415,395 parameters; 64×64 resolution; 200 diffusion steps. Trained using photographic targets from zubairH123/PixelForge-Stock15-Smoke. Not Google Nano Banana and not compatible with Diffusers AutoPipeline or hosted inference by default. The smoke checkpoint is experimental and not suitable for production.

## Use locally
```bash
pip install -r requirements.txt
python infer.py --checkpoint model.safetensors --prompt "Restore photographic detail" --source photo.jpg --out result.png
```
The text prompt can include a description of the source photo. Generation without `--source` is experimental.

## Evaluation
{
  "test_task_rows": 6,
  "test_unique_photos": 2,
  "noise_mse_by_task": {
    "text_to_image": 0.44279514253139496,
    "refinement": 0.34729398787021637,
    "super_resolution": 0.526998907327652
  },
  "mean_noise_mse": 0.43902934590975445,
  "restoration_samples": 4,
  "mean_sample_psnr_db": 8.530403904757023,
  "mean_bicubic_psnr_db": 40.90568365594661,
  "seed": 123,
  "note": "Held-out smoke or full-run metrics depending on input. Random noise MSE not accuracy; PSNR only on sampled restoration pairs. No FID or general image quality claim."
}

Metrics are task-specific and do not establish general image quality. The training script and configuration are public in this repository.
