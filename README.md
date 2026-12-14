# PixelForge Stock-15

**A compact photography dataset for transparent image restoration research.**

![PixelForge Stock-15 promotional illustration, not a training photo](docs/assets/thumbnail.png)

By **Syed Zubair Hussain Shah** ? [Project page](https://zubair-hussain.github.io/Pixel-Forge-Stock/) ? [Kaggle](https://www.kaggle.com/datasets/zubairhussain786/pixelforge-stock15-sample-training) ? [Hugging Face](https://huggingface.co/datasets/zubairH123/PixelForge-Stock15-Smoke) ? [GPU notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-gpu-training)

Hosted datasets currently require authorized access. The GitHub sample is public. The supplied cover is promotional artwork, not a training photo or model output.

## Actual release scope

| Item | Scope |
| --- | --- |
| Source images | 9 photographs/textures from scikit-image |
| Assets | 36 RGB PNG re-encodings and mechanical derivatives |
| Tasks | 27 caption-to-image, refinement and super-resolution pairs |
| Split | 6 train / 1 validation / 2 test source scenes |
| Compressed image shard | 6,088,989 bytes; **not 15 GB** |
| Historical model | 415,395 parameters; 36 CPU optimization steps; 64 ? 64 |
| New Kaggle GPU run | No completed output retrieved for this release |

Stock-15 is the project name and intended acquisition target. This sample is not a full collection or production model. Every file from the supplied package is included, plus recovery tooling, documentation, security configuration and a static page. Historical exports retain original evidence; the current documents clarify their scope.

## Reproduce

```bash
pip install -r requirements.txt
python metadata.py --data dataset/sample
python train.py --data dataset/sample --out model_sample.pt --size 64 --batch 6 --epochs 12 --max-steps 36
python evaluate.py --data dataset/sample --checkpoint model_sample.pt --out evaluation_sample --max-samples 4
python export_hf.py --data dataset/sample --checkpoint model_sample.pt --evaluation evaluation_sample --scope smoke --out hf_export_sample
```

Local train.py selects CUDA when available, otherwise CPU. The Kaggle notebook explicitly requires a GPU and repairs shards unpacked by Kaggle. For an existing session run Kaggle_Repair_Cell.py before validation if `No images` appears. Save a version with output files for API retrieval. Full acquisition instructions: [PIPELINE.md](PIPELINE.md). Credentials stay outside Git; public upload is disabled by default.

## Benchmarks

The historical **CPU** smoke run scores **8.53 dB model PSNR vs 40.91 dB bicubic input**: the model is worse than baseline. Noise MSE is **0.4390**, across six held-out tasks from two photos; four restoration samples were scored. Loss is not accuracy. No new GPU score is claimed. See [BENCHMARKS.md](BENCHMARKS.md) for raw evidence and method.

## Documentation

- [DATA_DICTIONARY.md](DATA_DICTIONARY.md): all row fields and task definitions.
- [DATASET_CARD.md](DATASET_CARD.md): construction, intended use, bias and limits.
- [RIGHTS.md](RIGHTS.md): source rights, code terms and cover artwork.
- [CONTRIBUTING.md](CONTRIBUTING.md): PR, commit and branch rules.
- [SECURITY.md](SECURITY.md): private reporting and credential handling.
- [QUALITY.md](QUALITY.md): metadata quality and platform score limits.
- [docs/](docs/): responsive static page, social metadata, sitemap and Dataset JSON-LD.
- [FILE_MANIFEST.json](FILE_MANIFEST.json): SHA-256 inventory of all release files except itself.

Cite [CITATION.cff](CITATION.cff), the release commit, and original creators in rows.jsonl. The curator does not claim authorship of the photographs.

Search terms: **photography dataset ? image restoration ? super resolution ? conditional diffusion ? PyTorch benchmark**.
