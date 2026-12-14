# PixelForge Lab: can your restoration baseline beat this tiny diffusion model?

Welcome to PixelForge Stock-15. I am **Syed Zubair Hussain Shah**, the dataset curator and model project author. This is an independent research sample for people who enjoy inspecting the evidence behind image generation and refinement.

**Start here:** [dataset](https://www.kaggle.com/datasets/zubairhussain786/pixelforge-stock15-sample-training) | [benchmark notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-benchmarks-and-dataset-guide) | [training notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-gpu-training) | [source](https://github.com/Zubair-hussain/Pixel-Forge-Stock)

## The honest starting point

The sample has **9 source photos, 36 assets and 27 tasks**. The bundled historical CPU smoke model reaches **8.53 dB PSNR**, while its bicubic input scores **40.91 dB**. The simple baseline wins. That makes this a useful small experiment for finding out what went wrong and improving the pipeline, rather than presenting a cherry-picked success.

These are historical CPU results, not a new GPU benchmark. There is no measured accuracy percentage, FID or commercial image-generator comparison. The model is not production-ready, and this sample is not 15 GB.

## Pick a contribution

- Compare a simple sharpening or restoration baseline with the same source/target pairs.
- Investigate the sampler, training duration or conditioning without using test photos to tune the model.
- Improve a caption or verify an upstream photo attribution.
- Explain where PSNR is useful and where it misses perceptual quality.

## Share a reproducible result

Include your notebook link, dataset version, checkpoint origin, device, seed, image resolution, training steps, evaluation sampler, test coverage, model PSNR and the matching bicubic PSNR. If you change the evaluation protocol, label the result separately. Keep one photo and all its derivatives within one split.

## Credits and terms

Original photographers are credited per row; curation does not imply authorship of the photos. Code is MIT; photo rights are per-source declarations, documented in RIGHTS.md. DOI is not assigned; cite the dataset URL, version and CITATION.cff. This is a static sample with no promised refresh schedule.

Inspired by the community's interest in iterative image editing, but independent of Google and Nano Banana. No affiliation, equivalent capability or head-to-head result is claimed.

**What would you test first: a stronger baseline, the diffusion sampler, or the training setup?**
