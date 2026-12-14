# Separate benchmark tracks

## Image restoration: measured historical CPU results

Use Kaggle_Benchmarks.ipynb and benchmark_report.py for PSNR, noise MSE, per-task breakdowns and download files. Evidence comes from evaluation_smoke/metrics.json and model_smoke.pt.json. These are the old 36-step CPU smoke results, not the pending GPU run. PSNR and MSE are not classification accuracy. Full methods are in BENCHMARKS.md.

## Native Kaggle Benchmarks: photo understanding

photo_understanding.py defines `pixelforge-photo-understanding`, a separate vision-language task attached to the same dataset. It asks a candidate multimodal model to recognize the two held-out source scenes (photographer or deep-space field). It returns the fraction correct (correct predictions divided by two), between 0 and 1. No candidate model score is claimed until an actual run completes. Version 2 uses an explicit scalar so the platform does not confuse a two-number tuple with a confidence interval.

This measures image understanding, **not** image generation, restoration PSNR, PixelDDPM accuracy or parity with Nano Banana. Two fixed examples are only a diagnostic; they do not support general vision-quality claims. Training metadata is used to load and hash-check the images; only the question and photograph are sent to the candidate. All examples and labels are public, so contamination and memorization are possible.

Verified version-2 result: Kaggle run **9864895**, candidate **gemini-3.8-flash**, scalar result **1.0** (two correct labels out of two photos). This is an actual completed platform run. Evidence: photo_understanding_result.json. The two-example score must never be advertised as the PixelDDPM generator's accuracy or general model performance.

Author: Syed Zubair Hussain Shah. Sources and photographer credits: dataset rows and scikit-image documentation. Code: MIT; image source declarations are item-specific. DOI: not assigned. Dataset refresh: never/static sample.

```bash
kaggle benchmarks tasks push pixelforge-photo-understanding -f benchmarks/photo_understanding.py -d zubairhussain786/pixelforge-stock15-sample-training
```

Registering a task is not the same as running it or publishing a leaderboard. Select supported image-capable models explicitly before running; this can consume platform inference quota. Keep a private task private while the underlying dataset is private.
