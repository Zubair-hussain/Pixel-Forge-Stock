# Benchmarks and their limits

## Historical bundled CPU smoke run

Evidence: model_smoke.pt.json, hf_export_smoke/model/training_history.json, evaluation_smoke/metrics.json and evaluation_smoke/per_task.jsonl. These are existing package results, not a newly executed Kaggle GPU benchmark.

| Configuration | Value |
| --- | --- |
| Device | CPU |
| Model | Conditional PixelDDPM, 415,395 parameters |
| Resolution | 64 × 64 |
| Optimization steps | 36 |
| Training sources | 6 |
| Test coverage | 2 source photos, 6 task rows |
| Restoration comparisons | 4 |
| Evaluation seed | 123 |
| Evaluation sampler | 25-step deterministic DDIM subsampling |

| Metric | Measured value | Interpretation |
| --- | --- | --- |
| Mean noise MSE | 0.4390293459 | Lower is better; not accuracy |
| Text-to-image noise MSE | 0.4427951425 | Two test tasks |
| Refinement noise MSE | 0.3472939879 | Two test tasks |
| Super-resolution noise MSE | 0.5269989073 | Two test tasks |
| Model restoration PSNR | 8.5304039048 dB | Higher is better |
| Bicubic input PSNR | 40.9056836559 dB | Higher is better; stronger here |

The model is worse than the baseline. PSNR measures pixel similarity, not perceptual quality or semantic correctness. This tiny test cannot establish generalization. No FID, human preference, accuracy percentage or 10/10 quality score is asserted. infer.py uses a full DDPM sampler that differs from evaluation; compare like-for-like settings.

## New Kaggle GPU run

[Submitted notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-gpu-training). No completed new output has been retrieved for this release. Queued status and empty output are not training evidence. Future results must include checkpoint, CUDA history, evaluation metrics, per-task results, comparisons and source version, labeled smoke, partial or full using measured data size.

```bash
python evaluate.py --data dataset/sample --checkpoint model_smoke.pt --out evaluation_repeat --max-samples 4 --seed 123
```

Hardware and dependency versions can change numerical results. Preserve raw metrics and compare identical scenes and preprocessing. Always include the bicubic baseline.
