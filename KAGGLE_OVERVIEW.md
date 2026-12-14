# PixelForge Stock-15: Restore. Compare. Reproduce.

A small photographic dataset for image restoration, super resolution and conditional diffusion experiments. Start with a transparent baseline, inspect the source trail, and share a reproducible result.

## Author and dataset

**Dataset curator and model project author: Syed Zubair Hussain Shah.**

- Kaggle: [zubairhussain786](https://www.kaggle.com/zubairhussain786)
- Hugging Face: [zubairH123](https://huggingface.co/zubairH123)
- GitHub: [Zubair-hussain](https://github.com/Zubair-hussain/Pixel-Forge-Stock)
- [Project website](https://zubair-hussain.github.io/Pixel-Forge-Stock/)

The curator is not the photographer. Original creators and upstream sources remain recorded in each dataset row.

| Dataset detail | Actual release |
| --- | --- |
| Source photographs/textures | 9, from scikit-image sample data |
| Image assets | 36 RGB PNG originals and derived stages |
| Instruction tasks | 27: caption-to-image, refinement and super resolution |
| Source-level splits | 6 train / 1 validation / 2 test |
| Compressed image shard | 6,088,989 bytes (about 6.09 MB) |
| Collection scope | Sample edition; **not a 15 GB release** |

Captions are short manually assigned descriptions. Targets are photographic crops; lower-detail inputs are mechanically downsampled derivatives, not independently photographed stages. This is a convenience sample, not a representative stock-photo corpus. Exact IDs are unique; near-duplicate leakage has not been independently audited.

## Code: run, inspect and reproduce

- [Benchmark report notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-benchmarks-and-dataset-guide): tables, charts, per-task results and downloadable report files. CPU-only; no training needed.
- [GPU training notebook](https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-gpu-training): validate the dataset, train, evaluate and export. Requires a GPU. A queued run is not evidence of completed training.
- [Source and commands](https://github.com/Zubair-hussain/Pixel-Forge-Stock): PyTorch train/evaluate/export scripts and a recovery loader for Kaggle-unpacked shards.

Open the notebook links above or use the dataset's Code tab. Both notebooks attach this dataset. Save a version with output files after an interactive run to make its results downloadable.

```bash
python metadata.py --data dataset/sample
python train.py --data dataset/sample --out model_sample.pt --size 64 --batch 6 --epochs 12 --max-steps 36
python evaluate.py --data dataset/sample --checkpoint model_sample.pt --out evaluation_sample --max-samples 4 --seed 123
```

## Benchmarks: historical CPU smoke run

**These measurements describe the bundled CPU checkpoint, not a completed new Kaggle GPU run.** Configuration: 415,395 parameters, 36 optimization steps, 64 x 64 resolution, six training sources, evaluation seed 123, 25-step DDIM evaluation sampling.

| Measurement | Result | Interpretation |
| --- | --- | --- |
| Model restoration PSNR | 8.5304 dB | Higher is better |
| Bicubic input PSNR | 40.9057 dB | Higher is better; stronger here |
| Mean held-out noise MSE | 0.439029 | Lower is better; not accuracy |
| Caption-to-image noise MSE | 0.442795 | Two test tasks |
| Refinement noise MSE | 0.347294 | Two test tasks |
| Super-resolution noise MSE | 0.526999 | Two test tasks |
| Test coverage | 2 photos, 6 tasks | Four restoration comparisons |

**The model is worse than the bicubic baseline.** PSNR measures pixel similarity, not perception or semantic correctness. Noise-prediction MSE is not an accuracy percentage. No classification accuracy, FID, human-preference score or Nano Banana comparison was measured. There is no honest single "accuracy %" to report for this experiment.

Raw evidence: historical_cpu_metrics.json, historical_cpu_training.json, BENCHMARKS.md and the comparison images in the complete package. The separate benchmark notebook exports benchmark_summary.csv, benchmark_by_task.csv and benchmark_report.json. A notebook report does not constitute a registered task or a leaderboard score in Kaggle's separate Benchmarks product.

### Separate native benchmark: photo understanding

A separate [native Kaggle benchmark task](https://www.kaggle.com/benchmarks/tasks/zubairhussain786/pixelforge-photo-understanding) uses the two held-out photos to test a candidate vision-language model's scene recognition. It scores the fraction correct over two examples, between 0 and 1. This is a tiny diagnostic, not the diffusion generator's image quality, and no score is claimed before a model run completes. Its source, author, citation and method are documented in benchmarks/README.md. This task is distinct from the historical PSNR/MSE report above.

Verified version-2 result: **gemini-3.8-flash scored 1.0, or 2 correct labels out of 2 source photos**, in Kaggle run 9864895. This tiny, public, fixed-example diagnostic is not evidence of general accuracy, diffusion-model quality or Nano Banana parity. The platform result is retained in native_photo_understanding_result.json.

## Dataset files and provenance

rows.csv and rows.jsonl contain scene IDs, captions, creators, providers, source/landing URLs, source rights declarations, dimensions, original/pixel SHA-256 hashes, shard paths, instructions and per-asset metadata. tasks.jsonl has one instruction pair per row. DATA_DICTIONARY.md defines every field. shard-00000.zip contains the images and its manifest.

CRC, image decoding, original hashes, unique scene IDs, split membership and task references are checked mechanically. This is not a human content or rights audit. Do not treat generated detail as factual.

## DOI Citation and recommended citation

**DOI: not assigned.** No DOI has been minted or verified for this release. Do not use a fabricated DOI. Cite the dataset URL, version and exact source commit instead; CITATION.cff is supplied.

> Shah, Syed Zubair Hussain. PixelForge Stock-15: Photography Sample and Diffusion Research Pipeline. Sample edition. Kaggle dataset: zubairhussain786/pixelforge-stock15-sample-training. Include the version and access date used.

```bibtex
@misc{shah_pixelforge_stock15,
  author = {Shah, Syed Zubair Hussain},
  title = {PixelForge Stock-15: Photography Sample and Diffusion Research Pipeline},
  howpublished = {Kaggle dataset},
  url = {https://www.kaggle.com/datasets/zubairhussain786/pixelforge-stock15-sample-training},
  note = {Sample edition; cite the version and source commit used. DOI not assigned.}
}
```

Also preserve the original photo credits in rows.jsonl. Source documentation: [scikit-image sample photography](https://scikit-image.org/docs/stable/api/skimage.data.html).

## License

**Other (specified in description).** Project software is MIT. Individual photographs carry their own upstream CC0 or public-domain declarations in rows.jsonl. Public Domain Mark indicates a stated status; it is not a new license grant. The MIT code license does not relicense the photos.

Privacy, publicity, trademark and other rights may still apply. No complete human rights review or blanket commercial clearance is claimed. RIGHTS.md explains the distinctions. The cover is user-supplied promotional artwork, not a training sample or model output; no additional reuse grant for that artwork is provided.

## Expected Update Frequency

**Never / static research sample.** No scheduled data refresh or full-scale training release is promised. Provenance corrections and documented benchmark improvements may be released as separate versions when available. The full acquisition target remains separate from this sample.

## Community challenge: can you improve the baseline?

Try a stronger restoration baseline, improve the sampling procedure, or audit a source attribution. Share your notebook link, source version, seed, device, preprocessing, PSNR and the matching bicubic score. Keep all derivatives of a photo in one split. Negative results are welcome when they are reproducible.

This is an independent project, not affiliated with Google or Nano Banana. No head-to-head evaluation or equivalent capability is claimed. Search terms: photography dataset, image restoration benchmark, super resolution, conditional diffusion, PyTorch research.
