# PixelForge Stock-15 — 2027 research edition

**Dataset curator and model project author:** Syed Zubair Hussain Shah

- Hugging Face: https://huggingface.co/zubairH123
- Kaggle: https://www.kaggle.com/zubairhussain786
- GitHub: https://github.com/Zubair-hussain

Independent, experimental photographic image generation and progressive refinement benchmark. Not affiliated with Google or Nano Banana. No AI-generated scene targets in the bundled sample. Original photographers retain their attribution; curation does not imply authorship of their photographs.

## What is actually included

- `dataset/sample/`: nine real photographic source samples from scikit-image (including textures and grayscale photos), 36 image assets, 27 tasks, CSV/JSONL row details, validation report. Original sample arrays are re-encoded as RGB PNG, not original camera files. Six training sources, one validation source, two held-out test sources. Only 6.09 MB compressed image shards; **not 15 GB**.
- `model_smoke.pt`: actually trained 36 optimization steps at 64×64, on the six training sources. `model_smoke.pt.json`: history. `evaluation_smoke/`: six held-out task scores and four sampled restoration comparisons. Model restoration PSNR is ~8.53 dB vs ~40.91 dB bicubic input; model is worse than baseline. No full-scale accuracy claim.
- `hf_export_smoke/`: local Hugging Face model and dataset repository layouts, model.safetensors, config, model/dataset cards, evaluation and source. No remote uploads were performed.
- `Kaggle_Pipeline.ipynb`: sequential acquisition, validation, GPU training, testing, export and optional publishing.
- `build_stock.py`: Openverse acquisition targeting 15 decimal GB of compressed shards, 50 search categories, exact pixel-hash deduplication and source-level splits. `metadata.py`, `train.py`, `evaluate.py`, `infer.py`, `export_hf.py`: end-to-end pipeline. `make_sample.py`: optional offline sample rebuild (requires scikit-image).

## Dataset row schema
`rows.jsonl` stores scene ID, split, category, caption, caption origin, provider, photographer, upstream source and landing URLs, declared license and license URL, source ID, dimensions, original and decoded pixel hashes, shard name, paths, instructions, and per-asset width/height/format/byte length/hash. `rows.csv` is a flattened representation with JSON nested fields. `tasks.jsonl` contains one row per image-generation or refinement task with input/target paths and text. Each unique image has an original, 256/768px target crop, basic low-resolution enlargement and intermediate enlargement. These are mechanically downsampled, not separately photographed detail stages. Original source scene stays within one split; near-duplicate leakage is not ruled out. No pixel segmentation or localized semantic editing labels are claimed.

## Run on Kaggle
1. Upload this ZIP as a private Kaggle dataset, create a notebook, attach the ZIP, enable Internet, select a GPU. Extract to `/kaggle/working/PixelForge` (see notebook). Keep sufficient space for dataset, caches, weights and export (25–35 GB recommended; may need multiple sessions or external storage). The export tries hardlinks to avoid duplicating shards on the same filesystem.
2. Run the smoke workflow or set the notebook to full mode. Full acquisition needs live access to Openverse and upstream files, which was blocked in the creation environment. Rates, available images and notebook quotas can stop collection before 15 GB. Resume using the same output folder; keep shards via persistent storage or Kaggle output versions. Do not report a 15 GB dataset unless `validation.json` confirms the target.
3. Review source licenses, image content, source terms and actual photo origin before public release. Openverse metadata is not a guarantee. Remove incorrectly labeled, AI-generated, restricted or sensitive material. Exact duplicates are checked, near duplicates require further review. CC0/public-domain status may not cover privacy, publicity or trademarks. Full release uses `license: other` with per-row declarations. The source code is MIT.

```bash
pip install -r requirements.txt
python build_stock.py --out dataset/full --target-gb 15 --size 768 --shard-scenes 128 --pages 30 --derived
python metadata.py --data dataset/full
python train.py --data dataset/full --out model_full.pt --size 128 --batch 8 --epochs 20
python evaluate.py --data dataset/full --checkpoint model_full.pt --out evaluation_full --max-samples 32
python export_hf.py --data dataset/full --checkpoint model_full.pt --evaluation evaluation_full --scope full --out hf_export_full
```

The 768px targets are downsampled to 128px for the compact pixel-space model. Lower `--size` / `--batch` if memory is insufficient. The current architecture is a small conditional diffusion research baseline, not a high-resolution commercial generator. Training loss is noise prediction MSE, not accuracy. Evaluation reports held-out noise MSE and sampled PSNR against bicubic; no FID or semantic accuracy claim. Full training duration depends on dataset and GPU. No full training or acquisition performed here.

## Publish dataset and model to Hugging Face
Create a write-enabled token at https://huggingface.co/settings/tokens. Add `HF_TOKEN` to Kaggle Secrets; never commit it or print it. Set via `os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')` in Kaggle. Run after confirming the rights review:

```bash
python export_hf.py --data dataset/full --checkpoint model_full.pt --evaluation evaluation_full --scope full --out hf_export_full --dataset-id zubairH123/PixelForge-Stock15 --model-id zubairH123/PixelForge-StockMini --upload --public --rights-reviewed
```

This creates/uploads both repos and makes them public. Omit `--public` for new private repositories. Use distinct `-Smoke` or `-Partial` repo names with corresponding scope for incomplete releases. Exported model uses safetensors, config, public training and inference source, model card and metrics. The dataset repo uses ZIP shards and JSONL/CSV manifests, not native Parquet viewer. Public links are proposed until upload succeeds. To publish dataset on Kaggle, upload the exported dataset folder (shards + manifests + README), with title `PixelForge Stock-15: Real-World Image Generation & Refinement (2027)` and accurate actual size. Check platform quotas.

## Publish source to GitHub
Create an empty public repo at https://github.com/new, named `PixelForge-Stock15`. From a fresh copy of the package, run:

```bash
git init
git add README.md LICENSE.txt requirements.txt *.py Kaggle_Pipeline.ipynb .gitignore
git commit -m "Release PixelForge Stock-15 training and dataset pipeline"
git branch -M main
git remote add origin https://github.com/Zubair-hussain/PixelForge-Stock15.git
git push -u origin main
```

Do not commit dataset shards or tokens to ordinary Git. Hugging Face hosts weights and data. Public source is also included in HF export. Set repo visibility through GitHub's UI if needed.

## Sources
- scikit-image sample photography documentation: https://scikit-image.org/docs/stable/api/skimage.data.html
- Openverse API: https://api.openverse.org/v1/
- Additional stock source for future manual review (not downloaded or included): https://huggingface.co/datasets/KoalaAI/StockImages-CC0
- Hugging Face uploads: https://huggingface.co/docs/huggingface_hub/main/en/guides/upload
