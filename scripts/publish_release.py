"""Stage the documented sample and upload historical evidence as private HF repos."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT.parent / 'platform_release'
DOCS = ['DATASET_CARD.md', 'DATA_DICTIONARY.md', 'RIGHTS.md', 'BENCHMARKS.md', 'CITATION.cff', 'QUALITY.md', 'LICENSE.txt', 'KAGGLE_OVERVIEW.md', 'KAGGLE_DISCUSSION.md']

def prepare():
    kaggle = STAGE / 'kaggle'
    kaggle.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / 'dataset/sample').iterdir():
        if p.is_file(): shutil.copy2(p, kaggle / p.name)
    for name in ['README.md', *DOCS]: shutil.copy2(ROOT / name, kaggle / name)
    for name in ['Kaggle_Benchmarks.ipynb', 'benchmark_report.py']:
        shutil.copy2(ROOT / name, kaggle / name)
    for name in ['benchmark_summary.csv', 'benchmark_by_task.csv', 'benchmark_report.json', 'benchmark_chart.png']:
        shutil.copy2(ROOT / 'benchmark_report_output' / name, kaggle / name)
    shutil.copy2(ROOT / 'benchmarks/photo_understanding.py', kaggle / 'photo_understanding.py')
    shutil.copy2(ROOT / 'benchmarks/photo_understanding_result.json', kaggle / 'native_photo_understanding_result.json')
    shutil.copy2(ROOT / 'benchmarks/README.md', kaggle / 'NATIVE_BENCHMARK.md')
    shutil.copy2(ROOT / 'evaluation_smoke/metrics.json', kaggle / 'historical_cpu_metrics.json')
    shutil.copy2(ROOT / 'model_smoke.pt.json', kaggle / 'historical_cpu_training.json')
    shutil.copy2(ROOT / 'docs/assets/thumbnail.png', kaggle / 'dataset-cover.png')
    with zipfile.ZipFile(kaggle / 'PixelForge_Stock15_Complete.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.rglob('*'):
            if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts:
                z.write(p, p.relative_to(ROOT))
    original = ROOT.parent / 'kaggle_upload/dataset-metadata.json'
    meta = json.loads(original.read_text())
    meta.update(isPrivate=True, image='dataset-cover.png', keywords=['computer vision', 'deep learning'], expectedUpdateFrequency='never', userSpecifiedSources='scikit-image example photographs: https://scikit-image.org/docs/stable/api/skimage.data.html\nSource: https://github.com/Zubair-hussain/Pixel-Forge-Stock')
    meta['description'] = (ROOT / 'KAGGLE_OVERVIEW.md').read_text(encoding='utf-8')
    descriptions = {
        'benchmark_summary.csv': {'measurement': 'Recorded metric name.', 'value': 'Measured historical CPU result.', 'unit': 'PSNR in dB or mean squared error.', 'preferred_direction': 'Whether larger or smaller is preferred.', 'evidence_scope': 'Historical CPU smoke run, not a new GPU result.'},
        'benchmark_by_task.csv': {'task': 'Instruction task type.', 'noise_mse': 'Historical held-out noise-prediction MSE; not accuracy.', 'preferred_direction': 'Smaller noise MSE is preferred.', 'evidence_scope': 'Historical CPU smoke run, not a new GPU result.'},
    }
    for filename, fields in descriptions.items():
        meta['resources'].append({'path': filename, 'description': 'Historical benchmark report; see BENCHMARKS.md for test coverage and limits.', 'schema': {'fields': [{'name': key, 'type': 'number' if key in ['value', 'noise_mse'] else 'string', 'description': value} for key, value in fields.items()]}})
    (kaggle / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    for kind in ['dataset', 'model']:
        folder = STAGE / 'huggingface' / kind
        shutil.copytree(ROOT / 'hf_export_smoke' / kind, folder, dirs_exist_ok=True)
        for name in DOCS: shutil.copy2(ROOT / name, folder / name)
        for name in ['train.py', 'infer.py', 'evaluate.py', 'metadata.py', 'export_hf.py', 'build_stock.py', 'repair_sample.py', 'requirements.txt']:
            shutil.copy2(ROOT / name, folder / name)
        shutil.copytree(ROOT / 'evaluation_smoke', folder / 'historical_cpu_evaluation', dirs_exist_ok=True)
        shutil.copy2(ROOT / 'model_smoke.pt.json', folder / 'historical_cpu_training.json')
        card = (folder / 'README.md').read_text(encoding='utf-8')
        if kind == 'dataset':
            card = card.replace('license: other', 'license: other\nlicense_name: per-image-source-terms\nlicense_link: https://huggingface.co/datasets/zubairH123/PixelForge-Stock15-Smoke/blob/main/RIGHTS.md')
            card = card.replace('tags: [computer-vision, photography, super-resolution, diffusion, open-data]', 'tags: [image, computer-vision, photography, image-restoration, super-resolution, diffusion, open-data]')
        card += '\n\n## Historical CPU evidence\n\nThe bundled weights and evaluation are from the historical **CPU smoke run**: 36 steps, 64 x 64, 6 training photos. Model PSNR is 8.53 dB versus 40.91 dB for bicubic input; the model is worse than baseline. Noise MSE is 0.4390 across six held-out tasks from two photos. These are not new Kaggle GPU results. No completed GPU output has been retrieved for this release.\n\nRead BENCHMARKS.md, historical_cpu_training.json and historical_cpu_evaluation/ for raw evidence. See DATA_DICTIONARY.md for all fields, DATASET_CARD.md for construction and bias, and RIGHTS.md for per-source terms. Nine sources, 36 assets, 27 tasks; not 15 GB. No production readiness or 10/10 rating is claimed.\n\nSource: https://github.com/Zubair-hussain/Pixel-Forge-Stock . Project: https://zubair-hussain.github.io/Pixel-Forge-Stock/ .\n'
        (folder / 'README.md').write_text(card, encoding='utf-8')
    print('Staged release:', STAGE, flush=True)

def upload():
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    api = HfApi()
    assert api.whoami()['name'] == 'zubairH123', 'Unexpected HF account'
    for kind, slug in [('dataset', 'PixelForge-Stock15-Smoke'), ('model', 'PixelForge-StockMini-Smoke')]:
        rid = 'zubairH123/' + slug
        try: info = api.repo_info(rid, repo_type=kind)
        except RepositoryNotFoundError: pass
        else:
            if not info.private: raise SystemExit('Destination already public: ' + rid)
        api.create_repo(rid, repo_type=kind, private=True, exist_ok=True)
        commit = api.upload_folder(repo_id=rid, repo_type=kind, folder_path=str(STAGE / 'huggingface' / kind), commit_message='Add documented sample and historical CPU benchmark evidence')
        print('Uploaded private', kind, commit.commit_url, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upload-hf', action='store_true')
    args = parser.parse_args()
    prepare()
    if args.upload_hf: upload()
