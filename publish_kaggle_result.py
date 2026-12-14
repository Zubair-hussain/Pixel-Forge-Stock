"""Publish the completed GPU run as private HF repositories; never publish tokens."""
import json
from pathlib import Path
from huggingface_hub import HfApi

root = Path('kaggle_results')
histories = list(root.rglob('model_smoke_kaggle.pt.json'))
if len(histories) != 1:
    raise SystemExit('Download exactly one completed Kaggle GPU run first.')
history = json.loads(histories[0].read_text())
if history.get('device') != 'cuda':
    raise SystemExit('Refusing to label a non-CUDA checkpoint as GPU trained.')
exports = list(root.rglob('hf_export_smoke_kaggle'))
if len(exports) != 1:
    raise SystemExit('Expected one completed Hugging Face export.')
api = HfApi()
if api.whoami()['name'] != 'zubairH123':
    raise SystemExit('Unexpected Hugging Face account.')
for kind, slug, subdir in [
    ('dataset', 'PixelForge-Stock15-Smoke', 'dataset'),
    ('model', 'PixelForge-StockMini-Smoke', 'model'),
]:
    folder = exports[0] / subdir
    card = folder / 'README.md'
    text = card.read_text(encoding='utf-8')
    if kind == 'dataset' and 'license_name:' not in text:
        text = text.replace('license: other', 'license: other\nlicense_name: per-image-source-terms\nlicense_link: https://huggingface.co/datasets/zubairH123/PixelForge-Stock15-Smoke/blob/main/RIGHTS.md')
        (folder / 'RIGHTS.md').write_text(
            '# Source rights\n\nPhoto rights are declared per item in rows.jsonl '
            '(license, license_url, creator, landing_url and rights_review). '
            'CC0 and public-domain status marks are distinct. These are upstream '
            'declarations, not a new license grant or completed human review. '
            'LICENSE.txt covers project source code only.\n', encoding='utf-8')
    if kind == 'model':
        text += '\n## GPU run\n\nTrained on Kaggle with CUDA. Run history is in gpu_training_run.json. '
        text += 'Sample training only: 9 source photos in the dataset, with 6 training sources.\n'
        (folder / 'gpu_training_run.json').write_text(json.dumps(history, indent=2))
    card.write_text(text, encoding='utf-8')
    repo = 'zubairH123/' + slug
    try:
        existing = api.repo_info(repo, repo_type=kind)
    except Exception as exc:
        from huggingface_hub.errors import RepositoryNotFoundError
        if not isinstance(exc, RepositoryNotFoundError):
            raise
    else:
        if not existing.private:
            raise SystemExit(f'{repo} is already public; choose a separate private destination.')
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    result = api.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(folder),
                               commit_message='Add evaluated Kaggle GPU sample run')
    print(kind, repo, result.commit_url)
