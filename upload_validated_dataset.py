"""Upload validated sample data privately, independently of pending GPU results."""
from pathlib import Path
import json
import shutil
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from metadata import run

source = Path('dataset/sample')
report = run(source)
assert report['unique_photo_rows'] == 9 and report['task_rows'] == 27
stage = Path('hf_dataset_upload')
stage.mkdir(exist_ok=True)
for name in ['shard-00000.zip', 'rows.csv', 'rows.jsonl', 'tasks.jsonl', 'validation.json', 'summary.json']:
    shutil.copy2(source / name, stage / name)
shutil.copy2('LICENSE.txt', stage / 'LICENSE.txt')
card = Path('hf_export_smoke/dataset/README.md').read_text(encoding='utf-8')
card = card.replace('license: other', 'license: other\nlicense_name: per-image-source-terms\nlicense_link: https://huggingface.co/datasets/zubairH123/PixelForge-Stock15-Smoke/blob/main/RIGHTS.md')
card = card.split('\nModel:')[0]
card += '\n\n## Training status\n\nThe new Kaggle GPU checkpoint and evaluation are pending retrieval. No new GPU benchmark is included in this dataset version.\n'
(stage / 'README.md').write_text(card, encoding='utf-8')
(stage / 'RIGHTS.md').write_text('# Source rights\n\nRights declarations are per row in rows.jsonl. CC0 and public-domain marks are distinct; the latter is a status indicator. These are upstream declarations, not a completed human rights review. LICENSE.txt applies to project source code, not all photographs.\n', encoding='utf-8')
api = HfApi()
assert api.whoami()['name'] == 'zubairH123', 'Unexpected account'
repo = 'zubairH123/PixelForge-Stock15-Smoke'
try:
    info = api.repo_info(repo, repo_type='dataset')
except RepositoryNotFoundError:
    pass
else:
    if not info.private:
        raise SystemExit('Existing destination is public; stop before changing it.')
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
commit = api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=str(stage), commit_message='Upload validated sample rows and photographic assets')
print('Private dataset uploaded:', commit.commit_url)
