"""Prepare public-ready model and dataset repositories. Upload only on explicit request."""
import argparse,json,os,shutil
from pathlib import Path
import torch
from safetensors.torch import save_file
from metadata import run
from train import PixelDDPM

def link_or_copy(s,d):
 if d.exists(): d.unlink()
 try: os.link(s,d)
 except OSError: shutil.copy2(s,d)

def main(a):
 src=Path(a.data).resolve(); out=Path(a.out).resolve(); m=out/'model'; d=out/'dataset'; m.mkdir(parents=True,exist_ok=True);d.mkdir(parents=True,exist_ok=True)
 report=run(src); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model=PixelDDPM();model.load_state_dict(ck['model']);save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(m/'model.safetensors'))
 config={'architecture':'PixelDDPM','resolution':ck['size'],'diffusion_steps':ck['steps'],'parameters':sum(p.numel() for p in model.parameters()),'vocab_size':2048,'tokenizer':'BLAKE2b word hashing','library':'custom PyTorch','author':'Syed Zubair Hussain Shah','training_scope':a.scope,'dataset_id':a.dataset_id,'dataset_photo_count':report['unique_photo_rows']}
 (m/'config.json').write_text(json.dumps(config,indent=2));(m/'training_history.json').write_text(json.dumps(ck['history'],indent=2))
 for name in ['train.py','infer.py','evaluate.py','requirements.txt','LICENSE.txt']:
  shutil.copy2(Path(__file__).parent/name,m/name)
 for name in ['build_stock.py','metadata.py','export_hf.py','requirements.txt','LICENSE.txt']:
  shutil.copy2(Path(__file__).parent/name,d/name)
 for p in list(src.glob('shard-*.zip'))+[src/'rows.jsonl',src/'rows.csv',src/'tasks.jsonl',src/'validation.json',src/'summary.json']:
  if p.exists():link_or_copy(p,d/p.name)
 ev=Path(a.evaluation)/'metrics.json' if a.evaluation else None
 if ev and ev.exists():shutil.copy2(ev,m/'metrics.json')
 metrics=json.loads(ev.read_text()) if ev and ev.exists() else None
 (d/'README.md').write_text(f'''---
license: other
language: [en]
task_categories: [image-to-image, text-to-image]
tags: [computer-vision, photography, super-resolution, diffusion, open-data]
pretty_name: PixelForge Stock-15
---
# PixelForge Stock-15 ({a.scope})
Curated by **Syed Zubair Hussain Shah**. Hugging Face: https://huggingface.co/zubairH123 . GitHub: https://github.com/Zubair-hussain . The curator is not the photographer; underlying creators and license records are in `rows.jsonl`.

{report['unique_photo_rows']} photographic source rows; {report['image_assets']} image assets; {report['task_rows']} instruction rows. Compressed shard bytes: {report['compressed_shard_bytes']}. Target 15 GB reached: {report['target_15gb_met']}.

Original photos and mechanically downsampled derivatives, not AI-generated scene targets. Per-row rights declarations are CC0 or public-domain mark; verify upstream rights, AI-origin labels, personal rights and source terms before redistribution. The repository is marked `other` because rights are item-specific. The code is MIT. A public-domain mark is a status indicator, not a license grant. No claim of independent human review.

Use `rows.jsonl` or `rows.csv` for photo details and `tasks.jsonl` for instruction pairs. Open shard ZIPs with Python `zipfile`. Train, validation and test are grouped by source scene; near-duplicate leakage is not ruled out. Captions are upstream titles/tags or curated sample captions, not validated dense annotations. This is a ZIP/JSONL release, not a native Hugging Face image viewer dataset.

Model: https://huggingface.co/{a.model_id}
''')
 (m/'README.md').write_text(f'''---
license: mit
pipeline_tag: image-to-image
tags: [pytorch, diffusion, image-restoration, text-to-image]
---
# PixelForge Stock-Mini ({a.scope})
Created by **Syed Zubair Hussain Shah** (https://huggingface.co/zubairH123).

Custom pixel-space conditional DDPM. {config['parameters']:,} parameters; {ck['size']}×{ck['size']} resolution; {ck['steps']} diffusion steps. Trained using photographic targets from {a.dataset_id}. Not Google Nano Banana and not compatible with Diffusers AutoPipeline or hosted inference by default. The smoke checkpoint is experimental and not suitable for production.

## Use locally
```bash
pip install -r requirements.txt
python infer.py --checkpoint model.safetensors --prompt "Restore photographic detail" --source photo.jpg --out result.png
```
The text prompt can include a description of the source photo. Generation without `--source` is experimental.

## Evaluation
{json.dumps(metrics,indent=2) if metrics else 'No evaluation report supplied.'}

Metrics are task-specific and do not establish general image quality. The training script and configuration are public in this repository.
''')
 print('Prepared',d,m)
 if a.upload:
  if not a.rights_reviewed:raise SystemExit('Before upload, inspect all photo rights and content, then pass --rights-reviewed.')
  if a.scope=='full' and not report['target_15gb_met']:raise SystemExit('Full release is under 15 GB. Use --scope partial with separate repo names or collect more.')
  from huggingface_hub import HfApi
  api=HfApi(token=os.environ.get('HF_TOKEN'));api.whoami()
  for repo,kind,folder in [(a.dataset_id,'dataset',d),(a.model_id,'model',m)]:
   api.create_repo(repo,repo_type=kind,private=not a.public,exist_ok=True)
   api.upload_folder(repo_id=repo,repo_type=kind,folder_path=str(folder),commit_message='Publish PixelForge '+a.scope)
   if a.public:api.update_repo_settings(repo_id=repo,repo_type=kind,private=False)
   print('Uploaded',repo,kind)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--evaluation');p.add_argument('--out',default='hf_export');p.add_argument('--scope',choices=['smoke','partial','full'],default='smoke');p.add_argument('--dataset-id',default='zubairH123/PixelForge-Stock15');p.add_argument('--model-id',default='zubairH123/PixelForge-StockMini');p.add_argument('--upload',action='store_true');p.add_argument('--public',action='store_true');p.add_argument('--rights-reviewed',action='store_true');main(p.parse_args())
