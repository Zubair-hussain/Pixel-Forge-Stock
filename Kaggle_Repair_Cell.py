"""Recover the sample shard after Kaggle unpacks nested ZIPs."""
from pathlib import Path
import json
import shutil
import zipfile


def repair(root, search_roots):
    root = Path(root)
    dest = root / 'dataset/sample'
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / 'shard-00000.zip'
    if target.exists():
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None or not z.read('manifest.jsonl').strip():
                raise ValueError('Existing sample shard is corrupt or empty')
        return target
    expected = {'chelsea', 'coffee', 'rocket', 'grass', 'brick', 'gravel',
                'camera', 'hubble_deep_field', 'astronaut'}
    for search in map(Path, search_roots):
        for shard in search.rglob('shard-*.zip'):
            with zipfile.ZipFile(shard) as z:
                if 'manifest.jsonl' not in z.namelist():
                    continue
                rows = [json.loads(line) for line in z.read('manifest.jsonl').splitlines() if line.strip()]
                if len(rows) != 9 or {r.get('source_id') for r in rows} != expected:
                    continue
            shutil.copy2(shard, target)
            return target
        for manifest in search.rglob('manifest.jsonl'):
            rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
            if len(rows) != 9 or {r.get('source_id') for r in rows} != expected:
                continue
            paths = sorted({p for row in rows for p in row['paths'].values()})
            source = manifest.parent.resolve()
            assets = [(p, (source / p).resolve()) for p in paths]
            if any(not f.is_relative_to(source) or not f.is_file() for _, f in assets):
                continue
            temp = target.with_suffix('.repairing')
            with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
                z.write(manifest, 'manifest.jsonl')
                for name, path in assets:
                    z.write(path, name)
            temp.replace(target)
            return target
    raise FileNotFoundError('Sample assets missing. Attach pixelforge-stock15-sample-training under Add Input, then rerun setup.')



ROOT = Path('/kaggle/working/PixelForge')
print('Sample shard:', repair(ROOT, [Path('/kaggle/input'), ROOT]))
import os, subprocess, sys
os.chdir(ROOT)
subprocess.run([sys.executable, 'metadata.py', '--data', 'dataset/sample'], check=True)
