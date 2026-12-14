"""Regenerate the release inventory after reviewed source changes."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = []
for path in sorted(root.rglob('*')):
    if not path.is_file() or any(p in path.parts for p in ['.git', '__pycache__', 'node_modules', '.venv']):
        continue
    if path.name == 'FILE_MANIFEST.json':
        continue
    rows.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
(root / 'FILE_MANIFEST.json').write_bytes((json.dumps(rows, indent=2) + '\n').encode('utf-8'))
print('Inventoried', len(rows), 'release files plus manifest')
