"""Check release evidence, source syntax, static links and accidental credentials."""
import ast
import hashlib
import json
import re
import sys
import shutil
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metadata import run

class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for key in ['href', 'src']:
            link = attrs.get(key, '')
            if link and not link.startswith(('https:', 'http:', '#', 'mailto:')):
                assert (ROOT / 'docs' / link).is_file(), f'Missing page asset: {link}'

def main():
    for p in ROOT.rglob('*.py'):
        if '.git' not in p.parts:
            ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
    for p in ROOT.glob('*.ipynb'):
        for cell in json.loads(p.read_text(encoding='utf-8'))['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), str(p), 'exec')
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / 'sample'
        shutil.copytree(ROOT / 'dataset/sample', source)
        report = run(source)
    assert (report['unique_photo_rows'], report['image_assets'], report['task_rows']) == (9, 36, 27)
    assert report['split_counts'] == {'train': 6, 'validation': 1, 'test': 2}
    history = json.loads((ROOT / 'model_smoke.pt.json').read_text())
    assert history['device'] == 'cpu', 'Update benchmark docs for changed evidence'
    metrics = json.loads((ROOT / 'evaluation_smoke/metrics.json').read_text())
    assert metrics['mean_sample_psnr_db'] < metrics['mean_bicubic_psnr_db']
    html = (ROOT / 'docs/index.html').read_text(encoding='utf-8')
    Links().feed(html)
    assert 'application/ld+json' in html and 'name="description"' in html
    patterns = [r'KGAT_[A-Za-z0-9]{20,}', r'hf_[A-Za-z0-9]{25,}', r'gh[pousr]_[A-Za-z0-9]{25,}']
    for p in ROOT.rglob('*'):
        if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:
            continue
        if p.suffix in {'.py', '.md', '.html', '.json', '.ipynb', '.yml', '.txt', '.csv', '.jsonl'}:
            text = p.read_text(encoding='utf-8')
            assert not any(re.search(pattern, text) for pattern in patterns), f'Possible credential in {p}'
    manifest = ROOT / 'FILE_MANIFEST.json'
    if manifest.exists():
        for row in json.loads(manifest.read_text()):
            path = ROOT / row['path']
            assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], f'Changed artifact: {path}'
    print('PASS: sources, notebooks, sample assets, benchmark evidence, links, credential scan')

if __name__ == '__main__':
    main()
