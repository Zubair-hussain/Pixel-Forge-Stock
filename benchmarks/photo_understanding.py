"""Separate two-photo vision-language task; not diffusion restoration accuracy."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import kaggle_benchmarks as kbench
from kaggle_benchmarks.content_types import images


def load_test_photos(root):
    root = Path(root)
    expected = {'camera': 'photographer', 'hubble_deep_field': 'deep_space'}
    for manifest in root.rglob('rows.jsonl'):
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        selected = [row for row in rows if row.get('split') == 'test' and row.get('source_id') in expected]
        if len(selected) != 2:
            continue
        result = []
        for row in selected:
            relative = row['paths']['original']
            data = None
            shard = manifest.parent / row['shard']
            if shard.is_file():
                with zipfile.ZipFile(shard) as archive:
                    data = archive.read(relative)
            else:
                for candidate in root.rglob(Path(relative).name):
                    if candidate.is_file():
                        raw = candidate.read_bytes()
                        if hashlib.sha256(raw).hexdigest() == row['original_sha256']:
                            data = raw
                            break
            if data is None or hashlib.sha256(data).hexdigest() != row['original_sha256']:
                break
            result.append((row['source_id'], expected[row['source_id']], data))
        if len(result) == 2:
            return result
    raise FileNotFoundError('Attach the PixelForge Stock15 sample dataset with its source images.')


@kbench.task(name='pixelforge-photo-understanding', description='Recognize two held-out photographic scenes; distinct from PixelDDPM restoration quality.')
def photo_understanding(llm) -> tuple[int, int]:
    """Author: Syed Zubair Hussain Shah. Two-example diagnostic, not a general vision benchmark."""
    samples = load_test_photos('/kaggle/input')
    passed = 0
    with tempfile.TemporaryDirectory() as temp:
        for source_id, expected, raw in samples:
            image = Path(temp) / (source_id + '.png')
            image.write_bytes(raw)
            with kbench.chats.new(source_id):
                response = llm.prompt(
                    'Identify the scene in this photograph. Reply with exactly one label: '
                    'photographer (a person holding a camera), deep_space (a field of galaxies), '
                    'or neither. Return only the label.',
                    image=images.from_path(str(image)),
                )
            answer = str(response).strip().lower().strip('` .\n').replace('-', '_')
            passed += int(answer == expected)
    return passed, len(samples)


if __name__ == '__main__':
    photo_understanding.run(kbench.llm)
