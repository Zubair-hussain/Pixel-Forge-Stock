from pathlib import Path
import tempfile
import unittest
import zipfile
from repair_sample import repair
from metadata import run

ROOT = Path(__file__).resolve().parents[1]

class RepairTests(unittest.TestCase):
    def test_kaggle_unpacked_shard_preserves_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / 'input'
            source.mkdir()
            with zipfile.ZipFile(ROOT / 'dataset/sample/shard-00000.zip') as z:
                z.extractall(source)
            shard = repair(base / 'work', [source])
            report = run(shard.parent)
            self.assertEqual(report['unique_photo_rows'], 9)
            self.assertEqual(report['task_rows'], 27)
            self.assertEqual(repair(base / 'work', [source]), shard)

    def test_missing_input_is_actionable(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, 'Attach'):
                repair(Path(temp) / 'work', [Path(temp) / 'input'])

if __name__ == '__main__':
    unittest.main()
