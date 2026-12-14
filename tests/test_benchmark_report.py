import json
from pathlib import Path
import tempfile
import unittest

from benchmark_report import build_report

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkReportTests(unittest.TestCase):
    def test_report_keeps_baseline_and_no_fabricated_accuracy(self):
        with tempfile.TemporaryDirectory() as temp:
            report = build_report(ROOT / 'evaluation_smoke/metrics.json', temp)
            self.assertIsNone(report['accuracy_percent'])
            self.assertIsNone(report['doi'])
            self.assertLess(report['model_minus_bicubic_psnr_db'], 0)
            self.assertTrue((Path(temp) / 'benchmark_by_task.csv').is_file())

    def test_nonfinite_scores_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'invalid.json'
            metrics = json.loads((ROOT / 'evaluation_smoke/metrics.json').read_text())
            metrics['mean_sample_psnr_db'] = float('nan')
            source.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                build_report(source, Path(temp) / 'out')

    def test_zero_coverage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'empty.json'
            metrics = json.loads((ROOT / 'evaluation_smoke/metrics.json').read_text())
            metrics['restoration_samples'] = 0
            source.write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'coverage'):
                build_report(source, Path(temp) / 'out')
