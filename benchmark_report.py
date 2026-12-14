"""Build a report from measured historical metrics, without inventing accuracy."""
import argparse
import csv
import json
import math
from pathlib import Path


def build_report(metrics_path, out):
    metrics_path, out = Path(metrics_path), Path(out)
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    for key in ['mean_sample_psnr_db', 'mean_bicubic_psnr_db', 'mean_noise_mse']:
        if not isinstance(metrics.get(key), (float, int)) or not math.isfinite(metrics[key]):
            raise ValueError('Missing or non-finite metric: ' + key)
    if metrics['restoration_samples'] <= 0 or metrics['test_task_rows'] <= 0:
        raise ValueError('Measured test coverage is required')
    report = {
        'author': 'Syed Zubair Hussain Shah',
        'dataset': 'zubairhussain786/pixelforge-stock15-sample-training',
        'evidence_scope': 'historical bundled CPU smoke run; not a new Kaggle GPU result',
        'accuracy_percent': None,
        'accuracy_note': 'No classification accuracy was measured; noise MSE is not accuracy.',
        'doi': None,
        'license': 'MIT for software; individual photo source declarations apply',
        'expected_update_frequency': 'never; static sample',
        'model_minus_bicubic_psnr_db': metrics['mean_sample_psnr_db'] - metrics['mean_bicubic_psnr_db'],
        'metrics': metrics,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'benchmark_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (out / 'benchmark_summary.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['measurement', 'value', 'unit', 'preferred_direction', 'evidence_scope'])
        for label, key, unit, direction in [
            ('model_restoration_psnr', 'mean_sample_psnr_db', 'dB', 'higher'),
            ('bicubic_input_psnr', 'mean_bicubic_psnr_db', 'dB', 'higher'),
            ('held_out_noise_mse', 'mean_noise_mse', 'MSE', 'lower'),
        ]:
            writer.writerow([label, metrics[key], unit, direction, report['evidence_scope']])
    with (out / 'benchmark_by_task.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['task', 'noise_mse', 'preferred_direction', 'evidence_scope'])
        for task, value in metrics['noise_mse_by_task'].items():
            writer.writerow([task, value, 'lower', report['evidence_scope']])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--metrics', default='evaluation_smoke/metrics.json')
    parser.add_argument('--out', default='benchmark_report')
    args = parser.parse_args()
    print(json.dumps(build_report(args.metrics, args.out), indent=2))
