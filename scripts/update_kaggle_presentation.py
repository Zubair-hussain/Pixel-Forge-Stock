"""Apply staged dataset documentation and native benchmark provenance."""
from pathlib import Path
from headless_kaggle import install_guard
install_guard()
from google.protobuf.field_mask_pb2 import FieldMask
from kaggle import api
from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
    ApiBenchmarkTaskCitation, ApiBenchmarkTaskSlug, ApiUpdateBenchmarkTaskRequest,
    ApiGetBenchmarkTaskRequest,
)

ROOT = Path(__file__).resolve().parents[1]
stage = ROOT.parent / 'platform_release/kaggle'
api.dataset_metadata_update('zubairhussain786/pixelforge-stock15-sample-training', str(stage))
print('Updated dataset author, benchmarks, citation, license and update frequency.', flush=True)

request = ApiUpdateBenchmarkTaskRequest()
request.slug = ApiBenchmarkTaskSlug()
request.slug.owner_slug = 'zubairhussain786'
request.slug.task_slug = 'pixelforge-photo-understanding'
request.description = (ROOT / 'benchmarks/README.md').read_text(encoding='utf-8')
request.description += '\n\n## Dataset and code\n\nDataset: https://www.kaggle.com/datasets/zubairhussain786/pixelforge-stock15-sample-training . Restoration report: https://www.kaggle.com/code/zubairhussain786/pixelforge-stock15-benchmarks-and-dataset-guide . The measured two-photo classification result is documented above; it does not measure PixelDDPM restoration quality.\n'
request.tags = ['computer vision', 'deep learning']
request.provenance_sources = 'Author: Syed Zubair Hussain Shah. Source images: scikit-image camera and hubble_deep_field, two held-out source scenes from PixelForge Stock15 sample. Scene hashes and source terms are in dataset rows. Source code: https://github.com/Zubair-hussain/Pixel-Forge-Stock . DOI not assigned.'
request.citations = []
for title, url in [
    ('PixelForge Stock15 sample dataset; Syed Zubair Hussain Shah', 'https://www.kaggle.com/datasets/zubairhussain786/pixelforge-stock15-sample-training'),
    ('Source code and versioned citation file', 'https://github.com/Zubair-hussain/Pixel-Forge-Stock/blob/main/CITATION.cff'),
    ('scikit-image sample photo source documentation', 'https://scikit-image.org/docs/stable/api/skimage.data.html'),
]:
    citation = ApiBenchmarkTaskCitation()
    citation.title, citation.url = title, url
    request.citations.append(citation)
request.update_mask = FieldMask(paths=['description', 'tags', 'provenance_sources', 'citations'])
with api.build_kaggle_client() as client:
    response = client.benchmarks.benchmark_tasks_api_client.update_benchmark_task(request)
    if response.invalid_tags:
        raise ValueError('Rejected benchmark tags: ' + str(response.invalid_tags))
    query = ApiGetBenchmarkTaskRequest()
    query.slug = request.slug
    task = client.benchmarks.benchmark_tasks_api_client.get_benchmark_task(query)
    assert 'Syed Zubair Hussain Shah' in task.description
    assert len(task.citations) == 3
    print('Native benchmark description, author provenance and three citations verified.', flush=True)
