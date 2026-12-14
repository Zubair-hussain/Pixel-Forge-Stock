# Dataset field dictionary

## Photo rows: rows.csv and rows.jsonl

CSV nested objects are JSON strings. JSONL retains structured objects. One row represents one source scene, not one task.

| Field | Definition |
| --- | --- |
| `scene_id` | Stable source scene identifier; shared by all derived assets. |
| `split` | Source-level train, validation or test assignment. |
| `category` | Broad subject category. |
| `caption` | Short scene caption; not a dense verified annotation. |
| `creator` | Attributed source photographer or organization. |
| `provider` | Source collection/provider. |
| `license` | Declared source rights: cc0 or pdm; pdm is a status mark. |
| `license_url` | URL describing the declared source rights. |
| `source_url` | Source URL; bundled sample URLs are documentation pages. |
| `landing_url` | Upstream source documentation or landing page. |
| `source_id` | Identifier within the source collection. |
| `original_dimensions` | JSON list [width,height] for the re-encoded source. |
| `original_sha256` | SHA-256 of the re-encoded source asset. |
| `pixel_sha256` | SHA-256 of decoded pixels used for exact deduplication. |
| `shard` | ZIP shard containing the assets. |
| `paths` | JSON mapping from asset roles to paths inside the shard. |
| `instructions` | JSON list of task types, text and input/target role names. |
| `asset_details` | JSON mapping of dimensions, format, byte length and SHA-256 per asset. |

## Additional JSONL provenance fields

| Field | Meaning |
| --- | --- |
| caption_origin | How the caption was assigned; sample captions are manually assigned. |
| derived | Whether derivatives were created. |
| source_url_kind | Identifies documentation links rather than direct asset links. |
| original_encoding_note | Original means an RGB PNG re-encoding, not a camera-original file. |
| rights_review | Upstream declaration and outstanding review limits. |

## Task rows: tasks.jsonl

| Field | Meaning |
| --- | --- |
| task_id | Scene ID and instruction index. |
| scene_id | Parent source scene. |
| split | Source-level train, validation or test. |
| shard | ZIP containing the image paths. |
| caption | Scene description. |
| instruction | Text conditioning the model. |
| task | text_to_image, refinement or super_resolution. |
| source | Input asset path, or null for caption-only generation. |
| target | Target photographic asset path. |

## Nested records

paths maps original, basic, intermediate and advanced roles to relative shard paths. asset_details maps roles to path, width, height, format, bytes and SHA-256. instructions lists task, source role, target role and text. original_dimensions is [width, height].

## Evaluation terms

PSNR is pixel similarity in dB (higher is better). MSE is mean squared error (lower is better); noise MSE is not accuracy. Bicubic is the image-resizing baseline. A smoke run is a short pipeline test, not full-scale training. CC0 and PDM are source rights declarations, distinct from the MIT software license.
