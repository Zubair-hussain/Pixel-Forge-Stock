# Dataset card

PixelForge Stock-15 sample contains 9 photographic sources, 36 RGB assets and 27 instruction tasks. It supports educational pipeline checks, compact conditional diffusion experiments and source-aware image restoration comparisons. It is too small for broad model-quality conclusions, production image generation or demographic inference.

## Construction

Source arrays come from `skimage.data`. Originals are RGB PNG re-encodings, not original camera files. A 256-pixel target crop and two mechanically downsampled enlargement stages form each scene. Manual sample captions are short descriptions, not dense ground truth. The optional Openverse collector is separate; the sample has not reached 15 GB.

Sources: chelsea, coffee, rocket, grass, brick, gravel, camera, hubble_deep_field and astronaut. Rows record creators, upstream documentation URLs, declared terms and hashes. See [source documentation](https://scikit-image.org/docs/stable/api/skimage.data.html).

## Splits and formats

Six scenes train, gravel validates, camera and hubble_deep_field test. All assets of a scene remain together. Exact scene IDs are unique; near-duplicate leakage has not been audited. CSV flattens nested structures as JSON strings; JSONL preserves them. Each tasks.jsonl row is one instruction. ZIP shards store manifest.jsonl and images addressed by relative paths. See DATA_DICTIONARY.md.

## Quality checks

CRC, image decoding, hashes, scene IDs, split membership and task-path references are validated by metadata.py. validation.json reports counts and actual compressed bytes. Mechanical checks do not constitute a rights review, image-content audit or near-duplicate review.

## Limitations and bias

Nine convenience samples do not represent photographic diversity, geography, people or commercial stock distributions. Some sources are grayscale textures converted to RGB. Privacy, publicity and trademark rights may apply independently of copyright. No segmentation, dense annotations, localized semantic edits, camera originals or independent human review are claimed. Do not treat generated detail as factual.

## Access and maintenance

Maintainer: Syed Zubair Hussain Shah; GitHub Zubair-hussain, HF zubairH123, Kaggle zubairhussain786. GitHub includes the sample publicly at the owner's request; hosted datasets currently require authorized access. No update schedule is promised. Submit provenance corrections by PR; report security problems privately. See RIGHTS.md for terms.
