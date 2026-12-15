# Model card: Siamese U-Net for building change detection (Model B)

## Model
- **What it does:** takes two co-registered RGB satellite images of the same area (before, after) and outputs a per-pixel binary mask: 1 = a building was built or demolished, 0 = no building change.
- **Architecture:** a shared ResNet-34 encoder (ImageNet-pretrained) applied to each image. At each of 5 levels the features are fused as `concat[f_pre, f_post, |f_pre − f_post|]` → 1×1 conv, followed by a standard U-Net decoder (`segmentation_models_pytorch` 0.3.4). 25.5 M parameters.
- **Training:** BCE (`pos_weight` 4.5) + Dice, AdamW lr 3e-4, cosine schedule, 100 epochs, random 512×512 crops with flips, 90° rotations and independent brightness/contrast changes, mixed precision, seed 42. The checkpoint with the best validation F1 was kept (epoch 84). The decision threshold is 0.5.
- **Variant:** `model_b_shiftaug` is the same model trained with the after image randomly shifted by 0–8 px. It is more robust to misregistration but 3.4 F1 points worse on aligned images.
- **Files:** `checkpoints/model_b/best.pt` and `config.json` (GitHub release `v1.0`).

## Intended use
- Research, teaching and portfolio use: exploring where building change happened between two dates in 0.5 m/pixel imagery.
- As a **first-pass screening tool** that points a human analyst to areas worth checking, e.g. for urban-growth monitoring or map updates.

## Not intended for
- **Legal, enforcement, tax, insurance or permitting decisions without human review.** A false alarm could wrongly flag someone's property; a miss could hide real construction.
- Commercial use. The training data (LEVIR-CD, Google Earth imagery) is licensed for academic use only.
- Imagery at other resolutions, other sensors (e.g. Sentinel-2 at 10 m), off-nadir or night images, or non-building change (roads, vegetation, floods).
- Telling *built* from *demolished*: the labels are binary.

## Training data
- **LEVIR-CD** (Chen & Shi, 2020): 637 Google Earth image pairs, 1024×1024 px at 0.5 m/pixel, from 20 regions around Austin, **Texas, USA** (Austin, Lakeway, Bee Cave, Buda, Kyle, Manor, Pflugerville, Dripping Springs, ...). Image pairs are 5–14 years apart (2002–2018). Official split: 445 train / 64 val / 128 test.
- Change pixels are ~5% of all pixels. Most change objects are single suburban houses (median ~215 m²).

## Metrics (official test split, 128 tiles, change class, pixels pooled over all tiles)

| | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Model B | 0.899 | 0.910 | 0.904 | 0.825 |

- Object-level detection rate (≥ 50% of a building's pixels found): 88.6% for small (< 184 m²), 98.6% for medium, 98.0% for large buildings. 5.8% of predicted objects are false alarms.
- Speed: ~55 ms per 1024² tile on a T4 GPU, ~1–2 s on a laptop CPU.
- One training run (one seed): differences of about 1–2 F1 points between models are not proven.

## Known failure modes
- **Small buildings:** about 1 in 9 is missed (sheds, extensions, houses cut by the tile edge).
- **Dense rows of houses:** the narrow gaps between them are painted as change, merging buildings into one object.
- **Demolitions** are missed more often than new buildings (they are rare in training).
- **Unusual roofs** (e.g. large commercial roofs covered in solar panels) and **construction sites** (half-built structures, bare ground).
- **Trees and shadows** hiding house outlines. **Seasonal and lighting changes** are mostly handled, but the training data has limited seasonal variety.
- **Misregistration:** if the two images are offset, outlines land in the wrong place (F1 0.90 → 0.70 at 4 m, scored on the before image's map). Beyond ~8 px (4 m), unchanged buildings start to be flagged as change.
- **Label noise:** some labelled changes look like buildings already present in the before image.

## Bias and coverage
- Trained and tested only on **suburban and peri-urban Texas**: low-rise detached houses, wide streets, a dry climate, one imagery source. Performance in dense cities, informal settlements, other building styles, snowy or tropical regions, or other countries is **unknown and likely worse**.
- Because it is better at finding typical suburban houses than small or unusual structures, using it to monitor informal or self-built housing could systematically under-report change there.

## Ethical considerations
- Change maps can reveal private property changes. Use them with care, and with a human in the loop for any decision that affects people.
