# Building change detection from satellite images (LEVIR-CD)

Given two satellite images of the same area taken years apart, mark every place where **buildings were built or demolished**. I compare a non-learned pixel-difference baseline, an early-fusion U-Net and a Siamese U-Net. I then stress-test the best model against a common real-world problem, **images that don't line up exactly**, and test one targeted fix. A small Gradio demo shows the result.

**Where this is used:** city planning and urban-growth monitoring, spotting unpermitted construction, insurance and property-records updates, and keeping maps current.

![Before, after, ground truth and both models' predictions on test tiles](results/test_examples_a_vs_b.png)

## Data

[LEVIR-CD](https://justchenhao.github.io/LEVIR/): 637 pairs of 1024×1024 Google Earth images at 0.5 m/pixel, from 20 regions around Austin, Texas, taken 5–14 years apart (2002–2018), with binary building-change masks. I use the official split: 445 train / 64 val / 128 test. Change is rare: **~5% of pixels**.

> Chen, H. & Shi, Z. (2020). *A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection.* Remote Sensing 12(10), 1662. https://doi.org/10.3390/rs12101662

**Licence:** the LEVIR-CD images and labels are for **academic use only, no commercial use**, and the imagery is subject to the [Google Earth terms](https://www.google.com/permissions/geoguidelines/). The five example pairs in `examples/` are LEVIR-CD test images and fall under the same terms.

## Approach

```mermaid
flowchart LR
    subgraph A["Model A: early fusion"]
        direction LR
        a1[before RGB] --> cat["stack → 6 channels"]
        a2[after RGB] --> cat
        cat --> encA[ResNet-34 encoder] --> decA[U-Net decoder] --> outA[change mask]
    end
    subgraph B["Model B: Siamese"]
        direction LR
        b1[before RGB] --> enc1[ResNet-34 encoder]
        b2[after RGB] --> enc2["same encoder (shared weights)"]
        enc1 --> fuse["per level: concat(f_pre, f_post, |f_pre − f_post|) → 1×1 conv"]
        enc2 --> fuse
        fuse --> decB[U-Net decoder] --> outB[change mask]
    end
```

- **Baseline 0:** grayscale `|after − before|`, then a threshold chosen on val (90/255), then a 5×5 morphological opening. No learning.
- **A and B:** `segmentation_models_pytorch` U-Net with an ImageNet ResNet-34 encoder, loss = BCE (`pos_weight` 4.5) + Dice, AdamW lr 3e-4 with a cosine schedule, 100 epochs on random 512×512 crops, mixed precision, seed 42. The best epoch is picked by validation F1. Evaluation uses full 1024×1024 tiles at threshold 0.5. Each run took 41–49 min on a Kaggle T4.

## Results (test set, change class, all pixels pooled)

| Model | Precision | Recall | F1 | IoU | Params | ms / 1024² tile |
|---|---|---|---|---|---|---|
| Baseline 0: pixel difference | 0.143 | 0.123 | 0.133 | 0.071 | 0 | 8 (CPU) |
| A: early fusion | 0.876 | 0.898 | 0.887 | 0.796 | 24.4 M | 40 (T4) |
| **B: Siamese** | **0.899** | **0.910** | **0.904** | **0.825** | 25.5 M | 55 (T4) |

Pixel differencing fails because lighting, seasons, roads and vegetation all change too. The Siamese model beats early fusion by 1.8 F1 points, learns faster and trains more steadily ([curves](results/training_curves.png)). Published LEVIR-CD models (often transformer-based) report F1 of about 0.89–0.92; this deliberately simple U-Net sits just below that range.

**By building size (Model B).** A building counts as detected if at least 50% of its pixels are predicted as change. Size cut-offs are the 33rd and 66th percentiles of the train split.

| Size | Objects | Detection rate |
|---|---|---|
| small (< 184 m²) | 2,739 | **88.6%** |
| medium (184–250 m²) | 2,365 | 98.6% |
| large (> 250 m²) | 1,923 | 98.0% |

396 of 6,796 predicted objects (5.8%) are false alarms that touch no real change. The [failure gallery](results/failure_gallery.png) shows the six worst tiles, each with a hypothesis.

## Headline: what happens when the images don't line up?

![F1 vs. shift of the after image](results/misalignment_f1.png)

Real image pairs are often misregistered by a few metres. I shift the after image by k pixels in a random direction and re-evaluate.

- **Left, scored on the before image's map** (the mask stays put). B drops from 0.90 to 0.49 at 16 px (8 m). But the dashed line shows that even a *perfect* outline drawn on the shifted image would only reach 0.54. B tracks that ceiling closely, so **most of the drop is geometry, not the model being confused.**
- **Right, scored on the after image** (the mask moves too). B is almost unaffected up to 8 px (0.904 → 0.896). At 16 px, false alarms appear (precision 0.90 → 0.75).
- **The fix (one extra run):** train B with the after image randomly shifted by 0–8 px. It costs **3.4 F1 points on aligned images** (0.904 → 0.870), because the model draws slightly fatter outlines (precision 0.82, recall 0.93). In exchange it wins from 4 px upward on the before map (+2.5 at 8 px, +6.3 at 16 px), even beating the perfect-outline ceiling by partly undoing the shift, and it degrades about 3× more gently. **That trade-off is the finding:** use plain B for well-registered pairs, the shift-augmented model when misregistration is expected.

## Limitations

- One region (Texas suburbs), one image source and one season style. Expect worse results on other countries, dense cities or other sensors.
- Small buildings, demolitions, construction sites, unusual roofs and tree-covered houses are the main failure modes. Touching houses can merge into one object.
- One training run per model (one seed), so small differences such as A vs. B are suggestive, not proven.
- Binary labels only: no built-vs-demolished distinction. The demo works in pixel space and assumes 0.5 m/pixel.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Data: download LEVIR-CD (train/val/test zips) and unzip to data/raw/{train,val,test}/{A,B,label}/
python src/baseline.py                                  # Baseline 0 -> results/baseline0_test.csv
python src/train.py --model early --run-name model_a    # needs a GPU; ~45 min on a T4
python src/train.py --model siamese --run-name model_b
python src/train.py --model siamese --shift-aug --run-name model_b_shiftaug
python src/evaluate.py --run-name model_b               # test metrics + speed
python src/evaluate.py --run-name model_b --objects     # detection by building size
python src/evaluate.py --run-name model_b --shift-sweep # misalignment stress test
python src/visualize.py                                 # tables and figures in results/
pytest                                                  # metrics, shift function, model forward passes
```

Training was run on a free Kaggle T4 with `kaggle/run_kaggle.py`, which downloads the data (MD5-checked) and calls the same scripts. To use the trained weights without training, download them from the GitHub release:

```bash
gh release download v1.0 --repo gthapaswin/building-change-detection --dir checkpoints/model_b
python app.py    # Gradio demo at http://localhost:7860, runs on CPU
```

Project layout: `src/` (dataset, baseline, models, losses, metrics, shift, train, evaluate, visualize), `notebooks/01_eda.ipynb`, `results/` (CSVs and figures), `tests/`, `examples/` (demo inputs). Intended use and limits are in [MODEL_CARD.md](MODEL_CARD.md).

## Future work

1. Train with several seeds to put error bars on the A-vs-B and shift-aug differences.
2. Test on a different region or sensor (e.g. other cities or other change-detection datasets) to measure geographic generalisation.
3. Separate touching buildings (e.g. a boundary class or instance segmentation), so building counts are exact.
