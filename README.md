# Adaptive Spectral Intelligence: Task-Driven Band Selection for Hyperspectral Satellites

**Different tasks need different spectral bands.** This project demonstrates it quantitatively using SpectralEarth's pretrained hyperspectral ViT encoder on EnMAP satellite data.

The core finding: ablation-based band importance produces visibly different spectral profiles for crop type classification vs. vegetation stress detection, with peaks that align with known physical features. A secondary finding: a learned 30-band subset achieves comparable accuracy to the full 202-band spectrum on our test set, while naive VNIR-only restriction with 55 bands collapses — though these cross-sensor results come with important caveats (see below).

---

## Headline Results

<p align="center">
  <img src="results/figures/band_importance_heatmap.png" width="100%" alt="Band importance differs by task">
</p>

**Band importance varies by task.** Crop type classification relies on SWIR-1 bands (~1670–1710 nm) and the red edge (~750 nm), while vegetation stress monitoring depends on NIR/early-SWIR bands (~1270–1300 nm) near water absorption features. A single fixed band configuration cannot be optimal for both.

### Key Findings

| Finding | Detail |
|---------|--------|
| **Tasks need different spectral regions** | Crop type peaks at SWIR-1 (~1670 nm); veg stress peaks at NIR plateau (~1280 nm) |
| **Importance profiles match known physics** | Red edge, water absorption, canopy structure bands — not statistical noise |
| **30 learned bands ≈ full spectrum** | 74.1% accuracy for both on test set (n=27; not statistically conclusive) |
| **Frozen encoder + linear probe works** | 93.2% on vegetation stress, 78.8% on crop type — no fine-tuning needed |

---

## Band Importance Analysis

<p align="center">
  <img src="results/figures/band_importance_profiles.png" width="100%" alt="Per-task band importance profiles">
</p>

Band importance was computed by ablation: zeroing 10-band windows across the spectrum and measuring downstream task performance drop. This produces task-specific profiles because it measures what each task head actually uses, not what the shared encoder represents.

**Crop type classification** (5-class: corn, soybeans, tree crops, grassland, forest):
- Strongest signal in SWIR-1 (1670–1710 nm) — discriminates canopy structure and leaf water content between crop species
- Secondary peak at red edge (~750 nm) — standard vegetation feature
- Minimal dependence on visible bands (420–680 nm)

**Vegetation stress detection** (binary: healthy vs. stressed):
- Peaks in NIR/early-SWIR (1270–1300 nm) — water absorption sensitive, tracks leaf water stress
- Broader, more distributed importance — stress is a subtle spectral signal
- Higher reliance on visible/NIR compared to crop type

These profiles map to known spectral features, confirming the attributions capture real spectral signatures rather than statistical artifacts.

---

## Cross-Sensor Performance

<p align="center">
  <img src="results/figures/cross_sensor.png" width="80%" alt="Cross-sensor comparison">
</p>

Simulated sensor degradation from EnMAP (202 bands, 420–2450 nm) to Hyperfield-like conditions:

| Condition | Bands | Accuracy | F1 |
|-----------|-------|----------|----|
| Full EnMAP spectrum | 202 | **74.1%** | 0.706 |
| Learned optimal subset | 30 | **74.1%** | 0.630 |
| VNIR only (475–950 nm) | 55 | 44.4% | 0.518 |
| Hyperfield simulated (VNIR + degraded resolution) | 55 | 44.4% | 0.518 |

The optimal 30-band subset, selected by ablation-derived importance, achieves the same accuracy as the full spectrum on this test set. VNIR-only restriction drops accuracy by 30 percentage points.

**Caveats:**
- The test set is small (n=27 for crop type). The 30-band vs. 202-band match (74.1% = 74.1%) should be read as "comparable" rather than "identical" — a single sample flip changes accuracy by 3.7%.
- VNIR-only evaluation is a **domain shift** test, not a fair VNIR benchmark. The encoder was trained on 202-band data; feeding it 55 bands without retraining measures how the SpectralAdapter degrades under truncated input, not what a VNIR-native model could achieve. A model retrained on VNIR-only data would likely perform significantly better.
- Vegetation stress pseudo-labels are derived from NDVI thresholds, not ground truth. The 93.2% accuracy reflects agreement with this proxy, not field-validated stress measurements.

**What this does show:** For a model trained on full-spectrum data, which bands you retain matters more than how many. Learned band selection recovers performance that naive spectral truncation destroys.

---

## Transfer Learning Results

Three downstream tasks trained using SpectralEarth's MAE ViT-Small encoder (22.5M params, pretrained on 538K EnMAP patches) with a frozen encoder and linear probe head:

| Task | Type | Val Accuracy | Train / Val / Test |
|------|------|-------------|-------------------|
| Crop type (CDL) | 5-class classification | 78.8% | 206 / 33 / 27 |
| Vegetation stress | Binary (NDVI threshold) | 93.2% | 649 / 74 / 125 |
| Anomaly detection | Unsupervised autoencoder | loss: 0.0002 | 1215 / 185 / — |

All tasks trained with frozen encoder features — no fine-tuning of the 22.5M-parameter backbone. Training took ~20 minutes total on a T4 GPU.

---

## How It Works

```
EnMAP patches (202 bands, 128×128)
        │
        ▼
┌─────────────────────┐
│  SpectralAdapter     │  3× Conv3d + AdaptiveAvgPool3d → 128 channels
│  (spectral → spatial)│  Handles variable band count
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  ViT-Small (frozen)  │  384-dim CLS token output
│  12 layers, 6 heads  │  Pretrained with MAE on 538K patches
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Task Head           │  Linear probe (classification)
│  (trained)           │  or autoencoder (anomaly)
└─────────────────────┘
```

The SpectralAdapter is key — it converts variable-band hyperspectral input into a fixed spatial representation using 3D convolutions, enabling the standard ViT architecture to process spectral data without architectural changes.

---

## Data

- **Source:** 1,600 paired EnMAP/CDL patches from the [SpectralEarth dataset](https://geoservice.dlr.de/web/datasets/enmap_spectralearth)
- **EnMAP patches:** 202 bands, 128×128 pixels, 30 m resolution
- **Labels:** USDA Cropland Data Layer mapped to 5 classes (corn, soybeans, tree crops, grassland, forest)
- **Vegetation stress:** Pseudo-labels derived from NDVI (red band ~680 nm, NIR ~800 nm)
- **Normalization:** Per-band z-score using SpectralEarth's published statistics

## Reproduction

```bash
# Install dependencies
uv sync

# Run experiments (requires GPU)
uv run scripts/run_experiments.py \
    --data-dir data/enmap_cdl \
    --checkpoint checkpoints/mae.pth \
    --device cuda

# Or run on Modal (serverless GPU)
modal run modal_run.py
```

Pre-trained models and results are in `results/`.

## Project Structure

```
src/hst/
├── vendor/              # SpectralEarth encoder (vendored)
├── data/                # Dataset, pseudo-labels, band wavelengths, sensor simulation
├── models/              # Checkpoint loading, encoder wrapper, task heads
├── training/            # Training loop, metrics, label efficiency
├── analysis/            # Band importance (ablation), band selection, cross-sensor
└── visualization/       # Band heatmaps, label curves, cross-sensor plots

scripts/run_experiments.py   # Main experiment runner
modal_run.py                 # Modal T4 GPU runner
```

## Acknowledgments

Encoder architecture and pretrained weights from [SpectralEarth](https://github.com/AABNassim/spectral_earth) (Braham et al., 2024). EnMAP data from the German Aerospace Center (DLR). Cropland Data Layer from USDA NASS.
