# Attribution

The following files are vendored from the SpectralEarth project:

- `spectral_adapter.py` — SpectralAdapter (3x Conv3d + AdaptiveAvgPool3d)
- `spec_vit.py` — SpecVisionTransformer, SpecViTSmall, SpecViTBase
- `normalize.py` — NormalizeMeanStd z-score transform

## Source

- Repository: https://github.com/AABNassim/spectral_earth
- Paper: Braham et al., "SpectralEarth: Training Hyperspectral Foundation Models at Scale" (2025)
- Pretrained weights: https://syncandshare.desy.de/index.php/s/Po5bTPipz6EEHx3

## Modifications

- Minor: updated type annotations to Python 3.12+ style
- `NormalizeMeanStd`: changed to use `register_buffer` for mean/std (serialization-safe)
- Removed unused ViT size variants (kept Small and Base only)
- No functional changes to architecture or forward pass logic
