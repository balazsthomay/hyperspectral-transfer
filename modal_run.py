"""Run HST experiments on a Modal T4 GPU.

Setup (one-time):
    pip install modal
    modal setup
    modal volume create hst-data

Upload data (one-time):
    tar -xzf enmap_cdl.tar.gz
    modal volume put hst-data enmap_cdl/ /enmap_cdl/
    modal volume put hst-data checkpoints/mae.pth /checkpoints/mae.pth
    modal volume put hst-data data/statistics/ /statistics/

Run:
    modal run modal_run.py

Download results:
    modal volume get hst-data /results/ ./results/
"""

from __future__ import annotations

import modal

app = modal.App("hst-experiments")

vol = modal.Volume.from_name("hst-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgdal-dev", "gdal-bin")
    .pip_install(
        "torch>=2.1.0",
        "timm>=1.0.0",
        "rasterio>=1.3.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.8.0",
        "tqdm>=4.66.0",
        "numpy>=1.26.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("scripts", remote_path="/root/project/scripts")
)


@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": vol},
    timeout=3600 * 4,
)
def run_experiments(
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    skip_label_efficiency: bool = False,
    skip_band_importance: bool = False,
    skip_cross_sensor: bool = False,
):
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "/root/project/scripts/run_experiments.py",
        "--data-dir", "/data/enmap_cdl",
        "--checkpoint", "/data/checkpoints/mae.pth",
        "--stats-dir", "/data/statistics",
        "--output-dir", "/data/results",
        "--device", "cuda",
        "--batch-size", str(batch_size),
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--seed", str(seed),
    ]

    if skip_label_efficiency:
        cmd.append("--skip-label-efficiency")
    if skip_band_importance:
        cmd.append("--skip-band-importance")
    if skip_cross_sensor:
        cmd.append("--skip-cross-sensor")

    print(f"Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    # Flush results to volume so they persist even if local client disconnects
    vol.commit()


@app.local_entrypoint()
def main(
    epochs: int = 20,
    batch_size: int = 16,
    skip_label_efficiency: bool = False,
    skip_band_importance: bool = False,
    skip_cross_sensor: bool = False,
):
    print("Launching experiments on Modal T4 GPU...")
    run_experiments.remote(
        epochs=epochs,
        batch_size=batch_size,
        skip_label_efficiency=skip_label_efficiency,
        skip_band_importance=skip_band_importance,
        skip_cross_sensor=skip_cross_sensor,
    )
    print("\nDone! Download results with:")
    print("  modal volume get hst-data /results/ ./results/")
