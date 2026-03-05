#!/usr/bin/env python3
"""Run all experiments: crop type, vegetation stress, anomaly detection.

This is the main entry point for running on a GPU VM. It trains models,
computes band importance, runs cross-sensor analysis, and generates figures.

Usage:
    python scripts/run_experiments.py --data-dir data/enmap_cdl --checkpoint checkpoints/mae.pth
    python scripts/run_experiments.py --data-dir data/enmap_cdl --checkpoint checkpoints/mae.pth --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hst.data.enmap_dataset import EnMAPDataset
from hst.data.pseudo_labels import (
    CDLLabeler,
    CDL_CLASS_NAMES,
    NUM_CDL_CLASSES,
    INVALID_LABEL,
    make_vegetation_stress_labeler,
)
from hst.models.checkpoint import load_mae_checkpoint
from hst.models.encoder import SpectralEncoder
from hst.models.factory import build_model
from hst.training.trainer import train, set_seed, TrainResult
from hst.training.label_efficiency import run_label_efficiency, LabelEfficiencyResult
from hst.analysis.band_importance import AblationAttribution
from hst.analysis.band_selection import band_drop_curve
from hst.analysis.cross_sensor import run_cross_sensor_experiment
from hst.visualization.band_heatmaps import plot_band_importance, plot_band_importance_heatmap
from hst.visualization.label_curves import plot_label_efficiency
from hst.visualization.cross_sensor_plots import plot_cross_sensor_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all HST experiments")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Root of enmap_cdl directory (contains enmap/ and cdl/)")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to MAE ViT-S checkpoint (.pth)")
    parser.add_argument("--stats-dir", type=Path, default=Path("data/statistics"),
                        help="Directory containing mu.npy and sigma.npy")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="Directory to save results and figures")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'cuda', 'cpu', or 'auto'")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-label-efficiency", action="store_true",
                        help="Skip label efficiency experiments (slow)")
    parser.add_argument("--skip-band-importance", action="store_true",
                        help="Skip band importance analysis (slow)")
    parser.add_argument("--skip-cross-sensor", action="store_true",
                        help="Skip cross-sensor experiments")
    return parser.parse_args()


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def filter_valid_samples(dataset: EnMAPDataset) -> Subset:
    """Filter dataset to only samples with valid labels (not -1)."""
    valid_indices = []
    for i in range(len(dataset)):
        item = dataset[i]
        if "label" in item and item["label"].item() != INVALID_LABEL:
            valid_indices.append(i)
    return Subset(dataset, valid_indices)


def build_encoder(checkpoint_path: Path, device: torch.device, frozen: bool = True) -> SpectralEncoder:
    """Build SpectralEncoder with pretrained weights."""
    encoder = SpectralEncoder(frozen=frozen)
    state_dict = load_mae_checkpoint(checkpoint_path)
    encoder.backbone.load_state_dict(state_dict, strict=False)
    return encoder.to(device)


# ── Experiment: Crop Type Classification ────────────────────────────────────

def run_crop_type(args: argparse.Namespace, device: torch.device) -> dict:
    """Run crop type classification experiments."""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Crop Type Classification (CDL labels)")
    print("=" * 60)

    mu = np.load(args.stats_dir / "mu.npy")
    sigma = np.load(args.stats_dir / "sigma.npy")

    cdl_labeler = CDLLabeler(
        cdl_root=args.data_dir / "cdl",
        enmap_root=args.data_dir / "enmap",
    )

    train_ds = EnMAPDataset(args.data_dir / "enmap", split="train", mean=mu, std=sigma, labeler=cdl_labeler)
    val_ds = EnMAPDataset(args.data_dir / "enmap", split="val", mean=mu, std=sigma, labeler=cdl_labeler)
    test_ds = EnMAPDataset(args.data_dir / "enmap", split="test", mean=mu, std=sigma, labeler=cdl_labeler)

    train_ds = filter_valid_samples(train_ds)
    val_ds = filter_valid_samples(val_ds)
    test_ds = filter_valid_samples(test_ds)

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

    # Frozen pretrained encoder + linear probe
    encoder = build_encoder(args.checkpoint, device, frozen=True)
    model = build_model("crop_type", head_type="linear", num_classes=NUM_CDL_CLASSES, encoder=encoder)
    model = model.to(device)

    set_seed(args.seed)
    result = train(
        model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, device=device,
    )
    print(f"  Final val accuracy: {result.val_accuracy[-1]:.3f}")
    print(f"  Final val F1: {result.val_f1[-1]:.3f}")

    results = {"train_result": asdict(result), "model_path": None}

    # Save model for band importance analysis
    model_path = args.output_dir / "models" / "crop_type_linear.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    results["model_path"] = str(model_path)

    # Label efficiency
    if not args.skip_label_efficiency:
        print("  Running label efficiency...")
        le_results = _run_label_efficiency_for_task(
            "crop_type", train_ds, val_ds, args, device, NUM_CDL_CLASSES
        )
        results["label_efficiency"] = {
            method: [asdict(r) for r in res_list]
            for method, res_list in le_results.items()
        }

    return results


# ── Experiment: Vegetation Stress ───────────────────────────────────────────

def run_vegetation_stress(args: argparse.Namespace, device: torch.device) -> dict:
    """Run vegetation stress classification experiments."""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Vegetation Stress (NDVI pseudo-labels)")
    print("=" * 60)

    mu = np.load(args.stats_dir / "mu.npy")
    sigma = np.load(args.stats_dir / "sigma.npy")

    labeler = make_vegetation_stress_labeler(ndvi_threshold=0.3)

    train_ds = EnMAPDataset(args.data_dir / "enmap", split="train", mean=mu, std=sigma, labeler=labeler)
    val_ds = EnMAPDataset(args.data_dir / "enmap", split="val", mean=mu, std=sigma, labeler=labeler)
    test_ds = EnMAPDataset(args.data_dir / "enmap", split="test", mean=mu, std=sigma, labeler=labeler)

    train_ds = filter_valid_samples(train_ds)
    val_ds = filter_valid_samples(val_ds)
    test_ds = filter_valid_samples(test_ds)

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    # Frozen pretrained encoder + linear probe (binary)
    encoder = build_encoder(args.checkpoint, device, frozen=True)
    model = build_model("vegetation_stress", head_type="linear", num_classes=2, encoder=encoder)
    model = model.to(device)

    set_seed(args.seed)
    result = train(
        model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, device=device,
    )
    print(f"  Final val accuracy: {result.val_accuracy[-1]:.3f}")

    results = {"train_result": asdict(result)}

    model_path = args.output_dir / "models" / "veg_stress_linear.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    results["model_path"] = str(model_path)

    if not args.skip_label_efficiency:
        print("  Running label efficiency...")
        le_results = _run_label_efficiency_for_task(
            "vegetation_stress", train_ds, val_ds, args, device, 2
        )
        results["label_efficiency"] = {
            method: [asdict(r) for r in res_list]
            for method, res_list in le_results.items()
        }

    return results


# ── Experiment: Anomaly Detection ───────────────────────────────────────────

def run_anomaly(args: argparse.Namespace, device: torch.device) -> dict:
    """Run anomaly detection (unsupervised autoencoder)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT: Anomaly Detection (unsupervised)")
    print("=" * 60)

    mu = np.load(args.stats_dir / "mu.npy")
    sigma = np.load(args.stats_dir / "sigma.npy")

    # No labeler — unsupervised, but we need the images
    train_ds = EnMAPDataset(args.data_dir / "enmap", split="train", mean=mu, std=sigma)
    val_ds = EnMAPDataset(args.data_dir / "enmap", split="val", mean=mu, std=sigma)

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    # Frozen encoder + anomaly head (autoencoder)
    encoder = build_encoder(args.checkpoint, device, frozen=True)
    model = build_model("anomaly", head_type="anomaly", encoder=encoder)
    model = model.to(device)

    # Train autoencoder with MSE loss on features
    set_seed(args.seed)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            optimizer.zero_grad()
            features = model.encoder(images)
            reconstruction = model.head(features)
            loss = criterion(reconstruction, features)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}/{args.epochs}, loss: {epoch_loss / len(train_loader):.4f}")

    model_path = args.output_dir / "models" / "anomaly.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)

    return {"model_path": str(model_path)}


# ── Label efficiency helper ─────────────────────────────────────────────────

def _extract_features(encoder, dataset, device, batch_size=16):
    """Extract features from a frozen encoder once for fast linear probing."""
    from torch.utils.data import DataLoader, TensorDataset

    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
    all_features = []
    all_labels = []

    encoder.eval()
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            features = encoder(images).cpu()
            all_features.append(features)
            if "label" in batch:
                all_labels.append(batch["label"])

    features = torch.cat(all_features)
    labels = torch.cat(all_labels) if all_labels else None
    return TensorDataset(features, labels) if labels is not None else features


def _run_label_efficiency_for_task(
    task: str,
    train_ds,
    val_ds,
    args: argparse.Namespace,
    device: torch.device,
    num_classes: int,
) -> dict[str, list[LabelEfficiencyResult]]:
    """Run label efficiency experiment using cached features for speed."""
    label_counts = [10, 25, 50, 100, 250]
    n_seeds = 3

    results = {}

    # Pre-extract features for both methods (massive speedup: encoder runs once)
    print("    Extracting pretrained features...")
    pretrained_enc = build_encoder(args.checkpoint, device, frozen=True)
    train_cached_pt = _extract_features(pretrained_enc, train_ds, device, args.batch_size)
    val_cached_pt = _extract_features(pretrained_enc, val_ds, device, args.batch_size)
    del pretrained_enc
    torch.cuda.empty_cache() if device.type == "cuda" else None

    print("    Extracting random-init features...")
    random_enc = SpectralEncoder(frozen=True).to(device)
    train_cached_rnd = _extract_features(random_enc, train_ds, device, args.batch_size)
    val_cached_rnd = _extract_features(random_enc, val_ds, device, args.batch_size)
    del random_enc
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # Method 1: Pretrained frozen features + linear probe
    print("    Method: pretrained_frozen")

    def _make_head_pt():
        return nn.Linear(384, num_classes).to(device)

    results["pretrained_frozen"] = _run_cached_label_efficiency(
        _make_head_pt, train_cached_pt, val_cached_pt,
        label_counts, n_seeds, args, device,
    )

    # Method 2: Random init features + linear probe
    print("    Method: random_init")

    def _make_head_rnd():
        return nn.Linear(384, num_classes).to(device)

    results["random_init"] = _run_cached_label_efficiency(
        _make_head_rnd, train_cached_rnd, val_cached_rnd,
        label_counts, n_seeds, args, device,
    )

    return results


def _run_cached_label_efficiency(
    head_factory, train_cached, val_cached,
    label_counts, n_seeds, args, device,
) -> list[LabelEfficiencyResult]:
    """Train linear probes on cached features (no encoder forward pass)."""
    from hst.training.metrics import accuracy, f1

    val_loader = DataLoader(val_cached, batch_size=args.batch_size, shuffle=False)
    results = []

    for n_labels in label_counts:
        result = LabelEfficiencyResult(n_labels=n_labels)

        for seed in range(n_seeds):
            # Subsample from cached dataset
            generator = torch.Generator().manual_seed(seed)
            class_indices: dict[int, list[int]] = {}
            for i in range(len(train_cached)):
                label = int(train_cached[i][1].item())
                class_indices.setdefault(label, []).append(i)

            selected = []
            for cls, indices in class_indices.items():
                n = min(n_labels, len(indices))
                perm = torch.randperm(len(indices), generator=generator)[:n]
                selected.extend([indices[p] for p in perm])

            subset = Subset(train_cached, selected)
            train_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True)

            # Train just the linear head
            head = head_factory()
            optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
            criterion = nn.CrossEntropyLoss()

            set_seed(seed)
            head.train()
            for epoch in range(args.epochs):
                for features, labels in train_loader:
                    features, labels = features.to(device), labels.to(device)
                    logits = head(features)
                    loss = criterion(logits, labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            # Evaluate
            head.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for features, labels in val_loader:
                    features = features.to(device)
                    logits = head(features)
                    all_preds.append(logits.cpu())
                    all_labels.append(labels)

            all_preds = torch.cat(all_preds)
            all_labels = torch.cat(all_labels)
            result.accuracies.append(float(accuracy(all_preds, all_labels)))
            result.f1_scores.append(float(f1(all_preds, all_labels)))

        results.append(result)

    return results


# ── Band importance ─────────────────────────────────────────────────────────

def run_band_importance_analysis(args: argparse.Namespace, device: torch.device, task_results: dict) -> dict:
    """Run ablation-based band importance for each trained model.

    Ablation zeros out band windows and measures task performance drop,
    giving task-specific importance profiles (unlike IG which is dominated
    by the shared frozen encoder).
    """
    print("\n" + "=" * 60)
    print("ANALYSIS: Band Importance (Ablation)")
    print("=" * 60)

    mu = np.load(args.stats_dir / "mu.npy")
    sigma = np.load(args.stats_dir / "sigma.npy")

    importances = {}

    # Ablation needs labeled data — build per-task test loaders
    task_configs = {
        "crop_type": {
            "num_classes": NUM_CDL_CLASSES,
            "labeler": CDLLabeler(args.data_dir / "cdl", args.data_dir / "enmap"),
        },
        "vegetation_stress": {
            "num_classes": 2,
            "labeler": make_vegetation_stress_labeler(),
        },
    }

    for task_name, config in task_configs.items():
        if task_name not in task_results or task_results[task_name].get("model_path") is None:
            continue

        print(f"  Computing importance for: {task_name}", flush=True)
        model_path = Path(task_results[task_name]["model_path"])

        # Build labeled test set
        test_ds = EnMAPDataset(
            args.data_dir / "enmap", split="test", mean=mu, std=sigma,
            labeler=config["labeler"],
        )
        test_ds = filter_valid_samples(test_ds)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

        # Rebuild and load model
        encoder = build_encoder(args.checkpoint, device, frozen=True)
        model = build_model(task_name, head_type="linear", num_classes=config["num_classes"], encoder=encoder)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        ablation = AblationAttribution(model, criterion, window_size=10, stride=5)
        importance = ablation.attribute_dataset(test_loader, device=device)
        importances[task_name] = importance

        top5 = torch.topk(importance, 5)
        print(f"    Top 5 bands: {top5.indices.tolist()} (importance: {[f'{v:.4f}' for v in top5.values.tolist()]})")

    # Generate figures
    if importances:
        figures_dir = args.output_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        fig = plot_band_importance(importances, save_path=figures_dir / "band_importance_profiles.png")
        print(f"  Saved: {figures_dir / 'band_importance_profiles.png'}")

        fig = plot_band_importance_heatmap(importances, save_path=figures_dir / "band_importance_heatmap.png")
        print(f"  Saved: {figures_dir / 'band_importance_heatmap.png'}")

    return {k: v.tolist() for k, v in importances.items()}


# ── Cross-sensor analysis ───────────────────────────────────────────────────

def run_cross_sensor_analysis(args: argparse.Namespace, device: torch.device, task_results: dict, importances: dict) -> dict:
    """Run cross-sensor comparison for crop type model."""
    print("\n" + "=" * 60)
    print("ANALYSIS: Cross-Sensor Generalization")
    print("=" * 60)

    mu = np.load(args.stats_dir / "mu.npy")
    sigma = np.load(args.stats_dir / "sigma.npy")

    # Use crop type model (most labels, cleanest signal)
    if "crop_type" not in task_results or task_results["crop_type"].get("model_path") is None:
        print("  Skipping: no crop type model available")
        return {}

    test_ds = EnMAPDataset(args.data_dir / "enmap", split="test", mean=mu, std=sigma,
                           labeler=CDLLabeler(args.data_dir / "cdl", args.data_dir / "enmap"))
    test_ds = filter_valid_samples(test_ds)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

    encoder = build_encoder(args.checkpoint, device, frozen=True)
    model = build_model("crop_type", head_type="linear", num_classes=NUM_CDL_CLASSES, encoder=encoder)
    model.load_state_dict(
        torch.load(task_results["crop_type"]["model_path"], map_location=device, weights_only=True)
    )
    model = model.to(device)

    # Get optimal band indices from importance analysis
    optimal_bands = None
    if "crop_type" in importances:
        imp = torch.tensor(importances["crop_type"])
        optimal_bands = torch.topk(imp, 30).indices

    results = run_cross_sensor_experiment(
        model, test_loader,
        optimal_band_indices=optimal_bands,
        device=device,
    )

    for r in results:
        print(f"  {r.condition}: accuracy={r.accuracy:.3f} ({r.n_bands} bands)")

    # Figure
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_cross_sensor_comparison(results, save_path=figures_dir / "cross_sensor.png")
    print(f"  Saved: {figures_dir / 'cross_sensor.png'}")

    return [asdict(r) for r in results]


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")
    print(f"Data dir: {args.data_dir}")
    print(f"Checkpoint: {args.checkpoint}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Run all three task experiments
    task_results = {}
    for task_name, task_fn in [
        ("crop_type", run_crop_type),
        ("vegetation_stress", run_vegetation_stress),
        ("anomaly", run_anomaly),
    ]:
        try:
            task_results[task_name] = task_fn(args, device)
        except Exception as e:
            print(f"\n  ERROR in {task_name}: {e}")
            task_results[task_name] = {"error": str(e)}

    # Band importance analysis
    importances = {}
    if not args.skip_band_importance:
        try:
            importances = run_band_importance_analysis(args, device, task_results)
        except Exception as e:
            print(f"\n  ERROR in band importance: {e}")
            import traceback; traceback.print_exc()

    # Cross-sensor analysis
    cross_sensor = {}
    if not args.skip_cross_sensor:
        try:
            cross_sensor = run_cross_sensor_analysis(args, device, task_results, importances)
        except Exception as e:
            print(f"\n  ERROR in cross-sensor: {e}")
            import traceback; traceback.print_exc()

    # Save all results as JSON
    all_results = {
        "tasks": {k: {kk: vv for kk, vv in v.items() if kk not in ("train_result",)} for k, v in task_results.items()},
        "band_importances": importances,
        "cross_sensor": cross_sensor,
    }
    results_path = args.output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to: {results_path}")

    # Generate label efficiency figure if available
    le_data = {}
    for task_name, task_info in task_results.items():
        if "label_efficiency" in task_info:
            for method, le_list in task_info["label_efficiency"].items():
                key = f"{task_name} ({method})"
                le_data[key] = [
                    LabelEfficiencyResult(**{k: v for k, v in r.items() if k in ("n_labels", "accuracies", "f1_scores")})
                    for r in le_list
                ]

    if le_data:
        figures_dir = args.output_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig = plot_label_efficiency(le_data, save_path=figures_dir / "label_efficiency.png")
        print(f"Saved: {figures_dir / 'label_efficiency.png'}")

    print("\nDone!")


if __name__ == "__main__":
    main()
