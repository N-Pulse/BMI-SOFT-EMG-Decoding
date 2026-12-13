"""Tune UINT16-input CNN–GRUs using continuous, gesture-labelled validation hops."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .model_checkpoint import narrower_model
from .train import resolve_device, seed_everything
from .train_1khz import ARTIFACTS, REFERENCE_ROOT
from .training import save_checkpoint
from .tuning_data import build_tuning_datasets

TUNING_ROOT = ARTIFACTS / "uint16_tuning"
NARROW_FILTERS = {
    "medium": (24, 24, 24, 64),
    "smaller": (16, 16, 24, 64),
    "tiny": (16, 16, 16, 64),
}


@torch.no_grad()
def validate(
    model: nn.Module, loader: DataLoader, device: torch.device, labels: tuple[str, ...]
) -> dict:
    model.eval()
    classes = len(labels)
    counts = torch.zeros((classes, classes), dtype=torch.int64)
    for signals, targets in loader:
        predicted = model(signals.to(device)).argmax(dim=1).cpu()
        counts += torch.bincount(
            targets * classes + predicted, minlength=classes**2
        ).reshape(classes, classes)
    support = counts.sum(dim=1)
    if (support == 0).any():
        raise ValueError("Every gesture needs at least one continuous validation hop")
    recall = counts.diagonal() / support
    return {
        "accuracy": float(counts.diagonal().sum() / counts.sum()),
        "balanced_accuracy": float(recall.mean()),
        "worst_recall": float(recall.min()),
        "lowest_three_mean": float(recall.sort().values[:3].mean()),
        "recall": dict(zip(labels, recall.tolist(), strict=True)),
        "support": dict(zip(labels, support.tolist(), strict=True)),
    }


def tune_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss: nn.Module,
    device: torch.device,
    *,
    gain: float,
    teacher: nn.Module | None,
) -> float:
    model.train()
    correct = 0
    count = 0
    for signals, targets in loader:
        signals = signals.to(device)
        targets = targets.to(device)
        if gain:
            # Use the same electrode gain across all five overlapping windows.
            scale = torch.empty((len(signals), 1, signals.shape[2], 1), device=device)
            signals = signals * scale.uniform_(1 - gain, 1 + gain)
        optimizer.zero_grad(set_to_none=True)
        scores = model(signals)
        objective = loss(scores, targets)
        if teacher is not None:
            temperature = 2
            with torch.no_grad():
                soft_targets = F.softmax(teacher(signals) / temperature, dim=1)
            distillation = F.kl_div(
                F.log_softmax(scores / temperature, dim=1),
                soft_targets,
                reduction="batchmean",
            )
            objective = 0.8 * objective + 0.2 * temperature**2 * distillation
        objective.backward()
        optimizer.step()
        correct += int((scores.argmax(dim=1) == targets).sum())
        count += len(targets)
    return correct / count


def tune(args: argparse.Namespace) -> None:
    source = args.checkpoint or REFERENCE_ROOT / f"{args.cohort}user" / "compact.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["participant_count"] != args.cohort:
        raise ValueError("The reference checkpoint belongs to another cohort")
    if checkpoint["input"]["sampling_rate_hz"] != 1000:
        raise ValueError("Expected a 1 kHz reference checkpoint")
    old_filters = tuple(checkpoint["model_config"]["n_filters"])
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = resolve_device(args.device)
    datasets = build_tuning_datasets(
        checkpoint,
        args.dataset_root,
        max_train_endpoints_per_trial=args.max_train_endpoints,
    )
    labels = tuple(datasets.class_labels)
    validation = DataLoader(datasets.validation, batch_size=args.batch_size)
    reference = narrower_model(checkpoint, old_filters).to(device).eval()
    reference_metrics = validate(reference, validation, device, labels)
    destination = args.output / f"{args.cohort}user"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "reference_validation.json").write_text(
        json.dumps(reference_metrics, indent=2) + "\n"
    )
    print(f"{args.cohort} users | {datasets.sizes} | {device}", flush=True)
    print(f"Reference validation recalls: {reference_metrics['recall']}", flush=True)

    counts = np.bincount(datasets.train.targets.numpy(), minlength=len(labels))
    if np.any(counts == 0):
        raise ValueError("Every gesture needs at least one training sequence")
    misses = np.array([1 - reference_metrics["recall"][label] for label in labels])
    weights = np.sqrt((misses + 0.15) / counts)
    weights = np.clip(weights / weights.mean(), 0.65, 1.6)
    loss = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.01,
    )
    experiment = checkpoint["experiment_config"]
    data_settings = dict(experiment["data"])
    if args.dataset_root is not None:
        data_settings["root"] = str(args.dataset_root)
    for profile in args.profiles:
        seed_everything(experiment["random_seed"])
        loader = DataLoader(
            datasets.train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(experiment["random_seed"]),
        )
        narrower = profile in NARROW_FILTERS
        filters = NARROW_FILTERS.get(profile, old_filters)
        student = narrower_model(checkpoint, filters).to(device)
        rate = args.smaller_lr if narrower else args.tuned_lr
        optimizer = torch.optim.AdamW(student.parameters(), lr=rate, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=rate / 8
        )
        model_config = {**checkpoint["model_config"], "n_filters": filters}
        settings = {
            "profile": profile,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": rate,
            "class_weights": dict(zip(labels, weights.tolist(), strict=True)),
            "gain": args.gain,
            "max_train_endpoints_per_trial": args.max_train_endpoints,
            "distillation": narrower,
            "sizes": datasets.sizes,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        history = []
        best = (-1.0, -1.0, -1.0)
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            accuracy = tune_epoch(
                student,
                loader,
                optimizer,
                loss,
                device,
                gain=args.gain,
                teacher=reference if narrower else None,
            )
            schedule.step()
            metrics = validate(student, validation, device, labels)
            seconds = time.monotonic() - start
            history.append(
                {
                    "epoch": epoch,
                    "training_accuracy": accuracy,
                    "validation": metrics,
                    "seconds": seconds,
                }
            )
            print(
                f"{profile} {epoch}/{args.epochs} | train {accuracy:.2%} | "
                f"validation balanced {metrics['balanced_accuracy']:.2%} | "
                f"lowest three {metrics['lowest_three_mean']:.2%} | "
                f"worst {metrics['worst_recall']:.2%} | {seconds:.1f} s",
                flush=True,
            )
            score = (
                metrics["lowest_three_mean"],
                metrics["worst_recall"],
                metrics["balanced_accuracy"],
            )
            if score > best:
                best = score
                metadata = {
                    **checkpoint,
                    "model_config": model_config,
                    "model_input_dtype": "uint16",
                    "inference_dtype": "float32",
                    "quantization": "fp32",
                    "experiment_config": {
                        **experiment,
                        "data": data_settings,
                        "model": model_config,
                        "tuning": settings,
                        "output_directory": str(destination.resolve()),
                    },
                    "initialization": str(source.resolve()),
                    "selected_epoch": epoch,
                    "validation_metrics": metrics,
                }
                output = destination / f"{profile}.pt"
                with TemporaryDirectory(dir=destination) as work:
                    temporary = Path(work) / output.name
                    save_checkpoint(student, temporary, metadata)
                    temporary.replace(output)
            (destination / f"{profile}.history.json").write_text(
                json.dumps(history, indent=2) + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=int, required=True, choices=(1, 50))
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("tuned", *NARROW_FILTERS),
        default=("tuned", "smaller"),
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path, default=TUNING_ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train-endpoints", type=int, default=10)
    parser.add_argument("--gain", type=float, default=0.15)
    parser.add_argument("--tuned-lr", type=float, default=2e-4)
    parser.add_argument("--smaller-lr", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.max_train_endpoints) < 1:
        parser.error(
            "Epochs, batch size, threads and training endpoints must be positive"
        )
    if not 0 <= args.gain < 1:
        parser.error("--gain must be in [0, 1)")
    if min(args.tuned_lr, args.smaller_lr) <= 0:
        parser.error("Learning rates must be positive")
    tune(args)


if __name__ == "__main__":
    main()
