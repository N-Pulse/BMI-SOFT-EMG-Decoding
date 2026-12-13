"""Train either CNN–GRU cohort for UINT16-input 1 kHz deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from scripts.epn612.adaptation import BoardAdaptationConfig
from scripts.epn612.dataset import (
    EPN612DatasetConfig,
    WindowConfig,
    build_epn612_datasets,
)

from .model_checkpoint import floating_point_model
from .train import DEFAULT_CONFIG, resolve_device, seed_everything
from .training import (
    TCNNConfig,
    TrainingConfig,
    build_data_loaders,
    build_tcnn,
    run_epoch,
    save_checkpoint,
)

ARTIFACTS = DEFAULT_CONFIG.output_directory
REFERENCE_ROOT = ARTIFACTS / "1khz_comparison"
OUTPUT_ROOT = ARTIFACTS / "uint16_training"
COMPACT_FILTERS = (24, 24, 32, 64)


def baseline_path(cohort: int) -> Path:
    return (
        ARTIFACTS / f"CNNv1_{cohort}users_200mswindow_raw_no-notch_sequence5-gru64.pt"
    )


def dataset_config(
    checkpoint: dict[str, Any], root: Path | None = None
) -> EPN612DatasetConfig:
    values = checkpoint["experiment_config"]["data"]
    return EPN612DatasetConfig(
        **{
            **values,
            "root": Path(values["root"]) if root is None else root,
            "adaptation": BoardAdaptationConfig(**values["adaptation"]),
            "windows": WindowConfig(**values["windows"]),
        },
    )


def one_khz(config: EPN612DatasetConfig) -> EPN612DatasetConfig:
    previous_rate = config.adaptation.target_sampling_rate_hz
    ratio = previous_rate / 1000
    size = config.windows.size_samples / ratio
    step = config.windows.step_samples / ratio
    if not size.is_integer() or not step.is_integer():
        raise ValueError(
            "Window and hop durations do not map to whole samples at 1 kHz"
        )
    return replace(
        config,
        adaptation=replace(
            config.adaptation,
            target_sampling_rate_hz=1000.0,
            analog_filter_sampling_rate_hz=config.adaptation.filter_sampling_rate_hz,
        ),
        windows=replace(config.windows, size_samples=int(size), step_samples=int(step)),
    )


def train(args: argparse.Namespace) -> Path:
    original_path = args.baseline or baseline_path(args.cohort)
    baseline = torch.load(original_path, map_location="cpu", weights_only=True)
    if baseline["participant_count"] != args.cohort:
        raise ValueError("The source checkpoint and selected cohort do not match")
    experiment = baseline["experiment_config"]
    seed = experiment["random_seed"]
    seed_everything(seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = resolve_device(args.device)
    model_config = TCNNConfig(**baseline["model_config"])
    if args.variant == "compact":
        model_config = replace(model_config, n_filters=COMPACT_FILTERS)

    data = one_khz(dataset_config(baseline, args.dataset_root))
    print(
        f"Preparing {args.cohort}-user {data.adaptation.target_sampling_rate_hz:g} Hz dataset",
        flush=True,
    )
    datasets = build_epn612_datasets(data, random_seed=seed)
    if datasets.sizes != baseline["split_sizes"]:
        raise ValueError(
            f"Dataset split sizes differ from the baseline: {datasets.sizes}"
        )
    print(f"Split sizes {datasets.sizes}, device {device}", flush=True)

    training = replace(
        TrainingConfig(**experiment["training"]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    loaders = build_data_loaders(
        datasets.train, datasets.validation, datasets.test, training, random_seed=seed
    )
    model = (
        build_tcnn(model_config, n_classes=len(datasets.class_labels))
        if args.variant == "compact"
        else floating_point_model(baseline)
    )
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=training.label_smoothing)
    destination = args.output / f"{args.cohort}user" / f"{args.variant}.pt"
    metadata = {
        "format_version": 4,
        "architecture": "TCNN_GRU",
        "model_config": asdict(model_config),
        "class_labels": datasets.class_labels,
        "input": {
            "shape": (
                "batch",
                data.windows.sequence_length,
                model_config.n_channels,
                data.windows.size_samples,
            ),
            "dtype": "float32",
            "sampling_rate_hz": data.adaptation.target_sampling_rate_hz,
            "normalization": {
                "type": "per_channel_standardization",
                **asdict(datasets.normalization),
            },
        },
        "participant_count": datasets.participant_count,
        "split_sizes": datasets.sizes,
        "model_input_dtype": "uint16",
        "inference_dtype": "float32",
        "initialization": "random"
        if args.variant == "compact"
        else str(original_path.resolve()),
        "baseline_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
        "experiment_config": {
            **experiment,
            "data": {**asdict(data), "root": str(data.root)},
            "model": asdict(model_config),
            "training": asdict(training),
            "device": str(device),
            "output_directory": str(destination.parent.resolve()),
        },
    }
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
        betas=training.adam_betas,
        eps=training.adam_epsilon,
    )
    history = []
    best = (-1.0, float("-inf"))
    for epoch in range(1, training.epochs + 1):
        start = time.monotonic()
        train_metrics = run_epoch(
            model, loaders.train, loss_fn, device, optimizer=optimizer
        )
        val_metrics = run_epoch(model, loaders.validation, loss_fn, device)
        elapsed = time.monotonic() - start
        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_metrics),
                "validation": asdict(val_metrics),
                "seconds": elapsed,
            }
        )
        print(
            f"Epoch {epoch}/{training.epochs} | train {train_metrics.accuracy:.2%} "
            f"| validation {val_metrics.accuracy:.2%} | {elapsed:.1f} s",
            flush=True,
        )
        score = (val_metrics.accuracy, -val_metrics.loss)
        if score > best:
            best = score
            temporary = destination.with_suffix(".tmp")
            save_checkpoint(
                model,
                temporary,
                {
                    **metadata,
                    "selected_epoch": epoch,
                    "validation_metrics": asdict(val_metrics),
                },
            )
            temporary.replace(destination)
        destination.with_suffix(".history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
    print(destination, flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=int, choices=(1, 50), required=True)
    parser.add_argument("--variant", choices=("fp32", "compact"), required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    train(args)


if __name__ == "__main__":
    main()
