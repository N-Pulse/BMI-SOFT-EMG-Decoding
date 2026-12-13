"""Fold training normalization into fixed-point CNN and GRU parameters offline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts.epn612.dataset import window_start_indices
from scripts.epn612.preprocessed import select_preprocessed_trials

from .export_executorch import BOARD_CLASS_LABELS
from .model_checkpoint import floating_point_model
from .train_1khz import dataset_config


def calibration_windows(checkpoint: dict, dataset: Path) -> np.ndarray:
    """Sample the middle labelled window of each train trial across all train users."""
    config = dataset_config(checkpoint, dataset)
    seed = checkpoint["experiment_config"]["random_seed"]
    _, trials = select_preprocessed_trials(config, seed, include=("train",))
    windows = []
    size = config.windows.size_samples
    for _, trial in trials:
        first, stop = trial.active_interval
        starts = window_start_indices(
            first, min(stop, trial.adc_counts.shape[1]), config.windows
        )
        if len(starts):
            selected = starts if config.participant_id else [starts[len(starts) // 2]]
            windows.extend(
                trial.adc_counts[:, start : start + size].copy() for start in selected
            )
    return np.stack(windows)


@torch.inference_mode()
def activation_scales(
    model, normalization: dict, windows: np.ndarray
) -> list[np.ndarray]:
    """Per-channel scales fitted on training data only, with headroom for unseen peaks."""
    mean = torch.tensor(normalization["mean"]).view(1, 8, 1)
    deviation = torch.tensor(normalization["standard_deviation"]).view(1, 8, 1)
    blocks = (model.block1, model.block2, model.block3, model.block4)
    peaks = [torch.zeros(block[0].out_channels) for block in blocks]
    for raw in torch.from_numpy(windows).split(128):
        centered = (raw.float() - 2048) / 2048
        signal = (centered - mean) / (deviation + normalization["epsilon"])
        features = signal.transpose(1, 2).unsqueeze(1)
        for block, peak in zip(blocks, peaks, strict=True):
            features = block(features)
            torch.maximum(peak, features.amax(dim=(0, 2, 3)), out=peak)
    return [np.maximum(peak.numpy().astype(float), 1.0) / 26000 for peak in peaks]


def literals(values: np.ndarray) -> str:
    return "{" + ", ".join(str(int(x)) for x in values) + "}"


def matrix(
    name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    input_unit: np.ndarray | float,
    output_unit: np.ndarray | float,
    offset: np.ndarray | None = None,
) -> str:
    """One power-of-two divisor per row, with the rounding constant in its bias."""
    rows, cols = weight.shape
    factors = weight * input_unit / np.asarray(output_unit).reshape(-1, 1)
    peak = np.abs(factors).max(axis=1)
    shift = np.floor(np.log2(32767 / np.maximum(peak, 1e-12))).clip(max=30)
    if not np.all(np.isfinite(shift)) or (shift < 1).any():
        raise ValueError(f"{name} requires a different fixed-point range")
    shift = shift.astype(np.int64)
    multiplier = 1 << shift
    quantized = np.rint(factors * multiplier[:, None]).astype(np.int64)
    scaled_bias = bias / output_unit * multiplier
    if offset is not None:
        # Center the actual integer coefficients, including their rounding error.
        scaled_bias -= quantized @ offset
    if not np.all(np.isfinite(scaled_bias)) or np.abs(scaled_bias).max() >= 2**60:
        raise ValueError(f"Invalid {name} bias")
    rounded = np.rint(scaled_bias).astype(np.int64) + multiplier // 2
    bound = np.abs(rounded) + np.abs(quantized).sum(axis=1) * 32767
    if (np.abs(quantized) > 32767).any() or ((bound >> shift) >= 2**30).any():
        raise ValueError(f"Unsafe integer range in {name}")
    coefficients = ",\n".join("        " + literals(row) for row in quantized)
    return (
        f"inline constexpr Matrix<{rows}, {cols}> {name} = {{\n"
        f"    {{\n{coefficients}\n    }},\n"
        f"    {literals(rounded)},\n    {literals(shift)}\n}};\n"
    )


def export_integer(
    checkpoint: dict,
    checkpoint_hash: str,
    training: np.ndarray,
    kernel: Path,
    destination: Path,
) -> dict:
    """Export constants for the firmware kernel, including graph-specific signatures."""
    config = checkpoint["model_config"]
    windows = checkpoint["experiment_config"]["data"]["windows"]
    samples = windows["size_samples"]
    widths = config["n_filters"]
    if (
        tuple(checkpoint["class_labels"]) != BOARD_CLASS_LABELS
        or config["time_kernel"] != 7
        or config["n_channels"] != 8
        or tuple(config["temporal_strides"]) != (2, 2, 1)
        or tuple(config["temporal_dilations"]) != (1, 2, 4)
        or widths[-1] != 64
        or config["sequence_hidden_size"] != 64
        or samples not in (200, 400)
        or windows["step_samples"] * 2 != samples
        or windows["sequence_length"] != 5
        or checkpoint["input"]["sampling_rate_hz"] != samples * 5
        or training.shape[1:] != (8, samples)
        or training.dtype != np.uint16
        or training.max() > 4095
    ):
        raise ValueError("Unsupported model geometry, class order or training data")
    model = floating_point_model(checkpoint).eval()
    norm = checkpoint["input"]["normalization"]
    scales = activation_scales(model, norm, training)
    weights = {key: value.double().numpy() for key, value in model.state_dict().items()}
    gain = 1 / (2048 * (np.asarray(norm["standard_deviation"]) + norm["epsilon"]))
    offset = 2048 * (1 + np.asarray(norm["mean"]))
    encoder = "".join(
        f"inline constexpr int kWidth{i} = {width};\n"
        for i, width in enumerate(widths[:3], 1)
    )
    encoder += matrix(
        "kMixer",
        weights["block1.0.weight"][:, 0, 0, :],
        weights["block1.0.bias"],
        gain,
        scales[0],
        offset,
    )
    for index in range(2, 5):
        block = f"block{index}.0"
        # The firmware reads a contiguous patch in [temporal tap, feature] order.
        tensor = weights[f"{block}.weight"].transpose(0, 2, 1, 3)
        encoder += matrix(
            f"kConv{index}",
            tensor.reshape(len(tensor), -1),
            weights[f"{block}.bias"],
            np.tile(scales[index - 2], 7),
            scales[index - 1],
        )
    table = np.minimum(32767, np.rint(32768 * np.tanh(np.arange(9 * 128 + 1) / 128)))
    classifier = f"inline constexpr int16_t kTanh[] = {literals(table)};\n"
    for name, suffix, unit in (
        ("kInput", "ih", scales[-1]),
        ("kRecurrent", "hh", 2**-15),
    ):
        classifier += matrix(
            name,
            weights[f"sequence_gru.weight_{suffix}_l0"],
            weights[f"sequence_gru.bias_{suffix}_l0"],
            unit,
            2**-12,
        )
    classifier += matrix(
        "kReadout",
        weights["sequence_classifier.weight"],
        weights["sequence_classifier.bias"],
        2**-15,
        2**-16,
    )
    identity = kernel.read_bytes() + str(samples).encode()
    encoder_id = "0x" + hashlib.sha256(identity + encoder.encode()).hexdigest()[:32]
    classifier_id = (
        "0x" + hashlib.sha256(identity + classifier.encode()).hexdigest()[:32]
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "integer_weights.h").write_text(
        "#pragma once\nnamespace IntegerModel\n{\n" + encoder + classifier + "}\n"
    )
    (
        destination / "emg_model_config.h"
    ).write_text(f"""// Generated from checkpoint SHA-256 {checkpoint_hash}
#pragma once
#define EMG_MODEL_SAMPLE_RATE_HZ {samples * 5}
#define EMG_MODEL_WINDOW_SAMPLES {samples}
#define EMG_MODEL_HOP_SAMPLES {samples // 2}
#define EMG_MODEL_CHANNEL_COUNT 8
#define EMG_MODEL_SEQUENCE_LENGTH 5
#define EMG_MODEL_EMBEDDING_SIZE 64
#define EMG_MODEL_CLASS_COUNT 6
namespace EmgModel
{{
inline constexpr char kEncoderSignature[] = "{encoder_id}";
inline constexpr char kClassifierSignature[] = "{classifier_id}";
}}
""")
    return {
        "reference_backend": "integer-cnn-gru",
        "kernel_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(
            (destination / "integer_weights.h").read_bytes()
        ).hexdigest(),
        "checkpoint_sha256": checkpoint_hash,
        "encoder_signature": encoder_id,
        "classifier_signature": classifier_id,
        "sampling_rate_hz": samples * 5,
        "window_size_samples": samples,
        "window_step_samples": samples // 2,
        "sequence_length": 5,
        "class_labels": list(BOARD_CLASS_LABELS),
        "input_type": "uint16",
        "reference_dtype": "int32",
        "logit_fraction_bits": 16,
        "calibration_train_windows": len(training),
        "activation_units": [s.tolist() for s in scales],
        "widths": list(widths),
    }
