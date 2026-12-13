"""Build consecutive EMG sequences for validation-driven 1 kHz model tuning."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from bmiemg.preprocessing.emg import ChannelNormalizationStats, normalize_emg_channels
from bmiemg.preprocessing.segmentation import labelled_interval
from scripts.epn612.adaptation import adapt_trial, board_counts_to_normalized
from scripts.epn612.dataset import (
    EPN612DatasetConfig,
    WindowConfig,
    iter_split_trials,
    window_start_indices,
)
from scripts.epn612.preprocessed import (
    ADC_MIDPOINT,
    is_preprocessed,
    select_preprocessed_trials,
)

from .train_1khz import dataset_config


class ConsecutiveSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Store each trial once and gather overlapping windows on demand."""

    def __init__(
        self,
        signals: torch.Tensor,
        starts: torch.Tensor,
        targets: torch.Tensor,
        windows: WindowConfig,
    ) -> None:
        self.signals = signals
        self.starts = starts
        self.targets = targets
        self.window_offsets = torch.arange(windows.sequence_length)[
            :, None
        ] * windows.step_samples + torch.arange(windows.size_samples)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        samples = self.signals[self.starts[index] + self.window_offsets]
        return samples.transpose(-1, -2), self.targets[index]

    def __getitems__(
        self, indices: list[int]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        starts = self.starts[indices]
        samples = self.signals[starts[:, None, None] + self.window_offsets]
        sequences = samples.transpose(-1, -2).unbind()
        return list(zip(sequences, self.targets[indices].unbind(), strict=True))


@dataclass(frozen=True)
class TuningDatasets:
    train: ConsecutiveSequenceDataset
    validation: ConsecutiveSequenceDataset
    normalization: ChannelNormalizationStats
    class_labels: tuple[str, ...]

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "validation": len(self.validation)}


def _tuning_trials(
    data: EPN612DatasetConfig, seed: int, include: Iterable[str]
) -> Iterator[tuple[str, str, np.ndarray, int, int]]:
    if is_preprocessed(data.root):
        _, trials = select_preprocessed_trials(data, seed, include=include)
        for split, trial in trials:
            assert trial.gesture is not None
            first, stop = trial.active_interval
            counts = trial.adc_counts.astype(np.int16) - ADC_MIDPOINT
            yield split, trial.gesture, counts, first, min(stop, counts.shape[1])
        return

    for split, _, trial in iter_split_trials(data, random_seed=seed, include=include):
        assert trial.gesture is not None
        board = adapt_trial(trial, data.adaptation)
        source_start, source_stop = labelled_interval(trial)
        ratio = board.sampling_rate_hz / trial.sampling_rate_hz
        first = round(source_start * ratio)
        stop = min(board.emg_counts.shape[1], round(source_stop * ratio))
        yield split, trial.gesture, board.emg_counts, first, stop


def build_tuning_datasets(
    checkpoint: dict[str, Any],
    dataset_root: Path | None = None,
    *,
    max_train_endpoints_per_trial: int | None = 10,
) -> TuningDatasets:
    """Use capped consecutive training sequences and every warmed-up validation hop."""
    data = dataset_config(checkpoint, dataset_root)
    if data.adaptation.target_sampling_rate_hz != 1000:
        raise ValueError("Tuning requires a 1 kHz source checkpoint")
    seed = checkpoint["experiment_config"]["random_seed"]
    saved = checkpoint["input"]["normalization"]
    normalization = ChannelNormalizationStats(
        mean=tuple(saved["mean"]),
        standard_deviation=tuple(saved["standard_deviation"]),
        epsilon=saved["epsilon"],
    )
    class_labels = tuple(checkpoint["class_labels"])
    label_indices = {label: index for index, label in enumerate(class_labels)}
    split_windows = {
        "train": replace(data.windows, max_per_trial=max_train_endpoints_per_trial),
        "validation": replace(data.windows, max_per_trial=None),
    }
    signals: dict[str, list[np.ndarray]] = {split: [] for split in split_windows}
    starts: dict[str, list[np.ndarray]] = {split: [] for split in split_windows}
    targets: dict[str, list[np.ndarray]] = {split: [] for split in split_windows}
    signal_lengths = dict.fromkeys(split_windows, 0)
    history_samples = (data.windows.sequence_length - 1) * data.windows.step_samples

    for split, gesture, adc_counts, first, stop in _tuning_trials(
        data, seed, split_windows
    ):
        # Cap the final-window starts while keeping the preceding history consecutive.
        endpoints = window_start_indices(
            first + history_samples, stop, split_windows[split]
        )
        if endpoints.size == 0:
            continue

        last = int(endpoints[-1]) + data.windows.size_samples
        emg = board_counts_to_normalized(
            adc_counts[:, first:last], data.adaptation.target_adc_bits
        )
        signals[split].append(normalize_emg_channels(emg, normalization).T)
        starts[split].append(
            signal_lengths[split] + endpoints - history_samples - first
        )
        targets[split].append(
            np.full(endpoints.size, label_indices[gesture], dtype=np.int64)
        )
        signal_lengths[split] += emg.shape[1]

    datasets = {}
    for split in split_windows:
        if not signals[split]:
            raise ValueError(f"No complete consecutive sequences in {split}")
        labels = np.concatenate(targets[split])
        if len(np.unique(labels)) != len(class_labels):
            raise ValueError(f"Some gestures are missing from {split}")
        datasets[split] = ConsecutiveSequenceDataset(
            torch.from_numpy(np.concatenate(signals[split])),
            torch.from_numpy(np.concatenate(starts[split])),
            torch.from_numpy(labels),
            data.windows,
        )
    return TuningDatasets(
        datasets["train"], datasets["validation"], normalization, class_labels
    )
