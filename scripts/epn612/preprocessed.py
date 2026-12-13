"""Read the UINT16 EPN-612 bundle and reproduce the established CNN splits."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bmiemg.preprocessing.emg import fit_channel_normalization

from .adaptation import board_counts_to_normalized
from .dataset import (
    DATASET_SPLIT_NAMES,
    EPN612DatasetConfig,
    WindowConfig,
    assign_trial_splits,
    window_start_indices,
)
from .preprocess_uint16 import ADAPTATION, ADC_MIDPOINT, LAYOUT, MANIFEST
from .split import (
    MOVEMENTS,
    ParticipantSource,
    ParticipantSplits,
    assign_participant_splits,
)


@dataclass(frozen=True, slots=True)
class PreprocessedTrial:
    """One board-adapted trial at the requested sample rate, in channel-first order."""

    adc_counts: NDArray[np.uint16]
    sampling_rate_hz: int
    participant_id: str
    source_section: str
    trial_id: str
    gesture: str | None
    active_interval: tuple[int, int]
    gesture_start: int | None


def load_manifest(root: Path) -> dict:
    result = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if result["layout"] != LAYOUT:
        raise ValueError(f"Unsupported EPN-612 bundle layout in {root}")
    return result


def is_preprocessed(root: Path) -> bool:
    path = root / MANIFEST
    return (
        path.is_file()
        and json.loads(path.read_text(encoding="utf-8")).get("layout") == LAYOUT
    )


def _participant_trials(
    root: Path,
    record: dict,
    rate: int,
    stride: int,
    include_sections: set[str],
) -> Iterator[PreprocessedTrial]:
    rate_tag = f"{rate * stride // 1000}khz"
    rate_ratio = rate // 200
    with np.load(root / record["shard"], allow_pickle=False) as shard:
        counts = shard[f"adc_counts_{rate_tag}"]
        offsets = shard[f"trial_offsets_{rate_tag}"]
        for i, (trial_id, section, gesture, interval, onset) in enumerate(
            zip(
                shard["trial_ids"],
                shard["source_sections"],
                shard["gestures"],
                shard["active_interval_200hz"],
                shard["gesture_start_200hz"],
                strict=True,
            )
        ):
            if section in include_sections:
                start, stop = offsets[i : i + 2]
                yield PreprocessedTrial(
                    adc_counts=counts[start:stop:stride].T,
                    sampling_rate_hz=rate,
                    participant_id=record["participant_id"],
                    source_section=str(section),
                    trial_id=str(trial_id),
                    gesture=str(gesture) or None,
                    active_interval=(
                        int(interval[0]) * rate_ratio,
                        int(interval[1]) * rate_ratio,
                    ),
                    gesture_start=None if onset == -1 else int(onset) * rate_ratio,
                )


def _stride_at_rate(manifest: dict, rate: int) -> int:
    strides = manifest["storage"]["per_trial_strides_by_rate_hz"]
    if str(rate) not in strides:
        rates = ", ".join(strides)
        raise ValueError(f"This bundle supplies {rates} Hz. Requested {rate} Hz.")
    return strides[str(rate)]


def iter_preprocessed_trials(
    root: Path,
    *,
    sampling_rate_hz: int = 1000,
    participant_ids: Iterable[str] | None = None,
    sections: Iterable[str] = ("trainingSamples", "testingSamples"),
) -> Iterator[PreprocessedTrial]:
    """Read the requested participant and section subset without raw JSON files."""
    manifest = load_manifest(root)
    stride = _stride_at_rate(manifest, sampling_rate_hz)
    wanted = None if participant_ids is None else set(participant_ids)
    records = manifest["participants"]
    include_sections = set(sections)
    found = {record["participant_id"] for record in records}
    if wanted is not None and (missing := wanted - found):
        raise ValueError(
            f"Participants are absent from the preprocessed bundle: {sorted(missing)}"
        )
    for record in records:
        if wanted is None or record["participant_id"] in wanted:
            yield from _participant_trials(
                root, record, sampling_rate_hz, stride, include_sections
            )


def _validate_adaptation(config: EPN612DatasetConfig, manifest: dict) -> None:
    stored_rate = manifest["storage"]["stored_rate_hz"]
    current = replace(
        config.adaptation,
        target_sampling_rate_hz=stored_rate,
        analog_filter_sampling_rate_hz=2000 if stored_rate == 1000 else None,
    )
    if (
        config.adaptation.filter_sampling_rate_hz != 2000
        or asdict(current) != manifest["adaptation"]
    ):
        raise ValueError(
            "The requested front-end settings differ from the preprocessed bundle"
        )


def select_preprocessed_trials(
    config: EPN612DatasetConfig,
    random_seed: int,
    *,
    include: Iterable[str] = DATASET_SPLIT_NAMES,
) -> tuple[ParticipantSplits, Iterator[tuple[str, PreprocessedTrial]]]:
    """Apply the original subject or gesture-stratified trial assignment rules."""
    manifest = load_manifest(config.root)
    _validate_adaptation(config, manifest)
    target_rate = config.adaptation.target_sampling_rate_hz
    if target_rate not in (1000, 2000):
        raise ValueError(f"Unsupported target rate: {target_rate} Hz")
    rate = int(target_rate)
    stride = _stride_at_rate(manifest, rate)
    records = {row["participant_id"]: row for row in manifest["participants"]}

    def participant(record: dict) -> ParticipantSource:
        return ParticipantSource(
            participant_id=record["participant_id"],
            source_group=record["source_group"],
            source_user_id=record["source_user_id"],
            source_path=config.root / record["shard"],
        )

    if config.participant_id is not None:
        record = records.get(config.participant_id)
        if record is None:
            raise ValueError(
                f"Participant {config.participant_id!r} is absent from the bundle"
            )
        selection = ParticipantSplits(
            (participant(record),), {config.participant_id: "all"}, ("all",)
        )
    else:
        selected = tuple(participant(record) for record in records.values())[
            : config.max_participants
        ]
        assignments = assign_participant_splits(
            selected, config.named_split_ratios, random_seed
        )
        selection = ParticipantSplits(selected, assignments, ("train", "test", "val"))

    included = set(include)

    def eligible_trials(participant_id: str) -> Iterator[PreprocessedTrial]:
        for trial in _participant_trials(
            config.root, records[participant_id], rate, stride, {"trainingSamples"}
        ):
            if trial.gesture in config.class_labels:
                yield trial

    def selected_trials() -> Iterator[tuple[str, PreprocessedTrial]]:
        for current in selection.participants:
            participant_id = current.participant_id
            if config.participant_id is not None:
                trials = list(eligible_trials(participant_id))
                assignments = assign_trial_splits(
                    trials,
                    ratios=dict(
                        zip(DATASET_SPLIT_NAMES, config.split_ratios, strict=True)
                    ),
                    random_seed=random_seed,
                )
                for trial in trials:
                    if (split := assignments[trial.trial_id]) in included:
                        yield split, trial
            else:
                assigned = selection.assignments[participant_id]
                split = "validation" if assigned == "val" else assigned
                if split in included:
                    for trial in eligible_trials(participant_id):
                        yield split, trial

    return selection, selected_trials()


def preprocessed_windows(
    trial: PreprocessedTrial, windows: WindowConfig
) -> list[np.ndarray]:
    """Read the same labelled window positions as the on-the-fly CNN path."""
    first, stop = trial.active_interval
    starts = window_start_indices(first, min(stop, trial.adc_counts.shape[1]), windows)
    return [
        board_counts_to_normalized(
            trial.adc_counts[:, start : start + windows.size_samples].astype(np.int16)
            - ADC_MIDPOINT,
            ADAPTATION.target_adc_bits,
        )
        for start in starts
    ]


def _fit_benchmark_profile(
    config: EPN612DatasetConfig,
) -> tuple[ParticipantSplits, dict]:
    selection, trials = select_preprocessed_trials(config, 42)
    split_sizes: Counter = Counter()
    trial_assignments: dict[str, str] = {}

    def train_windows() -> Iterator[np.ndarray]:
        for split, trial in trials:
            windows = preprocessed_windows(trial, config.windows)
            split_sizes[split] += len(windows)
            if config.participant_id is not None:
                trial_assignments[trial.trial_id] = split
            if split == "train":
                yield from windows

    normalization = fit_channel_normalization(
        train_windows(), epsilon=config.normalization_epsilon
    )
    return selection, {
        "trial_splits": trial_assignments,
        "rate": {
            "window_config": asdict(config.windows),
            "split_sizes": dict(split_sizes),
            "normalization": asdict(normalization),
        },
    }


def save_benchmark_splits(root: Path) -> None:
    """Record the original benchmarks and fit channel stats from their train windows."""
    available_rates = load_manifest(root)["storage"]["per_trial_strides_by_rate_hz"]
    cohorts = {}
    for name, selectors in (
        ("1_user", {"participant_id": "trainingJSON:user1"}),
        ("50_users", {"max_participants": 50}),
    ):
        rates = {}
        for rate in map(int, available_rates):
            config = EPN612DatasetConfig(
                root=root,
                class_labels=MOVEMENTS,
                adaptation=replace(
                    ADAPTATION,
                    target_sampling_rate_hz=rate,
                    analog_filter_sampling_rate_hz=2000,
                ),
                windows=WindowConfig(
                    size_samples=rate // 5, step_samples=rate // 10, sequence_length=5
                ),
                **selectors,
            )
            selection, profile = _fit_benchmark_profile(config)
            rates[str(rate)] = profile["rate"]
        cohorts[name] = {
            "participant_splits": selection.assignments,
            "trial_splits": profile["trial_splits"],
            "rates_hz": rates,
        }
    (root / "benchmark_splits.json").write_text(
        json.dumps(
            {
                "random_seed": 42,
                "source_section": "trainingSamples",
                "class_order": MOVEMENTS,
                "cohorts": cohorts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
