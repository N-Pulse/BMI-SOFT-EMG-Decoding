"""Export the EMG-EPN-612 recordings as portable, board-adapted ADC counts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile

import numpy as np
import scipy

from bmiemg.data.epn612.loader import (
    DATASET_SECTIONS,
    EMG_CHANNEL_NAMES,
    load_user_trials,
)
from bmiemg.preprocessing.segmentation import labelled_interval

from .adaptation import BoardAdaptationConfig, adapt_trial
from .split import MOVEMENTS, ParticipantSource, discover_participants

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data/raw/emg_epn_612/EMG-EPN612 Dataset/EMG-EPN612 Dataset"
DEFAULT_OUTPUT = ROOT / "data/preprocessed/epn612_uint16_1khz_v1"
TWO_KHZ_OUTPUT = ROOT / "data/preprocessed/epn612_uint16_v1"
LAYOUT = "emg-epn-612-uint16-v1"
MANIFEST = "manifest.json"
ADC_MIDPOINT = 2048
ADAPTATION = BoardAdaptationConfig()
SOURCE = {
    "title": "EMG-EPN-612 Dataset",
    "version": "2.1",
    "authors": [
        "Marco E. Benalcazar",
        "Lorena Barona",
        "Leonardo Valdivieso",
        "Xavier Aguas",
        "Jonathan Zea",
    ],
    "doi": "10.5281/zenodo.4421500",
    "url": "https://zenodo.org/records/4421500",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Extracted eight EMG channels, simulated the acquisition front end, and stored the adapted signals and trial annotations as participant shards.",
}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _shard(task: tuple[ParticipantSource, Path, BoardAdaptationConfig]) -> dict:
    participant, destination, adaptation = task
    rate_tag = f"{int(adaptation.target_sampling_rate_hz) // 1000}khz"
    offsets_key = f"trial_offsets_{rate_tag}"
    shard = Path(
        "shards", participant.source_group, f"{participant.source_user_id}.npz"
    )
    target = destination / shard
    if not target.is_file():
        counts = []
        annotation = []
        bounds = []
        source_bounds = []
        onsets = []
        shots = []
        ids = []
        labels = []
        for section in DATASET_SECTIONS:
            for trial in load_user_trials(participant.source_path, section):
                adapted = adapt_trial(trial, adaptation)
                counts.append((adapted.emg_counts.T + ADC_MIDPOINT).astype("<u2"))
                annotation.append(trial.ground_truth)
                bounds.append(labelled_interval(trial))
                source_bounds.append(trial.ground_truth_index or (-1, -1))
                onsets.append(
                    -1 if trial.gesture_start is None else trial.gesture_start
                )
                shots.append(section)
                ids.append(trial.trial_id)
                labels.append(trial.gesture or "")
        if set(shots) != set(DATASET_SECTIONS) or len(
            set(zip(shots, ids, strict=True))
        ) != len(ids):
            raise ValueError(
                f"Missing or duplicate trial records in {participant.source_path}"
            )
        if unexpected := set(labels) - {*MOVEMENTS, ""}:
            raise ValueError(
                f"Unexpected gestures in {participant.source_path}: {unexpected}"
            )

        annotation_lengths = [0 if item is None else len(item) for item in annotation]
        annotation_values = [item for item in annotation if item is not None]
        samples = np.concatenate(counts)
        if int(samples.max()) >= 2 * ADC_MIDPOINT:
            raise ValueError(f"Out-of-range ADC count in {participant.source_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                **{
                    f"adc_counts_{rate_tag}": samples,
                    offsets_key: np.cumsum([0, *map(len, counts)], dtype="<i8"),
                },
                trial_ids=np.asarray(ids),
                source_sections=np.asarray(shots),
                gestures=np.asarray(labels),
                active_interval_200hz=np.asarray(bounds, dtype="<i8"),
                ground_truth_index_200hz=np.asarray(source_bounds, dtype="<i8"),
                gesture_start_200hz=np.asarray(onsets, dtype="<i8"),
                ground_truth_offsets=np.cumsum([0, *annotation_lengths], dtype="<i8"),
                ground_truth_available=np.asarray(
                    [item is not None for item in annotation]
                ),
                ground_truth_source=(
                    np.concatenate(annotation_values).astype("<i8", copy=False)
                    if annotation_values
                    else np.empty(0, dtype="<i8")
                ),
            )
        temporary.replace(target)

    digest = _digest(target)
    with np.load(target, allow_pickle=False) as archive:
        offsets = archive[offsets_key]
        return {
            "participant_id": participant.participant_id,
            "source_group": participant.source_group,
            "source_user_id": participant.source_user_id,
            "source_json": participant.source_path.relative_to(
                participant.source_path.parents[2]
            ).as_posix(),
            "shard": shard.as_posix(),
            "sha256": digest,
            "bytes": target.stat().st_size,
            "trials": int(len(offsets) - 1),
            f"samples_{rate_tag}": int(offsets[-1]),
            "sections": dict(Counter(archive["source_sections"].tolist())),
            "gestures": dict(Counter(archive["gestures"].tolist())),
        }


def preprocess(
    source: Path,
    output: Path,
    *,
    jobs: int,
    limit: int | None = None,
    sampling_rate_hz: int = 1000,
) -> dict:
    """Create a complete manifest and publish only after every shard succeeds."""
    if sampling_rate_hz not in (1000, 2000):
        raise ValueError("Choose a stored sample rate of 1000 or 2000 Hz")
    rate_tag = f"{sampling_rate_hz // 1000}khz"
    adaptation = replace(
        ADAPTATION,
        target_sampling_rate_hz=sampling_rate_hz,
        analog_filter_sampling_rate_hz=2000 if sampling_rate_hz == 1000 else None,
    )
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if output.is_relative_to(source):
        raise ValueError("Choose an output directory outside the raw dataset")
    participants = discover_participants(source)[:limit]
    staging = output.with_name(f".{output.name}.building")
    request = {
        "layout": LAYOUT,
        "adaptation": asdict(adaptation),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "source": str(source),
        "files": {
            p.participant_id: [
                p.source_path.stat().st_size,
                p.source_path.stat().st_mtime_ns,
            ]
            for p in participants
        },
    }
    ticket = staging / "request.json"
    if ticket.is_file() and json.loads(ticket.read_text(encoding="utf-8")) != request:
        raise ValueError(f"Pending export has different source or settings: {staging}")
    staging.mkdir(parents=True, exist_ok=True)
    _write_json(ticket, request)

    tasks = [(participant, staging, adaptation) for participant in participants]
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        shards = []
        for index, row in enumerate(workers.map(_shard, tasks), start=1):
            shards.append(row)
            if index == 1 or index % 30 == 0 or index == len(participants):
                print(
                    f"Preprocessed {index}/{len(participants)} participants", flush=True
                )

    sections: Counter = Counter()
    counts: Counter = Counter()
    for row in shards:
        sections.update(row["sections"])
        counts.update(row["gestures"])
    manifest = {
        "layout": LAYOUT,
        "source": SOURCE,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "adaptation": asdict(adaptation),
        "storage": {
            "sample_dtype": "uint16",
            "adc_midpoint": ADC_MIDPOINT,
            "adc_count_range_inclusive": [0, 4095],
            "channel_order": EMG_CHANNEL_NAMES,
            "axes": ["time", "channel"],
            "stored_rate_hz": sampling_rate_hz,
            "per_trial_strides_by_rate_hz": (
                {"1000": 1} if sampling_rate_hz == 1000 else {"1000": 2, "2000": 1}
            ),
        },
        "counts": {
            "participants": len(shards),
            "trials": sum(row["trials"] for row in shards),
            f"samples_{rate_tag}": sum(row[f"samples_{rate_tag}"] for row in shards),
            "shard_bytes": sum(row["bytes"] for row in shards),
            "sections": dict(sections),
            "unlabelled_trials": counts.pop("", 0),
            "gestures": dict(counts),
        },
        "participants": shards,
    }
    _write_json(staging / MANIFEST, manifest)
    from .preprocessed import save_benchmark_splits

    if limit is None:
        save_benchmark_splits(staging)
    copyfile(ROOT / "docs/epn612_preprocessed.md", staging / "README.md")
    ticket.unlink()
    staging.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Directory containing trainingJSON and testingJSON",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--sampling-rate-hz", type=int, choices=(1000, 2000), default=1000
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--limit", type=int, help="Include the first N participants for a smoke test"
    )
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--jobs and --limit must be positive")
    output = args.output or (
        DEFAULT_OUTPUT if args.sampling_rate_hz == 1000 else TWO_KHZ_OUTPUT
    )
    result = preprocess(
        args.source,
        output,
        jobs=args.jobs,
        limit=args.limit,
        sampling_rate_hz=args.sampling_rate_hz,
    )
    print(f"Published {result['counts']['trials']:,} trials to {output}")


if __name__ == "__main__":
    main()
