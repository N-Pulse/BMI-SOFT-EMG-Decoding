"""Benchmark a CNN–GRU checkpoint on matched EPN-612 trial windows and continuous hops."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import nn

from bmiemg.data.epn612.loader import DatasetSection, EMGTrial, load_user_trials
from bmiemg.models.evaluation import evaluate_classification
from bmiemg.preprocessing.emg import ChannelNormalizationStats
from bmiemg.preprocessing.segmentation import labelled_interval
from scripts.epn612.adaptation import adapt_trial
from scripts.epn612.dataset import (
    EPN612DatasetConfig,
    build_causal_sequence_indices,
    iter_split_trials,
    window_start_indices,
)
from scripts.epn612.preprocessed import (
    is_preprocessed,
    iter_preprocessed_trials,
    select_preprocessed_trials,
)
from scripts.epn612.split import select_participant_splits

from .export_st_uint16 import RawWindowEncoder
from .model_checkpoint import floating_point_model
from .train_1khz import dataset_config


@dataclass(frozen=True)
class TrialWindows:
    participant: str
    trial: str
    target: int
    start: int
    count: int


@dataclass(frozen=True)
class BenchmarkInputs:
    raw: np.ndarray
    groups: list[TrialWindows]
    contexts: np.ndarray
    labels: np.ndarray
    continuous_count: int
    normalization: ChannelNormalizationStats
    test_section: DatasetSection
    recorded_trials_by_gesture: dict[str, int]

    def trial_digest(self) -> str:
        trials = [asdict(trial) for trial in self.groups]
        manifest = (
            trials
            if self.test_section == "trainingSamples"
            else {"section": self.test_section, "trials": trials}
        )
        return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()

    def replay(
        self, label_count: int, sequence_length: int, logits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Use one long held-out trial per gesture, in chronological window order."""
        selected = [
            max(
                (trial for trial in self.groups if trial.target == label),
                key=lambda trial: trial.count,
            )
            for label in range(label_count)
        ]
        count = min(16, *(trial.count for trial in selected))
        if count < sequence_length:
            raise ValueError(
                "Every gesture needs a complete reference sequence for board replay"
            )
        case_indices = np.array(
            [np.arange(trial.start, trial.start + count) for trial in selected]
        )
        predictions = np.cumsum(
            [0, *(max(0, trial.count - sequence_length + 1) for trial in self.groups)]
        )
        first = dict(
            zip((trial.start for trial in self.groups), predictions[:-1], strict=True)
        )
        score_indices = np.array([first[trial.start] for trial in selected])[:, None]
        score_indices = score_indices + np.arange(count - sequence_length + 1)
        return self.raw[case_indices], logits[score_indices]


def _test_trials(
    data: EPN612DatasetConfig, seed: int, section: DatasetSection
) -> Iterator[tuple[str, EMGTrial]]:
    if section == "trainingSamples":
        for _, participant, trial in iter_split_trials(
            data, random_seed=seed, include=("test",)
        ):
            yield participant, trial
        return

    selection = select_participant_splits(
        data.root,
        participant_id=data.participant_id,
        max_participants=data.max_participants,
        ratios=data.named_split_ratios,
        random_seed=seed,
    )
    assignment = "all" if data.participant_id is not None else "test"
    for participant in selection.participants:
        identifier = participant.participant_id
        if selection.assignments[identifier] == assignment:
            for trial in load_user_trials(participant.source_path, section=section):
                if trial.gesture in data.class_labels:
                    yield identifier, trial


def _adc_test_trials(
    data: EPN612DatasetConfig, seed: int, section: DatasetSection
) -> Iterator[tuple[str, str, str, np.ndarray, int, int]]:
    if is_preprocessed(data.root):
        selection, held_out = select_preprocessed_trials(data, seed, include=("test",))
        if section == "trainingSamples":
            trials = (trial for _, trial in held_out)
        else:
            assignment = "all" if data.participant_id is not None else "test"
            trials = iter_preprocessed_trials(
                data.root,
                sampling_rate_hz=int(data.adaptation.target_sampling_rate_hz),
                participant_ids=(
                    identifier
                    for identifier, split in selection.assignments.items()
                    if split == assignment
                ),
                sections=(section,),
            )
        for trial in trials:
            if trial.gesture in data.class_labels:
                yield (
                    trial.participant_id,
                    trial.trial_id,
                    trial.gesture,
                    trial.adc_counts,
                    *trial.active_interval,
                )
        return

    midpoint = 1 << (data.adaptation.target_adc_bits - 1)
    for participant, trial in _test_trials(data, seed, section):
        board = adapt_trial(trial, data.adaptation)
        first, stop = labelled_interval(trial)
        ratio = board.sampling_rate_hz / trial.sampling_rate_hz
        yield (
            participant,
            trial.trial_id,
            trial.gesture,
            (board.emg_counts + midpoint).astype(np.uint16),
            round(first * ratio),
            round(stop * ratio),
        )


def build_benchmark_inputs(
    checkpoint: dict[str, Any],
    root: Path | None = None,
    *,
    test_section: DatasetSection = "trainingSamples",
) -> BenchmarkInputs:
    data = dataset_config(checkpoint, root)
    seed = checkpoint["experiment_config"]["random_seed"]
    values = checkpoint["input"]["normalization"]
    normalization = ChannelNormalizationStats(
        mean=tuple(values["mean"]),
        standard_deviation=tuple(values["standard_deviation"]),
        epsilon=values["epsilon"],
    )
    label_indices = {
        label: index for index, label in enumerate(checkpoint["class_labels"])
    }
    windows = replace(data.windows, max_per_trial=None)
    length = data.windows.sequence_length
    raw = []
    groups = []
    continuous = []
    continuous_labels = []
    archive = []
    archive_labels = []
    recorded_trials = dict.fromkeys(label_indices, 0)
    for participant, trial, gesture, unsigned, first, stop in _adc_test_trials(
        data, seed, test_section
    ):
        recorded_trials[gesture] += 1
        starts = window_start_indices(
            first,
            min(unsigned.shape[1], stop),
            windows,
        )
        if not starts.size:
            continue
        target = label_indices[gesture]
        offset = len(raw)
        groups.append(TrialWindows(participant, trial, target, offset, len(starts)))
        raw.extend(
            unsigned[:, start : start + windows.size_samples] for start in starts
        )
        if len(starts) >= length:
            steady = np.lib.stride_tricks.sliding_window_view(
                np.arange(offset, offset + len(starts)), length
            )
            continuous.extend(steady)
            continuous_labels.extend([target] * len(steady))

        # Reproduce the archived test selection and its first-window padding.
        selected = starts
        if (
            data.windows.max_per_trial is not None
            and len(starts) > data.windows.max_per_trial
        ):
            selected = starts[
                np.linspace(0, len(starts) - 1, data.windows.max_per_trial, dtype=int)
            ]
        indices = offset + np.searchsorted(starts, selected)
        archive.extend(indices[build_causal_sequence_indices(len(selected), length)])
        archive_labels.extend([target] * len(selected))

    if not continuous:
        raise ValueError(f"No complete held-out sequences in {test_section}")
    if (
        test_section == "trainingSamples"
        and len(archive) != checkpoint["split_sizes"]["test"]
    ):
        raise ValueError("Benchmark inputs do not reproduce the held-out split")
    return BenchmarkInputs(
        np.stack(raw),
        groups,
        np.asarray(continuous + archive, dtype=np.int64),
        np.asarray(continuous_labels + archive_labels, dtype=np.int64),
        len(continuous),
        normalization,
        test_section,
        recorded_trials,
    )


def torch_stages(checkpoint: dict[str, Any]) -> tuple[nn.Module, nn.Module]:
    model = floating_point_model(checkpoint).eval()

    class GRU(nn.Module):
        def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
            _, hidden = model.sequence_gru(embeddings)
            return model.sequence_classifier(hidden[-1])

    return RawWindowEncoder(
        model, checkpoint["input"]["normalization"]
    ).eval(), GRU().eval()


@torch.inference_mode()
def torch_scores(
    inputs: BenchmarkInputs, checkpoint: dict[str, Any], batch_size: int
) -> tuple[np.ndarray, dict[str, float]]:
    encoder, classifier = torch_stages(checkpoint)
    windows = torch.from_numpy(inputs.raw).unsqueeze(-1)
    embeddings = torch.cat([encoder(batch) for batch in windows.split(batch_size)])
    logits = torch.cat(
        [
            classifier(embeddings[context])
            for context in torch.from_numpy(inputs.contexts).split(batch_size)
        ]
    )
    timings = []
    # Cache previous embeddings exactly as firmware does on a warm hop.
    for row in inputs.contexts[:210]:
        previous = embeddings[row[:-1]].unsqueeze(0)
        window = windows[row[-1] : row[-1] + 1]
        start = time.perf_counter_ns()
        embedding = encoder(window).unsqueeze(1)
        classifier(torch.cat((previous, embedding), dim=1))
        timings.append((time.perf_counter_ns() - start) / 1e6)
    timings = timings[10:]
    return logits.numpy(), {
        "p50_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "max_ms": max(timings),
        "hops": len(timings),
    }


def classification_metrics(
    scores: np.ndarray, inputs: BenchmarkInputs, labels: tuple[str, ...]
) -> dict[str, Any]:
    names = np.asarray(labels)
    predicted = names[scores.argmax(axis=1)]
    actual = names[inputs.labels]
    boundary = inputs.continuous_count
    return {
        "continuous": {
            "count": boundary,
            **evaluate_classification(
                actual[:boundary], predicted[:boundary]
            ).as_dict(),
        },
        "archive_selection": {
            "count": len(actual) - boundary,
            **evaluate_classification(
                actual[boundary:], predicted[boundary:]
            ).as_dict(),
        },
    }


def cube_benchmark(
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    inputs: BenchmarkInputs,
    scores: np.ndarray,
) -> dict[str, Any]:
    from .export_st_uint16 import export_uint16_onnx
    from .st_deployment import generate_st_deployment, load_st_deployment

    destination = args.cube
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    provenance = destination / "checkpoint.sha256"
    generated = destination / "Generated_Cube_AI"
    if generated.is_dir():
        if not provenance.is_file() or provenance.read_text().strip() != digest:
            raise ValueError(
                "Existing Cube AI code is not bound to the requested checkpoint"
            )
        deployment = load_st_deployment(
            destination / "emg_cnn.onnx",
            destination / "emg_gru.onnx",
            generated,
            destination,
            stedgeai=args.stedgeai,
        )
    else:
        runtime = args.runtime_directory
        if runtime is None:
            executable = shutil.which(args.stedgeai)
            if executable is None:
                raise ValueError("Pass a working --stedgeai executable")
            runtime = Path(executable).resolve().parents[2] / "Middlewares/ST/AI"
        with TemporaryDirectory(prefix="emg-onnx-") as scratch:
            cnn, gru = export_uint16_onnx(checkpoint, Path(scratch))
            deployment = generate_st_deployment(
                cnn,
                gru,
                destination,
                stedgeai=args.stedgeai,
                runtime_directory=runtime,
                checkpoint_sha256=digest,
            )

    labels = tuple(checkpoint["class_labels"])
    normalization = checkpoint["input"]["normalization"]
    fixtures = destination / "deployment"
    if (fixtures / "metadata.json").exists():
        saved = json.loads((fixtures / "metadata.json").read_text())
        if saved["checkpoint_sha256"] != digest:
            raise ValueError(
                "Existing deployment was generated for a different checkpoint"
            )
    logits = deployment.predict(inputs.raw, inputs.contexts)
    np.testing.assert_allclose(
        logits,
        scores,
        rtol=3e-4,
        atol=3e-4,
        err_msg="The ST-generated CNN–GRU differs from the PyTorch checkpoint",
    )
    timings = dict(deployment.host_timings_ms)
    if inputs.test_section == "trainingSamples" and not fixtures.exists():
        length = checkpoint["experiment_config"]["data"]["windows"]["sequence_length"]
        raw, references = inputs.replay(len(labels), length, logits)
        deployment.write_replay(
            raw,
            references,
            np.arange(len(labels), dtype=np.int64),
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": digest,
                "class_labels": list(labels),
                "split": "test",
                "normalization": normalization,
            },
        )

    return {
        "bundle": str(destination.resolve()),
        "generated_sources": str(generated),
        "accuracy": classification_metrics(logits, inputs, labels),
        "class_agreement_with_pytorch": float(
            np.mean(logits.argmax(1) == scores.argmax(1))
        ),
        "max_logit_error_vs_pytorch": float(np.max(np.abs(logits - scores))),
        "host_batch_one_stage_mean_ms": timings,
        "stm32_generated_resources": deployment.resources,
        "model_input_dtype": "uint16",
        "inference_dtype": "float32",
    }


def benchmark(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    inputs = build_benchmark_inputs(
        checkpoint, args.dataset_root, test_section=args.test_section
    )
    labels = tuple(checkpoint["class_labels"])
    scores, host_timing = torch_scores(inputs, checkpoint, args.batch_size)
    continuous_trials = dict.fromkeys(labels, 0)
    sequence_length = checkpoint["experiment_config"]["data"]["windows"][
        "sequence_length"
    ]
    for trial in inputs.groups:
        if trial.count >= sequence_length:
            continuous_trials[labels[trial.target]] += 1
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "cohort": checkpoint["participant_count"],
        "participant_id": checkpoint["experiment_config"]["data"]["participant_id"],
        "sample_rate_hz": checkpoint["input"]["sampling_rate_hz"],
        "model_input_dtype": "uint16",
        "inference_dtype": "float32",
        "selected_epoch": checkpoint.get("selected_epoch"),
        "test_section": inputs.test_section,
        "recorded_trials_by_gesture": inputs.recorded_trials_by_gesture,
        "continuous_trials_by_gesture": continuous_trials,
        "recorded_trial_count": sum(inputs.recorded_trials_by_gesture.values()),
        "continuous_trial_count": sum(continuous_trials.values()),
        "pytorch_accuracy": classification_metrics(scores, inputs, labels),
        "pytorch_cpu_batch_one_steady_hop": host_timing,
        "held_out_trials_sha256": inputs.trial_digest(),
    }
    print(
        f"{args.checkpoint.stem} | continuous {report['pytorch_accuracy']['continuous']['accuracy']:.2%} "
        f"| archived selection {report['pytorch_accuracy']['archive_selection']['accuracy']:.2%}",
        flush=True,
    )
    if args.cube is not None:
        report["cube_ai"] = cube_benchmark(args, checkpoint, inputs, scores)
        print(
            f"Generated C | continuous {report['cube_ai']['accuracy']['continuous']['accuracy']:.2%}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="emg-benchmark-", dir=args.output.parent) as scratch:
        temporary = Path(scratch) / args.output.name
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument(
        "--test-section",
        choices=("trainingSamples", "testingSamples"),
        default="trainingSamples",
        help="Use the original held-out split or its separate testingSamples recordings",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--cube",
        type=Path,
        help="Directory for the generated Cube AI deployment and replay",
    )
    parser.add_argument("--stedgeai", default="stedgeai")
    parser.add_argument(
        "--runtime-directory",
        type=Path,
        help="ST AI middleware directory. Defaults to the installation next to stedgeai.",
    )
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("--threads and --batch-size must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
