"""Export integer CNN–GRUs and compare the streaming firmware against FP32 on the Mac."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bmiemg.models.evaluation import evaluate_classification
from scripts.epn612.preprocess_uint16 import DEFAULT_OUTPUT, TWO_KHZ_OUTPUT

from .benchmark_1khz import BenchmarkInputs, build_benchmark_inputs, torch_scores
from .export_integer import calibration_windows, export_integer
from .train_1khz import ARTIFACTS

FIRMWARE = Path(__file__).resolve().parents[3] / "BMI-EMG-Firmware/emg_processing"
VARIANTS = {
    "1user": ("baseline", "full", "compact", "smaller", "tiny"),
    "50user": ("baseline", "full", "compact", "medium", "smaller"),
}


def compile_decoder(firmware: Path, deployment: Path, library: Path):
    compiler = os.environ.get("CXX", "c++")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "-DEMG_INTEGER",
            "-I",
            str(firmware / "Core/Inc"),
            "-I",
            str(deployment),
            str(firmware / "Core/Src/decoder.cpp"),
            str(Path(__file__).with_name("integer_host.cpp")),
            "-o",
            str(library),
        ],
        check=True,
    )
    run = ctypes.CDLL(str(library)).RunTrials
    run.restype = ctypes.c_int
    run.argtypes = [
        np.ctypeslib.ndpointer(np.uint16, 3, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int32, 1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        np.ctypeslib.ndpointer(np.int32, 2, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int64, 1, flags="C_CONTIGUOUS"),
    ]
    return run


def stream(run, inputs: BenchmarkInputs) -> tuple[np.ndarray, dict]:
    raw = np.ascontiguousarray(inputs.raw)
    lengths = np.array([group.count for group in inputs.groups], dtype=np.int32)
    count = inputs.continuous_count
    if (
        raw.max() > 4095
        or lengths.sum() != len(raw)
        or np.maximum(lengths - 4, 0).sum() != count
    ):
        raise ValueError("Invalid trial geometry or ADC counts")
    scores = np.empty((count, 6), dtype=np.int32)
    nanos = np.empty(count, dtype=np.int64)
    actual = run(raw, lengths, len(lengths), scores, nanos)
    if actual != count:
        raise RuntimeError(f"Decoder returned {actual}, expected {count} predictions")
    ms = nanos / 1e6
    return scores, {
        "mean": float(ms.mean()),
        "p50": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)),
        "max": float(ms.max()),
    }


def compare(inputs: BenchmarkInputs, checkpoint: dict, reference: dict, run):
    if inputs.trial_digest() != reference["held_out_trials_sha256"]:
        raise ValueError("FP32 and integer runs selected different trials")
    previous = reference["cube_ai"]
    if previous["class_agreement_with_pytorch"] != 1.0:
        raise ValueError("The reference classifier differs from the checkpoint")
    count = inputs.continuous_count
    baseline, _ = torch_scores(inputs, checkpoint, 128)
    predicted = baseline[:count].argmax(1)
    labels = np.asarray(checkpoint["class_labels"])
    truth = inputs.labels[:count]
    fp32 = evaluate_classification(labels[truth], labels[predicted])
    saved = previous["accuracy"]["continuous"]
    if (
        saved["count"] != count
        or saved["classification_report"] != fp32.classification_report
    ):
        raise ValueError(
            "Replayed FP32 classifier differs from the archived generated C"
        )
    scores, timing = stream(run, inputs)
    current = scores.argmax(1)
    metrics = evaluate_classification(labels[truth], labels[current])
    return scores, {
        "test_section": inputs.test_section,
        "count": count,
        "held_out_trials_sha256": inputs.trial_digest(),
        "fp32": {**fp32.as_dict(), "confusion_matrix": fp32.confusion_matrix.tolist()},
        "integer": {
            **metrics.as_dict(),
            "confusion_matrix": metrics.confusion_matrix.tolist(),
        },
        "changed": int((predicted != current).sum()),
        "corrected": int(((predicted != truth) & (current == truth)).sum()),
        "regressed": int(((predicted == truth) & (current != truth)).sum()),
        "fp32_st_host_mean_ms": previous["host_batch_one_stage_mean_ms"]["total"],
        "integer_decoder_host_ms": timing,
    }


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def benchmark_model(args, cohort: str, name: str):
    reference_root = args.reference / cohort
    root = args.output / cohort
    target = root / name
    held = json.loads((reference_root / f"{name}.json").read_text())
    checkpoint_path = Path(held["checkpoint"])
    if not checkpoint_path.exists():
        checkpoint_path = ARTIFACTS / checkpoint_path.relative_to(
            next(parent for parent in checkpoint_path.parents if parent.name == "cnn")
        )
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if f"{checkpoint['participant_count']}user" != cohort:
        raise ValueError("Wrong cohort for checkpoint")
    dataset_root = args.dataset_root
    if dataset_root is None:
        dataset_root = (
            DEFAULT_OUTPUT
            if checkpoint["input"]["sampling_rate_hz"] == 1000
            and DEFAULT_OUTPUT.is_dir()
            else TWO_KHZ_OUTPUT
        )
    metadata = json.loads(
        (reference_root / f"{name}_cube/deployment/metadata.json").read_text()
    )
    if metadata["checkpoint_sha256"] != digest:
        raise ValueError("The checkpoint hash differs from the FP32 bundle")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        bundle = Path(temp) / name
        deployment = bundle / "deployment"
        training = calibration_windows(checkpoint, dataset_root)
        details = export_integer(
            checkpoint,
            digest,
            training,
            args.firmware / "Core/Inc/integer_model.h",
            deployment,
        )
        run = compile_decoder(args.firmware, deployment, Path(temp) / "integer.so")
        results = {
            "cohort": cohort,
            "model": name,
            "widths": details["widths"],
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": digest,
            "host": platform.platform(),
            "splits": {},
        }
        for section in ("trainingSamples", "testingSamples"):
            inputs = build_benchmark_inputs(
                checkpoint, dataset_root, test_section=section
            )
            reference = (
                held
                if section == "trainingSamples"
                else json.loads((reference_root / f"{name}_separate.json").read_text())
            )
            scores, report = compare(inputs, checkpoint, reference, run)
            results["splits"][section] = report
            print(
                f"{cohort} {name} {section} | FP32 {report['fp32']['accuracy']:.3%} | "
                f"integer {report['integer']['accuracy']:.3%} | {report['changed']} switches | "
                f"{report['integer_decoder_host_ms']['mean']:.4f} ms",
                flush=True,
            )
            if section == "trainingSamples":
                raw, references = inputs.replay(6, 5, scores)
                np.save(deployment / "sequence_inputs.npy", raw)
                np.save(deployment / "sequence_reference_outputs.npy", references)
                np.save(deployment / "labels.npy", np.arange(6, dtype=np.int64))
                details.update(
                    split="test",
                    sequence_count=len(raw),
                    sequence_shape=list(raw.shape),
                )
                write_json(deployment / "metadata.json", details)
        write_json(bundle / "comparison.json", results)
        if target.exists():
            # Only replace this exporter's own completed bundle on an explicit rerun.
            if not (target / "comparison.json").is_file() or not args.replace:
                raise FileExistsError(target)
            backup = Path(temp) / "previous"
            target.rename(backup)
            try:
                bundle.rename(target)
            except BaseException:
                backup.rename(target)
                raise
        else:
            bundle.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=list(VARIANTS))
    parser.add_argument(
        "--model", help="Select one variant within the specified cohort"
    )
    parser.add_argument("--firmware", type=Path, default=FIRMWARE)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Override the dataset selected for each model's input rate",
    )
    parser.add_argument(
        "--reference", type=Path, default=ARTIFACTS / "uint16_comparison"
    )
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "integer_comparison")
    parser.add_argument(
        "--replace", action="store_true", help="Regenerate existing model bundles"
    )
    args = parser.parse_args()
    if args.model and args.model not in VARIANTS.get(args.cohort, ()):
        parser.error("Select a valid --cohort and --model pair")
    torch.set_num_threads(3)
    for cohort in [args.cohort] if args.cohort else VARIANTS:
        for name in [args.model] if args.model else VARIANTS[cohort]:
            if (
                not args.replace
                and (args.output / cohort / name / "comparison.json").is_file()
            ):
                print(f"Skipping completed {cohort} {name}", flush=True)
                continue
            benchmark_model(args, cohort, name)


if __name__ == "__main__":
    main()
