"""Generate and verify raw UINT16-input Cube AI artifacts used by firmware."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx

from .create_stm32_validation_data import file_sha256
from .export_st_uint16 import ADC_LEVELS

CNN_NAME = "emg_cnn"
GRU_NAME = "emg_gru"


@dataclass(frozen=True)
class STStage:
    model: Path
    header: Path
    input_name: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    input_dtype: np.dtype
    signature: str
    resources: dict[str, int]

    @classmethod
    def load(cls, model: Path, generated_directory: Path, name: str) -> STStage:
        graph = onnx.load(model).graph
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise ValueError(f"{model} must have one input and one output")
        header = generated_directory / f"{name}.h"
        source = header.read_text()
        expected = ("U16" if name == CNN_NAME else "FLOAT32", "FLOAT32")
        for port, data_format, value in zip(
            ("IN", "OUT"), expected, (*graph.input, *graph.output), strict=True
        ):
            tensor = f"STAI_{name.upper()}_{port}_1"
            if not re.search(
                rf"^#define {tensor}_FORMAT\s+\(STAI_FORMAT_{data_format}\)",
                source,
                re.MULTILINE,
            ):
                raise ValueError(f"{header} must expose {data_format} for {tensor}")
            expected_type = (
                onnx.TensorProto.UINT16
                if data_format == "U16"
                else onnx.TensorProto.FLOAT
            )
            if value.type.tensor_type.elem_type != expected_type:
                raise ValueError(f"{model} must expose {data_format} for {value.name}")
        signature = re.search(r'_ORIGIN_MODEL_SIGNATURE\s+"(0x[0-9a-f]+)"', source)
        if signature is None:
            raise ValueError(f"{header} does not identify its source model")
        input_shape, output_shape = (
            tuple(dimension.dim_value for dimension in io.type.tensor_type.shape.dim)
            for io in (graph.input[0], graph.output[0])
        )
        if any(size < 1 for size in (*input_shape, *output_shape)):
            raise ValueError(f"{model} must use static windows and sequences")
        resources = {}
        for metric, suffix in (
            ("macc", "MACC_NUM"),
            ("arena_bytes", "ACTIVATIONS_SIZE_BYTES"),
            ("weight_bytes", "WEIGHTS_SIZE_BYTES"),
        ):
            definition = re.search(
                rf"^#define STAI_{name.upper()}_{suffix}\s+\((\d+)\)",
                source,
                re.MULTILINE,
            )
            if definition is None:
                raise ValueError(f"{header} has no generated {metric} value")
            resources[metric] = int(definition[1])
        return cls(
            model,
            header,
            graph.input[0].name,
            input_shape,
            output_shape,
            np.dtype(np.uint16 if name == CNN_NAME else np.float32),
            signature[1],
            resources,
        )

    def run(
        self, stedgeai: str, values: np.ndarray, scratch: Path
    ) -> tuple[np.ndarray, float | None]:
        scratch.mkdir()
        sample = scratch / "inputs.npz"
        np.savez(sample, **{self.input_name: values})
        result_path = scratch / "output"
        result = subprocess.run(
            [
                stedgeai,
                "validate",
                "--target",
                "stm32wb",
                "--mode",
                "host-io-only",
                "--no-exec-model",
                "--optimization",
                "time",
                "--model",
                str(self.model.resolve()),
                "--valinput",
                str(sample),
                "--workspace",
                str(scratch / "workspace"),
                "--output",
                str(result_path),
                "--quiet",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if result.returncode:
            details = "\n".join(result.stdout.splitlines()[-24:])
            raise RuntimeError(
                f"ST validation failed for {self.model.name}:\n{details}"
            )
        info = json.loads((result_path / "network_c_info_valid.json").read_text())
        signature = info["environment"]["tools"][0]["input_model"]["model_files"][0][
            "signature"
        ]
        if signature != self.signature:
            raise ValueError(
                f"ST host validation did not use the generated model for {self.model}"
            )
        received = np.load(
            result_path / "network_val_c_inputs_1.npy", allow_pickle=False
        )
        output = np.load(
            result_path / "network_val_c_outputs_1.npy", allow_pickle=False
        )
        if received.dtype != self.input_dtype or output.dtype != np.float32:
            raise ValueError(
                f"Unexpected host I/O types for {self.model}: {received.dtype}, {output.dtype}"
            )
        np.testing.assert_array_equal(received.reshape(values.shape), values)
        if not np.isfinite(output).all():
            raise ValueError(
                f"ST host validation produced non-finite scores for {self.model}"
            )
        report = (result_path / "network_validate_report.txt").read_text()
        duration = re.search(r"duration\s*:\s+([\d.]+) ms by sample", report)
        return output.reshape(-1, *self.output_shape[1:]), float(
            duration[1]
        ) if duration else None


@dataclass
class STDeployment:
    cnn: STStage
    gru: STStage
    output_directory: Path
    stedgeai: str
    host_timings_ms: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if (
            len(self.cnn.input_shape) != 4
            or self.cnn.input_shape[0] != 1
            or self.cnn.input_shape[1] != 8
            or self.cnn.input_shape[2] not in (200, 400)
            or self.cnn.input_shape[3:] != (1,)
            or self.gru.input_shape != (1, 5, 64)
            or self.cnn.output_shape != (1, 64)
            or self.gru.output_shape != (1, 6)
        ):
            raise ValueError(
                "Incompatible board input, embedding, sequence, or label dimensions"
            )

    @property
    def resources(self) -> dict[str, dict[str, int]]:
        return {"cnn": self.cnn.resources, "gru": self.gru.resources}

    def predict(
        self,
        raw_windows: np.ndarray,
        context_indices: np.ndarray,
        *,
        batch_size: int = 32768,
    ) -> np.ndarray:
        """Run each raw ADC window once and reuse its embedding in every GRU context."""
        shape = self.cnn.input_shape[1:3]
        if raw_windows.ndim != 3 or raw_windows.shape[1:] != shape:
            raise ValueError(
                f"Expected raw windows shaped [windows, {shape[0]}, {shape[1]}]"
            )
        if (
            raw_windows.dtype != np.uint16
            or not len(raw_windows)
            or raw_windows.max() >= ADC_LEVELS
        ):
            raise ValueError("Raw windows must contain unsigned 12-bit ADC counts")
        if (
            context_indices.ndim != 2
            or context_indices.shape[1] != self.gru.input_shape[1]
            or not np.issubdtype(context_indices.dtype, np.integer)
            or not len(context_indices)
            or context_indices.min() < 0
            or context_indices.max() >= len(raw_windows)
        ):
            raise ValueError("Invalid GRU context windows")
        if batch_size < 1:
            raise ValueError("The host validation batch size must be positive")

        self.host_timings_ms = {}
        embeddings = self._run_batches(
            self.cnn, raw_windows[..., None], batch_size, "cnn"
        )
        logits = self._run_batches(
            self.gru, embeddings[context_indices], batch_size, "gru"
        )
        if "cnn" in self.host_timings_ms and "gru" in self.host_timings_ms:
            self.host_timings_ms["total"] = sum(self.host_timings_ms.values())
        return logits

    def _run_batches(
        self, stage: STStage, inputs: np.ndarray, batch_size: int, name: str
    ) -> np.ndarray:
        outputs = []
        total_time = 0.0
        timed_samples = 0
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size]
            with TemporaryDirectory(prefix=f"emg-host-{name}-") as work:
                output, mean_ms = stage.run(self.stedgeai, batch, Path(work) / "run")
            outputs.append(output)
            if mean_ms is not None:
                total_time += mean_ms * len(batch)
                timed_samples += len(batch)
        if timed_samples:
            self.host_timings_ms[name] = total_time / timed_samples
        return np.concatenate(outputs)

    def write_replay(
        self,
        raw_cases: np.ndarray,
        logits: np.ndarray,
        labels: np.ndarray,
        metadata: dict,
    ) -> Path:
        """Export same-trial consecutive windows with references for each steady hop."""
        if raw_cases.ndim != 4 or raw_cases.shape[2:] != self.cnn.input_shape[1:3]:
            raise ValueError(
                "Replay cases must contain raw ADC windows in CNN input order"
            )
        cases, windows, channels, samples = raw_cases.shape
        sequence = self.gru.input_shape[1]
        classes = self.gru.output_shape[1]
        if raw_cases.dtype != np.uint16 or not cases or windows < sequence:
            raise ValueError(
                "Replay cases must have enough unsigned 12-bit ADC windows"
            )
        if raw_cases.max() >= ADC_LEVELS:
            raise ValueError("Replay ADC counts exceed 12 bits")
        if logits.dtype != np.float32 or logits.shape != (
            cases,
            windows - sequence + 1,
            classes,
        ):
            raise ValueError("Replay requires one float32 logit vector per steady hop")
        if labels.shape != (cases,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Replay requires an integer gesture label per case")
        if labels.min() < 0 or labels.max() >= classes:
            raise ValueError("Replay labels exceed the class range")
        hop = samples // 2
        if not np.array_equal(raw_cases[:, :-1, :, hop:], raw_cases[:, 1:, :, :hop]):
            raise ValueError(
                "Replay fixtures must contain contiguous, overlapping windows"
            )
        sampling_rate_hz = samples * 5
        details = {
            **metadata,
            "reference_backend": "stedgeai-host-uint16-input-fp32",
            "encoder_signature": self.cnn.signature,
            "classifier_signature": self.gru.signature,
            "onnx_sha256": {
                stage.model.name: file_sha256(stage.model)
                for stage in (self.cnn, self.gru)
            },
            "sampling_rate_hz": sampling_rate_hz,
            "window_size_samples": samples,
            "window_step_samples": hop,
            "sequence_length": sequence,
            "sequence_count": cases,
            "sequence_shape": list(raw_cases.shape),
            "input_type": "uint16",
            "reference_dtype": "float32",
            "label_accuracy_of_reference_model": float(
                np.mean(logits.argmax(-1) == labels[:, None])
            ),
        }
        geometry = {
            "SAMPLE_RATE_HZ": sampling_rate_hz,
            "WINDOW_SAMPLES": samples,
            "HOP_SAMPLES": hop,
            "CHANNEL_COUNT": channels,
            "SEQUENCE_LENGTH": sequence,
            "EMBEDDING_SIZE": self.gru.input_shape[-1],
            "CLASS_COUNT": classes,
        }
        destination = self.output_directory / "deployment"
        with TemporaryDirectory(
            prefix="emg-replay-", dir=self.output_directory
        ) as temporary:
            staging = Path(temporary) / "deployment"
            staging.mkdir()
            np.save(staging / "sequence_inputs.npy", raw_cases)
            np.save(staging / "sequence_reference_outputs.npy", logits)
            np.save(staging / "labels.npy", labels.astype(np.int64))
            (staging / "metadata.json").write_text(json.dumps(details, indent=2) + "\n")
            write_model_header(staging / "emg_model_config.h", details, geometry)
            staging.rename(destination)
        return destination


def write_model_header(path: Path, metadata: dict, geometry: dict[str, int]) -> None:
    definitions = "\n".join(
        f"#define EMG_MODEL_{name} {value}" for name, value in geometry.items()
    )
    checkpoint_hash = metadata["checkpoint_sha256"]
    with path.open("w", encoding="ascii") as header:
        header.write(
            f"""// Generated from checkpoint SHA-256 {checkpoint_hash}
#pragma once

#include <cstdint>

{definitions}

namespace EmgModel
{{
inline constexpr char kEncoderSignature[] = "{metadata["encoder_signature"]}";
inline constexpr char kClassifierSignature[] = "{metadata["classifier_signature"]}";
}} // namespace EmgModel
"""
        )


def load_st_deployment(
    cnn_onnx: Path,
    gru_onnx: Path,
    generated_directory: Path,
    output_directory: Path,
    *,
    stedgeai: str = "stedgeai",
) -> STDeployment:
    return STDeployment(
        STStage.load(cnn_onnx, generated_directory / "CNN/AI/App", CNN_NAME),
        STStage.load(gru_onnx, generated_directory / "GRU/AI/App", GRU_NAME),
        output_directory,
        str(stedgeai),
    )


def generate_st_deployment(
    cnn_onnx: Path,
    gru_onnx: Path,
    output_directory: Path,
    *,
    stedgeai: str = "stedgeai",
    runtime_directory: Path,
    checkpoint_sha256: str | None = None,
) -> STDeployment:
    """Generate the UINT16-input encoder and floating-point classifier."""
    output_directory = output_directory.resolve()
    if output_directory.exists():
        raise FileExistsError(
            f"Choose a fresh deployment directory: {output_directory}"
        )
    runtime_directory = runtime_directory.resolve()
    runtime_name = "NetworkRuntime1210_CM33_GCC.a"
    runtime_library = runtime_directory / "Lib" / runtime_name
    if not runtime_library.is_file():
        runtime_library = runtime_directory / "Lib/GCC/ARMCortexM33" / runtime_name
    if not runtime_library.is_file() or not (runtime_directory / "Inc").is_dir():
        raise ValueError(f"Missing the Cortex-M33 runtime in {runtime_directory}")

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix="emg-cube-ai-", dir=output_directory.parent
    ) as directory:
        scratch = Path(directory)
        bundle = scratch / "bundle"
        generated = bundle / "Generated_Cube_AI"
        bundle.mkdir()
        for model, name, stage in (
            (cnn_onnx, CNN_NAME, "CNN"),
            (gru_onnx, GRU_NAME, "GRU"),
        ):
            destination = generated / stage / "AI" / "App"
            destination.mkdir(parents=True)
            bundled_model = bundle / f"{name}.onnx"
            shutil.copy2(model, bundled_model)
            generate_stage(
                str(stedgeai), bundled_model, name, destination, scratch / stage
            )
        middleware = generated / "CNN/Middlewares/ST/AI"
        (middleware / "Lib").mkdir(parents=True)
        (middleware / "Inc").symlink_to(
            runtime_directory / "Inc", target_is_directory=True
        )
        (middleware / "Lib" / runtime_name).symlink_to(runtime_library)
        if checkpoint_sha256 is not None:
            (bundle / "checkpoint.sha256").write_text(
                checkpoint_sha256 + "\n", encoding="ascii"
            )
        load_st_deployment(
            bundle / f"{CNN_NAME}.onnx",
            bundle / f"{GRU_NAME}.onnx",
            generated,
            bundle,
            stedgeai=stedgeai,
        )
        bundle.rename(output_directory)
    return load_st_deployment(
        output_directory / f"{CNN_NAME}.onnx",
        output_directory / f"{GRU_NAME}.onnx",
        output_directory / "Generated_Cube_AI",
        output_directory,
        stedgeai=stedgeai,
    )


def generate_stage(
    stedgeai: str, model: Path, name: str, output: Path, workspace: Path
) -> None:
    result = subprocess.run(
        [
            stedgeai,
            "generate",
            "--target",
            "stm32wb",
            "--optimization",
            "time",
            "--name",
            name,
            "--model",
            str(model.resolve()),
            "--workspace",
            str(workspace.resolve()),
            "--output",
            str(output.resolve()),
            "--quiet",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"ST generation failed for {name}:\n"
            + "\n".join(result.stdout.splitlines()[-24:])
        )
    report = (output / f"{name}_generate_report.txt").read_text()
    operations = re.findall(
        r"^((?:smul|op)_\S+)\s+([\d,]+)\s+[\d.]+%", report, re.MULTILINE
    )
    active = {
        operation for operation, count in operations if int(count.replace(",", "")) > 0
    }
    info = json.loads((output / f"{name}_c_info.json").read_text())
    formats = {buffer["format"] for buffer in info["buffers"]}
    quantized_formats = {
        dtype for dtype in formats if "_Q" in dtype or dtype.endswith(("S8", "U8"))
    }
    if (
        not active
        or quantized_formats
        or any("_s8" in op or "_u8" in op for op in active)
    ):
        raise ValueError(
            f"ST generation did not produce the expected floating-point {name}: "
            f"operations={sorted(active)}, quantized buffers={sorted(quantized_formats)}"
        )
