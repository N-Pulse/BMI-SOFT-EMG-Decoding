"""Bundle executable split CNN–GRU exports of the existing fixed-point models."""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .fixed_point_encoder import FixedPointEncoder
from .fixed_point_gru import FixedPointGRU
from .fixed_point_parameters import gru_fingerprint, read_parameters, sha256

VARIANTS = {
    "1user": ("baseline", "full", "compact", "smaller", "tiny"),
    "50user": ("baseline", "full", "compact", "medium", "smaller"),
}
REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO / "artifacts/cnn"
SOURCE = ARTIFACTS / "integer_comparison"
OUTPUT = ARTIFACTS / "EMG-CNN-GRU_fixed-point-models"
FIRMWARE = REPO.parent / "BMI-EMG-Firmware/emg_processing"
ONNX_OPSET = 18


def reference_embeddings(
    weights: Path, kernel: Path, windows: np.ndarray, scratch: Path
) -> np.ndarray:
    """Use the unchanged firmware kernels as the independent CNN reference."""
    scratch.mkdir()
    source = scratch / "reference_encoder.cpp"
    source.write_text(
        """#include "integer_model.h"
using Window = uint16_t[8][IntegerModel::kSamples];
extern "C" void ReferenceEncoder(const Window *windows, int16_t *embeddings, int count)
{
    IntegerModel::EncoderScratch work{};
    for (int i = 0; i < count; ++i)
        IntegerModel::Encode(windows[i], embeddings + i * IntegerModel::kHidden, work);
}
""",
        encoding="ascii",
    )
    library = scratch / "reference_encoder.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-I",
            str(kernel.parent),
            "-I",
            str(weights),
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    encode = ctypes.CDLL(str(library)).ReferenceEncoder
    encode.restype = None
    encode.argtypes = [
        np.ctypeslib.ndpointer(np.uint16, 3, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(np.int16, 2, flags="C_CONTIGUOUS"),
        ctypes.c_int,
    ]
    reference = np.empty((len(windows), 64), dtype=np.int16)
    encode(windows, reference, len(windows))
    return reference


def export_onnx(
    model: nn.Module,
    example: torch.Tensor,
    path: Path,
    input_name: str,
    output_name: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=[input_name],
        output_names=[output_name],
        opset_version=ONNX_OPSET,
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    checked = onnx.shape_inference.infer_shapes(graph, strict_mode=True).graph
    integral = {
        onnx.TensorProto.BOOL,
        onnx.TensorProto.UINT8,
        onnx.TensorProto.UINT16,
        onnx.TensorProto.UINT32,
        onnx.TensorProto.UINT64,
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT16,
        onnx.TensorProto.INT32,
        onnx.TensorProto.INT64,
    }
    if any(
        value.type.tensor_type.elem_type not in integral
        for value in (*checked.input, *checked.value_info, *checked.output)
    ) or any(value.data_type not in integral for value in checked.initializer):
        raise ValueError(f"An exported tensor in {path.name} is not integer or boolean")
    onnx.save(graph, path)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def run(value: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(session.run(None, {input_name: value.numpy()})[0])

    return run


def export_pte(
    model: nn.Module, example: torch.Tensor, path: Path
) -> Callable[[torch.Tensor], torch.Tensor]:
    from executorch.exir import EdgeCompileConfig, to_edge
    from executorch.runtime import Runtime

    config = EdgeCompileConfig(
        _core_aten_ops_exception_list=[
            torch.ops.aten.bitwise_right_shift.Tensor,
            torch.ops.aten.bitwise_right_shift.Tensor_Scalar,
        ]
    )
    lowered = to_edge(
        torch.export.export(model, (example,), strict=True), compile_config=config
    ).to_executorch()
    path.write_bytes(lowered.buffer)
    program = Runtime.get().load_program(str(path))

    def run(value: torch.Tensor) -> torch.Tensor:
        return program.load_method("forward").execute([value])[0]

    return run


def export_stage(
    model: nn.Module,
    values: torch.Tensor,
    reference: np.ndarray,
    stem: Path,
    input_name: str,
    output_name: str,
) -> None:
    model.eval()
    (example,) = values[:1].split(1)
    script = torch.jit.freeze(torch.jit.trace(model, example, check_trace=False))
    script_path = stem.with_suffix(".pt")
    script.save(str(script_path))
    traced = torch.jit.load(str(script_path)).eval()
    onnx_model = export_onnx(
        model, example, stem.with_suffix(".onnx"), input_name, output_name
    )
    pte_stem = stem
    pte_values = values
    if values.dtype == torch.uint16:
        # ADC codes are at most 4095. Signed and unsigned 16-bit containers
        # therefore have identical bytes and values. Portable ExecuTorch 1.6
        # supports widening the signed container to its accumulator type.
        pte_stem = stem.with_name(stem.name.replace("uint16-in", "int16-rawADC-in"))
        pte_values = values.view(torch.int16)
    pte_path = pte_stem.with_suffix(".pte")
    pte = export_pte(model, pte_values[:1], pte_path)
    for format_name, run, inputs in (
        ("pt", traced, values),
        ("onnx", onnx_model, values),
        ("pte", pte, pte_values),
    ):
        for index, value in enumerate(inputs.split(1)):
            result = run(value).detach().cpu().numpy()
            expected = reference[index : index + 1]
            if result.dtype != expected.dtype or result.shape != expected.shape:
                raise ValueError(
                    f"{stem.name}.{format_name} has the wrong output contract"
                )
            np.testing.assert_array_equal(
                result,
                expected,
                err_msg=f"{stem.name}.{format_name}, replay input {index}",
            )


def export_pair(
    root: Path, source: Path, kernel: Path, cohort: str, variant: str, scratch: Path
) -> str:
    deployment = source / cohort / variant / "deployment"
    metadata, matrices, table = read_parameters(deployment)
    if sha256(kernel) != metadata["kernel_sha256"]:
        raise ValueError(
            f"{cohort}/{variant} was exported with a different firmware kernel"
        )
    samples = metadata["window_size_samples"]
    rate = metadata["sampling_rate_hz"]
    widths = "-".join(str(width) for width in metadata["widths"])
    name = f"{cohort}_{variant}_{rate}Hz"
    pair = root / cohort / f"{variant}_{rate}Hz_filters-{widths}"
    raw = np.load(deployment / "sequence_inputs.npy", allow_pickle=False)
    logits = np.load(deployment / "sequence_reference_outputs.npy", allow_pickle=False)
    if raw.dtype != np.uint16 or raw.shape[2:] != (8, samples) or raw.max() > 4095:
        raise ValueError(f"Invalid raw ADC replay data in {deployment}")
    windows = np.ascontiguousarray(raw.reshape(-1, 8, samples))
    reference = reference_embeddings(deployment, kernel, windows, scratch / name)
    context_length = metadata["sequence_length"]
    grouped = reference.reshape(*raw.shape[:2], 64)
    contexts = np.stack(
        [
            stream[index : index + context_length]
            for stream in grouped
            for index in range(len(stream) - context_length + 1)
        ]
    )

    cnn = pair / "cnn"
    gru = pair / "gru"
    cnn.mkdir(parents=True)
    gru.mkdir()
    print(f"Exporting {name}  [{widths}]", flush=True)
    export_stage(
        FixedPointEncoder(matrices, samples),
        torch.from_numpy(windows),
        reference,
        cnn / f"{name}_CNN_uint16-in_int16-out_filters-{widths}",
        "adc_counts",
        "embedding",
    )
    export_stage(
        FixedPointGRU(matrices, table),
        torch.from_numpy(contexts),
        logits.reshape(-1, len(metadata["class_labels"])),
        gru / f"{name}_GRU_int16-in_int32-out_filters-{widths}",
        "embeddings",
        "logits",
    )
    print(
        f"  Verified {len(windows)} CNN windows and {len(contexts)} GRU contexts per format",
        flush=True,
    )
    return gru_fingerprint(matrices, table)


def archive(source: Path, output: Path, firmware: Path) -> None:
    if output.exists():
        raise FileExistsError(
            f"Destination already exists. Choose a new --output: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(
        prefix="emg-model-archive-", dir=output.parent
    ) as temporary:
        scratch = Path(temporary)
        root = scratch / "archive"
        kernel = firmware / "Core/Inc/integer_model.h"
        classifiers = {
            export_pair(root, source, kernel, cohort, variant, scratch)
            for cohort, variants in VARIANTS.items()
            for variant in variants
        }
        root.rename(output)
    print(f"Verified {len(classifiers)} distinct GRU parameter sets", flush=True)
    print(f"Archive ready at {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--firmware", type=Path, default=FIRMWARE)
    args = parser.parse_args()
    archive(args.source.resolve(), args.output.resolve(), args.firmware.resolve())


if __name__ == "__main__":
    main()
