"""Read the exact integer parameters already exported for the STM32 decoder."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

TensorMatrix = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
MATRIX = re.compile(
    r"^inline constexpr Matrix<(\d+), (\d+)> (\w+) = (\{[^;]+\});$", re.MULTILINE
)
TANH_TABLE = re.compile(
    r"^inline constexpr int16_t kTanh\[\] = (\{[^;]+\});$", re.MULTILINE
)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_parameters(
    deployment: Path,
) -> tuple[dict, dict[str, TensorMatrix], torch.Tensor]:
    metadata = json.loads((deployment / "metadata.json").read_text(encoding="utf-8"))
    header = deployment / "integer_weights.h"
    if (
        metadata["reference_backend"] != "integer-cnn-gru"
        or metadata["input_type"] != "uint16"
        or metadata["reference_dtype"] != "int32"
        or sha256(header) != metadata["weights_sha256"]
    ):
        raise ValueError(f"Invalid fixed-point export in {deployment}")
    mixer, conv2, conv3, conv4 = metadata["widths"]
    expected = {
        "kMixer": (mixer, 8),
        "kConv2": (conv2, mixer * 7),
        "kConv3": (conv3, conv2 * 7),
        "kConv4": (conv4, conv3 * 7),
        "kInput": (192, 64),
        "kRecurrent": (192, 64),
        "kReadout": (6, 64),
    }
    params = {}
    source = header.read_text(encoding="ascii")
    for rows, columns, name, literal in MATRIX.findall(source):
        if expected.get(name) != (int(rows), int(columns)) or name in params:
            raise ValueError(f"Unexpected matrix {name} in {header}")
        values = json.loads(literal.replace("{", "[").replace("}", "]"))
        weight, bias, shift = (torch.tensor(item, dtype=torch.int64) for item in values)
        if (
            tuple(weight.shape) != expected[name]
            or bias.shape != (int(rows),)
            or shift.shape != (int(rows),)
            or (weight.abs() > 32767).any()
            or ((shift < 1) | (shift > 30)).any()
        ):
            raise ValueError(f"Invalid integer values in {header} matrix {name}")
        params[name] = (weight.to(torch.int16), bias, shift)

    table = TANH_TABLE.search(source)
    if params.keys() != expected.keys() or table is None:
        raise ValueError(f"Missing model parameters in {header}")
    values = json.loads(table[1].replace("{", "[").replace("}", "]"))
    if len(values) != 1153 or not all(0 <= value <= 32767 for value in values):
        raise ValueError(f"Invalid fixed-point activation table in {header}")
    return metadata, params, torch.tensor(values, dtype=torch.int16)


def gru_fingerprint(params: dict[str, TensorMatrix], table: torch.Tensor) -> str:
    """Identify the complete classifier, independent of CNN geometry."""
    digest = hashlib.sha256()
    for name in ("kInput", "kRecurrent", "kReadout"):
        for tensor in params[name]:
            array = tensor.numpy()
            digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False))
    digest.update(table.numpy().astype("<i2", copy=False))
    return digest.hexdigest()
