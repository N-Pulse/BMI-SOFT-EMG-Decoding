"""Export a split CNN–GRU with raw UINT16 ADC input and FP32 inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .cnn import TCNN
from .export_executorch import SequenceClassifier
from .model_checkpoint import floating_point_model

ADC_MIDPOINT = 2048
ADC_LEVELS = 4096


class RawWindowEncoder(nn.Module):
    """Keep the physical ADC codes at the model boundary."""

    def __init__(self, model: TCNN, normalization: dict[str, Any]) -> None:
        super().__init__()
        self.model = model
        mean = torch.tensor(normalization["mean"], dtype=torch.float32)
        scale = (
            torch.tensor(normalization["standard_deviation"], dtype=torch.float32)
            + normalization["epsilon"]
        )
        if (
            mean.shape != (8,)
            or scale.shape != mean.shape
            or not torch.isfinite(mean).all()
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Expected valid normalization for eight ADC channels")
        self.register_buffer("mean", mean.view(1, 8, 1, 1))
        self.register_buffer("scale", scale.view(1, 8, 1, 1))

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        values = (
            (window.to(torch.float32) - ADC_MIDPOINT) / ADC_MIDPOINT - self.mean
        ) / self.scale
        mixer = self.model.block1[0]
        features = F.conv2d(values, mixer.weight.transpose(1, 3), mixer.bias).relu()
        features = self.model.block4(self.model.block3(self.model.block2(features)))
        return F.avg_pool2d(features, (features.shape[-2], 1)).flatten(1)


def export_uint16_onnx(
    checkpoint: dict[str, Any], output_directory: Path
) -> tuple[Path, Path]:
    """Trace both static stages for the firmware's ADC and streaming contracts."""
    import onnx

    windows = checkpoint["experiment_config"]["data"]["windows"]
    count = int(windows["size_samples"])
    if count not in (200, 400) or windows["sequence_length"] != 5:
        raise ValueError("Expected five 200 ms windows at 1 kHz or 2 kHz")
    model = floating_point_model(checkpoint).eval()
    if model.sequence_gru is None or model.sequence_classifier is None:
        raise ValueError("Expected a sequence model with a GRU classifier")
    cnn = RawWindowEncoder(model, checkpoint["input"]["normalization"]).eval()
    gru = SequenceClassifier(model.sequence_gru, model.sequence_classifier).eval()
    stages = (
        (
            cnn,
            torch.full((1, 8, count, 1), float(ADC_MIDPOINT)),
            "window",
            "embedding",
            "emg_cnn.onnx",
        ),
        (gru, torch.zeros((1, 5, 64)), "embeddings", "logits", "emg_gru.onnx"),
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, example, input_name, output_name, filename in stages:
        path = output_directory / filename
        with torch.no_grad():
            torch.onnx.export(
                stage,
                (example,),
                str(path),
                input_names=[input_name],
                output_names=[output_name],
                opset_version=17,
                dynamo=False,
            )
        if stage is cnn:
            # The TorchScript exporter cannot trace UINT16. The ONNX Cast
            # preserves the traced math and exposes the real ADC input type.
            graph = onnx.load(path)
            raw_input = graph.graph.input[0]
            raw_input.name = "adc_counts"
            raw_input.type.tensor_type.elem_type = onnx.TensorProto.UINT16
            graph.graph.node.insert(
                0,
                onnx.helper.make_node(
                    "Cast", [raw_input.name], [input_name], to=onnx.TensorProto.FLOAT
                ),
            )
            onnx.save(graph, path)
        onnx.checker.check_model(path, full_check=True)
        paths.append(path)
    return paths[0], paths[1]
