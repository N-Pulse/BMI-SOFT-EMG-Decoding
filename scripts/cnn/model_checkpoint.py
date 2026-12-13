"""Recover the floating-point model weights from a CNN–GRU checkpoint."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from .cnn import TCNN
from .training import TCNNConfig, build_tcnn


def floating_point_model(checkpoint: dict[str, Any]) -> TCNN:
    model = build_tcnn(
        TCNNConfig(**checkpoint["model_config"]), len(checkpoint["class_labels"])
    )
    weights = checkpoint["state_dict"]
    if "encoder.blocks.0.conv.weight" not in weights:
        model.load_state_dict(weights)
        return model

    # Older checkpoints stored the trainable weights in a wrapped encoder and
    # unrolled classifier. Recover the weights in the standard training layout.
    state = model.state_dict()
    for index in range(4):
        source = f"encoder.blocks.{index}.conv"
        destination = f"block{index + 1}.0"
        weight = weights[f"{source}.weight"]
        state[f"{destination}.weight"] = (
            weight.transpose(1, 3).contiguous() if index == 0 else weight
        )
        state[f"{destination}.bias"] = weights[f"{source}.bias"]
    state["sequence_gru.weight_ih_l0"] = (
        weights["classifier.input_weight"].t().contiguous()
    )
    state["sequence_gru.weight_hh_l0"] = weights["classifier.recurrent_weight"]
    state["sequence_gru.bias_ih_l0"] = weights["classifier.input_bias"]
    state["sequence_gru.bias_hh_l0"] = weights["classifier.recurrent_bias"]
    state["sequence_classifier.weight"] = weights["classifier.classifier.weight"]
    state["sequence_classifier.bias"] = weights["classifier.classifier.bias"]
    model.load_state_dict(state)
    return model


@torch.no_grad()
def narrower_model(
    checkpoint: dict[str, Any], filters: tuple[int, int, int, int]
) -> TCNN:
    """Warm-start a narrower encoder while preserving the recurrent interface."""
    source = floating_point_model(checkpoint)
    config = TCNNConfig(**checkpoint["model_config"])
    if (
        len(filters) != 4
        or filters[-1] != config.n_filters[-1]
        or any(
            new <= 0 or new > old
            for new, old in zip(filters, config.n_filters, strict=True)
        )
    ):
        raise ValueError("Use narrower CNN blocks and keep the embedding size")
    if filters == tuple(config.n_filters):
        return source

    target = build_tcnn(
        replace(config, n_filters=filters), len(checkpoint["class_labels"])
    )
    target.sequence_gru.load_state_dict(source.sequence_gru.state_dict())
    target.sequence_classifier.load_state_dict(source.sequence_classifier.state_dict())
    source_convs = [
        source.block1[0],
        source.block2[0],
        source.block3[0],
        source.block4[0],
    ]
    target_convs = [
        target.block1[0],
        target.block2[0],
        target.block3[0],
        target.block4[0],
    ]
    previous = torch.arange(source_convs[0].in_channels)
    for index, (old, new, width) in enumerate(
        zip(source_convs, target_convs, filters, strict=True)
    ):
        weight = old.weight.index_select(1, previous)
        retained = torch.arange(old.out_channels)
        if width < old.out_channels:
            incoming = weight.square().sum(dim=(1, 2, 3))
            outgoing = source_convs[index + 1].weight.square().sum(dim=(0, 2, 3))
            retained = (
                (incoming * outgoing)
                .argsort(descending=True, stable=True)[:width]
                .sort()
                .values
            )
        new.weight.copy_(weight.index_select(0, retained))
        new.bias.copy_(old.bias.index_select(0, retained))
        previous = retained
    return target
