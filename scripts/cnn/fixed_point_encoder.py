"""Torch implementation of the firmware's fixed-point CNN encoder."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

FixedPointMatrix = tuple[Tensor, Tensor, Tensor]


class _Projection(nn.Module):
    def __init__(
        self,
        matrix: FixedPointMatrix,
        input_features: int,
        max_input: int,
    ) -> None:
        super().__init__()
        weight, bias, shift = matrix
        if (
            weight.dtype != torch.int16
            or bias.dtype != torch.int64
            or shift.dtype != torch.int64
            or weight.ndim != 2
            or weight.shape[0] == 0
            or weight.shape[1] != input_features
            or bias.shape != (weight.shape[0],)
            or shift.shape != bias.shape
        ):
            raise ValueError(
                "Expected int16 weights and matching int64 biases and shifts"
            )
        if ((shift < 0) | (shift > 30)).any():
            raise ValueError("Fixed-point shifts must be between zero and thirty")
        weight_bound = weight.to(torch.int64).abs().sum(1) * max_input
        limits = torch.iinfo(torch.int64)
        if (
            (bias < limits.min + weight_bound) | (bias > limits.max - weight_bound)
        ).any():
            raise ValueError("Fixed-point projection may overflow its accumulator")
        self.register_buffer("weight", weight.T.contiguous().clone())
        self.register_buffer("bias", bias.contiguous().clone())
        self.register_buffer("shift", shift.contiguous().clone())

    def forward(self, inputs: Tensor) -> Tensor:
        total = (
            torch.mm(inputs.to(torch.int64), self.weight.to(torch.int64)) + self.bias
        )
        shifted = torch.bitwise_right_shift(total, self.shift)
        return shifted.clamp(0, 32767).to(torch.int16)


class _TemporalProjection(nn.Module):
    def __init__(
        self,
        matrix: FixedPointMatrix,
        samples: int,
        input_features: int,
        stride: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.projection = _Projection(matrix, 7 * input_features, 32767)
        centers = torch.arange(0, samples, stride)
        taps = centers[:, None] + (torch.arange(7) - 3) * dilation
        # Route each out-of-window tap to a shared zero row.
        rows = torch.where((taps >= 0) & (taps < samples), taps, samples)
        self.register_buffer("rows", rows.flatten())
        self.register_buffer(
            "zero_row", torch.zeros((1, input_features), dtype=torch.int16)
        )
        self.output_samples = len(centers)

    def forward(self, features: Tensor) -> Tensor:
        padded = torch.cat((features, self.zero_row), dim=0)
        patch = padded.index_select(0, self.rows).reshape(self.output_samples, -1)
        return self.projection(patch)


class FixedPointEncoder(nn.Module):
    """Map one [1, 8, T] raw ADC window to its [1, 64] int16 embedding.

    The ExecuTorch portable runtime takes signed int16 ADC storage. Raw 12-bit
    ADC codes retain their values and bytes when carried in this dtype.
    """

    def __init__(self, matrices: Mapping[str, FixedPointMatrix], samples: int) -> None:
        super().__init__()
        if samples not in (200, 400) or matrices["kConv4"][0].shape[0] != 64:
            raise ValueError("Expected a 200- or 400-sample encoder with 64 features")
        self.mixer = _Projection(matrices["kMixer"], 8, 65535)
        self.conv2 = _TemporalProjection(
            matrices["kConv2"], samples, self.mixer.weight.shape[1], 2, 1
        )
        self.conv3 = _TemporalProjection(
            matrices["kConv3"],
            samples // 2,
            self.conv2.projection.weight.shape[1],
            2,
            2,
        )
        self.conv4 = _TemporalProjection(
            matrices["kConv4"],
            samples // 4,
            self.conv3.projection.weight.shape[1],
            1,
            4,
        )
        pool_length = samples // 4
        self.pool_rounding = pool_length // 2
        self.register_buffer("pool_shift", torch.tensor(32))
        # Round the reciprocal up. For the supported lengths, multiplying
        # any nonnegative pool sum by this reciprocal adds less than 1/length
        # to the quotient, so shifting gives exactly the integer division.
        self.pool_multiplier = ((1 << 32) + pool_length - 1) // pool_length

    def forward(self, counts: Tensor) -> Tensor:
        adc = counts.to(torch.int64).squeeze(0).transpose(0, 1)
        activations = self.conv4(self.conv3(self.conv2(self.mixer(adc))))
        total = activations.sum(dim=0, keepdim=True, dtype=torch.int64)
        rounded = (total + self.pool_rounding) * self.pool_multiplier
        return torch.bitwise_right_shift(rounded, self.pool_shift).to(torch.int16)
