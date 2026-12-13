"""Represent the firmware's fixed-point classifier as portable Torch operations."""

import torch
from torch import nn


class _Projection(nn.Module):
    def __init__(self, matrix: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        super().__init__()
        weights, bias, shift = matrix
        self.register_buffer("weights", weights.detach().t().clone().contiguous())
        self.register_buffer("bias", bias.detach().clone())
        self.register_buffer("shift", shift.detach().clone())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # Bias already includes the rounding offset.
        total = (
            torch.mm(values.to(torch.int64), self.weights.to(torch.int64)) + self.bias
        )
        return torch.bitwise_right_shift(total, self.shift)


class FixedPointGRU(nn.Module):
    """Map a five-window INT16 embedding sequence to six INT32 Q16 logits."""

    def __init__(
        self,
        matrices: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        tanh_table: torch.Tensor,
    ) -> None:
        super().__init__()
        self.input_projection = _Projection(matrices["kInput"])
        self.recurrent_projection = _Projection(matrices["kRecurrent"])
        self.readout = _Projection(matrices["kReadout"])
        self.register_buffer("tanh_table", tanh_table.detach().clone())

    def _tanh(self, values: torch.Tensor, bits: int) -> torch.Tensor:
        # Q12 gate inputs use 32 codes per table step, or 64 for tanh(x / 2).
        # Clamp before indexing, then saturate exactly as the firmware does.
        step_size = 1 << bits
        absolute = values.abs()
        limit = 1152 * step_size
        magnitude = absolute.clamp(max=limit)
        index = torch.bitwise_right_shift(magnitude, bits).clamp(max=1151)
        remainder = magnitude - index * step_size
        flat_index = index.flatten()
        lower = torch.index_select(self.tanh_table, 0, flat_index).view_as(index)
        upper = torch.index_select(self.tanh_table, 0, flat_index + 1).view_as(index)
        change = upper.to(torch.int64) - lower.to(torch.int64)
        piece = torch.bitwise_right_shift(change * remainder + step_size // 2, bits)
        result = torch.where(absolute >= limit, 32767, lower + piece)
        return torch.where(values < 0, -result, result)

    def _sigmoid(self, values: torch.Tensor) -> torch.Tensor:
        return torch.bitwise_right_shift(32769 + self._tanh(values, 6), 1)

    def _round_q15(self, values: torch.Tensor) -> torch.Tensor:
        return torch.bitwise_right_shift(values + 16384, 15)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        hidden = torch.zeros_like(sequence[:, 0, :], dtype=torch.int64)
        for step in range(5):
            projected = self.input_projection(sequence[:, step, :])
            recurrent = self.recurrent_projection(hidden)
            reset = self._sigmoid(projected[:, :64] + recurrent[:, :64])
            update = self._sigmoid(projected[:, 64:128] + recurrent[:, 64:128])
            candidate = self._tanh(
                projected[:, 128:] + self._round_q15(reset * recurrent[:, 128:]), 5
            )
            hidden = self._round_q15((32768 - update) * candidate + update * hidden)
        return self.readout(hidden).to(torch.int32)
