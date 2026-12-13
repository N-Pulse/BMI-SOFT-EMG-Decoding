"""Exercise the actual streaming integer firmware on synthetic raw ADC trials."""

import shutil
from dataclasses import asdict

import numpy as np
import pytest
import torch

from scripts.cnn.benchmark_integer import FIRMWARE, compile_decoder
from scripts.cnn.export_executorch import BOARD_CLASS_LABELS
from scripts.cnn.export_integer import export_integer
from scripts.cnn.training import TCNNConfig, build_tcnn


@pytest.mark.skipif(
    not (FIRMWARE / "Core/Inc/integer_model.h").exists() or not shutil.which("c++"),
    reason="The streaming integration test needs the sibling firmware and a native C++ compiler",
)
@pytest.mark.parametrize("samples", [200, 400])
def test_fixed_point_raw_adc_gru(tmp_path, samples):
    config = TCNNConfig(n_filters=(16, 16, 24, 64), sequence_hidden_size=64)
    with torch.random.fork_rng():
        torch.manual_seed(714)
        model = build_tcnn(config, 6).eval()
    normalization = {
        "mean": np.linspace(-0.1, 0.15, 8).tolist(),
        "standard_deviation": np.linspace(0.2, 0.65, 8).tolist(),
        "epsilon": 1e-6,
    }
    checkpoint = {
        "class_labels": BOARD_CLASS_LABELS,
        "model_config": asdict(config),
        "state_dict": model.state_dict(),
        "experiment_config": {
            "data": {
                "windows": {
                    "size_samples": samples,
                    "step_samples": samples // 2,
                    "sequence_length": 5,
                }
            }
        },
        "input": {"sampling_rate_hz": samples * 5, "normalization": normalization},
    }
    rng = np.random.default_rng(724)
    raw = rng.integers(0, 4096, size=(16, 8, samples), dtype=np.uint16)
    raw[:3] = np.array([0, 2048, 4095], dtype=np.uint16)[:, None, None]
    raw[8:] = raw[:8]
    original = raw.copy()
    deployment = tmp_path / "deployment"
    details = export_integer(
        checkpoint, "0" * 64, raw, FIRMWARE / "Core/Inc/integer_model.h", deployment
    )
    run = compile_decoder(FIRMWARE, deployment, tmp_path / "test.so")
    output = np.empty((8, 6), dtype=np.int32)
    durations = np.empty(8, dtype=np.int64)
    lengths = np.array([8, 8], dtype=np.int32)
    assert run(raw, lengths, 2, output, durations) == 8
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(output[:4], output[4:])
    mean = torch.tensor(normalization["mean"])[:, None]
    std = torch.tensor(normalization["standard_deviation"])[:, None]
    values = ((torch.from_numpy(raw).float() - 2048) / 2048 - mean) / (std + 1e-6)
    with torch.no_grad():
        reference = model(
            torch.stack([values[start : start + 5] for start in range(4)])
        )
    np.testing.assert_allclose(
        output[:4] * 2.0 ** -details["logit_fraction_bits"],
        reference.numpy(),
        atol=3e-4,
        rtol=0,
    )
