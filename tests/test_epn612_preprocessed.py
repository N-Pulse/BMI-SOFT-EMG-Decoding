"""Match the on-the-fly CNN input pipeline with a preprocessed participant."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from bmiemg.data.epn612.loader import load_user_trials
from scripts.epn612.adaptation import adapt_trial
from scripts.epn612.dataset import (
    EPN612DatasetConfig,
    WindowConfig,
    build_epn612_datasets,
)
from scripts.epn612.preprocess_uint16 import ADAPTATION, ADC_MIDPOINT, preprocess
from scripts.epn612.preprocessed import iter_preprocessed_trials


@pytest.mark.parametrize("stored_rate", [1000, 2000])
def test_uint16_bundle_reproduces_the_raw_pipeline(tmp_path, stored_rate):
    source = tmp_path / "raw"
    output = tmp_path / "preprocessed"
    first_user = "trainingJSON:user1"
    movement_labels = ("fist", "open")
    displacements = range(12)
    signals = {
        f"idx_{i + 1}": {
            "gestureName": movement_labels[i % 2],
            "groundTruthIndex": [1, 126],
            "emg": {
                f"ch{ch}": ((np.arange(128) * ch + 2 * i) % 36 - 18).tolist()
                for ch in range(1, 9)
            },
        }
        for i in displacements
    }
    for group in ("trainingJSON", "testingJSON"):
        path = source / group / "user1/user1.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "generalInfo": {"samplingFrequencyInHertz": 200},
                    "userInfo": {"name": "user1"},
                    "trainingSamples": signals,
                    "testingSamples": {"idx_1": {"emg": signals["idx_1"]["emg"]}},
                }
            ),
            encoding="utf-8",
        )

    manifest = preprocess(source, output, jobs=1, limit=1, sampling_rate_hz=stored_rate)
    assert manifest["counts"]["unlabelled_trials"] == 1
    assert manifest["storage"]["stored_rate_hz"] == stored_rate
    with np.load(output / manifest["participants"][0]["shard"]) as shard:
        rate_tag = f"{stored_rate // 1000}khz"
        assert [key for key in shard.files if key.startswith("adc_counts_")] == [
            f"adc_counts_{rate_tag}"
        ]
        # The 13 fixed-length trials contain the stored rate's samples only.
        assert shard[f"adc_counts_{rate_tag}"].shape == (
            13 * 128 * (stored_rate // 200),
            8,
        )
    if stored_rate == 1000:
        with pytest.raises(ValueError, match="supplies 1000 Hz"):
            next(iter_preprocessed_trials(output, sampling_rate_hz=2000))

    held_out = next(iter_preprocessed_trials(output, sections=("testingSamples",)))
    assert held_out.gesture is None
    assert held_out.adc_counts.dtype == np.uint16

    raw_trials = list(load_user_trials(source / "trainingJSON/user1/user1.json"))
    for rate in range(1000, stored_rate + 1, 1000):
        adaptation = replace(
            ADAPTATION,
            target_sampling_rate_hz=rate,
            analog_filter_sampling_rate_hz=2000,
        )
        cached_trials = iter_preprocessed_trials(
            output, sampling_rate_hz=rate, sections=("trainingSamples",)
        )
        for original, cached in zip(raw_trials, cached_trials, strict=True):
            assert (original.trial_id, original.gesture) == (
                cached.trial_id,
                cached.gesture,
            )
            expected = adapt_trial(original, adaptation).emg_counts + ADC_MIDPOINT
            np.testing.assert_array_equal(cached.adc_counts, expected)

        config = EPN612DatasetConfig(
            root=source,
            participant_id=first_user,
            adaptation=adaptation,
            class_labels=movement_labels,
            windows=WindowConfig(
                size_samples=rate // 5, step_samples=rate // 10, sequence_length=5
            ),
        )
        original = build_epn612_datasets(config, random_seed=42)
        cached = build_epn612_datasets(replace(config, root=output), random_seed=42)
        assert original.sizes == cached.sizes
        assert original.normalization == cached.normalization
        for split in ("train", "validation", "test"):
            expected = getattr(original, split)
            actual = getattr(cached, split)
            for name in ("signals", "targets", "context_indices"):
                assert torch.equal(getattr(expected, name), getattr(actual, name))
