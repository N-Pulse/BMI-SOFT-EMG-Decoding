# Preprocessed EMG-EPN-612

The default bundle stores the eight EMG channels at **1,000 samples per second per channel**. It includes both source participant groups and both trial sections. The generator adapts the original 200 Hz Myo readings using the CNN experiments' simulated 20–500 Hz front end. The filter is evaluated at 2 kHz during generation and sampled onto the 1 kHz ADC grid before storage. Each stored sample is an unsigned 16-bit integer in the range 0–4095.

## Generate the bundle

From the repository root, use the existing Poetry environment. With the default source and output paths, run:

```sh
poetry run python -m scripts.epn612.preprocess_uint16
```

Use `--source` for an extracted folder containing `trainingJSON` and `testingJSON`, `--output` for a new destination, and `--jobs` to set parallelism. The default output is `data/preprocessed/epn612_uint16_1khz_v1`. If generation is interrupted, rerun the same command with the same source and output. Complete shards in the staging directory are reused. A finished export appears at the destination after the manifest and cohort metadata are written.

The historical 2 kHz benchmark uses its own bundle, `data/preprocessed/epn612_uint16_v1`. You can regenerate it with `--sampling-rate-hz 2000`. That bundle uses the `adc_counts_2khz` and `trial_offsets_2khz` keys.

## Read or train from the export

Copy the entire output directory to preserve the manifest, documentation, and participant shards. Each `shards/<source-group>/userN.npz` can be opened with `numpy.load(..., allow_pickle=False)`. The manifest gives each relative shard path, SHA-256, and trial count. The source group forms part of the participant ID because each source group has its own numbered users.

```python
from pathlib import Path
from scripts.epn612.preprocessed import iter_preprocessed_trials

bundle = Path("data/preprocessed/epn612_uint16_1khz_v1")
trial = next(iter_preprocessed_trials(
    bundle,
    sampling_rate_hz=1000,
    participant_ids=["trainingJSON:user1"],
    sections=["trainingSamples"],
))
print(trial.adc_counts.shape, trial.adc_counts.dtype, trial.gesture)
```

The `adc_counts_1khz` array in each shard has shape `[sample, channel]`. Trial `i` occupies the half-open range from `trial_offsets_1khz[i]` to `trial_offsets_1khz[i + 1]`. Use `counts[start:stop]` to read its samples directly. Trial IDs, gestures, source sections, and annotation arrays share a row order. An empty gesture string marks a source trial with a missing label, returned as `None` by the reader. `active_interval_200hz` is the half-open interval in the original annotations and the reader maps it to 1 kHz. `ground_truth_index_200hz` preserves the original inclusive end. The value `-1` marks missing bounds or gesture starts. Optional sample-level labels are concatenated in `ground_truth_source` with `ground_truth_offsets` and a presence flag per trial.

The 1 kHz CNN–GRU training and tuning loaders accept the exported folder through their `--dataset-root` option. For example, this trains the compact 50-user model on the stored 1 kHz counts:

```sh
poetry run python -m scripts.cnn.train_1khz --cohort 50 --variant compact \
  --dataset-root data/preprocessed/epn612_uint16_1khz_v1
```

Loading extracts windows and fits per-channel normalization on the selected training split. The `benchmark_splits.json` file records the historical one-user trial split and 50-user subject split, plus the 200 ms windows (200 samples per channel), 100 ms hop, five-window context, and training-only normalization statistics. Whole-trial or whole-subject assignment prevents overlapping samples from crossing the corresponding split boundary.

## Source and attribution

Adapted from Marco E. Benalcazar, Lorena Barona, Leonardo Valdivieso, Xavier Aguas, and Jonathan Zea, *EMG-EPN-612 Dataset*, version 2.1, DOI 10.5281/zenodo.4421500. The public record lists the dataset under Creative Commons Attribution 4.0 International. This export extracts the EMG channels, applies the simulated acquisition front end, and reformats signals and annotations into participant shards. Keep the attribution, license, and adaptation description with redistributed copies. [Zenodo record](https://zenodo.org/records/4421500#rights) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
