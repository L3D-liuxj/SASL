# SASL: Structure-Aware Self-Supervised Learning for Forest AGB Estimation

SASL combines labeled synthetic and unlabeled real forest LiDAR point clouds for plot-level aboveground biomass (AGB) estimation. The shared DGCNN backbone supports AGB regression and two structure-aware self-supervised tasks (VLS and HBS).

## Code Availability

This repository currently provides a partial implementation of SASL. The complete source code, including the configuration, dataset implementation, and core self-supervised learning modules, will be released upon publication of the associated paper. The instructions below describe the full implementation and are provided for reference. Training and testing are not supported by the current partial release.

## Architecture

<p align="center">
  <img src="docs/framework.png" alt="SASL Framework" width="60%">
</p>

## Installation

Reference environment: Python 3.10, PyTorch 2.5.0, CUDA 11.8 (PyTorch build).

```bash
conda create -n sasl python=3.10 -y
conda activate sasl
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Use `--gpus -1` for CPU execution.

## Repository structure

The following directory structure corresponds to the full implementation.

```text
configs/default.py    # Shared experiment options
datasets/             # Unified dataset, preprocessing and backbone adapters
models/               # DGCNN, AGB regression, VLS and HBS
trainers/             # Training and evaluation
scripts/train.py      # Training entry point
scripts/test.py       # Independent test entry point
utils/                # Logging, optimization and visualization
data/                 # Local data and CSV templates
experiments/          # Outputs (not tracked)
docs/                 # Architecture figure
```

## Data preparation

Each file represents one plot. Supported formats: `.las`, `.laz`, `.npy` (N × 3 or more columns, first three XYZ). Use consistent AGB units (Mg/ha). Each plot must contain at least `num_points` points.

```text
data/
├── synthetic/
│   ├── pointcloud/
│   └── AGB_labels.csv
├── unlabeled_real/
│   ├── pointcloud/
│   └── plots.csv
└── labeled_real/
    ├── pointcloud/
    └── AGB_labels.csv
```

`synthetic/AGB_labels.csv`:

```csv
filename,agb,partition
plot_001.laz,85.32,train
plot_002.laz,126.51,train
plot_003.laz,103.26,val
plot_004.laz,156.82,test
```

`unlabeled_real/plots.csv` (all listed plots are used for self-supervised training):

```csv
filename
plot_001.laz
plot_002.laz
```

`labeled_real/AGB_labels.csv`:

```csv
filename,agb,partition
plot_003.laz,108.65,val
plot_004.laz,145.27,test
```

All filenames are relative to the corresponding `pointcloud/` directory. Header-only CSV templates are included. Validation and synthetic testing are optional; omit their rows when unused. Labeled real data are never used for training. Unlabeled batches contain no AGB labels. Keep physical plots disjoint between training, validation and testing, including repeated acquisitions. Label normalization uses synthetic training labels only; the statistics are saved in the configuration. Coordinates are centered and scaled to a unit sphere, then randomly sampled; augmentation is applied only during training. Evaluation uses a fixed sampling seed for each run; independent testing supports multiple sampling seeds. No voxel downsampling is applied by the DGCNN loader.

## Training

The following commands require the full implementation.

Run from the repository root. Default training uses no validation set.

```bash
python -m scripts.train --dataroot data --exp_name sasl_run --num_points 1024 --batch_size 16
```

Optional validation: `--validation synthetic`, `--validation real`, or `--validation both`. Validation is monitoring only; no best-model selection or early stopping. The test partition is never loaded during training.

Supervised baseline (synthetic training data only):

```bash
python -m scripts.train --train_mode sup --exp_name supervised_run
```

Use `python -m scripts.train --help` for options. Training uses full batches (`drop_last=True`) and pairs source/target batches up to the shorter loader, as in the original implementation. Set batch size >= 2 and <= the number of training plots in each active domain; for multi-GPU training each device needs at least two samples. Use a unique experiment name for each new run.

Set `--save_every 10` to save a checkpoint every 10 epochs, or `--save_every 0` (default) to disable periodic checkpointing. Each saved checkpoint is retained by epoch, and `latest.pt` is updated at each saving interval. The final model is saved after training completes. To resume an interrupted run, enable `--save_every 10` in the initial run (or another positive interval), then use the same options and `--resume true` (same planned total epochs and data).

## Testing

The following commands require the full implementation.

```bash
python -m scripts.test --config experiments/sasl_run/config.yaml --checkpoint experiments/sasl_run/model_final.pth --domain real
```

Use `--domain synthetic` for synthetic testing or `--dataroot` to override the stored data root. Testing requires labeled plots from the test partition.

The default sampling seed is 42. Use `--sample-seed` to specify a single seed, a list of seeds, or an inclusive seed range:

```bash
# Single seed
python -m scripts.test --config experiments/sasl_run/config.yaml --checkpoint experiments/sasl_run/model_final.pth --domain real --sample-seed 42

# Multiple seeds
python -m scripts.test --config experiments/sasl_run/config.yaml --checkpoint experiments/sasl_run/model_final.pth --domain real --sample-seed "[42,45]"

# Inclusive seed range (101 seeds)
python -m scripts.test --config experiments/sasl_run/config.yaml --checkpoint experiments/sasl_run/model_final.pth --domain real --sample-seed "[0-100]"
```

The model is loaded once and evaluated separately for each sampling seed. Quote bracketed arguments to prevent shell expansion. Periodic checkpoints (e.g., `checkpoints/epoch_010.pt`) can also be passed to `--checkpoint`.

## Outputs

```text
experiments/sasl_run/
├── config.yaml
├── train.log
├── train_metrics.csv
├── model_final.pth
├── checkpoints/                  # optional
│   ├── epoch_010.pt
│   ├── epoch_020.pt
│   └── latest.pt                 # latest periodic checkpoint for resume
└── test/
    └── real/                     # or synthetic/
        └── timestamp/
            ├── test.log
            ├── multi_seed_metrics.csv  # multiple seeds only
            ├── multi_seed_summary.csv  # multiple seeds only
            ├── seed_42/
            │   ├── predictions.csv
            │   ├── metrics.csv
            │   └── scatter.png
            └── seed_45/
                ├── predictions.csv
                ├── metrics.csv
                └── scatter.png
```

Training history contains `epoch`, `domain`, `partition`, `metric`, and `value`. Training losses use the `_loss` suffix and classification accuracies use `_cls_acc`. Test results are organized by domain, timestamp, and sampling seed, including single-seed runs. Multi-seed testing additionally saves per-seed metrics and their mean and sample standard deviation. No best checkpoint is saved.

## Alternative backbones

Register a model in `models/factory.py`, implement its input adapter in `datasets/adapters/`, and update the model selection in `configs/default.py`. The wrapper must expose `agb_reg` and, for SASL, the enabled `vls` and `hbs` outputs. Only DGCNN is included.

## Citation and license

Citation information and licensing terms will be provided with the full code release.
