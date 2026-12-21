# NEXTGEN — Neural Speech Enhancement

**1st place · Boston University EC523 (Fall 2026) · Official leaderboard score: 80.76**

NEXTGEN V6 MAX is a speech enhancement system combining dual-path time-frequency Transformers, metric-aware training, and learned complex residual filtering. The repository preserves the exact winning checkpoint alongside the training code, evaluation pipeline, and historical experiments.

[Architecture](#architecture) · [Results](#experimental-progression) · [Inference](#run-inference) · [Reproduction](#reproduce-v6-max-fine-tuning) · [Final report](docs/nextgen-final-report.pdf)

## Final submitted model

NEXTGEN V6 MAX (`v6_max12`) is our official submitted model.

| Metric | Result |
|---|---:|
| Official leaderboard score | 80.76 |
| Leaderboard rank as of December 6, 2026 | 1st |
| Local development score | 73.43001132 |
| Noisy quality score | 0.68759212 |
| Clean quality score | 0.99897875 |
| Trainable enhancer parameters | 12,866,068 |
| Peak recorded GPU memory | 9.9 GiB |
| Noisy inference RTF | 0.04536 |
| Clean inference RTF | 0.04092 |
| Local development utterances | 736 |

The official leaderboard score and local development score
are measured on different evaluation sets.

## Architecture

```mermaid
flowchart TD
    A[Noisy waveform] --> B[STFT · complex spectrum]
    B --> C[Power-compressed complex features]
    C --> D[Dense convolutional encoder]
    D --> E[Frequency downsampling]
    E --> F[48 dual-path time-frequency Transformer blocks]
    F --> G[Upsample + encoder skip]
    D --> G
    G --> H[Magnitude gain decoder]
    G --> I[Phase correction decoder]
    G --> J[25-tap complex filter coefficients]
    H --> K[Complex spectrum estimate]
    I --> K
    B --> K
    B --> L[Complex residual filtering]
    J --> L
    K --> M[Sum complex estimates]
    L --> M
    M --> N[Inverse STFT]
    N --> O[Enhanced waveform]
```

The model contains:

- STFT with FFT size 512 and hop length 128.
- Power-compressed magnitude, real and imaginary input features.
- Dense convolutional encoder with 96 channels.
- Frequency-axis downsampling.
- 48 dual-path Transformer blocks.
- Temporal and frequency self-attention.
- Depthwise convolution and feedforward residual blocks.
- Full-resolution encoder skip connection.
- Separate magnitude and phase decoders.
- 25-tap complex residual time-frequency filter.
- Inverse STFT waveform reconstruction.

Training uses gradient checkpointing and BF16 autocasting
for the neural network, with complex spectral reconstruction
performed in FP32.

Inference uses one deterministic enhancer checkpoint.

The final architecture configuration is:

```python
ARCH = {
    "residual_filter": True,
    "filter_mode": "tf25",
    "blocks": 48,
    "encoder_skip": True
}
```

The exact submitted architecture is available at:

`official_submission/submission/model.py`

The configurable training architecture is available at:

`cli/submission/model.py`

## Training objectives

The final fine-tuning stage combines:

```text
L = L_compressed_complex
  + 1.00 * L_compressed_spectral
  + 0.10 * L_SISDR
  + 0.30 * L_MRSTFT
  + 0.25 * L_MetricGAN
```

The MetricGAN discriminator learns to predict normalized PESQ
from clean and enhanced compressed magnitude spectra.

The discriminator is used only during training and is not part
of the inference checkpoint.

Earlier experiments included clean-input preservation,
phase consistency, temporal envelope losses and historical
discriminator replay.

The final V6 stage disables the explicit clean-preservation
loss but inherits weights from previously trained models.

## Experimental progression

All scores in this section are local development scores,
not official leaderboard scores.

![Selected local development scores](docs/results-progression.svg)

| Experiment | Score |
|---|---:|
| Original FullSubNet baseline | 65.2351 |
| Clean preservation | 65.9056 |
| Spectral loss + remix | 66.0100 |
| FullSubNet all losses | 66.5088 |
| FullSubNet clean weight 0.20 | 66.6475 |
| FullSubNet extended training | 67.0108 |
| FullSubNet XL | 65.8754 |
| FullSubNet MetricGAN | 67.7137 |
| FullSubNet MAX | 68.8981 |
| NEXTGEN V1 | 69.1670 |
| NEXTGEN V2 extended | 70.1295 |
| NEXTGEN V2 MetricGAN | 71.1889 |
| NEXTGEN V3 continued MetricGAN | 71.7225 |
| NEXTGEN V3 phase + envelope | 71.6845 |
| NEXTGEN V3 stronger MetricGAN | 71.7099 |
| NEXTGEN V3 no-clean fine-tuning | 71.7491 |
| NEXTGEN V5 control | 71.9890 |
| NEXTGEN V5 historical replay | 71.9745 |
| NEXTGEN V5 complex filter | 72.8979 |
| NEXTGEN V5 filter + replay | 72.8788 |
| NEXTGEN V6 control | 73.0807 |
| NEXTGEN V6 Advanced | 73.2576 |
| NEXTGEN V6 Ultra | 73.3984 |
| NEXTGEN V6 MAX | 73.4300 |

V6 MAX improves the local development composite score
by 8.1949 points over the recorded original baseline.

These experiments use a common team development split.
Results are predominantly single-seed comparisons and
should not be interpreted as statistically significant
without additional uncertainty analysis.

V6 Advanced, Ultra and MAX jointly change architecture
components, so their comparison does not isolate the
effect of depth alone.

## Repository structure

```text
cli/
    submission/
        model.py
        model_before_aggressive.py
        model_before_v4.py
        model_before_v5.py
        model_before_v6.py
        model_original.py
    enhance.py
    evaluate.py
    score.py
    metrics.py
    common.py

scripts/
    train.py
    train_original.py
    train_before_metricgan.py
    train_before_v3.py
    train_before_v5.py
    historical_replay.py
    benchmark_v4.py
    expand_v6.py
    expand_aggressive.py
    measure_resources.py
    validate_checkpoint.py

official_submission/
    submission/
        model.py
        model.safetensors
        checkpoint.sha256

pretrained/
    nextgen72_max.safetensors
    nextgen72_last.pt

runs/v6_max12/
    best.safetensors
    model_source.py
    config.json
    checkpoint.sha256
    cli_scores.txt
    log.txt
    train_files.txt
    dev_files.txt
    noisy_report.json
    clean_preservation_report.json
    noisy_input_report.json

docs/
    FullSubNet_experiments.md
    train_mod_original_v6.sh

tests/
train_mod.sh
requirements-training.txt
LICENSE-FullSubNet
```

Historical source files are retained for research review.
Some older scripts and tests target earlier FullSubNet
architectures rather than the final NEXTGEN model.

## Environment

The SCC training environment used Python 3.12,
PyTorch 2.6.0+cu124 and an NVIDIA L40S GPU.

Install the repository dependencies:

```bash
python -m pip install -r requirements-training.txt
```

The original SCC environment was named `ec523`.

## Reproduce V6 MAX fine-tuning

The training split contains 10,836 files and the development
split contains 736 files from speakers p256 and p287.

The final training stage initializes from the expanded V5
enhancer checkpoint and a discriminator saved at the end
of the preceding run. Optimizers are initialized again.

This reproduces the final fine-tuning stage, not the entire
multi-stage training history from random initialization.

On SCC, from the repository root:

```bash
module load miniconda
conda activate ec523

export DATA_ROOT=/path/to/authorized/DeNoise/16khz
export TRAIN_MANIFEST="$PWD/runs/v6_max12/train_files.txt"
export DEV_MANIFEST="$PWD/runs/v6_max12/dev_files.txt"

export FSN_ARCH='{"residual_filter": True, "filter_mode": "tf25", "blocks": 48, "encoder_skip": True}'

qsub -V -cwd -l h_rt=24:00:00 \
    -N v6_max_reproduce \
    train_mod.sh v6_max_reproduce \
    --epochs 12 \
    --batch-size 2 \
    --workers 3 \
    --crop-sec 4 \
    --seed 2 \
    --lr 2e-5 \
    --d-lr 1e-4 \
    --select score \
    --cosine \
    --dev-full-n 80 \
    --spec-loss-weight 1.0 \
    --clean-loss-weight 0.0 \
    --sisdr-weight 0.1 \
    --mrstft-weight 0.3 \
    --metric-weight 0.25 \
    --metric-sec 2 \
    --d-warmup 0 \
    --remix-prob 0.7 \
    --remix-snr -5 25 \
    --init-from pretrained/nextgen72_max.safetensors \
    --init-disc-from pretrained/nextgen72_last.pt
```

The run selects a checkpoint using a composite score
on 80 development utterances, then evaluates the selected
checkpoint on all 736 development utterances.

The original run configuration is preserved in
`runs/v6_max12/config.json`. Its absolute paths refer
to the original SCC experiment directory.

GPU nondeterminism may prevent bitwise-identical retraining.

## Run inference

Use the frozen official submission directory:

```bash
cd official_submission

python enhance.py \
    --checkpoint submission/model.safetensors \
    --input /path/to/noisy \
    --output /path/to/predictions \
    --device cuda
```

Input audio must follow the course interface:
mono, 16 kHz WAV files.

## Evaluate

```bash
python evaluate.py \
    --clean /path/to/clean \
    --enhanced /path/to/predictions \
    --report noisy_report.json
```

Evaluate clean inputs separately to measure preservation.

```bash
python score.py \
    --noisy-report noisy_report.json \
    --clean-report clean_preservation_report.json
```

The composite score is:

```text
Score = 100 * (0.85 * A_noisy + 0.15 * A_clean)
```

where A combines normalized PESQ, STOI and SI-SDR.

## Checkpoint verification

Official checkpoint SHA-256:

```text
1dc7ed7a62e14092924005223c9abc248ac46d04809de4d50a240f22d988f7d7
```

Official model source SHA-256:

```text
93db7a861a0c2bd18112a93d33605decad0c6b49cf6ac1849d12b29cf8058d3e
```

Verify with:

```bash
cd official_submission
sha256sum -c SHA256SUMS.txt
```

## Team contributions

As documented in the [final project report](docs/nextgen-final-report.pdf):

- **Ryan Gupta:** Proposed and led the transition to NEXTGEN; built, trained, and optimized the final submission models.
- **Austin Li:** Implemented the clean-preservation loss and trained and validated the modified FullSubNet.
- **Aarush Duvvuri:** Set up the baseline training pipeline, trained FullSubNet, and generated baseline validation metrics.

The report includes the architecture figures, development results, and references. The author contact line has been removed from the repository copy for privacy.

## Attribution

The earlier FullSubNet implementation is adapted from:

https://github.com/Audio-WestlakeU/FullSubNet

Revision: e97448375cd1e883276ad583317b1828318910dc

The original FullSubNet license is retained. This is a team project; the course-provided CLI is preserved for reproducibility and is subject to its original permissions. The course handout and staff-provided model demo are excluded.

The NEXTGEN architecture and training experiments draw on
dual-path time-frequency processing, MP-SENet-style
magnitude and phase estimation, MetricGAN quality-aware
training and complex deep filtering.

AI assistance was used during code development,
experimental planning and documentation. Team members
are responsible for reviewing, validating and explaining
the implementation and documenting individual contributions.

Earlier FullSubNet research and reproduction instructions
are preserved in docs/FullSubNet_experiments.md.

Course audio datasets, generated audio, replay caches and
unnecessary training checkpoints are not included.
Use course-authorized data and access permissions.
