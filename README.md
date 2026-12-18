# Medical Image Segmentation Using U-Net (PyTorch)

## Overview

This project implements a lightweight U-Net in PyTorch for binary gastrointestinal polyp segmentation. Given an endoscopy image, the network predicts a pixel-level mask identifying the polyp region. The model was implemented without a pretrained encoder and evaluated through a series of experiments covering training duration, data augmentation, loss functions, input resolution, and fine-tuning.

**Status:** Baseline and Experiments A–D2 completed. **Best validation Dice: 0.7961 (Experiment B).** This is a validation-set result, not a held-out test result.

## Dataset

**Dataset:** [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) — 1,000 endoscopy images with corresponding segmentation masks.

| Split | Images |
|---|---:|
| Training | 800 |
| Validation | 100 |
| Test | 100 |

A fixed random split using seed 42 is reused across experiments. The split indices are saved so that training and validation use the same examples. Input images are scaled to `[0, 1]`; masks are resized with nearest-neighbor interpolation and converted to binary labels. Experiments through C2 use **128 × 128** inputs; D and D2 use **256 × 256** inputs.

The validation set is used to select checkpoints and compare experimental settings. The test set is reserved for final evaluation of the selected model; the baseline test scores listed below are from an earlier baseline evaluation.

## Model Architecture

A compact encoder–decoder U-Net with skip connections:

- **Input:** Three-channel RGB image (128 × 128 or 256 × 256).
- **Encoder:** Three stages of convolutional feature extraction and max pooling.
- **Bottleneck:** 128 feature channels.
- **Decoder:** Three transposed-convolution upsampling stages with encoder skip connections.
- **Output:** One-channel segmentation logits at the input spatial resolution; sigmoid converts logits to foreground probabilities.
- **Model size:** Approximately 482,000 trainable parameters.

## Training and Evaluation

| Setting | Configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Batch size | 8 |
| Baseline learning rate | `1e-3` |
| Loss | Binary cross-entropy with logits + soft Dice loss (baseline, A, B, D, D2) |
| Alternative loss | BCE + Tversky loss (C1 and C2) |
| Augmentation | Synchronized random 90° rotations and horizontal/vertical flips for augmented training experiments |
| Validation | No augmentation |
| Checkpoint selection | Highest mean validation Dice |
| Evaluation threshold | 0.5 |
| Hardware | Baseline: CPU; later experiments: CUDA GPU |

Dice, intersection over union (IoU), precision, and recall are measured on binary predictions at the selected threshold. Validation Dice is computed per image and averaged over the validation set.

## Experiments

All reported results in the following table are **validation-set** results, not test-set estimates.

| Experiment | Main change | Resolution | Best validation Dice |
|---|---|---:|---:|
| Baseline | Initial U-Net, 25 epochs | 128 × 128 | 0.5864 |
| A | Extended training (50 epochs) and adaptive learning rate | 128 × 128 | 0.6606 |
| **B** | **Synchronized geometric augmentation** | **128 × 128** | **0.7961** |
| C1 | BCE + precision-weighted Tversky loss (`α=0.7, β=0.3`) | 128 × 128 | 0.7547 |
| C2 | BCE + recall-weighted Tversky loss (`α=0.3, β=0.7`) | 128 × 128 | 0.7323 |
| D | Increased input resolution, 50 epochs | 256 × 256 | 0.6976 |
| D2 | Fine-tuning from D's best checkpoint at lower learning rate | 256 × 256 | 0.7265 |

### Comparison of the leading and higher-resolution models

| Validation metric (threshold 0.5) | B | D | D2 |
|---|---:|---:|---:|
| **Dice** | **0.7961** | 0.6976 | 0.7265 |
| **IoU** | **0.6905** | 0.5699 | 0.6036 |
| **Precision** | **0.8457** | 0.7555 | 0.7953 |
| **Recall** | **0.8158** | 0.7376 | 0.7477 |

**Observations:**

- Experiment B produced the best validation results among the configurations tested. Geometric augmentation was particularly beneficial on this data split.
- Neither tested Tversky-loss configuration outperformed Experiment B.
- Increasing input resolution from 128 × 128 to 256 × 256 did not improve validation performance with the tested training settings.
- Fine-tuning the higher-resolution model improved Dice from **0.6976 to 0.7265**, but did not close the gap to B.

These comparisons describe individual runs on one split; they do not establish that one choice will always outperform another.

### Experiment D2: fine-tuning and early stopping

D2 initializes its model weights from the best D checkpoint. It uses a **new Adam optimizer** (rather than resuming D's optimizer state), with the following settings:

| Parameter | Value |
|---|---|
| Starting learning rate | `1e-4` |
| LR scheduler | `ReduceLROnPlateau`, factor 0.5, patience 5 |
| Minimum learning rate | `1e-5` |
| Maximum additional epochs | 200 |
| Early-stopping patience | 30 epochs without validation Dice improvement |
| Fine-tuning epochs completed | **66** |
| Best D2 fine-tuning epoch | **36** |
| Best validation Dice | **0.7265** |

The run was interrupted and successfully resumed from a cloud-stored training checkpoint at the end of epoch 45. Training ended at epoch 66 under the early-stopping criterion. The separately evaluated best D2 checkpoint returned **Dice 0.7265, IoU 0.6036, precision 0.7953, and recall 0.7477** on the validation set at threshold 0.5.

### Baseline results

For reference, the initial 25-epoch baseline achieved:

| Metric | Baseline result |
|---|---:|
| Best validation Dice | 0.5864 |
| Test Dice | 0.6084 |
| Test IoU | 0.4753 |
| Final training loss | 0.7757 |

These **test metrics are baseline-only** and must not be interpreted as test results for Experiment B or D2. The baseline's best validation checkpoint occurred at epoch 24.

### Baseline training curves

![Baseline training loss and validation Dice](results/training_curves.png)

### Baseline segmentation example

![Input image, ground-truth mask, and baseline U-Net prediction](results/prediction_example.png)

The baseline identifies the principal polyp region, although differences remain near the annotated boundaries.

## Experiment Tracking and Checkpoint Recovery

Weights & Biases (W&B) is used for metric logging, loss and learning-rate tracking, and model artifact management.

In D2, the script saves a local training-state checkpoint after each epoch. It also uploads a versioned W&B recovery artifact approximately every five epochs, with an additional backup at early stopping or the configured maximum epoch. Recovery artifacts include:

- `expD2_training_state.pth` — latest model, optimizer and scheduler states, completed epoch, best validation score, early-stopping counter, training history, and RNG states.
- `unet_expD2_best.pth` — model weights selected by the highest validation Dice.

When local training state is unavailable, the script attempts to download the W&B artifact aliased `expD2-training-state:latest` and load its saved training state. A separate final model artifact stores the best D2 weights and experiment history. Remote recovery was exercised successfully when D2 resumed at epoch 46.

**Practical note:** A backup is only recoverable once its upload has completed. Local checkpoint files and W&B access credentials are not included in this repository.

## Project Structure

The main implementation and output paths are organized as follows (experiment-specific scripts and output files depend on the checked-out revision):

```text
medical-unet-segmentation/
├── models/
│   └── unet.py
├── results/
│   ├── training_curves.png
│   └── prediction_example.png
├── checkpoints/                 # Local checkpoints and fixed split indices
├── dataset.py
├── losses.py
├── train.py                     # Baseline training
├── evaluate.py                  # Baseline evaluation
├── train_wandb_expD2.py         # D2 fine-tuning and W&B recovery
├── evaluate_expD2.py            # D2 validation metrics
├── requirements.txt
└── README.md
```

The raw dataset and model checkpoints are not intended to be committed to version control.

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Download Kvasir-SEG from the [official dataset page](https://datasets.simula.no/kvasir-seg/) and extract the paired images and masks under:

```text
data/Kvasir-SEG/
├── images/
└── masks/
```

## Running the Project

To check the dataset and architecture:

```bash
python dataset.py
python models/unet.py
```

To train and evaluate the original baseline:

```bash
python train.py
python evaluate.py
```

For the D2 workflow, ensure that the fixed split indices and the best Experiment D checkpoint are available locally, or that a corresponding D2 recovery artifact is accessible through W&B:

```bash
python train_wandb_expD2.py
python evaluate_expD2.py
```

D2's evaluation script uses its saved best weights. Check the relevant script configuration for dataset and checkpoint paths before running; W&B authentication is required to retrieve or upload cloud artifacts.

## Limitations

- Kvasir-SEG is relatively small, and the reported experiment comparisons use a single seeded split and individual training runs.
- The network has no pretrained encoder, and no independent clinical dataset was used for external validation.
- Resizing may remove small structures or boundary detail; higher resolution alone did not improve the tested validation results.
- The test set was used for the initial baseline assessment. A new held-out test score for the selected Experiment B model is **not reported here**.
- The reported metrics do not describe clinical reliability or deployment readiness.

This project is intended for learning and research, **not clinical diagnosis**.

## Next Steps

- Evaluate the selected Experiment B checkpoint on the reserved test split, reporting that result separately from validation metrics.
- Inspect qualitative failure cases, especially boundaries, small polyps, and missed detections.
- Repeat promising settings across multiple seeds or splits to assess variability.
- Consider pretrained encoders or additional architectures as new experiments, while keeping comparisons controlled.
- Document executable configurations and checkpoint provenance for reproducibility.

## References

- Jha, D., et al. (2020). *Kvasir-SEG: A Segmented Polyp Dataset.* MultiMedia Modeling.
- Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*

## Technologies

Python, PyTorch, NumPy, Pillow, Matplotlib, scikit-learn, tqdm, and Weights & Biases.
