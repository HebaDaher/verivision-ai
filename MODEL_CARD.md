# Model card: VeriVision AI classifiers

**Status:** models defined; trained weights and evaluation results will be added after the experiments are run.
Metrics below are left blank on purpose until then.

## Model details
| | Custom CNN | ResNet-18 | MobileNetV3-Small (extension) |
|---|---|---|---|
| Framework | PyTorch | PyTorch / torchvision | PyTorch / torchvision |
| Initialisation | Random (Kaiming) | ImageNet `IMAGENET1K_V1`; new 3×3 stem and 10-way head | ImageNet `IMAGENET1K_V1`; new 10-way head |
| Input | 32×32 RGB, CIFAR-10 normalisation | 32×32 RGB, ImageNet normalisation | 96×96 RGB (resized), ImageNet normalisation |
| Output | 10 logits | 10 logits | 10 logits |
| Post-processing | Temperature scaling (calibration split), acceptance threshold (validation split) | same | same |

## Intended use
Research and teaching on calibration, uncertainty and selective prediction for 32×32 natural images in the ten
CIFAR-10 classes. **Not** intended for any real-world decision-making, safety-critical, medical, surveillance or
identity-related use.

## Evaluation data
CIFAR-10 official test set; SVHN test set (out-of-distribution); generated noise, blur, brightness and contrast
corruptions of the CIFAR-10 test set.

## Metrics
Accuracy, macro-F1, ECE (15 bins), NLL, Brier score, coverage, selective risk, AURC, AUROC, AUPR, FPR@95%TPR,
latency, parameter count, size. Values: *pending — see `results/summary.md` once generated.*

## Limitations and risks
* Photos outside CIFAR-10's domain (high-resolution, unusual viewpoints, other objects) will often be misclassified
  with non-trivial confidence; the dashboard's live predictions are demonstrations only.
* Calibration is fitted on clean data and is expected to degrade under distribution shift.
* Abstention reduces but does not remove errors; not all out-of-distribution inputs are detected.
* Grad-CAM heatmaps are not evidence of correct or causal reasoning.

## Checkpoints
Stored outside git. Load only trusted checkpoints; `load_checkpoint` uses `torch.load(weights_only=True)`.
