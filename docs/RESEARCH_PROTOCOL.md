# Experimental protocol

**Status:** fixed before the principal experiments. Any later change is recorded, with its reason, in
`docs/DEVELOPMENT_LOG.md`. Hypotheses below are predictions to be tested; they may turn out to be wrong, and
negative results will be reported as such.

## 1. Research questions and hypotheses

| RQ | Question | Testable hypothesis | Primary measure |
|----|----------|---------------------|-----------------|
| RQ1 | How do architectures compare in accuracy, efficiency and calibration? | H1: ResNet-18 is more accurate than the custom CNN but not better calibrated before scaling. | Test accuracy, macro-F1, ECE, latency, parameters |
| RQ2 | Does temperature scaling improve calibration? | H2: Temperature scaling lowers test ECE and NLL for every model, leaving accuracy unchanged. | ΔECE with 95% paired bootstrap CI; ΔNLL |
| RQ3 | Does uncertainty-based abstention reduce error among accepted predictions? | H3: At the validation-chosen threshold (80% target coverage), test selective risk is lower than the full-coverage error rate. | Selective risk, coverage, AURC |
| RQ4 | How well do uncertainty scores separate CIFAR-10 from SVHN? | H4: MSP and entropy give AUROC above 0.5, with substantial false positives at 95% TPR. | AUROC, AUPR-Out, FPR@95%TPR |
| RQ5 | How do accuracy, calibration and uncertainty change under corruption? | H5: As severity rises, accuracy falls, ECE (with the clean-data temperature) rises, and mean entropy rises. | Metrics per corruption and severity |

## 2. Variables

* **Independent:** architecture (custom CNN, ResNet-18, MobileNetV3-Small); post-hoc method (none vs temperature
  scaling); confidence score (MSP, negative entropy, MC Dropout); corruption type and severity (0–5).
* **Dependent:** accuracy, macro-F1, ECE (15 equal-width bins), MCE, NLL, Brier score, coverage, selective risk,
  AURC, AUROC, AUPR, FPR@95%TPR, latency, parameter count, model size.
* **Controlled:** data splits, augmentation (random crop + horizontal flip), number of epochs and early-stopping
  rule, evaluation code, seeds.

## 3. Data

| Set | Source | Size | Used for |
|-----|--------|------|----------|
| Train | CIFAR-10 official train, stratified 80% | 40,000 | Fitting weights |
| Validation | CIFAR-10 official train, stratified 10% | 5,000 | Early stopping, hyperparameter and threshold selection |
| Calibration | CIFAR-10 official train, stratified 10% | 5,000 | Fitting the temperature only |
| Test | CIFAR-10 official test | 10,000 | Final evaluation only |
| OOD | SVHN official test | 26,032 | Evaluation only |
| Corrupted | CIFAR-10 test + generated corruptions, severities 1–5 | 10,000 per level | Evaluation only |

Split seed 2024, stratified by class, one partition shared by every model and training seed. A SHA-256 fingerprint
of the indices is logged with every run, and `tests/test_splits.py` checks the subsets are disjoint.

## 4. Baselines and models

* Uncalibrated softmax and MSP are the baselines for calibration, selective prediction and OOD detection.
* Model A (custom CNN) is trained from scratch; Model B (ResNet-18) and Model C (MobileNetV3-Small) start from
  documented torchvision ImageNet weights. Unavoidable differences (pretraining, input size, normalisation) are
  reported alongside the results and limit causal claims about "architecture" alone.

## 5. Hyperparameter selection

Defaults are standard CIFAR-10 settings (SGD, momentum 0.9, Nesterov, weight decay 5e-4, cosine schedule, 60
epochs, early stopping on validation loss with patience 15; AdamW for MobileNetV3). Any tuning uses the validation
split only and is logged. The test set is not looked at until configurations are frozen.

## 6. Seeds and statistics

* Three training seeds (0, 1, 2) per principal model, if compute permits. If fewer are run, this is stated.
* Report mean ± sample standard deviation across seeds. With three seeds the standard deviation is itself
  imprecise, so differences smaller than about one standard deviation are not interpreted.
* For RQ2, a 95% percentile **paired bootstrap** CI (1,000 resamples of test examples, temperature fixed) on
  ECE(uncalibrated) − ECE(scaled). The bootstrap captures test-sample variability, not training variability.
* No claim of statistical significance is made without a documented test.

## 7. Computational environment

Recorded automatically in `experiments/<run>/environment.json`: Python, PyTorch, torchvision and NumPy versions,
GPU model, CUDA version and git commit. Principal runs target a Google Colab GPU. Latency is measured as the median
single-image forward pass on the named device and is not comparable across devices.

## 8. Threats to validity

* **Internal:** different pretraining and input resolutions confound architecture comparisons; early stopping and
  threshold selection share the validation split; nondeterministic GPU kernels can cause small run-to-run differences.
* **External:** CIFAR-10 is low-resolution and curated; SVHN is one specific kind of distribution shift; the generated
  corruptions approximate but are not identical to CIFAR-10-C.
* **Construct:** ECE depends on binning; MSP/entropy are heuristics, not calibrated probabilities of being OOD;
  Grad-CAM is evaluated qualitatively only.
* **Statistical:** three seeds give limited power; bootstrap intervals ignore training randomness.
