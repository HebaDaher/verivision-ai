# VeriVision AI

**Uncertainty-Aware and Explainable Deep Learning for Reliable Image Classification**

[![tests](https://github.com/HebaDaher/verivision-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/HebaDaher/verivision-ai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

> **Project status.** The full pipeline (training, calibration, uncertainty, selective prediction, Grad-CAM, OOD and
> robustness evaluation, dashboard) is implemented and covered by automated tests. **The principal experiments have
> not been run yet, so this repository reports no results.** The results table and figures will be added only from
> real runs of the pipeline.

VeriVision AI is an independent research project on one question: *can an image classifier tell when it is likely to
be wrong?* The system classifies an image, reports a calibrated confidence and an uncertainty score, shows a Grad-CAM
explanation, and **abstains** (recommending human review) when it is not confident enough.

It is built around real model training and quantitative evaluation in PyTorch, not a wrapper around an external AI API.

---

## Research questions

These are open questions under investigation, not established conclusions. Hypotheses are pre-registered in
[`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md).

| ID | Question |
|----|----------|
| **RQ1** | How do different architectures compare in accuracy, computational efficiency and confidence calibration? |
| **RQ2** | Does temperature scaling improve calibration compared with uncalibrated predictions? |
| **RQ3** | Does uncertainty-based abstention reduce error among accepted predictions? |
| **RQ4** | How well can uncertainty measures separate in-distribution from out-of-distribution images? |
| **RQ5** | How do accuracy, calibration and uncertainty change under noise, blur, brightness and contrast changes? |

---

## How it works

```mermaid
flowchart LR
    A[CIFAR-10 train<br/>50k] -->|stratified, seed 2024| B[train 40k]
    A --> C[validation 5k]
    A --> D[calibration 5k]
    B --> T[Train<br/>early stop on val loss]
    C --> T
    T --> K[(checkpoint)]
    K --> E[Store logits:<br/>val · cal · test · SVHN · corrupted]
    E --> P[Post-hoc analysis]
    D -->|fit temperature| P
    C -->|choose abstention threshold| P
    P --> R[Results + figures]
    K --> S[Streamlit dashboard<br/>+ Grad-CAM]
    R --> S
```

**Data-use rules, enforced in code** (`src/evaluation/posthoc.py`): the temperature is fitted on the calibration split
only, the abstention threshold is chosen on the validation split only, and the official test set, SVHN and corrupted
images are only ever evaluated. Every run logs a fingerprint of the split so all models provably share one partition.

---

## What is implemented

| Area | Implementation | Code |
|------|----------------|------|
| Models | Custom CNN (from scratch); ResNet-18 (ImageNet weights, CIFAR stem); MobileNetV3-Small (extension) | `src/models/` |
| Training | SGD/AdamW, cosine or step LR, early stopping, checkpointing, seeded runs, CPU/GPU, per-epoch logs | `src/training/` |
| Calibration | Temperature scaling, ECE, MCE, NLL, Brier, reliability diagrams, paired bootstrap CI | `src/calibration/` |
| Uncertainty | Max softmax probability, predictive entropy, MC Dropout (dropout on, batch-norm frozen), mutual information, variance | `src/uncertainty/` |
| Selective prediction | Accept / abstain, coverage, selective risk, risk–coverage curves, AURC | `src/evaluation/selective.py` |
| OOD detection | CIFAR-10 vs SVHN: AUROC, AUPR, FPR@95%TPR (positive = OOD) | `src/evaluation/ood.py` |
| Robustness | Seeded Gaussian noise, blur, brightness, contrast at 5 severities | `src/robustness/` |
| Explainability | Grad-CAM with overlays for all three architectures | `src/explainability/` |
| Dashboard | 7-page Streamlit app; real results and live demos clearly labelled | `app/` |
| Tests & CI | 80+ tests: splits, shapes, probabilities, calibration maths, thresholds, Grad-CAM, reproducibility, invalid uploads, missing checkpoints, dashboard inference | `tests/`, `.github/workflows/` |

---

## Results

*Pending.* After the experiments, this section will contain the table from `results/summary.md` (mean ± std over
seeds) and the figures in `results/figures/`: training curves, confusion matrices, reliability diagrams, risk–coverage
curves, OOD ROC curves, robustness curves, confidence distributions and Grad-CAM examples.

---

## Installation

```bash
git clone https://github.com/HebaDaher/verivision-ai.git
cd verivision-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

For a specific CUDA build of PyTorch, install it first from https://pytorch.org/get-started/locally/.
On Google Colab, open [`notebooks/verivision_colab.ipynb`](notebooks/verivision_colab.ipynb), which runs every step below.

## Reproducing the experiments

```bash
# 1. Download CIFAR-10 + SVHN and create the fixed split file
python scripts/prepare_splits.py --config configs/base.yaml

# 2. Quick end-to-end check (a few minutes; NOT a research result)
python scripts/train.py    --config configs/smoke.yaml
python scripts/evaluate.py --config configs/smoke.yaml
python scripts/analyze.py  --config configs/smoke.yaml --results-dir results/smoke

# 3. Principal experiments (3 seeds each, set in configs/base.yaml)
for m in custom_cnn resnet18; do
  python scripts/train.py    --config configs/$m.yaml
  python scripts/evaluate.py --config configs/$m.yaml
  python scripts/analyze.py  --config configs/$m.yaml
  python scripts/gradcam_examples.py --config configs/$m.yaml --seed 0
done

# 4. Dashboard
streamlit run app/streamlit_app.py
```

Override any setting from the command line, e.g. `--seed 0 --set training.epochs=30 evaluation.mc_dropout.enabled=true`.
Each run writes `config.json`, `environment.json` (library versions, GPU, git commit), `history.csv`,
`final_metrics.json`, `best.pt`, `logits.npz` and `posthoc.json` to `experiments/<model>_seed<k>/`.

**Datasets and checkpoints are never committed.** Datasets are downloaded by torchvision (see
[`DATASET_CARD.md`](DATASET_CARD.md)); trained checkpoints will be published as GitHub Release assets and can always be
reproduced with the commands above.

---

## Repository structure

```text
verivision-ai/
├── app/                    Streamlit dashboard
├── configs/                base + per-model YAML configs, smoke-test config
├── docs/                   protocol, maths guide, architecture, development log, technical report
├── experiments/            per-run logs and checkpoints (git-ignored)
├── notebooks/              reproducible Colab notebook
├── results/                generated summary tables and figures
├── scripts/                prepare_splits, train, evaluate, analyze, gradcam_examples
├── src/
│   ├── data/               loading, transforms, stratified splits
│   ├── models/             custom CNN, ResNet-18, MobileNetV3, safe checkpoint I/O
│   ├── training/           training loop, early stopping
│   ├── evaluation/         metrics, selective prediction, OOD, post-hoc analysis
│   ├── calibration/        temperature scaling, ECE / NLL / Brier
│   ├── uncertainty/        MSP, entropy, MC Dropout
│   ├── explainability/     Grad-CAM
│   ├── robustness/         corruptions
│   ├── visualization/      figures
│   └── utils/              config, seeding, tracking, upload validation
├── tests/                  pytest suite
├── MODEL_CARD.md · DATASET_CARD.md · CITATION.cff · LICENSE
└── requirements.txt · requirements-dev.txt
```

---

## Documentation

* [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md): matrices, convolution, ReLU, softmax, cross-entropy, gradient descent,
  backpropagation, temperature scaling, entropy, ECE, Grad-CAM, selective risk, AUROC. Each has the equation, a
  plain-language explanation, a worked numerical example, its place in the code and its assumptions.
* [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md): hypotheses, variables, splits, statistics, threats to validity.
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): module map and design decisions.
* [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md): progress, decisions, failed experiments, AI-assistance record.
* [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md): unpublished technical report (results sections pending).

---

## Limitations

* CIFAR-10 images are 32×32 and curated; predictions on uploaded photos are demonstrations, not evidence.
* Softmax confidence, even after temperature scaling, is not a guaranteed probability of being correct, and
  calibration fitted on clean data is expected to degrade under shift.
* Abstention lowers the error rate among accepted predictions; it does not eliminate errors.
* SVHN is a single kind of distribution shift; not every unfamiliar image will be detected.
* Architecture comparisons are confounded by pretraining and input resolution.
* Generated corruptions approximate, but are not, the official CIFAR-10-C benchmark.
* Grad-CAM shows influential regions, not proof of correct or causal reasoning.

---

## References

* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
* Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV*.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
* Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. *ICML*.
* Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
* Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. Technical report, University of Toronto.
* Hendrycks, D., & Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. *ICLR*.
* Hendrycks, D., & Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. *ICLR*.
* Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS*.
* Netzer, Y., et al. (2011). Reading Digits in Natural Images with Unsupervised Feature Learning. *NIPS Workshop*.

---

## Author and contributions

**Heba Daher**, Computer Science, Canadian University Dubai. Research interests: trustworthy and explainable AI,
reproducible research, human–AI interaction.

Individual contributions and AI-assisted parts of the work are recorded in
[`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md). Cite this project with [`CITATION.cff`](CITATION.cff).
