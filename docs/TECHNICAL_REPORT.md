# VeriVision AI: Uncertainty-Aware and Explainable Deep Learning for Reliable Image Classification

*Independent research project — unpublished technical report (draft).*
Heba Daher, Canadian University Dubai.

> Sections marked **[pending results]** will be written only from the outputs in `results/`. No result in this
> report is to be stated before it has been produced by the pipeline.

## Abstract
[pending results] — one paragraph: problem, method (three architectures, temperature scaling, entropy and MC Dropout,
selective prediction, Grad-CAM, SVHN OOD and corruption robustness), principal quantitative findings, main limitation.

## 1. Introduction
Image classifiers are increasingly used where a wrong answer has a cost, yet modern networks are often confidently
wrong (Guo et al., 2017). A system that knows when it does not know can defer those cases to a person. This project
asks whether simple, widely used tools — post-hoc calibration, uncertainty scores and abstention — measurably improve
reliability on a standard benchmark, and where they fail.

## 2. Problem statement
Given a classifier trained on CIFAR-10, produce for each input (i) a prediction, (ii) a confidence that matches
empirical accuracy, (iii) an uncertainty score that is higher for errors and unfamiliar inputs, (iv) a visual
explanation and (v) a decision to accept or abstain, all evaluated without test-set leakage.

## 3. Research questions
RQ1–RQ5 and the corresponding hypotheses are listed in `docs/RESEARCH_PROTOCOL.md`.

## 4. Related work
* **Architectures.** Residual networks (He et al., 2016) enable deep convolutional models through identity shortcuts;
  MobileNetV3 (Howard et al., 2019) targets accuracy per unit of computation.
* **Calibration.** Guo et al. (2017) showed modern networks are poorly calibrated and that single-parameter
  temperature scaling is a strong post-hoc fix.
* **Uncertainty.** Gal & Ghahramani (2016) interpret dropout at test time as approximate Bayesian inference
  (MC Dropout).
* **Selective prediction.** Geifman & El-Yaniv (2017) formalise risk–coverage trade-offs for deep classifiers.
* **OOD detection.** Hendrycks & Gimpel (2017) established maximum softmax probability as a baseline detector.
* **Robustness.** Hendrycks & Dietterich (2019) introduced common-corruption benchmarks (CIFAR-10-C).
* **Explainability.** Grad-CAM (Selvaraju et al., 2017) localises class-discriminative regions using gradients.

## 5. Mathematical foundations
Summarised from `docs/MATHEMATICS.md`: softmax and cross-entropy, temperature scaling, predictive entropy and its MC
Dropout decomposition, ECE/NLL/Brier, selective risk and coverage, AUROC, Grad-CAM.

## 6. Methodology
Data splits, models, training procedure, post-hoc analysis and data-use rules as in `docs/RESEARCH_PROTOCOL.md`.

## 7. System architecture
See `docs/ARCHITECTURE.md`.

## 8. Experimental setup
[pending results] — hardware and software versions from `experiments/*/environment.json`; seeds actually run;
epochs reached under early stopping.

## 9. Results
[pending results] — tables from `results/summary.md`; figures from `results/figures/`.

## 10. Discussion
[pending results] — answer each RQ against its hypothesis, including any hypotheses that were not supported.

## 11. Limitations
Low-resolution benchmark; a single OOD dataset; generated rather than official CIFAR-10-C corruptions; confounded
architecture comparison (pretraining, resolution); few seeds; qualitative Grad-CAM evaluation.

## 12. Ethical considerations
Public research datasets without personal data are used. Confidence and abstention can create unwarranted trust if
presented as guarantees, so the dashboard labels demonstrations separately from results and states that abstention
does not eliminate errors. Grad-CAM heatmaps can be over-interpreted as reasons; the report treats them as
diagnostics only.

## 13. Future work
Deep ensembles; conformal prediction for distribution-free coverage guarantees; class-wise or input-dependent
calibration; additional OOD datasets (e.g. CIFAR-100); quantitative explanation evaluation.

## 14. Conclusion
[pending results]

## References
* Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *ICML*.
* Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS*.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
* Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*.
* Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
* Howard, A., Sandler, M., Chu, G., et al. (2019). Searching for MobileNetV3. *ICCV*.
* Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
* Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., & Ng, A. Y. (2011). Reading digits in natural images with unsupervised feature learning. *NIPS Workshop on Deep Learning and Unsupervised Feature Learning*.
* Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
