# Development log

Tracks completed work, outstanding tasks, failed experiments and decisions. Newest entries first.

## Status by phase

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Protocol, dataset pipeline, custom CNN baseline | Code and protocol written; **training not yet run** |
| 2 | ResNet-18 and MobileNetV3 training | Code written; **training not yet run** |
| 3 | Calibration and uncertainty | Implemented and unit-tested on synthetic data |
| 4 | Explainability and selective prediction | Implemented; selective prediction unit-tested |
| 5 | OOD and robustness | Implemented; metrics unit-tested |
| 6 | Dashboard | Implemented; shows results only once they exist |
| 7 | Tests, documentation, report | Test suite and CI in place; report awaits results |
| 8 | Presentation | README in place; results table and screenshots pending |

## Outstanding

- [ ] Run `prepare_splits.py`, then the smoke config, on Colab
- [ ] Train custom CNN and ResNet-18 for seeds 0, 1, 2
- [ ] Evaluate, analyse and generate Grad-CAM examples
- [ ] Commit `results/` and add the results table and dashboard screenshots to the README
- [ ] Publish `best.pt` files as a GitHub Release
- [ ] Write the Results and Discussion sections of the technical report
- [ ] Extensions if time permits: MobileNetV3-Small, MC Dropout analysis

## Decisions

| Date | Decision | Reason |
|------|----------|--------|
| 2026-12-02 | Split 80/10/10 into train / validation / calibration | Calibration data must be separate from both training and the threshold-selection data. |
| 2026-12-02 | Early stopping on validation **loss** | Accuracy plateaus while NLL keeps changing; loss is the quantity being optimised. |
| 2026-12-02 | Label smoothing off | It changes confidence and would confound the calibration comparison. |
| 2026-12-02 | ResNet-18 with CIFAR stem at 32×32 | Upsampling to 224×224 costs ~49× more compute per image; the trade-off (stem conv not pretrained) is documented. |
| 2026-12-02 | Generated corruptions instead of downloading CIFAR-10-C | Reproducible from code with no extra 2.9 GB download; described as "generated corruptions" in all results. |
| 2026-12-02 | Thresholds chosen for 80% target coverage on validation | Gives a concrete operating point for RQ3; AURC covers all thresholds. |

## Failed experiments

None yet. Every failed or abandoned run will be listed here with what went wrong.

## Authorship and AI assistance

The initial code scaffold, tests and documentation were drafted with AI assistance (Claude, Anthropic) and reviewed
by the author. Work the author implements, modifies or verifies independently is recorded here as it happens so the
final README can state individual contributions accurately.
