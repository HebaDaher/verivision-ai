# Dataset card

No private or sensitive data is used. Datasets are downloaded by `torchvision` into `data/` (git-ignored) when
`scripts/prepare_splits.py` runs.

## CIFAR-10 (in-distribution)
* **Source:** https://www.cs.toronto.edu/~kriz/cifar.html — Krizhevsky (2009).
* **Content:** 60,000 32×32 colour images in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse,
  ship, truck); official split of 50,000 training and 10,000 test images, 6,000 images per class.
* **Terms:** no formal licence is published on the dataset page; it is distributed by its authors for research use,
  and users are asked to cite the technical report.
* **Use here:** official training set split 80/10/10 (stratified, seed 2024) into train / validation / calibration;
  official test set for final evaluation only.
* **Preprocessing:** per-channel normalisation (CIFAR-10 statistics for the custom CNN, ImageNet statistics for
  pretrained models); MobileNetV3 inputs resized to 96×96; training augmentation = random crop (padding 4) and
  horizontal flip.
* **Limitations:** tiny, centred, curated images; some label noise and near-duplicates between train and test have
  been reported in the literature; class set is narrow.

## SVHN (out-of-distribution)
* **Source:** http://ufldl.stanford.edu/housenumbers/ — Netzer et al. (2011).
* **Content:** cropped 32×32 photos of house-number digits; the 26,032-image test split is used.
* **Terms:** the dataset page states it is for non-commercial use only.
* **Use here:** evaluation only, as images that belong to none of the CIFAR-10 classes. Labels are ignored.
* **Limitations:** one specific, fairly distinct kind of shift; results do not generalise to all unfamiliar inputs.

## Generated corruptions (robustness)
* **Source:** this repository, `src/robustness/corruptions.py`, applied to the CIFAR-10 test set.
* **Types and severities:** Gaussian noise (σ 0.04–0.10), Gaussian blur (σ 0.4–1.0 px), brightness (+0.1–+0.5),
  contrast (factor 0.75–0.15), five levels each; noise is seeded for exact reproducibility.
* **Limitations:** inspired by, but not identical to, CIFAR-10-C (Hendrycks & Dietterich, 2019); results must not be
  reported as CIFAR-10-C numbers.
