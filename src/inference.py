"""Single-image inference used by the dashboard: prediction, calibration,
uncertainty, Grad-CAM and the accept / abstain decision.

The decision threshold and temperature come from ``results/<model>/posthoc.json``,
which is produced by ``scripts/analyze.py`` from validation/calibration data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data.datasets import CIFAR10_CLASSES, preprocessing_for
from src.uncertainty.scores import predictive_entropy, softmax
from src.utils.tracking import load_json


@dataclass
class Prediction:
    predicted_class: str
    top5: list[tuple[str, float]]
    raw_confidence: float
    calibrated_confidence: float
    entropy: float
    accepted: bool
    threshold: float
    temperature: float
    heatmap: np.ndarray | None


class Predictor:
    def __init__(self, checkpoint: str | Path, posthoc: str | Path | None, device: str = "cpu") -> None:
        import torch

        from src.models.factory import load_checkpoint

        self.torch = torch
        self.device = torch.device(device)
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        self.prep = preprocessing_for(self.meta["normalization"], self.meta["image_size"])
        self.temperature = 1.0
        self.threshold = 0.0
        if posthoc is not None and Path(posthoc).is_file():
            post: dict[str, Any] = load_json(posthoc)
            self.temperature = float(post["temperature"])
            self.threshold = float(post["selective"]["calibrated_msp"]["threshold"])

    def _to_tensor(self, image: np.ndarray) -> Any:
        from PIL import Image
        from torchvision.transforms import functional as TF

        img = Image.fromarray(image)
        if self.prep.image_size != image.shape[0]:
            img = img.resize((self.prep.image_size, self.prep.image_size), Image.BICUBIC)
        t = TF.normalize(TF.to_tensor(img), self.prep.mean, self.prep.std)
        return t.unsqueeze(0).to(self.device)

    def predict(self, image: np.ndarray, explain: bool = True) -> Prediction:
        """``image`` is a uint8 (32, 32, 3) array."""
        x = self._to_tensor(image)
        with self.torch.no_grad():
            logits = self.model(x).cpu().numpy()[0]
        raw = softmax(logits)
        cal = softmax(logits, self.temperature)
        order = np.argsort(-cal)[:5]
        heatmap = None
        if explain:
            from src.explainability.gradcam import GradCAM
            from src.models.factory import gradcam_target_layer

            with GradCAM(self.model, gradcam_target_layer(self.model, self.meta["model_name"])) as cam:
                heatmap, _ = cam(x, int(order[0]))
            if heatmap.shape != image.shape[:2]:
                from PIL import Image

                heatmap = np.asarray(
                    Image.fromarray((heatmap * 255).astype(np.uint8)).resize(image.shape[1::-1], Image.BILINEAR)
                ) / 255.0
        return Prediction(
            predicted_class=CIFAR10_CLASSES[order[0]],
            top5=[(CIFAR10_CLASSES[i], float(cal[i])) for i in order],
            raw_confidence=float(raw.max()),
            calibrated_confidence=float(cal.max()),
            entropy=float(predictive_entropy(cal)),
            accepted=bool(cal.max() >= self.threshold),
            threshold=self.threshold,
            temperature=self.temperature,
            heatmap=heatmap,
        )
