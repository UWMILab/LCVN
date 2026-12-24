from typing import Any
import torch
import torch.nn.functional as F
from torch import Tensor
from torchmetrics import Metric
from .shared_registry import SharedVideoMetricModelRegistry
from .types import VideoMetricModelType


class DreamSim(Metric):
    """
    Calculates DreamSim perceptual distance metric.
    Expects image batches of shape (B, 3, H, W) in range [0, 1].
    """

    full_state_update: bool = False

    def __init__(self, registry: SharedVideoMetricModelRegistry, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.registry = registry
        self.add_state("sum_scores", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, img1: Tensor, img2: Tensor) -> None:
        if img1.shape[-2:] != (224, 224):
            img1 = F.interpolate(img1, size=(224, 224), mode="bilinear", align_corners=False)
        if img2.shape[-2:] != (224, 224):
            img2 = F.interpolate(img2, size=(224, 224), mode="bilinear", align_corners=False)
        scores = self.registry(VideoMetricModelType.DREAMSIM, img1, img2).reshape(-1)
        self.sum_scores += scores.sum().to(dtype=self.sum_scores.dtype)
        self.total += img1.shape[0]

    def compute(self) -> Tensor:
        return self.sum_scores / self.total.clamp(min=1.0)
