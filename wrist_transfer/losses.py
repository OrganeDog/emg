from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def coral_loss(source: Tensor, target: Tensor) -> Tensor:
    """Second-order feature alignment with a normalized Frobenius distance."""

    if source.shape[0] < 2 or target.shape[0] < 2:
        return source.new_zeros(())
    source_centered = source - source.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    source_cov = source_centered.T @ source_centered / (source.shape[0] - 1)
    target_cov = target_centered.T @ target_centered / (target.shape[0] - 1)
    return (source_cov - target_cov).square().mean()


def information_maximization_loss(probabilities: Tensor) -> Tensor:
    """Confident individual predictions with a non-collapsed class marginal."""

    eps = torch.finfo(probabilities.dtype).eps
    conditional_entropy = -(
        probabilities * probabilities.clamp_min(eps).log()
    ).sum(dim=1).mean()
    marginal = probabilities.mean(dim=0)
    marginal_entropy = -(marginal * marginal.clamp_min(eps).log()).sum()
    return conditional_entropy - marginal_entropy


class PrototypeMemory(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        momentum: float = 0.95,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, feature_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features: Tensor, labels: Tensor) -> None:
        features = F.normalize(features.detach(), dim=1)
        for class_index in labels.unique():
            index = int(class_index.item())
            if index < 0 or index >= self.num_classes:
                continue
            class_mean = F.normalize(
                features[labels == index].mean(dim=0),
                dim=0,
            )
            if self.initialized[index]:
                updated = (
                    self.momentum * self.prototypes[index]
                    + (1.0 - self.momentum) * class_mean
                )
                self.prototypes[index] = F.normalize(updated, dim=0)
            else:
                self.prototypes[index] = class_mean
                self.initialized[index] = True

    def alignment_loss(
        self,
        features: Tensor,
        labels: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        safe_labels = labels.clamp(min=0, max=self.num_classes - 1)
        valid = self.initialized[safe_labels] & labels.ge(0)
        if mask is not None:
            valid = valid & mask
        if not valid.any():
            return features.new_zeros(())
        normalized = F.normalize(features[valid], dim=1)
        prototype = self.prototypes[labels[valid]]
        return (1.0 - (normalized * prototype).sum(dim=1)).mean()


def masked_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    mask: Tensor,
) -> Tensor:
    if not mask.any():
        return logits.new_zeros(())
    return F.cross_entropy(logits[mask], labels[mask])
