from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .data import AugmentConfig, NPZWindowDataset, SignalAugmenter
from .losses import (
    PrototypeMemory,
    coral_loss,
    information_maximization_loss,
    masked_cross_entropy,
)
from .model import CSTransferNet


@dataclass
class DataConfig:
    source_train: str
    target_train: str
    target_test: str
    source_val: str | None = None
    target_val: str | None = None
    batch_size: int = 64
    num_workers: int = 0


@dataclass
class ModelConfig:
    num_classes: int
    embed_dim: int = 96
    feature_dim: int = 128
    heads: int = 4
    channel_layers: int = 2
    temporal_layers: int = 3
    patch_size: int = 16
    patch_stride: int = 8
    dropout: float = 0.15
    cdan_dim: int = 512


@dataclass
class LossConfig:
    domain: float = 0.2
    coral: float = 0.05
    consistency: float = 1.0
    prototype: float = 0.15
    information_maximization: float = 0.05
    target_supervised: float = 1.0
    pseudo_threshold: float = 0.90
    label_smoothing: float = 0.05


@dataclass
class TrainConfig:
    epochs: int = 80
    steps_per_epoch: int = 0
    learning_rate: float = 3e-4
    weight_decay: float = 1e-3
    warmup_epochs: int = 5
    gradient_clip: float = 5.0
    patience: int = 15
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    selection_domain: str = "target"
    output_dir: str = "outputs/run"


@dataclass
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)


def _construct_config(raw: dict[str, Any]) -> ExperimentConfig:
    augment = dict(raw.get("augment", {}))
    if "amplitude_range" in augment:
        augment["amplitude_range"] = tuple(augment["amplitude_range"])
    return ExperimentConfig(
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        loss=LossConfig(**raw.get("loss", {})),
        train=TrainConfig(**raw.get("train", {})),
        augment=AugmentConfig(**augment),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        return _construct_config(json.load(handle))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(
    dataset: NPZWindowDataset,
    config: DataConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(dataset) >= config.batch_size,
    )


def grl_schedule(progress: float) -> float:
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


def adaptation_ramp(progress: float) -> float:
    return min(1.0, progress / 0.2)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return max(1e-3, (epoch + 1) / warmup_epochs)
        denominator = max(1, epochs - warmup_epochs)
        phase = (epoch - warmup_epochs) / denominator
        return 0.5 * (1.0 + math.cos(math.pi * min(max(phase, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def domain_loss(
    model: CSTransferNet,
    source_features: Tensor,
    source_logits: Tensor,
    target_features: Tensor,
    target_logits: Tensor,
    coefficient: float,
) -> Tensor:
    source_domain_logits = model.domain_logits(
        source_features,
        source_logits,
        coefficient,
    )
    target_domain_logits = model.domain_logits(
        target_features,
        target_logits,
        coefficient,
    )
    return 0.5 * (
        F.binary_cross_entropy_with_logits(
            source_domain_logits,
            torch.zeros_like(source_domain_logits),
        )
        + F.binary_cross_entropy_with_logits(
            target_domain_logits,
            torch.ones_like(target_domain_logits),
        )
    )


def forever(loader: DataLoader):
    while True:
        yield from loader


def confusion_metrics(
    labels: Tensor,
    predictions: Tensor,
    num_classes: int,
) -> dict[str, float]:
    encoded = labels * num_classes + predictions
    matrix = torch.bincount(encoded, minlength=num_classes**2).reshape(
        num_classes,
        num_classes,
    )
    true_positive = matrix.diag().float()
    precision = true_positive / matrix.sum(dim=0).clamp_min(1)
    recall = true_positive / matrix.sum(dim=1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    present = matrix.sum(dim=1).gt(0)
    return {
        "accuracy": true_positive.sum().div(matrix.sum().clamp_min(1)).item(),
        "balanced_accuracy": recall[present].mean().item(),
        "macro_f1": f1[present].mean().item(),
    }


@torch.no_grad()
def evaluate(
    model: CSTransferNet,
    loader: DataLoader,
    coords: Tensor | None,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    labels: list[Tensor] = []
    predictions: list[Tensor] = []
    losses: list[float] = []
    if coords is not None:
        coords = coords.to(device)
    for x, y in loader:
        valid = y.ge(0)
        if not valid.any():
            continue
        x = x[valid].to(device, non_blocking=True)
        y = y[valid].to(device, non_blocking=True)
        output = model(x, coords)
        losses.append(F.cross_entropy(output.logits, y).item())
        labels.append(y.cpu())
        predictions.append(output.logits.argmax(dim=1).cpu())
    if not labels:
        raise ValueError("evaluation data has no labels")
    metrics = confusion_metrics(
        torch.cat(labels),
        torch.cat(predictions),
        model.num_classes,
    )
    metrics["loss"] = float(np.mean(losses))
    return metrics


def train_one_epoch(
    model: CSTransferNet,
    prototype_memory: PrototypeMemory,
    source_loader: DataLoader,
    target_loader: DataLoader,
    source_coords: Tensor | None,
    target_coords: Tensor | None,
    augmenter: SignalAugmenter,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: ExperimentConfig,
    device: torch.device,
    epoch: int,
    steps: int,
) -> dict[str, float]:
    model.train()
    if source_coords is not None:
        source_coords = source_coords.to(device)
    if target_coords is not None:
        target_coords = target_coords.to(device)
    source_iterator = forever(source_loader)
    target_iterator = forever(target_loader)
    totals: dict[str, float] = {}
    use_amp = config.train.amp and device.type == "cuda"

    for step in range(steps):
        source_x, source_y = next(source_iterator)
        target_x, target_y = next(target_iterator)
        source_x = source_x.to(device, non_blocking=True)
        source_y = source_y.to(device, non_blocking=True)
        target_x = target_x.to(device, non_blocking=True)
        target_y = target_y.to(device, non_blocking=True)
        if source_y.lt(0).any():
            raise ValueError("all source training windows must have labels")

        total_step = epoch * steps + step
        total_steps = max(1, config.train.epochs * steps - 1)
        progress = total_step / total_steps
        grl = grl_schedule(progress)
        ramp = adaptation_ramp(progress)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            source_output = model(augmenter.weak(source_x), source_coords)
            target_weak = model(augmenter.weak(target_x), target_coords)
            target_strong = model(augmenter.strong(target_x), target_coords)

            source_classification = F.cross_entropy(
                source_output.logits,
                source_y,
                label_smoothing=config.loss.label_smoothing,
            )
            labeled_target = target_y.ge(0)
            target_supervised = masked_cross_entropy(
                target_weak.logits,
                target_y.clamp_min(0),
                labeled_target,
            )

            target_probabilities = target_weak.logits.softmax(dim=1)
            confidence, pseudo_labels = target_probabilities.detach().max(dim=1)
            pseudo_labels = torch.where(labeled_target, target_y, pseudo_labels)
            confident = confidence.ge(config.loss.pseudo_threshold) | labeled_target
            consistency = masked_cross_entropy(
                target_strong.logits,
                pseudo_labels,
                confident,
            )

            prototype_memory.update(source_output.features, source_y)
            source_prototype = prototype_memory.alignment_loss(
                source_output.features,
                source_y,
            )
            target_prototype = prototype_memory.alignment_loss(
                target_weak.features,
                pseudo_labels,
                confident,
            )
            prototype = 0.5 * (source_prototype + target_prototype)

            adversarial = domain_loss(
                model,
                source_output.features,
                source_output.logits,
                target_weak.features,
                target_weak.logits,
                grl,
            )
            covariance = coral_loss(
                source_output.features,
                target_weak.features,
            )
            information = information_maximization_loss(target_probabilities)
            adaptation = (
                config.loss.domain * adversarial
                + config.loss.coral * covariance
                + config.loss.consistency * consistency
                + config.loss.prototype * prototype
                + config.loss.information_maximization * information
            )
            loss = (
                source_classification
                + config.loss.target_supervised * target_supervised
                + ramp * adaptation
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.gradient_clip)
        scaler.step(optimizer)
        scaler.update()

        values = {
            "loss": loss,
            "source_ce": source_classification,
            "target_ce": target_supervised,
            "domain": adversarial,
            "coral": covariance,
            "consistency": consistency,
            "prototype": prototype,
            "information": information,
            "pseudo_ratio": confident.float().mean(),
        }
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach().item())

    return {name: value / steps for name, value in totals.items()}


def run(config: ExperimentConfig) -> dict[str, float]:
    seed_everything(config.train.seed)
    device = choose_device(config.train.device)
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)

    source_data = NPZWindowDataset(config.data.source_train)
    target_data = NPZWindowDataset(config.data.target_train)
    test_data = NPZWindowDataset(config.data.target_test)
    if config.train.selection_domain == "source":
        if config.data.source_val is None:
            raise ValueError("selection_domain='source' requires data.source_val")
        val_data = NPZWindowDataset(config.data.source_val)
    elif config.train.selection_domain == "target":
        if config.data.target_val is None:
            raise ValueError("selection_domain='target' requires data.target_val")
        val_data = NPZWindowDataset(config.data.target_val)
    else:
        raise ValueError("selection_domain must be 'source' or 'target'")
    source_loader = make_loader(source_data, config.data, shuffle=True)
    target_loader = make_loader(target_data, config.data, shuffle=True)
    val_loader = make_loader(val_data, config.data, shuffle=False)
    test_loader = make_loader(test_data, config.data, shuffle=False)

    model = CSTransferNet(**asdict(config.model)).to(device)
    prototype_memory = PrototypeMemory(
        config.model.num_classes,
        config.model.feature_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer,
        config.train.epochs,
        config.train.warmup_epochs,
    )
    scaler = GradScaler(enabled=config.train.amp and device.type == "cuda")
    augmenter = SignalAugmenter(config.augment)
    steps = config.train.steps_per_epoch or max(
        len(source_loader),
        len(target_loader),
    )
    best_f1 = -1.0
    stale_epochs = 0
    history_path = output_dir / "history.jsonl"

    print(
        f"device={device} source_channels={source_data.num_channels} "
        f"target_channels={target_data.num_channels} steps={steps}"
    )
    for epoch in range(config.train.epochs):
        train_metrics = train_one_epoch(
            model,
            prototype_memory,
            source_loader,
            target_loader,
            source_data.coords,
            target_data.coords,
            augmenter,
            optimizer,
            scaler,
            config,
            device,
            epoch,
            steps,
        )
        val_metrics = evaluate(model, val_loader, val_data.coords, device)
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch={epoch + 1:03d} loss={train_metrics['loss']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"pseudo={train_metrics['pseudo_ratio']:.3f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            stale_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "prototype_memory": prototype_memory.state_dict(),
                    "config": asdict(config),
                    "val_metrics": val_metrics,
                },
                output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.train.patience:
                print(f"early_stop epoch={epoch + 1}")
                break

    checkpoint = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_metrics = evaluate(model, test_loader, test_data.coords, device)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)
    print("test " + " ".join(f"{key}={value:.4f}" for key, value in test_metrics.items()))
    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a JSON config")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
