from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class NPZWindowDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load windowed sEMG from an NPZ file.

    Required key:
        x: float array [windows, channels, samples]
    Optional keys:
        y: int array [windows], missing labels are encoded as -1
        coords: float array [channels, 2]
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with np.load(self.path, allow_pickle=False) as data:
            if "x" not in data:
                raise ValueError(f"{self.path} does not contain an 'x' array")
            self.x = np.asarray(data["x"], dtype=np.float32)
            if "y" in data:
                self.y = np.asarray(data["y"], dtype=np.int64)
            else:
                self.y = np.full(len(self.x), -1, dtype=np.int64)
            coords = np.asarray(data["coords"], dtype=np.float32) if "coords" in data else None

        if self.x.ndim != 3:
            raise ValueError(f"{self.path}: x must have shape [N, C, T]")
        if self.y.shape != (len(self.x),):
            raise ValueError(f"{self.path}: y must have shape [N]")
        if not np.isfinite(self.x).all():
            raise ValueError(f"{self.path}: x contains NaN or Inf")
        self.coords = self._normalize_coords(coords)

    def _normalize_coords(self, coords: np.ndarray | None) -> Tensor | None:
        if coords is None:
            return None
        if coords.shape != (self.x.shape[1], 2):
            raise ValueError(
                f"{self.path}: coords must have shape [{self.x.shape[1]}, 2]"
            )
        coords = coords - coords.mean(axis=0, keepdims=True)
        scale = np.linalg.norm(coords, axis=1).max()
        if scale > 0:
            coords = coords / scale
        return torch.from_numpy(coords)

    @property
    def num_channels(self) -> int:
        return int(self.x.shape[1])

    @property
    def window_samples(self) -> int:
        return int(self.x.shape[2])

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return torch.from_numpy(self.x[index]), torch.tensor(self.y[index])


@dataclass
class AugmentConfig:
    noise_std: float = 0.03
    amplitude_range: tuple[float, float] = (0.8, 1.2)
    channel_scale_std: float = 0.08
    channel_drop_probability: float = 0.2
    time_mask_ratio: float = 0.12
    max_shift_ratio: float = 0.08


class SignalAugmenter:
    """Label-preserving perturbations that mimic wearable recording variation."""

    def __init__(self, config: AugmentConfig | None = None) -> None:
        self.config = config or AugmentConfig()

    def weak(self, x: Tensor) -> Tensor:
        return self._amplitude(self._noise(x, self.config.noise_std * 0.5))

    def strong(self, x: Tensor) -> Tensor:
        x = self._amplitude(x)
        x = self._per_channel_scale(x)
        x = self._noise(x, self.config.noise_std)
        x = self._channel_dropout(x)
        x = self._time_mask(x)
        return self._time_shift(x)

    def _amplitude(self, x: Tensor) -> Tensor:
        low, high = self.config.amplitude_range
        scale = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(low, high)
        return x * scale

    def _per_channel_scale(self, x: Tensor) -> Tensor:
        scale = torch.randn(
            x.shape[0],
            x.shape[1],
            1,
            device=x.device,
        )
        scale = 1.0 + self.config.channel_scale_std * scale
        return x * scale.clamp_min(0.2)

    @staticmethod
    def _noise(x: Tensor, relative_std: float) -> Tensor:
        rms = x.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        return x + torch.randn_like(x) * rms * relative_std

    def _channel_dropout(self, x: Tensor) -> Tensor:
        drop = torch.rand(x.shape[0], x.shape[1], 1, device=x.device)
        keep = drop.ge(self.config.channel_drop_probability)
        all_dropped = ~keep.any(dim=1, keepdim=True)
        keep[:, :1] = keep[:, :1] | all_dropped
        return x * keep

    def _time_mask(self, x: Tensor) -> Tensor:
        mask_length = int(round(x.shape[-1] * self.config.time_mask_ratio))
        if mask_length < 1 or mask_length >= x.shape[-1]:
            return x
        starts = torch.randint(
            0,
            x.shape[-1] - mask_length + 1,
            (x.shape[0],),
            device=x.device,
        )
        positions = torch.arange(x.shape[-1], device=x.device).view(1, 1, -1)
        masked = (positions >= starts.view(-1, 1, 1)) & (
            positions < (starts + mask_length).view(-1, 1, 1)
        )
        return x.masked_fill(masked, 0.0)

    def _time_shift(self, x: Tensor) -> Tensor:
        max_shift = int(round(x.shape[-1] * self.config.max_shift_ratio))
        if max_shift < 1:
            return x
        shifts = torch.randint(
            -max_shift,
            max_shift + 1,
            (x.shape[0],),
            device=x.device,
        )
        return torch.stack(
            [torch.roll(sample, int(shift.item()), dims=-1) for sample, shift in zip(x, shifts)]
        )
