from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x: Tensor, coefficient: float) -> Tensor:
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        return -ctx.coefficient * grad_output, None


def gradient_reverse(x: Tensor, coefficient: float) -> Tensor:
    return GradientReversalFunction.apply(x, coefficient)


class WindowNormalizer(nn.Module):
    """Remove DC offset and normalize global RMS while preserving channel ratios."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x = x - x.mean(dim=-1, keepdim=True)
        rms = x.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        return x / rms.clamp_min(self.eps)


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = kernel_size // 2
        norm_groups = min(8, out_channels)
        while out_channels % norm_groups:
            norm_groups -= 1
        super().__init__(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(norm_groups, out_channels),
            nn.GELU(),
        )


class TemporalResidualBlock(nn.Module):
    def __init__(self, dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size=7,
            padding=3 * dilation,
            dilation=dilation,
            groups=dim,
            bias=False,
        )
        self.norm = nn.GroupNorm(1, dim)
        self.pointwise = nn.Sequential(
            nn.Conv1d(dim, 4 * dim, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(4 * dim, dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pointwise(self.norm(self.depthwise(x)))


class MultiScaleTemporalStem(nn.Module):
    """A shared per-electrode encoder, independent of electrode count."""

    def __init__(
        self,
        dim: int,
        patch_size: int,
        patch_stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        branch_dim = max(8, dim // 3)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    ConvNormAct(1, branch_dim, kernel),
                    ConvNormAct(
                        branch_dim,
                        branch_dim,
                        patch_size,
                        stride=patch_stride,
                    ),
                )
                for kernel in (3, 9, 21)
            ]
        )
        self.fuse = nn.Conv1d(3 * branch_dim, dim, 1)
        self.blocks = nn.Sequential(
            TemporalResidualBlock(dim, dilation=1, dropout=dropout),
            TemporalResidualBlock(dim, dilation=2, dropout=dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, samples = x.shape
        x = x.reshape(batch * channels, 1, samples)
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        x = self.blocks(self.fuse(x))
        patches = x.shape[-1]
        return x.view(batch, channels, -1, patches).permute(0, 1, 3, 2)


class CoordinateEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        coords: Tensor | None,
        *,
        batch: int,
        channels: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if coords is None:
            return torch.zeros(batch, channels, 1, device=device, dtype=dtype)
        if coords.ndim == 2:
            coords = coords.unsqueeze(0).expand(batch, -1, -1)
        if coords.shape[:2] != (batch, channels) or coords.shape[-1] != 2:
            raise ValueError(
                "coords must have shape [channels, 2] or [batch, channels, 2]"
            )
        return self.net(coords.to(device=device, dtype=dtype))


class ChannelSetMixer(nn.Module):
    """Permutation-invariant channel fusion with optional electrode coordinates."""

    def __init__(
        self,
        dim: int,
        heads: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.coordinate_encoder = CoordinateEncoder(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: Tensor, coords: Tensor | None = None) -> Tensor:
        batch, channels, patches, dim = x.shape
        coord_embedding = self.coordinate_encoder(
            coords,
            batch=batch,
            channels=channels,
            device=x.device,
            dtype=x.dtype,
        )
        x = x + coord_embedding.unsqueeze(2)
        x = x.permute(0, 2, 1, 3).reshape(batch * patches, channels, dim)
        x = self.encoder(x)
        weights = self.score(x).softmax(dim=1)
        x = (weights * x).sum(dim=1)
        return x.view(batch, patches, dim)


def sinusoidal_encoding(length: int, dim: int, device: torch.device) -> Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / dim)
    )
    encoding = torch.zeros(length, dim, device=device)
    encoding[:, 0::2] = torch.sin(positions * div_term)
    encoding[:, 1::2] = torch.cos(positions * div_term[: dim // 2])
    return encoding


class TemporalContextEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        layers: int,
        dropout: float,
        feature_dim: int,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.pool_score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1),
        )
        self.projection = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        position = sinusoidal_encoding(x.shape[1], x.shape[2], x.device)
        x = self.encoder(x + position.to(dtype=x.dtype).unsqueeze(0))
        weights = self.pool_score(x).softmax(dim=1)
        return self.projection((weights * x).sum(dim=1))


class RandomizedMultiLinear(nn.Module):
    """CDAN conditioning without materializing a large outer product."""

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        output_dim: int = 512,
    ) -> None:
        super().__init__()
        feature_map = torch.randn(feature_dim, output_dim)
        probability_map = torch.randn(num_classes, output_dim)
        self.register_buffer("feature_map", feature_map)
        self.register_buffer("probability_map", probability_map)
        self.scale = output_dim**-0.5

    def forward(self, features: Tensor, probabilities: Tensor) -> Tensor:
        feature_projection = features @ self.feature_map
        probability_projection = probabilities @ self.probability_map
        return feature_projection * probability_projection * self.scale


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class ModelOutput:
    logits: Tensor
    features: Tensor


class CSTransferNet(nn.Module):
    """Channel-Set Transformer for forearm-to-wrist sEMG transfer."""

    def __init__(
        self,
        num_classes: int,
        *,
        embed_dim: int = 96,
        feature_dim: int = 128,
        heads: int = 4,
        channel_layers: int = 2,
        temporal_layers: int = 3,
        patch_size: int = 16,
        patch_stride: int = 8,
        dropout: float = 0.15,
        cdan_dim: int = 512,
    ) -> None:
        super().__init__()
        if embed_dim % heads:
            raise ValueError("embed_dim must be divisible by heads")
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.normalizer = WindowNormalizer()
        self.temporal_stem = MultiScaleTemporalStem(
            embed_dim,
            patch_size,
            patch_stride,
            dropout,
        )
        self.channel_mixer = ChannelSetMixer(
            embed_dim,
            heads,
            channel_layers,
            dropout,
        )
        self.temporal_encoder = TemporalContextEncoder(
            embed_dim,
            heads,
            temporal_layers,
            dropout,
            feature_dim,
        )
        self.classifier = nn.Linear(feature_dim, num_classes)
        self.conditioner = RandomizedMultiLinear(
            feature_dim,
            num_classes,
            cdan_dim,
        )
        self.domain_discriminator = DomainDiscriminator(cdan_dim)

    def forward(
        self,
        x: Tensor,
        coords: Tensor | None = None,
    ) -> ModelOutput:
        if x.ndim != 3:
            raise ValueError("input must have shape [batch, channels, samples]")
        x = self.normalizer(x)
        x = self.temporal_stem(x)
        x = self.channel_mixer(x, coords)
        features = self.temporal_encoder(x)
        return ModelOutput(logits=self.classifier(features), features=features)

    def domain_logits(
        self,
        features: Tensor,
        logits: Tensor,
        grl_coefficient: float,
    ) -> Tensor:
        probabilities = logits.softmax(dim=-1)
        conditioned = self.conditioner(features, probabilities)
        conditioned = gradient_reverse(conditioned, grl_coefficient)
        return self.domain_discriminator(conditioned)
