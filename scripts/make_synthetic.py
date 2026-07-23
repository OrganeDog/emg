from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def make_windows(
    rng: np.random.Generator,
    *,
    count: int,
    channels: int,
    samples: int,
    classes: int,
    sample_rate: int,
    domain_shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.arange(count, dtype=np.int64) % classes
    rng.shuffle(labels)
    time = np.arange(samples, dtype=np.float32) / sample_rate
    x = np.zeros((count, channels, samples), dtype=np.float32)
    channel_angles = np.linspace(0, 2 * np.pi, channels, endpoint=False)
    mixing = np.stack(
        [
            0.8 + 0.3 * np.cos(channel_angles + class_index * 0.7 + domain_shift)
            for class_index in range(classes)
        ]
    )
    for index, label in enumerate(labels):
        base_frequency = 35.0 + 13.0 * label + 5.0 * domain_shift
        carrier = np.sin(2 * np.pi * base_frequency * time)
        envelope = 0.65 + 0.35 * np.sin(
            2 * np.pi * (2.0 + 0.25 * label) * time + rng.uniform(0, 2 * np.pi)
        )
        harmonic = 0.35 * np.sin(2 * np.pi * (base_frequency * 1.7) * time)
        signal = envelope * (carrier + harmonic)
        x[index] = mixing[label, :, None] * signal[None, :]
        x[index] += rng.normal(0, 0.32 + 0.08 * domain_shift, x[index].shape)
        x[index] *= rng.uniform(0.7, 1.4, (channels, 1))
    return x, labels


def ring_coords(channels: int) -> np.ndarray:
    angle = np.linspace(0, 2 * np.pi, channels, endpoint=False)
    return np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def save_split(
    path: Path,
    rng: np.random.Generator,
    *,
    count: int,
    channels: int,
    samples: int,
    classes: int,
    sample_rate: int,
    domain_shift: float,
    label_fraction: float,
) -> None:
    x, y = make_windows(
        rng,
        count=count,
        channels=channels,
        samples=samples,
        classes=classes,
        sample_rate=sample_rate,
        domain_shift=domain_shift,
    )
    if label_fraction < 1.0:
        keep = rng.random(count) < label_fraction
        y[~keep] = -1
    np.savez_compressed(path, x=x, y=y, coords=ring_coords(channels))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--source-channels", type=int, default=8)
    parser.add_argument("--target-channels", type=int, default=4)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--classes", type=int, default=6)
    parser.add_argument("--target-label-fraction", type=float, default=0.1)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    common = {
        "rng": rng,
        "samples": args.samples,
        "classes": args.classes,
        "sample_rate": 1000,
    }
    save_split(
        output / "source_train.npz",
        count=480,
        channels=args.source_channels,
        domain_shift=0.0,
        label_fraction=1.0,
        **common,
    )
    save_split(
        output / "source_val.npz",
        count=120,
        channels=args.source_channels,
        domain_shift=0.0,
        label_fraction=1.0,
        **common,
    )
    save_split(
        output / "target_train.npz",
        count=180,
        channels=args.target_channels,
        domain_shift=1.2,
        label_fraction=args.target_label_fraction,
        **common,
    )
    save_split(
        output / "target_val.npz",
        count=120,
        channels=args.target_channels,
        domain_shift=1.2,
        label_fraction=1.0,
        **common,
    )
    save_split(
        output / "target_test.npz",
        count=120,
        channels=args.target_channels,
        domain_shift=1.2,
        label_fraction=1.0,
        **common,
    )
    print(f"wrote synthetic data to {output.resolve()}")


if __name__ == "__main__":
    main()
