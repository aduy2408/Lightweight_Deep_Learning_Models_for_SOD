"""Deterministic input-level colour cues used by report ablations."""
from __future__ import annotations

import torch
from torch import nn


class RGBColorAugment(nn.Module):
    """Append HSV saturation and/or normalized CIE Lab-b to RGB."""

    def __init__(self, append_saturation: bool = False, append_labb: bool = False) -> None:
        super().__init__()
        if not (append_saturation or append_labb):
            raise ValueError("RGBColorAugment needs saturation and/or Lab-b enabled")
        self.append_saturation = append_saturation
        self.append_labb = append_labb

    @property
    def out_channels(self) -> int:
        return 3 + int(self.append_saturation) + int(self.append_labb)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"RGBColorAugment expects [B,3,H,W], got {tuple(image.shape)}")
        maximum = image.max(dim=1).values
        minimum = image.min(dim=1).values
        cues = [image]
        if self.append_saturation:
            saturation = torch.where(
                maximum > 0,
                (maximum - minimum) / maximum.clamp_min(torch.finfo(image.dtype).eps),
                torch.zeros_like(maximum),
            )
            cues.append(saturation.unsqueeze(1))
        if self.append_labb:
            linear = torch.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4))
            xyz = torch.einsum(
                "bchw,dc->bdhw",
                linear,
                image.new_tensor(
                    (
                        (0.4124564, 0.3575761, 0.1804375),
                        (0.2126729, 0.7151522, 0.0721750),
                        (0.0193339, 0.1191920, 0.9503041),
                    )
                ),
            )
            xyz = xyz / image.new_tensor((0.95047, 1.0, 1.08883)).view(1, 3, 1, 1)
            delta = 6 / 29
            fxyz = torch.where(xyz > delta**3, xyz.clamp_min(0).pow(1 / 3), xyz / (3 * delta**2) + 4 / 29)
            lab_b = 200 * (fxyz[:, 1] - fxyz[:, 2])
            cues.append(((lab_b + 128.0) / 255.0).clamp(0.0, 1.0).unsqueeze(1))
        return torch.cat(cues, dim=1)


__all__ = ("RGBColorAugment",)
