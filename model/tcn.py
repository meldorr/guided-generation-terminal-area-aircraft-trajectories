"""Unconditional TCN U-Net for trajectory-space epsilon prediction.

The 16,729,028-parameter architecture behind the paper. It operates directly on four-channel,
200-sample trajectories. Only the noised trajectory and diffusion timestep
enter the network; runway, flow and holding labels have no input path.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal diffusion-time embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(0, half, device=t.device).float()
        / max(half - 1, 1)
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return timestep_embedding(t, self.dim)


def _safe_group_norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class TemporalBlock1D(nn.Module):
    """Length-preserving non-causal Conv1d, GroupNorm, SiLU and dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              dilation=dilation, padding=padding)
        self.norm = _safe_group_norm(out_ch)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.silu(self.norm(self.conv(x))))


class UNetTCNResBlock(nn.Module):
    """Two temporal blocks with timestep bias and a residual projection."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 dilation: int, time_dim: int, dropout: float):
        super().__init__()
        self.tb1 = TemporalBlock1D(in_ch, out_ch, kernel_size, dilation, dropout)
        self.tb2 = TemporalBlock1D(out_ch, out_ch, kernel_size, dilation, dropout)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = (nn.Conv1d(in_ch, out_ch, 1)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.tb1(x)
        h = h + self.time_proj(F.silu(t_emb))[:, :, None]
        h = self.tb2(h)
        return h + self.skip(x)


class Downsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(channels, channels, 4,
                                         stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)


class UnconditionalTCN(nn.Module):
    """Four-level TCN U-Net with no label-conditioning path."""

    def __init__(
        self,
        in_channels: int = 4,
        t_len: int = 200,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4, 8),
        kernel_size: int = 3,
        dilations_per_level: tuple[int, ...] = (1, 2, 4),
        time_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        n_down = len(channel_mults) - 1
        if t_len % (2 ** n_down):
            raise ValueError(f"t_len={t_len} must be divisible by 2^{n_down}")
        self.in_channels = int(in_channels)
        self.t_len = int(t_len)

        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.stem = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        channels = [base_channels * mult for mult in channel_mults]
        self.enc_levels = nn.ModuleList()
        self.downs = nn.ModuleList()
        in_ch = base_channels
        for level, out_ch in enumerate(channels):
            blocks = []
            for dilation in dilations_per_level:
                blocks.append(UNetTCNResBlock(
                    in_ch, out_ch, kernel_size, dilation, time_dim, dropout
                ))
                in_ch = out_ch
            self.enc_levels.append(nn.ModuleList(blocks))
            if level != len(channels) - 1:
                self.downs.append(Downsample1D(out_ch))

        mid_ch = channels[-1]
        self.mid = nn.ModuleList([
            UNetTCNResBlock(mid_ch, mid_ch, kernel_size, dilation,
                            time_dim, dropout)
            for dilation in dilations_per_level
        ])

        self.ups = nn.ModuleList()
        self.dec_levels = nn.ModuleList()
        for level in reversed(range(len(channels) - 1)):
            up_ch, out_ch = channels[level + 1], channels[level]
            self.ups.append(Upsample1D(up_ch))
            blocks = []
            in_ch = up_ch + out_ch
            for dilation in dilations_per_level:
                blocks.append(UNetTCNResBlock(
                    in_ch, out_ch, kernel_size, dilation, time_dim, dropout
                ))
                in_ch = out_ch
            self.dec_levels.append(nn.ModuleList(blocks))

        self.head_norm = _safe_group_norm(base_channels)
        self.head = nn.Conv1d(base_channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (B, C, T), got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {x.shape[1]}")
        if t.shape != (x.shape[0],):
            raise ValueError(f"expected t of shape ({x.shape[0]},), got {tuple(t.shape)}")

        t_emb = self.time_mlp(self.time_emb(t))
        h = self.stem(x)
        skips = []
        for level, blocks in enumerate(self.enc_levels):
            for block in blocks:
                h = block(h, t_emb)
            skips.append(h)
            if level < len(self.downs):
                h = self.downs[level](h)

        for block in self.mid:
            h = block(h, t_emb)

        skips.pop()
        for up, blocks in zip(self.ups, self.dec_levels):
            h = up(h)
            skip = skips.pop()
            if h.shape[-1] != skip.shape[-1]:
                length = min(h.shape[-1], skip.shape[-1])
                h, skip = h[..., :length], skip[..., :length]
            h = torch.cat([h, skip], dim=1)
            for block in blocks:
                h = block(h, t_emb)

        return self.head(F.silu(self.head_norm(h)))

    def n_parameters(self, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )
