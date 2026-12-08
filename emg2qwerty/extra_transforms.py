"""Extra transforms for the channel-ablation and sampling-rate experiments."""
from dataclasses import dataclass

import torch
import torchaudio


@dataclass
class SubsampleChannels:
    """Keep every `step`-th electrode. Input (T, bands, C, freq) -> (T, bands, C//step, freq).
    The 16 electrodes form a ring, so a stride keeps roughly uniform coverage
    (step=1 -> 16 ch, 2 -> 8, 4 -> 4, 8 -> 2)."""
    step: int = 1

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :: self.step]


@dataclass
class Decimate:
    """Anti-aliased resampling of raw EMG from `orig_hz` to orig_hz // factor.
    Input (T, bands, C) -> (T // factor, bands, C). Apply BEFORE LogSpectrogram."""
    factor: int = 1
    orig_hz: int = 2000

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.factor == 1:
            return x
        y = torchaudio.functional.resample(
            x.movedim(0, -1).contiguous(), self.orig_hz, self.orig_hz // self.factor
        )
        return y.movedim(-1, 0)
