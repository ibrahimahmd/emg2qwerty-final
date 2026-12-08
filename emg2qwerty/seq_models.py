"""Recurrent / CNN+RNN CTC models for emg2qwerty.

Drop this file into emg2qwerty/. It keeps the baseline's front-end
(SpectrogramNorm + rotation-invariant MLP) and swaps ONLY the temporal encoder,
so differences in CER are attributable to the encoder.
"""
from collections.abc import Sequence
from typing import Any, ClassVar

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm
from torchmetrics import MetricCollection


class SeqEncoder(nn.Module):
    """(T, N, C) -> (T, N, out_dim). No temporal downsampling."""

    RNNS: ClassVar[dict] = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}

    def __init__(self, arch: str, in_dim: int, hidden_size: int, num_layers: int,
                 bidirectional: bool, dropout: float, conv_kernel: int = 9) -> None:
        super().__init__()
        use_cnn = arch.startswith("cnn_")
        rnn_name = arch.split("_")[-1]
        assert rnn_name in self.RNNS, f"unknown arch {arch}"

        self.conv = None
        if use_cnn:  # depthwise-separable temporal conv with 'same' padding + residual
            self.conv = nn.Sequential(
                nn.Conv1d(in_dim, in_dim, conv_kernel, padding=conv_kernel // 2, groups=in_dim),
                nn.Conv1d(in_dim, in_dim, 1),
                nn.GELU(),
            )
            self.conv_norm = nn.LayerNorm(in_dim)

        self.rnn = self.RNNS[rnn_name](
            in_dim, hidden_size, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.drop = nn.Dropout(dropout)
        self.out_dim = hidden_size * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            y = self.conv(x.permute(1, 2, 0)).permute(2, 0, 1)  # TNC -> NCT -> TNC
            x = self.conv_norm(x + y)
        x = x.contiguous()
        T = x.shape[0]
        if self.training or T <= 1000:
            y, _ = self.rnn(x)
        else:
            # Whole-session test input is too long for cuDNN: run in overlapping chunks
            S, ctx = 500, 125
            outs = []
            for start in range(0, T, S):
                lo, hi = max(0, start - ctx), min(T, start + S + ctx)
                yc, _ = self.rnn(x[lo:hi].contiguous())
                n = min(S, T - start)
                outs.append(yc[start - lo : start - lo + n])
            y = torch.cat(outs, dim=0)
        return self.drop(y)


class SeqCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2

    def __init__(
        self,
        in_features: int,           # freq_bins * electrode_channels
        mlp_features: Sequence[int],
        arch: str,                  # rnn | gru | lstm | cnn_gru | cnn_lstm
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float,
        left_crop: int,             # frames dropped from emissions; 124 matches TDS baseline alignment
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        electrode_channels: int = 16,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.left_crop = left_crop

        feat = self.NUM_BANDS * mlp_features[-1]
        enc = SeqEncoder(arch, feat, hidden_size, num_layers, bidirectional, dropout)
        self.model = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * electrode_channels),
            MultiBandRotationInvariantMLP(in_features=in_features,
                                          mlp_features=mlp_features,
                                          num_bands=self.NUM_BANDS),
            nn.Flatten(start_dim=2),
            enc,
            nn.Linear(enc.out_dim, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {f"{p}_metrics": metrics.clone(prefix=f"{p}/") for p in ["train", "val", "test"]}
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Drop the first `left_crop` frames (they only serve as RNN warm-up context),
        # mirroring how the valid-conv TDS encoder consumes its receptive field.
        return self.model(inputs)[self.left_crop:]

    def _step(self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs):
        inputs, targets = batch["inputs"], batch["targets"]
        input_lengths, target_lengths = batch["input_lengths"], batch["target_lengths"]
        N = len(input_lengths)

        emissions = self.forward(inputs)
        emission_lengths = input_lengths - (inputs.shape[0] - emissions.shape[0])

        loss = self.ctc_loss(
            log_probs=emissions, targets=targets.transpose(0, 1),
            input_lengths=emission_lengths, target_lengths=target_lengths,
        )
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *a, **k): return self._step("train", *a, **k)
    def validation_step(self, *a, **k): return self._step("val", *a, **k)
    def test_step(self, *a, **k): return self._step("test", *a, **k)
    def on_train_epoch_end(self): self._epoch_end("train")
    def on_validation_epoch_end(self): self._epoch_end("val")
    def on_test_epoch_end(self): self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )
