#!/usr/bin/env python3
"""Print the parameter count of every model config, for the Params column.

Run from the repo root on the VM (~/emg2qwerty), CPU is fine, no data needed:
    python count_params.py
    python count_params.py tds_conv_ctc gru_ctc      # only some configs
"""
import os
import sys

sys.path.insert(0, os.getcwd())  # so it works even without `pip install -e .`

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

models = sys.argv[1:] or ["tds_conv_ctc", "gru_ctc", "lstm_ctc", "cnn_gru_ctc"]
with initialize_config_dir(config_dir=os.path.abspath("config"), version_base=None):
    for m in models:
        cfg = compose(config_name="base", overrides=[f"model={m}"])
        module = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                             decoder=cfg.decoder, _recursive_=False)
        n = sum(p.numel() for p in module.parameters())
        print(f"{m:16s} {n:>12,d}  ({n / 1e6:.2f}M)")
