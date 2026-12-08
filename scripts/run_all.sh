#!/usr/bin/env bash
# Reproduces every run reported in the write-up. Run from the repo root.
# All runs: seed 1501 (config/base.yaml), one NVIDIA L4 GPU, ~0.3-0.6 h each.
# Results (val/test CER of the best-val checkpoint) are printed at the end of each run;
# `python collect_results.py` gathers them from the log and logs/.
set -u
G="trainer.accelerator=gpu"

# --- Table 1: architecture comparison (40 epochs) ---------------------------------
python -m emg2qwerty.train user=single_user model=tds_conv_ctc trainer.max_epochs=40 $G   # TDS baseline
python -m emg2qwerty.train user=single_user model=gru_ctc      trainer.max_epochs=40 $G   # BiGRU
python -m emg2qwerty.train user=single_user model=lstm_ctc     trainer.max_epochs=40 $G   # BiLSTM
python -m emg2qwerty.train user=single_user model=cnn_gru_ctc  trainer.max_epochs=40 $G   # CNN+BiGRU (best)

# --- Table 2: training-data efficiency (CNN+BiGRU) ---------------------------------
python scripts/make_data_fraction_configs.py 4 8 12        # writes config/user/single_user_n{4,8,12}.yaml
# Fixed epochs (40 for every subset); the 16-session run is the CNN+BiGRU run above.
for k in 4 8 12; do
  python -m emg2qwerty.train user=single_user_n$k model=cnn_gru_ctc trainer.max_epochs=40 $G
done
# Matched gradient steps: 4 sessions x 160 epochs = 8 x 80 = 16 x 40.
python -m emg2qwerty.train trainer.max_epochs=160 user=single_user_n4 model=cnn_gru_ctc $G
python -m emg2qwerty.train trainer.max_epochs=80  user=single_user_n8 model=cnn_gru_ctc $G

# --- Table 3: channel ablation (keep every k-th electrode per band) ------------------
python -m emg2qwerty.train chan_sub.step=2 +module.electrode_channels=8 module.in_features=264 \
    model=cnn_gru_ctc transforms=log_spectrogram_ablate trainer.max_epochs=40 $G   # 8 per band
python -m emg2qwerty.train chan_sub.step=4 +module.electrode_channels=4 module.in_features=132 \
    model=cnn_gru_ctc transforms=log_spectrogram_ablate trainer.max_epochs=40 $G   # 4 per band

# --- Table 4: sampling rate (32 ms window and 125 Hz frames kept) --------------------
python -m emg2qwerty.train decimate.factor=2 logspec.n_fft=32 logspec.hop_length=8 module.in_features=272 \
    model=cnn_gru_ctc transforms=log_spectrogram_ablate trainer.max_epochs=40 $G   # 1 kHz
python -m emg2qwerty.train decimate.factor=4 logspec.n_fft=16 logspec.hop_length=4 module.in_features=144 \
    model=cnn_gru_ctc transforms=log_spectrogram_ablate trainer.max_epochs=40 $G   # 500 Hz
