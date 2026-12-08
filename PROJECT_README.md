# ECE C147/C247 final project: keystroke decoding from sEMG (Ibrahim Ahmed)

Code for the write-up "Recurrent and Convolutional Decoders for Keystroke Prediction from sEMG".
It is the course fork of emg2qwerty (github.com/Calvin-Pang/emg2qwerty) plus these additions:

| File | What it adds |
|---|---|
| `emg2qwerty/seq_models.py` | `SeqCTCModule`: shared front-end + RNN / GRU / LSTM / CNN+GRU encoder, CTC loss |
| `config/model/{rnn,gru,lstm,cnn_gru}_ctc.yaml` | Model configs (3 layers, 256 hidden per direction, bidirectional, dropout 0.2) |
| `emg2qwerty/extra_transforms.py` | `SubsampleChannels` (channel ablation) and `Decimate` (sampling-rate ablation) |
| `config/transforms/log_spectrogram_ablate.yaml` | Transform pipeline with decimation and channel subsampling |
| `scripts/make_data_fraction_configs.py` | Writes `config/user/single_user_n{K}.yaml` with the first K training sessions |
| `scripts/run_all.sh` | Every run reported in the write-up, in table order |
| `scripts/plot_figures.py` | Makes Figure 1 (`ablation.pdf`) from the Table 2 results; needs `pip install matplotlib` |
| `collect_results.py` (repo root) | Collects val/test CER, train CER and run time from logs |
| `count_params.py` (repo root) | Parameter count of each model config |

## Reproduce

1. Install as in `Colab_setup.ipynb` (`pip install -r requirements.txt && pip install -e .`) and put the
   subject 89335547 data in `data/`.
2. `bash scripts/run_all.sh 2>&1 | tee run.log`
3. `python collect_results.py --log run.log`

The raw training output of the reported runs is in the `*.log` files in the repo root (e.g. `extra.log`).

Seed 1501, train/val/test split from `config/user/single_user.yaml`. Models are selected on
validation CER; test CER is reported for the best-validation checkpoint.

## Results (CER %, val / test)

| Run | Val | Test |
|---|---|---|
| TDS baseline (5.29M) | 22.82 | 24.85 |
| BiGRU (4.40M) | 22.73 | 22.13 |
| BiLSTM (5.71M) | 29.88 | 29.05 |
| CNN+BiGRU (5.00M) | 22.44 | 20.94 |
| CNN+BiGRU, 4 / 8 / 12 sessions, 40 epochs | 100.00 / 98.76 / 30.13 | 100.00 / 98.79 / 26.35 |
| CNN+BiGRU, 4 sessions 160 ep / 8 sessions 80 ep | 28.67 / 23.64 | 26.95 / 20.94 |
| CNN+BiGRU, 8 / 4 electrodes per band | 25.52 / 32.19 | 24.14 / 31.01 |
| CNN+BiGRU, 1 kHz / 500 Hz | 23.13 / 27.05 | 20.99 / 25.52 |
