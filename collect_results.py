#!/usr/bin/env python3
"""Collect val/CER and test/CER for every training run, for the report tables.

Run from the repo root on the VM (~/emg2qwerty), after training:

    python collect_results.py                      # reads overnight.log and logs/
    python collect_results.py --log overnight.log  # only the stdout log
    python collect_results.py --plot curves.pdf    # also plot train/val CER curves
    python collect_results.py --plot curves.pdf --match 'model='  # only some runs

Two sources, both optional:
  1. The stdout log (overnight.log). emg2qwerty/train.py ends every run with a
     pprint of {'val_metrics': [...], 'test_metrics': [...], 'best_checkpoint': ...}.
  2. The run folders under logs/. Each has hydra_configs/overrides.yaml (which
     tells you which model / ablation it was) and Lightning's TensorBoard or CSV
     logs (per-epoch train/CER and val/CER, plus wall-clock time).

All CER values are already in percent (emg2qwerty/metrics.py multiplies by 100).
Needs only the Python standard library, plus tensorboardX or tensorboard to read
event files and matplotlib for --plot.
"""
import argparse
import csv
import glob
import os
import re
import struct
from collections import defaultdict

NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


def run_dir_of(ckpt_path):
    # .../logs/<date>/<time>[/jobN_...]/checkpoints/epoch=..ckpt -> run dir
    d = os.path.dirname(ckpt_path)
    return os.path.dirname(d) if os.path.basename(d) == "checkpoints" else d


def overrides(run_dir):
    p = os.path.join(run_dir, "hydra_configs", "overrides.yaml")
    if not os.path.exists(p):
        return None
    items = [l.strip()[2:].strip() for l in open(p) if l.strip().startswith("- ")]
    items = [i for i in items if not i.startswith("trainer.accelerator")]
    return " ".join(items) or "(defaults: TDS baseline)"


def parse_stdout_log(path):
    text = open(path, errors="replace").read()
    rows, start = [], 0
    for m in re.finditer(r"'best_checkpoint':\s*'([^']*)'", text):
        seg = text[start:m.start()]
        start = m.end()
        val = re.findall(r"'val/CER':\s*" + NUM, seg)
        test = re.findall(r"'test/CER':\s*" + NUM, seg)
        rd = run_dir_of(m.group(1))
        rows.append({
            "run_dir": rd,
            "label": overrides(rd) or rd,
            "val_cer": float(val[-1]) if val else None,
            "test_cer": float(test[-1]) if test else None,
        })
    # Runs that crashed print a traceback and no results block.
    n_crash = len(re.findall(r"^Traceback \(most recent call last\)", text, re.M))
    return rows, n_crash


# ---------- per-epoch curves from TensorBoard / CSV logs ----------

def _event_cls():
    try:
        from tensorboardX.proto.event_pb2 import Event
        return Event
    except ImportError:
        pass
    try:
        from tensorboard.compat.proto.event_pb2 import Event
        return Event
    except ImportError:
        return None


def read_events(path, Event):
    """Minimal TFRecord reader: yields (tag, step, value, wall_time)."""
    with open(path, "rb") as f:
        while True:
            header = f.read(12)
            if len(header) < 12:
                return
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            f.read(4)
            ev = Event()
            ev.ParseFromString(data)
            for v in ev.summary.value:
                val = v.simple_value if v.HasField("simple_value") else None
                if val is None and v.HasField("tensor") and v.tensor.float_val:
                    val = v.tensor.float_val[0]
                if val is not None:
                    yield v.tag, ev.step, float(val), ev.wall_time


def curves(run_dir, Event):
    """Returns {tag: [(step, value), ...]}, wall-clock hours."""
    series, times = defaultdict(list), []
    if Event is not None:
        for p in glob.glob(os.path.join(run_dir, "**", "events.out.tfevents*"), recursive=True):
            for tag, step, val, wt in read_events(p, Event):
                series[tag].append((step, val))
                times.append(wt)
    for p in glob.glob(os.path.join(run_dir, "**", "metrics.csv"), recursive=True):
        for r in csv.DictReader(open(p)):
            for tag, val in r.items():
                if "/" in tag and val not in ("", None):
                    series[tag].append((int(r.get("step") or 0), float(val)))
    hours = (max(times) - min(times)) / 3600 if len(times) > 1 else None
    return series, hours


def summarize_run(run_dir, Event):
    s, hours = curves(run_dir, Event)
    out = {"hours": hours}
    tr = sorted(s.get("train/CER", []))
    va = sorted(s.get("val/CER", []))
    te = s.get("test/CER", [])
    out["final_train_cer"] = tr[-1][1] if tr else None
    out["best_val_cer_curve"] = min(v for _, v in va) if va else None
    out["test_cer_curve"] = te[-1][1] if te else None
    out["epochs_logged"] = len(tr)
    return out, s


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="overnight.log")
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--plot", default=None, help="write train/val CER curves to this file")
    ap.add_argument("--match", default=None,
                    help="regex on the run label; only plot matching runs, e.g. 'model='")
    a = ap.parse_args()

    rows, n_crash = ([], 0)
    if os.path.exists(a.log):
        rows, n_crash = parse_stdout_log(a.log)
        print(f"{a.log}: {len(rows)} finished runs, {n_crash} tracebacks")
    else:
        print(f"{a.log} not found, using {a.logs_dir}/ only")

    known = {r["run_dir"] for r in rows}
    for ov in glob.glob(os.path.join(a.logs_dir, "**", "hydra_configs", "overrides.yaml"), recursive=True):
        rd = os.path.dirname(os.path.dirname(ov))
        if os.path.abspath(rd) not in {os.path.abspath(k) for k in known}:
            rows.append({"run_dir": rd, "label": overrides(rd), "val_cer": None, "test_cer": None})

    Event = _event_cls()
    if Event is None:
        print("(tensorboardX/tensorboard not installed: skipping event files)")
    all_series = {}
    for r in rows:
        extra, s = summarize_run(r["run_dir"], Event) if os.path.isdir(r["run_dir"]) else ({}, {})
        r.update(extra)
        all_series[r["label"]] = s

    print()
    hdr = f"{'run (hydra overrides)':58s} {'val':>7s} {'test':>7s} {'train*':>7s} {'ep':>4s} {'hrs':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        val = r["val_cer"] if r["val_cer"] is not None else r.get("best_val_cer_curve")
        test = r["test_cer"] if r["test_cer"] is not None else r.get("test_cer_curve")
        print(f"{r['label'][:58]:58s} {fmt(val):>7s} {fmt(test):>7s} "
              f"{fmt(r.get('final_train_cer')):>7s} {r.get('epochs_logged') or '-':>4} "
              f"{fmt(r.get('hours'), 1):>5s}")
    print("\nval/test = CER (%) of the best-val checkpoint; train* = train CER (%) at the last "
          "epoch,\nmeasured with augmentation on, so it overstates true train error a little. "
          "Runs with '-'\nfor test did not finish.")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        series = {k: v for k, v in all_series.items() if not a.match or re.search(a.match, k)}
        for i, (label, s) in enumerate(series.items()):
            color = f"C{i % 10}"
            for tag, ls in (("train/CER", "--"), ("val/CER", "-")):
                pts = sorted(s.get(tag, []))
                if pts:
                    ax.plot(range(1, len(pts) + 1), [v for _, v in pts], ls, color=color,
                            label=f"{label} ({tag.split('/')[0]})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("CER (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(a.plot)
        print(f"wrote {a.plot}")


if __name__ == "__main__":
    main()
