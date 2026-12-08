#!/usr/bin/env python3
"""Reproduces Figure 1 of the write-up (ablation.pdf): test CER of CNN+BiGRU versus the
number of training sessions, with a fixed 40-epoch budget and with matched gradient steps.

The values are the test CER (%) of the best-validation checkpoint of each run, as printed at the
end of training and collected by `python collect_results.py` (Table 2 of the write-up).

Usage (from the repo root):  python scripts/plot_figures.py [output.pdf]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed 40 epochs: runs user=single_user_n{4,8,12} and user=single_user (16 sessions).
FIXED_SESSIONS = [4, 8, 12, 16]
FIXED_TEST_CER = [100.00, 98.79, 26.35, 20.94]
# Matched steps: n4 at 160 epochs, n8 at 80 epochs; 16 sessions is the same 40-epoch run.
MATCHED_SESSIONS = [4, 8, 16]
MATCHED_TEST_CER = [26.95, 20.94, 20.94]

out = sys.argv[1] if len(sys.argv) > 1 else "ablation.pdf"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.8, 2.6))
ax.plot(FIXED_SESSIONS, FIXED_TEST_CER, "o-", color="#8C8C8C", label="Fixed 40 epochs")
ax.plot(MATCHED_SESSIONS, MATCHED_TEST_CER, "s-", color="#DD8452", label="Matched gradient steps")
for x, y in zip(FIXED_SESSIONS, FIXED_TEST_CER):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color="#666")
for x, y in zip(MATCHED_SESSIONS[:2], MATCHED_TEST_CER[:2]):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(5, -11), fontsize=7,
                color="#DD8452")
ax.set_xticks(FIXED_SESSIONS)
ax.set_xlabel("Training sessions")
ax.set_ylabel("Test CER (%)")
ax.set_ylim(0, 110)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.58))
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
