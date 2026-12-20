from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/followup"
OUT = ROOT / "paper/figures"
TABLES = ROOT / "paper/tables"
QUALITY = RUN / "quality/dev"
SCHED = RUN / "scheduler/pilot/T0.5"
BLUE, ORANGE, PURPLE, GRAY = "#2675ad", "#d87924", "#8458a5", "#777777"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelsize": 8, "legend.fontsize": 7,
                     "lines.markersize": 4, "figure.dpi": 150})

def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

def records(directory):
    return pd.DataFrame(json.loads(line) for path in sorted(directory.glob("gen_shard_*.jsonl"))
                        for line in path.read_text().splitlines() if line.strip())

def interval(values):
    values = np.asarray(values)
    samples = values[np.random.default_rng(0).integers(len(values), size=(2000, len(values)))]
    return np.quantile(samples.mean(axis=1), [.025, .975])

def error(ax, x, y, lo, hi, **kwargs):
    ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt="o", capsize=2, **kwargs)
