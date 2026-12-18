"""Slide-sized figures from the Systems and Compute results."""

import argparse
import csv
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#172F3A"
COLORS = {"prefill": "#514C9C", "split": "#007C79", "unsplit": "#BB5125"}
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def overview(root):
    with (root / "systems.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
    fig.subplots_adjust(left=.17, right=.97, bottom=.18, top=.76, wspace=.21)
    fig.text(.04, .90, "GPU activity during prefill and decode", weight="bold", fontsize=22)
    fig.text(.04, .83, "Gemma 4 E2B   /   RTX 5090   /   BF16   /   8,192 prompt tokens")
    labels = ["Prefill"] + [f"B{r['batch']}   {r['mode']}" for r in rows[1:]]
    y = [0, 1.6, 2.6, 4.2, 5.2, 6.8, 7.8]
    for ax, metric in zip(axes, ["SMs Active", "Tensor Active", "DRAM Read Bandwidth"]):
        ax.set_title(metric, loc="left", weight="bold", fontsize=14)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E3EBED")
        for pos, row in zip(y, rows):
            value = float(row[metric + " %"])
            ax.barh(pos, value, height=.73, color=COLORS[row["mode"]])
            ax.text(value + 1.5, pos, f"{value:.1f}%", va="center", size=11)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.text(.04, .05, "Nsight Systems, 10 kHz. One eager prefill; 19 graph replays per decode case. "
             "SM activity is not percent of peak FLOP/s.", size=11)
    fig.savefig(root / "gpu_activity.png", dpi=160)
    plt.close(fig)


def timeline(root):
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    fig.subplots_adjust(left=.09, right=.96, bottom=.22, top=.75, hspace=.65)
    fig.text(.04, .90, "Where does the extra decode time go?", weight="bold", fontsize=22)
    fig.text(.04, .83, "Gemma 4 E2B   /   RTX 5090   /   Batch 1   /   10th decode graph replay   /   "
             "Shading marks the seven global attention layers")
    for ax, mode in zip(axes, ["unsplit", "split"]):
        database = (root / f"{mode}-b1/capture.sqlite").resolve()
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            graph, start, end = db.execute("""
                SELECT correlationId, MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE graphNodeId IS NOT NULL GROUP BY correlationId ORDER BY MIN(start)
                LIMIT 1 OFFSET 9
            """).fetchone()
            samples = db.execute("""
                SELECT timestamp, value FROM GPU_METRICS
                JOIN TARGET_INFO_GPU_METRICS USING (typeId, metricId)
                WHERE metricName LIKE 'SMs Active %' AND timestamp BETWEEN ? AND ?
                ORDER BY timestamp
            """, (start, end)).fetchall()
            kernels = db.execute("""
                SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE k.correlationId=? AND s.value='kernel_unified_attention' ORDER BY start
            """, (graph,)).fetchall()
        assert len(kernels) == 35
        for a, b in kernels[4::5]:
            ax.axvspan((a-start)/1e6, (b-start)/1e6, color="#DCD9F3", lw=0)
        ax.plot([(t-start)/1e6 for t, v in samples], [v for t, v in samples],
                color=COLORS[mode], lw=2, marker=".", markersize=6)
        ax.axvline((end-start)/1e6, color=INK, lw=1, ls="--")
        ax.set_title(f"{mode.capitalize()} KV   /   {(end-start)/1e6:.2f} ms",
                     loc="left", fontsize=14, weight="bold")
        ax.set_ylabel("SMs Active")
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", color="#E3EBED")
    axes[-1].set_xlim(left=0)
    axes[-1].set_xlabel("Time from first graph kernel (ms)")
    fig.text(.04, .04, "Points: device samples every 100 microseconds. Shading: global main kernels only. "
             "Short kernels can share a sample; dashed lines mark replay end.", size=11)
    fig.savefig(root / "decode_timeline.png", dpi=160)
    plt.close(fig)


def attention(root):
    # Unlike the Systems samples, each Compute counter value covers just
    # one kernel type. Exclude the separate reduction from this comparison.
    with (root / "compute.csv").open() as f:
        values = {(r["layer"], r["mode"], r["batch"]): float(r["SMs Active %"])
                  for r in csv.DictReader(f) if r["kernel"] == "main"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, bottom=.19, top=.73, wspace=.12)
    fig.text(.04, .9, "How many SMs stay active during decode attention?",
             weight="bold", fontsize=22)
    fig.text(.04, .83, "Gemma 4 E2B   /   RTX 5090   /   8,192 prompt tokens   /   "
             "Main attention kernels only")
    for ax, layer in zip(axes, ["global", "sliding"]):
        ax.set_title("Global attention" if layer == "global" else "Sliding attention (512 tokens)",
                     loc="left", weight="bold", fontsize=14)
        ax.set_ylim(0, 40)
        ax.set_yticks(range(0, 41, 10))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_xticks([0, 1, 2], ["Batch 1", "Batch 2", "Batch 4"])
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3EBED")
        for mode, shift in [("unsplit", -.19), ("split", .19)]:
            heights = [values[layer, mode, b] for b in ["1", "2", "4"]]
            bars = ax.bar([i + shift for i in range(3)], heights, width=.34,
                          color=COLORS[mode], label=mode.capitalize() + " KV")
            ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=11)
    axes[1].legend(frameon=False, loc="upper left")
    fig.text(.04, .05, "Nsight Compute. Active SM cycles / elapsed SM cycles across two steps "
             "and all layers of each type. Reduction kernels excluded.", size=11)
    fig.savefig(root / "attention_activity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path,
                        help="Directory containing systems.csv, compute.csv and both B1 captures")
    root = parser.parse_args().experiment_dir
    overview(root)
    timeline(root)
    attention(root)
