"""Fit and plot ITL for the Gemma E2B / RTX 5090 reference decode grid."""

import argparse
import csv
import json
from pathlib import Path
from statistics import linear_regression, mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def fit(concurrency, cases):
    # Give each prompt length one vote, using the same request-level median
    # as run_decode_model.py. Rescaling to 1,024 tokens just changes the units.
    x = [case["context_tokens"] / 1024 for case in cases]
    y = [case["median_mean_itl_ms"] for case in cases]
    slope, intercept = linear_regression(x, y)
    fitted = [intercept + slope * length for length in x]
    errors = [pred - obs for pred, obs in zip(fitted, y)]
    percent = [100 * err / obs for err, obs in zip(errors, y)]
    summary = {
        "concurrency": concurrency,
        "intercept_ms": intercept,
        "slope_ms_per_1024_tokens": slope,
        "r_squared": 1 - sum(e**2 for e in errors) / sum((v - mean(y))**2 for v in y),
        "mae_ms": mean(map(abs, errors)),
        "mape_pct": mean(map(abs, percent)),
        "max_absolute_error_pct": max(map(abs, percent)),
    }

    points = []
    for i, length in enumerate(x):
        # Refit without each interior length in turn. Omit the endpoints
        # because predicting them would test extrapolation, not interpolation.
        held_out = held_out_pct = None
        if 0 < i < len(x) - 1:
            m, b = linear_regression(x[:i] + x[i + 1:], y[:i] + y[i + 1:])
            held_out = b + m * length
            held_out_pct = 100 * (held_out - y[i]) / y[i]
        points.append({
            "concurrency": concurrency, "context_tokens": cases[i]["context_tokens"],
            "measured_ms": y[i], "fitted_ms": fitted[i], "error_pct": percent[i],
            "held_out_ms": held_out, "held_out_error_pct": held_out_pct,
        })
    return summary, points


def plot(fits, output_dir):
    ink, dot, line = "#183541", "#007F76", "#634FA3"
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    fig.subplots_adjust(left=.075, right=.965, top=.79, bottom=.16, wspace=.26, hspace=.47)
    fig.text(.045, .925, "Decode ITL vs. initial prompt length", color=ink, weight="bold", size=23)
    fig.text(.045, .87, "Gemma 4 E2B   /   RTX 5090   /   BF16   /   Shared prefix   /   "
             "200 output tokens per request", color=ink, size=13)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=11, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7E9")

    # Use the same linear axes on all five panels so slopes are comparable.
    for ax, (stats, rows) in zip(axes.flat, fits):
        x = [r["context_tokens"] / 1024 for r in rows]
        ax.set_title(f"Concurrency {stats['concurrency']}", loc="left", size=14,
                     weight="bold", color=ink, pad=12)
        ax.set_title(f"R$^2$ = {stats['r_squared']:.3f}    MAPE {stats['mape_pct']:.2f}%",
                     loc="right", size=11, color=ink, pad=12)
        ax.scatter(x, [r["measured_ms"] for r in rows], label="Measured", color=dot,
                   s=85, edgecolor="white", linewidth=1.3, zorder=3)
        ax.plot(x, [r["fitted_ms"] for r in rows], label="Linear fit", color=line, lw=2.3)
        ax.set(xticks=x, xlim=(-1, 66), ylim=(3.7, 9.55), yticks=range(4, 10))
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean ITL (ms)", color=ink, size=12, labelpad=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.965, .95), ncol=2, frameon=False, fontsize=13)

    # A high R-squared can hide a consistent bend. Show which side of the
    # measured points the fitted lines fall on at each length.
    ax = axes[1, 2]
    ax.set_title("Mean signed fit error", loc="left", color=ink, size=14, weight="bold", pad=12)
    bias = [mean(rows[i]["error_pct"] for _, rows in fits) for i in range(len(x))]
    bars = ax.bar(range(len(x)), bias, color=["#B54B28" if e > 0 else "#2875A0" for e in bias],
                  width=.58)
    ax.bar_label(bars, fmt="%+.2f%%", padding=4, color=ink, size=11)
    ax.axhline(0, lw=1, color=ink)
    ax.set_xticks(range(len(x)), [f"{v:g}" for v in x])
    ax.set(ylim=(-6, 8), yticks=[-4, 0, 4, 8])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.text(.52, .08, "Initial prompt length (units of 1,024 tokens)", ha="center", color=ink, size=13)
    fig.text(.52, .032, "Points: median of request-mean ITLs.   Error: (fit - measured) / measured, "
             "averaged across the five concurrency levels.", ha="center", size=11, color=ink)
    fig.savefig(output_dir / "itl_linear_fit.png", dpi=160)
    plt.close(fig)


def plot_overlay(fits, output_dir, *, fitted=False):
    """Keep the measured points fixed; either join them or show the fitted lines."""
    ink = "#183541"
    # C=2 and C=4 nearly coincide. A dashed stroke and an open marker keep
    # both series visible without shifting observations off their true values.
    styles = {
        1: ("#34495E", "o", "-", 8),
        2: ("#1674B3", "o", "-", 13),
        4: ("#C65019", "s", (0, (4, 3)), 6),
        8: ("#7744A5", "D", "-", 7),
        16: ("#007B65", "^", "-", 9),
    }
    fig, ax = plt.subplots(figsize=(14, 7.875))
    fig.subplots_adjust(left=.095, right=.795, bottom=.19, top=.79)
    title = "Linear fits for decode ITL" if fitted else "Decode ITL by concurrency"
    fig.text(.055, .9, title, color=ink, weight="bold", size=24)
    fig.text(.055, .84, "Gemma 4 E2B   /   RTX 5090   /   BF16   /   Shared prefix   /   "
             "200 output tokens per request", color=ink, size=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=12, colors=ink)
    ax.grid(color="#E1E8EA", lw=.9)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, 65), ylim=(3.7, 10), yticks=range(4, 11))
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    ax.set_xlabel("Initial prompt length (units of 1,024 tokens)", color=ink, size=14, labelpad=12)
    ax.set_ylabel("Inter-token latency (ms)", color=ink, size=14, labelpad=12)

    labels = []
    for stats, rows in fits:
        c = stats["concurrency"]
        color, marker, stroke, size = styles[c]
        x = [r["context_tokens"] / 1024 for r in rows]
        measured = [r["measured_ms"] for r in rows]
        y = [r["fitted_ms"] for r in rows] if fitted else measured
        ax.plot(x, y, lw=2.5, color=color, linestyle=stroke)
        ax.plot(x, measured, linestyle="none", marker=marker, markersize=size,
                markerfacecolor="none" if c == 2 else color, markeredgecolor=color,
                markeredgewidth=1.8 if c == 2 else .8, zorder=3)
        detail = f"R$^2$ {stats['r_squared']:.3f}" if fitted else f"{measured[-1]:.2f} ms"
        labels.append((y[-1], c, color, detail))

    # Stagger only the end labels, not the data. The leader lines make clear
    # which series is which even when their final ITLs are nearly identical.
    previous = 0
    for end, c, color, detail in sorted(labels):
        label_y = max(end - .15, previous + .44)
        ax.plot([64.6, 67.5, 68.5], [end, label_y, label_y], color=color, lw=1.2, clip_on=False)
        ax.text(69, label_y, f"C = {c}", va="center", weight="bold", color=color, size=13)
        ax.text(74.5, label_y, detail, va="center", color=ink, size=12)
        previous = label_y

    lines = "Lines: linear fits." if fitted else "Lines connect measurements."
    fig.text(.055, .045, "Points: median of per-request mean ITLs.   " + lines +
             "   C = offered concurrency, not measured GPU batch size.", size=12, color=ink)
    name = "itl_fits_overlay.png" if fitted else "itl_by_concurrency.png"
    fig.savefig(output_dir / name, dpi=160)
    plt.close(fig)


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Full decode sweep JSON or saved calibration")
    parser.add_argument("--output-dir", type=Path, help="Write plots and CSVs here (default: beside JSON)")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())

    # The slide layouts, axes and labels below describe the original sweep.
    # Reject a partial or smoke run rather than presenting it as this experiment.
    expected = [(c, n) for c in (1, 2, 4, 8, 16) for n in (1024, 8192, 32768, 65536)]
    actual = sorted((c["concurrency"], c["context_tokens"]) for c in data["cases"])
    if not data["complete"] or data["output_tokens"] != 200 or actual != expected:
        parser.error("Expected a complete default decode sweep (200 outputs, 4 contexts, 5 concurrencies)")

    cases = sorted(data["cases"], key=lambda c: c["context_tokens"])
    fits = []
    for concurrency in sorted({c["concurrency"] for c in cases}):
        fits.append(fit(concurrency, [c for c in cases if c["concurrency"] == concurrency]))

    output_dir = args.output_dir or args.results.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "itl_linear_fit.csv", [stats for stats, _ in fits])
    save_csv(output_dir / "itl_fit_errors.csv", [r for _, rows in fits for r in rows])
    plot(fits, output_dir)
    plot_overlay(fits, output_dir)
    plot_overlay(fits, output_dir, fitted=True)


if __name__ == "__main__":
    main()
