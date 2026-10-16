"""Matplotlib figures for the benchmark report (headless-safe)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"random": "#4C72B0", "subcategory": "#DD8452"}
NAMES = {"random": "Random split", "subcategory": "Unseen sub-category"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def benchmark_bars(table, path: Path):
    """table: DataFrame with columns config, scheme, macro_f1, ci_lo, ci_hi."""
    configs = list(dict.fromkeys(table["config"]))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(configs) + 1.5))
    height = 0.38
    for i, scheme in enumerate(("random", "subcategory")):
        sub = table[table["scheme"] == scheme].set_index("config").loc[configs]
        pos = np.arange(len(configs)) + (i - 0.5) * height
        err = np.vstack([sub["macro_f1"] - sub["ci_lo"], sub["ci_hi"] - sub["macro_f1"]])
        ax.barh(
            pos,
            sub["macro_f1"],
            height,
            xerr=err,
            color=COLORS[scheme],
            label=NAMES[scheme],
            capsize=2,
        )
    ax.set_yticks(np.arange(len(configs)), configs)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (out-of-fold, 95% cluster-bootstrap CI)")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right")
    ax.set_title("Model benchmark under two evaluation protocols")
    _save(fig, path)


def per_class_bars(df, path: Path):
    """df: columns label, support, recall_random, recall_subcategory."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(df))
    for i, scheme in enumerate(("random", "subcategory")):
        ax.bar(
            x + (i - 0.5) * 0.4,
            df[f"recall_{scheme}"],
            0.4,
            color=COLORS[scheme],
            label=NAMES[scheme],
        )
    ax.set_xticks(
        x,
        [f"{r.label}\n(n={r.support})" for r in df.itertuples()],
        rotation=70,
        ha="right",
        fontsize=7,
    )
    ax.set_ylabel("Per-class recall")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("Per-class recall of the primary model")
    _save(fig, path)


def risk_coverage_plot(curves: dict, path: Path):
    """curves: scheme -> (coverage, accuracy)."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for scheme, (cov, acc) in curves.items():
        ax.plot(cov, acc, color=COLORS[scheme], label=NAMES[scheme])
    for target in (0.95, 0.98):
        ax.axhline(target, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Coverage (fraction auto-labelled, most confident first)")
    ax.set_ylabel("Accuracy on auto-labelled items")
    ax.set_ylim(0.4, 1.01)
    ax.legend(loc="lower left")
    ax.set_title("Selective prediction")
    _save(fig, path)


def reliability_plot(bins: dict, path: Path):
    """bins: scheme -> array of (mean confidence, accuracy, count)."""
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.8, label="Perfect calibration")
    for scheme, rows in bins.items():
        ax.plot(rows[:, 0], rows[:, 1], "o-", color=COLORS[scheme], label=NAMES[scheme])
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.legend(loc="upper left")
    ax.set_title("Reliability diagram")
    _save(fig, path)


def noise_plot(summary, path: Path):
    """summary: DataFrame indexed by noise_rate with auroc_mean/std, precision_at_k_mean/std, chance."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rates = summary.index.to_numpy() * 100
    axes[0].errorbar(rates, summary["auroc_mean"], summary["auroc_std"], fmt="o-", capsize=3)
    axes[0].axhline(0.5, color="grey", ls="--", lw=0.8)
    axes[0].set(
        xlabel="Injected label noise (%)",
        ylabel="AUROC of 1 - p(assigned label)",
        ylim=(0.4, 1.0),
        title="Ranking injected errors",
    )
    axes[1].errorbar(
        rates,
        summary["precision_at_k_mean"],
        summary["precision_at_k_std"],
        fmt="o-",
        capsize=3,
        label="Model ranking",
    )
    axes[1].plot(rates, summary["chance_precision"], "--", color="grey", label="Random ranking")
    axes[1].set(
        xlabel="Injected label noise (%)",
        ylabel="Precision@k (k = # flipped)",
        ylim=(0, 1.0),
        title="Review-queue precision",
    )
    axes[1].legend()
    _save(fig, path)


def confusion_plot(cm, labels, path: Path, title: str):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted group")
    ax.set_ylabel("Assigned group")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised fraction")
    _save(fig, path)
