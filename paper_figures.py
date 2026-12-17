"""
Paper figures built from the result CSVs (no training or simulation).

  Fig. 4  results/baseline_comparison_grid.pdf   SOC vs. DRQN (optionally adaptive therapy)
  Fig. 7  results/spatial_expansion_grid.pdf     spatial stages 1-4 vs. intact DRQN

Inputs:
  results/<X>_frozen_metrics_summary.csv          (evaluate.py --frozen)
  results/<X>_clinical_baselines_summary.csv      (baselines.py)
  results/spatial_expansion/<X>_stage_N_eval.csv  (spatial_expansion.py)

Usage:
  python paper_figures.py                   # both figures
  python paper_figures.py --with-adaptive   # also show adaptive therapy in Fig. 4
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = "results"
CANCERS = [("Glioblastoma", "Glioblastoma"), ("Renal_Cell_Carcinoma", "Renal cell carcinoma")]
SCENARIOS = [
    ("Low Growth (Late-Stage)", "Low"),
    ("Medium Growth (Typical)", "Med"),
    ("High Growth (Early-Stage)", "High"),
    ("Resistance (Dead-End)", "Res"),
    ("Toxicity (Slippery Road)", "Tox"),
]
# MHR is not defined when the tumor does not respond (the paper's tables show "--").
MHR_SCENARIOS = [s for s in SCENARIOS if s[1] != "Res"]

DRQN_COLOR = "#f0963a"
SOC_COLOR = "#3d85c6"
ADAPTIVE_COLOR = "#8c8c8c"
STAGE_COLORS = ["#c6dbef", "#9ecae1", "#4a90c8", "#1f5a99"]


def _style():
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _by_scenario(df, column):
    values = df.set_index("Scenario")[column]
    missing = [s for s, _ in SCENARIOS if s not in values.index]
    if missing:
        raise ValueError(f"Missing scenarios in results: {missing}")
    return values


def load_drqn(cancer):
    return pd.read_csv(os.path.join(RESULTS, f"{cancer}_frozen_metrics_summary.csv"))


def load_baseline(cancer, baseline):
    df = pd.read_csv(os.path.join(RESULTS, f"{cancer}_clinical_baselines_summary.csv"))
    return df[df["Baseline Type"] == baseline]


def load_stage(cancer, stage):
    return pd.read_csv(os.path.join(RESULTS, "spatial_expansion", f"{cancer}_stage_{stage}_eval.csv"))


def grouped_bars(ax, series, scenarios, column):
    """series: list of (label, dataframe, color). One group of bars per scenario."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(scenarios))
    for i, (label, df, color) in enumerate(series):
        values = _by_scenario(df, column)
        heights = [values[s] for s, _ in scenarios]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, heights, width * 0.92, color=color, label=label, zorder=3)
        # A zero-height bar is invisible; label it so it is not read as missing.
        for p, h in zip(pos, heights):
            if h < 0.5:
                ax.text(p, 1.5, "0", ha="center", va="bottom", fontsize=10, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([short for _, short in scenarios])
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", linestyle="--", color="#bbbbbb", zorder=0)


def grid_figure(series_for_cancer, out_path, ncol_legend):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0), sharey=True)
    for row, (cancer, title) in enumerate(CANCERS):
        series = series_for_cancer(cancer)
        grouped_bars(axes[row, 0], series, SCENARIOS, "Accuracy (%)")
        grouped_bars(axes[row, 1], series, MHR_SCENARIOS, "MHR (%)")
        axes[row, 0].set_ylabel("CSR (%)")
        axes[row, 1].set_ylabel("MHR (%)")
        for ax in axes[row]:
            ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol_legend, frameon=False,
               handlelength=1.6, columnspacing=1.2, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def baseline_figure(with_adaptive=False):
    def series(cancer):
        s = [("SOC", load_baseline(cancer, "Standard of Care"), SOC_COLOR)]
        if with_adaptive:
            s.append(("Adaptive therapy", load_baseline(cancer, "Adaptive Therapy"), ADAPTIVE_COLOR))
        s.append(("DRQN", load_drqn(cancer), DRQN_COLOR))
        return s
    grid_figure(series, os.path.join(RESULTS, "baseline_comparison_grid.pdf"),
                ncol_legend=3 if with_adaptive else 2)


def spatial_figure():
    def series(cancer):
        s = [(f"Stage {k}", load_stage(cancer, k), STAGE_COLORS[k - 1]) for k in range(1, 5)]
        s.append(("Intact DRQN", load_drqn(cancer), DRQN_COLOR))
        return s
    grid_figure(series, os.path.join(RESULTS, "spatial_expansion_grid.pdf"), ncol_legend=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paper Figs. 4 and 7 from the result CSVs.")
    parser.add_argument("--with-adaptive", action="store_true",
                        help="Also plot adaptive therapy in Fig. 4.")
    args = parser.parse_args()
    baseline_figure(with_adaptive=args.with_adaptive)
    spatial_figure()
