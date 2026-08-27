"""
generate_plots.py
-----------------
Parses data/metrics_summary.csv and generates four high-resolution,
vectorised PDF charts for the LaTeX manuscript.

Charts produced (saved to figures/):
  1. task_completion_time.pdf   – TCT vs. swarm size × jamming × complexity
  2. area_covered.pdf           – % area covered vs. swarm size × jamming × complexity
  3. packet_loss.pdf            – avg packet loss % vs. swarm size × jamming
  4. swarm_coherence.pdf        – coherence index vs. swarm size × jamming × complexity

Design choices:
  • Vector PDF output (matplotlib backend = pdf) → lossless scaling in LaTeX
  • IEEE two-column figure width = 88.9 mm → 3.5 in used as base width
  • Colourblind-safe palette (Wong 2011 / Okabe-Ito)
  • Dashed / dotted line styles for jamming levels (print-safe)
  • Marker glyphs per complexity for accessibility
  • All text sized for 9 pt after 50% column-width scaling
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("pdf")          # vector backend – no GUI dependency
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_FILE  = ROOT / "data" / "metrics_summary.csv"
FIG_DIR    = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── IEEE figure dimensions ────────────────────────────────────────────────────
COL_W  = 3.50   # single column width (inches)
COL_H  = 2.60   # height (inches)
DPI    = 300    # rasterised elements (none in PDF, but kept for consistency)

# ── Colourblind-safe palette (Okabe-Ito) ─────────────────────────────────────
JAM_COLOURS = {0.00: "#0072B2",   # blue
               0.25: "#E69F00",   # orange
               0.50: "#CC79A7"}   # pink

JAM_LINES   = {0.00: "-",
               0.25: "--",
               0.50: ":"}

JAM_LABELS  = {0.00: "Jamming = 0.0",
               0.25: "Jamming = 0.25",
               0.50: "Jamming = 0.5"}

CPLX_MARKERS = {"low": "o", "medium": "s", "high": "^"}
CPLX_LABELS  = {"low": "Low", "medium": "Medium", "high": "High"}

SWARM_SIZES  = [50, 100, 120]

# ── Global rcParams ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.size":          8,
    "axes.titlesize":     8,
    "axes.labelsize":     8,
    "xtick.labelsize":    7,
    "ytick.labelsize":    7,
    "legend.fontsize":    6.5,
    "legend.framealpha":  0.85,
    "lines.linewidth":    1.4,
    "lines.markersize":   4.5,
    "figure.dpi":         DPI,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.04,
})


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["jamming"]    = df["jamming"].astype(float)
    df["swarm_size"] = df["swarm_size"].astype(int)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  CHART 1 – Task Completion Time
# ═══════════════════════════════════════════════════════════════════════════════

def plot_task_completion(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 3, COL_H), sharey=False)
    complexities = ["low", "medium", "high"]

    for ax, cplx in zip(axes, complexities):
        for jam in [0.0, 0.25, 0.5]:
            sub = df[(df.complexity == cplx) & (df.jamming == jam)].sort_values("swarm_size")
            ax.plot(
                sub["swarm_size"],
                sub["task_completion_time_s"],
                color=JAM_COLOURS[jam],
                linestyle=JAM_LINES[jam],
                marker="o",
                label=JAM_LABELS[jam],
            )
        ax.set_title(f"Complexity: {cplx.capitalize()}")
        ax.set_xlabel("Swarm Size (N)")
        ax.set_xticks(SWARM_SIZES)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x/1000:.1f}k" if x >= 1000 else f"{x:.0f}"
        ))
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    axes[0].set_ylabel("Task Completion Time (s)")

    # Shared legend below
    handles = [
        Line2D([0], [0], color=JAM_COLOURS[j], linestyle=JAM_LINES[j],
               marker="o", markersize=4, label=JAM_LABELS[j])
        for j in [0.0, 0.25, 0.5]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), frameon=True)
    fig.suptitle("Task Completion Time vs. Swarm Size", fontsize=9, y=1.02)

    out = FIG_DIR / "task_completion_time.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  [PLOT] Saved → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CHART 2 – Area Covered
# ═══════════════════════════════════════════════════════════════════════════════

def plot_area_covered(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 3, COL_H), sharey=True)
    complexities = ["low", "medium", "high"]

    for ax, cplx in zip(axes, complexities):
        for jam in [0.0, 0.25, 0.5]:
            sub = df[(df.complexity == cplx) & (df.jamming == jam)].sort_values("swarm_size")
            ax.plot(
                sub["swarm_size"],
                sub["area_covered_pct"],
                color=JAM_COLOURS[jam],
                linestyle=JAM_LINES[jam],
                marker="s",
                label=JAM_LABELS[jam],
            )
        ax.set_title(f"Complexity: {cplx.capitalize()}")
        ax.set_xlabel("Swarm Size (N)")
        ax.set_xticks(SWARM_SIZES)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    axes[0].set_ylabel("Area Covered (%)")

    handles = [
        Line2D([0], [0], color=JAM_COLOURS[j], linestyle=JAM_LINES[j],
               marker="s", markersize=4, label=JAM_LABELS[j])
        for j in [0.0, 0.25, 0.5]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), frameon=True)
    fig.suptitle("Percentage of Area Covered vs. Swarm Size", fontsize=9, y=1.02)

    out = FIG_DIR / "area_covered.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  [PLOT] Saved → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CHART 3 – Packet Loss Rate (averaged over complexities)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_packet_loss(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(COL_W * 1.5, COL_H * 1.1))

    for jam in [0.0, 0.25, 0.5]:
        sub = (df[df.jamming == jam]
               .groupby("swarm_size")["avg_packet_loss_pct"]
               .mean()
               .reset_index()
               .sort_values("swarm_size"))
        ax.plot(
            sub["swarm_size"],
            sub["avg_packet_loss_pct"],
            color=JAM_COLOURS[jam],
            linestyle=JAM_LINES[jam],
            marker="^",
            label=JAM_LABELS[jam],
        )

    # Annotate reference values from paper
    ref_pts = [(50, 0.0, 2.1), (50, 0.5, 4.6), (120, 0.0, 4.0), (120, 0.5, 9.0)]
    for n, j, v in ref_pts:
        ax.annotate(
            f"{v}%",
            xy=(n, v),
            xytext=(n + 3, v + 0.4),
            fontsize=5.5,
            color=JAM_COLOURS[j],
            arrowprops=dict(arrowstyle="-", color=JAM_COLOURS[j], lw=0.6),
        )

    ax.set_xlabel("Swarm Size (N)")
    ax.set_ylabel("Avg. Packet Loss Rate (%)")
    ax.set_xticks(SWARM_SIZES)
    ax.set_ylim(0, 12)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
    ax.set_title("Average Packet Loss Rate vs. Swarm Size", fontsize=9)

    out = FIG_DIR / "packet_loss.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  [PLOT] Saved → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CHART 4 – Swarm Coherence Index
# ═══════════════════════════════════════════════════════════════════════════════

def plot_swarm_coherence(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 3, COL_H), sharey=True)
    complexities = ["low", "medium", "high"]

    for ax, cplx in zip(axes, complexities):
        for jam in [0.0, 0.25, 0.5]:
            sub = df[(df.complexity == cplx) & (df.jamming == jam)].sort_values("swarm_size")
            ax.plot(
                sub["swarm_size"],
                sub["swarm_coherence"],
                color=JAM_COLOURS[jam],
                linestyle=JAM_LINES[jam],
                marker="D",
                label=JAM_LABELS[jam],
            )
        ax.set_title(f"Complexity: {cplx.capitalize()}")
        ax.set_xlabel("Swarm Size (N)")
        ax.set_xticks(SWARM_SIZES)
        ax.set_ylim(0.5, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)

    axes[0].set_ylabel("Swarm Coherence Index")

    handles = [
        Line2D([0], [0], color=JAM_COLOURS[j], linestyle=JAM_LINES[j],
               marker="D", markersize=4, label=JAM_LABELS[j])
        for j in [0.0, 0.25, 0.5]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), frameon=True)
    fig.suptitle("Swarm Coherence Index vs. Swarm Size", fontsize=9, y=1.02)

    out = FIG_DIR / "swarm_coherence.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  [PLOT] Saved → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print(f"\n{'='*52}")
    print("  Plot Generator   Swarm Intelligence Simulation")
    print(f"{'='*52}")
    print(f"  Reading : {DATA_FILE}")

    if not DATA_FILE.exists():
        sys.exit(f"[ERROR] {DATA_FILE} not found. Run simulation_runner.py first.")

    df = load_data()
    print(f"  Loaded  : {len(df)} rows, {df['swarm_size'].nunique()} swarm sizes\n")

    plot_task_completion(df)
    plot_area_covered(df)
    plot_packet_loss(df)
    plot_swarm_coherence(df)

    pdfs = list(FIG_DIR.glob("*.pdf"))
    print(f"\n  {len(pdfs)} PDF(s) written to {FIG_DIR}/")
    for p in sorted(pdfs):
        print(f"    {p.name}  ({p.stat().st_size:,} bytes)")
    print(f"{'='*52}\n")


if __name__ == "__main__":
    main()
