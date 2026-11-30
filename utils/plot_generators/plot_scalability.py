"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Scalability Benchmark Plotter (Figure 5)
-------------------------------------------------------------------------
Loads empirical wall-clock time and memory scaling records exported by
`experiments/exp5_scalability.py` and renders publication-ready log-log figures.
"""

import os
import csv
import tempfile
from pathlib import Path
import numpy as np

if not os.access(os.path.expanduser("~/.matplotlib"), os.W_OK):
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "axes.labelsize": 10,
        "font.size": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.figsize": (8.0, 3.6),
        "figure.dpi": 300,
    }
)


def generate_data(output_dir: str = None):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    scale_csv = Path(output_dir) / "scalability_benchmark.csv"
    if not scale_csv.exists():
        from experiments import exp5_scalability
        exp5_scalability.main()

    scales, exp_time, exp_mem, mf_time, mf_mem = [], [], [], [], []
    with open(scale_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scales.append(int(row["scale_edges"]))
            exp_time.append(float(row["exp_time_mean"]))
            exp_mem.append(float(row["exp_mem_mb"]))
            mf_time.append(float(row["mf_time_mean"]))
            mf_mem.append(float(row["mf_mem_mb"]))

    return {
        "scales": np.array(scales),
        "exp_time": np.array(exp_time),
        "exp_mem": np.array(exp_mem),
        "mf_time": np.array(mf_time),
        "mf_mem": np.array(mf_mem),
    }


def plot_figure(data, output_dir: str):
    fig, axes = plt.subplots(1, 2)
    plt.subplots_adjust(wspace=0.32)

    valid_exp = data["exp_time"] > 0

    ax = axes[0]
    ax.set_title(r"(a) Wall-Clock Runtime vs. Network Scale $|\mathcal{E}|$")
    ax.set_xlabel(r"Number of Links $|\mathcal{E}|$")
    ax.set_ylabel(r"Computation Time (s)")
    ax.loglog(
        data["scales"][valid_exp],
        data["exp_time"][valid_exp],
        "o--",
        color="#B22222",
        lw=2,
        label=r"Explicit SVD $\mathcal{O}(|\mathcal{E}|^3)$",
    )
    ax.loglog(
        data["scales"],
        data["mf_time"],
        "s-",
        color="#228B22",
        lw=2,
        label=r"Matrix-Free AD $\mathcal{O}(|\mathcal{E}|)$ (Ours)",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    ax = axes[1]
    ax.set_title(r"(b) Peak Memory Footprint vs. $|\mathcal{E}|$")
    ax.set_xlabel(r"Number of Links $|\mathcal{E}|$")
    ax.set_ylabel(r"Peak Memory (MB)")
    ax.loglog(
        data["scales"][valid_exp],
        np.maximum(data["exp_mem"][valid_exp], 0.05),
        "o--",
        color="#B22222",
        lw=2,
        label=r"Explicit Jacobian $\mathcal{O}(|\mathcal{E}|^2)$",
    )
    ax.loglog(
        data["scales"],
        np.maximum(data["mf_mem"], 0.01),
        "s-",
        color="#1f77b4",
        lw=2,
        label=r"Matrix-Free AD $\mathcal{O}(|\mathcal{E}|)$ (Ours)",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, "fig5_scalability_benchmark.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"[Render] High-resolution academic PDF generated at {pdf_path}")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    d = generate_data(out_dir)
    plot_figure(d, out_dir)
