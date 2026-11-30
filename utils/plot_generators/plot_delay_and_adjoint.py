"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Delay-Induced Hopf Bifurcations & Implicit Adjoint Plotter (Figure 2)
-------------------------------------------------------------------------
Loads empirical trajectories exported by `experiments/exp2_delay_robustness.py`
and renders publication-ready PDF figures.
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
    delay_csv = Path(output_dir) / "delay_trajectories.csv"
    adj_csv = Path(output_dir) / "implicit_adjoint_loss.csv"

    if not (delay_csv.exists() and adj_csv.exists()):
        from experiments import exp2_delay_robustness
        exp2_delay_robustness.main()

    steps, h0, h3, h6, h9 = [], [], [], [], []
    with open(delay_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            h0.append(float(row["h0"]))
            h3.append(float(row["h3"]))
            h6.append(float(row["h6"]))
            h9.append(float(row["h9"]))

    epochs, naive_loss, impl_loss = [], [], []
    with open(adj_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            naive_loss.append(float(row["naive_loss"]))
            impl_loss.append(float(row["implicit_loss"]))

    return {
        "steps": np.array(steps),
        "h0": np.array(h0),
        "h3": np.array(h3),
        "h6": np.array(h6),
        "h9": np.array(h9),
        "epochs": np.array(epochs),
        "naive_loss": np.array(naive_loss),
        "impl_loss": np.array(impl_loss),
    }


def plot_figure(data, output_dir: str):
    fig, axes = plt.subplots(1, 2)
    plt.subplots_adjust(wspace=0.30)

    ax = axes[0]
    ax.set_title(r"(a) Delayed Flow Trajectories ($\eta=0.12$)")
    ax.set_xlabel(r"Step $t$")
    ax.set_ylabel(r"State $x_1(t)$")
    ax.plot(data["steps"], data["h0"], label=r"$h=0$ (Converged)", color="#228B22", lw=2)
    ax.plot(data["steps"], data["h3"], label=r"$h=3$ (Converged)", color="#1f77b4", lw=1.8)
    ax.plot(data["steps"], data["h6"], label=r"$h=6$ (Oscillating)", color="#e67300", lw=1.5)
    ax.plot(data["steps"], np.clip(data["h9"], -25, 25), label=r"$h=9$ (Divergent)", color="#B22222", ls="--", lw=1.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    ax = axes[1]
    ax.set_title(r"(b) Dual Implicit Adjoint vs. Naive Gradient")
    ax.set_xlabel(r"Epoch")
    ax.set_ylabel(r"Meta-Objective $\mathcal{J}_{\mathrm{meta}}$")
    ax.plot(data["epochs"], data["naive_loss"], "o--", color="#B22222", lw=1.8, markersize=4, label="Naive Gradient (Biased)")
    ax.plot(data["epochs"], data["impl_loss"], "s-", color="#228B22", lw=2.0, markersize=4, label="Dual Implicit Adjoint (Ours)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, "fig2_delay_and_implicit_adjoint.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"[Render] High-resolution academic PDF generated at {pdf_path}")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    d = generate_data(out_dir)
    plot_figure(d, out_dir)
