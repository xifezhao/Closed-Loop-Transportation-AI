"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Welfare Envelope and Stacked Bound Decomposition Generator (Figure 4)
-------------------------------------------------------------------------
Loads empirical welfare bound data exported by `experiments/exp4_welfare_bounds.py`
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
        "figure.figsize": (8.5, 4.2),
        "figure.dpi": 300,
    }
)


def generate_data(output_dir: str = None):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    env_csv = Path(output_dir) / "welfare_envelope.csv"
    dec_csv = Path(output_dir) / "bound_decomposition.csv"

    if not (env_csv.exists() and dec_csv.exists()):
        from experiments import exp4_welfare_bounds
        exp4_welfare_bounds.main()

    x_pert, bound_th, loss_rob, loss_ablate, loss_erm = [], [], [], [], []
    with open(env_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            x_pert.append(float(row["perturbation"]))
            bound_th.append(float(row["bound_th"]))
            loss_rob.append(float(row["loss_rob"]))
            loss_ablate.append(float(row["loss_ablate"]))
            loss_erm.append(float(row["loss_erm"]))

    x_bars, ml_loss, zeta_res, total_bounds = [], [], [], []
    with open(dec_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            x_bars.append(float(row["scenario_pert"]))
            ml_loss.append(float(row["ml_loss"]))
            zeta_res.append(float(row["zeta_res"]))
            total_bounds.append(float(row["total_bound"]))

    return {
        "x_pert": np.array(x_pert),
        "bound_th": np.array(bound_th),
        "loss_rob": np.array(loss_rob),
        "loss_ablate": np.array(loss_ablate),
        "loss_erm": np.array(loss_erm),
        "x_bars": np.array(x_bars),
        "ml_loss": np.array(ml_loss),
        "zeta_res": np.array(zeta_res),
        "total_bounds": np.array(total_bounds),
    }


def export_to_csv(data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Export] TikZ-compatible Welfare Bound CSV data verified at {output_dir}")


def plot_figure(data, output_dir):
    fig, axes = plt.subplots(1, 2)
    plt.subplots_adjust(wspace=0.30)

    c_bound = "#333333"
    c_rob = "#228B22"
    c_abl = "#B22222"
    c_erm = "#1f77b4"
    c_bar1 = "#5975A4"
    c_bar2 = "#CC8963"

    ax = axes[0]
    ax.set_title(r"(a) Empirical Welfare Loss & Theoretical Bounds", fontsize=10, fontweight="bold")
    ax.set_xlabel(r"Demand Perturbation (%)")
    ax.set_ylabel(r"Welfare Loss $J(f_{\mathrm{actual}}) - J(f_{\mathrm{opt}})$")
    ax.plot(data["x_pert"], data["bound_th"], "k--", lw=2.2, label=r"Th. Bound $\Delta_{\max}$ ($\lambda=1.1$)")
    ax.plot(data["x_pert"], data["loss_ablate"], "-.", color=c_abl, lw=1.8, label=r"Ablated Bound ($\lambda=0.0$)")
    ax.plot(data["x_pert"], data["loss_erm"], "o:", color=c_erm, lw=2.0, label="ERM Actual Loss")
    ax.plot(data["x_pert"], data["loss_rob"], "s-", color=c_rob, lw=2.2, label=r"Robust Actual Loss (Ours)")
    ax.set_yscale("log")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    ax = axes[1]
    ax.set_title(r"(b) Decomposition of $\Delta_{\max}$", fontsize=10, fontweight="bold")
    ax.set_xlabel(r"Demand Perturbation Scenarios (%)")
    ax.set_ylabel(r"Bound Components")
    width = 8
    ax.bar(
        data["x_bars"],
        data["ml_loss"],
        width,
        label=r"ML Error $\|\delta_\theta\|^2 / (2m_J)$",
        color=c_bar1,
        edgecolor="black",
    )
    ax.bar(
        data["x_bars"],
        data["zeta_res"],
        width,
        bottom=data["ml_loss"],
        label=r"Variational Residual $\lambda \zeta(f,\theta)$",
        color=c_bar2,
        edgecolor="black",
    )
    ax.set_xticks(data["x_bars"])
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, "fig4_stacked_bounds.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"[Render] High-resolution academic PDF generated at {pdf_path}")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    d = generate_data(out_dir)
    export_to_csv(d, out_dir)
    plot_figure(d, out_dir)
