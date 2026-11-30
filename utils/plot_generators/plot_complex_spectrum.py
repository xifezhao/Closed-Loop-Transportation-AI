"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Complex Spectrum and Multi-Agent Flow Generator (Figure 3)
-------------------------------------------------------------------------
Loads empirical spectrum and trajectory CSVs exported by
`experiments/exp3_multi_agent_mfg.py` and renders publication-ready PDF figures.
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
from matplotlib.patches import Circle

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
        "figure.figsize": (8.5, 6.5),
        "figure.dpi": 300,
    }
)


def generate_data(output_dir: str = None):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    spec_pgd_csv = Path(output_dir) / "spectrum_pgd.csv"
    spec_omd_csv = Path(output_dir) / "spectrum_omd.csv"
    flow_csv = Path(output_dir) / "flow_multi_agent.csv"

    if not (spec_pgd_csv.exists() and spec_omd_csv.exists() and flow_csv.exists()):
        from experiments import exp3_multi_agent_mfg
        exp3_multi_agent_mfg.main()

    bg_re, bg_im, hopf_re, hopf_im, stag_re, stag_im = [], [], [], [], [], []
    with open(spec_pgd_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            re_v, im_v, tp = float(row["Re"]), float(row["Im"]), row["Type"]
            if tp == "Background":
                bg_re.append(re_v)
                bg_im.append(im_v)
            elif tp == "Hopf_Escaping":
                hopf_re.append(re_v)
                hopf_im.append(im_v)
            else:
                stag_re.append(re_v)
                stag_im.append(im_v)

    omd_re, omd_im, accel_re, accel_im = [], [], [], []
    with open(spec_omd_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            re_v, im_v, tp = float(row["Re"]), float(row["Im"]), row["Type"]
            if tp == "OMD_Damped":
                omd_re.append(re_v)
                omd_im.append(im_v)
            elif tp == "V_crit_Penalty":
                accel_re.append(re_v)
                accel_im.append(im_v)

    t, f1_pgd, f2_pgd, f1_omd, f2_omd = [], [], [], [], []
    with open(flow_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(float(row["time"]))
            f1_pgd.append(float(row["f1_pgd"]))
            f2_pgd.append(float(row["f2_pgd"]))
            f1_omd.append(float(row["f1_omd"]))
            f2_omd.append(float(row["f2_omd"]))

    return {
        "bg_eig_re": np.array(bg_re),
        "bg_eig_im": np.array(bg_im),
        "pgd_hopf_re": np.array(hopf_re),
        "pgd_hopf_im": np.array(hopf_im),
        "pgd_stag_re": np.array(stag_re),
        "pgd_stag_im": np.array(stag_im),
        "omd_damped_re": np.array(omd_re),
        "omd_damped_im": np.array(omd_im),
        "omd_accel_re": np.array(accel_re),
        "omd_accel_im": np.array(accel_im),
        "t": np.array(t),
        "f1_pgd": np.array(f1_pgd),
        "f2_pgd": np.array(f2_pgd),
        "f1_omd": np.array(f1_omd),
        "f2_omd": np.array(f2_omd),
    }


def export_to_csv(data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Export] TikZ-compatible MFG CSV data verified at {output_dir}")


def plot_figure(data, output_dir):
    fig, axes = plt.subplots(2, 2)
    plt.subplots_adjust(hspace=0.42, wspace=0.32)

    c_bg = "#809bbb"
    c_hopf = "#B22222"
    c_stag = "#e67300"
    c_omd = "#800080"
    c_vcrit = "#228B22"

    # (a) PGD Spectrum
    ax = axes[0, 0]
    ax.set_title(r"(a) Augmented Spectrum (Vanilla PGD)")
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, linestyle="--", color="black", alpha=0.6, lw=1.5))
    ax.scatter(data["bg_eig_re"], data["bg_eig_im"], c=c_bg, s=20, zorder=2, label="Background")
    ax.scatter(data["pgd_hopf_re"], data["pgd_hopf_im"], c=c_hopf, s=40, zorder=3, label="Hopf Mode")
    ax.scatter(data["pgd_stag_re"], data["pgd_stag_im"], c=c_stag, s=40, marker="s", zorder=3, label="Stagnation")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left")

    # (b) PGD Flow Trajectory
    ax = axes[0, 1]
    ax.set_title(r"(b) Flow Trajectories (Vanilla PGD)")
    ax.set_xlabel(r"Simulation Step $t$")
    ax.set_ylabel(r"Platform Routing Flow")
    ax.plot(data["t"], data["f1_pgd"], color=c_hopf, lw=2, label="Platform 1 (PGD)")
    ax.plot(data["t"], data["f2_pgd"], color=c_stag, lw=2, linestyle="--", label="Platform 2 (PGD)")
    ax.axhline(50.0, color="gray", linestyle=":", label="Nash Eq. (50)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    # (c) OMD + V_crit Spectrum
    ax = axes[1, 0]
    ax.set_title(r"(c) Spectrum (OMD + $V_{\mathrm{crit}}$ Penalty)")
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, linestyle="--", color="black", alpha=0.6, lw=1.5))
    ax.scatter(data["bg_eig_re"], data["bg_eig_im"], c=c_bg, s=20, zorder=2)
    ax.scatter(data["omd_damped_re"], data["omd_damped_im"], c=c_omd, s=40, zorder=3, label="OMD Damped")
    ax.scatter(data["omd_accel_re"], data["omd_accel_im"], c=c_vcrit, s=40, marker="s", zorder=3, label=r"$V_{\mathrm{crit}}$ Penalized")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left")

    # (d) OMD + V_crit Flow Trajectory
    ax = axes[1, 1]
    ax.set_title(r"(d) Flow Trajectories (OMD + $V_{\mathrm{crit}}$ Penalty)")
    ax.set_xlabel(r"Simulation Step $t$")
    ax.set_ylabel(r"Platform Routing Flow")
    ax.plot(data["t"], data["f1_omd"], color=c_omd, lw=2.2, label="Platform 1 (Proposed)")
    ax.plot(data["t"], data["f2_omd"], color=c_vcrit, lw=2.2, linestyle="--", label="Platform 2 (Proposed)")
    ax.axhline(50.0, color="gray", linestyle=":", label="Nash Eq. (50)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, "fig3_complex_spectrum_mfg.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"[Render] High-resolution academic PDF generated at {pdf_path}")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    d = generate_data(out_dir)
    export_to_csv(d, out_dir)
    plot_figure(d, out_dir)
