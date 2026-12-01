#!/usr/bin/env python3
"""
=============================================================================
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
=============================================================================
Paper: "Closed-Loop Mathematical Foundations for AI-Driven Traffic Pricing"
Global Execution Entry Point

This script serves as the unified CLI for reproducing the numerical experiments, 
theoretical validations, multi-seed statistical summaries, and publication
figures detailed in Section 8 and Appendix B of the manuscript.

Engineering & Reproducibility Practices:
- Single-Source-of-Truth YAML Configuration (`utils/config_loader.py`)
- Strict Multi-Seed Reproducibility (`set_global_seed`)
- Real TNTP Benchmark Topologies (`SiouxFalls` & `ChicagoSketch`)
- Automated CSV/JSON Artifact Export, Provenance Manifest & Figure Generation
=============================================================================
"""

import os
import sys
import time
import argparse
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config_loader import load_config, set_global_seed
from utils.provenance import write_provenance_manifest

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CL-Trans-AI")


def print_academic_banner():
    banner = r"""
    =======================================================================
       ██████╗ ██╗         ████████╗██████╗  █████╗ ███╗   ██╗███████╗     
      ██╔════╝ ██║         ╚══██╔══╝██╔══██╗██╔══██╗████╗  ██║██╔════╝     
      ██║      ██║   █████╗   ██║   ██████╔╝███████║██╔██╗ ██║███████╗     
      ██║      ██║   ╚════╝   ██║   ██╔══██╗██╔══██║██║╚██╗██║╚════██║     
      ╚██████╗ ███████╗       ██║   ██║  ██║██║  ██║██║ ╚████║███████║     
       ╚═════╝ ╚══════╝       ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚══════╝     
                                                                           
        A Closed-Loop Mathematical Framework for AI-Driven Transportation
    =======================================================================
    """
    print(banner)


def check_computational_environment():
    """Verify Python, PyTorch, SciPy, and hardware acceleration status."""
    try:
        import torch
        import scipy
        import numpy as np
        import networkx as nx

        logger.info(f"Python Version : {sys.version.split()[0]}")
        logger.info(f"PyTorch Version: {torch.__version__}")
        logger.info(f"SciPy Version  : {scipy.__version__}")
        logger.info(f"NumPy Version  : {np.__version__}")

        if torch.cuda.is_available():
            logger.info(f"Hardware Accelerator: {torch.cuda.get_device_name(0)} (CUDA Available)")
        else:
            logger.info("Running on CPU (Deterministic Mode Enabled).")

    except ImportError as e:
        logger.error(f"Missing crucial dependencies: {str(e)}")
        logger.error("Please install requirements via: pip install -r requirements.txt")
        sys.exit(1)


def run_experiment(exp_id: str, config_name: str):
    """Load YAML config, set global deterministic seed, and dispatch experiment."""
    os.environ["CL_TRANS_CONFIG"] = f"configs/{config_name}_config.yaml"
    cfg = load_config(config_name)
    seed = int(cfg.get("execution", {}).get("seed", 42))
    set_global_seed(seed)

    logger.info(
        f"Loaded configuration: {config_name}_config.yaml "
        f"(Network={cfg['network']['name']}, Primary Seed={seed})"
    )
    logger.info(f"Initiating Experiment {exp_id}...\n")

    start_time = time.time()

    try:
        if exp_id == "1":
            from experiments import exp1_bifurcation
            exp1_bifurcation.main()
        elif exp_id == "2":
            from experiments import exp2_delay_robustness
            exp2_delay_robustness.main()
        elif exp_id == "3":
            from experiments import exp3_multi_agent_mfg
            exp3_multi_agent_mfg.main()
        elif exp_id == "4":
            from experiments import exp4_welfare_bounds
            exp4_welfare_bounds.main()
        elif exp_id == "5":
            from experiments import exp5_scalability
            exp5_scalability.main()
        else:
            logger.error(f"Unknown Experiment ID: {exp_id}")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Experiment {exp_id} failed with Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start_time
    logger.info(f"Experiment {exp_id} completed successfully in {elapsed:.2f} seconds.\n")


def generate_academic_plots():
    """
    Render all 5 publication figures (PDFs & TikZ CSVs) directly from
    empirical experiment outputs.
    """
    logger.info("Generating Academic Publication-Ready Figures (Figures 1-5)...")

    try:
        from utils.plot_generators import (
            plot_phase_portrait,
            plot_delay_and_adjoint,
            plot_complex_spectrum,
            plot_stacked_bounds,
            plot_scalability,
        )

        output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "utils", "plot_generators", "outputs"
        )

        print("\n--- Plotting Figure 1 (Phase Portrait & Spectral Monotonicity) ---")
        d1 = plot_phase_portrait.generate_data(output_dir)
        plot_phase_portrait.export_to_csv(d1, output_dir)
        plot_phase_portrait.plot_figure_1(d1, output_dir)

        print("\n--- Plotting Figure 2 (Delay-Robustness & Dual Implicit Adjoints) ---")
        d2 = plot_delay_and_adjoint.generate_data(output_dir)
        plot_delay_and_adjoint.plot_figure(d2, output_dir)

        print("\n--- Plotting Figure 3 (MFG Complex Spectrum & OMD Trajectories) ---")
        d3 = plot_complex_spectrum.generate_data(output_dir)
        plot_complex_spectrum.export_to_csv(d3, output_dir)
        plot_complex_spectrum.plot_figure(d3, output_dir)

        print("\n--- Plotting Figure 4 (Minimax Welfare Bounds & Decomposition) ---")
        d4 = plot_stacked_bounds.generate_data(output_dir)
        plot_stacked_bounds.export_to_csv(d4, output_dir)
        plot_stacked_bounds.plot_figure(d4, output_dir)

        print("\n--- Plotting Figure 5 (Matrix-Free Scalability Benchmark) ---")
        d5 = plot_scalability.generate_data(output_dir)
        plot_scalability.plot_figure(d5, output_dir)

        logger.info(f"All 5 figures and CSV artifacts generated at: {output_dir}")

    except Exception as e:
        logger.error(f"Failed to generate plots: {str(e)}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description="Global Execution Entry Point for Closed-Loop Transportation AI Framework."
    )
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=["1", "2", "3", "4", "5", "all"],
        help="Experiment ID to run (1: Bifurcation, 2: Delay/Adjoint, 3: MFG, 4: Welfare, 5: Scalability, all: Run all)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="sioux_falls",
        choices=["sioux_falls", "chicago"],
        help="Specify the network configuration file (default: sioux_falls)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate publication-ready PDF figures and CSV tables from experimental outputs.",
    )

    args = parser.parse_args()

    print_academic_banner()
    check_computational_environment()

    experiments_to_run = ["1", "2", "3", "4", "5"] if args.exp == "all" else [args.exp]

    for eid in experiments_to_run:
        run_experiment(eid, args.config)

    if args.plot:
        generate_academic_plots()

    manifest_path = write_provenance_manifest()
    logger.info(f"Updated provenance manifest: {manifest_path}")
    logger.info("================ ALL TASKS COMPLETED ================")


if __name__ == "__main__":
    main()
