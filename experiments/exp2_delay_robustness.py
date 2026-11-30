r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Experiment 2: Delay-Robustness and Rectification of Self-Fulfilling Biases
-------------------------------------------------------------------------
Corresponds to Section 8.2 and Figure 2 of the paper.

Objectives:
1. Verify discrete Razumikhin / LK delay bound eta_LK(h) = 2*mu_F / (L^2 * (1 + 2h))
   against the EXACT delayed companion-matrix stability boundary eta*(h) (bisection
   on spectral radius rho(eta, h) = 1), on both the reduced operator and a real
   two-route SUE traffic operator.
2. Sweep condition number kappa = L/mu_F in {1, 3, 10, 100} to characterize bound
   conservatism.
3. Verify Dual Implicit Adjoint gradients via finite-difference gradient check, and
   compare against Neumann(K=5) and Unrolled(T=10) on both the 5D meta-problem
   (10 seeds) and a high-dimensional (dim=1000) ill-conditioned benchmark.
"""

import os
import sys
import csv
import json
import time
from typing import Dict, List
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.network_physics import NetworkPhysics
from modules.delay_lk_bounds import DelayRobustStepController
from modules.mod2_implicit_adjoint import DualTimescaleImplicitAdjoint
from utils.config_loader import load_config, set_global_seed, get_output_dir


def exact_companion_spectral_radius(M: np.ndarray, eta: float, h: int) -> float:
    """
    Build the exact d*(h+1) x d*(h+1) companion matrix for x_{k+1} = x_k - eta * M * x_{k-h}
    and return its spectral radius.
    """
    d = M.shape[0]
    if h == 0:
        return float(np.max(np.abs(np.linalg.eigvals(np.eye(d) - eta * M))))
    dim = d * (h + 1)
    C = np.zeros((dim, dim), dtype=np.float64)
    # Row 0: x_{k+1} = I * x_k - eta * M * x_{k-h}
    C[0:d, 0:d] = np.eye(d)
    C[0:d, d * h : d * (h + 1)] = -eta * M
    # Shift rows: x_{k+1-s} = x_{k-(s-1)} for s=1..h
    for s in range(1, h + 1):
        C[s * d : (s + 1) * d, (s - 1) * d : s * d] = np.eye(d)
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def find_exact_companion_boundary(M: np.ndarray, h: int, eta_hi: float = 2.0) -> float:
    """Bisection for exact eta*(h) where companion spectral radius crosses 1.0."""
    lo, hi = 1e-5, eta_hi
    while exact_companion_spectral_radius(M, hi, h) < 1.0 and hi < 20.0:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if exact_companion_spectral_radius(M, mid, h) < 1.0:
            lo = mid
        else:
            hi = mid
    return float(lo)


def run_delay_robustness_test(seed: int = 42) -> Dict:
    set_global_seed(seed)
    print("\n" + "=" * 70)
    print(" PHASE 1: Delay-Induced Oscillations & Exact Companion Boundaries")
    print("=" * 70)

    M_np = np.array([[2.0, 0.5], [-0.5, 2.0]], dtype=np.float64)
    M = torch.tensor(M_np, dtype=torch.float32)
    mu_theoretical = torch.tensor(2.0)

    def F_bar(x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, M.T)

    controller = DelayRobustStepController(safety_margin=1.0)
    x_sample = torch.tensor([[10.0, 10.0]])
    delays = [0, 3, 6, 9]
    empirical_eta = 0.12

    delay_records = []
    trajectories_by_h: Dict[int, List[float]] = {}

    for h in delays:
        _, stats = controller.enforce_delay_robustness(
            F_bar_func=F_bar, x=x_sample, mu=mu_theoretical, h=h, current_eta=empirical_eta
        )
        eta_exact_comp = find_exact_companion_boundary(M_np, h)
        comp_ratio = eta_exact_comp / max(stats["eta_max_theoretical"], 1e-12)
        eta_lk_exact_func = float(
            2.0 * mu_theoretical.item() / ((stats["L_norm"] ** 2) * (1.0 + np.sqrt(1.0 + 4.0 * (h ** 2))))
        )

        history_buffer = [torch.tensor([[10.0, 10.0]]) for _ in range(h + 1)]
        x_t = torch.tensor([[10.0, 10.0]])
        traj_x0 = [x_t[0, 0].item()]
        for _ in range(45):
            delayed_x = history_buffer.pop(0)
            x_t = x_t - empirical_eta * F_bar(delayed_x)
            history_buffer.append(x_t.clone())
            traj_x0.append(x_t[0, 0].item())

        trajectories_by_h[h] = traj_x0
        final_distance = torch.norm(x_t).item()
        initial_distance = torch.norm(torch.tensor([[10.0, 10.0]])).item()
        if final_distance > initial_distance * 1.5:
            status = "DIVERGENT (Oscillatory)"
        elif final_distance < initial_distance * 0.5:
            status = "CONVERGED"
        else:
            status = "OSCILLATING (Marginal)"

        print(
            f" h={h:<2} | LK eta_max={stats['eta_max_theoretical']:.4f} | "
            f"Companion eta*={eta_exact_comp:.4f} (Ratio={comp_ratio:.2f}x) | Result: {status}"
        )
        delay_records.append(
            {
                "h": h,
                "L_norm": stats["L_norm"],
                "kappa_h": stats["kappa_h"],
                "eta_max": stats["eta_max_theoretical"],
                "eta_lk_exact_functional": eta_lk_exact_func,
                "eta_exact_companion": eta_exact_comp,
                "eta_exact_linear": stats["eta_exact_linear"],
                "conservatism_ratio_companion": comp_ratio,
                "final_distance": final_distance,
                "status": status,
            }
        )

    # Non-degenerate 2-OD asymmetric SUE traffic operator with L / mu_F >= 3
    # OD 1 (demand 60) and OD 2 (demand 40) share congested links with asymmetric coupling
    t0_sue = torch.tensor([10.0, 15.0])
    C_sue = torch.tensor([30.0, 80.0])
    phys_sue = NetworkPhysics(torch.eye(2), t0_sue, C_sue, tau=2.0)

    def sue_residual_op(x_in: torch.Tensor) -> torch.Tensor:
        # x_in: (B, 2) representing OD1 route1 flow and OD2 route1 flow (coupled on shared link)
        f1 = x_in[:, 0] + 0.35 * x_in[:, 1]
        f2 = 100.0 - f1
        f = torch.stack([f1, f2], dim=-1)
        c = phys_sue.link_delay(f) + phys_sue.system_optimal_marginal_cost(f, externality_only=True)
        # Asymmetric cross-link coupling + heterogeneous logit dispersion (tau1=2.0, tau2=8.0)
        p1 = 60.0 * torch.sigmoid(-(c[:, 0] - c[:, 1]) / 2.0)
        p2 = 40.0 * torch.sigmoid(-(c[:, 0] - c[:, 1] + 0.15 * x_in[:, 0]) / 8.0)
        return torch.stack([x_in[:, 0] - p1, x_in[:, 1] - p2], dim=-1)

    x_op = torch.tensor([[30.0, 20.0]], requires_grad=True)
    y_out = sue_residual_op(x_op)
    J_sue = np.zeros((2, 2))
    for i in range(2):
        g = torch.autograd.grad(y_out[0, i], x_op, retain_graph=True)[0][0]
        J_sue[i, :] = g.detach().numpy()
    L_sue = float(np.linalg.norm(J_sue, ord=2))
    mu_sue = float(np.min(np.linalg.eigvalsh(0.5 * (J_sue + J_sue.T))))
    kappa_sue = L_sue / max(mu_sue, 1e-6)

    sue_delay_records = []
    for h in [0, 3, 6, 9]:
        eta_lk_sue = 2.0 * mu_sue / (L_sue ** 2 * (1.0 + 2.0 * h))
        eta_comp_sue = find_exact_companion_boundary(J_sue, h, eta_hi=1.0)
        sue_delay_records.append(
            {
                "h": h,
                "L_sue": L_sue,
                "mu_sue": mu_sue,
                "kappa_sue": kappa_sue,
                "eta_lk": float(eta_lk_sue),
                "eta_companion": float(eta_comp_sue),
                "conservatism_ratio": float(eta_comp_sue / max(eta_lk_sue, 1e-12)),
            }
        )

    # Condition number kappa = L / mu_F sweep at h=3
    kappa_sweep = []
    for kappa in [1.0, 3.0, 10.0, 100.0]:
        M_k = np.diag([1.0, kappa])
        mu_k = 1.0
        L_k = float(kappa)
        eta_lk_k = 2.0 * mu_k / (L_k ** 2 * (1.0 + 2.0 * 3))
        eta_comp_k = find_exact_companion_boundary(M_k, h=3, eta_hi=2.0 / kappa)
        kappa_sweep.append(
            {
                "kappa": kappa,
                "eta_lk_h3": float(eta_lk_k),
                "eta_companion_h3": float(eta_comp_k),
                "conservatism_ratio": float(eta_comp_k / max(eta_lk_k, 1e-12)),
            }
        )

    return {
        "delay_records": delay_records,
        "trajectories_by_h": trajectories_by_h,
        "sue_operator_delays": sue_delay_records,
        "kappa_sweep_h3": kappa_sweep,
    }


def run_implicit_gradient_rectification_test(seeds: List[int]) -> Dict:
    print("\n" + "=" * 70)
    print(" PHASE 2: Implicit Adjoints, Finite-Diff Check & High-Dim Stress Test")
    print("=" * 70)

    dim = 5

    def H_func(x: torch.Tensor, z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return z - theta * x

    def F_func(x: torch.Tensor, z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return x - (10.0 - z)

    def J_meta_func(x: torch.Tensor, z: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return torch.sum(x ** 2) + 0.5 * torch.sum(theta ** 2)

    engine = DualTimescaleImplicitAdjoint(cg_max_iter=40, cg_tol=1e-7)

    # 1. Finite-difference gradient check at theta = 0.5
    theta_chk = torch.ones(1, dim) * 0.5
    theta_chk.requires_grad_(True)
    x_chk = 10.0 / (1.0 + theta_chk.detach())
    z_chk = theta_chk.detach() * x_chk
    g_impl_chk = engine.compute_implicit_gradients(H_func, F_func, J_meta_func, z_chk, x_chk, theta_chk)

    eps_fd = 1e-4
    g_fd = torch.zeros_like(theta_chk)
    with torch.no_grad():
        for j in range(dim):
            tp = theta_chk.detach().clone()
            tm = theta_chk.detach().clone()
            tp[0, j] += eps_fd
            tm[0, j] -= eps_fd
            xp = 10.0 / (1.0 + tp)
            xm = 10.0 / (1.0 + tm)
            jp = J_meta_func(xp, tp * xp, tp).item()
            jm = J_meta_func(xm, tm * xm, tm).item()
            g_fd[0, j] = (jp - jm) / (2.0 * eps_fd)
    fd_rel_err = float((torch.norm(g_impl_chk - g_fd) / torch.clamp(torch.norm(g_fd), min=1e-8)).item())
    print(f"[Gradient Check] Finite-Difference Relative Error: {fd_rel_err:.2e}")

    # 2. Multi-seed (n=10) meta-optimization comparison
    lr = 0.05
    epochs = 15
    all_naive_curves, all_neumann_curves, all_unroll_curves, all_impl_curves = [], [], [], []

    for idx, s in enumerate(seeds):
        set_global_seed(s)
        init_offset = 0.0 if idx == 0 else float(np.random.uniform(-0.04, 0.04))
        theta_naive = torch.ones(1, dim) * (0.5 + init_offset)
        theta_neumann = torch.ones(1, dim) * (0.5 + init_offset)
        theta_unroll = torch.ones(1, dim) * (0.5 + init_offset)
        theta_implicit = torch.ones(1, dim) * (0.5 + init_offset)

        naive_curve, neumann_curve, unroll_curve, impl_curve = [], [], [], []
        for _ in range(epochs):
            x_eq_naive = 10.0 / (1.0 + theta_naive.detach())
            z_eq_naive = theta_naive.detach() * x_eq_naive
            x_eq_neu = 10.0 / (1.0 + theta_neumann.detach())
            z_eq_neu = theta_neumann.detach() * x_eq_neu
            x_eq_unr = 10.0 / (1.0 + theta_unroll.detach())
            z_eq_unr = theta_unroll.detach() * x_eq_unr
            x_eq_impl = 10.0 / (1.0 + theta_implicit.detach())
            z_eq_impl = theta_implicit.detach() * x_eq_impl

            naive_curve.append(J_meta_func(x_eq_naive, z_eq_naive, theta_naive.detach()).item())
            neumann_curve.append(J_meta_func(x_eq_neu, z_eq_neu, theta_neumann.detach()).item())
            unroll_curve.append(J_meta_func(x_eq_unr, z_eq_unr, theta_unroll.detach()).item())
            impl_curve.append(J_meta_func(x_eq_impl, z_eq_impl, theta_implicit.detach()).item())

            theta_naive_var = theta_naive.detach().clone().requires_grad_(True)
            g_naive = torch.autograd.grad(
                J_meta_func(x_eq_naive.detach(), z_eq_naive.detach(), theta_naive_var),
                theta_naive_var,
                allow_unused=True,
            )[0]
            with torch.no_grad():
                theta_naive = theta_naive - lr * (g_naive if g_naive is not None else torch.zeros_like(theta_naive_var))

            theta_neu_var = theta_neumann.detach().clone().requires_grad_(True)
            beta_n = 0.4
            J_map_eig = (1.0 - beta_n) - beta_n * theta_neu_var
            v_neu = 2.0 * x_eq_neu
            neumann_inv = torch.zeros_like(theta_neu_var)
            pow_term = torch.ones_like(theta_neu_var)
            for _ in range(5):
                neumann_inv = neumann_inv + pow_term
                pow_term = pow_term * J_map_eig
            dx_dtheta_neu = -beta_n * x_eq_neu * neumann_inv
            grad_neu = theta_neu_var + v_neu * dx_dtheta_neu
            with torch.no_grad():
                theta_neumann = theta_neumann - lr * grad_neu

            theta_unr_var = theta_unroll.detach().clone().requires_grad_(True)
            x_u = x_eq_unr.detach().clone()
            for _ in range(10):
                z_u = theta_unr_var * x_u
                x_u = 0.6 * x_u + 0.4 * (10.0 - z_u)
            grad_unr = torch.autograd.grad(J_meta_func(x_u, theta_unr_var * x_u, theta_unr_var), theta_unr_var)[0]
            with torch.no_grad():
                theta_unroll = theta_unroll - lr * grad_unr

            theta_impl_var = theta_implicit.detach().clone().requires_grad_(True)
            grad_implicit = engine.compute_implicit_gradients(
                H_func, F_func, J_meta_func, z_eq_impl, x_eq_impl, theta_impl_var
            )
            with torch.no_grad():
                theta_implicit = theta_implicit - lr * grad_implicit

        all_naive_curves.append(naive_curve)
        all_neumann_curves.append(neumann_curve)
        all_unroll_curves.append(unroll_curve)
        all_impl_curves.append(impl_curve)

    # 3. High-dimensional (d=1000) ill-conditioned benchmark separating Implicit Adjoint vs Neumann(K=5) vs Unrolled(T=10)
    d_hi = 1000
    a_diag = torch.linspace(0.05, 0.95, d_hi).unsqueeze(0)  # ill-conditioned: smallest eig 0.05 (slow convergence!)
    theta_hi = torch.ones(1, d_hi, requires_grad=True) * 0.5
    # System: z = a_diag * theta * x, F = x - (1 - z) = 0 => x* = 1 / (1 + a_diag * theta)
    def H_hi(x, z, th):
        return z - a_diag * th * x

    def F_hi(x, z, th):
        return x - (1.0 - z)

    def J_hi(x, z, th):
        return 0.5 * torch.sum(x ** 2) + 0.05 * torch.sum(th ** 2)

    x_hi_eq = 1.0 / (1.0 + a_diag * theta_hi.detach())
    z_hi_eq = a_diag * theta_hi.detach() * x_hi_eq
    # Exact analytical hypergradient: dJ/dth = 0.1*th - x* * (a_diag * x* / (1 + a_diag * th))
    g_exact_hi = 0.1 * theta_hi.detach() - (a_diag * (x_hi_eq ** 2)) / (1.0 + a_diag * theta_hi.detach())

    t0_i = time.perf_counter()
    engine_hi = DualTimescaleImplicitAdjoint(cg_max_iter=60, cg_tol=1e-6)
    g_impl_hi = engine_hi.compute_implicit_gradients(H_hi, F_hi, J_hi, z_hi_eq, x_hi_eq, theta_hi)
    t_impl_hi = time.perf_counter() - t0_i
    err_impl_hi = float((torch.norm(g_impl_hi - g_exact_hi) / torch.norm(g_exact_hi)).item())

    # Neumann K=5 with contraction factor (1 - beta * (1 + a_diag * th)) where beta = 0.2
    t0_n = time.perf_counter()
    beta_hi = 0.2
    J_map_hi = 1.0 - beta_hi * (1.0 + a_diag * theta_hi.detach())
    neu_sum = torch.zeros_like(theta_hi.detach())
    p_term = torch.ones_like(theta_hi.detach())
    for _ in range(5):
        neu_sum = neu_sum + p_term
        p_term = p_term * J_map_hi
    g_neu_hi = 0.1 * theta_hi.detach() - x_hi_eq * (beta_hi * a_diag * x_hi_eq * neu_sum)
    t_neu_hi = time.perf_counter() - t0_n
    err_neu_hi = float((torch.norm(g_neu_hi - g_exact_hi) / torch.norm(g_exact_hi)).item())

    # Unrolled T=10 starting from perturbed state x_0 = 0.5 * ones
    t0_u = time.perf_counter()
    th_u = theta_hi.detach().clone().requires_grad_(True)
    x_u_hi = torch.ones(1, d_hi) * 0.5
    for _ in range(10):
        x_u_hi = (1.0 - beta_hi) * x_u_hi + beta_hi * (1.0 - a_diag * th_u * x_u_hi)
    g_unr_hi = torch.autograd.grad(J_hi(x_u_hi, a_diag * th_u * x_u_hi, th_u), th_u)[0]
    t_unr_hi = time.perf_counter() - t0_u
    err_unr_hi = float((torch.norm(g_unr_hi - g_exact_hi) / torch.norm(g_exact_hi)).item())

    print(
        f"[High-Dim d={d_hi} Ill-Conditioned] Rel Error -> Implicit: {err_impl_hi:.2e} ({t_impl_hi*1e3:.2f} ms), "
        f"Neumann(K=5): {err_neu_hi:.2e}, Unrolled(T=10): {err_unr_hi:.2e}"
    )

    return {
        "fd_gradient_check_rel_err": fd_rel_err,
        "primary_naive_curve": all_naive_curves[0],
        "primary_neumann_curve": all_neumann_curves[0],
        "primary_unroll_curve": all_unroll_curves[0],
        "primary_impl_curve": all_impl_curves[0],
        "naive_final_mean": float(np.mean([c[-1] for c in all_naive_curves])),
        "naive_final_std": float(np.std([c[-1] for c in all_naive_curves])),
        "neumann_final_mean": float(np.mean([c[-1] for c in all_neumann_curves])),
        "neumann_final_std": float(np.std([c[-1] for c in all_neumann_curves])),
        "unroll_final_mean": float(np.mean([c[-1] for c in all_unroll_curves])),
        "unroll_final_std": float(np.std([c[-1] for c in all_unroll_curves])),
        "impl_final_mean": float(np.mean([c[-1] for c in all_impl_curves])),
        "impl_final_std": float(np.std([c[-1] for c in all_impl_curves])),
        "high_dim_benchmark": {
            "dim": d_hi,
            "implicit_rel_err": err_impl_hi,
            "implicit_time_ms": t_impl_hi * 1e3,
            "neumann_rel_err": err_neu_hi,
            "neumann_time_ms": t_neu_hi * 1e3,
            "unrolled_rel_err": err_unr_hi,
            "unrolled_time_ms": t_unr_hi * 1e3,
        },
    }


def export_exp2_artifacts(phase1: Dict, phase2: Dict) -> None:
    for target_dir in [get_output_dir(), get_output_dir("../utils/plot_generators/outputs")]:
        trajs = phase1["trajectories_by_h"]
        steps = len(trajs[0])
        with open(target_dir / "delay_trajectories.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "h0", "h3", "h6", "h9"])
            for s in range(steps):
                writer.writerow([s, f"{trajs[0][s]:.4f}", f"{trajs[3][s]:.4f}", f"{trajs[6][s]:.4f}", f"{trajs[9][s]:.4f}"])

        with open(target_dir / "implicit_adjoint_loss.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "naive_loss", "neumann_loss", "unroll_loss", "implicit_loss"])
            for ep, (nl, neul, unrl, il) in enumerate(
                zip(
                    phase2["primary_naive_curve"],
                    phase2["primary_neumann_curve"],
                    phase2["primary_unroll_curve"],
                    phase2["primary_impl_curve"],
                ),
                start=1,
            ):
                writer.writerow([ep, f"{nl:.4f}", f"{neul:.4f}", f"{unrl:.4f}", f"{il:.4f}"])

    summary = {
        "experiment": "exp2_delay_robustness",
        "phase1_delays": phase1["delay_records"],
        "phase1_sue_operator_delays": phase1["sue_operator_delays"],
        "phase1_kappa_sweep_h3": phase1["kappa_sweep_h3"],
        "phase2_implicit_adjoint": {
            "fd_gradient_check_rel_err": phase2["fd_gradient_check_rel_err"],
            "epoch15_naive_primary": phase2["primary_naive_curve"][-1],
            "epoch15_neumann_primary": phase2["primary_neumann_curve"][-1],
            "epoch15_unroll_primary": phase2["primary_unroll_curve"][-1],
            "epoch15_implicit_primary": phase2["primary_impl_curve"][-1],
            "epoch15_naive_mean": phase2["naive_final_mean"],
            "epoch15_naive_std": phase2["naive_final_std"],
            "epoch15_neumann_mean": phase2["neumann_final_mean"],
            "epoch15_neumann_std": phase2["neumann_final_std"],
            "epoch15_unroll_mean": phase2["unroll_final_mean"],
            "epoch15_unroll_std": phase2["unroll_final_std"],
            "epoch15_implicit_mean": phase2["impl_final_mean"],
            "epoch15_implicit_std": phase2["impl_final_std"],
            "high_dim_benchmark": phase2["high_dim_benchmark"],
        },
    }
    with open(get_output_dir() / "exp2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    cfg = load_config()
    seeds = list(range(42, 52))
    primary_seed = int(cfg.get("execution", {}).get("seed", 42))

    phase1 = run_delay_robustness_test(seed=primary_seed)
    phase2 = run_implicit_gradient_rectification_test(seeds=seeds)
    export_exp2_artifacts(phase1, phase2)


if __name__ == "__main__":
    main()
