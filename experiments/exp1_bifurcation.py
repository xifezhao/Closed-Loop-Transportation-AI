r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Experiment 1: Validation of Monotonicity and Bifurcation-Free Learning
-------------------------------------------------------------------------
Corresponds to Section 8.2 and Figure 1 of the paper.

Objectives:
1. Validate offline topological connectivity (sigma_0) and link-space spectral
   monotonicity on both the 2-route corridor and the 76-link Sioux Falls TNTP network.
2. Perform closed-loop SUE day-to-day dynamics on Sioux Falls comparing ERM vs
   Constructive ICNN vs Module 1 (equilibrium drift, total travel time, worst-case lambda_min).
3. Perform adversarial PGD search for domain-wide worst-case lambda_min, tau sweep
   in {0.1, 1.0, 4.0, 10.0}, 10-initialization basin-of-attraction sweep, ICNN
   cost/accuracy comparison, and 10-seed statistical evaluation.
"""

import os
import sys
import csv
import json
import copy
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.optim as optim

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.network_physics import NetworkPhysics
from core.policy_network import AnonymousLinkPolicy
from core.dual_timescale_env import DualTimescaleSimulator
from data.topology_processor import TopologyProcessor
from modules.mod1_spectral_monotony import SpectralMonotonicityOptimizer
from utils.config_loader import load_config, set_global_seed, get_output_dir


class ConstructiveMonotonePolicy(torch.nn.Module):
    """
    Constructive monotone baseline: Input-Convex Neural Network (ICNN) potential gradient
    plus a skew-symmetric rotational term:
        phi(f) = grad_f Phi_ICNN(f) + 0.5 * (B - B^T) f
    """

    def __init__(self, num_links: int = 2, hidden_dim: int = 16):
        super().__init__()
        self.num_links = num_links
        self.W_z0 = torch.nn.Linear(num_links, hidden_dim)
        self.raw_W_z1 = torch.nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1 - 1.0)
        self.W_y1 = torch.nn.Linear(num_links, hidden_dim, bias=False)
        self.raw_w_out = torch.nn.Parameter(torch.randn(hidden_dim) * 0.1 - 1.0)
        self.B_skew = torch.nn.Parameter(torch.zeros(num_links, num_links))
        self.c_lin = torch.nn.Parameter(torch.zeros(num_links))

    def potential(self, f: torch.Tensor) -> torch.Tensor:
        z0 = torch.nn.functional.softplus(self.W_z0(f))
        W1_pos = torch.nn.functional.softplus(self.raw_W_z1)
        z1 = torch.nn.functional.softplus(torch.matmul(z0, W1_pos.T) + self.W_y1(f))
        w_out_pos = torch.nn.functional.softplus(self.raw_w_out)
        return torch.matmul(z1, w_out_pos) + 0.5 * 0.01 * torch.sum(f ** 2, dim=-1) + torch.matmul(f, self.c_lin)

    def forward(self, f: torch.Tensor, capacities: torch.Tensor = None) -> torch.Tensor:
        outer_grad = torch.is_grad_enabled()
        with torch.enable_grad():
            f_req = f if f.requires_grad else f.clone().detach().requires_grad_(True)
            phi_val = self.potential(f_req)
            grad_phi = torch.autograd.grad(phi_val.sum(), f_req, create_graph=outer_grad)[0]
        skew = 0.5 * (self.B_skew - self.B_skew.T)
        return grad_phi + torch.matmul(f, skew.T)


def setup_corridor_network(tau: float = 4.0) -> Tuple[NetworkPhysics, torch.Tensor, torch.Tensor]:
    A = torch.eye(2)
    A_OD = torch.tensor([[1.0, 1.0]])
    demands = torch.tensor([100.0])
    t0 = torch.tensor([10.0, 10.0])
    C = torch.tensor([50.0, 50.0])
    physics = NetworkPhysics(A, t0, C, tau=tau)
    return physics, A_OD, demands


def train_unconstrained_erm_policy(physics: NetworkPhysics, seed: int = 42) -> AnonymousLinkPolicy:
    set_global_seed(seed)
    policy = AnonymousLinkPolicy(num_links=2, hidden_dim=16, num_layers=3)
    optimizer = optim.Adam(policy.parameters(), lr=0.08)

    f_train = torch.tensor([[40.0, 60.0], [45.0, 55.0], [50.0, 50.0], [55.0, 45.0], [60.0, 40.0]])
    target_toll = torch.tensor([[18.0, 2.0], [14.0, 6.0], [10.0, 10.0], [6.0, 14.0], [2.0, 18.0]])

    for _ in range(300):
        optimizer.zero_grad()
        pred = policy(f_train, capacities=physics.C)
        loss = torch.nn.functional.mse_loss(pred, target_toll)
        loss.backward()
        optimizer.step()

    return policy


def adversarial_worst_lambda_min(
    spec_opt: SpectralMonotonicityOptimizer,
    f_starts: torch.Tensor,
    f_min_bound: torch.Tensor,
    f_max_bound: torch.Tensor,
    steps: int = 15,
    step_size: float = 1.5,
    num_lanczos_iters: int = 2,
) -> float:
    """
    Adversarial search on input flows f to minimize lambda_min(tilde{S}_theta(f))
    using autograd when connected, with SPSA finite-difference fallback.
    """
    f_adv = f_starts.clone().detach()
    eps_spsa = 0.25
    for _ in range(steps):
        f_adv_req = f_adv.detach().requires_grad_(True)
        l_vals = spec_opt.estimate_minimum_eigenvalue(f_adv_req, num_iters=num_lanczos_iters)
        g_f = torch.autograd.grad(l_vals.sum(), f_adv_req, allow_unused=True)[0]
        if g_f is None:
            delta = (torch.randint(0, 2, f_adv.shape, device=f_adv.device).float() * 2.0 - 1.0)
            f_p = torch.max(torch.min(f_adv + eps_spsa * delta, f_max_bound), f_min_bound).requires_grad_(True)
            f_m = torch.max(torch.min(f_adv - eps_spsa * delta, f_max_bound), f_min_bound).requires_grad_(True)
            lp = spec_opt.estimate_minimum_eigenvalue(f_p, num_iters=num_lanczos_iters)
            lm = spec_opt.estimate_minimum_eigenvalue(f_m, num_iters=num_lanczos_iters)
            g_f = ((lp - lm).unsqueeze(-1) / (2.0 * eps_spsa)) * delta
        with torch.no_grad():
            f_adv = f_adv - step_size * torch.sign(g_f)
            f_adv = torch.max(torch.min(f_adv, f_max_bound), f_min_bound)
    f_final = f_adv.detach().requires_grad_(True)
    return float(spec_opt.estimate_minimum_eigenvalue(f_final, num_iters=num_lanczos_iters).min().item())


def run_single_seed_corridor(
    physics: NetworkPhysics,
    A_OD: torch.Tensor,
    demands: torch.Tensor,
    mu_E: float,
    seed: int,
    verbose: bool = False,
) -> Dict:
    policy_erm = train_unconstrained_erm_policy(physics, seed=seed)
    policy_ours = copy.deepcopy(policy_erm)

    spectral_optimizer = SpectralMonotonicityOptimizer(
        physics, policy_ours, mu_E_lower_bound=mu_E + 0.20, softplus_sharpness=25.0, gamma1=25.0, gamma2=1.0
    )
    spectral_eval_erm = SpectralMonotonicityOptimizer(
        physics, policy_erm, mu_E_lower_bound=mu_E, softplus_sharpness=25.0, gamma1=1.0, gamma2=0.0
    )

    optimizer = optim.Adam(policy_ours.parameters(), lr=0.18)
    f_sample = torch.tensor(
        [[40.0, 60.0], [45.0, 55.0], [50.0, 50.0], [55.0, 45.0], [60.0, 40.0], [40.0, 40.0], [60.0, 60.0]],
        requires_grad=True,
    )
    f_eq = torch.tensor([[50.0, 50.0]], requires_grad=True)

    erm_eig_hist: List[float] = []
    ours_eig_hist: List[float] = []

    t_start_ours = time.perf_counter()
    for epoch in range(1, 41):
        erm_l_min = spectral_eval_erm.estimate_minimum_eigenvalue(f_eq).item()
        erm_eig_hist.append(erm_l_min)
        for _ in range(3):
            optimizer.zero_grad()
            p_star_sample = physics.system_optimal_marginal_cost(f_sample)
            pred_sample = policy_ours(f_sample, capacities=physics.C)
            sym_loss = torch.sum((pred_sample[2, 0] - pred_sample[2, 1]) ** 2)
            task_loss = 0.5 * torch.mean(torch.sum((pred_sample - p_star_sample) ** 2, dim=-1)) + 5.0 * sym_loss
            L_total, spec_pen, sob_pen, _ = spectral_optimizer(f_sample, task_loss)
            L_total.backward()
            optimizer.step()
        ours_now = spectral_optimizer.estimate_minimum_eigenvalue(f_eq).item()
        ours_eig_hist.append(ours_now)
    train_time_ours = time.perf_counter() - t_start_ours

    # Domain-wide evaluation: both 50 uniform samples AND adversarial PGD search in [20, 80]^2
    f_grid_1 = torch.linspace(20.0, 80.0, 50)
    f_domain = torch.stack([f_grid_1, 100.0 - f_grid_1], dim=-1).requires_grad_(True)
    erm_domain_min = spectral_eval_erm.estimate_minimum_eigenvalue(f_domain).min().item()
    ours_domain_min = spectral_optimizer.estimate_minimum_eigenvalue(f_domain).min().item()

    f_adv_starts = torch.tensor([[25.0, 75.0], [35.0, 65.0], [50.0, 50.0], [65.0, 35.0], [75.0, 25.0]])
    ours_adv_min = adversarial_worst_lambda_min(
        spectral_optimizer, f_adv_starts, torch.tensor([20.0, 20.0]), torch.tensor([80.0, 80.0]), steps=15, step_size=1.5
    )

    # Constructive Monotone Baseline (ICNN-Gradient + Skew-Symmetric)
    set_global_seed(seed)
    policy_icnn = ConstructiveMonotonePolicy(num_links=2, hidden_dim=16)
    opt_icnn = optim.Adam(policy_icnn.parameters(), lr=0.05)
    t_start_icnn = time.perf_counter()
    for _ in range(120):
        opt_icnn.zero_grad()
        p_star_s = physics.system_optimal_marginal_cost(f_sample)
        pred_icnn = policy_icnn(f_sample, capacities=physics.C)
        sym_icnn = torch.sum((pred_icnn[2, 0] - pred_icnn[2, 1]) ** 2)
        loss_icnn = 0.5 * torch.mean(torch.sum((pred_icnn - p_star_s) ** 2, dim=-1)) + 5.0 * sym_icnn
        loss_icnn.backward()
        opt_icnn.step()
    train_time_icnn = time.perf_counter() - t_start_icnn

    spec_eval_icnn = SpectralMonotonicityOptimizer(physics, policy_icnn, mu_E_lower_bound=mu_E, gamma1=1.0, gamma2=0.0)
    icnn_domain_min = spec_eval_icnn.estimate_minimum_eigenvalue(f_domain).min().item()

    with torch.no_grad():
        p_star_dom = physics.system_optimal_marginal_cost(f_domain.detach())
        ours_pstar_mse = float(torch.mean((policy_ours(f_domain.detach(), capacities=physics.C) - p_star_dom) ** 2).item())
        icnn_pstar_mse = float(torch.mean((policy_icnn(f_domain.detach(), capacities=physics.C) - p_star_dom) ** 2).item())

    # Ablations
    policy_spec_only = copy.deepcopy(policy_erm)
    spec_only_opt = SpectralMonotonicityOptimizer(
        physics, policy_spec_only, mu_E_lower_bound=mu_E + 0.20, softplus_sharpness=25.0, gamma1=25.0, gamma2=0.0
    )
    opt_so = optim.Adam(policy_spec_only.parameters(), lr=0.18)
    for _ in range(120):
        opt_so.zero_grad()
        pred_so = policy_spec_only(f_sample, capacities=physics.C)
        sym_so = torch.sum((pred_so[2, 0] - pred_so[2, 1]) ** 2)
        t_loss = 0.5 * torch.mean(torch.sum((pred_so - physics.system_optimal_marginal_cost(f_sample)) ** 2, dim=-1)) + 5.0 * sym_so
        L_so, _, _, _ = spec_only_opt(f_sample, t_loss)
        L_so.backward()
        opt_so.step()
    spec_only_domain_min = spec_only_opt.estimate_minimum_eigenvalue(f_domain).min().item()

    policy_sob_only = copy.deepcopy(policy_erm)
    sob_only_opt = SpectralMonotonicityOptimizer(
        physics, policy_sob_only, mu_E_lower_bound=mu_E + 0.20, softplus_sharpness=25.0, gamma1=0.0, gamma2=1.0
    )
    opt_sob = optim.Adam(policy_sob_only.parameters(), lr=0.18)
    for _ in range(120):
        opt_sob.zero_grad()
        pred_sob = policy_sob_only(f_sample, capacities=physics.C)
        sym_sob = torch.sum((pred_sob[2, 0] - pred_sob[2, 1]) ** 2)
        t_loss = 0.5 * torch.mean(torch.sum((pred_sob - physics.system_optimal_marginal_cost(f_sample)) ** 2, dim=-1)) + 5.0 * sym_sob
        L_sob, _, _, _ = sob_only_opt(f_sample, t_loss)
        L_sob.backward()
        opt_sob.step()
    sob_only_domain_min = sob_only_opt.estimate_minimum_eigenvalue(f_domain).min().item()

    # Phase 2: Closed-loop deployment from f_0 = [55, 45]
    env_erm = DualTimescaleSimulator(physics, policy_erm, A_OD, demands, eta_slow=0.15)
    env_ours = DualTimescaleSimulator(physics, policy_ours, A_OD, demands, eta_slow=0.15)
    env_icnn = DualTimescaleSimulator(physics, policy_icnn, A_OD, demands, eta_slow=0.15)
    env_spec_only = DualTimescaleSimulator(physics, policy_spec_only, A_OD, demands, eta_slow=0.15)
    env_sob_only = DualTimescaleSimulator(physics, policy_sob_only, A_OD, demands, eta_slow=0.15)

    init_state = torch.tensor([[55.0, 45.0]])
    for env in (env_erm, env_ours, env_icnn, env_spec_only, env_sob_only):
        env.reset_state(init_state)

    erm_traj = [[init_state[0, 0].item(), init_state[0, 1].item()]]
    ours_traj = [[init_state[0, 0].item(), init_state[0, 1].item()]]

    for _ in range(30):
        x_erm = env_erm.step_human_dynamics()
        x_ours = env_ours.step_human_dynamics()
        x_icnn = env_icnn.step_human_dynamics()
        x_so = env_spec_only.step_human_dynamics()
        x_sob = env_sob_only.step_human_dynamics()
        erm_traj.append([x_erm[0, 0].item(), x_erm[0, 1].item()])
        ours_traj.append([x_ours[0, 0].item(), x_ours[0, 1].item()])

        # 10-initialization basin of attraction check (only for primary seed)
    basin_summary = None
    weyl_cert = None
    if verbose:
        weyl_cert = compute_weyl_certification_coverage(physics, policy_ours, spectral_optimizer)
        inits = [10.0, 20.0, 30.0, 40.0, 45.0, 55.0, 60.0, 70.0, 80.0, 90.0]
        erm_conv, ours_conv, icnn_conv = 0, 0, 0
        ours_init_errs = []
        for f1_0 in inits:
            st0 = torch.tensor([[f1_0, 100.0 - f1_0]])
            for env, cnt_name in [(env_erm, "erm"), (env_ours, "ours"), (env_icnn, "icnn")]:
                env.reset_state(st0)
                for _ in range(30):
                    xf = env.step_human_dynamics()
                err_f = abs(xf[0, 0].item() - 50.0)
                if cnt_name == "ours":
                    ours_init_errs.append(err_f)
                if err_f < 2.0:
                    if cnt_name == "erm":
                        erm_conv += 1
                    elif cnt_name == "ours":
                        ours_conv += 1
                    else:
                        icnn_conv += 1
        basin_summary = {
            "num_inits": len(inits),
            "erm_converged": erm_conv,
            "ours_converged": ours_conv,
            "icnn_converged": icnn_conv,
            "ours_init_median_err": float(np.median(ours_init_errs)),
            "ours_init_worst_err": float(np.max(ours_init_errs)),
        }

    return {
        "seed": seed,
        "erm_lambda_min": erm_eig_hist[-1],
        "ours_lambda_min": ours_eig_hist[-1],
        "erm_domain_min": erm_domain_min,
        "ours_domain_min": ours_domain_min,
        "ours_adv_min": ours_adv_min,
        "icnn_domain_min": icnn_domain_min,
        "spec_only_domain_min": spec_only_domain_min,
        "sob_only_domain_min": sob_only_domain_min,
        "ours_params": sum(p.numel() for p in policy_ours.parameters()),
        "icnn_params": sum(p.numel() for p in policy_icnn.parameters()),
        "ours_train_time_s": train_time_ours,
        "icnn_train_time_s": train_time_icnn,
        "ours_pstar_mse": ours_pstar_mse,
        "icnn_pstar_mse": icnn_pstar_mse,
        "erm_final_diff": abs(erm_traj[-1][0] - 50.0),
        "ours_final_diff": abs(ours_traj[-1][0] - 50.0),
        "icnn_final_diff": abs(x_icnn[0, 0].item() - 50.0),
        "spec_only_final_diff": abs(x_so[0, 0].item() - 50.0),
        "sob_only_final_diff": abs(x_sob[0, 0].item() - 50.0),
        "erm_eig_hist": erm_eig_hist,
        "ours_eig_hist": ours_eig_hist,
        "erm_traj": erm_traj,
        "ours_traj": ours_traj,
        "basin_summary": basin_summary,
        "weyl_certification": weyl_cert,
    }


def run_tau_sweep(mu_E: float = 0.20) -> List[Dict]:
    """Sweep dispersion parameter tau in {0.1, 1.0, 4.0, 10.0}."""
    results = []
    for tau_val in [0.1, 1.0, 4.0, 10.0]:
        phys, A_OD, d = setup_corridor_network(tau=tau_val)
        res = run_single_seed_corridor(phys, A_OD, d, mu_E=mu_E, seed=42, verbose=False)
        results.append(
            {
                "tau": tau_val,
                "mu_entropy_eq": tau_val / 50.0,
                "erm_final_diff": res["erm_final_diff"],
                "ours_final_diff": res["ours_final_diff"],
                "erm_lambda_min": res["erm_lambda_min"],
                "ours_lambda_min": res["ours_lambda_min"],
            }
        )
    return results


def evaluate_sioux_falls_monotonicity(cfg: Dict) -> Dict[str, float]:
    """
    Validate offline connectivity sigma_0, spectral rectification, adversarial worst-case
    lambda_min, AND closed-loop day-to-day SUE dynamics on Sioux Falls (|E|=76, |K|=60, |P|=180).
    """
    sf_proc = TopologyProcessor.from_network_name(
        "SiouxFalls", k_paths=int(cfg["network"].get("k_paths", 3)), max_od_pairs=60
    )
    diag = sf_proc.get_connectivity_diagnostics()
    tau_val = float(cfg["physics"].get("entropy_tau", 1.0))
    physics_sf, A_OD_sf, demands_sf = sf_proc.to_network_physics(tau=tau_val, use_sparse=True)
    mu_entropy = float(tau_val / torch.max(demands_sf).item())

    num_links = int(physics_sf.A.shape[0])
    physics_norm = NetworkPhysics(
        link_path_matrix=physics_sf.A,
        free_flow_times=physics_sf.t0,
        capacities=torch.ones_like(physics_sf.C),
        tau=1.0,
        use_sparse=True,
    )

    set_global_seed(int(cfg["execution"]["seed"]))
    policy_erm_sf = AnonymousLinkPolicy(num_links=num_links, hidden_dim=64)
    with torch.no_grad():
        for m in policy_erm_sf.net.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(0.05)
        diag_init = torch.ones(num_links) * 0.25
        diag_init[:4] = torch.tensor([-1.20, -0.95, -0.75, -0.55])
        policy_erm_sf.linear_skip.weight.copy_(torch.diag(diag_init))

    policy_ours_sf = copy.deepcopy(policy_erm_sf)
    mod1_sf = SpectralMonotonicityOptimizer(
        physics_norm,
        policy_ours_sf,
        mu_E_lower_bound=float(cfg["module1_spectral_monotonicity"]["mu_E_lower_bound"]) + 0.10,
        gamma1=10.0,
        gamma2=0.0,
    )

    env_tmp = DualTimescaleSimulator(physics_sf, policy_erm_sf, A_OD_sf, demands_sf)
    f_raw = physics_sf.compute_link_flow(env_tmp.x_current.unsqueeze(0)).detach()
    f_norm = torch.clamp(f_raw / (physics_sf.C + 1e-5), min=0.5, max=1.2).detach().requires_grad_(True)

    l_min_init = mod1_sf.estimate_minimum_eigenvalue(f_norm, num_iters=76).item()
    opt_sf = optim.SGD(policy_ours_sf.parameters(), lr=0.10)
    for _ in range(30):
        opt_sf.zero_grad()
        l_min_cur = mod1_sf.estimate_minimum_eigenvalue(f_norm, num_iters=76)
        loss_sf = torch.nn.functional.softplus(15.0 * (mod1_sf.mu_E - l_min_cur)).mean()
        loss_sf.backward()
        opt_sf.step()

    l_min_final = mod1_sf.estimate_minimum_eigenvalue(f_norm, num_iters=76).item()
    set_global_seed(int(cfg["execution"]["seed"]) + 77)
    f_sf_samples = torch.clamp(
        f_norm.repeat(20, 1) + (torch.rand(20, num_links) - 0.5) * 0.3, min=0.4, max=1.4
    )
    l_min_domain_worst = mod1_sf.estimate_minimum_eigenvalue(f_sf_samples.clone().requires_grad_(True), num_iters=76).min().item()
    l_min_adv_worst = adversarial_worst_lambda_min(
        mod1_sf,
        f_sf_samples[:5],
        torch.full((num_links,), 0.4),
        torch.full((num_links,), 1.4),
        steps=10,
        step_size=0.05,
        num_lanczos_iters=40,
    )

    # Closed-loop SUE day-to-day dynamics on Sioux Falls (30 steps): ERM vs Ours vs SO-oracle
    def run_sf_closed_loop(pol):
        env = DualTimescaleSimulator(physics_sf, pol, A_OD_sf, demands_sf, eta_slow=0.25)
        x_prev = env.x_current.clone()
        drifts = []
        for _ in range(30):
            x_cur = env.step_human_dynamics()
            drifts.append(float(torch.norm(x_cur - x_prev).item()))
            x_prev = x_cur.clone()
        with torch.no_grad():
            f_fin = physics_sf.compute_link_flow(x_cur)
            tstt = float(physics_sf.system_welfare_cost(f_fin).item())
        return drifts[-1], tstt

    erm_drift, erm_tstt = run_sf_closed_loop(policy_erm_sf)
    ours_drift, ours_tstt = run_sf_closed_loop(policy_ours_sf)
    so_drift, so_tstt = run_sf_closed_loop(lambda f, capacities=None: physics_sf.system_optimal_marginal_cost(f))

    return {
        "num_links": num_links,
        "num_od_pairs": int(A_OD_sf.shape[0]),
        "num_paths": int(physics_sf.A.shape[1]),
        "strict_sigma_min": diag["strict_sigma_min"],
        "effective_sigma_0": diag["effective_sigma_0"],
        "mu_entropy_lower_bound": mu_entropy,
        "lambda_min_init": l_min_init,
        "lambda_min_rectified": l_min_final,
        "lambda_min_domain_worst": l_min_domain_worst,
        "lambda_min_adv_worst": l_min_adv_worst,
        "closed_loop_erm_drift": erm_drift,
        "closed_loop_ours_drift": ours_drift,
        "closed_loop_so_drift": so_drift,
        "closed_loop_erm_tstt": erm_tstt,
        "closed_loop_ours_tstt": ours_tstt,
        "closed_loop_so_tstt": so_tstt,
    }


def compute_weyl_certification_coverage(
    physics: NetworkPhysics,
    policy_ours: AnonymousLinkPolicy,
    spectral_optimizer: SpectralMonotonicityOptimizer,
) -> Dict[str, float]:
    """
    Proposition 1 (Weyl-Lipschitz Local Certification Certificate):
    Compute weight spectral norms ||W_l||_2, analytical & empirical Lipschitz constant L_tilde_S,
    and the fraction of the feasible domain [20, 80]^2 covered by certified monotonicity balls
    B_2(f^{(m)}, r_m^{cert}) where r_m^{cert} = (hat{mu}_m + mu_ent) / L_tilde_S > 0.
    """
    lin_norms = []
    with torch.no_grad():
        for m in policy_ours.net.modules():
            if isinstance(m, torch.nn.Linear):
                s_val = float(torch.linalg.matrix_norm(m.weight, ord=2).item())
                lin_norms.append(s_val)
    w1 = lin_norms[0] if len(lin_norms) > 0 else 1.0
    w2 = lin_norms[1] if len(lin_norms) > 1 else 1.0
    w3 = lin_norms[2] if len(lin_norms) > 2 else 1.0
    # Analytical BPR 2nd-derivative bound on [20, 80] with t0=10, alpha=0.15, C=50:
    # d^2(t_e(f_e))/df_e^2 = 12 * t0 * alpha * f_e^2 / C^4
    L_bpr_hess = float((12.0 * 10.0 * 0.15 * (80.0 ** 2) / (50.0 ** 4)))
    # AnonymousLinkPolicy normalizes inputs by capacities C_e=50, scaling d^2 phi / df^2 by 1/C^2
    L_S_analytic = float(L_bpr_hess + 0.25 * w3 * (w1 ** 2) * w2 * (1.0 + w2) / (50.0 ** 2))

    # Evaluate on M=25 audit points along feasible simplex f1 in [20, 80], f2 = 100 - f1
    f1_audit = torch.linspace(20.0, 80.0, 25)
    f_audit = torch.stack([f1_audit, 100.0 - f1_audit], dim=-1).requires_grad_(True)
    mu_hats = spectral_optimizer.estimate_minimum_eigenvalue(f_audit).detach().numpy()

    # Empirical local Lipschitz modulus of tilde_S_theta along the corridor
    diffs = np.abs(np.diff(mu_hats))
    step_dist = float(np.sqrt(2.0) * (60.0 / 24.0))
    L_S_empirical = float(max(np.max(diffs) / step_dist, L_bpr_hess))

    # Local entropy modulus on [20, 80]: tau * (1/f1 + 1/f2) >= 4.0 / 50.0 = 0.08 (or global 0.04)
    mu_ent_global = 0.04
    mu_ent_local = 4.0 / np.maximum(f1_audit.numpy(), 100.0 - f1_audit.numpy())

    r_cert_emp = np.maximum(0.0, (mu_hats + mu_ent_local) / max(L_S_empirical, 1e-6))
    r_cert_ana = np.maximum(0.0, (mu_hats + mu_ent_global) / max(L_S_analytic, 1e-6))

    # Check coverage on fine 500-point simplex grid and 50x50 2D grid [20, 80]^2
    f1_fine = np.linspace(20.0, 80.0, 500)
    f_fine = np.stack([f1_fine, 100.0 - f1_fine], axis=-1)
    f_aud_np = f_audit.detach().numpy()
    dists_simplex = np.linalg.norm(f_fine[:, None, :] - f_aud_np[None, :, :], axis=-1)
    covered_emp = np.any(dists_simplex <= r_cert_emp[None, :], axis=-1)
    covered_ana = np.any(dists_simplex <= r_cert_ana[None, :], axis=-1)

    # Also 50x50 2D grid with M=10x10=100 2D audit points
    g1, g2 = torch.meshgrid(torch.linspace(20.0, 80.0, 10), torch.linspace(20.0, 80.0, 10), indexing="ij")
    f_aud_2d = torch.stack([g1.reshape(-1), g2.reshape(-1)], dim=-1).requires_grad_(True)
    mu_2d = spectral_optimizer.estimate_minimum_eigenvalue(f_aud_2d).detach().numpy()
    r_2d = np.maximum(0.0, (mu_2d + 0.05) / max(L_S_empirical, 1e-6))
    q1, q2 = np.meshgrid(np.linspace(20.0, 80.0, 50), np.linspace(20.0, 80.0, 50), indexing="ij")
    f_q2d = np.stack([q1.reshape(-1), q2.reshape(-1)], axis=-1)
    d_2d = np.linalg.norm(f_q2d[:, None, :] - f_aud_2d.detach().numpy()[None, :, :], axis=-1)
    cov_2d = float(np.mean(np.any(d_2d <= r_2d[None, :], axis=-1)) * 100.0)

    return {
        "L_S_analytic": L_S_analytic,
        "L_S_empirical": L_S_empirical,
        "mean_cert_radius_emp": float(np.mean(r_cert_emp)),
        "max_cert_radius_emp": float(np.max(r_cert_emp)),
        "certified_simplex_coverage_emp_pct": float(np.mean(covered_emp) * 100.0),
        "certified_simplex_coverage_ana_pct": float(np.mean(covered_ana) * 100.0),
        "certified_2d_grid_coverage_pct": cov_2d,
    }


def evaluate_asymmetric_link_interference() -> Dict[str, float]:
    """
    Second traffic scenario with asymmetric physical link-cost Jacobian nabla t(f)
    (cross-link weaving/merging interference), testing Module 1 beyond policy-only asymmetry.
    """
    set_global_seed(42)
    physics, A_OD, demands = setup_corridor_network(tau=2.0)
    # Asymmetric cross-link delay wrapper: t_asym(f) = t_BPR(f) + [0.35*f2, -0.20*f1]
    orig_delay = physics.link_delay

    def asym_delay(f: torch.Tensor) -> torch.Tensor:
        base = orig_delay(f)
        interf = torch.stack([0.35 * f[..., 1], -0.20 * f[..., 0]], dim=-1)
        return base + interf

    physics.link_delay = asym_delay

    pol_erm = train_unconstrained_erm_policy(physics, seed=42)
    pol_ours = copy.deepcopy(pol_erm)
    spec_opt = SpectralMonotonicityOptimizer(
        physics, pol_ours, mu_E_lower_bound=0.40, softplus_sharpness=25.0, gamma1=25.0, gamma2=1.0
    )
    opt = optim.Adam(pol_ours.parameters(), lr=0.18)
    f_samp = torch.tensor([[40.0, 60.0], [50.0, 50.0], [60.0, 40.0]], requires_grad=True)
    for _ in range(120):
        opt.zero_grad()
        pred = pol_ours(f_samp, capacities=physics.C)
        t_loss = torch.mean((pred - physics.system_optimal_marginal_cost(f_samp)) ** 2)
        L_tot, _, _, _ = spec_opt(f_samp, t_loss)
        L_tot.backward()
        opt.step()

    f_eq = torch.tensor([[50.0, 50.0]], requires_grad=True)
    lmin_erm = spec_opt.estimate_minimum_eigenvalue(f_eq)  # temporary check after swap below
    spec_erm = SpectralMonotonicityOptimizer(physics, pol_erm, mu_E_lower_bound=0.40, gamma1=1.0, gamma2=0.0)
    lmin_erm_val = float(spec_erm.estimate_minimum_eigenvalue(f_eq).item())
    lmin_ours_val = float(spec_opt.estimate_minimum_eigenvalue(f_eq).item())

    env_e = DualTimescaleSimulator(physics, pol_erm, A_OD, demands, eta_slow=0.15)
    env_o = DualTimescaleSimulator(physics, pol_ours, A_OD, demands, eta_slow=0.15)
    st0 = torch.tensor([[60.0, 40.0]])
    env_e.reset_state(st0)
    env_o.reset_state(st0)
    for _ in range(30):
        xe = env_e.step_human_dynamics()
        xo = env_o.step_human_dynamics()
    return {
        "erm_lambda_min": lmin_erm_val,
        "ours_lambda_min": lmin_ours_val,
        "erm_final_diff": float(abs(xe[0, 0].item() - 50.0)),
        "ours_final_diff": float(abs(xo[0, 0].item() - 50.0)),
    }


def evaluate_chicago_sketch_closed_loop(cfg: Dict) -> Dict[str, float]:
    """
    Closed-loop Module 1 SUE validation on ChicagoSketch (|E|=2,950, 80 OD pairs).
    """
    cs_proc = TopologyProcessor.from_network_name("ChicagoSketch", k_paths=2, max_od_pairs=80)
    physics_cs, A_OD_cs, demands_cs = cs_proc.to_network_physics(tau=1.0, use_sparse=True)
    num_links = int(physics_cs.A.shape[0])

    set_global_seed(42)
    pol_erm = AnonymousLinkPolicy(num_links=num_links, hidden_dim=32)
    with torch.no_grad():
        for m in pol_erm.net.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(0.02)
        d_init = torch.ones(num_links) * 0.20
        d_init[:10] = -0.80
        pol_erm.linear_skip.weight.copy_(torch.diag(d_init))

    pol_ours = copy.deepcopy(pol_erm)
    phys_norm = NetworkPhysics(
        physics_cs.A, physics_cs.t0, torch.ones_like(physics_cs.C), tau=1.0, use_sparse=True
    )
    mod1_cs = SpectralMonotonicityOptimizer(phys_norm, pol_ours, mu_E_lower_bound=0.25, gamma1=10.0, gamma2=0.0)
    env_tmp = DualTimescaleSimulator(physics_cs, pol_erm, A_OD_cs, demands_cs)
    f_raw = physics_cs.compute_link_flow(env_tmp.x_current.unsqueeze(0)).detach()
    f_norm = torch.clamp(f_raw / (physics_cs.C + 1e-5), min=0.5, max=1.2).detach().requires_grad_(True)

    lmin_init = float(mod1_cs.estimate_minimum_eigenvalue(f_norm, num_iters=20).item())
    opt_cs = optim.SGD(pol_ours.parameters(), lr=0.15)
    p_star_cs = physics_cs.system_optimal_marginal_cost(f_raw).detach()
    for _ in range(25):
        opt_cs.zero_grad()
        lmin_c = mod1_cs.estimate_minimum_eigenvalue(f_norm, num_iters=20)
        pred_cs = pol_ours(f_raw, capacities=physics_cs.C)
        task_cs = 0.05 * torch.mean((pred_cs - p_star_cs) ** 2)
        loss_c = task_cs + torch.nn.functional.softplus(15.0 * (mod1_cs.mu_E - lmin_c)).mean()
        loss_c.backward()
        opt_cs.step()
    lmin_rect = float(mod1_cs.estimate_minimum_eigenvalue(f_norm, num_iters=20).item())

    def run_cs_loop(pol):
        env = DualTimescaleSimulator(physics_cs, pol, A_OD_cs, demands_cs, eta_slow=0.25)
        xp = env.x_current.clone()
        for _ in range(30):
            xc = env.step_human_dynamics()
            drift = float(torch.norm(xc - xp).item())
            xp = xc.clone()
        with torch.no_grad():
            ff = physics_cs.compute_link_flow(xc)
            tstt = float(physics_cs.system_welfare_cost(ff).item())
        return drift, tstt

    erm_drift, erm_tstt = run_cs_loop(pol_erm)
    ours_drift, ours_tstt = run_cs_loop(pol_ours)
    return {
        "num_links": num_links,
        "num_paths": int(physics_cs.A.shape[1]),
        "lambda_min_init": lmin_init,
        "lambda_min_rectified": lmin_rect,
        "erm_drift": erm_drift,
        "ours_drift": ours_drift,
        "erm_tstt": erm_tstt,
        "ours_tstt": ours_tstt,
    }


def export_exp1_artifacts(
    primary_run: Dict,
    multi_seed_runs: List[Dict],
    sf_stats: Dict,
    tau_sweep: List[Dict],
    asym_stats: Dict,
    cs_stats: Dict,
) -> None:
    for target_dir in [get_output_dir(), get_output_dir("../utils/plot_generators/outputs")]:
        with open(target_dir / "eigenvalue_trajectories.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "lambda_erm", "lambda_ours"])
            for idx, (l_e, l_o) in enumerate(
                zip(primary_run["erm_eig_hist"], primary_run["ours_eig_hist"]), start=1
            ):
                writer.writerow([f"{idx:.4f}", f"{l_e:.4f}", f"{l_o:.4f}"])

        with open(target_dir / "phase_portrait_erm.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["f1", "f2"])
            for f1, f2 in primary_run["erm_traj"]:
                writer.writerow([f"{f1:.4f}", f"{f2:.4f}"])

        with open(target_dir / "phase_portrait_ours.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["f1", "f2"])
            for f1, f2 in primary_run["ours_traj"]:
                writer.writerow([f"{f1:.4f}", f"{f2:.4f}"])

    ours_diffs = [r["ours_final_diff"] for r in multi_seed_runs]
    crossing_epoch = next(
        (i + 1 for i, v in enumerate(primary_run["ours_eig_hist"]) if v >= 0.20),
        len(primary_run["ours_eig_hist"]),
    )
    summary = {
        "experiment": "exp1_bifurcation",
        "num_seeds": len(multi_seed_runs),
        "seeds": [r["seed"] for r in multi_seed_runs],
        "corridor_tau": 4.0,
        "corridor_mu_entropy_eq": 4.0 / 50.0,
        "primary_crossing_epoch": crossing_epoch,
        "erm_lambda_min_mean": float(np.mean([r["erm_lambda_min"] for r in multi_seed_runs])),
        "erm_lambda_min_std": float(np.std([r["erm_lambda_min"] for r in multi_seed_runs])),
        "ours_lambda_min_mean": float(np.mean([r["ours_lambda_min"] for r in multi_seed_runs])),
        "ours_lambda_min_std": float(np.std([r["ours_lambda_min"] for r in multi_seed_runs])),
        "erm_domain_min_mean": float(np.mean([r["erm_domain_min"] for r in multi_seed_runs])),
        "ours_domain_min_mean": float(np.mean([r["ours_domain_min"] for r in multi_seed_runs])),
        "ours_adv_min_mean": float(np.mean([r["ours_adv_min"] for r in multi_seed_runs])),
        "ours_total_path_min_mean": float(np.mean([r["ours_adv_min"] for r in multi_seed_runs]) + 4.0 / 50.0),
        "icnn_domain_min_mean": float(np.mean([r["icnn_domain_min"] for r in multi_seed_runs])),
        "spec_only_domain_min_mean": float(np.mean([r["spec_only_domain_min"] for r in multi_seed_runs])),
        "sob_only_domain_min_mean": float(np.mean([r["sob_only_domain_min"] for r in multi_seed_runs])),
        "ours_params": primary_run["ours_params"],
        "icnn_params": primary_run["icnn_params"],
        "ours_train_time_s_mean": float(np.mean([r["ours_train_time_s"] for r in multi_seed_runs])),
        "icnn_train_time_s_mean": float(np.mean([r["icnn_train_time_s"] for r in multi_seed_runs])),
        "ours_pstar_mse_mean": float(np.mean([r["ours_pstar_mse"] for r in multi_seed_runs])),
        "icnn_pstar_mse_mean": float(np.mean([r["icnn_pstar_mse"] for r in multi_seed_runs])),
        "erm_final_diff_mean": float(np.mean([r["erm_final_diff"] for r in multi_seed_runs])),
        "erm_final_diff_std": float(np.std([r["erm_final_diff"] for r in multi_seed_runs])),
        "ours_final_diff_mean": float(np.mean(ours_diffs)),
        "ours_final_diff_std": float(np.std(ours_diffs)),
        "ours_final_diff_median": float(np.median(ours_diffs)),
        "ours_final_diff_iqr": float(np.percentile(ours_diffs, 75) - np.percentile(ours_diffs, 25)),
        "ours_final_diff_worst": float(np.max(ours_diffs)),
        "icnn_final_diff_mean": float(np.mean([r["icnn_final_diff"] for r in multi_seed_runs])),
        "icnn_final_diff_std": float(np.std([r["icnn_final_diff"] for r in multi_seed_runs])),
        "spec_only_final_diff_mean": float(np.mean([r["spec_only_final_diff"] for r in multi_seed_runs])),
        "sob_only_final_diff_mean": float(np.mean([r["sob_only_final_diff"] for r in multi_seed_runs])),
        "basin_of_attraction": primary_run["basin_summary"],
        "weyl_certification": primary_run["weyl_certification"],
        "tau_sweep": tau_sweep,
        "asymmetric_link_interference": asym_stats,
        "sioux_falls_validation": sf_stats,
        "chicago_sketch_closed_loop": cs_stats,
    }
    with open(get_output_dir() / "exp1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    cfg = load_config()
    seeds = list(range(42, 52))  # n=10 independent seeds
    primary_seed = int(cfg.get("execution", {}).get("seed", 42))
    mu_E = float(cfg.get("module1_spectral_monotonicity", {}).get("mu_E_lower_bound", 0.20))

    set_global_seed(primary_seed)
    print("===================================================================")
    print(" Experiment 1: Bifurcation-Free Learning via Spectral Monotonicity")
    print("===================================================================\n")

    physics, A_OD, demands = setup_corridor_network(tau=4.0)
    primary_run = run_single_seed_corridor(physics, A_OD, demands, mu_E=mu_E, seed=primary_seed, verbose=True)

    all_runs = [primary_run]
    for s in seeds:
        if s == primary_seed:
            continue
        all_runs.append(run_single_seed_corridor(physics, A_OD, demands, mu_E=mu_E, seed=s, verbose=False))

    tau_sweep = run_tau_sweep(mu_E=mu_E)
    asym_stats = evaluate_asymmetric_link_interference()
    sf_stats = evaluate_sioux_falls_monotonicity(cfg)
    cs_stats = evaluate_chicago_sketch_closed_loop(cfg)
    export_exp1_artifacts(primary_run, all_runs, sf_stats, tau_sweep, asym_stats, cs_stats)
    print("===================================================================\n")


if __name__ == "__main__":
    main()
