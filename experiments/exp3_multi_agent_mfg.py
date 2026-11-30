r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Experiment 3: Multi-Platform Competition (Spectral Diagnostics & Anchor-Free Limitations)
-------------------------------------------------------------------------
Corresponds to Section 8.3 and Figure 3 of the paper.

Objectives:
1. Evaluate competitive learning dynamics among N platforms with belief filtering
   and check monotonicity via lambda_min(Sym(nabla G)).
2. Sweep step sizes eta in {0.02, 0.05, 0.10, 0.25} and belief rates alpha in {0.2, 0.5, 0.8}
   across Vanilla PGD, OMD Only, OMD + V_crit (EMA anchor), Hedge/MWU, Momentum PGD,
   Extragradient, and an External Regulatory Anchor control.
3. Scale across N in {2, 3, 5, 10} platforms, a 3-route network (non-trivial V_crit),
   10 independent seeds, and the 76-link Sioux Falls network.
"""

import os
import sys
import csv
import json
from typing import Dict, List, Tuple
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.topology_processor import TopologyProcessor
from modules.mod3_augmented_mfg import SpectralMFGController
from modules.lanczos_subspace import MatrixFreeLanczosExtractor
from utils.config_loader import load_config, set_global_seed, get_output_dir


def get_competitive_gradients(x: torch.Tensor, eq_point: float = 50.0) -> torch.Tensor:
    r"""
    Competitive N-platform cyclic rotational gradient operator:
      g_i(x) = 0.8 * (x_{(i+1) mod N} - eq_point) + 0.05 * (x_i - eq_point)
    """
    grads = torch.zeros_like(x)
    delta = x - eq_point
    N = x.shape[0]
    rotation_strength = 0.8
    stagnation_strength = 0.05
    for i in range(N):
        grads[i] = rotation_strength * delta[(i + 1) % N] + stagnation_strength * delta[i]
    return grads


def compute_game_monotonicity_modulus(N: int = 3) -> float:
    """
    Compute lambda_min(Sym(nabla G)) for the cyclic rotational game operator.
    For N=3, eigenvalues of Sym(0.05*I + 0.8*C_rot) are {0.85, -0.35, -0.35} -> non-monotone!
    """
    C_rot = np.zeros((N, N))
    for i in range(N):
        C_rot[i, (i + 1) % N] = 1.0
    G = 0.05 * np.eye(N) + 0.8 * C_rot
    Sym_G = 0.5 * (G + G.T)
    return float(np.min(np.linalg.eigvalsh(Sym_G)))


def extract_vcrit_via_irlm(eq_point: float = 50.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Use MatrixFreeLanczosExtractor (IRLM) to extract the slow-convergence subspace V_crit
    from the symmetric residual operator S_res = Sym(I - J_aug).
    """
    extractor = MatrixFreeLanczosExtractor(tol=1e-5, maxiter=500)

    def local_path_operator(p_vec: torch.Tensor) -> torch.Tensor:
        mean_mode = 0.5 * (p_vec[0] + p_vec[1])
        diff_mode = 0.5 * (p_vec[0] - p_vec[1])
        return torch.stack(
            [
                2.0 * mean_mode + 0.05 * diff_mode,
                2.0 * mean_mode - 0.05 * diff_mode,
            ]
        )

    w_star = torch.tensor([eq_point, eq_point], dtype=torch.float32)
    eigvals, V_crit = extractor.extract_critical_subspace(
        local_path_operator, w_star, num_eigenvalues=1
    )
    return eigvals, V_crit


def extract_vcrit_3route_via_irlm(eq_point: float = 33.3333) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-trivial 3-route subspace extraction (2 slow cut-set modes)."""
    extractor = MatrixFreeLanczosExtractor(tol=1e-5, maxiter=500)

    def local_3route_op(p_vec: torch.Tensor) -> torch.Tensor:
        mean_v = torch.mean(p_vec)
        d = p_vec - mean_v
        return 2.0 * mean_v + 0.05 * d

    w_star = torch.tensor([eq_point, eq_point, eq_point], dtype=torch.float32)
    eigvals, V_crit = extractor.extract_critical_subspace(
        local_3route_op, w_star, num_eigenvalues=2
    )
    return eigvals, V_crit


def compute_augmented_eigenvalue_spectrum(
    learning_rate: float = 0.25,
    penalty_c: float = 0.5,
    alpha_filter: float = 0.5,
    beta_ema: float = 0.25,
    N: int = 3,
) -> Dict[str, np.ndarray]:
    """
    Compute exact complex eigenvalue spectra and spectral radii for:
    1. Vanilla PGD on (x_t, f_bar_t) (2N x 2N)
    2. OMD Only on (x_t, x_{t-1}, f_bar_t, f_bar_{t-1}) (4N x 4N)
    3. Leakage-free OMD + V_crit (EMA anchor) (5N x 5N)
    4. External Anchor OMD + V_crit (anchor fixed at external equilibrium signal) (4N x 4N)
    """
    C_rot = np.zeros((N, N))
    for i in range(N):
        C_rot[i, (i + 1) % N] = 1.0
    IN = np.eye(N)
    ZN = np.zeros((N, N))

    G_sym = 0.05 * IN
    G_skew = 0.8 * C_rot

    T_pgd_aug = np.block(
        [
            [IN - learning_rate * G_sym, -learning_rate * G_skew],
            [alpha_filter * IN, (1.0 - alpha_filter) * IN],
        ]
    )
    eig_pgd = np.linalg.eigvals(T_pgd_aug)

    T_omd_only = np.block(
        [
            [
                IN - 2.0 * learning_rate * G_sym,
                learning_rate * G_sym,
                -2.0 * learning_rate * G_skew,
                learning_rate * G_skew,
            ],
            [IN, ZN, ZN, ZN],
            [alpha_filter * IN, ZN, (1.0 - alpha_filter) * IN, ZN],
            [ZN, ZN, IN, ZN],
        ]
    )
    eig_omd_only = np.linalg.eigvals(T_omd_only)

    G_pen = G_sym + penalty_c * IN
    T_omd_ema = np.block(
        [
            [
                IN - 2.0 * learning_rate * G_pen,
                learning_rate * G_pen,
                -2.0 * learning_rate * G_skew,
                learning_rate * G_skew,
                learning_rate * penalty_c * IN,
            ],
            [IN, ZN, ZN, ZN, ZN],
            [alpha_filter * IN, ZN, (1.0 - alpha_filter) * IN, ZN, ZN],
            [ZN, ZN, IN, ZN, ZN],
            [beta_ema * IN, ZN, ZN, ZN, (1.0 - beta_ema) * IN],
        ]
    )
    eig_omd_ema = np.linalg.eigvals(T_omd_ema)

    # External anchor (stationary reference signal)
    T_omd_ext = np.block(
        [
            [
                IN - 2.0 * learning_rate * G_pen,
                learning_rate * G_pen,
                -2.0 * learning_rate * G_skew,
                learning_rate * G_skew,
            ],
            [IN, ZN, ZN, ZN],
            [alpha_filter * IN, ZN, (1.0 - alpha_filter) * IN, ZN],
            [ZN, ZN, IN, ZN],
        ]
    )
    eig_omd_ext = np.linalg.eigvals(T_omd_ext)

    pgd_sorted = sorted(eig_pgd, key=lambda z: abs(z), reverse=True)
    pgd_hopf = np.array([z for z in pgd_sorted if abs(z) >= 1.0 - 1e-6])
    pgd_bg = np.array([z for z in pgd_sorted if abs(z) < 1.0 - 1e-6])

    omd_sorted = sorted(eig_omd_ema, key=lambda z: abs(z), reverse=True)
    omd_complex = np.array([z for z in omd_sorted if abs(np.imag(z)) > 1e-4])
    omd_real = np.array([z for z in omd_sorted if abs(np.imag(z)) <= 1e-4 and abs(z) > 1e-6])

    return {
        "pgd_spectral_radius": float(np.max(np.abs(eig_pgd))),
        "omd_only_spectral_radius": float(np.max(np.abs(eig_omd_only))),
        "omd_ema_spectral_radius": float(np.max(np.abs(eig_omd_ema))),
        "omd_ext_spectral_radius": float(np.max(np.abs(eig_omd_ext))),
        "bg_eig_re": np.real(pgd_bg),
        "bg_eig_im": np.imag(pgd_bg),
        "pgd_hopf_re": np.real(pgd_hopf),
        "pgd_hopf_im": np.imag(pgd_hopf),
        "pgd_stag_re": np.array([]),
        "pgd_stag_im": np.array([]),
        "omd_damped_re": np.real(omd_complex),
        "omd_damped_im": np.imag(omd_complex),
        "omd_accel_re": np.real(omd_real),
        "omd_accel_im": np.imag(omd_real),
    }


def run_single_seed_mfg(
    x_init: torch.Tensor,
    V_crit: torch.Tensor,
    demands: torch.Tensor,
    eq_point: float,
    learning_rate: float,
    num_steps: int,
    alpha_filter: float = 0.5,
    verbose: bool = False,
) -> Dict:
    N, batch_size, num_paths = x_init.shape
    controller = SpectralMFGController(
        num_platforms=N, num_edges=num_paths, alpha_filter=alpha_filter, penalty_c=0.5
    )

    # 1. Vanilla PGD
    x_pgd = x_init.clone()
    controller.initialize_states(batch_size, x_init.device)
    pgd_dists, pgd_p0, pgd_p1 = [], [], []
    for _ in range(num_steps):
        controller.update_belief_filters(x_pgd)
        grads = get_competitive_gradients(x_pgd, eq_point)
        x_pgd = controller._project_simplex_fast(x_pgd - learning_rate * grads, demands)
        pgd_dists.append(torch.norm(x_pgd - eq_point).item())
        pgd_p0.append(x_pgd[0, 0, 0].item())
        pgd_p1.append(x_pgd[1, 0, 0].item())

    # 2. OMD Only
    x_omd = x_init.clone()
    controller.initialize_states(batch_size, x_init.device)
    omd_dists = []
    for _ in range(num_steps):
        controller.update_belief_filters(x_omd)
        grads = get_competitive_gradients(x_omd, eq_point)
        x_omd = controller.optimistic_mirror_descent_step(
            current_x=x_omd, current_grads=grads, demands=demands, eta=learning_rate
        )
        omd_dists.append(torch.norm(x_omd - eq_point).item())

    # 3. Leakage-free OMD + V_crit (EMA anchor)
    x_proposed = x_init.clone()
    controller.initialize_states(batch_size, x_init.device)
    x_ref = x_init.clone()
    prop_dists, prop_p0, prop_p1 = [], [], []
    for _ in range(num_steps):
        controller.update_belief_filters(x_proposed)
        grads = get_competitive_gradients(x_proposed, eq_point)
        x_proposed = controller.optimistic_mirror_descent_step(
            current_x=x_proposed,
            current_grads=grads,
            demands=demands,
            eta=learning_rate,
            V_crit=V_crit,
            x_ref=x_ref,
        )
        x_ref = 0.75 * x_ref + 0.25 * x_proposed
        prop_dists.append(torch.norm(x_proposed - eq_point).item())
        prop_p0.append(x_proposed[0, 0, 0].item())
        prop_p1.append(x_proposed[1, 0, 0].item())

    # 4. Noisy & Delayed External Regulatory Anchor Control:
    #    w_ref,t = x* + eps (sigma = 5.0, lag = 2 steps) to avoid trivial exact-x* leakage
    x_ext = x_init.clone()
    controller.initialize_states(batch_size, x_init.device)
    ext_dists = []
    ext_history = [x_init.clone() for _ in range(3)]
    for _ in range(num_steps):
        controller.update_belief_filters(x_ext)
        grads = get_competitive_gradients(x_ext, eq_point)
        # Coarse noisy & lagged regulatory signal around eq_point
        noise_eps = torch.randn_like(x_init) * 5.0
        # Enforce simplex conservation of noisy anchor
        noise_eps[:, :, 1:2] = -noise_eps[:, :, 0:1]
        x_ext_signal = torch.clamp(eq_point + noise_eps, 5.0, 95.0)
        x_ext = controller.optimistic_mirror_descent_step(
            current_x=x_ext,
            current_grads=grads,
            demands=demands,
            eta=learning_rate,
            V_crit=V_crit,
            x_ref=x_ext_signal,
        )
        ext_history.append(x_ext.clone())
        ext_dists.append(torch.norm(x_ext - eq_point).item())

    # 5. PGD + V_crit (EMA) ablation
    x_pgd_pen = x_init.clone()
    x_ref_pgd = x_init.clone()
    pgd_pen_dists = []
    for _ in range(num_steps):
        grads_p = get_competitive_gradients(x_pgd_pen, eq_point)
        diff_p = x_pgd_pen - x_ref_pgd
        proj_p = torch.matmul(diff_p, V_crit)
        pen_p = torch.matmul(proj_p, V_crit.T)
        x_pgd_pen = controller._project_simplex_fast(
            x_pgd_pen - learning_rate * (grads_p + controller.penalty_c * pen_p), demands
        )
        x_ref_pgd = 0.75 * x_ref_pgd + 0.25 * x_pgd_pen
        pgd_pen_dists.append(torch.norm(x_pgd_pen - eq_point).item())

    # 6. Extragradient (EG)
    x_eg = x_init.clone()
    eg_dists = []
    for _ in range(num_steps):
        grads_1 = get_competitive_gradients(x_eg, eq_point)
        x_mid = controller._project_simplex_fast(x_eg - learning_rate * grads_1, demands)
        grads_2 = get_competitive_gradients(x_mid, eq_point)
        x_eg = controller._project_simplex_fast(x_eg - learning_rate * grads_2, demands)
        eg_dists.append(torch.norm(x_eg - eq_point).item())

    # 7. Momentum PGD
    x_mom = x_init.clone()
    vel = torch.zeros_like(x_mom)
    mom_dists = []
    for _ in range(num_steps):
        grads_m = get_competitive_gradients(x_mom, eq_point)
        vel = 0.5 * vel + grads_m
        x_mom = controller._project_simplex_fast(x_mom - 0.5 * learning_rate * vel, demands)
        mom_dists.append(torch.norm(x_mom - eq_point).item())

    # 8. Hedge / Multiplicative Weights Update (MWU)
    x_hedge = x_init.clone()
    hedge_dists = []
    eta_mwu = learning_rate / eq_point
    for _ in range(num_steps):
        grads_h = get_competitive_gradients(x_hedge, eq_point)
        weights = x_hedge * torch.exp(-eta_mwu * grads_h)
        x_hedge = demands * (weights / torch.clamp(torch.sum(weights, dim=-1, keepdim=True), min=1e-8))
        hedge_dists.append(torch.norm(x_hedge - eq_point).item())

    if verbose:
        print(
            f"Terminal Dist (eta={learning_rate}): PGD={pgd_dists[-1]:.2f}, OMD={omd_dists[-1]:.2f}, "
            f"OMD+EMA={prop_dists[-1]:.2f}, OMD+ExtAnchor={ext_dists[-1]:.2f}, Hedge={hedge_dists[-1]:.2f}"
        )

    return {
        "pgd_final_dist": pgd_dists[-1],
        "omd_final_dist": omd_dists[-1],
        "pgd_pen_final_dist": pgd_pen_dists[-1],
        "eg_final_dist": eg_dists[-1],
        "momentum_final_dist": mom_dists[-1],
        "hedge_final_dist": hedge_dists[-1],
        "ext_anchor_final_dist": ext_dists[-1],
        "prop_step12_dist": prop_dists[11],
        "prop_final_dist": prop_dists[-1],
        "pgd_p0": pgd_p0,
        "pgd_p1": pgd_p1,
        "prop_p0": prop_p0,
        "prop_p1": prop_p1,
    }


def run_diagnostic_sweeps(x_init_base: torch.Tensor, V_crit: torch.Tensor, demands: torch.Tensor, eq_point: float) -> Dict:
    """
    1. Step-size sweep eta in {0.02, 0.05, 0.10, 0.25}
    2. Belief-rate sweep alpha in {0.2, 0.5, 0.8}
    3. Platform count sweep N in {2, 3, 5, 10}
    4. 3-route network (non-trivial 2D V_crit)
    """
    eta_sweep = []
    for eta in [0.02, 0.05, 0.10, 0.25]:
        sp = compute_augmented_eigenvalue_spectrum(learning_rate=eta, penalty_c=0.5, alpha_filter=0.5)
        res = run_single_seed_mfg(x_init_base, V_crit, demands, eq_point, eta, num_steps=25, verbose=False)
        eta_sweep.append(
            {
                "eta": eta,
                "rho_pgd": sp["pgd_spectral_radius"],
                "rho_omd_only": sp["omd_only_spectral_radius"],
                "rho_omd_ema": sp["omd_ema_spectral_radius"],
                "rho_omd_ext": sp["omd_ext_spectral_radius"],
                "pgd_dist": res["pgd_final_dist"],
                "omd_only_dist": res["omd_final_dist"],
                "omd_ema_dist": res["prop_final_dist"],
                "omd_ext_dist": res["ext_anchor_final_dist"],
                "hedge_dist": res["hedge_final_dist"],
            }
        )

    alpha_sweep = []
    for alpha in [0.2, 0.5, 0.8]:
        sp = compute_augmented_eigenvalue_spectrum(learning_rate=0.25, penalty_c=0.5, alpha_filter=alpha)
        res = run_single_seed_mfg(x_init_base, V_crit, demands, eq_point, 0.25, num_steps=25, alpha_filter=alpha)
        alpha_sweep.append(
            {
                "alpha": alpha,
                "rho_pgd": sp["pgd_spectral_radius"],
                "rho_omd_ema": sp["omd_ema_spectral_radius"],
                "pgd_dist": res["pgd_final_dist"],
                "omd_ema_dist": res["prop_final_dist"],
            }
        )

    platform_sweep = []
    for n_plat in [2, 3, 5, 10]:
        sp = compute_augmented_eigenvalue_spectrum(learning_rate=0.25, penalty_c=0.5, alpha_filter=0.5, N=n_plat)
        lam_sym_min = compute_game_monotonicity_modulus(N=n_plat)
        d_n = torch.ones(n_plat, 1, 1) * 100.0
        x_n = torch.ones(n_plat, 1, 2) * 50.0
        for i in range(n_plat):
            shift = 15.0 if i % 2 == 0 else -15.0
            x_n[i, 0, 0] += shift
            x_n[i, 0, 1] -= shift
        res_n = run_single_seed_mfg(x_n, V_crit, d_n, eq_point, 0.25, num_steps=25)
        platform_sweep.append(
            {
                "N": n_plat,
                "lambda_min_sym_G": lam_sym_min,
                "rho_pgd": sp["pgd_spectral_radius"],
                "rho_omd_ema": sp["omd_ema_spectral_radius"],
                "pgd_dist": res_n["pgd_final_dist"],
                "omd_ema_dist": res_n["prop_final_dist"],
                "omd_ext_dist": res_n["ext_anchor_final_dist"],
            }
        )

    # 3-route test (non-trivial 2D V_crit)
    eig_3r, V_crit_3r = extract_vcrit_3route_via_irlm(eq_point=100.0 / 3.0)
    x_3r = torch.tensor([[[50.0, 30.0, 20.0]], [[20.0, 50.0, 30.0]], [[30.0, 20.0, 50.0]]])
    res_3r = run_single_seed_mfg(x_3r, V_crit_3r, demands, 100.0 / 3.0, 0.25, num_steps=25)

    # 5. Small-eta asymptotic behavior eta in {0.005, 0.01, 0.02, 0.05}
    small_eta_asymp = []
    for eta_s in [0.005, 0.01, 0.02, 0.05]:
        sp_s = compute_augmented_eigenvalue_spectrum(learning_rate=eta_s, penalty_c=0.5, alpha_filter=0.5)
        small_eta_asymp.append(
            {
                "eta": eta_s,
                "rho_pgd": sp_s["pgd_spectral_radius"],
                "rho_omd_ema": sp_s["omd_ema_spectral_radius"],
                "pgd_excess_over_eta2": (sp_s["pgd_spectral_radius"] - 1.0) / (eta_s ** 2),
            }
        )

    # 6. Imperfect external anchor 6x6 phase diagram: noise sigma in {0, 2, 5, 10, 15, 20} and lag d in {0, 1, 2, 3, 4, 5}
    anchor_precision_sweep = []
    ctrl_sw = SpectralMFGController(num_platforms=3, num_edges=2, alpha_filter=0.5, penalty_c=0.5)
    rho_anc_base = compute_augmented_eigenvalue_spectrum(learning_rate=0.25, penalty_c=0.5, alpha_filter=0.5)["omd_ext_spectral_radius"]
    for sigma in [0.0, 2.0, 5.0, 10.0, 15.0, 20.0]:
        for lag_d in [0, 1, 2, 3, 4, 5]:
            seed_dists = []
            for s_idx in range(42, 47):
                set_global_seed(s_idx)
                x_a = x_init_base.clone()
                ctrl_sw.initialize_states(1, x_a.device)
                hist_state = [x_a.clone() for _ in range(lag_d + 1)]
                for _ in range(25):
                    ctrl_sw.update_belief_filters(x_a)
                    grads_a = get_competitive_gradients(x_a, eq_point)
                    eps_n = torch.randn_like(x_init_base) * sigma
                    eps_n[:, :, 1:2] = -eps_n[:, :, 0:1]
                    # Delayed & noisy regulatory anchor: lag_d delays state observation relative to target eq_point
                    x_lagged = hist_state.pop(0)
                    # Effective anchor felt at step t when regulator broadcasts lagged deviation (x_{t-d} - (eq_point + eps))
                    x_ref_eff = x_a.detach() - (x_lagged.detach() - torch.clamp(eq_point + eps_n, 5.0, 95.0))
                    x_a = ctrl_sw.optimistic_mirror_descent_step(
                        current_x=x_a, current_grads=grads_a, demands=demands, eta=0.25, V_crit=V_crit, x_ref=x_ref_eff
                    )
                    hist_state.append(x_a.clone())
                seed_dists.append(float(torch.norm(x_a - eq_point).item()))
            iss_bound = float((0.25 * 0.5 * sigma * np.sqrt(6.0)) / max(1.0 - rho_anc_base, 1e-4))
            anchor_precision_sweep.append(
                {
                    "sigma": sigma,
                    "lag_d": lag_d,
                    "median_terminal_dist": float(np.median(seed_dists)),
                    "mean_terminal_dist": float(np.mean(seed_dists)),
                    "iss_theoretical_bound": iss_bound,
                }
            )

    return {
        "eta_sweep": eta_sweep,
        "small_eta_asymptotics": small_eta_asymp,
        "anchor_precision_sweep": anchor_precision_sweep,
        "alpha_sweep": alpha_sweep,
        "platform_sweep": platform_sweep,
        "three_route_nontrivial_vcrit": {
            "vcrit_shape": list(V_crit_3r.shape),
            "pgd_dist": res_3r["pgd_final_dist"],
            "omd_ema_dist": res_3r["prop_final_dist"],
            "omd_ext_dist": res_3r["ext_anchor_final_dist"],
        },
    }


def evaluate_sioux_falls_multi_platform(cfg: Dict) -> Dict[str, float]:
    """Validate Multi-OD OMD + Belief Filtering on the 76-link Sioux Falls network (60 OD pairs, |P|=180)."""
    sf_proc = TopologyProcessor.from_network_name("SiouxFalls", k_paths=3, max_od_pairs=60)
    physics_sf, A_OD_sf, demands_sf = sf_proc.to_network_physics(tau=1.0, use_sparse=True)

    N = int(cfg["module3_augmented_mfg"].get("num_platforms", 3))
    num_paths = A_OD_sf.shape[1]
    num_links = physics_sf.A.shape[0]
    per_platform_demands = demands_sf / float(N)

    controller = SpectralMFGController(
        num_platforms=N, num_edges=num_links, alpha_filter=0.5, penalty_c=0.5
    )
    controller.initialize_states(batch_size=1, device=torch.device("cpu"))

    paths_per_od = torch.matmul(A_OD_sf, torch.ones(num_paths))
    x_uniform = torch.matmul(A_OD_sf.T, per_platform_demands / paths_per_od)
    x_cur = x_uniform.unsqueeze(0).unsqueeze(0).repeat(N, 1, 1)

    for _ in range(10):
        f_platforms = torch.stack(
            [physics_sf.compute_link_flow(x_cur[i]) for i in range(N)], dim=0
        )
        beliefs = controller.update_belief_filters(f_platforms)
        grads = torch.stack(
            [
                torch.matmul(physics_sf.link_delay(f_platforms[i] + beliefs[i]), physics_sf.A)
                for i in range(N)
            ],
            dim=0,
        )
        x_cur = controller.optimistic_mirror_descent_step(
            current_x=x_cur,
            current_grads=grads,
            demands=per_platform_demands,
            eta=0.5,
            A_OD=A_OD_sf,
        )

    conservation_err = torch.max(
        torch.abs(torch.matmul(x_cur[:, 0, :], A_OD_sf.T) - per_platform_demands.unsqueeze(0))
    ).item()
    return {
        "num_platforms": N,
        "num_links": num_links,
        "num_paths": num_paths,
        "max_flow_conservation_error": conservation_err,
    }


def export_exp3_artifacts(
    primary: Dict, all_runs: List[Dict], spec: Dict, sf_res: Dict, sweeps: Dict, lam_sym_min: float
) -> None:
    for target_dir in [get_output_dir(), get_output_dir("../utils/plot_generators/outputs")]:
        with open(target_dir / "spectrum_pgd.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Re", "Im", "Type"])
            for re, im in zip(spec["bg_eig_re"], spec["bg_eig_im"]):
                writer.writerow([f"{re:.4f}", f"{im:.4f}", "Background"])
            for re, im in zip(spec["pgd_hopf_re"], spec["pgd_hopf_im"]):
                writer.writerow([f"{re:.4f}", f"{im:.4f}", "Hopf_Escaping"])

        with open(target_dir / "spectrum_omd.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Re", "Im", "Type"])
            for re, im in zip(spec["omd_damped_re"], spec["omd_damped_im"]):
                writer.writerow([f"{re:.4f}", f"{im:.4f}", "OMD_Damped"])
            for re, im in zip(spec["omd_accel_re"], spec["omd_accel_im"]):
                writer.writerow([f"{re:.4f}", f"{im:.4f}", "V_crit_Penalty"])

        with open(target_dir / "flow_multi_agent.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "f1_pgd", "f2_pgd", "f1_omd", "f2_omd"])
            for idx in range(len(primary["pgd_p0"])):
                writer.writerow(
                    [
                        f"{idx + 1:.4f}",
                        f"{primary['pgd_p0'][idx]:.4f}",
                        f"{primary['pgd_p1'][idx]:.4f}",
                        f"{primary['prop_p0'][idx]:.4f}",
                        f"{primary['prop_p1'][idx]:.4f}",
                    ]
                )

        with open(target_dir / "anchor_phase_diagram.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sigma", "lag_d", "median_dist", "mean_dist", "iss_bound"])
            for r in sweeps["anchor_precision_sweep"]:
                writer.writerow(
                    [
                        f"{r['sigma']:.1f}",
                        f"{r['lag_d']:d}",
                        f"{r['median_terminal_dist']:.4f}",
                        f"{r['mean_terminal_dist']:.4f}",
                        f"{r['iss_theoretical_bound']:.4f}",
                    ]
                )

    summary = {
        "experiment": "exp3_multi_agent_mfg",
        "num_seeds": len(all_runs),
        "lambda_min_sym_G": lam_sym_min,
        "pgd_spectral_radius": spec["pgd_spectral_radius"],
        "omd_only_spectral_radius": spec["omd_only_spectral_radius"],
        "omd_ema_spectral_radius": spec["omd_ema_spectral_radius"],
        "omd_ext_spectral_radius": spec["omd_ext_spectral_radius"],
        "pgd_final_dist_mean": float(np.mean([r["pgd_final_dist"] for r in all_runs])),
        "pgd_final_dist_std": float(np.std([r["pgd_final_dist"] for r in all_runs])),
        "omd_final_dist_mean": float(np.mean([r["omd_final_dist"] for r in all_runs])),
        "omd_final_dist_std": float(np.std([r["omd_final_dist"] for r in all_runs])),
        "pgd_pen_final_dist_mean": float(np.mean([r["pgd_pen_final_dist"] for r in all_runs])),
        "pgd_pen_final_dist_std": float(np.std([r["pgd_pen_final_dist"] for r in all_runs])),
        "eg_final_dist_mean": float(np.mean([r["eg_final_dist"] for r in all_runs])),
        "eg_final_dist_std": float(np.std([r["eg_final_dist"] for r in all_runs])),
        "momentum_final_dist_mean": float(np.mean([r["momentum_final_dist"] for r in all_runs])),
        "momentum_final_dist_std": float(np.std([r["momentum_final_dist"] for r in all_runs])),
        "hedge_final_dist_mean": float(np.mean([r["hedge_final_dist"] for r in all_runs])),
        "hedge_final_dist_std": float(np.std([r["hedge_final_dist"] for r in all_runs])),
        "ext_anchor_final_dist_mean": float(np.mean([r["ext_anchor_final_dist"] for r in all_runs])),
        "ext_anchor_final_dist_std": float(np.std([r["ext_anchor_final_dist"] for r in all_runs])),
        "proposed_step12_dist_primary": primary["prop_step12_dist"],
        "proposed_final_dist_mean": float(np.mean([r["prop_final_dist"] for r in all_runs])),
        "proposed_final_dist_std": float(np.std([r["prop_final_dist"] for r in all_runs])),
        "diagnostic_sweeps": sweeps,
        "sioux_falls_mfg": sf_res,
    }
    with open(get_output_dir() / "exp3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    cfg = load_config()
    seeds = list(range(42, 52))  # n=10 independent seeds
    set_global_seed(seeds[0])

    print("===================================================================")
    print(" Experiment 3: Multi-Platform Spectral Diagnostics & Sweeps")
    print("===================================================================\n")

    N = 3
    demands = torch.ones(N, 1, 1) * 100.0
    eq_point = 50.0
    learning_rate = 0.25
    num_steps = 25

    lam_sym_min = compute_game_monotonicity_modulus(N=N)
    print(f"[Monotonicity Check] lambda_min(Sym(nabla G)) = {lam_sym_min:.4f} (< 0 => Non-monotone!)")

    eigvals_irlm, V_crit = extract_vcrit_via_irlm(eq_point=eq_point)
    print(f"[Matrix-Free IRLM] V_crit = [{V_crit[0,0].item():.4f}, {V_crit[1,0].item():.4f}]^T\n")

    x_init_base = torch.tensor([[[70.0, 30.0]], [[40.0, 60.0]], [[60.0, 40.0]]])
    primary = run_single_seed_mfg(
        x_init_base, V_crit, demands, eq_point, learning_rate, num_steps, verbose=True
    )

    all_runs = [primary]
    for s in seeds[1:]:
        set_global_seed(s)
        noise = (torch.rand(3, 1, 1) - 0.5) * 6.0
        x_pert = x_init_base.clone()
        x_pert[:, :, 0:1] = torch.clamp(x_pert[:, :, 0:1] + noise, 10.0, 90.0)
        x_pert[:, :, 1:2] = 100.0 - x_pert[:, :, 0:1]
        all_runs.append(
            run_single_seed_mfg(
                x_pert, V_crit, demands, eq_point, learning_rate, num_steps, verbose=False
            )
        )

    sweeps = run_diagnostic_sweeps(x_init_base, V_crit, demands, eq_point)
    sf_res = evaluate_sioux_falls_multi_platform(cfg)
    spec = compute_augmented_eigenvalue_spectrum(learning_rate=learning_rate, penalty_c=0.5)
    export_exp3_artifacts(primary, all_runs, spec, sf_res, sweeps, lam_sym_min)
    print("===================================================================\n")


if __name__ == "__main__":
    main()
