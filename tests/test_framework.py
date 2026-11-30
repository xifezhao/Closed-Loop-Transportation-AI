"""
Comprehensive Unit & Mathematical Fidelity Test Suite
=========================================================================
Covers all 4 theoretical modules, physical network operators, TNTP topology
parsing, configuration loading, and multi-OD conservation invariants.

Compatible with both standard `python3 -m unittest discover -s tests` and `pytest`.
"""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.network_physics import NetworkPhysics
from core.policy_network import AnonymousLinkPolicy
from core.dual_timescale_env import DualTimescaleSimulator
from data.topology_processor import TopologyProcessor
from modules.mod1_spectral_monotony import SpectralMonotonicityOptimizer
from modules.hutchinson_trace import HutchinsonTraceEstimator
from modules.mod2_implicit_adjoint import DualTimescaleImplicitAdjoint
from modules.delay_lk_bounds import DelayRobustStepController
from modules.mod3_augmented_mfg import SpectralMFGController
from modules.optimistic_mirror import OptimisticMirrorDescent
from modules.lanczos_subspace import MatrixFreeLanczosExtractor
from modules.mod4_minimax_welfare import MinimaxWelfareOptimizer
from modules.variational_gap import VariationalGapEvaluator
from utils.math_utils import SparseTensorUtils, NumericalSafeOps
from utils.config_loader import load_config, set_global_seed


class TestClosedLoopFramework(unittest.TestCase):
    def setUp(self):
        set_global_seed(42)

    def test_config_loader_and_validation(self):
        cfg_sf = load_config("sioux_falls")
        cfg_ch = load_config("chicago")
        self.assertEqual(cfg_sf["network"]["name"], "SiouxFalls")
        self.assertEqual(cfg_ch["network"]["name"], "ChicagoSketch")
        self.assertGreaterEqual(cfg_sf["module4_minimax_welfare"]["lambda_penalty"], 1.0)
        self.assertTrue(os.path.isdir(cfg_sf["network"]["resolved_data_dir"]))
        self.assertTrue(os.path.isdir(cfg_ch["network"]["resolved_data_dir"]))

    def test_network_physics_and_pigouvian_identity(self):
        r"""
        Verify Section 7.1 identity:
        \nabla J(f) = t(f) + p^*(f), so t(f) + \phi_\theta(f) = \nabla J(f) + (\phi_\theta(f) - p^*(f)).
        """
        A = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        t0 = torch.tensor([10.0, 15.0])
        C = torch.tensor([100.0, 150.0])
        physics = NetworkPhysics(A, t0, C, tau=0.5, use_sparse=True)

        x = torch.tensor([[20.0, 30.0, 50.0], [10.0, 60.0, 30.0]], requires_grad=True)
        f = physics.compute_link_flow(x)
        t_f = physics.link_delay(f)
        p_star = physics.system_optimal_marginal_cost(f, externality_only=True)
        grad_J_analytical = physics.system_total_marginal_cost(f)

        # Autograd check: \nabla_f (f^T t(f)) == t(f) + p^*(f)
        f_var = f.detach().clone().requires_grad_(True)
        J_val = physics.system_welfare_cost(f_var).sum()
        grad_J_autograd = torch.autograd.grad(J_val, f_var)[0]

        self.assertTrue(torch.allclose(t_f + p_star, grad_J_analytical, atol=1e-5))
        self.assertTrue(torch.allclose(grad_J_autograd, grad_J_analytical, atol=1e-4))

    def test_tntp_topology_processor_sioux_falls_and_chicago(self):
        sf_proc = TopologyProcessor.from_network_name("SiouxFalls", k_paths=2, max_od_pairs=40)
        A_sf, A_OD_sf = sf_proc.build_incidence_matrices()
        self.assertEqual(A_sf.shape[0], 76)
        self.assertEqual(A_OD_sf.shape[0], 40)
        sigma_0_sf = sf_proc.compute_effective_connectivity()
        self.assertGreater(sigma_0_sf, 0.0)

        ch_proc = TopologyProcessor.from_network_name("ChicagoSketch", k_paths=2, max_od_pairs=25)
        A_ch, A_OD_ch = ch_proc.build_incidence_matrices()
        self.assertEqual(A_ch.shape[0], 2950)
        self.assertEqual(A_OD_ch.shape[0], 25)
        sigma_0_ch = ch_proc.compute_effective_connectivity()
        self.assertGreater(sigma_0_ch, 0.0)

    def test_module1_adaptive_shift_minimum_eigenvalue(self):
        """
        Verify that Module 1's adaptive-shift power iteration matches exact eigvalsh
        even when the spectral radius exceeds 20.
        """
        A = torch.eye(3)
        t0 = torch.tensor([10.0, 12.0, 15.0])
        C = torch.tensor([50.0, 50.0, 50.0])
        physics = NetworkPhysics(A, t0, C)
        policy = AnonymousLinkPolicy(num_links=3, hidden_dim=16)
        # Scale weights so spectral radius is large
        with torch.no_grad():
            policy.net[-1].weight.mul_(25.0)

        mod1 = SpectralMonotonicityOptimizer(physics, policy, mu_E_lower_bound=0.2)
        f_sample = torch.tensor([[60.0, 40.0, 50.0]], requires_grad=True)

        est_lmin = mod1.estimate_minimum_eigenvalue(f_sample, num_iters=25).item()

        # Exact Jacobian of t(f) + phi(f)
        def total_cost_fn(f_in):
            return physics.link_delay(f_in) + policy(f_in, capacities=physics.C)

        J_exact = torch.autograd.functional.jacobian(total_cost_fn, f_sample.squeeze(0))
        S_exact = 0.5 * (J_exact + J_exact.T)
        true_lmin = torch.linalg.eigvalsh(S_exact)[0].item()

        self.assertAlmostEqual(est_lmin, true_lmin, places=2)

    def test_module2_nonsymmetric_implicit_adjoint(self):
        """
        Verify that DualTimescaleImplicitAdjoint solves non-symmetric systems accurately
        and matches the exact analytical total derivative dJ_meta / dtheta.
        """
        engine = DualTimescaleImplicitAdjoint(cg_max_iter=30, cg_tol=1e-7)
        # Strongly non-symmetric invertible matrix M
        M = torch.tensor([[3.0, 2.0, -1.0], [-2.0, 4.0, 1.5], [0.5, -1.0, 2.5]])

        def H_func(x, z, theta):
            return torch.matmul(z, M.T) - theta * x

        def F_func(x, z, theta):
            return x - (5.0 - z)

        def J_meta_func(x, z, theta):
            return 0.5 * torch.sum(x ** 2) + 0.25 * torch.sum(z ** 2) + 0.1 * torch.sum(theta ** 2)

        theta = torch.tensor([[0.4, 0.6, 0.2]], requires_grad=True)
        # Solve exact equilibrium for given theta:
        # M z = diag(theta) x and x = 5 - z => (M + diag(theta)) z = 5 * theta
        A_sys = M + torch.diag(theta.squeeze(0))
        rhs = 5.0 * theta.squeeze(0)
        z_eq = torch.linalg.solve(A_sys, rhs).unsqueeze(0)
        x_eq = 5.0 - z_eq
        loss_exact = J_meta_func(x_eq, z_eq, theta)
        grad_exact = torch.autograd.grad(loss_exact, theta)[0]

        grad_implicit = engine.compute_implicit_gradients(
            H_func, F_func, J_meta_func, z_eq.detach(), x_eq.detach(), theta.detach()
        )
        self.assertTrue(torch.allclose(grad_implicit, grad_exact, atol=1e-4))

    def test_module3_multi_od_simplex_and_irlm(self):
        A_OD = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        demands = torch.tensor([100.0, 200.0])
        controller = SpectralMFGController(num_platforms=2, num_edges=4)

        v = torch.tensor([[[120.0, -30.0, 50.0, 180.0]], [[-10.0, 80.0, 250.0, -20.0]]])
        proj = controller._project_simplex_fast(v, demands, A_OD=A_OD)

        # Non-negativity
        self.assertTrue(torch.all(proj >= 0.0))
        # Per-OD conservation
        od_sums = torch.matmul(proj[:, 0, :], A_OD.T)
        expected = demands.unsqueeze(0).expand(2, 2)
        self.assertTrue(torch.allclose(od_sums, expected, atol=1e-4))

        # IRLM subspace extraction accuracy
        extractor = MatrixFreeLanczosExtractor(tol=1e-5)
        diag_vals = torch.tensor([-0.4, 0.1, 0.5, 1.2, 2.0, 3.0])
        S_mat = torch.diag(diag_vals)
        eigvals, _ = extractor.extract_critical_subspace(
            lambda w: torch.matmul(S_mat, w), torch.ones(6), num_eigenvalues=2
        )
        self.assertAlmostEqual(eigvals[0].item(), -0.4, places=3)
        self.assertAlmostEqual(eigvals[1].item(), 0.1, places=3)

    def test_module4_variational_gap_and_theorem1_bound(self):
        A = torch.eye(2)
        A_OD = torch.tensor([[1.0, 1.0]])
        demands = torch.tensor([100.0])
        t0 = torch.tensor([10.0, 15.0])
        C = torch.tensor([50.0, 50.0])
        physics = NetworkPhysics(A, t0, C)
        policy = AnonymousLinkPolicy(num_links=2, hidden_dim=8)

        with self.assertRaises(ValueError):
            MinimaxWelfareOptimizer(physics, policy, A_OD, demands, lambda_penalty=0.8)

        mod4 = MinimaxWelfareOptimizer(physics, policy, A_OD, demands, lambda_penalty=1.1)
        x_sample = torch.tensor([[70.0, 30.0]])
        J_bound, stats = mod4(x_sample)
        self.assertGreater(J_bound.item(), 0.0)
        self.assertAlmostEqual(
            stats["max_J_bound"],
            stats["max_ML_penalty"] + stats["lambda_zeta_term"],
            places=4,
        )

    def test_delay_lk_controller_and_dual_timescale_sim(self):
        from core.dual_timescale_env import DualTimescaleSimulator
        from modules.delay_lk_bounds import DelayRobustStepController

        A = torch.eye(2)
        A_OD = torch.tensor([[1.0, 1.0]])
        demands = torch.tensor([100.0])
        physics = NetworkPhysics(A, torch.tensor([10.0, 10.0]), torch.tensor([50.0, 50.0]), tau=4.0)
        policy = AnonymousLinkPolicy(num_links=2, hidden_dim=8)
        sim = DualTimescaleSimulator(physics, policy, A_OD, demands, eta_slow=0.15)
        x_next = sim.step_human_dynamics()
        self.assertAlmostEqual(float(x_next.sum().item()), 100.0, places=4)

        ctrl = DelayRobustStepController(safety_margin=1.0)
        eta_safe = ctrl.get_safe_step_size(L=torch.tensor(2.0), mu=torch.tensor(1.0), h=3)
        self.assertAlmostEqual(float(eta_safe.item()), 2.0 / (4.0 * 7.0), places=5)

    def test_hutchinson_trace_and_variational_gap(self):
        from modules.hutchinson_trace import HutchinsonTraceEstimator
        from modules.variational_gap import VariationalGapEvaluator

        x = torch.tensor([[1.0, 2.0]], requires_grad=True)
        loss_tr = HutchinsonTraceEstimator.estimate_sobolev_frobenius_penalty(
            lambda z: 2.0 * z, lambda z: 2.0 * z, x, num_samples=8
        )
        self.assertAlmostEqual(float(loss_tr.item()), 0.0, places=5)

        A_OD = torch.tensor([[1.0, 1.0]])
        demands = torch.tensor([100.0])
        zeta = VariationalGapEvaluator.compute_exact_zeta(
            c_perceived=torch.tensor([[10.0, 15.0]]),
            x_current=torch.tensor([[50.0, 50.0]]),
            A_OD=A_OD,
            demands=demands,
        )
        self.assertAlmostEqual(float(zeta.item()), 250.0, places=4)


if __name__ == "__main__":
    unittest.main()
