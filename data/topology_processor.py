"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Data Module: Offline Topology Processor & Effective Connectivity Extractor
-------------------------------------------------------------------------
Parses standard TNTP benchmark files (`*_net.tntp`, `*_trips.tntp`), builds
sparse and dense Link-Path (A) and OD-Path (A_OD) incidence matrices, and
computes the effective topological connectivity parameter sigma_0 on the
affine tangent space T_X = ker(A_OD) using scalable sparse Lanczos SVD
(Appendix B.1) as well as exact full-spectrum verification.
"""

import os
import re
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, svds
import torch

from core.network_physics import NetworkPhysics


class TopologyProcessor:
    def __init__(
        self,
        net_file: str,
        trips_file: str,
        k_paths: int = 3,
        max_od_pairs: Optional[int] = None,
    ):
        self.net_file = str(net_file)
        self.trips_file = str(trips_file)
        self.k_paths = int(k_paths)
        self.max_od_pairs = max_od_pairs

        self.net_df = self._parse_net()
        self.trips_df = self._parse_trips()
        if self.max_od_pairs is not None and len(self.trips_df) > self.max_od_pairs:
            self.trips_df = self.trips_df.iloc[: self.max_od_pairs].reset_index(drop=True)

        self.G = self._build_graph()

        self.A_sparse: Optional[sp.csr_matrix] = None
        self.A_OD_sparse: Optional[sp.csr_matrix] = None
        self.A: Optional[np.ndarray] = None
        self.A_OD: Optional[np.ndarray] = None
        self.paths = []

    @classmethod
    def from_network_name(
        cls,
        network_name: str = "SiouxFalls",
        k_paths: int = 3,
        max_od_pairs: Optional[int] = None,
    ) -> "TopologyProcessor":
        """Convenience factory loading a named benchmark from data/TNTP_Networks/."""
        repo_root = Path(__file__).resolve().parent.parent
        folder_map = {
            "sioux_falls": "SiouxFalls",
            "siouxfalls": "SiouxFalls",
            "chicago": "ChicagoSketch",
            "chicagosketch": "ChicagoSketch",
        }
        canonical = folder_map.get(network_name.lower(), network_name)
        base_dir = repo_root / "data" / "TNTP_Networks" / canonical
        net_file = base_dir / f"{canonical}_net.tntp"
        trips_file = base_dir / f"{canonical}_trips.tntp"
        return cls(str(net_file), str(trips_file), k_paths=k_paths, max_od_pairs=max_od_pairs)

    def _parse_net(self) -> pd.DataFrame:
        with open(self.net_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        data = []
        for line in lines:
            line = line.strip()
            if (
                not line
                or line.startswith("<")
                or line.startswith("~")
                or line.startswith("c")
                or line.startswith("#")
            ):
                continue
            parts = line.replace(";", "").split()
            if len(parts) >= 10:
                data.append(parts[:10])

        if not data:
            raise ValueError(f"No valid link records parsed from TNTP network file: {self.net_file}")

        df = pd.DataFrame(
            data,
            columns=[
                "init_node",
                "term_node",
                "capacity",
                "length",
                "free_flow_time",
                "b",
                "power",
                "speed",
                "toll",
                "link_type",
            ],
        )
        for col in df.columns:
            df[col] = pd.to_numeric(df[col])
        return df

    def _parse_trips(self) -> pd.DataFrame:
        with open(self.trips_file, "r", encoding="utf-8") as f:
            content = f.read()

        od_pairs = []
        origin_blocks = re.findall(r"Origin\s+(\d+)([\s\S]*?)(?=Origin|\Z)", content)
        for origin, block in origin_blocks:
            origin_id = int(origin)
            destinations = re.findall(r"(\d+)\s*:\s*([\d\.]+);", block)
            for dest, demand in destinations:
                dest_id = int(dest)
                dem_val = float(demand)
                if dem_val > 0 and origin_id != dest_id:
                    od_pairs.append({"O": origin_id, "D": dest_id, "demand": dem_val})

        if not od_pairs:
            raise ValueError(f"No positive OD demand pairs parsed from TNTP trips file: {self.trips_file}")

        return pd.DataFrame(od_pairs)

    def _build_graph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        for idx, row in self.net_df.iterrows():
            G.add_edge(
                int(row["init_node"]),
                int(row["term_node"]),
                weight=float(row["free_flow_time"]),
                link_idx=int(idx),
            )
        return G

    def build_incidence_matrices(self, materialize_dense: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build sparse CSR and (optionally) dense Link-Path (A) and OD-Path (A_OD) matrices.
        """
        num_links = len(self.net_df)
        num_ods = len(self.trips_df)

        A_rows, A_cols, A_data = [], [], []
        A_OD_rows, A_OD_cols, A_OD_data = [], [], []

        path_idx = 0
        self.paths = []

        for od_idx, row in self.trips_df.iterrows():
            o, d = int(row["O"]), int(row["D"])
            try:
                paths_gen = nx.shortest_simple_paths(self.G, o, d, weight="weight")
                for _ in range(self.k_paths):
                    try:
                        nodes = next(paths_gen)
                    except StopIteration:
                        break

                    self.paths.append({"O": o, "D": d, "od_idx": int(od_idx), "nodes": nodes})

                    A_OD_rows.append(od_idx)
                    A_OD_cols.append(path_idx)
                    A_OD_data.append(1.0)

                    for i in range(len(nodes) - 1):
                        u, v = nodes[i], nodes[i + 1]
                        link_idx = self.G[u][v]["link_idx"]
                        A_rows.append(link_idx)
                        A_cols.append(path_idx)
                        A_data.append(1.0)

                    path_idx += 1
            except nx.NetworkXNoPath:
                continue

        num_paths = path_idx
        self.A_sparse = sp.csr_matrix((A_data, (A_rows, A_cols)), shape=(num_links, num_paths), dtype=np.float64)
        self.A_OD_sparse = sp.csr_matrix(
            (A_OD_data, (A_OD_rows, A_OD_cols)), shape=(num_ods, num_paths), dtype=np.float64
        )

        if materialize_dense:
            self.A = self.A_sparse.toarray()
            self.A_OD = self.A_OD_sparse.toarray()
        else:
            self.A = None
            self.A_OD = None

        return self.A, self.A_OD

    def _build_sparse_tangent_basis(self) -> sp.csr_matrix:
        """
        Construct an explicit sparse orthonormal basis Z for the tangent space
        T_X = {v in R^{|P|} : A_OD v = 0} in O(|P|) time and memory.
        Since each OD pair k owns a disjoint block of p_k paths, the local Helmert
        basis on each block is exact, sparse, and strictly orthonormal (Z^T Z = I).
        """
        if self.A_OD_sparse is None:
            self.build_incidence_matrices(materialize_dense=False)

        num_ods, num_paths = self.A_OD_sparse.shape
        rows, cols, vals = [], [], []
        col_cursor = 0

        # Group path indices by OD row using CSR structure
        indptr = self.A_OD_sparse.indptr
        indices = self.A_OD_sparse.indices
        for k in range(num_ods):
            p_indices = indices[indptr[k] : indptr[k + 1]]
            m = len(p_indices)
            if m <= 1:
                continue
            # Helmert orthonormal vectors of length m summing to 0
            for j in range(1, m):
                norm_factor = np.sqrt(j * (j + 1.0))
                for r in range(j):
                    rows.append(int(p_indices[r]))
                    cols.append(col_cursor)
                    vals.append(1.0 / norm_factor)
                rows.append(int(p_indices[j]))
                cols.append(col_cursor)
                vals.append(-float(j) / norm_factor)
                col_cursor += 1

        return sp.csr_matrix((vals, (rows, cols)), shape=(num_paths, col_cursor), dtype=np.float64)

    def compute_effective_connectivity(self, use_sparse_lanczos: bool = False) -> float:
        """
        Compute the effective connectivity parameter sigma_0 on the tangent space T_X = ker(A_OD).
        Matches Appendix B.1:
        - Constructs sparse orthonormal Helmert basis Z of T_X in O(|P|).
        - Evaluates A_proj = A @ Z (sparse CSR matrix).
        - Computes either exact singular values or sparse Lanczos bidiagonalization (`svds`).
        Note: When dim(T_X) > rank(A_proj) (e.g., when |P| - |K| > |E|), the strict minimum
        singular value over all of T_X is 0, while the effective positive connectivity modulus
        over the observable link-flow subspace row(A) cap T_X is sigma_min^+(A Z).
        """
        if self.A_sparse is None or self.A_OD_sparse is None:
            self.build_incidence_matrices(materialize_dense=True)

        Z_sparse = self._build_sparse_tangent_basis()
        if Z_sparse.shape[1] == 0:
            return 0.0

        A_proj_sparse = (self.A_sparse @ Z_sparse).tocsr()

        if use_sparse_lanczos and min(A_proj_sparse.shape) > 128:
            # True sparse Lanczos bidiagonalization (svds) for large networks
            k_sv = min(6, min(A_proj_sparse.shape) - 1)
            singular_values = svds(A_proj_sparse.astype(np.float64), k=k_sv, which="SM", return_singular_vectors=False)
            pos_sv = singular_values[singular_values > 1e-10]
            if len(pos_sv) > 0:
                return float(np.min(pos_sv))

        singular_values = la.svdvals(A_proj_sparse.toarray())
        pos_sv = singular_values[singular_values > 1e-10]
        if len(pos_sv) == 0:
            return 0.0
        return float(np.min(pos_sv))

    def get_connectivity_diagnostics(self) -> Dict[str, float]:
        """
        Return full spectral diagnostics of A restricted to T_X = ker(A_OD):
        - tangent_dim: dim(T_X) = |P| - |K|
        - num_links: |E|
        - strict_sigma_min: smallest singular value on T_X (0 if dim(T_X) > rank(A|_{T_X}))
        - effective_sigma_0: smallest strictly positive singular value on row(A) cap T_X
        - sigma_max: largest singular value ||A|_{T_X}||_2
        """
        if self.A_sparse is None or self.A_OD_sparse is None:
            self.build_incidence_matrices(materialize_dense=True)

        Z_sparse = self._build_sparse_tangent_basis()
        tangent_dim = int(Z_sparse.shape[1])
        if tangent_dim == 0:
            return {
                "tangent_dim": 0,
                "num_links": int(self.A_sparse.shape[0]),
                "strict_sigma_min": 0.0,
                "effective_sigma_0": 0.0,
                "sigma_max": 0.0,
            }

        A_proj = (self.A_sparse @ Z_sparse).toarray()
        sv = la.svdvals(A_proj)
        pos_sv = sv[sv > 1e-10]
        strict_min = float(np.min(sv)) if tangent_dim <= A_proj.shape[0] else 0.0
        return {
            "tangent_dim": tangent_dim,
            "num_links": int(self.A_sparse.shape[0]),
            "strict_sigma_min": strict_min,
            "effective_sigma_0": float(np.min(pos_sv)) if len(pos_sv) > 0 else 0.0,
            "sigma_max": float(np.max(sv)) if len(sv) > 0 else 0.0,
        }

    def to_network_physics(
        self,
        tau: float = 1.0,
        eps: float = 1e-8,
        use_sparse: bool = False,
        device: Optional[torch.device] = None,
    ) -> Tuple[NetworkPhysics, torch.Tensor, torch.Tensor]:
        """
        Construct a `NetworkPhysics` instance and `(A_OD, demands)` tensors directly from
        the parsed TNTP dataset, preserving per-link BPR parameters (`b` and `power`).
        """
        if device is None:
            device = torch.device("cpu")
        if self.A is None or self.A_OD is None:
            self.build_incidence_matrices(materialize_dense=True)

        A_t = torch.tensor(self.A, dtype=torch.float32, device=device)
        A_OD_t = torch.tensor(self.A_OD, dtype=torch.float32, device=device)
        t0_t = torch.tensor(self.net_df["free_flow_time"].values, dtype=torch.float32, device=device)
        C_t = torch.tensor(self.net_df["capacity"].values, dtype=torch.float32, device=device)
        alpha_t = torch.tensor(self.net_df["b"].values, dtype=torch.float32, device=device)
        beta_t = torch.tensor(self.net_df["power"].values, dtype=torch.float32, device=device)
        demands_t = torch.tensor(self.trips_df["demand"].values, dtype=torch.float32, device=device)

        physics = NetworkPhysics(
            link_path_matrix=A_t,
            free_flow_times=t0_t,
            capacities=C_t,
            tau=tau,
            alpha=alpha_t,
            beta=beta_t,
            eps=eps,
            use_sparse=use_sparse,
        ).to(device)

        return physics, A_OD_t, demands_t
