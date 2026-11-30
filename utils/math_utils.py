"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Utility Module: Advanced Tensor Batching & Sparse Matrix Operations
-------------------------------------------------------------------------
This module provides the low-level computational infrastructure required to 
scale the framework to macroscopic urban networks (e.g., Chicago Sketch).

Key Engineering Innovations:
1. Batched Sparse-Dense MatMul: Bypasses PyTorch's lack of native support 
   for (Batch, N, M) @ (M, K)_sparse operations using transpose tricks.
2. Numerical Safeguards: Prevents NaN propagation in entropy gradients 
   and simplex projections via clamped and masked tensor operations.
"""

from typing import Tuple, Optional
import torch

class SparseTensorUtils:
    r"""
    A toolkit for converting and manipulating large-scale sparse incidence 
    matrices (e.g., Link-Path matrix A, OD-Path matrix A_OD) to prevent 
    O(|E| * |P|) Out-Of-Memory (OOM) failures.
    """

    @staticmethod
    def to_sparse_coo(dense_tensor: torch.Tensor) -> torch.Tensor:
        """
        Converts a dense 2D tensor to a PyTorch sparse COO tensor.
        Ensures the data resides on the correct device.
        """
        if dense_tensor.dim() != 2:
            raise ValueError("Only 2D tensors can be converted to sparse COO format in this utility.")
        
        # 获取非零元素的索引和值
        indices = torch.nonzero(dense_tensor, as_tuple=False).t()
        values = dense_tensor[indices[0], indices[1]]
        
        sparse_tensor = torch.sparse_coo_tensor(
            indices, values, dense_tensor.size(), device=dense_tensor.device, check_invariants=False
        )
        # coalesce() 是稀疏张量运算前的标准最佳实践，合并重复索引，优化存储布局
        return sparse_tensor.coalesce()

    @staticmethod
    def batched_sparse_dense_matmul(sparse_A: torch.Tensor, dense_B_batch: torch.Tensor) -> torch.Tensor:
        """
        [INDUSTRIAL SCALABILITY TRICK]
        Computes the batched matrix multiplication between a 2D sparse matrix A 
        and a 2D/3D dense batched tensor B.
        
        Math: Output = B @ A^T
        Why: PyTorch's torch.sparse.mm only supports (Sparse 2D) @ (Dense 2D).
             It does NOT support Batched Dense 3D tensors natively.
             
        Args:
            sparse_A (Tensor): Sparse incidence matrix. Shape: (N, M)
            dense_B_batch (Tensor): Dense flow/cost tensor. Shape: (Batch, M)
            
        Returns:
            Tensor: Batched dense result. Shape: (Batch, N)
        """
        # 如果是单样本 (1D Tensor)，直接作为列向量运算
        if dense_B_batch.dim() == 1:
            return torch.sparse.mm(sparse_A, dense_B_batch.unsqueeze(1)).squeeze(1)
            
        # 如果是 Batched 样本 (Batch, M)
        # 利用转置技巧: (A @ B^T)^T = B @ A^T
        # dense_B_batch.t() 的 shape 为 (M, Batch)
        # sparse_A 的 shape 为 (N, M)
        # res = sparse_A @ dense_B_batch.T  --> shape: (N, Batch)
        # res.T --> shape: (Batch, N)
        res = torch.sparse.mm(sparse_A, dense_B_batch.t())
        return res.t().contiguous()


class NumericalSafeOps:
    r"""
    A collection of robust numerical operations designed to defend against 
    floating-point underflow/overflow during extreme congestion or edge-case 
    learning dynamics.
    """

    @staticmethod
    def safe_log(tensor: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        r"""
        Computes log(x + eps) to prevent -inf gradients when flow drops to 0.
        Crucial for the Entropy Regularizer \nabla_x R(x).
        """
        return torch.log(torch.clamp(tensor, min=eps))

    @staticmethod
    def safe_divide(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Computes numerator / (denominator + eps) to prevent division by zero.
        Crucial for v/c ratio (saturation) calculations.
        """
        # 使用符号函数确保 eps 的方向与分母一致，防止符号反转
        safe_den = denominator + eps * torch.sign(denominator)
        # 兜底：如果分母原本就是 0，给一个绝对正向 eps
        safe_den = torch.where(safe_den == 0, torch.tensor(eps, device=safe_den.device), safe_den)
        return numerator / safe_den

    @staticmethod
    def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
        r"""
        [BEHAVIORAL ADAPTATION UTILITY]
        Computes Softmax over logits, strictly ignoring elements where mask == 0.
        Used when evaluating Logit-based Target Human Response over valid paths only.
        
        Args:
            logits (Tensor): Raw costs / logits.
            mask (Tensor): Binary mask (1 for valid paths, 0 for invalid).
            dim (int): Dimension along which Softmax is computed.
            
        Returns:
            Tensor: Probability distribution strictly constrained to valid paths.
        """
        # 将被 mask 的位置设为极小值 (-1e9)，这样 exp(-1e9) \approx 0
        # 注意：不要用 -inf，可能会在反向传播时产生 NaN
        masked_logits = torch.where(mask > 0, logits, torch.tensor(-1e9, dtype=logits.dtype, device=logits.device))
        
        # Log-Sum-Exp Trick 提高数值稳定性
        max_logits = torch.max(masked_logits, dim=dim, keepdim=True)[0]
        safe_logits = masked_logits - max_logits
        
        exp_logits = torch.exp(safe_logits) * mask  # 再次相乘确保失效路径绝对为 0
        sum_exp = torch.sum(exp_logits, dim=dim, keepdim=True) + 1e-8
        
        return exp_logits / sum_exp


# =====================================================================
# Quick Verification / Scalability Micro-Benchmark
# =====================================================================
if __name__ == "__main__":
    import time
    print("Testing Math Utils: Batched Sparse-Dense Operations...")
    
    # 模拟真实大都会路网拓扑规模 (e.g., Chicago Sketch 级别)
    num_links = 3000
    num_paths = 100000  # 10万条物理可行路径
    batch_size = 64
    
    print(f"\nNetwork Scale: |E| = {num_links}, |P| = {num_paths}")
    print(f"Batch Size   : {batch_size}")
    
    # 构造极度稀疏的 Link-Path incidence 矩阵 (每条路径平均经过 15 条路段)
    # 稀疏度约为 15 / 3000 = 0.5%
    print("\nGenerating dummy sparse topology...")
    density = 0.005
    dense_A = (torch.rand(num_links, num_paths) < density).float()
    
    # 转化为 Sparse COO 格式
    sparse_A = SparseTensorUtils.to_sparse_coo(dense_A)
    
    # 模拟 Batched 路径流量
    batch_x = torch.rand(batch_size, num_paths)
    
    # -------------------------------------------------------------
    # 测试 1: 强制显式稠密乘法 (模拟未经优化的传统代码)
    # -------------------------------------------------------------
    print("\n--- Phase 1: Explicit Dense MatMul (Naive) ---")
    start_t = time.time()
    try:
        # f = x @ A^T
        f_dense = torch.matmul(batch_x, dense_A.T)
        dense_time = time.time() - start_t
        dense_mem = (dense_A.element_size() * dense_A.nelement()) / (1024**2)
        print(f"Time Taken   : {dense_time:.4f} seconds")
        print(f"Matrix Memory: {dense_mem:.2f} MB")
    except Exception as e:
        print(f"Failed: {str(e)}")

    # -------------------------------------------------------------
    # 测试 2: 本文的 Sparse-Dense Batch 乘法封装
    # -------------------------------------------------------------
    print("\n--- Phase 2: Batched Sparse-Dense MatMul (Ours) ---")
    start_t = time.time()
    # f = Sparse_A @ x^T
    f_sparse = SparseTensorUtils.batched_sparse_dense_matmul(sparse_A, batch_x)
    sparse_time = time.time() - start_t
    
    # 计算稀疏张量的显存占用 (indices + values)
    sparse_mem = (sparse_A.indices().element_size() * sparse_A.indices().nelement() + 
                  sparse_A.values().element_size() * sparse_A.values().nelement()) / (1024**2)
                  
    print(f"Time Taken   : {sparse_time:.4f} seconds")
    print(f"Matrix Memory: {sparse_mem:.2f} MB")
    
    # 验证计算结果的等价性
    max_diff = torch.max(torch.abs(f_dense - f_sparse)).item()
    print(f"\n[Verification] Maximum numerical difference: {max_diff:.2e}")
    if max_diff < 1e-5:
        print("SUCCESS: Sparse operations exactly match dense results!")
        print(f"Memory reduction factor: {dense_mem / sparse_mem:.1f}x")
        print(f"Speedup factor         : {dense_time / sparse_time:.1f}x")
