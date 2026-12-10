import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from typing import Tuple

class FusionAttn(nn.Module):
    """SpaMI-style modality attention fusion (node-wise gating).

    Given z1,z2 in R^{Nxd}, output:
        alpha in R^{N x 2}, softmax-normalized per node
        z_fuse in R^{N x d}
    """

    def __init__(self, d: int = 64, hidden: int = 64):
        super().__init__()
        self.fc_v = nn.Linear(2 * d, hidden)
        self.fc_u = nn.Linear(hidden, 2)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if z1.shape != z2.shape:
            raise ValueError(f"z1 and z2 must have the same shape, got {z1.shape} vs {z2.shape}")
        zc = torch.cat([z1, z2], dim=1)  # [N,2d]
        v = torch.tanh(self.fc_v(zc))    # [N,hidden]
        u = self.fc_u(v)                 # [N,2]
        alpha = F.softmax(u, dim=1)
        z_fuse = alpha[:, 0:1] * z1 + alpha[:, 1:2] * z2
        return z_fuse, alpha


def run_cca_torch(H_y: torch.Tensor,
                  H_z: torch.Tensor,
                  cca_dim: int = 32,
                  reg: float = 1e-3):

    device = H_y.device
    N = H_y.shape[0]

    H_yc = H_y - H_y.mean(dim=0, keepdim=True)
    H_zc = H_z - H_z.mean(dim=0, keepdim=True)

    d_y = H_yc.shape[1]
    d_z = H_zc.shape[1]

    C_yy = (H_yc.T @ H_yc) / (N - 1.0) + reg * torch.eye(d_y, device=device)
    C_zz = (H_zc.T @ H_zc) / (N - 1.0) + reg * torch.eye(d_z, device=device)
    C_yz = (H_yc.T @ H_zc) / (N - 1.0)

    C_yy = 0.5 * (C_yy + C_yy.T)
    C_zz = 0.5 * (C_zz + C_zz.T)

    eps = 1e-7
    eigvals_y, eigvecs_y = torch.linalg.eigh(C_yy)
    eigvals_z, eigvecs_z = torch.linalg.eigh(C_zz)

    inv_sqrt_y = eigvecs_y @ torch.diag(torch.clamp(eigvals_y, min=eps).rsqrt()) @ eigvecs_y.T 
    inv_sqrt_z = eigvecs_z @ torch.diag(torch.clamp(eigvals_z, min=eps).rsqrt()) @ eigvecs_z.T

    M = inv_sqrt_y @ C_yz @ inv_sqrt_z  

    U, S, Vh = torch.linalg.svd(M, full_matrices=False)  
    V = Vh.T  # [d_z, r]

    cca_dim = min(cca_dim, U.shape[1], V.shape[1])
    W_y = inv_sqrt_y @ U[:, :cca_dim]  # [d_y, cca_dim]
    W_z = inv_sqrt_z @ V[:, :cca_dim]  # [d_z, cca_dim]

    H_y_cc = H_yc @ W_y  # [N, cca_dim]
    H_z_cc = H_zc @ W_z  # [N, cca_dim]

    H_y_cc = (H_y_cc - H_y_cc.mean(dim=0, keepdim=True)) / (H_y_cc.std(dim=0, keepdim=True) + 1e-8)
    H_z_cc = (H_z_cc - H_z_cc.mean(dim=0, keepdim=True)) / (H_z_cc.std(dim=0, keepdim=True) + 1e-8)

    return H_y_cc, H_z_cc


def fuse_by_mean_torch(H_y_cc: torch.Tensor, H_z_cc: torch.Tensor, gamma: float = 0.5):
    return gamma * H_y_cc + (1 - gamma) * H_z_cc 


def fuzzy_smoothing_torch(E_raw: torch.Tensor,
                          A: torch.Tensor,
                          beta: float = 0.6):
   
    A = A.to(E_raw.device)

    deg = A.sum(dim=1)  # [N]
    deg = torch.clamp(deg, min=1.0)
    D_inv = 1.0 / deg   # [N]

    # 邻域平均：D^{-1} A E
    E_neigh = (A @ E_raw) * D_inv[:, None]

    E_smooth = beta * E_raw + (1.0 - beta) * E_neigh
    return E_smooth


def fuzzy_smoothing_torch_lite(E_raw: torch.Tensor,
                          A: torch.Tensor,
                          beta: float = 0.6):
    """
    E_raw: [N, d] joint embedding
    A: [N, N] adjacency, dense torch Tensor or sparse COO torch Tensor
    """
    A = A.to(E_raw.device)

    if A.layout == torch.sparse_coo:
        A = A.coalesce()
        deg = torch.sparse.sum(A, dim=1).to_dense()
        deg = torch.clamp(deg, min=1.0)
        E_neigh = torch.sparse.mm(A, E_raw)
    else:
        deg = A.sum(dim=1)
        deg = torch.clamp(deg, min=1.0)
        E_neigh = A @ E_raw

    E_neigh = E_neigh * (1.0 / deg)[:, None]
    E_smooth = beta * E_raw + (1.0 - beta) * E_neigh
    return E_smooth



def CCAFS_torch(H_y,
                H_z,
                adj,
                cca_dim=32,
                beta=0.6,
                lite='Flase'):

    if isinstance(H_y, np.ndarray):
        H_y_t = torch.from_numpy(H_y).float()
    elif isinstance(H_y, torch.Tensor):
        H_y_t = H_y
    else:
        raise TypeError("H_y must be torch.Tensor or np.ndarray")

    if isinstance(H_z, np.ndarray):
        H_z_t = torch.from_numpy(H_z).float()
    elif isinstance(H_z, torch.Tensor):
        H_z_t = H_z
    else:
        raise TypeError("H_z must be torch.Tensor or np.ndarray")

    if isinstance(adj, np.ndarray):
        adj_t = torch.from_numpy(adj).float()
    elif isinstance(adj, torch.Tensor):
        adj_t = adj
    else:
        raise TypeError("adj must be torch.Tensor or np.ndarray")

    device = H_y_t.device
    H_z_t = H_z_t.to(device)
    adj_t = adj_t.to(device)

    H_y_cc, H_z_cc = run_cca_torch(H_y_t, H_z_t, cca_dim=cca_dim) 

    E_raw = fuse_by_mean_torch(H_y_cc, H_z_cc, gamma = 0.5)

    if lite=='True':
        E_joint = fuzzy_smoothing_torch_lite(E_raw, adj_t, beta=beta)
        E_1 = fuzzy_smoothing_torch_lite(H_y_cc, adj_t, beta=beta)  
        E_2 = fuzzy_smoothing_torch_lite(H_z_cc, adj_t, beta=beta) 
    else:
        E_joint = fuzzy_smoothing_torch(E_raw, adj_t, beta=beta)
        E_1 = fuzzy_smoothing_torch(H_y_cc, adj_t, beta=beta)  
        E_2 = fuzzy_smoothing_torch(H_z_cc, adj_t, beta=beta)  

    return E_joint, E_1, E_2

