# # traj1_asymmetric.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# import pandas as pd
# from typing import Tuple, Optional

# # ======================================================================
# # 🧬 拓扑时序算子（支持非对称双模态流形融合）
# # ======================================================================

# def _compute_cluster_graph_dense(S: torch.Tensor, A_sparse: torch.Tensor) -> torch.Tensor:
#     AS = torch.sparse.mm(A_sparse, S)   # [N, K]
#     A_c = S.T @ AS                      # [K, K]
#     A_c = 0.5 * (A_c + A_c.T)
#     return torch.clamp(A_c, min=0.0)

# def _laplacian(A_c: torch.Tensor, normalized: bool = True) -> torch.Tensor:
#     d = A_c.sum(dim=1)
#     if normalized:
#         eps = 1e-12
#         inv_sqrt = torch.pow(d + eps, -0.5)
#         Dm1_2_A = inv_sqrt[:, None] * A_c * inv_sqrt[None, :]
#         L = torch.eye(A_c.shape[0], device=A_c.device, dtype=A_c.dtype) - Dm1_2_A
#     else:
#         L = torch.diag(d) - A_c
#     return L

# def _drop_diag(A: torch.Tensor) -> torch.Tensor:
#     return A - torch.diag_embed(A.diag())

# def _components_from_dense(A: torch.Tensor):
#     K = A.shape[0]
#     if K == 0: return []
#     adj = (A > 0).to(torch.bool)
#     adj = torch.logical_or(adj, adj.T)
#     seen = torch.zeros(K, dtype=torch.bool, device=A.device)
#     comps = []
#     for u in range(K):
#         if seen[u]: continue
#         q = [u]
#         seen[u] = True
#         comp = [u]
#         while q:
#             v = q.pop()
#             nbrs = torch.nonzero(adj[v]).view(-1)
#             for w in nbrs.tolist():
#                 if not seen[w]:
#                     seen[w] = True
#                     q.append(w)
#                     comp.append(w)
#         comps.append(torch.tensor(comp, device=A.device, dtype=torch.long))
#     return comps

# def compute_tau_fiedler_from_SA(
#     S: torch.Tensor,
#     A_sparse: torch.Tensor,
#     normalized: bool = True,
#     zscore: bool = True,
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     A_c = _compute_cluster_graph_dense(S, A_sparse)
#     A_c = _drop_diag(A_c).clamp_min(0.0)
#     K = S.shape[1]
#     tau = torch.zeros(K, device=S.device, dtype=S.dtype)
#     comps = _components_from_dense(A_c)
#     if len(comps) == 0: return tau, A_c

#     for comp in comps:
#         if comp.numel() == 1:
#             tau[comp] = 0.0
#             continue
#         Ac = A_c.index_select(0, comp).index_select(1, comp)
#         Lc = _laplacian(Ac, normalized=normalized)
#         evals, evecs = torch.linalg.eigh(Lc)
#         if evecs.shape[1] >= 2:
#             fv = evecs[:, 1]
#         else:
#             fv = torch.zeros_like(comp, dtype=S.dtype, device=S.device)
#         tau[comp] = fv

#     if zscore:
#         tau = (tau - tau.mean()) / (tau.std() + 1e-12)
#     return tau, A_c

# def node_pseudotime_from_S(
#     S: torch.Tensor,
#     tau: torch.Tensor,
#     A_sparse: Optional[torch.Tensor] = None,
#     post_smooth: float = 0.15,
#     iters: int = 10,
#     keep_cluster_means: bool = True,
# ) -> torch.Tensor:
#     t = S @ tau
#     if A_sparse is None or post_smooth <= 0.0:
#         return t.view(-1)

#     A = A_sparse.coalesce()
#     i, j = A.indices()
#     w = A.values()
#     eps = 1e-12
#     t = t.view(-1)

#     for _ in range(int(iters)):
#         msg = torch.zeros_like(t).index_add(0, i, w * t[j])
#         deg = torch.zeros_like(t).index_add(0, i, w)
#         nbr_avg = msg / (deg + eps)
#         t_new = (1.0 - post_smooth) * t + post_smooth * nbr_avg

#         if keep_cluster_means:
#             sumS = S.sum(0) + eps
#             mean_curr = (S.T @ t_new) / sumS
#             mean_back = (S.T @ (S @ tau)) / sumS
#             delta = S @ (mean_back - mean_curr)
#             t_new = t_new + delta
#         t = t_new
#     return t.view(-1)

# def _as_torch_sparse_coo(adj, device: torch.device) -> torch.Tensor:
#     if isinstance(adj, torch.Tensor):
#         sparse_coo_layout = getattr(torch, "sparse_coo", None)
#         if sparse_coo_layout is not None and adj.layout == sparse_coo_layout:
#             return adj.to(device=device, dtype=torch.float32).coalesce()
#         return adj.to(device=device, dtype=torch.float32).to_sparse().coalesce()
#     if hasattr(adj, "tocoo"):
#         coo = adj.tocoo().astype(np.float32)
#         indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
#         values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
#         return torch.sparse_coo_tensor(indices, values, size=coo.shape, device=device).coalesce()
#     dense = torch.as_tensor(np.asarray(adj), dtype=torch.float32, device=device)
#     return dense.to_sparse().coalesce()

# # ======================================================================
# # 🗺️ 空间几何定向算子
# # ======================================================================

# def orient_pseudotime_by_spatial_anchor(pseudotime: np.ndarray, coords: np.ndarray, anchor: str = "south") -> np.ndarray:
#     anchor = str(anchor).lower().strip()
#     if anchor == "north": score = coords[:, 1]
#     elif anchor == "south": score = -coords[:, 1]
#     elif anchor == "east": score = coords[:, 0]
#     elif anchor == "west": score = -coords[:, 0]
#     else: raise ValueError(f"Unknown spatial anchor: {anchor}")

#     corr = np.corrcoef(pseudotime, score)[0, 1]
#     if corr < 0: pseudotime = -pseudotime

#     mn, mx = pseudotime.min(), pseudotime.max()
#     if mx > mn: pseudotime = (pseudotime - mn) / (mx - mn)
#     return pseudotime

# # ======================================================================
# # 🚀 外部主调用入口（非对称多组学时滞级联版）
# # ======================================================================

# def run_asymmetric_trajectory_inference(
#     adata_rna, 
#     adata_atac, 
#     spatial_adj_csr, 
#     cluster_key="domain", 
#     co_emb_key="co_emb", 
#     spatial_anchor="south", 
#     sigma=1.0,
#     device=None
# ) -> pd.Series:
#     """
#     通过非对称多组学级联流形进行时序推断 (创新点 2 专用)
#     ATAC (表观组) 协同嵌入主导早期启动阶段，RNA (转录组) 协同嵌入主导晚期执行阶段。
#     """
#     print(f"▶ 正在启动【非对称多组学级联】轨迹推断 (早期引导: ATAC, 晚期重构: RNA)...")

#     if cluster_key not in adata_rna.obs:
#         raise KeyError(f"未在 adata_rna.obs 中检测到聚类标签 '{cluster_key}'")
#     if co_emb_key not in adata_rna.obsm or co_emb_key not in adata_atac.obsm:
#         raise KeyError(f"未在 obsm 中检测到协同嵌入键 '{co_emb_key}'，请确保 CCAFS 模块已正确输出 E_1 和 E_2")

#     # 1. 动态设备自适应（修复多 GPU 潜在的跨卡冲突报错）
#     if device is None:
#         device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
#     # 2. 提取 RNA (E_1) 和 ATAC (E_2) 的独立协同嵌入
#     emb_rna = np.asarray(adata_rna.obsm[co_emb_key], dtype=np.float32)
#     emb_atac = np.asarray(adata_atac.obsm[co_emb_key], dtype=np.float32)
#     n_obs, d_dim = emb_rna.shape
    
#     # 3. 计算基于共同 Domain 标签的非对称双模态空间质心
#     labels = pd.Series(adata_rna.obs[cluster_key]).astype("category")
#     cats = labels.cat.categories
#     n_cats = len(cats)
    
#     centroids_rna = np.zeros((n_cats, d_dim), dtype=np.float32)
#     centroids_atac = np.zeros((n_cats, d_dim), dtype=np.float32)
#     for i, cat in enumerate(cats):
#         cluster_mask = (labels == cat).to_numpy()
#         if cluster_mask.sum() > 0:
#             centroids_rna[i] = emb_rna[cluster_mask].mean(axis=0)
#             centroids_atac[i] = emb_atac[cluster_mask].mean(axis=0)
#         else:
#             centroids_rna[i] = emb_rna.mean(axis=0)
#             centroids_atac[i] = emb_atac.mean(axis=0)

#     # 4. 构建各自模态的高斯核距离矩阵（引入自适应中位数距离，增强系统鲁棒性）
#     t_rna = torch.FloatTensor(emb_rna).to(device)
#     t_atac = torch.FloatTensor(emb_atac).to(device)
#     c_rna = torch.FloatTensor(centroids_rna).to(device)
#     c_atac = torch.FloatTensor(centroids_atac).to(device)
    
#     dist_rna = torch.cdist(t_rna, c_rna, p=2)
#     dist_atac = torch.cdist(t_atac, c_atac, p=2)
    
#     # 动态调谐弹性核参数 (Median Trick)
#     sigma_rna = sigma * torch.median(dist_rna)
#     sigma_atac = sigma * torch.median(dist_atac)
    
#     # 获得两个模态各自的软分配矩阵
#     S_rna = torch.softmax(-(dist_rna ** 2) / (2.0 * (sigma_rna ** 2) + 1e-12), dim=-1)
#     S_atac = torch.softmax(-(dist_atac ** 2) / (2.0 * (sigma_atac ** 2) + 1e-12), dim=-1)

#     # 5. 核心创新级联：构建多模态时滞耦合流形图 (Asymmetric Multi-Omics Graph Coupling)
#     # 利用矩阵相乘，模拟信息从开放的表观组（ATAC）向表达的转录组（RNA）进行时间跨度上的单向流动
#     A_sparse = _as_torch_sparse_coo(spatial_adj_csr, device)
    
#     # 这一步体现了非对称：用 ATAC 去探寻邻域空间结构，再交叉回馈给 RNA
#     AS_atac = torch.sparse.mm(A_sparse, S_atac) 
#     A_c_coupled = S_rna.T @ AS_atac             # [K, K] 的多模态异质拓扑桥接矩阵
#     A_c_coupled = 0.5 * (A_c_coupled + A_c_coupled.T).clamp_min(0.0)

#     # 6. 计算谱拟时序基座 tau (基于异质级联图)
#     K = n_cats
#     tau = torch.zeros(K, device=device, dtype=torch.float32)
#     comps = _components_from_dense(A_c_coupled)
    
#     if len(comps) > 0:
#         for comp in comps:
#             if comp.numel() == 1: continue
#             Ac = A_c_coupled.index_select(0, comp).index_select(1, comp)
#             Lc = _laplacian(Ac, normalized=True)
#             evals, evecs = torch.linalg.eigh(Lc)
#             tau[comp] = evecs[:, 1] if evecs.shape[1] >= 2 else torch.zeros_like(comp, dtype=torch.float32)
#         tau = (tau - tau.mean()) / (tau.std() + 1e-12)

#     # 7. 级联重构单细胞时序：前半段受 ATAC 约束，后半段受 RNA 约束
#     # 模拟时序演进过程中，细胞状态控制器由表观组向转录组动态移交
#     with torch.no_grad():
#         t_node_rna = node_pseudotime_from_S(S_rna, tau, A_sparse=A_sparse, post_smooth=0.15, iters=5, keep_cluster_means=True)
#         t_node_atac = node_pseudotime_from_S(S_atac, tau, A_sparse=A_sparse, post_smooth=0.15, iters=5, keep_cluster_means=True)
        
#         # 弹性动态加权：初始阶段(t接近0)由ATAC主导，成熟阶段(t接近1)由RNA主导
#         # 先粗略混合获得基础序
#         t_base = 0.5 * t_node_rna + 0.5 * t_node_atac
#         mn, mx = t_base.min(), t_base.max()
#         t_base_norm = (t_base - mn) / (mx - mn + 1e-12)
        
#         # 执行非线性动态时滞融合：W_rna = t_base^2, W_atac = (1 - t_base)^2
#         power_param = 2
#         w_rna = t_base_norm ** power_param
#         w_atac = (1.0 - t_base_norm) ** power_param
#         w_sum = w_rna + w_atac + 1e-12
        
#         t_final = (w_atac * t_node_atac + w_rna * t_node_rna) / w_sum
#         t_node_np = t_final.detach().cpu().numpy()

#     # 8. 空间物理定向与重归一化
#     coords = adata_rna.obsm['spatial']
#     t_oriented = orient_pseudotime_by_spatial_anchor(t_node_np, coords, anchor=spatial_anchor)

#     print(f"✅ [创新成功] 非对称多组学时滞级联模型构建完毕。发育轨迹已成功注入！")
#     return pd.Series(t_oriented, index=adata_rna.obs_names)



# traj1_asymmetric.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Tuple, Optional

# ======================================================================
# 🧬 拓扑时序算子核心流形算子（保持不变）
# ======================================================================

def _compute_cluster_graph_dense(S: torch.Tensor, A_sparse: torch.Tensor) -> torch.Tensor:
    AS = torch.sparse.mm(A_sparse, S)   # [N, K]
    A_c = S.T @ AS                      # [K, K]
    A_c = 0.5 * (A_c + A_c.T)
    return torch.clamp(A_c, min=0.0)

def _laplacian(A_c: torch.Tensor, normalized: bool = True) -> torch.Tensor:
    d = A_c.sum(dim=1)
    if normalized:
        eps = 1e-12
        inv_sqrt = torch.pow(d + eps, -0.5)
        Dm1_2_A = inv_sqrt[:, None] * A_c * inv_sqrt[None, :]
        L = torch.eye(A_c.shape[0], device=A_c.device, dtype=A_c.dtype) - Dm1_2_A
    else:
        L = torch.diag(d) - A_c
    return L

def _drop_diag(A: torch.Tensor) -> torch.Tensor:
    return A - torch.diag_embed(A.diag())

def _components_from_dense(A: torch.Tensor):
    K = A.shape[0]
    if K == 0: return []
    adj = (A > 0).to(torch.bool)
    adj = torch.logical_or(adj, adj.T)
    seen = torch.zeros(K, dtype=torch.bool, device=A.device)
    comps = []
    for u in range(K):
        if seen[u]: continue
        q = [u]
        seen[u] = True
        comp = [u]
        while q:
            v = q.pop()
            nbrs = torch.nonzero(adj[v]).view(-1)
            for w in nbrs.tolist():
                if not seen[w]:
                    seen[w] = True
                    q.append(w)
                    comp.append(w)
        comps.append(torch.tensor(comp, device=A.device, dtype=torch.long))
    return comps

def node_pseudotime_from_S(
    S: torch.Tensor,
    tau: torch.Tensor,
    A_sparse: Optional[torch.Tensor] = None,
    post_smooth: float = 0.15,
    iters: int = 10,
    keep_cluster_means: bool = True,
) -> torch.Tensor:
    t = S @ tau
    if A_sparse is None or post_smooth <= 0.0:
        return t.view(-1)

    A = A_sparse.coalesce()
    i, j = A.indices()
    w = A.values()
    eps = 1e-12
    t = t.view(-1)

    for _ in range(int(iters)):
        msg = torch.zeros_like(t).index_add(0, i, w * t[j])
        deg = torch.zeros_like(t).index_add(0, i, w)
        nbr_avg = msg / (deg + eps)
        t_new = (1.0 - post_smooth) * t + post_smooth * nbr_avg

        if keep_cluster_means:
            sumS = S.sum(0) + eps
            mean_curr = (S.T @ t_new) / sumS
            mean_back = (S.T @ (S @ tau)) / sumS
            delta = S @ (mean_back - mean_curr)
            t_new = t_new + delta
        t = t_new
    return t.view(-1)

def _as_torch_sparse_coo(adj, device: torch.device) -> torch.Tensor:
    if isinstance(adj, torch.Tensor):
        sparse_coo_layout = getattr(torch, "sparse_coo", None)
        if sparse_coo_layout is not None and adj.layout == sparse_coo_layout:
            return adj.to(device=device, dtype=torch.float32).coalesce()
        return adj.to(device=device, dtype=torch.float32).to_sparse().coalesce()
    if hasattr(adj, "tocoo"):
        coo = adj.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
        return torch.sparse_coo_tensor(indices, values, size=coo.shape, device=device).coalesce()
    dense = torch.as_tensor(np.asarray(adj), dtype=torch.float32, device=device)
    return dense.to_sparse().coalesce()

def orient_pseudotime_by_spatial_anchor(pseudotime: np.ndarray, coords: np.ndarray, anchor: str = "south") -> np.ndarray:
    anchor = str(anchor).lower().strip()
    if anchor == "north": score = coords[:, 1]
    elif anchor == "south": score = -coords[:, 1]
    elif anchor == "east": score = coords[:, 0]
    elif anchor == "west": score = -coords[:, 0]
    else: raise ValueError(f"Unknown spatial anchor: {anchor}")

    corr = np.corrcoef(pseudotime, score)[0, 1]
    if corr < 0: pseudotime = -pseudotime

    mn, mx = pseudotime.min(), pseudotime.max()
    if mx > mn: pseudotime = (pseudotime - mn) / (mx - mn)
    return pseudotime

# ======================================================================
# 🚀 外部主调用入口（通用多组学非对称级联版）
# ======================================================================

def run_universal_asymmetric_trajectory_inference(
    adata_upstream, 
    adata_downstream, 
    spatial_adj_csr, 
    cluster_key="domain", 
    co_emb_key="co_emb", 
    spatial_anchor="south", 
    sigma=1.0,
    device=None
) -> pd.Series:
    """
    通用非对称多组学级联时序推断算子
    根据传入的上下游关系（如 ATAC->RNA, RNA->Protein, RNA->Metabolite），自适应执行时序耦合传递。
    """
    print(f"▶ 正在启动【通用多组学非对称级联】轨迹推断...")

    if cluster_key not in adata_upstream.obs:
        raise KeyError(f"未在输入的 obs 中检测到聚类标签 '{cluster_key}'")
    if co_emb_key not in adata_upstream.obsm or co_emb_key not in adata_downstream.obsm:
        raise KeyError(f"未在 obsm 中检测到协同嵌入键 '{co_emb_key}'，请确保大模型模块已正确输出协同表示。")

    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. 提取上游和下游组学的独立协同嵌入 [N, d]
    emb_up = np.asarray(adata_upstream.obsm[co_emb_key], dtype=np.float32)
    emb_down = np.asarray(adata_downstream.obsm[co_emb_key], dtype=np.float32)
    n_obs, d_dim = emb_up.shape
    
    labels = pd.Series(adata_upstream.obs[cluster_key]).astype("category")
    cats = labels.cat.categories
    n_cats = len(cats)
    
    # 2. 原位映射双模态空间几何质心
    centroids_up = np.zeros((n_cats, d_dim), dtype=np.float32)
    centroids_down = np.zeros((n_cats, d_dim), dtype=np.float32)
    for i, cat in enumerate(cats):
        cluster_mask = (labels == cat).to_numpy()
        if cluster_mask.sum() > 0:
            centroids_up[i] = emb_up[cluster_mask].mean(axis=0)
            centroids_down[i] = emb_down[cluster_mask].mean(axis=0)
        else:
            centroids_up[i] = emb_up.mean(axis=0)
            centroids_down[i] = emb_down.mean(axis=0)

    # 3. 转化为物理张量并计算自适应高斯软分配矩阵
    t_up = torch.FloatTensor(emb_up).to(device)
    t_down = torch.FloatTensor(emb_down).to(device)
    c_up = torch.FloatTensor(centroids_up).to(device)
    c_down = torch.FloatTensor(centroids_down).to(device)
    
    dist_up = torch.cdist(t_up, c_up, p=2)
    dist_down = torch.cdist(t_down, c_down, p=2)
    
    sigma_up = sigma * torch.median(dist_up)
    sigma_down = sigma * torch.median(dist_down)
    
    S_up = torch.softmax(-(dist_up ** 2) / (2.0 * (sigma_up ** 2) + 1e-12), dim=-1)
    S_down = torch.softmax(-(dist_down ** 2) / (2.0 * (sigma_down ** 2) + 1e-12), dim=-1)

    # 4. 跨模态非对称时滞拓扑桥接
    A_sparse = _as_torch_sparse_coo(spatial_adj_csr, device)
    AS_down = torch.sparse.mm(A_sparse, S_down) 
    A_c_coupled = S_up.T @ AS_down             
    A_c_coupled = 0.5 * (A_c_coupled + A_c_coupled.T).clamp_min(0.0)

    # 5. 计算谱拟时序基座 tau
    K = n_cats
    tau = torch.zeros(K, device=device, dtype=torch.float32)
    comps = _components_from_dense(A_c_coupled)
    
    if len(comps) > 0:
        for comp in comps:
            if comp.numel() == 1: continue
            Ac = A_c_coupled.index_select(0, comp).index_select(1, comp)
            Lc = _laplacian(Ac, normalized=True)
            evals, evecs = torch.linalg.eigh(Lc)
            tau[comp] = evecs[:, 1] if evecs.shape[1] >= 2 else torch.zeros_like(comp, dtype=torch.float32)
        tau = (tau - tau.mean()) / (tau.std() + 1e-12)

    # 6. 🔄 级联传播核心机制：上游时序势能单向注射至下游迭代
    with torch.no_grad():
        # (1) 求解上游前驱时序梯度
        t_up_pred = node_pseudotime_from_S(S_up, tau, A_sparse=A_sparse, post_smooth=0.15, iters=8, keep_cluster_means=True)
        mn_u, mx_u = t_up_pred.min(), t_up_pred.max()
        t_up_norm = (t_up_pred - mn_u) / (mx_u - mn_u + 1e-12)

        # (2) 计算时滞指数衰减因子
        decay_factor = torch.exp(-2.0 * t_up_norm)

        # (3) 注射耦合：在上游主导的早期强行修正下游，在发育晚期释放下游流形细节
        t_down_init = S_down @ tau
        t_down_coupled = (1.0 - decay_factor) * t_down_init + decay_factor * t_up_norm

        # (4) 下游模态在空间拓扑图上完成最终的平滑收敛
        t_final = node_pseudotime_from_S(S_down, tau, A_sparse=A_sparse, post_smooth=0.15, iters=10, keep_cluster_means=True)
        t_final = t_final + (t_down_coupled - t_down_init)
        t_node_np = t_final.detach().cpu().numpy()

    # 7. 空间定向与重归一化
    coords = adata_upstream.obsm['spatial']
    t_oriented = orient_pseudotime_by_spatial_anchor(t_node_np, coords, anchor=spatial_anchor)

    print(f"✅ [级联成功] 非对称多组学时序轨迹已注入下游模态。")
    return pd.Series(t_oriented, index=adata_upstream.obs_names)