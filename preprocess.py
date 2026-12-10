import os
import ot
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from torch.backends import cudnn
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from scipy.sparse import issparse
from sklearn.neighbors import NearestNeighbors 
from scipy import sparse

import anndata
import scipy
import sklearn
from typing import Optional

def _as_csr_float32(mat):
    """Return a scipy CSR float32 matrix."""
    if sparse.issparse(mat):
        return mat.tocsr().astype(np.float32)
    return sparse.csr_matrix(np.asarray(mat, dtype=np.float32))

def build_edge_index_from_att_sample(adata, key='att_sample', bidirectional=True):
    """
    从注意力采样集构造 edge_index 并返回 torch.Tensor

    参数：
    - att_key: adata.obsm 中保存采样结果的键名
    - bidirectional: 是否构造双向边

    输出：
    - edge_index: [2, num_edges] 的 torch.LongTensor
    """
    att_sample = adata.obsm[key]  # shape: [N, top_k]
    row_indices = np.repeat(np.arange(att_sample.shape[0]), att_sample.shape[1])
    col_indices = att_sample.flatten()
    
    # 构造边 [i → j]
    edges = np.stack([row_indices, col_indices], axis=0)

    if bidirectional:
        # 加入反向边 [j → i]
        reverse_edges = np.stack([col_indices, row_indices], axis=0)
        edges = np.concatenate([edges, reverse_edges], axis=1)

    # 去重
    edges = np.unique(edges, axis=1)

    # 转为 tensor
    edge_index = torch.LongTensor(edges)

    return edge_index

def construct_attention_samples_cosine(adata, A, alpha=0.5, top_k=4):
    """
    基于余弦相似度和邻接增强构造注意力样本集（两跳空间邻域内 top-k）。
    """
    X = adata.obsm['feat']

    if not isinstance(A, torch.Tensor):
        A = torch.tensor(A, dtype=torch.float32)
    device = A.device

    if isinstance(X, np.ndarray):
        X = torch.tensor(X, dtype=torch.float32, device=device)
    else:
        X = X.to(device)

    N = X.size(0)

    X_norm = F.normalize(X, p=2, dim=1)          # [N, d]
    S = X_norm @ X_norm.T                        # [N, N]

    if alpha != 0:
        S = S + alpha * (A @ S)

    A1 = (A > 0).float()
    A1.fill_diagonal_(1.0)

    # 两跳邻接：A2 = A1 @ A1
    A2 = A1 @ A1

    # 两跳邻域 mask：只要一跳或两跳连通就算候选
    # M[i, j] = 1 表示 j 在 i 的两跳邻域内（含自身）
    M = (A1 + A2 > 0).float()

    # 非两跳邻域的位置设为很小的值，避免被选中
    S_masked = S.masked_fill(M == 0, -1e9)

    S_masked.fill_diagonal_(1e6)

    _, topk_indices = torch.topk(S_masked, k=top_k, dim=-1)

    adata.obsm['att_sample'] = topk_indices.cpu().numpy()

def construct_attention_samples_cosine_sparse(
    adata,
    A,
    alpha=0.5,
    top_k=4,
    force_self=True,
):
    """
    Sparse/local replacement for construct_attention_samples_cosine.

    Original dense logic:
        S = X_norm @ X_norm.T
        S = S + alpha * (A @ S)
        top-k inside two-hop mask

    Algebraically:
        S + alpha * A S = (X_norm + alpha * A X_norm) @ X_norm.T

    Therefore we compute:
        Q = X_norm + alpha * A_sparse @ X_norm
        score(i, j) = dot(Q[i], X_norm[j])

    But we only evaluate j in the two-hop sparse candidate set of i.
    """
    A = add_sparse_self_loops(A)
    n = A.shape[0]

    X = adata.obsm["feat"]
    if sparse.issparse(X):
        X = X.toarray()
    if torch.is_tensor(X):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=np.float32)

    # L2 normalize features on CPU. N=400k, d=50 is about 80 MB.
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    X_norm = X / norm

    # This preserves the meaning of the old S + alpha * (A @ S),
    # without materializing S.
    Q = X_norm + alpha * (A @ X_norm)

    indptr = A.indptr
    indices = A.indices

    att_sample = np.empty((n, top_k), dtype=np.int64)

    # Marker array avoids np.unique for every node.
    # stamp increases per row; marked candidate ids are collected into parts.
    marker = np.zeros(n, dtype=np.int32)

    for i in range(n):
        stamp = i + 1
        parts = []

        one_hop = indices[indptr[i] : indptr[i + 1]]

        # Because A has self loops, iterating neighbors-of-one_hop includes
        # self, one-hop, and two-hop candidates.
        for src in one_hop:
            neigh = indices[indptr[src] : indptr[src + 1]]
            unseen = marker[neigh] != stamp
            if np.any(unseen):
                new_nodes = neigh[unseen]
                marker[new_nodes] = stamp
                parts.append(new_nodes)

        if force_self and marker[i] != stamp:
            marker[i] = stamp
            parts.append(np.array([i], dtype=np.int64))

        if len(parts) == 0:
            att_sample[i, :] = i
            continue

        cand = np.concatenate(parts)

        # Local scores only. No N x N similarity matrix is created.
        scores = X_norm[cand] @ Q[i]

        if force_self:
            self_pos = np.where(cand == i)[0]
            if self_pos.size > 0:
                scores[self_pos[0]] = 1e6

        if cand.size >= top_k:
            kth = np.argpartition(scores, -top_k)[-top_k:]
            kth = kth[np.argsort(scores[kth])[::-1]]
            att_sample[i] = cand[kth]
        else:
            # Keep a fixed [N, top_k] shape. Padding with self is safest
            # because the current GAT disables automatic self loops.
            order = np.argsort(scores)[::-1]
            selected = cand[order]
            padded = np.full(top_k, i, dtype=np.int64)
            padded[: selected.size] = selected
            att_sample[i] = padded

    adata.obsm["att_sample"] = att_sample


def permutation(feature):
    # fix_seed(FLAGS.random_seed) 
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]
    
    return feature_permutated 

def add_sparse_self_loops(A):
    """Add self loops to a scipy sparse adjacency matrix and keep it binary."""
    A = _as_csr_float32(A)
    n = A.shape[0]
    A = A.maximum(sparse.eye(n, dtype=np.float32, format="csr"))
    A.data[:] = 1.0
    A.eliminate_zeros()
    return A


def scipy_csr_to_torch_sparse(A, device=None):
    """
    Convert scipy CSR/COO matrix to torch sparse COO tensor.
    This is used by sparse smoothing, not by PyG GAT edge_index.
    """
    A = _as_csr_float32(A).tocoo()
    indices = np.vstack([A.row, A.col]).astype(np.int64, copy=False)
    indices = torch.from_numpy(indices)
    values = torch.from_numpy(A.data.astype(np.float32, copy=False))
    out = torch.sparse_coo_tensor(indices, values, size=A.shape).coalesce()
    if device is not None:
        out = out.to(device)
    return out


def construct_interaction(adata1, adata2, n_neighbors=4): 
    position = adata1.obsm['spatial']
    
    # calculate distance matrix
    distance_matrix = ot.dist(position, position, metric='euclidean')
    n_spot = distance_matrix.shape[0]
    
    adata1.obsm['distance_matrix'] = distance_matrix
    adata2.obsm['distance_matrix'] = distance_matrix
    
    # find k-nearest neighbors
    interaction = np.zeros([n_spot, n_spot])  
    for i in range(n_spot):
        vec = distance_matrix[i, :]
        distance = vec.argsort()
        for t in range(1, n_neighbors + 1):
            y = distance[t]
            interaction[i, y] = 1
    
     
    adata1.obsm['graph_neigh'] = interaction
    adata2.obsm['graph_neigh'] = interaction
    
    #transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    
    adata1.obsm['adj'] = adj
    adata2.obsm['adj'] = adj

def construct_interaction_sparse(adata1, adata2, n_neighbors=4, sym_graph=True):
    """
    Sparse replacement for construct_interaction.

    It builds a spatial kNN graph from adata1.obsm['spatial'] without creating
    the full N x N distance matrix.

    Stored fields keep the current project names:
    - adata*.obsm['graph_neigh']: directed spatial kNN graph, scipy CSR
    - adata*.obsm['adj']: symmetric spatial graph, scipy CSR
    """
    print(f"稀疏空间邻居数量：{n_neighbors}")

    position = np.asarray(adata1.obsm["spatial"], dtype=np.float32)
    n_spot = position.shape[0]

    # Query k + 1 because the nearest neighbor is usually the point itself.
    nn = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        algorithm="auto",
        metric="euclidean",
    )
    nn.fit(position)
    knn_indices = nn.kneighbors(position, return_distance=False)

    # Remove self neighbor if it appears in the first column.
    # For normal kneighbors(position), column 0 should be self.
    knn_indices = knn_indices[:, 1 : n_neighbors + 1]

    rows = np.repeat(np.arange(n_spot, dtype=np.int64), n_neighbors)
    cols = knn_indices.reshape(-1).astype(np.int64, copy=False)
    data = np.ones(rows.shape[0], dtype=np.float32)

    interaction = sparse.csr_matrix((data, (rows, cols)), shape=(n_spot, n_spot))
    interaction.eliminate_zeros()

    if sym_graph:
        adj = interaction.maximum(interaction.T)
        adj.data[:] = 1.0
        adj.eliminate_zeros()
    else:
        adj = interaction.copy()

    # Keep the old keys to reduce downstream changes.
    adata1.obsm["graph_neigh"] = interaction
    adata2.obsm["graph_neigh"] = interaction
    adata1.obsm["adj"] = adj
    adata2.obsm["adj"] = adj

    # Optional but semantically cleaner for pairwise matrices.
    # If you use obsp later, remember to update downstream references.
    adata1.obsp["graph_neigh"] = interaction
    adata2.obsp["graph_neigh"] = interaction
    adata1.obsp["adj"] = adj
    adata2.obsp["adj"] = adj

def get_feature(adata):
    modality = adata.uns.get("modality", None)

    if modality == "RNA":
        if "highly_variable" in adata.var.columns and adata.var["highly_variable"].sum() > 0:
            adata_Vars = adata[:, adata.var["highly_variable"]]
        else:
            adata_Vars = adata
        if isinstance(adata_Vars.X, (csc_matrix, csr_matrix)):
            feat = adata_Vars.X.toarray()
        else:
            feat = adata_Vars.X
        pca = sklearn.decomposition.PCA(n_components=50)
        feat = pca.fit_transform(feat)

    elif modality == "ATAC":
        if "X_lsi" not in adata.obsm:
            raise KeyError("ATAC 模态要求 adata.obsm['X_lsi'] 已经存在，请先运行 LSI 预处理。")
        feat = adata.obsm["X_lsi"]

    elif modality == "ADT":
        X = adata.X
        if scipy.sparse.issparse(X):
            feat = X.toarray()
        else:
            feat = np.array(X)

    feat_a = permutation(feat)

    adata.obsm['feat'] = feat
    adata.obsm['feat_a'] = feat_a


def add_contrastive_label(adata1, adata2):
    # contrastive label
    n_spot = adata1.n_obs
    one_matrix = np.ones([n_spot, 1])
    zero_matrix = np.zeros([n_spot, 1])
    label_CSL = np.concatenate([one_matrix, zero_matrix], axis=1)
    adata1.obsm['label_CSL'] = label_CSL
    adata2.obsm['label_CSL'] = label_CSL

def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 


def tfidf(X):
    # TF-IDF normalization
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf

def lsi(
        adata: anndata.AnnData,
        n_components: int = 50,
        use_highly_variable: Optional[bool] = False,  # peaks 不用 HVG
        **kwargs
    ) -> None:
    """
    LSI analysis for peak × spot matrices (Seurat v3 / Signac style)
    """
    print(f"Running LSI with {n_components} components (excluding the 1st PC).")

    # 1) 不使用 HVG（ATAC peaks 天然稀疏）
    adata_use = adata

    # 2) TF-IDF
    X_tfidf = tfidf(adata_use.X)

    # 3) SVD
    # X_tfidf = U Σ V^T
    # LSI embedding = U Σ
    U, S, VT = sklearn.utils.extmath.randomized_svd(
        X_tfidf,
        n_components=n_components,
        **kwargs
    )
    X_lsi = U * S

    # 4) 对 component（列）做标准化（axis=0）
    X_lsi -= X_lsi.mean(axis=0, keepdims=True)
    X_lsi /= X_lsi.std(axis=0, ddof=1, keepdims=True)

    adata.obsm["X_lsi"] = X_lsi[:, 1:]

    print("LSI finished. Saved to adata.obsm['X_lsi']")



def clr_normalize_each_cell(adata, inplace=True):

    def seurat_clr(x):
        # TODO: support sparseness
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()

    # apply to dense or sparse matrix, along axis. returns dense matrix
    # adata.X = np.apply_along_axis(
    #     seurat_clr, 1, (adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    # )
    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.asarray(adata.X))
    )
    return adata


