import torch
from preprocess import construct_interaction, add_contrastive_label, permutation, fix_seed,get_feature,construct_attention_samples_cosine, build_edge_index_from_att_sample
from CCAFS import CCAFS_torch
import numpy as np

from model import Encoder,buildNetwork,Kernel_identity_aligament_loss
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
import pandas as pd

class run():
    def __init__(self, 
        adata1,
        adata2,
        device= torch.device('cpu'),
        learning_rate=0.001,
        weight_decay=0.00,
        epochs=600, 
        dim_output=64,
        random_seed = 42,
        lambda_1 = 10.0,
        lambda_2 = 1.0,
        lambda_3 = 1.0,
        lambda_4 = 0.2,
        n_clusters = None
        ):
        
        self.adata1 = adata1.copy()
        self.adata2 = adata2.copy()
        self.device = device
        self.learning_rate=learning_rate
        self.weight_decay=weight_decay
        self.epochs=epochs
        self.random_seed = random_seed
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.lambda_3 = lambda_3
        self.lambda_4 = lambda_4
        self.n_clusters = n_clusters

        self.cca_dim = 32

        fix_seed(self.random_seed)

        construct_interaction(self.adata1, self.adata2)
        add_contrastive_label(self.adata1, self.adata2)    
        get_feature(self.adata1)
        get_feature(self.adata2)

        self.adj = torch.FloatTensor(self.adata1.obsm['adj'].copy()).to(self.device)
        self.graph_neigh = torch.FloatTensor(self.adata1.obsm['graph_neigh'].copy() + np.eye(self.adj.shape[0])).to(self.device)

        construct_attention_samples_cosine(self.adata1, A = self.graph_neigh)
        construct_attention_samples_cosine(self.adata2, A = self.graph_neigh)

        edge_index_1 = build_edge_index_from_att_sample(self.adata1, bidirectional=True)
        self.adata1.uns['edge_index'] = edge_index_1.cpu().numpy()  # 注意保存为 numpy 格式
        edge_index_2 = build_edge_index_from_att_sample(self.adata2, bidirectional=True)
        self.adata2.uns['edge_index'] = edge_index_2.cpu().numpy()  # 注意保存为 numpy 格式

        print("Pre-processing complete!")

        self.adata1_features = torch.FloatTensor(self.adata1.obsm['feat'].copy()).to(self.device)
        self.adata1_features_a = torch.FloatTensor(self.adata1.obsm['feat_a'].copy()).to(self.device)
        self.adata1_label_CSL = torch.FloatTensor(self.adata1.obsm['label_CSL']).to(self.device)
        self.adata1_coord = torch.FloatTensor(self.adata1.obsm['spatial'].copy()).to(self.device)
        self.adata1_topk_indices = torch.LongTensor(self.adata1.obsm['att_sample'].copy()).to(self.device)
        self.adata1_edge_index = torch.LongTensor(self.adata1.uns['edge_index'].copy()).to(self.device)
        self.adata1_dim_input = self.adata1_features.shape[1]
        self.adata1_dim_output = dim_output    # 64维
        
        self.adata2_features = torch.FloatTensor(self.adata2.obsm['feat'].copy()).to(self.device)
        self.adata2_features_a = torch.FloatTensor(self.adata2.obsm['feat_a'].copy()).to(self.device)
        self.adata2_label_CSL = torch.FloatTensor(self.adata2.obsm['label_CSL']).to(self.device)
        self.adata2_coord = torch.FloatTensor(self.adata2.obsm['spatial'].copy()).to(self.device)
        self.adata2_topk_indices = torch.LongTensor(self.adata2.obsm['att_sample'].copy()).to(self.device)
        self.adata2_edge_index = torch.LongTensor(self.adata2.uns['edge_index'].copy()).to(self.device)
        self.adata2_dim_input = self.adata2_features.shape[1] 
        self.adata2_dim_output = dim_output    # 64维

    def train(self):
        self.model1 = Encoder(
            self.adata1_dim_input, self.adata1_dim_output,
            self.graph_neigh, self.adata1_topk_indices, self.adata1_coord
        ).to(self.device)

        self.model2 = Encoder(
            self.adata2_dim_input, self.adata1_dim_output,
            self.graph_neigh, self.adata2_topk_indices, self.adata2_coord
        ).to(self.device)

        self.loss_CSL = nn.BCEWithLogitsLoss()

        self.z_fused_dim = self.cca_dim
        rna_num_hidden = 128
        atac_num_hidden = 128
        self.decoder_1 = buildNetwork([self.z_fused_dim]+[rna_num_hidden], input_dim=self.adata1_dim_input,activation="elu", dropout=0.0).to(self.device)
        self.decoder_2 = buildNetwork([self.z_fused_dim]+[atac_num_hidden], input_dim=self.adata2_dim_input,activation="elu", dropout=0.0).to(self.device)
        
        params = list(self.model1.parameters()) + list(self.model2.parameters()) + list(self.decoder_1.parameters()) + list(self.decoder_2.parameters())


        self.optimizer = torch.optim.Adam(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        print('Begin to train omics data...')
        self.model1.train()
        self.model2.train()

        for epoch in tqdm(range(self.epochs)):
            self.model1.train()
            self.model2.train()

            self.adata1_features_a = permutation(self.adata1_features)
            self.adata2_features_a = permutation(self.adata2_features)

            h1, z1, ret1, ret1_a = self.model1(
                self.adata1_features, self.adata1_features_a, self.adata1_edge_index
            )
            loss1_sl_1 = self.loss_CSL(ret1,   self.adata1_label_CSL)
            loss1_sl_2 = self.loss_CSL(ret1_a, self.adata1_label_CSL)
            loss1_sl   = loss1_sl_1 + loss1_sl_2
            loss1_rec  = F.mse_loss(self.adata1_features, z1)
            # loss_1 = self.alpha * loss1_rec + self.beta * loss1_sl

            h2, z2, ret2, ret2_a = self.model2(
                self.adata2_features, self.adata2_features_a, self.adata2_edge_index
            )
            loss2_sl_1 = self.loss_CSL(ret2,   self.adata2_label_CSL)
            loss2_sl_2 = self.loss_CSL(ret2_a, self.adata2_label_CSL)
            loss2_sl   = loss2_sl_1 + loss2_sl_2
            loss2_rec  = F.mse_loss(self.adata2_features, z2)
            # loss_2 = self.alpha * loss2_rec + self.beta * loss2_sl

            loss_rec = loss1_rec + loss2_rec
            loss_scl = loss1_sl + loss2_sl

            loss_kia = Kernel_identity_aligament_loss(h1, h2)
            
            E_joint_t, E_1, E_2  = CCAFS_torch(
                H_y=h1,   # 和训练阶段保持一致
                H_z=h2,
                adj=self.adj,
                cca_dim=self.cca_dim,
                beta=0.6
            )

            recon1_z_fused = self.decoder_1(E_1)
            recon2_z_fused = self.decoder_2(E_2)

            loss_rna  = F.mse_loss(self.adata1_features, recon1_z_fused)
            loss_atac  = F.mse_loss(self.adata2_features, recon2_z_fused)
            loss_fid = loss_rna + loss_atac

            total_loss = self.lambda_1 * loss_rec + self.lambda_2 * loss_scl + self.lambda_3 * loss_kia + self.lambda_4 * loss_fid

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

        with torch.no_grad():
            self.model1.eval()
            self.model2.eval()
            
            z1_final, x1_rec_final, _, _ = self.model1(
                self.adata1_features, self.adata1_features_a, self.adata1_edge_index
            )
            z2_final, x2_rec_final, _, _ = self.model2(
                self.adata2_features, self.adata2_features_a, self.adata2_edge_index
            )

            self.adata1_emb_rec = z1_final.detach().cpu().numpy()
            self.adata2_emb_rec = z2_final.detach().cpu().numpy()

            E_joint_t, E_1, E_2 = CCAFS_torch(
                H_y=z1_final,   # 和训练阶段保持一致
                H_z=z2_final,
                adj=self.adj,
                cca_dim=self.cca_dim,
                beta=0.6
            )
           
            emb_fuse_t = E_joint_t 
            self.adata1.obsm['co_emb'] = E_1.detach().cpu().numpy()
            self.adata2.obsm['co_emb'] = E_2.detach().cpu().numpy()

            emb_fuse_np = emb_fuse_t.detach().cpu().numpy()
            self.adata1.obsm['emb_fused'] = emb_fuse_np
            self.adata2.obsm['emb_fused'] = emb_fuse_np

            self.adata1.obsm['emb'] = self.adata1_emb_rec
            self.adata2.obsm['emb'] = self.adata2_emb_rec

            return self.adata1, self.adata2


