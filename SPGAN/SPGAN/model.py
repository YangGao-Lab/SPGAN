import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from tqdm import tqdm
from SPGAN.preprocess import adjacent_matrix_preprocessing
from torch_geometric.nn import GATConv
from torch.optim.lr_scheduler import StepLR
import numpy as np
from torch.nn.utils import spectral_norm # 导入谱归一化
from torch_geometric.nn import GCNConv 
class SEBlock(nn.Module):
    def __init__(self, in_channels=2, reduction_ratio=16):
        super(SEBlock, self).__init__() 
        # 定义全连接层
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        # 用于输出的激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, emb_latent_spatial, emb_latent_feature):
        # Squeeze: 全局平均池化（global average pooling）
        X_stacked = torch.stack([emb_latent_spatial, emb_latent_feature], dim=-1)  # [N, F, 2]
        s = X_stacked.mean(dim=0).mean(dim=0)  # [2] => global avg pool
        # Excitation: 使用全连接层计算通道的权重
        w = self.fc1(s)  # [2] => fc1
        w = F.relu(w)    # 激活函数
        w = self.fc2(w)  # [2] => fc2
        w = self.sigmoid(w)  # 使用 Sigmoid 激活，将权重限制在 [0, 1]
        # 加权操作
        X_weighted = F.relu(X_stacked * w)  # 广播乘
        # 将最后一维求和得到最终的嵌入表示
        emb_latent = X_weighted.sum(dim=-1)  # [N, F]
        return emb_latent
class WLGCN(nn.Module):
    def __init__(self, input_size, output_size, n_layers=2, hidden_size=64, dropout=0.1):
        super(WLGCN, self).__init__()
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GCNConv(hidden_size, hidden_size))
            self.batch_norms.append(nn.BatchNorm1d(hidden_size))  
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, feature, adj):
        adj = adj.to_sparse_coo() 
        edge_index = adj.indices()
        x = F.relu(self.input_layer(feature))
        for i in range(len(self.convs)):
            residual = x
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
            x = x + residual # <-- 核心：残差连接！
        x = self.output_layer(x)
        x = F.normalize(x, p=2, dim=1)
        return x 
class SEncoder(nn.Module):
    def __init__(self, in_dim, gcn_hidden_dim, gat_out_dim, gat_heads=4, dropout_rate=0.2):
        super(SEncoder, self).__init__()
        self.gcn = GCNConv(in_dim, gcn_hidden_dim)
        self.bn = nn.BatchNorm1d(gcn_hidden_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.gat = GATConv(gcn_hidden_dim, gcn_hidden_dim, heads=gat_heads, concat=False, dropout=dropout_rate)
        self.output_proj = nn.Linear(gcn_hidden_dim, gat_out_dim)
        
    def forward(self, features, edge_index):
        gcn_out = self.gcn(features, edge_index)
        gcn_out_stabilized = F.elu(self.bn(gcn_out))
        gcn_out_stabilized = self.dropout(gcn_out_stabilized)
        gat_out = self.gat(gcn_out_stabilized, edge_index)
        final_out = gat_out + gcn_out
        final_out = self.output_proj(final_out)
        return gat_out        

class Encoder_overall(Module):
    def __init__(self, dim_in_feat_omics1, dim_out_feat_omics1, dim_in_feat_omics2, dim_out_feat_omics2, datatype="simulation",dropout=0.1, act=F.relu, embed_dim=64, num_heads=4):
        super(Encoder_overall, self).__init__()
        self.dim_in_feat_omics1 = dim_in_feat_omics1
        self.dim_in_feat_omics2 = dim_in_feat_omics2
        self.dim_out_feat_omics1 = dim_out_feat_omics1
        self.dim_out_feat_omics2 = dim_out_feat_omics2
        self.datatype = datatype
        self.dropout = dropout
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.act = act
        self.hidden_channels=64
        if self.datatype == 'SPOTS' or self.datatype == '10x' or self.datatype == 'simulation':
            self.encoder_omics1 = Encoder(self.dim_in_feat_omics1, self.dim_out_feat_omics1)
            self.encoder_omics2 = SEncoder(self.dim_in_feat_omics2, self.hidden_channels,self.dim_out_feat_omics2)

        elif self.datatype == 'E18.5 mouse brain' or self.datatype =='E13 mouse embryos': 
            self.encoder_omics1 = WLGCN(self.dim_in_feat_omics1, self.dim_out_feat_omics1)
            self.encoder_omics2 = SEncoder(self.dim_in_feat_omics2, self.hidden_channels,self.dim_out_feat_omics2)
        
        self.E_A = Encoder(self.dim_in_feat_omics1, self.dim_out_feat_omics1)
        self.E_B = Encoder(self.dim_in_feat_omics2, self.dim_out_feat_omics2)
        self.G_A = generator(self.dim_out_feat_omics1, self.dim_in_feat_omics1)
        self.G_B = generator(self.dim_out_feat_omics2, self.dim_in_feat_omics2)
        self.D_A = discriminator(64)
        self.D_B = discriminator(64)
        self.D_Z = discriminator(64)
        self.G_AB = generator(self.dim_out_feat_omics1, self.dim_out_feat_omics2)
        self.G_BA = generator(self.dim_out_feat_omics2, self.dim_out_feat_omics1)
        self.SEBlock1=SEBlock()
        self.SEBlock2=SEBlock()
        self.SEBlock3=SEBlock()

        
    def forward(self, features_omics1, features_omics2, adj_spatial_omics1, adj_feature_omics1, adj_spatial_omics2, adj_feature_omics2):

        emb_latent_spatial_omics1 = self.encoder_omics1(features_omics1, adj_spatial_omics1)  
        emb_latent_spatial_omics2 = self.encoder_omics2(features_omics2, adj_spatial_omics2)
        
        # graph2特征邻接图
        emb_latent_feature_omics1 = self.encoder_omics1(features_omics1, adj_feature_omics1)
        emb_latent_feature_omics2 = self.encoder_omics2(features_omics2, adj_feature_omics2)

        emb_latent_omics1=self.SEBlock2(emb_latent_spatial_omics1,emb_latent_feature_omics1)
        emb_latent_omics2=self.SEBlock2(emb_latent_spatial_omics2,emb_latent_feature_omics2)
        emb_latent_combined=self.SEBlock2(emb_latent_omics1,emb_latent_omics2)
        z_A = emb_latent_omics1 
        z_B = emb_latent_omics2

        x_Arecon = self.G_A(emb_latent_combined,adj_spatial_omics1)#[3484, 64] → [3484, 30]
        x_Brecon = self.G_B(emb_latent_combined,adj_spatial_omics2)#[3484, 64] → [3484, 30]

        #GAb/GBa/   假的标签
        x_Atob = self.G_B(z_A.detach(),adj_spatial_omics2)#64-50    # x_Atob = self.G_AB(z_A.detach(),adj_spatial_omics2)#[3484, 64]--[3484, 30]
        x_Btoa = self.G_A(z_B.detach(),adj_spatial_omics1)          # x_Btoa = self.G_BA(z_B.detach(),adj_spatial_omics1)#[3484, 64]--[3484, 30]
        #GaB/GbA    循环
        z_btoA =  self.encoder_omics1(x_Btoa,adj_spatial_omics1)#50-64  # z_btoA = self.G_BA(x_Atob,adj_spatial_omics2)# [3484, 30] → E_B(30, 64)
        z_atoB  = self.encoder_omics2(x_Atob,adj_spatial_omics2)         # z_atoB = self.G_AB(x_Btoa,adj_spatial_omics1)# [3484, 30] → E_B(30, 64)

        #D1/D2
        D_r1=self.D_A(z_A,adj_spatial_omics1)
        D_f1=self.D_A(z_btoA,adj_spatial_omics1)
        D_r2=self.D_B(z_B,adj_spatial_omics2)
        D_f2=self.D_B(z_atoB,adj_spatial_omics2)  

        real = torch.cat([D_r1, D_r2], dim=0)
        fake = torch.cat([D_f1, D_f2], dim=0) 

        DZ_pred_A = self.D_Z(z_A, adj_spatial_omics1)
        DZ_pred_B = self.D_Z(z_B, adj_spatial_omics2)
        
        results = {'emb_latent_omics1':z_A,
                   'emb_latent_omics2':z_B,
                   'emb_latent_combined':emb_latent_combined,
                   'emb_recon_omics1':x_Arecon,
                   'emb_recon_omics2':x_Brecon,
                   'emb_latent_omics1_across_recon':z_btoA,
                   'emb_latent_omics2_across_recon':z_atoB,
                    'real':real,
                    'fake':fake,
                    'x_Atob':x_Atob,
                    'x_Btoa':x_Btoa,
                    "DZ_pred_A": DZ_pred_A, "DZ_pred_B": DZ_pred_B
                   }
        
        return results    

class Encoder(Module): 
    def __init__(self, in_feat, out_feat, dropout=0.1, act=F.relu):
        #in_feat输入特征的维度
        super(Encoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act
        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat)) 
        self.reset_parameters()
        
    def reset_parameters(self):
        #Xavier 初始化参数
        torch.nn.init.xavier_uniform_(self.weight)
        
    def forward(self, feat, adj):
        x = torch.mm(feat, self.weight)
        x = torch.spmm(adj, x)
        x = F.dropout(x, self.dropout, training=self.training)
        return x   
class generator(Module):
    def __init__(self, in_feat, out_feat, dropout=0.1, act=F.relu):
        super(generator, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act
        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat))
        self.reset_parameters()
        
    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)
        
    def forward(self, feat, adj):
        x = torch.mm(feat, self.weight)
        x = torch.spmm(adj, x)
        # x = F.leaky_relu(x, 0.2)
        x = F.dropout(x, self.dropout, training=self.training)
        
        return x

class discriminator(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout_rate=0.1):
        super().__init__()
        # 核心改动 1: 对GCN层和线性层应用谱归一化 spectral_norm 会约束层的权重，使其更加稳定，是稳定GAN训练的利器  注意: GCNConv本身不是标准的nn.Module，直接包装可能不奏效。 更稳健的做法是只对最终的线性层进行归一化，或者深入GCNConv源码对其内部线性层进行包装。 这里我们先对最终的线性层进行归一化，这是最直接且有效的。
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.linear = spectral_norm(nn.Linear(hidden_channels, 1)) # 对线性层应用谱归一化
        # 核心改动 2: 添加Dropout层
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x, edge_index):
        x = F.leaky_relu(self.conv1(x, edge_index), 0.2)
        x = self.dropout(x) # 在层与层之间应用Dropout
        x = F.leaky_relu(self.conv2(x, edge_index), 0.2) # 替换
        x = self.dropout(x) # 再次应用Dropout
        score = self.linear(x)  # [N, 1]
        return score  