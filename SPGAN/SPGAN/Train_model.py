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
from SPGAN.model import Encoder_overall
class Train_SPGAN:
    def __init__(self, 
        data,
        datatype = '10x',
        device= torch.device('cpu'),
        random_seed = 2025,
        learning_rate=0.001,
        weight_decay=0.0001,
        epochs=200, 
        dim_input=3000,
        dim_output=64,
        weight_factors = [1,5,1,10],
        wnn_epoch = 300,       # 前期训练轮数
        max_patience_aft = 30, # 后期允许最大无提升轮数
        min_stop = 200          # 最少训练轮数，保证早停前训练
        ):

        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.learning_rate=learning_rate
        self.weight_decay=weight_decay
        self.epochs=epochs
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.weight_factors = weight_factors
        self.wnn_epoch = wnn_epoch
        self.max_patience_aft = max_patience_aft
        self.min_stop = min_stop
        self.patience_aft = 0
        self.patience_bef = 0

        # adj
        self.adata_omics1 = self.data['adata_omics1']
        self.adata_omics2 = self.data['adata_omics2']
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2)
        self.adj_spatial_omics1 = self.adj['adj_spatial_omics1'].detach().to_sparse_csr().to(self.device)
        self.adj_spatial_omics2 = self.adj['adj_spatial_omics2'].detach().to_sparse_csr().to(self.device)
        self.adj_feature_omics1 = self.adj['adj_feature_omics1'].detach().to_sparse_csr().to(self.device)
        self.adj_feature_omics2 = self.adj['adj_feature_omics2'].detach().to_sparse_csr().to(self.device)

        # feature
        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm['feat'].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm['feat'].copy()).to(self.device)
        
        self.n_cell_omics1 = self.adata_omics1.n_obs
        self.n_cell_omics2 = self.adata_omics2.n_obs
        
        # dimension of input feature
        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]
        self.dim_output1 = self.dim_output
        self.dim_output2 = self.dim_output
        if self.datatype == 'SPOTS':
           self.epochs = 600 
           self.weight_factors = [1,5,1,5]
           self.beta=0.7
           self.learning_rate=0.0001
        elif self.datatype == 'Stereo-CITE-seq':
           self.epochs = 1500 
           self.weight_factors = [1,10,1,10]
           
        elif self.datatype == '10x':
           self.epochs = 400
           self.weight_factors = [1,5,1,10]
           self.beta=0.7
           self.learning_rate=0.0002
        elif self.datatype == 'simulation':
           self.epochs = 600
           self.weight_factors = [1,5,1,10]
           self.beta=0.7
           self.learning_rate=0.0002
        elif self.datatype == 'E18.5 mouse brain': 
           self.epochs = 600
           self.weight_factors = [1,5,1,5]
           self.beta=0.7
           self.learning_rate=0.00015
        elif self.datatype == 'E13 mouse embryos': 
           self.epochs = 800
           self.weight_factors = [1,5,1,5]
           self.beta=0.7
           self.learning_rate=0.00015
    def train(self):
        lr=self.learning_rate
        self.model = Encoder_overall(self.dim_input1, self.dim_output1, self.dim_input2, self.dim_output2,datatype=self.datatype,).to(self.device)
        params_G = list(self.model.encoder_omics1.parameters()) + \
                    list(self.model.encoder_omics2.parameters()) + \
                    list(self.model.E_A.parameters()) + list(self.model.E_B.parameters()) + \
                    list(self.model.G_A.parameters()) + list(self.model.G_B.parameters()) + \
                    list(self.model.SEBlock2.parameters())
        # D 参数只包括两个 Discriminator
        params_D = list(self.model.D_A.parameters()) + list(self.model.D_B.parameters())
        # 为 G 和 D 分别创建 Adam 优化器，注意 betas=(0.5, 0.999) 是 GAN 训练的推荐值
        self.optimizer_G = torch.optim.Adam(params_G, lr=lr, betas=(0.5, 0.999))
        self.optimizer_D = torch.optim.Adam(params_D, lr=lr, betas=(0.5, 0.999))
        self.optimizer_DZ = torch.optim.Adam(self.model.D_Z.parameters(), lr=lr, betas=(0.5, 0.999))
        self.model.train()
        a,b,c,d = self.weight_factors
        beta=self.beta
        for epoch in range(self.epochs):
            with torch.no_grad():
                results_for_D = self.model(self.features_omics1, self.features_omics2, self.adj_spatial_omics1, self.adj_feature_omics1, self.adj_spatial_omics2, self.adj_feature_omics2)
        
            # 从结果中提取真实的和伪造的隐空间向量
            real_emb_A = results_for_D['emb_latent_omics1']
            real_emb_B = results_for_D['emb_latent_omics2']
            fake_emb_A_from_B = results_for_D['emb_latent_omics1_across_recon']
            fake_emb_B_from_A = results_for_D['emb_latent_omics2_across_recon']

            self.optimizer_D.zero_grad()
            # 对真实样本的判别 (这部分会追踪梯度)
            D_r1 = self.model.D_A(real_emb_A, self.adj_spatial_omics1)
            D_r2 = self.model.D_B(real_emb_B, self.adj_spatial_omics2)
            # 对伪造样本的判别 (这部分会追踪梯度)
            D_f1 = self.model.D_A(fake_emb_A_from_B, self.adj_spatial_omics1)
            D_f2 = self.model.D_B(fake_emb_B_from_A, self.adj_spatial_omics2)
            real_output = torch.cat([D_r1, D_r2], dim=0)
            fake_output = torch.cat([D_f1, D_f2], dim=0)
            real_label = torch.full_like(real_output, 0.9)
            fake_label = torch.full_like(fake_output, 0.1)
            loss_D_real = F.binary_cross_entropy_with_logits(real_output, real_label)
            loss_D_fake = F.binary_cross_entropy_with_logits(fake_output, fake_label)
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            # --- 只对 D 进行反向传播和更新 ---
            loss_D.backward()
            self.optimizer_D.step()

            self.optimizer_DZ.zero_grad()
            # 送入 domain discriminator (D_Z)
            pred_A = self.model.D_Z(real_emb_A, self.adj_spatial_omics1)
            pred_B = self.model.D_Z(real_emb_B, self.adj_spatial_omics2) # 注意 adj 的使用
            loss_DZ = (F.binary_cross_entropy_with_logits(pred_A, torch.ones_like(pred_A)) + F.binary_cross_entropy_with_logits(pred_B, torch.zeros_like(pred_B))) * 0.5
            loss_DZ.backward()
            self.optimizer_DZ.step()
 
            self.optimizer_G.zero_grad()
            results_for_G = self.model(self.features_omics1, self.features_omics2, self.adj_spatial_omics1, self.adj_feature_omics1, self.adj_spatial_omics2, self.adj_feature_omics2)
            # 1. 重建损失
            loss_AE_A  = F.mse_loss(self.features_omics1, results_for_G['emb_recon_omics1'])
            loss_AE_B = F.mse_loss(self.features_omics2, results_for_G['emb_recon_omics2'])
            loss_AE = a*loss_AE_A + b*loss_AE_B
            # 2. 循环一致性损失
            loss_LA_AtoB = F.mse_loss(results_for_G['emb_latent_omics1'], results_for_G['emb_latent_omics1_across_recon'])
            loss_LA_BtoA  = F.mse_loss(results_for_G['emb_latent_omics2'], results_for_G['emb_latent_omics2_across_recon'])
            loss_LA = c*loss_LA_AtoB + d* loss_LA_BtoA
            # 3. G 的对抗损失 (目标是欺骗 D，让 D 把 fake 判断为 real)
            loss_G_adv = F.binary_cross_entropy_with_logits(results_for_G['fake'], real_label)
            # 4. 使得两个模态的嵌入在判别器 DZ 上无法区分
            # 目标是让 E_B 生成的 z_B 在 D_Z 看来像 z_A (标签为1)
            pred_A_for_G = results_for_G['DZ_pred_A']
            pred_B_for_G = self.model.D_Z(results_for_G['emb_latent_omics2'], self.adj_spatial_omics1)
            loss_G_adv_Z = F.binary_cross_entropy_with_logits(pred_B_for_G, torch.ones_like(pred_B_for_G))
            loss_G_adv_Z = 0.5 * (F.binary_cross_entropy_with_logits(pred_A_for_G, torch.zeros_like(pred_A_for_G))+ F.binary_cross_entropy_with_logits(pred_B_for_G, torch.ones_like(pred_B_for_G)))


            # --- 组合 G 的总损失 ---
            alpha =1 / (1 + np.exp(-10 * (epoch / self.epochs - 0.5)))
            # alpha =1 / (1 + np.exp(10*(epoch / self.epochs - 0.5)))
            #alpha=epoch / self.epochs
            #alpha = 0.5 * (1 - np.cos(np.pi  * (epoch / self.epochs)))
            loss_G = loss_AE + loss_LA + alpha * loss_G_adv+ beta * loss_G_adv_Z
            
            # --- 只对 G 进行反向传播和更新 ---
            loss_G.backward()
            self.optimizer_G.step()

            if epoch % 10 == 0:
                #print(f"Epoch {epoch}/{self.epochs}, Loss: {train_loss.item():.6f}")
                    print(
                        f"Epoch {epoch}/{self.epochs}, "
                        f"loss_D:{loss_D.item():.6f} "
                        f"loss_DZ:{loss_DZ.item():.6f} "
                        f"loss_G:{loss_G.item():.6f} "
                    )


        
        print("Model training finished!\n")    
        #进入模型验证
        with torch.no_grad():
          self.model.eval()
          results = self.model(self.features_omics1, self.features_omics2, self.adj_spatial_omics1, self.adj_feature_omics1, self.adj_spatial_omics2, self.adj_feature_omics2)
 
        emb_omics1 = F.normalize(results['emb_latent_omics1'], p=2, eps=1e-12, dim=1)  
        emb_omics2 = F.normalize(results['emb_latent_omics2'], p=2, eps=1e-12, dim=1)
        emb_combined = F.normalize(results['emb_latent_combined'], p=2, eps=1e-12, dim=1)
        
        output = {'emb_latent_omics1': emb_omics1.detach().cpu().numpy(),
                  'emb_latent_omics2': emb_omics2.detach().cpu().numpy(),
                  'SPGAN': emb_combined.detach().cpu().numpy(),
                }
        
        return output
