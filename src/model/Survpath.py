import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        '..', '..', '..'))        
sys.path.insert(0, proj_root)  

import torch
import numpy as np 
from torch import nn
from src.model_utils import FeedForward, MMAttentionLayer,SNN_Block,BilinearFusion,MLP_Block,KAN_MLP_Block



"""
Modeling Dense Multimodal Interactions Between Biological Pathways and Histology for Survival Prediction
"""


class SurvPath(nn.Module):
    def __init__(
        self, 
        omic_sizes=[100, 200, 300, 400, 500, 600],
        wsi_embedding_dim=1024,
        dropout=0.1,
        num_classes=4,
        wsi_projection_dim=256,
        omic_names = [],
        ):
        super(SurvPath, self).__init__()

        #---> general props
        self.num_pathways = len(omic_sizes)
        self.dropout = dropout

        #---> omics preprocessing for captum
        if omic_names != []:
            self.omic_names = omic_names
            all_gene_names = []
            for group in omic_names:
                all_gene_names.append(group)
            all_gene_names = np.asarray(all_gene_names)
            all_gene_names = np.concatenate(all_gene_names)
            all_gene_names = np.unique(all_gene_names)
            all_gene_names = list(all_gene_names)
            self.all_gene_names = all_gene_names

        #---> wsi props
        self.wsi_embedding_dim = wsi_embedding_dim 
        self.wsi_projection_dim = wsi_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        #---> omics props
        self.init_per_path_model(omic_sizes)

        #---> cross attention props
        self.identity = nn.Identity() # use this layer to calculate ig
        self.cross_attender = MMAttentionLayer(
            dim=self.wsi_projection_dim,
            dim_head=self.wsi_projection_dim // 2,
            heads=1,
            residual=False,
            dropout=0.1,
            num_pathways = self.num_pathways
        )

        #---> logits props 
        self.num_classes = num_classes
        self.feed_forward = FeedForward(self.wsi_projection_dim // 2, dropout=dropout)
        self.layer_norm = nn.LayerNorm(self.wsi_projection_dim // 2)

        # when both top and bottom blocks 
        self.to_logits = nn.Sequential(
                nn.Linear(self.wsi_projection_dim, int(self.wsi_projection_dim/4)),
                nn.ReLU(),
                nn.Linear(int(self.wsi_projection_dim/4), self.num_classes)
            )
        
    def init_per_path_model(self, omic_sizes):
        hidden = [256, 256]
        sig_networks = []
        for input_dim in omic_sizes:
            fc_omic = [KAN_MLP_Block(dim1=input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(KAN_MLP_Block(dim1=hidden[i], dim2=hidden[i+1], dropout=0.25))
            sig_networks.append(nn.Sequential(*fc_omic))
        self.sig_networks = nn.ModuleList(sig_networks)    
    
    def forward(self, **kwargs):

        wsi = kwargs['x_path']
        x_omic = [kwargs['x_omic%d' % i] for i in range(1,self.num_pathways+1)]
        mask = None
        return_attn = kwargs["return_attn"]
        
        #---> get pathway embeddings 
        h_omic = [self.sig_networks[idx].forward(sig_feat.float()) for idx, sig_feat in enumerate(x_omic)] ### each omic signature goes through it's own FC layer
        h_omic_bag = torch.stack(h_omic, dim=1)### omic embeddings are stacked (to be used in co-attention)

        #---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)
        tokens = torch.cat([h_omic_bag, wsi_embed], dim=1)
        tokens = self.identity(tokens)
        
        if return_attn:
            mm_embed, attn_pathways, cross_attn_pathways, cross_attn_histology, cross_attn_2d = self.cross_attender(x=tokens, mask=mask if mask is not None else None, return_attention=True)
        else:
            mm_embed = self.cross_attender(x=tokens, mask=mask if mask is not None else None, return_attention=False)

        #---> feedforward and layer norm 
        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)
        
        #---> aggregate 
        # modality specific mean 
        paths_postSA_embed = mm_embed[:, :self.num_pathways, :]
        paths_postSA_embed = torch.mean(paths_postSA_embed, dim=1)

        wsi_postSA_embed = mm_embed[:, self.num_pathways:, :]
        wsi_postSA_embed = torch.mean(wsi_postSA_embed, dim=1)

        # when both top and bottom block
        embedding = torch.cat([paths_postSA_embed, wsi_postSA_embed], dim=1) #---> both branches
        # embedding = paths_postSA_embed #---> top bloc only
        # embedding = wsi_postSA_embed #---> bottom bloc only

        # embedding = torch.mean(mm_embed, dim=1)
        #---> get logits
        logits = self.to_logits(embedding)

        if return_attn:
            return logits, attn_pathways, cross_attn_pathways, cross_attn_histology, cross_attn_2d
        else:
            return logits
        

    def captum(self, *args):
        """
        位置参数列表：
        args[:-1]  ->  omic_0 ~ omic_{P-1}  共 P 条通路
        args[-1]   ->  wsi
        P = self.num_pathways 运行时自动决定，无需硬编码
        """
        device = next(self.parameters()).device          # 模型所在设备
        args = [x.to(device) for x in args]              # 全部搬过去
        omic_list = list(args[:-1])
        wsi       = args[-1]

        h_omic = [self.sig_networks[idx](sig_feat)
                for idx, sig_feat in enumerate(omic_list)]
        h_omic_bag = torch.stack(h_omic, dim=1)

        wsi_embed = self.wsi_projection_net(wsi)
        tokens = torch.cat([h_omic_bag, wsi_embed], dim=1)
        tokens = self.identity(tokens)

        mm_embed = self.cross_attender(tokens, mask=None, return_attention=False)

        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)

        paths_postSA_embed = torch.mean(mm_embed[:, :self.num_pathways, :], dim=1)
        wsi_postSA_embed   = torch.mean(mm_embed[:, self.num_pathways:, :], dim=1)
        embedding = torch.cat([paths_postSA_embed, wsi_postSA_embed], dim=1)

        logits = self.to_logits(embedding)
        return logits
    
    def captum_path(self, *args):
        """
        输入：(*omic_list, wsi)
        内部把每条通路先 sum→[B,1]，再 expand 到 256 维，后续与训练一致
        返回：logits
        """
        device = next(self.parameters()).device
        args = [x.to(device) for x in args]
        omic_list = args[:-1]
        wsi       = args[-1]

        # 折叠成通路级
        path_score = [o.sum(dim=1, keepdim=True) for o in omic_list]   # [B,1] * P
        path_vec   = torch.cat(path_score, dim=1)                      # [B,P]

        # 复用已有权重
        h_omic = [self.sig_networks[i](path_vec[:, i:i+1])
                  for i in range(self.num_pathways)]
        h_omic_bag = torch.stack(h_omic, dim=1)        # [B,P,256]

        wsi_embed = self.wsi_projection_net(wsi)
        tokens = torch.cat([h_omic_bag, wsi_embed], dim=1)
        mm_embed = self.cross_attender(tokens)
        mm_embed = self.layer_norm(self.feed_forward(mm_embed))

        p_emb = torch.mean(mm_embed[:, :self.num_pathways, :], dim=1)
        w_emb = torch.mean(mm_embed[:, self.num_pathways:, :], dim=1)
        logits = self.to_logits(torch.cat([p_emb, w_emb], 1))
        return logits

        



if __name__ == "__main__":
    import torch
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import normalize

    # 0. 设备统一
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1. 构造超参
    n_instances       = 200
    path_input_dim    = 1024
    omic_input_dim    = 321
    n_classes         = 4
    num_pathways      = 15
    wsi_proj_dim      = 256
    omic_hidden       = 256
    batch_size        = 1

    # 2. 造 df_comp
    np.random.seed(0)
    df_comp = pd.DataFrame(
        np.random.randint(0, 2, size=(omic_input_dim, num_pathways))
    )
    # 3. 造数据
    data_WSI   = torch.randn(batch_size, n_instances, path_input_dim).to(device)
    data_omics = torch.randn(batch_size, omic_input_dim).to(device)
    # 4. 通用函数：把 omics 拆成 15 条通路并 padding 到固定长度 50
    def split_omics(omics_vec, df_comp):
        """
        omics_vec: [B, 321]  模拟的真实测序数据
        df_comp  : [321, 15] 0/1 成分矩阵，每列是一条通路
        return
            omic_list : list[tensor]  长度=15，每个 tensor [B, n_genes_in_path]
            omic_sizes: list[int]     每条通路的真实基因数
        """
        omic_list  = []
        omic_sizes = []
        for p in range(df_comp.shape[1]):          # 逐列
            idx = df_comp.index[df_comp.iloc[:, p] > 0].tolist()
            sel = omics_vec[:, idx]                # [B, n_genes_in_path]
            omic_list.append(sel)
            omic_sizes.append(sel.shape[1])        # 真实长度
        return omic_list, omic_sizes

    
    # ========== 以下为补充的测试部分 ==========
    # 5. 拆分 omics → 15 条通路
    omic_list, omic_sizes = split_omics(data_omics, df_comp)
    # 6. 构造模型
    model = SurvPath(
        omic_sizes=omic_sizes,            # 每条通路实际基因数
        wsi_embedding_dim=path_input_dim,
        wsi_projection_dim=wsi_proj_dim,
        num_classes=n_classes,
        dropout=0.1
    ).to(device)

    # 7. 构造 kwargs
    kwargs_test = {
        "x_path": data_WSI,
        "return_attn": False
    }
    for i, omic_tensor in enumerate(omic_list, 1):
        kwargs_test[f"x_omic{i}"] = omic_tensor.to(device)

    # 8. 前向一次
    model.eval()
    with torch.no_grad():
        logits = model(**kwargs_test)

    # 9. 打印结果
    print(">>> 测试通过！ logits 形状：", logits.shape)
# ========== 补充结束 ==========





