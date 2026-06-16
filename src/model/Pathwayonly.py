import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        '..', '..', '..'))        
sys.path.insert(0, proj_root)  

import torch
import numpy as np 
from torch import nn
from src.model.MB_new.model_utils import MLP_Block



"""
Modeling Dense Multimodal Interactions Between Biological Pathways and Histology for Survival Prediction
"""
"""
PathwayOnly-极简版
"""
import torch
import torch.nn as nn
from src.model.MB_new.model_utils import MLP_Block   # 保持与你仓库一致

class PathwayOnly(nn.Module):
    def __init__(self, omic_sizes, num_classes=4, dropout=0.1):
        super(PathwayOnly, self).__init__()
        self.num_pathways = len(omic_sizes)

        # 每条通路独立 MLP：任意长度 → 256
        hidden = 256
        self.path_mlps = nn.ModuleList(
            [nn.Sequential(
                MLP_Block(dim1=dim, dim2=hidden, dropout=dropout),
                MLP_Block(dim1=hidden, dim2=hidden, dropout=dropout)
            ) for dim in omic_sizes]
        )

        # 拼接后 256*P → 4
        self.to_logits = nn.Linear(hidden * self.num_pathways, num_classes)

    def forward(self, **kwargs):
        # 1. 取出蛋白通路
        x_omic = [kwargs[f'x_omic{i}'] for i in range(1, self.num_pathways + 1)]
        # 2. 各通路 MLP + 平均池化
        path_emb = []
        for feat, mlp in zip(x_omic, self.path_mlps):
            feat = feat.float()                  # [B, n_genes]
            emb = mlp(feat)                      # [B, 256]
            emb = emb.mean(dim=0, keepdim=True)  # [1, 256]  直接平均
            path_emb.append(emb)
        # 3. 拼接 → 分类
        embed = torch.cat(path_emb, dim=1)       # [1, 256*P]
        logits = self.to_logits(embed)           # [1, 4]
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

   # ---- 模型 ----
    model = PathwayOnly(omic_sizes=omic_sizes, num_classes=n_classes, dropout=0.1).to(device)

    # ---- 构造 kwargs：x_path 占位即可 ----
    kwargs_test = {"x_path": torch.zeros(batch_size, 1, 1).to(device), "return_attn": False}
    for i, omic_tensor in enumerate(omic_list, 1):
        kwargs_test[f"x_omic{i}"] = omic_tensor.to(device)

    # ---- 前向 ----
    model.eval()
    with torch.no_grad():
        logits = model(**kwargs_test)

    print(">>> 测试通过！ logits 形状：", logits.shape)   # [1, 4]
# ========== 补充结束 ==========





