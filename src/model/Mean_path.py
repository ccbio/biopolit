import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        '..', '..', '..'))        
sys.path.insert(0, proj_root)  

import torch
import torch.nn as nn
from src.model.MB_new.model_utils import FeedForward


class MeanPath(nn.Module):
    """
    仅 WS I 单模态版本，omics 分支全部删除。
    函数名：mean_path
    """
    def __init__(
        self,
        wsi_embedding_dim=1024,
        wsi_projection_dim=256,
        dropout=0.1,
        num_classes=4,
    ):
        super().__init__()

        self.wsi_embedding_dim   = wsi_embedding_dim
        self.wsi_projection_dim  = wsi_projection_dim
        self.num_classes         = num_classes

        # WSI 投影
        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        # 简单的均值池化 + 分类头
        self.feed_forward = FeedForward(self.wsi_projection_dim, dropout=dropout)
        self.layer_norm   = nn.LayerNorm(self.wsi_projection_dim)

        self.to_logits = nn.Sequential(
            nn.Linear(self.wsi_projection_dim, self.wsi_projection_dim // 4),
            nn.ReLU(),
            nn.Linear(self.wsi_projection_dim // 4, self.num_classes),
        )

    def mean_path(self, x_path, return_attn=False):
        """
        仅接受 WSI 特征。
        参数
        ----
        x_path: [B, N, 1024]  WSI 实例特征
        return_attn: 为保持接口兼容保留，实际恒返回 None

        返回
        ----
        logits: [B, num_classes]
        若 return_attn=True，额外返回 3 个 None，避免下游代码改动。
        """
        # 投影
        wsi_embed = self.wsi_projection_net(x_path)          # [B, N, 256]

        # 均值池化
        wsi_embed = torch.mean(wsi_embed, dim=1)             # [B, 256]

        # 前馈 + 层归一化
        wsi_embed = self.feed_forward(wsi_embed)
        wsi_embed = self.layer_norm(wsi_embed)

        # 分类
        logits = self.to_logits(wsi_embed)

        if return_attn:
            return logits, None, None, None
        return logits


# ------------------------------------------------------------------
# 快速测试
# ------------------------------------------------------------------
if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    B, N, in_dim, n_cls = 2, 200, 1024, 4
    fake_wsi = torch.randn(B, N, in_dim).to(device)

    model = MeanPath(
        wsi_embedding_dim=in_dim,
        wsi_projection_dim=256,
        num_classes=n_cls,
        dropout=0.1
    ).to(device)

    model.eval()
    with torch.no_grad():
        logits, *_ = model.mean_path(fake_wsi, return_attn=True)

    print("logits shape:", logits.shape)      # 应为 [B, n_cls]