import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import h5py

def init_random_seed(random_seed=2025):
    """Initialize random seeds for reproducibility"""
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def adjust_learning_rate(optimizer, epoch, lr_init, T_max, eta_min=1e-6):
    new_lr = eta_min + (lr_init - eta_min) * (1 + np.cos(np.pi * epoch / T_max)) / 2
    for pg in optimizer.param_groups:
        pg['lr'] = new_lr
    return new_lr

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



def build_pathway_df_mask(gmt_path: str,
                          gene_order: list[str] | pd.Index,
                          min_coverage: float = 0.5):
    """
    读取 GMT → 按论文 90 % 规则过滤通路 → 生成 0-1 矩阵 + 掩码字典
    完全替换你原来的函数
    """
    # ---------- 1. 读 GMT ----------
    pw2genes_raw = {}
    with open(gmt_path, encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            pw = parts[0]
            genes = [g for g in parts[2:] if g]   # 去掉空字符串
            pw2genes_raw[pw] = genes

    # ---------- 2. 基因集合快速查找 ----------
    avail_genes = set(gene_order)
    gene2idx = {g: i for i, g in enumerate(gene_order)}

    # ---------- 3. 按覆盖率过滤 ----------
    pathways, mat_rows = [], []
    for pw, genes in pw2genes_raw.items():
        n_total = len(genes)
        if n_total == 0:
            continue
        genes_here = [g for g in genes if g in avail_genes]
        if len(genes_here) / n_total >= min_coverage:
            pathways.append(pw)
            # 0-1 行向量
            row = np.zeros(len(gene_order), dtype=np.uint8)
            idx = [gene2idx[g] for g in genes_here]
            row[idx] = 1
            mat_rows.append(row)

    # ---------- 4. 组装 DataFrame ----------
    pathway_df = pd.DataFrame(np.vstack(mat_rows),
                              index=pathways,
                              columns=gene_order)

    # ---------- 5. 掩码字典 ----------
    mask_dict = {pw: pathway_df.loc[pw].astype(bool).values
                 for pw in pathways}
     # 6. 新增：统计这些通路一共用了多少个不同的基因
    total_genes = int(pathway_df.sum(axis=0).astype(bool).sum())
    print(f"[{os.path.basename(gmt_path)}]  保留通路 {len(pathways)} 条，"
          f"共涉及基因 {total_genes} 个（去重）")

    return pathway_df, pathways, mask_dict
def build_protein_table(pathways_df, split_df,expr, fold_key, split,ppi=None):
    expr.index = expr.index.astype(str).str.strip()
    sub = split_df[split_df[fold_key] == split]
    samples_split = sub.index.str.strip().tolist()
    # 关键：把成分矩阵的列名换成 0~6999 的整数编号
    comp_mat = pathways_df.values                       # ndarray [n_pw, 7000] 0/1
    comp_df  = pd.DataFrame(comp_mat,
                            index=pathways_df.index,
                            columns=range(expr.shape[1]))  # 列名 0 1 2 ... 6999
    if ppi is not None:
        ppi = ppi.loc[range(expr.shape[1]), range(expr.shape[1])]
        src_all, dst_all = np.where(ppi.values == 1)
        ppi_edge_index = torch.LongTensor([src_all, dst_all])  # (2, E)  E 可为 0
    slide_table = []
    for sample in samples_split:
        if sample not in expr.index:
            continue
        label = sub.loc[sample, 'group']
        omics_vec = expr.loc[sample].values.astype(np.float32).reshape(1, -1)  # [1, 7000]

        # 现在 comp_df 的列号是整数，split_omics 返回的 idx 也是整数，numpy 就能索引了
        omic_list, omic_sizes = split_omics(omics_vec, comp_df.T)  # T→[7000, n_pw]



        if ppi is not None:
            edge_index_list = []                       # ← 新增
            for p in range(comp_df.shape[1]):          # 逐 pathway
                # 1. 基因整数索引
                gene_idx = comp_df.index[comp_df.iloc[:, p] > 0].tolist()  # list[int]
                # 2. 切 PPI 子图
                genes_set = set(gene_idx)
                mask = np.isin(src_all, genes_set) & np.isin(dst_all, genes_set)
                sub_src, sub_dst = src_all[mask], dst_all[mask]
                # 重映射到 0…N_p-1
                gene2idx = {g: i for i, g in enumerate(gene_idx)}
                sub_src = np.vectorize(gene2idx.get)(sub_src)
                sub_dst = np.vectorize(gene2idx.get)(sub_dst)
                edge_index_list.append(torch.LongTensor([sub_src, sub_dst]))                   
        else:
            edge_index_list = []
        slide_table.append({
            'slide_id':   sample,
            'label':      label,
            'omic_list':  [torch.from_numpy(t[0]) for t in omic_list],
            'omic_sizes': omic_sizes,
            'ppi':edge_index_list
        })

    return slide_table


def check_slide_consistency(path_table, prot_table, split_name="train"):
    """
    保证两个表的 slide_id 集合相同且顺序完全一致
    """
    path_ids = [d['slide_id'] for d in path_table]
    prot_ids = [d['slide_id'] for d in prot_table]

    if len(path_ids) != len(prot_ids):
        raise RuntimeError(
            f"[{split_name}] 表长度不一致：path={len(path_ids)} vs prot={len(prot_ids)}"
        )

    # 集合是否相同
    set_diff = set(path_ids) ^ set(prot_ids)
    if set_diff:
        raise RuntimeError(
            f"[{split_name}] slide_id 集合不一致，差异样本：{set_diff}"
        )

    # 顺序是否相同
    for i, (pid, gid) in enumerate(zip(path_ids, prot_ids)):
        if pid != gid:
            raise RuntimeError(
                f"[{split_name}] 顺序不一致：索引 {i} -> path={pid} vs prot={gid}"
            )

    print(f"[{split_name}] slide_id 校验通过！数量：{len(path_ids)}")


def build_pathology_table(df, fold_key, split,FEATS_PATH):
    slide_table = []
    sub = df[df[fold_key] == split]
    for slide_id, row in sub.iterrows():
        h5_path = os.path.join(FEATS_PATH, f"slide_{str(slide_id).replace('x', '')}.h5")
        if os.path.exists(h5_path):
            slide_table.append({'slide_id': slide_id,
                           'label': int(row['group']),
                           'h5_path': h5_path})
    return slide_table




class SlidePathDataset(Dataset):
    """
    纯 WSI 单模态 Dataset
    返回：path_feats, label, slide_id
    """
    def __init__(self, path_table):
        self.path_table = path_table

    def __len__(self):
        return len(self.path_table)

    def __getitem__(self, idx):
        info = self.path_table[idx]
        with h5py.File(info['h5_path'], 'r') as f:
            path_feats = torch.from_numpy(f['features'][:])  # [N, 1536]
        label = torch.tensor(info['label'], dtype=torch.long)
        return path_feats, label, info['slide_id']
    



class SlideSurvpathDataset(Dataset):
    def __init__(self, path_table, protein_table):
        self.path_table   = path_table
        self.protein_dict = {d['slide_id']: d for d in protein_table}

    def __len__(self):
        return len(self.path_table)

    def __getitem__(self, idx):
        path_info  = self.path_table[idx]
        slide_id   = path_info['slide_id']
        label      = path_info['label']
        

        protein_info = self.protein_dict[slide_id]

        # 1. 病理特征：读完即关
        with h5py.File(path_info['h5_path'], 'r') as f:
            path_feats = torch.from_numpy(f['features'][:])

        # 2. 蛋白特征：已经在内存，直接拷一份避免踩内存
        omic_list   = protein_info['omic_list']
        omic_sizes  = protein_info['omic_sizes']
        ppi_list = protein_info['ppi']
        return path_feats, omic_list, omic_sizes,  \
               torch.tensor(label, dtype=torch.long), slide_id


if __name__ == '__main__':
    #测试开发工具是否可以使用
    outer_fold_key = 'repeat1_fold1' 
    hallmark_GMT_PATH = "/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/c2.cp.kegg.v7.5.1.symbols.gmt"
    reactome_GMT_PATH = "/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/c2.cp.reactome.v2025.1.Hs.symbols.gmt"
    PROTEIN_PATH = '/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/Protein_Matrix_label_50.csv'
    SPLIT_CSV = "/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/protein_split_50_5fold.csv"
    FEATS_PATH = "/data_group/cunyupeng/xiangzy/Yy/PROPEL/data/Feature/MB/Feature_256_20x/features_uni_v2/"
    expr = pd.read_csv(PROTEIN_PATH, index_col=0,usecols=lambda c: c != 'group')   # 行列：sample × 7000+

    # 1. 分别过滤 & 生成 0-1 矩阵
    react_df, react_pw, _ = build_pathway_df_mask(reactome_GMT_PATH, expr.columns.tolist(),min_coverage = 0.7)
    hall_df, hall_pw, _  = build_pathway_df_mask(hallmark_GMT_PATH, expr.columns.tolist(),min_coverage = 0.5)
    react_genes = set(react_df.columns[(react_df.sum(axis=0) > 0)])
    hall_genes  = set(hall_df.columns[(hall_df.sum(axis=0)  > 0)])

    common_genes   = react_genes & hall_genes
    only_react     = react_genes - hall_genes
    only_hall      = hall_genes  - react_genes

    print('========== 基因维度交集统计 ==========')
    print(f'Reactome 独有基因：{len(only_react):,}')
    print(f'Hallmark 独有基因：{len(only_hall):,}')
    print(f'交集基因：{len(common_genes):,}')
    print(f'并集基因：{len(react_genes | hall_genes):,}')
    # 2. 按行拼接（axis=0）
    pathway_df = pd.concat([react_df, hall_df], axis=0, ignore_index=False)

    # 3. 合并后的通路名列表
    pathways = react_pw + hall_pw          # 顺序与行索引一致
    unique_genes = int((pathway_df.sum(axis=0) > 0).sum())
    print(f"[合并后 pathway_df]  总行数={pathway_df.shape[0]}，"
        f"总列数={pathway_df.shape[1]}，不重复基因={unique_genes}")
    # 4. 掩码字典合并
    mask_dict = {**{pw: react_df.loc[pw].astype(bool).values for pw in react_pw},
                **{pw: hall_df.loc[pw].astype(bool).values  for pw in hall_pw}}

    print(pathway_df.shape)   
    df_split  = pd.read_csv(SPLIT_CSV, index_col="sample")
    df_split['group'] = df_split['group'].map({'WNT':0,'SHH':1,'G3':2,'G4':3}).astype(int)
    protein_train = build_protein_table(pathway_df, df_split, expr,'repeat1_fold1', 'train')















