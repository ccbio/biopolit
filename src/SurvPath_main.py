import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        '..', '..', '..'))        
sys.path.insert(0, proj_root)  
import os, torch, argparse, pandas as pd, numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, roc_auc_score
from tqdm import tqdm
from src.model.utils import *
from src.model.Survpath import SurvPath
from sklearn.preprocessing import StandardScaler
from transformers import get_cosine_schedule_with_warmup
from captum.attr import IntegratedGradients
def get_protein(expr, df_split,outer_fold_key):
    train_samples = df_split[df_split[outer_fold_key] == "train"].index.str.strip().tolist()
    test_samples  = df_split[df_split[outer_fold_key] == "test"].index.str.strip().tolist()


    X_train = expr.loc[train_samples].drop(columns=['group'], errors='ignore')
    X_test  = expr.loc[test_samples].drop(columns=['group'], errors='ignore')


    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std  = scaler.transform(X_test)


    df_train = pd.DataFrame(X_train_std, index=X_train.index, columns=X_train.columns)
    df_test  = pd.DataFrame(X_test_std,  index=X_test.index,  columns=X_test.columns)

    df_all = pd.concat([df_train, df_test], axis=0)
    df_all = df_all.reindex(expr.index)        
    return df_all
init_random_seed(2025)
# -------------- run_one_fold --------------
def run_one_fold(outer_fold_key, df_split, expr, pathway_df,device,N_CLS,
                 FEATS_PATH,OUTPUT_DIR,weight_decay,lr,max_epochs, 
                 num_workers,RANDOM_SEED,save_attn=True):
    print(f'\n========== {outer_fold_key} ==========')
    expr = get_protein(expr, df_split,outer_fold_key)

    print(expr.head())
    protein_train_slides = build_protein_table(pathway_df, df_split, expr,outer_fold_key, 'train')
    sizes = protein_train_slides[0]["omic_sizes"]
    protein_test_slides  = build_protein_table(pathway_df, df_split, expr,outer_fold_key, 'test')
    pathology_train_slides = build_pathology_table(df_split, outer_fold_key, 'train',FEATS_PATH)
    pathology_test_slides  = build_pathology_table(df_split, outer_fold_key, 'test',FEATS_PATH)


    train_ds   =  SlideSurvpathDataset(pathology_train_slides, protein_train_slides)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=1, shuffle=True, num_workers=num_workers,
        pin_memory=False, collate_fn=None)
    test_ds   =  SlideSurvpathDataset(pathology_test_slides, protein_test_slides)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=num_workers,
        pin_memory=False, collate_fn=None)

    model = SurvPath(
        omic_sizes=sizes,
        wsi_embedding_dim=1536,
        wsi_projection_dim=256,
        num_classes=N_CLS,
        dropout=0.1
    ).to(device)

    opt = torch.optim.RAdam(model.parameters(), lr=lr,weight_decay=weight_decay)
    total_steps = max_epochs * len(train_loader)
    warmup_steps = int(0.2 * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    crit = torch.nn.CrossEntropyLoss()

    for epoch in range(1, max_epochs + 1):
        train_loss_sum = 0.0
        for path_feats, omic_list, omic_sizes, label, slide_id in tqdm(train_loader,leave=False):
            path_feats    = path_feats.to(device)
            label       = label.to(device)
            opt.zero_grad()
            kwargs = {"x_path": path_feats, "return_attn": False}
            for i, omic_tensor in enumerate(omic_list, 1):
                kwargs [f"x_omic{i}"] = omic_tensor.to(device)

            logits = model(**kwargs)
            loss = crit(logits, label)
            train_loss_sum+=loss.item()
            loss.backward()
            opt.step()
            scheduler.step()


    model.eval()
    probs, gts = [], []
    attn_dict = {
        'slide_id': [],
        'attn_pathways': [],
        'cross_attn_pathways': [],
        'cross_attn_histology': [],
        'cross_attn_2d': [] 
    }
    pathway_gene_ig_list = []
    with torch.no_grad():
        for path_feats, omic_list, omic_sizes, label, slide_id in test_loader:
            path_feats = path_feats.to(device)
            label = label.to(device)
            kwargs = {"x_path": path_feats, "return_attn": save_attn}
            for i, omic_tensor in enumerate(omic_list, 1):
                kwargs[f"x_omic{i}"] = omic_tensor.to(device)
            logits = model(**kwargs)#, attn_pathways, cross_attn_pathways, cross_attn_histology, cross_attn_2d
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())  # [B, C]
            gts.append(label.cpu().numpy())


            if save_attn:
                attn_dict['slide_id'].append(slide_id)
                attn_dict['attn_pathways'].append(attn_pathways.cpu().numpy())          # [P]
                attn_dict['cross_attn_pathways'].append(cross_attn_pathways.cpu().numpy())  # [P]
                attn_dict['cross_attn_histology'].append(cross_attn_histology.cpu().numpy()) # 
                attn_dict['cross_attn_2d'].append(cross_attn_2d.cpu().numpy())

                sample_path_gene_ig = []        
                torch.set_grad_enabled(False)

                num_pathways = len(omic_list)     # 494
                omic_b = [o.unsqueeze(0) if o.dim() == 1 else o for o in omic_list] 
                wsi_b  = path_feats
                base_omics = [torch.zeros_like(o) for o in omic_b]                
                base_wsi   = torch.zeros_like(wsi_b)


                ig = IntegratedGradients(model.captum)


                real_inputs = (*omic_b, wsi_b)

                base_inputs = (*base_omics, base_wsi)
                attr_tuple, _ = ig.attribute(
                    real_inputs,
                    baselines=base_inputs,
                    target=label,
                    n_steps=10,
                    return_convergence_delta=True
                )

                sample_path_gene_ig = [attr_tuple[p][0].cpu().numpy() for p in range(num_pathways)]

                pathway_gene_ig_list.append(sample_path_gene_ig)
        probs = np.array(probs).squeeze() 
        gts = np.array(gts).squeeze() 


    acc   = accuracy_score(gts, probs.argmax(1))
    f1    = f1_score(gts, probs.argmax(1), average='macro')
    kap   = cohen_kappa_score(gts, probs.argmax(1))
    test_aucs = [roc_auc_score(gts == c, probs[:, c]) for c in range(N_CLS)]
    macro_auc = np.mean(test_aucs)
    print(f'\n{outer_fold_key}  >>> ACC={acc:.4f}  F1={f1:.4f}  κ={kap:.4f}  macro-AUC={macro_auc:.4f}')
    fold_dir = os.path.join(OUTPUT_DIR, outer_fold_key)
    os.makedirs(fold_dir, exist_ok=True)
    np.save(os.path.join(fold_dir, 'test_prob.npy'), probs)   
    np.save(os.path.join(fold_dir, 'test_true.npy'), gts)
    if save_attn:
        np.save(os.path.join(fold_dir, 'attn_dict.npy'), attn_dict)
        np.save(os.path.join(fold_dir, 'pathway_gene_ig.npy'),
        np.array(pathway_gene_ig_list, dtype=object),allow_pickle=True)
    return acc, f1, kap, macro_auc
        
def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    os.makedirs(args.out_dir, exist_ok=True)
    expr = pd.read_csv(args.protein_path, index_col=0,usecols=lambda c: c != 'group')   # sample × 7000+


    print(expr.head())
    pathway_df, react_pw, _ = build_pathway_df_mask(args.reactome_GMT_PATH, expr.columns.tolist(),min_coverage = 0.8)
    #hall_df, hall_pw, _  = build_pathway_df_mask(args.hallmark_GMT_PATH, expr.columns.tolist(),min_coverage = 0.7)
    #pathway_df = pd.concat([react_df, hall_df], axis=0, ignore_index=False)
    pathway_df.to_csv(os.path.join(args.out_dir, 'pathways_df.csv'),
            index=True, header=True)         

    unique_genes = int((pathway_df.sum(axis=0) > 0).sum())

    df_split  = pd.read_csv(args.split_csv,index_col="sample")
    df_split['group'] = df_split['group'].map({'Cluster_1':0,'Cluster_2':1,'Cluster_3':2,'Cluster_4':3}).astype(int)
    N_CLS      = args.num_classes
    for rep in range(1, args.n_repeat + 1):
        for fold in range(1, args.n_fold + 1):
            outer_fold = f'repeat{rep}_fold{fold}'
            run_one_fold(outer_fold, df_split, expr, pathway_df,device,N_CLS,
                 args.feats_path,args.out_dir,args.weight_decay,args.lr,args.max_epochs,
                 args.num_workers, args.random_seed,save_attn=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--hallmark_GMT_PATH',      type=str, required=True, help='path to *.gmt')
    parser.add_argument('--reactome_GMT_PATH',      type=str, required=True, help='path to *.gmt')
    parser.add_argument('--protein_path',  type=str, required=True, help='path to Protein_Matrix_label.csv')
    parser.add_argument('--split_csv',     type=str, required=True, help='path to protein_split_5fold.csv')
    parser.add_argument('--feats_path',    type=str, required=True, help='dir to WSI features')
    parser.add_argument('--out_dir',           type=str, required=True, help='output folder')


    parser.add_argument('--n_repeat',      type=int, default=5,     help='outer repeat times')
    parser.add_argument('--n_fold',        type=int, default=5,     help='outer fold number')
    parser.add_argument('--num_classes',   type=int, default=4,     help='number of classes')
    parser.add_argument('--max_epochs',    type=int, default=10,    help='epochs per inner fold')
    parser.add_argument('--lr',            type=float, default=5e-4,help='learning rate')
    parser.add_argument('--weight_decay',  type=float, default=1e-3,help='AdamW weight decay')
    parser.add_argument('--num_workers',   type=int, default=0,     help='DataLoader workers')
    parser.add_argument('--random_seed',   type=int, default=2025,    help='global random seed')
    args = parser.parse_args()
    run(args)