import sys, os
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                        '..', '..', '..'))        
sys.path.insert(0, proj_root)  
import os, torch, argparse, numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, roc_auc_score
from tqdm import tqdm
from src.model.utils import init_random_seed, build_pathology_table, SlidePathDataset
import pandas as pd
# -------------------- 工具 --------------------
def run_one_fold(outer_fold_key, df_split, device, N_CLS,
                 FEATS_PATH, OUTPUT_DIR, weight_decay, lr, max_epochs,
                 num_workers, RANDOM_SEED, save_attn=False):         
    print(f'\n========== {outer_fold_key} ==========')

    train_slides = build_pathology_table(df_split, outer_fold_key, 'train', FEATS_PATH)
    test_slides  = build_pathology_table(df_split, outer_fold_key, 'test',  FEATS_PATH)

    train_ds   = SlidePathDataset(train_slides)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=1, shuffle=True,  num_workers=num_workers, pin_memory=False)
    test_ds   = SlidePathDataset(test_slides)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=False)

    from src.model.Mean_path import MeanPath          
    model = MeanPath(
        wsi_embedding_dim=1536,
        wsi_projection_dim=256,
        num_classes=N_CLS,
        dropout=0.1
    ).to(device)

    opt = torch.optim.RAdam(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps  = max_epochs * len(train_loader)
    warmup_steps = int(0.2 * total_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    crit = torch.nn.CrossEntropyLoss()

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for path_feats, label, slide_id in tqdm(train_loader, leave=False):
            path_feats = path_feats.to(device)
            label      = label.to(device)
            opt.zero_grad()
            logits = model.mean_path(path_feats, return_attn=False)
            loss   = crit(logits, label)
            train_loss_sum += loss.item()
            loss.backward()
            opt.step()
            scheduler.step()

    model.eval()
    probs, gts = [], []
    with torch.no_grad():
        for path_feats, label, slide_id in test_loader:
            path_feats = path_feats.to(device)
            label      = label.to(device)
            logits     = model.mean_path(path_feats, return_attn=False)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            gts.append(label.cpu().numpy())

    probs = np.concatenate(probs).squeeze()
    gts   = np.concatenate(gts).squeeze()


    acc   = accuracy_score(gts, probs.argmax(1))
    f1    = f1_score(gts, probs.argmax(1), average='macro')
    kap   = cohen_kappa_score(gts, probs.argmax(1))
    test_aucs = [roc_auc_score(gts == c, probs[:, c]) for c in range(N_CLS)]
    macro_auc = np.mean(test_aucs)
    print(f'{outer_fold_key}  >>> ACC={acc:.4f}  F1={f1:.4f}  κ={kap:.4f}  macro-AUC={macro_auc:.4f}')


    fold_dir = os.path.join(OUTPUT_DIR, outer_fold_key)
    os.makedirs(fold_dir, exist_ok=True)
    np.save(os.path.join(fold_dir, 'test_prob.npy'), probs)
    np.save(os.path.join(fold_dir, 'test_true.npy'), gts)
    return acc, f1, kap, macro_auc


def run(args):
    init_random_seed(args.random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    df_split = pd.read_csv(args.split_csv, index_col="sample")
    df_split['group'] = df_split['group'].map({'WNT':0,'SHH':1,"G3":2,'G4':3}).astype(int)

    for rep in range(1, args.n_repeat + 1):
        for fold in range(1, args.n_fold + 1):
            outer_fold = f'repeat{rep}_fold{fold}'
            run_one_fold(outer_fold, df_split, device, args.num_classes,
                         args.feats_path, args.out_dir,
                         args.weight_decay, args.lr, args.max_epochs,
                         args.num_workers, args.random_seed, save_attn=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--split_csv',     type=str, required=True, help='path to split csv')
    parser.add_argument('--feats_path',    type=str, required=True, help='dir to WSI features')
    parser.add_argument('--out_dir',       type=str, required=True, help='output folder')

    parser.add_argument('--n_repeat',      type=int, default=5,     help='outer repeat times')
    parser.add_argument('--n_fold',        type=int, default=5,     help='outer fold number')
    parser.add_argument('--num_classes',   type=int, default=4,     help='number of classes')
    parser.add_argument('--max_epochs',    type=int, default=10,    help='epochs per fold')
    parser.add_argument('--lr',            type=float, default=5e-4, help='learning rate')
    parser.add_argument('--weight_decay',  type=float, default=1e-3, help='weight decay')
    parser.add_argument('--num_workers',   type=int, default=0,     help='DataLoader workers')
    parser.add_argument('--random_seed',   type=int, default=2025,  help='global random seed')
    args = parser.parse_args()
    run(args)