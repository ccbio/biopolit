#!/usr/bin/env bash
# run_grid_25jobs.sh
ROOT="/data_group/cunyupeng/xiangzy/Yy/PROPEL"
Hallmark_GMT_PATH = "${ROOT}/data/c2.cp.kegg.v7.5.1.symbols.gmt"
Reactome_GMT_PATH = "${ROOT}/data/c2.cp.reactome.v2025.1.Hs.symbols.gmt"
PROTEIN="${ROOT}/data/Protein_Matrix_label_50.csv"
SPLIT="${ROOT}/data/protein_split_50_5fold.csv"
FEATS="${ROOT}/data/Feature/MB/Feature_256_20x/features_uni_v2/"
BASE_OUTDIR="${ROOT}/src/model/MB_new/results/Hallmark_Reactome_MLP_survpath_grid25"  

LR_ARR=(1e-3 5e-4 3e-4 1e-4 5e-5)
WD_ARR=(1e-3 5e-4 3e-4 1e-4 5e-5)

i=0
for lr in "${LR_ARR[@]}"; do
  for wd in "${WD_ARR[@]}"; do
    gpu=$(( i % 2 ))
    OUTDIR="${BASE_OUTDIR}/lr${lr}_wd${wd}"
    logfile="lr${lr}_wd${wd}.log"
    echo "[${i}] lr=${lr} wd=${wd}  -> GPU${gpu}  out=${OUTDIR}"
    CUDA_VISIBLE_DEVICES=${gpu} nohup python survpath_main3.py \
          --hallmark_GMT_PATH      "$Hallmark_GMT_PATH" \
          --reactome_GMT_PATH      "$Reactome_GMT_PATH" \
          --protein_path  "$PROTEIN" \
          --split_csv     "$SPLIT" \
          --feats_path    "$FEATS" \
          --out_dir       "$OUTDIR" \
          --n_repeat      5 \
          --n_fold        5 \
          --lr            "$lr" \
          --weight_decay  "$wd" \
          > "$logfile" 2>&1 &
    ((i++))
  done
done
echo "25 ${BASE_OUTDIR}/lr*_wd*"