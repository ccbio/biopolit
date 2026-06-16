# biopolit
BioPolit:Biologically Informed Multimodal Fusion of Proteomics and Histopathology for Interpretable Molecular Subtyping of Medulloblastoma
Codes for Fan et al, Prior-Knowledge Guided Multimodal Integration of Proteomics and Histopathology improves Interpretable Medulloblastoma Subtyping. 

**BioPolit** (BIOlogical Prior-Information Leveraged Optimal Tokenization) is an end-to-end, biologically informed multimodal deep learning framework for integrative histopathology–proteomics analysis. It fuses a frozen pathology foundation model (UNI-2h) with protein–protein interaction (PPI) network-guided proteomic tokenization via a sparse cross-modal Transformer, enabling both accurate molecular subtype classification and mechanistic interpretability.

## Overview

BioPolit was developed for **medulloblastoma (MB) molecular subtyping** (WNT, SHH, Group 3, Group 4) but is architecturally generalizable to other multimodal pathology–omics tasks. Unlike conventional late-fusion or statistical clustering pipelines, BioPolit performs **early fusion** at the token level: histology patch tokens attend to biological pathway tokens (and vice versa) through a memory-efficient sparse attention mechanism, while patch-to-patch interactions are masked to reduce computational complexity.

## Key Features

- **PPI-Guided Proteomic Smoothing**: Random-walk-kenel over protein–protein interaction networks (STRING) to denoise raw proteomic profiles and preserve topological functional associations.
- **Pathway-Constrained Tokenization**: Biologically informed feature aggregation at the pathway level (Reactome / MSigDB Hallmarks), leveraging domain priors to enhance generalization in small-cohort settings.
- **Sparse Cross-Modal Attention**: Efficient fusion of whole-slide image (WSI) features and pathway-level proteomic tokens via a cross-attention module that models dense pathway↔patch interactions while suppressing patch↔patch self-attention (linear complexity in patch count).
- **Multi-Level Interpretability**: Attention-weight visualization, integrated gradients (IG) attribution, and gene-level contribution scores for modality-specific and cross-modal post-hoc explanation.

## Data Preparation

This repository does **not** include raw data or pathway annotation files. Users must prepare the following resources:

**Cohort data**
- Protein expression matrix (post-QC, log-transformed, batch-corrected)
- Sample label split files for stratified k-fold cross-validation
- PPI network adjacency matrix (symmetrically normalized)
- Pre-extracted WSI patch features (1,536-dim vectors from UNI-2h) organized by slide ID

**Pathway annotation files**
- Download `h.all.v2023.1.Hs.symbols.gmt` (MSigDB Hallmarks) and `ReactomePathways.gmt` from public databases.
- Ensure correct file paths in the configuration before running.
**Requirement**: Place all cohort data and pathway files in the designated data directory before running the code.

## Prerequisites

- **Operating System**: Linux (CentOS 7)
- **GPU Environment**: NVIDIA Tesla P40 × 2, Driver 550.163.01, CUDA 12.4
- **Python**: 3.10.4
- **Dependencies**:
  - h5py 3.11.0
  - matplotlib 3.10.1
  - numpy 1.24.4
  - opencv-python 4.10.0.84
  - openslide-python 1.3.1
  - pandas 2.2.2
  - scikit-learn 1.6.1
  - scipy 1.14.0
  - PyTorch 2.4.0

## WSI Preprocessing Pipeline

Tissue regions are segmented using the **HEST** segmentation algorithm. Non-overlapping 256 × 256 pixel patches are extracted from the segmentation results. Each patch is encoded into a 1,536-dimensional feature vector using the self-supervised **UNI-2h** model. All WSI preprocessing is implemented via the **Trident** toolkit.

## Proteomics & Pathway Composition

*(Raw proteomic profiles are smoothed via random-walk-kernel over the PPI network, mapped to curated pathways, and tokenized by dedicated per-pathway MLPs.)*

## Training Configuration

- **Pathway annotations**: KEGG / Reactome official GMT files
- **Proteomic input**: Preprocessed protein expression matrix (CSV)
- **Dataset split**: 5-fold cross-validation split files
- **WSI feature input**: UNI-2h extracted 256×256 patch feature folders

**Hyperparameters (tunable)**
- Learning rate: 1e-3
- Weight decay: 5e-4
- Maximum training epochs: 10
- Number of classes: 4
- Experimental repeats: 5
- Cross-validation folds: 5
- Global random seed: 2025

## Execution

Training is launched via a batch shell script that automatically distributes GPU resources and iterates over hyperparameter combinations. Each configuration runs independently, with results and logs saved separately.
