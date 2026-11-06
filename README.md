# SPGAN: A Generative Adversarial Framework for Cross-modal Alignment in Spatial Multi-omics Integration

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](#requirements)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](#requirements)
[![R](https://img.shields.io/badge/R-4.5.1-276DC3.svg)](#requirements)


> **SPGAN** : Adversarial Graph Learning for Paired Spatial Multi-Omics Integration

---

## Abstract
Spatial multi-omics integration combines complementary molecular measurements to characterize tissue organization. However, distributional heterogeneity, sparsity, and noise complicate the integration of molecular information and spatial structure. We propose SPGAN, a graph learning framework combining hierarchical shared attention with adversarial alignment for paired spatial multi-omics integration. Modality-specific encoders extract representations from spatial-neighborhood and molecular-similarity graphs. A hierarchical shared attention mechanism shares fusion parameters across within-modality view aggregation and cross-modality integration to obtain a joint embedding. Target-modality adversarial learning encourages distributional agreement between cross-generated and observed representations, while a separate cross-modality objective uses bidirectional label reversal to regularize the two observed modality distributions. Location-wise consistency connects generated and observed representations at paired locations, and feature reconstruction encourages information retention from both modalities. Evaluations use simulated datasets and paired spatial transcriptome--protein and transcriptome--chromatin accessibility measurements, focusing on spatial domain identification. On a fixed simulation instance, the full model achieved mean ARI 0.9983 across five training seeds, compared with 0.9708 for reconstruction alone. These results support combining hierarchical parameter sharing, distributional regularization, and paired consistency for spatial multi-omics integration.

---

## Overview
<!-- 把你的示意图放到仓库里，比如放到 assets/ 下，然后改成对应路径 -->
<p align="center">
  <img src="SPGAN.png" width="900">
</p>

---

## Installation

### Requirements
- Python==3.9
- numpy==1.26.4
- scipy==1.13.1
- pandas==2.3.3
- anndata==0.10.8
- scanpy==1.10.3
- squidpy==1.6.1
- scvi-tools==1.1.6.post2
- scikit-learn==1.6.1
- matplotlib==3.8.4
- seaborn==0.13.2
- pytorch==2.5.1      # CUDA 11.8
- rpy2==3.6.1         
- R ==4.5.1
### Create environment
```bash
conda create -n spgan python=3.9 -y
conda activate spgan
pip install -r requirements.txt
```
---
## Tutorial

Step-by-step tutorials are provided in: https://github.com/emperor66612/SPGAN/tree/main/SPGAN/Tutorials

---

## Data
The specific simulated spatial multi-omics dataset utilized in our experiments is available at https://zenodo.org/records/10362607, while the source code employed to generate these data was sourced from https://github.com/willtownes/nsf-paper. The human lymph node dataset (10x Visium) was retrieved from the public resources provided by SpatialGlue. The SPOTS mouse spleen dataset has been deposited in the Gene Expression Omnibus (GEO) under accession number GSE198353. The MISAR-seq mouse brain dataset is accessible at https://www.biosino.org/node/project/detail/OEP003285. The spatial ATAC–RNA-seq dataset for the mouse embryo can be accessed and visualized via the UCSC Cell Browser at https://cells.ucsc.edu/?ds=brain-spatial-omics or via AtlasXplore at https://web.atlasxomics.com/visualization/Fan. To facilitate reproducibility, all processed data utilized in this manuscript have been archived on Zenodo and are freely available at https://doi.org/10.5281/zenodo.17935344.





