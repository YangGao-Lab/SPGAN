# SPGAN: A Generative Adversarial Framework for Cross-modal Alignment in Spatial Multi-omics Integration

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)
[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](#requirements)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](#requirements)
[![R](https://img.shields.io/badge/R-4.5.1-276DC3.svg)](#requirements)


> **SPGAN** :  Adversarial Graph Learning for Paired Spatial Multi-Omics Integration

---

## Abstract
Spatial multi-omics assays measure several molecular features at the same tissue locations, providing complementary views of tissue heterogeneity. Differences in feature distributions, sparsity, and spatial patterns make it difficult to align modalities while retaining the information specific to each. We introduce SPGAN, an adversarial graph learning framework for integrating paired spatial multi-omics data. Modality-specific encoders extract complementary information from spatial adjacency and molecular feature similarity graphs. A hierarchical shared attention mechanism fuses the two graph views within each modality and then integrates the resulting modality representations. SPGAN combines cross-modal translation with paired consistency and adversarial learning to align representations both at matched locations and across latent distributions. Across five simulated and four real datasets, SPGAN recovered spatial domains and maintained high clustering agreement under increasing noise and sparsity in the simulations. Analyses of anatomical regions and molecular markers linked the inferred domains to distinct tissue structures and molecular profiles. These findings support the use of SPGAN to characterize spatial heterogeneity in tissues profiled by paired multi-omics assays.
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





