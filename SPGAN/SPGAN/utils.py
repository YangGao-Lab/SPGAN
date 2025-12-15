import os
import pickle
import numpy as np
import scanpy as sc
import pandas as pd
import seaborn as sns
from SPGAN.preprocess import pca
import matplotlib.pyplot as plt
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter
from sklearn.metrics import (
    normalized_mutual_info_score, adjusted_mutual_info_score,
    adjusted_rand_score, v_measure_score, homogeneity_score,
    completeness_score, fowlkes_mallows_score
)
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import numpy as np
from libpysal.weights import KNN
from esda.moran import Moran
def evaluate_unsupervised_metrics(embed,cluster,spatial):
    def MI(embed, cluster,spatial):
        coords = np.array(spatial)[:, :2]  # Use only the first two columns
        labels = cluster.astype(float)  # Ensure labels are numerical
        w_knn = KNN(coords, k=3)
        moran = Moran(labels, w_knn)
        rna_moran = moran.I
        return rna_moran
    results = {
        'SI': silhouette_score(embed, cluster),
        'DBI': davies_bouldin_score(embed, cluster),
        'CHI': calinski_harabasz_score(embed, cluster),
        'MI': MI(embed, cluster,spatial)
    }

    print("无监督聚类评估指标：")
    for key, val in results.items():
        print(f"{key}: {val:.4f}")
    
    return results
def evaluate_supervised_metrics(y_pred,y_true):
    results = {
        'AMI': adjusted_mutual_info_score(y_true, y_pred),
        'NMI': normalized_mutual_info_score(y_true, y_pred),
        'ARI': adjusted_rand_score(y_true, y_pred),
        'Homogeneity': homogeneity_score(y_true, y_pred),
        'Completeness': completeness_score(y_true, y_pred),
        'V-measure': v_measure_score(y_true, y_pred),
        'FMI': fowlkes_mallows_score(y_true, y_pred)
    }
    print("监督聚类评估指标：")
    for key, val in results.items():
        print(f"{key}: {val:.4f}")
    return results
def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='SpatialGlue', random_seed=2022):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """
    import rpy2.robjects as robjects
    robjects.r.library("mclust")
    
    # 修复弃用警告 - 使用新的转换方法
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    
    # 设置随机种子
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    
    # 准备数据
    data = adata.obsm[used_obsm]
    
    # 使用新的转换上下文
    with localconverter(robjects.default_converter + numpy2ri.converter):
        # 将数据转换为R矩阵
        r_data = robjects.r['matrix'](data, nrow=data.shape[0], ncol=data.shape[1])
        
        # 调用Mclust
        Rmclust = robjects.r['Mclust']
        res = Rmclust(r_data, num_cluster, modelNames)
    
    # 获取聚类结果
    mclust_res = np.array(res[-2])
    
    # 将聚类结果添加到adata.obs中
    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    
    return adata
#选择聚类方法，聚类
def clustering(adata, n_clusters=7, key='emb', add_key='SpatialGlue', method='mclust', start=0.1, end=3.0, increment=0.01, use_pca=False, n_comps=20):
    """\
    Spatial clustering based the latent representation.

    Parameters
    ----------
    adata : anndata
        AnnData object of scanpy package.
    n_clusters : int, optional
        The number of clusters. The default is 7.
    key : string, optional
        The key of the input representation in adata.obsm. The default is 'emb'.
    method : string, optional
        The tool for clustering. Supported tools include 'mclust', 'leiden', and 'louvain'. The default is 'mclust'. 
    start : float
        The start value for searching. The default is 0.1. Only works if the clustering method is 'leiden' or 'louvain'.
    end : float 
        The end value for searching. The default is 3.0. Only works if the clustering method is 'leiden' or 'louvain'.
    increment : float
        The step size to increase. The default is 0.01. Only works if the clustering method is 'leiden' or 'louvain'.  
    use_pca : bool, optional
        Whether use pca for dimension reduction. The default is false.

    Returns
    -------
    None.

    """
    
    if use_pca:
       adata.obsm[key + '_pca'] = pca(adata, use_reps=key, n_comps=n_comps)
    
    if method == 'mclust':
       if use_pca: 
          adata = mclust_R(adata, used_obsm=key + '_pca', num_cluster=n_clusters)
       else:
          adata = mclust_R(adata, used_obsm=key, num_cluster=n_clusters)
       adata.obs[add_key] = adata.obs['mclust']
    elif method == 'leiden':
       if use_pca: 
          res = search_res(adata, n_clusters, use_rep=key + '_pca', method=method, start=start, end=end, increment=increment)
       else:
          res = search_res(adata, n_clusters, use_rep=key, method=method, start=start, end=end, increment=increment) 
       sc.tl.leiden(adata, random_state=0, resolution=res)
       adata.obs[add_key] = adata.obs['leiden']
    elif method == 'louvain':
       if use_pca: 
          res = search_res(adata, n_clusters, use_rep=key + '_pca', method=method, start=start, end=end, increment=increment)
       else:
          res = search_res(adata, n_clusters, use_rep=key, method=method, start=start, end=end, increment=increment) 
       sc.tl.louvain(adata, random_state=0, resolution=res)
       adata.obs[add_key] = adata.obs['louvain']
#寻找最佳分辨率     
def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=1.0, increment=0.01):
    '''\
    Searching corresponding resolution according to given cluster number
    
    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    n_clusters : int
        Targetting number of clusters.
    method : string
        Tool for clustering. Supported tools include 'leiden' and 'louvain'. The default is 'leiden'.    
    use_rep : string
        The indicated representation for clustering.
    start : float
        The start value for searching.
    end : float 
        The end value for searching.
    increment : float
        The step size to increase.
        
    Returns
    -------
    res : float
        Resolution.
        
    '''
    print('Searching resolution...')
    label = 0
    #基于 use_rep 计算 K 近邻图
    #唯一簇数（unique cluster number）指的是 数据被聚类后形成的不同类别（cluster）的总数。
    #基于目标簇数递减查看
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
           sc.tl.leiden(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
           sc.tl.louvain(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique()) 
           print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique == n_clusters:
            label = 1
            break

    assert label==1, "Resolution is not found. Please try bigger range or smaller step!." 
       
    return res     
#绘制不同模态权重图
def plot_weight_value(alpha, label, modality1='mRNA', modality2='protein'):
  """\
  Plotting weight values
  
  """  
  import pandas as pd  
  
  df = pd.DataFrame(columns=[modality1, modality2, 'label'])  
  df[modality1], df[modality2] = alpha[:, 0], alpha[:, 1]
  df['label'] = label
  df = df.set_index('label').stack().reset_index()
  df.columns = ['label_SpatialGlue', 'Modality', 'Weight value']
  ax = sns.violinplot(data=df, x='label_SpatialGlue', y='Weight value', hue="Modality",
                split=True, inner="quart", linewidth=1, show=False)
  ax.set_title(modality1 + ' vs ' + modality2) 

  plt.tight_layout(w_pad=0.05)
  plt.show()     



# from annoy import AnnoyIndex
# import numpy as np
# def acquire_pairs(X, Y, k=30, metric='angular'):
#     # This function was modified from iMAP: https://github.com/Svvord/iMAP/blob/master/imap/stage2.py
#     f = X.shape[1]
#     t1 = AnnoyIndex(f, metric)
#     t2 = AnnoyIndex(f, metric)
#     for i in range(len(X)):
#         t1.add_item(i, X[i])
#     for i in range(len(Y)):
#         t2.add_item(i, Y[i])
#     t1.build(10)
#     t2.build(10)

#     mnn_mat = np.bool_(np.zeros((len(X), len(Y))))
#     sorted_mat = np.array([t2.get_nns_by_vector(item, k) for item in X])
#     for i in range(len(sorted_mat)):
#         mnn_mat[i,sorted_mat[i]] = True
#     _ = np.bool_(np.zeros((len(X), len(Y))))
#     sorted_mat = np.array([t1.get_nns_by_vector(item, k) for item in Y])
#     for i in range(len(sorted_mat)):
#         _[sorted_mat[i],i] = True
#     mnn_mat = np.logical_and(_, mnn_mat).astype(int)
#     return mnn_mat
