import numpy as np
from collections import Counter
from sklearn.metrics import silhouette_score
import time
import math
from sklearn.datasets import make_blobs
from numpy import where
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_blobs
from scipy.sparse import csgraph
from scipy.linalg import eigh
from sklearn.metrics.pairwise import pairwise_distances
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score, adjusted_mutual_info_score
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
import heapq
import random
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from sklearn import metrics
from scipy.spatial import distance
import random
from sklearn.datasets import make_classification
import numpy as np
from numpy import where
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import cluster
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from scipy.optimize import linear_sum_assignment
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import heapq
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from sklearn import metrics
import time
from sklearn.metrics import calinski_harabasz_score
import matplotlib.pyplot as plt
from pylab import *  # 支持中文
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import fowlkes_mallows_score, pair_confusion_matrix
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
from numpy import *
from sklearn import metrics
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import heapq
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.metrics import calinski_harabasz_score
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import pairwise_distances

old_time = time.time()


def xu_index(samples, cluster_labels, distance_metric='euclidean', weights=None):
    """
    计算 Xu 指数，评估聚类结果的质量（兼顾紧凑性和分离性）

    参数:
    samples (array-like): 样本数据，形状为 (n_samples, n_features)
    cluster_labels (array-like): 每个样本的聚类标签，形状为 (n_samples,)
    distance_metric (str): 距离度量方式，'euclidean'、'manhattan' 或 'weighted_manhattan'
    weights (array-like, optional): 特征权重，形状为 (n_features,)，仅在 weighted_manhattan 时使用

    返回:
    float: Xu 指数值
    """
    # 转换为 numpy 数组
    samples = np.asarray(samples)
    cluster_labels = np.asarray(cluster_labels)

    # 获取样本数量和特征维度
    n_samples, n_features = samples.shape

    # 获取唯一的聚类标签和聚类数量
    unique_labels = np.unique(cluster_labels)
    n_clusters = len(unique_labels)

    # 自动计算聚类中心（各类样本的均值）
    cluster_centers = np.array([
        samples[cluster_labels == label].mean(axis=0)
        for label in unique_labels
    ])

    # 检查加权曼哈顿距离的权重
    if distance_metric == 'weighted_manhattan':
        if weights is None:
            raise ValueError("使用加权曼哈顿距离时必须提供权重")
        weights = np.asarray(weights)
        if weights.shape != (n_features,):
            raise ValueError(f"权重形状应为 ({n_features},)")

    # 初始化距离总和和距离平方总和
    sum_distances = 0.0
    sum_squared_distances = 0.0

    # 计算每个样本到其所属聚类中心的距离
    for i in range(n_samples):
        # 当前样本
        sample = samples[i]
        # 当前样本所属聚类的标签
        label = cluster_labels[i]
        # 获取该标签在唯一标签列表中的索引
        label_index = np.where(unique_labels == label)[0][0]
        # 对应的聚类中心
        center = cluster_centers[label_index]

        # 根据指定的距离度量计算距离
        if distance_metric == 'euclidean':
            distance = np.linalg.norm(sample - center)
        elif distance_metric == 'manhattan':
            distance = np.sum(np.abs(sample - center))
        elif distance_metric == 'weighted_manhattan':
            distance = 0.0
            for k in range(n_features):
                distance += np.abs(sample[k] - center[k]) * weights[k]
        else:
            raise ValueError("距离度量必须是 'euclidean'、'manhattan' 或 'weighted_manhattan'")

        # 累加距离和距离平方
        sum_distances += distance
        sum_squared_distances += distance ** 2

    # 计算 Xu 指数
    numerator = sum_distances / np.sqrt(sum_squared_distances)
    denominator = np.sqrt(n_samples / n_clusters)
    xu = numerator / denominator

    return xu

def ray_turi_index(samples, cluster_labels, distance_metric='manhattan', weights=None):
    """
    计算 Ray-Turi 指数，支持样本间属性差异的加权曼哈顿距离

    参数:
    samples (array-like): 样本数据，形状为 (n_samples, n_features)
    cluster_labels (array-like): 每个样本的聚类标签，形状为 (n_samples,)
    distance_metric (str): 距离度量方式，'euclidean'、'manhattan' 或 'weighted_manhattan'
    weights (array-like, optional): 特征权重，形状为 (n_features,)，仅在 weighted_manhattan 时使用

    返回:
    float: Ray-Turi 指数值
    """
    # 转换为 numpy 数组
    samples = np.asarray(samples)
    cluster_labels = np.asarray(cluster_labels)

    # 获取唯一的聚类标签
    unique_labels = np.unique(cluster_labels)

    # 自动计算聚类中心（各类样本的均值）
    cluster_centers = np.array([
        samples[cluster_labels == label].mean(axis=0)
        for label in unique_labels
    ])

    # 样本数量和特征维度
    n_samples, n_features = samples.shape

    # 初始化总距离
    total_distance = 0.0

    # 检查加权曼哈顿距离的权重
    if distance_metric == 'weighted_manhattan':
        if weights is None:
            raise ValueError("使用加权曼哈顿距离时必须提供权重")
        weights = np.asarray(weights)
        if weights.shape != (n_features,):
            raise ValueError(f"权重形状应为 ({n_features},)")

    # 计算每个样本到其所属聚类中心的距离
    for i in range(n_samples):
        # 当前样本
        sample = samples[i]
        # 当前样本所属聚类的标签
        label = cluster_labels[i]
        # 获取该标签在唯一标签列表中的索引
        label_index = np.where(unique_labels == label)[0][0]
        # 对应的聚类中心
        center = cluster_centers[label_index]

        # 根据指定的距离度量计算距离
        if distance_metric == 'euclidean':
            distance = np.linalg.norm(sample - center)
        elif distance_metric == 'manhattan':
            distance = np.sum(np.abs(sample - center))
        elif distance_metric == 'weighted_manhattan':
            # 修正：按照样本间属性差异进行加权
            distance = 0.0
            for k in range(n_features):
                distance += np.abs(sample[k] - center[k]) * weights[k]
        else:
            raise ValueError("距离度量必须是 'euclidean'、'manhattan' 或 'weighted_manhattan'")

        total_distance += distance

    # 计算平均距离，即 Ray-Turi 指数
    rt_index = total_distance / n_samples

    return rt_index

def manhattan_distance_matrix(data):
    n_samples = data.shape[0]
    distance_matrix = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            distance_matrix[i, j] = np.sum(np.abs(data[i] - data[j]))
    return distance_matrix

def weights_manhattan_distance_matrix(data, weights):
    n_samples = data.shape[0]
    n_Attribute = data.shape[1]
    distance_matrix = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            for k in range(n_Attribute):
                distance_matrix[i, j] += np.abs(data[i, k]-data[j, k])*weights[k]
    return distance_matrix

def MD_SC(data, labels):
    """
    计算轮廓系数 SC。

    参数：
    data : array-like, shape = [n_samples, n_features]
        输入数据，每个样本的特征向量。
    labels : array-like, shape = [n_samples]
        聚类后的标签，每个样本的所属聚类类别。

    返回：
    sc : float
        轮廓系数 SC 值。
    """

    # 计算样本之间的成对距离矩阵
    distance_matrix1 = manhattan_distance_matrix(data)

    # 使用 silhouette_score 函数计算轮廓系数
    # 这个函数会根据距离矩阵和聚类标签计算整体的轮廓系数
    sc = silhouette_score(distance_matrix1, labels, metric='precomputed')

    return sc

def WMD_SC(data, labels ,weights):
    """
    计算轮廓系数 SC。

    参数：
    data : array-like, shape = [n_samples, n_features]
        输入数据，每个样本的特征向量。
    labels : array-like, shape = [n_samples]
        聚类后的标签，每个样本的所属聚类类别。

    返回：
    sc : float
        轮廓系数 SC 值。
    """

    # 计算样本之间的成对距离矩阵
    distance_matrix2 = weights_manhattan_distance_matrix(data, weights)

    # 使用 silhouette_score 函数计算轮廓系数
    # 这个函数会根据距离矩阵和聚类标签计算整体的轮廓系数
    sc = silhouette_score(distance_matrix2, labels, metric='precomputed')

    return sc

def manhattan_distance_weight(point1, point2, weights):
    """
    使用 NumPy 计算加权曼哈顿距离。
    """
    # 将输入转换为 NumPy 数组
    p1 = np.asarray(point1)
    p2 = np.asarray(point2)
    w = np.asarray(weights)

    # 确保输入维度一致
    if p1.shape != p2.shape or p1.shape != w.shape:
        raise ValueError("输入点和权重的维度必须一致")

    # 计算加权曼哈顿距离
    return np.sum(w * np.abs(p1 - p2))

def Fuzzy_difference_matrix(X, weights):
    N, D = np.shape(X)
    Fuzzy_dominance_matrix = np.zeros([N, N])

    for i in range(X.shape[0]):
        for j in range(X.shape[0]):
            for k in range(X.shape[1]):
                Fuzzy_dominance_matrix[i, j] += abs(X[i, k] - X[j, k]) * (weights[k])

    # print("模糊优势矩阵:", Fuzzy_dominance_matrix)
    return Fuzzy_dominance_matrix

def FCM_getCenters(U,X ,m):
    N,D=np.shape(X)
    N,C=np.shape(U)

    um=U**m

    tile_X=np.tile(np.expand_dims(X,1),[1,C,1])
    tile_um=np.tile(np.expand_dims(um,-1),[1,1,D])
    temp=tile_X*tile_um

    new_C = np.sum(temp,axis=0)/np.expand_dims(np.sum(um,axis=0),axis=-1)
    return new_C

def calculate_purity(true_labels, predicted_labels):
    # 将标签转换为 numpy 数组以方便计算
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # 找出所有可能的标签
    unique_labels = np.unique(true_labels)

    # 初始化一个列表来存储每个簇的最大正确标签数量
    max_counts_per_cluster = []

    # 遍历每个簇
    for cluster_label in np.unique(predicted_labels):
        # 获取当前簇的所有数据点
        cluster_elements = true_labels[predicted_labels == cluster_label]
        # 计算当前簇中每个标签的数量
        label_counts = np.bincount(cluster_elements)
        # 找出数量最多的标签
        most_common_label = label_counts.argmax()
        # 记录数量最多的标签的数量
        max_counts_per_cluster.append(label_counts[most_common_label])

    # 计算纯度：所有簇中数量最多的标签的数量之和除以数据点的总数
    purity = np.sum(max_counts_per_cluster) / len(true_labels)

    return purity


# 判断矩阵是否为对称矩阵
def is_symmetric(matrix):
    # 将输入转换为NumPy数组
    matrix = np.array(matrix)
    # 检查矩阵是否等于其转置
    return np.all(matrix == matrix.T)


def draw_cluster(datas, labs, n_cluster, name, eps):
    plt.cla()
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster + 1)]
    used_labels = set()  # 用于记录已经添加过的图例标签
    j = 0
    for i, lab in enumerate(labs):
        j += 1
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = (0, 0, 0)  # 默认颜色

        if lab == -1:
            color = (0, 0, 0)
            label = 'UnClustering'
        elif lab == 0:
            marker = '+'
            color = 'purple'
            label = 'WillClustering'
        else:
            marker = '*'
            color = colors[lab - 1]
            label = f'Cluster {lab}'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    # 设置标题
    plt.title(f"{name}")
    plt.legend(loc='best')
    plt.show()


def real_Tsne_draw(X, label, name):
    tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
    tsne.fit_transform(X)
    X = tsne.embedding_

    fig, ax = plt.subplots()
    for cluster in np.unique(label):
        # 获取此群集的示例的行索引
        row_ix = where(label == cluster)
        # 创建这些样本的散布
        if cluster == 1:
            c = "r"
        elif cluster == 2:
            c = "b"
        elif cluster == 3:
            c = "g"
        elif cluster == 4:
            c = "c"
        elif cluster == 5:
            c = "m"  # 紫
        elif cluster == 6:
            c = "aliceblue"
        elif cluster == 7:
            c = "antiquewhite"
        elif cluster == 8:
            c = "aqua"
        elif cluster == 9:
            c = "aquamarine"
        elif cluster == 10:
            c = "azure"
        elif cluster == 11:
            c = "beige"
        elif cluster == 12:
            c = "bisque"
        else:
            c = "black"
        ax.scatter(X[row_ix, 0], X[row_ix, 1], s=10, c=c)
    # ax.scatter(X[-M:, 0], X[-M:, 1], s=50, facecolors='none', edgecolors='r', marker='s')
    # 设置标题
    ax.set_title(name)

    # 固定坐标轴的范围（例如，设置为数据的最小值和最大值）
    ax.set_xlim(np.min(X[:, 0]) - 1, np.max(X[:, 0]) + 1)
    ax.set_ylim(np.min(X[:, 1]) - 1, np.max(X[:, 1]) + 1)
    plt.show()


# 降维绘图（带图例）
def Tsne_draw(datas, labs, cengci):
    tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # T-SNE可视化降维到2维
    datas = tsne.fit_transform(datas)
    datas = tsne.embedding_

    plt.cla()
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(np.unique(labs))+1)]
    used_labels = set()  # 用于记录已经添加过的图例标签

    for i, lab in enumerate(labs):
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = (0, 0, 0)  # 默认颜色

        if lab == -1:
            color = (0, 0, 0)
            label = 'UnClustering'
        elif lab == 0:
            marker = '+'
            color = 'purple'
            label = 'WillClustering'
        else:
            marker = '*'
            color = colors[lab - 1]
            label = f'Cluster {lab}'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    plt.title(f"{cengci}")
    plt.legend(loc='best')
    plt.show()


def acc1(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


def add_lists(list1, list2):
    assert len(list1) == len(list2), "Lists must be of the same length"
    result = []
    for i in range(len(list1)):
        result.append(list1[i] + list2[i])
    return result


def euclidean_distance(point1, point2):
    """
    计算两个样本点之间的欧氏距离。

    参数:
    point1: 第一个样本点的属性列表。
    point2: 第二个样本点的属性列表。

    返回:
    两个样本点之间的欧氏距离。
    """
    # 确保两个样本点具有相同数量的属性
    if len(point1) != len(point2):
        raise ValueError("两个样本点必须具有相同数量的属性")

    # 使用列表推导式计算每个属性差的平方和
    squared_diffs = [(a - b) ** 2 for a, b in zip(point1, point2)]
    sum_of_squares = sum(squared_diffs)
    # 返回欧氏距离，即平方和的平方根
    return math.sqrt(sum_of_squares)


def R_Matrix(X):
    N, D = np.shape(X)
    Relation_Matrix = np.zeros([N, N])

    for i in range(N):
        for j in range(i + 1, N):
            if i != j:
                if len((where(X[i] > X[j]))[0]) > ((len((where(X[i] > X[j]))[0]) + len(
                        where((X[i] < X[j]))[0])) * 0.5):  # 去除某些特征属性上呈现相同的情况，若满足条件一半属性优于，则满足关系
                    Relation_Matrix[i, j] = 1  # 横为下X，竖为上X
    # print(Relation_Matrix)
    return Relation_Matrix


def Sim_Matrix(X, Rmatrix):
    N, C = np.shape(X)
    Smatrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            intersection = np.intersect1d(Rmatrix[i, :], Rmatrix[:, j])
            union = np.union1d(Rmatrix[i, :], Rmatrix[:, j])
            Smatrix[i, j] = len(intersection) / len(union)
    # print("相似性矩阵:", Smatrix)
    return Smatrix

def is_similar(Fuzzy_dominance_matrix):
    N, D = np.shape(Fuzzy_dominance_matrix)
    SimMatrix = np.zeros([N, N])
    SM = np.zeros([N, N])
    # SimMatrix不是对角矩阵,是对称矩阵
    for i in range(N):
        for j1 in range(N):
            for j2 in range(N):
                if j2 != i and j2 != j1 and j1 != i:
                    if abs(Fuzzy_dominance_matrix[i, j1] - Fuzzy_dominance_matrix[i, j2]) <= 0.00001:
                        SimMatrix[j1, j2] = 1
                        SM[j1, j2] += 1

    # print("根据模糊优势值得到的相似矩阵:", SimMatrix)
    return SimMatrix, SM


# 只判断相似矩阵中是否有min_point个样本
def is_core(Sim_matrix, min_point):
    N, D = np.shape(Sim_matrix)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = np.sum(Sim_matrix, axis=1)

    print("Sim_matrix矩阵中行和 row_sums:", row_sums)
    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


# 结合欧式距离和 模糊优势相似矩阵 判断是否是核心点
def core_point(Simmatrix, dists, eps, min_point):
    N, D = np.shape(Simmatrix)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = [0 for x in range(N)]

    for i in range(N):
        for j in range(N):
            if dists[i][j] <= eps and Simmatrix[i][j] == 1:
                row_sums[i] += 1

    print("Sim矩阵中行和 row_sums:", row_sums)
    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


def DBSCAN_core_point(dists, eps, min_point):
    N, D = np.shape(dists)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = [0 for x in range(N)]

    for i in range(N):
        for j in range(N):
            if dists[i][j] <= eps:
                row_sums[i] += 1

    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


def k_distance(X, k):
    """计算每个点的 k-距离"""
    neigh = NearestNeighbors(n_neighbors=4)
    nbrs = neigh.fit(X)
    distances, indices = nbrs.kneighbors(X)
    distances = np.sort(distances[:, 3], axis=0)

    plt.plot(distances)
    plt.xlabel("Data Point sorted by distance")
    plt.ylabel("k-th Nearest Neighbor Distance")
    plt.show()

    return distances


def eps_value(distances):
    """根据distances计算元素间的差值,并找出最大的差值"""
    Difference_value = [0 for x in range(len(distances) - 1)]
    for i in range(len(distances) - 1):
        Difference_value[i] = distances[i + 1] - distances[i]

    # index为差值最大的样本地址
    index = Difference_value.index(max(Difference_value))

    # index+1 就是我们要找的eps地址
    eps = distances[index + 1]
    print("eps:", eps)
    return eps


def min_func(a, b):
    if a >= b:
        return b
    else:
        return a


def max_func(a, b):
    if a >= b:
        return a
    else:
        return b


def Upper_Lower_Operators(X, xi, ci, R_Matrix, membership_matrix):  # 模糊粗糙度
    N, D = X.shape
    upper = 0
    lower = 1
    for y in range(len(X)):
        upper_new = min_func(R_Matrix[xi][y], membership_matrix[y][ci])
        if upper_new > upper:
            upper = upper_new

        lower_new = max_func(1 - (R_Matrix[xi][y]), membership_matrix[y][ci])
        if lower_new < lower:
            lower = lower_new
    return upper / (lower + 0.01)


def cosine_similarity_matrix(X):
    """
    计算数据集 X 中所有样本之间的余弦相似度矩阵。

    参数:
        X (np.ndarray): 数据集，形状为 (n_samples, n_features)

    返回:
        np.ndarray: 余弦相似度矩阵，形状为 (n_samples, n_samples)
    """
    # 计算每个样本的模长
    norms = np.linalg.norm(X, axis=1, keepdims=True)

    # 避免除以零
    norms[norms == 0] = 1

    # 计算点积矩阵
    dot_product_matrix = np.dot(X, X.T)

    # 计算模长的外积矩阵
    norm_product_matrix = np.dot(norms, norms.T)

    # 计算余弦相似度矩阵
    similarity_matrix = dot_product_matrix / norm_product_matrix

    return similarity_matrix

def expend_Upper_Lower_Operators(X, xi, ci, labs, Smatrix, membership_matrix):  # 模糊粗糙度
    upper = 0
    lower = 1
    for y in range(len(X)):
        if labs[y] > 1:
            upper_new = min_func(Smatrix[xi][y], membership_matrix[y][ci])
            if upper_new > upper:
                upper = upper_new

            lower_new = max_func(1 - (Smatrix[xi][y]), membership_matrix[y][ci])
            if lower_new < lower:
                lower = lower_new
    return upper / (lower + 0.01)


def get_dist(X, Centers):
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    tile_x = np.tile(np.expand_dims(X, 1), [1, C, 1])
    tile_centers = np.tile(np.expand_dims(Centers, axis=0), [N, 1, 1])

    dist = np.sum((tile_x - tile_centers) ** 2, axis=-1)

    return np.sqrt(dist)


def get_U(X, Centers, m):  # 隶属度矩阵更新
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    temp = get_dist(X, Centers) ** float(2 / (m - 1))
    tile_temp = np.tile(np.expand_dims(temp, 1), [1, C, 1])
    epsilon = np.finfo(float).eps
    denominator_ = np.expand_dims(temp, -1) / (tile_temp + epsilon)
    denominator_[tile_temp == 0] = epsilon
    return 1 / (np.sum(denominator_, axis=-1))


def getDistanceMatrix(datas):
    N, D = np.shape(datas)
    dists = np.zeros([N, N])

    for i in range(N):
        for j in range(N):
            vi = datas[i, :]
            vj = datas[j, :]
            dists[i, j] = np.sqrt(np.dot((vi - vj), (vi - vj)))
    return dists


# 寻找以点cluster_id为中心，eps为半径的圆内的所有点的id
def find_points_in_eps(point_id, eps, dists):
    idex = (dists[point_id] <= eps)
    return np.where(idex == True)[0].tolist()


# 借助迭代中介点的方法找到某一个簇的簇中心
def medoid(dist_matrix, labs, k, max_iter=100):
    """
    Find the medoid of a set of points.

    Parameters:
    points (array-like): A 2D array where each row is a point.
    max_iter (int): The maximum number of iterations for the algorithm.

    Returns:
    medoid_index (int): The index of the medoid point.
    """

    N = dist_matrix.shape[0]
    # 初始化中介点为第一个点
    medoid_index = 0

    # 计算属于簇k+1的样本点个数
    k_num = 0
    for i in labs:
        if i == k + 1:
            k_num += 1

    # 迭代寻找最佳的中介点
    for _ in range(max_iter):

        # 计算每个点到其他所有点的总距离
        # total_distances = np.sum(dist_matrix, axis=1)

        # 计算属于同一簇下的样本点之间 每个点到其他所有点的总距离
        total_distances = [0 for x in range(len(labs))]
        for i in range(N):
            if labs[i] == k + 1:
                for j in range(N):
                    if labs[j] == k + 1 and i != j:
                        total_distances[i] += dist_matrix[i][j]

        # print("total_distances1", total_distances)

        for i in range(N):
            if total_distances[i] == 0:
                total_distances[i] = inf

        # print("total_distances2", total_distances)
        # 找到最小总距离的点的索引
        new_medoid_index = np.argmin(total_distances)

        # 如果新的中介点和旧的中介点相同，则停止迭代
        if new_medoid_index == medoid_index:
            break

        # 更新中介点
        medoid_index = new_medoid_index

    return medoid_index


# 利用已经分好的簇和 中介点确定的簇中心点，得到簇中心的数据信息
def get_centers(datas, dists, labs, cluster_id):
    N, D = datas.shape
    cluster_point_index = [0 for i in range(cluster_id)]
    for i in range(cluster_id):
        cluster_point_index[i] = medoid(dists, labs, i, max_iter=100)
    centers = [[0 for _ in range(D)] for _ in range(cluster_id)]
    for i in range(cluster_id):
        centers[i] = datas[cluster_point_index[i], :]
    return centers


def get_mean_centers(datas, labs, cluster_id):
    N, D = datas.shape
    centers = [[0 for _ in range(D)] for _ in range(cluster_id)]
    for i in range(cluster_id):
        cluster = []
        # 找出隶属于簇i+1的所有点
        for j in range(N):
            if labs[j] == i + 1:
                cluster.append(datas[j, :])
        # 计算其平均值
        centers[i] = np.mean(cluster, axis=0)
    return centers


# 计算模糊粗糙度
def get_Fuzzy_roughness_matrix(datas, centers, labs, cluster_id, Smatrix):
    N, D = datas.shape
    U = get_U(datas, centers, m=2)
    # 保证每行和为1
    U = U / np.sum(U, axis=1, keepdims=True)
    # #计算该聚类下的模糊粗糙度集
    Fuzzy_roughness_matrix = np.zeros([N, cluster_id])
    for i in range(N):
        # 只计算核心点的模糊粗糙度
        if labs[i] >= 1:
            for j in range(cluster_id):
                Fuzzy_roughness_matrix[i][j] = expend_Upper_Lower_Operators(datas, i, j, labs, Smatrix, U)
    # print("Fuzzy_roughness_matrix:", Fuzzy_roughness_matrix)
    return Fuzzy_roughness_matrix


# 找到一个矩阵中row_index行中最小的那个值，并返回该值的列索引
def find_min_index_in_row(matrix, row_index):
    # 确保输入的矩阵是numpy数组
    matrix = np.array(matrix)

    # 获取指定行
    row = matrix[row_index]

    # 找到最小值
    min_value = np.min(row)

    # 找到最小值的列索引
    min_index = np.where(row == min_value)[0][0]  # 返回第一个匹配的索引

    return min_index


# 以行为样本对象，倒置最大最小化归一化
def min_max_scaler(dists):
    # 获取矩阵的行数和列数
    rows, cols = dists.shape

    # 初始化归一化后的矩阵
    normalized_matrix = np.zeros_like(dists)

    # 对每一行进行最大最小归一化
    for i in range(rows):
        row = dists[i, :]
        min_val = np.min(row)
        max_val = np.max(row)

        if max_val == min_val:
            print(f"搞什么老弟，都一样的距离我能信吗")

        for j in range(cols):
            normalized_matrix[i, j] = 1 - ((row[j] - min_val) / (max_val - min_val))

    return normalized_matrix


# 将对称矩阵只考虑上三角部分，有序排列转化为列表储存
def Matrix_list(dists):
    # 获取上三角部分的索引，k=1表示包括对角线
    upper_indices = np.triu_indices_from(dists, k=1)

    # 使用索引提取上三角部分的元素
    upper_elements = dists[upper_indices]

    # 将提取的元素转换成列表
    elements_list = upper_elements.tolist()

    # 有序化列表
    sorted_elements_list = sorted(elements_list)

    return sorted_elements_list


# 删除聚类中判断为噪声的数据
def delete_noise(datas, labs, y):
    delete_index = [k for k, x in enumerate(labs) if x == -1]
    print(f"删除的噪声点个数：{len(delete_index)}，删除的噪声点地址：{delete_index}")
    i = 0
    # 每次读取（删除）一个样本数据后，其未读取到的地址都减一以贴合删除数据后的地址
    for index in delete_index:
        labs = np.delete(labs, index - i, axis=0)
        datas = np.delete(datas, index - i, axis=0)
        y = np.delete(y, index - i, axis=0)
        i = i + 1
    return datas, labs, y


def Line_chart(lists):
    # 使用enumerate获取索引和值
    x = list(range(len(lists)))
    y = lists

    # 使用plot函数绘制折线图
    plt.plot(x, y)

    # 给图表添加标题和标签
    plt.title('Ordered List Line Chart')
    plt.xlabel('Index')
    plt.ylabel('Value')

    # 显示图形
    plt.show()


def similar_matrix(SM):
    N, D = SM.shape
    S_matrix = np.zeros([N, N])
    for i in range(N):
        for j in range(N):
            if i != j:
                S_matrix[i, j] = SM[i, j] / (N * 2)
    return S_matrix


def plot_multi_line_chart(list1, list2, list3, list4):
    # 设置图形的大小
    plt.figure(figsize=(10, 5))

    # 绘制四条折线图，使用不同的颜色和标记
    plt.plot(range(len(list1)), list1, label=f'ACC', marker='o', color='b', linestyle='-')
    plt.plot(range(len(list2)), list2, label=f'ARI', marker='s', color='r', linestyle='--')
    plt.plot(range(len(list3)), list3, label=f'FMI', marker='^', color='g', linestyle='-.')
    plt.plot(range(len(list4)), list4, label=f'ACC+ARI+FMI', marker='x', color='y', linestyle=':')

    # 设置图表标题和轴标签
    plt.title('Multi-Line Chart')
    plt.xlabel('Index')
    plt.ylabel('Value')

    # 显示图例
    plt.legend()

    # 显示网格
    # plt.grid(True)

    # 显示图表
    plt.show()


# 在模糊优势度矩阵基础上，每一行的非零值都是该对象对于其他对象的模糊优势度度量，统计每个对象在对应优势阈值下的密集程度。
def dominate(FDM, threshold):
    N, D = FDM.shape
    # 初始化一个空列表，用于存储每一行的结果
    result = []
    # 创建一个与FDM相同形状的矩阵，初始化为0
    position_matrix = np.eye(N, dtype=int)

    # 遍历矩阵的每一行
    for row_index, row in enumerate(FDM):
        # 对于每一行，统计位于阈值中的元素个数，并记录它们的列索引
        count = 0
        positions = []
        for col_index, element in enumerate(row):
            if element <= threshold:
                count += 1
                positions.append(col_index)
                # 在位置矩阵中标记为1
                position_matrix[row_index, col_index] = 1
        # 将结果（个数和位置）添加到结果列表中
        result.append(count)
    print(f"每个对象的优势密集度:{result}")
    print(f"对应矩阵：{position_matrix}")
    # 返回最终结果和位置矩阵
    return result, position_matrix


# 获取列表中前（参数）个最大值的地址，计算复杂度基于簇的个数和优势密集度
def find_top_x_indices(lst, position_matrix, n_centers):
    # 创建一个列表，其中包含元组 (值, 索引)
    indexed_list = list(enumerate(lst))
    # 按值从大到小排序
    sorted_list = sorted(indexed_list, key=lambda t: t[1], reverse=True)
    # 提取索引
    indices = [t[0] for t in sorted_list]
    #
    top_classes = sorted_list[:n_centers]
    top_index = [t[0] for t in top_classes]

    base = 0
    while True:
        # 初始化一个空列表，用于存储结果
        result = []
        change_num = 0
        change_list = []
        for row_index in top_index:
            # 获取该行中值为1的列索引
            columns_with_1 = np.where(position_matrix[row_index] == 1)[0]
            # 将结果添加到结果列表中
            result.append(columns_with_1)

        # 打印结果
        for i, row_index in enumerate(top_index):
            print(f"对象在列表A中的索引: {i}, 对应矩阵的行: {row_index}, 值为1的列: {result[i]}")
            for j in range(n_centers):
                if i != j:
                    if top_index[j] in result[i]:
                        print(f"值 {top_index[j]} 存在于列表中")
                        change_num += 1
                        change_list.append(j)
                    else:
                        continue

        if change_num == 0 or (base + n_centers + change_num) >= len(indices):
            break
        else:
            for k in range(change_num):
                top_index[change_list[k]] = indices[base + n_centers + k]
        base += change_num

    return top_index, result


# 以top_classes中互斥地址作为初始簇中心，并以密集度列表中的其他样本点作为初始簇，其中包含冲突样本点，对具有冲突的样本点用模糊粗糙度进行度量。
def Initialize_clustering2(top_classes, top_density_list, N):
    cluster_id = 0
    labs = [-1] * N
    for point_id in top_classes:
        # 否则就开启新一轮簇的扩张
        cluster_id = cluster_id + 1
        # 标记当前点
        labs[point_id] = cluster_id

    # 创建一个字典来记录元素出现的列表索引
    element_dict = {}
    # 创建一个字典来记录元素的出现次数
    element_count = {}

    # 遍历每个列表及其索引
    for list_index, lst in enumerate(top_density_list):
        for element in lst:
            if element in element_dict:
                element_dict[element].append(list_index)
            else:
                element_dict[element] = [list_index]

    # 遍历所有列表，统计元素的出现次数
    for lst in top_density_list:
        for element in lst:
            if element in element_count:
                element_count[element] += 1
            else:
                element_count[element] = 1

    # 筛选非重复元素（出现次数为1的元素）
    non_duplicates = [element for element, count in element_count.items() if count == 1]

    # 遍历每个列表及其索引，为非重复元素分配 cluster_id
    for cluster_id, lst in enumerate(top_density_list):
        for point_id in lst:
            if point_id in non_duplicates:
                labs[point_id] = cluster_id + 1  # cluster_id 从1开始

    # 筛选重复的元素（出现在至少两个列表中的元素）
    duplicates = {element: indices for element, indices in element_dict.items() if len(indices) > 1}

    # 获取所有重复的元素
    duplicate_elements = list(duplicates.keys())

    # # 获取列表的数量
    # num_lists = len(top_classes)

    # # 初始化矩阵，用 -1 填充
    # matrix = [[-1 for _ in range(num_lists)] for _ in duplicate_elements]
    #
    # # 填充矩阵
    # for row_index, element in enumerate(duplicate_elements):
    #     for list_index in duplicates[element]:
    #         matrix[row_index][list_index] = element

    # 用一个对应的列表保存重复的元素
    duplicate_elements_list = duplicate_elements

    for i in range(len(duplicate_elements_list)):
        labs[duplicate_elements_list[i]] = 0
    # 输出 labs 列表
    print("labs 列表：", labs)

    # 创建一个新的集合，保存 top_classes 和 top_density_list 中的不重复元素
    unique_elements = set(top_classes)
    for lst in top_density_list:
        unique_elements.update(lst)

    # 输出新的集合
    print("新的集合（保存不重复元素）：", unique_elements)

    return labs, duplicate_elements_list, unique_elements


def Initialize_clustering1(top_classes, grain):
    """
    初始化聚类标签和粒化标签

    参数:
    top_classes (list): 初始簇的索引列表
    grain (list): 粒化标签，值相同的索引视为同一粒子

    返回:
    tuple: 初始化后的聚类标签 (labs) 和更新后的粒化标签 (new_grain)
    """
    # 初始化 labs 列表，所有元素初始值为 -1
    labs = [-1] * len(grain)

    # 创建一个集合来记录已经完成划分的数据地址
    completed_indices = set()

    # 确保 top_classes 中的索引是唯一的
    unique_top_classes = list(set(top_classes))

    # 遍历 top_classes 中的索引
    for i, idx in enumerate(unique_top_classes):
        # 将当前索引对应的样本划分到簇 i+1
        labs[idx] = i + 1
        completed_indices.add(idx)

        # 找到与当前索引相同粒的其他地址
        same_grain_indices = [j for j, val in enumerate(grain) if val == grain[idx] and j != idx]

        # 将这些地址划分进同一簇
        for j in same_grain_indices:
            labs[j] = i + 1
            completed_indices.add(j)

    # 创建一个新的 grain 列表，将已完成划分的地址标记为 -1
    new_grain = grain.copy()
    for idx in completed_indices:
        new_grain[idx] = -1

    return labs, new_grain

def Initialize_U(X, weights, centers, m=2):
    """
    初始化隶属度矩阵 U。

    参数:
        X: 数据矩阵，形状为 (n_samples, n_features)
        top_classes: 簇中心列表，形状为 (n_clusters, n_features)
        m: 模糊参数，默认为 2

    返回:
        U: 隶属度矩阵，形状为 (n_samples, n_clusters)
    """

    # 初始化隶属度矩阵
    U = np.zeros((X.shape[0], len(centers)))

    # 计算每个数据点与每个簇中心的距离
    for i in range(len(X)):
        for j in range(len(centers)):
            # 曼哈顿距离
            distance = manhattan_distance_weight(X[i], centers[j], weights)
            U[i, j] = 1 / (distance ** (2 / (m - 1)) + 1e-8)  # 避免除零

    # 归一化，确保每行的和为 1
    U = U / np.sum(U, axis=1, keepdims=True)
    return U


def Conflict_handling(datas, centers, weights, labs, duplicate_elements_list):
    N, D = datas.shape

    U = Initialize_U(datas, weights, centers, m=2)
    Smatrix = cosine_similarity_matrix(datas)
    clusterAssment = [-1 for x in range(N)]
    for i in duplicate_elements_list:
        ul_list = []
        for j in range(len(centers)):
            ul_list.append(expend_Upper_Lower_Operators(datas, i, j, labs, Smatrix, U))

        minIndex = ul_list.index(np.min(ul_list))
        clusterAssment[i] = minIndex + 1
    for i in duplicate_elements_list:
        labs[i] = clusterAssment[i]

    return labs


def Granulation_based_on_difference_degree(FDM):
    """
    根据差异度矩阵找到每个样本的最大差异地址和最小差异地址

    参数:
    FDM (numpy.ndarray): N×N的差异度矩阵，矩阵中的值表示对应位置的差异度

    返回:
    tuple: 两个列表，分别是每个样本的最小差异地址列表和最大差异地址列表
    """
    N = FDM.shape[0]
    min_diff_indices = []
    max_diff_indices = []

    for i in range(N):
        # 排除与自身的比较（对角线元素）
        row = FDM[i].copy()
        row[i] = np.inf  # 将对角线元素设置为无穷大，以便在寻找最小值时忽略

        # 找到最小差异地址
        min_idx = np.argmin(row)
        min_diff_indices.append(min_idx)

        # 找到最大差异地址
        max_idx = np.argmax(row)
        max_diff_indices.append(max_idx)

    return max_diff_indices, min_diff_indices


def Granulation_cluster1(Granulation_min_list):
    """
    基于最小差异地址列表进行粒化

    参数:
    Granulation_min_list (list): 最小差异地址列表，每个元素保存对应样本的最小差异地址

    返回:
    list: 新的标签列表，表示样本的粒化关系
    """
    n = len(Granulation_min_list)
    TAG = [-1] * n  # 初始化标签列表，所有元素初始值为 -1
    cluster_classes = 1  # 粒的编号从1开始

    for i in range(n):
        if TAG[i] == -1:
            # 如果当前样本未分配到任何粒，则创建一个新的粒
            TAG[i] = cluster_classes
            # 找到所有与当前样本连通的样本
            current = Granulation_min_list[i]
            while TAG[current] == -1:
                TAG[current] = cluster_classes
                current = Granulation_min_list[current]
            cluster_classes += 1
    return TAG

def Granulation_cluster2(Granulation_max_list):
    TAG = [-1] * len(Granulation_max_list)

    unique_values = list(set(Granulation_max_list))
    print("出现过的值:", unique_values)

    for i in range(len(Granulation_max_list)):
        for j in range(len(unique_values)):
            if Granulation_max_list[i] == unique_values[j]:
                TAG[i] = j + 1

    return TAG

def Initialize(n_centers, Granulation_max_list):
    # 统计每个元素的出现次数
    count = Counter(Granulation_max_list)

    # 获取出现次数最多的前n_centers个元素及其计数
    most_common_elements = count.most_common(n_centers)

    # 提取元素值
    top_elements = [element for element, _ in most_common_elements]

    return top_elements

def Granulation_cluster3(InitializeC, Granulation_min_list):
    TAG = [-1] * len(Granulation_min_list)

    for i in range(len(Granulation_min_list)):
        for j in range(len(InitializeC)):
            TAG[InitializeC[j]] = j + 1
            if Granulation_min_list[i] == InitializeC[j]:
                TAG[i] = j+1
    return TAG


def Granulation_matrix(datas, labs):
    N, D = datas.shape
    centers = []
    for i in range(len(unique(labs))):
        cluster = []
        # 找出隶属于簇i+1的所有点
        for j in range(N):
            if labs[j] == i+1:
                cluster.append(datas[j, :])
        # 计算其平均值
        centers.append(np.mean(cluster, axis=0))
    # print(centers)
    centers_matrix = np.array(centers)
    return centers_matrix


def Tag_update(tag, grian):
    # 创建 tag 的副本，避免直接修改原始列表
    new_tag = tag.copy()
    for i in range(len(grian)):
        for j in range(len(new_tag)):
            if new_tag[j] == i + 1:
                new_tag[j] = grian[i]
    # 将标签重新映射为从1开始的连续编号
    unique_labels = sorted(list(set(new_tag)))
    label_mapping = {old_label: new_label + 1 for new_label, old_label in enumerate(unique_labels)}
    for j in range(len(new_tag)):
        new_tag[j] = label_mapping[new_tag[j]]

    return new_tag

def FDM_parameter_adaptive1(FDM_list):
    unique_list = list(set(FDM_list))
    unique_list = sorted(unique_list)
    value = unique_list[0]
    for i in range(len(unique_list)-1):
        if unique_list[i+1] - value <= 0.00001:
            break
        value = unique_list[i+1]

    if value == np.max(unique_list):
        diff_value = unique_list[1]-unique_list[0]
        for j in range(len(unique_list)-2):
            if abs(diff_value - (unique_list[j+2]-unique_list[j+1])) <= 0.01:
                value = unique_list[j+1]
            diff_value = unique_list[j+2]-unique_list[j+1]

    for index, target_value in enumerate(FDM_list):
        if target_value == value:
            print(f"索引 {index} 的自适应参数的值是为： {target_value}")
    return value


def FDM_parameter_adaptive2(FDM):
    N, D = FDM.shape
    for j in range(N):
        FDM[j, j] = float('inf')

    value_min_list = []
    for k in range(N):
        # 找到最小值
        value_min_list.append(np.min(FDM[k, :]))

    for l in range(N):
        FDM[l, l] = 0

    # print(f"FDM矩阵中每行中的最小值有：{value_min_list}")

    # 在每行最小模糊差异度中采用最大值作为参数使用，保证每个样本都有近邻的对象
    value = np.max(value_min_list)
    print(f"自适应参数值为：{value}")
    return value

def Initialize_simple(top_classes, N):
    TAG = [-1] * N
    for i in range(len(top_classes)):
        TAG[top_classes[i]] = i+1

    return TAG


def iteration_find(datas, centers, radius, labs):
    N, D = datas.shape
    for i in range(N):
        for j in range(len(centers)):
            if euclidean_distance(datas[i], centers[j]) <= radius:
                labs[i] = j + 1
    return labs

def find_max_radius(dists, labs):
    """
    在已分类的簇中找到共同的最大距离。

    参数:
        dists: 距离矩阵，形状为 (n_samples, n_samples)
        labs: 标签列表，形状为 (n_samples,)

    返回:
        max_radius: 所有已分类簇中的最大距离
    """
    max_radius = 0.0

    # 获取所有唯一的簇标签（排除 -1）
    unique_labels = np.unique(labs)
    classified_labels = unique_labels[unique_labels > 0]

    for label in classified_labels:
        # 获取该簇中所有对象的索引
        indices = np.where(labs == label)[0]

        if len(indices) < 2:
            # 如果簇中只有一个对象，跳过
            continue

        # 提取该簇的距离子矩阵
        sub_matrix = dists[np.ix_(indices, indices)]

        # 提取上三角矩阵（避免重复计算）
        upper_triangle = np.triu(sub_matrix, k=1)

        # 找到该簇内的最大距离
        current_max = np.max(upper_triangle)

        # 更新全局最大距离
        if current_max > max_radius:
            max_radius = current_max

    return max_radius

def Iteration_find(labs, FDM, FDM_parameter2):
    # 动态初始化 nested_list，确保其长度与 labs 中的最大值一致
    if len(labs) == 0:
        return []

    max_lab = max(labs)
    nested_list = [[] for _ in range(max_lab)]

    for i in range(len(labs)):
        if labs[i] < 1:
            # print(f"警告: labs[{i}] = {labs[i]}，必须大于等于 1")
            continue  # 跳过非法值

        # 确保 nested_list 的索引正确
        index = labs[i] - 1
        if index >= len(nested_list):
            # print(f"警告: labs[{i}] = {labs[i]}，超出 nested_list 的范围")
            continue  # 跳过非法值

        for j in range(FDM.shape[1]):
            if FDM[i, j] <= FDM_parameter2:
                nested_list[index].append(j)

    print(f"迭代中相似扩展点为：{nested_list}")
    return nested_list

def Iteration_clustering(labs, S_list, Sample_set):
    # 1. 在 S_list 的子列表中去除包含 Sample_set 中的元素
    filtered_S_list = []
    for sublist in S_list:
        filtered_sublist = [element for element in sublist if element not in Sample_set]
        filtered_S_list.append(filtered_sublist)

    # 2. 找出 S_list 中的重复元素
    element_count = {}
    for sublist in filtered_S_list:
        for element in sublist:
            if element in element_count:
                element_count[element] += 1
            else:
                element_count[element] = 1

    # 3. 保存重复的元素
    duplicate_elements = [element for element, count in element_count.items() if count > 1]

    # 4. 将过滤后的 S_list 中出现的元素加入到 Sample_set 中
    updated_Sample_set = set(Sample_set)
    for sublist in filtered_S_list:
        for element in sublist:
            updated_Sample_set.add(element)

    # 5. 对非重复元素，根据其所在子列表序号对其对应的 labs 元素地址进行划分
    for idx, sublist in enumerate(filtered_S_list):
        for element in sublist:
            if element not in duplicate_elements:
                labs[element] = idx + 1  # 使用 idx+1 作为标签，避免从0开始

    for i in range(len(duplicate_elements)):
        labs[duplicate_elements[i]] = 0

    return duplicate_elements, updated_Sample_set, labs


def Initialize_radius(dists, labs):
    """
    算每个簇的最大距离差值作为半径

    参数:
    dists (numpy.ndarray): n×n的距离矩阵，表示数据间的欧几里得距离
    labs (numpy.ndarray): 聚类标签，其中-1表示未划分的点，标签从1开始

    返回:
    list: 每个簇的最大距离差值（半径）列表
    """
    # 获取所有簇的标签（排除-1的未划分点）
    unique_labels = [label for label in set(labs) if label != -1]

    # 初始化半径列表
    radius_list = []

    # 对每个簇计算最大距离差值
    for label in unique_labels:
        # 获取当前簇的索引
        cluster_indices = [i for i, l in enumerate(labs) if l == label]

        if len(cluster_indices) < 2:
            # 如果簇中只有一个点，半径设为0
            radius_list.append(0.0)
            continue

        # 获取当前簇内的距离矩阵
        cluster_dists = dists[cluster_indices, :][:, cluster_indices]

        # 找到簇内最大距离
        max_dist = cluster_dists.max()

        # 将最大距离作为半径
        radius_list.append(max_dist)

    return radius_list


def Initialize_centers(datas, labs):
    """
    计算每个簇的中心

    参数:
    datas (numpy.ndarray): 数据集矩阵，形状为 N×D，N 是数据点数量，D 是属性数量
    labs (numpy.ndarray): 聚类标签，其中 -1 表示未划分的点，其他值表示簇的标签

    返回:
    numpy.ndarray: 簇中心矩阵，形状为 A×D，其中 A 是簇的数量，D 是属性数量
    """
    # 获取所有簇的标签（排除-1的未划分点）
    unique_labels = [label for label in set(labs) if label != -1]

    # 初始化簇中心列表
    cluster_centers = []

    # 计算每个簇的中心
    for label in unique_labels:
        # 获取当前簇的索引
        cluster_indices = [i for i, l in enumerate(labs) if l == label]

        if not cluster_indices:
            continue

        # 计算当前簇的中心（均值）
        cluster_center = np.mean(datas[cluster_indices], axis=0)
        cluster_centers.append(cluster_center)

    # 将簇中心转换为矩阵
    cluster_centers = np.array(cluster_centers)

    return cluster_centers


def Iteration(datas, cluster_centers, radius_list, labs, new_grain):
    """
    迭代过程：基于簇中心和扫描半径更新聚类标签和粒化标签

    参数:
    datas (numpy.ndarray): 数据集矩阵，形状为 N×D，N 是数据点数量，D 是属性数量
    cluster_centers (numpy.ndarray): 簇中心矩阵，形状为 A×D，A 是簇的数量
    radius_list (list): 每个簇的扫描半径列表
    labs (numpy.ndarray): 聚类标签，其中 -1 表示未划分的点
    new_grain (list): 粒化标签，其中 -1 表示已经进行过聚类划分的点

    返回:
    tuple: 更新后的聚类标签 (labs) 和粒化标签 (new_grain)
    """
    # 获取所有未划分的粒化标签
    unassigned_grain_indices = [i for i, g in enumerate(new_grain) if g != -1]

    # 计算未划分粒化标签的粒中心
    grain_centers = []
    for grain_value in set(new_grain):
        if grain_value == -1:
            continue
        grain_indices = [i for i, g in enumerate(new_grain) if g == grain_value]
        if not grain_indices:
            continue
        grain_center = np.mean(datas[grain_indices], axis=0)
        grain_centers.append((grain_value, grain_center))

    # 初始化更新后的聚类标签和粒化标签
    updated_labs = labs.copy()
    updated_new_grain = new_grain.copy()

    # 遍历每个粒中心
    for grain_value, grain_center in grain_centers:
        # 计算粒中心到每个簇中心的距离
        distances = np.linalg.norm(cluster_centers - grain_center, axis=1)

        # 找到满足距离小于等于扫描半径的簇
        valid_clusters = []
        for i, (dist, radius) in enumerate(zip(distances, radius_list)):
            if dist <= radius:
                valid_clusters.append((i, dist))

        # 如果有多个簇满足条件，选择距离最近的簇
        if valid_clusters:
            valid_clusters.sort(key=lambda x: x[1])
            closest_cluster_idx = valid_clusters[0][0]

            # 获取当前粒的索引
            grain_indices = [i for i, g in enumerate(new_grain) if g == grain_value]

            # 更新聚类标签
            for idx in grain_indices:
                updated_labs[idx] = closest_cluster_idx + 1  # 簇编号从1开始

            # 更新粒化标签
            for idx in grain_indices:
                updated_new_grain[idx] = -1

    return updated_labs, updated_new_grain


def calculate_internal_connectivity(granule_data):
    """
    计算粒的内部连通性（平均路径长度）

    参数:
    granule_data (numpy.ndarray): 粒中的样本数据，形状为 M×D，M 是样本数量，D 是属性数量

    返回:
    float: 粒的内部连通性（平均路径长度）
    """
    n_samples = len(granule_data)
    if n_samples < 2:
        return 0.0  # 至少需要两个样本才能计算

    # 计算样本之间的欧几里得距离矩阵
    distance_matrix = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(n_samples):
            distance_matrix[i, j] = np.linalg.norm(granule_data[i] - granule_data[j])

    # 计算平均路径长度
    total_distance = np.sum(distance_matrix) / 2  # 避免重复计算
    average_path_length = total_distance / (n_samples * (n_samples - 1) / 2)

    return average_path_length


def create_labs_from_top_granules(TAG, N, datas):
    """
    筛选出样本数最多的N个粒，并创建一个新的聚类标签列表

    参数:
    TAG (list): 标签列表，表示样本的粒化关系
    N (int): 筛选的粒的数量
    datas (numpy.ndarray): 数据集矩阵，形状为 N×D，N 是数据点数量，D 是属性数量

    返回:
    tuple: 新的聚类标签列表和更新后的TAG列表
    """
    # 统计每个粒的样本个数和地址
    granule_info = {}
    for idx, tag in enumerate(TAG):
        if tag != -1:
            if tag not in granule_info:
                granule_info[tag] = (1, [idx])
            else:
                count, addresses = granule_info[tag]
                granule_info[tag] = (count + 1, addresses + [idx])

    # 筛选出样本个数大于等于2的粒
    valid_granules = [(tag, count, addresses) for tag, (count, addresses) in granule_info.items() if count >= 2]

    if not valid_granules:
        return [-1] * len(TAG), TAG.copy()

    # 将粒按样本个数排序（降序）
    sorted_granules = sorted(valid_granules, key=lambda x: x[1], reverse=True)

    # 按样本个数分组
    granules_by_count = {}
    for tag, count, addresses in sorted_granules:
        if count not in granules_by_count:
            granules_by_count[count] = []
        granules_by_count[count].append((tag, addresses))

    # 按样本个数降序排列分组
    counts = sorted(granules_by_count.keys(), reverse=True)

    selected_granules = []
    remaining = N

    for count in counts:
        if remaining <= 0:
            break
        granules = granules_by_count[count]
        current_granules = granules[:remaining]
        selected_granules.extend(current_granules)
        remaining -= len(current_granules)

    # 如果选取的粒数不足N，按内部连通性补充
    if remaining > 0:
        # 收集所有未选中的粒
        remaining_granules = []
        for count in counts:
            granules = granules_by_count[count]
            remaining_granules.extend(granules)

        # 计算内部连通性并排序
        connectivities = []
        for tag, addresses in remaining_granules:
            granule_data = datas[addresses]
            if len(granule_data) < 2:
                connectivity = 0.0
            else:
                connectivity = calculate_internal_connectivity(granule_data)
            connectivities.append((tag, connectivity, addresses))

        # 按内部连通性排序（升序，因为路径长度越短连通性越好）
        sorted_connectivities = sorted(connectivities, key=lambda x: x[1])

        # 选取需要的数量
        take = min(remaining, len(sorted_connectivities))
        selected_granules.extend([(tag, addresses) for tag, _, addresses in sorted_connectivities[:take]])

    # 创建新的聚类标签列表
    labs = [-1] * len(TAG)
    for idx, (tag, addresses) in enumerate(selected_granules):
        for address in addresses:
            labs[address] = idx + 1  # 簇编号从1开始

    # 更新TAG标签，将已经在labs中划分过的样本标记为-1
    updated_TAG = TAG.copy()
    for idx, (tag, addresses) in enumerate(selected_granules):
        for address in addresses:
            updated_TAG[address] = -1  # 标记为已划分

    return labs, updated_TAG

def our_cluster(datas, n_centers, y):
    N, D = datas.shape

    # # 计算所有点之间的距离
    dists = getDistanceMatrix(datas)
    # print(f"距离矩阵：{dists},距离取值区间：{np.max(dists)-np.min(dists)}")

    # dists_list = Matrix_list(dists)
    # # 绘制有序距离列表
    # Line_chart(dists_list)

    #计算每个属性上的权重（基于属性取值区间给对应属性上的值进行赋百分比）
    all_diff = 0
    for o in range(datas.shape[1]):
        all_diff += abs(np.max(datas[:, o]) - np.min(datas[:, o]))
    # print(f"{all_diff}")
    weights = []
    for k in range(datas.shape[1]):
        denominator = np.max(datas[:, k]) - np.min(datas[:, k])
        if denominator == 0:
            denominator = 1e-10  # 设置一个极小的默认值
        weights.append((abs(denominator) / all_diff))

    # 计算模糊差异度矩阵
    FDM = Fuzzy_difference_matrix(datas, weights)
    # print(f"模糊差异度矩阵:{FDM}")
    # print(f"模糊差异度矩阵中的最大值：{np.max(FDM)}")
    # FDM_list = Matrix_list(FDM)
    # print(FDM_list)
    # Line_chart(FDM_list)

    #自适应选择模糊差异度参数1
    # FDM_parameter1 = FDM_parameter_adaptive1(FDM_list)

    # #自适应选择模糊差异度参数2
    # FDM_parameter2 = FDM_parameter_adaptive2(FDM)

    # #借助模糊差异度和阈值进行选择，包含阈值内的样本个数越多，则视为密集相似的中心点，可以作为簇中心展开
    # dominate_result, position_matrix = dominate(FDM, FDM_parameter2)
    # top_classes, top_density_list = find_top_x_indices(dominate_result, position_matrix, n_centers)
    # print(f"前classes个互斥的初始簇地址:{top_classes},密集度矩阵：:{top_density_list}")


    #基于FDM得到最大最小差异对的列表
    Granulation_max_list, Granulation_min_list = Granulation_based_on_difference_degree(FDM)
    # print(f"最大差异对：{Granulation_max_list}，最小差异对为：{Granulation_min_list}")
    #基于最小差异对对数据集进行粒化
    grian_Tag = Granulation_cluster1(Granulation_min_list)
    num_grian = []
    num_grian.append(len(unique(grian_Tag)))
    # print(f"粒化：{grian_Tag}")
    # Tsne_draw(datas, grian_Tag, file_name)
    grain_centers = Granulation_matrix(datas, grian_Tag)
    grain_FDM = Fuzzy_difference_matrix(grain_centers, weights)
    times = 1
    best_acc = 0
    best_ARI = 0
    best_NMI = 0
    best_FMI = 0
    best_SC = 0
    best_DBI = 0
    best_CHI = 0
    best_MDSC = 0
    best_WMDSC = 0
    best_RTI = 0
    best_WMRTI = 0
    best_MRTI = 0
    best_XuI = 0
    best_WMXuI = 0
    best_MXuI = 0
    save_times = times - 1
    save_acc = []
    while True:
        Granulation_max_list, Granulation_min_list = Granulation_based_on_difference_degree(grain_FDM)
        new_grian = Granulation_cluster1(Granulation_min_list)
        old_grian_Tag = grian_Tag.copy()
        grian_Tag = Tag_update(old_grian_Tag, new_grian)
        times += 1
        print(f"第{times}次粒化后grian_Tag划分：{grian_Tag}，粒个数:{len(unique(grian_Tag))}")
        num_grian.append(len(unique(grian_Tag)))

        if len(unique(grian_Tag)) < n_centers:
            break

        grain_centers = Granulation_matrix(datas, grian_Tag)
        grain_FDM = Fuzzy_difference_matrix(grain_centers, weights)

        #结合初始簇地址，初始化划分粒化后的数据集，
        labs, new_grain = create_labs_from_top_granules(old_grian_Tag, n_centers, datas)
        # print(f"初始化簇：{labs}，len：{len(np.unique(labs))}")
        # Tsne_draw(datas, labs, times-1)

        #初始化每个簇的自适应扫描半径
        radius_list = Initialize_radius(dists, labs)
        #基于粒化，初始化簇中心
        cluster_centers = Initialize_centers(datas, labs)


        old_labs = labs.copy()
        while True:
            labs, new_grain = Iteration(datas, cluster_centers, radius_list, old_labs, new_grain)
            # Tsne_draw(datas, labs, file_name)
            if labs == old_labs:
                break
            radius_list = Initialize_radius(dists, labs)
            cluster_centers = Initialize_centers(datas, labs)
            old_labs = labs.copy()


        labs = np.array(labs)
        # Tsne_draw(datas, labs, times - 1)
        new_X, labels, new_y = delete_noise(datas, labs, y)
        # ACC统计
        print(f"第{times - 1}次粒化后，标签长度:{len(labels)},实际长度：{len(labs)},簇个数:{len(unique(labels))}")
        # acc1算法中两个参数都需要时 array形式
        ACC = acc1(new_y, labels)
        save_acc.append(ACC)
        # print(f"best:{best_acc}")
        ARI = adjusted_rand_score(new_y, labels)
        NMI = normalized_mutual_info_score(new_y, labels)
        # Purity = calculate_purity(y, labels)
        FMI = fowlkes_mallows_score(new_y, labels)
        print(f"删去噪声点后ACC：{ACC}")
        print(f"ARI:{ARI:.4f} "
              f"NMI:{NMI:.4f} "
              f"FMI:{FMI:.4f} ")

        if len(np.unique(labels)) != 1:
            MDSC = MD_SC(new_X, labels)
            WMDSC = WMD_SC(new_X, labels ,weights)
            RTI = ray_turi_index(new_X, labels, distance_metric='euclidean', weights=None)
            MRTI = ray_turi_index(new_X, labels, distance_metric='manhattan', weights=None)
            WMRTI = ray_turi_index(new_X, labels, distance_metric='weighted_manhattan', weights=weights)
            XuI = xu_index(new_X, labels, distance_metric='euclidean', weights=None)
            MXuI = xu_index(new_X, labels, distance_metric='manhattan', weights=None)
            WMXuI = xu_index(new_X, labels, distance_metric='weighted_manhattan', weights=weights)
            SC = silhouette_score(new_X, labels)
            DBI = davies_bouldin_score(new_X, labels)
            CHI = calinski_harabasz_score(new_X, labels)
            print(f"SC:{SC:.4f} "
                  f"DBI:{DBI:.4f} "
                  f"CHI:{CHI:.4f} "
                  f"MDSC:{MDSC:.4f}"
                  f"WMDSC:{WMDSC:.4f} "
                  f"RTI:{RTI:.4f} "
                  f"MRTI:{MRTI:.4f} "
                  f"WMRTI:{WMRTI:.4f} "
                  f"XuI:{XuI:.4f} "
                  f"MXuI:{MXuI:.4f} "
                  f"WMXuI:{WMXuI:.4f} ")

        if best_acc <= ACC:
            best_labs = labs
            best_acc = ACC
            save_times = times - 1
            best_ARI = ARI
            best_NMI = NMI
            best_FMI =FMI
            if len(np.unique(labels)) == 1:
                best_SC = 0
                best_DBI = 0
                best_CHI = 0
                best_MDSC = 0
                best_WMDSC = 0
                best_RTI = 0
                best_WMRTI = 0
                best_MRTI = 0
                best_XuI = 0
                best_MXuI = 0
                best_WMXuI = 0
            else:
                best_SC = SC
                best_DBI = DBI
                best_CHI = CHI
                best_MDSC = MDSC
                best_WMDSC = WMDSC
                best_RTI = RTI
                best_WMRTI = WMRTI
                best_MRTI = MRTI
                best_XuI = XuI
                best_MXuI = MXuI
                best_WMXuI = WMXuI

        if len(unique(labels)) <= 1:
            break

    print(f"粒化次数：{save_times},"
          f"best_acc:{best_acc:.4f}"
          f"best_ARI:{best_ARI:.4f} "
          f"best_NMI:{best_NMI:.4f} "
          f"best_FMI:{best_FMI:.4f} "
          f"best_SC:{best_SC:.4f} "
          f"best_DBI:{best_DBI:.4f} "
          f"best_CHI:{best_CHI:.4f} "
          f"best_MDSC:{best_MDSC:.4f} "
          f"best_WMDSC:{best_WMDSC:.4f} "
          f"best_RTI:{best_RTI:.4f} "
          f"best_MRTI:{best_MRTI:.4f} "
          f"best_WMRTI:{best_WMRTI:.4f} "
          f"best_XuI:{best_XuI:.4f} "
          f"best_MXuI:{best_MXuI:.4f} "
          f"best_WMXuI:{best_WMXuI:.4f} ")
    return best_labs, best_acc, save_times ,num_grian ,save_acc

    # #初始化簇,暂未处理序相似冲突
    # labs, duplicate_elements_list, duplicate_elements_matrix = Initialize_clustering2(top_classes, top_density_list, N)
    # # 输出矩阵和对应的重复元素列表
    # print("重复的元素列表：", duplicate_elements_list)
    # print(f"重复元素矩阵:{duplicate_elements_matrix}")
    #
    # centers = []
    # for i in top_classes:
    #     centers.append(datas[i, :])
    #
    # print(f"初始化聚类中心{centers}")
    #
    # #处理序相似冲突
    # if len(duplicate_elements_list) == 0:
    #     print(f"冲突元素列表为空，初始簇生成过程中不存在冲突元素")
    # else:
    #     labs = Conflict_handling(datas, centers, top_classes, labs, duplicate_elements_list, duplicate_elements_matrix)
    #     print(f"处理冲突后的labs：{labs}")



if __name__ == "__main__":
    old_time = time.time()

    file_name = "TW_bankruptcy"
    with open(file_name + ".txt", "r", encoding="utf-8") as f:
        liness = f.read().splitlines()
    lines = [line.split(",")[:-1] for line in liness]
    X = np.array(lines).astype(np.float32)
    result = [line.split(",")[np.shape(X)[1]:] for line in liness]
    y = []
    for i in range(len(result)):
        y.append(int(result[i][0]))  # float or in 随数据类型改变
    y = np.array(y)

    # X = StandardScaler().fit_transform(X) # 数据正则化
    X = MinMaxScaler().fit_transform(X)  # 最大最小归一化

    classes = len(np.unique(y))
    print("聚类簇的个数为", classes)
    print("聚类对象个数为", np.shape(X)[0])
    print("聚类的属性个数为", np.shape(X)[1])
    # print(f"簇0的个数为{np.sum([1 for element in y if element == 0])}")
    # print(f"簇1的个数为{np.sum([1 for element in y if element == 1])}")
    # print(f"簇2的个数为{np.sum([1 for element in y if element == 2])}")
    # print(f"簇3的个数为{np.sum([1 for element in y if element == 3])}")

    ACC_list = []
    ARI_list = []
    FMI_list = []
    for i in range(1):
        best_labs, best, save_times , num_grian ,save_acc = our_cluster(X, classes, y)
        print(f"最佳acc：{best},第{save_times}次粒化")
        print(f"粒化个数列表：{num_grian}")
        print(f"保存ACC列表：{save_acc}")
        current_time = time.time()
        print("运行时间为" + str((current_time - old_time) / 60) + "min")


        # Tsne_draw(X, best_labs, file_name)
        # real_Tsne_draw(X, y, file_name)

        # print(f"划分聚类的个数：{len([x for x in labels if x >= 1])}")

        # new_X, labs, new_y = delete_noise(X, best, y)
        # # ACC统计
        # # acc1算法中两个参数都需要时 array形式
        # # labels = np.array(labels)
        # ACC = acc1(new_y, labs)
        # ARI = adjusted_rand_score(new_y, labs)
        # NMI = normalized_mutual_info_score(new_y, labs)
        # # Purity = calculate_purity(y, labels)
        # FMI = fowlkes_mallows_score(new_y, labs)
        # print(f"删去噪声点后ACC：{ACC}")
        # print(f"ARI:{ARI:.4f} "
        #       f"NMI:{NMI:.4f} "
        #       f"FMI:{FMI:.4f} ")
        #
        # if len(np.unique(labs)) != 1:
        #     SC = silhouette_score(new_X, labs)
        #     DBI = davies_bouldin_score(new_X, labs)
        #     CHI = calinski_harabasz_score(new_X, labs)
        #     print(f"SC:{SC:.4f} "
        #           f"DBI:{DBI:.4f} "
        #           f"CHI:{CHI:.4f} ")
        #
        # ACC_list.append(ACC)
        # ARI_list.append(ARI)
        # FMI_list.append(FMI)

    # print(f"ACC_list:{ACC_list}")
    # print(f"ARI_list:{ARI_list}")
    # print(f"FMI_list:{FMI_list}")

    # summed_list = [x + y + z for x, y, z in zip(ACC_list, ARI_list, FMI_list)]
    # plot_multi_line_chart(ACC_list, ARI_list, FMI_list, summed_list)



"""
def dbscan(datas,eps,min_points):
    #计算所有点之间的距离
    dists1 = getDistanceMatrix(datas)

    dists2 = getDistanceMatrix2(datas)

    dists = dists1
    #高斯核函数相似性矩阵
    # similarity_matrix = np.exp(-dists ** 2 / (2 * 1 ** 2))
    # O = np.ones_like(similarity_matrix)
    # similarity_matrix = O - similarity_matrix

    #模糊优势关系矩阵
    FDM = Fuzzy_dominance_matrix(X)

    #根据模糊优势关系计算其样本间的相似性
    Sim = is_similar(FDM)

    core = core_point(Sim, dists, eps, min_points)
    core_draw(datas,core)

    DBSCAN_core = DBSCAN_core_point(dists, eps, min_points)
    core_draw(datas, DBSCAN_core)

    #将所有点的标签初始化为-10
    n_points = datas.shape[0]
    labs = [-10]*n_points

    cluster_id = 0

    #遍历所有点
    for point_id in range(0,n_points):
        #如果当前点已经被处理过了
        if not(labs[point_id] == -10):
            continue

        #没有处理过的则计算临近点
        seeds = find_points_in_eps(point_id, eps, dists)

        #如果临近点数量过少则标记为NOISE(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not(core[point_id] == 1):
                # labs[point_id] = -1
                continue
            #否则就开启新一轮簇的扩张
            cluster_id = cluster_id+1
            #标记当前点
            labs[point_id] = cluster_id
            expand_cluster(dists,labs, cluster_id, seeds, eps, min_points)
    return labs, cluster_id
"""

"""
def dbscan(datas,eps,min_points):
    FDM = Fuzzy_dominance_matrix(X)
    #将所有点的标签初始化为-10
    n_points = datas.shape[0]
    labs = [-10]*n_points

    cluster_id = 0

    Sim = is_similar(FDM)
    # O = np.ones_like(Sim)
    # Sim = O - Sim

    O = np.ones_like(FDM)
    O /= 2
    FDM = FDM - O
    FDM = abs(FDM)
    print("FDM",FDM)


    core = core_point(Sim,min_points)
    core_draw(datas, core)

    DBSCAN_core = DBSCAN_core_point(dists, eps, min_points)
    core_draw(datas, DBSCAN_core)
    #遍历所有点
    for point_id in range(0, n_points):

        #如果处理点不是核心点则跳过
        # if not(core[point_id] == 1):
        #     labs[point_id] = -1
        #     continue

        # 如果当前点已经被处理过了
        if not(labs[point_id] == -10):
            continue

        #没有处理过的则计算核心临近点
        seeds = find_points_in_eps(point_id, eps, FDM)

        #如果临近点数量过少则标记为边界点(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not(core[point_id] == 1):
                # labs[point_id] = -1
                continue
            #否则就开启新一轮簇的扩张
            cluster_id = cluster_id+1
            #标记当前点
            labs[point_id] = cluster_id
            expand_cluster(FDM, labs, cluster_id, seeds, eps, min_points)
    return labs, cluster_id
"""

# 核心点绘图
# def core_draw(datas, core):
#     tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
#     tsne.fit_transform(datas)
#     datas = tsne.embedding_
#
#     plt.cla()
#     for i in range(len(core)):
#         if core[i] == 1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='red', marker='*', label="CorePoint")
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='black')
#     plt.show()

# 降维绘图
# def Tsne_draw(datas, labs, n_cluster):
#     tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
#     tsne.fit_transform(datas)
#     datas = tsne.embedding_
#
#     plt.cla()
#     colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
#     for i, lab in enumerate(labs):
#         if lab == -1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=(0, 0, 0))
#         elif lab == 0:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='purple', marker='+')
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=colors[lab - 1], marker='*')
#
#     # 添加图例
#     plt.legend()
#     plt.show()

# 二维绘图
# def draw_cluster(datas, labs, n_cluster):
#     plt.cla()
#     colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
#     # print(colors)
#
#     for i, lab in enumerate(labs):
#         if lab == -1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=(0, 0, 0))
#         elif lab == 0:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='purple', marker='+')
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=colors[lab - 1], marker='*')
#     plt.show()
