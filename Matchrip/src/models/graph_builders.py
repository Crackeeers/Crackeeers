# -*- coding: utf-8 -*-
"""
图构建工具 + POI原始特征提取

提供5个图构建函数和1个特征提取函数：
- build_transition_graph: 基于训练集POI转移频次的有向图
- build_geo_graph: 基于地理坐标的kNN无向图
- build_covisit_graph: 基于共同访问的无向图
- build_category_graph: 基于cultural_attribute的类别图
- extract_poi_raw_features: 提取POI认知/情感原始特征（不含可训练参数）

注意：所有图构建函数只使用train_routes，避免验证/测试集泄露。
每个seed需重新构建图。
"""
import torch
import numpy as np
import scipy.sparse
from collections import defaultdict


def _ordinal_encode(val):
    """将中文等级标签映射为数值: 很低→1, 低→2, 中→3, 高→4, 很高→5, 缺失/unknown/其他→0"""
    mapping = {'很低': 1, '低': 2, '中': 3, '高': 4, '很高': 5}
    if isinstance(val, (int, float)):
        try:
            return float(val)
        except (ValueError, TypeError):
            return 0.0
    return float(mapping.get(str(val).strip(), 0))


def extract_poi_raw_features(poi_list):
    """
    从POI对象中提取原始认知/情感特征并标准化。

    此函数不包含可训练参数，仅做数据预处理。
    线性投影层应在模型类内部定义（self.poi_feat_proj = nn.Linear(11, feature_dim)）。

    POI属性为中文等级标签（很低/低/中/高/很高/缺失），先做序数编码再标准化。

    特征来源（共11维）:
    - 认知特征(6维): leisure_value, shopping_value, entertainment_value,
                      health_value, cultural_edu_value, novelty_value
    - 情感特征(5维): pleasure, comfort, sense_of_gain, scenic_value,
                      cultivation_effect

    Args:
        poi_list: list of POI objects

    Returns:
        X_norm: Tensor, shape (N_poi, 11), 标准化后的原始特征
    """
    attr_names = [
        'leisure_value', 'shopping_value', 'entertainment_value',
        'health_value', 'cultural_edu_value', 'novelty_value',
        'pleasure', 'comfort', 'sense_of_gain', 'scenic_value',
        'cultivation_effect',
    ]
    raw_features = []
    for poi in poi_list:
        feat = [_ordinal_encode(getattr(poi, a, 0)) for a in attr_names]
        raw_features.append(feat)

    X = torch.tensor(raw_features, dtype=torch.float32)
    std = X.std(dim=0)
    std[std == 0] = 1.0  # 避免除零
    X_norm = (X - X.mean(dim=0)) / (std + 1e-8)
    return X_norm


def build_transition_graph(train_routes, poi_list):
    """
    基于训练集POI转移频次构建有向图（行归一化）。

    A_tr[i,j] = count(i→j) / sum_k(count(i→k))

    Args:
        train_routes: list of (user, route_pois, ...) tuples，只使用训练集
        poi_list: list of POI objects

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi), 行归一化的转移矩阵
    """
    n = len(poi_list)
    poi_id_to_idx = {poi.id: i for i, poi in enumerate(poi_list)}

    transition_counts = defaultdict(int)
    for item in train_routes:
        route_pois = item[1]
        for i in range(len(route_pois) - 1):
            src_idx = poi_id_to_idx.get(route_pois[i].id)
            dst_idx = poi_id_to_idx.get(route_pois[i + 1].id)
            if src_idx is not None and dst_idx is not None:
                transition_counts[(src_idx, dst_idx)] += 1

    if not transition_counts:
        return torch.zeros(n, n)

    row, col, data = [], [], []
    for (i, j), count in transition_counts.items():
        row.append(i)
        col.append(j)
        data.append(float(count))

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    D_inv = scipy.sparse.diags(1.0 / row_sums)
    A_norm = D_inv @ A

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_geo_graph(poi_list, k=10):
    """
    基于POI地理坐标构建kNN无向图（对称归一化）。

    Args:
        poi_list: list of POI objects
        k: 每个节点的近邻数

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi), 对称归一化的邻接矩阵
    """
    n = len(poi_list)
    if n == 0:
        return torch.zeros(0, 0)

    coords = np.array([
        [float(getattr(poi, 'lat', 0)), float(getattr(poi, 'lon', 0))]
        for poi in poi_list
    ])

    # haversine距离（km）
    coords_rad = np.radians(coords)
    lat1 = coords_rad[:, 0:1]
    lat2 = coords_rad[:, 0:1].T
    lon1 = coords_rad[:, 1:2]
    lon2 = coords_rad[:, 1:2].T
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist_matrix = 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    k_actual = min(k, n - 1)
    if k_actual <= 0:
        return torch.eye(n)

    row, col, data = [], [], []
    for i in range(n):
        neighbors = np.argsort(dist_matrix[i])[1:k_actual + 1]
        for j in neighbors:
            weight = 1.0 / max(dist_matrix[i, j], 0.1)
            row.extend([i, int(j)])
            col.extend([int(j), i])
            data.extend([weight, weight])

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_covisit_graph(train_routes, poi_list):
    """
    基于共同访问构建无向图（对称归一化）。

    如果POI i和POI j出现在同一条路线中，则它们之间有边。
    边权重 = 共同出现次数。

    Args:
        train_routes: list of (user, route_pois, ...) tuples
        poi_list: list of POI objects

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi)
    """
    n = len(poi_list)
    poi_id_to_idx = {poi.id: i for i, poi in enumerate(poi_list)}

    covisit_counts = defaultdict(int)
    for item in train_routes:
        route_pois = item[1]
        indices = []
        for p in route_pois:
            idx = poi_id_to_idx.get(p.id)
            if idx is not None:
                indices.append(idx)
        # 同一路线中所有POI对
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                i, j = indices[a], indices[b]
                covisit_counts[(min(i, j), max(i, j))] += 1

    if not covisit_counts:
        return torch.zeros(n, n)

    row, col, data = [], [], []
    for (i, j), count in covisit_counts.items():
        row.extend([i, j])
        col.extend([j, i])
        data.extend([float(count), float(count)])

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_category_graph(poi_list):
    """
    基于cultural_attribute构建类别图（无向）。

    同一cultural_attribute的POI之间有边，权重=1。
    对称归一化。

    Args:
        poi_list: list of POI objects

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi)
    """
    n = len(poi_list)

    # 按cultural_attribute分组
    cat_groups = defaultdict(list)
    for i, poi in enumerate(poi_list):
        cat = getattr(poi, 'cultural_attribute', 'unknown')
        cat_groups[str(cat)].append(i)

    row, col, data = [], [], []
    for cat, members in cat_groups.items():
        if cat == 'unknown' or len(members) < 2:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = members[a], members[b]
                row.extend([i, j])
                col.extend([j, i])
                data.extend([1.0, 1.0])

    if not data:
        return torch.zeros(n, n)

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def extract_sample_graph_bias(A_global, poi_indices):
    """
    从全局图邻接矩阵中提取当前样本对应的局部子矩阵。

    Args:
        A_global: Tensor, shape (N_poi, N_poi)
        poi_indices: LongTensor, shape (T,) - 当前样本的POI序列索引

    Returns:
        B_local: Tensor, shape (T, T)
    """
    return A_global[poi_indices][:, poi_indices]


def build_all_graphs(train_routes, poi_list, geo_k=10):
    """
    构建对齐供给侧5编码器的5种图，返回dict。

    对应关系:
    - geo:       经纬度kNN + 交通可达性 → 对齐 geo 编码器
    - culture:   cultural_attribute 同类连边 → 对齐 culture 编码器
    - industry:  景区等级+门票价格 kNN → 对齐 industry 编码器
    - cognition: 认知6维余弦相似度 kNN → 对齐 cognition 编码器
    - emotion:   情感5维余弦相似度 kNN → 对齐 emotion 编码器

    Args:
        train_routes: 训练集路线
        poi_list: POI列表
        geo_k: geo graph的k值

    Returns:
        graphs: dict with keys 'geo', 'culture', 'industry', 'cognition', 'emotion'
                values are Tensor (N_poi, N_poi)
    """
    return {
        'geo': build_geo_attr_graph(poi_list, k=geo_k),
        'culture': build_category_graph(poi_list),
        'industry': build_industry_attr_graph(poi_list, k=geo_k),
        'cognition': build_cognition_graph(poi_list, k=geo_k),
        'emotion': build_emotion_graph(poi_list, k=geo_k),
    }


# ======================================================================
# Track C: Encoder-Aligned 属性图构建
# ======================================================================

def build_geo_attr_graph(poi_list, k=10):
    """
    基于空间+交通可达性构建kNN图（对齐前端geo编码器组）。

    与 build_geo_graph 类似，但增强：同 transportation 等级的 POI 对边权 ×1.5。

    Args:
        poi_list: list of POI objects
        k: 近邻数

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi), 对称归一化
    """
    n = len(poi_list)
    if n == 0:
        return torch.zeros(0, 0)

    coords = np.array([
        [float(getattr(poi, 'lat', 0)), float(getattr(poi, 'lon', 0))]
        for poi in poi_list
    ])
    trans_labels = [str(getattr(poi, 'transportation', 'unknown')) for poi in poi_list]

    # haversine距离（复用现有逻辑）
    coords_rad = np.radians(coords)
    lat1 = coords_rad[:, 0:1]
    lat2 = coords_rad[:, 0:1].T
    lon1 = coords_rad[:, 1:2]
    lon2 = coords_rad[:, 1:2].T
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist_matrix = 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    k_actual = min(k, n - 1)
    if k_actual <= 0:
        return torch.eye(n)

    row, col, data = [], [], []
    for i in range(n):
        neighbors = np.argsort(dist_matrix[i])[1:k_actual + 1]
        for j in neighbors:
            weight = 1.0 / max(dist_matrix[i, j], 0.1)
            # 同交通等级 bonus
            if trans_labels[i] == trans_labels[int(j)] and trans_labels[i] != 'unknown':
                weight *= 1.5
            row.extend([i, int(j)])
            col.extend([int(j), i])
            data.extend([weight, weight])

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_industry_attr_graph(poi_list, k=10):
    """
    基于景区等级+门票价格构建属性相似图（对齐前端industry编码器组）。

    grade → 序数编码, ticket_price → min-max归一化, 2维欧氏距离 → kNN。

    Args:
        poi_list: list of POI objects
        k: 近邻数

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi), 对称归一化
    """
    n = len(poi_list)
    if n == 0:
        return torch.zeros(0, 0)

    # grade 序数编码
    grade_map = {'unknown': 0, '1A': 1, '2A': 2, '3A': 3, '4A': 4, '5A': 5}
    grades = []
    prices = []
    for poi in poi_list:
        g = str(getattr(poi, 'grade', 'unknown')).strip()
        grades.append(float(grade_map.get(g, _ordinal_encode(g))))
        prices.append(float(getattr(poi, 'ticket_price', 0)))

    grades = np.array(grades, dtype=np.float32)
    prices = np.array(prices, dtype=np.float32)

    # min-max 归一化
    def _minmax(arr):
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-8:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    features = np.stack([_minmax(grades), _minmax(prices)], axis=1)  # (n, 2)

    # 欧氏距离
    diff = features[:, None, :] - features[None, :, :]  # (n, n, 2)
    dist_matrix = np.sqrt((diff ** 2).sum(axis=2))

    k_actual = min(k, n - 1)
    if k_actual <= 0:
        return torch.eye(n)

    row, col, data = [], [], []
    for i in range(n):
        neighbors = np.argsort(dist_matrix[i])[1:k_actual + 1]
        for j in neighbors:
            weight = 1.0 / max(dist_matrix[i, j], 0.01)
            row.extend([i, int(j)])
            col.extend([int(j), i])
            data.extend([weight, weight])

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_market_attr_graph(poi_list, k=10):
    """
    基于11维认知/情感特征构建余弦相似kNN图（对齐前端market编码器组）。

    复用 extract_poi_raw_features() 获取标准化特征，计算余弦相似度，取kNN。

    Args:
        poi_list: list of POI objects
        k: 近邻数

    Returns:
        A_dense: Tensor, shape (N_poi, N_poi), 对称归一化
    """
    n = len(poi_list)
    if n == 0:
        return torch.zeros(0, 0)

    X = extract_poi_raw_features(poi_list).numpy()  # (n, 11)

    # 余弦相似度
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_normed = X / norms
    cos_sim = X_normed @ X_normed.T  # (n, n)

    k_actual = min(k, n - 1)
    if k_actual <= 0:
        return torch.eye(n)

    row, col, data = [], [], []
    for i in range(n):
        # 按相似度降序取 top-k（排除自身）
        sims = cos_sim[i].copy()
        sims[i] = -1.0  # 排除自身
        neighbors = np.argsort(sims)[::-1][:k_actual]
        for j in neighbors:
            weight = max(cos_sim[i, j], 0.0)  # 只保留正相似度
            if weight > 0:
                row.extend([i, int(j)])
                col.extend([int(j), i])
                data.extend([weight, weight])

    if not data:
        return torch.zeros(n, n)

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def _build_feature_knn_graph(poi_list, attr_names, k=10):
    """通用：基于指定属性维度的余弦相似度构建 kNN 图"""
    n = len(poi_list)
    if n == 0:
        return torch.zeros(0, 0)

    raw = []
    for poi in poi_list:
        feat = [_ordinal_encode(getattr(poi, a, 0)) for a in attr_names]
        raw.append(feat)
    X = np.array(raw, dtype=np.float32)

    # 标准化
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - X.mean(axis=0)) / (std + 1e-8)

    # 余弦相似度
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_normed = X / norms
    cos_sim = X_normed @ X_normed.T

    k_actual = min(k, n - 1)
    if k_actual <= 0:
        return torch.eye(n)

    row, col, data = [], [], []
    for i in range(n):
        sims = cos_sim[i].copy()
        sims[i] = -1.0
        neighbors = np.argsort(sims)[::-1][:k_actual]
        for j in neighbors:
            weight = max(cos_sim[i, j], 0.0)
            if weight > 0:
                row.extend([i, int(j)])
                col.extend([int(j), i])
                data.extend([weight, weight])

    if not data:
        return torch.zeros(n, n)

    A = scipy.sparse.coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    row_sums = np.array(A.sum(axis=1)).flatten()
    D_inv_sqrt = scipy.sparse.diags(1.0 / np.sqrt(row_sums + 1e-8))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    return torch.tensor(A_norm.toarray(), dtype=torch.float32)


def build_cognition_graph(poi_list, k=10):
    """
    基于认知6维特征构建余弦相似 kNN 图（对齐 cognition 编码器）。

    认知6维: leisure_value, shopping_value, entertainment_value,
             health_value, cultural_edu_value, novelty_value
    """
    return _build_feature_knn_graph(poi_list, [
        'leisure_value', 'shopping_value', 'entertainment_value',
        'health_value', 'cultural_edu_value', 'novelty_value',
    ], k=k)


def build_emotion_graph(poi_list, k=10):
    """
    基于情感5维特征构建余弦相似 kNN 图（对齐 emotion 编码器）。

    情感5维: pleasure, comfort, sense_of_gain, scenic_value, cultivation_effect
    """
    return _build_feature_knn_graph(poi_list, [
        'pleasure', 'comfort', 'sense_of_gain', 'scenic_value',
        'cultivation_effect',
    ], k=k)


def build_all_graphs_encoder_aligned(poi_list, k=10):
    """
    构建 Encoder-Aligned 5张图，与供给侧5个编码器一一对齐。

    geo      → 空间区位编码器（经纬度+交通可达性 kNN）
    culture  → 文化主题编码器（文化属性同类连边）
    industry → 产业经营编码器（等级+价格 kNN）
    cognition→ 认知意向编码器（认知6维 kNN）
    emotion  → 情感感知编码器（情感5维 kNN）

    Returns:
        dict with keys 'geo', 'culture', 'industry', 'cognition', 'emotion'
    """
    return {
        'geo': build_geo_attr_graph(poi_list, k=k),
        'culture': build_category_graph(poi_list),
        'industry': build_industry_attr_graph(poi_list, k=k),
        'cognition': build_cognition_graph(poi_list, k=k),
        'emotion': build_emotion_graph(poi_list, k=k),
    }


def build_supply4_graphs(poi_list, k=10):
    """
    构建 POI 侧供给四图 (Supply-4)。

    统一口径：供需双侧联合编码框架下的 POI 侧四图。
    - geo: 空间与可达性关系 (经纬度 kNN + 交通可达性 bonus)
    - culture: 文化主题与资源相似关系 (cultural_attribute 同类连边, 当前为 proxy)
    - industry: 服务层级/等级/价格关系 (等级+价格 2维 kNN)
    - market: 市场吸引/体验感知/认知情感关系 (11维特征余弦 kNN)

    注意: culture 图当前采用 build_category_graph 作为最小实现 proxy。
    4张图均基于 POI 静态属性，不依赖 train_routes。

    Args:
        poi_list: POI列表
        k: kNN的k值

    Returns:
        dict with keys 'geo', 'culture', 'industry', 'market'
    """
    return {
        'geo': build_geo_attr_graph(poi_list, k=k),
        'culture': build_category_graph(poi_list),  # proxy: 最小实现
        'industry': build_industry_attr_graph(poi_list, k=k),
        'market': build_market_attr_graph(poi_list, k=k),
    }


def _merge_graphs(*graphs):
    """将多张邻接矩阵加权平均合并为一张"""
    valid = [g for g in graphs if g is not None]
    if not valid:
        return None
    stacked = torch.stack(valid, dim=0)
    merged = stacked.mean(dim=0)
    # 重新对称归一化
    D = merged.sum(dim=1).clamp(min=1e-8)
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(D))
    return D_inv_sqrt @ merged @ D_inv_sqrt


def build_graphs_S2a(poi_list, k=10):
    """
    S2a分组的2路GCN图：
    - geo_ind: geo_graph + industry_graph 合并（对齐[geo+industry]编码器）
    - cul_cog_emo: culture + cognition + emotion 合并（对齐[culture+cognition+emotion]编码器）
    """
    geo = build_geo_attr_graph(poi_list, k=k)
    culture = build_category_graph(poi_list)
    industry = build_industry_attr_graph(poi_list, k=k)
    cognition = build_cognition_graph(poi_list, k=k)
    emotion = build_emotion_graph(poi_list, k=k)

    return {
        'geo_ind': _merge_graphs(geo, industry),
        'cul_cog_emo': _merge_graphs(culture, cognition, emotion),
    }


def build_graphs_S4a(poi_list, k=10):
    """
    S4a分组的4路GCN图：
    - geo: geo_graph（对齐[geo]编码器）
    - culture: culture_graph（对齐[culture]编码器）
    - industry: industry_graph（对齐[industry]编码器）
    - cog_emo: cognition + emotion 合并（对齐[cognition+emotion]编码器）
    """
    geo = build_geo_attr_graph(poi_list, k=k)
    culture = build_category_graph(poi_list)
    industry = build_industry_attr_graph(poi_list, k=k)
    cognition = build_cognition_graph(poi_list, k=k)
    emotion = build_emotion_graph(poi_list, k=k)

    return {
        'geo': geo,
        'culture': culture,
        'industry': industry,
        'cog_emo': _merge_graphs(cognition, emotion),
    }
