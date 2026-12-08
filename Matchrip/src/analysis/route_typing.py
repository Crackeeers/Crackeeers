# -*- coding: utf-8 -*-
"""
路线类型分析模块 - 供给端线路分型

功能:
Stage3: 将POI的5个编码器所有维度聚合为Route向量
Stage4: 对Route向量进行聚类得到route_type

v4.0 (2026-03-28): 旧4编码器22维 -> 新5编码器26维
- geo(4维): 经度、纬度、交通便利、距市中心
- culture(8维): 8类文化主题 multi-hot (历史人文/市井烟火/文学艺术/民族民俗/现代都市/科学技术/红色教育/自然生态)
- industry(3维): 景区等级、门票价格、评分
- cognition(6维): 休闲/逛购/娱乐/康养/文教/观赏
- emotion(5维): 刺激/愉悦/舒适/获得/陶冶
- pooling: mean(26) + cognition_max(6) + cognition_std(6) + emotion_max(5) + emotion_std(5) = 48维
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import List, Tuple, Dict
import os

from src.utils.value_parser import parse_binned_1to5

# =====================================================================
# POI 5编码器维度定义 (共26维)
# =====================================================================

POI_ENCODER_DIMS = {
    'geo': ['longitude', 'latitude', 'transportation', 'distance_from_center'],  # 4维
    'culture': [  # 8维 (multi-hot: 8类文化主题)
        'culture_历史人文', 'culture_市井烟火', 'culture_文学艺术', 'culture_民族民俗',
        'culture_现代都市', 'culture_科学技术', 'culture_红色教育', 'culture_自然生态'
    ],
    'industry': ['grade', 'ticket_price', 'rating'],  # 3维
    'cognition': [  # 6维: 认知意向
        'leisure_value', 'shopping_value', 'entertainment_value',
        'health_value', 'cultural_edu_value', 'scenic_value',
    ],
    'emotion': [  # 5维: 情感感知
        'novelty_value', 'pleasure', 'comfort',
        'sense_of_gain', 'cultivation_effect'
    ]
}

# 所有POI维度名称（用于输出）
POI_DIM_NAMES = [
    '经度', '纬度', '交通便利', '距市中心',  # geo 4维
    '历史人文文化', '市井烟火文化', '文学艺术文化', '民族民俗文化',  # culture 8维
    '现代都市文化', '科学技术文化', '红色教育文化', '自然生态文化',
    '景区等级', '门票价格', '评分',  # industry 3维
    '休闲性', '逛购性', '娱乐性', '康养性', '文化教育', '观赏性',  # cognition 6维
    '刺激感', '愉悦感', '舒适感', '获得感', '陶冶感'  # emotion 5维
]

POI_TOTAL_DIMS = 26  # 4+8+3+6+5=26维

# =====================================================================
# Cultural Attribute 8类文化主题 multi-hot 解析
# 新版数据格式: 单标签("自然生态文化") 或 主/附文化("历史人文文化/市井烟火文化")
# 输出: 8维 multi-hot，出现哪个标签就置1，不区分主附权重
# =====================================================================

# 8类文化主题标签（固定顺序，与 POI_ENCODER_DIMS['culture'] 对应）
CULTURE_8_LABELS = [
    '历史人文文化', '市井烟火文化', '文学艺术文化', '民族民俗文化',
    '现代都市文化', '科学技术文化', '红色教育文化', '自然生态文化',
]

# 标签到索引的映射
_CULTURE_LABEL_TO_IDX = {label: i for i, label in enumerate(CULTURE_8_LABELS)}


def parse_cultural_attribute_8class(culture_raw) -> np.ndarray:
    """
    将文化属性解析为8维multi-hot向量 (新8类文化主题)

    支持:
    - 单标签: "自然生态文化" -> [0,0,0,0,0,0,0,1]
    - 主/附文化: "历史人文文化/市井烟火文化" -> [1,1,0,0,0,0,0,0]
    - 空值/unknown: -> [0,0,0,0,0,0,0,0]

    不区分主文化与附文化的权重，均置为1.0。

    Args:
        culture_raw: 文化属性原始值（字符串）

    Returns:
        8维numpy数组，每个位置表示是否属于该文化类型 (0或1)
    """
    vec = np.zeros(8, dtype=float)

    if culture_raw is None or str(culture_raw).strip().lower() in ('', 'unknown', 'nan', 'none'):
        return vec

    raw_str = str(culture_raw).strip()

    # 按 "/" 拆分主/附文化
    import re
    labels = re.split(r'[/]+', raw_str)

    matched = False
    for label in labels:
        label = label.strip()
        if label in _CULTURE_LABEL_TO_IDX:
            vec[_CULTURE_LABEL_TO_IDX[label]] = 1.0
            matched = True

    # 如果没有匹配到任何8类标签，打印警告
    if not matched and raw_str:
        import warnings
        warnings.warn(
            f"Cultural Attribute '{raw_str}' 未匹配到任何8类文化标签，返回全零向量",
            stacklevel=2
        )

    return vec


def token_to_ordinal(token_value, default=0.0):
    """
    将分箱token映射为有序数值

    输入形如: "Leisure Value=very_high" 或 "very_high"
    输出: 1(very_low) ~ 5(very_high)

    Args:
        token_value: token值(可能包含"="或直接是等级)
        default: 默认值

    Returns:
        ordinal: 有序数值(1-5)
    """
    if token_value is None or token_value == '':
        return default

    # 转换为字符串
    token_str = str(token_value).lower().strip()

    # 如果包含"=",提取等级部分
    if '=' in token_str:
        parts = token_str.split('=')
        if len(parts) >= 2:
            level = parts[-1].strip()
        else:
            level = token_str
    else:
        level = token_str

    # 映射等级到数值
    level_map = {
        'very_low': 1,
        'low': 2,
        'mid': 3,
        'medium': 3,
        'high': 4,
        'very_high': 5,
        '很低': 1,
        '低': 2,
        '中': 3,
        '高': 4,
        '很高': 5,
        # 情绪/极性分箱（南京POI数据使用的分箱方式）
        '很消极': 1,
        '消极': 2,
        '中性': 3,
        '积极': 4,
        '很积极': 5,
        '非常消极': 1,
        '非常积极': 5,
        'unknown': 0,
        'constant': 0
    }

    return level_map.get(level, default)


def safe_float(value, default=0.0):
    """
    安全地将值转换为浮点数(处理binned字符串等)

    Args:
        value: 输入值(可能是数字、字符串、None等)
        default: 默认值

    Returns:
        float值
    """
    if value is None or value == '' or (isinstance(value, str) and value.lower() == 'nan'):
        return default

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        # 尝试直接转换
        try:
            return float(value)
        except:
            pass

        # 尝试提取数字(例如 "High(3)" -> 3)
        import re
        match = re.search(r'[-+]?\d*\.?\d+', value)
        if match:
            try:
                return float(match.group())
            except:
                pass

    return default


def poi_to_supply_vector(poi) -> np.ndarray:
    """
    ===== STAGE3: 提取POI的26维供给向量 (5编码器版本v4) =====

    使用POI的5个编码器所有维度:
    - geo(4维): 经度、纬度、交通便利、距市中心
    - culture(8维): 8类文化主题 multi-hot
    - industry(3维): 景区等级、门票价格、评分
    - cognition(6维): 休闲/逛购/娱乐/康养/文教/观赏
    - emotion(5维): 刺激/愉悦/舒适/获得/陶冶

    Args:
        poi: POI对象

    Returns:
        supply_vector: 26维numpy数组
    """
    # ===== geo编码器 (4维) =====
    longitude = safe_float(getattr(poi, 'longitude', getattr(poi, 'lon', 0)))
    latitude = safe_float(getattr(poi, 'latitude', getattr(poi, 'lat', 0)))

    # 交通便利度 - 类别转数值
    transport_raw = getattr(poi, 'transportation',
                           getattr(poi, 'Transportation Accessibility', 'unknown'))
    transport_map = {'便利': 3, '一般': 2, '不便': 1, 'convenient': 3,
                    'moderate': 2, 'inconvenient': 1, 'Relatively High': 3,
                    'Relatively Low': 2, 'High': 4, 'Low': 1}
    transportation = transport_map.get(str(transport_raw), safe_float(transport_raw, 2.0))

    # 距市中心
    distance = safe_float(getattr(poi, 'distance_from_center',
                                 getattr(poi, 'Distance from City Center', 0)))
    if hasattr(poi, 'attrs') and 'Distance from City Center' in poi.attrs:
        dist_raw = poi.attrs['Distance from City Center']
        dist_map = {'Close': 1, 'Relatively Close': 2, 'Medium': 3,
                   'Relatively Far': 4, 'far': 5}
        distance = dist_map.get(str(dist_raw), safe_float(dist_raw, 3.0))

    # ===== culture编码器 (8维 multi-hot) =====
    culture_raw = getattr(poi, 'cultural_attribute',
                         getattr(poi, 'Cultural Attribute', 'unknown'))
    culture_vec = parse_cultural_attribute_8class(culture_raw)

    # ===== industry编码器 (3维) =====
    grade_raw = getattr(poi, 'grade', getattr(poi, 'Scenic Spot Grade', 'unknown'))
    grade_map = {'5A': 5, '4A': 4, '3A': 3, '2A': 2, '1A': 1, 'unknown': 0}
    grade = grade_map.get(str(grade_raw), safe_float(grade_raw, 0))

    ticket_price = safe_float(getattr(poi, 'ticket_price',
                                      getattr(poi, 'Ticket Price', 0)))
    if isinstance(ticket_price, str):
        price_map = {'free': 0, 'low': 1, 'mid': 2, 'high': 3, 'very_high': 4}
        ticket_price = price_map.get(ticket_price.lower(), 2)

    rating = safe_float(getattr(poi, 'rating', 0))

    # ===== cognition编码器 (6维) - 认知意向 =====
    leisure = parse_binned_1to5(getattr(poi, 'leisure_value',
                                        getattr(poi, '休闲性', None)))
    shopping = parse_binned_1to5(getattr(poi, 'shopping_value',
                                         getattr(poi, '逛购性', None)))
    entertainment = parse_binned_1to5(getattr(poi, 'entertainment_value',
                                              getattr(poi, '娱乐性', None)))
    health = parse_binned_1to5(getattr(poi, 'health_value',
                                       getattr(poi, '康养性', None)))
    cultural_edu = parse_binned_1to5(getattr(poi, 'cultural_edu_value',
                                             getattr(poi, '文化与教育性', None)))
    scenic = parse_binned_1to5(getattr(poi, 'scenic_value',
                                       getattr(poi, '观赏性', None)))

    # ===== emotion编码器 (5维) - 情感感知 =====
    novelty = parse_binned_1to5(getattr(poi, 'novelty_value',
                                        getattr(poi, '新鲜刺激感', None)))
    pleasure = parse_binned_1to5(getattr(poi, 'pleasure',
                                         getattr(poi, '愉悦感', None)))
    comfort = parse_binned_1to5(getattr(poi, 'comfort',
                                        getattr(poi, '舒适感', None)))
    sense_of_gain = parse_binned_1to5(getattr(poi, 'sense_of_gain',
                                               getattr(poi, '获得感', None)))
    cultivation = parse_binned_1to5(getattr(poi, 'cultivation_effect',
                                            getattr(poi, '陶冶感', None)))

    # 组装26维向量
    vector = np.array([
        # geo (4维)
        longitude, latitude, transportation, distance,
        # culture (8维 multi-hot)
        culture_vec[0], culture_vec[1], culture_vec[2], culture_vec[3],
        culture_vec[4], culture_vec[5], culture_vec[6], culture_vec[7],
        # industry (3维)
        grade, ticket_price, rating,
        # cognition (6维)
        leisure, shopping, entertainment, health, cultural_edu, scenic,
        # emotion (5维)
        novelty, pleasure, comfort, sense_of_gain, cultivation
    ])

    return vector


# cognition维度在26维向量中的索引范围 (0-based): 第15~20维
# geo(4) + culture(8) + industry(3) = 15
COGNITION_DIM_START = 15
COGNITION_DIM_END = 21    # 15 + 6 = 21
COGNITION_DIM_COUNT = 6

# emotion维度在26维向量中的索引范围 (0-based): 第21~25维
EMOTION_DIM_START = 21
EMOTION_DIM_END = 26      # 21 + 5 = 26
EMOTION_DIM_COUNT = 5

# 增强pooling后的路线向量维度:
# 26(mean) + 6(cognition_max) + 6(cognition_std) + 5(emotion_max) + 5(emotion_std) = 48维
ROUTE_VECTOR_DIMS = POI_TOTAL_DIMS + COGNITION_DIM_COUNT * 2 + EMOTION_DIM_COUNT * 2  # 48

# 路线向量维度名称（增强版）
ROUTE_DIM_NAMES = (
    POI_DIM_NAMES +  # 26维 mean
    [f'{n}_max' for n in POI_DIM_NAMES[COGNITION_DIM_START:COGNITION_DIM_END]] +  # 6维 cognition max
    [f'{n}_std' for n in POI_DIM_NAMES[COGNITION_DIM_START:COGNITION_DIM_END]] +  # 6维 cognition std
    [f'{n}_max' for n in POI_DIM_NAMES[EMOTION_DIM_START:EMOTION_DIM_END]] +      # 5维 emotion max
    [f'{n}_std' for n in POI_DIM_NAMES[EMOTION_DIM_START:EMOTION_DIM_END]]        # 5维 emotion std
)


def route_to_vector(route_pois: List) -> np.ndarray:
    """
    ===== STAGE3: 聚合Route的POI向量为单个Route向量 (增强pooling v4) =====

    pooling策略:
    - 全部26维: nanmean
    - cognition 6维: max + std
    - emotion 5维: max + std

    输出: 48维 = 26(mean) + 6(cognition_max) + 6(cognition_std) + 5(emotion_max) + 5(emotion_std)

    Args:
        route_pois: POI对象列表

    Returns:
        route_vector: 48维numpy数组
    """
    if len(route_pois) == 0:
        return np.zeros(ROUTE_VECTOR_DIMS)

    # 提取每个POI的26维供给向量
    poi_vectors = np.array([poi_to_supply_vector(poi) for poi in route_pois])

    # Mean Pooling (使用nanmean忽略NaN)
    mean_vec = np.nanmean(poi_vectors, axis=0)
    mean_vec = np.nan_to_num(mean_vec, nan=0.0)

    # Cognition维度的 Max Pooling
    cognition_cols = poi_vectors[:, COGNITION_DIM_START:COGNITION_DIM_END]
    cognition_max = np.nanmax(cognition_cols, axis=0)
    cognition_max = np.nan_to_num(cognition_max, nan=0.0)

    # Cognition维度的 Std Pooling
    if len(route_pois) > 1:
        cognition_std = np.nanstd(cognition_cols, axis=0)
        cognition_std = np.nan_to_num(cognition_std, nan=0.0)
    else:
        cognition_std = np.zeros(COGNITION_DIM_COUNT)

    # Emotion维度的 Max Pooling
    emotion_cols = poi_vectors[:, EMOTION_DIM_START:EMOTION_DIM_END]
    emotion_max = np.nanmax(emotion_cols, axis=0)
    emotion_max = np.nan_to_num(emotion_max, nan=0.0)

    # Emotion维度的 Std Pooling
    if len(route_pois) > 1:
        emotion_std = np.nanstd(emotion_cols, axis=0)
        emotion_std = np.nan_to_num(emotion_std, nan=0.0)
    else:
        emotion_std = np.zeros(EMOTION_DIM_COUNT)

    # 拼接: mean(26) + cognition_max(6) + cognition_std(6) + emotion_max(5) + emotion_std(5) = 48维
    route_vector = np.concatenate([mean_vec, cognition_max, cognition_std, emotion_max, emotion_std])

    return route_vector


def build_route_vectors(routes_with_id: List[Tuple], output_dir: str = None) -> pd.DataFrame:
    """
    ===== STAGE3: 构建路线向量DataFrame (增强pooling版) =====

    Args:
        routes_with_id: 路线列表 [(user, route_pois, route_id), ...]
        output_dir: 输出目录(可选,用于保存Excel)

    Returns:
        route_vectors_df: DataFrame, 列=['route_id', 'user_id', 'v1'..'v48']
    """
    print("\n" + "="*70)
    print("构建路线供给向量 (5编码器26维POI + 增强pooling 48维)")
    print("="*70)

    data = []
    for user, route_pois, route_id in routes_with_id:
        vector = route_to_vector(route_pois)

        row = {
            'route_id': route_id,
            'user_id': user.id,
            'route_length': len(route_pois)
        }

        # 添加48维向量
        for i, val in enumerate(vector, 1):
            row[f'v{i}'] = val

        data.append(row)

    route_vectors_df = pd.DataFrame(data)

    print(f"[OK] 路线向量构建完成: {len(route_vectors_df)}条路线")
    print(f"  - POI向量维度: {POI_TOTAL_DIMS} (geo4 + culture8 + industry3 + cognition6 + emotion5)")
    print(f"  - 路线向量维度: {ROUTE_VECTOR_DIMS} (mean26 + cognition_max6 + cognition_std6 + emotion_max5 + emotion_std5)")
    print(f"  - 增强pooling: cognition/emotion分别追加max+std")

    # 保存到Excel
    if output_dir:
        output_file = os.path.join(output_dir, "路线向量.xlsx")
        route_vectors_df.to_excel(output_file, index=False)
        print(f"[OK] 路线向量已保存: {output_file}")

    return route_vectors_df


def cluster_routes(
    route_vectors_df: pd.DataFrame,
    k_range: range = range(2, 8),
    output_dir: str = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, KMeans]:
    """
    ===== STAGE4: 对路线向量进行聚类得到route_type (增强pooling 48维版本) =====

    使用KMeans + Silhouette选择最佳K

    Args:
        route_vectors_df: 路线向量DataFrame (包含v1~v48列)
        k_range: 聚类数量范围
        output_dir: 输出目录(可选)
        random_state: 随机种子

    Returns:
        route_type_df: DataFrame, 列=['route_id', 'route_type']
        route_type_profiles: DataFrame, 每个route_type的均值画像
        scaler: 用于新路线的标准化
        kmeans: 用于新路线的预测
    """
    from src.utils.data_quality_checker import DataQualityChecker

    print("\n" + "="*70)
    print("路线聚类分析 (增强pooling 48维)")
    print("="*70)

    # 提取向量列 (v1~v48)
    vector_cols = [f'v{i}' for i in range(1, ROUTE_VECTOR_DIMS + 1)]
    X = route_vectors_df[vector_cols]

    # 使用统一的聚类预处理 (去常数列+标准化)
    X_scaled, keep_cols, preprocess_report = DataQualityChecker.preprocess_for_clustering(
        X, name="路线向量"
    )

    # 记录被删除的列
    dropped_cols = preprocess_report.get('dropped_all_nan', []) + preprocess_report.get('dropped_constant', [])

    # 创建scaler (用于新路线预测时使用相同的列)
    scaler = StandardScaler()
    scaler.fit(route_vectors_df[keep_cols].values)
    # 将 keep_cols 挂到 scaler 上，供 predict_route_type 闭环使用
    scaler.keep_cols_ = list(keep_cols)

    # 确定最佳聚类数
    best_k = 2
    best_score = -1
    silhouette_scores = {}

    print(f"\n尝试聚类数量: {list(k_range)}")
    for k in k_range:
        if k > len(route_vectors_df):
            continue

        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        silhouette_scores[k] = score

        print(f"  K={k}: silhouette={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\n[OK] 最佳聚类数: K={best_k} (silhouette={best_score:.4f})")

    # 使用最佳K进行最终聚类
    kmeans = KMeans(n_clusters=best_k, random_state=random_state, n_init=10)
    route_types = kmeans.fit_predict(X_scaled)

    # 创建route_type结果
    route_type_df = pd.DataFrame({
        'route_id': route_vectors_df['route_id'],
        'route_type': route_types
    })

    # 统计各类型分布
    type_counts = route_type_df['route_type'].value_counts().sort_index()
    print(f"\n路线类型分布:")
    for route_type, count in type_counts.items():
        print(f"  类型{route_type}: {count}条 ({count/len(route_type_df):.1%})")

    # 生成route_type画像(每个类型在保留列上的均值)
    route_type_profiles = []
    X_original = route_vectors_df[keep_cols].values  # 使用保留的列
    for route_type in sorted(route_type_df['route_type'].unique()):
        mask = route_types == route_type
        type_vectors = X_original[mask]

        profile = {'route_type': int(route_type), 'count': len(type_vectors)}

        # 计算均值 (基于保留的列数)
        mean_vector = type_vectors.mean(axis=0)
        for i, val in enumerate(mean_vector, 1):
            profile[f'v{i}_mean'] = val

        # 计算标准差
        std_vector = type_vectors.std(axis=0)
        for i, val in enumerate(std_vector, 1):
            profile[f'v{i}_std'] = val

        route_type_profiles.append(profile)

    route_type_profiles_df = pd.DataFrame(route_type_profiles)

    # 保存结果
    if output_dir:
        # 保存聚类结果
        result_file = os.path.join(output_dir, "路线聚类结果.xlsx")
        route_type_df.to_excel(result_file, index=False)
        print(f"\n[OK] 路线聚类结果已保存: {result_file}")

        # 保存类型画像
        profile_file = os.path.join(output_dir, "路线类型画像.xlsx")
        route_type_profiles_df.to_excel(profile_file, index=False)
        print(f"[OK] 路线类型画像已保存: {profile_file}")

        # 保存摘要
        summary_file = os.path.join(output_dir, "路线聚类摘要.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("路线聚类摘要\n")
            f.write("="*70 + "\n\n")
            f.write(f"总路线数: {len(route_vectors_df)}\n")
            f.write(f"聚类数量: {best_k}\n")
            f.write(f"轮廓系数: {best_score:.4f}\n\n")

            # 添加预处理信息
            f.write("预处理信息:\n")
            f.write(f"  原始特征列数: {preprocess_report['original_cols']}\n")
            f.write(f"  保留特征列数: {preprocess_report['keep_cols']}\n")
            if dropped_cols:
                f.write(f"  删除的列: {', '.join(dropped_cols)}\n")
            f.write("\n")

            f.write("类型分布:\n")
            for route_type, count in type_counts.items():
                f.write(f"  类型{route_type}: {count}条 ({count/len(route_type_df):.1%})\n")
            f.write("\n尝试的聚类数量及轮廓系数:\n")
            for k, score in silhouette_scores.items():
                marker = " ← 选中" if k == best_k else ""
                f.write(f"  K={k}: {score:.4f}{marker}\n")

        print(f"[OK] 路线聚类摘要已保存: {summary_file}")

    return route_type_df, route_type_profiles_df, scaler, kmeans


def assign_route_types_to_routes(routes_with_id: List[Tuple], route_type_df: pd.DataFrame) -> List[Tuple]:
    """
    将route_type分配到路线元组中,转换为三元组格式

    Args:
        routes_with_id: 原始路线列表 [(user, route_pois, route_id), ...]
        route_type_df: route_type分配结果 DataFrame

    Returns:
        routes_with_types: 三元组路线列表 [(user, route_pois, route_type), ...]
                          注意: 移除route_id,替换为route_type
    """
    # 创建route_id到route_type的映射
    route_type_map = dict(zip(route_type_df['route_id'], route_type_df['route_type']))

    routes_with_types = []
    for user, route_pois, route_id in routes_with_id:
        route_type = route_type_map.get(route_id, 0)  # 默认类型0
        routes_with_types.append((user, route_pois, int(route_type)))

    return routes_with_types


def predict_route_type(route_pois: List, scaler: StandardScaler, kmeans: KMeans) -> int:
    """
    预测单条路线的route_type (用于生成路线的类型判定)

    要求 scaler 必须携带 keep_cols_ 属性（由 cluster_routes() 生成），
    以确保预测时使用与训练时完全相同的特征列。

    Args:
        route_pois: POI对象列表
        scaler: 训练时的StandardScaler (必须携带 keep_cols_ 属性)
        kmeans: 训练时的KMeans模型

    Returns:
        route_type: 预测的路线类型

    Raises:
        AttributeError: 当 scaler 缺少 keep_cols_ 属性时
    """
    # 提取路线向量 (48维)
    raw_vector = route_to_vector(route_pois)

    # 处理 NaN 值：用0填充
    raw_vector = np.nan_to_num(raw_vector, nan=0.0)

    # 构造与训练时相同列名的 DataFrame，按 keep_cols_ 取列
    vector_cols = [f'v{i}' for i in range(1, ROUTE_VECTOR_DIMS + 1)]
    vector_df = pd.DataFrame([raw_vector], columns=vector_cols)

    keep_cols = getattr(scaler, 'keep_cols_', None)
    if keep_cols is None:
        raise AttributeError(
            "scaler 缺少 keep_cols_ 属性，无法确定训练时保留的特征列。"
            "请使用 cluster_routes() 生成的 scaler（v4.0+），"
            "或重新运行 cluster_routes() 以生成携带 keep_cols_ 的新 scaler。"
        )

    vector = vector_df[keep_cols].values

    # 标准化 + 预测
    vector_scaled = scaler.transform(vector)
    route_type = int(kmeans.predict(vector_scaled)[0])

    return route_type


if __name__ == "__main__":
    # 测试代码
    import sys
    sys.path.append(r"C:\Users\Brian\Desktop\Matchrip")

    from src.data.models import POI

    # 创建测试POI
    test_pois = []
    for i in range(5):
        attrs = {
            'name': f'POI_{i}',
            'leisure_value': np.random.randint(1, 6),
            'shopping_value': np.random.randint(1, 6),
            'entertainment_value': np.random.randint(1, 6),
            'health_value': np.random.randint(1, 6),
            'cultural_edu_value': np.random.randint(1, 6),
            'novelty_value': np.random.randint(1, 6),
            'pleasure': np.random.randint(1, 6),
            'comfort': np.random.randint(1, 6),
            'sense_of_gain': np.random.randint(1, 6),
            'scenic_value': np.random.randint(1, 6),
            'cultivation_effect': np.random.randint(1, 6)
        }
        poi = POI(i, attrs)
        test_pois.append(poi)

    # 测试poi_to_supply_vector
    print("测试POI供给向量提取:")
    vector = poi_to_supply_vector(test_pois[0])
    print(f"  向量维度: {vector.shape}")
    print(f"  向量内容: {vector}")

    # 测试route_to_vector
    print("\n测试路线向量聚合:")
    route_vector = route_to_vector(test_pois[:3])
    print(f"  路线长度: 3")
    print(f"  路线向量: {route_vector}")

    print("\n[OK] 测试通过!")
