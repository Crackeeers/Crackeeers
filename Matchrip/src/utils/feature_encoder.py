"""
特征分组和编码器模块

v2.1 (2025-12-25): 增加用户特征编码统一入口
- 默认使用 survey_feature_encoder_v2 (正确区分ordinal/nominal/multi-hot)
- 向后兼容旧接口

v3.0 (2026-03-28): 旧8编码器 -> 新10编码器重构
- 供给侧: geo, culture(8类文化), industry, cognition(从market拆出), emotion(从market拆出)
- 需求侧: demographic, personal_value(原social_value), behavior, motive(从motivation拆出), preference(从motivation拆出)
"""
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
from src.utils.survey_v_encoder import get_survey_tokens

# ===== 新增: 用户特征编码统一入口 (v2.1) =====
try:
    from src.utils.survey_feature_encoder_v2 import create_survey_encoder
    _USER_ENCODER_V2_AVAILABLE = True
except ImportError:
    _USER_ENCODER_V2_AVAILABLE = False
    import warnings
    warnings.warn("survey_feature_encoder_v2 not available, falling back to legacy encoder")


# ===== 统一的编码器顺序与显示信息 =====
# 规范名称 (内部统一使用)
# v3.0 (2026-03-28): 旧8组 -> 新10组
#   供给侧: geo, culture, industry, cognition(从market拆出), emotion(从market拆出)
#   需求侧: demographic, personal_value(原social_value), behavior, motive(从motivation拆出), preference(从motivation拆出)
ENCODER_ORDER = [
    "geo", "culture", "industry", "cognition", "emotion",
    "demographic", "personal_value", "behavior", "motive", "preference"
]

ENCODER_PREFIX = {
    "geo": "geo",
    "culture": "cul",
    "industry": "ind",
    "cognition": "cog",
    "emotion": "emo",
    "demographic": "dem",
    "personal_value": "pva",
    "behavior": "beh",
    "motive": "mot",
    "preference": "prf",
}

# ===== 编码器别名映射 (兼容旧名称) =====
# 注意：旧 market / motivation 是一对多映射（market -> cognition+emotion, motivation -> motive+preference）
# 不能静默压缩成单个新组，因此不放入 ENCODER_ALIAS。
# 遇到旧名时由 normalize_encoder_name() 显式告警。
ENCODER_ALIAS = {
    "space": "geo",           # 旧名称 -> 规范名称
    "culture_exp": "culture",
    # 规范名称映射到自身
    "geo": "geo",
    "culture": "culture",
    "industry": "industry",
    "cognition": "cognition",
    "emotion": "emotion",
    "demographic": "demographic",
    "personal_value": "personal_value",
    "behavior": "behavior",
    "motive": "motive",
    "preference": "preference",
}

# 旧组名 -> 新组名的一对多映射（仅用于告警提示，不做静默转换）
_DEPRECATED_ENCODER_NAMES = {
    "market": ("cognition", "emotion"),
    "motivation": ("motive", "preference"),
    "social_value": ("personal_value",),
    "mkt": ("cognition", "emotion"),
}


def normalize_encoder_name(name: str) -> str:
    """
    规范化编码器名称,统一内部命名

    对于旧组名 market/motivation/social_value，不做静默映射，
    而是抛出明确警告说明该旧名已拆分或更名。

    Args:
        name: 原始编码器名称 (可能是别名)

    Returns:
        规范化后的编码器名称

    Raises:
        ValueError: 当遇到已废弃的旧组名（market/motivation等）时
    """
    # 检查是否是已废弃的旧组名
    if name in _DEPRECATED_ENCODER_NAMES:
        new_names = _DEPRECATED_ENCODER_NAMES[name]
        import warnings
        warnings.warn(
            f"旧编码器名 '{name}' 已废弃。"
            f"在新10编码器结构中，它已拆分/更名为: {new_names}。"
            f"请更新调用代码使用新组名。",
            DeprecationWarning, stacklevel=2
        )
        # 不做静默映射，返回原名让调用方感知到问题
        return name

    return ENCODER_ALIAS.get(name, name)


def create_interest_tokens(df_schema):
    """
    根据POI数据生成完整的兴趣token列表

    v4.0 (2026-04-06): 修复供给侧 token 工程问题
    - poi_processor 不再给列值加前缀，此函数统一负责 "ColName=Value" 拼接
    - Cultural Attribute: 先剥离已有前缀，再按 / 拆分，严格白名单过滤
    - 通用列: 过滤纯数字脏值（如 rating 列的 "27"）
    - 不再为每个值额外添加裸列名 token（减少无意义 token）

    Args:
        df_schema: POI数据DataFrame（列值为纯值，不带 ColName= 前缀）

    Returns:
        INTEREST_TOKENS: 所有唯一的兴趣token列表
        token2idx: token到索引的映射字典
    """
    # ===== 无意义列黑名单 =====
    _DROP_KEYS = {
        "poi_id", "tid", "trajectory_id",
        "name", "Name", "poi_name", "POI Name",
        "Chinese name", "chinese name", "Chinese Name",
        "longitude", "latitude", "lon", "lat", "Lng", "Lat",
        "city", "City", "区域", "region", "Region",
        "confidence_flag",
    }

    # 8类文化标签白名单
    _CULTURE_8_LABELS = {
        "历史人文文化", "市井烟火文化", "文学艺术文化", "民族民俗文化",
        "现代都市文化", "科学技术文化", "红色教育文化", "自然生态文化",
    }

    # cognition/emotion 中文评分列：合法值应为 "很高/高/中/低/很低/缺失"
    # 这些列混入了纯数字 "27"（数据录入错误），需要过滤
    _CHINESE_RATING_COLS = {
        '观赏性', '娱乐性', '逛购性', '休闲性', '康养性', '文化教育性', '文化与教育性',
        '新鲜刺激感', '愉悦感', '舒适感', '获得感', '陶冶感',
    }

    def _is_dirty_value(val_str, col):
        """判断值是否为脏值，不应生成 token"""
        if not val_str or val_str.lower() in ('nan', 'unknown', 'none', ''):
            return True
        # 只对中文评分列过滤纯数字（如 "27"）
        # Scenic Spot Grade=27 是合法值（无等级景点），不过滤
        if col in _CHINESE_RATING_COLS:
            try:
                float(val_str)
                return True  # 中文评分列中的纯数字 → 脏值
            except ValueError:
                pass
        return False

    INTEREST_TOKENS = []

    for col in df_schema.columns:
        if col in _DROP_KEYS:
            continue

        col_l = str(col).lower()
        if col_l.endswith("_raw") or col_l.endswith("__raw"):
            continue

        unique_values = df_schema[col].dropna().unique()

        # ===== 高基数列自动跳过 =====
        if len(df_schema) > 0:
            uniq_ratio = df_schema[col].nunique(dropna=True) / max(len(df_schema), 1)
            if uniq_ratio > 0.8 and df_schema[col].nunique(dropna=True) > 50:
                print(f"  [跳过高基数列] {col}: {df_schema[col].nunique()} 个唯一值, 比例={uniq_ratio:.2f}")
                continue

        # ===== Cultural Attribute 特殊处理 =====
        if col == "Cultural Attribute":
            # 添加列名本身作为 token（用于 encoder_groups 匹配）
            if col not in INTEREST_TOKENS:
                INTEREST_TOKENS.append(col)

            all_culture_labels = set()
            for val in unique_values:
                val_str = str(val).strip()
                if not val_str or val_str.lower() in ('nan', 'unknown', 'none', ''):
                    continue

                # v4.0: 先剥离已有的 "Cultural Attribute=" 前缀（兼容旧数据）
                prefix = "Cultural Attribute="
                if val_str.startswith(prefix):
                    val_str = val_str[len(prefix):]

                # 按 "/" 拆分主/附文化
                labels = [lb.strip() for lb in val_str.split('/') if lb.strip()]
                for lb in labels:
                    # 再次剥离可能嵌套的前缀
                    if lb.startswith(prefix):
                        lb = lb[len(prefix):]
                    if lb in _CULTURE_8_LABELS:
                        all_culture_labels.add(lb)
                    else:
                        # 严格白名单：不在8类中的标签不保留，只打印警告
                        print(f"  [文化标签丢弃] '{lb}' 不在8类白名单中，已丢弃")

            # 为每个独立文化标签生成 token
            for lb in sorted(all_culture_labels):
                token = f"Cultural Attribute={lb}"
                if token not in INTEREST_TOKENS:
                    INTEREST_TOKENS.append(token)

            print(f"  [culture] 生成 {len(all_culture_labels)} 个文化标签 token")
            continue

        # ===== 通用列：生成 "列名=值" token =====
        # 先添加裸列名 token（用于 encoder_groups 匹配）
        if col not in INTEREST_TOKENS:
            INTEREST_TOKENS.append(col)

        n_dirty = 0
        for val in unique_values:
            val_str = str(val).strip()

            # v4.0: 剥离已有前缀（兼容旧格式数据）
            prefix = f"{col}="
            if val_str.startswith(prefix):
                val_str = val_str[len(prefix):]

            # 过滤脏值
            if _is_dirty_value(val_str, col):
                n_dirty += 1
                continue

            token = f"{col}={val_str}"
            if token not in INTEREST_TOKENS:
                INTEREST_TOKENS.append(token)

        if n_dirty > 0:
            print(f"  [脏值过滤] {col}: 过滤了 {n_dirty} 个脏值")

    # ===== 追加问卷 v_ tokens =====
    survey_tokens = get_survey_tokens()
    existing_tokens_set = set(INTEREST_TOKENS)
    for tok in survey_tokens:
        if tok not in existing_tokens_set:
            existing_tokens_set.add(tok)
            INTEREST_TOKENS.append(tok)

    # ===== 排序稳定性 =====
    poi_tokens = [t for t in INTEREST_TOKENS if not t.startswith('v_')]
    v_tokens = [t for t in INTEREST_TOKENS if t.startswith('v_')]
    poi_tokens_sorted = sorted(poi_tokens)
    INTEREST_TOKENS = poi_tokens_sorted + v_tokens

    token2idx = {token: idx for idx, token in enumerate(INTEREST_TOKENS)}

    print(f"生成了 {len(INTEREST_TOKENS)} 个兴趣token")
    print(f"示例token (前10): {INTEREST_TOKENS[:10]}")

    return INTEREST_TOKENS, token2idx


def group_features_by_encoder(token2idx, INTEREST_TOKENS):
    """
    基于新10编码器结构的特征分组

    v3.0 (2026-03-28): 旧8组 -> 新10组
    - market 拆为 cognition + emotion
    - motivation 拆为 motive + preference
    - social_value 改名为 personal_value
    - culture 关键词更新为8类文化主题

    Args:
        token2idx: token到索引的映射
        INTEREST_TOKENS: 所有兴趣token列表

    Returns:
        encoder_groups: 编码器分组 {encoder_name: [token_indices]}
    """
    # 10编码器映射 (景点侧5组 + 问卷侧5组)
    encoder_mapping = {
        # ===== 景点侧 5 组 =====
        "geo": [
            "longitude", "latitude", "Transportation Accessibility",
            "Distance from City Center", "起点", "终点", "经度", "纬度", "交通通达度",
            "lon", "lat", "transport", "distance"
        ],
        "culture": [
            # 新8类文化主题标签
            "Cultural Attribute", "文化属性",
            "历史人文文化", "市井烟火文化", "文学艺术文化", "民族民俗文化",
            "现代都市文化", "科学技术文化", "红色教育文化", "自然生态文化",
            # 兼容旧标签（可能出现在旧数据或token中）
            "自然生态", "历史人文", "红色教育",
            "科学技术", "文学艺术", "民族民俗", "市井烟火", "现代城市",
            "Art and Craft Culture", "Religious and Philosophical Culture",
            "Red and Revolutionary Culture", "Historical Capital Culture",
            "Leisure and Entertainment Culture", "Urban Life Culture",
            "Theme Park Culture", "Natural and Garden Culture",
            "Modern Science and Technology Culture"
        ],
        "industry": [
            "Scenic Spot Grade", "Ticket Price", "grade", "ticket", "门票价格",
            "景区等级", "旅游资源类型", "资源类型", "Type of Tourism Resource",
            "rating", "评分", "人气", "popularity", "score"
        ],
        "cognition": [
            # 认知意向 (6维): 对景点功能属性的理性认知
            "Leisure Value", "Shopping Value", "Entertainment Value",
            "Health & Wellness Value", "Cultural & Educational Value",
            "Scenic Value",
            "观赏性", "娱乐性", "逛购性", "休闲性", "康养性", "文化教育性",
            "文化与教育性",
        ],
        "emotion": [
            # 情感感知 (5维): 游客的主观情感体验
            "Novelty & Excitement", "新鲜刺激感",
            "Pleasure", "Comfort", "Sense of Gain",
            "Cultivation (Refinement) Effect",
            "舒适感", "愉悦感", "获得感", "陶冶感"
        ],

        # ===== 问卷侧 5 组 (先占位, 暂不放任何 POI 关键词) =====
        "demographic": [],
        "personal_value": [],
        "behavior": [],
        "motive": [],
        "preference": []
    }

    encoder_groups = {k: [] for k in ENCODER_ORDER}

    # 将特征映射到token索引
    for token, idx in token2idx.items():
        token_lower = str(token).lower()
        assigned = False

        # ====== 问卷侧: 基于token前缀硬分配（最稳定、不会误分）======
        if token_lower.startswith("v_dem_"):
            encoder_groups["demographic"].append(idx)
            assigned = True
            continue
        if token_lower.startswith("v_beh_"):
            encoder_groups["behavior"].append(idx)
            assigned = True
            continue
        if token_lower.startswith("v_sva_"):
            encoder_groups["personal_value"].append(idx)
            assigned = True
            continue
        if token_lower.startswith("v_mot_"):
            encoder_groups["motive"].append(idx)
            assigned = True
            continue
        if token_lower.startswith("v_pref_"):
            encoder_groups["preference"].append(idx)
            assigned = True
            continue

        # ====== POI侧: 特征匹配逻辑 ======
        for group, features in encoder_mapping.items():
            for feature in features:
                feature_lower = feature.lower()
                # 精确匹配特征名
                if (feature_lower in token_lower or
                    token_lower.replace('=', '_') == feature_lower.replace(' ', '_') or
                    any(word in token_lower for word in feature_lower.split())):

                    if idx not in encoder_groups[group]:
                        encoder_groups[group].append(idx)
                    assigned = True
                    break
            if assigned:
                break

        # 如果仍未分配，根据内容判断 (兜底逻辑)
        if not assigned:
            if any(word in token_lower for word in ['lon', 'lat', 'transport', 'distance', 'geo']):
                encoder_groups['geo'].append(idx)
            elif any(word in token_lower for word in ['culture', '历史', '红色', '艺术', '宗教', '文化']):
                encoder_groups['culture'].append(idx)
            elif any(word in token_lower for word in ['grade', 'ticket', 'price', 'rating', 'score', 'popular', '等级', '门票']):
                encoder_groups['industry'].append(idx)
            elif any(word in token_lower for word in ['leisure', 'shopping', 'entertainment', 'health', 'educational', 'scenic', '观赏', '娱乐', '休闲', '康养', '文化教育']):
                encoder_groups['cognition'].append(idx)
            elif any(word in token_lower for word in ['pleasure', 'comfort', 'gain', 'cultivation', 'novelty', '愉悦', '舒适', '获得', '陶冶', '刺激']):
                encoder_groups['emotion'].append(idx)
            else:
                # 默认分配到 cognition (认知意向大类, 避免污染其他组)
                encoder_groups['cognition'].append(idx)

    print("特征分组完成:")
    # ===== 空组告警 =====
    empty_groups = []
    for group_name, indices in encoder_groups.items():
        if len(indices) == 0:
            empty_groups.append(group_name)
        print(f"  {group_name}: {len(indices)}个特征")
        if len(indices) > 0:
            sample_tokens = [INTEREST_TOKENS[idx] for idx in indices[:3]]
            print(f"    示例: {sample_tokens}")

    # ===== 空组告警输出 =====
    if empty_groups:
        print(f"\n[WARN]  警告: {len(empty_groups)}个编码器为空组!")
        print(f"  空组编码器: {empty_groups}")
        print("  建议检查encoder_mapping中的特征关键词是否匹配POI数据列名")

    return encoder_groups


def make_encoder_labels(encoder_groups, INTEREST_TOKENS):
    """
    为注意力机制生成编码器标签

    Args:
        encoder_groups: 编码器分组
        INTEREST_TOKENS: 所有兴趣token列表

    Returns:
        encoder_labels: 标签列表
    """
    encoder_labels = []

    for encoder_name in ENCODER_ORDER:
        if encoder_groups.get(encoder_name) and encoder_groups[encoder_name]:
            for idx in encoder_groups[encoder_name]:
                if idx < len(INTEREST_TOKENS):
                    token = INTEREST_TOKENS[idx]
                    # 简化token名称用于显示
                    short_name = token.split('=')[-1][:15] if '=' in token else token[:15]
                    label = f"{ENCODER_PREFIX[encoder_name]}_{short_name}"
                    encoder_labels.append(label)

    return encoder_labels


def encode_poi_features(poi_list, token2idx, INTEREST_TOKENS):
    """
    完整的POI特征编码器 (10编码器版本)

    基于10个编码器分组的完整特征编码:
    - geo: 空间区位特征 (经纬度、交通通达度、距离等)
    - culture: 文化主题特征 (8类文化主题 multi-hot)
    - industry: 产业经营特征 (景区等级、门票价格、评分等)
    - cognition: 认知意向特征 (休闲/逛购/娱乐/康养/文教/观赏)
    - emotion: 情感感知特征 (刺激/愉悦/舒适/获得/陶冶)
    - demographic: 问卷-人口属性 (占位)
    - personal_value: 问卷-个人价值观 (占位)
    - behavior: 问卷-出游行为 (占位)
    - motive: 问卷-出游动机 (占位)
    - preference: 问卷-线路偏好 (占位)

    Args:
        poi_list: POI对象列表
        token2idx: token到索引的映射字典
        INTEREST_TOKENS: 所有兴趣token列表

    Returns:
        poi_features: 编码后的POI特征字典 {poi_id: encoded_features}
    """
    import numpy as np

    poi_features = {}

    # 类别字段的数值映射 (稳定映射,不改变维度)
    TRANSPORTATION_MAP = {
        '便利': 3.0, '一般': 2.0, '不便': 1.0,
        'convenient': 3.0, 'moderate': 2.0, 'inconvenient': 1.0,
        'unknown': 0.0
    }

    CULTURAL_ATTR_MAP = {
        '历史人文文化': 1.0, '市井烟火文化': 2.0, '文学艺术文化': 3.0,
        '民族民俗文化': 4.0, '现代都市文化': 5.0, '科学技术文化': 6.0,
        '红色教育文化': 7.0, '自然生态文化': 8.0,
        # 兼容旧标签
        '历史人文': 1.0, '市井烟火': 2.0, '文学艺术': 3.0,
        '民族民俗': 4.0, '现代城市': 5.0, '科学技术': 6.0,
        '红色教育': 7.0, '自然生态': 8.0,
        'Historical Capital Culture': 1.0,
        'Natural and Garden Culture': 8.0,
        'Red and Revolutionary Culture': 7.0,
        'Modern Science and Technology Culture': 6.0,
        'Art and Craft Culture': 3.0,
        'Religious and Philosophical Culture': 4.0,
        'Urban Life Culture': 2.0,
        'Leisure and Entertainment Culture': 5.0,
        'Theme Park Culture': 5.0,
        'unknown': 0.0
    }

    # 10编码器映射 (与 group_features_by_encoder 保持一致)
    encoder_feature_mapping = {
        # ===== 景点侧 5 组 =====
        "geo": [
            "longitude", "latitude", "transportation", "distance_from_center",
            "Transportation Accessibility", "Distance from City Center",
            "lon", "lat", "transport", "distance"
        ],
        "culture": [
            "cultural_attribute", "Cultural Attribute", "cultural_attribute_numeric",
            "文化属性",
            "历史人文文化", "市井烟火文化", "文学艺术文化", "民族民俗文化",
            "现代都市文化", "科学技术文化", "红色教育文化", "自然生态文化",
            # 兼容旧标签
            "自然生态", "历史人文", "红色教育",
            "科学技术", "文学艺术", "民族民俗", "市井烟火", "现代城市"
        ],
        "industry": [
            "grade", "Scenic Spot Grade", "ticket_price", "Ticket Price",
            "门票价格", "景区等级", "旅游资源类型", "资源类型",
            "rating", "评分", "人气", "popularity"
        ],
        "cognition": [
            # 认知意向 (6维): 对景点功能属性的理性认知
            "leisure_value", "Leisure Value",
            "shopping_value", "Shopping Value",
            "entertainment_value", "Entertainment Value",
            "health_value", "Health & Wellness Value",
            "cultural_edu_value", "Cultural & Educational Value",
            "scenic_value", "Scenic Value",
        ],
        "emotion": [
            # 情感感知 (5维): 游客的主观情感体验
            "novelty_value", "Novelty & Excitement",
            "pleasure", "Pleasure",
            "comfort", "Comfort",
            "sense_of_gain", "Sense of Gain",
            "cultivation_effect", "Cultivation (Refinement) Effect"
        ],

        # ===== 问卷侧 5 组 (占位, 暂无特征字段) =====
        "demographic": [],
        "personal_value": [],
        "behavior": [],
        "motive": [],
        "preference": []
    }

    print("开始完整POI特征编码...")

    for i, poi in enumerate(poi_list):
        # 初始化POI特征字典
        features = {
            'poi_id': poi.id,
            'index': i,
            'name': getattr(poi, 'name', f'POI_{poi.id}'),
            'city': getattr(poi, 'city', 'Unknown')
        }

        # === 景点侧特征提取 ===

        # geo: 地理空间特征
        features['latitude'] = float(getattr(poi, 'lat', getattr(poi, 'latitude', 0.0)))
        features['longitude'] = float(getattr(poi, 'lon', getattr(poi, 'longitude', 0.0)))

        # 交通通达度 - 类别转数值
        transportation_raw = getattr(poi, 'transportation',
                                    getattr(poi, 'Transportation Accessibility', 'unknown'))
        features['transportation'] = transportation_raw  # 保留原始文本
        features['transportation_numeric'] = TRANSPORTATION_MAP.get(
            str(transportation_raw).lower(),
            TRANSPORTATION_MAP.get(str(transportation_raw), 0.0)
        )

        # 距离市中心 - 从attrs或对象中提取
        distance = getattr(poi, 'distance',
                          getattr(poi, 'Distance from City Center',
                                getattr(poi, 'distance_from_center', 0.0)))
        if hasattr(poi, 'attrs') and 'Distance from City Center' in poi.attrs:
            distance = poi.attrs['Distance from City Center']
        features['distance_from_center'] = float(distance) if distance else 0.0

        # culture: 文化主题特征 (8类文化标签)
        cultural_attr_raw = getattr(poi, 'cultural_attribute',
                                   getattr(poi, 'Cultural Attribute', 'unknown'))
        features['cultural_attribute'] = cultural_attr_raw  # 保留原始文本
        features['cultural_attribute_numeric'] = CULTURAL_ATTR_MAP.get(
            str(cultural_attr_raw),
            CULTURAL_ATTR_MAP.get(str(cultural_attr_raw).lower(), 0.0)
        )

        # industry: 产业经营特征 (等级+票价+评分)
        features['grade'] = getattr(poi, 'grade',
                                  getattr(poi, 'Scenic Spot Grade', 'unknown'))
        features['ticket_price'] = float(getattr(poi, 'ticket_price',
                                                getattr(poi, 'Ticket Price', 0)))
        features['rating'] = float(getattr(poi, 'rating', 0))

        # cognition: 认知意向 (6维) - 对景点功能属性的理性认知
        features['leisure_value'] = float(getattr(poi, 'leisure_value',
                                                 getattr(poi, 'Leisure Value', 0)))
        features['shopping_value'] = float(getattr(poi, 'shopping_value',
                                                  getattr(poi, 'Shopping Value', 0)))
        features['entertainment_value'] = float(getattr(poi, 'entertainment_value',
                                                       getattr(poi, 'Entertainment Value', 0)))
        features['health_value'] = float(getattr(poi, 'health_value',
                                                getattr(poi, 'Health & Wellness Value', 0)))
        features['cultural_edu_value'] = float(getattr(poi, 'cultural_edu_value',
                                                      getattr(poi, 'Cultural & Educational Value', 0)))
        features['scenic_value'] = float(getattr(poi, 'scenic_value',
                                                getattr(poi, 'Scenic Value', 0)))
        # emotion: 情感感知 (5维) - 游客的主观情感体验
        features['novelty_value'] = float(getattr(poi, 'novelty_value',
                                                 getattr(poi, 'Novelty & Excitement', 0)))
        features['pleasure'] = float(getattr(poi, 'pleasure',
                                           getattr(poi, 'Pleasure', 0)))
        features['comfort'] = float(getattr(poi, 'comfort',
                                          getattr(poi, 'Comfort', 0)))
        features['sense_of_gain'] = float(getattr(poi, 'sense_of_gain',
                                                 getattr(poi, 'Sense of Gain', 0)))
        features['cultivation_effect'] = float(getattr(poi, 'cultivation_effect',
                                                      getattr(poi, 'Cultivation (Refinement) Effect', 0)))

        # === 添加所有POI原始属性 ===
        if hasattr(poi, 'attrs') and poi.attrs:
            for attr_key, attr_value in poi.attrs.items():
                if attr_key not in features:  # 避免覆盖已处理的特征
                    features[attr_key] = attr_value

        # === 计算兴趣token编码 ===
        # 根据POI属性生成对应的token索引列表
        interest_tokens = []

        for feature_key, feature_value in features.items():
            # 为每个属性创建token
            if feature_value is not None and str(feature_value).strip():
                token_key = f"{feature_key}={feature_value}"
                if token_key in token2idx:
                    interest_tokens.append(token2idx[token_key])

                # 也尝试只用属性名作为token
                if feature_key in token2idx:
                    interest_tokens.append(token2idx[feature_key])

        features['interest_tokens'] = list(set(interest_tokens))  # 去重

        # === 按编码器分组特征 ===
        features['encoder_features'] = {}
        for encoder_name, encoder_features_list in encoder_feature_mapping.items():
            encoder_values = []
            for feat_name in encoder_features_list:
                if feat_name in features:
                    try:
                        val = float(features[feat_name]) if isinstance(features[feat_name], (int, float)) else 0.0
                        encoder_values.append(val)
                    except:
                        # 尝试使用对应的numeric版本
                        numeric_feat = feat_name + '_numeric'
                        if numeric_feat in features:
                            encoder_values.append(float(features[numeric_feat]))
                        else:
                            encoder_values.append(0.0)

            # 确保每个编码器至少有一个特征值
            if not encoder_values:
                encoder_values = [0.0]

            features['encoder_features'][encoder_name] = np.array(encoder_values, dtype=np.float32)

        poi_features[poi.id] = features

    print(f"完整POI特征编码完成，共处理 {len(poi_features)} 个POI")
    print("编码器特征统计:")

    # 统计每个编码器的特征数量
    for encoder_name in encoder_feature_mapping.keys():
        feature_counts = [len(features['encoder_features'][encoder_name])
                         for features in poi_features.values()]
        if feature_counts:
            avg_count = np.mean(feature_counts)
            print(f"  {encoder_name}: 平均 {avg_count:.1f} 个特征")

    return poi_features


# =====================================================================
# 用户特征编码统一入口 (v2.1 新增)
# =====================================================================

def encode_user_profile(
    profile_dict: Dict[str, Any],
    fields: Optional[List[str]] = None,
    normalize_ordinal: bool = True
) -> np.ndarray:
    """
    统一用户特征编码入口（默认使用v2编码器）

    Args:
        profile_dict: 用户profile字典
        fields: 要编码的字段列表（None=所有字段）
        normalize_ordinal: 是否归一化有序变量到[0,1]

    Returns:
        编码后的特征向量

    Example:
        >>> profile = {"A1_gender": "male", "A2_age": "26_34", ...}
        >>> vec = encode_user_profile(profile)
    """
    if _USER_ENCODER_V2_AVAILABLE:
        encoder = create_survey_encoder(normalize_ordinal=normalize_ordinal)
        return encoder.encode_profile(profile_dict, fields=fields)
    else:
        # 降级: 使用旧的survey_v_encoder (不推荐，会有ordinal误编码问题)
        import warnings
        warnings.warn("Using legacy encoder, ordinal/nominal not properly distinguished")
        from src.utils.survey_v_encoder import build_survey_interest_vector, get_survey_tokens
        # 构造token2idx
        tokens = get_survey_tokens()
        token2idx = {t: i for i, t in enumerate(tokens)}
        return build_survey_interest_vector(profile_dict, token2idx, len(tokens))


def encode_user_dataframe(
    df: pd.DataFrame,
    fields: Optional[List[str]] = None,
    normalize_ordinal: bool = True
) -> Tuple[np.ndarray, List[str]]:
    """
    批量编码用户DataFrame（默认使用v2编码器）

    Args:
        df: 用户DataFrame
        fields: 要编码的字段列表（None=所有字段）
        normalize_ordinal: 是否归一化有序变量到[0,1]

    Returns:
        (特征矩阵, 特征名称列表)

    Example:
        >>> df = pd.read_csv("survey_clean.csv")
        >>> X, feature_names = encode_user_dataframe(df)
    """
    if _USER_ENCODER_V2_AVAILABLE:
        encoder = create_survey_encoder(normalize_ordinal=normalize_ordinal)
        return encoder.encode_dataframe(df, fields=fields)
    else:
        # 降级: 逐行编码
        import warnings
        warnings.warn("Using legacy encoder, performance may be slow")
        from src.utils.survey_v_encoder import build_survey_interest_vector, get_survey_tokens
        tokens = get_survey_tokens()
        token2idx = {t: i for i, t in enumerate(tokens)}

        encoded_rows = []
        for _, row in df.iterrows():
            profile = row.to_dict()
            vec = build_survey_interest_vector(profile, token2idx, len(tokens))
            encoded_rows.append(vec)

        feature_matrix = np.vstack(encoded_rows)
        feature_names = tokens if fields is None else [f"v_{f}" for f in fields]

        return feature_matrix, feature_names
