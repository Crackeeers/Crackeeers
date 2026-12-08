# -*- coding: utf-8 -*-
"""
值解析工具模块

用于统一解析binned token和处理缺失值
避免将缺失值当作0处理，污染计算结果

v1.0 (2026-01-26):
- parse_binned_1to5(): 解析分箱token为1-5分值
- 支持多种格式：数值、binned字符串、嵌套格式
- 缺失/unknown统一返回np.nan
"""
import numpy as np
from typing import Any, Optional

# 分箱标签到数值的映射（1-5分制）
# 支持中英文两种格式
_BIN_MAP = {
    # 英文标签（分箱格式）
    "very_low": 1.0,
    "low": 2.0,
    "relatively_low": 2.0,
    "relatively low": 2.0,
    "mid": 3.0,
    "medium": 3.0,
    "high": 4.0,
    "relatively_high": 4.0,
    "relatively high": 4.0,
    "very_high": 5.0,
    # 中文分箱标签
    "很低": 1.0,
    "较低": 2.0,
    "中等": 3.0,
    "较高": 4.0,
    "很高": 5.0,
    # 其他可能的中文变体
    "非常低": 1.0,
    "偏低": 2.0,
    "一般": 3.0,
    "偏高": 4.0,
    "非常高": 5.0,
    # ========== 情感极性标签（POI数据实际使用的格式）==========
    # 中文情感标签 - 5级量表
    "很消极": 1.0,      # 很消极 -> 1分
    "消极": 2.0,        # 消极 -> 2分
    "中性": 3.0,        # 中性 -> 3分
    "积极": 4.0,        # 积极 -> 4分
    "很积极": 5.0,      # 很积极 -> 5分
    # 英文情感标签
    "very negative": 1.0,
    "negative": 2.0,
    "neutral": 3.0,
    "positive": 4.0,
    "very positive": 5.0,
}


def parse_binned_1to5(v: Any) -> float:
    """
    把binned token解析为1-5分值

    支持格式：
    - None/NaN -> np.nan
    - 0 -> np.nan (0不是有效的情感分值)
    - "unknown" -> np.nan
    - "Pleasure=mid" -> 3.0
    - "Pleasure=Pleasure=mid" -> 3.0 (嵌套格式)
    - "very_low"/"low"/"mid"/"high"/"very_high" -> 1/2/3/4/5
    - 数值字符串 "3.5" -> 3.5
    - 数值 3.5 -> 3.5

    Args:
        v: 输入值（可以是任意类型）

    Returns:
        float: 1-5的分值，或np.nan表示缺失/无效
    """
    # 处理None
    if v is None:
        return np.nan

    # 处理数值类型
    if isinstance(v, (int, float)):
        if isinstance(v, float) and np.isnan(v):
            return np.nan
        # 0不是有效的情感分值（量表通常是1-5）
        if v == 0:
            return np.nan
        return float(v)

    # 处理字符串
    s = str(v).strip().lower()

    # 空字符串或明确的缺失标记
    if s in {"", "nan", "none", "null", "na", "n/a"}:
        return np.nan

    # unknown标记
    if "unknown" in s:
        return np.nan

    # 尝试匹配分箱标签
    # 处理嵌套格式如 "Pleasure=Pleasure=mid" 或 "Pleasure=mid"
    # 重要：按标签长度降序排列，优先匹配更长的标签
    # 例如："很积极"应该匹配"很积极"(5.0)而不是"积极"(4.0)
    sorted_labels = sorted(_BIN_MAP.keys(), key=len, reverse=True)
    for bin_label in sorted_labels:
        if bin_label in s:
            return _BIN_MAP[bin_label]

    # 尝试直接转换为数值
    try:
        x = float(s)
        # 0不是有效分值
        if x == 0:
            return np.nan
        return x
    except (ValueError, TypeError):
        pass

    # 无法解析，返回nan
    return np.nan


def parse_binned_safe(v: Any, default: float = np.nan) -> float:
    """
    安全解析binned值，失败时返回默认值

    Args:
        v: 输入值
        default: 解析失败时的默认值

    Returns:
        解析后的数值或默认值
    """
    result = parse_binned_1to5(v)
    if np.isnan(result):
        return default
    return result


def is_valid_emotion_value(v: Any) -> bool:
    """
    检查是否为有效的情感维度值

    Args:
        v: 输入值

    Returns:
        True如果是有效值，False如果是缺失/无效
    """
    result = parse_binned_1to5(v)
    return np.isfinite(result)


def get_poi_emotion_vector(poi, emotion_dims: list = None) -> np.ndarray:
    """
    获取POI的market编码器全维度向量（认知意向6维 + 情感意向5维 = 11维）

    Args:
        poi: POI对象
        emotion_dims: 维度列表，默认为标准11维度

    Returns:
        np.ndarray: 11维向量，缺失值为np.nan
    """
    if emotion_dims is None:
        emotion_dims = [
            # 认知意向 (6维)
            ("Leisure Value", "leisure_value"),
            ("Shopping Value", "shopping_value"),
            ("Entertainment Value", "entertainment_value"),
            ("Health & Wellness Value", "health_value"),
            ("Cultural & Educational Value", "cultural_edu_value"),
            ("Scenic Value", "scenic_value"),
            # 情感意向 (5维)
            ("Novelty & Excitement", "novelty_value"),
            ("Pleasure", "pleasure"),
            ("Comfort", "comfort"),
            ("Sense of Gain", "sense_of_gain"),
            ("Cultivation (Refinement) Effect", "cultivation_effect"),
        ]

    vec = []
    for col_name, attr_name in emotion_dims:
        # 尝试多种属性名
        v = getattr(poi, attr_name, None)
        if v is None:
            v = getattr(poi, col_name, None)
        if v is None:
            # 尝试从attrs字典获取
            attrs = getattr(poi, 'attrs', {}) or {}
            v = attrs.get(col_name) or attrs.get(attr_name)

        vec.append(parse_binned_1to5(v))

    return np.array(vec, dtype=float)


def masked_mean(values: np.ndarray) -> float:
    """
    计算忽略NaN的均值

    Args:
        values: 数值数组（可能包含NaN）

    Returns:
        均值，如果全是NaN则返回NaN
    """
    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        return np.nan
    return float(np.mean(valid))


def masked_euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    计算两个向量的欧氏距离，只使用两者都有效的维度

    Args:
        vec1, vec2: 两个向量（可能包含NaN）

    Returns:
        欧氏距离，如果没有共同有效维度则返回NaN
    """
    # 找到两者都有效的维度
    valid_mask = np.isfinite(vec1) & np.isfinite(vec2)

    if not np.any(valid_mask):
        return np.nan

    diff = vec1[valid_mask] - vec2[valid_mask]
    return float(np.sqrt(np.sum(diff ** 2)))


# =====================================================================
# 测试代码
# =====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("value_parser 测试")
    print("=" * 60)

    # 测试各种输入格式
    test_cases = [
        None,
        np.nan,
        0,
        0.0,
        3.5,
        "3.5",
        "mid",
        "very_low",
        "high",
        "Pleasure=mid",
        "Pleasure=Pleasure=mid",
        "Comfort=unknown",
        "unknown",
        "",
        "invalid_string",
    ]

    print("\nparse_binned_1to5 测试:")
    for v in test_cases:
        result = parse_binned_1to5(v)
        valid = "有效" if np.isfinite(result) else "无效"
        print(f"  {repr(v):30s} -> {result:5} ({valid})")

    print("\n" + "=" * 60)
    print("测试完成")
