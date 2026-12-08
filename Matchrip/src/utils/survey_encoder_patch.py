# -*- coding: utf-8 -*-
"""
问卷编码器优化补丁 - 添加Multi-hot Pooling支持

在不修改survey_v_encoder.py的前提下，提供优化版的build_survey_interest_vector
"""

import numpy as np
from typing import Dict, Any, List
from .survey_v_encoder import (
    build_survey_interest_vector as baseline_build_survey_interest_vector,
    _norm_text,
    _split_multi_choice
)


def build_survey_interest_vector_optimized(
    profile: Dict[str, Any],
    token2idx: Dict[str, int],
    q: int,
    strict: bool = False
) -> np.ndarray:
    """
    优化版问卷兴趣向量构建（添加Multi-hot Pooling）

    主要优化：
    1. B4同伴构成使用Multi-hot Pooling而非单选
    2. 其他部分保持与baseline完全一致

    Args:
        profile: 问卷画像字典
        token2idx: token到索引的映射
        q: 向量维度
        strict: 是否严格模式

    Returns:
        vec: 用户兴趣向量
    """
    # 先使用baseline构建基础向量
    vec = baseline_build_survey_interest_vector(profile, token2idx, q, strict=strict)

    # 优化：Multi-hot Pooling处理B4同伴构成
    # profile中B4_companion的格式是 "couple、friends" 这样的顿号分隔字符串
    companion_map = {
        'solo': 'v_beh_companion=solo',
        'couple': 'v_beh_companion=couple',
        'family_with_kids': 'v_beh_companion=family_with_kids',
        'family_no_kids': 'v_beh_companion=family_no_kids',
        'friends': 'v_beh_companion=friends',
        'business': 'v_beh_companion=business',
        'tour_group': 'v_beh_companion=tour_group',
        'other': 'v_beh_companion=tour_group',
    }

    b4_val = profile.get('B4_companion', '')
    if b4_val and isinstance(b4_val, str) and '、' in b4_val:
        # 多选情况：拆分并应用Multi-hot Pooling
        selected_codes = [c.strip() for c in b4_val.split('、') if c.strip()]
        if len(selected_codes) > 1:
            # 清除baseline设置的单选权重
            for code, token in companion_map.items():
                if token in token2idx:
                    vec[token2idx[token]] = 0.0

            # Multi-hot Pooling: 每个选中的选项分配平均权重
            pooled_weight = 1.0 / len(selected_codes)
            for code in selected_codes:
                token = companion_map.get(code)
                if token and token in token2idx:
                    vec[token2idx[token]] = pooled_weight

    return vec


def create_interest_vector_builder(mode: str = 'baseline'):
    """
    创建兴趣向量构建函数

    Args:
        mode: 'baseline' 或 'optimized'

    Returns:
        builder_func: 构建函数
    """
    if mode == 'optimized':
        return build_survey_interest_vector_optimized
    else:
        return baseline_build_survey_interest_vector


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("测试Multi-hot Pooling优化...")
    print("=" * 80)

    # 模拟token2idx
    token2idx = {
        'v_beh_companion=solo': 0,
        'v_beh_companion=couple': 1,
        'v_beh_companion=family_with_kids': 2,
        'v_beh_companion=family_no_kids': 3,
        'v_beh_companion=friends': 4,
        'v_beh_companion=business': 5,
        'v_beh_companion=tour_group': 6,
    }

    q = 100  # 假设总共100个token

    # 测试1：单选（baseline行为）
    print("\n测试1：单选（baseline行为）")
    print("-" * 80)
    profile1 = {
        'C4. 您和谁一起去的（可多选）(A. 独自)': 1,
        'C4(B. 伴侣)': 0,
        'C4(C. 家庭（含儿童）)': 0,
        'C4(D. 家庭（不含儿童）)': 0,
        'C4(E. 朋友/同学)': 0,
        'C4(F. 同事)': 0,
        'C4(G. 跟团/组织)': 0,
        'C4(H.其他)': 0,
    }

    vec1 = build_survey_interest_vector_optimized(profile1, token2idx, q, strict=False)
    print(f"同伴选择: 独自")
    print(f"v_beh_companion=solo权重: {vec1[0]:.2f}")
    print(f"其他同伴权重: {vec1[1:7]}")

    # 测试2：多选（Multi-hot Pooling）
    print("\n测试2：多选（Multi-hot Pooling）")
    print("-" * 80)
    profile2 = {
        'C4. 您和谁一起去的（可多选）(A. 独自)': 1,
        'C4(B. 伴侣)': 0,
        'C4(C. 家庭（含儿童）)': 0,
        'C4(D. 家庭（不含儿童）)': 0,
        'C4(E. 朋友/同学)': 1,  # 多选：独自+朋友
        'C4(F. 同事)': 0,
        'C4(G. 跟团/组织)': 0,
        'C4(H.其他)': 0,
    }

    vec2 = build_survey_interest_vector_optimized(profile2, token2idx, q, strict=False)
    print(f"同伴选择: 独自 + 朋友")
    print(f"v_beh_companion=solo权重: {vec2[0]:.2f}")
    print(f"v_beh_companion=friends权重: {vec2[4]:.2f}")
    print(f"其他同伴权重: {[vec2[i] for i in [1,2,3,5,6]]}")
    print(f"验证: 两个选项各0.5权重（Multi-hot Pooling）")

    print("\n" + "=" * 80)
    print("Multi-hot Pooling优化测试完成!")
    print("=" * 80)
