# -*- coding: utf-8 -*-
"""
用户画像服务：构建合成用户 + 兴趣向量 + 用户类型预测
"""
import numpy as np
import sys
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.models import User
from config.encoder_config import get_encoder_mode
from src.utils.survey_encoder_patch import create_interest_vector_builder


def build_profile_from_ui(ui_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    将前端/tool 传来的简化输入转换为标准 profile dict
    （与 survey_v_encoder 兼容的 key 格式）

    ui_input 示例:
    {
        'gender': '男',
        'age': '26-34',
        'companion': '朋友',
        'duration': '2天1夜',
        'mot_relax': 4,
        'mot_novelty': 3,
        'mot_culture': 5,
        'mot_bonding': 2,
        'mot_photo': 3,
        'mot_nature': 4,
        'pref_culture': 5,
        'pref_scenery': 4,
        'pref_food': 3,
        'pref_transport': 3,
        'pref_cost': 4,
        'pref_not_crowded': 2,
    }
    """
    # 性别映射
    gender_map = {
        '男': 'male', '女': 'female', 'male': 'male', 'female': 'female',
    }
    # 年龄映射
    age_map = {
        '≤25': 'le25', '25岁以下': 'le25', 'le25': 'le25',
        '26-34': '26_34', '26_34': '26_34',
        '35-44': '35_44', '35_44': '35_44',
        '45-54': '45_54', '45_54': '45_54',
        '≥55': 'ge55', '55岁以上': 'ge55', 'ge55': 'ge55',
    }
    # 同伴映射
    companion_map = {
        '独自': 'solo', '一个人': 'solo', 'solo': 'solo',
        '伴侣': 'couple', 'couple': 'couple',
        '家庭(含儿童)': 'family_with_kids', '亲子': 'family_with_kids',
        '家庭(不含儿童)': 'family_no_kids',
        '朋友': 'friends', '同学': 'friends', 'friends': 'friends',
        '同事': 'colleagues', 'colleagues': 'colleagues',
    }
    # 时长映射
    duration_map = {
        '半天-1天': 'half_day_1d', '1天': 'half_day_1d', 'half_day_1d': 'half_day_1d',
        '2天1夜': '2d1n', '2d1n': '2d1n',
        '3天2夜': '3d2n', '3d2n': '3d2n',
        '4天+': 'ge4d', '4天以上': 'ge4d', 'ge4d': 'ge4d',
    }

    profile = {}

    # 人口属性
    g = ui_input.get('gender', '')
    profile['A1_gender'] = gender_map.get(str(g), 'male')

    a = ui_input.get('age', '')
    profile['A2_age'] = age_map.get(str(a), '26_34')

    # 行为
    d = ui_input.get('duration', '')
    profile['B3_duration'] = duration_map.get(str(d), '2d1n')

    c = ui_input.get('companion', '')
    profile['B4_companion'] = companion_map.get(str(c), 'solo')

    # 动机 (D1) — Likert 1-5
    profile['D1_relax'] = int(ui_input.get('mot_relax', 3))
    profile['D1_novelty'] = int(ui_input.get('mot_novelty', 3))
    profile['D1_culture_learning'] = int(ui_input.get('mot_culture', 3))
    profile['D1_bonding'] = int(ui_input.get('mot_bonding', 3))
    profile['D1_photo_share'] = int(ui_input.get('mot_photo', 3))
    profile['D1_nature'] = int(ui_input.get('mot_nature', 3))

    # 偏好 (D2) — Likert 1-5
    profile['D2_culture_sights'] = int(ui_input.get('pref_culture', 3))
    profile['D2_nature_scenery'] = int(ui_input.get('pref_scenery', 3))
    profile['D2_food_local'] = int(ui_input.get('pref_food', 3))
    profile['D2_transport_convenient'] = int(ui_input.get('pref_transport', 3))
    profile['D2_cost_effective'] = int(ui_input.get('pref_cost', 3))
    profile['D2_not_crowded'] = int(ui_input.get('pref_not_crowded', 3))

    # 社会价值观默认中等（demo 简化）
    for sv in ['respect', 'warm_relation', 'enjoyment', 'security',
               'belonging', 'achievement', 'excitement', 'autonomy',
               'convenience', 'privacy']:
        profile[f'C1_{sv}'] = int(ui_input.get(f'sva_{sv}', 3))

    return profile


def build_synthetic_user(store, profile: Dict[str, Any]) -> tuple:
    """
    根据 profile dict 构建合成用户 + 兴趣向量

    Returns:
        (user, interest_vec)
    """
    user = User("demo_user")
    user.profile = profile
    user.user_type = predict_user_type_simple(store, profile)

    builder = create_interest_vector_builder(get_encoder_mode())
    vec = builder(profile, store.token2idx, store.q, strict=False)
    s = float(vec.sum())
    if s > 0:
        vec = vec / s
    else:
        vec = np.ones(store.q, dtype=np.float32) / store.q

    return user, vec


def predict_user_type_simple(store, profile: Dict[str, Any]) -> int:
    """
    简化版用户类型预测：基于动机+偏好与已有用户类型中心的余弦相似度
    """
    dims = store.persona_dimensions
    user_vec = np.array([float(profile.get(dim, 3)) for dim in dims])
    norm = np.linalg.norm(user_vec)
    if norm:
        user_vec /= norm

    best_type, best_score = 0, -1.0
    for user_type in store.user_types_list:
        group = store.persona_groups.get(user_type)
        if group is None:
            continue
        center = np.asarray(group['center'], dtype=float)
        norm = np.linalg.norm(center)
        similarity = float(np.dot(user_vec, center / norm)) if norm else 0.0
        if similarity > best_score:
            best_type, best_score = user_type, similarity
    return best_type
