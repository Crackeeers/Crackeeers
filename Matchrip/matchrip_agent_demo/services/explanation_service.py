# -*- coding: utf-8 -*-
"""
推荐解释服务：整合用户画像、路线特征、供需匹配生成解释文本
"""
import numpy as np
from typing import Dict, Any, List, Optional
from .matching_service import get_top_route_types, get_matching_score


# 路线类型语义标签（基于聚类中心特征人工标注）
ROUTE_TYPE_LABELS = {
    0: "自然生态休闲线",
    1: "历史文化深度线",
    2: "都市观光体验线",
    3: "综合人文风景线",
    4: "红色教育主题线",
    5: "民俗美食探索线",
}

USER_TYPE_LABELS = {
    0: "文化探索型游客",
    1: "休闲放松型游客",
    2: "综合体验型游客",
}

# 偏好维度中文名
PREF_DIM_NAMES = {
    'D1_relax': '放松解压',
    'D1_novelty': '新鲜感',
    'D1_culture_learning': '文化学习',
    'D1_bonding': '情感联结',
    'D1_photo_share': '拍照分享',
    'D1_nature': '亲近自然',
    'D2_culture_sights': '文化景点偏好',
    'D2_nature_scenery': '自然风景偏好',
    'D2_food_local': '当地美食偏好',
    'D2_transport_convenient': '交通便利偏好',
    'D2_cost_effective': '性价比偏好',
    'D2_not_crowded': '不拥挤偏好',
}


def build_explanation(store, user, profile: Dict, route_display: Dict) -> Dict[str, Any]:
    """
    构建完整的推荐解释

    Returns:
        {
            'user_type': int,
            'user_type_label': str,
            'route_type': int,
            'route_type_label': str,
            'matching_score': {...},
            'top_preferences': [...],
            'key_pois': [...],
            'matching_reason': str,
            'summary': str,
        }
    """
    user_type = getattr(user, 'user_type', 0)
    route_type = route_display.get('route_type')

    # 用户类型标签
    ut_label = USER_TYPE_LABELS.get(user_type, f"类型{user_type}游客")

    # 路线类型标签
    rt_label = ROUTE_TYPE_LABELS.get(route_type, f"类型{route_type}路线") if route_type is not None else "未分类路线"

    # 供需匹配得分
    match_score = {}
    if route_type is not None:
        match_score = get_matching_score(store, user_type, route_type)

    # 用户 top 偏好维度
    pref_dims = {}
    for key, name in PREF_DIM_NAMES.items():
        val = profile.get(key, 3)
        try:
            pref_dims[name] = int(val)
        except (ValueError, TypeError):
            pref_dims[name] = 3

    # 排序取 top-5 高分偏好
    sorted_prefs = sorted(pref_dims.items(), key=lambda x: x[1], reverse=True)
    top_prefs = [{'dimension': k, 'score': v} for k, v in sorted_prefs[:5] if v >= 4]

    # 关键 POI（排除起终点，取中间景点）
    pois = route_display.get('pois', [])
    key_pois = []
    for p in pois[1:-1] if len(pois) > 2 else pois:
        key_pois.append({
            'name': p['name'],
            'city': p['city'],
            'culture': p['culture'],
            'reason': _poi_match_reason(p, profile),
        })

    # 匹配原因
    matching_reason = _build_matching_reason(
        ut_label, rt_label, match_score, top_prefs
    )

    # 总结
    summary = _build_summary(
        ut_label, rt_label, route_display, top_prefs, match_score
    )

    return {
        'user_type': user_type,
        'user_type_label': ut_label,
        'route_type': route_type,
        'route_type_label': rt_label,
        'matching_score': match_score,
        'top_preferences': top_prefs,
        'key_pois': key_pois,
        'matching_reason': matching_reason,
        'summary': summary,
        'preference_radar': pref_dims,
    }


def _poi_match_reason(poi_info: Dict, profile: Dict) -> str:
    """为单个 POI 生成匹配理由"""
    reasons = []
    culture = poi_info.get('culture', '')

    if '历史' in culture or '人文' in culture:
        if profile.get('D2_culture_sights', 3) >= 4:
            reasons.append("契合您的文化景点偏好")
    if '自然' in culture or '生态' in culture:
        if profile.get('D2_nature_scenery', 3) >= 4:
            reasons.append("满足您的自然风景需求")
    if '红色' in culture:
        if profile.get('D1_culture_learning', 3) >= 4:
            reasons.append("符合您的文化学习动机")

    price = poi_info.get('price', 0)
    if price == 0:
        reasons.append("免费景点，性价比高")
    elif price <= 30 and profile.get('D2_cost_effective', 3) >= 4:
        reasons.append("票价亲民，符合性价比偏好")

    if not reasons:
        reasons.append("综合评分较高的推荐景点")

    return "；".join(reasons)


def _build_matching_reason(ut_label, rt_label, match_score, top_prefs) -> str:
    """构建供需匹配原因文本"""
    parts = []
    parts.append(f"您被识别为「{ut_label}」")

    prob = match_score.get('probability', 0)
    if prob > 0:
        parts.append(f"该类型游客选择「{rt_label}」的概率为 {prob:.1%}")

    lift = match_score.get('lift', 0)
    if lift > 1.0:
        parts.append(f"偏好提升系数 {lift:.2f}（高于平均水平）")

    if top_prefs:
        pref_names = "、".join(p['dimension'] for p in top_prefs[:3])
        parts.append(f"您的核心偏好为：{pref_names}")

    return "。".join(parts) + "。"


def _build_summary(ut_label, rt_label, route_display, top_prefs, match_score) -> str:
    """构建推荐总结"""
    poi_count = route_display.get('poi_count', 0)
    total_price = route_display.get('total_price', 0)
    cities = route_display.get('cities', [])

    summary = f"为您推荐了一条包含 {poi_count} 个景点的「{rt_label}」"
    if cities:
        summary += f"，途经{'、'.join(cities)}"
    summary += f"。总门票约 ¥{total_price:.0f}。"

    if top_prefs:
        pref_text = "、".join(p['dimension'] for p in top_prefs[:2])
        summary += f"路线重点满足您对「{pref_text}」的需求。"

    return summary
