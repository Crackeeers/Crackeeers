# -*- coding: utf-8 -*-
"""
Tool 4: 偏好调整（DeepSeek 理解 + 硬约束提取）
"""
import re
from typing import Dict, Any, Optional


_ADJUST_PROMPT = """你是旅游偏好调整助手。用户对当前推荐路线给出了反馈，你需要理解反馈并输出调整指令。

当前路线信息：
- 总门票: ¥{total_price}
- 景点数: {poi_count}
- 城市: {cities}

用户反馈: "{feedback}"

严格输出 JSON：
{{
  "budget_ticket_max": 门票总预算上限数字或null,
  "budget_total_max": 总预算上限数字或null,
  "single_poi_ticket_max": 单景点门票上限数字或null,
  "switch_city": "切换到的城市名或null",
  "preference_deltas": {{
    "pref_culture": 增减值(-2到+2),
    "pref_scenery": 增减值,
    "pref_food": 增减值,
    "pref_cost": 增减值,
    "pref_not_crowded": 增减值,
    "mot_relax": 增减值,
    "mot_photo": 增减值,
    "mot_nature": 增减值,
    "mot_culture": 增减值
  }},
  "intent": "cheaper/cultural/nature/photo/food/relaxed/less_crowded/city_change/budget_constraint/general"
}}

规则：
- "100以内""不超过100" → budget_ticket_max=100
- "门票预算100" → budget_ticket_max=100
- "总预算300" → budget_total_max=300
- "更便宜" → pref_cost: +2, 不设数字约束
- "更文化" → pref_culture: +2, mot_culture: +2
- 没提到的维度 delta 设为 0
"""


def adjust_preference(current_pref: Dict, feedback: str,
                      current_route: Dict = None) -> Dict:
    """用 DeepSeek 理解反馈，提取约束和偏好调整"""
    result = _adjust_with_llm(current_pref, feedback, current_route)
    if result is not None:
        return result
    return _adjust_with_rules(current_pref, feedback)


def _adjust_with_llm(current_pref, feedback, current_route):
    """LLM 解析"""
    try:
        from ..services.llm_client import chat_json, is_available
        if not is_available():
            return None

        route = current_route or {}
        prompt = _ADJUST_PROMPT.format(
            total_price=route.get('total_price', '?'),
            poi_count=route.get('poi_count', '?'),
            cities='、'.join(route.get('cities', [])),
            feedback=feedback,
        )
        parsed = chat_json(prompt, feedback)
        if parsed is None:
            return None

        adjusted = dict(current_pref)

        # 应用偏好 delta
        deltas = parsed.get('preference_deltas', {})
        for key, delta in deltas.items():
            if key in adjusted and isinstance(delta, (int, float)):
                old = int(adjusted[key])
                adjusted[key] = max(1, min(5, old + int(delta)))

        # 提取硬约束
        for k in ['budget_ticket_max', 'budget_total_max',
                   'single_poi_ticket_max']:
            v = parsed.get(k)
            if v is not None:
                adjusted[f'_{k}'] = float(v)

        city = parsed.get('switch_city')
        if city:
            adjusted['_switch_city'] = city

        return adjusted
    except Exception as e:
        print(f"[adjust] LLM failed: {e}")
        return None


# ── 规则 fallback ──
_RULES = {
    '便宜': {'pref_cost': +2},
    '省钱': {'pref_cost': +2},
    '文化': {'mot_culture': +2, 'pref_culture': +2},
    '历史': {'mot_culture': +2, 'pref_culture': +2},
    '自然': {'mot_nature': +2, 'pref_scenery': +2},
    '风景': {'mot_nature': +2, 'pref_scenery': +2},
    '拍照': {'mot_photo': +2},
    '打卡': {'mot_photo': +2},
    '美食': {'pref_food': +2},
    '轻松': {'mot_relax': +2},
    '不累': {'mot_relax': +2},
    '人少': {'pref_not_crowded': +2},
    '清静': {'pref_not_crowded': +2},
}


def _adjust_with_rules(current_pref, feedback):
    """规则 fallback"""
    adjusted = dict(current_pref)

    for kw, deltas in _RULES.items():
        if kw in feedback:
            for dim, delta in deltas.items():
                if dim in adjusted:
                    old = int(adjusted[dim])
                    adjusted[dim] = max(1, min(5, old + delta))

    # 提取数字约束
    m = re.search(r'(?:门票|票价).*?(\d+)', feedback)
    if m:
        adjusted['_budget_ticket_max'] = float(m.group(1))
    else:
        m = re.search(r'(\d+)\s*(?:元|块).*?(?:以内|以下)', feedback)
        if m:
            adjusted['_budget_ticket_max'] = float(m.group(1))
        else:
            m = re.search(r'(?:预算|花费).*?(\d+)', feedback)
            if m:
                adjusted['_budget_total_max'] = float(m.group(1))

    # 城市切换
    from .parse_user_request import JIANGSU_CITIES
    for city in JIANGSU_CITIES:
        if city in feedback and ('换' in feedback or '去' in feedback):
            adjusted['_switch_city'] = city
            break

    return adjusted


def detect_adjustment_intent(text: str) -> str:
    """检测调整意图类型"""
    intents = {
        'cheaper': ['便宜', '省钱', '性价比', '免费', '贵'],
        'budget_constraint': ['以内', '以下', '不超过', '限制', '最多'],
        'cultural': ['文化', '历史', '博物馆'],
        'nature': ['自然', '风景', '山', '湖'],
        'photo': ['拍照', '打卡', '出片'],
        'food': ['美食', '吃', '小吃'],
        'relaxed': ['轻松', '放松', '不累'],
        'less_crowded': ['人少', '不挤', '清静'],
    }
    for intent, kws in intents.items():
        if any(kw in text for kw in kws):
            return intent
    return 'general'
