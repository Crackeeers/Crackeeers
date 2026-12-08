# -*- coding: utf-8 -*-
"""
Tool 1: 解析用户自然语言请求为结构化需求
优先用 DeepSeek LLM 解析，失败时 fallback 到规则引擎
"""
import re
from typing import Dict, Any, List, Optional

# ── LLM 解析 prompt ──
_SYSTEM_PROMPT = """你是一个旅游需求解析器。用户会用自然语言描述旅游需求，你需要提取结构化信息。

严格输出以下 JSON 格式，不要输出任何其他内容：
{
  "city": "城市名或城市列表（多个城市用、分隔，如'苏州、无锡、常州'）或null",
  "duration": "half_day_1d/2d1n/3d2n/ge4d 或 null",
  "max_pois": 景点个数上限数字或null,
  "budget_total_max": 总预算上限数字或null,
  "budget_ticket_max": 门票总预算上限数字或null,
  "single_poi_ticket_max": 单景点门票上限数字或null,
  "companion": "solo/couple/family_with_kids/family_no_kids/friends/colleagues 或 null",
  "preferences": {
    "culture": 1到5的整数,
    "nature": 1到5的整数,
    "food": 1到5的整数,
    "photo": 1到5的整数,
    "relax": 1到5的整数,
    "not_crowded": 1到5的整数,
    "budget_sensitive": 1到5的整数
  },
  "must_constraints": ["硬约束描述列表"],
  "missing_slots": ["缺失的关键信息"]
}

规则：
- 城市只能是江苏省的：南京/苏州/无锡/常州/镇江/扬州/泰州/南通/盐城/连云港/徐州/宿迁/淮安
- "推荐5个景点""5个就够了""景点总个数为5个" → max_pois=5
- "100以内""不超过100""最多100" 都是硬约束，提取为具体数字
- "便宜点""省钱" 是软偏好，budget_sensitive设为4-5
- "门票预算100" 填 budget_ticket_max=100
- "总预算300" 填 budget_total_max=300
- "单个景点不超过50" 填 single_poi_ticket_max=50
- preferences 默认值为3，只有用户明确提到才调高或调低
- duration: 半天/一天=half_day_1d, 两天/周末=2d1n, 三天=3d2n, 四天以上=ge4d
- must_constraints 只放明确的硬性要求（带数字的限制）
"""


def parse_user_request(text: str, survey_profile: Dict = None) -> Dict[str, Any]:
    """从自然语言中提取结构化旅游需求，结合问卷画像"""
    # 优先 LLM
    result = _parse_with_llm(text, survey_profile)
    if result is not None:
        result['raw_text'] = text
        return result
    # fallback 规则
    return _parse_with_rules(text)


def _build_profile_context(survey_profile: Dict) -> str:
    """将问卷 profile 转为 LLM 可读的上下文"""
    if not survey_profile:
        return ""

    parts = []
    # 人口属性
    g = survey_profile.get('A1_gender', '')
    if g:
        parts.append(f"性别: {'男' if g == 'male' else '女'}")
    a = survey_profile.get('A2_age', '')
    age_map = {'le25': '25岁以下', '26_34': '26-34岁', '35_44': '35-44岁',
               '45_54': '45-54岁', 'ge55': '55岁以上'}
    if a:
        parts.append(f"年龄: {age_map.get(a, a)}")

    # 动机（高分项）
    mot_names = {
        'D1_relax': '放松解压', 'D1_novelty': '新鲜感',
        'D1_culture_learning': '文化学习', 'D1_bonding': '情感联结',
        'D1_photo_share': '拍照分享', 'D1_nature': '亲近自然',
    }
    high_mots = [name for key, name in mot_names.items()
                 if int(survey_profile.get(key, 3)) >= 4]
    if high_mots:
        parts.append(f"核心动机: {', '.join(high_mots)}")

    # 偏好（高分项）
    pref_names = {
        'D2_culture_sights': '文化景点', 'D2_nature_scenery': '自然风景',
        'D2_food_local': '当地美食', 'D2_transport_convenient': '交通便利',
        'D2_cost_effective': '性价比', 'D2_not_crowded': '不拥挤',
    }
    high_prefs = [name for key, name in pref_names.items()
                  if int(survey_profile.get(key, 3)) >= 4]
    if high_prefs:
        parts.append(f"偏好特点: {', '.join(high_prefs)}")

    # 同伴
    comp = survey_profile.get('B4_companion', '')
    comp_map = {'solo': '独自', 'couple': '伴侣', 'family_with_kids': '亲子',
                'family_no_kids': '家庭', 'friends': '朋友'}
    if comp:
        parts.append(f"出行同伴: {comp_map.get(comp, comp)}")

    # 时长
    dur = survey_profile.get('B3_duration', '')
    dur_map = {'half_day_1d': '半天-1天', '2d1n': '2天1夜',
               '3d2n': '3天2夜', 'ge4d': '4天以上'}
    if dur:
        parts.append(f"偏好时长: {dur_map.get(dur, dur)}")

    if not parts:
        return ""
    return "用户画像（来自问卷）：\n" + "\n".join(f"- {p}" for p in parts)


def _parse_with_llm(text: str, survey_profile: Dict = None) -> Optional[Dict]:
    """用 LLM 解析，注入问卷画像上下文"""
    try:
        from ..services.llm_client import chat_json, is_available
        if not is_available():
            return None

        # 构建带画像的 system prompt
        profile_ctx = _build_profile_context(survey_profile)
        system = _SYSTEM_PROMPT
        if profile_ctx:
            system += (
                f"\n\n{profile_ctx}\n\n"
                "重要：用户已填写问卷，上面是他的画像。"
                "解析时请结合画像信息：\n"
                "- 如果用户没明确说偏好，用画像中的高分项填充 preferences\n"
                "- 如果用户没说同伴/时长，用画像中的值填充\n"
                "- 用户明确说的优先级高于画像"
            )

        result = chat_json(system, text)
        if result is None:
            return None
        # 确保必要字段存在
        result.setdefault('city', None)
        result.setdefault('duration', None)
        result.setdefault('budget_total_max', None)
        result.setdefault('budget_ticket_max', None)
        result.setdefault('single_poi_ticket_max', None)
        result.setdefault('companion', None)
        result.setdefault('must_constraints', [])
        result.setdefault('missing_slots', [])
        result.setdefault('preferences', {})
        prefs = result['preferences']
        for k in ['culture','nature','food','photo',
                  'relax','not_crowded','budget_sensitive']:
            prefs.setdefault(k, 3)
        return result
    except Exception as e:
        print(f"[parse] LLM failed: {e}")
        return None


# ── 以下是 fallback 规则引擎 ──

JIANGSU_CITIES = [
    '南京', '苏州', '无锡', '常州', '镇江', '扬州', '泰州',
    '南通', '盐城', '连云港', '徐州', '宿迁', '淮安',
]

PREFERENCE_KEYWORDS = {
    'culture': ['文化', '历史', '博物馆', '古迹', '人文', '老街', '古镇'],
    'nature': ['自然', '风景', '山', '湖', '公园', '森林', '园林'],
    'food': ['美食', '吃', '小吃', '特色', '好吃'],
    'photo': ['拍照', '打卡', '网红', '出片'],
    'relax': ['放松', '休闲', '轻松', '不累', '慢'],
    'not_crowded': ['不挤', '人少', '清静', '小众'],
    'budget_sensitive': ['便宜', '省钱', '性价比', '免费', '划算'],
}

DURATION_KEYWORDS = {
    'half_day_1d': ['半天', '一天', '1天', '当天'],
    '2d1n': ['两天', '2天', '周末'],
    '3d2n': ['三天', '3天'],
    'ge4d': ['四天', '4天', '五天', '一周'],
}

COMPANION_KEYWORDS = {
    'solo': ['一个人', '独自'],
    'couple': ['伴侣', '情侣'],
    'family_with_kids': ['带孩子', '亲子', '儿童'],
    'family_no_kids': ['家人', '父母', '老人'],
    'friends': ['朋友', '同学', '闺蜜'],
}


def _parse_with_rules(text: str) -> Dict[str, Any]:
    """规则引擎 fallback"""
    result = {
        'city': None, 'duration': None,
        'budget_total_max': None,
        'budget_ticket_max': None,
        'single_poi_ticket_max': None,
        'companion': None,
        'preferences': {
            'culture': 3, 'nature': 3, 'food': 3,
            'photo': 3, 'relax': 3, 'not_crowded': 3,
            'budget_sensitive': 3,
        },
        'must_constraints': [],
        'missing_slots': [],
        'raw_text': text,
    }

    matched_cities = [city for city in JIANGSU_CITIES if city in text]
    if matched_cities:
        result['city'] = '、'.join(matched_cities) if len(matched_cities) > 1 else matched_cities[0]

    # 预算提取
    # 单景点门票约束
    m = re.search(r'(?:单个|单|每个).*?(?:景点|门票).*?(?:不超过|不要超过|低于|以内|以下).*?(\d+)', text)
    if m:
        result['single_poi_ticket_max'] = float(m.group(1))
        result['must_constraints'].append(f"单景点门票≤{m.group(1)}元")
    else:
        # 门票总预算
        m = re.search(r'(?:门票|票价).*?(\d+)', text)
        if m:
            result['budget_ticket_max'] = float(m.group(1))
            result['must_constraints'].append(f"门票总额≤{m.group(1)}元")
        else:
            m = re.search(r'(?:预算|花费|总价).*?(\d+)', text)
            if m:
                result['budget_total_max'] = float(m.group(1))
                result['must_constraints'].append(f"总预算≤{m.group(1)}元")
            else:
                m = re.search(r'(\d+)\s*(?:元|块).*?(?:以内|以下|之内)', text)
                if m:
                    result['budget_ticket_max'] = float(m.group(1))
                    result['must_constraints'].append(f"预算≤{m.group(1)}元")

    for dur_code, kws in DURATION_KEYWORDS.items():
        if any(kw in text for kw in kws):
            result['duration'] = dur_code
            break

    for comp_code, kws in COMPANION_KEYWORDS.items():
        if any(kw in text for kw in kws):
            result['companion'] = comp_code
            break

    for pref_key, kws in PREFERENCE_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in text)
        if hits >= 2:
            result['preferences'][pref_key] = 5
        elif hits == 1:
            result['preferences'][pref_key] = 4

    if not result['city']:
        result['missing_slots'].append('city')
    if not result['duration']:
        result['missing_slots'].append('duration')

    # 景点个数约束 - 多种表达方式
    max_pois_patterns = [
        r'(\d+)\s*个\s*(?:景点|景区|地方|站)',           # "5个景点"
        r'(?:景点|景区).*?(\d+)\s*个',                   # "景点5个"
        r'(?:景点|景区).*?(?:控制|限制|不超过|以内|以下).*?(\d+)',  # "景点控制在5个以内"
        r'(\d+)\s*个\s*(?:以内|以下|就够|就行|左右)',     # "5个以内"
        r'(?:不超过|最多|至多)\s*(\d+)\s*个',             # "不超过5个"
        r'(?:景点|景区).*?(?:总数|个数|数量).*?(\d+)',    # "景点总数5"
    ]
    for pat in max_pois_patterns:
        m = re.search(pat, text)
        if m:
            result['max_pois'] = int(m.group(1))
            break

    return result


def request_to_profile(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """将解析结果转换为 profile_service 的 ui_input 格式"""
    prefs = parsed.get('preferences', {})
    return {
        'gender': '男',
        'age': '26-34',
        'companion': parsed.get('companion', 'solo'),
        'duration': parsed.get('duration', '2d1n'),
        'mot_relax': prefs.get('relax', 3),
        'mot_novelty': 3,
        'mot_culture': prefs.get('culture', 3),
        'mot_bonding': 3,
        'mot_photo': prefs.get('photo', 3),
        'mot_nature': prefs.get('nature', 3),
        'pref_culture': prefs.get('culture', 3),
        'pref_scenery': prefs.get('nature', 3),
        'pref_food': prefs.get('food', 3),
        'pref_transport': 3,
        'pref_cost': prefs.get('budget_sensitive', 3),
        'pref_not_crowded': prefs.get('not_crowded', 3),
    }
