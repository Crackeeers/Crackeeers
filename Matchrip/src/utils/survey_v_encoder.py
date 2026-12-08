# -*- coding: utf-8 -*-
"""
问卷V5 - 4个游客侧(v)编码器的 token 定义与向量化

编码器:
- demographic: 人口属性 (A1~A6)
- behavior: 行为特征/出游特征 (B3~B6, B4为多选)
- social_value: 社会价值观 (C1 矩阵题)
- motivation: 动机与偏好 (D1+D2 矩阵题)

设计原则:
1) 只新增以 v_ 开头的 token，避免和POI token冲突(POI token形如 "col=value")
2) Likert题使用离散token(=1..5)，不修改模型也能表达强度差异
3) 输出为稀疏向量(大部分为0)，便于Matchrip按非零特征取embedding
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import re

LIKERT_MIN = 1
LIKERT_MAX = 5
LIKERT_VALUES = list(range(LIKERT_MIN, LIKERT_MAX + 1))


def _is_nan(x: Any) -> bool:
    try:
        return x is None or (isinstance(x, float) and np.isnan(x))
    except Exception:
        return False


def _norm_text(x: Any) -> str:
    if _is_nan(x):
        return ""
    s = str(x).strip()
    s = s.replace("（", "(").replace("）", ")")
    s = s.replace("—", "-").replace("–", "-").replace("－", "-").replace("―", "-")
    return s


def _parse_likert(x: Any) -> Optional[int]:
    """支持 1~5 数字 或 中文标签"""
    if _is_nan(x):
        return None

    # 数字优先
    try:
        v = int(float(str(x).strip()))
        if LIKERT_MIN <= v <= LIKERT_MAX:
            return v
    except Exception:
        pass

    s = _norm_text(x)
    if not s:
        return None

    # 文本映射
    text_map = {
        "一点也不重要": 1,
        "非常不重要": 1,
        "不太重要": 2,
        "不重要": 2,
        "一般": 3,
        "比较重要": 4,
        "重要": 4,
        "非常重要": 5,
        "很重要": 5,
    }
    if s in text_map:
        return text_map[s]

    # 抓1~5
    m = re.search(r"[1-5]", s)
    if m:
        return int(m.group(0))

    return None


def _split_multi_choice(x: Any) -> List[str]:
    """
    多选题拆分:
    - 只按中文顿号/逗号/分号/竖线切分
    - 不要按 '/' 切分（因为选项文本里就有 "朋友/同学" 这种）
    """
    s = _norm_text(x)
    if not s:
        return []
    parts = re.split(r"[，,、;；|]+", s)
    return [p.strip() for p in parts if p.strip()]


def get_survey_tokens() -> List[str]:
    """返回问卷V5对应的全部 token（顺序固定，便于复现实验）"""
    tokens: List[str] = []

    # --- demographic (A1~A6) ---
    tokens += [f"v_dem_gender={v}" for v in ["male", "female"]]
    tokens += [f"v_dem_age={v}" for v in ["le25", "26_34", "35_44", "45_54", "ge55"]]
    tokens += [f"v_dem_edu={v}" for v in ["hs_or_below", "junior_college", "bachelor", "postgrad_plus"]]
    tokens += [f"v_dem_income={v}" for v in ["le3000", "3001_5000", "5001_8000", "8001_12000", "12001_20000", "ge20001"]]
    tokens += [f"v_dem_occupation={v}" for v in ["student", "teacher_research", "office_staff", "management_owner", "frontline_service", "freelancer", "retired"]]
    tokens += [f"v_dem_family={v}" for v in ["unmarried", "married_no_children", "married_young_child", "married_minor_children", "married_adult_children"]]

    # --- behavior (B3~B6) ---
    tokens += [f"v_beh_duration={v}" for v in ["half_day_1d", "2d1n", "3d2n", "ge4d"]]
    tokens += [f"v_beh_companion={v}" for v in [
        "solo", "couple",
        "family_with_kids", "family_no_kids",
        "friends", "colleagues", "tour_group"
    ]]
    tokens += [f"v_beh_visit_times={v}" for v in ["first", "second", "third_plus"]]
    tokens += [f"v_beh_spend={v}" for v in ["le500", "501_1000", "1001_2000", "2001_3000", "3001_5000", "ge5001"]]

    # --- social_value (C1) ---
    sva_items = [
        "respect", "warm_relation", "enjoyment", "security", "belonging",
        "achievement", "excitement", "autonomy", "convenience", "privacy"
    ]
    for item in sva_items:
        for v in LIKERT_VALUES:
            tokens.append(f"v_sva_{item}={v}")

    # --- motivation (D1 + D2) ---
    d1_items = ["relax", "novelty", "culture_learning", "bonding", "photo_share", "nature"]
    for item in d1_items:
        for v in LIKERT_VALUES:
            tokens.append(f"v_mot_{item}={v}")

    d2_items = ["culture_sights", "nature_scenery", "food_local", "transport_convenient", "cost_effective", "not_crowded"]
    for item in d2_items:
        for v in LIKERT_VALUES:
            tokens.append(f"v_pref_{item}={v}")

    return tokens


# ====== 建议的标准化列名（建议你将问卷导出后先做一次列名清洗/重命名） ======
# demographic
COL_A1_GENDER = "A1_gender"
COL_A2_AGE = "A2_age"
COL_A3_EDU = "A3_education"
COL_A4_INCOME = "A4_income"
COL_A5_OCC = "A5_occupation"
COL_A6_FAMILY = "A6_family_stage"

# behavior
COL_B3_DURATION = "B3_duration"
COL_B4_COMPANION = "B4_companion"
COL_B5_VISIT_TIMES = "B5_visit_times"
COL_B6_SPEND = "B6_spend"

# social values (C1)
COL_C1_PREFIX = "C1_"

# motivation (D1, D2)
COL_D1_PREFIX = "D1_"
COL_D2_PREFIX = "D2_"


def build_survey_interest_vector(
    profile: Optional[Dict[str, Any]],
    token2idx: Dict[str, int],
    q: int,
    *,
    strict: bool = False,
) -> np.ndarray:
    """
    将单个用户的问卷画像(dict)编码为长度为q的稀疏向量（只在v_ token位置非零）
    """
    vec = np.zeros(q, dtype=np.float32)
    if not profile:
        return vec

    def set_token(token: str, weight: float = 1.0):
        idx = token2idx.get(token)
        if idx is None:
            if strict:
                raise KeyError(f"Token not found in token2idx: {token}")
            return
        vec[idx] = max(vec[idx], float(weight))

    # ---- demographic (single choice) ----
    gender_map = {"男": "male", "女": "female", "male": "male", "female": "female", "m": "male", "f": "female"}
    age_map = {
        "25岁及以下": "le25", "≤25": "le25", "<=25": "le25", "le25": "le25",
        "26-34岁": "26_34", "26–34岁": "26_34", "26_34": "26_34",
        "35-44岁": "35_44", "35–44岁": "35_44", "35_44": "35_44",
        "45-54岁": "45_54", "45–54岁": "45_54", "45_54": "45_54",
        "55岁及以上": "ge55", "≥55": "ge55", "ge55": "ge55",
    }
    edu_map = {
        # 问卷V5原文
        "高中及以下": "hs_or_below",
        "高中/中专及以下": "hs_or_below",
        "大专": "junior_college",
        "本科": "bachelor",
        "硕士及以上": "postgrad_plus",
        "研究生及以上": "postgrad_plus",
        # 兼容英文
        "hs_or_below": "hs_or_below",
        "junior_college": "junior_college",
        "bachelor": "bachelor",
        "postgrad_plus": "postgrad_plus",
    }
    income_map = {
        "3000元及以下": "le3000", "≤3000": "le3000", "le3000": "le3000",
        "3001-5000元": "3001_5000", "3001–5000元": "3001_5000", "3001_5000": "3001_5000",
        "5001-8000元": "5001_8000", "5001–8000元": "5001_8000", "5001_8000": "5001_8000",
        "8001-12000元": "8001_12000", "8001–12000元": "8001_12000", "8001_12000": "8001_12000",
        "12001-20000元": "12001_20000", "12001–20000元": "12001_20000", "12001_20000": "12001_20000",
        "20001元及以上": "ge20001", "≥20001": "ge20001", "ge20001": "ge20001",
    }
    occ_map = {
        # 问卷V5原文
        "学生": "student",
        "白领/办公室职员": "office_staff",
        "白领": "office_staff",
        "个体/自由职业者": "freelancer",
        "事业单位/国企": "office_staff",
        "公务员": "office_staff",
        "企业主/管理者": "management_owner",
        "退休": "retired",
        "其他": "freelancer",
        # 兼容旧写法
        "教师/科研人员": "teacher_research",
        "企业职员/白领": "office_staff",
        "管理人员/创业者/企业高管": "management_owner",
        "生产/服务业一线": "frontline_service",
        "自由职业/个体": "freelancer",
        "退休人员": "retired",
        # 兼容英文
        "student": "student",
        "teacher_research": "teacher_research",
        "office_staff": "office_staff",
        "management_owner": "management_owner",
        "frontline_service": "frontline_service",
        "freelancer": "freelancer",
        "retired": "retired",
        # 同义增强（Step4要求）
        "管理者/企业主/高管": "management_owner",
        "蓝领/工人/服务业一线": "frontline_service",
        "自由职业者/个体经营": "freelancer",
    }
    family_map = {
        "未婚": "unmarried", "unmarried": "unmarried",
        "已婚无子女": "married_no_children", "married_no_children": "married_no_children",
        "已婚有幼儿（0-5岁）": "married_young_child", "已婚有幼儿(0-5岁)": "married_young_child", "married_young_child": "married_young_child",
        "已婚有未成年子女（6-20岁）": "married_minor_children", "已婚有未成年子女(6-20岁)": "married_minor_children", "married_minor_children": "married_minor_children",
        "已婚有成年子女（21岁及以上）": "married_adult_children", "已婚有成年子女(21岁及以上)": "married_adult_children", "married_adult_children": "married_adult_children",
    }

    def map_single(col: str, mapper: Dict[str, str], token_prefix: str):
        raw = _norm_text(profile.get(col))
        if not raw:
            return
        raw_norm = raw.replace("–", "-").replace("—", "-")
        code = mapper.get(raw_norm) or mapper.get(raw) or mapper.get(raw_norm.replace(" ", "")) or mapper.get(raw.lower())
        if not code and not strict:
            # 模糊匹配
            for k, v in mapper.items():
                if k in raw_norm:
                    code = v
                    break
        if not code:
            if strict:
                raise ValueError(f"Unknown option for {col}: {raw}")
            return
        set_token(f"{token_prefix}={code}", 1.0)

    map_single(COL_A1_GENDER, gender_map, "v_dem_gender")
    map_single(COL_A2_AGE, age_map, "v_dem_age")
    map_single(COL_A3_EDU, edu_map, "v_dem_edu")
    map_single(COL_A4_INCOME, income_map, "v_dem_income")
    map_single(COL_A5_OCC, occ_map, "v_dem_occupation")
    map_single(COL_A6_FAMILY, family_map, "v_dem_family")

    # ---- behavior ----
    duration_map = {
        # 问卷V5原文
        "半天/一天": "half_day_1d", "half_day_1d": "half_day_1d",
        "两天一晚": "2d1n", "2d1n": "2d1n",
        "三天两晚": "3d2n", "3d2n": "3d2n",
        "四天及以上": "ge4d", "ge4d": "ge4d",
        # 同义增强（Step4要求）
        "2天1晚": "2d1n", "3天2晚": "3d2n", "4天及以上": "ge4d",
        "半天": "half_day_1d", "一天": "half_day_1d",
    }
    visit_times_map = {
        # 问卷V5原文
        "第一次来": "first", "第1次": "first", "first": "first",
        "第二次来": "second", "第2次": "second", "second": "second",
        "第三次及以上": "third_plus", "第3次及以上": "third_plus", "三次及以上": "third_plus",
        "三次以上": "third_plus", "third_plus": "third_plus",
        # 兼容旧写法
        "第三次来": "third_plus", "third": "third_plus", "gt3": "third_plus",
        "记不清了": "third_plus", "unsure": "third_plus",  # 回退到third_plus
        # 同义增强（Step4要求）
        "第3次": "third_plus", "不确定": "third_plus",
    }
    spend_map = {
        "500元及以下": "le500", "≤500": "le500", "le500": "le500",
        "501-1000元": "501_1000", "501–1000元": "501_1000", "501_1000": "501_1000",
        "1001-2000元": "1001_2000", "1001–2000元": "1001_2000", "1001_2000": "1001_2000",
        "2001-3000元": "2001_3000", "2001–3000元": "2001_3000", "2001_3000": "2001_3000",
        "3001-5000元": "3001_5000", "3001–5000元": "3001_5000", "3001_5000": "3001_5000",
        "5001元及以上": "ge5001", "≥5001": "ge5001", "ge5001": "ge5001",
    }
    companion_map = {
        # 问卷V5原文
        "我自己": "solo", "独自": "solo", "solo": "solo",
        "和伴侣/对象": "couple", "伴侣": "couple", "couple": "couple",
        "和家人(带孩子)": "family_with_kids", "和家人（带孩子）": "family_with_kids",
        "家庭（含儿童）": "family_with_kids", "family_with_kids": "family_with_kids",
        "和家人(不带孩子)": "family_no_kids", "和家人（不带孩子）": "family_no_kids",
        "家庭（无儿童）": "family_no_kids", "家_no_kids": "family_no_kids",
        "和朋友/同学": "friends", "朋友/同学": "friends", "friends": "friends",
        "和同事/商务": "colleagues", "同事/商务": "colleagues", "colleagues": "colleagues",
        "跟团": "tour_group", "tour_group": "tour_group",
        # 兼容旧写法
        "family_with_child": "family_with_kids", "family_no_child": "family_no_kids",
        "business": "colleagues",
        # 同义增强（Step4要求）
        "家庭（不含儿童）": "family_no_kids", "跟团/组织": "tour_group",
    }

    map_single(COL_B3_DURATION, duration_map, "v_beh_duration")
    map_single(COL_B5_VISIT_TIMES, visit_times_map, "v_beh_visit_times")
    map_single(COL_B6_SPEND, spend_map, "v_beh_spend")

    # B4 多选
    raw_comp = profile.get(COL_B4_COMPANION)
    for part in _split_multi_choice(raw_comp):
        part_norm = part.replace("（", "(").replace("）", ")")
        code = companion_map.get(part_norm) or companion_map.get(part_norm.replace(" ", ""))
        if not code and not strict:
            for k, v in companion_map.items():
                if k in part_norm:
                    code = v
                    break
        if code:
            set_token(f"v_beh_companion={code}", 1.0)
        elif strict:
            raise ValueError(f"Unknown option in {COL_B4_COMPANION}: {part}")

    # ---- social values: C1_... columns ----
    sva_items = [
        "respect", "warm_relation", "enjoyment", "security", "belonging",
        "achievement", "excitement", "autonomy", "convenience", "privacy",
    ]
    for code in sva_items:
        col = f"{COL_C1_PREFIX}{code}"
        v = _parse_likert(profile.get(col))
        if v is None:
            continue
        set_token(f"v_sva_{code}={v}", float(v))  # 权重=1~5，后续可用于加权

    # ---- motivation: D1_... + D2_... ----
    d1_items = ["relax", "novelty", "culture_learning", "bonding", "photo_share", "nature"]
    for code in d1_items:
        col = f"{COL_D1_PREFIX}{code}"
        v = _parse_likert(profile.get(col))
        if v is None:
            continue
        set_token(f"v_mot_{code}={v}", float(v))

    d2_items = ["culture_sights", "nature_scenery", "food_local", "transport_convenient", "cost_effective", "not_crowded"]
    for code in d2_items:
        col = f"{COL_D2_PREFIX}{code}"
        v = _parse_likert(profile.get(col))
        if v is None:
            continue
        set_token(f"v_pref_{code}={v}", float(v))

    return vec
