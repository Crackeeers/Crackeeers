# -*- coding: utf-8 -*-
"""
把问卷星导出(xlsx/csv)的原始列结构，适配成 survey_v_encoder 需要的标准profile字段。
同时抽取线路字段（城市序列、景点文本）供 route parser 使用。

v2.0 重构 (2025-12-25):
- 改用题号正则匹配，不依赖固定列名
- 支持矩阵题后续列检测（无题号列）
- 统一多选题拆分逻辑
- 增强C5填空题解析（访问次数文本）

v2.1 南京问卷适配 (2026-01-03):
- 支持C1作为路线文本（当C2不存在时）
- 支持默认城市（环境变量MATTRIP_DEFAULT_CITY）

v2.2 江苏省问卷适配 (2026-01-20):
- 智能识别新旧问卷结构：
  * 新问卷（江苏）：C1=城市序列, C2=景点序列
  * 旧问卷（南京）：C1=景点序列, 无城市字段
- 修改默认城市为空（新问卷都有C1城市字段）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import re
import os
import numpy as np

from src.utils import survey_v_encoder as V

# 默认城市配置（可通过环境变量覆盖）
# 新问卷（江苏）都有C1城市字段，默认为空
# 旧问卷（南京）可通过环境变量设置：MATTRIP_DEFAULT_CITY=南京
DEFAULT_CITY = os.environ.get("MATTRIP_DEFAULT_CITY", "").strip()

def _is_nan(x: Any) -> bool:
    try:
        return x is None or (isinstance(x, float) and np.isnan(x))
    except Exception:
        return False

def _to_int(x: Any) -> Optional[int]:
    if _is_nan(x):
        return None
    try:
        return int(float(str(x).strip()))
    except Exception:
        return None

def _parse_visit_times_from_text(text: Any) -> Optional[str]:
    """
    从填空题文本解析访问次数
    支持格式: "南京：3次", "扬州:5次", "3次", "5" 等
    返回映射到 VISIT_BY_IDX 的code: first/second/third/gt3/unsure
    """
    if _is_nan(text):
        return None

    text_str = str(text).strip()
    if not text_str:
        return None

    # 提取数字（支持"南京：3次"、"3次"、"3"等格式）
    nums = re.findall(r'\d+', text_str)
    if not nums:
        return None

    try:
        count = int(nums[0])  # 取第一个数字
        if count == 1:
            return "first"
        elif count == 2:
            return "second"
        elif count == 3:
            return "third"
        elif count > 3:
            return "gt3"
        else:
            return "unsure"
    except:
        return None

# =====================================================================
# 题号正则匹配核心函数（v2.0核心改进）
# =====================================================================

def _find_col_by_qid(cols: List[str], qid: str, keywords: List[str] = None) -> Optional[str]:
    """
    按题号正则匹配列（支持多种格式）

    支持格式:
    - "A1. 性别"
    - "A1"
    - "【A1】性别"
    - "1. 性别"

    Args:
        cols: 所有列名列表
        qid: 题号（如"A1", "C2"）
        keywords: 可选关键词列表（如["性别"]），用于进一步验证

    Returns:
        匹配的列名，找不到返回None
    """
    # 构建正则模式：匹配题号开头（支持各种分隔符）
    # 模式: 开头是题号 + 可能的分隔符（.、）、空格、【】等）
    patterns = [
        rf"^{qid}\.",          # "A1. xxx"
        rf"^{qid}\s",          # "A1 xxx"
        rf"^【{qid}】",        # "【A1】xxx"
        rf"^\({qid}\)",        # "(A1) xxx"
        rf"^{qid}$",           # 只有题号（精确匹配）
    ]

    for col in cols:
        for pattern in patterns:
            if re.match(pattern, col, re.IGNORECASE):
                # 如果提供了关键词，进一步验证
                if keywords:
                    if all(kw in col for kw in keywords):
                        return col
                else:
                    return col

    # 如果提供了关键词，尝试只按关键词匹配（降级策略）
    if keywords:
        for col in cols:
            if all(kw in col for kw in keywords):
                return col

    return None

def _find_matrix_cols(cols: List[str], qid: str, item_keywords_map: Dict[str, List[str]]) -> Dict[str, str]:
    """
    查找矩阵题的所有列（包括无题号的后续列）

    策略：
    1. 第一轮：找"带题号+题干+条目关键词"的列
    2. 第二轮（回退）：找"只含条目关键词"的列（兼容问卷星后续列无题号）

    Args:
        cols: 所有列名列表
        qid: 题号（如"B1", "D1"）
        item_keywords_map: 条目关键词映射 {code: [keywords]}

    Returns:
        {code: 列名} 映射字典
    """
    result = {}

    for code, keywords in item_keywords_map.items():
        col_found = None

        # 第一轮：尝试匹配"带题号或题干"的列
        for col in cols:
            # 检查是否包含题号标记
            has_qid = any([
                col.startswith(f"{qid}."),
                col.startswith(f"{qid} "),
                f"【{qid}】" in col,
                col.startswith(f"({qid})"),
            ])

            # 同时检查是否包含所有关键词
            has_keywords = all(kw in col for kw in keywords)

            if has_qid and has_keywords:
                col_found = col
                break

        # 第二轮（回退）：若找不到，只按条目关键词匹配
        if not col_found:
            for col in cols:
                if all(kw in col for kw in keywords):
                    col_found = col
                    break

        if col_found:
            result[code] = col_found

    return result

def _find_multi_choice_cols(cols: List[str], qid: str, option_keywords: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """
    查找多选题的所有选项列

    多选题在问卷星导出时，每个选项是一列，值为0/1

    格式示例:
    - "C4. 您和谁一起去的（可多选）(A. 独自)"
    - "C4(B. 伴侣)"
    - "C4(C. 家庭（含儿童）)"

    Args:
        cols: 所有列名列表
        qid: 题号（如"C4"）
        option_keywords: [(keyword, code), ...] - 选项关键词和内部code

    Returns:
        [(列名, code), ...] - 找到的所有选项列
    """
    found_cols = []

    for col in cols:
        # 检查列名是否包含题号
        if qid in col or col.startswith(f"{qid}"):
            # 检查是否匹配任何选项关键词
            for keyword, code in option_keywords:
                if keyword in col:
                    found_cols.append((col, code))
                    break

    return found_cols

# =====================================================================
# 单选题：按"选项顺序编号"映射到内部code
# =====================================================================

GENDER_BY_IDX = {1: "male", 2: "female"}
AGE_BY_IDX    = {1: "le25", 2: "26_34", 3: "35_44", 4: "45_54", 5: "ge55"}
EDU_BY_IDX    = {1: "hs_or_below", 2: "junior_college", 3: "bachelor", 4: "postgrad_plus"}
INCOME_BY_IDX = {1: "le3000", 2: "3001_5000", 3: "5001_8000", 4: "8001_12000", 5: "12001_20000", 6: "ge20001"}
OCC_BY_IDX    = {1: "student", 2: "teacher_research", 3: "office_staff", 4: "management_owner", 5: "frontline_service", 6: "freelancer", 7: "retired", 8: "other"}
FAM_BY_IDX    = {1: "unmarried", 2: "married_no_children", 3: "married_young_child", 4: "married_minor_children", 5: "married_adult_children", 6: "other"}

DUR_BY_IDX    = {1: "half_day_1d", 2: "2d1n", 3: "3d2n", 4: "ge4d"}
VISIT_BY_IDX  = {1: "first", 2: "second", 3: "third", 4: "gt3", 5: "unsure"}
SPEND_BY_IDX  = {1: "le500", 2: "501_1000", 3: "1001_2000", 4: "2001_3000", 5: "3001_5000", 6: "ge5001"}

# =====================================================================
# 多选题：同伴构成（C4）
# =====================================================================

COMPANION_KEYWORDS = [
    ("独自", "solo"),
    ("伴侣", "couple"),
    ("家庭（含儿童", "family_with_kids"),
    ("家庭(含儿童", "family_with_kids"),
    ("家庭（不含儿童", "family_no_kids"),
    ("家庭(不含儿童", "family_no_kids"),
    ("朋友/同学", "friends"),
    ("朋友", "friends"),  # 降级匹配
    ("同事/商务", "business"),
    ("同事", "business"),  # 降级匹配
    ("跟团/组织", "tour_group"),
    ("跟团", "tour_group"),  # 降级匹配
    ("其他", "other"),  # 新增：支持"其他"选项
]

# =====================================================================
# 矩阵题条目定义
# =====================================================================

# B1: 社会价值观（SVA）- 10个条目
SVA_ITEMS = {
    "respect":      ["受到尊重"],
    "warm_relation":["温暖的关系"],
    "enjoyment":    ["乐趣与享受", "乐趣"],
    "security":     ["安全感"],
    "belonging":    ["归属感"],
    "achievement":  ["成就感"],
    "excitement":   ["兴奋", "刺激"],
    "autonomy":     ["自主性"],
    "convenience":  ["便利"],
    "privacy":      ["隐私"],
}

# D1: 旅游动机（6个条目）
D1_ITEMS = {
    "relax":           ["放松", "缓解压力"],
    "novelty":         ["新鲜感"],
    "culture_learning":["历史文化", "长见识"],
    "bonding":         ["增进感情", "同伴"],
    "photo_share":     ["打卡", "拍照", "社交媒体"],
    "nature":          ["亲近自然", "风景"],
}

# D2: 路线特点偏好（6个条目）
D2_ITEMS = {
    "culture_sights":      ["人文", "文化看点多"],
    "nature_scenery":      ["风景好", "自然环境"],
    "food_local":          ["好吃的多", "特色小吃"],
    "transport_convenient":["交通方便", "换乘少"],
    "cost_effective":      ["花费", "划算", "性价比"],
    "not_crowded":         ["不太挤", "不怎么排队"],
}

# =====================================================================
# 主函数：检测问卷星列结构
# =====================================================================

def detect_wjx_columns(df) -> Dict[str, Any]:
    """
    检测问卷星导出的列结构（v2.0版本 - 题号正则匹配）

    Args:
        df: pandas DataFrame

    Returns:
        列映射字典
    """
    cols = list(df.columns)

    # ===== A部分：人口统计学特征（单选题） =====
    col_gender = _find_col_by_qid(cols, "A1", ["性别"])
    col_age    = _find_col_by_qid(cols, "A2", ["年龄"])
    col_edu    = _find_col_by_qid(cols, "A3", ["学历"])
    col_income = _find_col_by_qid(cols, "A4", ["收入"])
    col_occ    = _find_col_by_qid(cols, "A5", ["职业"])
    col_fam    = _find_col_by_qid(cols, "A6", ["家庭", "阶段"])

    # A7: 注意力检查
    col_att = _find_col_by_qid(cols, "A7", ["这题选C"]) or _find_col_by_qid(cols, "A7")

    # ===== B1: 社会价值观矩阵题 =====
    sva_cols = _find_matrix_cols(cols, "B1", SVA_ITEMS)

    # ===== C部分：出行行为/线路 =====
    # 智能识别新旧问卷结构：
    # - 新问卷（江苏）：C1=城市序列, C2=景点序列
    # - 旧问卷（南京）：C1=景点序列, 无城市字段

    # 第一步：检测C1是否包含"城市"关键词
    col_c1_city = _find_col_by_qid(cols, "C1", ["城市"])

    if col_c1_city:
        # 新问卷结构：C1=城市, C2=景点
        col_cityseq = col_c1_city
        col_route = (
            _find_col_by_qid(cols, "C2", ["顺序", "景点"])
            or _find_col_by_qid(cols, "C2")  # 兜底
        )
    else:
        # 旧问卷结构：C1=景点, 无城市字段
        col_cityseq = None
        col_route = (
            _find_col_by_qid(cols, "C1", ["顺序", "景点"])
            or _find_col_by_qid(cols, "C1")  # 兜底
        )

    col_duration = _find_col_by_qid(cols, "C3", ["多久"])

    # C4: 同伴构成（多选题）
    companion_cols_with_codes = _find_multi_choice_cols(cols, "C4", COMPANION_KEYWORDS)

    # C5: 访问次数（可能是填空题或单选题）
    col_visit_city = _find_col_by_qid(cols, "C5-1")  # 新问卷是景点，不要用["城市"]卡死
    col_visit_times = _find_col_by_qid(cols, "C5-2", ["次数"])

    # C6: 花费
    col_spend = _find_col_by_qid(cols, "C6", ["花", "钱"])

    # ===== D1: 旅游动机矩阵题 =====
    d1_cols = _find_matrix_cols(cols, "D1", D1_ITEMS)

    # ===== D2: 路线特点矩阵题 =====
    d2_cols = _find_matrix_cols(cols, "D2", D2_ITEMS)

    return {
        # A部分
        "gender": col_gender,
        "age": col_age,
        "edu": col_edu,
        "income": col_income,
        "occ": col_occ,
        "fam": col_fam,
        "att_check": col_att,

        # B1矩阵
        "sva_cols": sva_cols,

        # C部分
        "cityseq": col_cityseq,
        "route": col_route,
        "duration": col_duration,
        "companion_cols": companion_cols_with_codes,  # [(col, code), ...]
        "visit_city": col_visit_city,
        "visit_times": col_visit_times,
        "spend": col_spend,

        # D1/D2矩阵
        "d1_cols": d1_cols,
        "d2_cols": d2_cols,

        # 默认城市（用于旧问卷无城市序列的场景，如南京问卷）
        "default_city": DEFAULT_CITY,

        # 原始列（用于调试）
        "all_cols": cols
    }

# =====================================================================
# 行数据转换为标准profile
# =====================================================================

def row_to_profile(row: Dict[str, Any], colmap: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    将单行问卷数据转换为标准profile格式

    Returns:
        - profile: 给 survey_v_encoder 使用的标准化字段dict
        - route_payload: {'city_seq_raw':..., 'route_text_raw':...}
    """
    profile: Dict[str, Any] = {}

    # ===== A部分：人口统计学特征 =====
    gi = _to_int(row.get(colmap["gender"]))
    ai = _to_int(row.get(colmap["age"]))
    ei = _to_int(row.get(colmap["edu"]))
    ii = _to_int(row.get(colmap["income"]))
    oi = _to_int(row.get(colmap["occ"]))
    fi = _to_int(row.get(colmap["fam"]))

    if gi in GENDER_BY_IDX: profile[V.COL_A1_GENDER] = GENDER_BY_IDX[gi]
    if ai in AGE_BY_IDX:    profile[V.COL_A2_AGE]    = AGE_BY_IDX[ai]
    if ei in EDU_BY_IDX:    profile[V.COL_A3_EDU]    = EDU_BY_IDX[ei]
    if ii in INCOME_BY_IDX: profile[V.COL_A4_INCOME] = INCOME_BY_IDX[ii]
    if oi in OCC_BY_IDX:    profile[V.COL_A5_OCC]    = OCC_BY_IDX[oi]
    if fi in FAM_BY_IDX:    profile[V.COL_A6_FAMILY] = FAM_BY_IDX[fi]

    # ===== B1: 社会价值观矩阵题 =====
    sva_cols = colmap.get("sva_cols", {})
    for code, col_name in sva_cols.items():
        val = row.get(col_name)
        if not _is_nan(val):
            profile[f"{V.COL_C1_PREFIX}{code}"] = val

    # ===== C部分：出行行为 =====
    # C3: 出行时长
    di = _to_int(row.get(colmap["duration"]))
    if di in DUR_BY_IDX:
        profile[V.COL_B3_DURATION] = DUR_BY_IDX[di]

    # C4: 同伴构成（多选）
    comp_selected: List[str] = []
    for col_name, code in colmap.get("companion_cols", []):
        val = _to_int(row.get(col_name))
        if val == 1:  # 问卷星多选导出：1表示选中
            comp_selected.append(code)
    if comp_selected:
        profile[V.COL_B4_COMPANION] = "、".join(sorted(set(comp_selected)))

    # C5: 访问次数（支持填空题和单选题）
    visit_raw = row.get(colmap.get("visit_times"))
    visit_code = None
    # 先尝试按单选编号解析
    vi = _to_int(visit_raw)
    if vi in VISIT_BY_IDX:
        visit_code = VISIT_BY_IDX[vi]
    else:
        # 回退: 按填空题文本解析（如"南京：3次"）
        visit_code = _parse_visit_times_from_text(visit_raw)
    if visit_code:
        profile[V.COL_B5_VISIT_TIMES] = visit_code

    # C6: 花费
    si = _to_int(row.get(colmap["spend"]))
    if si in SPEND_BY_IDX:
        profile[V.COL_B6_SPEND] = SPEND_BY_IDX[si]

    # ===== D1: 旅游动机矩阵题 =====
    d1_cols = colmap.get("d1_cols", {})
    for code, col_name in d1_cols.items():
        val = row.get(col_name)
        if not _is_nan(val):
            profile[f"{V.COL_D1_PREFIX}{code}"] = val

    # ===== D2: 路线特点矩阵题 =====
    d2_cols = colmap.get("d2_cols", {})
    for code, col_name in d2_cols.items():
        val = row.get(col_name)
        if not _is_nan(val):
            profile[f"{V.COL_D2_PREFIX}{code}"] = val

    # ===== 路线数据 =====
    city_raw = None
    if colmap.get("cityseq"):
        city_raw = row.get(colmap["cityseq"])

    route_raw = None
    if colmap.get("route"):
        route_raw = row.get(colmap["route"])

    # 旧问卷适配：若没有城市序列，使用环境变量默认城市（如南京问卷）
    if (city_raw is None or str(city_raw).strip() == "") and colmap.get("default_city"):
        city_raw = colmap["default_city"]

    route_payload = {
        "city_seq_raw": city_raw,
        "route_text_raw": route_raw,
    }

    return profile, route_payload

# =====================================================================
# 注意力检查
# =====================================================================

def pass_attention_check(row: Dict[str, Any], colmap: Dict[str, Any]) -> bool:
    """
    检查注意力检查题（A7: 这题选C）

    Args:
        row: 单行数据
        colmap: 列映射

    Returns:
        True if pass, False if fail, True if no attention check
    """
    c = colmap.get("att_check")
    if not c:
        return True  # 没有注意力检查题，默认通过
    v = _to_int(row.get(c))
    # "这题选C"通常 C=3
    return v == 3
