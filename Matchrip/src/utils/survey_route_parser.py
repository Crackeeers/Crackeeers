# -*- coding: utf-8 -*-
"""
城市->景点序列解析器

v2.0 重构 (2025-12-25):
- 强化城市段识别（支持"城市：xxx"格式）
- 改进POI切分逻辑（按箭头优先，逗号降级）
- 统一分隔符处理（中英文混合）
- 输出结构化数据（cities_seq + route_segments + route_pois_flat）

v2.1 江苏省问卷适配 (2026-01-20):
- 移除R0规则中的硬编码"南京"
- 新问卷（江苏）都有C1城市字段，不需要默认城市
- 旧问卷（南京）应通过环境变量MATTRIP_DEFAULT_CITY设置

逻辑：
1. 先识别城市序列（从城市选择题B1）
2. 再识别每城景点序列（从线路填写题B2，支持跨城市格式）
3. 拼接成整条线路
4. 对"单城市但没写'南京:'"做 fallback
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import re
from difflib import SequenceMatcher
import numpy as np

# =====================================================================
# 城市定义
# =====================================================================

JIANGSU_CITIES = [
    "南京", "苏州", "无锡", "常州", "镇江", "扬州", "泰州",
    "南通", "徐州", "连云港", "淮安", "盐城", "宿迁"
]

CITY_ALIASES = {c+"市": c for c in JIANGSU_CITIES}
CITY_ALIASES.update({"多城市:": "", "多城市：": ""})

# =====================================================================
# 文本规范化
# =====================================================================

def norm_text(x) -> str:
    """规范化文本：去空格、统一括号、统一箭头"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip()

    # 统一括号
    s = s.replace("（","(").replace("）",")")

    # ===== 修复: 统一所有箭头类型为 -> =====
    s = s.replace("->", "->")
    s = s.replace("—>", "->")
    s = s.replace("=>", "->")
    s = s.replace("⇒", "->")

    # 去除空白
    s = re.sub(r"\s+", "", s)
    return s

def norm_city(x) -> str:
    """规范化城市名"""
    s = norm_text(x)
    s = s.replace("多城市:", "").replace("多城市：", "")
    return CITY_ALIASES.get(s, s)

def norm_poi_name(x) -> str:
    """
    规范化POI名称（v2.0 增强）

    去除后缀:
    - 景区类: 景区、风景区、旅游区、度假区
    - 公园类: 公园、森林公园、主题公园
    - 老街类: 景点、古镇、老街、步行街
    - 行政区: 市、区、县、镇、街道
    - 括号内容: （xxx）、(xxx)
    """
    s = norm_text(x)
    if not s:
        return ""

    # 去除常见后缀（景区类）
    s = re.sub(r"(景区|风景区|旅游区|度假区|名胜区)$", "", s)

    # 去除公园类后缀
    s = re.sub(r"(森林公园|主题公园|公园)$", "", s)

    # 去除老街类后缀
    s = re.sub(r"(景点|古镇|老街|步行街)$", "", s)

    # 去除行政区后缀（但保留"区"如果它是名称一部分，如"雨花台烈士陵园区"）
    # 只在末尾且前面不是台/园/寺等时去除
    if len(s) > 1:
        s = re.sub(r"(市|县|镇|街道)$", "", s)

    # 去除括号内容
    s = re.sub(r"[（\(][^）\)]*[）\)]", "", s)

    return s.strip()

# =====================================================================
# 城市序列解析（从B1题）
# =====================================================================

def split_city_sequence(raw: str) -> List[str]:
    """
    解析城市序列（从B1题: "主要去了哪个城市"）

    支持格式:
    - "南京"
    - "南京、苏州"
    - "南京->苏州->无锡"
    - "南京,苏州,无锡"

    Args:
        raw: 原始城市序列文本

    Returns:
        城市列表（去重保序）
    """
    raw = norm_city(raw)
    if not raw:
        return []

    # ===== 使用非捕获组避免分隔符被保留 =====
    parts = re.split(r"(?:->|,|，|、|;|；|\|)+", raw)

    cities: List[str] = []
    for p in parts:
        p = p.strip()
        if not p or p == "->":
            continue
        c = norm_city(p)
        if c in JIANGSU_CITIES and (not cities or cities[-1] != c):
            cities.append(c)

    # 兜底：文本里包含城市名（但未明确分隔）
    if not cities:
        for c in JIANGSU_CITIES:
            if c in raw:
                cities.append(c)

    return cities

# =====================================================================
# 城市POI块解析（从B2题）
# =====================================================================

def parse_city_poi_blocks(route_text: str) -> Dict[str, List[str]]:
    """
    解析分城市的POI块（v2.0 增强版）

    支持格式:
    1. 标准格式（带城市前缀）:
       - "苏州:拙政园->平江路->金鸡湖"
       - "苏州:拙政园、平江路、金鸡湖"

    2. 多城市换行格式:
       苏州:拙政园->平江路
       无锡:鼋头渚->南长街

    3. 分号分隔多城市:
       "苏州:拙政园、平江路；无锡:鼋头渚、南长街"

    策略:
    - 预处理: 统一分段符号（换行、中文分号 -> 英文分号）
    - 识别城市段: 正则匹配 "^(城市名)[：:]"
    - POI切分: 优先按 -> 切分，无箭头时按顿号/逗号切分

    Args:
        route_text: 线路文本（B2题原始答案）

    Returns:
        {城市名: [POI列表]} 字典
    """
    t = str(route_text) if route_text is not None else ""
    t = t.replace("\r", "\n")

    # ===== 步骤1: 统一分段符号 =====
    t = t.replace("；", ";")  # 中文分号 -> 英文分号
    t = re.sub(r"\n+", ";", t)  # 换行 -> 分号
    t = t.replace("->", "->")  # 统一箭头

    # ===== 步骤2: 按分号分割成段落（可能是不同城市） =====
    blocks: Dict[str, List[str]] = {}

    for seg in t.split(";"):
        seg = seg.strip()
        if not seg:
            continue

        # 尝试匹配 "城市名: POI序列" 格式
        m = re.match(r"^(.+?)[:：](.+)$", seg)
        if not m:
            continue

        city_part = m.group(1).strip()
        poi_part = m.group(2).strip()

        # 规范化城市名
        city = norm_city(city_part)
        if city not in JIANGSU_CITIES:
            continue

        # ===== 步骤3: POI切分（优先箭头，降级逗号） =====
        pois = _split_poi_sequence(poi_part)

        if pois:
            blocks.setdefault(city, []).extend(pois)

    # ===== 步骤4: 去重保序 =====
    for c, arr in list(blocks.items()):
        seen = set()
        dedup = []
        for x in arr:
            if x and x not in seen:
                seen.add(x)
                dedup.append(x)
        blocks[c] = dedup

    return blocks

def _split_poi_sequence(poi_text: str) -> List[str]:
    """
    POI序列切分（v2.0 核心逻辑）

    策略:
    1. 优先按箭头 "->" 切分（表示明确的游玩顺序）
    2. 如果没有箭头，按顿号/逗号切分
    3. 去除空白和分隔符残留

    Args:
        poi_text: POI序列文本

    Returns:
        POI列表
    """
    poi_text = poi_text.strip()
    if not poi_text:
        return []

    # ===== 策略1: 优先按箭头切分 =====
    if "->" in poi_text:
        # 使用非捕获组避免分隔符被保留
        pois = re.split(r"(?:->)+", poi_text)
    else:
        # ===== 策略2: 降级按顿号/逗号切分 =====
        pois = re.split(r"(?:,|，|、)+", poi_text)

    # ===== 规范化POI名称 =====
    pois = [norm_poi_name(p) for p in pois]

    # 过滤空白
    pois = [p for p in pois if p]

    return pois

# =====================================================================
# 跨城市POI检测（辅助函数）
# =====================================================================

# 已知POI->城市映射（高频景点，用于检测跨城市冲突）
_POI_CITY_HINTS = {
    # 无锡
    "鼋头渚": "无锡", "灵山大佛": "无锡", "灵山": "无锡", "拈花湾": "无锡",
    "南长街": "无锡", "惠山古镇": "无锡", "惠山": "无锡", "清名桥": "无锡",
    # 苏州
    "拙政园": "苏州", "平江路": "苏州", "山塘街": "苏州", "虎丘": "苏州",
    "金鸡湖": "苏州", "观前街": "苏州", "狮子林": "苏州", "留园": "苏州",
    "东方之门": "苏州", "周庄": "苏州", "同里": "苏州",
    # 南京
    "夫子庙": "南京", "中山陵": "南京", "玄武湖": "南京", "明孝陵": "南京",
    "鸡鸣寺": "南京", "老门东": "南京", "总统府": "南京", "栖霞山": "南京",
    "牛首山": "南京", "紫金山": "南京", "美龄宫": "南京",
    # 扬州
    "瘦西湖": "扬州", "个园": "扬州", "何园": "扬州", "东关街": "扬州",
    "大明寺": "扬州",
    # 镇江
    "金山寺": "镇江", "北固山": "镇江", "焦山": "镇江", "西津渡": "镇江",
    # 常州
    "恐龙园": "常州", "中华恐龙园": "常州", "天目湖": "常州",
}


def _detect_cross_city_pois(pois: List[str], declared_city: str) -> List[Tuple[str, str]]:
    """
    检测POI列表中属于其他城市的景点

    Args:
        pois: POI名称列表
        declared_city: B1声明的城市

    Returns:
        [(poi_name, detected_city), ...] 跨城市POI列表
    """
    conflicts = []
    for poi in pois:
        # 检查POI名称前缀是否包含其他城市
        for city in JIANGSU_CITIES:
            if city != declared_city and poi.startswith(city):
                conflicts.append((poi, city))
                break
        else:
            # 检查已知POI->城市映射
            hint_city = _POI_CITY_HINTS.get(poi)
            if hint_city and hint_city != declared_city:
                conflicts.append((poi, hint_city))
    return conflicts


# =====================================================================
# 单城市回退解析（没有城市前缀的情况）
# =====================================================================

def fallback_single_city(city_seq: List[str], route_text: str) -> Dict[str, List[str]]:
    """
    单城市回退解析（v3.0 增加跨城市冲突检测）

    触发条件:
    - B1只选了一个城市
    - B2文本里没有"城市:"格式

    处理方式:
    - 解析所有POI
    - 检测跨城市冲突：如果发现属于其他城市的POI，按城市分组
    - 无冲突时全部归到声明城市

    Args:
        city_seq: 城市序列（来自B1）
        route_text: 线路文本（来自B2）

    Returns:
        {城市名: [POI列表]} 字典（可能包含多个城市）
    """
    if len(city_seq) != 1:
        return {}

    city = city_seq[0]
    t = str(route_text) if route_text is not None else ""
    t = t.replace("\r", "\n")

    # ===== 统一分隔符 =====
    t = t.replace("；", ";")
    t = re.sub(r"[\n;]+", "、", t)  # 换行和分号 -> 顿号
    t = t.replace("->", "->")

    # ===== POI切分 =====
    pois = _split_poi_sequence(t)

    if not pois:
        return {}

    # 去重保序
    seen = set()
    dedup = []
    for x in pois:
        if x and x not in seen:
            seen.add(x)
            dedup.append(x)

    # ===== 跨城市冲突检测 =====
    conflicts = _detect_cross_city_pois(dedup, city)

    if not conflicts:
        # 无冲突，全部归到声明城市
        return {city: dedup}

    # 有冲突：按城市分组
    result: Dict[str, List[str]] = {}
    conflict_cities = {poi: c for poi, c in conflicts}

    for poi in dedup:
        poi_city = conflict_cities.get(poi, city)  # 默认归到声明城市
        result.setdefault(poi_city, []).append(poi)

    return result

# =====================================================================
# 构建POI扁平序列（跨城市合并）
# =====================================================================

def build_poi_sequence(city_seq: List[str], city2poi: Dict[str, List[str]]) -> List[str]:
    """
    按城市序列构建扁平POI序列

    Args:
        city_seq: 城市顺序列表（来自B1）
        city2poi: 城市->POI映射（来自parse_city_poi_blocks）

    Returns:
        扁平POI序列（保持跨城市游玩顺序）
    """
    seq: List[str] = []
    for c in city_seq:
        seq.extend(city2poi.get(c, []))

    # 整体去重保序
    seen = set()
    out = []
    for p in seq:
        if p and p not in seen:
            seen.add(p)
            out.append(p)

    return out

# =====================================================================
# 结果数据结构
# =====================================================================

@dataclass
class RouteParseResult:
    """
    路线解析结果（v2.1 结构化输出 - 增加warnings）

    Attributes:
        city_seq: 城市序列（有序）
        city2poi: 城市->POI映射 {城市名: [POI列表]}
        poi_seq: 扁平POI序列（跨城市合并，按游玩顺序）
        route_segments: 结构化段落（供后续分析） [{"city": "南京", "pois": [...]}, ...]
        parse_warnings: 解析警告列表（用于调试和质量评估）
    """
    city_seq: List[str] = field(default_factory=list)
    city2poi: Dict[str, List[str]] = field(default_factory=dict)
    poi_seq: List[str] = field(default_factory=list)
    route_segments: List[Dict[str, any]] = field(default_factory=list)
    parse_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, any]:
        """转换为字典（方便序列化）"""
        return {
            "cities_seq": self.city_seq,
            "route_segments": self.route_segments,
            "route_pois_flat": self.poi_seq,
            "parse_warnings": self.parse_warnings,
        }

# =====================================================================
# 主函数：完整路线解析
# =====================================================================

def parse_route(city_seq_raw: str, route_text_raw: str) -> RouteParseResult:
    """
    完整路线解析（v2.1 主入口 - 修复逻辑漏洞）

    流程:
    1. 解析城市序列（B1题）
    2. 解析分城市POI块（B2题）
    3. 规则R1: 如果city_seq为空但city2poi有数据，从city2poi提取城市序列
    4. 规则R2: 多城市但无城市段时，尝试按段落数对齐分配
    5. 单城市回退（如果city2poi仍为空）
    6. 构建扁平POI序列
    7. 构建结构化段落

    Args:
        city_seq_raw: B1原始答案（城市序列）
        route_text_raw: B2原始答案（线路文本）

    Returns:
        RouteParseResult对象（增加parse_warnings字段）
    """
    res = RouteParseResult()
    parse_warnings = []

    # 步骤1: 解析城市序列
    res.city_seq = split_city_sequence(city_seq_raw)

    # 步骤2: 解析城市POI块
    res.city2poi = parse_city_poi_blocks(route_text_raw)

    # ===== 规则R0: 旧版问卷无城市序列，且B2/C1只是POI顺序 =====
    # 注意：新问卷（江苏）都有C1城市字段，不应触发此规则
    # 旧问卷（南京）的城市应该已经通过survey_wjx_adapter的DEFAULT_CITY设置
    if not res.city_seq and not res.city2poi:
        route_text = str(route_text_raw) if route_text_raw else ""
        if route_text.strip():
            # 如果到这里还没有城市，说明数据有问题，记录警告但不设置默认城市
            parse_warnings.append("R0: 缺失城市序列且无城市段标记，无法解析路线（请检查问卷数据）")

    # ===== 规则R1: city_seq为空但city2poi有数据 =====
    if not res.city_seq and res.city2poi:
        # 从city2poi提取城市序列（保持文本出现顺序）
        res.city_seq = list(res.city2poi.keys())
        parse_warnings.append(f"R1: B1城市序列缺失，从B2提取到{len(res.city_seq)}个城市")

    # ===== 规则R2: 多城市但无城市段标记时的fallback =====
    if len(res.city_seq) > 1 and not res.city2poi:
        # 尝试按段落对齐分配
        route_text = str(route_text_raw) if route_text_raw else ""
        route_text = route_text.replace("\r", "\n")
        route_text = route_text.replace("；", ";")

        # 按分号/换行切段
        segments = [s.strip() for s in re.split(r"[;\n]+", route_text) if s.strip()]

        if len(segments) == len(res.city_seq):
            # 段落数匹配城市数，按顺序对齐
            for city, seg_text in zip(res.city_seq, segments):
                pois = _split_poi_sequence(seg_text)
                if pois:
                    res.city2poi[city] = pois
            parse_warnings.append(f"R2: 多城市无段标记，按{len(segments)}段对齐分配成功")
        else:
            # 段落数不匹配，全部归到第一个城市并warning
            all_pois = []
            for seg_text in segments:
                pois = _split_poi_sequence(seg_text)
                all_pois.extend(pois)
            if all_pois:
                res.city2poi[res.city_seq[0]] = all_pois
            parse_warnings.append(
                f"R2-fallback: 多城市({len(res.city_seq)})但段数不匹配({len(segments)}),"
                f"全部{len(all_pois)}个POI归到{res.city_seq[0]}"
            )

    # 步骤3: 单城市回退（如果city2poi仍为空）
    if not res.city2poi and len(res.city_seq) == 1:
        res.city2poi = fallback_single_city(res.city_seq, route_text_raw)
        if res.city2poi:
            declared_city = res.city_seq[0]
            fallback_cities = list(res.city2poi.keys())
            total_pois = sum(len(v) for v in res.city2poi.values())

            if len(fallback_cities) > 1:
                # 检测到跨城市冲突，更新city_seq
                extra_cities = [c for c in fallback_cities if c != declared_city]
                res.city_seq = [declared_city] + extra_cities
                parse_warnings.append(
                    f"cross_city_conflict: B1声明{declared_city}，"
                    f"但检测到跨城市POI归属{extra_cities}，"
                    f"共{total_pois}个POI已按城市分组"
                )
            else:
                parse_warnings.append(
                    f"单城市回退成功，解析到{total_pois}个POI"
                )

    # 步骤4: 构建扁平POI序列
    res.poi_seq = build_poi_sequence(res.city_seq, res.city2poi)

    # 步骤5: 构建结构化段落
    res.route_segments = []
    for city in res.city_seq:
        pois = res.city2poi.get(city, [])
        if pois:
            res.route_segments.append({
                "city": city,
                "pois": pois
            })

    # 记录警告（如果有）
    if parse_warnings:
        res.parse_warnings = parse_warnings

    return res

# =====================================================================
# 调试辅助函数
# =====================================================================

def parse_route_debug(city_seq_raw: str, route_text_raw: str) -> str:
    """
    调试模式：返回详细解析报告

    Args:
        city_seq_raw: B1原始答案
        route_text_raw: B2原始答案

    Returns:
        多行文本报告
    """
    res = parse_route(city_seq_raw, route_text_raw)

    lines = []
    lines.append("=" * 60)
    lines.append("路线解析调试报告")
    lines.append("=" * 60)
    lines.append(f"输入B1（城市序列）: {city_seq_raw}")
    lines.append(f"输入B2（线路文本）: {route_text_raw}")
    lines.append("")
    lines.append(f"解析结果:")
    lines.append(f"  城市数: {len(res.city_seq)}")
    lines.append(f"  城市列表: {res.city_seq}")
    lines.append(f"  POI总数: {len(res.poi_seq)}")
    lines.append("")

    for seg in res.route_segments:
        lines.append(f"  {seg['city']}: {len(seg['pois'])}个POI")
        for poi in seg['pois']:
            lines.append(f"    - {poi}")

    lines.append("")
    lines.append(f"扁平序列: {' -> '.join(res.poi_seq)}")
    lines.append("=" * 60)

    return "\n".join(lines)
