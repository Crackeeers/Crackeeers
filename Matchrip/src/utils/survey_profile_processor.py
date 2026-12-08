# -*- coding: utf-8 -*-
"""
问卷Profile处理器

功能：
1. 读取问卷星导出的xlsx文件
2. 输出标准化的profile字典（给4个游客侧编码器用）
3. 输出解析后的路线结果（给真实路线训练/评估用）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np

from src.utils.survey_wjx_adapter import detect_wjx_columns, row_to_profile, pass_attention_check
from src.utils.survey_route_parser import parse_route, RouteParseResult


def load_wjx_profiles_and_routes(
    xlsx_path: str,
    *,
    id_col: str = "序号",
    skip_attention_check: bool = False,
    verbose: bool = True
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, RouteParseResult], List[Tuple[str, str]]]:
    """
    读取问卷星导出的xlsx文件，返回：

    Args:
        xlsx_path: xlsx文件路径
        id_col: 用户ID列名，默认"序号"
        skip_attention_check: 是否跳过注意力检查题
        verbose: 是否打印统计信息

    Returns:
        profiles_by_uid: {uid: profile_dict} - 标准化profile字典，给survey_v_encoder使用
        routes_by_uid: {uid: RouteParseResult} - 解析后的路线结果
        bad_rows: [(uid, reason)] - 被剔除的行
    """
    df = pd.read_excel(xlsx_path)

    if id_col not in df.columns:
        # 兜底：用行号
        df[id_col] = range(1, len(df) + 1)
        if verbose:
            print(f"  [INFO] 未找到'{id_col}'列，使用行号作为ID")

    colmap = detect_wjx_columns(df)

    profiles_by_uid: Dict[str, Dict[str, Any]] = {}
    routes_by_uid: Dict[str, RouteParseResult] = {}
    bad_rows: List[Tuple[str, str]] = []

    for _, r in df.iterrows():
        uid = str(r.get(id_col)).strip()
        row = r.to_dict()

        # 注意力检查
        if not skip_attention_check and not pass_attention_check(row, colmap):
            bad_rows.append((uid, "attention_check_fail"))
            continue

        profile, route_payload = row_to_profile(row, colmap)
        route_res = parse_route(
            route_payload.get("city_seq_raw"),
            route_payload.get("route_text_raw")
        )

        profiles_by_uid[uid] = profile
        routes_by_uid[uid] = route_res

    if verbose:
        print(f"[OK] WJX样本: {len(df)}  可用: {len(profiles_by_uid)}  剔除: {len(bad_rows)}")

        # 统计路线解析情况
        valid_routes = sum(1 for r in routes_by_uid.values() if len(r.poi_seq) >= 2)
        avg_poi_count = np.mean([len(r.poi_seq) for r in routes_by_uid.values()]) if routes_by_uid else 0
        print(f"  有效路线(>=2 POI): {valid_routes}  平均景点数: {avg_poi_count:.1f}")

        # 统计城市分布
        city_counts: Dict[str, int] = {}
        for r in routes_by_uid.values():
            for c in r.city_seq:
                city_counts[c] = city_counts.get(c, 0) + 1
        if city_counts:
            top_cities = sorted(city_counts.items(), key=lambda x: -x[1])[:5]
            print(f"  城市分布(Top5): {dict(top_cities)}")

    return profiles_by_uid, routes_by_uid, bad_rows


def get_profile_stats(profiles: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    统计profile字段覆盖情况

    Returns:
        统计信息字典
    """
    if not profiles:
        return {"total": 0}

    all_keys: set = set()
    key_counts: Dict[str, int] = {}

    for profile in profiles.values():
        for k in profile.keys():
            all_keys.add(k)
            key_counts[k] = key_counts.get(k, 0) + 1

    total = len(profiles)
    coverage = {k: v / total for k, v in key_counts.items()}

    return {
        "total": total,
        "all_keys": sorted(all_keys),
        "key_counts": key_counts,
        "coverage": coverage
    }


def print_profile_summary(profiles: Dict[str, Dict[str, Any]], routes: Dict[str, RouteParseResult]):
    """打印profile和路线的详细汇总"""
    stats = get_profile_stats(profiles)

    print("\n" + "="*60)
    print("问卷Profile汇总")
    print("="*60)
    print(f"总样本数: {stats['total']}")

    print("\n字段覆盖率:")
    for k, v in sorted(stats.get('coverage', {}).items(), key=lambda x: -x[1]):
        bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
        print(f"  {k:30s} {bar} {v*100:5.1f}%")

    print("\n" + "-"*60)
    print("路线解析汇总")
    print("-"*60)

    # 路线长度分布
    lengths = [len(r.poi_seq) for r in routes.values()]
    if lengths:
        print(f"路线长度: min={min(lengths)}, max={max(lengths)}, avg={np.mean(lengths):.1f}, median={np.median(lengths):.1f}")

        # 长度分布直方图
        bins = [0, 1, 2, 3, 5, 10, 100]
        for i in range(len(bins)-1):
            count = sum(1 for l in lengths if bins[i] <= l < bins[i+1])
            pct = count / len(lengths) * 100
            print(f"  [{bins[i]:2d}-{bins[i+1]:2d}): {count:4d} ({pct:5.1f}%)")

    print("="*60)
