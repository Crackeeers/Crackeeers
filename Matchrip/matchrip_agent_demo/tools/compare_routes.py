# -*- coding: utf-8 -*-
"""
Tool 5: 对比两条候选路线
"""
from typing import Dict, Any, List


def compare_routes_tool(route_a: Dict[str, Any], route_b: Dict[str, Any],
                        explanation_a: Dict = None, explanation_b: Dict = None) -> Dict[str, Any]:
    """
    对比两条候选路线

    Returns:
        {
            'dimensions': [...],  # 对比维度列表
            'recommendation': str,  # 推荐建议
            'summary': str,
        }
    """
    dims = []

    # 预算对比
    pa = route_a.get('total_price', 0)
    pb = route_b.get('total_price', 0)
    dims.append({
        'dimension': '总门票',
        'route_a': f"¥{pa:.0f}",
        'route_b': f"¥{pb:.0f}",
        'winner': 'A' if pa < pb else ('B' if pb < pa else '平'),
    })

    # 景点数
    na = route_a.get('poi_count', 0)
    nb = route_b.get('poi_count', 0)
    dims.append({
        'dimension': '景点数量',
        'route_a': str(na),
        'route_b': str(nb),
        'winner': 'A' if na > nb else ('B' if nb > na else '平'),
    })

    # 城市覆盖
    ca = route_a.get('cities', [])
    cb = route_b.get('cities', [])
    dims.append({
        'dimension': '途经城市',
        'route_a': '、'.join(ca),
        'route_b': '、'.join(cb),
        'winner': '平',
    })

    # 路线类型
    rta = route_a.get('route_type')
    rtb = route_b.get('route_type')
    from ..services.explanation_service import ROUTE_TYPE_LABELS
    dims.append({
        'dimension': '路线类型',
        'route_a': ROUTE_TYPE_LABELS.get(rta, f"类型{rta}") if rta is not None else "未分类",
        'route_b': ROUTE_TYPE_LABELS.get(rtb, f"类型{rtb}") if rtb is not None else "未分类",
        'winner': '平',
    })

    # 文化性对比（统计文化类景点占比）
    culture_a = _culture_ratio(route_a)
    culture_b = _culture_ratio(route_b)
    dims.append({
        'dimension': '文化性',
        'route_a': f"{culture_a:.0%}",
        'route_b': f"{culture_b:.0%}",
        'winner': 'A' if culture_a > culture_b else ('B' if culture_b > culture_a else '平'),
    })

    # 推荐建议
    a_wins = sum(1 for d in dims if d['winner'] == 'A')
    b_wins = sum(1 for d in dims if d['winner'] == 'B')
    if a_wins > b_wins:
        rec = "路线A在更多维度上表现更优"
    elif b_wins > a_wins:
        rec = "路线B在更多维度上表现更优"
    else:
        rec = "两条路线各有优势，建议根据个人偏好选择"

    summary = f"路线A: {na}个景点, ¥{pa:.0f} | 路线B: {nb}个景点, ¥{pb:.0f}。{rec}。"

    return {
        'dimensions': dims,
        'recommendation': rec,
        'summary': summary,
    }


def _culture_ratio(route_display: Dict) -> float:
    """计算路线中文化类景点占比"""
    pois = route_display.get('pois', [])
    if not pois:
        return 0.0
    culture_keywords = ['历史', '人文', '文化', '红色', '文学', '民俗']
    count = sum(1 for p in pois if any(kw in str(p.get('culture', '')) for kw in culture_keywords))
    return count / len(pois)
