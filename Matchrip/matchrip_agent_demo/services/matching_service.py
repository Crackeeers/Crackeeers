# -*- coding: utf-8 -*-
"""
供需匹配服务：复用 sd_matching 的 P/Score 矩阵做推荐解释
"""
import numpy as np
from typing import Dict, Any, List, Optional


def get_top_route_types(store, user_type: int, top_k: int = 3) -> List[Dict]:
    """获取某用户类型的 top-k 推荐路线类型"""
    if store.P_matrix is None:
        return []
    ut_list = store.user_types_list
    rt_list = store.route_types_list
    if user_type not in ut_list:
        return []
    u_idx = ut_list.index(user_type)
    probs = store.P_matrix[u_idx]
    sorted_idx = np.argsort(probs)[::-1][:top_k]
    results = []
    for rank, ri in enumerate(sorted_idx):
        results.append({
            'rank': rank + 1,
            'route_type': int(rt_list[ri]),
            'probability': round(float(probs[ri]), 4),
            'lift': round(float(store.Lift_matrix[u_idx, ri]), 4) if store.Lift_matrix is not None else 0,
            'count': int(store.C_matrix[u_idx, ri]) if store.C_matrix is not None else 0,
        })
    return results


def get_matching_score(store, user_type: int, route_type: int) -> Dict[str, float]:
    """获取特定 (user_type, route_type) 的匹配得分"""
    ut_list = store.user_types_list
    rt_list = store.route_types_list
    if user_type not in ut_list or route_type not in rt_list:
        return {'probability': 0.0, 'lift': 0.0, 'score': 0.0}
    u_idx = ut_list.index(user_type)
    r_idx = rt_list.index(route_type)
    return {
        'probability': round(float(store.P_matrix[u_idx, r_idx]), 4),
        'lift': round(float(store.Lift_matrix[u_idx, r_idx]), 4) if store.Lift_matrix is not None else 0,
        'score': round(float(store.Score_matrix[u_idx, r_idx]), 4) if store.Score_matrix is not None else 0,
    }


def get_heatmap_data(store) -> Dict:
    """获取供需热力图数据（前端渲染用）"""
    return store.sd_heatmap
