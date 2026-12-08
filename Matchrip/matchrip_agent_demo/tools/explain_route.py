# -*- coding: utf-8 -*-
"""
Tool 3: 解释推荐路线
"""
from typing import Dict, Any


def explain_route_tool(store, user, profile: Dict, route_display: Dict) -> Dict[str, Any]:
    """
    解释为什么推荐这条路线

    Returns:
        explanation dict（包含用户类型、路线类型、匹配得分、偏好分析、关键POI等）
    """
    from ..services.explanation_service import build_explanation
    return build_explanation(store, user, profile, route_display)
