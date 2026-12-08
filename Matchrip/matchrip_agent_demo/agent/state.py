# -*- coding: utf-8 -*-
"""
Agent 状态定义
"""
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class AgentState:
    """工作流智能体的全局状态"""
    # 用户输入
    raw_user_input: str = ""
    # 解析后的结构化需求
    parsed_request: Dict[str, Any] = field(default_factory=dict)
    # 缺失字段
    missing_slots: List[str] = field(default_factory=list)
    # 当前偏好状态（ui_input 格式）
    current_preference: Dict[str, Any] = field(default_factory=dict)
    # 标准 profile dict
    current_profile: Dict[str, Any] = field(default_factory=dict)
    # 当前路线结果
    current_route: Dict[str, Any] = field(default_factory=dict)
    # 历史候选路线（用于对比）
    candidate_routes: List[Dict[str, Any]] = field(default_factory=list)
    # 解释结果
    explanation: Dict[str, Any] = field(default_factory=dict)
    # 用户最新反馈
    last_feedback: str = ""
    # 当前动作类型
    action_type: str = ""  # route_request / clarify / adjust / compare / explain / greeting
    # 问卷画像（API 模式使用，替代 st.session_state）
    survey_profile: Dict[str, Any] = field(default_factory=dict)
    # 对话历史
    chat_history: List[Dict[str, str]] = field(default_factory=list)
    # 内部对象引用（不序列化）
    _user: Any = None
    _interest_vec: Any = None
