# -*- coding: utf-8 -*-
"""
Agent 意图路由器：优先用 DeepSeek LLM 识别意图，fallback 到规则引擎
"""
import re

_INTENT_SYSTEM = """你是一个旅游智能体的意图识别器。根据用户输入和当前状态，判断用户意图。

严格输出以下意图之一（只输出一个英文单词，不要输出任何其他内容）：

- greeting: 打招呼、问好
- route_request: 新的路线推荐请求（包含城市、偏好、预算等具体需求）
- adjust: 对当前路线不满意，要求调整（更便宜、更文化、减少景点、换城市等）
- explain: 询问推荐原因（为什么推荐这条路线）
- compare: 要求对比多条路线
- unknown: 无法判断

判断规则：
1. 如果用户在描述一个新的旅游需求（有城市、天数、偏好等），是 route_request
2. 如果已有路线，用户说"换""更""太多""减少""只要N个""景点总个数""不满意"等，是 adjust
3. 如果已有路线，用户问"为什么""怎么推荐的""理由"等，是 explain
4. 如果已有路线，用户说"对比""比较""哪个好"等，是 compare
5. 简短的问好是 greeting
"""


def detect_intent(text: str, has_current_route: bool = False) -> str:
    """检测用户意图，优先 LLM，fallback 规则"""
    text = text.strip()
    if not text:
        return 'unknown'

    # 简单问候直接规则判断，不浪费 API
    if len(text) <= 10 and any(p in text.lower() for p in ['你好', '您好', 'hello', 'hi', '嗨', '在吗']):
        return 'greeting'

    # 尝试 LLM
    result = _detect_with_llm(text, has_current_route)
    if result:
        return result

    # fallback 规则
    return _detect_with_rules(text, has_current_route)


def _detect_with_llm(text: str, has_current_route: bool) -> str:
    """用 DeepSeek 识别意图"""
    try:
        from matchrip_agent_demo.services.llm_client import chat_text, is_available
        if not is_available():
            return ''

        context = f"当前状态：{'已有推荐路线' if has_current_route else '尚未生成路线'}"
        user_msg = f"{context}\n用户输入：{text}"

        result = chat_text(_INTENT_SYSTEM, user_msg, temperature=0.0, timeout=8)
        if not result:
            return ''

        intent = result.strip().lower().replace('"', '').replace("'", '')
        valid = {'greeting', 'route_request', 'adjust', 'explain', 'compare', 'unknown'}
        if intent in valid:
            return intent

        # 模糊匹配
        for v in valid:
            if v in intent:
                return v
        return ''
    except Exception as e:
        print(f"[router] LLM intent failed: {e}")
        return ''


def _detect_with_rules(text: str, has_current_route: bool) -> str:
    """规则引擎 fallback"""
    EXPLAIN_KW = ['为什么', '原因', '解释', '怎么推荐', '依据', '理由', '凭什么', '为啥']
    COMPARE_KW = ['对比', '比较', '哪个好', '哪条好', '区别', '差异']
    ADJUST_KW = [
        '换', '更', '多一点', '少一点', '便宜', '贵', '轻松', '不累',
        '人少', '不挤', '重新', '再来', '不满意', '不喜欢', '太',
        '个景点', '个就够', '减少', '增加', '只要', '只去',
    ]
    ROUTE_KW = ['推荐', '路线', '旅游', '玩', '去哪', '行程', '安排', '线路', '出行', '旅行']

    if has_current_route and any(p in text for p in EXPLAIN_KW):
        return 'explain'
    if has_current_route and any(p in text for p in COMPARE_KW):
        return 'compare'
    if has_current_route and any(p in text for p in ADJUST_KW):
        return 'adjust'
    if any(p in text for p in ROUTE_KW):
        return 'route_request'
    if has_current_route and len(text) <= 20:
        return 'adjust'
    return 'route_request'
