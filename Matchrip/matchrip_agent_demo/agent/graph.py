# -*- coding: utf-8 -*-
"""
Agent 工作流图：受控对话式推荐智能体
用户输入直接丢给 DeepSeek 理解，一次性提取意图+参数
"""
import json
import re
from typing import Dict, Any
from .state import AgentState


class MatchripAgent:
    def __init__(self, store):
        self.store = store
        self.state = AgentState()

    def reset(self):
        self.state = AgentState()

    def process(self, user_input: str) -> Dict[str, Any]:
        self.state.raw_user_input = user_input
        self.state.chat_history.append({'role': 'user', 'content': user_input})

        # 简单问候
        if len(user_input.strip()) <= 10 and any(
            p in user_input.lower() for p in ['你好', '您好', 'hello', 'hi', '嗨']
        ):
            result = self._handle_greeting()
        else:
            # 所有其他输入：直接让 LLM 理解
            result = self._handle_smart(user_input)

        self.state.chat_history.append({
            'role': 'assistant', 'content': result['response_text']
        })
        return result

    def _handle_greeting(self) -> Dict:
        return {
            'response_text': (
                "你好！我是你的 AI 旅行规划 Agent 🤖\n\n"
                "告诉我你想怎么玩，比如：\n"
                "- 「我想在南京玩一天，喜欢文化和美食」\n"
                "- 「帮我推荐苏州5个景点，预算500」\n"
                "- 「想带孩子去无锡玩，轻松一点的」\n\n"
                "请告诉我你的需求吧！"
            ),
            'route': None, 'explanation': None,
            'comparison': None, 'action': 'greeting',
        }

    def _handle_smart(self, text: str) -> Dict:
        """把用户的话直接丢给 DeepSeek 理解，提取全部参数"""
        from ..services.profile_service import build_profile_from_ui, build_synthetic_user
        from ..tools.generate_route import generate_route_tool
        from ..tools.explain_route import explain_route_tool
        from ..tools.parse_user_request import request_to_profile

        has_route = bool(self.state.current_route)
        parsed = self._llm_understand(text, has_route)

        # 如果 LLM 判断是解释请求
        if parsed.get('_intent') == 'explain' and has_route:
            return self._handle_explain()
        if parsed.get('_intent') == 'compare' and has_route:
            return self._handle_compare()

        # 如果是调整，合并之前的参数（保留新的 _thinking/_reply/_intent）
        if parsed.get('_intent') == 'adjust' and self.state.parsed_request:
            new_meta = {k: v for k, v in parsed.items() if k.startswith('_')}
            old = dict(self.state.parsed_request)
            for k, v in parsed.items():
                if k.startswith('_'):
                    continue
                if v is not None:
                    old[k] = v
            parsed = old
            parsed.update(new_meta)

        self.state.parsed_request = parsed

        # 构建 profile
        survey = self._get_survey_profile()
        ui_input = request_to_profile(parsed)
        ui_input = self._merge_survey_into_ui_input(ui_input, survey)
        self.state.current_preference = ui_input

        profile = build_profile_from_ui(ui_input)
        self.state.current_profile = profile

        user, interest_vec = build_synthetic_user(self.store, profile)
        self.state._user = user
        self.state._interest_vec = interest_vec
        # 生成路线
        route_display = generate_route_tool(
            self.store, parsed, profile,
            user=user, interest_vec=interest_vec
        )
        self.state.current_route = route_display
        if len(self.state.candidate_routes) >= 3:
            self.state.candidate_routes.pop(0)
        self.state.candidate_routes.append(route_display)

        # 生成解释
        explanation = explain_route_tool(self.store, user, profile, route_display)
        self.state.explanation = explanation

        # 用 LLM 的自然语言回复（如果有），否则用模板
        llm_reply = parsed.get('_reply', '')
        thinking = parsed.get('_thinking', '')
        if llm_reply:
            response = llm_reply + "\n\n"
            response += self._format_route_brief(route_display)
        else:
            response = self._format_route_response(route_display, explanation, parsed)

        return {
            'response_text': response,
            'route': route_display,
            'explanation': explanation,
            'thinking': thinking,
            'comparison': None,
            'action': parsed.get('_intent', 'route_request'),
        }

    def _llm_understand(self, text: str, has_route: bool) -> Dict:
        """一次性让 DeepSeek 理解用户意图+提取参数+生成回复"""
        try:
            from ..services.llm_client import chat_json, is_available
            if not is_available():
                return self._rule_fallback(text)

            current_route_info = ""
            if has_route and self.state.current_route:
                r = self.state.current_route
                pois = r.get('pois', [])
                names = [p['name'] for p in pois]
                current_route_info = (
                    f"\n当前已推荐路线：{' → '.join(names)}"
                    f"\n景点数：{len(pois)}，总门票：¥{r.get('total_price', 0):.0f}"
                    f"\n途经城市：{'、'.join(r.get('cities', []))}"
                )

            # 构建问卷画像上下文
            survey_info = ""
            survey = self._get_survey_profile()
            if survey:
                parts = []
                g = survey.get('A1_gender', '')
                if g:
                    parts.append(f"性别: {'男' if g == 'male' else '女'}")
                a = survey.get('A2_age', '')
                age_map = {'le25': '25岁以下', '26_34': '26-34岁', '35_44': '35-44岁',
                           '45_54': '45-54岁', 'ge55': '55岁以上'}
                if a:
                    parts.append(f"年龄: {age_map.get(a, a)}")
                comp = survey.get('B4_companion', '')
                comp_map = {'solo': '独自', 'couple': '伴侣', 'family_with_kids': '亲子',
                            'family_no_kids': '家庭', 'friends': '朋友'}
                if comp:
                    parts.append(f"同伴: {comp_map.get(comp, comp)}")
                dur = survey.get('B3_duration', '')
                dur_map = {'half_day_1d': '半天-1天', '2d1n': '2天1夜',
                           '3d2n': '3天2夜', 'ge4d': '4天以上'}
                if dur:
                    parts.append(f"时长: {dur_map.get(dur, dur)}")
                mot_names = {'D1_relax': '放松', 'D1_novelty': '新奇', 'D1_culture_learning': '文化学习',
                             'D1_bonding': '情感联结', 'D1_photo_share': '拍照', 'D1_nature': '自然'}
                high_mots = [n for k, n in mot_names.items() if int(survey.get(k, 3)) >= 4]
                if high_mots:
                    parts.append(f"核心动机: {', '.join(high_mots)}")
                pref_names = {'D2_culture_sights': '文化景点', 'D2_nature_scenery': '自然风景',
                              'D2_food_local': '美食', 'D2_transport_convenient': '交通便利',
                              'D2_cost_effective': '性价比', 'D2_not_crowded': '不拥挤'}
                high_prefs = [n for k, n in pref_names.items() if int(survey.get(k, 3)) >= 4]
                if high_prefs:
                    parts.append(f"偏好: {', '.join(high_prefs)}")
                if parts:
                    survey_info = "\n用户已填写问卷画像：" + "；".join(parts)

            system = f"""你是一个江苏省旅游路线推荐智能体。用户会用自然语言和你对话。

你需要同时完成两件事：
1. 提取结构化参数（JSON）
2. 生成一句简短的自然语言回复（放在 _reply 字段）

当前状态：{'已有推荐路线' if has_route else '尚未生成路线'}{current_route_info}{survey_info}

严格输出 JSON，不要输出其他内容：
{{
  "_intent": "route_request/adjust/explain/compare/greeting",
  "_reply": "一句简短自然的中文回复，体现你理解了用户需求和偏好",
  "_thinking": "你的思考过程：分析用户说了什么、需要调整什么参数、为什么这样调整（2-3句话）",
  "city": "单个城市名(如'南京')或城市列表(如['南京','扬州'])或null",
  "max_pois": 景点个数上限或null,
  "exclude_pois": ["要排除的景点名列表"]或null,
  "duration": "half_day_1d/2d1n/3d2n/ge4d或null",
  "budget_total_max": 总预算数字或null,
  "budget_ticket_max": 门票预算数字或null,
  "single_poi_ticket_max": 单景点门票上限或null,
  "compact_route": true/false/null,
  "max_distance_km": 最大景点间距公里数或null,
  "companion": "solo/couple/family_with_kids/friends或null",
  "preferences": {{
    "culture": 1-5, "nature": 1-5, "food": 1-5,
    "photo": 1-5, "relax": 1-5, "not_crowded": 1-5,
    "budget_sensitive": 1-5
  }}
}}

关键规则：
- 如果用户说"根据我的偏好""按照问卷"等，用问卷画像中的偏好填充 preferences
- "推荐5个景点""5个就够""景点总个数为5""我要5个" → max_pois=5
- "不要XX""去掉XX""换掉XX" → exclude_pois=["XX"]，同时 _intent="adjust"
- "南京玩一天" → city="南京", duration="half_day_1d"
- "南京和扬州" → city=["南京","扬州"]
- "更便宜""太贵了" → _intent="adjust", budget_sensitive=5
- "景点之间近一点""紧凑""距离近""不要跑太远""集中一点" → compact_route=true, _intent="adjust"
- "景点之间距离不超过30公里" → max_distance_km=30, compact_route=true
- "为什么推荐" → _intent="explain"
- "对比一下" → _intent="compare"
- 如果已有路线，用户说"换""减少""只要N个""不要XX" → _intent="adjust"
- 如果没有路线，任何旅游需求 → _intent="route_request"
- preferences 默认3，用户明确提到或问卷中高分的才改
- _thinking 要真实反映你的分析过程
- _reply 要自然友好，体现你理解了用户的偏好
"""
            # 传最近6轮对话历史（排除最后一条，因为当前输入已在 process() 中 append）
            history = self.state.chat_history[:-1]
            recent_history = history[-6:] if len(history) > 0 else []
            result = chat_json(system, text, temperature=0.1, timeout=12,
                               history=recent_history)
            if result:
                result = self._patch_distance_keywords(result, text)
                return result
        except Exception as e:
            print(f"[agent] LLM understand failed: {e}")

        return self._rule_fallback(text)

    def _patch_distance_keywords(self, parsed: Dict, text: str) -> Dict:
        """关键词兜底：确保距离相关表达一定触发 compact_route"""
        import re
        distance_kws = ['近一点', '距离近', '紧凑', '集中', '不要太远', '不要跑太远',
                        '近些', '再近', '密集', '挨着', '相邻', '步行', '走路能到']
        if any(kw in text for kw in distance_kws):
            parsed['compact_route'] = True
            if parsed.get('_intent') not in ('explain', 'compare', 'greeting'):
                parsed['_intent'] = 'adjust'
        m = re.search(r'(\d+)\s*(?:公里|km|千米)', text)
        if m:
            parsed['max_distance_km'] = float(m.group(1))
            parsed['compact_route'] = True
        return parsed

    def _rule_fallback(self, text: str) -> Dict:
        """规则引擎 fallback"""
        from ..tools.parse_user_request import parse_user_request
        survey = self._get_survey_profile()
        parsed = parse_user_request(text, survey_profile=survey)
        if self.state.current_route:
            parsed['_intent'] = 'adjust'
            parsed['_thinking'] = f'用户说"{text}"，识别为路线调整请求。正在根据新约束重新生成路线。'
        else:
            parsed['_intent'] = 'route_request'
            parsed['_thinking'] = f'用户说"{text}"，正在解析城市、景点数、预算等参数，匹配用户画像生成路线。'
        return parsed

    def set_survey_profile(self, profile: dict):
        self.state.survey_profile = profile

    def _get_survey_profile(self):
        if self.state.survey_profile:
            return self.state.survey_profile
        try:
            import streamlit as st
            return st.session_state.get('survey_profile', {})
        except Exception:
            return {}

    def _merge_survey_into_ui_input(self, ui_input: dict, survey: dict) -> dict:
        if not survey:
            return ui_input
        merged = dict(ui_input)
        survey_to_ui = {
            'A1_gender': ('gender', {'male': '男', 'female': '女'}),
            'A2_age': ('age', {'le25': '≤25', '26_34': '26-34',
                               '35_44': '35-44', '45_54': '45-54', 'ge55': '≥55'}),
            'B3_duration': ('duration', None),
            'B4_companion': ('companion', None),
            # 价值观 B部分
            'C1_respect': ('sva_respect', None),
            'C1_warm_relation': ('sva_warm_relation', None),
            'C1_enjoyment': ('sva_enjoyment', None),
            'C1_security': ('sva_security', None),
            'C1_belonging': ('sva_belonging', None),
            'C1_achievement': ('sva_achievement', None),
            'C1_excitement': ('sva_excitement', None),
            'C1_autonomy': ('sva_autonomy', None),
            'C1_convenience': ('sva_convenience', None),
            'C1_privacy': ('sva_privacy', None),
            # 动机 D1
            'D1_relax': ('mot_relax', None),
            'D1_novelty': ('mot_novelty', None),
            'D1_culture_learning': ('mot_culture', None),
            'D1_bonding': ('mot_bonding', None),
            'D1_photo_share': ('mot_photo', None),
            'D1_nature': ('mot_nature', None),
            # 偏好 D2
            'D2_culture_sights': ('pref_culture', None),
            'D2_nature_scenery': ('pref_scenery', None),
            'D2_food_local': ('pref_food', None),
            'D2_transport_convenient': ('pref_transport', None),
            'D2_cost_effective': ('pref_cost', None),
            'D2_not_crowded': ('pref_not_crowded', None),
        }
        for survey_key, (ui_key, val_map) in survey_to_ui.items():
            survey_val = survey.get(survey_key)
            if survey_val is None:
                continue
            if ui_key.startswith('mot_') or ui_key.startswith('pref_') or ui_key.startswith('sva_'):
                current = int(merged.get(ui_key, 3))
                sv = int(survey_val)
                if current == 3 and sv != 3:
                    merged[ui_key] = sv
            else:
                current = merged.get(ui_key)
                default_vals = {'gender': '男', 'age': '26-34',
                                'companion': 'solo', 'duration': '2d1n'}
                if current == default_vals.get(ui_key):
                    if val_map:
                        merged[ui_key] = val_map.get(str(survey_val), str(survey_val))
                    else:
                        merged[ui_key] = survey_val
        return merged

    def _handle_explain(self) -> Dict:
        if not self.state.current_route or not self.state.explanation:
            return {
                'response_text': "还没有生成路线，请先告诉我你的旅游需求。",
                'route': None, 'explanation': None,
                'comparison': None, 'action': 'explain',
            }
        exp = self.state.explanation
        text = "**推荐解释**\n\n"
        text += f"**用户画像**: {exp.get('user_type_label', '未知')}\n"
        text += f"**路线类型**: {exp.get('route_type_label', '未知')}\n\n"
        text += f"**匹配原因**: {exp.get('matching_reason', '')}\n\n"
        key_pois = exp.get('key_pois', [])
        if key_pois:
            text += "**关键景点匹配**:\n"
            for kp in key_pois[:5]:
                text += f"- {kp['name']}（{kp['city']}）: {kp['reason']}\n"
        text += f"\n**总结**: {exp.get('summary', '')}"
        return {
            'response_text': text,
            'route': self.state.current_route,
            'explanation': exp,
            'comparison': None, 'action': 'explain',
        }

    def _handle_compare(self) -> Dict:
        from ..tools.compare_routes import compare_routes_tool
        if len(self.state.candidate_routes) < 2:
            return {
                'response_text': "需要至少两条路线才能对比。请先生成或调整路线。",
                'route': None, 'explanation': None,
                'comparison': None, 'action': 'compare',
            }
        route_a = self.state.candidate_routes[-2]
        route_b = self.state.candidate_routes[-1]
        comparison = compare_routes_tool(route_a, route_b)
        text = "**路线对比**\n\n"
        text += "| 维度 | 路线A | 路线B | 优势 |\n|---|---|---|---|\n"
        for d in comparison['dimensions']:
            text += f"| {d['dimension']} | {d['route_a']} | {d['route_b']} | {d['winner']} |\n"
        text += f"\n**建议**: {comparison['recommendation']}"
        return {
            'response_text': text,
            'route': self.state.current_route,
            'explanation': None,
            'comparison': comparison, 'action': 'compare',
        }

    def _format_route_brief(self, route: Dict) -> str:
        """简短路线摘要"""
        pois = route.get('pois', [])
        if not pois:
            return "抱歉，未能生成有效路线。"
        text = f"**推荐路线**（{len(pois)}个景点）：\n"
        text += " → ".join(p['name'] for p in pois) + "\n\n"
        text += f"- 总门票: ¥{route.get('total_price', 0):.0f}\n"
        text += f"- 途经城市: {'、'.join(route.get('cities', []))}\n"
        text += "\n你可以继续调整，比如「更便宜」「减少到3个」「为什么推荐这条」。"
        return text

    def _format_route_response(self, route: Dict, explanation: Dict, parsed: Dict) -> str:
        pois = route.get('pois', [])
        if not pois:
            return "抱歉，未能生成有效路线，请尝试调整需求。"
        text = f"为你推荐以下路线（{route.get('poi_count', 0)}个景点）：\n\n"
        text += "**推荐路线**: " + " → ".join(p['name'] for p in pois) + "\n\n"
        text += f"- 总门票: ¥{route.get('total_price', 0):.0f}\n"
        text += f"- 途经城市: {'、'.join(route.get('cities', []))}\n"
        rt_label = explanation.get('route_type_label', '')
        if rt_label:
            text += f"- 路线类型: {rt_label}\n"
        text += f"\n{explanation.get('summary', '')}\n"
        text += "\n你可以说「为什么推荐这条」查看详细解释，或说「更便宜/更轻松/更文化」调整偏好。"
        return text
