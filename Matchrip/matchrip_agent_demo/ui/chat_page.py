# -*- coding: utf-8 -*-
"""NNU旅行社 - 对话推荐页 v2"""
import streamlit as st


def render_chat(store, agent):
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        st.session_state.current_route = None
        st.session_state.current_explanation = None
        agent.reset()
        # 开场白
        welcome = (
            "你好呀！我是你的 **AI旅行规划Agent** 🤖\n\n"
            "我来自南京师范大学 NNU旅行社团队，专门为你量身定制江苏省的旅游路线。\n\n"
            "我很懂你——只要告诉我你想怎么玩，我就能帮你规划出最合适的路线：\n"
            "- 「我想在南京玩一天，喜欢文化和美食，门票100以内」\n"
            "- 「推荐苏州两天的路线，带孩子，轻松一点」\n"
            "- 「和朋友去扬州，喜欢拍照和小吃」\n\n"
            "觉得不满意？随时跟我说「更便宜」「更文化」「为什么推荐」，我会重新帮你调整～"
        )
        st.session_state.messages.append({'role': 'assistant', 'content': welcome})

    survey_profile = st.session_state.get('survey_profile', {})
    if survey_profile and not st.session_state.get('_survey_injected'):
        agent.state.current_profile = survey_profile
        st.session_state._survey_injected = True

    # 侧边栏
    st.sidebar.markdown("### 💡 快捷调整")
    quick_map = {
        "💰 更便宜": "帮我换一个更便宜的路线",
        "🧘 更轻松": "我想要更轻松一点的路线",
        "🏛️ 更文化": "多一点文化历史景点",
        "🌿 更自然": "多一点自然风景",
        "📸 适合拍照": "推荐适合拍照打卡的路线",
        "🤫 人少一点": "换一个人少清静的路线",
    }
    quick_input = None
    cols = st.sidebar.columns(2)
    for i, (label, prompt) in enumerate(quick_map.items()):
        if cols[i % 2].button(label, key=f"q_{i}"):
            quick_input = prompt

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 当前约束")
    parsed = getattr(agent.state, 'parsed_request', {})
    has_any = False
    if parsed.get('city'):
        st.sidebar.markdown(f"🏙️ 城市: **{parsed['city']}**")
        has_any = True
    if parsed.get('max_pois'):
        st.sidebar.markdown(f"📍 景点数: **{parsed['max_pois']}个**")
        has_any = True
    if parsed.get('budget_ticket_max'):
        st.sidebar.markdown(f"🎫 门票上限: **¥{float(parsed['budget_ticket_max']):.0f}**")
        has_any = True
    if parsed.get('budget_total_max'):
        st.sidebar.markdown(f"💰 总预算: **¥{float(parsed['budget_total_max']):.0f}**")
        has_any = True
    if parsed.get('single_poi_ticket_max'):
        st.sidebar.markdown(f"🎟️ 单景点上限: **¥{float(parsed['single_poi_ticket_max']):.0f}**")
        has_any = True
    if parsed.get('companion'):
        comp_map = {'solo': '独自', 'couple': '伴侣', 'family_with_kids': '亲子',
                    'family_no_kids': '家庭', 'friends': '朋友', 'colleagues': '同事'}
        st.sidebar.markdown(f"👥 同伴: **{comp_map.get(parsed['companion'], parsed['companion'])}**")
        has_any = True
    if parsed.get('duration'):
        dur_map = {'half_day_1d': '半天-1天', '2d1n': '2天1夜',
                   '3d2n': '3天2夜', 'ge4d': '4天以上'}
        st.sidebar.markdown(f"⏱️ 时长: **{dur_map.get(parsed['duration'], parsed['duration'])}**")
        has_any = True
    if not has_any:
        st.sidebar.caption("暂无约束，输入需求后自动识别")

    # 聊天历史
    for msg in st.session_state.messages:
        avatar = "🧑" if msg['role'] == 'user' else "🗺️"
        with st.chat_message(msg['role'], avatar=avatar):
            st.markdown(msg['content'])

    # 输入
    prefill = st.session_state.pop('prefill_message', None)
    user_input = quick_input or prefill or st.chat_input("告诉我你想怎么玩...")

    # 路线卡片（只在没有新输入时显示历史路线）
    if st.session_state.current_route and not user_input:
        _render_route_card(st.session_state.current_route, key_suffix="hist")
    if user_input:
        st.session_state.messages.append({'role': 'user', 'content': user_input})
        with st.chat_message('user', avatar="🧑"):
            st.markdown(user_input)

        with st.spinner("正在为你规划路线..."):
            if survey_profile and not agent.state.current_profile:
                agent.state.current_preference = survey_profile
                agent.state.current_profile = survey_profile
            result = agent.process(user_input)

        resp = result['response_text']
        st.session_state.messages.append({'role': 'assistant', 'content': resp})
        with st.chat_message('assistant', avatar="🗺️"):
            st.markdown(resp)

        if result.get('route'):
            st.session_state.current_route = result['route']
            _render_route_card(result['route'], key_suffix="new")
        if result.get('explanation'):
            st.session_state.current_explanation = result['explanation']
        if result.get('comparison'):
            _render_comparison(result['comparison'])


def _render_route_card(route: dict, key_suffix="default"):
    pois = route.get('pois', [])
    if not pois:
        return

    st.markdown("---")

    # 流程条
    nodes = ""
    for i, p in enumerate(pois):
        nodes += f'<span class="route-node">{p["name"]}</span>'
        if i < len(pois) - 1:
            nodes += '<span class="route-arrow"> → </span>'
    st.markdown(f'<div class="route-flow">{nodes}</div>', unsafe_allow_html=True)

    # 指标 + 约束标签
    price = route.get('total_price', 0)
    cities = route.get('cities', [])
    constraint_html = ""
    if route.get('budget_ticket_max'):
        ok = price <= route['budget_ticket_max']
        color = "#38a169" if ok else "#e53e3e"
        constraint_html += (
            f'<span class="constraint-tag" style="background:{color}22;color:{color}">'
            f'🎫 门票上限 ¥{route["budget_ticket_max"]:.0f} '
            f'{"✓" if ok else "✗"}</span>'
        )

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box"><div class="mv">{route.get('poi_count',0)}</div><div class="ml">景点数</div></div>
        <div class="metric-box"><div class="mv">¥{price:.0f}</div><div class="ml">总门票</div></div>
        <div class="metric-box"><div class="mv">{len(cities)}</div><div class="ml">途经城市</div></div>
    </div>
    {constraint_html}
    """, unsafe_allow_html=True)

    # 地图
    try:
        from .map_component import build_route_map
        from streamlit_folium import st_folium
        with st.expander("🗺️ 查看路线地图", expanded=True):
            m = build_route_map(pois)
            st_folium(m, use_container_width=True, height=550, returned_objects=[], key=f"map_{key_suffix}")
    except ImportError:
        pass

    # 景点详情（带介绍）
    with st.expander("📍 查看景点详情", expanded=False):
        _render_poi_details(pois)


def _render_poi_details(pois):
    from matchrip_agent_demo.services.poi_intro_service import get_poi_intro
    for i, p in enumerate(pois):
        intro_data = get_poi_intro(
            p['name'], p.get('city', ''),
            p.get('culture', ''), p.get('price', 0)
        )
        price = p.get('price', 0)
        price_cls = "poi-price-free" if price == 0 else "poi-price-paid"
        price_text = "免费" if price == 0 else f"¥{price:.0f}"
        culture = p.get('culture', '').replace('Cultural Attribute=', '')[:20]

        tags_html = ""
        if culture:
            tags_html += f'<span class="poi-tag">{culture}</span>'
        grade = p.get('grade', '').replace('Scenic Spot Grade=', '')
        if grade and grade not in ('27', 'nan'):
            tags_html += f'<span class="poi-tag">{grade}</span>'
        if intro_data.get('best_season'):
            tags_html += f'<span class="poi-tag">🗓️ {intro_data["best_season"]}</span>'

        st.markdown(f"""
        <div class="poi-detail-card">
            <div class="poi-header">
                <span class="poi-name">{i+1}. {p['name']}</span>
                <span class="{price_cls}">{price_text}</span>
            </div>
            <div class="poi-intro">{intro_data.get('intro', '')}</div>
            <div class="poi-tags">{tags_html}</div>
            <div class="poi-tip">💡 {intro_data.get('tips', '')}</div>
        </div>
        """, unsafe_allow_html=True)


def _render_comparison(comparison: dict):
    st.markdown("---")
    st.markdown("#### 📊 路线对比")
    dims = comparison.get('dimensions', [])
    if dims:
        import pandas as pd
        df = pd.DataFrame(dims)
        st.dataframe(df, use_container_width=True)
    st.info(comparison.get('recommendation', ''))
