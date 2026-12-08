# -*- coding: utf-8 -*-
"""NNU旅行社 - 首页 v4 - 清爽Agent风格"""
import streamlit as st


def render_home(store):
    survey_count = sum(group["count"] for group in store.persona_groups.values())
    # 欢迎语
    st.markdown("""
    <div class="welcome-card">
        <h3>👋 你好，我是你的AI旅行规划Agent</h3>
        <p>
        我来自<b>南京师范大学 NNU旅行社团队</b>，专注于江苏省的个性化旅游路线推荐。<br/>
        我的核心能力是<b>真正懂你</b>——通过<b>供需匹配</b>技术，理解你的旅行偏好，为你量身定制专属路线。<br/><br/>
        只需要用自然语言告诉我你想怎么玩，比如：<br/>
        <i>"我想在南京玩一天，喜欢文化和美食，门票预算100以内"</i>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Agent 状态
    st.markdown("""
    <div style="margin-bottom:2rem;">
        <span class="agent-status"><span class="dot"></span> Agent 在线 · 随时为你服务</span>
    </div>
    """, unsafe_allow_html=True)

    # 核心价值 - 3列网格
    st.markdown(f"""
    <div class="feature-grid">
        <div class="feature-card">
            <div class="icon">🧠</div>
            <h4>真正懂你</h4>
            <p>通过用户画像和偏好分析，识别你的旅行风格，匹配最适合你的路线类型</p>
        </div>
        <div class="feature-card">
            <div class="icon">🎯</div>
            <h4>个性化推荐</h4>
            <p>10编码器深度学习模型，从地理、文化、情感等多维度生成专属路线</p>
        </div>
        <div class="feature-card">
            <div class="icon">🤝</div>
            <h4>供需匹配</h4>
            <p>基于 {survey_count:,} 份真实问卷，构建P(路线|用户)概率矩阵，精准匹配你的需求</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Agent 能力详解
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <div class="card-title">💬 对话能力</div>
            <p>
            ✅ 自然语言意图识别<br/>
            ✅ 城市/预算/偏好参数抽取<br/>
            ✅ 多轮对话偏好调整<br/>
            ✅ 实时反馈重新规划
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">🔍 推荐能力</div>
            <p>
            ✅ 用户画像自动识别<br/>
            ✅ 供需概率矩阵匹配<br/>
            ✅ 硬约束满足性检查<br/>
            ✅ 多维度推荐解释
            </p>
        </div>
        """, unsafe_allow_html=True)

    # 数据规模
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box"><div class="mv">{len(store.poi_index)}</div><div class="ml">江苏省景点</div></div>
        <div class="metric-box"><div class="mv">{len(store.city_pois)}</div><div class="ml">覆盖城市</div></div>
        <div class="metric-box"><div class="mv">{survey_count:,}</div><div class="ml">真实问卷</div></div>
        <div class="metric-box"><div class="mv">{len(store.encoder_groups)}</div><div class="ml">编码器组</div></div>
        <div class="metric-box"><div class="mv">{store.q}</div><div class="ml">特征Token</div></div>
    </div>
    """, unsafe_allow_html=True)

    # Agent 工作流程
    st.markdown("""
    <div class="card">
        <div class="card-title">⚡ Agent 工作流程</div>
        <div class="workflow-step">
            <span class="step-num">1</span>
            <span class="step-text">解析你的自然语言需求 → 提取城市、预算、偏好等参数</span>
        </div>
        <div class="workflow-step">
            <span class="step-num">2</span>
            <span class="step-text">匹配用户画像 → 识别你属于哪类游客（文化型/休闲型/探索型等）</span>
        </div>
        <div class="workflow-step">
            <span class="step-num">3</span>
            <span class="step-text">供需矩阵查询 → 找到最适合你的路线类型（概率最高的匹配）</span>
        </div>
        <div class="workflow-step">
            <span class="step-num">4</span>
            <span class="step-text">模型推理生成 → Transformer-LSTM 生成候选路线</span>
        </div>
        <div class="workflow-step">
            <span class="step-num">5</span>
            <span class="step-text">硬约束过滤 → 确保满足预算、城市等限制</span>
        </div>
        <div class="workflow-step">
            <span class="step-num">6</span>
            <span class="step-text">生成推荐解释 → 告诉你为什么推荐这条路线</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 快速场景入口
    st.markdown("#### ⚡ 快速体验")
    scenarios = [
        ("🏛️ 南京文化一日游", "我想在南京玩一天，喜欢历史文化和博物馆，门票预算100以内"),
        ("🏡 苏州园林周末游", "推荐苏州两天的路线，想看园林和古镇，轻松一点"),
        ("🍜 扬州美食探索", "和朋友去扬州，喜欢美食和拍照，预算不限"),
    ]
    cols = st.columns(3)
    for i, (title, msg) in enumerate(scenarios):
        with cols[i]:
            if st.button(title, key=f"scenario_{i}", use_container_width=True):
                st.session_state['prefill_message'] = msg
                st.session_state['nav_page'] = 'chat'
                st.rerun()

    # 覆盖城市
    st.markdown("""
    <div class="card">
        <div class="card-title">🌟 覆盖城市</div>
        <p>南京 · 苏州 · 无锡 · 常州 · 镇江 · 扬州 · 泰州 · 南通 · 盐城 · 连云港 · 徐州 · 宿迁 · 淮安</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("© 南京师范大学 NNU旅行社团队 · MATCHRIP 供需匹配驱动的个性化推荐")
