# -*- coding: utf-8 -*-
"""NNU旅行社 - 推荐解释页 v3 - Agent风格"""
import streamlit as st


def render_explanation(store):
    exp = st.session_state.get('current_explanation')
    if not exp:
        st.markdown("""
        <div class="welcome-card">
            <h3>📊 推荐解释</h3>
            <p>还没有生成推荐路线哦～请先到「智能推荐」页面告诉我你的旅行需求，
            生成路线后这里会展示详细的推荐理由分析。</p>
        </div>
        """, unsafe_allow_html=True)
        return

    # 用户画像 + 路线分析
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🧑 用户画像</div>
            <p><b>用户类型</b>: {exp.get('user_type_label', '未知')}</p>
            <p>系统根据你的偏好和行为特征，将你识别为此类型游客。
            同类型游客通常有相似的旅行风格和景点偏好。</p>
        </div>
        """, unsafe_allow_html=True)

        radar = exp.get('preference_radar', {})
        if radar:
            st.markdown("**你的偏好维度**")
            for dim, val in sorted(radar.items(), key=lambda x: x[1], reverse=True):
                st.progress(val / 5.0, text=f"{dim}: {'⭐' * val}")

    with col2:
        ms = exp.get('matching_score', {})
        prob = ms.get('probability', 0)
        lift = ms.get('lift', 0)
        lift_text = "高于平均" if lift > 1 else "接近平均" if lift > 0.8 else "低于平均"
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🛤️ 路线分析</div>
            <p><b>路线类型</b>: {exp.get('route_type_label', '未知')}</p>
            <p><b>匹配概率</b>: {prob:.1%}<br/>
            <b>Lift系数</b>: {lift:.2f}（{lift_text}）</p>
            <p>匹配概率表示你这类游客选择此类路线的历史概率，
            Lift系数>1说明你比一般游客更偏好这类路线。</p>
        </div>
        """, unsafe_allow_html=True)

    # 匹配原因
    st.markdown(f"""
    <div class="card">
        <div class="card-title">🔍 为什么推荐这条路线</div>
        <p>{exp.get('matching_reason', '')}</p>
    </div>
    """, unsafe_allow_html=True)

    # 关键景点
    key_pois = exp.get('key_pois', [])
    if key_pois:
        st.markdown("#### 🏛️ 关键景点匹配分析")
        for kp in key_pois:
            st.markdown(f"""
            <div class="poi-detail-card">
                <div class="poi-header">
                    <span class="poi-name">{kp['name']}</span>
                    <span style="color:#64748b;font-size:0.85rem">{kp['city']}</span>
                </div>
                <div class="poi-intro">{kp['reason']}</div>
            </div>
            """, unsafe_allow_html=True)

    # 总结
    st.success(f"📝 {exp.get('summary', '')}")

    # 供需热力图
    st.markdown("---")
    st.markdown("#### 📊 供需匹配矩阵 P(route_type | user_type)")
    st.caption("每个格子表示：该类型游客选择该类型路线的概率。颜色越深概率越高。")
    hm = store.sd_heatmap
    if hm and hm.get('probability_matrix'):
        import pandas as pd
        from matchrip_agent_demo.services.explanation_service import USER_TYPE_LABELS, ROUTE_TYPE_LABELS
        ut = [USER_TYPE_LABELS.get(t, f"类型{t}") for t in hm['user_types']]
        rt = [ROUTE_TYPE_LABELS.get(t, f"类型{t}") for t in hm['route_types']]
        df = pd.DataFrame(hm['probability_matrix'], index=ut, columns=rt)
        try:
            st.dataframe(
                df.style.background_gradient(cmap='YlGnBu', axis=None).format("{:.1%}"),
                use_container_width=True
            )
        except ImportError:
            st.dataframe(df.style.format("{:.1%}"), use_container_width=True)

    st.caption("© 南京师范大学 NNU旅行社团队 · MATCHRIP")
