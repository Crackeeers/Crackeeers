# -*- coding: utf-8 -*-
"""NNU旅行社 - 用户画像馆"""
import streamlit as st
import numpy as np
import pandas as pd


# 维度中文名映射
DIM_LABELS = {
    'D1_relax': '放松休闲', 'D1_novelty': '新奇探索',
    'D1_culture_learning': '文化学习', 'D1_bonding': '情感联结',
    'D1_photo_share': '拍照分享', 'D1_nature': '亲近自然',
    'D2_culture_sights': '文化景点', 'D2_nature_scenery': '自然风景',
    'D2_food_local': '美食体验', 'D2_transport_convenient': '交通便利',
    'D2_cost_effective': '性价比', 'D2_not_crowded': '不拥挤',
}
RADAR_DIMS = list(DIM_LABELS.keys())

# 用户类型标签（基于真实聚类中心数据）
TYPE_INFO = {
    0: {'label': '自然休闲型', 'icon': '🌿', 'color': '#10b981',
        'desc': '偏好放松、亲近自然、情感联结，注重舒适体验'},
    1: {'label': '理性均衡型', 'icon': '⚖️', 'color': '#6366f1',
        'desc': '各维度偏好均衡，注重性价比和交通便利'},
    2: {'label': '热情全能型', 'icon': '🔥', 'color': '#ec4899',
        'desc': '所有维度都有强烈偏好，追求丰富多元的旅行体验'},
}


def render_persona_gallery(store):
    groups = store.persona_groups
    total = sum(group['count'] for group in groups.values())
    st.markdown(f"""
    <div class="welcome-card" style="padding:1.5rem 2rem;">
        <h3>🧑‍🤝‍🧑 用户画像馆</h3>
        <p>基于 <b>{total:,}</b> 份真实问卷，我们识别出 <b>{len(groups)}</b> 类典型游客画像。
        了解你属于哪一类，获得更精准的个性化推荐。</p>
    </div>
    """, unsafe_allow_html=True)

    if not groups:
        st.warning("用户画像数据未加载")
        return

    tab1, tab2, tab3 = st.tabs(["👥 三类画像", "🎯 测测你是哪类", "📊 供需匹配"])

    with tab1:
        _render_type_cards(store)
    with tab2:
        _render_matcher(store)
    with tab3:
        _render_sd_heatmap(store)


def _compute_centers(store):
    return {label: dict(zip(store.persona_dimensions, group['gallery_center']))
            for label, group in store.persona_groups.items()}


def _render_type_cards(store):
    centers = _compute_centers(store)
    counts = {label: group['count'] for label, group in store.persona_groups.items()}
    total = sum(counts.values())

    cols = st.columns(3)
    for i, col in enumerate(cols):
        if i not in TYPE_INFO:
            continue
        info = TYPE_INFO[i]
        center = centers.get(i, {})
        count = counts.get(i, 0)

        with col:
            st.markdown(f"""
            <div class="card" style="border-color:{info['color']};border-width:2px;">
                <div style="text-align:center;margin-bottom:1rem;">
                    <span style="font-size:3rem;">{info['icon']}</span>
                    <h4 style="color:{info['color']};margin:0.5rem 0 0.3rem;">{info['label']}</h4>
                    <span style="color:var(--text-muted);font-size:0.85rem;">{count} 人 ({count*100//total}%)</span>
                </div>
                <p style="text-align:center;font-size:0.9rem;">{info['desc']}</p>
            </div>
            """, unsafe_allow_html=True)

            # 偏好维度条形图
            dims_sorted = sorted(center.items(), key=lambda x: x[1], reverse=True)
            for dim_key, val in dims_sorted[:6]:
                label = DIM_LABELS.get(dim_key, dim_key)
                pct = val / 5.0
                st.progress(pct, text=f"{label}: {val:.1f}/5")


def _render_matcher(store):
    st.markdown("#### 拖动滑块，看看你最像哪类游客")

    centers = _compute_centers(store)
    user_vec = {}

    col1, col2 = st.columns(2)
    dims_list = list(DIM_LABELS.items())
    half = len(dims_list) // 2

    with col1:
        st.markdown("**出游动机**")
        for key, label in dims_list[:half]:
            user_vec[key] = st.slider(label, 1, 5, 3, key=f"pm_{key}")
    with col2:
        st.markdown("**线路偏好**")
        for key, label in dims_list[half:]:
            user_vec[key] = st.slider(label, 1, 5, 3, key=f"pm_{key}")

    # 计算余弦相似度
    u = np.array([user_vec[k] for k in RADAR_DIMS], dtype=float)
    best_type, best_sim = 0, -1
    sims = {}
    for ut, center in centers.items():
        c = np.array([center[k] for k in RADAR_DIMS], dtype=float)
        norm_u, norm_c = np.linalg.norm(u), np.linalg.norm(c)
        if norm_u > 0 and norm_c > 0:
            sim = float(np.dot(u, c) / (norm_u * norm_c))
        else:
            sim = 0.0
        sims[ut] = sim
        if sim > best_sim:
            best_sim = sim
            best_type = ut

    info = TYPE_INFO.get(best_type, TYPE_INFO[0])
    st.markdown(f"""
    <div class="card" style="border-color:{info['color']};text-align:center;padding:2rem;">
        <span style="font-size:4rem;">{info['icon']}</span>
        <h3 style="color:{info['color']};margin:0.5rem 0;">你最像：{info['label']}</h3>
        <p>匹配度：{best_sim:.1%}</p>
        <p style="color:var(--text-secondary);">{info['desc']}</p>
    </div>
    """, unsafe_allow_html=True)

    # 三类相似度对比
    st.markdown("**与三类画像的匹配度**")
    for ut in sorted(sims.keys()):
        ti = TYPE_INFO.get(ut, TYPE_INFO[0])
        st.progress(max(0, sims[ut]), text=f"{ti['icon']} {ti['label']}: {sims[ut]:.1%}")

    # 以此画像推荐按钮
    if st.button("🚀 以此画像获取推荐", type="primary"):
        profile = {}
        for key, val in user_vec.items():
            profile[key] = val
        st.session_state['survey_profile'] = profile
        st.session_state['matched_user_type'] = best_type
        st.success(f"已保存你的画像（{info['label']}），请前往「智能推荐」页面获取个性化路线！")


def _render_sd_heatmap(store):
    st.markdown("#### 供需匹配矩阵")
    st.caption("P(route_type | user_type)：该类游客选择该类路线的概率")

    hm = store.sd_heatmap
    if not hm or not hm.get('probability_matrix'):
        st.info("供需匹配数据未加载")
        return

    ut_labels = [TYPE_INFO.get(int(t), {}).get('label', f'类型{t}')
                 for t in hm['user_types']]
    rt_labels = [f"路线类型{t}" for t in hm['route_types']]

    # P 矩阵
    st.markdown("**概率矩阵 P**")
    df_p = pd.DataFrame(hm['probability_matrix'], index=ut_labels, columns=rt_labels)
    try:
        st.dataframe(
            df_p.style.background_gradient(cmap='YlGnBu', axis=None).format("{:.1%}"),
            use_container_width=True
        )
    except ImportError:
        st.dataframe(df_p.style.format("{:.1%}"), use_container_width=True)

    # Lift 矩阵
    if hm.get('lift_matrix'):
        st.markdown("**Lift 系数**（>1 表示偏好高于平均）")
        df_l = pd.DataFrame(hm['lift_matrix'], index=ut_labels, columns=rt_labels)
        try:
            st.dataframe(
                df_l.style.background_gradient(cmap='RdYlGn', axis=None).format("{:.2f}"),
                use_container_width=True
            )
        except ImportError:
            st.dataframe(df_l.style.format("{:.2f}"), use_container_width=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">📖 如何解读</div>
        <p>
        <b>概率矩阵 P</b>：每个格子表示该类游客选择该类路线的历史概率。<br/>
        <b>Lift 系数</b>：>1 说明该类游客比平均水平更偏好这类路线；<1 说明偏好低于平均。<br/>
        Agent 会根据你的画像类型，优先推荐 Lift 最高的路线类型。
        </p>
    </div>
    """, unsafe_allow_html=True)
