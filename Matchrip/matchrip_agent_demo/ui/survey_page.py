# -*- coding: utf-8 -*-
"""NNU旅行社 - 问卷采集页"""
import streamlit as st


def render_survey():
    """渲染问卷采集页，可跳过"""

    if st.session_state.get('survey_done'):
        st.success("已完成问卷，可前往「智能推荐」页面体验。")
        if st.button("重新填写"):
            st.session_state.survey_done = False
            st.session_state.survey_profile = {}
            st.rerun()
        return

    st.markdown("### 旅行偏好调查")
    st.markdown("填写以下问卷帮助我们更精准地推荐路线，也可以直接跳过。")

    # 跳过按钮
    if st.button("跳过问卷，直接开始"):
        st.session_state.survey_done = True
        st.session_state.survey_profile = {}
        st.rerun()
        return

    st.markdown("---")

    # ── A. 基本信息 ──
    st.markdown("#### A. 基本信息")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.radio("A1. 性别", ["男", "女"], horizontal=True)
    with col2:
        age = st.selectbox("A2. 年龄", [
            "25岁以下", "26-34岁", "35-44岁", "45-54岁", "55岁以上"
        ])
    with col3:
        edu = st.selectbox("A3. 最高学历", [
            "高中及以下", "大专", "本科", "硕士及以上"
        ])

    col4, col5 = st.columns(2)
    with col4:
        income = st.selectbox("A4. 个人月收入", [
            "3000以下", "3000-5000", "5001-8000",
            "8001-12000", "12001-20000", "20000以上"
        ])
    with col5:
        life_stage = st.selectbox("A6. 家庭/人生阶段", [
            "学生", "单身上班族", "已婚无孩",
            "已婚有幼儿", "已婚孩子已上学", "退休/空巢"
        ])

    # ── B. 个人价值观 ──
    st.markdown("---")
    st.markdown("#### B. 个人价值观")
    st.markdown("以下各方面对您有多重要？（1=完全不重要，5=非常重要）")

    sva_items = [
        ("受到尊重", "sva_respect"),
        ("与他人温暖的关系", "sva_warm_relation"),
        ("生活的乐趣与享受", "sva_enjoyment"),
        ("安全感", "sva_security"),
        ("归属感", "sva_belonging"),
        ("成就感", "sva_achievement"),
        ("兴奋/刺激", "sva_excitement"),
        ("自主性", "sva_autonomy"),
        ("便利性", "sva_convenience"),
        ("隐私性", "sva_privacy"),
    ]

    sva_vals = {}
    cols = st.columns(2)
    for i, (label, key) in enumerate(sva_items):
        with cols[i % 2]:
            sva_vals[key] = st.slider(label, 1, 5, 3, key=f"sva_{key}")

    # ── C. 出行行为 ──
    st.markdown("---")
    st.markdown("#### C. 出行行为")

    col1, col2 = st.columns(2)
    with col1:
        duration = st.selectbox("C3. 这次线路大概玩了多久", [
            "半天-1天", "2天1夜", "3天2夜", "4天以上"
        ])
    with col2:
        companion = st.multiselect("C4. 和谁一起去的（可多选）", [
            "独自", "伴侣", "家庭（含儿童）", "家庭（不含儿童）",
            "朋友/同学", "同事", "跟团/组织"
        ], default=["独自"])

    # ── D1. 出游动机 ──
    st.markdown("---")
    st.markdown("#### D1. 出游动机")
    st.markdown("您当时为什么想去旅游？（1=完全不符合，5=非常符合）")

    mot_items = [
        ("想放松一下、缓解压力", "mot_relax"),
        ("想找点新鲜感", "mot_novelty"),
        ("想看看历史文化、长见识", "mot_culture"),
        ("想和同伴一起玩、增进感情", "mot_bonding"),
        ("想打卡拍照、分享给别人看", "mot_photo"),
        ("想亲近自然、看看风景", "mot_nature"),
    ]

    mot_vals = {}
    cols = st.columns(2)
    for i, (label, key) in enumerate(mot_items):
        with cols[i % 2]:
            mot_vals[key] = st.slider(label, 1, 5, 3, key=f"mot_{key}")

    # ── D2. 线路偏好 ──
    st.markdown("---")
    st.markdown("#### D2. 线路偏好")
    st.markdown("您更看重线路的哪些特点？（1=完全不看重，5=非常看重）")

    pref_items = [
        ("人文/文化看点多", "pref_culture"),
        ("风景好、自然环境舒服", "pref_scenery"),
        ("好吃的多、当地特色强", "pref_food"),
        ("交通方便、走起来省事", "pref_transport"),
        ("整体花费比较划算", "pref_cost"),
        ("人不太挤、体验更舒服", "pref_not_crowded"),
    ]

    pref_vals = {}
    cols = st.columns(2)
    for i, (label, key) in enumerate(pref_items):
        with cols[i % 2]:
            pref_vals[key] = st.slider(label, 1, 5, 3, key=f"pref_{key}")

    # ── 提交 ──
    st.markdown("---")
    if st.button("提交问卷", type="primary"):
        profile = _build_profile(
            gender, age, edu, income, life_stage,
            duration, companion, sva_vals, mot_vals, pref_vals
        )
        st.session_state.survey_profile = profile
        st.session_state.survey_done = True
        st.success("问卷提交成功！请前往「智能推荐」页面体验。")
        st.rerun()


def _build_profile(gender, age, edu, income, life_stage,
                   duration, companion, sva_vals, mot_vals, pref_vals):
    """将问卷选项转为标准 profile dict"""
    gender_map = {"男": "male", "女": "female"}
    age_map = {
        "25岁以下": "le25", "26-34岁": "26_34", "35-44岁": "35_44",
        "45-54岁": "45_54", "55岁以上": "ge55",
    }
    dur_map = {
        "半天-1天": "half_day_1d", "2天1夜": "2d1n",
        "3天2夜": "3d2n", "4天以上": "ge4d",
    }
    comp_map = {
        "独自": "solo", "伴侣": "couple",
        "家庭（含儿童）": "family_with_kids",
        "家庭（不含儿童）": "family_no_kids",
        "朋友/同学": "friends", "同事": "colleagues",
        "跟团/组织": "tour_group",
    }

    comp_codes = [comp_map.get(c, "solo") for c in companion]
    comp_str = comp_codes[0] if len(comp_codes) == 1 else "、".join(comp_codes)

    p = {
        'A1_gender': gender_map.get(gender, 'male'),
        'A2_age': age_map.get(age, '26_34'),
        'B3_duration': dur_map.get(duration, '2d1n'),
        'B4_companion': comp_str,
    }

    # 价值观
    for key, val in sva_vals.items():
        p[f'C1_{key.replace("sva_", "")}'] = val

    # 动机
    p['D1_relax'] = mot_vals.get('mot_relax', 3)
    p['D1_novelty'] = mot_vals.get('mot_novelty', 3)
    p['D1_culture_learning'] = mot_vals.get('mot_culture', 3)
    p['D1_bonding'] = mot_vals.get('mot_bonding', 3)
    p['D1_photo_share'] = mot_vals.get('mot_photo', 3)
    p['D1_nature'] = mot_vals.get('mot_nature', 3)

    # 偏好
    p['D2_culture_sights'] = pref_vals.get('pref_culture', 3)
    p['D2_nature_scenery'] = pref_vals.get('pref_scenery', 3)
    p['D2_food_local'] = pref_vals.get('pref_food', 3)
    p['D2_transport_convenient'] = pref_vals.get('pref_transport', 3)
    p['D2_cost_effective'] = pref_vals.get('pref_cost', 3)
    p['D2_not_crowded'] = pref_vals.get('pref_not_crowded', 3)

    return p
