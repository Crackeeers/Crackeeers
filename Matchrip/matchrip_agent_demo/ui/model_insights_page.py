# -*- coding: utf-8 -*-
"""NNU旅行社 - 模型洞察页"""
import streamlit as st
import pandas as pd
from pathlib import Path


ASSETS_DIR = Path(__file__).resolve().parent.parent / 'data' / 'demo_assets'
VIZ_DIR = ASSETS_DIR / 'audit_viz'
DATA_DIR = ASSETS_DIR / 'audit_data'


def render_model_insights(store):
    st.markdown("""
    <div class="welcome-card" style="padding:1.5rem 2rem;">
        <h3>🔬 模型洞察</h3>
        <p>深入了解 MATCHRIP 模型的内部机制：<b>10 组编码器</b>如何协作，
        <b>58 个特征维度</b>各自贡献多少，供给侧和需求侧哪个更重要。</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "🏗️ 编码器贡献", "📊 58维排名", "⚖️ 供给 vs 需求"
    ])

    with tab1:
        _render_encoder_tab()
    with tab2:
        _render_ranking_tab()
    with tab3:
        _render_supply_demand_tab()


def _render_encoder_tab():
    st.markdown("#### 10 组编码器的 SHAP 贡献")
    st.caption("SHAP 值越高，该编码器组对推荐质量的贡献越大")

    fig1 = VIZ_DIR / 'fig1_group_shap_total.png'
    if fig1.exists():
        st.image(str(fig1), use_container_width=True)
    else:
        st.warning("fig1_group_shap_total.png 未找到")

    st.markdown("---")
    st.markdown("#### 消融实验：移除编码器后的性能变化")
    st.caption("ΔF1/ΔIntF1 < 0 表示移除后性能下降（该编码器有贡献）")

    fig2 = VIZ_DIR / 'fig2_group_ablation_delta.png'
    if fig2.exists():
        st.image(str(fig2), use_container_width=True)
    else:
        st.warning("fig2_group_ablation_delta.png 未找到")

    # 消融表格
    csv_path = DATA_DIR / 'full_ablation_summary.csv'
    if csv_path.exists():
        with st.expander("📋 消融实验详细数据"):
            df = pd.read_csv(csv_path)
            st.dataframe(df, use_container_width=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">📖 解读</div>
        <p>
        MATCHRIP 使用 <b>10 组编码器</b>（5 供给侧 + 5 需求侧）捕捉不同维度的信息：<br/>
        <b>供给侧</b>：地理(geo)、文化(culture)、产业(industry)、认知(cognition)、情感(emotion)<br/>
        <b>需求侧</b>：人口统计(demographic)、个人价值(personal_value)、行为(behavior)、动机(motive)、偏好(preference)<br/><br/>
        消融实验通过逐一移除编码器来验证其贡献——如果移除后性能下降，说明该编码器确实有用。
        </p>
    </div>
    """, unsafe_allow_html=True)


def _render_ranking_tab():
    st.markdown("#### 全部 58 个特征维度重要性排名")
    st.caption("基于 SHAP 分析，展示每个维度对推荐质量的贡献")

    fig3 = VIZ_DIR / 'fig3_all_58_dims_ranking.png'
    if fig3.exists():
        st.image(str(fig3), use_container_width=True)
    else:
        st.warning("fig3_all_58_dims_ranking.png 未找到")

    # SHAP 排名表格
    csv_path = DATA_DIR / 'shap_58_ranking_intf1.csv'
    if csv_path.exists():
        with st.expander("📋 58 维 SHAP 排名详细数据"):
            df = pd.read_csv(csv_path)
            st.dataframe(df, use_container_width=True, height=400)

    # SHAP beeswarm
    st.markdown("---")
    st.markdown("#### SHAP Beeswarm 图")
    st.caption("每个点代表一个样本，颜色表示特征值高低，位置表示对推荐的影响方向")

    fig_shap = VIZ_DIR / 'shap_58_summary_intf1.png'
    if fig_shap.exists():
        st.image(str(fig_shap), use_container_width=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">📖 解读</div>
        <p>
        58 个维度涵盖了景点的地理位置、文化属性、认知体验、情感体验，
        以及游客的人口统计、个人价值观、出游动机和线路偏好。<br/><br/>
        排名靠前的维度对推荐结果影响最大——这就是 Agent 理解你的方式。
        </p>
    </div>
    """, unsafe_allow_html=True)


def _render_supply_demand_tab():
    st.markdown("#### 供给侧 vs 需求侧贡献对比")
    st.caption("供给侧 = 景点属性（26维），需求侧 = 用户特征（32维）")

    fig5 = VIZ_DIR / 'fig5_supply_vs_demand.png'
    if fig5.exists():
        st.image(str(fig5), use_container_width=True)
    else:
        st.warning("fig5_supply_vs_demand.png 未找到")

    st.markdown("""
    <div class="card">
        <div class="card-title">📖 供需匹配的核心思想</div>
        <p>
        传统推荐系统只看用户偏好（需求侧），或只看景点属性（供给侧）。<br/><br/>
        MATCHRIP 的创新在于<b>同时建模供给和需求两侧</b>：<br/>
        • <b>供给侧 26 维</b>：景点的地理、文化、产业、认知、情感属性<br/>
        • <b>需求侧 32 维</b>：游客的人口统计、价值观、行为、动机、偏好<br/><br/>
        通过 10 组编码器分别编码，再在解码器中融合，实现真正的<b>供需匹配</b>。
        这就是为什么我们的 Agent 能"真正懂你"——它同时理解景点和游客。
        </p>
    </div>
    """, unsafe_allow_html=True)
