# -*- coding: utf-8 -*-
"""
NNU旅行社 - 供需匹配驱动的智能旅游路线推荐系统
主入口
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'matchrip_agent_demo'))

import streamlit as st
from ui.styles import CUSTOM_CSS
from ui.home_page import render_home
from ui.survey_page import render_survey
from ui.chat_page import render_chat
from ui.explain_page import render_explanation
from ui.poi_explorer_page import render_poi_explorer

st.set_page_config(
    page_title="NNU旅行社",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_store():
    from matchrip_agent_demo.services.artifact_loader import load_artifacts
    return load_artifacts()


def load_engine():
    from matchrip_agent_demo.agent.graph import MatchripAgent
    store = load_store()
    if 'chat_agent' not in st.session_state:
        st.session_state.chat_agent = MatchripAgent(store)
    return store, st.session_state.chat_agent


def _render_brand_header():
    assets_dir = Path(__file__).parent / 'assets'
    logo_path = None
    for ext in ['png', 'jpg', 'jpeg']:
        p = assets_dir / f'nnu_logo.{ext}'
        if p.exists():
            logo_path = p
            break

    if logo_path:
        import base64
        b64 = base64.b64encode(logo_path.read_bytes()).decode()
        mime = 'image/jpeg' if logo_path.suffix in ('.jpg', '.jpeg') else 'image/png'
        img_tag = f'<img src="data:{mime};base64,{b64}"/>'
    else:
        img_tag = '<div style="width:64px;height:64px;background:linear-gradient(135deg,#6366f1,#ec4899);border-radius:16px;display:flex;align-items:center;justify-content:center;color:white;font-size:1.5rem;font-weight:700;">NNU</div>'

    st.markdown(f"""
    <div class="brand-header">
        {img_tag}
        <div class="brand-text">
            <h1>NNU旅行社 <span class="agent-badge"><span class="pulse-dot"></span> AI AGENT</span></h1>
            <p>懂你的智能旅行规划助手 · 供需匹配驱动的个性化推荐</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


PAGES = {
    '🏠 首页': 'home',
    '📋 旅行偏好调查': 'survey',
    '💬 智能推荐': 'chat',
    '📊 推荐解释': 'explain',
    '🗺️ 景点探索': 'poi_explorer',
}


def main():
    store, agent = load_engine()
    _render_brand_header()

    # 处理首页场景跳转
    if 'nav_page' in st.session_state:
        target = st.session_state.pop('nav_page')
        st.session_state['_page_key'] = target

    with st.sidebar:
        st.markdown("### 导航")
        for label, key in PAGES.items():
            if st.button(label, key=f"nav_{label}", use_container_width=True):
                st.session_state['_page_key'] = key
                st.rerun()

    current = st.session_state.get('_page_key', 'home')

    if current == 'home':
        render_home(store)
    elif current == 'survey':
        render_survey()
    elif current == 'chat':
        render_chat(store, agent)
    elif current == 'explain':
        render_explanation(store)
    elif current == 'poi_explorer':
        render_poi_explorer(store)


if __name__ == '__main__':
    main()
