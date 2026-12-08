# -*- coding: utf-8 -*-
"""NNU旅行社 - 全局样式 v5 - Editorial Glassmorphism"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700&family=Noto+Serif+SC:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&family=Noto+Sans+SC:wght@300;400;500;600;700&display=swap');

:root {
    --ink: #0f0e17;
    --ink-soft: #1a1932;
    --ink-card: rgba(255,255,255,0.06);
    --glass: rgba(255,255,255,0.08);
    --glass-border: rgba(255,255,255,0.12);
    --glass-hover: rgba(255,255,255,0.14);
    --gold: #f0c27a;
    --gold-light: #fceabb;
    --gold-dark: #d4a04a;
    --indigo: #818cf8;
    --indigo-deep: #6366f1;
    --rose: #fb7185;
    --emerald: #34d399;
    --text-primary: #f1f0f5;
    --text-body: #c4c3d0;
    --text-muted: #7a7890;
    --font-display: 'Playfair Display','Noto Serif SC',Georgia,serif;
    --font-body: 'Inter','Noto Sans SC',-apple-system,sans-serif;
    --r-sm: 10px; --r-md: 16px; --r-lg: 22px; --r-xl: 30px;
}

/* ── 全局背景 ── */
.stApp {
    font-family: var(--font-body);
    background: linear-gradient(160deg, #0f0e17 0%, #1a1040 40%, #0d1b2a 100%) !important;
    color: var(--text-body);
}
.stApp > header { background: transparent !important; }

/* Streamlit 默认元素覆盖 */
.stApp [data-testid="stSidebar"] {
    background: rgba(15,14,23,0.95) !important;
    border-right: 1px solid var(--glass-border) !important;
}
.stApp [data-testid="stSidebar"] * {
    color: var(--text-body) !important;
}
.stApp [data-testid="stSidebar"] button {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
    color: var(--text-primary) !important;
    transition: all 0.25s ease !important;
}
.stApp [data-testid="stSidebar"] button:hover {
    background: var(--glass-hover) !important;
    border-color: var(--gold) !important;
    box-shadow: 0 0 20px rgba(240,194,122,0.1) !important;
}
h1, h2, h3, h4, h5, h6 { color: var(--text-primary) !important; }
p, li, span, div { color: var(--text-body); }
.stMarkdown a { color: var(--indigo) !important; }

/* Streamlit 按钮 */
.stButton > button {
    background: linear-gradient(135deg, var(--indigo-deep), #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--r-md) !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.4) !important;
}

/* Streamlit 输入框 */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stTextArea textarea {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    color: var(--text-primary) !important;
    border-radius: var(--r-md) !important;
}
.stSlider > div > div > div { background: var(--indigo-deep) !important; }

/* Streamlit chat */
[data-testid="stChatMessage"] {
    background: var(--ink-card) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-lg) !important;
    backdrop-filter: blur(12px) !important;
}

/* ═══ 品牌栏 ═══ */
.brand-header {
    background: linear-gradient(135deg, rgba(99,102,241,0.3) 0%, rgba(124,58,237,0.2) 50%, rgba(236,72,153,0.15) 100%);
    backdrop-filter: blur(20px);
    border: 1px solid var(--glass-border);
    padding: 2rem 2.5rem;
    border-radius: var(--r-xl);
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    position: relative;
    overflow: hidden;
}
.brand-header::before {
    content: '';
    position: absolute;
    top: -80px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(240,194,122,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.brand-header::after {
    content: '';
    position: absolute;
    bottom: -100px; left: 20%;
    width: 400px; height: 200px;
    background: radial-gradient(ellipse, rgba(99,102,241,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.brand-header img {
    width: 64px; height: 64px;
    border-radius: 16px;
    border: 2px solid rgba(255,255,255,0.2);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.brand-header .brand-text { flex: 1; position: relative; z-index: 1; }
.brand-header .brand-text h1 {
    color: var(--text-primary) !important;
    font-family: var(--font-display);
    font-size: 1.8rem;
    margin: 0;
    font-weight: 600;
    letter-spacing: -0.5px;
    display: flex;
    align-items: center;
    gap: 0.8rem;
}
.brand-header .brand-text .agent-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: linear-gradient(135deg, rgba(240,194,122,0.25), rgba(240,194,122,0.1));
    border: 1px solid rgba(240,194,122,0.4);
    color: var(--gold-light);
    font-family: var(--font-body);
    font-size: 0.65rem;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.brand-header .brand-text .agent-badge .pulse-dot {
    width: 6px; height: 6px;
    background: var(--emerald);
    border-radius: 50%;
    animation: pulse 2s infinite;
    box-shadow: 0 0 8px rgba(52,211,153,0.6);
}
.brand-header .brand-text p {
    color: var(--text-muted) !important;
    font-size: 0.9rem;
    margin: 0.5rem 0 0 0;
    font-weight: 400;
    letter-spacing: 0.3px;
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.5; transform: scale(0.85); }
}

/* ═══ 欢迎卡片 ═══ */
.welcome-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.08) 0%, rgba(236,72,153,0.06) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-xl);
    padding: 3rem 3.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.welcome-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.02'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
    pointer-events: none;
}
.welcome-card::after {
    content: '';
    position: absolute;
    top: -30px; right: 40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(240,194,122,0.1) 0%, transparent 70%);
    pointer-events: none;
}
.welcome-card h3 {
    color: var(--text-primary) !important;
    font-family: var(--font-display);
    margin: 0 0 1.2rem 0;
    font-size: 1.6rem;
    font-weight: 600;
    position: relative;
}
.welcome-card p {
    color: var(--text-body) !important;
    line-height: 2;
    margin: 0;
    font-size: 1rem;
    position: relative;
}
.welcome-card b { color: var(--gold) !important; font-weight: 600; }
.welcome-card i {
    color: var(--indigo) !important;
    font-style: italic;
    font-weight: 400;
    opacity: 0.9;
}

/* ═══ 特色卡片网格 ═══ */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.5rem;
    margin: 2rem 0;
}
.feature-card {
    background: var(--glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-lg);
    padding: 2.2rem 1.8rem;
    text-align: center;
    transition: all 0.35s ease;
    position: relative;
    overflow: hidden;
}
.feature-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--indigo-deep), var(--gold), var(--rose));
    opacity: 0;
    transition: opacity 0.35s ease;
}
.feature-card:hover {
    background: var(--glass-hover);
    border-color: rgba(240,194,122,0.3);
    transform: translateY(-6px);
    box-shadow: 0 20px 60px rgba(0,0,0,0.3);
}
.feature-card:hover::before { opacity: 1; }
.feature-card .icon { font-size: 2.8rem; margin-bottom: 1rem; }
.feature-card h4 {
    color: var(--text-primary) !important;
    font-family: var(--font-display);
    font-size: 1.15rem;
    font-weight: 600;
    margin: 0 0 0.8rem 0;
}
.feature-card p {
    color: var(--text-muted) !important;
    font-size: 0.88rem;
    line-height: 1.7;
    margin: 0;
}

/* ═══ 通用卡片 ═══ */
.card {
    background: var(--glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-lg);
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
    transition: all 0.3s ease;
}
.card:hover {
    border-color: rgba(129,140,248,0.3);
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
}
.card-title {
    font-family: var(--font-display);
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.card p {
    color: var(--text-body) !important;
    line-height: 1.9;
    margin: 0.5rem 0;
}
.card b { color: var(--gold) !important; font-weight: 600; }

/* ═══ 路线流程条 ═══ */
.route-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    padding: 1rem 0;
}
.route-node {
    background: linear-gradient(135deg, var(--indigo-deep), #7c3aed);
    color: white;
    padding: 0.5rem 1.2rem;
    border-radius: 24px;
    font-size: 0.88rem;
    font-weight: 500;
    white-space: nowrap;
    box-shadow: 0 4px 16px rgba(99,102,241,0.35);
    border: 1px solid rgba(129,140,248,0.3);
}
.route-arrow { color: var(--text-muted); font-size: 1.2rem; }

/* ═══ 景点卡片 ═══ */
.poi-detail-card {
    background: var(--glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-md);
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: all 0.25s ease;
}
.poi-detail-card:hover {
    border-color: rgba(240,194,122,0.3);
    box-shadow: 0 8px 24px rgba(0,0,0,0.2);
    transform: translateY(-2px);
}
.poi-detail-card .poi-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.8rem;
}
.poi-detail-card .poi-name {
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 1.05rem;
    color: var(--text-primary) !important;
}
.poi-detail-card .poi-price-free {
    color: var(--emerald) !important;
    font-weight: 600;
    background: rgba(52,211,153,0.1);
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
}
.poi-detail-card .poi-price-paid {
    color: var(--gold) !important;
    font-weight: 600;
    background: rgba(240,194,122,0.1);
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
}
.poi-detail-card .poi-intro {
    color: var(--text-body) !important;
    font-size: 0.9rem;
    line-height: 1.7;
    margin: 0.5rem 0;
}
.poi-detail-card .poi-tags {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 0.8rem;
}
.poi-detail-card .poi-tag {
    background: rgba(129,140,248,0.12);
    color: var(--indigo) !important;
    padding: 0.25rem 0.7rem;
    border-radius: 12px;
    font-size: 0.78rem;
    border: 1px solid rgba(129,140,248,0.2);
    font-weight: 500;
}
.poi-detail-card .poi-tip {
    color: var(--text-muted) !important;
    font-size: 0.85rem;
    margin-top: 0.8rem;
    font-style: italic;
}

/* ═══ 指标行 ═══ */
.metric-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1rem;
    margin: 1.5rem 0;
}
.metric-box {
    background: var(--glass);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border);
    border-radius: var(--r-md);
    padding: 1.5rem 1rem;
    text-align: center;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.metric-box::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--indigo-deep), var(--gold));
    opacity: 0;
    transition: opacity 0.3s;
}
.metric-box:hover {
    border-color: rgba(240,194,122,0.3);
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.25);
}
.metric-box:hover::after { opacity: 1; }
.metric-box .mv {
    font-family: var(--font-display);
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--gold-light), var(--gold));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-box .ml {
    font-size: 0.78rem;
    color: var(--text-muted) !important;
    margin-top: 0.5rem;
    font-weight: 500;
    letter-spacing: 0.5px;
}

/* ═══ 约束标签 ═══ */
.constraint-tag {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 12px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 0.3rem 0.4rem 0.3rem 0;
    background: rgba(129,140,248,0.12);
    color: var(--indigo) !important;
    border: 1px solid rgba(129,140,248,0.2);
}

/* ═══ Agent 工作流程 ═══ */
.workflow-step {
    background: var(--glass);
    backdrop-filter: blur(8px);
    border-left: 3px solid var(--indigo-deep);
    padding: 1rem 1.5rem;
    margin: 0.8rem 0;
    border-radius: 0 var(--r-md) var(--r-md) 0;
    transition: all 0.3s ease;
}
.workflow-step:hover {
    border-left-color: var(--gold);
    background: var(--glass-hover);
    transform: translateX(6px);
}
.workflow-step .step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, var(--indigo-deep), #7c3aed);
    color: white;
    width: 26px; height: 26px;
    border-radius: 50%;
    font-size: 0.75rem;
    font-weight: 700;
    margin-right: 0.8rem;
    box-shadow: 0 2px 8px rgba(99,102,241,0.4);
}
.workflow-step .step-text {
    color: var(--text-body) !important;
    font-size: 0.93rem;
}

/* ═══ Agent 状态 ═══ */
.agent-status {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(52,211,153,0.1);
    border: 1px solid rgba(52,211,153,0.3);
    color: var(--emerald) !important;
    padding: 0.5rem 1.2rem;
    border-radius: 24px;
    font-size: 0.85rem;
    font-weight: 600;
    box-shadow: 0 4px 16px rgba(52,211,153,0.15);
}
.agent-status .dot {
    width: 8px; height: 8px;
    background: var(--emerald);
    border-radius: 50%;
    animation: pulse 2s infinite;
    box-shadow: 0 0 10px rgba(52,211,153,0.6);
}

/* ═══ Streamlit 杂项覆盖 ═══ */
.stCaption, [data-testid="stCaption"] {
    color: var(--text-muted) !important;
}
.stExpander {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
}
.stExpander summary, .stExpander [data-testid="stExpanderToggleDetails"] {
    color: var(--text-primary) !important;
}
[data-testid="stMetric"] {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--gold) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
}

/* 表格 */
.stDataFrame, [data-testid="stDataFrame"] {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-md) !important;
}

/* 滚动条 */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(255,255,255,0.1);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }

/* ═══ 动画 ═══ */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}
.welcome-card, .feature-card, .card, .metric-box {
    animation: fadeInUp 0.6s ease-out both;
}
.feature-card:nth-child(2) { animation-delay: 0.1s; }
.feature-card:nth-child(3) { animation-delay: 0.2s; }
.metric-box:nth-child(2) { animation-delay: 0.08s; }
.metric-box:nth-child(3) { animation-delay: 0.16s; }
.metric-box:nth-child(4) { animation-delay: 0.24s; }
.metric-box:nth-child(5) { animation-delay: 0.32s; }
</style>
"""
