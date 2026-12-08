# -*- coding: utf-8 -*-
"""NNU旅行社 - 景点探索页"""
import streamlit as st
import json
from pathlib import Path


def render_poi_explorer(store):
    st.markdown("""
    <div class="welcome-card" style="padding:1.5rem 2rem;">
        <h3>🗺️ 景点探索</h3>
        <p>浏览江苏省 <b>595</b> 个景点，按城市、文化类型、价格筛选，找到你心仪的目的地。</p>
    </div>
    """, unsafe_allow_html=True)

    poi_index = store.poi_index

    # --- 筛选栏 ---
    col_city, col_culture, col_price, col_grade = st.columns(4)

    cities = sorted(set(p['city'] for p in poi_index))
    with col_city:
        sel_city = st.selectbox("城市", ["全部"] + cities)

    culture_types = ['历史人文', '市井烟火', '文学艺术', '民族民俗',
                     '现代都市', '科学技术', '红色教育', '自然生态']
    with col_culture:
        sel_culture = st.selectbox("文化类型", ["全部"] + culture_types)

    with col_price:
        price_range = st.slider("门票价格", 0, 300, (0, 300), step=10)

    grades = ['5A', '4A', '3A', '2A', '1A']
    with col_grade:
        sel_grade = st.selectbox("景区等级", ["全部"] + grades)

    # --- 筛选逻辑 ---
    filtered = poi_index
    if sel_city != "全部":
        filtered = [p for p in filtered if p['city'] == sel_city]
    if sel_culture != "全部":
        filtered = [p for p in filtered if sel_culture in p.get('culture', '')]
    filtered = [p for p in filtered if price_range[0] <= p.get('price', 0) <= price_range[1]]
    if sel_grade != "全部":
        filtered = [p for p in filtered if sel_grade in p.get('grade', '')]

    st.markdown(f"找到 **{len(filtered)}** 个景点")

    if not filtered:
        st.info("没有符合条件的景点，请调整筛选条件。")
        return

    # --- 地图视图 ---
    with st.expander("📍 地图视图", expanded=False):
        _render_map(filtered)

    # --- 卡片网格 ---
    page_size = 12
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page = st.number_input("页码", 1, total_pages, 1, key="poi_page") - 1
    page_pois = filtered[page * page_size: (page + 1) * page_size]

    for row_start in range(0, len(page_pois), 3):
        cols = st.columns(3)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx >= len(page_pois):
                break
            poi = page_pois[idx]
            with col:
                _render_poi_card(poi, store)


def _render_map(pois):
    try:
        import folium
        from streamlit_folium import st_folium

        valid = [p for p in pois if p.get('lat') and p.get('lon')]
        if not valid:
            st.warning("无有效坐标数据")
            return

        avg_lat = sum(p['lat'] for p in valid) / len(valid)
        avg_lon = sum(p['lon'] for p in valid) / len(valid)
        m = folium.Map(location=[avg_lat, avg_lon], zoom_start=8)

        for p in valid:
            price_text = "免费" if p.get('price', 0) == 0 else f"¥{p['price']:.0f}"
            popup = f"<b>{p['name']}</b><br/>{p['city']} | {price_text}"
            color = 'green' if p.get('price', 0) == 0 else 'blue'
            folium.CircleMarker(
                [p['lat'], p['lon']], radius=5,
                color=color, fill=True, popup=popup
            ).add_to(m)

        st_folium(m, width=700, height=400)
    except ImportError:
        st.warning("地图组件未安装")


def _render_poi_card(poi, store):
    price = poi.get('price', 0)
    price_html = '<span style="color:#10b981;font-weight:600;">免费</span>' if price == 0 \
        else f'<span style="color:#ef4444;font-weight:600;">¥{price:.0f}</span>'

    grade = poi.get('grade', '').replace('Scenic Spot Grade=', '')
    culture = poi.get('culture', '').replace('Cultural Attribute=', '')

    # 文化标签
    tags_html = ""
    for ct in culture.split('/'):
        ct = ct.strip()
        if ct:
            tags_html += f'<span class="poi-tag">{ct}</span>'

    st.markdown(f"""
    <div class="poi-detail-card">
        <div class="poi-header">
            <span class="poi-name">{poi['name']}</span>
            {price_html}
        </div>
        <div style="color:var(--text-muted);font-size:0.85rem;margin-bottom:0.5rem;">
            📍 {poi['city']} {'| ⭐ ' + grade if grade else ''}
        </div>
        <div class="poi-tags">{tags_html}</div>
    </div>
    """, unsafe_allow_html=True)

    # 展开详情
    with st.expander("查看详情"):
        try:
            from matchrip_agent_demo.services.poi_intro_service import PoiIntroService
            svc = PoiIntroService()
            intro = svc.get_poi_intro(poi['name'], poi.get('city', ''),
                                       poi.get('culture', ''), price)
            if intro.get('intro'):
                st.write(intro['intro'])
            if intro.get('highlight'):
                st.success(f"✨ {intro['highlight']}")
            if intro.get('best_season'):
                st.info(f"🌸 最佳季节：{intro['best_season']}")
            if intro.get('tips'):
                st.caption(f"💡 {intro['tips']}")
        except Exception:
            st.write(f"{poi['name']}，位于{poi['city']}，是一处值得游览的景点。")

        vt = poi.get('visit_time', 0)
        if vt and vt > 0 and vt != 27.0:
            st.caption(f"⏱️ 建议游览时长：{vt:.1f} 小时")
