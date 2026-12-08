# -*- coding: utf-8 -*-
"""NNU旅行社 - 地图可视化组件"""
import folium
from typing import List, Dict


# 江苏各城市中心坐标
CITY_CENTERS = {
    '南京': [32.06, 118.78],
    '苏州': [31.30, 120.62],
    '无锡': [31.49, 120.31],
    '常州': [31.81, 119.97],
    '镇江': [32.19, 119.45],
    '扬州': [32.39, 119.42],
    '泰州': [32.46, 119.92],
    '南通': [31.98, 120.89],
    '盐城': [33.35, 120.16],
    '连云港': [34.60, 119.22],
    '徐州': [34.26, 117.18],
    '宿迁': [33.96, 118.28],
    '淮安': [33.61, 119.02],
}

# 文化属性对应的图标颜色
CULTURE_COLORS = {
    '历史': 'darkred',
    '人文': 'darkred',
    '自然': 'green',
    '生态': 'green',
    '红色': 'red',
    '市井': 'orange',
    '烟火': 'orange',
    '现代': 'blue',
    '都市': 'blue',
    '文学': 'purple',
    '艺术': 'purple',
    '科学': 'cadetblue',
    '技术': 'cadetblue',
    '民族': 'darkpurple',
    '民俗': 'darkpurple',
}


def _get_color(culture_str: str) -> str:
    for kw, color in CULTURE_COLORS.items():
        if kw in culture_str:
            return color
    return 'gray'


def build_route_map(pois: List[Dict]) -> folium.Map:
    """
    根据路线 POI 列表构建 folium 地图

    Args:
        pois: route_display['pois'] 列表

    Returns:
        folium.Map 对象
    """
    if not pois:
        return folium.Map(location=[32.06, 118.78], zoom_start=8)

    # 计算中心点
    lats = [p['lat'] for p in pois if p.get('lat')]
    lons = [p['lon'] for p in pois if p.get('lon')]
    if not lats:
        return folium.Map(location=[32.06, 118.78], zoom_start=8)

    center_lat = sum(lats) / len(lats)
    center_lon = sum(lons) / len(lons)

    # 根据范围决定缩放级别
    lat_range = max(lats) - min(lats)
    lon_range = max(lons) - min(lons)
    span = max(lat_range, lon_range)
    if span < 0.05:
        zoom = 14
    elif span < 0.15:
        zoom = 13
    elif span < 0.5:
        zoom = 11
    elif span < 1.5:
        zoom = 10
    else:
        zoom = 8

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles='OpenStreetMap',
    )

    # 添加景点标记
    coords = []
    for i, p in enumerate(pois):
        lat, lon = p.get('lat', 0), p.get('lon', 0)
        if lat == 0 and lon == 0:
            continue
        coords.append([lat, lon])

        culture = p.get('culture', '')
        color = _get_color(culture)
        price = p.get('price', 0)
        price_text = '免费' if price == 0 else f'¥{price:.0f}'

        # 弹出框内容
        popup_html = (
            f'<div style="min-width:160px">'
            f'<b style="font-size:14px">{i+1}. {p["name"]}</b><br/>'
            f'<span style="color:#666">{p.get("city","")}</span><br/>'
            f'<span style="color:#666">{culture[:20]}</span><br/>'
            f'<b style="color:{"#38a169" if price==0 else "#e53e3e"}">'
            f'{price_text}</b>'
            f'</div>'
        )

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f'{i+1}. {p["name"]}',
            icon=folium.Icon(
                color=color,
                icon='info-sign',
                prefix='glyphicon',
            ),
        ).add_to(m)

        # 序号标签
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:11px;font-weight:700;'
                     f'color:white;background:{color};'
                     f'border-radius:50%;width:22px;height:22px;'
                     f'text-align:center;line-height:22px;'
                     f'margin-left:-11px;margin-top:-30px;">'
                     f'{i+1}</div>',
                icon_size=(22, 22),
            ),
        ).add_to(m)

    # 画路线连线
    if len(coords) >= 2:
        folium.PolyLine(
            coords,
            weight=3,
            color='#667eea',
            opacity=0.8,
            dash_array='8',
        ).add_to(m)

    return m
