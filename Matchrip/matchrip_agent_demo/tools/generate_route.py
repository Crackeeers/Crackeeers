# -*- coding: utf-8 -*-
"""
Tool 2: 生成推荐路线（支持硬约束过滤）
"""
import random
from typing import Dict, Any, List, Optional


def generate_route_tool(store, parsed_request: Dict, profile: Dict,
                        user=None, interest_vec=None) -> Dict[str, Any]:
    """根据结构化需求生成推荐路线，支持预算硬约束"""
    from ..services.route_service import generate_route, route_to_display

    city = parsed_request.get('city')

    # 统一 city 为列表
    if isinstance(city, str):
        # 支持 "苏州、无锡、常州" 或 "苏州,无锡,常州" 格式
        if '、' in city or ',' in city:
            cities = [c.strip() for c in city.replace(',', '、').split('、') if c.strip()]
        else:
            cities = [city]
    elif isinstance(city, list):
        cities = city
    else:
        cities = None

    # 提取硬约束
    budget_ticket_max = parsed_request.get('budget_ticket_max')
    budget_total_max = parsed_request.get('budget_total_max')
    single_poi_max = parsed_request.get('single_poi_ticket_max')
    compact_route = parsed_request.get('compact_route', False)
    max_distance_km = parsed_request.get('max_distance_km')
    print(f"[generate_route_tool] compact_route={compact_route}, max_distance_km={max_distance_km}")

    # 选择起终点
    start_poi, end_poi = _select_start_end(
        store, cities, single_poi_max=single_poi_max
    )

    # 景点个数约束
    max_pois = parsed_request.get('max_pois', 8)
    if max_pois:
        max_pois = min(max_pois, 15)
    else:
        max_pois = 8

    # 排除景点列表
    exclude_names = parsed_request.get('exclude_pois') or []

    # beam search 给 +4 余量，min_len 用 max_pois 确保生成足够多
    max_len = max_pois + 4

    # 生成路线
    city_filter = cities[0] if cities and len(cities) == 1 else None
    route_pois = generate_route(
        store, user, interest_vec, start_poi, end_poi,
        max_len=max_len, min_len=max_pois, city_filter=city_filter,
        compact_route=compact_route, max_distance_km=max_distance_km
    )

    # 排除指定景点
    if exclude_names:
        exclude_set = set(n.strip() for n in exclude_names)
        route_pois = [p for p in route_pois
                      if not any(ex in p.name for ex in exclude_set)]

    # 硬截断：确保不超过 max_pois
    if len(route_pois) > max_pois and max_pois >= 2:
        route_pois = route_pois[:max_pois - 1] + [route_pois[-1]]

    # 补齐：如果生成不够 max_pois，从同城市高分 POI 中补充
    if len(route_pois) < max_pois and cities:
        import math as _math
        existing_ids = {p.id for p in route_pois}
        exclude_set = set(n.strip() for n in exclude_names) if exclude_names else set()
        target_city = cities[0] if len(cities) == 1 else None
        if target_city:
            all_city_pois = [p for p in store.poi_list if p.city == target_city]
            candidates = [p for p in all_city_pois
                          if p.id not in existing_ids
                          and not any(ex in p.name for ex in exclude_set)]
            if compact_route and route_pois:
                center_lon = sum(float(p.lon) for p in route_pois) / len(route_pois)
                center_lat = sum(float(p.lat) for p in route_pois) / len(route_pois)
                dist_threshold = (max_distance_km / 111.0) if max_distance_km else 0.1
                candidates = [p for p in candidates
                              if _math.sqrt((float(p.lon)-center_lon)**2 + (float(p.lat)-center_lat)**2) <= dist_threshold]
                candidates.sort(key=lambda p: _math.sqrt((float(p.lon)-center_lon)**2 + (float(p.lat)-center_lat)**2))
            else:
                grade_score = {'5A': 5, '4A': 4, '3A': 3, '2A': 2}
                candidates.sort(
                    key=lambda p: grade_score.get(
                        str(getattr(p, 'grade', '')).replace('Scenic Spot Grade=', ''), 1),
                    reverse=True)
            need = max_pois - len(route_pois)
            insert_pos = max(len(route_pois) - 1, 1)
            for p in candidates[:need]:
                route_pois.insert(insert_pos, p)
                insert_pos += 1

    # 多城市过滤：只保留目标城市的 POI
    if cities and len(cities) > 1 and len(route_pois) > 2:
        city_set = set(cities)
        filtered = [route_pois[0]]
        for poi in route_pois[1:-1]:
            if poi.city in city_set:
                filtered.append(poi)
        filtered.append(route_pois[-1])
        if len(filtered) >= 2:
            route_pois = filtered

    # 距离约束后处理：移除距离过远的中间景点
    if compact_route and len(route_pois) > 2:
        import math
        threshold = (max_distance_km / 111.0) if max_distance_km else 0.1
        center_lon = sum(float(p.lon) for p in route_pois) / len(route_pois)
        center_lat = sum(float(p.lat) for p in route_pois) / len(route_pois)
        print(f"[generate_route_tool] distance filter: threshold={threshold*111:.1f}km, center=({center_lon:.4f},{center_lat:.4f}), {len(route_pois)} pois before")
        filtered = []
        for poi in route_pois:
            dist = math.sqrt((float(poi.lon)-center_lon)**2 + (float(poi.lat)-center_lat)**2)
            if dist <= threshold * 2:
                filtered.append(poi)
            else:
                print(f"[generate_route_tool] REMOVED {poi.name} (dist_from_center={dist*111:.1f}km)")
        print(f"[generate_route_tool] {len(filtered)} pois after distance filter")
        if len(filtered) >= 3:
            route_pois = filtered

    # 硬约束后处理：如果超预算，逐步移除最贵的中间景点
    route_pois = _apply_budget_filter(
        route_pois, budget_ticket_max, budget_total_max, single_poi_max
    )

    display = route_to_display(store, route_pois)

    # 标注约束信息
    if budget_ticket_max is not None:
        display['budget_ticket_max'] = budget_ticket_max
        display['over_budget'] = display['total_price'] > budget_ticket_max
    if budget_total_max is not None:
        display['budget_total_max'] = budget_total_max

    return display


def _apply_budget_filter(route_pois, budget_ticket_max,
                         budget_total_max, single_poi_max):
    """硬约束过滤：移除超标景点直到满足预算"""
    if not route_pois or len(route_pois) <= 2:
        return route_pois

    # 1. 先移除单景点超标的（保留起终点）
    if single_poi_max is not None:
        filtered = [route_pois[0]]
        for poi in route_pois[1:-1]:
            price = float(getattr(poi, 'ticket_price', 0))
            if price <= single_poi_max:
                filtered.append(poi)
        filtered.append(route_pois[-1])
        route_pois = filtered

    # 2. 总门票预算约束
    limit = budget_ticket_max or budget_total_max
    if limit is not None and len(route_pois) > 2:
        # 反复移除最贵的中间景点直到满足
        for _ in range(20):
            total = sum(float(getattr(p, 'ticket_price', 0))
                        for p in route_pois)
            if total <= limit:
                break
            if len(route_pois) <= 2:
                break
            # 找中间景点中最贵的
            mid = route_pois[1:-1]
            worst = max(mid, key=lambda p: float(
                getattr(p, 'ticket_price', 0)))
            route_pois.remove(worst)

    return route_pois


def _select_start_end(store, cities=None, single_poi_max=None):
    """选择起终点 POI，支持多城市（从第一个城市选起点，最后一个城市选终点）"""
    if cities and len(cities) >= 2:
        # 多城市：起点从第一个城市选，终点从最后一个城市选
        start_candidates = store.city_pois.get(cities[0], [])
        end_candidates = store.city_pois.get(cities[-1], [])
        if not start_candidates or not end_candidates:
            candidates = store.poi_list
            start_candidates = candidates
            end_candidates = candidates
        if single_poi_max is not None:
            start_candidates = [p for p in start_candidates
                                if float(getattr(p, 'ticket_price', 0)) <= single_poi_max] or start_candidates
            end_candidates = [p for p in end_candidates
                              if float(getattr(p, 'ticket_price', 0)) <= single_poi_max] or end_candidates
        start_poi = _pick_top_poi(start_candidates)
        end_poi = _pick_top_poi(end_candidates, exclude_id=start_poi.id)
        return start_poi, end_poi

    # 单城市或无城市
    if cities and len(cities) == 1 and cities[0] in store.city_pois:
        candidates = store.city_pois[cities[0]]
    else:
        candidates = store.poi_list

    if len(candidates) < 2:
        candidates = store.poi_list

    if single_poi_max is not None:
        filtered = [p for p in candidates
                    if float(getattr(p, 'ticket_price', 0)) <= single_poi_max]
        if len(filtered) >= 2:
            candidates = filtered

    start_poi = _pick_top_poi(candidates)
    end_poi = _pick_top_poi(candidates, exclude_id=start_poi.id)
    return start_poi, end_poi


def _pick_top_poi(candidates, exclude_id=None):
    """从候选中按景区等级选一个高分 POI"""
    scored = []
    for poi in candidates:
        if exclude_id and poi.id == exclude_id:
            continue
        grade = str(getattr(poi, 'grade', ''))
        g_score = {'5A': 5, '4A': 4, '3A': 3, '2A': 2}.get(grade, 1)
        scored.append((poi, g_score))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = [p for p, s in scored[:min(10, len(scored))]]
    if not top:
        return candidates[0]
    return random.choice(top[:5]) if len(top) >= 5 else top[0]
