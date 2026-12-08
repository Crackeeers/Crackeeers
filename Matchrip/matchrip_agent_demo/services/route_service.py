# -*- coding: utf-8 -*-
"""
路线生成服务：MB5 (MultiGraph_GatedGraph_TransLSTM) + Beam Search 解码
"""
import torch
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.models import POI, User
from src.analysis.route_typing import predict_route_type, route_to_vector


def generate_route(store, user: User, interest_vec: np.ndarray,
                   start_poi: POI, end_poi: POI,
                   max_len: int = 10,
                   min_len: int = 3,
                   city_filter: str = None,
                   compact_route: bool = False,
                   max_distance_km: float = None) -> List[POI]:
    """
    使用 Beam Search 生成路线（MB4 图增强 + GridBasedBeamSearch）
    如果 MB4 图数据不可用，fallback 到 greedy 解码。

    Args:
        city_filter: 如果指定城市，后处理过滤非目标城市 POI
    """
    model = store.model
    encoder_groups = store.encoder_groups
    INTEREST_TOKENS = store.INTEREST_TOKENS
    poi_list = store.poi_list
    poi_id_to_idx = store.poi_id_to_idx
    graphs = store.graphs
    poi_raw_features = store.poi_raw_features

    # 设置图上下文（MB5 5路GNN对齐5供给侧编码器）
    if graphs is not None and hasattr(model.transformer_lstm_encoder, 'set_graph_context'):
        start_idx = poi_id_to_idx.get(start_poi.id, 0)
        end_idx = poi_id_to_idx.get(end_poi.id, 0)
        poi_idx_tensor = torch.tensor([start_idx, end_idx], dtype=torch.long)
        kwargs = dict(
            poi_indices=poi_idx_tensor,
            A_geo=graphs['geo'],
            A_cul=graphs['culture'],
            A_ind=graphs['industry'],
            A_cog=graphs['cognition'],
            A_emo=graphs['emotion'],
        )
        if poi_raw_features is not None:
            kwargs['poi_raw_features'] = poi_raw_features
        model.transformer_lstm_encoder.set_graph_context(**kwargs)

    # Beam Search 生成
    try:
        from src.generation.beam_search import GridBasedBeamSearch

        use_dist = compact_route or (max_distance_km is not None)
        dist_val = (max_distance_km / 111.0) if max_distance_km else 0.1
        print(f"[route_service] use_distance_constraint={use_dist}, max_distance={dist_val:.4f} deg (~{dist_val*111:.1f}km)")

        config = {
            'beam_width': 5,
            'length_range': (min_len, max_len),
            'time_range': [1.0, 24.0],
            'use_time_constraint': False,
            'price_range': [0.0, 100000.0],
            'use_price_constraint': False,
            'use_distance_constraint': use_dist,
            'max_distance': dist_val,
            'use_same_city_constraint': False,
        }
        gbs = GridBasedBeamSearch(model, poi_list, config)

        route, score = gbs.generate_route(
            user=user,
            interest_vec=interest_vec,
            start_poi=start_poi,
            end_poi=end_poi,
            encoder_groups=encoder_groups,
            INTEREST_TOKENS=INTEREST_TOKENS,
            target_route_type=None,
            verbose=False,
        )
    except Exception as e:
        print(f"[route_service] Beam Search failed: {e}, fallback to greedy")
        route = _greedy_fallback(
            model, user, interest_vec, start_poi, end_poi,
            encoder_groups, INTEREST_TOKENS, poi_list, poi_id_to_idx, max_len
        )

    # 城市过滤后处理
    if city_filter and len(route) > 2:
        filtered = [route[0]]
        for poi in route[1:-1]:
            if poi.city == city_filter:
                filtered.append(poi)
        filtered.append(route[-1])
        if len(filtered) >= 2:
            route = filtered

    return route


def _greedy_fallback(model, user, interest_vec, start_poi, end_poi,
                     encoder_groups, INTEREST_TOKENS, poi_list, poi_id_to_idx,
                     max_len):
    """Greedy 解码 fallback（当 Beam Search 不可用时）"""
    start_idx = poi_id_to_idx.get(start_poi.id, 0)
    end_idx = poi_id_to_idx.get(end_poi.id, 0)

    with torch.no_grad():
        encoder_states = model.encode(
            user, interest_vec, start_poi, end_poi,
            encoder_groups, INTEREST_TOKENS
        )
        h, c = model.init_decoder_state(
            target_route_type=None,
            start_poi_idx=start_idx,
            end_poi_idx=end_idx,
        )

        route = [start_poi]
        visited = {start_poi.id}
        prev_idx = start_idx

        for step in range(max_len - 1):
            h, c, log_probs, _ = model.decode_step(
                prev_idx, h, c, encoder_states
            )
            probs_np = log_probs.detach().cpu().numpy()

            for pid in visited:
                midx = poi_id_to_idx.get(pid)
                if midx is not None:
                    probs_np[midx] = -1e9

            if step >= max_len - 2:
                best_idx = end_idx
            else:
                best_idx = int(np.argmax(probs_np))

            poi = poi_list[best_idx]
            route.append(poi)
            visited.add(poi.id)
            prev_idx = best_idx

            if poi.id == end_poi.id:
                break

        if route[-1].id != end_poi.id:
            route.append(end_poi)

    return route


def get_route_type(store, route_pois: List[POI]) -> Optional[int]:
    """预测路线类型"""
    if store.rt_scaler is None or store.rt_kmeans is None:
        return None
    try:
        return predict_route_type(route_pois, store.rt_scaler, store.rt_kmeans)
    except Exception:
        return None


def _sane_visit_time(poi) -> float:
    """获取合理的游览时长（小时），原始数据全是27占位值，需要修正"""
    raw = float(getattr(poi, 'visit_time', 3.0))
    if raw > 12.0:
        # 占位值，根据景区等级和门票估算
        grade = str(getattr(poi, 'grade', ''))
        price = float(getattr(poi, 'ticket_price', 0))
        if '5A' in grade:
            return 4.0
        elif '4A' in grade:
            return 3.0
        elif price >= 80:
            return 3.5
        elif price >= 30:
            return 2.5
        elif price > 0:
            return 2.0
        else:
            return 1.5
    return raw


def route_to_display(store, route_pois: List[POI]) -> Dict[str, Any]:
    """将路线转换为前端展示格式"""
    pois_info = []
    total_price = 0.0
    total_time = 0.0

    for poi in route_pois:
        info = {
            'id': poi.id,
            'name': poi.name,
            'city': poi.city,
            'culture': str(getattr(poi, 'cultural_attribute', '')),
            'grade': str(getattr(poi, 'grade', '')),
            'price': float(getattr(poi, 'ticket_price', 0)),
            'lon': float(poi.lon),
            'lat': float(poi.lat),
        }
        pois_info.append(info)
        total_price += info['price']

    route_type = get_route_type(store, route_pois)
    route_name = " → ".join(p['name'] for p in pois_info)

    return {
        'route_name': route_name,
        'pois': pois_info,
        'poi_count': len(pois_info),
        'total_price': round(total_price, 1),
        'total_time': round(total_time, 1),
        'route_type': route_type,
        'cities': list(set(p['city'] for p in pois_info)),
    }
