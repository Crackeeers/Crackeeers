"""
路线生成模块
"""
import random
import numpy as np
import hashlib
import json
import os
from datetime import datetime, timedelta
from typing import List, Tuple, Dict
from ..data.models import POI, User
from ..utils.common import euclidean_distance


def build_routes_from_user_visits(
    users: List[User],
    target_city: str = None,
    gap_days: int = 1,
    min_len: int = 6,
    max_len: int = 10,
    output_dir: str = None
) -> List[Tuple]:
    """
    ===== STAGE2: 从用户真实访问历史构造有序路线 =====

    基于用户的历史访问记录,按时间顺序构造路线(而非随机抽样)

    核心逻辑:
    1. 对每个用户,按visit的date排序(无date则按原顺序)
    2. 使用gap_days将序列切分为多段(相邻两点日期差>gap_days视为新行程)
    3. 每段截断到[min_len, max_len]范围
    4. 输出格式: (user, route_poi_list, route_id)

    Args:
        users: User对象列表
        target_city: 目标城市(可选,用于筛选POI)
        gap_days: 日期间隔阈值,超过此天数视为新行程
        min_len: 最小路线长度
        max_len: 最大路线长度
        output_dir: 输出目录(可选,用于保存统计信息)

    Returns:
        all_routes: 路线列表 [(user, route_poi_list, route_id), ...]
    """
    print(f"\n" + "="*70)
    print("从用户访问历史构造有序路线")
    print(f"参数: gap_days={gap_days}, min_len={min_len}, max_len={max_len}")
    if target_city:
        print(f"目标城市: {target_city}")
    print("="*70)

    # 初始化统计计数器
    stats = {
        "users_total": len(users),
        "users_no_visits": 0,
        "users_city_filtered_out": 0,
        "users_too_few_visits": 0,
        "users_no_valid_dates": 0,
        "users_segments_too_short": 0,
        "users_generated_routes": 0,
        "visits_total": 0,
        "visits_city_filtered": 0,
        "visits_after_filter": 0,
        "visits_with_date": 0,
        "visits_no_date": 0,
        "segments_total": 0,
        "segments_too_short": 0,
        "routes_built": 0,
    }

    all_routes = []
    users_with_routes = 0
    total_segments = 0

    # 用户级诊断信息
    user_diagnostics = []

    for user in users:
        user_info = {
            "user_id": user.id,
            "visits_raw": len(user.visits),
            "visits_filtered": 0,
            "visits_valid_poi": 0,
            "segments_found": 0,
            "routes_generated": 0,
            "filter_reason": ""
        }

        stats["visits_total"] += len(user.visits)

        if len(user.visits) == 0:
            stats["users_no_visits"] += 1
            user_info["filter_reason"] = "no_visits"
            user_diagnostics.append(user_info)
            continue

        # 筛选目标城市的访问(如果指定了target_city)
        if target_city:
            filtered_visits = [(poi, city, time_spent, season, date)
                              for poi, city, time_spent, season, date in user.visits
                              if city == target_city]
            stats["visits_city_filtered"] += (len(user.visits) - len(filtered_visits))
        else:
            filtered_visits = user.visits

        user_info["visits_filtered"] = len(filtered_visits)
        stats["visits_after_filter"] += len(filtered_visits)

        if len(filtered_visits) < min_len:
            stats["users_too_few_visits"] += 1
            user_info["filter_reason"] = f"too_few_filtered_visits({len(filtered_visits)}<{min_len})"
            user_diagnostics.append(user_info)
            continue

        # 尝试按date排序
        visits_with_date = []
        visits_no_date = []

        for visit in filtered_visits:
            poi, city, time_spent, season, date = visit
            if date is not None:
                # 尝试解析日期
                try:
                    if isinstance(date, str):
                        parsed_date = datetime.strptime(date, '%Y-%m-%d')
                    elif isinstance(date, datetime):
                        parsed_date = date
                    else:
                        parsed_date = None

                    if parsed_date:
                        visits_with_date.append((poi, parsed_date))
                        stats["visits_with_date"] += 1
                    else:
                        visits_no_date.append(poi)
                        stats["visits_no_date"] += 1
                except:
                    visits_no_date.append(poi)
                    stats["visits_no_date"] += 1
            else:
                visits_no_date.append(poi)
                stats["visits_no_date"] += 1

        user_info["visits_valid_poi"] = len(visits_with_date) + len(visits_no_date)

        # 构造POI序列
        if visits_with_date:
            # 按日期排序
            visits_with_date.sort(key=lambda x: x[1])
            poi_sequence = [poi for poi, date in visits_with_date]

            # 使用gap_days切分序列
            segments = []
            current_segment = [poi_sequence[0]]
            prev_date = visits_with_date[0][1]

            for i in range(1, len(visits_with_date)):
                poi, date = visits_with_date[i]
                date_diff = (date - prev_date).days

                if date_diff > gap_days:
                    # 开始新段
                    if len(current_segment) >= min_len:
                        segments.append(current_segment)
                    else:
                        stats["segments_too_short"] += 1
                    current_segment = [poi]
                else:
                    current_segment.append(poi)

                prev_date = date

            # 添加最后一段
            if len(current_segment) >= min_len:
                segments.append(current_segment)
            else:
                stats["segments_too_short"] += 1

            # 如果没有切分出任何段,且序列足够长,作为单段
            if not segments and len(poi_sequence) >= min_len:
                segments = [poi_sequence]

        else:
            # 没有日期信息,按原顺序作为单段
            if len(visits_no_date) >= min_len:
                segments = [visits_no_date]
                stats["users_no_valid_dates"] += 1
            else:
                segments = []
                stats["users_no_valid_dates"] += 1
                user_info["filter_reason"] = "no_valid_dates_and_too_short"

        stats["segments_total"] += len(segments)
        user_info["segments_found"] = len(segments)

        # 处理每个段,截断到[min_len, max_len]
        routes_for_user = 0
        for k, segment in enumerate(segments):
            if len(segment) < min_len:
                stats["segments_too_short"] += 1
                continue

            # 截断到max_len
            if len(segment) > max_len:
                segment = segment[:max_len]

            # 生成route_id
            poi_ids = "_".join([str(p.id) for p in segment])
            route_id = f"{user.id}_{k}_{hashlib.md5(poi_ids.encode()).hexdigest()[:8]}"

            all_routes.append((user, segment, route_id))
            total_segments += 1
            routes_for_user += 1
            stats["routes_built"] += 1

        user_info["routes_generated"] = routes_for_user

        if segments and routes_for_user > 0:
            users_with_routes += 1
            stats["users_generated_routes"] += 1
        elif segments:
            stats["users_segments_too_short"] += 1
            user_info["filter_reason"] = "all_segments_too_short"

        user_diagnostics.append(user_info)

    # 打印统计信息
    print(f"\n{'='*70}")
    print("路线生成统计报告")
    print(f"{'='*70}")
    print(f"用户统计:")
    print(f"  总用户数: {stats['users_total']}")
    print(f"  无访问记录: {stats['users_no_visits']} ({stats['users_no_visits']*100/stats['users_total']:.1f}%)")
    print(f"  城市过滤后无记录: {stats['users_city_filtered_out']}")
    print(f"  过滤后访问数<min_len: {stats['users_too_few_visits']} ({stats['users_too_few_visits']*100/stats['users_total']:.1f}%)")
    print(f"  无有效日期且太短: {stats['users_no_valid_dates']}")
    print(f"  所有段都太短: {stats['users_segments_too_short']}")
    print(f"  成功生成路线: {stats['users_generated_routes']} ({stats['users_generated_routes']*100/stats['users_total']:.1f}%)")

    print(f"\n访问记录统计:")
    print(f"  总访问记录: {stats['visits_total']}")
    print(f"  城市过滤: {stats['visits_city_filtered']}")
    print(f"  过滤后保留: {stats['visits_after_filter']}")
    print(f"  有有效日期: {stats['visits_with_date']} ({stats['visits_with_date']*100/stats['visits_after_filter']:.1f}%)" if stats['visits_after_filter'] > 0 else "  有有效日期: 0")
    print(f"  无有效日期: {stats['visits_no_date']}")

    print(f"\n路线段统计:")
    print(f"  切分出的总段数: {stats['segments_total']}")
    print(f"  太短被过滤: {stats['segments_too_short']}")
    print(f"  最终生成路线: {stats['routes_built']}")

    print(f"\n{'='*70}")
    print(f"[OK] 生成有序路线完成:")
    print(f"  - 有效用户数: {users_with_routes}/{len(users)} ({users_with_routes*100/len(users):.1f}%)")
    print(f"  - 总路线数: {len(all_routes)}")
    print(f"  - 平均每用户路线数: {len(all_routes)/users_with_routes:.1f}" if users_with_routes > 0 else "  - 平均每用户路线数: 0")
    print(f"  - 路线长度范围: [{min_len}, {max_len}]")
    print(f"{'='*70}\n")

    # 打印前10个生成路线数=0的用户的诊断信息
    zero_route_users = [u for u in user_diagnostics if u["routes_generated"] == 0]
    if zero_route_users:
        print(f"\n[WARN] 前10个无法生成路线的用户诊断信息:")
        print(f"{'='*70}")
        for i, uinfo in enumerate(zero_route_users[:10], 1):
            print(f"{i}. User {uinfo['user_id']}:")
            print(f"   原始访问: {uinfo['visits_raw']}, 过滤后: {uinfo['visits_filtered']}, 有效POI: {uinfo['visits_valid_poi']}")
            print(f"   切分段数: {uinfo['segments_found']}, 生成路线: {uinfo['routes_generated']}")
            print(f"   原因: {uinfo['filter_reason']}")
        print(f"{'='*70}\n")

    # 保存统计信息到JSON
    if output_dir and os.path.exists(output_dir):
        stats_file = os.path.join(output_dir, "route_build_stats.json")
        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "stats": stats,
                    "zero_route_users_sample": zero_route_users[:20]  # 保存前20个
                }, f, indent=2, ensure_ascii=False)
            print(f"[OK] 统计信息已保存: {stats_file}\n")
        except Exception as e:
            print(f"[WARN] 保存统计信息失败: {e}\n")

    return all_routes


def generate_random_routes(users, poi_list, target_city, config):
    """
    为每个用户生成随机训练路线

    Args:
        users: User对象列表
        poi_list: POI列表
        target_city: 目标城市
        config: 配置字典

    Returns:
        user_routes: 用户路线字典 {user_id: [route1, route2, ...]}
    """
    min_len = config['min_length']
    max_len = config['max_length']
    routes_per_user = config['routes_per_user']

    # 筛选目标城市的POI
    target_pois = [poi for poi in poi_list if poi.city == target_city]

    if len(target_pois) < min_len:
        print(f"警告: 目标城市POI数量不足 ({len(target_pois)} < {min_len})")
        return {}

    user_routes = {}
    print(f"\n为 {len(users)} 个用户生成随机路线...")

    for user in users:
        routes = []
        for _ in range(routes_per_user):
            route_len = random.randint(min_len, min(max_len, len(target_pois)))
            route = random.sample(target_pois, route_len)
            routes.append(route)
        user_routes[user.id] = routes

    total_routes = sum(len(routes) for routes in user_routes.values())
    print(f"生成 {total_routes} 条随机路线")

    return user_routes


def split_train_test_routes(user_routes, split_ratio=0.8):
    """
    划分训练集和测试集

    Args:
        user_routes: 用户路线字典
        split_ratio: 训练集比例

    Returns:
        train_routes: 训练路线
        test_routes: 测试路线
    """
    train_routes = {}
    test_routes = {}

    for user_id, routes in user_routes.items():
        split_idx = int(len(routes) * split_ratio)
        train_routes[user_id] = routes[:split_idx] if split_idx > 0 else routes[:1]
        test_routes[user_id] = routes[split_idx:] if split_idx < len(routes) else routes[-1:]

    train_count = sum(len(routes) for routes in train_routes.values())
    test_count = sum(len(routes) for routes in test_routes.values())

    print(f"训练集: {train_count} 条路线")
    print(f"测试集: {test_count} 条路线")

    return train_routes, test_routes


def calculate_route_distance(route):
    """计算路线总距离"""
    total_dist = 0.0
    for i in range(len(route) - 1):
        total_dist += euclidean_distance(route[i], route[i+1])
    return total_dist


def calculate_route_diversity(route):
    """计算路线多样性（基于文化属性）"""
    cultures = set()
    for poi in route:
        if hasattr(poi, 'cultural_attribute'):
            cultures.add(poi.cultural_attribute)
    return len(cultures) / len(route) if len(route) > 0 else 0.0


def make_ground_truth_routes(poi_list, users, user_interest_hat, user_id_to_idx,
                              token2idx, min_len=6, max_len=10, per_user=2, target_city="CityA"):
    """
    生成真实路线（基于用户历史访问）

    Args:
        poi_list: POI对象列表
        users: User对象列表
        user_interest_hat: 补全后的用户兴趣向量
        user_id_to_idx: 用户ID到索引的映射
        token2idx: token到索引的映射
        min_len: 最小路线长度
        max_len: 最大路线长度
        per_user: 每个用户生成的路线数量
        target_city: 目标城市

    Returns:
        all_routes: 所有路线 [(user, route), ...]
    """
    print(f"\n生成真实路线...")

    # 筛选目标城市的POI
    target_pois = [poi for poi in poi_list if hasattr(poi, 'city') and poi.city == target_city]

    # 如果没有city属性，使用所有POI
    if len(target_pois) == 0:
        target_pois = poi_list

    all_routes = []

    for user in users:
        # 获取用户访问过的POI
        visited_pois = []
        for visit in user.visits:
            poi = visit[0]
            if poi in target_pois:
                visited_pois.append(poi)

        # 如果用户访问过的POI不足，从目标城市POI中随机选择
        if len(visited_pois) < min_len:
            # 补充未访问过的POI
            remaining_pois = [p for p in target_pois if p not in visited_pois]
            if len(remaining_pois) > 0:
                needed = min_len - len(visited_pois)
                visited_pois.extend(random.sample(remaining_pois, min(needed, len(remaining_pois))))

        # 为每个用户生成多条路线
        for _ in range(per_user):
            if len(visited_pois) >= min_len:
                # ===== 修复: 保持原始访问顺序，使用滑窗切片而非random.sample =====
                if len(visited_pois) <= max_len:
                    # 路线长度符合要求，直接使用（保序）
                    route = visited_pois.copy()
                else:
                    # 路线过长，随机选择起点，按顺序切片（保序）
                    max_start = len(visited_pois) - min_len
                    start_idx = random.randint(0, max_start)
                    route_len = random.randint(min_len, min(max_len, len(visited_pois) - start_idx))
                    route = visited_pois[start_idx:start_idx + route_len]

                all_routes.append((user, route))
            elif len(target_pois) >= min_len:
                # 如果用户访问过的POI不足，从所有目标POI中随机选择
                # 注意：这是fallback场景，数据质量较差
                route_len = random.randint(min_len, min(max_len, len(target_pois)))
                route = random.sample(target_pois, route_len)
                all_routes.append((user, route))

    print(f"生成 {len(all_routes)} 条真实路线")

    return all_routes


class RouteGenerator:
    """
    路线生成器工具类
    """

    def __init__(self):
        pass

    def calculate_distance(self, route):
        """
        计算路线总距离（完整版 - 基于原始论文代码）

        使用Haversine公式计算地球表面两点间的真实距离

        Args:
            route: POI列表

        Returns:
            distance: 总距离（公里）
        """
        import math

        if len(route) < 2:
            return 0.0

        def haversine_distance(lat1, lon1, lat2, lon2):
            """
            计算两个经纬度点之间的Haversine距离（公里）
            基于原始论文代码的精确地理距离计算
            """
            # 地球半径（公里）
            R = 6371.0

            # 转换为弧度
            lat1_rad = math.radians(lat1)
            lon1_rad = math.radians(lon1)
            lat2_rad = math.radians(lat2)
            lon2_rad = math.radians(lon2)

            # 计算差值
            dlat = lat2_rad - lat1_rad
            dlon = lon2_rad - lon1_rad

            # Haversine公式
            a = (math.sin(dlat / 2) ** 2 +
                 math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

            return R * c

        total_distance = 0.0
        for i in range(len(route) - 1):
            poi1 = route[i]
            poi2 = route[i + 1]

            # 获取经纬度，支持多种属性名格式
            lat1 = getattr(poi1, 'lat', getattr(poi1, 'latitude', 0.0))
            lon1 = getattr(poi1, 'lon', getattr(poi1, 'longitude', 0.0))
            lat2 = getattr(poi2, 'lat', getattr(poi2, 'latitude', 0.0))
            lon2 = getattr(poi2, 'lon', getattr(poi2, 'longitude', 0.0))

            # 验证坐标有效性
            if (abs(lat1) <= 90 and abs(lon1) <= 180 and
                abs(lat2) <= 90 and abs(lon2) <= 180 and
                not (lat1 == 0 and lon1 == 0 and lat2 == 0 and lon2 == 0)):

                # 使用Haversine公式计算真实地理距离
                distance = haversine_distance(lat1, lon1, lat2, lon2)
            else:
                # 坐标无效时，使用基础欧几里得距离作为后备
                distance = math.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)

            total_distance += distance

        return total_distance

    def calculate_diversity(self, route):
        """
        计算路线多样性（完整版 - 基于原始论文代码）

        基于多个维度计算路线的综合多样性：
        1. 文化属性多样性
        2. 认知意向多样性
        3. 情感意向多样性
        4. 地理位置分散度
        5. 行业特征多样性

        Args:
            route: POI列表

        Returns:
            diversity: 综合多样性分数 (0-1)
        """
        import math
        import numpy as np

        if len(route) == 0:
            return 0.0

        if len(route) == 1:
            return 1.0

        diversity_scores = []

        # 1. 文化属性多样性
        try:
            cultural_attributes = set()
            for poi in route:
                # 支持多种文化属性字段名
                culture = (getattr(poi, 'cultural_attribute', None) or
                          getattr(poi, 'Cultural Attribute', None) or
                          getattr(poi, 'culture', None) or
                          'Unknown')
                cultural_attributes.add(str(culture))

            cultural_diversity = len(cultural_attributes) / len(route)
            diversity_scores.append(cultural_diversity)
        except Exception:
            diversity_scores.append(0.0)

        # 2. 认知意向多样性
        try:
            cognitive_features = []
            for poi in route:
                # 收集认知意向特征 (6维: 休闲/逛购/娱乐/康养/文教/观赏)
                leisure = float(getattr(poi, 'leisure_value', getattr(poi, 'Leisure Value', 0)))
                shopping = float(getattr(poi, 'shopping_value', getattr(poi, 'Shopping Value', 0)))
                entertainment = float(getattr(poi, 'entertainment_value', getattr(poi, 'Entertainment Value', 0)))
                health = float(getattr(poi, 'health_value', getattr(poi, 'Health & Wellness Value', 0)))
                education = float(getattr(poi, 'cultural_edu_value', getattr(poi, 'Cultural & Educational Value', 0)))
                scenic = float(getattr(poi, 'scenic_value', getattr(poi, 'Scenic Value', 0)))

                cognitive_vector = np.array([leisure, shopping, entertainment, health, education, scenic])
                cognitive_features.append(cognitive_vector)

            if len(cognitive_features) > 1:
                # 计算认知特征向量间的平均距离
                cognitive_features = np.array(cognitive_features)
                distances = []
                for i in range(len(cognitive_features)):
                    for j in range(i + 1, len(cognitive_features)):
                        dist = np.linalg.norm(cognitive_features[i] - cognitive_features[j])
                        distances.append(dist)

                cognitive_diversity = np.mean(distances) if distances else 0.0
                # 标准化到0-1
                max_possible_dist = np.sqrt(6) * 5  # 假设最大特征值为5
                cognitive_diversity = min(cognitive_diversity / max_possible_dist, 1.0)
                diversity_scores.append(cognitive_diversity)
            else:
                diversity_scores.append(0.0)
        except Exception:
            diversity_scores.append(0.0)

        # 3. 情感意向多样性
        # 🔧v2.3修改：使用value_parser处理缺失值，避免将unknown当作0
        try:
            from src.utils.value_parser import parse_binned_1to5, masked_euclidean_distance
            emotion_features = []
            for poi in route:
                # 收集情感意向特征 (5维: 刺激/愉悦/舒适/获得/陶冶)
                novelty = parse_binned_1to5(getattr(poi, 'novelty_value', getattr(poi, 'Novelty & Excitement', None)))
                pleasure = parse_binned_1to5(getattr(poi, 'pleasure', getattr(poi, 'Pleasure', None)))
                comfort = parse_binned_1to5(getattr(poi, 'comfort', getattr(poi, 'Comfort', None)))
                gain = parse_binned_1to5(getattr(poi, 'sense_of_gain', getattr(poi, 'Sense of Gain', None)))
                cultivation = parse_binned_1to5(getattr(poi, 'cultivation_effect',
                                          getattr(poi, 'Cultivation (Refinement) Effect', None)))

                emotion_vector = np.array([novelty, pleasure, comfort, gain, cultivation])
                # 只有当至少3个维度有效时才参与计算
                if np.sum(np.isfinite(emotion_vector)) >= 3:
                    emotion_features.append(emotion_vector)

            if len(emotion_features) > 1:
                # 计算情感特征向量间的平均距离（使用mask处理缺失值）
                distances = []
                for i in range(len(emotion_features)):
                    for j in range(i + 1, len(emotion_features)):
                        dist = masked_euclidean_distance(emotion_features[i], emotion_features[j])
                        if np.isfinite(dist):
                            distances.append(dist)

                emotion_diversity = np.mean(distances) if distances else 0.0
                # 标准化到0-1
                max_possible_dist = np.sqrt(5) * 5  # 假设最大特征值为5
                emotion_diversity = min(emotion_diversity / max_possible_dist, 1.0)
                diversity_scores.append(emotion_diversity)
            else:
                diversity_scores.append(0.0)
        except Exception:
            diversity_scores.append(0.0)

        # 4. 地理位置分散度
        try:
            coords = []
            for poi in route:
                lat = float(getattr(poi, 'lat', getattr(poi, 'latitude', 0.0)))
                lon = float(getattr(poi, 'lon', getattr(poi, 'longitude', 0.0)))
                if not (lat == 0.0 and lon == 0.0):  # 排除无效坐标
                    coords.append((lat, lon))

            if len(coords) > 1:
                # 计算地理坐标的分散度
                coords = np.array(coords)
                center_lat = np.mean(coords[:, 0])
                center_lon = np.mean(coords[:, 1])

                # 计算每个点到中心的距离
                distances = []
                for lat, lon in coords:
                    dist = math.sqrt((lat - center_lat) ** 2 + (lon - center_lon) ** 2)
                    distances.append(dist)

                geo_diversity = np.std(distances) if len(distances) > 1 else 0.0
                # 标准化（假设最大标准差为1度）
                geo_diversity = min(geo_diversity, 1.0)
                diversity_scores.append(geo_diversity)
            else:
                diversity_scores.append(0.0)
        except Exception:
            diversity_scores.append(0.0)

        # 5. 行业特征多样性
        try:
            grades = set()
            ticket_prices = []

            for poi in route:
                # 景区等级多样性
                grade = (getattr(poi, 'grade', None) or
                        getattr(poi, 'Scenic Spot Grade', None) or
                        'Unknown')
                grades.add(str(grade))

                # 门票价格分散度
                price = float(getattr(poi, 'ticket_price', getattr(poi, 'Ticket Price', 0)))
                ticket_prices.append(price)

            grade_diversity = len(grades) / len(route)

            # 门票价格多样性
            if len(ticket_prices) > 1:
                price_std = np.std(ticket_prices)
                max_price = max(ticket_prices) if max(ticket_prices) > 0 else 1
                price_diversity = min(price_std / max_price, 1.0)
            else:
                price_diversity = 0.0

            industry_diversity = (grade_diversity + price_diversity) / 2
            diversity_scores.append(industry_diversity)
        except Exception:
            diversity_scores.append(0.0)

        # 计算综合多样性分数（加权平均）
        weights = [0.25, 0.2, 0.2, 0.15, 0.2]  # 根据重要性调整权重
        weights = weights[:len(diversity_scores)]  # 确保权重数量匹配

        if sum(weights) > 0:
            comprehensive_diversity = sum(score * weight for score, weight in zip(diversity_scores, weights)) / sum(weights)
        else:
            comprehensive_diversity = 0.0

        return min(max(comprehensive_diversity, 0.0), 1.0)  # 确保结果在0-1范围内


# ============================================================================
# Step 5: 问卷真实路线生成函数
# ============================================================================

def make_survey_routes(
    users: List[User],
    poi_by_name: Dict[str, 'POI'],
    routes_by_uid: Dict[str, 'RouteParseResult'],
    min_len: int = 3,
    max_len: int = 15,
    sliding_window: bool = True,
    window_size: int = 6,
    window_step: int = 3,
    verbose: bool = True
) -> List[Tuple[User, List['POI'], str]]:
    """
    从问卷解析的真实路线生成训练样本

    核心逻辑：
    1. 若用户有 survey_route (来自问卷解析的景点名序列)，优先使用
    2. 将景点名映射为POI对象
    3. 长路线用滑窗切片生成多条样本
    4. 短路线(<min_len)跳过或补充

    Args:
        users: User对象列表，每个user应有 survey_route 属性
        poi_by_name: 景点名到POI对象的映射（模糊匹配）
        routes_by_uid: {uid: RouteParseResult} 从问卷解析的路线
        min_len: 最小路线长度
        max_len: 最大路线长度
        sliding_window: 是否对长路线使用滑窗切片
        window_size: 滑窗大小
        window_step: 滑窗步长
        verbose: 是否打印统计信息

    Returns:
        all_routes: [(user, poi_list, route_id), ...]
    """
    from difflib import SequenceMatcher

    all_routes: List[Tuple[User, List, str]] = []

    # 统计
    stats = {
        "users_total": len(users),
        "users_with_survey_route": 0,
        "users_matched": 0,
        "users_too_short": 0,
        "pois_total": 0,
        "pois_matched": 0,
        "pois_unmatched": 0,
        "routes_generated": 0,
        "routes_from_window": 0,
    }

    # 构建景点名模糊匹配索引
    poi_name_index = {}
    for name, poi in poi_by_name.items():
        # 标准化名称
        norm_name = name.strip().lower()
        poi_name_index[norm_name] = poi
        # 去除常见后缀
        for suffix in ["景区", "风景区", "旅游区", "公园", "景点", "古镇", "老街"]:
            if norm_name.endswith(suffix):
                poi_name_index[norm_name[:-len(suffix)]] = poi

    def fuzzy_match_poi(poi_name: str) -> 'POI':
        """模糊匹配景点名到POI对象"""
        if not poi_name:
            return None

        norm_name = poi_name.strip().lower()

        # 精确匹配
        if norm_name in poi_name_index:
            return poi_name_index[norm_name]

        # 去后缀匹配
        for suffix in ["景区", "风景区", "旅游区", "公园", "景点", "古镇", "老街"]:
            if norm_name.endswith(suffix):
                short_name = norm_name[:-len(suffix)]
                if short_name in poi_name_index:
                    return poi_name_index[short_name]

        # 模糊匹配（相似度>0.8）
        best_match = None
        best_score = 0.0
        for idx_name, poi in poi_name_index.items():
            score = SequenceMatcher(None, norm_name, idx_name).ratio()
            if score > best_score and score > 0.8:
                best_score = score
                best_match = poi

        return best_match

    unmatched_pois = []

    for user in users:
        uid = user.id

        # 获取问卷解析的路线
        route_result = routes_by_uid.get(uid)
        if route_result is None or len(route_result.poi_seq) == 0:
            continue

        stats["users_with_survey_route"] += 1
        poi_names = route_result.poi_seq
        stats["pois_total"] += len(poi_names)

        # 将景点名映射为POI对象
        matched_pois = []
        for pname in poi_names:
            poi = fuzzy_match_poi(pname)
            if poi is not None:
                matched_pois.append(poi)
                stats["pois_matched"] += 1
            else:
                stats["pois_unmatched"] += 1
                if pname not in unmatched_pois:
                    unmatched_pois.append(pname)

        if len(matched_pois) < min_len:
            stats["users_too_short"] += 1
            continue

        stats["users_matched"] += 1

        # 生成路线样本
        if len(matched_pois) <= max_len:
            # 直接作为一条路线
            route_id = f"survey_{uid}_0"
            all_routes.append((user, matched_pois, route_id))
            stats["routes_generated"] += 1
        elif sliding_window:
            # 滑窗切片生成多条样本
            for i in range(0, len(matched_pois) - window_size + 1, window_step):
                window_pois = matched_pois[i:i + window_size]
                route_id = f"survey_{uid}_{i}"
                all_routes.append((user, window_pois, route_id))
                stats["routes_generated"] += 1
                stats["routes_from_window"] += 1
        else:
            # 截断到max_len
            route_id = f"survey_{uid}_0"
            all_routes.append((user, matched_pois[:max_len], route_id))
            stats["routes_generated"] += 1

    if verbose:
        print(f"\n{'='*60}")
        print("问卷真实路线生成统计")
        print(f"{'='*60}")
        print(f"用户统计:")
        print(f"  总用户数: {stats['users_total']}")
        print(f"  有问卷路线: {stats['users_with_survey_route']}")
        print(f"  成功匹配: {stats['users_matched']}")
        print(f"  路线太短(<{min_len}): {stats['users_too_short']}")
        print(f"\n景点匹配统计:")
        print(f"  总景点数: {stats['pois_total']}")
        print(f"  成功匹配: {stats['pois_matched']} ({stats['pois_matched']*100/max(stats['pois_total'],1):.1f}%)")
        print(f"  未匹配: {stats['pois_unmatched']}")
        print(f"\n路线生成统计:")
        print(f"  生成路线数: {stats['routes_generated']}")
        if sliding_window:
            print(f"  滑窗生成: {stats['routes_from_window']}")
        print(f"{'='*60}")

        if unmatched_pois:
            print(f"\n[WARN] 未匹配的景点名 (前20个):")
            for pname in unmatched_pois[:20]:
                print(f"    - {pname}")

    return all_routes


def build_poi_name_index(poi_list: List['POI']) -> Dict[str, 'POI']:
    """
    构建景点名到POI对象的索引

    Args:
        poi_list: POI对象列表

    Returns:
        poi_by_name: {景点名: POI对象}
    """
    poi_by_name = {}

    for poi in poi_list:
        # 获取景点名称（支持多种属性名）
        name = (getattr(poi, 'name', None) or
                getattr(poi, 'Name', None) or
                getattr(poi, 'poi_name', None) or
                getattr(poi, 'POI Name', None) or
                getattr(poi, 'Chinese name', None) or
                str(poi.id))

        if name:
            poi_by_name[name.strip()] = poi

            # 添加别名
            for suffix in ["景区", "风景区", "旅游区", "公园", "景点"]:
                if name.endswith(suffix):
                    poi_by_name[name[:-len(suffix)].strip()] = poi

    return poi_by_name
