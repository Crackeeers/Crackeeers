"""
用户数据处理模块
"""
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple, Any
from .models import User, POI
from ..utils.common import safe_normalize_vector


def load_user_data(user_visits_file, poi_by_id, profiles_df=None):
    """
    加载用户访问数据

    Args:
        user_visits_file: 用户访问记录文件路径
        poi_by_id: poi_id到POI对象的映射
        profiles_df: 问卷画像DataFrame（可选，含 'user_id' 列）

    Returns:
        users: User对象列表
        user_id_to_idx: 用户ID到索引的映射
    """
    # 读取用户访问记录
    df_user_visits = pd.read_excel(user_visits_file)

    # ===== STAGE0: 统一ID类型 =====
    # 将userid和poi_id规范化为字符串类型并去除空白
    df_user_visits["userid"] = df_user_visits["userid"].astype(str).str.strip()
    if "poi_id" in df_user_visits.columns:
        df_user_visits["poi_id"] = df_user_visits["poi_id"].astype(str).str.strip()

    # 如果传入了画像表，先做一个 user_id -> profile dict
    profile_map = {}
    if profiles_df is not None:
        print(f"正在整合 {len(profiles_df)} 个用户的画像数据...")
        for _, row in profiles_df.iterrows():
            # ===== STAGE0: 确保key使用字符串类型 =====
            uid = str(row["user_id"]).strip()
            profile_map[uid] = row.to_dict()
        print(f"[OK] 画像映射构建完成，包含 {len(profile_map)} 个用户")

    # 创建用户对象
    users = []
    missing_pois = []
    users_dict = {}  # 临时字典避免重复创建用户

    for user_id in df_user_visits['userid'].unique():
        # ===== STAGE0: 创建User时使用字符串ID =====
        user_id_str = str(user_id).strip()

        if user_id_str not in users_dict:
            user = User(user_id_str)

            # 如果有画像信息，则挂在 user.profile 上
            if user_id_str in profile_map:
                user.profile = profile_map[user_id_str]

            users_dict[user_id_str] = user
        else:
            user = users_dict[user_id_str]

        # 处理该用户的所有访问记录
        user_visits = df_user_visits[df_user_visits['userid'] == user_id]

        for _, visit in user_visits.iterrows():
            poi_id_str = str(visit['poi_id']).strip()
            poi = poi_by_id.get(poi_id_str)
            if poi is not None:
                # 添加访问记录（包含更多特征）
                time_spent = visit.get('time_spent')
                season = visit.get('season')
                date = visit.get('date')
                user.add_visit(poi, visit['city'], time_spent, season, date)
            else:
                if poi_id_str not in missing_pois:
                    missing_pois.append(poi_id_str)
                    print(f"警告: POI ID {poi_id_str} 未找到")

    # 转换为列表
    users = list(users_dict.values())

    # 创建用户ID到索引的映射
    user_id_to_idx = {u.id: i for i, u in enumerate(users)}

    # 统计画像集成情况
    users_with_profile = sum(1 for u in users if u.profile)
    users_without_profile = len(users) - users_with_profile

    print(f"成功加载 {len(users)} 个用户")
    print(f"  - 包含画像信息: {users_with_profile} 个")
    print(f"  - 无画像信息: {users_without_profile} 个")

    if missing_pois:
        print(f"共有 {len(missing_pois)} 个POI未找到")

    return users, user_id_to_idx


def calculate_user_interest_vectors(users, INTEREST_TOKENS, token2idx, target_city):
    """
    计算原始用户兴趣向量（基于历史访问）

    Args:
        users: User对象列表
        INTEREST_TOKENS: 兴趣token列表
        token2idx: token到索引的映射
        target_city: 目标城市

    Returns:
        user_interest_data: 用户兴趣数据列表
        user_interest_df: 用户兴趣DataFrame
    """
    user_interest_data = []
    q = len(INTEREST_TOKENS)

    print("计算用户兴趣向量...")
    for user in tqdm(users, desc="Calculating user interest vectors"):
        # 获取非目标城市的访问记录
        visits_other_cities = [poi for (poi, city, time_spent, season, date) in user.visits
                              if city != target_city]

        if len(visits_other_cities) == 0:
            visits_other_cities = [poi for (poi, city, time_spent, season, date) in user.visits]

        # 统计每个token的出现次数
        cnt = np.zeros(q, dtype=float)

        for poi in visits_other_cities:
            if poi is not None:
                tokens = poi.interest_tokens(token2idx)
                for token in tokens:
                    if token < q:  # 边界检查
                        cnt[token] += 1

        # 标准化为概率分布
        interest_vec = safe_normalize_vector(cnt)

        # 调试信息
        non_zero_count = np.sum(interest_vec > 0)
        if non_zero_count == 0:
            print(f"警告: 用户 {user.id} 的兴趣向量全为0")

        user_interest_data.append([user.id] + interest_vec.tolist())

    # 创建DataFrame
    columns = ['User_ID'] + INTEREST_TOKENS
    user_interest_df = pd.DataFrame(user_interest_data, columns=columns)

    print(f"用户兴趣向量计算完成，维度: {len(INTEREST_TOKENS)}")

    return user_interest_data, user_interest_df


# ============================================================================
# Step 5: 问卷用户加载与集成
# ============================================================================

def load_users_from_wjx_survey(
    xlsx_path: str,
    poi_by_id: Dict[str, POI],
    *,
    id_col: str = "序号",
    skip_attention_check: bool = False,
    verbose: bool = True
) -> Tuple[List[User], Dict[str, int], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    从问卷星导出文件加载用户（纯问卷数据源，不依赖访问记录）

    Args:
        xlsx_path: 问卷星导出的xlsx文件路径
        poi_by_id: poi_id到POI对象的映射（用于后续路线匹配）
        id_col: 用户ID列名
        skip_attention_check: 是否跳过注意力检查
        verbose: 是否打印详细信息

    Returns:
        users: User对象列表
        user_id_to_idx: {user_id: index}
        profiles_by_uid: {uid: profile_dict} 标准化画像
        routes_by_uid: {uid: RouteParseResult} 解析后的路线
    """
    from ..utils.survey_profile_processor import load_wjx_profiles_and_routes

    # 加载问卷数据
    profiles_by_uid, routes_by_uid, bad_rows = load_wjx_profiles_and_routes(
        xlsx_path,
        id_col=id_col,
        skip_attention_check=skip_attention_check,
        verbose=verbose
    )

    # 创建User对象
    users = []
    for uid, profile in profiles_by_uid.items():
        user = User(uid)
        user.profile = profile  # 挂载标准化画像
        user.survey_profile = profile  # 兼容旧属性名

        # 如果有解析的路线，挂载到user
        if uid in routes_by_uid:
            route_result = routes_by_uid[uid]
            user.survey_route = route_result.poi_seq  # 景点名序列
            user.survey_city_seq = route_result.city_seq  # 城市序列
            user.survey_city2poi = route_result.city2poi  # 城市到景点映射

        users.append(user)

    # 创建索引映射
    user_id_to_idx = {u.id: i for i, u in enumerate(users)}

    if verbose:
        users_with_route = sum(1 for u in users if hasattr(u, 'survey_route') and u.survey_route)
        print(f"[OK] 从问卷创建 {len(users)} 个用户")
        print(f"  - 有路线数据: {users_with_route} ({users_with_route*100/max(len(users),1):.1f}%)")

    return users, user_id_to_idx, profiles_by_uid, routes_by_uid


def merge_wjx_profiles_to_users(
    users: List[User],
    profiles_by_uid: Dict[str, Dict[str, Any]],
    routes_by_uid: Dict[str, Any] = None,
    *,
    join_key: str = "id",
    verbose: bool = True
) -> int:
    """
    将问卷画像数据合并到已有的User对象上

    用于：已有用户访问记录，需要补充问卷画像的场景

    Args:
        users: 已有的User对象列表
        profiles_by_uid: {uid: profile_dict} 从问卷解析的画像
        routes_by_uid: {uid: RouteParseResult} 从问卷解析的路线（可选）
        join_key: 关联键（默认用user.id匹配profiles_by_uid的key）
        verbose: 是否打印统计

    Returns:
        matched_count: 成功匹配的用户数
    """
    matched_count = 0

    for user in users:
        # 获取关联键
        if join_key == "id":
            uid = str(user.id).strip()
        else:
            uid = str(getattr(user, join_key, user.id)).strip()

        # 匹配画像
        if uid in profiles_by_uid:
            user.profile = profiles_by_uid[uid]
            user.survey_profile = profiles_by_uid[uid]
            matched_count += 1

            # 匹配路线（如果有）
            if routes_by_uid and uid in routes_by_uid:
                route_result = routes_by_uid[uid]
                user.survey_route = route_result.poi_seq
                user.survey_city_seq = route_result.city_seq
                user.survey_city2poi = route_result.city2poi

    if verbose:
        print(f"[OK] 问卷画像合并: {matched_count}/{len(users)} 用户匹配成功 ({matched_count*100/max(len(users),1):.1f}%)")

    return matched_count


def create_users_from_profiles(
    profiles_by_uid: Dict[str, Dict[str, Any]],
    routes_by_uid: Dict[str, Any] = None,
    verbose: bool = True
) -> Tuple[List[User], Dict[str, int]]:
    """
    直接从问卷画像创建User对象（不需要访问记录）

    适用于：训练数据完全来自问卷的场景

    Args:
        profiles_by_uid: {uid: profile_dict}
        routes_by_uid: {uid: RouteParseResult}
        verbose: 是否打印统计

    Returns:
        users: User对象列表
        user_id_to_idx: {user_id: index}
    """
    users = []

    for uid, profile in profiles_by_uid.items():
        user = User(uid)
        user.profile = profile
        user.survey_profile = profile

        if routes_by_uid and uid in routes_by_uid:
            route_result = routes_by_uid[uid]
            user.survey_route = route_result.poi_seq
            user.survey_city_seq = route_result.city_seq
            user.survey_city2poi = route_result.city2poi

        users.append(user)

    user_id_to_idx = {u.id: i for i, u in enumerate(users)}

    if verbose:
        users_with_route = sum(1 for u in users if hasattr(u, 'survey_route') and u.survey_route)
        print(f"[OK] 从画像创建 {len(users)} 个用户")
        print(f"  - 有路线数据: {users_with_route}")

    return users, user_id_to_idx
