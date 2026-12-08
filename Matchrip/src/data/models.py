"""
数据模型定义
"""
import numpy as np


class POI:
    """POI（兴趣点）类"""

    def __init__(self, id, attrs: dict):
        self.id = id
        self.attrs = attrs

        # 兼容：优先 name/Name；否则回退到中文名/景区名称/poi_id
        self.poi_id = attrs.get('poi_id', attrs.get('POI_ID', attrs.get('id', None)))
        self.name = str(
            attrs.get('name')
            or attrs.get('Name')
            or attrs.get('Chinese name')
            or attrs.get('Chinese Name')
            or attrs.get('景区名称')
            or self.poi_id
            or f"POI_{id}"
        )

        self.city = str(attrs.get('city', attrs.get('City', 'CityA')))
        self.lon = float(attrs.get('lon', attrs.get('longitude', attrs.get('经度', np.random.random()))))
        self.lat = float(attrs.get('lat', attrs.get('latitude', attrs.get('纬度', np.random.random()))))

        # 评分和交通
        self.rating = attrs.get('rating', attrs.get('评分', 0))
        self.transportation = attrs.get('Transportation Accessibility', attrs.get('交通通达度', 'unknown'))

        # 文化和行业属性
        self.cultural_attribute = attrs.get('Cultural Attribute', attrs.get('文化属性', 'unknown'))
        self.grade = attrs.get('Scenic Spot Grade', attrs.get('景区等级', 'unknown'))

        # 门票价格：优先 _raw（用于累计/约束）；否则尝试直接转 float；失败则为 0
        raw_price = attrs.get('Ticket Price_raw', attrs.get('Ticket Price', attrs.get('门票价格', 0)))
        try:
            if raw_price is None or (isinstance(raw_price, float) and np.isnan(raw_price)):
                self.ticket_price = 0.0
            else:
                self.ticket_price = float(raw_price)
        except Exception:
            self.ticket_price = 0.0

        # 认知意向特征
        self.leisure_value = attrs.get('Leisure Value', attrs.get('休闲性', 0))
        self.shopping_value = attrs.get('Shopping Value', attrs.get('逛购性', 0))
        self.entertainment_value = attrs.get('Entertainment Value', attrs.get('娱乐性', 0))
        self.health_value = attrs.get('Health & Wellness Value', attrs.get('康养性', 0))
        self.cultural_edu_value = attrs.get('Cultural & Educational Value', attrs.get('文化教育性', 0))
        self.novelty_value = attrs.get('Novelty & Excitement', attrs.get('新鲜刺激感', 0))

        # 情感意向特征
        self.pleasure = attrs.get('Pleasure', attrs.get('愉悦感', 0))
        self.comfort = attrs.get('Comfort', attrs.get('舒适感', 0))
        self.sense_of_gain = attrs.get('Sense of Gain', attrs.get('获得感', 0))
        self.scenic_value = attrs.get('Scenic Value', attrs.get('观赏性', 0))
        self.cultivation_effect = attrs.get('Cultivation (Refinement) Effect', attrs.get('陶冶感', 0))

        # 时间属性（单位：小时）
        # 智能查找时间列：优先 *_raw（避免分箱后的字符串污染）
        self.visit_time = 3.0  # 默认3小时
        hour_keys = [k for k in attrs.keys() if 'hour' in str(k).lower()]
        # 排序：_raw 后缀的优先
        hour_keys.sort(key=lambda k: 0 if str(k).lower().endswith('_raw') else 1)
        for key in hour_keys:
            try:
                self.visit_time = float(attrs[key])
                break
            except Exception:
                continue

        # 如果上面没找到，尝试中文列名（优先使用_raw后缀避免分箱字符串）
        if self.visit_time == 3.0:
            raw_time = attrs.get('平均游览时间（hours）_raw',
                                attrs.get('visit_time_raw',
                                attrs.get('average_visit_time_raw', None)))
            if raw_time is not None:
                try:
                    self.visit_time = float(raw_time)
                except (ValueError, TypeError):
                    pass

            # 如果_raw列也没找到，尝试原始列名（可能是字符串，需要处理）
            if self.visit_time == 3.0:
                fallback_time = attrs.get('平均游览时间（hours）',
                                         attrs.get('visit_time',
                                         attrs.get('average_visit_time', 3.0)))
                try:
                    self.visit_time = float(fallback_time)
                except (ValueError, TypeError):
                    self.visit_time = 3.0  # 默认3小时

    def interest_tokens(self, token2idx):
        """获取POI的兴趣token索引（支持'/'分隔的多值属性）"""
        toks = []
        for k, v in self.attrs.items():
            key = f"{k}={v}"
            if key in token2idx:
                toks.append(token2idx[key])
            elif '/' in str(v):
                # 处理主附文化等多值属性，如 "Cultural Attribute=红色教育文化/历史人文文化"
                for sub_v in str(v).split('/'):
                    sub_key = f"{k}={sub_v.strip()}"
                    if sub_key in token2idx:
                        toks.append(token2idx[sub_key])
        return toks


class User:
    """用户类"""

    def __init__(self, id):
        self.id = id
        self.visits = []  # list of (POI, city, time_spent, season, date) tuples

        # 新增：画像信息（来自问卷）
        self.profile = {}  # dict, 例如 {"age": 25, "income": 3, ...}

        # ===== STAGE1: 新增user_type别名字段 =====
        self.user_type = None   # 游客类型（主字段，来自问卷聚类）
        self.cluster_id = None  # 聚类编号（保留兼容性，与user_type保持一致）

    def add_visit(self, poi, city, time_spent=None, season=None, date=None):
        """添加访问记录"""
        self.visits.append((poi, city, time_spent, season, date))
