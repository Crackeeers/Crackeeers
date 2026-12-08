# -*- coding: utf-8 -*-
"""
通用工具函数
"""
import os
import yaml
import random
import numpy as np
import torch


def load_config(config_path='config/config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_random_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(directory):
    """确保目录存在"""
    os.makedirs(directory, exist_ok=True)


def safe_normalize_vector(vec):
    """安全归一化向量（避免除零）"""
    norm = np.linalg.norm(vec)
    if norm < 1e-10:
        return vec
    return vec / norm


def euclidean_distance(poi1, poi2):
    """计算两个POI之间的欧氏距离（基于经纬度）"""
    lat1, lon1 = float(getattr(poi1, 'lat', 0)), float(getattr(poi1, 'lon', 0))
    lat2, lon2 = float(getattr(poi2, 'lat', 0)), float(getattr(poi2, 'lon', 0))
    return np.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2)
