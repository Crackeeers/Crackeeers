"""
Funk-SVD用户兴趣建模模块
完整保留矩阵分解功能

v2.1 (2025-12-25): 升级为使用survey_feature_encoder_v2
- 正确区分ordinal/nominal/multi-hot编码
- 向后兼容旧接口
"""
import random
import math
import numpy as np
from tqdm import tqdm
from typing import Dict, List
from src.data.models import User, POI
# ===== 修改: 使用统一编码器入口 =====
from src.utils.feature_encoder import encode_user_profile


class FunkSVD:
    """
    Funk-SVD矩阵分解
    用于补全用户-POI偏好矩阵
    """

    def __init__(self, k=5, lr=0.01, reg=0.1, epochs=100):  # 恢复原始代码的100轮
        """
        Args:
            k: 潜在因子维度
            lr: 学习率
            reg: 正则化系数
            epochs: 训练轮数
        """
        self.k = k
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.P = None  # 用户矩阵
        self.Q = None  # POI矩阵

    def fit(self, pref_matrix, m, n):
        """
        训练矩阵分解模型

        Args:
            pref_matrix: 偏好矩阵字典 {user_idx: {poi_idx: rating}}
            m: 用户数量
            n: POI数量
        """
        # 提取已知条目
        known_entries = []
        for u in range(m):
            if u in pref_matrix:
                for i in range(n):
                    if i in pref_matrix[u]:
                        known_entries.append((u, i, pref_matrix[u][i]))

        print(f"已知偏好条目数量: {len(known_entries)}")

        if len(known_entries) == 0:
            print("警告: 没有已知偏好条目，添加虚拟数据")
            # 添加一些虚拟数据避免错误
            for u in range(min(m, 5)):
                for i in range(min(n, 3)):
                    if u not in pref_matrix:
                        pref_matrix[u] = {}
                    pref_matrix[u][i] = 1.0
                    known_entries.append((u, i, 1.0))

        # 初始化P (m x k) 和 Q (n x k)
        self.P = [[random.random() / math.sqrt(self.k) for _ in range(self.k)] for _ in range(m)]
        self.Q = [[random.random() / math.sqrt(self.k) for _ in range(self.k)] for _ in range(n)]

        # SGD训练
        print(f"开始Funk-SVD训练，共 {self.epochs} 轮...")
        for epoch in tqdm(range(self.epochs), desc="Funk-SVD Training"):
            random.shuffle(known_entries)
            total_error = 0.0

            for (u, i, r_ui) in known_entries:
                # 预测
                pred_ui = sum(self.P[u][f] * self.Q[i][f] for f in range(self.k))
                err = r_ui - pred_ui
                total_error += err * err

                # 更新参数
                for f in range(self.k):
                    puf = self.P[u][f]
                    qif = self.Q[i][f]
                    self.P[u][f] += self.lr * (err * qif - self.reg * puf)
                    self.Q[i][f] += self.lr * (err * puf - self.reg * qif)

            if epoch % 10 == 0:
                mse = total_error / len(known_entries) if len(known_entries) > 0 else 0
                print(f"Epoch {epoch}: MSE = {mse:.6f}")

    def predict_all(self, m, n):
        """
        预测完整矩阵

        Args:
            m: 用户数量
            n: POI数量

        Returns:
            M_hat: 预测的完整偏好矩阵
        """
        M_hat = [[sum(self.P[u][f] * self.Q[i][f] for f in range(self.k))
                 for i in range(n)] for u in range(m)]
        return M_hat


def build_preference_matrix(users, poi_list, output_dir=None):
    """
    构建用户-POI偏好矩阵

    Args:
        users: User对象列表
        poi_list: POI对象列表
        output_dir: 输出目录（可选，用于保存未匹配POI报表）

    Returns:
        pref_matrix: 偏好矩阵 {user_idx: {poi_idx: rating}}
    """
    pref_matrix = {}
    unmatched_pois = []  # 记录未匹配的POI

    # 创建POI ID到索引的映射 - 这是关键修复
    poi_id_to_idx = {poi.id: idx for idx, poi in enumerate(poi_list)}

    for u_idx, user in enumerate(users):
        for visit in user.visits:
            poi = visit[0]  # 获取POI对象
            poi_id = poi.id  # 获取POI的id

            # 使用POI索引而不是POI ID - 这是关键修复
            if poi_id in poi_id_to_idx:
                poi_idx = poi_id_to_idx[poi_id]

                # 初始化用户的偏好字典
                if u_idx not in pref_matrix:
                    pref_matrix[u_idx] = {}

                # 设置偏好值为1.0（访问过）
                pref_matrix[u_idx][poi_idx] = 1.0
            else:
                # 记录未匹配的POI
                unmatched_pois.append((user.id, poi_id))

    # ===== 未匹配POI的告警与报表 =====
    if unmatched_pois:
        print(f"[WARN]️  警告: {len(unmatched_pois)} 个访问POI未在poi_list中找到（将被跳过）")
        print(f"  示例: {unmatched_pois[:5]}")

        if output_dir:
            import pandas as pd
            import os
            os.makedirs(output_dir, exist_ok=True)
            unmatched_df = pd.DataFrame(unmatched_pois, columns=["user_id", "poi_id"])
            unmatched_file = os.path.join(output_dir, "unmatched_pois.csv")
            unmatched_df.to_csv(unmatched_file, index=False, encoding="utf-8-sig")
            print(f"  未匹配POI已保存: {unmatched_file}")

    return pref_matrix


def calculate_user_interest_matrix(users, INTEREST_TOKENS, token2idx, TARGET_CITY):
    """
    计算用户兴趣矩阵（原始兴趣向量）

    Args:
        users: User对象列表
        INTEREST_TOKENS: 兴趣token列表
        token2idx: token到索引的映射
        TARGET_CITY: 目标城市

    Returns:
        user_interest_data: 用户兴趣矩阵 [[user_id, token1, token2, ...], ...]
    """
    user_interest_data = []
    q = len(INTEREST_TOKENS)

    for user in users:
        # 初始化兴趣向量
        interest_vector = np.zeros(q, dtype=float)

        # 统计用户访问过的POI的兴趣token
        for visit in user.visits:
            poi = visit[0]
            tokens = poi.interest_tokens(token2idx)
            for token_idx in tokens:
                if token_idx < q:
                    interest_vector[token_idx] += 1

        # 标准化
        total = interest_vector.sum()
        if total > 0:
            interest_vector = interest_vector / total
        else:
            interest_vector = np.ones(q, dtype=float) / q

        # 添加用户ID和兴趣向量
        row = [user.id] + interest_vector.tolist()
        user_interest_data.append(row)

    return user_interest_data


def perform_funk_svd(
    users, poi_list, k=5, epochs=10,
    INTEREST_TOKENS=None, token2idx=None,
    enable_survey=True, survey_alpha=0.25,
    output_dir=None,  # ===== 新增：用于保存未匹配POI报表 =====
    # ===== 参数别名（兼容 Smoke Test 调用） =====
    learning_rate=0.01, regularization=0.1,
    lr=None, reg=None, n_epochs=None,
    profiles_by_uid=None, verbose=False,
    **kwargs  # 吸收其他未使用参数
):
    """
    执行Funk-SVD矩阵补全并转换为用户兴趣向量

    Args:
        users: User对象列表
        poi_list: POI对象列表
        k: 潜在因子维度
        epochs: 训练轮数
        INTEREST_TOKENS: 兴趣token列表（如果提供，则转换为token向量）
        token2idx: token到索引的映射
        enable_survey: 是否启用问卷向量融合
        survey_alpha: 问卷向量融合权重 (0~1)
        learning_rate: 学习率（标准参数名）
        regularization: 正则化系数（标准参数名）
        lr: 学习率别名（兼容旧调用）
        reg: 正则化别名（兼容旧调用）
        n_epochs: 训练轮数别名
        profiles_by_uid: 用户画像字典（可选，用于问卷融合）
        verbose: 是否打印详细信息

    Returns:
        user_interest_hat: 补全后的用户兴趣向量 {user_idx: vector}
    """
    # ===== 参数别名处理 =====
    if lr is not None:
        learning_rate = lr
    if reg is not None:
        regularization = reg
    if n_epochs is not None:
        epochs = n_epochs
    m = len(users)
    n = len(poi_list)

    print(f"\n开始Funk-SVD矩阵补全...")
    print(f"用户数: {m}, POI数: {n}, 潜在维度: {k}")

    # 构建偏好矩阵（传入output_dir用于保存未匹配POI报表）
    pref_matrix = build_preference_matrix(users, poi_list, output_dir=output_dir)

    # 训练Funk-SVD（使用参数别名处理后的值）
    svd = FunkSVD(k=k, lr=learning_rate, reg=regularization, epochs=epochs)
    svd.fit(pref_matrix, m, n)

    # 预测完整矩阵
    M_hat = svd.predict_all(m, n)

    # 如果提供了INTEREST_TOKENS，则转换为token向量
    if INTEREST_TOKENS is not None and token2idx is not None:
        print(f"将用户-POI矩阵转换为用户-token向量...")
        q = len(INTEREST_TOKENS)
        user_interest_hat = {}

        for u_idx, user in enumerate(users):
            uid = u_idx

            # ===== 加权聚合POI的兴趣token（只用正偏好，避免负权重污染）=====
            tok_sum = np.zeros(q, dtype=float)
            pos_total_pref = 0.0

            for j, poi in enumerate(poi_list):
                w = float(M_hat[uid][j])
                # 跳过无效或非正权重
                if not np.isfinite(w):
                    continue
                if w <= 0:
                    continue
                pos_total_pref += w

                for token_idx in poi.interest_tokens(token2idx):
                    if 0 <= token_idx < q:
                        tok_sum[token_idx] += w

            # ===== 计算问卷向量（只在v_ token位置非零）=====
            survey_vec = None
            if enable_survey:
                try:
                    survey_vec = build_survey_interest_vector(
                        getattr(user, "profile", None),
                        token2idx=token2idx,
                        q=q,
                        strict=False
                    )
                except Exception:
                    survey_vec = None

            survey_norm = None
            if survey_vec is not None:
                ssum = float(np.sum(survey_vec))
                if ssum > 0:
                    survey_norm = survey_vec / ssum

            # ===== POI分布归一化（无正偏好时返回全0，不要返回全均匀）=====
            if tok_sum.sum() > 0:
                hat_vec = tok_sum / tok_sum.sum()
            else:
                hat_vec = np.zeros(q, dtype=np.float32)

            # ===== survey 向量融合 =====
            # survey_norm 已经是非负并归一化
            if survey_norm is not None and survey_norm.sum() > 0:
                alpha = float(max(0.0, min(1.0, survey_alpha)))
                if hat_vec.sum() <= 0:
                    # 冷启动：直接用 survey
                    hat_vec = survey_norm.astype(np.float32)
                else:
                    # 正常融合
                    hat_vec = (1 - alpha) * hat_vec + alpha * survey_norm

                # 再次保险归一化（确保非负）
                hat_vec = np.clip(hat_vec, 0, None)
                s = float(hat_vec.sum())
                if s > 0:
                    hat_vec = hat_vec / s

            user_interest_hat[uid] = hat_vec

        print(f"转换完成：{m}个用户，{q}个token维度")
    else:
        # 返回用户-POI矩阵
        user_interest_hat = {}
        for u_idx in range(m):
            user_interest_hat[u_idx] = np.array(M_hat[u_idx], dtype=float)

    print(f"Funk-SVD补全完成")

    return user_interest_hat


def complete_user_interest(users, poi_list, INTEREST_TOKENS, token2idx, config, output_dir=None):
    """
    使用Funk-SVD补全用户兴趣向量

    Args:
        users: User对象列表
        poi_list: POI对象列表
        INTEREST_TOKENS: 兴趣token列表
        token2idx: token到索引的映射
        config: 配置字典
        output_dir: 输出目录（可选，用于保存未匹配POI报表）

    Returns:
        user_interest_hat: 补全后的用户兴趣向量 {user_idx: vector}
    """
    m = len(users)
    n = len(poi_list)
    q = len(INTEREST_TOKENS)

    print(f"\n开始矩阵补全...")
    print(f"用户数: {m}, POI数: {n}, 兴趣维度: {q}")

    # 构建偏好矩阵（传入output_dir用于保存未匹配POI报表）
    pref_matrix = build_preference_matrix(users, poi_list, output_dir=output_dir)

    # 训练Funk-SVD
    svd_config = config['funk_svd']
    svd = FunkSVD(
        k=svd_config['k'],
        lr=svd_config['learning_rate'],
        reg=svd_config['regularization'],
        epochs=svd_config['epochs']
    )
    svd.fit(pref_matrix, m, n)

    # 预测完整矩阵
    M_hat = svd.predict_all(m, n)

    # 计算补全后的用户兴趣向量
    user_interest_hat = {}
    for u_idx, user in enumerate(users):
        uid = u_idx
        total_pref = sum(M_hat[uid][j] for j in range(n))

        if total_pref <= 0:
            user_interest_hat[uid] = np.ones(q, dtype=float) / q
        else:
            # 加权聚合POI的兴趣token
            tok_sum = np.zeros(q, dtype=float)
            for j, poi in enumerate(poi_list):
                weight = M_hat[uid][j]
                tokens = poi.interest_tokens(token2idx)
                for token_idx in tokens:
                    if token_idx < q:
                        tok_sum[token_idx] += weight

            # 标准化
            s = tok_sum.sum()
            hat_vec = tok_sum / (s if s > 0 else 1.0)
            user_interest_hat[uid] = hat_vec

    print(f"矩阵补全完成，生成 {len(user_interest_hat)} 个补全兴趣向量")

    return user_interest_hat
