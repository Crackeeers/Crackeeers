# -*- coding: utf-8 -*-
"""
数据质量检查器 - 补全聚类预处理方法（向后兼容）
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataQualityChecker:
    """数据质量检查器"""

    def __init__(self):
        pass

    def check(self, data):
        return {'status': 'ok', 'warnings': []}

    @staticmethod
    def setup_chinese_font_auto():
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        matplotlib.rcParams['axes.unicode_minus'] = False

    @staticmethod
    def preprocess_for_clustering(X, name="data"):
        """去常数列 + 去全NaN列 + 标准化，返回 (X_scaled, keep_cols, report)"""
        report = {'dropped_all_nan': [], 'dropped_constant': []}

        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            arr = X.values.copy()
        else:
            arr = np.array(X, dtype=float)
            cols = [f'col_{i}' for i in range(arr.shape[1])]

        keep_mask = np.ones(len(cols), dtype=bool)

        for i, c in enumerate(cols):
            col_data = arr[:, i]
            if np.all(np.isnan(col_data)):
                keep_mask[i] = False
                report['dropped_all_nan'].append(c)
            elif np.nanstd(col_data) < 1e-10:
                keep_mask[i] = False
                report['dropped_constant'].append(c)

        keep_cols = [c for c, m in zip(cols, keep_mask) if m]
        X_clean = arr[:, keep_mask]

        nan_mask = np.isnan(X_clean)
        if nan_mask.any():
            col_means = np.nanmean(X_clean, axis=0)
            for j in range(X_clean.shape[1]):
                X_clean[nan_mask[:, j], j] = col_means[j]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)

        dropped = report['dropped_all_nan'] + report['dropped_constant']
        if dropped:
            print(f"  [{name}] 删除 {len(dropped)} 列: {dropped[:5]}{'...' if len(dropped)>5 else ''}")
        print(f"  [{name}] 保留 {len(keep_cols)} 列, 标准化完成")

        return X_scaled, keep_cols, report
