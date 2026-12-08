"""
POI数据处理模块
完整保留原始功能，添加全局数值型分箱
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from .models import POI


def standardize_categorical_columns(df_schema):
    """
    标准化分类型列：只做空格清理和前缀剥离，不拼接 "ColName=" 前缀。
    前缀拼接统一由 create_interest_tokens() 负责，避免双前缀问题。

    v4.0 修复 (2026-04-06):
    - 不再在此处拼接 "ColName=Value" 前缀
    - 只做：空格规范化 + 剥离已有前缀 + NaN 填充为 "unknown"
    - 这样 create_interest_tokens() 拿到的是干净的原始值

    Args:
        df_schema: DataFrame

    Returns:
        df_schema: 标准化后的DataFrame
        categorical_mappings: 分类映射信息
    """
    df_schema = df_schema.copy()
    categorical_mappings = {}

    # 定义需要标准化的分类列
    categorical_cols = [
        'Distance from City Center',
        'Transportation Accessibility',
        'Cultural Attribute',
        'Scenic Spot Grade'
    ]

    print(f"Standardizing {len(categorical_cols)} categorical columns...")

    for col in categorical_cols:
        if col not in df_schema.columns:
            continue

        # 跳过数值型列（Transportation Accessibility 可能是 float64）
        if pd.api.types.is_numeric_dtype(df_schema[col]):
            print(f"  [SKIP-NUMERIC] {col} is numeric, will be binned later")
            continue

        values = df_schema[col].dropna()
        if len(values) == 0:
            print(f"  [SKIP] {col} - No valid data")
            continue

        # 只做空格规范化 + 剥离已有前缀，不拼接新前缀
        import re
        prefix = f"{col}="

        def clean_value(x):
            if pd.isna(x):
                return "unknown"
            v = re.sub(r'\s+', ' ', str(x).strip())
            # 剥离已有前缀（防止数据源已带前缀的情况）
            if v.startswith(prefix):
                v = v[len(prefix):]
            return v

        df_schema[col] = df_schema[col].apply(clean_value)

        # 获取唯一值（标准化后）
        unique_values = df_schema[col].dropna().unique().tolist()

        # 保存映射信息
        categorical_mappings[col] = {
            'unique_values': unique_values,
            'count': len(unique_values)
        }

        print(f"  [OK] {col}: {len(unique_values)} categories -> cleaned (no prefix)")

    print(f"[COMPLETE] Categorical standardization: {len(categorical_mappings)} columns")

    return df_schema, categorical_mappings


def apply_quantile_binning_to_all_numeric(df_schema):
    """
    对所有数值型列（除经纬度）应用分位数分箱
    前20% → very_low，20-40% → low，40-60% → mid，60-80% → high，80-100% → very_high

    修复：
    1. 防止Token重复前缀
    2. 健壮处理Ticket Price等包含大量0的列（区分免费与缺失）
    3. 重复分位点时自动降级为等宽分箱

    Args:
        df_schema: 原始POI DataFrame

    Returns:
        df_schema: 分箱后的DataFrame（原数值列被替换为分箱标签）
        bin_mappings: 分箱映射信息
    """
    df_schema = df_schema.copy()
    bin_mappings = {}

    # 定义五档标签
    BIN_LABELS = ['very_low', 'low', 'mid', 'high', 'very_high']

    # 排除的列：经纬度、POI ID等
    exclude_cols = ['longitude', 'latitude', 'lon', 'lat', 'poi_id', 'tid',
                   'Chinese name', 'chinese name', 'name', 'Name', 'city', 'City']

    # 辅助函数：判断是否为 _raw 后缀列
    def _is_raw_copy(col_name: str) -> bool:
        col_l = str(col_name).lower()
        return col_l.endswith("_raw") or col_l.endswith("__raw")

    # 获取所有数值列
    numeric_cols = df_schema.select_dtypes(include=['float64', 'int64']).columns.tolist()

    # 过滤掉要排除的列（包括 _raw 后缀列）
    cols_to_bin = [
        col for col in numeric_cols
        if (not _is_raw_copy(col)) and (col not in exclude_cols) and (not any(ex in str(col) for ex in exclude_cols))
    ]

    print(f"Applying quantile binning to {len(cols_to_bin)} numeric columns...")
    print(f"  v4.0: 分箱后只存纯值标签，不拼 ColName= 前缀")

    binned_count = 0
    for col in cols_to_bin:
        series = df_schema[col]

        # 去除空值后的有效数据
        valid_series = series.dropna()

        # 如果没有有效数据，跳过
        if len(valid_series) == 0:
            print(f"  [SKIP] {col} - No valid data")
            continue

        # Ticket Price 特殊处理（区分免费与缺失）
        if 'ticket' in col.lower() or 'price' in col.lower():
            df_schema[col] = df_schema[col].astype('object')

            # 处理NaN → "unknown"（纯值，不带前缀）
            df_schema.loc[series.isna(), col] = "unknown"

            # 处理0（免费）→ "free"
            df_schema.loc[series == 0, col] = "free"

            # 处理正值（需要分箱）
            pos_mask = (series > 0) & (~series.isna())
            pos_series = series[pos_mask]

            if len(pos_series) == 0:
                print(f"  [TICKET] {col}: 无正值，仅有免费/缺失")
                binned_count += 1
                continue

            # 对正值进行健壮分箱 — 只存纯标签
            try:
                bins = pd.qcut(pos_series, q=4, labels=['low', 'mid', 'high', 'very_high'], duplicates='drop')
                df_schema.loc[pos_mask, col] = bins.astype(str)
                print(f"  [TICKET] {col}: 分位数分箱成功（{bins.nunique()}个箱）")
            except Exception:
                try:
                    bins = pd.cut(pos_series, bins=4, labels=['low', 'mid', 'high', 'very_high'])
                    df_schema.loc[pos_mask, col] = bins.astype(str)
                    print(f"  [TICKET] {col}: 等宽分箱成功（降级）")
                except Exception:
                    df_schema.loc[(series > 0) & (series <= 50), col] = "low"
                    df_schema.loc[(series > 50) & (series <= 100), col] = "mid"
                    df_schema.loc[(series > 100) & (series <= 200), col] = "high"
                    df_schema.loc[series > 200, col] = "very_high"
                    print(f"  [TICKET] {col}: 固定阈值分箱（降级）")

            binned_count += 1
            continue

        # 如果所有值相同，设为 "mid"（纯值）
        if valid_series.nunique() == 1:
            df_schema[col] = df_schema[col].astype('object')
            df_schema.loc[:, col] = "mid"
            print(f"  [SKIP] {col} - All values identical, set to 'mid'")
            binned_count += 1
            continue

        try:
            try:
                bins = pd.qcut(valid_series, q=5, labels=BIN_LABELS, duplicates='drop')
            except ValueError:
                bins = pd.cut(valid_series, bins=5, labels=BIN_LABELS, duplicates='drop')

            quantiles = valid_series.quantile([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

            # v4.0: 只存纯标签值，不拼前缀
            bin_tokens = bins.astype(str)

            df_schema[col] = df_schema[col].astype('object')
            df_schema.loc[valid_series.index, col] = bin_tokens

            # 填充空值 → "unknown"
            if df_schema[col].isna().any():
                df_schema.loc[df_schema[col].isna(), col] = "unknown"

            bin_mappings[col] = {
                'quantiles': quantiles.to_dict(),
                'bins': BIN_LABELS,
                'range': [valid_series.min(), valid_series.max()]
            }

            binned_count += 1
            print(f"  [OK] {col}: [{valid_series.min():.2f}, {valid_series.max():.2f}] -> 5 bins (pure labels)")

        except Exception as e:
            print(f"  [ERROR] {col}: {e}")
            continue

    print(f"[COMPLETE] Quantile binning: {binned_count}/{len(cols_to_bin)} columns binned")

    return df_schema, bin_mappings


def clean_poi_data(df_schema):
    """
    清洗POI数据
    处理空值、异常值，应用分位数分箱和标准化分类列

    Returns:
        df_schema: 清洗并处理后的DataFrame
        bin_mappings: 数值型分箱映射信息
        categorical_mappings: 分类型映射信息
    """
    # 创建副本避免SettingWithCopyWarning
    df_schema = df_schema.copy()

    # 处理空值 - 删除经纬度为空的记录
    df_schema = df_schema.dropna(subset=['latitude', 'longitude'])

    # 🔧v2.3修改：不在分箱前填充数值列的空值
    # 让空值保持为NaN，在分箱时会被标记为unknown
    # 原来的做法（用均值填充）会污染训练分布
    # numeric_cols = df_schema.select_dtypes(include=[np.number]).columns
    # for col in numeric_cols:
    #     if df_schema[col].isna().any():
    #         df_schema.loc[:, col] = df_schema[col].fillna(df_schema[col].mean())

    # 填充文本列的空值
    text_cols = df_schema.select_dtypes(include=[object]).columns
    for col in text_cols:
        df_schema.loc[:, col] = df_schema[col].fillna('unknown')

    # 🔧1 标准化分类型列（Distance, Transportation等）
    df_schema, categorical_mappings = standardize_categorical_columns(df_schema)

    # 🔧1.5 保留后续约束/解释需要的原始数值（不参与分箱）
    preserve_cols = []
    if 'Ticket Price' in df_schema.columns:
        preserve_cols.append('Ticket Price')
    # 兼容所有"时长/游玩时间"列（列名含 hour/hours）
    for col in df_schema.columns:
        if 'hour' in str(col).lower() and col not in preserve_cols:
            preserve_cols.append(col)

    for col in preserve_cols:
        raw_col = f"{col}_raw"
        if raw_col not in df_schema.columns:
            df_schema[raw_col] = df_schema[col]
            print(f"  [PRESERVE] {col} -> {raw_col} (保留原始数值)")

    # 🔧2 应用分位数分箱到所有数值型列（除经纬度和_raw列）
    df_schema, bin_mappings = apply_quantile_binning_to_all_numeric(df_schema)

    return df_schema, bin_mappings, categorical_mappings


def extract_interest_dimensions(df_schema, bin_size=5):
    """
    提取兴趣维度
    将POI属性离散化为兴趣token

    Args:
        df_schema: POI数据DataFrame
        bin_size: 数值分箱数量

    Returns:
        dim_values: 字典，维度名 -> 可能取值列表
        INTEREST_TOKENS: 所有兴趣token列表
        token2idx: token到索引的映射
    """
    # 排除不参与兴趣建模的列
    _DROP_KEYS = set(['tid', 'poi_id'])
    INTEREST_DIMS = [c for c in df_schema.columns if c not in _DROP_KEYS]

    # 将每个维度离散化
    dim_values = {}
    for col in INTEREST_DIMS:
        s = df_schema[col]
        if s.isna().all():
            dim_values[col] = ['<MISSING>']
            continue

        if pd.api.types.is_numeric_dtype(s):
            s = s.astype(float).dropna()
            uniq = np.unique(s.values)
            if len(uniq) < 2:
                dim_values[col] = [f"{uniq[0]:.4g}"]
                continue
            try:
                bins = pd.qcut(s, q=bin_size, duplicates='drop')
                vals = sorted(list(set(bins.astype(str))))
            except Exception:
                bins = pd.cut(s, bins=bin_size, duplicates='drop')
                vals = sorted(list(set(bins.astype(str))))
            if len(vals) < 2:
                lo, hi = float(s.min()), float(s.max())
                if lo == hi:
                    dim_values[col] = [f"{lo:.4g}"]
                else:
                    edges = np.linspace(lo - 1e-9, hi + 1e-9, bin_size + 1)
                    vals = [f"({edges[i]:.4g},{edges[i+1]:.4g}]" for i in range(bin_size)]
                    dim_values[col] = vals
            else:
                dim_values[col] = vals
        else:
            vals = df_schema[col].astype(str).fillna('<MISSING>').unique().tolist()
            dim_values[col] = vals

    # 生成所有兴趣token
    INTEREST_TOKENS = [f"{col}={v}" for col, vals in dim_values.items() for v in vals]
    if len(INTEREST_TOKENS) == 0:
        INTEREST_TOKENS = ["GENERIC"]

    token2idx = {t: i for i, t in enumerate(INTEREST_TOKENS)}

    return dim_values, INTEREST_TOKENS, token2idx


def load_poi_data(poi_schema_file):
    """
    加载POI数据

    Args:
        poi_schema_file: POI数据文件路径

    Returns:
        poi_list: POI对象列表
        poi_by_id: poi_id到POI对象的映射
        idx2poi: 索引到POI对象的映射
        df_schema: 清洗并处理后的DataFrame
        bin_mappings: 数值型分箱映射信息
        categorical_mappings: 分类型映射信息
    """
    # 读取POI数据
    df_schema = pd.read_excel(poi_schema_file)

    # ===== STAGE0: 统一POI ID类型 =====
    # 如果存在poi_id列，将其规范化为字符串类型
    if 'poi_id' in df_schema.columns:
        df_schema['poi_id'] = df_schema['poi_id'].astype(str).str.strip()

    # 清洗数据并应用分箱和标准化
    df_schema, bin_mappings, categorical_mappings = clean_poi_data(df_schema)

    # 创建POI对象
    poi_list = []
    poi_by_id = {}
    next_poi_id = 0

    for index, row in df_schema.iterrows():
        attrs = row.to_dict()
        poi = POI(next_poi_id, attrs)
        poi_list.append(poi)

        # 如果有poi_id列，建立映射 (已在上面统一为字符串)
        if 'poi_id' in row:
            poi_id_str = str(row['poi_id']).strip()
            poi_by_id[poi_id_str] = poi

        # 同时支持通过中文名称查找 (如果存在Chinese name列)
        if 'Chinese name' in row:
            chinese_name = str(row['Chinese name']).strip()
            poi_by_id[chinese_name] = poi

        next_poi_id += 1

    # 内部id到POI对象的映射
    idx2poi = {p.id: p for p in poi_list}

    print(f"成功加载 {len(poi_list)} 个POI")
    print(f"[OK] poi_by_id支持通过英文ID和中文名称查找")

    return poi_list, poi_by_id, idx2poi, df_schema, bin_mappings, categorical_mappings


def extract_categories(df_schema):
    """
    提取POI类别信息

    Returns:
        CATEGORIES: 类别列表
        CATEGORY_COL: 类别列名
    """
    _CAND_CATEGORY = ['category', 'Category', 'Type of Tourism Resource',
                      'type_of_tourism_resource', '资源类型', '主题', 'theme']
    CATEGORY_COL = None
    for c in _CAND_CATEGORY:
        if c in df_schema.columns:
            CATEGORY_COL = c
            break

    if CATEGORY_COL is not None:
        cats = df_schema[CATEGORY_COL].dropna().astype(str).unique().tolist()
        CATEGORIES = sorted([c for c in cats if c.strip() != "" and c.lower() != "nan"])
    else:
        CATEGORIES = []

    if not CATEGORIES:
        CATEGORIES = ['Unknown']

    return CATEGORIES, CATEGORY_COL
