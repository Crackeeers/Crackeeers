# -*- coding: utf-8 -*-
"""
产物加载器：统一加载离线构建的全部 demo 产物
在线 demo 启动时调用一次，后续所有 service/tool 共享
"""
import json
import pickle
import torch
from pathlib import Path
from typing import Dict, Any, Optional

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.matchrip_model import MatchripModel
from src.data.models import POI


class ArtifactStore:
    """全局产物容器，所有 service 从这里取数据"""

    def __init__(self):
        self.ready = False
        # POI
        self.poi_list = []
        self.poi_index = []          # list of dict, 前端展示用
        self.poi_by_id = {}          # poi_id_str -> POI
        self.poi_by_name = {}        # 中文名 -> POI
        self.poi_id_to_idx = {}      # poi.id (int) -> list index
        self.city_pois = {}          # city -> [POI, ...]
        # Token
        self.INTEREST_TOKENS = []
        self.token2idx = {}
        self.encoder_groups = {}
        self.q = 0
        # 画像中心仅包含各分组的偏好均值与人数。
        self.persona_dimensions = []
        self.persona_groups = {}
        # Route typing
        self.rt_scaler = None
        self.rt_kmeans = None
        # SD matching
        self.P_matrix = None
        self.Score_matrix = None
        self.C_matrix = None
        self.Lift_matrix = None
        self.user_types_list = []
        self.route_types_list = []
        self.sd_heatmap = {}
        # Model
        self.model = None
        self.model_config = {}
        # Graph data (MB5)
        self.graphs = None  # dict: {'geo', 'culture', 'industry', 'cognition', 'emotion'}
        self.poi_raw_features = None  # Tensor (N_poi, 11), MB5 需要


def load_artifacts(assets_dir: Optional[str] = None) -> ArtifactStore:
    """
    加载全部离线产物，返回 ArtifactStore

    Args:
        assets_dir: demo_assets 目录路径，默认自动定位
    """
    if assets_dir is None:
        assets_dir = Path(__file__).resolve().parent.parent / 'data' / 'demo_assets'
    else:
        assets_dir = Path(assets_dir)

    store = ArtifactStore()

    print("[ArtifactLoader] 开始加载产物...")

    # ── 1. POI ──
    with open(assets_dir / 'poi_list.pkl', 'rb') as f:
        store.poi_list = pickle.load(f)
    with open(assets_dir / 'poi_index.json', 'r', encoding='utf-8') as f:
        store.poi_index = json.load(f)

    store.poi_id_to_idx = {poi.id: i for i, poi in enumerate(store.poi_list)}
    for info in store.poi_index:
        poi = store.poi_list[info['id']]
        store.poi_by_id[info['poi_id']] = poi
        store.poi_by_name[info['name']] = poi
        city = info['city']
        if city not in store.city_pois:
            store.city_pois[city] = []
        store.city_pois[city].append(poi)
    print(f"  POI: {len(store.poi_list)} 个, {len(store.city_pois)} 个城市")

    # ── 2. Token 系统 ──
    with open(assets_dir / 'token_config.json', 'r', encoding='utf-8') as f:
        tc = json.load(f)
    if isinstance(tc, dict):
        store.INTEREST_TOKENS = tc['INTEREST_TOKENS']
        store.token2idx = tc['token2idx']
        store.q = tc['total_tokens']
    elif isinstance(tc, list):
        store.INTEREST_TOKENS = [t['name'] for t in tc]
        store.token2idx = {t['name']: t['id'] for t in tc}
        store.q = len(tc)

    with open(assets_dir / 'encoder_groups.json', 'r', encoding='utf-8') as f:
        store.encoder_groups = json.load(f)
    print(f"  Token: {store.q} 个, 编码器: {list(store.encoder_groups.keys())}")

    # ── 3. 群体画像统计 ──
    with open(assets_dir / 'public_personas.json', encoding='utf-8') as f:
        personas = json.load(f)
    store.persona_dimensions = personas['dimensions']
    store.persona_groups = {group['type']: group for group in personas['groups']}

    # ── 4. 路线分型 ──
    with open(assets_dir / 'route_type_artifacts.pkl', 'rb') as f:
        rta = pickle.load(f)
    store.rt_scaler = rta['scaler']
    store.rt_kmeans = rta['kmeans']

    # ── 5. 供需匹配 ──
    with open(assets_dir / 'sd_matrices.pkl', 'rb') as f:
        sd = pickle.load(f)
    store.P_matrix = sd['P_matrix']
    store.Score_matrix = sd['Score_matrix']
    store.C_matrix = sd['C_matrix']
    store.Lift_matrix = sd['Lift_matrix']
    store.user_types_list = sd['user_types_list']
    store.route_types_list = sd['route_types_list']

    with open(assets_dir / 'sd_heatmap_data.json', 'r', encoding='utf-8') as f:
        store.sd_heatmap = json.load(f)
    print(f"  SD矩阵: {store.P_matrix.shape}, "
          f"用户类型: {store.user_types_list}, 路线类型: {store.route_types_list}")

    # ── 6. 模型（MB5 MultiGraph_GatedGraph_TransLSTM）──
    mb5_path = assets_dir / 'mb5_model.pt'
    mb4_path = assets_dir / 'mb4_model.pt'
    decon_path = assets_dir / 'model_decon.pt'

    if mb5_path.exists():
        ckpt = torch.load(mb5_path, map_location='cpu', weights_only=True)
        store.model_config = ckpt['model_config']
        backbone = ckpt['model_config'].get('encoder_backbone', 'MultiGraphGatedGraphTransLSTMEncoder')
        print(f"  加载 MB5 ({backbone}) 模型...")

        model = MatchripModel(
            ckpt['num_pois'], ckpt['num_tokens'], ckpt['model_config']
        )

        # 直接加载权重（MatchripModel已根据backbone创建正确的encoder）
        state_dict = ckpt['model_state_dict']
        model_state = model.state_dict()
        filtered_state = {}
        for k, v in state_dict.items():
            if k in model_state and v.shape == model_state[k].shape:
                filtered_state[k] = v
            elif k in model_state:
                print(f"  [SKIP] {k}: ckpt shape {v.shape} != model shape {model_state[k].shape}")
        missing, unexpected = model.load_state_dict(filtered_state, strict=False)
        n_loaded = len(filtered_state)
        n_total = len(model_state)
        print(f"  权重加载: {n_loaded}/{n_total} keys, {len(missing)} missing, {len(unexpected)} unexpected")
        model.eval()
        model._use_candidate_head = False
        store.model = model
        print(f"  MB5 模型: {ckpt['num_pois']} POIs, {ckpt['num_tokens']} tokens")

        # ── 7. 图数据 + POI特征 ──
        graphs_path = assets_dir / 'mb5_graphs.pkl'
        if graphs_path.exists():
            with open(graphs_path, 'rb') as f:
                raw_graphs = pickle.load(f)
            # 兼容新旧 key 格式
            key_map = {
                'geo_attr': 'geo', 'culture_attr': 'culture',
                'industry_attr': 'industry', 'market_attr': 'cognition',
            }
            store.graphs = {}
            for k, v in raw_graphs.items():
                new_key = key_map.get(k, k)
                store.graphs[new_key] = v
            # 如果缺 emotion，用 cognition 复制一份
            if 'emotion' not in store.graphs and 'cognition' in store.graphs:
                store.graphs['emotion'] = store.graphs['cognition'].clone()
            first_key = list(store.graphs.keys())[0]
            print(f"  图数据: {list(store.graphs.keys())}, "
                  f"shape={store.graphs[first_key].shape}")
        else:
            print("  [WARN] mb5_graphs.pkl 不存在，图增强不可用")

        feat_path = assets_dir / 'mb5_poi_features.pkl'
        if feat_path.exists():
            with open(feat_path, 'rb') as f:
                store.poi_raw_features = pickle.load(f)
            print(f"  POI特征: shape={store.poi_raw_features.shape}")
        else:
            print("  [WARN] mb5_poi_features.pkl 不存在，图增强不可用")

    elif mb4_path.exists():
        # Fallback: 加载旧的 Decon 模型
        print("  加载 Decon 模型 (fallback)...")
        ckpt = torch.load(decon_path, map_location='cpu', weights_only=False)
        store.model_config = ckpt['model_config']
        model = MatchripModel(
            ckpt['num_pois'], ckpt['num_tokens'], ckpt['model_config']
        )
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        model._use_candidate_head = False
        store.model = model
        print(f"  Decon 模型: {ckpt['num_pois']} POIs, {ckpt['num_tokens']} tokens")

    store.ready = True
    print("[ArtifactLoader] 全部产物加载完成!")
    return store


class _MultiGraphGatedWrapper(torch.nn.Module):
    """包装 MultiGraphGatedGraphTransLSTMEncoder，使 forward(x) 接口兼容 MatchripModel.encode()"""

    def __init__(self, inner_encoder):
        super().__init__()
        self.inner = inner_encoder
        self.hidden_dim = inner_encoder.hidden_dim
        self._current_poi_raw_features = None
        self._current_poi_indices = None
        self._current_A_geo = None
        self._current_A_cul = None
        self._current_A_ind = None
        self._current_A_cog = None
        self._current_A_emo = None

    def set_graph_context(self, poi_raw_features, poi_indices,
                          A_geo, A_cul, A_ind, A_cog, A_emo, **kwargs):
        """设置当前样本的图上下文（5路图对齐5供给侧编码器）"""
        self._current_poi_raw_features = poi_raw_features
        self._current_poi_indices = poi_indices
        self._current_A_geo = A_geo
        self._current_A_cul = A_cul
        self._current_A_ind = A_ind
        self._current_A_cog = A_cog
        self._current_A_emo = A_emo

    def forward(self, x):
        return self.inner(
            x,
            poi_raw_features=self._current_poi_raw_features,
            poi_indices=self._current_poi_indices,
            A_geo=self._current_A_geo,
            A_cul=self._current_A_cul,
            A_ind=self._current_A_ind,
            A_cog=self._current_A_cog,
            A_emo=self._current_A_emo,
        )


class _GraphBiasTransformerWrapper(torch.nn.Module):
    """包装 GraphBiasTransformerEncoder（MB4 fallback 用）"""

    def __init__(self, inner_encoder):
        super().__init__()
        self.inner = inner_encoder
        self.hidden_dim = inner_encoder.hidden_dim
        self._current_poi_indices = None
        self._current_A_tr = None
        self._current_A_geo = None
        self._current_A_co = None
        self._current_A_cat = None

    def set_graph_context(self, poi_indices, A_tr, A_geo, A_co, A_cat,
                          **kwargs):
        self._current_poi_indices = poi_indices
        self._current_A_tr = A_tr
        self._current_A_geo = A_geo
        self._current_A_co = A_co
        self._current_A_cat = A_cat

    def forward(self, x):
        return self.inner(
            x,
            poi_indices=self._current_poi_indices,
            A_tr=self._current_A_tr,
            A_geo=self._current_A_geo,
            A_co=self._current_A_co,
            A_cat=self._current_A_cat,
        )
