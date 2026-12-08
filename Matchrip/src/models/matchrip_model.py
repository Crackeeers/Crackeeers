"""
Matchrip Transformer-LSTM核心模型
完整保留10个编码器+注意力机制，使用Transformer-LSTM编码器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

# 导入编码器顺序和前缀定义
from ..utils.feature_encoder import ENCODER_ORDER, ENCODER_PREFIX


class PositionalEncoding(nn.Module):
    """位置编码层"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class TransformerLSTMEncoder(nn.Module):
    """Transformer-LSTM混合编码器（单个编码器单元）"""
    def __init__(self, input_dim, hidden_dim, num_heads=4, num_layers=2, dropout=0.1):
        super(TransformerLSTMEncoder, self).__init__()
        self.hidden_dim = hidden_dim

        # 位置编码
        self.pos_encoder = PositionalEncoding(input_dim)

        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # LSTM层（输出hidden_dim）
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            bidirectional=False,
            batch_first=False
        )

    def forward(self, x):
        """
        Args:
            x: (seq_len, batch, input_dim)
        Returns:
            output: (seq_len, batch, hidden_dim)
            (h, c): LSTM隐藏状态
        """
        # Transformer处理
        x = self.pos_encoder(x)
        transformer_out = self.transformer(x)

        # LSTM处理
        lstm_out, (h, c) = self.lstm(transformer_out)

        return lstm_out, (h, c)


class MatchripModel(nn.Module):
    """
    Matchrip路线生成模型 - Transformer-LSTM版本
    完整保留10个编码器逻辑和所有原始接口
    只将BiLSTM编码器替换为Transformer-LSTM混合编码器
    """

    def __init__(self, num_pois, num_interest_tokens, config):
        super(MatchripModel, self).__init__()

        # 从配置读取参数
        emb_dim_poi = config['embedding_dim_poi']
        emb_dim_cat = config['embedding_dim_cat']
        hidden_dim = config['hidden_dim']

        # Transformer参数（新增，带默认值）
        num_transformer_heads = config.get('num_transformer_heads', 4)
        num_transformer_layers = config.get('num_transformer_layers', 2)
        transformer_dropout = config.get('transformer_dropout', 0.1)

        self.num_interest_tokens = num_interest_tokens
        self.hidden_dim = hidden_dim
        self.grad_clip_value = config['gradient_clip']
        self.epsilon = config['epsilon']
        self.group_norm_mode = config.get('group_norm', 'none')

        # 注意力历史记录
        self.last_attention_history = []
        self.is_recording_attention = False

        # 记录编码器信息
        self.encoder_labels = []
        self.encoder_info = []

        # ===== 方案1.1: 可学习的NULL token（空编码器时输出） =====
        # v4.0: 旧8组 -> 新10组
        self.encoder_keys = ['geo', 'culture', 'industry', 'cognition', 'emotion',
                             'demographic', 'personal_value', 'behavior', 'motive', 'preference']
        self.null_tokens = nn.ParameterDict({
            k: nn.Parameter(torch.zeros(1, 1, hidden_dim)) for k in self.encoder_keys
        })
        # 初始化NULL token（小随机值，避免全0）
        for k in self.encoder_keys:
            nn.init.normal_(self.null_tokens[k], mean=0.0, std=0.02)

        # Embeddings
        self.poi_embedding = nn.Embedding(num_pois, emb_dim_poi)
        self.cat_embedding = nn.Embedding(num_interest_tokens, emb_dim_cat)

        # 编码器骨干选择（支持 MB1-MB5）
        encoder_backbone = config.get('encoder_backbone', 'TransformerLSTMEncoder')

        if encoder_backbone == 'TransformerLSTMEncoder':
            # MB3: 默认 Transformer-LSTM（当前版本）
            self.transformer_lstm_encoder = TransformerLSTMEncoder(
                input_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                num_heads=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        elif encoder_backbone == 'TransLSTMResidualEncoder':
            # MB1: Transformer→LSTM→residual
            from .fusion_blocks import TransLSTMResidualEncoder
            self.transformer_lstm_encoder = TransLSTMResidualEncoder(
                emb_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                nhead=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        elif encoder_backbone == 'ParallelTransLSTMConcatEncoder':
            # MB2: Transformer与LSTM并联，concat融合
            from .fusion_blocks import ParallelTransLSTMConcatEncoder
            self.transformer_lstm_encoder = ParallelTransLSTMConcatEncoder(
                emb_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                nhead=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        elif encoder_backbone == 'ParallelTransLSTMGatedEncoder':
            # MB4: Transformer与LSTM并联，gate融合
            from .fusion_blocks import ParallelTransLSTMGatedEncoder
            self.transformer_lstm_encoder = ParallelTransLSTMGatedEncoder(
                emb_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                nhead=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        elif encoder_backbone == 'ParallelTransLSTMCrossAttnEncoder':
            # MB5: Transformer与LSTM并联，cross-attention融合
            from .fusion_blocks import ParallelTransLSTMCrossAttnEncoder
            self.transformer_lstm_encoder = ParallelTransLSTMCrossAttnEncoder(
                emb_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                nhead=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        elif encoder_backbone == 'MultiGraphGatedGraphTransLSTMEncoder':
            # MB5: 多图门控GNN + Transformer-LSTM
            from .fusion_blocks import MultiGraphGatedGraphTransLSTMEncoder
            self.transformer_lstm_encoder = MultiGraphGatedGraphTransLSTMEncoder(
                emb_dim=emb_dim_cat,
                hidden_dim=hidden_dim,
                nhead=num_transformer_heads,
                num_layers=num_transformer_layers,
                dropout=transformer_dropout
            )
        else:
            raise ValueError(f"Unknown encoder_backbone: {encoder_backbone}")

        # 编码器融合层（10个编码器）- 暂未使用，仅占位
        self.encoder_fusion = nn.Linear(hidden_dim * 10, hidden_dim)

        # ===== [F5方案] 独立的需求侧编码器（双塔结构） =====
        # 当use_dual_tower=True时，需求侧用独立encoder
        self.use_dual_tower = config.get('use_dual_tower', False)
        if self.use_dual_tower:
            # 用和主encoder相同的架构创建demand_encoder
            if encoder_backbone == 'TransformerLSTMEncoder':
                self.demand_encoder = TransformerLSTMEncoder(
                    input_dim=emb_dim_cat, hidden_dim=hidden_dim,
                    num_heads=num_transformer_heads, num_layers=num_transformer_layers,
                    dropout=transformer_dropout)
            elif encoder_backbone == 'MultiGraphGatedGraphTransLSTMEncoder':
                # 对于GE4，demand侧用简单TransformerLSTM（需求侧没有图结构）
                self.demand_encoder = TransformerLSTMEncoder(
                    input_dim=emb_dim_cat, hidden_dim=hidden_dim,
                    num_heads=num_transformer_heads, num_layers=num_transformer_layers,
                    dropout=transformer_dropout)
            else:
                # 默认fallback
                self.demand_encoder = TransformerLSTMEncoder(
                    input_dim=emb_dim_cat, hidden_dim=hidden_dim,
                    num_heads=num_transformer_heads, num_layers=num_transformer_layers,
                    dropout=transformer_dropout)

        # ===== [后续阶段占位] route_type 条件输入 =====
        # 不属于 Step 4 主干，保留层定义以兼容旧 checkpoint，默认不使用
        self.num_route_types = config.get('num_route_types', 5)
        self.route_type_emb = nn.Embedding(self.num_route_types, hidden_dim)
        self.route_type_to_h0 = nn.Linear(hidden_dim, hidden_dim)
        self.route_type_to_c0 = nn.Linear(hidden_dim, hidden_dim)

        # start/end 条件投影层：将 POI embedding 投影到 hidden_dim，注入 encoder context
        self.start_end_proj = nn.Linear(emb_dim_poi, hidden_dim)

        # LSTM解码器 - 保持不变
        self.decoder_cell = nn.LSTMCell(
            input_size=emb_dim_poi + hidden_dim,
            hidden_size=hidden_dim
        )

        # 输出层 - 保持不变
        self.output_fc = nn.Linear(hidden_dim, num_pois)

        # [v1.6] 候选感知打分头：decoder_h × W × poi_emb → scalar
        # 将 hidden_dim 和 emb_dim_poi 投影到共同空间做双线性匹配
        self.cand_proj_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cand_proj_poi = nn.Linear(emb_dim_poi, hidden_dim, bias=False)
        self.cand_gate = nn.Linear(hidden_dim, 1)  # 门控：融合 output_fc 和 candidate_head

        # [v1.6] start/end 条件注入到 decoder init（替代注入 encoder context）
        self.se_to_h0 = nn.Linear(emb_dim_poi * 2, hidden_dim)
        self.se_to_c0 = nn.Linear(emb_dim_poi * 2, hidden_dim)

        # ===== [后续阶段占位] DecoderInit prior 注入层 =====
        # 不属于 Step 4 主干，保留层定义以兼容旧 checkpoint，默认不使用
        self.prior_to_h0 = nn.Linear(22, hidden_dim)
        self.prior_to_c0 = nn.Linear(22, hidden_dim)

        # ===== [D方案] 供需平等的decoder双路初始化 =====
        # 供给侧和需求侧各自聚合后concat投影，初始化decoder h0/c0
        self.sd_to_h0 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.sd_to_c0 = nn.Linear(hidden_dim * 2, hidden_dim)
        # 标志位：是否启用D方案（默认关闭，通过config控制）
        self.use_sd_init = config.get('use_sd_init', False)

    @property
    def _dev(self):
        return next(self.parameters()).device

    def _get_null_token(self, encoder_name):
        """获取null token，支持合并后的组名"""
        if encoder_name in self.null_tokens:
            return self.null_tokens[encoder_name]
        # fallback: 用零向量（不应该走到这里，train.py已预注册）
        return torch.zeros(1, 1, self.hidden_dim, device=next(self.parameters()).device)

    def encode(self, user, interest_vec, start_poi, end_poi, encoder_groups,
               INTEREST_TOKENS, verbose=False,
               ablate_group=None,        # P1-1: zeros_like 替换该组输出
               ablate_token_ids=None):   # P1-3: {group: set(global_token_ids)}
        """
        编码用户兴趣向量（修复版：使用权重值选择top-k特征）

        Args:
            user: User对象
            interest_vec: 用户兴趣向量
            start_poi: 起点POI
            end_poi: 终点POI
            encoder_groups: 编码器分组
            INTEREST_TOKENS: 兴趣token列表
            verbose: 是否显示详细信息

        Returns:
            combined_sequence: 编码器输出序列
        """
        encoder_outputs = []

        if verbose:
            print(f"编码器处理: 兴趣向量长度={len(interest_vec)}, 非零值={np.sum(interest_vec > 0)}")

        # 处理编码器（支持动态分组：用encoder_groups的key，兼容默认10组）
        active_encoder_names = list(encoder_groups.keys()) if encoder_groups else ENCODER_ORDER
        for encoder_name in active_encoder_names:
            # 兼容两种encoder_groups格式：
            # 1. 新格式: {'indices': [...], 'example_tokens': [...]}
            # 2. 旧格式: [...]（直接是索引列表）
            group_data = encoder_groups.get(encoder_name)
            if isinstance(group_data, dict):
                feature_indices = group_data.get('indices', [])
            elif isinstance(group_data, list):
                feature_indices = group_data
            else:
                feature_indices = []

            if feature_indices and len(feature_indices) > 0:
                try:
                    feature_vec = interest_vec[feature_indices]

                    # 修复：使用权重值选择top-k特征，而非仅非零特征
                    # 策略：选择权重最高的top-k个特征（k=min(10, 非零特征数)）
                    non_zero_mask = feature_vec > 0
                    non_zero_count = np.sum(non_zero_mask)

                    if non_zero_count > 0:
                        # 获取非零特征的索引和权重
                        non_zero_local_indices = np.where(non_zero_mask)[0]
                        non_zero_weights = feature_vec[non_zero_local_indices]

                        # 按权重降序排序，选择top-k
                        max_features = min(10, len(non_zero_local_indices))
                        sorted_indices = np.argsort(non_zero_weights)[::-1][:max_features]

                        # 获取选中的特征索引（按权重排序）
                        selected_local_indices = non_zero_local_indices[sorted_indices]
                        selected_feature_indices = [feature_indices[i] for i in selected_local_indices]

                        # [FIX] 获取对应的权重值（归一化）
                        selected_weights = non_zero_weights[sorted_indices]
                        # 归一化权重，使其和为1，保留相对强度信息
                        weight_sum = selected_weights.sum()
                        if weight_sum > 0:
                            normalized_weights = selected_weights / weight_sum
                        else:
                            normalized_weights = np.ones_like(selected_weights) / len(selected_weights)

                        # 创建基础嵌入
                        feature_emb = self.cat_embedding(
                            torch.tensor(selected_feature_indices, dtype=torch.long, device=self._dev)
                        )

                        # [FIX] 注入需求强度 (Intensity Injection)
                        # 将权重转换为Tensor并调整形状以匹配Embedding (Seq, Hidden)
                        # 兴趣越强，Embedding向量的数值越大，Transformer的Attention机制就会越关注它
                        weights_tensor = torch.tensor(
                            normalized_weights, dtype=torch.float32, device=self._dev
                        ).unsqueeze(1)  # Shape: (num_features, 1)

                        # 执行加权：feature_emb * weights_tensor
                        feature_emb = feature_emb * weights_tensor

                        # [Step7A P0-2] 梯度流监测：retain_grad 以便 backward 后读取
                        if getattr(self, '_record_grad', False):
                            feature_emb.retain_grad()

                        # [Step7A P1-3] 维度级 activation ablation：动态匹配 selected_feature_indices
                        if ablate_token_ids and encoder_name in ablate_token_ids:
                            target_global_ids = ablate_token_ids[encoder_name]
                            for local_i, global_id in enumerate(selected_feature_indices):
                                if global_id in target_global_ids:
                                    feature_emb.data[local_i] = 0.0

                        # [B1] Per-group归一化（缓解token数量/权重不平衡）
                        if self.group_norm_mode == 'l2':
                            feature_emb = torch.nn.functional.normalize(feature_emb, p=2, dim=0)
                        elif self.group_norm_mode == 'sqrt_scale':
                            n_tok = feature_emb.size(0)
                            if n_tok > 0:
                                feature_emb = feature_emb / (n_tok ** 0.5)

                        # 通过Transformer-LSTM编码器
                        # [F5方案] 需求侧走独立encoder
                        DEMAND_SET = {'demographic', 'personal_value', 'behavior', 'motive', 'preference'}
                        is_demand = encoder_name in DEMAND_SET or encoder_name.startswith('D_') or encoder_name == 'demand_all'
                        if getattr(self, 'use_dual_tower', False) and is_demand:
                            enc_output, (hidden_state, cell_state) = self.demand_encoder(
                                feature_emb.unsqueeze(1)
                            )
                        else:
                            enc_output, (hidden_state, cell_state) = self.transformer_lstm_encoder(
                                feature_emb.unsqueeze(1)
                            )

                        # [Step7A P0-2] 梯度流监测：retain_grad + 保存引用
                        if getattr(self, '_record_grad', False):
                            enc_output.retain_grad()

                        encoder_info = {
                            'output': enc_output,
                            'name': encoder_name,
                            'feature_count': len(selected_feature_indices),
                            'feature_tokens': [INTEREST_TOKENS[idx]
                                             for idx in selected_feature_indices],
                            'feature_weights': non_zero_weights[sorted_indices].tolist(),
                            'is_empty': False,
                            'out_len': int(enc_output.size(0)),
                            'selected_feature_indices': selected_feature_indices,  # Step7A: 保存用于分析
                        }
                        # [Step7A P0-2] 保存 tensor 引用，backward 后可读 .grad
                        if getattr(self, '_record_grad', False):
                            encoder_info['feature_emb_ref'] = feature_emb
                            encoder_info['enc_output_ref'] = enc_output

                        # [Step7A P1-1] hidden-state ablation: 只改内容，不改 metadata
                        if ablate_group and encoder_name == ablate_group:
                            encoder_info['output'] = torch.zeros_like(encoder_info['output'])
                            encoder_info['ablated'] = True

                        encoder_outputs.append(encoder_info)
                    else:
                        # 使用可学习的NULL token（方案1.1）
                        null_token = self._get_null_token(encoder_name)
                        encoder_info = {
                            'output': null_token,
                            'name': encoder_name,
                            'feature_count': 0,
                            'feature_tokens': [f"{encoder_name}::NULL"],
                            'feature_weights': [],
                            'is_empty': True,
                            'out_len': 1
                        }
                        encoder_outputs.append(encoder_info)

                except Exception as e:
                    if verbose:
                        print(f"{encoder_name} 编码器错误: {e}")
                    # 使用可学习的NULL token（方案1.1）
                    null_token = self.null_tokens[encoder_name]
                    encoder_info = {
                        'output': null_token,
                        'name': encoder_name,
                        'feature_count': 0,
                        'feature_tokens': [f"{encoder_name}::NULL"],
                        'feature_weights': [],
                        'is_empty': True,
                        'out_len': 1
                    }
                    encoder_outputs.append(encoder_info)
            else:
                # 无特征 - 使用可学习的NULL token（方案1.1）
                null_token = self.null_tokens[encoder_name]
                encoder_info = {
                    'output': null_token,
                    'name': encoder_name,
                    'feature_count': 0,
                    'feature_tokens': [f"{encoder_name}::NULL"],
                    'feature_weights': [],
                    'is_empty': True,
                    'out_len': 1
                }
                encoder_outputs.append(encoder_info)

        # 拼接所有编码器输出（完全保留原始逻辑）
        try:
            all_sequences = []
            all_labels = []

            for encoder_info in encoder_outputs:
                seq_output = encoder_info['output']
                seq_len = seq_output.size(0)

                if seq_len > 0:
                    all_sequences.append(seq_output)

                    for i in range(seq_len):
                        token_name = (encoder_info['feature_tokens'][i]
                                    if i < len(encoder_info['feature_tokens'])
                                    else f"{encoder_info['name']}_pos_{i}")
                        short_name = (token_name.split('=')[-1][:15]
                                    if '=' in token_name else token_name[:15])
                        # 使用ENCODER_PREFIX获取编码器前缀
                        encoder_prefix = ENCODER_PREFIX.get(encoder_info['name'], encoder_info['name'][:3])
                        label = f"{encoder_prefix}_{short_name}"
                        all_labels.append(label)

            if all_sequences:
                combined_sequence = torch.cat(all_sequences, dim=0)

                # [FIX-3] 注入 start/end 条件向量到 encoder context
                # 让 start/end 信息通过注意力机制影响每一步解码
                poi_id_to_idx = getattr(self, '_poi_id_to_idx', None)
                if poi_id_to_idx is not None and start_poi is not None and end_poi is not None:
                    start_idx = poi_id_to_idx.get(start_poi.id, 0)
                    end_idx = poi_id_to_idx.get(end_poi.id, 0)
                    start_emb = self.poi_embedding(torch.tensor([start_idx], device=self._dev))  # (1, emb_dim_poi)
                    end_emb = self.poi_embedding(torch.tensor([end_idx], device=self._dev))      # (1, emb_dim_poi)
                    start_cond = self.start_end_proj(start_emb).unsqueeze(0)   # (1, 1, hidden_dim)
                    end_cond = self.start_end_proj(end_emb).unsqueeze(0)       # (1, 1, hidden_dim)
                    combined_sequence = torch.cat([start_cond, combined_sequence, end_cond], dim=0)
                    all_labels = ['START_cond'] + all_labels + ['END_cond']

                self.encoder_labels = all_labels
                self.encoder_info = encoder_outputs

                # ===== [D方案] 聚合供给侧/需求侧向量，供decoder初始化使用 =====
                if self.use_sd_init:
                    SUPPLY_SET = {'geo', 'culture', 'industry', 'cognition', 'emotion'}
                    supply_outs, demand_outs = [], []
                    for ei in encoder_outputs:
                        raw_name = ei['name']
                        # 判断是供给还是需求（匹配前缀或完整名）
                        is_supply = False
                        for s in SUPPLY_SET:
                            if raw_name == s or raw_name.startswith(s[:3]) or s in raw_name:
                                is_supply = True
                                break
                        # 处理合并组名如S_geo_ind、CE等
                        if raw_name.startswith('S_') or raw_name in ('supply_all',):
                            is_supply = True
                        elif raw_name.startswith('D_') or raw_name in ('demand_all',):
                            is_supply = False
                        # 对该编码器输出做mean pooling
                        seq_out = ei['output']  # (seq_len, 1, hidden_dim)
                        pooled = seq_out.mean(dim=0).squeeze(0)  # (hidden_dim,)
                        if is_supply:
                            supply_outs.append(pooled)
                        else:
                            demand_outs.append(pooled)

                    # 分别mean pooling
                    if supply_outs:
                        h_supply = torch.stack(supply_outs, dim=0).mean(dim=0)
                    else:
                        h_supply = torch.zeros(self.hidden_dim, device=self._dev)
                    if demand_outs:
                        h_demand = torch.stack(demand_outs, dim=0).mean(dim=0)
                    else:
                        h_demand = torch.zeros(self.hidden_dim, device=self._dev)
                    # 保存供后续decoder初始化使用
                    self._h_supply = h_supply
                    self._h_demand = h_demand

                return combined_sequence
            else:
                default_output = torch.zeros(1, 1, self.hidden_dim)
                self.encoder_labels = ['default']
                return default_output

        except Exception as e:
            if verbose:
                print(f"编码器序列拼接错误: {e}")
            default_output = torch.zeros(1, 1, self.hidden_dim)
            self.encoder_labels = ['default']
            return default_output

    def init_decoder_state(self, target_route_type=None, device=None,
                           start_poi_idx=None, end_poi_idx=None,
                           prior_z_u=None, prior_eta=0.0):
        """
        初始化解码器状态

        Step 4 主干: 默认返回全零状态 + start/end 条件注入
        后续阶段占位: route_type 条件 / prior DecoderInit 参数保留但默认不生效

        Args:
            target_route_type: [后续阶段] 目标路线类型(默认None=不使用)
            device: 设备
            start_poi_idx: 起点POI索引（注入decoder init）
            end_poi_idx: 终点POI索引（注入decoder init）
            prior_z_u: [后续阶段] 用户供给偏好向量(默认None=不使用)
            prior_eta: [后续阶段] DecoderInit注入强度(默认0=不使用)

        Returns:
            h0: 初始隐藏状态 (hidden_dim,)
            c0: 初始细胞状态 (hidden_dim,)
        """
        if device is None:
            device = next(self.parameters()).device

        # ===== Step 4 主干: 默认全零初态 =====
        h0 = torch.zeros(self.hidden_dim, device=device)
        c0 = torch.zeros(self.hidden_dim, device=device)

        # ===== [D方案] 供需平等双路初始化 =====
        if getattr(self, 'use_sd_init', False):
            h_supply = getattr(self, '_h_supply', None)
            h_demand = getattr(self, '_h_demand', None)
            if h_supply is not None and h_demand is not None:
                sd_cat = torch.cat([h_supply, h_demand], dim=0)  # (hidden_dim*2,)
                h0 = h0 + torch.tanh(self.sd_to_h0(sd_cat))
                c0 = c0 + torch.tanh(self.sd_to_c0(sd_cat))

        # ===== [后续阶段占位] route_type 条件注入 =====
        if target_route_type is not None and not isinstance(target_route_type, str):
            rt_tensor = torch.tensor([target_route_type], dtype=torch.long, device=device)
            rt_emb = self.route_type_emb(rt_tensor)
            h0 = torch.tanh(self.route_type_to_h0(rt_emb)).squeeze(0)
            c0 = torch.tanh(self.route_type_to_c0(rt_emb)).squeeze(0)

        # start/end 条件注入 decoder init
        if start_poi_idx is not None and end_poi_idx is not None:
            se_mode = getattr(self, '_se_mode', 'decoder_init')
            if se_mode == 'decoder_init':
                s_emb = self.poi_embedding(torch.tensor([start_poi_idx], device=device)).squeeze(0)
                e_emb = self.poi_embedding(torch.tensor([end_poi_idx], device=device)).squeeze(0)
                se_cat = torch.cat([s_emb, e_emb], dim=0)
                h0 = h0 + torch.tanh(self.se_to_h0(se_cat))
                c0 = c0 + torch.tanh(self.se_to_c0(se_cat))

        # ===== [后续阶段占位] prior DecoderInit 注入 =====
        if prior_z_u is not None and prior_eta > 0:
            z_u_tensor = torch.tensor(prior_z_u, dtype=torch.float32, device=device)
            h0 = h0 + prior_eta * self.prior_to_h0(z_u_tensor)
            c0 = c0 + prior_eta * self.prior_to_c0(z_u_tensor)

        return h0, c0

    def decode_step(self, prev_token_id, prev_hidden, prev_cell, encoder_states):
        """
        解码一步（完全保留原始逻辑）

        Args:
            prev_token_id: 上一个token的ID
            prev_hidden: 上一个隐藏状态
            prev_cell: 上一个细胞状态
            encoder_states: 编码器状态

        Returns:
            new_h: 新隐藏状态
            new_c: 新细胞状态
            log_probs: 对数概率
            attn_weights: 注意力权重
        """
        prev_token = torch.tensor([prev_token_id], dtype=torch.long, device=self._dev)
        token_embed = self.poi_embedding(prev_token)

        if encoder_states is not None:
            # 计算注意力权重
            if encoder_states.dim() == 3:
                encoder_states_2d = encoder_states.squeeze(1)
            else:
                encoder_states_2d = encoder_states

            # 点积注意力
            scores = torch.matmul(encoder_states_2d, prev_hidden.unsqueeze(1)).squeeze(1)
            scores = scores - scores.max()  # 数值稳定
            attn_weights = F.softmax(scores, dim=0)

            # 检查注意力权重有效性
            if torch.isnan(attn_weights).any() or torch.isinf(attn_weights).any():
                attn_weights = torch.ones_like(scores) / len(scores)

            attn_weights = torch.clamp(attn_weights, min=self.epsilon, max=1.0 - self.epsilon)

            # 记录注意力权重历史（用于可视化）
            if self.is_recording_attention:
                attn_numpy = attn_weights.detach().cpu().numpy()
                self.last_attention_history.append(attn_numpy.copy())

            # 计算上下文向量
            context = torch.matmul(attn_weights.unsqueeze(0), encoder_states_2d).squeeze(0)
        else:
            context = torch.zeros(self.hidden_dim)
            attn_weights = None

        # LSTM输入
        lstm_input = torch.cat([token_embed.squeeze(0), context], dim=0)

        # 解码
        new_h, new_c = self.decoder_cell(
            lstm_input.unsqueeze(0),
            (prev_hidden.unsqueeze(0), prev_cell.unsqueeze(0))
        )
        new_h = new_h.squeeze(0)
        new_c = new_c.squeeze(0)

        # 输出
        logits = self.output_fc(new_h)
        log_probs = F.log_softmax(logits, dim=0)

        # [v1.6] 候选感知打分头（可通过 _use_candidate_head 开关控制）
        if getattr(self, '_use_candidate_head', True):
            h_proj = torch.tanh(self.cand_proj_h(new_h))                    # (hidden_dim,)
            all_poi_emb = self.poi_embedding.weight                          # (num_pois, emb_dim_poi)
            poi_proj = torch.tanh(self.cand_proj_poi(all_poi_emb))          # (num_pois, hidden_dim)
            cand_scores = torch.matmul(poi_proj, h_proj)                     # (num_pois,)
            cand_log_probs = F.log_softmax(cand_scores, dim=0)

            # 门控融合
            gate = torch.sigmoid(self.cand_gate(new_h))                      # (1,) in [0,1]
            fused_log_probs = gate * log_probs + (1.0 - gate) * cand_log_probs
        else:
            fused_log_probs = log_probs

        return new_h, new_c, fused_log_probs, attn_weights

    def forward(self, user, interest_vec, start_poi, end_poi, target_route,
                encoder_groups, INTEREST_TOKENS, target_route_type=None, poi_list=None):
        """
        前向传播（支持条件输入）

        Args:
            user: User对象
            interest_vec: 用户兴趣向量
            start_poi: 起点POI
            end_poi: 终点POI
            target_route: 目标路线
            encoder_groups: 编码器分组
            INTEREST_TOKENS: 兴趣token列表
            target_route_type: 目标路线类型(可选)
            poi_list: POI列表（用于构建id到索引的映射）

        Returns:
            loss: 损失值
        """
        enc_states = self.encode(user, interest_vec, start_poi, end_poi,
                                encoder_groups, INTEREST_TOKENS)

        if target_route is None:
            return enc_states

        # 构建POI id到索引的映射
        if poi_list is not None:
            poi_id_to_idx = {poi.id: idx for idx, poi in enumerate(poi_list)}
        else:
            # 如果没有提供poi_list，尝试从target_route中构建
            poi_id_to_idx = {poi.id: idx for idx, poi in enumerate(target_route)}

        # 将POI id转换为数字索引
        target_ids = []
        for poi in target_route:
            if poi.id in poi_id_to_idx:
                target_ids.append(poi_id_to_idx[poi.id])
            else:
                # 如果找不到，使用位置索引作为fallback
                target_ids.append(len(target_ids))

        # ===== STAGE7: 使用条件初始化解码器 =====
        # [v1.6] 传入 start/end POI 索引用于 decoder init 注入
        start_idx = poi_id_to_idx.get(start_poi.id, 0) if start_poi is not None else None
        end_idx = poi_id_to_idx.get(end_poi.id, 0) if end_poi is not None else None
        h, c = self.init_decoder_state(
            target_route_type, device=enc_states.device,
            start_poi_idx=start_idx, end_poi_idx=end_idx
        )

        loss = 0.0
        valid_steps = 0

        for t in range(1, len(target_ids)):
            prev_id = target_ids[t-1]
            true_id = target_ids[t]
            h, c, log_probs, _ = self.decode_step(prev_id, h, c, enc_states)

            # 检查log_probs有效性
            if torch.isnan(log_probs).any() or torch.isinf(log_probs).any():
                continue

            step_loss = -log_probs[true_id]
            if not torch.isnan(step_loss) and not torch.isinf(step_loss):
                loss += step_loss
                valid_steps += 1

        # 防止除零
        if valid_steps > 0:
            loss = loss / valid_steps
        else:
            loss = torch.tensor(0.0, requires_grad=True, device=self._dev)

        return loss

    def generate_route(self, user, interest_vec, start_poi, end_poi,
                      encoder_groups, INTEREST_TOKENS, max_len=20, beam_size=5):
        """
        使用beam search生成完整路线（完全保留原始逻辑）

        Args:
            user: User对象
            interest_vec: 用户兴趣向量
            start_poi: 起点POI
            end_poi: 终点POI
            encoder_groups: 编码器分组
            INTEREST_TOKENS: 兴趣token列表
            max_len: 最大路线长度
            beam_size: beam搜索宽度

        Returns:
            route: 生成的路线（POI列表）
        """
        from ..generation.beam_search import GridBasedBeamSearch

        # 设置为评估模式
        self.eval()

        # 创建beam search配置
        config = {
            'beam_width': beam_size,
            'length_range': (2, max_len)
        }

        # 需要poi_list来初始化beam search
        if not hasattr(self, 'poi_list'):
            raise AttributeError(
                "MatchripModel需要poi_list属性才能使用generate_route()。"
                "请在模型初始化后设置: model.poi_list = poi_list"
            )

        # 创建beam search实例
        searcher = GridBasedBeamSearch(self, self.poi_list, config)

        # 生成路线
        route, score = searcher.generate_route(
            user, interest_vec, start_poi, end_poi,
            encoder_groups, INTEREST_TOKENS, verbose=False
        )

        return route
