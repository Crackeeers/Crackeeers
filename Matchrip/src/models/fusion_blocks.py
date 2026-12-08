# -*- coding: utf-8 -*-
"""
融合编码器模块（Stage 2）

所有融合编码器统一接口：
    encode(token_indices) -> (enc_out, (h_init, c_init))
        enc_out: (seq_len, 1, hidden_dim) - encoder memory for attention
        h_init:  (1, hidden_dim) - decoder初始hidden state
        c_init:  (1, hidden_dim) - decoder初始cell state

共16个融合编码器类，分属三大家族：
I.  Transformer-LSTM家族 (5个新增): TL2-TL6
II. Transformer-BiLSTM家族 (5个新增): TB1, TB3-TB6
III.Graph-Enhanced家族 (6个新增): GE1-GE6
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .graph_builders import extract_sample_graph_bias


# ======================================================================
# 共享组件
# ======================================================================

class _PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0)]


def _make_transformer_encoder(d_model, nhead, num_layers, hidden_dim, dropout):
    """创建标准TransformerEncoder"""
    enc_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=min(nhead, d_model),
        dim_feedforward=hidden_dim * 2, dropout=dropout,
        batch_first=False,
    )
    return nn.TransformerEncoder(enc_layer, num_layers=num_layers)


# ======================================================================
# I. Transformer-LSTM 家族 (TL2-TL6)
# ======================================================================

class TransLSTMResidualEncoder(nn.Module):
    """TL2: Transformer→LSTM→residual (串联式)"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: (seq, 1, emb_dim)
        x = self.input_proj(x)
        x_res = x
        x = self.pos_enc(x)
        h_trans = self.transformer(x)
        h_lstm, (h_final, c_final) = self.lstm(h_trans)
        out = self.layer_norm(h_lstm + x_res)  # residual
        return out, (h_final.squeeze(0), c_final.squeeze(0))


class LSTMTransResidualEncoder(nn.Module):
    """TL3: LSTM→Transformer→residual (串联式)"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        x = self.input_proj(x)
        x_res = x
        h_lstm, (h_final, c_final) = self.lstm(x)
        h_lstm_pe = self.pos_enc(h_lstm)
        h_trans = self.transformer(h_lstm_pe)
        out = self.layer_norm(h_trans + x_res)
        return out, (h_final.squeeze(0), c_final.squeeze(0))


class ParallelTransLSTMConcatEncoder(nn.Module):
    """TL4: Transformer与LSTM并联，concat融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=False)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        h_trans = self.transformer(self.pos_enc(x))
        h_trans = self.trans_proj(h_trans)
        h_lstm, (h_final, c_final) = self.lstm(x)
        h_fused = self.fuse_proj(torch.cat([h_trans, h_lstm], dim=-1))
        return h_fused, (h_final.squeeze(0), c_final.squeeze(0))


class ParallelTransLSTMGatedEncoder(nn.Module):
    """TL5: Transformer与LSTM并联，gate融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=False)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x):
        h_trans = self.trans_proj(self.transformer(self.pos_enc(x)))
        h_lstm, (h_final, c_final) = self.lstm(x)
        g = torch.sigmoid(self.gate(torch.cat([h_trans, h_lstm], dim=-1)))
        h_fused = g * h_trans + (1 - g) * h_lstm
        return h_fused, (h_final.squeeze(0), c_final.squeeze(0))


class ParallelTransLSTMCrossAttnEncoder(nn.Module):
    """TL6: Transformer与LSTM并联，cross-attention融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, num_layers=1, batch_first=False)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=min(nhead, hidden_dim), dropout=dropout, batch_first=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        h_trans = self.trans_proj(self.transformer(self.pos_enc(x)))
        h_lstm, (h_final, c_final) = self.lstm(x)
        # LSTM queries Transformer
        h_cross, _ = self.cross_attn(h_lstm, h_trans, h_trans)
        h_fused = self.layer_norm(h_cross + h_lstm)
        return h_fused, (h_final.squeeze(0), c_final.squeeze(0))


# ======================================================================
# II. Transformer-BiLSTM 家族 (TB1, TB3-TB6)
# ======================================================================

class BiLSTMContextTransEncoder(nn.Module):
    """TB1: BiLSTM作为上下文化输入层→Transformer (替代式)"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bilstm = nn.LSTM(emb_dim, hidden_dim // 2, num_layers=1,
                              batch_first=False, bidirectional=True)
        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        # 用于生成decoder初始状态
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        # BiLSTM上下文化
        bi_out, (h_bi, c_bi) = self.bilstm(x)  # bi_out: (seq, 1, hidden_dim)
        # Transformer全局建模
        enc_out = self.transformer(self.pos_enc(bi_out))
        # 合并双向状态
        h_fwd, h_bwd = h_bi[0], h_bi[1]
        c_fwd, c_bwd = c_bi[0], c_bi[1]
        h_init = torch.tanh(self.h_proj(torch.cat([h_fwd, h_bwd], dim=-1)))
        c_init = torch.tanh(self.c_proj(torch.cat([c_fwd, c_bwd], dim=-1)))
        return enc_out, (h_init, c_init)


class BiLSTMTransResidualEncoder(nn.Module):
    """TB3: BiLSTM→Transformer→residual (串联式)"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.bilstm = nn.LSTM(hidden_dim, hidden_dim // 2, num_layers=1,
                              batch_first=False, bidirectional=True)
        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        x = self.input_proj(x)
        x_res = x
        bi_out, (h_bi, c_bi) = self.bilstm(x)
        h_trans = self.transformer(self.pos_enc(bi_out))
        out = self.layer_norm(h_trans + x_res)
        h_fwd, h_bwd = h_bi[0], h_bi[1]
        c_fwd, c_bwd = c_bi[0], c_bi[1]
        h_init = torch.tanh(self.h_proj(torch.cat([h_fwd, h_bwd], dim=-1)))
        c_init = torch.tanh(self.c_proj(torch.cat([c_fwd, c_bwd], dim=-1)))
        return out, (h_init, c_init)


class ParallelTransBiLSTMConcatEncoder(nn.Module):
    """TB4: Transformer与BiLSTM并联，concat融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.bilstm = nn.LSTM(emb_dim, hidden_dim // 2, num_layers=1,
                              batch_first=False, bidirectional=True)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        h_trans = self.trans_proj(self.transformer(self.pos_enc(x)))
        bi_out, (h_bi, c_bi) = self.bilstm(x)
        h_fused = self.fuse_proj(torch.cat([h_trans, bi_out], dim=-1))
        h_fwd, h_bwd = h_bi[0], h_bi[1]
        c_fwd, c_bwd = c_bi[0], c_bi[1]
        h_init = torch.tanh(self.h_proj(torch.cat([h_fwd, h_bwd], dim=-1)))
        c_init = torch.tanh(self.c_proj(torch.cat([c_fwd, c_bwd], dim=-1)))
        return h_fused, (h_init, c_init)


class ParallelTransBiLSTMGatedEncoder(nn.Module):
    """TB5: Transformer与BiLSTM并联，gate融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.bilstm = nn.LSTM(emb_dim, hidden_dim // 2, num_layers=1,
                              batch_first=False, bidirectional=True)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        h_trans = self.trans_proj(self.transformer(self.pos_enc(x)))
        bi_out, (h_bi, c_bi) = self.bilstm(x)
        g = torch.sigmoid(self.gate(torch.cat([h_trans, bi_out], dim=-1)))
        h_fused = g * h_trans + (1 - g) * bi_out
        h_fwd, h_bwd = h_bi[0], h_bi[1]
        c_fwd, c_bwd = c_bi[0], c_bi[1]
        h_init = torch.tanh(self.h_proj(torch.cat([h_fwd, h_bwd], dim=-1)))
        c_init = torch.tanh(self.c_proj(torch.cat([c_fwd, c_bwd], dim=-1)))
        return h_fused, (h_init, c_init)


class ParallelTransBiLSTMCrossAttnEncoder(nn.Module):
    """TB6: Transformer与BiLSTM并联，cross-attention融合"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = _PositionalEncoding(emb_dim)
        self.transformer = _make_transformer_encoder(emb_dim, nhead, num_layers, hidden_dim, dropout)
        self.trans_proj = nn.Linear(emb_dim, hidden_dim)
        self.bilstm = nn.LSTM(emb_dim, hidden_dim // 2, num_layers=1,
                              batch_first=False, bidirectional=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=min(nhead, hidden_dim),
                                                 dropout=dropout, batch_first=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.h_proj = nn.Linear(hidden_dim, hidden_dim)
        self.c_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        h_trans = self.trans_proj(self.transformer(self.pos_enc(x)))
        bi_out, (h_bi, c_bi) = self.bilstm(x)
        h_cross, _ = self.cross_attn(bi_out, h_trans, h_trans)
        h_fused = self.layer_norm(h_cross + bi_out)
        h_fwd, h_bwd = h_bi[0], h_bi[1]
        c_fwd, c_bwd = c_bi[0], c_bi[1]
        h_init = torch.tanh(self.h_proj(torch.cat([h_fwd, h_bwd], dim=-1)))
        c_init = torch.tanh(self.c_proj(torch.cat([c_fwd, c_bwd], dim=-1)))
        return h_fused, (h_init, c_init)


# ======================================================================
# III. Graph-Enhanced 家族 (GE1-GE6)
# ======================================================================

class GCNLayer(nn.Module):
    """单层GCN: H' = sigma(D^{-1/2} A D^{-1/2} H W)"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, H, A_norm):
        """
        Args:
            H: (N, in_dim) 节点特征
            A_norm: (N, N) 归一化邻接矩阵
        """
        return F.relu(self.linear(A_norm @ H))


class GNNLSTMEncoder(nn.Module):
    """GE1: GNN前置 → LSTM序列建模 (图前置式)

    流程:
    1. GCN在全局图上提取节点表示
    2. 根据序列POI索引取出对应节点表示
    3. LSTM对序列建模
    """

    def __init__(self, emb_dim, hidden_dim, num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)
        self.gnn_layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.gnn_dropout = nn.Dropout(dropout)
        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)

    def forward(self, x, poi_raw_features=None, A_combined=None, poi_indices=None):
        """
        Args:
            x: (seq, 1, emb_dim) token embedding序列
            poi_raw_features: (N_poi, 11) 原始POI特征
            A_combined: (N_poi, N_poi) 融合后的图邻接矩阵
            poi_indices: (seq,) 当前序列对应的POI索引
        """
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        # 修复：允许不同长度的POI序列融合图特征
        graph_activated = False
        if (poi_raw_features is not None and A_combined is not None and
            poi_indices is not None and len(poi_indices) > 0):
            H = self.poi_feat_proj(poi_raw_features)
            for gnn_layer in self.gnn_layers:
                H = gnn_layer(H, A_combined)
                H = self.gnn_dropout(H)
            H_seq = H[poi_indices].unsqueeze(1)  # (len(poi_indices), 1, hidden_dim)

            # 长度对齐：如果POI序列短于token序列，重复填充
            if H_seq.size(0) < seq_len:
                repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
                H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
            elif H_seq.size(0) > seq_len:
                H_seq = H_seq[:seq_len]

            h_input = self.fuse_proj(torch.cat([h_token, H_seq], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        # 统计激活比例
        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_lstm, (h_final, c_final) = self.lstm(h_input)
        return h_lstm, (h_final.squeeze(0), c_final.squeeze(0))


class GNNTransEncoder(nn.Module):
    """GE2: GNN前置 → Transformer序列建模 (图前置式)"""

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2,
                 num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)
        self.gnn_layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.gnn_dropout = nn.Dropout(dropout)
        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)

    def forward(self, x, poi_raw_features=None, A_combined=None, poi_indices=None):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        # 修复：允许不同长度的POI序列融合图特征
        graph_activated = False
        if (poi_raw_features is not None and A_combined is not None and
            poi_indices is not None and len(poi_indices) > 0):
            H = self.poi_feat_proj(poi_raw_features)
            for gnn_layer in self.gnn_layers:
                H = gnn_layer(H, A_combined)
                H = self.gnn_dropout(H)
            H_seq = H[poi_indices].unsqueeze(1)  # (len(poi_indices), 1, hidden_dim)

            # 长度对齐：如果POI序列短于token序列，重复填充
            if H_seq.size(0) < seq_len:
                repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
                H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
            elif H_seq.size(0) > seq_len:
                H_seq = H_seq[:seq_len]

            h_input = self.fuse_proj(torch.cat([h_token, H_seq], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        # 统计激活比例
        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_input = self.pos_enc(h_input)
        enc_out = self.transformer(h_input)
        h_final = enc_out[-1]
        c_final = torch.zeros_like(h_final)
        return enc_out, (h_final, c_final)


class GraphBiasedMultiheadAttention(nn.Module):
    """自定义MultiheadAttention，支持图偏置。

    Attn(Q,K,V;B) = softmax(QK^T / sqrt(d) + B) V
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, graph_bias=None):
        """
        Args:
            query, key, value: (seq_len, batch, embed_dim)
            graph_bias: (batch, seq_len, seq_len) 已从全局图提取的局部子矩阵
        """
        seq_len, batch_size, _ = query.size()

        Q = self.q_proj(query).view(seq_len, batch_size, self.num_heads, self.head_dim)
        K = self.k_proj(key).view(seq_len, batch_size, self.num_heads, self.head_dim)
        V = self.v_proj(value).view(seq_len, batch_size, self.num_heads, self.head_dim)

        Q = Q.permute(1, 2, 0, 3)
        K = K.permute(1, 2, 0, 3)
        V = V.permute(1, 2, 0, 3)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if graph_bias is not None:
            attn_logits = attn_logits + graph_bias.unsqueeze(1)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.permute(2, 0, 1, 3).contiguous()
        attn_output = attn_output.view(seq_len, batch_size, self.embed_dim)
        return self.out_proj(attn_output)


class GraphBiasedTransformerEncoderLayer(nn.Module):
    """单层图偏置Transformer"""

    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = GraphBiasedMultiheadAttention(d_model, nhead, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, graph_bias=None):
        x2 = self.self_attn(x, x, x, graph_bias=graph_bias)
        x = self.norm1(x + self.dropout(x2))
        x2 = self.ffn(x)
        x = self.norm2(x + self.dropout(x2))
        return x


class GraphBiasTransformerEncoder(nn.Module):
    """GE3: 真正的图偏置Transformer (重点模型)

    Attn(Q,K,V;B) = softmax(QK^T / sqrt(d) + B) V

    图偏置矩阵B的生成流程：
    1. 构建4种全局图 A_tr, A_geo, A_co, A_cat (N_poi × N_poi)
    2. 每个样本forward：根据poi_indices从全局图提取(T,T)子矩阵
    3. 加权融合4种子矩阵得到最终graph bias B
    4. B加入每一层的attention logits
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.pos_enc = _PositionalEncoding(hidden_dim)

        self.layers = nn.ModuleList([
            GraphBiasedTransformerEncoderLayer(hidden_dim, nhead, dropout)
            for _ in range(num_layers)
        ])

        self.w_tr = nn.Parameter(torch.tensor(0.4))
        self.w_geo = nn.Parameter(torch.tensor(0.3))
        self.w_co = nn.Parameter(torch.tensor(0.2))
        self.w_cat = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, poi_indices=None,
                A_tr=None, A_geo=None, A_co=None, A_cat=None):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        seq_len = x.size(0)

        graph_bias = None
        graph_bias_activated = False
        if poi_indices is not None and A_tr is not None:
            batch_size = poi_indices.shape[0] if poi_indices.dim() > 1 else 1
            if poi_indices.dim() == 1:
                poi_indices = poi_indices.unsqueeze(0)

            B_list = []
            for b in range(batch_size):
                idx = poi_indices[b]

                # [B1] M4: Graph-aware Supply-4 用户化图权重
                ugw = getattr(self, '_user_graph_weights', None)
                if ugw is not None:
                    # ugw 是 (4,) tensor，已经是 residual 混合后的最终权重
                    B = (ugw[0] * A_tr[idx][:, idx] +
                         ugw[1] * A_geo[idx][:, idx] +
                         ugw[2] * A_co[idx][:, idx] +
                         ugw[3] * A_cat[idx][:, idx])
                else:
                    B = (self.w_tr * A_tr[idx][:, idx] +
                         self.w_geo * A_geo[idx][:, idx] +
                         self.w_co * A_co[idx][:, idx] +
                         self.w_cat * A_cat[idx][:, idx])

                # 长度对齐：如果POI序列短于token序列，重复填充bias矩阵
                if B.size(0) < seq_len:
                    # 重复填充行和列
                    repeat_times = (seq_len + B.size(0) - 1) // B.size(0)
                    B_expanded = B.repeat(repeat_times, repeat_times)[:seq_len, :seq_len]
                    B_list.append(B_expanded)
                elif B.size(0) > seq_len:
                    B_list.append(B[:seq_len, :seq_len])
                else:
                    B_list.append(B)

            graph_bias = torch.stack(B_list, dim=0)
            graph_bias_activated = True

        # 统计graph_bias非空比例
        if not hasattr(self, '_graph_bias_nonzero_count'):
            self._graph_bias_nonzero_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_bias_activated:
            self._graph_bias_nonzero_count += 1

        for layer in self.layers:
            x = layer(x, graph_bias=graph_bias)

        h_final = x[-1]
        c_final = torch.zeros_like(h_final)
        return x, (h_final, c_final)


class MultiGraphGatedGraphTransLSTMEncoder(nn.Module):
    """GE4: 多图 + GatedGraph + TransLSTM

    5路GNN分别对齐供给侧5编码器(geo/culture/industry/cognition/emotion)，
    支持根据编码器分组动态合并GCN路数，门控融合后与token embedding融合，送入Transformer+LSTM。
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2,
                 num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)

        self.gnn_geo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cul = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_ind = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cog = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_emo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_dropout = nn.Dropout(dropout)

        # 默认5路门控，但支持动态路数
        self.graph_gate = nn.Linear(hidden_dim * 5, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim * 5, hidden_dim)

        # 动态路数的门控（2/3/4路）
        self.graph_gate_2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.graph_proj_2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.graph_gate_3 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.graph_proj_3 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.graph_gate_4 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.graph_proj_4 = nn.Linear(hidden_dim * 4, hidden_dim)

        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)

        # gcn_merge_map: 指定GCN合并方式，如 [['geo','ind'], ['cul','cog','emo']]
        self._gcn_merge_map = None

    def _run_gnn(self, gnn_layers, H, A):
        for layer in gnn_layers:
            H = layer(H, A)
            H = self.gnn_dropout(H)
        return H

    def _align_seq(self, H_seq, seq_len):
        """长度对齐：POI序列与token序列长度匹配"""
        if H_seq.size(0) < seq_len:
            repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
            H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
        elif H_seq.size(0) > seq_len:
            H_seq = H_seq[:seq_len]
        return H_seq

    def forward(self, x, poi_raw_features=None, poi_indices=None,
                A_geo=None, A_cul=None, A_ind=None, A_cog=None, A_emo=None,
                # 向后兼容旧4路调用签名
                A_tr=None, A_co=None, A_cat=None):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        # 向后兼容：旧4路参数映射到新5路
        if A_geo is None and A_tr is not None:
            A_geo = A_tr
        if A_cul is None and A_cat is not None:
            A_cul = A_cat
        if A_ind is None and A_co is not None:
            A_ind = A_co

        graph_activated = False
        if (poi_raw_features is not None and poi_indices is not None and
            A_geo is not None and len(poi_indices) > 0):
            H0 = self.poi_feat_proj(poi_raw_features)

            H_geo = self._run_gnn(self.gnn_geo, H0, A_geo)
            H_cul = self._run_gnn(self.gnn_cul, H0, A_cul) if A_cul is not None else H0
            H_ind = self._run_gnn(self.gnn_ind, H0, A_ind) if A_ind is not None else H0
            H_cog = self._run_gnn(self.gnn_cog, H0, A_cog) if A_cog is not None else H0
            H_emo = self._run_gnn(self.gnn_emo, H0, A_emo) if A_emo is not None else H0

            H_geo_seq = self._align_seq(H_geo[poi_indices].unsqueeze(1), seq_len)
            H_cul_seq = self._align_seq(H_cul[poi_indices].unsqueeze(1), seq_len)
            H_ind_seq = self._align_seq(H_ind[poi_indices].unsqueeze(1), seq_len)
            H_cog_seq = self._align_seq(H_cog[poi_indices].unsqueeze(1), seq_len)
            H_emo_seq = self._align_seq(H_emo[poi_indices].unsqueeze(1), seq_len)

            # 根据gcn_merge_map合并GCN输出
            gnn_outputs = {'geo': H_geo_seq, 'cul': H_cul_seq, 'ind': H_ind_seq,
                           'cog': H_cog_seq, 'emo': H_emo_seq}

            if self._gcn_merge_map is not None:
                merged = []
                for group in self._gcn_merge_map:
                    group_outputs = [gnn_outputs[k] for k in group if k in gnn_outputs]
                    if group_outputs:
                        merged.append(torch.stack(group_outputs, dim=0).mean(dim=0))
                H_all = torch.cat(merged, dim=-1)
                n_routes = len(self._gcn_merge_map)
            else:
                H_all = torch.cat([H_geo_seq, H_cul_seq, H_ind_seq, H_cog_seq, H_emo_seq], dim=-1)
                n_routes = 5

            # 用户化图权重缩放（如有）
            ugw = getattr(self, '_user_graph_weights', None)
            if ugw is not None and self._gcn_merge_map is None:
                H_all = torch.cat([
                    H_geo_seq * (ugw[0] * 5),
                    H_cul_seq * (ugw[1] * 5),
                    H_ind_seq * (ugw[2] * 5),
                    H_cog_seq * (ugw[3] * 5),
                    H_emo_seq * (ugw[4] * 5),
                ], dim=-1)

            # 选择对应路数的门控层
            if n_routes == 2:
                gate = torch.sigmoid(self.graph_gate_2(H_all))
                H_graph = gate * self.graph_proj_2(H_all)
            elif n_routes == 3:
                gate = torch.sigmoid(self.graph_gate_3(H_all))
                H_graph = gate * self.graph_proj_3(H_all)
            elif n_routes == 4:
                gate = torch.sigmoid(self.graph_gate_4(H_all))
                H_graph = gate * self.graph_proj_4(H_all)
            else:
                gate = torch.sigmoid(self.graph_gate(H_all))
                H_graph = gate * self.graph_proj(H_all)

            h_input = self.fuse_proj(torch.cat([h_token, H_graph], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        # 统计激活比例
        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_input = self.pos_enc(h_input)
        h_trans = self.transformer(h_input)
        h_lstm, (h_final, c_final) = self.lstm(h_trans)
        return h_lstm, (h_final.squeeze(0), c_final.squeeze(0))


class GE4_S2a(nn.Module):
    """GE4变体：2路GCN对齐S2a供给侧分组

    2路GCN：
    - gnn_geo_ind: 对齐[geo+industry]编码器（geo_graph+industry_graph合并）
    - gnn_cul_cog_emo: 对齐[culture+cognition+emotion]编码器（3图合并）
    门控融合后与token embedding融合，送入Transformer+LSTM。
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2,
                 num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)

        self.gnn_geo_ind = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cul_cog_emo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_dropout = nn.Dropout(dropout)

        self.graph_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)

    def _run_gnn(self, gnn_layers, H, A):
        for layer in gnn_layers:
            H = layer(H, A)
            H = self.gnn_dropout(H)
        return H

    def _align_seq(self, H_seq, seq_len):
        if H_seq.size(0) < seq_len:
            repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
            H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
        elif H_seq.size(0) > seq_len:
            H_seq = H_seq[:seq_len]
        return H_seq

    def forward(self, x, poi_raw_features=None, poi_indices=None,
                A_geo_ind=None, A_cul_cog_emo=None, **kwargs):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        graph_activated = False
        if (poi_raw_features is not None and poi_indices is not None and
            A_geo_ind is not None and len(poi_indices) > 0):
            H0 = self.poi_feat_proj(poi_raw_features)

            H1 = self._run_gnn(self.gnn_geo_ind, H0, A_geo_ind)
            H2 = self._run_gnn(self.gnn_cul_cog_emo, H0, A_cul_cog_emo) if A_cul_cog_emo is not None else H0

            H1_seq = self._align_seq(H1[poi_indices].unsqueeze(1), seq_len)
            H2_seq = self._align_seq(H2[poi_indices].unsqueeze(1), seq_len)

            H_all = torch.cat([H1_seq, H2_seq], dim=-1)
            gate = torch.sigmoid(self.graph_gate(H_all))
            H_graph = gate * self.graph_proj(H_all)

            h_input = self.fuse_proj(torch.cat([h_token, H_graph], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_input = self.pos_enc(h_input)
        h_trans = self.transformer(h_input)
        h_lstm, (h_final, c_final) = self.lstm(h_trans)
        return h_lstm, (h_final.squeeze(0), c_final.squeeze(0))


class GE4_S4a(nn.Module):
    """GE4变体：4路GCN对齐S4a供给侧分组

    4路GCN：
    - gnn_geo: 对齐[geo]编码器
    - gnn_cul: 对齐[culture]编码器
    - gnn_ind: 对齐[industry]编码器
    - gnn_cog_emo: 对齐[cognition+emotion]编码器（2图合并）
    门控融合后与token embedding融合，送入Transformer+LSTM。
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2, num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)

        self.gnn_geo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cul = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_ind = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cog_emo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_dropout = nn.Dropout(dropout)

        self.graph_gate = nn.Linear(hidden_dim * 4, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim * 4, hidden_dim)

        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)

    def _run_gnn(self, gnn_layers, H, A):
        for layer in gnn_layers:
            H = layer(H, A)
            H = self.gnn_dropout(H)
        return H

    def _align_seq(self, H_seq, seq_len):
        if H_seq.size(0) < seq_len:
            repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
            H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
        elif H_seq.size(0) > seq_len:
            H_seq = H_seq[:seq_len]
        return H_seq

    def forward(self, x, poi_raw_features=None, poi_indices=None,
                A_geo=None, A_cul=None, A_ind=None, A_cog_emo=None, **kwargs):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        graph_activated = False
        if (poi_raw_features is not None and poi_indices is not None and
            A_geo is not None and len(poi_indices) > 0):
            H0 = self.poi_feat_proj(poi_raw_features)

            H_geo = self._run_gnn(self.gnn_geo, H0, A_geo)
            H_cul = self._run_gnn(self.gnn_cul, H0, A_cul) if A_cul is not None else H0
            H_ind = self._run_gnn(self.gnn_ind, H0, A_ind) if A_ind is not None else H0
            H_ce = self._run_gnn(self.gnn_cog_emo, H0, A_cog_emo) if A_cog_emo is not None else H0

            H_geo_seq = self._align_seq(H_geo[poi_indices].unsqueeze(1), seq_len)
            H_cul_seq = self._align_seq(H_cul[poi_indices].unsqueeze(1), seq_len)
            H_ind_seq = self._align_seq(H_ind[poi_indices].unsqueeze(1), seq_len)
            H_ce_seq = self._align_seq(H_ce[poi_indices].unsqueeze(1), seq_len)

            H_all = torch.cat([H_geo_seq, H_cul_seq, H_ind_seq, H_ce_seq], dim=-1)
            gate = torch.sigmoid(self.graph_gate(H_all))
            H_graph = gate * self.graph_proj(H_all)

            h_input = self.fuse_proj(torch.cat([h_token, H_graph], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_input = self.pos_enc(h_input)
        h_trans = self.transformer(h_input)
        h_lstm, (h_final, c_final) = self.lstm(h_trans)
        return h_lstm, (h_final.squeeze(0), c_final.squeeze(0))


class GraphSeqMutualEnhanceEncoder(nn.Module):
    """GE5: 图序列互增强

    GCN提取图表示，LSTM提取序列表示，
    通过双向cross-attention互相增强后融合。
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)
        self.gnn_layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.gnn_dropout = nn.Dropout(dropout)
        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=False)

        self.seq2graph_attn = nn.MultiheadAttention(hidden_dim, min(nhead, hidden_dim),
                                                     dropout=dropout, batch_first=False)
        self.graph2seq_attn = nn.MultiheadAttention(hidden_dim, min(nhead, hidden_dim),
                                                     dropout=dropout, batch_first=False)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, poi_raw_features=None, A_combined=None, poi_indices=None):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        # 修复：允许不同长度的POI序列融合图特征
        graph_activated = False
        if (poi_raw_features is not None and A_combined is not None and
            poi_indices is not None and len(poi_indices) > 0):
            H = self.poi_feat_proj(poi_raw_features)
            for gnn_layer in self.gnn_layers:
                H = gnn_layer(H, A_combined)
                H = self.gnn_dropout(H)
            H_seq = H[poi_indices].unsqueeze(1)  # (len(poi_indices), 1, hidden_dim)

            # 长度对齐：如果POI序列短于token序列，重复填充
            if H_seq.size(0) < seq_len:
                repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
                H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
            elif H_seq.size(0) > seq_len:
                H_seq = H_seq[:seq_len]

            h_lstm, (h_final, c_final) = self.lstm(h_token)

            h_seq_enhanced, _ = self.seq2graph_attn(h_lstm, H_seq, H_seq)
            h_graph_enhanced, _ = self.graph2seq_attn(H_seq, h_lstm, h_lstm)

            h_fused = self.fuse_proj(torch.cat([h_seq_enhanced, h_graph_enhanced], dim=-1))
            h_fused = self.layer_norm(h_fused)
            graph_activated = True
        else:
            h_fused, (h_final, c_final) = self.lstm(h_token)

        # 统计激活比例
        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        return h_fused, (h_final.squeeze(0), c_final.squeeze(0))


class TripleFactorGraphTransformerEncoder(nn.Module):
    """GE6: 五因素GraphTransformer（供给侧5属性图对齐）

    5路GCN (geo/culture/industry/cognition/emotion) 融合后送入Transformer。
    与供给侧5编码器完全对齐。
    """

    def __init__(self, emb_dim, hidden_dim, nhead=4, num_layers=2,
                 num_gnn_layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poi_feat_proj = nn.Linear(11, hidden_dim)

        self.gnn_geo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cul = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_ind = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_cog = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_emo = nn.ModuleList([GCNLayer(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)])
        self.gnn_dropout = nn.Dropout(dropout)

        self.five_fuse = nn.Linear(hidden_dim * 5, hidden_dim)
        self.token_proj = nn.Linear(emb_dim, hidden_dim)
        self.input_fuse = nn.Linear(hidden_dim * 2, hidden_dim)

        self.pos_enc = _PositionalEncoding(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, nhead, num_layers, hidden_dim, dropout)

    def _run_gnn(self, gnn_layers, H, A):
        for layer in gnn_layers:
            H = layer(H, A)
            H = self.gnn_dropout(H)
        return H

    def _align_seq(self, H_seq, seq_len):
        if H_seq.size(0) < seq_len:
            repeat_times = (seq_len + H_seq.size(0) - 1) // H_seq.size(0)
            H_seq = H_seq.repeat(repeat_times, 1, 1)[:seq_len]
        elif H_seq.size(0) > seq_len:
            H_seq = H_seq[:seq_len]
        return H_seq

    def forward(self, x, poi_raw_features=None, poi_indices=None,
                A_geo=None, A_cul=None, A_ind=None, A_cog=None, A_emo=None,
                A_tr=None, A_cat=None):
        h_token = self.token_proj(x)
        seq_len = h_token.size(0)

        # 向后兼容旧3路调用
        if A_geo is None and A_tr is not None:
            A_geo = A_tr
        if A_cul is None and A_cat is not None:
            A_cul = A_cat

        graph_activated = False
        if (poi_raw_features is not None and poi_indices is not None and
            A_geo is not None and len(poi_indices) > 0):
            H0 = self.poi_feat_proj(poi_raw_features)

            H_geo = self._run_gnn(self.gnn_geo, H0, A_geo)
            H_cul = self._run_gnn(self.gnn_cul, H0, A_cul) if A_cul is not None else H0
            H_ind = self._run_gnn(self.gnn_ind, H0, A_ind) if A_ind is not None else H0
            H_cog = self._run_gnn(self.gnn_cog, H0, A_cog) if A_cog is not None else H0
            H_emo = self._run_gnn(self.gnn_emo, H0, A_emo) if A_emo is not None else H0

            H_geo_seq = self._align_seq(H_geo[poi_indices].unsqueeze(1), seq_len)
            H_cul_seq = self._align_seq(H_cul[poi_indices].unsqueeze(1), seq_len)
            H_ind_seq = self._align_seq(H_ind[poi_indices].unsqueeze(1), seq_len)
            H_cog_seq = self._align_seq(H_cog[poi_indices].unsqueeze(1), seq_len)
            H_emo_seq = self._align_seq(H_emo[poi_indices].unsqueeze(1), seq_len)

            H_five = self.five_fuse(torch.cat([
                H_geo_seq, H_cul_seq, H_ind_seq, H_cog_seq, H_emo_seq
            ], dim=-1))
            h_input = self.input_fuse(torch.cat([h_token, H_five], dim=-1))
            graph_activated = True
        else:
            h_input = h_token

        if not hasattr(self, '_graph_activation_count'):
            self._graph_activation_count = 0
            self._total_forward_count = 0
        self._total_forward_count += 1
        if graph_activated:
            self._graph_activation_count += 1

        h_input = self.pos_enc(h_input)
        enc_out = self.transformer(h_input)
        h_final = enc_out[-1]
        c_final = torch.zeros_like(h_final)
        return enc_out, (h_final, c_final)
