"""
Grid-Based Beam Search路线生成算法
[FIX 2026-03-17] 统一索引体系，修复 id/index 混用，增强 fallback，稳健时间约束
"""
import torch
import numpy as np
import math
from typing import List, Tuple, Optional, Dict, Any
from ..data.models import POI
from ..utils.common import euclidean_distance


# 辅助函数：安全转换为float（模块级别，供所有方法使用）
def _safe_float(x, default=0.0):
    """安全地将值转换为float，失败时返回默认值"""
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


# 时间缺失时的默认游览时长（小时）
DEFAULT_VISIT_TIME_HOURS = 1.5
# 自动关闭时间约束的可用率阈值
TIME_DATA_AVAILABILITY_THRESHOLD = 0.3


class GridBasedBeamSearch:
    """基于网格的Beam Search算法"""

    def __init__(self, model, poi_list, config):
        self.model = model
        self.poi_list = poi_list
        self.beam_width = config['beam_width']
        self.length_range = config['length_range']
        self.time_range = config.get('time_range', [6.0, 12.0])
        self.use_time_constraint = config.get('use_time_constraint', True)
        self.price_range = config.get('price_range', [0.0, 10000.0])
        self.use_price_constraint = config.get('use_price_constraint', False)
        self.use_distance_constraint = config.get('use_distance_constraint', True)
        self.use_same_city_constraint = config.get('use_same_city_constraint', True)
        self.max_distance = config.get('max_distance', 1.0)

        # 构建 POI.id -> list index 的映射（一次性，供所有方法使用）
        self._poi_id_to_idx = {poi.id: idx for idx, poi in enumerate(self.poi_list)}

        # [FIX-3] 将映射注入模型，供 encode() 的 start/end 条件化使用
        if hasattr(self.model, 'start_end_proj'):
            self.model._poi_id_to_idx = self._poi_id_to_idx

        # step-level scoring 参数 [FIX-1+2]
        self._user_vec = None           # 当前用户兴趣向量
        self._sd_prior_fn = None        # 供需先验打分函数
        self._scoring_weights = {       # 默认权重
            'alpha': 0.0,               # user×candidate 匹配
            'beta': 0.0,                # 供需先验
            'gamma': 0.0,               # 多样性惩罚
        }

        # [v1.5] 预计算 market 相关 token 的索引（供 user_match 使用）
        self._market_token_indices = None  # 需要外部通过 set_market_token_indices 设置

        # 诊断统计
        self.debug_stats = {
            'total_calls': 0,
            'beam_success': 0,
            'fallback_used': 0,
            'time_constraint_auto_disabled': False,
        }

        # 检查 visit_time 数据质量，必要时自动关闭时间约束
        self._check_time_data_quality()

    def _check_time_data_quality(self):
        """检查 POI 的 visit_time 可用率，低于阈值时自动关闭时间约束"""
        if not self.use_time_constraint:
            return

        valid_count = 0
        for poi in self.poi_list:
            vt = _safe_float(getattr(poi, 'visit_time', 0.0), 0.0)
            # 有效定义：能转成 float 且 > 0 且不是默认的 3.0（models.py 的硬编码默认值）
            if vt > 0 and vt != 3.0:
                valid_count += 1

        availability = valid_count / max(len(self.poi_list), 1)

        if availability < TIME_DATA_AVAILABILITY_THRESHOLD:
            self.use_time_constraint = False
            self.debug_stats['time_constraint_auto_disabled'] = True
            print(f"  [WARN] visit_time 可用率仅 {availability:.1%} (阈值 {TIME_DATA_AVAILABILITY_THRESHOLD:.0%})，"
                  f"自动关闭时间约束")

    def _get_visit_time(self, poi):
        """获取 POI 的游览时间，缺失时使用默认值"""
        vt = _safe_float(getattr(poi, 'visit_time', 0.0), 0.0)
        if vt <= 0:
            return DEFAULT_VISIT_TIME_HOURS
        return vt

    def _get_ticket_price(self, poi):
        """获取 POI 的票价"""
        return _safe_float(getattr(poi, 'ticket_price', 0.0), 0.0)

    # ================================================================
    # [FIX-1+2] Step-level scoring 核心方法
    # ================================================================

    # POI 市场特征维度（认知6 + 情感5 = 11维），与 route_typing 一致
    _MARKET_ATTRS = [
        'leisure_value', 'shopping_value', 'entertainment_value',
        'health_value', 'cultural_edu_value', 'scenic_value',
        'novelty_value', 'pleasure', 'comfort',
        'sense_of_gain', 'cultivation_effect',
    ]

    def set_step_scoring(self, user_vec=None, sd_prior_fn=None, weights=None,
                         user_market_pref=None, exposure_counter=None,
                         fairness_delta=0.0):
        """
        设置 step-level scoring 参数（每次 generate_route 前调用）。

        Args:
            user_vec: 用户兴趣向量 (numpy array)，用于 user×candidate 匹配
            sd_prior_fn: callable(cand_idx) -> float，供需先验打分
            weights: dict {'alpha', 'beta', 'gamma'} 权重配置
            user_market_pref: 11维用户市场偏好向量 (Stage 2.5 Step 4)
            exposure_counter: dict {poi_idx: count} 曝光计数器 (Stage 2.5 Step 5)
            fairness_delta: step-level公平惩罚强度 (Stage 2.5 Step 5)
        """
        self._user_vec = user_vec
        self._sd_prior_fn = sd_prior_fn
        self._exposure_counter = exposure_counter
        self._fairness_delta = fairness_delta
        if weights:
            self._scoring_weights.update(weights)

        # 预计算所有 POI 的市场特征向量（必须在 z-score 之前）
        if not hasattr(self, '_poi_market_vecs') or not self._poi_market_vecs:
            self._poi_market_vecs = {}
            for idx, poi in enumerate(self.poi_list):
                vec = np.array([_safe_float(getattr(poi, attr, 0), 0.0)
                                for attr in self._MARKET_ATTRS], dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    self._poi_market_vecs[idx] = vec / norm
                else:
                    mti = getattr(self, '_market_token_indices', None)
                    if mti and hasattr(poi, '_cached_token_indices'):
                        ti = getattr(poi, '_cached_token_indices', [])
                        overlap = set(ti) & set(mti)
                        if overlap:
                            fv = np.zeros(len(mti), dtype=np.float32)
                            for j, mi in enumerate(mti):
                                if mi in overlap:
                                    fv[j] = 1.0
                            fn = np.linalg.norm(fv)
                            self._poi_market_vecs[idx] = fv / fn if fn > 0 else fv
                        else:
                            self._poi_market_vecs[idx] = vec
                    else:
                        self._poi_market_vecs[idx] = vec

        # [Stage 2.5 Step 4] 优先使用 user_market_pref (11维，与 _MARKET_ATTRS 对齐)
        self._user_market_vec = None
        self._user_market_norm = None
        if user_market_pref is not None:
            raw = np.array(user_market_pref, dtype=np.float64)
            norm = np.linalg.norm(raw)
            self._user_market_vec = raw
            self._user_market_norm = raw / norm if norm > 0 else raw
        elif user_vec is not None and hasattr(self, '_market_token_indices'):
            # 旧 fallback：从 token 空间提取（向后兼容）
            mti = self._market_token_indices
            if mti:
                valid = [i for i in mti if i < len(user_vec)]
                if valid:
                    raw = user_vec[valid].astype(np.float64)
                    norm = np.linalg.norm(raw)
                    self._user_market_vec = raw
                    self._user_market_norm = raw / norm if norm > 0 else raw

        # 预计算全局 user×POI 相似度的均值和标准差（用于 z-score）
        self._user_poi_sim_mean = 0.0
        self._user_poi_sim_std = 1.0
        if self._user_market_norm is not None and self._poi_market_vecs:
            sims = []
            for idx, pvec in self._poi_market_vecs.items():
                min_len = min(len(self._user_market_norm), len(pvec))
                if min_len > 0:
                    s = float(np.dot(self._user_market_norm[:min_len], pvec[:min_len]))
                    sims.append(s)
            if len(sims) > 1:
                self._user_poi_sim_mean = float(np.mean(sims))
                self._user_poi_sim_std = max(float(np.std(sims)), 1e-6)

    def _step_score(self, cand_idx, model_log_prob, visited_idx):
        """
        计算单个候选 POI 的 step-level 综合得分。

        combined = model_log_prob + alpha * user_match + beta * sd_prior + gamma * diversity

        Args:
            cand_idx: 候选 POI 的 list index
            model_log_prob: 模型输出的 log probability
            visited_idx: 已访问的 index 集合

        Returns:
            combined_score: float
        """
        alpha = self._scoring_weights['alpha']
        beta = self._scoring_weights['beta']
        gamma = self._scoring_weights['gamma']

        # 如果所有权重都是 0，直接返回模型分数（兼容旧行为）
        if alpha == 0.0 and beta == 0.0 and gamma == 0.0:
            return model_log_prob

        score = model_log_prob

        # (1) user × candidate 匹配 [v1.5 重设计]
        # 用 POI 的 market 向量与用户 market 偏好做 z-score 标准化余弦相似度
        # + last_poi 局部互补项（鼓励与上一个 POI 不同类型的候选）
        if alpha != 0.0 and self._user_market_norm is not None:
            cand_vec = self._poi_market_vecs.get(cand_idx)
            if cand_vec is not None:
                min_len = min(len(self._user_market_norm), len(cand_vec))
                if min_len > 0:
                    raw_sim = float(np.dot(self._user_market_norm[:min_len], cand_vec[:min_len]))
                    # z-score: 减去全局均值、除以标准差 → 消除热门偏向
                    user_match = (raw_sim - self._user_poi_sim_mean) / self._user_poi_sim_std
                else:
                    user_match = 0.0
            else:
                user_match = 0.0

            # 局部互补项：与 last_poi 的差异性（鼓励多样化序列）
            if visited_idx and hasattr(self, '_last_poi_idx'):
                last_vec = self._poi_market_vecs.get(self._last_poi_idx)
                if last_vec is not None and cand_vec is not None:
                    min_len2 = min(len(last_vec), len(cand_vec))
                    if min_len2 > 0:
                        local_sim = float(np.dot(last_vec[:min_len2], cand_vec[:min_len2]))
                        # 与 last_poi 越不同 → 互补分越高（最多 +0.5）
                        complement = 0.5 * (1.0 - local_sim)
                        user_match += complement

            score += alpha * user_match

        # (2) 供需先验 step-level
        if beta != 0.0 and self._sd_prior_fn is not None:
            sd_score = self._sd_prior_fn(cand_idx)
            score += beta * sd_score

        # (3) 多样性惩罚：已访问 POI 的城市/类型重复度
        if gamma != 0.0 and visited_idx:
            # 惩罚与已访问 POI 过于相似的候选
            cand_vec = self._poi_market_vecs.get(cand_idx)
            if cand_vec is not None:
                max_sim = 0.0
                for v_idx in visited_idx:
                    v_vec = self._poi_market_vecs.get(v_idx)
                    if v_vec is not None:
                        sim = float(np.dot(cand_vec, v_vec))
                        if sim > max_sim:
                            max_sim = sim
                # gamma 应为负值或在此处取负
                score += gamma * (-max_sim)

        # (4) Stage 2.5 Step 5a: step-level 公平性惩罚
        if getattr(self, '_fairness_delta', 0.0) > 0 and getattr(self, '_exposure_counter', None) is not None:
            exposure = self._exposure_counter.get(cand_idx, 0)
            if exposure > 0:
                fair_penalty = -self._fairness_delta * np.log1p(exposure)
                score += fair_penalty

        return score

    def _idx_of(self, poi):
        """获取 POI 对象在 poi_list 中的 index"""
        return self._poi_id_to_idx.get(poi.id, 0)

    def _iter_valid_candidate_indices(self, last_poi, end_poi, visited_idx,
                                      cumulative_time, max_time,
                                      cumulative_price, max_price,
                                      force_end=False, skip_end=False):
        """
        统一的候选过滤逻辑，beam 和 fallback 共用。

        Args:
            last_poi: 上一个 POI 对象
            end_poi: 终点 POI 对象
            visited_idx: 已访问的 index 集合
            cumulative_time: 当前累计时间
            max_time: 最大允许时间
            cumulative_price: 当前累计票价
            max_price: 最大允许票价
            force_end: 是否强制只返回终点

        Yields:
            cand_idx: 候选 POI 的 list index
        """
        end_idx = self._idx_of(end_poi)

        for cand_idx in range(len(self.poi_list)):
            # 跳过已访问
            if cand_idx in visited_idx:
                continue

            poi = self.poi_list[cand_idx]

            # 强制终点模式：只允许终点
            if force_end:
                if cand_idx == end_idx:
                    yield cand_idx
                continue

            # 过早选 end 会让路径退化成 [start, end]：在长度不够时禁止
            if skip_end and cand_idx == end_idx:
                continue

            # 时间约束
            if self.use_time_constraint:
                new_time = cumulative_time + self._get_visit_time(poi)
                if new_time > max_time and cand_idx != end_idx:
                    continue

            # 价格约束
            if self.use_price_constraint:
                new_price = cumulative_price + self._get_ticket_price(poi)
                if new_price > max_price and cand_idx != end_idx:
                    continue

            # 距离约束
            if self.use_distance_constraint:
                distance = euclidean_distance(last_poi, poi)
                if distance > self.max_distance:
                    continue

            # 同城约束
            if self.use_same_city_constraint:
                if poi.city != last_poi.city:
                    continue

            yield cand_idx

    def generate_route(self, user, interest_vec, start_poi, end_poi,
                      encoder_groups, INTEREST_TOKENS, target_route_type=None,
                      return_score=False, verbose=False):
        """
        生成路线 (支持条件生成和分数返回)

        内部全程使用 index（poi_list 下标）作为身份标识。
        对外返回 POI 对象列表。
        """
        self.debug_stats['total_calls'] += 1

        # 关键索引
        start_idx = self._idx_of(start_poi)
        end_idx = self._idx_of(end_poi)

        # 启用注意力记录
        self.model.last_attention_history = []
        self.model.is_recording_attention = True

        # 编码
        with torch.no_grad():
            enc_states = self.model.encode(
                user, interest_vec, start_poi, end_poi,
                encoder_groups, INTEREST_TOKENS, verbose=verbose
            )

        # 条件初始化解码器
        with torch.no_grad():
            start_idx = self._idx_of(start_poi)
            end_idx = self._idx_of(end_poi)
            h0, c0 = self.model.init_decoder_state(
                target_route_type, device=enc_states.device,
                start_poi_idx=start_idx, end_poi_idx=end_idx
            )

        # 初始化 Beam — visited 使用 index
        beams = [(
            [start_poi],          # route: POI 对象列表
            0.0,                  # score
            h0,                   # h
            c0,                   # c
            {start_idx},          # visited_idx: index 集合
            self._get_visit_time(start_poi),   # cumulative_time
            self._get_ticket_price(start_poi),  # cumulative_price
        )]

        finished_routes = []
        min_len, max_len = self.length_range
        min_time, max_time = self.time_range
        min_price, max_price = self.price_range

        for step in range(1, max_len):
            if verbose and step % 5 == 0:
                print(f"Step {step}: {len(beams)} active beams, {len(finished_routes)} finished")

            candidates = []

            for route, score, h, c, visited_idx, cum_time, cum_price in beams:
                last_poi = route[-1]
                last_idx = self._idx_of(last_poi)

                # [v1.5] 设置 last_poi_idx 供 _step_score 的局部互补项使用
                self._last_poi_idx = last_idx

                # 终止条件：到达终点且长度足够（强制至少 3 个 POI，避免退化成 [start, end]）
                if last_idx == end_idx and len(route) >= max(3, min_len):
                    time_ok = (not self.use_time_constraint) or (min_time <= cum_time <= max_time)
                    price_ok = (not self.use_price_constraint) or (min_price <= cum_price <= max_price)
                    if time_ok and price_ok:
                        finished_routes.append((route, score))
                        continue

                # decode
                with torch.no_grad():
                    new_h, new_c, log_probs, attn_weights = self.model.decode_step(
                        last_idx, h, c, enc_states
                    )

                log_probs_np = log_probs.detach().cpu().numpy()

                # 是否强制终点
                force_end = (step >= max_len - 1)
                # 长度不够时禁止直接选 end_idx（避免退化成 [start, end]）
                effective_min_len = max(3, min_len)
                skip_end = (len(route) + 1 < effective_min_len) and not force_end

                # 获取有效候选
                valid_indices = list(self._iter_valid_candidate_indices(
                    last_poi, end_poi, visited_idx,
                    cum_time, max_time, cum_price, max_price,
                    force_end=force_end, skip_end=skip_end
                ))

                # [FIX-1+2] 使用 step-level scoring 替代纯 log_probs 排序
                scored = [(idx, self._step_score(idx, log_probs_np[idx], visited_idx))
                          for idx in valid_indices]
                scored.sort(key=lambda x: x[1], reverse=True)

                for cand_idx, cand_score in scored[:self.beam_width * 2]:
                    poi = self.poi_list[cand_idx]
                    candidates.append((
                        route + [poi],
                        score + cand_score,
                        new_h.clone(),
                        new_c.clone(),
                        visited_idx | {cand_idx},
                        cum_time + self._get_visit_time(poi),
                        cum_price + self._get_ticket_price(poi),
                    ))

            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                beams = candidates[:self.beam_width]
            else:
                beams = []

            if not beams:
                break

        # 将剩余 beam 加入 finished（尝试补终点）
        effective_min_len = max(3, min_len)
        for route, score, h, c, visited_idx, cum_time, cum_price in beams:
            if len(route) < effective_min_len:
                continue
            last_idx = self._idx_of(route[-1])
            if last_idx != end_idx:
                # 尝试补终点（加终点后还要满足 effective_min_len）
                if len(route) + 1 < effective_min_len:
                    continue
                end_time = cum_time + self._get_visit_time(end_poi)
                end_price = cum_price + self._get_ticket_price(end_poi)
                time_ok = (not self.use_time_constraint) or (min_time <= end_time <= max_time)
                price_ok = (not self.use_price_constraint) or (min_price <= end_price <= max_price)
                if time_ok and price_ok:
                    finished_routes.append((route + [end_poi], score))
            else:
                time_ok = (not self.use_time_constraint) or (min_time <= cum_time <= max_time)
                price_ok = (not self.use_price_constraint) or (min_price <= cum_price <= max_price)
                if time_ok and price_ok:
                    finished_routes.append((route, score))

        # 选择最佳路线
        if finished_routes:
            finished_routes.sort(key=lambda x: x[1], reverse=True)
            best_route, best_score = finished_routes[0]
            self.model.is_recording_attention = False
            self.debug_stats['beam_success'] += 1
            return best_route, best_score
        else:
            # fallback
            self.debug_stats['fallback_used'] += 1
            if verbose:
                print("警告: 没有完整路线，使用贪心生成")
            result = self._greedy_fallback(
                user, interest_vec, start_poi, end_poi,
                encoder_groups, INTEREST_TOKENS, target_route_type
            )
            self.model.is_recording_attention = False
            return result

    def _greedy_fallback(self, user, interest_vec, start_poi, end_poi,
                        encoder_groups, INTEREST_TOKENS, target_route_type=None):
        """
        贪心降级方案 — 使用与 beam 相同的约束过滤逻辑。
        内部全程使用 index。
        """
        start_idx = self._idx_of(start_poi)
        end_idx = self._idx_of(end_poi)

        route = [start_poi]
        visited_idx = {start_idx}
        total_score = 0.0
        cum_time = self._get_visit_time(start_poi)
        cum_price = self._get_ticket_price(start_poi)

        _, max_time = self.time_range
        _, max_price = self.price_range
        _, max_len = self.length_range

        was_recording = self.model.is_recording_attention
        self.model.is_recording_attention = True
        self.model.last_attention_history = []

        try:
            with torch.no_grad():
                enc_states = self.model.encode(
                    user, interest_vec, start_poi, end_poi,
                    encoder_groups, INTEREST_TOKENS
                )
                h, c = self.model.init_decoder_state(
                    target_route_type, device=enc_states.device,
                    start_poi_idx=self._idx_of(start_poi), end_poi_idx=self._idx_of(end_poi)
                )

            for step in range(1, max_len):
                last_poi = route[-1]
                last_idx = self._idx_of(last_poi)

                # [v1.5] 设置 last_poi_idx 供 _step_score 的局部互补项使用
                self._last_poi_idx = last_idx

                # 如果已到终点，结束（路径长度必须 >=3 才算有意义，避免退化成 [start, end]）
                if last_idx == end_idx and len(route) >= max(3, self.length_range[0]):
                    break

                with torch.no_grad():
                    h, c, log_probs, attn_weights = self.model.decode_step(
                        last_idx, h, c, enc_states
                    )

                log_probs_np = log_probs.detach().cpu().numpy()

                # 是否强制终点
                force_end = (step >= max_len - 1)
                # 长度不够时禁止直接选 end_idx（避免退化成 [start, end]）
                effective_min_len = max(3, self.length_range[0])
                skip_end = (len(route) + 1 < effective_min_len) and not force_end

                # 使用统一候选过滤
                valid_indices = list(self._iter_valid_candidate_indices(
                    last_poi, end_poi, visited_idx,
                    cum_time, max_time, cum_price, max_price,
                    force_end=force_end, skip_end=skip_end
                ))

                if not valid_indices:
                    # 没有合法候选：尝试直接连终点
                    if end_idx not in visited_idx:
                        route.append(end_poi)
                    break

                # [FIX-1+2] 贪心也使用 step-level scoring
                best_idx = max(valid_indices,
                               key=lambda idx: self._step_score(idx, log_probs_np[idx], visited_idx))
                best_score_val = self._step_score(best_idx, log_probs_np[best_idx], visited_idx)

                poi = self.poi_list[best_idx]
                route.append(poi)
                visited_idx.add(best_idx)
                total_score += best_score_val
                cum_time += self._get_visit_time(poi)
                cum_price += self._get_ticket_price(poi)

                # 到达终点且长度够了才退出（否则继续走，_iter 会禁止再选 end）
                if best_idx == end_idx and len(route) >= effective_min_len:
                    break

            # 确保终点在路线中（仅当路线末尾不是终点时）
            if self._idx_of(route[-1]) != end_idx:
                # 只有终点不在路线中才追加
                if end_idx not in visited_idx:
                    route.append(end_poi)

        finally:
            self.model.is_recording_attention = was_recording

        return route, total_score


def generate_route_with_gbs(
    model, user, user_vec, start_poi, end_poi, poi_list,
    max_len=15, beam_width=5, grid_x=10, grid_y=10,
    encoder_groups=None, INTEREST_TOKENS=None,
    time_range=None, use_time_constraint=True,
    price_range=None, use_price_constraint=False,
    use_distance_constraint=True, max_distance=1.0,
    use_same_city_constraint=True,
    target_route_type=None, return_score=False
):
    """
    使用Grid-Based Beam Search生成路线（薄包装器）
    兼容 main_complete.py 的调用方式。
    """
    if encoder_groups is None or INTEREST_TOKENS is None:
        raise ValueError("encoder_groups 和 INTEREST_TOKENS 参数是必需的")

    if time_range is None:
        time_range = [6.0, 12.0]
    if price_range is None:
        price_range = [0.0, 10000.0]

    config = {
        "beam_width": beam_width,
        "length_range": (3, max(max_len, 8)),
        "time_range": time_range,
        "use_time_constraint": use_time_constraint,
        "price_range": price_range,
        "use_price_constraint": use_price_constraint,
        "use_distance_constraint": use_distance_constraint,
        "max_distance": max_distance,
        "use_same_city_constraint": use_same_city_constraint,
        "grid_size": (grid_x, grid_y),
    }

    gbs = GridBasedBeamSearch(model, poi_list, config)

    route, score = gbs.generate_route(
        user=user,
        interest_vec=user_vec,
        start_poi=start_poi,
        end_poi=end_poi,
        encoder_groups=encoder_groups,
        INTEREST_TOKENS=INTEREST_TOKENS,
        target_route_type=target_route_type,
        verbose=False
    )

    if return_score:
        return route, score
    return route
