# -*- coding: utf-8 -*-
# SimpleKT 知识追踪模型（含三项改进）。
# 改进点：
# 1. 行为特征软门控：作答用时、重试次数、答题间隔、近期正确率等行为特征经可学习门控加权，
#    门控值低时不干扰题目语义，高时参与修正掌握度。use_behavior_gate=False 时为原始基线。
# 2. 先修图约束：前置知识点掌握度不足时约束后置掌握度（见 knowledge_graph.py），
#    约束在推理/后处理阶段逐知识点校正（apply_prereq / apply_prereq_tensor）。
# 3. 输出按知识点拆分的掌握度 + 置信度；置信度低标记为“数据不足”。
# 训练目标：用第 t 步状态预测第 t+1 步作答对错（因果注意力，无未来信息泄漏）。
# 训练循环在 training/train_kt.py；推理阶段导出 ONNX，由 predictor.py 用 CPU 加载。
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import config


class SimpleKT(nn.Module):
    def __init__(self, n_questions: int, n_kps: int, n_behaviors: int,
                 use_behavior_gate: bool = True):
        super().__init__()
        self.n_kps = n_kps
        self.use_behavior_gate = use_behavior_gate
        self.q_emb = nn.Embedding(n_questions, config.EMBED_DIM, padding_idx=0)
        self.kp_emb = nn.Embedding(n_kps, config.EMBED_DIM, padding_idx=0)
        self.ans_emb = nn.Embedding(2, config.EMBED_DIM)  # 0 错 1 对
        # 题目难度偏置（IRT 风格）：预测下一次作答时，下一题已知、答案未知，
        # logit = 掌握度[kp] + 题目偏置[q]，使难度信息参与预测而不污染掌握度语义
        self.q_bias = nn.Embedding(n_questions, 1)
        nn.init.zeros_(self.q_bias.weight)
        # 位置编码：让注意力感知作答先后顺序（掌握度随练习演进）
        self.pos_emb = nn.Embedding(config.MAX_SEQ_LEN, config.EMBED_DIM)

        # 行为特征软门控：行为向量 -> 门控权重（sigmoid）
        self.behavior_proj = nn.Linear(n_behaviors, config.EMBED_DIM)
        self.gate = nn.Linear(config.EMBED_DIM * 2, config.EMBED_DIM)

        # 显式多头注意力（matmul + softmax 基础算子实现）：nn.MultiheadAttention 的
        # 旧版 ONNX 导出器在 opset 13 下有 SDPA / 头平均权重兼容问题，自实现保证导出一致
        self.n_heads = config.N_HEADS
        self.head_dim = config.EMBED_DIM // config.N_HEADS
        self.attn_dropout = config.DROPOUT
        self.q_proj = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.k_proj = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.v_proj = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.out_proj = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        # 残差 + LayerNorm：稳定深层优化，保留题目语义不被注意力冲淡
        self.norm = nn.LayerNorm(config.EMBED_DIM)
        self.hidden = nn.Linear(config.EMBED_DIM, config.HIDDEN_DIM)
        self.mastery_head = nn.Linear(config.HIDDEN_DIM, n_kps)   # 掌握度
        self.conf_head = nn.Linear(config.HIDDEN_DIM, n_kps)     # 置信度

    def _encode(self, q_ids, kp_ids, ans_ids, behaviors, mask=None):
        q = self.q_emb(q_ids)
        kp = self.kp_emb(kp_ids)
        ans = self.ans_emb(ans_ids)
        base = q + kp + ans

        # --- 改进点 1：行为特征软门控 ---
        if self.use_behavior_gate:
            beh = self.behavior_proj(behaviors)
            gate = torch.sigmoid(self.gate(torch.cat([base, beh], dim=-1)))
            x = base + gate * beh
        else:
            x = base  # 原始 SimpleKT 基线：不使用行为特征

        # 因果注意力：第 t 步只能看到 <= t 的历史，用于预测下一次作答
        # 用 arange 比较构造上三角掩码（aten::triu 在 ONNX opset 13 不支持）
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device)
        x = x + self.pos_emb(pos.clamp(max=config.MAX_SEQ_LEN - 1))
        causal_mask = pos.unsqueeze(0) > pos.unsqueeze(1)
        attn_out = self._multihead_attention(x, causal_mask, mask)
        return torch.relu(self.hidden(self.norm(x + attn_out)))

    def _multihead_attention(self, x, causal_mask, key_padding_mask):
        """因果多头自注意力，全部由 opset 13 支持的基础算子构成。"""
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, L, H, dh).transpose(1, 2)
        k = self.k_proj(x).view(B, L, H, dh).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        # 仅训练期启用 dropout：eval 导出时该分支不进入 ONNX 图，
        # 避免旧导出器把 Dropout 算子写入推理图导致 ORT 输出随机偏差
        if self.training and self.attn_dropout > 0:
            weights = F.dropout(weights, p=self.attn_dropout)
        ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(ctx)

    def forward_full(self, q_ids, kp_ids, ans_ids, behaviors, mask=None):
        """返回每一步的掌握度 / 置信度 logits，shape=[B, L, n_kps]。"""
        h = self._encode(q_ids, kp_ids, ans_ids, behaviors, mask=mask)
        return self.mastery_head(h), self.conf_head(h)

    def predict_next_logits(self, m_logits, next_kp_ids, next_q_ids):
        """用第 t 步掌握度预测第 t+1 步作答：取目标知识点掌握度 + 下一题难度偏置。
        m_logits shape=[B, L, n_kps]；next_* shape=[B, L]（已对齐到预测步）。"""
        base = torch.gather(m_logits, 2, next_kp_ids.unsqueeze(-1)).squeeze(-1)
        return base + self.q_bias(next_q_ids).squeeze(-1)

    def forward(self, q_ids, kp_ids, ans_ids, behaviors, mask=None):
        """最后一步的掌握度与置信度概率（与骨架输出约定一致）。"""
        m_logits, c_logits = self.forward_full(q_ids, kp_ids, ans_ids, behaviors, mask=mask)
        return torch.sigmoid(m_logits[:, -1, :]), torch.sigmoid(c_logits[:, -1, :])

    @staticmethod
    def apply_prereq(mastery, confidence, kg):
        # 改进点 2：先修图约束后置到推理/后处理阶段，逐知识点校正。
        corrected = kg.apply_constraints(mastery)
        return corrected, confidence

    @staticmethod
    def apply_prereq_tensor(mastery_probs: torch.Tensor,
                            prereq_indices: dict[int, list[int]],
                            threshold: float) -> torch.Tensor:
        """张量版先修约束（用于批量评估）：mastery_probs shape=[..., n_kps]。
        前置最低掌握度低于阈值时，后置掌握度被压到该上限内；迭代至稳定。"""
        if not prereq_indices:
            return mastery_probs
        m = mastery_probs.clone()
        n_kps = m.size(-1)
        for _ in range(max(1, n_kps)):
            changed = False
            for post, pres in prereq_indices.items():
                if not pres or post >= n_kps:
                    continue
                pre_min = m[..., pres].min(dim=-1).values
                new_val = torch.where(pre_min < threshold,
                                      torch.minimum(m[..., post], pre_min),
                                      m[..., post])
                if not torch.equal(new_val, m[..., post]):
                    changed = True
                m[..., post] = new_val
            if not changed:
                break
        return m


class SimpleKTSequence(nn.Module):
    """ONNX 导出包装：输出所有步的掌握度/置信度概率 [B, L, n_kps]。
    右侧 padding 时因果注意力保证真实位置的输出不受 padding 影响，
    推理端按各序列真实长度取最后一步即可。"""

    def __init__(self, model: SimpleKT):
        super().__init__()
        self.model = model

    def forward(self, q_ids, kp_ids, ans_ids, behaviors):
        m_logits, c_logits = self.model.forward_full(q_ids, kp_ids, ans_ids, behaviors)
        return torch.sigmoid(m_logits), torch.sigmoid(c_logits)
