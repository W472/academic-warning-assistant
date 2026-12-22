# -*- coding: utf-8 -*-
# 个性化推题（v2：期望掌握增益 + 最大边际相关性 MMR 多样性）。
# 相对 v1 规则式（掌握度阈值 + 固定难度梯度）的改进：
# 1. 期望学习增益：把题目难度映射为 IRT 风格难度偏移 d_q，
#    预测答对概率 p = sigmoid(SLOPE * (m_k - d_q))；
#    推荐收益 Gain(q) = (1 - m_k) * 4 * p * (1 - p)，
#    p(1-p) 刻画最近发展区信息量（p=0.5 最大），(1-m_k) 刻画掌握缺口，
#    既避免“太难题做不出”（p 低）也避免“太简单题没提升”（1-m 低），聚焦最近发展区；
# 2. 低置信探索：知识点证据不足时附加探索奖励 EXPLORE_BONUS * (1 - c_k)，
#    优先补齐诊断数据；
# 3. 多样性：贪心选择时用 MMR 惩罚与已选题同知识点 / 同难度的冗余；
# 4. 保留“薄弱 + 低置信”候选集合、剔除近期已做题、每题附推荐理由与预期增益。
import math

from backend.config import config

_DIFF_ORDER = {d: i for i, d in enumerate(config.DIFFICULTY_LEVELS)}
_DIFF_CN = {"basic": "基础", "consolidation": "巩固", "challenge": "挑战"}


class Recommender:
    def __init__(self, question_pool: list[dict]):
        # question_pool: [{question_id, knowledge_point, difficulty, content}]
        self.pool = [dict(q) for q in question_pool]
        self._by_kp: dict[str, list[dict]] = {}
        for q in self.pool:
            for kp in str(q.get("knowledge_point", "")).split(";"):
                kp = kp.strip()
                if kp:
                    self._by_kp.setdefault(kp, []).append(q)
        for kp in self._by_kp:
            self._by_kp[kp].sort(key=lambda q: _DIFF_ORDER.get(q.get("difficulty"), 99))

    # ---------------- 打分 ----------------
    @staticmethod
    def _pred_success(mastery: float, difficulty: str) -> float:
        d = config.DIFFICULTY_OFFSET.get(difficulty, 0.0)
        z = config.RECOMMEND_SLOPE * (mastery - d)
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def expected_gain(cls, mastery: float, difficulty: str) -> tuple[float, float]:
        """返回 (期望掌握增益, 预测答对概率)。
        以最近发展区思想构造增益：Gain = (1 - m_k) * 4 * p * (1 - p)，
        其中 p(1-p) 在 p=0.5 时取最大值，表示“答对能学会、答错能诊断”的题目信息量最大；
        (1 - m_k) 表示缺口越大收益越高；两者相乘使推荐落在难度略高于当前水平的区间。"""
        p = cls._pred_success(mastery, difficulty)
        gain = max(0.0, 1.0 - mastery) * 4.0 * p * (1.0 - p)
        return gain, p

    def _base_score(self, q: dict, m: float, c: float) -> tuple[float, float, float]:
        gain, p = self.expected_gain(m, q.get("difficulty", "basic"))
        explore = config.RECOMMEND_EXPLORE_BONUS * (1.0 - c)
        # 过难题惩罚：预测答对概率低于 0.25 时收益打折，避免挫败
        penalty = max(0.0, 0.25 - p)
        return gain + explore - penalty, gain, p

    # ---------------- 主流程 ----------------
    def recommend(self, mastery: dict, confidence: dict,
                  recent_ids: set[str], top_k: int = None) -> list[dict]:
        top_k = top_k or config.RECOMMEND_TOP_K
        weak = [kp for kp, m in mastery.items()
                if m < config.MASTERY_THRESHOLD and confidence.get(kp, 1.0) >= config.CONFIDENCE_THRESHOLD]
        low_conf = [kp for kp, c in confidence.items()
                    if c < config.CONFIDENCE_THRESHOLD and kp in mastery]
        target_set = set(weak) | set(low_conf)
        if not target_set:
            return []

        excluded = set(recent_ids or [])
        # 候选池：目标知识点下、近期未做过的题
        candidates: list[dict] = []
        seen: set[str] = set()
        for kp in target_set:
            for q in self._by_kp.get(kp, []):
                qid = q["question_id"]
                if qid in excluded or qid in seen:
                    continue
                seen.add(qid)
                candidates.append({"q": q, "kp": kp})

        picked: list[dict] = []
        picked_ids: set[str] = set()
        picked_kp: dict[str, int] = {}
        used_cand: set[int] = set()
        lam = config.RECOMMEND_MMR_LAMBDA

        while len(picked) < top_k and len(used_cand) < len(candidates):
            best_idx, best_score, best_meta = None, -1e9, None
            for idx, cand in enumerate(candidates):
                if idx in used_cand:
                    continue
                q, kp = cand["q"], cand["kp"]
                m = mastery.get(kp, 0.5)
                c = confidence.get(kp, 1.0)
                score, gain, p = self._base_score(q, m, c)
                # MMR 冗余惩罚：已选过同知识点，惩罚随该知识点已选数量递增
                redundancy = picked_kp.get(kp, 0)
                if redundancy:
                    score -= lam * score * min(1.0, redundancy / 2.0)
                if score > best_score:
                    best_idx, best_score, best_meta = idx, score, (kp, m, c, gain, p)
            if best_idx is None:
                break
            used_cand.add(best_idx)
            kp, m, c, gain, p = best_meta
            q = candidates[best_idx]["q"]
            item = dict(q)
            if c < config.CONFIDENCE_THRESHOLD:
                item["reason"] = (f"知识点「{kp}」数据不足（置信度 {c:.2f}），"
                                  f"优先做{_DIFF_CN.get(q.get('difficulty'), '')}题补充诊断数据")
            else:
                item["reason"] = (f"知识点「{kp}」掌握度 {m:.2f} 低于阈值 {config.MASTERY_THRESHOLD}，"
                                  f"预期掌握增益 {gain:.3f}（预测答对率 {p:.2f}）")
            item["expected_gain"] = round(float(gain), 4)
            item["pred_success"] = round(float(p), 4)
            picked.append(item)
            picked_ids.add(q["question_id"])
            picked_kp[kp] = picked_kp.get(kp, 0) + 1

        # 最终按“预期增益优先”排序输出，便于前端按推荐优先级展示
        picked.sort(key=lambda it: (-it.get("expected_gain", 0.0),
                                    _DIFF_ORDER.get(it.get("difficulty"), 99)))
        return picked[:top_k]