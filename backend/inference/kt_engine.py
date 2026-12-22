# -*- coding: utf-8 -*-
# KT 推理引擎：优先用 ONNX Runtime CPU 加载训练好的 SimpleKT；
# 模型文件缺失时降级为基于答题统计的启发式掌握度估计，保证前后端可联调。
import json
from pathlib import Path

import numpy as np

from backend.config import config
from backend.core.feature_engineering import extract_behavior_vector
from backend.core.knowledge_graph import KnowledgeGraph
from backend.models.simple_kt import SimpleKT
from backend.utils.logger import get_logger

logger = get_logger("kt_engine")

_BATCH_SIZE = 64


def evidence_weight(n: int) -> float:
    """证据权重 w_k = n_k / (n_k + n0)：作答次数越少，模型掌握度越应被收缩。"""
    n = max(0, int(n))
    n0 = float(config.EVIDENCE_PRIOR_N)
    return float(n / (n + n0)) if (n + n0) > 0 else 0.0


def evidence_calibrate(seq: list[dict], mastery: dict, confidence: dict,
                       prior_mastery: float = 0.5):
    """改进点：用作答证据量校准模型输出的掌握度与置信度。
    - 掌握度：m_k = w_k * m_k^KT + (1 - w_k) * 0.5，低证据知识点向中性先验收缩，抑制小样本高估；
    - 置信度：c_k = sqrt(c_k^KT * w_k)，模型自身不确定或证据不足时均判为“数据不足”。
    只作用于序列中真实出现过的知识点，词表外知识点由调用方启发式补齐。"""
    stats: dict[str, int] = {}
    for item in seq:
        for kp in str(item.get("knowledge_point", "")).split(";"):
            kp = kp.strip()
            if kp:
                stats[kp] = stats.get(kp, 0) + 1
    if not stats:
        return mastery, confidence
    out_m, out_c = dict(mastery), dict(confidence)
    for kp, n in stats.items():
        if kp not in out_m:
            continue
        w = evidence_weight(n)
        out_m[kp] = float(w * out_m[kp] + (1.0 - w) * prior_mastery)
        out_c[kp] = float(np.sqrt(max(0.0, out_c.get(kp, 0.0)) * w))
    return out_m, out_c


def heuristic_infer(seq: list[dict], all_kps: list[str] | None = None,
                    kg: KnowledgeGraph | None = None) -> tuple[dict, dict]:
    """占位模式：用平滑正确率估计掌握度，用证据权重估计置信度（观测不足=数据不足）。"""
    stats: dict[str, list[int]] = {}
    for item in seq:
        for kp in str(item.get("knowledge_point", "")).split(";"):
            kp = kp.strip()
            if not kp:
                continue
            s = stats.setdefault(kp, [0, 0])
            s[0] += int(item.get("correct", 0))
            s[1] += 1
    mastery, confidence = {}, {}
    for kp, (correct, n) in stats.items():
        mastery[kp] = float((correct + 2 * 0.5) / (n + 2))
        confidence[kp] = float(evidence_weight(n))
    for kp in (all_kps or []):
        if kp not in mastery:
            mastery[kp] = 0.5
            confidence[kp] = 0.05
    if kg is not None:
        mastery = kg.apply_constraints(mastery)
    return mastery, confidence


class KTRuntime:
    """加载词表与 ONNX 模型，提供批量掌握度/置信度推理。"""

    def __init__(self, onnx_path=None, vocab_path=None,
                 kg: KnowledgeGraph | None = None, all_kps: list[str] | None = None):
        self.kg = kg if kg is not None else KnowledgeGraph()
        self.available = False
        self.session = None
        self.kp_names: list[str] = []
        self.q_vocab: dict[str, int] = {}
        self.kp_vocab: dict[str, int] = {}
        self.all_kps = list(all_kps or [])

        vocab_path = vocab_path or config.KT_VOCAB_PATH
        if vocab_path is not None and Path(vocab_path).exists():
            try:
                with open(vocab_path, "r", encoding="utf-8") as f:
                    vocab = json.load(f)
                self.q_vocab = vocab.get("question_vocab", {})
                self.kp_vocab = vocab.get("kp_vocab", {})
                self.kp_names = vocab.get("kp_names", [])
            except Exception as exc:
                logger.warning("KT 词表加载失败，使用启发式模式: %s", exc)

        onnx_path = onnx_path or config.KT_ONNX_PATH
        try:
            if onnx_path is not None and Path(onnx_path).exists():
                import onnxruntime as ort
                self.session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"])
                self.input_names = [i.name for i in self.session.get_inputs()]
                self.available = True
                logger.info("KT ONNX 模型加载成功: %s (n_kps=%d)", onnx_path, len(self.kp_names))
                self._warmup()
            else:
                logger.warning("KT ONNX 模型缺失（%s），进入占位模式", onnx_path)
        except Exception as exc:
            logger.warning("KT ONNX 加载失败，进入占位模式: %s", exc)
            self.session = None
            self.available = False

    # ---------------- 输入构造 ----------------
    def _warmup(self):
        """启动时跑一次短序列推理，预热 ORT 内存 arena/线程池，
        避免首个真实请求承担冷启动开销（页面响应 <= 300ms）。"""
        try:
            demo = [{"question_id": "warmup", "knowledge_point": "warmup",
                     "correct": 1, "duration_sec": 10.0,
                     "submitted_at": "2024-01-01 00:00:00"}] * config.MAX_SEQ_LEN
            self.predict([demo])
        except Exception as exc:
            logger.warning("KT 预热推理失败（不影响后续请求）: %s", exc)

    def _seq_to_arrays(self, seq: list[dict]):
        q_ids = np.array([self.q_vocab.get(str(it.get("question_id", "")), 0) for it in seq],
                         dtype=np.int64)
        kp_ids = np.array([self.kp_vocab.get(str(it.get("knowledge_point", "")).split(";")[0].strip(), 0)
                           for it in seq], dtype=np.int64)
        ans_ids = np.array([int(it.get("correct", 0)) for it in seq], dtype=np.int64)
        behaviors = extract_behavior_vector(seq)
        return q_ids, kp_ids, ans_ids, behaviors

    def _pad_batch(self, seqs: list[list[dict]]):
        lengths = [len(s) for s in seqs]
        max_len = max(lengths)
        n = len(seqs)
        q = np.zeros((n, max_len), dtype=np.int64)
        kp = np.zeros((n, max_len), dtype=np.int64)
        ans = np.zeros((n, max_len), dtype=np.int64)
        beh = np.zeros((n, max_len, config.KT_N_BEHAVIORS), dtype=np.float32)
        for i, s in enumerate(seqs):
            qi, ki, ai, bi = self._seq_to_arrays(s)
            q[i, :len(s)] = qi
            kp[i, :len(s)] = ki
            ans[i, :len(s)] = ai
            beh[i, :len(s)] = bi
        return q, kp, ans, beh, lengths

    # ---------------- 推理 ----------------
    def predict(self, sequences: list[list[dict]]) -> list[tuple[dict, dict]]:
        """返回每条序列的 (掌握度 dict, 置信度 dict)，已应用先修约束。"""
        results: list[tuple[dict, dict]] = [({}, {}) for _ in sequences]
        if not sequences:
            return results
        non_empty_idx = [i for i, s in enumerate(sequences) if s]
        for i in range(len(sequences)):
            if not sequences[i]:
                results[i] = heuristic_infer([], self.all_kps, self.kg)

        if self.available and non_empty_idx:
            for start in range(0, len(non_empty_idx), _BATCH_SIZE):
                idx_chunk = non_empty_idx[start:start + _BATCH_SIZE]
                seqs = [sequences[i] for i in idx_chunk]
                q, kp, ans, beh, lengths = self._pad_batch(seqs)
                feeds = {"q_ids": q, "kp_ids": kp, "ans_ids": ans, "behaviors": beh}
                feeds = {k: v for k, v in feeds.items() if k in self.input_names}
                m_seq, c_seq = self.session.run(None, feeds)
                for j, i in enumerate(idx_chunk):
                    last = lengths[j] - 1
                    mastery = {name: float(m_seq[j, last, k])
                               for k, name in enumerate(self.kp_names) if name}
                    confidence = {name: float(c_seq[j, last, k])
                                  for k, name in enumerate(self.kp_names) if name}
                    # 词表外的新知识点用启发式补齐
                    extra_m, extra_c = heuristic_infer(seqs[j], None, None)
                    for kp_name, v in extra_m.items():
                        mastery.setdefault(kp_name, v)
                        confidence.setdefault(kp_name, extra_c.get(kp_name, 0.05))
                    if config.EVIDENCE_CALIBRATION:
                        mastery, confidence = evidence_calibrate(seqs[j], mastery, confidence)
                    mastery, confidence = SimpleKT.apply_prereq(mastery, confidence, self.kg)
                    results[i] = (mastery, confidence)
        else:
            for i in non_empty_idx:
                results[i] = heuristic_infer(sequences[i], self.all_kps, self.kg)
        return results
