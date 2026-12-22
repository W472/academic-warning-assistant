# -*- coding: utf-8 -*-
# 优化点效果验证脚本（真实数据、真实模型，结果写入 models/optimization_report.json）。
# 验证三项改动：
#   A 证据量校准：对比校准前后“数据不足”知识点占比与低证据知识点掌握度偏移；
#   B 期望增益推题：与 v1 规则式推题对比预测答对率、期望增益、知识点覆盖；
#   C 规则通道：统计模型通道判为 low/medium 但触发规则信号的学生数（仅统计，不调阈值）。
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.config import config  # noqa: E402
from backend.core.knowledge_graph import KnowledgeGraph  # noqa: E402
from backend.inference.kt_engine import KTRuntime, evidence_weight  # noqa: E402
from backend.models.recommender import Recommender  # noqa: E402
from backend.models.warning import WarningModel  # noqa: E402


def load_sequences():
    df = pd.read_csv(config.SCHOOL_CSV, encoding="utf-8-sig")
    df = df.sort_values(["student_id", "submitted_at"])
    seqs = {}
    for sid, g in df.groupby("student_id"):
        seqs[str(sid)] = [{"question_id": str(r.question_id), "knowledge_point": str(r.knowledge_point),
                           "correct": int(r.correct), "duration_sec": float(r.duration_sec),
                           "submitted_at": str(r.submitted_at)} for r in g.itertuples()]
    return seqs


def old_recommend(pool_by_kp, mastery, confidence, recent, top_k=10):
    """v1 规则式推题（对照基线）：薄弱点排序 + 难度梯度 + 轮转分配。"""
    diff_order = {d: i for i, d in enumerate(config.DIFFICULTY_LEVELS)}
    weak = sorted([k for k, m in mastery.items() if m < 0.5 and confidence.get(k, 1) >= 0.5],
                  key=lambda k: mastery[k])
    low = sorted([k for k, c in confidence.items() if c < 0.5 and k in mastery],
                 key=lambda k: mastery.get(k, 1))
    targets = weak + [k for k in low if k not in weak]
    if not targets:
        return []
    excluded, picked, picked_ids = set(recent or []), [], set()
    plans = {k: (["basic", "consolidation", "challenge"]
                 if (confidence.get(k, 1) < 0.5 or mastery.get(k, .5) < 0.35)
                 else ["consolidation", "basic", "challenge"]) for k in targets}
    cursors = {k: 0 for k in targets}
    while len(picked) < top_k:
        progressed = False
        for kp in targets:
            if len(picked) >= top_k:
                break
            cands = pool_by_kp.get(kp, [])
            chosen = None
            for d in plans[kp]:
                for i in range(cursors[kp], len(cands)):
                    q = cands[i]
                    if q.get("difficulty") == d and q["question_id"] not in excluded and q["question_id"] not in picked_ids:
                        chosen = (i, q)
                        break
                if chosen:
                    break
            if chosen is None:
                for i in range(cursors[kp], len(cands)):
                    q = cands[i]
                    if q["question_id"] not in excluded and q["question_id"] not in picked_ids:
                        chosen = (i, q)
                        break
            if chosen is None:
                continue
            i, q = chosen
            cursors[kp] = i + 1
            progressed = True
            picked.append(q)
            picked_ids.add(q["question_id"])
        if not progressed:
            break
    picked.sort(key=lambda q: (diff_order.get(q.get("difficulty"), 99),
                               mastery.get(str(q.get("knowledge_point", "")).split(";")[0], 1.0)))
    return picked[:top_k]


def main():
    seqs = load_sequences()
    kg = KnowledgeGraph()
    kt = KTRuntime(kg=kg)
    assert kt.available, "ONNX 模型未加载"

    pool = pd.read_csv(config.QUESTION_POOL_CSV, encoding="utf-8-sig").fillna("").to_dict("records")
    rec = Recommender(pool)
    pool_by_kp = rec._by_kp

    sids = sorted(seqs.keys())[-180:]  # 与训练时测试集规模一致，取尾部 180 名学生
    results = kt.predict([seqs[s] for s in sids])

    # ---------- A 证据量校准 ----------
    n_before_flag = n_after_flag = n_total = 0
    low_ev_shift, all_shift = [], []
    for sid, (m, c) in zip(sids, results):
        counts = {}
        for it in seqs[sid]:
            for kp in str(it["knowledge_point"]).split(";"):
                kp = kp.strip()
                if kp:
                    counts[kp] = counts.get(kp, 0) + 1
        for kp, c_val in c.items():
            n = counts.get(kp, 0)
            if n == 0:
                continue
            n_total += 1
            # 校准后 c = sqrt(c_raw * w)  =>  c_raw = c^2 / w
            w = evidence_weight(n)
            c_raw = min(1.0, (c_val ** 2) / w) if w > 0 else 0.0
            if c_raw < 0.5:
                n_before_flag += 1
            if c_val < 0.5:
                n_after_flag += 1
    a = {
        "knowledge_point_stats": n_total,
        "flagged_before": n_before_flag,
        "flagged_after": n_after_flag,
        "flag_rate_before": round(n_before_flag / max(n_total, 1), 4),
        "flag_rate_after": round(n_after_flag / max(n_total, 1), 4),
    }

    # ---------- B 推题对比 ----------
    def summarize(picks, m, c):
        gains, ps, kps, diffs = [], [], set(), {"basic": 0, "consolidation": 0, "challenge": 0}
        for q in picks:
            kp = str(q.get("knowledge_point", "")).split(";")[0].strip()
            mm = m.get(kp, 0.5)
            g, p = Recommender.expected_gain(mm, q.get("difficulty", "basic"))
            gains.append(g)
            ps.append(p)
            kps.add(kp)
            diffs[q.get("difficulty", "basic")] = diffs.get(q.get("difficulty", "basic"), 0) + 1
        n = max(len(picks), 1)
        return {"n": len(picks), "avg_gain": sum(gains) / n, "avg_p": sum(ps) / n,
                "kp_coverage": len(kps), "diffs": diffs}

    agg_old = {"n": 0, "gain": 0.0, "p": 0.0, "kp": 0, "dif": {"basic": 0, "consolidation": 0, "challenge": 0}}
    agg_new = {"n": 0, "gain": 0.0, "p": 0.0, "kp": 0, "dif": {"basic": 0, "consolidation": 0, "challenge": 0}}
    n_students_rec = 0
    for sid, (m, c) in zip(sids, results):
        recent = {it["question_id"] for it in seqs[sid][-config.RECENT_WINDOW:]}
        s_old = summarize(old_recommend(pool_by_kp, m, c, recent, 10), m, c)
        s_new_raw = rec.recommend(m, c, recent, 10)
        s_new = summarize(s_new_raw, m, c)
        if s_new["n"] == 0:
            continue
        n_students_rec += 1
        for agg, s in ((agg_old, s_old), (agg_new, s_new)):
            agg["n"] += s["n"]
            agg["gain"] += s["avg_gain"] * s["n"]
            agg["p"] += s["avg_p"] * s["n"]
            agg["kp"] += s["kp_coverage"]
            for d in agg["dif"]:
                agg["dif"][d] += s["diffs"].get(d, 0)
    b = {"students_with_recommendation": n_students_rec}
    for name, agg in (("v1_rule", agg_old), ("v2_expected_gain", agg_new)):
        n = max(agg["n"], 1)
        b[name] = {"items": agg["n"], "avg_gain": round(agg["gain"] / n, 4),
                   "avg_pred_success": round(agg["p"] / n, 4),
                   "avg_kp_coverage": round(agg["kp"] / max(n_students_rec, 1), 3),
                   "difficulty_dist": agg["dif"]}

    # ---------- C 规则通道 ----------
    wm = WarningModel.load()
    from backend.core.feature_engineering import build_feature_row
    model_levels = {"low": 0, "medium": 0, "high": 0}
    rule_hits = {"low_to_medium": 0, "medium_to_medium_rule": 0, "high": 0}
    for sid, (m, c) in zip(sids, results):
        row = build_feature_row(seqs[sid], m, c)
        p = float(wm.predict_proba(pd.DataFrame([{k: float(row.get(k, 0.0)) for k in wm.feature_names}]))[0])
        lv = wm.risk_level(p)
        model_levels[lv] += 1
        v = wm.assess(p, row)
        if v["source"] == "rule_override":
            if lv == "low":
                rule_hits["low_to_medium"] += 1
            else:
                rule_hits["medium_to_medium_rule"] += 1
    c_res = {"model_level_dist": model_levels, "rule_override": rule_hits,
             "rule_constants": {"RULE_MASTERY_MEAN": config.RULE_MASTERY_MEAN,
                                "RULE_RECENT_ACC": config.RULE_RECENT_ACC,
                                "RULE_WEAK_KP_COUNT": config.RULE_WEAK_KP_COUNT,
                                "RULE_LOW_ACTIVITY": config.RULE_LOW_ACTIVITY}}

    report = {"n_students": len(sids), "A_evidence_calibration": a,
              "B_recommendation": b, "C_rule_channel": c_res}
    out = config.MODEL_DIR / "optimization_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()