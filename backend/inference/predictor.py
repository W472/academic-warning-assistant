# -*- coding: utf-8 -*-
# 推理服务封装：统一加载 KT 模型（ONNX CPU）与预警模型，对外提供三端接口所需数据。
# 性能约束：单条推理 <= 50ms（utils/metrics.Timer 校验）；热点结果缓存到 Redis（缺失时内存降级）。
# 真实模型文件缺失时自动降级为启发式占位模式，保证前后端可联调。
import json
from datetime import datetime

import numpy as np
import pandas as pd

from backend.config import config
from backend.core.feature_engineering import (FEATURE_LABELS, FEATURE_NAMES,
                                              build_feature_row)
from backend.core.data_loader import normalize_timestamp
from backend.core.knowledge_graph import KnowledgeGraph
from backend.core.shap_explainer import SHAPExplainer
from backend.db.database import cache_delete, cache_get, cache_set, init_db
from backend.inference.datastore import DataStore
from backend.inference.kt_engine import KTRuntime
from backend.models.recommender import Recommender
from backend.models.warning import WarningModel
from backend.utils.logger import get_logger
from backend.utils.metrics import Timer

logger = get_logger("predictor")

# 干预建议规则：特征 -> 帮扶方向
_INTERVENTION_RULES = {
    "weak_kp_count": "针对薄弱知识点安排专项练习，优先补齐先修基础",
    "mastery_mean": "整体掌握度偏低，建议系统性回顾课程基础内容",
    "mastery_min": "存在明显短板知识点，建议一对一辅导最薄弱知识点",
    "low_conf_count": "多个知识点数据不足，建议补充诊断性练习以获取可靠评估",
    "recent_acc": "近期正确率下滑，建议复盘近期错题并放慢进度巩固",
    "accuracy_overall": "整体正确率偏低，建议降低练习难度、夯实基础",
    "activity": "练习活跃度不足，建议制定每日练习计划并督促完成",
    "avg_duration": "平均作答用时异常，建议关注作答效率与理解程度",
    "retry_count": "同一题目反复出错，建议教师面授讲解对应知识点",
    "interval_avg": "练习间隔过长，建议保持规律练习节奏",
}
# 占位模式下各特征对风险的影响方向（+ 抬升 / - 降低）
_PLACEHOLDER_WEIGHTS = {
    "mastery_mean": -1.0, "weak_kp_count": 0.8, "low_conf_count": 0.5,
    "mastery_min": -0.6, "activity": -0.6, "recent_acc": -0.9,
    "avg_duration": 0.3, "retry_count": 0.4, "interval_avg": 0.2,
    "accuracy_overall": -0.9,
}


def _f(x) -> float:
    return float(x)


class Predictor:
    _instance = None

    @classmethod
    def instance(cls) -> "Predictor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.kt_session = None
        self.kt_engine = None
        self.warning_model = None
        self.recommender = None
        self.explainer = None
        self.kg = KnowledgeGraph()
        self.datastore = None
        self.states: dict[str, dict] = {}
        self.risks: dict[str, dict] = {}
        self._shap_cache: dict[str, list] = {}
        self._feature_means: dict[str, float] = {}
        self._feature_stds: dict[str, float] = {}
        self._db_available = False
        self._load()

    # ---------------- 加载 ----------------
    def _load(self):
        self.datastore = DataStore.instance()
        self.kg.load(self.datastore.prereq_edges)
        self.kt_engine = KTRuntime(config.KT_ONNX_PATH, config.KT_VOCAB_PATH,
                                   kg=self.kg, all_kps=self.datastore.all_kps())
        self.kt_session = self.kt_engine.session
        if WarningModel.files_ready():
            try:
                self.warning_model = WarningModel.load()
                self.explainer = SHAPExplainer(self.warning_model.model)
            except Exception as exc:
                logger.warning("预警模型加载失败，进入占位模式: %s", exc)
                self.warning_model = None
        else:
            logger.warning("预警模型文件缺失，进入占位模式")
        self.recommender = Recommender(self.datastore.pool_rows())
        self._db_available = init_db()
        self._prepare_all()
        logger.info("Predictor 就绪: kt=%s warning=%s students=%d db=%s",
                    self.model_mode["kt"], self.model_mode["warning"],
                    len(self.states), self._db_available)

    @property
    def model_mode(self) -> dict:
        return {"kt": "onnx" if (self.kt_engine and self.kt_engine.available) else "placeholder",
                "warning": "lightgbm" if self.warning_model else "placeholder"}

    def _prepare_all(self):
        students = self.datastore.list_students()
        seqs = [self.datastore.get_sequence(s["id"]) for s in students]
        results = self.kt_engine.predict(seqs)
        rows = []
        for s, seq, (mastery, confidence) in zip(students, seqs, results):
            sid = s["id"]
            self.states[sid] = {"mastery": mastery, "confidence": confidence}
            rows.append(build_feature_row(seq, mastery, confidence))
        # 全局特征均值/标准差（占位 SHAP 与群体分析用）
        if rows:
            frame = pd.DataFrame(rows, columns=FEATURE_NAMES).fillna(0.0)
            self._feature_means = frame.mean().to_dict()
            self._feature_stds = frame.std().replace(0, 1.0).to_dict()
        # 批量预警推理
        if self.warning_model is not None and rows:
            names = self.warning_model.feature_names or FEATURE_NAMES
            X = pd.DataFrame(rows, columns=FEATURE_NAMES).fillna(0.0)[names]
            probas = self.warning_model.predict_proba(X)
            for s, row, p in zip(students, rows, probas):
                verdict = self.warning_model.assess(_f(p), row)
                self.risks[s["id"]] = {"proba": _f(p),
                                       "level": verdict["level"],
                                       "level_source": verdict["source"],
                                       "features": row}
        else:
            for s, row in zip(students, rows):
                p = self._placeholder_risk(row)
                self.risks[s["id"]] = {"proba": p, "level": self._placeholder_level(p),
                                       "features": row}

    # ---------------- 占位/降级 ----------------
    def _placeholder_risk(self, features: dict) -> float:
        m = features.get("mastery_mean", 0.5)
        weak = features.get("weak_kp_count", 0)
        acc = features.get("recent_acc", 0.5)
        activity = features.get("activity", 0)
        p = (0.55 - 0.6 * m + 0.06 * weak + 0.3 * (0.6 - acc)
             + 0.15 * (1 - min(activity / 30.0, 1.0)))
        return float(np.clip(p, 0.02, 0.98))

    @staticmethod
    def _placeholder_level(proba: float) -> str:
        if proba >= 0.6:
            return "high"
        if proba >= 0.35:
            return "medium"
        return "low"

    def _require_student(self, sid: str):
        if not self.datastore.has_student(sid):
            raise KeyError(f"学生不存在: {sid}")

    def _feature_frame(self, sid: str) -> pd.DataFrame:
        row = self.risks.get(sid, {}).get("features", {})
        names = (self.warning_model.feature_names if self.warning_model else FEATURE_NAMES) or FEATURE_NAMES
        return pd.DataFrame([{k: float(row.get(k, 0.0)) for k in names}], columns=names)

    def _compute_shap(self, sid: str) -> list[dict]:
        if sid in self._shap_cache:
            return self._shap_cache[sid]
        if self.explainer is not None and self.warning_model is not None:
            try:
                with Timer():
                    result = self.explainer.explain(self._feature_frame(sid))
                self._shap_cache[sid] = result
                return result
            except Exception as exc:
                logger.warning("SHAP 计算失败，使用占位归因: %s", exc)
        # 占位归因：特征相对全局均值的标准化偏差 * 方向权重
        row = self.risks.get(sid, {}).get("features", {})
        out = []
        for name in FEATURE_NAMES:
            val = float(row.get(name, 0.0))
            mean = self._feature_means.get(name, 0.0)
            std = self._feature_stds.get(name, 1.0) or 1.0
            weight = _PLACEHOLDER_WEIGHTS.get(name, 0.0)
            sv = float((val - mean) / std * weight * 0.1)
            out.append({"feature": name, "shap_value": sv,
                        "direction": "increase_risk" if sv > 0 else "decrease_risk"})
        out.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        self._shap_cache[sid] = out
        return out

    def _update_student_state(self, sid: str):
        seq = self.datastore.get_sequence(sid)
        mastery, confidence = self.kt_engine.predict([seq])[0]
        self.states[sid] = {"mastery": mastery, "confidence": confidence}
        row = build_feature_row(seq, mastery, confidence)
        if self.warning_model is not None:
            p = _f(self.warning_model.predict_proba(self._feature_frame_from_row(row))[0])
            verdict = self.warning_model.assess(p, row)
            level, source = verdict["level"], verdict["source"]
        else:
            p = self._placeholder_risk(row)
            level = self._placeholder_level(p)
            source = "placeholder"
        self.risks[sid] = {"proba": p, "level": level, "level_source": source, "features": row}
        self._shap_cache.pop(sid, None)

    def _feature_frame_from_row(self, row: dict) -> pd.DataFrame:
        names = (self.warning_model.feature_names if self.warning_model else FEATURE_NAMES) or FEATURE_NAMES
        return pd.DataFrame([{k: float(row.get(k, 0.0)) for k in names}], columns=names)

    def _invalidate_student(self, sid: str):
        meta = self.datastore.student_meta(sid) if self.datastore.has_student(sid) else {}
        # 学生/班级级缓存即时失效；管理端重聚合（dashboard/groups/report）计算量大，
        # 不在作答时主动清除，依赖 CACHE_TTL 到期自动刷新，保证页面响应 <= 300ms
        cache_delete(f"profile:{sid}", f"recommend:{sid}", f"diagnosis:{sid}",
                     f"intervention:{sid}", f"class:{meta.get('class_id', '')}")

    # ---------------- 学生端 ----------------
    def get_profile(self, student_id: str) -> dict:
        self._require_student(student_id)
        cached = cache_get(f"profile:{student_id}")
        if cached is not None:
            return cached
        state = self.states.get(student_id, {"mastery": {}, "confidence": {}})
        mastery, confidence = state["mastery"], state["confidence"]
        meta = self.datastore.student_meta(student_id)
        seq = self.datastore.get_sequence(student_id)
        with Timer():
            trend = self._profile_trend(seq)
        weak = sorted([{"knowledge_point": k, "mastery": _f(v),
                        "confidence": _f(confidence.get(k, 0.0))}
                       for k, v in mastery.items() if v < config.MASTERY_THRESHOLD],
                      key=lambda d: d["mastery"])
        result = {
            "student_id": student_id, "name": meta.get("name", student_id),
            "class_id": meta.get("class_id", ""), "major": meta.get("major", ""),
            "mastery": {k: _f(v) for k, v in mastery.items()},
            "confidence": {k: _f(v) for k, v in confidence.items()},
            "mastery_mean": _f(np.mean(list(mastery.values()))) if mastery else 0.0,
            "weak_kps": weak, "trend": trend,
        }
        cache_set(f"profile:{student_id}", result)
        return result

    def _profile_trend(self, seq: list[dict]) -> list[dict]:
        if not seq:
            return []
        n_points = min(6, len(seq))
        lens = sorted({max(1, round(len(seq) * k / n_points)) for k in range(1, n_points + 1)})
        prefixes = [seq[:L] for L in lens]
        results = self.kt_engine.predict(prefixes)
        trend = []
        for L, (m, c) in zip(lens, results):
            acc = float(np.mean([it["correct"] for it in seq[:L]]))
            date = str(seq[L - 1].get("submitted_at", ""))[:10]
            trend.append({"date": date or f"第{L}次", "count": L,
                          "mastery_mean": _f(np.mean(list(m.values()))) if m else 0.0,
                          "accuracy": acc,
                          "weak_kp_count": int(sum(1 for v in m.values() if v < config.MASTERY_THRESHOLD))})
        return trend

    def recommend(self, student_id: str, top_k: int = 10) -> dict:
        self._require_student(student_id)
        key = f"recommend:{student_id}:{top_k}"
        cached = cache_get(key)
        if cached is not None:
            return cached
        state = self.states.get(student_id, {"mastery": {}, "confidence": {}})
        mastery, confidence = state["mastery"], state["confidence"]
        recent = self.datastore.recent_question_ids(student_id)
        items = self.recommender.recommend(mastery, confidence, recent, top_k)
        weak = [{"knowledge_point": k, "mastery": _f(v), "confidence": _f(confidence.get(k, 0.0))}
                for k, v in mastery.items() if v < config.MASTERY_THRESHOLD]
        result = {"student_id": student_id, "items": items,
                  "weak_kps": sorted(weak, key=lambda d: d["mastery"])}
        cache_set(key, result)
        return result

    def submit_answer(self, record: dict) -> dict:
        sid = str(record.get("student_id", ""))
        self._require_student(sid)
        with Timer() as t:
            self.datastore.append_interaction(record)
            self._update_student_state(sid)
        self._persist_answer(record, sid)
        self._invalidate_student(sid)
        state = self.states[sid]
        risk = self.risks[sid]
        weak = sorted([k for k, v in state["mastery"].items() if v < config.MASTERY_THRESHOLD],
                      key=lambda k: state["mastery"][k])
        return {"status": "saved", "student_id": sid,
                "mastery": {k: _f(v) for k, v in state["mastery"].items()},
                "confidence": {k: _f(v) for k, v in state["confidence"].items()},
                "weak_kps": weak, "latest_weak": weak,
                "risk_proba": _f(risk["proba"]), "risk_level": risk["level"],
                "inference_ms": round(t.ms, 2)}

    def _persist_answer(self, record: dict, sid: str):
        if not self._db_available:
            return
        try:
            from backend.db import schemas
            from backend.db.database import SessionLocal
            ts = normalize_timestamp(record.get("submitted_at"))
            with SessionLocal() as session:
                session.merge(schemas.Student(id=sid, name=sid, class_id="class01", major="未设置"))
                session.add(schemas.Interaction(
                    student_id=sid, question_id=str(record["question_id"]),
                    knowledge_point=str(record["knowledge_point"]),
                    correct=int(record["correct"]),
                    duration_sec=float(record.get("duration_sec", 0.0)),
                    submitted_at=ts.to_pydatetime()))
                state = self.states.get(sid, {})
                for kp, mv in state.get("mastery", {}).items():
                    session.add(schemas.MasterySnapshot(
                        student_id=sid, knowledge_point=kp, mastery=_f(mv),
                        confidence=_f(state.get("confidence", {}).get(kp, 0.0)),
                        updated_at=ts.to_pydatetime()))
                risk = self.risks.get(sid, {})
                session.add(schemas.WarningRecord(
                    student_id=sid, risk_proba=_f(risk.get("proba", 0.0)),
                    level=risk.get("level", "low"), shap_json=json.dumps([]),
                    created_at=ts.to_pydatetime()))
                session.commit()
        except Exception as exc:
            logger.warning("作答持久化到 MySQL 失败（已保留内存数据）: %s", exc)
            self._db_available = False

    # ---------------- 教师端 ----------------
    def class_overview(self, class_id: str) -> dict:
        if class_id not in self.datastore.classes():
            raise KeyError(f"班级不存在: {class_id}")
        cached = cache_get(f"class:{class_id}")
        if cached is not None:
            return cached
        students = self.datastore.list_students(class_id)
        risk_students, level_dist = [], {"high": 0, "medium": 0, "low": 0}
        mastery_sum = 0.0
        for s in students:
            sid = s["id"]
            risk = self.risks.get(sid, {"proba": 0.0, "level": "low"})
            state = self.states.get(sid, {"mastery": {}})
            level_dist[risk["level"]] = level_dist.get(risk["level"], 0) + 1
            mastery_sum += float(np.mean(list(state["mastery"].values()))) if state["mastery"] else 0.0
            weak_count = int(sum(1 for v in state["mastery"].values() if v < config.MASTERY_THRESHOLD))
            if risk["level"] != "low":
                risk_students.append({"id": sid, "name": s["name"],
                                      "risk_proba": _f(risk["proba"]), "level": risk["level"],
                                      "weak_kp_count": weak_count,
                                      "mastery_mean": _f(np.mean(list(state["mastery"].values()))) if state["mastery"] else 0.0})
        risk_students.sort(key=lambda d: d["risk_proba"], reverse=True)
        kp_weakness = self._kp_weakness(students)
        result = {"class_id": class_id, "total_students": len(students),
                  "risk_count": len(risk_students),
                  "level_distribution": level_dist,
                  "avg_mastery": _f(mastery_sum / len(students)) if students else 0.0,
                  "risk_students": risk_students, "kp_weakness": kp_weakness,
                  "available_classes": self.datastore.classes()}
        cache_set(f"class:{class_id}", result)
        return result

    def _kp_weakness(self, students: list[dict]) -> list[dict]:
        kps = self.datastore.all_kps()
        out = []
        for kp in kps:
            vals, weak_n = [], 0
            for s in students:
                m = self.states.get(s["id"], {}).get("mastery", {})
                if kp in m:
                    vals.append(m[kp])
                    if m[kp] < config.MASTERY_THRESHOLD:
                        weak_n += 1
            if vals:
                out.append({"knowledge_point": kp, "avg_mastery": _f(np.mean(vals)),
                            "weak_student_count": weak_n,
                            "weak_ratio": _f(weak_n / len(vals))})
        out.sort(key=lambda d: d["avg_mastery"])
        return out

    def student_diagnosis(self, student_id: str) -> dict:
        self._require_student(student_id)
        cached = cache_get(f"diagnosis:{student_id}")
        if cached is not None:
            return cached
        state = self.states.get(student_id, {"mastery": {}, "confidence": {}})
        risk = self.risks.get(student_id, {"proba": 0.0, "level": "low", "features": {}})
        meta = self.datastore.student_meta(student_id)
        with Timer():
            shap = self._compute_shap(student_id)
        weak = sorted([{"knowledge_point": k, "mastery": _f(v),
                        "confidence": _f(state["confidence"].get(k, 0.0))}
                       for k, v in state["mastery"].items() if v < config.MASTERY_THRESHOLD],
                      key=lambda d: d["mastery"])
        threshold = self.warning_model.threshold if self.warning_model else 0.6
        result = {"student_id": student_id, "name": meta.get("name", student_id),
                  "class_id": meta.get("class_id", ""), "major": meta.get("major", ""),
                  "mastery": {k: _f(v) for k, v in state["mastery"].items()},
                  "confidence": {k: _f(v) for k, v in state["confidence"].items()},
                  "weak_kps": weak,
                  "risk_proba": _f(risk["proba"]), "risk_level": risk["level"],
                  "risk_threshold": _f(threshold),
                  "features": {k: _f(v) for k, v in risk.get("features", {}).items()},
                  "feature_labels": FEATURE_LABELS,
                  "shap": shap, "shap_source": "tree_shap" if self.explainer else "placeholder"}
        cache_set(f"diagnosis:{student_id}", result)
        return result

    def intervention_suggestion(self, student_id: str) -> dict:
        self._require_student(student_id)
        cached = cache_get(f"intervention:{student_id}")
        if cached is not None:
            return cached
        diag = self.student_diagnosis(student_id)
        suggestions = []
        for rank, item in enumerate([s for s in diag["shap"] if s["direction"] == "increase_risk"][:4]):
            feat = item["feature"]
            suggestions.append({
                "feature": feat, "feature_label": FEATURE_LABELS.get(feat, feat),
                "shap_value": _f(item["shap_value"]), "direction": item["direction"],
                "suggestion": _INTERVENTION_RULES.get(feat, "关注该指标变化，针对性辅导"),
                "priority": rank + 1})
        for w in diag["weak_kps"][:3]:
            suggestions.append({
                "feature": "weak_kp", "feature_label": f"薄弱知识点：{w['knowledge_point']}",
                "shap_value": 0.0, "direction": "increase_risk",
                "suggestion": f"知识点「{w['knowledge_point']}」掌握度 {w['mastery']:.2f}，"
                              f"建议推送基础回顾题并安排针对性讲解",
                "priority": len(suggestions) + 1})
        summary = (f"该生当前预警等级为 {diag['risk_level']}（风险概率 {diag['risk_proba']:.2f}），"
                   f"共 {len(diag['weak_kps'])} 个薄弱知识点，建议按上述方向优先帮扶。")
        result = {"student_id": student_id, "risk_level": diag["risk_level"],
                  "risk_proba": diag["risk_proba"], "weak_kps": diag["weak_kps"],
                  "suggestions": suggestions, "summary": summary}
        cache_set(f"intervention:{student_id}", result)
        return result

    # ---------------- 管理者端 ----------------
    def risk_dashboard(self) -> dict:
        cached = cache_get("dashboard")
        if cached is not None:
            return cached
        students = self.datastore.list_students()
        level_dist = {"high": 0, "medium": 0, "low": 0}
        major_stats: dict[str, dict] = {}
        for s in students:
            risk = self.risks.get(s["id"], {"proba": 0.0, "level": "low"})
            level_dist[risk["level"]] = level_dist.get(risk["level"], 0) + 1
            ms = major_stats.setdefault(s["major"], {"major": s["major"], "total": 0,
                                                     "risk_count": 0, "high_risk_count": 0,
                                                     "mastery_sum": 0.0, "proba_sum": 0.0})
            ms["total"] += 1
            ms["proba_sum"] += risk["proba"]
            if risk["level"] != "low":
                ms["risk_count"] += 1
            if risk["level"] == "high":
                ms["high_risk_count"] += 1
            m = self.states.get(s["id"], {}).get("mastery", {})
            ms["mastery_sum"] += float(np.mean(list(m.values()))) if m else 0.0
        majority_compare = []
        for ms in major_stats.values():
            n = ms["total"]
            majority_compare.append({"major": ms["major"], "total": n,
                                     "risk_count": ms["risk_count"],
                                     "high_risk_count": ms["high_risk_count"],
                                     "risk_ratio": _f(ms["risk_count"] / n) if n else 0.0,
                                     "avg_mastery": _f(ms["mastery_sum"] / n) if n else 0.0,
                                     "avg_risk_proba": _f(ms["proba_sum"] / n) if n else 0.0})
        majority_compare.sort(key=lambda d: d["risk_ratio"], reverse=True)
        risk_count = level_dist["high"] + level_dist["medium"]
        with Timer():
            trend = self._dashboard_trend()
        result = {"total_students": len(students), "total": len(students),
                  "risk_count": risk_count,
                  "high_risk_count": level_dist["high"],
                  "medium_risk_count": level_dist["medium"],
                  "risk_ratio": _f(risk_count / len(students)) if students else 0.0,
                  "level_distribution": level_dist, "trend": trend,
                  "majority_compare": majority_compare,
                  "threshold": _f(self.warning_model.threshold) if self.warning_model else 0.6,
                  "model_mode": self.model_mode,
                  "generated_at": datetime.now().isoformat(timespec="seconds")}
        cache_set("dashboard", result)
        return result

    def _dashboard_trend(self) -> list[dict]:
        # 按时间分桶，对每个时间截面的前缀序列重新推理，统计高/中风险数量（真实计算）
        seqs = {s["id"]: self.datastore.get_sequence(s["id"]) for s in self.datastore.list_students()}
        all_ts = []
        parsed = {}
        for sid, seq in seqs.items():
            ts_list = []
            for it in seq:
                try:
                    ts_list.append(normalize_timestamp(it.get("submitted_at")))
                except Exception:
                    ts_list.append(None)
            parsed[sid] = ts_list
            all_ts.extend([t for t in ts_list if t is not None and not pd.isna(t)])
        if not all_ts:
            return []
        t_min, t_max = min(all_ts), max(all_ts)
        n_buckets = 6
        edges = pd.date_range(t_min, t_max + pd.Timedelta(seconds=1), periods=n_buckets + 1)
        trend = []
        for i in range(n_buckets):
            end = edges[i + 1]
            sids, prefixes = [], []
            for sid, seq in seqs.items():
                prefix = [it for it, t in zip(seq, parsed[sid]) if t is not None and t <= end]
                if prefix:
                    sids.append(sid)
                    prefixes.append(prefix)
            if not prefixes:
                continue
            results = self.kt_engine.predict(prefixes)
            rows = [build_feature_row(p, m, c) for p, (m, c) in zip(prefixes, results)]
            high = medium = 0
            if self.warning_model is not None:
                names = self.warning_model.feature_names or FEATURE_NAMES
                X = pd.DataFrame(rows, columns=FEATURE_NAMES).fillna(0.0)[names]
                probas = self.warning_model.predict_proba(X)
                levels = [self.warning_model.assess(_f(p), r)["level"] for p, r in zip(probas, rows)]
            else:
                levels = [self._placeholder_level(self._placeholder_risk(r)) for r in rows]
            high = sum(1 for lv in levels if lv == "high")
            medium = sum(1 for lv in levels if lv == "medium")
            trend.append({"week": f"第{i + 1}阶段",
                          "date": f"{edges[i]:%m-%d}~{end:%m-%d}",
                          "high": high, "medium": medium, "risk_count": high + medium})
        return trend

    def group_analysis(self) -> dict:
        cached = cache_get("groups")
        if cached is not None:
            return cached
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        students = self.datastore.list_students()
        risk_students = [s for s in students
                         if self.risks.get(s["id"], {}).get("level", "low") != "low"]
        target = risk_students if len(risk_students) >= 4 else students
        if len(target) < 2:
            result = {"n_students": len(students), "n_clustered": len(target),
                      "feature_names": FEATURE_NAMES, "feature_labels": FEATURE_LABELS,
                      "groups": []}
            cache_set("groups", result)
            return result
        rows = [self.risks.get(s["id"], {}).get("features", {}) for s in target]
        X = pd.DataFrame(rows, columns=FEATURE_NAMES).fillna(0.0)
        n_clusters = min(4, max(2, len(target) // 5))
        Xs = StandardScaler().fit_transform(X)
        labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(Xs)
        groups = []
        for cid in range(n_clusters):
            mask = labels == cid
            members = [s for s, m in zip(target, mask) if m]
            sub = X.loc[mask]
            profile = {k: _f(sub[k].mean()) for k in FEATURE_NAMES}
            high_n = sum(1 for s in members if self.risks.get(s["id"], {}).get("level") == "high")
            risk_n = len(members)
            proba_mean = float(np.mean([self.risks.get(s["id"], {}).get("proba", 0.0) for s in members]))
            majors = {}
            for s in members:
                majors[s["major"]] = majors.get(s["major"], 0) + 1
            groups.append({"group_id": int(cid), "label": self._cluster_label(profile, cid),
                           "size": int(mask.sum()), "high_count": high_n,
                           "risk_ratio": 1.0, "high_ratio": _f(high_n / risk_n) if risk_n else 0.0,
                           "avg_risk_proba": _f(proba_mean), "profile": profile,
                           "majors": majors})
        groups.sort(key=lambda g: g["avg_risk_proba"], reverse=True)
        result = {"n_students": len(students), "n_clustered": len(target),
                  "feature_names": FEATURE_NAMES, "feature_labels": FEATURE_LABELS,
                  "groups": groups}
        cache_set("groups", result)
        return result

    @staticmethod
    def _cluster_label(profile: dict, cid: int) -> str:
        descriptors = []
        if profile.get("mastery_mean", 1) < 0.45:
            descriptors.append("基础薄弱")
        if profile.get("activity", 99) < 25:
            descriptors.append("低活跃")
        if profile.get("recent_acc", 1) < 0.5:
            descriptors.append("近期下滑")
        if profile.get("low_conf_count", 0) >= 3:
            descriptors.append("数据不足")
        if profile.get("avg_duration", 0) > 60:
            descriptors.append("作答吃力")
        if not descriptors:
            descriptors.append("综合风险")
        return f"群体{cid + 1}·{'/'.join(descriptors[:2])}型"

    def stat_report(self) -> dict:
        cached = cache_get("report")
        if cached is not None:
            return cached
        rows = []
        for cls in self.datastore.classes():
            students = self.datastore.list_students(cls)
            if not students:
                continue
            dist = {"high": 0, "medium": 0, "low": 0}
            mastery_sum = proba_sum = 0.0
            weak_counter: dict[str, int] = {}
            for s in students:
                risk = self.risks.get(s["id"], {"proba": 0.0, "level": "low"})
                dist[risk["level"]] = dist.get(risk["level"], 0) + 1
                proba_sum += risk["proba"]
                m = self.states.get(s["id"], {}).get("mastery", {})
                mastery_sum += float(np.mean(list(m.values()))) if m else 0.0
                for k, v in m.items():
                    if v < config.MASTERY_THRESHOLD:
                        weak_counter[k] = weak_counter.get(k, 0) + 1
            top_weak = sorted(weak_counter.items(), key=lambda kv: kv[1], reverse=True)[:3]
            n = len(students)
            rows.append({"class_id": cls, "major": students[0]["major"], "total": n,
                         "high": dist["high"], "medium": dist["medium"], "low": dist["low"],
                         "risk_ratio": _f((dist["high"] + dist["medium"]) / n),
                         "avg_mastery": _f(mastery_sum / n),
                         "avg_risk_proba": _f(proba_sum / n),
                         "top_weak_kps": [{"knowledge_point": k, "weak_count": c} for k, c in top_weak]})
        total = len(self.datastore.list_students())
        high = sum(r["high"] for r in rows)
        medium = sum(r["medium"] for r in rows)
        result = {"rows": rows,
                  "summary": {"total_students": total, "high": high, "medium": medium,
                              "low": total - high - medium,
                              "risk_ratio": _f((high + medium) / total) if total else 0.0},
                  "generated_at": datetime.now().isoformat(timespec="seconds")}
        cache_set("report", result)
        return result

    def warmup(self):
        """启动时预热管理者端聚合缓存，保证页面接口响应速度。"""
        try:
            self.risk_dashboard()
            self.group_analysis()
            self.stat_report()
            logger.info("管理者端聚合缓存预热完成")
        except Exception as exc:
            logger.warning("缓存预热失败（不影响接口按需计算）: %s", exc)
