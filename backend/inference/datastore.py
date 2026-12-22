# -*- coding: utf-8 -*-
# 演示数据仓库：加载校本交互 / 学生名册 / 题库 / 先修关系，
# 支持作答回流（内存更新 + 可选 MySQL 持久化）。模型缺失时仍可独立工作。
import threading
from pathlib import Path

import pandas as pd

from backend.config import config
from backend.core.data_loader import (UNIFIED_FIELDS, build_sequences,
                                      load_interactions, normalize_timestamp)
from backend.utils.logger import get_logger

logger = get_logger("datastore")

_DEFAULT_CLASSES = ["class01", "class02", "class03", "class04"]
_DEFAULT_MAJORS = ["计算机科学与技术", "计算机科学与技术", "软件工程", "软件工程"]


def _norm_difficulty(value) -> str:
    text = str(value).strip().lower()
    if text in config.DIFFICULTY_LEVELS:
        return text
    return "consolidation"


class DataStore:
    _instance = None
    _lock = threading.RLock()

    @classmethod
    def instance(cls) -> "DataStore":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._mu = threading.RLock()
        self.students: dict[str, dict] = {}
        self.sequences: dict[str, list[dict]] = {}
        self.questions: list[dict] = []
        self.prereq_edges: list[tuple[str, str]] = []
        self.df = pd.DataFrame(columns=UNIFIED_FIELDS)
        self._load()

    # ---------------- 加载 ----------------
    def _load(self):
        # 学生名册
        if config.STUDENTS_CSV.exists():
            try:
                sdf = pd.read_csv(config.STUDENTS_CSV)
                for _, row in sdf.iterrows():
                    sid = str(row["student_id"]).strip()
                    self.students[sid] = {
                        "id": sid,
                        "name": str(row.get("name", sid)),
                        "class_id": str(row.get("class_id", "class01")),
                        "major": str(row.get("major", "未设置")),
                    }
            except Exception as exc:
                logger.warning("学生名册读取失败: %s", exc)

        # 交互数据：校本优先，其次公开集
        data_path = None
        for candidate in (config.SCHOOL_CSV, config.ASSIST_CSV, config.XES_CSV):
            if candidate.exists():
                data_path = candidate
                break
        if data_path is not None:
            self.df = load_interactions(str(data_path))
            self.sequences = build_sequences(self.df)
            logger.info("数据仓库加载: %s (%d 条交互, %d 名学生)",
                        data_path, len(self.df), len(self.sequences))
        else:
            logger.warning("data/ 下无交互数据文件，请先运行 generate_sample_data；当前为空数据占位模式")

        # 为序列中出现但名册缺失的学生补默认元信息
        for i, sid in enumerate(sorted(self.sequences.keys())):
            if sid not in self.students:
                ci = i % len(_DEFAULT_CLASSES)
                self.students[sid] = {"id": sid, "name": sid,
                                      "class_id": _DEFAULT_CLASSES[ci],
                                      "major": _DEFAULT_MAJORS[ci]}

        # 题库
        if config.QUESTION_POOL_CSV.exists():
            try:
                qdf = pd.read_csv(config.QUESTION_POOL_CSV)
                for _, row in qdf.iterrows():
                    self.questions.append({
                        "question_id": str(row["question_id"]).strip(),
                        "knowledge_point": str(row["knowledge_point"]).strip(),
                        "difficulty": _norm_difficulty(row.get("difficulty")),
                        "content": str(row.get("content", "")),
                    })
            except Exception as exc:
                logger.warning("题库读取失败: %s", exc)
        if not self.questions and len(self.df) > 0:
            self.questions = self._derive_pool_from_df()
            logger.info("题库缺失，从交互记录推导 %d 道题", len(self.questions))

        # 先修关系
        if config.KP_PREREQ_CSV.exists():
            try:
                pdf = pd.read_csv(config.KP_PREREQ_CSV)
                for _, row in pdf.iterrows():
                    if pd.notna(row.get("post_kp")) and pd.notna(row.get("pre_kp")):
                        self.prereq_edges.append((str(row["post_kp"]).strip(),
                                                  str(row["pre_kp"]).strip()))
            except Exception as exc:
                logger.warning("先修关系读取失败: %s", exc)

    def _derive_pool_from_df(self) -> list[dict]:
        pool = []
        for qid, g in self.df.groupby("question_id"):
            kp = g["knowledge_point"].mode().iloc[0] if len(g) else ""
            acc = float(g["correct"].mean()) if len(g) else 0.5
            diff = "basic" if acc >= 0.75 else ("consolidation" if acc >= 0.5 else "challenge")
            pool.append({"question_id": str(qid), "knowledge_point": str(kp),
                         "difficulty": diff, "content": f"题目 {qid}（{kp}）"})
        return pool

    # ---------------- 查询 ----------------
    def has_student(self, sid: str) -> bool:
        return sid in self.students or sid in self.sequences

    def student_meta(self, sid: str) -> dict:
        if sid in self.students:
            return dict(self.students[sid])
        raise KeyError(f"学生不存在: {sid}")

    def list_students(self, class_id: str | None = None) -> list[dict]:
        items = list(self.students.values())
        if class_id:
            items = [s for s in items if s["class_id"] == class_id]
        return sorted(items, key=lambda s: s["id"])

    def classes(self) -> list[str]:
        return sorted({s["class_id"] for s in self.students.values()})

    def majors(self) -> list[str]:
        return sorted({s["major"] for s in self.students.values()})

    def get_sequence(self, sid: str) -> list[dict]:
        return self.sequences.get(sid, [])

    def recent_question_ids(self, sid: str, n: int | None = None) -> set[str]:
        n = n or config.RECENT_WINDOW
        seq = self.get_sequence(sid)
        return {it["question_id"] for it in seq[-n:]}

    def pool_rows(self) -> list[dict]:
        return [dict(q) for q in self.questions]

    def all_kps(self) -> list[str]:
        kps: list[str] = []
        seen = set()
        for q in self.questions:
            for kp in str(q["knowledge_point"]).split(";"):
                kp = kp.strip()
                if kp and kp not in seen:
                    seen.add(kp)
                    kps.append(kp)
        for seq in self.sequences.values():
            for it in seq:
                for kp in str(it["knowledge_point"]).split(";"):
                    kp = kp.strip()
                    if kp and kp not in seen:
                        seen.add(kp)
                        kps.append(kp)
        return kps

    # ---------------- 作答回流 ----------------
    def append_interaction(self, record: dict) -> dict:
        """把一条作答写入内存序列（截断到 MAX_SEQ_LEN），返回规范化记录。"""
        sid = str(record["student_id"])
        # 统一归一化为 naive 本地时间，避免前端带时区时间与历史数据混用
        ts = normalize_timestamp(record.get("submitted_at"))
        item = {
            "student_id": sid,
            "question_id": str(record["question_id"]),
            "knowledge_point": str(record["knowledge_point"]),
            "correct": int(record["correct"]),
            "duration_sec": float(record.get("duration_sec", 0.0)),
            "submitted_at": ts,
        }
        with self._mu:
            seq_item = {
                "question_id": item["question_id"],
                "knowledge_point": item["knowledge_point"],
                "correct": item["correct"],
                "duration_sec": item["duration_sec"],
                "submitted_at": ts.isoformat(),
            }
            seq = self.sequences.setdefault(sid, [])
            seq.append(seq_item)
            seq.sort(key=lambda x: x["submitted_at"])
            if len(seq) > config.MAX_SEQ_LEN:
                self.sequences[sid] = seq[-config.MAX_SEQ_LEN:]
            if sid not in self.students:
                self.students[sid] = {"id": sid, "name": sid,
                                      "class_id": "class01", "major": "未设置"}
            row_df = pd.DataFrame([{**item}])
            self.df = pd.concat([self.df, row_df], ignore_index=True)
        return item
