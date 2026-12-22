# -*- coding: utf-8 -*-
# 示例（校本演示）数据生成器。
# 真实公开集（ASSISTments2012 / XES3G5M）需自行下载后放入 data/；
# 本脚本生成结构一致的模拟校本数据，用于系统演示与端到端联调：
# - data/school.csv          统一字段交互记录（含少量待清洗的异常记录）
# - data/students.csv        学生名册（含模拟期末成绩与 at_risk 标签）
# - data/question_pool.csv   题库（question_id,knowledge_point,difficulty,content）
# - data/kp_prerequisite.csv 先修关系（post_kp,pre_kp）
# 注意：模拟数据仅用于演示，论文主结论须以真实公开集实验为准（04_实验指标.md）。
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import config
from backend.utils.logger import get_logger

logger = get_logger("sample_data")

KPS = ["线性表", "栈与队列", "树与二叉树", "二叉搜索树", "平衡二叉树", "堆与优先队列",
       "图", "图的遍历", "最短路径", "排序", "查找", "哈希表"]
PREREQ_EDGES = [
    ("栈与队列", "线性表"), ("树与二叉树", "线性表"),
    ("二叉搜索树", "树与二叉树"), ("平衡二叉树", "二叉搜索树"),
    ("堆与优先队列", "树与二叉树"), ("图", "线性表"),
    ("图的遍历", "图"), ("最短路径", "图的遍历"),
    ("排序", "线性表"), ("查找", "线性表"), ("哈希表", "查找"),
]
PREREQ_MAP: dict[str, list[str]] = {}
for _post, _pre in PREREQ_EDGES:
    PREREQ_MAP.setdefault(_post, []).append(_pre)
DIFF_PARAM = {"basic": -0.9, "consolidation": 0.0, "challenge": 0.9}
DIFF_CN = {"basic": "基础", "consolidation": "巩固", "challenge": "挑战"}
DIFF_INDEX = {"basic": 0, "consolidation": 1, "challenge": 2}

KP_TOPIC = {
    "线性表": "顺序表与链表的插入、删除与查找操作",
    "栈与队列": "栈的后进先出特性与队列的应用场景",
    "树与二叉树": "二叉树的遍历方式与性质",
    "二叉搜索树": "二叉搜索树的插入、删除与查找效率",
    "平衡二叉树": "AVL 树的旋转与平衡调整",
    "堆与优先队列": "堆的构建、插入与删除堆顶操作",
    "图": "图的邻接矩阵与邻接表存储",
    "图的遍历": "深度优先与广度优先遍历序列",
    "最短路径": "Dijkstra 与 Floyd 算法的适用条件",
    "排序": "常见排序算法的时间复杂度与稳定性",
    "查找": "折半查找与分块查找的前提条件",
    "哈希表": "哈希冲突的处理方法与装填因子",
}

SURNAMES = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜")
GIVEN = list("伟芳娜敏静磊军洋勇艳杰娟涛明超秀兰霞平刚桂英华玉萍红梅鹏飞斌宇浩凯欣怡雨桐子涵梓萱")

CLASSES = ["class01", "class02", "class03", "class04"]
CLASS_MAJOR = {"class01": "计算机科学与技术", "class02": "计算机科学与技术",
               "class03": "软件工程", "class04": "软件工程"}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def build_question_pool(rng) -> list[dict]:
    pool = []
    qid = 0
    for kp in KPS:
        tiers = ["basic"] * 4 + ["consolidation"] * 3 + ["challenge"] * 3
        for j, diff in enumerate(tiers, start=1):
            qid += 1
            pool.append({
                "question_id": f"q{qid:03d}",
                "knowledge_point": kp,
                "difficulty": diff,
                "content": f"【{kp}·{DIFF_CN[diff]}】围绕{KP_TOPIC[kp]}，判断下列说法是否正确或完成相应操作（第 {j} 题）。",
            })
    return pool


def simulate_student(rng, sid: str, ability: float, pool_by_kp: dict,
                     start: datetime) -> tuple[list[dict], float]:
    """模拟一名学生 16 周的练习过程，返回答题记录与模拟期末成绩。"""
    at_risk_style = ability < -0.2
    # 各知识点初始潜在掌握度（先修感知：后置知识点受前置影响）
    skill = {kp: float(np.clip(0.35 + 0.3 * ability + rng.normal(0, 0.08), 0.02, 0.95))
             for kp in KPS}
    for post, pre in PREREQ_EDGES:
        skill[post] = float(np.clip(0.3 * skill[post] + 0.7 * skill[pre]
                                    + rng.normal(0, 0.05), 0.02, 0.95))
    speed_trait = float(rng.normal(0, 0.15))  # 个人作答速度偏好
    z = 0.0                                   # AR(1) 专注/理解状态
    last_day: dict[str, int] = {}             # 各知识点最近练习日（用于遗忘衰减）
    rows, correct_flags = [], []
    prev_q = None
    for week in range(16):
        active_prob = 0.62 if at_risk_style else 0.92
        if rng.random() > active_prob:
            continue
        n_q = int(rng.integers(4, 8)) if at_risk_style else int(rng.integers(7, 12))
        day = week * 7 + int(rng.integers(0, 7))
        hour = int(rng.integers(8, 22))
        session_base = start + timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)))
        offset = 0
        for j in range(n_q):
            kp = KPS[int(rng.integers(0, len(KPS)))]
            if prev_q is not None and rng.random() < 0.12:
                q = prev_q  # 重试同一题
            else:
                candidates = pool_by_kp[kp]
                weights = np.array([{"basic": 0.45, "consolidation": 0.35,
                                     "challenge": 0.20}[c["difficulty"]] for c in candidates])
                weights = weights / weights.sum()
                q = candidates[int(rng.choice(len(candidates), p=weights))]
            prev_q = q
            kp = q["knowledge_point"]  # 重试时以实际题目知识点为准
            # 遗忘衰减：距上次练习该知识点越久，掌握度回落越多
            if kp in last_day and day > last_day[kp]:
                skill[kp] = float(max(0.02, skill[kp] * np.exp(-(day - last_day[kp]) / 90.0)))
            last_day[kp] = day
            diff = q["difficulty"]
            z = 0.88 * z + float(rng.normal(0, 0.65))
            # 先修约束与教学假设一致：前置未掌握（<0.5）时，后置有效掌握度不超过前置最低值
            eff_skill = skill[kp]
            pre_min_now = min((skill[p] for p in PREREQ_MAP.get(kp, [])), default=1.0)
            if pre_min_now < 0.5:
                eff_skill = min(eff_skill, pre_min_now)
            logit = (2.3 * (eff_skill - DIFF_PARAM[diff]) + 0.8 * ability
                     + 1.0 * z - 0.15)
            correct = int(rng.random() < _sigmoid(logit))
            duration = float(np.exp(3.35 - 1.3 * z + 0.25 * DIFF_INDEX[diff]
                                    + 0.2 * (1 - correct) + speed_trait
                                    + rng.normal(0, 0.22)))
            duration = float(np.clip(duration, 3.0, 600.0))
            # 先修门控学习：前置掌握度不足时，后置知识点练习收益受限
            pre_min = min((skill[p] for p in PREREQ_MAP.get(kp, [])), default=1.0)
            gain = (0.045 if correct else 0.02) * (1 - skill[kp]) * (0.35 + 0.65 * pre_min)
            skill[kp] = float(np.clip(skill[kp] + gain + rng.normal(0, 0.01), 0.02, 0.98))
            offset += int(rng.integers(40, 150))
            submitted = session_base + timedelta(seconds=offset)
            rows.append({
                "student_id": sid, "question_id": q["question_id"],
                "knowledge_point": kp, "correct": correct,
                "duration_sec": round(duration, 1),
                "submitted_at": submitted.strftime("%Y-%m-%d %H:%M:%S"),
            })
            correct_flags.append(correct)
    overall_acc = float(np.mean(correct_flags)) if correct_flags else 0.5
    final_score = float(np.clip(52 + 15 * ability + 10 * overall_acc
                                + rng.normal(0, 5), 0, 100))
    return rows, final_score


def run(n_students: int = 1200, seed: int = 42, out_dir=None) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir or config.DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = build_question_pool(rng)
    pool_by_kp = {kp: [q for q in pool if q["knowledge_point"] == kp] for kp in KPS}

    n_at_risk = int(n_students * 0.28)
    at_risk_idx = set(rng.choice(n_students, size=n_at_risk, replace=False).tolist())
    start = datetime(2026, 9, 7)

    interactions, students = [], []
    for i in range(n_students):
        sid = f"stu{i + 1:03d}"
        ability = float(rng.normal(-0.9, 0.45)) if i in at_risk_idx else float(rng.normal(0.55, 0.55))
        rows, final_score = simulate_student(rng, sid, ability, pool_by_kp, start)
        interactions.extend(rows)
        cls = CLASSES[i % len(CLASSES)]
        name = SURNAMES[int(rng.integers(0, len(SURNAMES)))] + \
            "".join(GIVEN[int(rng.integers(0, len(GIVEN)))] for _ in range(2))
        students.append({
            "student_id": sid, "name": name, "class_id": cls,
            "major": CLASS_MAJOR[cls],
            "final_score": round(final_score, 1),
            "at_risk": int(final_score < 60),
        })

    # ---- 注入少量异常记录，用于验证 data_loader 清洗规则 ----
    anomalies = []
    # 测试账号
    for fake in ("test_account_01", "demo_user_02"):
        for j in range(10):
            q = pool[int(rng.integers(0, len(pool)))]
            anomalies.append({"student_id": fake, "question_id": q["question_id"],
                              "knowledge_point": q["knowledge_point"], "correct": int(rng.integers(0, 2)),
                              "duration_sec": 30.0,
                              "submitted_at": (start + timedelta(days=j)).strftime("%Y-%m-%d %H:%M:%S")})
    # 秒答全对异常学生
    for j in range(12):
        q = pool[int(rng.integers(0, len(pool)))]
        anomalies.append({"student_id": "stu_fast", "question_id": q["question_id"],
                          "knowledge_point": q["knowledge_point"], "correct": 1,
                          "duration_sec": round(float(rng.uniform(0.5, 2.0)), 1),
                          "submitted_at": (start + timedelta(minutes=j)).strftime("%Y-%m-%d %H:%M:%S")})
    # 答题不足 3 次的学生
    for j in range(2):
        q = pool[j]
        anomalies.append({"student_id": "stu_short", "question_id": q["question_id"],
                          "knowledge_point": q["knowledge_point"], "correct": 1,
                          "duration_sec": 25.0,
                          "submitted_at": (start + timedelta(minutes=j)).strftime("%Y-%m-%d %H:%M:%S")})
    interactions.extend(anomalies)
    df = pd.DataFrame(interactions)
    # 重复提交（4 条）与知识点缺失（4 条）
    dup = df.iloc[[10, 200, 1500, 3000]].copy()
    df = pd.concat([df, dup], ignore_index=True)
    miss = df.iloc[[50, 60, 70, 80]].copy()
    miss["knowledge_point"] = ""
    df = pd.concat([df, miss], ignore_index=True)

    df.to_csv(out_dir / "school.csv", index=False, encoding="utf-8")
    pd.DataFrame(students).to_csv(out_dir / "students.csv", index=False, encoding="utf-8")
    pd.DataFrame(pool).to_csv(out_dir / "question_pool.csv", index=False, encoding="utf-8")
    pd.DataFrame(PREREQ_EDGES, columns=["post_kp", "pre_kp"]).to_csv(
        out_dir / "kp_prerequisite.csv", index=False, encoding="utf-8")

    summary = {
        "students": n_students, "interactions_raw": len(df),
        "at_risk_labels": int(sum(s["at_risk"] for s in students)),
        "questions": len(pool), "kps": len(KPS),
        "out_dir": str(out_dir),
    }
    logger.info("示例数据生成完成: %s", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成校本演示数据")
    parser.add_argument("--students", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    print(run(args.students, args.seed, args.out_dir))
