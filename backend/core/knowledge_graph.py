# -*- coding: utf-8 -*-
# 知识点先修图：加载先修关系，提供“前置知识点是否已掌握”的约束判断。
# 论文改进点（先修图约束）：前置知识点掌握度不足时，后置知识点掌握度的提升
# 被约束，避免模型在缺乏先修基础的情况下给出过高掌握度。
from collections import defaultdict

from backend.config import config


class KnowledgeGraph:
    def __init__(self):
        # prereq[kp] = 修 kp 之前必须先掌握的知识点列表
        self.prereq: dict[str, list[str]] = defaultdict(list)

    def load(self, edges: list[tuple[str, str]]):
        # edges: [(后置知识点, 前置知识点), ...]
        for post, pre in edges:
            post, pre = str(post).strip(), str(pre).strip()
            if post and pre and pre not in self.prereq[post]:
                self.prereq[post].append(pre)

    def load_from_csv(self, csv_path: str):
        # CSV 列：post_kp,pre_kp。校本知识点先修关系可手工整理后导入。
        import pandas as pd
        df = pd.read_csv(csv_path)
        if not {"post_kp", "pre_kp"}.issubset(df.columns):
            raise ValueError(f"先修关系表需包含 post_kp,pre_kp 列，现有列: {list(df.columns)}")
        edges = []
        for _, row in df.iterrows():
            if pd.isna(row["post_kp"]) or pd.isna(row["pre_kp"]):
                continue
            edges.append((str(row["post_kp"]).strip(), str(row["pre_kp"]).strip()))
        self.load(edges)

    def prerequisites(self, kp: str) -> list[str]:
        return list(self.prereq.get(kp, []))

    def apply_prereq_constraint(self, mastery: dict[str, float], kp: str) -> float:
        # 返回受先修约束后的掌握度。前置知识点掌握度不足（低于掌握阈值）时，
        # 后置掌握度被压到前置最低掌握度上限之内，防止越级高估。
        current = mastery.get(kp, 0.0)
        pres = [p for p in self.prerequisites(kp) if p in mastery]
        if not pres:
            return current
        pre_min = min(mastery.get(p, 0.0) for p in pres)
        if pre_min < config.MASTERY_THRESHOLD:
            return min(current, pre_min)
        return current

    def apply_constraints(self, mastery: dict[str, float]) -> dict[str, float]:
        """对所有知识点做先修约束（迭代至稳定，支持多级先修链）。"""
        corrected = {k: float(v) for k, v in mastery.items()}
        for _ in range(max(1, len(corrected))):
            changed = False
            for kp in list(corrected.keys()):
                new_val = self.apply_prereq_constraint(corrected, kp)
                if abs(new_val - corrected[kp]) > 1e-9:
                    corrected[kp] = new_val
                    changed = True
            if not changed:
                break
        return corrected
