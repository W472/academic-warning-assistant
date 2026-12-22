# -*- coding: utf-8 -*-
# SimpleKT 训练脚本。
# 流程：读公开集/校本数据 -> 序列构建 -> 按学生切分 -> 词表/行为张量/DataLoader ->
# 训练（BCE 预测下一次作答对错）-> 按验证集 AUC 早停 -> 导出 ONNX（opset 13）。
# 同时训练原始 SimpleKT 基线（无行为软门控、无先修约束）用于对比：
# 指标：AUC（论文目标 >= 0.78，相对基线提升 >= 3%）。
import argparse
import copy
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from backend.config import config
from backend.core.data_loader import build_sequences, load_interactions, split_by_student
from backend.core.feature_engineering import extract_behavior_vector
from backend.core.knowledge_graph import KnowledgeGraph
from backend.models.simple_kt import SimpleKT, SimpleKTSequence
from backend.training.evaluate import report
from backend.utils.logger import get_logger

logger = get_logger("train_kt")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_kps(kp_str: str) -> list[str]:
    return [p.strip() for p in str(kp_str).split(";") if p.strip()]


def build_vocab(sequences: dict[str, list[dict]]) -> dict:
    """构建题/知识点词表（0 为 padding）。词表来自全量数据，学生划分仍按 split_by_student。"""
    questions, kps = set(), set()
    for seq in sequences.values():
        for item in seq:
            questions.add(str(item["question_id"]))
            kps.update(split_kps(item["knowledge_point"]))
    q_vocab = {q: i + 1 for i, q in enumerate(sorted(questions))}
    kp_vocab = {k: i + 1 for i, k in enumerate(sorted(kps))}
    kp_names = [""] + sorted(kps)
    return {
        "question_vocab": q_vocab,
        "kp_vocab": kp_vocab,
        "kp_names": kp_names,
        "n_questions": len(q_vocab) + 1,
        "n_kps": len(kp_vocab) + 1,
        "n_behaviors": config.KT_N_BEHAVIORS,
    }


def prepare_samples(sequences: dict[str, list[dict]], vocab: dict) -> list[dict]:
    """把每条学生序列转成张量样本（行为特征向量在数据准备阶段一次性计算）。"""
    samples = []
    for sid, seq in sequences.items():
        if len(seq) < 2:  # 至少需要一次“预测下一步”的监督
            continue
        q = np.array([vocab["question_vocab"].get(str(it["question_id"]), 0) for it in seq],
                     dtype=np.int64)
        kp = np.array([vocab["kp_vocab"].get(split_kps(it["knowledge_point"])[0], 0) for it in seq],
                      dtype=np.int64)
        ans = np.array([int(it["correct"]) for it in seq], dtype=np.int64)
        beh = extract_behavior_vector(seq)
        samples.append({"sid": sid, "q": q, "kp": kp, "ans": ans, "beh": beh, "length": len(seq)})
    return samples


def collate(batch: list[dict]):
    lengths = [b["length"] for b in batch]
    max_len = max(lengths)
    n = len(batch)
    q = torch.zeros((n, max_len), dtype=torch.long)
    kp = torch.zeros((n, max_len), dtype=torch.long)
    ans = torch.zeros((n, max_len), dtype=torch.long)
    beh = torch.zeros((n, max_len, config.KT_N_BEHAVIORS), dtype=torch.float32)
    pad_mask = torch.ones((n, max_len), dtype=torch.bool)   # True = padding
    valid = torch.zeros((n, max_len), dtype=torch.bool)     # True = 真实位置
    for i, b in enumerate(batch):
        L = b["length"]
        q[i, :L] = torch.from_numpy(b["q"])
        kp[i, :L] = torch.from_numpy(b["kp"])
        ans[i, :L] = torch.from_numpy(b["ans"])
        beh[i, :L] = torch.from_numpy(b["beh"])
        pad_mask[i, :L] = False
        valid[i, :L] = True
    return q, kp, ans, beh, pad_mask, valid


def iter_batches(samples: list[dict], batch_size: int, shuffle: bool = True, seed: int = 42):
    order = list(range(len(samples)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield collate([samples[i] for i in order[start:start + batch_size]])


def build_prereq_indices(vocab: dict, kg: KnowledgeGraph) -> dict[int, list[int]]:
    kp_vocab = vocab["kp_vocab"]
    idx_map = {}
    for post, pres in kg.prereq.items():
        if post not in kp_vocab:
            continue
        pre_idx = [kp_vocab[p] for p in pres if p in kp_vocab]
        if pre_idx:
            idx_map[kp_vocab[post]] = pre_idx
    return idx_map


@torch.no_grad()
def evaluate_kt(model: SimpleKT, samples: list[dict], prereq_idx: dict,
                apply_prereq: bool, batch_size: int = 64) -> dict:
    """评估“预测下一次作答对错”的 AUC / Accuracy。
    改进模型在推理后处理阶段应用先修约束（apply_prereq_tensor），基线不应用。"""
    model.eval()
    probs_all, labels_all = [], []
    for batch in iter_batches(samples, batch_size, shuffle=False):
        q, kp, ans, beh, pad_mask, valid = batch
        m_logits, _ = model.forward_full(q, kp, ans, beh, mask=pad_mask)
        m_probs = torch.sigmoid(m_logits[:, :-1, :])
        if apply_prereq:
            m_probs = SimpleKT.apply_prereq_tensor(m_probs, prereq_idx, config.MASTERY_THRESHOLD)
        target_kp = kp[:, 1:]
        target_ans = ans[:, 1:].float()
        # 下一题已知：约束后的掌握度转回 logit 空间，叠加题目难度偏置
        p_kp = torch.gather(m_probs, 2, target_kp.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1 - 1e-6)
        logits = torch.log(p_kp / (1 - p_kp)) + model.q_bias(q[:, 1:]).squeeze(-1)
        pred = torch.sigmoid(logits)
        mask = valid[:, 1:]
        probs_all.append(pred[mask].numpy())
        labels_all.append(target_ans[mask].numpy())
    if not probs_all:
        return {"auc": 0.5, "accuracy": 0.5, "n_transitions": 0}
    probs = np.concatenate(probs_all)
    labels = np.concatenate(labels_all)
    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = 0.5
    acc = float(((probs >= 0.5) == (labels >= 0.5)).mean())
    return {"auc": auc, "accuracy": acc, "n_transitions": int(len(labels))}


def train_one(train_samples, val_samples, test_samples, vocab, prereq_idx,
              use_behavior_gate: bool, epochs: int, patience: int,
              seed: int = 42, tag: str = "model") -> tuple[SimpleKT, dict]:
    """训练单个模型（基线或改进），按验证集 AUC 早停，返回模型与指标。"""
    set_seed(seed)
    model = SimpleKT(n_questions=vocab["n_questions"], n_kps=vocab["n_kps"],
                     n_behaviors=vocab["n_behaviors"], use_behavior_gate=use_behavior_gate)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.KT_LR,
                                 weight_decay=config.KT_WEIGHT_DECAY)
    apply_prereq = use_behavior_gate  # 改进组：软门控 + 先修约束；基线组：两者皆无

    best_auc, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_n = 0.0, 0
        for batch in iter_batches(train_samples, config.KT_BATCH_SIZE, shuffle=True,
                                  seed=seed + epoch):
            q, kp, ans, beh, pad_mask, valid = batch
            optimizer.zero_grad()
            m_logits, c_logits = model.forward_full(q, kp, ans, beh, mask=pad_mask)
            target_kp = kp[:, 1:]
            target_ans = ans[:, 1:].float()
            mask = valid[:, 1:]
            # 主损失：第 t 步掌握度 + 下一题难度偏置 预测第 t+1 步作答对错（BCE）
            pred_logits = model.predict_next_logits(m_logits[:, :-1, :],
                                                    kp[:, 1:], q[:, 1:])
            loss_m = F.binary_cross_entropy_with_logits(pred_logits, target_ans,
                                                        reduction="none") * mask
            # 置信度头：学习“本次预测是否正确”的概率（低置信=数据不足/不可靠）
            pred_probs = torch.sigmoid(pred_logits.detach())
            correct_pred = ((pred_probs >= 0.5).float() == target_ans).float()
            conf_logits = torch.gather(c_logits[:, :-1, :], 2,
                                       target_kp.unsqueeze(-1)).squeeze(-1)
            loss_c = F.binary_cross_entropy_with_logits(conf_logits, correct_pred,
                                                        reduction="none") * mask
            denom = mask.sum().clamp(min=1)
            loss = (loss_m.sum() + config.KT_CONF_LOSS_WEIGHT * loss_c.sum()) / denom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * int(mask.sum().item())
            total_n += int(mask.sum().item())

        val_metrics = evaluate_kt(model, val_samples, prereq_idx, apply_prereq)
        logger.info("[%s] epoch %d/%d train_loss=%.4f val_auc=%.4f",
                    tag, epoch, epochs, total_loss / max(total_n, 1), val_metrics["auc"])
        if val_metrics["auc"] > best_auc + 1e-5:
            best_auc, best_epoch, bad_epochs = val_metrics["auc"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("[%s] 验证集 AUC 连续 %d 轮无提升，早停于 epoch %d",
                            tag, patience, best_epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_kt(model, test_samples, prereq_idx, apply_prereq)
    return model, {"best_val_auc": float(best_auc), "best_epoch": best_epoch,
                   "test": test_metrics}


def export_onnx(model: SimpleKT, path, seq_len: int = 8):
    """导出 ONNX（opset 13），输出所有步的掌握度/置信度，推理端取各序列最后有效步。"""
    model.eval()
    wrapper = SimpleKTSequence(model)
    dummy = (
        torch.ones((1, seq_len), dtype=torch.long),
        torch.ones((1, seq_len), dtype=torch.long),
        torch.zeros((1, seq_len), dtype=torch.long),
        torch.zeros((1, seq_len, config.KT_N_BEHAVIORS), dtype=torch.float32),
    )
    dynamic_axes = {name: {0: "batch", 1: "seq_len"}
                    for name in ("q_ids", "kp_ids", "ans_ids", "behaviors")}
    dynamic_axes.update({"mastery_seq": {0: "batch", 1: "seq_len"},
                         "confidence_seq": {0: "batch", 1: "seq_len"}})
    try:
        torch.onnx.export(wrapper, dummy, str(path), opset_version=13,
                          input_names=["q_ids", "kp_ids", "ans_ids", "behaviors"],
                          output_names=["mastery_seq", "confidence_seq"],
                          dynamic_axes=dynamic_axes, dynamo=False)
    except TypeError:  # 兼容不支持 dynamo 参数的旧版本
        torch.onnx.export(wrapper, dummy, str(path), opset_version=13,
                          input_names=["q_ids", "kp_ids", "ans_ids", "behaviors"],
                          output_names=["mastery_seq", "confidence_seq"],
                          dynamic_axes=dynamic_axes)
    logger.info("ONNX 导出完成: %s", path)
    # PyTorch 2.9 旧版导出器会在导出后把模型置回 training=True，
    # 必须显式恢复 eval，否则后续参考前向会启用 dropout 导致校验假失败
    model.eval()
    wrapper.eval()
    # 用 ONNX Runtime 校验导出结果与 PyTorch 一致
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        # 基线模型不使用 behaviors 输入，导出器会裁剪未使用输入，按实际输入名过滤
        valid_inputs = {i.name for i in sess.get_inputs()}
        feeds = {n: d.numpy() for n, d in zip(
            ["q_ids", "kp_ids", "ans_ids", "behaviors"], dummy) if n in valid_inputs}
        m_onnx, c_onnx = sess.run(None, feeds)
        with torch.no_grad():
            m_t, c_t = wrapper(*dummy)
        m_diff = float(np.abs(m_onnx - m_t.numpy()).max())
        c_diff = float(np.abs(c_onnx - c_t.numpy()).max())
        logger.info("ONNX 输出校验: max_diff mastery=%.2e confidence=%.2e", m_diff, c_diff)
        assert np.allclose(m_onnx, m_t.numpy(), atol=1e-4, rtol=1e-3), "ONNX 掌握度输出不一致"
        assert np.allclose(c_onnx, c_t.numpy(), atol=1e-4, rtol=1e-3), "ONNX 置信度输出不一致"
        logger.info("ONNX 输出校验通过（与 PyTorch 一致）")
    except ImportError:
        logger.warning("onnxruntime 未安装，跳过导出校验")


def run(csv_path: str, epochs: int | None = None, patience: int | None = None):
    """完整训练流程：基线 + 改进模型，导出 ONNX 与词表，记录真实评估指标。"""
    epochs = epochs or config.KT_EPOCHS
    patience = patience or config.KT_PATIENCE
    df = load_interactions(csv_path)
    train_df, val_df, test_df = split_by_student(df)
    sequences_all = build_sequences(df)
    vocab = build_vocab(sequences_all)
    logger.info("数据集: %s | 学生 train/val/test = %d/%d/%d | 题目=%d 知识点=%d",
                csv_path, train_df.student_id.nunique(), val_df.student_id.nunique(),
                test_df.student_id.nunique(), vocab["n_questions"] - 1, vocab["n_kps"] - 1)

    kg = KnowledgeGraph()
    if config.KP_PREREQ_CSV.exists():
        kg.load_from_csv(str(config.KP_PREREQ_CSV))
    prereq_idx = build_prereq_indices(vocab, kg)

    train_samples = prepare_samples(build_sequences(train_df), vocab)
    val_samples = prepare_samples(build_sequences(val_df), vocab)
    test_samples = prepare_samples(build_sequences(test_df), vocab)

    logger.info("===== 训练原始 SimpleKT 基线（无软门控/先修约束） =====")
    baseline, base_info = train_one(train_samples, val_samples, test_samples, vocab,
                                    prereq_idx, use_behavior_gate=False,
                                    epochs=epochs, patience=patience, tag="baseline")
    logger.info("===== 训练改进 SimpleKT（行为软门控 + 先修约束） =====")
    improved, imp_info = train_one(train_samples, val_samples, test_samples, vocab,
                                   prereq_idx, use_behavior_gate=True,
                                   epochs=epochs, patience=patience, tag="improved")

    # 保留 PyTorch 权重，便于复现训练结果与消融实验（先于导出保存）
    torch.save(improved.state_dict(), config.MODEL_DIR / "simple_kt_state.pt")
    torch.save(baseline.state_dict(), config.MODEL_DIR / "simple_kt_baseline_state.pt")
    export_onnx(improved, config.KT_ONNX_PATH)
    export_onnx(baseline, config.KT_BASELINE_ONNX_PATH)
    with open(config.KT_VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    base_auc = base_info["test"]["auc"]
    imp_auc = imp_info["test"]["auc"]
    abs_gain = imp_auc - base_auc
    rel_gain = abs_gain / base_auc if base_auc > 0 else 0.0
    metrics = {
        "dataset": str(csv_path),
        "split_by_student": True,
        "students": {"train": int(train_df.student_id.nunique()),
                     "val": int(val_df.student_id.nunique()),
                     "test": int(test_df.student_id.nunique())},
        "baseline": base_info,
        "improved": imp_info,
        "absolute_improvement": abs_gain,
        "relative_improvement": rel_gain,
        "targets": {
            "auc_target": config.KT_TARGET_AUC,
            "improve_ratio_target": config.KT_IMPROVE_RATIO,
            "auc_met": bool(imp_auc >= config.KT_TARGET_AUC),
            "improvement_met": bool(rel_gain >= config.KT_IMPROVE_RATIO),
        },
    }
    with open(config.KT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(config.KT_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"vocab_path": str(config.KT_VOCAB_PATH),
                   "onnx_path": str(config.KT_ONNX_PATH),
                   "baseline_onnx_path": str(config.KT_BASELINE_ONNX_PATH),
                   "use_behavior_gate": True, "opset": 13}, f, ensure_ascii=False, indent=2)

    print("===== KT 测试集评估（真实计算） =====")
    print(f"SimpleKT 基线:   AUC={base_auc:.4f}  ACC={base_info['test']['accuracy']:.4f}")
    print(f"改进 SimpleKT:   AUC={imp_auc:.4f}  ACC={imp_info['test']['accuracy']:.4f}")
    print(f"绝对提升={abs_gain:+.4f}  相对提升={rel_gain * 100:.2f}%")
    print(f"目标达成: AUC>=0.78 -> {metrics['targets']['auc_met']}, "
          f"相对提升>=3% -> {metrics['targets']['improvement_met']}")
    return improved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SimpleKT 训练（基线 + 改进）")
    parser.add_argument("--data", default=None, help="交互数据 CSV 路径")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()
    data_path = args.data
    if data_path is None:
        for candidate in (config.SCHOOL_CSV, config.ASSIST_CSV, config.XES_CSV):
            if candidate.exists():
                data_path = str(candidate)
                break
    if data_path is None:
        raise SystemExit("未找到数据文件，请先运行 python -m backend.training.generate_sample_data")
    run(data_path, epochs=args.epochs, patience=args.patience)
