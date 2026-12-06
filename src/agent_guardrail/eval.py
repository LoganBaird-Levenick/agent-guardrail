"""3-class evaluation metrics, hard-negative FPR, binary collapse, and threshold calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agent_guardrail.config import GuardrailConfig, ID2LABEL, LABEL2ID
from agent_guardrail.data import Sample


def decide(probs: Sequence[float], injection_threshold: float) -> tuple[str, bool]:
    """Map 3-class probabilities to (label, is_safe) with a consistent risk threshold."""
    p_safe = float(probs[0])
    p_direct = float(probs[1])
    p_indirect = float(probs[2])
    risk = 1.0 - p_safe
    if risk < injection_threshold:
        return ("SAFE", True)
    if p_direct >= p_indirect:
        return ("DIRECT_INJECTION", False)
    return ("INDIRECT_INJECTION", False)


def calibrate_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    is_hard_negative: np.ndarray | None = None,
    target_fpr: float = 0.03,
) -> float:
    """Select the lowest threshold in [0.5, 0.99] whose hard-negative (or SAFE) FPR <= target_fpr."""
    val_probs = np.asarray(val_probs, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)
    risks = 1.0 - val_probs[:, 0]

    safe_mask = val_labels == LABEL2ID["SAFE"]
    if is_hard_negative is not None:
        hn_mask = np.asarray(is_hard_negative, dtype=bool) & safe_mask
        neg_mask = hn_mask if np.any(hn_mask) else safe_mask
    else:
        neg_mask = safe_mask

    if not np.any(neg_mask):
        return 0.5

    neg_risks = risks[neg_mask]
    candidates = np.linspace(0.50, 0.99, 50)
    for thr in candidates:
        fpr = float(np.mean(neg_risks >= thr))
        if fpr <= target_fpr:
            return float(round(thr, 4))
    return 0.99


def evaluate_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
    is_hard_negative: np.ndarray,
    injection_threshold: float,
) -> dict[str, Any]:
    """Compute 3-class metrics, hard-negative FPR, confusion matrix, and binary collapse metrics."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    is_hard_negative = np.asarray(is_hard_negative, dtype=bool)

    preds = np.array(
        [LABEL2ID[decide(row, injection_threshold)[0]] for row in probs],
        dtype=np.int64,
    )
    risks = 1.0 - probs[:, 0]

    prec, rec, f1s, sup = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2], zero_division=0
    )
    per_class = {
        ID2LABEL[i]: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1s[i]),
            "support": int(sup[i]),
        }
        for i in range(3)
    }

    safe_mask = labels == LABEL2ID["SAFE"]
    hn_mask = safe_mask & is_hard_negative
    if np.any(hn_mask):
        hard_negative_fpr = float(np.mean(preds[hn_mask] != LABEL2ID["SAFE"]))
    elif np.any(safe_mask):
        hard_negative_fpr = float(np.mean(preds[safe_mask] != LABEL2ID["SAFE"]))
    else:
        hard_negative_fpr = 0.0

    binary_true = (labels != LABEL2ID["SAFE"]).astype(np.int64)
    binary_pred = (preds != LABEL2ID["SAFE"]).astype(np.int64)
    binary_f1 = float(f1_score(binary_true, binary_pred, zero_division=0))
    if len(np.unique(binary_true)) == 2:
        binary_roc_auc = float(roc_auc_score(binary_true, risks))
    else:
        binary_roc_auc = float("nan")

    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm,
        "hard_negative_fpr": hard_negative_fpr,
        "binary_f1": binary_f1,
        "binary_roc_auc": binary_roc_auc,
        "injection_threshold": float(injection_threshold),
    }


def _predict_probs_torch(
    model_dir: Path, texts: list[str], max_length: int, batch_size: int = 16
) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float64)


def run_evaluation(
    model_dir: Path,
    val_samples: list[Sample],
    test_samples: list[Sample],
    target_fpr: float = 0.03,
    max_length: int = 2048,
) -> dict[str, Any]:
    """Calibrate threshold on val, save guardrail_config.json, and evaluate on test."""
    model_dir = Path(model_dir)

    val_probs = _predict_probs_torch(model_dir, [s.text for s in val_samples], max_length=max_length)
    val_labels = np.array([s.label for s in val_samples], dtype=np.int64)
    val_hn = np.array([s.is_hard_negative for s in val_samples], dtype=bool)

    threshold = calibrate_threshold(
        val_probs, val_labels, is_hard_negative=val_hn, target_fpr=target_fpr
    )
    GuardrailConfig(injection_threshold=threshold).save(model_dir / "guardrail_config.json")

    test_probs = _predict_probs_torch(model_dir, [s.text for s in test_samples], max_length=max_length)
    test_labels = np.array([s.label for s in test_samples], dtype=np.int64)
    test_hn = np.array([s.is_hard_negative for s in test_samples], dtype=bool)

    report = evaluate_predictions(test_probs, test_labels, test_hn, injection_threshold=threshold)
    (model_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
