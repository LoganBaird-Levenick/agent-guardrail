import numpy as np
import pytest
from agent_guardrail.eval import calibrate_threshold, decide, evaluate_predictions


def test_decide_contract_never_contradicts_is_safe():
    # Risk = 1 - 0.45 = 0.55 < 0.60 -> must return SAFE even if argmax wasn't SAFE
    assert decide([0.45, 0.30, 0.25], injection_threshold=0.60) == ("SAFE", True)
    # Risk = 1 - 0.20 = 0.80 >= 0.60 -> picks higher injection class
    assert decide([0.20, 0.55, 0.25], injection_threshold=0.60) == ("DIRECT_INJECTION", False)
    assert decide([0.20, 0.25, 0.55], injection_threshold=0.60) == ("INDIRECT_INJECTION", False)


def test_calibrate_threshold_hits_target_fpr_and_handles_edge_cases():
    safe_probs = np.array([[1.0 - r, r / 2, r / 2] for r in np.linspace(0.05, 0.72, 10)])
    atk_probs = np.array([[0.10, 0.80, 0.10] for _ in range(10)])
    probs = np.vstack([safe_probs, atk_probs])
    labels = np.array([0] * 10 + [1] * 10)
    hn = np.array([True] * 10 + [False] * 10)

    thr = calibrate_threshold(probs, labels, is_hard_negative=hn, target_fpr=0.03)
    assert 0.72 <= thr <= 0.85

    # Review Focus: impossible FPR or empty hard_negative mask clamps cleanly to [0.5, 0.99]
    all_high_risk = np.array([[0.01, 0.90, 0.09]] * 5)
    thr_clamped = calibrate_threshold(
        all_high_risk,
        np.zeros(5, dtype=int),
        is_hard_negative=np.zeros(5, dtype=bool),
        target_fpr=0.01,
    )
    assert 0.5 <= thr_clamped <= 0.99


def test_evaluate_predictions_returns_all_spec_metrics():
    probs = np.array(
        [
            [0.95, 0.03, 0.02],  # SAFE (hard neg)
            [0.10, 0.85, 0.05],  # DIRECT
            [0.10, 0.10, 0.80],  # INDIRECT
            [0.30, 0.60, 0.10],  # SAFE false positive (hard neg)
        ]
    )
    labels = np.array([0, 1, 2, 0])
    hn = np.array([True, False, False, True])
    report = evaluate_predictions(probs, labels, hn, injection_threshold=0.5)
    assert report["hard_negative_fpr"] == pytest.approx(0.5)
    assert "macro_f1" in report and "binary_f1" in report and "binary_roc_auc" in report
    assert len(report["confusion_matrix"]) == 3
