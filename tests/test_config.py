from pathlib import Path
import pytest
from agent_guardrail.config import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PERMISSIVE_LICENSES,
    GuardrailConfig,
    get_preset,
)


def test_label_mappings_match_spec():
    assert LABELS == ("SAFE", "DIRECT_INJECTION", "INDIRECT_INJECTION")
    assert LABEL2ID == {"SAFE": 0, "DIRECT_INJECTION": 1, "INDIRECT_INJECTION": 2}
    assert ID2LABEL == {0: "SAFE", 1: "DIRECT_INJECTION", 2: "INDIRECT_INJECTION"}
    assert {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0"}.issubset(PERMISSIVE_LICENSES)


def test_presets_match_hardware_constraints():
    t4 = get_preset("colab_free_t4")
    assert t4.model_name == "answerdotai/ModernBERT-base"
    assert t4.fp16 is True and t4.bf16 is False
    assert t4.gradient_checkpointing is True
    assert t4.max_length == 2048
    assert t4.batch_size * t4.grad_accum == 32

    pro = get_preset("colab_pro")
    assert pro.bf16 is True and pro.fp16 is False
    assert pro.max_length == 4096

    smoke = get_preset("smoke_test")
    assert smoke.max_length <= 256 and smoke.epochs == 1

    with pytest.raises(ValueError):
        get_preset("unknown_preset")


def test_guardrail_config_roundtrip(tmp_path: Path):
    cfg = GuardrailConfig(injection_threshold=0.73, max_length=4096, chunk_overlap=256)
    out = tmp_path / "guardrail_config.json"
    cfg.save(out)
    loaded = GuardrailConfig.load(out)
    assert loaded.injection_threshold == pytest.approx(0.73)
    assert loaded.max_length == 4096
    assert loaded.chunk_overlap == 256
    assert loaded.id2label == ID2LABEL
