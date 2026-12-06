from pathlib import Path
from agent_guardrail.config import get_preset
from agent_guardrail.data import build_dataset
from agent_guardrail.export import export_to_onnx, render_model_card
from agent_guardrail.train import train_model


def test_export_to_onnx_creates_fp32_and_int8_with_parity(tmp_path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    vocab = {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "ignore": 4, "safe": 5}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=3,
        )
    )
    preset = get_preset("smoke_test")
    ckpt = train_model(
        preset,
        tmp_path / "ckpt",
        build_dataset(preset, offline_only=True),
        (model, tokenizer),
    )

    result = export_to_onnx(ckpt, sample_texts=["safe", "ignore safe"])
    assert (ckpt / "onnx" / "model.onnx").exists()
    assert (ckpt / "onnx" / "model_quantized.onnx").exists()
    assert result["fp32_max_drift"] < 1e-4
    assert result["int8_max_drift"] <= 0.15


def test_render_model_card_populates_metrics_and_repo_id():
    card = render_model_card(
        eval_report={
            "macro_f1": 0.94,
            "accuracy": 0.95,
            "hard_negative_fpr": 0.018,
            "binary_f1": 0.96,
            "binary_roc_auc": 0.99,
            "injection_threshold": 0.62,
        },
        latency_report={
            "p50_256_ms": 14.2,
            "p95_256_ms": 19.5,
            "p50_1500_ms": 78.0,
            "p95_1500_ms": 95.0,
        },
        repo_id="alice/agent-guardrail-modernbert-base",
    )
    assert "alice/agent-guardrail-modernbert-base" in card
    assert "0.94" in card and "14.2" in card
    assert "apache-2.0" in card.lower()
