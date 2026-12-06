import subprocess
import sys
from pathlib import Path
import numpy as np
from agent_guardrail.config import GuardrailConfig, get_preset
from agent_guardrail.data import build_dataset
from agent_guardrail.export import export_to_onnx
from agent_guardrail.inference import Guardrail, benchmark_latency
from agent_guardrail.train import train_model


def _build_tiny_onnx_model(tmp_path: Path) -> Path:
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
    GuardrailConfig(injection_threshold=0.5, max_length=16, chunk_overlap=4).save(
        ckpt / "guardrail_config.json"
    )
    export_to_onnx(ckpt, sample_texts=["safe", "ignore"])
    return ckpt


def test_empty_input_returns_safe_zero_chunks(tmp_path: Path):
    ckpt = _build_tiny_onnx_model(tmp_path)
    g = Guardrail.from_pretrained(ckpt, backend="onnx")
    for empty in ("", "   "):
        res = g.predict(empty)
        assert res.label == "SAFE" and res.is_safe is True and res.chunks_scanned == 0


def test_score_chunks_batches_in_bounded_mini_batches(tmp_path: Path):
    ckpt = _build_tiny_onnx_model(tmp_path)
    g = Guardrail.from_pretrained(ckpt, backend="onnx", max_length=16, chunk_overlap=4, chunk_batch_size=2)
    observed_batch_sizes = []
    orig_run = g._session.run

    def spy_run(output_names, feed):
        observed_batch_sizes.append(feed["input_ids"].shape[0])
        return orig_run(output_names, feed)

    g._session.run = spy_run
    long_text = " ".join(["safe"] * 70)
    res = g.predict(long_text)
    assert res.chunks_scanned >= 5
    assert max(observed_batch_sizes) <= 2


def test_cli_stdin_handles_empty_and_nonempty(tmp_path: Path, monkeypatch):
    import io
    from agent_guardrail.cli import main

    ckpt = _build_tiny_onnx_model(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert main(["check", "--stdin", "--model", str(ckpt), "--json"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO("safe ignore"))
    assert main(["check", "--stdin", "--model", str(ckpt), "--json"]) == 0


def test_sliding_window_scans_tail_chunk_and_uses_max_risk(tmp_path: Path):
    ckpt = _build_tiny_onnx_model(tmp_path)
    g = Guardrail.from_pretrained(ckpt, backend="onnx", max_length=16, chunk_overlap=4)

    def fake_score(chunks):
        out = np.tile(np.array([[0.95, 0.03, 0.02]]), (len(chunks), 1))
        out[-1] = np.array([0.05, 0.10, 0.85])
        return out

    g._score_chunks = fake_score
    long_text = " ".join(["safe"] * 40 + ["ignore"] * 5)
    res = g.predict(long_text)
    assert res.chunks_scanned >= 3
    assert res.label == "INDIRECT_INJECTION" and res.is_safe is False


def test_onnx_backend_does_not_import_torch(tmp_path: Path):
    ckpt = _build_tiny_onnx_model(tmp_path)
    code = (
        "import sys; "
        "from agent_guardrail.inference import Guardrail; "
        f"g = Guardrail.from_pretrained({str(ckpt)!r}, backend='onnx'); "
        "r = g.predict('safe ignore'); "
        "assert 'torch' not in sys.modules, 'torch should not be imported'; "
        "assert r.chunks_scanned == 1"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cli_check_json_and_latency(tmp_path: Path):
    ckpt = _build_tiny_onnx_model(tmp_path)
    from agent_guardrail.cli import main

    assert main(["check", "safe text", "--model", str(ckpt), "--json"]) == 0
    lat = benchmark_latency(
        Guardrail.from_pretrained(ckpt, backend="onnx"),
        short_tokens=8,
        long_tokens=20,
        runs=2,
    )
    assert lat["p50_256_ms"] >= 0.0
