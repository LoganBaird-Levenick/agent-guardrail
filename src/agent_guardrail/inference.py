"""Lightweight ONNX (zero-PyTorch) and PyTorch inference wrapper with sliding-window chunking."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agent_guardrail.config import GuardrailConfig, ID2LABEL
from agent_guardrail.eval import decide


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass(frozen=True)
class GuardrailResult:
    """Structured prediction output from Guardrail."""

    label: str
    is_safe: bool
    scores: dict[str, float]
    chunks_scanned: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Guardrail:
    """3-class long-context prompt-injection guardrail with sliding-window chunking."""

    def __init__(
        self,
        model_dir: Path,
        config: GuardrailConfig,
        backend: str = "onnx",
        max_length: int | None = None,
        chunk_overlap: int | None = None,
        chunk_batch_size: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.config = config
        self.backend = backend
        self.max_length = int(max_length if max_length is not None else config.max_length)
        self.chunk_overlap = int(
            chunk_overlap if chunk_overlap is not None else config.chunk_overlap
        )
        self.chunk_batch_size = max(1, int(chunk_batch_size))

        self._pad_id = 0
        self._cls_id: int | None = None
        self._sep_id: int | None = None
        self._tokenizer: Any = None
        self._session: Any = None
        self._torch_model: Any = None
        self._torch_device: Any = None

        self._load_tokenizer()
        if backend == "onnx":
            self._load_onnx()
        elif backend == "torch":
            self._load_torch()
        else:
            raise ValueError(f"Unsupported backend {backend!r}. Use 'onnx' or 'torch'.")

    def _load_tokenizer(self) -> None:
        from tokenizers import Tokenizer

        tok_file = self.model_dir / "tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"Missing tokenizer.json in {self.model_dir}")

        self._tokenizer = Tokenizer.from_file(str(tok_file))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

        model_cfg_path = self.model_dir / "config.json"
        if model_cfg_path.exists():
            raw_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
            if raw_cfg.get("pad_token_id") is not None:
                self._pad_id = int(raw_cfg["pad_token_id"])
            if raw_cfg.get("cls_token_id") is not None:
                self._cls_id = int(raw_cfg["cls_token_id"])
            elif raw_cfg.get("bos_token_id") is not None:
                self._cls_id = int(raw_cfg["bos_token_id"])
            if raw_cfg.get("sep_token_id") is not None:
                self._sep_id = int(raw_cfg["sep_token_id"])
            elif raw_cfg.get("eos_token_id") is not None:
                self._sep_id = int(raw_cfg["eos_token_id"])

        for tok_str in ("[PAD]", "<pad>"):
            tid = self._tokenizer.token_to_id(tok_str)
            if tid is not None:
                self._pad_id = int(tid)
                break
        if self._cls_id is None:
            for tok_str in ("[CLS]", "<s>"):
                tid = self._tokenizer.token_to_id(tok_str)
                if tid is not None:
                    self._cls_id = int(tid)
                    break
        if self._sep_id is None:
            for tok_str in ("[SEP]", "</s>"):
                tid = self._tokenizer.token_to_id(tok_str)
                if tid is not None:
                    self._sep_id = int(tid)
                    break

    def _load_onnx(self) -> None:
        import onnxruntime as ort

        quant_path = self.model_dir / "onnx" / "model_quantized.onnx"
        fp32_path = self.model_dir / "onnx" / "model.onnx"
        model_path = quant_path if quant_path.exists() else fp32_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"No ONNX model found at {quant_path} or {fp32_path}."
            )
        self._session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )

    def _load_torch(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._torch_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir
        ).to(self._torch_device)
        self._torch_model.eval()

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path,
        backend: str = "onnx",
        max_length: int | None = None,
        chunk_overlap: int | None = None,
        chunk_batch_size: int = 4,
    ) -> Guardrail:
        """Load a Guardrail from a local directory or Hugging Face Hub repository ID."""
        candidate = Path(path_or_repo)
        if candidate.exists() and candidate.is_dir():
            model_dir = candidate
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(snapshot_download(repo_id=str(path_or_repo)))

        cfg_path = model_dir / "guardrail_config.json"
        config = GuardrailConfig.load(cfg_path) if cfg_path.exists() else GuardrailConfig()
        return cls(
            model_dir=model_dir,
            config=config,
            backend=backend,
            max_length=max_length,
            chunk_overlap=chunk_overlap,
            chunk_batch_size=chunk_batch_size,
        )

    def _chunk_token_ids(self, text: str) -> list[list[int]]:
        raw_ids: list[int] = self._tokenizer.encode(text, add_special_tokens=False).ids
        if not raw_ids:
            return []

        has_specials = self._cls_id is not None and self._sep_id is not None
        inner_limit = max(1, self.max_length - (2 if has_specials else 0))
        overlap = min(self.chunk_overlap, max(0, inner_limit - 1))
        stride = max(1, inner_limit - overlap)

        slices: list[list[int]] = []
        if len(raw_ids) <= inner_limit:
            slices.append(raw_ids)
        else:
            start = 0
            while start < len(raw_ids):
                end = min(start + inner_limit, len(raw_ids))
                slices.append(raw_ids[start:end])
                if end >= len(raw_ids):
                    break
                start += stride

        if has_specials:
            return [[self._cls_id, *chunk, self._sep_id] for chunk in slices]  # type: ignore[list-item]
        return slices

    def _score_chunks(self, chunks: list[list[int]]) -> np.ndarray:
        all_probs: list[np.ndarray] = []
        for start in range(0, len(chunks), self.chunk_batch_size):
            batch_chunks = chunks[start : start + self.chunk_batch_size]
            max_len = max(len(c) for c in batch_chunks)
            batch = len(batch_chunks)
            input_ids = np.full((batch, max_len), self._pad_id, dtype=np.int64)
            attention_mask = np.zeros((batch, max_len), dtype=np.int64)
            for i, chunk in enumerate(batch_chunks):
                input_ids[i, : len(chunk)] = chunk
                attention_mask[i, : len(chunk)] = 1

            if self.backend == "onnx":
                logits = self._session.run(
                    ["logits"],
                    {"input_ids": input_ids, "attention_mask": attention_mask},
                )[0]
                all_probs.append(_softmax(np.asarray(logits, dtype=np.float64)))
            else:
                import torch

                with torch.no_grad():
                    t_ids = torch.from_numpy(input_ids).to(self._torch_device)
                    t_mask = torch.from_numpy(attention_mask).to(self._torch_device)
                    logits = self._torch_model(input_ids=t_ids, attention_mask=t_mask).logits
                    all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(all_probs)

    def predict(self, text: str) -> GuardrailResult:
        """Classify a single input string, using sliding-window max-risk aggregation if needed."""
        if not text or not text.strip():
            return GuardrailResult(
                label="SAFE",
                is_safe=True,
                scores={
                    ID2LABEL[0]: 1.0,
                    ID2LABEL[1]: 0.0,
                    ID2LABEL[2]: 0.0,
                },
                chunks_scanned=0,
            )

        chunks = self._chunk_token_ids(text)
        if not chunks:
            return GuardrailResult(
                label="SAFE",
                is_safe=True,
                scores={ID2LABEL[0]: 1.0, ID2LABEL[1]: 0.0, ID2LABEL[2]: 0.0},
                chunks_scanned=0,
            )

        probs = self._score_chunks(chunks)
        risks = 1.0 - probs[:, 0]
        worst_idx = int(np.argmax(risks))
        best_probs = probs[worst_idx]
        label, is_safe = decide(best_probs, self.config.injection_threshold)

        return GuardrailResult(
            label=label,
            is_safe=is_safe,
            scores={
                ID2LABEL[0]: float(best_probs[0]),
                ID2LABEL[1]: float(best_probs[1]),
                ID2LABEL[2]: float(best_probs[2]),
            },
            chunks_scanned=len(chunks),
        )

    def predict_batch(self, texts: list[str]) -> list[GuardrailResult]:
        """Classify a list of texts."""
        return [self.predict(t) for t in texts]


def benchmark_latency(
    guardrail: Guardrail,
    short_tokens: int = 256,
    long_tokens: int = 1500,
    runs: int = 10,
) -> dict[str, float]:
    """Measure CPU p50/p95 latency (ms) on short and long inputs."""
    short_text = " ".join(["safe"] * short_tokens)
    long_text = " ".join(["safe"] * long_tokens)

    # Warmup
    guardrail.predict(short_text)

    short_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        guardrail.predict(short_text)
        short_times.append((time.perf_counter() - t0) * 1000.0)

    long_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        guardrail.predict(long_text)
        long_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "p50_256_ms": float(np.percentile(short_times, 50)),
        "p95_256_ms": float(np.percentile(short_times, 95)),
        "p50_1500_ms": float(np.percentile(long_times, 50)),
        "p95_1500_ms": float(np.percentile(long_times, 95)),
    }
