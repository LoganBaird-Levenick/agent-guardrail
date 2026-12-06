"""Label schema, license allowlist, hardware presets, and runtime config."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

LABELS: tuple[str, str, str] = ("SAFE", "DIRECT_INJECTION", "INDIRECT_INJECTION")
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0"}
)


@dataclass(frozen=True)
class TrainingPreset:
    """Hardware-aware training hyperparameters."""

    name: str
    model_name: str
    max_length: int
    batch_size: int
    grad_accum: int
    epochs: int
    learning_rate: float
    fp16: bool
    bf16: bool
    gradient_checkpointing: bool
    max_samples_per_class: int | None = None


_PRESETS: dict[str, TrainingPreset] = {
    "smoke_test": TrainingPreset(
        name="smoke_test",
        model_name="answerdotai/ModernBERT-base",
        max_length=128,
        batch_size=4,
        grad_accum=1,
        epochs=1,
        learning_rate=5e-5,
        fp16=False,
        bf16=False,
        gradient_checkpointing=False,
        max_samples_per_class=24,
    ),
    "colab_free_t4": TrainingPreset(
        name="colab_free_t4",
        model_name="answerdotai/ModernBERT-base",
        max_length=2048,
        batch_size=4,
        grad_accum=8,
        epochs=3,
        learning_rate=3e-5,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        max_samples_per_class=4000,
    ),
    "colab_pro": TrainingPreset(
        name="colab_pro",
        model_name="answerdotai/ModernBERT-base",
        max_length=4096,
        batch_size=8,
        grad_accum=4,
        epochs=3,
        learning_rate=3e-5,
        fp16=False,
        bf16=True,
        gradient_checkpointing=True,
        max_samples_per_class=8000,
    ),
}


def get_preset(name: str) -> TrainingPreset:
    """Return a named training preset or raise ValueError."""
    if name not in _PRESETS:
        valid = ", ".join(sorted(_PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return _PRESETS[name]


@dataclass
class GuardrailConfig:
    """Runtime inference configuration saved alongside exported model weights."""

    injection_threshold: float = 0.5
    max_length: int = 8192
    chunk_overlap: int = 512
    id2label: dict[int, str] = field(default_factory=lambda: dict(ID2LABEL))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["id2label"] = {str(k): v for k, v in self.id2label.items()}
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> GuardrailConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in raw.get("id2label", ID2LABEL).items()}
        return cls(
            injection_threshold=float(raw.get("injection_threshold", 0.5)),
            max_length=int(raw.get("max_length", 8192)),
            chunk_overlap=int(raw.get("chunk_overlap", 512)),
            id2label=id2label,
        )
