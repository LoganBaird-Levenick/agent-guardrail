"""Class-weighted ModernBERT fine-tuning pipeline."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from agent_guardrail.config import ID2LABEL, LABEL2ID, TrainingPreset
from agent_guardrail.data import Sample


def compute_class_weights(
    labels: list[int], num_classes: int = 3, max_weight: float = 5.0
) -> list[float]:
    """Compute inverse-frequency class weights capped to [0.5, max_weight]."""
    counts = Counter(labels)
    total = max(1, len(labels))
    weights: list[float] = []
    for cls_idx in range(num_classes):
        cnt = counts.get(cls_idx, 0)
        if cnt == 0:
            raw = max_weight
        else:
            raw = total / (num_classes * cnt)
        weights.append(float(min(max_weight, max(0.5, raw))))
    return weights


class _TokenizedDataset(Dataset):
    def __init__(self, samples: list[Sample], tokenizer: Any, max_length: int) -> None:
        self._samples = samples
        self._tokenizer = tokenizer
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self._samples[idx]
        enc = self._tokenizer(
            sample.text,
            truncation=True,
            max_length=self._max_length,
            return_token_type_ids=False,
        )
        enc["labels"] = int(sample.label)
        return enc


class WeightedTrainer(Trainer):
    """Hugging Face Trainer using class-weighted CrossEntropyLoss."""

    def __init__(self, class_weights: list[float], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._class_weights = torch.tensor(class_weights, dtype=torch.float32)
        # Ensure Trainer divides loss by gradient_accumulation_steps for ModernBERT
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self._class_weights.to(device=logits.device, dtype=logits.dtype)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_model(
    preset: TrainingPreset,
    output_dir: Path,
    splits: dict[str, list[Sample]],
    model_and_tokenizer: tuple[Any, Any] | None = None,
) -> Path:
    """Fine-tune ModernBERT (or an injected tiny model for tests) and save best checkpoint."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_and_tokenizer is not None:
        model, tokenizer = model_and_tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(preset.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            preset.model_name,
            num_labels=len(ID2LABEL),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            attn_implementation="sdpa",
        )

    train_samples = splits["train"]
    val_samples = splits["val"]

    train_ds = _TokenizedDataset(train_samples, tokenizer, preset.max_length)
    val_ds = _TokenizedDataset(val_samples, tokenizer, preset.max_length)
    class_weights = compute_class_weights([s.label for s in train_samples], num_classes=len(ID2LABEL))

    has_cuda = torch.cuda.is_available()
    use_fp16 = bool(preset.fp16 and has_cuda)
    use_bf16 = bool(preset.bf16 and has_cuda)

    steps_per_epoch = max(1, len(train_ds) // max(1, preset.batch_size * preset.grad_accum))
    warmup_steps = max(1, int(0.1 * steps_per_epoch * preset.epochs))

    training_args = TrainingArguments(
        output_dir=str(output_dir / "runs"),
        num_train_epochs=preset.epochs,
        per_device_train_batch_size=preset.batch_size,
        per_device_eval_batch_size=preset.batch_size,
        gradient_accumulation_steps=preset.grad_accum,
        learning_rate=preset.learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=preset.gradient_checkpointing,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=10,
        report_to="none",
        use_cpu=not has_cuda,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
    )
    trainer.train()

    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
