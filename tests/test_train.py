from pathlib import Path
from agent_guardrail.config import get_preset
from agent_guardrail.data import build_dataset
from agent_guardrail.train import compute_class_weights, train_model


def test_compute_class_weights_balances_and_caps():
    weights = compute_class_weights(
        [0] * 100 + [1] * 10 + [2] * 1, num_classes=3, max_weight=5.0
    )
    assert len(weights) == 3
    assert weights[0] < weights[1] <= weights[2] <= 5.0


def test_train_model_cpu_smoke_test(tmp_path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    vocab = {
        "[UNK]": 0,
        "[PAD]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "ignore": 4,
        "safe": 5,
        "email": 6,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=3,
    )
    model = BertForSequenceClassification(cfg)

    preset = get_preset("smoke_test")
    splits = build_dataset(preset, offline_only=True)
    out = train_model(
        preset, tmp_path / "ckpt", splits, model_and_tokenizer=(model, tokenizer)
    )
    assert (out / "config.json").exists()
    assert (out / "tokenizer.json").exists()


def test_weighted_trainer_disables_loss_kwargs_for_modernbert_grad_accum(tmp_path: Path):
    from transformers import ModernBertConfig, ModernBertForSequenceClassification, TrainingArguments
    from agent_guardrail.train import WeightedTrainer

    model = ModernBertForSequenceClassification(
        ModernBertConfig(
            vocab_size=32,
            pad_token_id=1,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=3,
        )
    )
    args = TrainingArguments(
        output_dir=str(tmp_path / "runs"),
        gradient_accumulation_steps=4,
        report_to="none",
        use_cpu=True,
    )
    trainer = WeightedTrainer(class_weights=[1.0, 1.0, 1.0], model=model, args=args)
    assert trainer.model_accepts_loss_kwargs is False

