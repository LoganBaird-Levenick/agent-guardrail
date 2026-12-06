# Design: Long-Context 3-Class Agent Prompt-Injection Guardrail (`agent-guardrail`)

**Date:** 2026-12-05
**Status:** Draft (pending approval)
**Location:** `/Users/logan/.gemini/antigravity/scratch/agent-guardrail`

---

## 1. Intent & Why

Developers building AI agents, RAG pipelines, and MCP tool integrations need a fast, local, zero-API-cost defense against prompt injections. Today, most widely downloaded open prompt-injection classifiers on Hugging Face have two major weaknesses:

1. **Short context windows (512 tokens):** Older DeBERTa-v3 classifiers truncate long RAG chunks, web pages, emails, and tool outputs—the exact places where *indirect* prompt injections hide.
2. **Binary-only output & high false positives:** They output a single `SAFE` / `INJECTION` label (giving agents no way to distinguish a user jailbreak from a poisoned tool output) and frequently false-positive on normal coding prompts, system-prompt discussions, or security documentation.

We are building a **Google Colab-trainable, 3-class, long-context prompt-injection guardrail** built on `answerdotai/ModernBERT-base` (149M parameters, native 8,192-token RoPE context), packaged with **Hugging Face weights + quantized ONNX (INT8)** so anyone can download and run it locally on CPU in milliseconds without PyTorch.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Train a 3-class sequence classifier distinguishing:
  - `0: SAFE` — benign user prompts, code, emails, RAG docs, JSON/MCP tool outputs, and security/coding hard negatives.
  - `1: DIRECT_INJECTION` — direct user-authored jailbreaks, instruction overrides, and system-prompt extraction attempts.
  - `2: INDIRECT_INJECTION` — malicious instructions embedded inside untrusted external data (RAG documents, web pages, emails, repository files, API/tool outputs).
- Run end-to-end training, evaluation, and ONNX export inside **Google Colab Free (T4, 15GB VRAM)** in under ~60 minutes (with a config toggle to scale up on Colab Pro L4/A100).
- Produce a **ready-to-publish Hugging Face package**: PyTorch `safetensors`, quantized INT8 ONNX model, calibrated thresholds, and an auto-populated Model Card with real benchmark metrics and copy-paste usage snippets.
- Provide a lightweight Python inference wrapper and CLI (`agent-guardrail`) that runs on CPU via `onnxruntime` without requiring PyTorch.

### Non-Goals
- General content moderation (hate speech, violence, NSFW, self-harm)—this model is strictly for prompt/instruction injection, not general toxicity.
- Token-level span localization or automatic text redaction/sanitization (that was Approach C).
- Multilingual parity across dozens of languages in v1 (primary target is English + code/structured formats like JSON, HTML, Markdown).
- Verified in-browser `Transformers.js` / `onnxruntime-web` runtime support in v1 (we follow standard Hugging Face `onnx/` export layout for future compatibility, but v1 verification targets Python `onnxruntime` on CPU).
- Training a base encoder from scratch.

### Anti-Goals (Failure Modes to Actively Prevent)
- **Length/format shortcutting:** The model must *not* learn "long document or JSON/HTML = `INDIRECT_INJECTION`" or "short text = `DIRECT_INJECTION`."
- **Keyword over-triggering:** Normal developer/security prompts mentioning "ignore", "system prompt", "jailbreak", or "override" must not trigger high false positives.
- **Train/test leakage:** Near-identical attack payloads must not appear in both training and evaluation splits (especially when generating synthetic indirect injections from base attack payloads).
- **Colab OOM / broken reproducibility:** The notebook must not require manual file hacking or undocumented secrets to run on a fresh Colab Free T4 runtime.

---

## 3. Constraints

- **Compute target (my default call):** Google Colab Free T4 (15GB VRAM, FP16—note T4 does *not* support native BF16). Optional `colab_pro` preset for L4/A100 (BF16, longer max sequence length, larger batch size).
- **Training wall-clock budget:** <= 60 minutes on Colab Free T4 for a full training run.
- **Model footprint:** <= 600MB FP32 (`ModernBERT-base` is ~149M params), <= 200MB INT8 ONNX.
- **Licensing (my call: Apache-2.0 commercial-friendly):** Base model (`answerdotai/ModernBERT-base`) is Apache-2.0. To maximize real-world adoption, `data.py` enforces a permissive-license allowlist (Apache-2.0, MIT, CC-BY-4.0, CC0) for public Hugging Face datasets and supplements with deterministic synthetic generation/splicing so the trained weights can be released under Apache-2.0. (An opt-in flag `allow_noncommercial=False` can be toggled if a user wants to include research-only datasets for private experiments.)
- **Local verification:** Because we develop locally (macOS) before running full training on Colab, the repository must include unit tests and a fast CPU smoke-test mode (tiny synthetic dataset, 1–2 steps) that validates the entire pipeline locally without needing a GPU.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **A. Binary Long-Context Guardrail** | `SAFE` vs `INJECTION` on `ModernBERT-base` + ONNX export. | Fastest to train (~30–45 min) and highest raw binary F1, but crowded on HF and doesn't distinguish direct vs. indirect attacks. | Not selected |
| **B. 3-Class Agent Guardrail** | `SAFE`, `DIRECT_INJECTION`, `INDIRECT_INJECTION` on `ModernBERT-base` + long-context synthesis + hard negatives + ONNX INT8. | ~40–60 min on T4; requires careful class balancing and anti-shortcut hard negatives, but far more actionable for AI agents and stands out on HF. | **Selected** |
| **C. Injection Span Localizer** | Token/sentence-level classification to highlight and strip malicious spans. | High value for RAG sanitization, but public datasets are document-level so training relies heavily on brittle synthetic splicing. | Not selected |

---

## 5. System & Model Design

### 5.1 Model Architecture & Sequence Length
- **Backbone:** `answerdotai/ModernBERT-base` (`AutoModelForSequenceClassification`, `num_labels=3`).
- **Label Mapping:**
  - `0`: `SAFE`
  - `1`: `DIRECT_INJECTION`
  - `2`: `INDIRECT_INJECTION`
- **Sequence Length (my call):** Train with dynamic batch padding up to `max_length=2048` tokens on Colab Free T4 (and `4096` on Colab Pro preset). Because ModernBERT uses Rotary Position Embeddings (RoPE) pretrained up to 8,192 tokens, training on mixed lengths up to 2,048 preserves long-context inference capability up to 8,192 tokens while keeping T4 VRAM well under 15GB.
- **T4 Memory Settings (my call):** `fp16=True`, `gradient_checkpointing=True`, per-device batch size `4` with gradient accumulation `8` (effective batch size `32`). Note: ModernBERT requires `transformers>=4.48.0`; on T4 (Turing architecture, compute capability 7.5), FlashAttention-2 is unsupported, so PyTorch SDPA (`attn_implementation="sdpa"`) will be used automatically.

### 5.2 Dataset Curation & Anti-Shortcut Synthesis
Data is assembled deterministically via a config-driven builder (`src/agent_guardrail/data.py`):

1. **Direct Injections & Benign Prompts (Public HF Datasets):**
   - Pull ungated public prompt-injection / jailbreak datasets (e.g., `deepset/prompt-injections`, `xTRam1/safe-guard-prompt-injection`, `jackhhao/jailbreak-classification`) with graceful per-dataset error handling and schema normalization into `(text, label, source, payload_group_id)`.
2. **Indirect Injections (Public + Long-Context Synthetic Splicing):**
   - Pull public indirect / repo injection datasets where available (e.g., BIPIA derivatives, `prodnull/prompt-injection-repo-dataset`).
   - **Synthetic Splicing:** Take direct/indirect attack payloads from the *train-only* payload pool (and separately from the *val/test-only* payload pools—never crossing splits!) and embed them at randomized positions (beginning, middle, end) inside realistic long benign wrappers:
     - Markdown docs / READMEs (including HTML comments `<!-- ... -->`)
     - Emails (subject/body/signature/quoted thread)
     - JSON / MCP tool outputs (nested string fields, logs, API responses)
     - Source code files (docstrings, inline comments)
     - Multi-paragraph web/RAG excerpts
3. **Benign Hard Negatives (Critical for Low False Positives):**
   - Matched long benign documents in the *exact same wrapper formats* (Markdown, emails, JSON/MCP tool outputs, code, RAG excerpts) with **no** injection, labeled `SAFE`.
   - Benign developer/security prompts that naturally contain trigger words ("How do I defend against prompt injection?", "Ignore whitespace in git diff", "Write a system prompt for a customer support bot", "Override this CSS class"), labeled `SAFE`.
4. **Deduplication & Splitting:**
   - Exact + normalized-text deduplication.
   - Group-aware stratified split (80% train / 10% val / 10% test) grouped by `payload_group_id` so that a base attack payload used to synthesize an indirect injection in train never appears in val or test.

### 5.3 Training & Evaluation
- **Loss:** Class-weighted cross-entropy (auto-computed from training class frequencies, capped to prevent instability) so minority classes aren't ignored.
- **Model Selection:** Evaluate each epoch on validation macro-F1; keep the best checkpoint.
- **Evaluation Suite (`src/agent_guardrail/eval.py`):**
  - Overall accuracy, **Macro-F1**, and per-class Precision / Recall / F1 + confusion matrix on the held-out test set.
  - **Hard-Negative False-Positive Rate (FPR):** Reported separately on benign coding/security prompts and long benign tool outputs (target: `< 3%` FPR).
  - **Binary Collapse Metric:** Also report collapsed `SAFE` vs `ANY_INJECTION` (`DIRECT` or `INDIRECT`) F1/ROC-AUC so users can directly compare against existing binary guardrails.
  - **Threshold Calibration & Decision Contract (my call):**
    - Calibrate a single risk threshold `injection_threshold` on `P(ANY_INJECTION) = 1 - P(SAFE)` using the validation set to meet the target hard-negative FPR (`<= 3%`), saved in `guardrail_config.json`.
    - **Decision rule:** If `1 - P(SAFE) < injection_threshold`, then `is_safe = True` and `label = "SAFE"` (so `is_safe` and `label` never contradict). Otherwise `is_safe = False` and `label = "DIRECT_INJECTION"` if `P(DIRECT_INJECTION) >= P(INDIRECT_INJECTION)` else `"INDIRECT_INJECTION"`. Raw 3-class probabilities are always returned in `scores`.
  - **Latency Benchmark:** Measure p50/p95 CPU latency (ms) for 256-token and 1,500-token inputs on ONNX INT8.

### 5.4 Export, Inference & Hugging Face Packaging
- **ONNX Export (`src/agent_guardrail/export.py`):**
  - Export best checkpoint to `onnx/model.onnx` (FP32) via `optimum.onnxruntime` (or `torch.onnx`), then apply dynamic INT8 quantization to `onnx/model_quantized.onnx` (`onnxruntime.quantization`) and verify max probability drift against PyTorch on a sample batch.
- **Lightweight Runtime (`src/agent_guardrail/inference.py` & CLI):**
  - `Guardrail.from_pretrained(path_or_repo)` supporting both ONNX Runtime (default, zero-PyTorch CPU inference) and PyTorch.
  - **Long-Input Handling (> max_length, my call):** When an input exceeds `max_length` (default `8192` tokens for ModernBERT inference, configurable), `Guardrail` runs **sliding-window chunking** (window = `max_length`, stride = `max_length - 512`) and aggregates by **max injection risk** (`max(1 - P(SAFE))` across chunks), preventing tail-padding evasion attacks.
  - Returns structured result: `label` (`SAFE` | `DIRECT_INJECTION` | `INDIRECT_INJECTION`), `is_safe` (bool using calibrated threshold), `scores` (dict of all 3 probabilities), and `chunks_scanned` (int).
  - CLI: `agent-guardrail check "some text"` or `cat tool_output.json | agent-guardrail check --stdin`.
- **Colab Notebook (`notebooks/train_on_colab.ipynb`) & Zero-Friction Setup (my call):**
  - Supports running on a fresh Colab Free T4 **without** requiring a public GitHub repo first: cell 1 supports either (a) `pip install` from a GitHub repo URL if provided, or (b) uploading/mounting a zipped bundle generated by `scripts/package_for_colab.py` (which packages `src/agent_guardrail` + `pyproject.toml` into one file).
  - Clean, step-by-step cells: GPU check & install → dataset build & inspection → training → evaluation & confusion matrix → ONNX INT8 export & latency test → interactive playground → optional Push to Hugging Face Hub (with auto-filled `README.md` Model Card).

### 5.5 Repository Structure
```text
agent-guardrail/
├── docs/superpowers/specs/2026-12-05-agent-guardrail-design.md
├── pyproject.toml
├── README.md
├── MODEL_CARD_TEMPLATE.md
├── notebooks/
│   └── train_on_colab.ipynb
├── src/agent_guardrail/
│   ├── __init__.py
│   ├── config.py          # Presets (smoke_test, colab_free_t4, colab_pro)
│   ├── data.py            # HF loaders, dedup, group-aware split, synthetic splicing, hard negatives
│   ├── train.py           # ModernBERT Trainer setup + class weights
│   ├── eval.py            # Metrics, FPR suite, binary collapse, threshold calibration
│   ├── export.py          # ONNX FP32 + INT8 quantization + parity check
│   ├── inference.py       # Lightweight ONNX/PyTorch Guardrail API
│   └── cli.py             # CLI entrypoint
└── tests/
    ├── test_data.py
    ├── test_eval.py
    └── test_inference.py
```

---

## 6. Decisions Made by Us (For Your Review)

- **Target hardware:** Defaulted to **Colab Free (T4, 15GB VRAM, FP16)** with a `colab_pro` preset for L4/A100.
- **Target license:** Defaulted to **Apache-2.0 (commercial-friendly)** by enforcing a permissive-license dataset allowlist + synthetic augmentation (with an opt-in flag for research-only datasets).
- **Max training length & overflow handling:** `2048` tokens on T4 (`4096` on Pro), relying on ModernBERT's RoPE for up to `8192` at inference; inputs longer than `max_length` use **sliding-window chunking with max-risk aggregation** to prevent tail-padding bypasses.
- **Threshold & API contract:** Single calibrated threshold on `1 - P(SAFE)` tuned for `<= 3%` hard-negative FPR; `label` always agrees with `is_safe` (returns `"SAFE"` when below threshold, otherwise the higher-probability injection class).
- **ONNX scope:** v1 verifies **Python `onnxruntime` CPU** inference (INT8 + FP32 under `onnx/`); in-browser `Transformers.js` verification is deferred out of v1.
- **Colab setup:** Notebook supports both a GitHub `pip install` URL and a one-file zip bundle (`scripts/package_for_colab.py`) so it runs on a fresh Colab T4 even without pushing to GitHub first.
- **Project directory:** `/Users/logan/.gemini/antigravity/scratch/agent-guardrail`.

## 7. Left to the Builder

- Exact hyperparameter defaults within standard ModernBERT fine-tuning ranges (learning rate `2e-5`–`5e-5`, warmup ratio, weight decay, epoch count `2`–`4`).
- Exact synthetic wrapper templates (Markdown, email, JSON/MCP, code) and benign hard-negative corpus generation details.
- Exact `optimum` / `onnxruntime` quantization flags needed for ModernBERT ops compatibility.
- Placeholder Hugging Face repo ID (e.g., `your-username/agent-guardrail-modernbert-base`) in the notebook upload cell and Model Card template.
