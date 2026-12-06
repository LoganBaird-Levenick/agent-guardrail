import json
import zipfile
from pathlib import Path
from scripts.package_for_colab import build_colab_zip


def test_colab_zip_contains_package_and_pyproject(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    out = build_colab_zip(repo_root, tmp_path / "agent_guardrail_colab.zip")
    assert out.exists()
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
    assert "pyproject.toml" in names
    assert "src/agent_guardrail/train.py" in names
    assert "MODEL_CARD_TEMPLATE.md" in names


def test_colab_notebook_is_valid_nbformat_and_covers_pipeline():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_on_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for expected in (
        "colab_free_t4",
        "build_dataset",
        "train_model",
        "run_evaluation",
        "export_to_onnx",
        "Guardrail.from_pretrained",
        "render_model_card",
    ):
        assert expected in full_source
