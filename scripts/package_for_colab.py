"""Bundle agent-guardrail into a single zip file for zero-GitHub Google Colab upload."""

from __future__ import annotations

import zipfile
from pathlib import Path


def build_colab_zip(repo_root: Path, output_zip: Path) -> Path:
    """Package pyproject.toml, MODEL_CARD_TEMPLATE.md, and src/agent_guardrail into a zip."""
    repo_root = Path(repo_root).resolve()
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    include_files = [
        repo_root / "pyproject.toml",
        repo_root / "README.md",
        repo_root / "MODEL_CARD_TEMPLATE.md",
    ]
    src_dir = repo_root / "src" / "agent_guardrail"
    include_files.extend(sorted(src_dir.rglob("*.py")))
    include_files.extend(sorted(src_dir.rglob("*.md")))

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in include_files:
            if file_path.exists():
                arcname = file_path.relative_to(repo_root).as_posix()
                zf.write(file_path, arcname=arcname)

    return output_zip


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out = build_colab_zip(repo_root, repo_root / "dist" / "agent_guardrail_colab.zip")
    print(f"Created Colab bundle: {out}")


if __name__ == "__main__":
    main()
