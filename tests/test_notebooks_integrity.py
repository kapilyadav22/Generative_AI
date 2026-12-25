import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "generativeai"


def _parse_notebook_cell_python(source: str) -> None:
    """Validate Python syntax of a notebook cell (supporting top-level await in Jupyter)."""
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            lines.append("")
        else:
            lines.append(line)
    cleaned = "\n".join(lines)
    if not cleaned.strip():
        return
    try:
        ast.parse(cleaned, mode="exec")
    except SyntaxError:
        # Jupyter allows top-level `await`; wrap in an async function to syntax-check
        indented = "\n".join(f"    {ln}" for ln in cleaned.splitlines())
        ast.parse(f"async def __nb_cell__():\n{indented}\n", mode="exec")


def test_all_notebooks_valid_json_syntax_and_zero_errors():
    notebooks = sorted(NOTEBOOKS_DIR.rglob("*.ipynb"))
    assert len(notebooks) == 70

    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            _parse_notebook_cell_python(src)
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", (
                    f"Saved error output in {nb_path.relative_to(ROOT)} cell {idx}: "
                    f"{out.get('ename')}: {out.get('evalue')}"
                )


def test_upgraded_modules_free_of_legacy_classic_and_bugs():
    upgraded_dirs = [
        "7.RAG",
        "8.Memory",
        "9.agents",
        "10.MiddleWares",
        "11.Advanced_Topics",
    ]
    for folder in upgraded_dirs:
        for nb_path in sorted((NOTEBOOKS_DIR / folder).glob("*.ipynb")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_text = "\n".join(
                "".join(c.get("source", []))
                for c in nb.get("cells", [])
                if c.get("cell_type") == "code"
            )
            assert "langchain_classic" not in code_text, f"Legacy langchain_classic in {nb_path}"
            assert "langchain_community.chat_message_histories" not in code_text, (
                f"Deprecated langchain_community.chat_message_histories in {nb_path}"
            )

    runtime_cfg = (NOTEBOOKS_DIR / "11.Advanced_Topics/3.Runtime_Configuration.ipynb").read_text(
        encoding="utf-8"
    )
    assert "from langchain_core.runnables import ConfigurableField" in runtime_cfg
