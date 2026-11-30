"""Helpers for the notebook generator scripts: build a notebook from (kind, source) cells, execute it,
and strip the progress-bar outputs that nbconvert freezes as a meaningless "0%|" text repr."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def _is_progress_bar(output: dict) -> bool:
    """Whether a cell output is a frozen tqdm progress bar (widget or stderr text)."""
    data = output.get("data", {})
    text = "".join(data.get("text/plain", "")) if isinstance(data.get("text/plain"), list) else data.get("text/plain", "")
    if "application/vnd.jupyter.widget-view+json" in data and "%|" in (text or ""):
        return True
    if output.get("output_type") == "stream" and output.get("name") == "stderr" and "%|" in output.get("text", ""):
        return True
    return False


def strip_progress_bars(nb: nbf.NotebookNode) -> None:
    """Remove progress-bar outputs, and the widget state they used, from ``nb`` in place."""
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs if not _is_progress_bar(o)]
    # the widget state of the removed progress bars is no longer needed
    nb.metadata.pop("widgets", None)


def build_notebook(cells: list[tuple[str, str]], out: Path, execute: bool = True, timeout: int = 3600) -> None:
    """Build a notebook from ``(kind, source)`` cells, optionally execute it, and write it to ``out``."""
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src) for kind, src in cells
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    if execute:
        from nbconvert.preprocessors import ExecutePreprocessor

        ExecutePreprocessor(timeout=timeout, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out.parent)}})
        strip_progress_bars(nb)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print(f"wrote {out}" + (" (executed)" if execute else ""))
