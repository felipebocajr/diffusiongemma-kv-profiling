from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    "notebook_name",
    [
        "01_kv_cache_profiling.ipynb",
        "02_memory_composition.ipynb",
        "03_int4_canvas256_experiment.ipynb",
    ],
)
def test_notebook_is_valid_json_with_compilable_code(notebook_name: str) -> None:
    path = PROJECT_ROOT / "notebooks" / notebook_name
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    cells = payload["cells"]
    assert cells
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{path}:{index}", "exec")


def test_notebooks_keep_native_execution_opt_in_and_contain_no_aws_logic() -> None:
    for path in sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell["source"]) for cell in payload["cells"] if cell["cell_type"] == "code"
        )
        lowered = source.lower()
        assert "dgkv_run_native" in lowered
        assert "subprocess.run" in source
        assert ('"-m"' in source and '"dgkv"' in source) or "run_quant_experiment.sh" in source
        assert "s3" not in lowered
        assert "aws" not in lowered
