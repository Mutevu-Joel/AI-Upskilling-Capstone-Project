"""Notebook regressions use fixtures, never substitute for executed Gemma checks."""

import ast
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

from packaging.requirements import Requirement

from msituguide.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def notebook_cells():
    notebook = json.loads((ROOT / "notebooks/colab_workflow.ipynb").read_text())
    return {cell["id"]: cell for cell in notebook["cells"]}


def test_notebook_is_valid_and_has_no_saved_execution_outputs():
    cells = notebook_cells()
    for cell in cells.values():
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
            code = "".join(cell["source"])
            if not code.startswith("%pip"):
                ast.parse(code)
    auth = "".join(cells["authenticate"]["source"])
    assert '"--without-pip"' in auth and '"--python"' in auth
    assert '"--no-add-to-git-credential"' in auth


def test_numpy_selection_supports_python_313_without_breaking_legacy_wheels():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirements = [Requirement(item) for item in project["project"]["optional-dependencies"]["ml"]]
    numpy = [item for item in requirements if item.name == "numpy"]
    for python, accepted, rejected in [("3.12", "1.26.4", "2.1"), ("3.13", "2.1", "1.26.4")]:
        selected = [item for item in numpy if item.marker.evaluate({"python_version": python})]
        assert len(selected) == 1
        assert accepted in selected[0].specifier
        assert rejected not in selected[0].specifier


def test_notebook_smoke_directly_calls_generator_for_each_language(monkeypatch):
    calls = []
    saved = []

    class GeneratorFixture:
        settings = Settings(backend="gemma")
        model = None
        resolved_revision = "fixture-not-a-real-model-revision"

        def complete(self, question, hits):
            calls.append(question.language)
            self.model = SimpleNamespace(device="fixture", dtype="fixture")
            return "Synthetic unreviewed fixture output."

    guide = SimpleNamespace(
        generator=GeneratorFixture(),
        retriever=SimpleNamespace(search=lambda *_: []),
        top_k=4,
        corpus=SimpleNamespace(fingerprint="fixture-corpus"),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)),
    )
    monkeypatch.setattr("msituguide.service.create_guide", lambda _: guide)
    monkeypatch.setattr("msituguide.storage.write_json", lambda path, report: saved.append(report))
    code = "".join(notebook_cells()["gemma-smoke"]["source"])
    exec(
        compile(code, "colab-smoke-fixture", "exec"),
        {"Path": Path, "subprocess": SimpleNamespace(check_output=lambda *_, **kw: "fixture-code")},
    )
    assert calls == ["en", "sw"]
    assert len(saved) == 3  # two checkpoints and the final manifest
    assert saved[-1]["kind"] == "unreviewed_real_inference_smoke_check"
    assert len(saved[-1]["records"]) == 2
    assert [row["language"] for row in saved[-1]["records"]] == ["en", "sw"]
    assert saved[-1]["code_revision"] == "fixture-code"
