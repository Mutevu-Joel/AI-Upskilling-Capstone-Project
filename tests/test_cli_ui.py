import json
from pathlib import Path

import pytest

from msituguide.cli import main
from msituguide.config import Settings
from msituguide.memory import inference_memory_gb, training_memory_gb
from msituguide.storage import write_json


def test_lecture_memory_example_and_precisions():
    assert training_memory_gb(8e9, 2, 10) == 74.0
    assert inference_memory_gb(1e9, 4) == 4.0
    assert inference_memory_gb(1e9, 2) == 2.0
    assert inference_memory_gb(1e9, 0.5) == 0.5
    with pytest.raises(ValueError):
        inference_memory_gb(-1, 2)


def test_explicit_settings(monkeypatch):
    monkeypatch.setenv("MSITUGUIDE_BACKEND", "evidence")
    monkeypatch.setenv("MSITUGUIDE_DATA_DIR", "/tmp/test-msituguide")
    settings = Settings.from_env()
    assert settings.backend == "evidence"
    assert settings.data_dir == Path("/tmp/test-msituguide")


def test_cli_ask_and_error_exit(corpus, tmp_path, capsys):
    write_json(tmp_path / "corpus.json", corpus.model_dump(mode="json"))
    assert main(["--data-dir", str(tmp_path), "ask", "forest honey agreement", "--json"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["backend"] == "evidence"
    assert main(["--data-dir", str(tmp_path / "missing"), "ask", "forest honey"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_memory_and_doctor(capsys):
    assert (
        main(["memory", "--params", "8e9", "--bytes-per-param", "2", "--activation-gb", "10"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["training_gb"] == 74.0
    assert main(["doctor"]) == 0
    assert json.loads(capsys.readouterr().out)["credentials_inspected"] is False


def test_ui_missing_corpus_and_evidence_submit(corpus, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MSITUGUIDE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSITUGUIDE_BACKEND", "evidence")
    monkeypatch.setenv("MSITUGUIDE_RETRIEVAL", "lexical")
    ui = Path(__file__).resolve().parents[1] / "src/msituguide/ui.py"
    app = AppTest.from_file(str(ui)).run()
    assert not app.exception
    assert "prepare" in app.code[0].value
    write_json(tmp_path / "corpus.json", corpus.model_dump(mode="json"))
    app = AppTest.from_file(str(ui)).run()
    app.text_area[0].set_value("forest honey agreement")
    app.button[0].click().run()
    assert not app.exception
    assert any("Evidence-only" in item.value for item in app.text)
