import hashlib
import json

from msituguide.policy import route_question
from msituguide.web_export import export_web_data


def test_public_web_export_contains_only_declared_evidence_and_shared_policy(corpus, tmp_path):
    manifest = export_web_data(corpus, tmp_path)
    assert manifest["engine"] == "browser_bm25_evidence_only"
    assert manifest["source_count"] == 1 and manifest["passage_count"] == 3
    data = json.loads((tmp_path / "corpus.json").read_text())
    assert data == corpus.model_dump(mode="json")
    for filename, checksum in manifest["sha256"].items():
        assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() == checksum
    policy = json.loads((tmp_path / "policy.json").read_text())
    assert "do not" not in policy["patterns"]  # exports patterns, not a second hand-written policy
    assert route_question("Can I collect forest firewood today?").reason == "local_confirmation"
    assert "not sent" in manifest["privacy"]
