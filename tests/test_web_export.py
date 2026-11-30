import hashlib
import json

from msituguide.policy import UNSAFE, route_question
from msituguide.web_export import export_web_data


def test_public_web_export_contains_only_declared_evidence_and_shared_policy(corpus, tmp_path):
    manifest = export_web_data(corpus, tmp_path)
    assert manifest["engine"] == "browser_bm25_with_source_anchored_guidance"
    assert manifest["source_count"] == 1 and manifest["passage_count"] == 3
    data = json.loads((tmp_path / "corpus.json").read_text())
    assert data == corpus.model_dump(mode="json")
    for filename, checksum in manifest["sha256"].items():
        assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() == checksum
    policy = json.loads((tmp_path / "policy.json").read_text())
    assert policy["patterns"]["UNSAFE"] == UNSAFE.pattern
    assert route_question("Can I collect forest firewood today?").reason == "local_confirmation"
    assert "not sent" in manifest["privacy"]
    guidance = json.loads((tmp_path / "guidance.json").read_text())
    assert guidance["review_status"] == "pending"
    assert guidance["corpus_fingerprint"] != corpus.fingerprint  # No claims inherit fixture data.
