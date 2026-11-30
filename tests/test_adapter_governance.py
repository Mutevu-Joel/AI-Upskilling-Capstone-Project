import pytest

from msituguide.config import Settings
from msituguide.service import create_guide
from msituguide.storage import write_json


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"base_model": "other/model"}, "base model"),
        ({"base_revision": None}, "pinned"),
        ({"data": {"corpus_fingerprint": "wrong"}}, "different corpus"),
    ],
)
def test_adapter_cannot_silently_change_corpus_or_base(corpus, tmp_path, change, message):
    write_json(tmp_path / "corpus.json", corpus.model_dump(mode="json"))
    adapter = tmp_path / "experiment" / "adapter"
    adapter.mkdir(parents=True)
    write_json(
        adapter.parent / "experiment.json",
        {
            "base_model": "google/gemma-3-1b-it",
            "base_revision": "a" * 40,
            "data": {"corpus_fingerprint": corpus.fingerprint},
            **change,
        },
    )
    with pytest.raises(ValueError, match=message):
        create_guide(Settings(data_dir=tmp_path, backend="gemma", adapter_dir=adapter))


def test_adapter_pins_matching_base_revision_without_loading_weights(corpus, tmp_path):
    write_json(tmp_path / "corpus.json", corpus.model_dump(mode="json"))
    adapter = tmp_path / "experiment" / "adapter"
    adapter.mkdir(parents=True)
    write_json(
        adapter.parent / "experiment.json",
        {
            "base_model": "google/gemma-3-1b-it",
            "base_revision": "a" * 40,
            "data": {"corpus_fingerprint": corpus.fingerprint},
        },
    )
    guide = create_guide(Settings(data_dir=tmp_path, backend="gemma", adapter_dir=adapter))
    assert guide.generator.settings.model_revision == "a" * 40
    assert guide.generator.model is None
    with pytest.raises(ValueError, match="configured revision"):
        create_guide(
            Settings(
                data_dir=tmp_path, backend="gemma", adapter_dir=adapter, model_revision="b" * 40
            )
        )
