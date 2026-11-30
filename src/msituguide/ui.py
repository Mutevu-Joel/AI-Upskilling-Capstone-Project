"""Local-only Streamlit demonstration. Run from the repository root."""

from __future__ import annotations

import streamlit as st

from msituguide.config import Settings
from msituguide.models import Language, Question
from msituguide.policy import DISCLAIMER
from msituguide.service import Guide, create_guide
from msituguide.storage import load_corpus


def main() -> None:
    st.set_page_config(page_title="MsituGuide · Forestry evidence", page_icon="🌿", layout="wide")
    st.caption("CONSERVATION TECH  /  AI RESEARCH FOUNDATIONS CAPSTONE")
    st.title("MsituGuide")
    st.markdown("Understand forest-use documents. **See the evidence. Know the limits.**")
    settings = Settings.from_env()
    with st.sidebar:
        st.header("Research settings")
        language_label = st.selectbox("Language / Lugha", ["English", "Kiswahili"])
        backend = st.selectbox(
            "Response engine",
            ["evidence", "gemma"],
            index=0 if settings.backend == "evidence" else 1,
            help="Evidence provides source-anchored summaries and source text. Gemma requires locally authenticated weights.",
        )
        retrieval = st.selectbox(
            "Retrieval", ["lexical", "hybrid"], index=0 if settings.retrieval == "lexical" else 1
        )
        st.caption(
            "Lexical: BM25 + a small bilingual glossary. Hybrid: BM25 + multilingual E5/FAISS."
        )
        st.divider()
        st.markdown(
            "**Privacy**\n\nDo not enter admission numbers, names, contact details or precise locations. Questions are not written to application logs or a database."
        )
        st.caption("Local research demo — not an official Kenya Forest Service service.")
    language: Language = "en" if language_label == "English" else "sw"
    st.warning(DISCLAIMER[language])
    if not settings.corpus_path.exists():
        st.info(
            "First prepare the source collection locally. No model or document is downloaded just by opening this page."
        )
        st.code("msituguide prepare", language="bash")
        return
    try:
        corpus = load_corpus(settings.corpus_path)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    evidence_tab, sources_tab, about_tab = st.tabs(
        ["Ask / Uliza", "Source register", "About & review gates"]
    )
    with evidence_tab:
        st.caption(
            f"{len(corpus.sources)} source snapshots · {len(corpus.passages)} passages · engine: {backend}"
        )
        with st.expander("Example questions"):
            st.write("Can I graze livestock, cut trees or plant trees in a forest?")
            st.write("Naweza kuchunga mifugo, kukata miti au kupanda miti msituni?")
            st.write(
                "What does section 49 of the 2016 forest Act say about honey and CFA agreements?"
            )
            st.write("Sheria ya Misitu ya 2016 inasema nini kuhusu ukusanyaji wa mitishamba?")
            st.write("Can I collect firewood in Karura today? (Requires local confirmation.)")
        with st.form("question_form"):
            text = st.text_area(
                "Your question / Swali lako",
                max_chars=1500,
                placeholder="Ask about firewood, grazing, honey, medicinal plants or CFA participation…",
            )
            submitted = st.form_submit_button("Get an answer / Pata jibu", type="primary")
        if submitted:
            try:
                configured = Settings.model_validate(
                    {**settings.model_dump(), "backend": backend, "retrieval": retrieval}
                )
                with st.spinner("Searching source snapshots…"):
                    answer = _guide(configured.model_dump_json(), corpus.fingerprint).answer(
                        Question(text=text, language=language)
                    )
                st.subheader(
                    {
                        "evidence": "Relevant evidence",
                        "answer": "Draft explanation",
                        "refer": "Confirm with the responsible office",
                        "clarify": "Please clarify",
                    }[answer.disposition]
                )
                # Treat model text as text, not executable HTML/Markdown or external links.
                st.text(answer.introduction or answer.text)
                for item in answer.guidance:
                    st.subheader(item.title)
                    st.text(item.text)
                    numbers = [
                        str(index)
                        for index, citation in enumerate(answer.citations, 1)
                        if citation.passage_id in item.passage_ids
                    ]
                    st.caption("Sources / Vyanzo: " + ", ".join(numbers))
                if answer.next_steps:
                    st.subheader("Before you act / Kabla ya kuanza")
                    for step in answer.next_steps:
                        st.text(step)
                for i, citation in enumerate(answer.citations, 1):
                    with st.expander(
                        f"[{i}] {citation.title} · PDF p. {citation.page} · section/rule {citation.section}",
                        expanded=i == 1,
                    ):
                        st.text(citation.quote)
                        st.caption(
                            f"Version: {citation.version} | Expert review: {citation.review_status}"
                        )
                        st.link_button("Open original PDF", f"{citation.url}#page={citation.page}")
                        st.caption(f"Passage ID: {citation.passage_id}")
                st.caption(
                    f"Reason: {answer.reason} · corpus {answer.corpus_fingerprint[:12]} · research only"
                )
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))
    with sources_tab:
        st.info(
            "All supplied sources await legal/forestry review. A published PDF is not proof that the text is the latest applicable law."
        )
        for source in corpus.sources:
            st.subheader(source.title)
            st.write(source.version)
            st.warning(source.notes)
            st.caption(f"Checked {source.checked_on} · {source.review_status} · {source.publisher}")
            st.link_button("Source document", source.url, key=source.id)
            with st.expander("Integrity and reuse"):
                st.code(source.sha256)
                st.write(source.reuse_notes)
    with about_tab:
        st.write(
            "MsituGuide is an English–Kiswahili research prototype for selected Kenyan forestry questions. It cannot issue permits, settle disputes or confirm current local restrictions."
        )
        st.write(
            "Evidence mode is functional without model weights. It offers developer-authored bilingual summaries where source anchors match, with English source quotations. Summaries and translations are unreviewed, not certified. Other questions fall back to original evidence or explicit limits. Gemma mode separately drafts explanations and requires its own evaluation."
        )
        st.write(
            "Citation IDs are checked against retrieved passages. That does not prove the generated explanation follows from the passages."
        )
        st.markdown(
            "Before community use: verify current source versions and applicability, commission forestry/legal and bilingual review, complete held-out evaluation, and review privacy and deployment controls."
        )
        st.caption(
            "The 100 candidate prompts are author-generated and unreviewed. No factual-accuracy or production-readiness claim is made."
        )


@st.cache_resource(show_spinner=False)  # type: ignore[untyped-decorator]
def _guide(settings_json: str, fingerprint: str) -> Guide:
    # The fingerprint participates in the cache key; changed corpora cannot reuse an old index.
    return create_guide(Settings.model_validate_json(settings_json))


if __name__ == "__main__":
    main()
