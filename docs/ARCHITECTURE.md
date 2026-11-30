# Architecture and trust boundaries

MsituGuide is a local research application, not an access-control or permit system. The intended users are researchers and reviewers exploring guidance for forest-adjacent communities in Kenya, in English and Kiswahili.

```text
Pinned source register → bounded HTTPS download → SHA-256 → PDF extraction
                                                        ↓
                               versioned page/section passages + corpus fingerprint
                                                        ↓
Question → conservative policy → BM25 (+ optional E5/FAISS) → evidence
              ↓                                         ↓
       clarify / refer                     optional Gemma draft (strict JSON)
                                                        ↓
                                  citation-ID and output checks → research response
```

## Responsibilities

- `models.py`: validated, immutable boundary records. Approvals require an identified reviewer; candidate data never defaults to approved.
- `sources.py`: explicit public HTTPS host allowlist, redirect validation, bounded responses, PDF signature and pinned digest checks. No arbitrary URLs, uploads or scraping search results at query time.
- `ingest.py`: loss-minimising text cleanup, exclusion of known front matter, section-aware page chunks with overlap, stable passage IDs. Continued sections retain their label across pages. PDF page numbers are distinct from printed legal page numbers.
- `storage.py`: atomic replacements and corpus fingerprint validation. Corpus JSON and `allow_pickle=False` embedding arrays avoid arbitrary pickle deserialization. Local writable files are trusted research assets, not signed or tamper-proof records.
- `retrieval.py`: deterministic BM25 baseline with explicit glossary; optional pinned multilingual E5 embeddings and exact FAISS search, fused by reciprocal rank. Embedding manifests prevent reuse with a different corpus/model.
- `policy.py`: separates unsafe/out-of-scope questions, current-local confirmation and general explanations. Familiar “Can I” activity questions no longer stop at a generic referral; current-local questions can include general rules while remaining referrals. These rules are heuristics, not complete intent detection or legal reasoning.
- `guidance.py` / `resources/guidance.json`: 23 developer-authored bilingual topic summaries, separate from model generation and training targets. Topic patterns support ordinary and compound phrasing; ambiguous keywords require forestry context. Every summary requires its pinned corpus and all source/page/provision/text anchors. Missing anchors suppress that summary. No expert approval is implied.
- `generation.py`: lazy model loading, pinned resolved revision, no remote model code, actual Gemma chat template, deterministic decoding and explicit token limits. A failure never becomes a pretend Gemma response.
- `service.py`: never trusts a model-created URL, page number or quotation. Citations are looked up by returned passage IDs in the retrieved set. Invalid JSON, unknown/duplicate IDs, missing answer support, explicit permission grants or injected links are rejected.
- `evaluation.py` / `training.py`: mechanical checks separated from human judgement; reviewed legal-answer export and a reproducible adapter recipe. `research.py` provides a separately labelled, opt-in synthetic excerpt/format experiment without altering approval statuses.
- `ui.py` / `cli.py`: local interfaces over the same service. The UI uses plain text for model outputs and source text, not unsafe HTML. It caches the model/index, not questions.
- `web_export.py` / `web/`: the deployed browser-only app. Source passages, shared policy and the guidance catalogue are exported with checksums; JavaScript applies the same anchored-summary checks and lexical fallback. Twenty-six shared English/Kiswahili question fixtures exercise both implementations. Questions are not transmitted to a model/backend, persisted or interpolated into HTML. GitHub Pages serves only the declared static output, not the repository or local model/credential cache.

## Important limits

The small research index uses a single native CPU thread for FAISS/PyTorch and defaults `OMP_NUM_THREADS` to 1 before loading the optional runtime. This avoids a reproduced Intel-macOS encoder/search threading crash and makes the local demo predictable; it is not a tuned high-throughput service. If a host process has already initialised incompatible native libraries, start a fresh process with `OMP_NUM_THREADS=1`.

ID validity is **not** citation entailment. A model can cite a real passage while misstating it, omitting a qualification, translating incorrectly, or combining incompatible provisions. A high retrieval score is not factual confidence. The lexical minimum-overlap check only detects obviously empty support; it cannot certify sufficiency. Page boundaries can separate conditions from a provision; reviewers must inspect surrounding pages. Whole-source context and all exceptions are not guaranteed in the top-k passages.

Prompt injection defence combines explicit data boundaries, no model tools, strict response schema, independently constructed citations, policy routing and a limited output filter. It is not a proof against adversarial instructions. No financial transactions, permit issuance, filesystem actions, external messaging or web browsing are available to the model.

Evidence mode now includes authored summaries but remains distinct from the bilingual generated assistant. Its quotations remain in the original English. The summaries, Gemma explanations and Kiswahili meaning require independent review. Topic/provision matching does not prove the interpretation is legally complete. The supplied legal snapshots have unresolved currency/applicability questions, including an Act revision-label mismatch and later reported amendments.

## Privacy and deployment

No application question history, analytics, account identifiers or vectorized user queries are stored by default. The source collection is public legislation, not student registration data or private community records. Benchmark files contain only the selected evaluation cases; do not substitute personal/community information without an approved governance plan.

The local Python UI is a loopback-bound Streamlit demo. The deployed prototype is a public, HTTPS GitHub Pages evidence viewer containing only public legislative passages and metadata. It has no model-serving endpoint, user accounts, paid API calls or server-side query storage. Host/browser infrastructure may retain access logs outside this application's control. A future generated-answer service needs authentication, TLS, patching, rate limits, retention/incident controls, stakeholder consent and human escalation. Do not infer authoritative community readiness from prototype deployment.

For a serious incorrect answer: stop using the affected feature/source, retain a redacted reproducible case with the corpus/model revisions, obtain forestry/legal and bilingual review, correct the source or implementation, rerun regression and held-out evaluation, and document the change before resuming.
