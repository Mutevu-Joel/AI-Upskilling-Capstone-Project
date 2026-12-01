# MsituGuide capstone prototype

MsituGuide demonstrates a complete research approach to a locally relevant problem: making selected Kenyan forestry documents easier to inspect before a community member approaches the responsible forest office. The project combines traceable source data, bilingual search, real Gemma integration, a completed small LoRA experiment and explicit evaluation limits. It is a prototype, not an official legal advisory or permit service.

Live demo: [MsituGuide forest evidence workspace](https://mutevu-joel.github.io/AI-Upskilling-Capstone-Project/). The deployed app runs source-anchored authored explanations and source retrieval in the browser; Gemma and the trained adapter run in Python/Colab, not on GitHub Pages.

## Impact and local context

The intended beneficiaries are forest-adjacent community members, community forest association participants and people helping them understand published national requirements. Firewood, grazing, honey, medicinal plants and association participation provide concrete starting points. The potential benefit is a clearer, traceable conversation with the responsible authority—not replacing that authority or issuing a permission decision.

English sources are searchable through English and Kiswahili prompts. Original wording, source edition, PDF page and review status stay visible. The prototype does not yet establish usability for low-literacy users, code-switching speakers, people without reliable internet or speakers of other local languages. No field study or measured community impact is claimed.

## Responsible innovation

| Risk or stakeholder concern | Prototype response | Remaining limit |
| --- | --- | --- |
| Incorrect advice could lead to unlawful activity or livelihood harm | Display source evidence, refuse personal/current permission claims, direct users to the forest office | Heuristic routing and incomplete sources cannot establish legal safety |
| Older law or missing local rules | Edition notes, source hashes and explicit date/currency warnings | Amendments, local agreements, closures and fees require authoritative checking |
| Unequal language performance | Bilingual prompts, language-separated diagnostics, English quotations explicitly labelled | Kiswahili meaning and naturalness are not independently reviewed |
| Privacy and surveillance | Browser-side deployment; no question database, analytics or personal-data fields | Hosting/browser access logs remain outside application guarantees |
| Stakeholder exclusion | Identify community members, CFAs, forest officers, legal/forestry specialists and bilingual facilitators as future reviewers | None is represented as having approved this prototype |
| Compute cost and sustainability | BM25 web search, a 1B backbone, rank-4 adapters and free T4 training; no paid inference calls | No carbon-footprint estimate or always-on GPU service is claimed |

The appropriate next step after the hackathon is a small, consent-based stakeholder pilot with qualified forestry/legal and language review, not unmonitored authoritative deployment.

The [module 8 responsible innovation review](MODULE_8_REVIEW.md) develops the fictional community scenario, stakeholder analysis, governance brief and environmental justice plan. It keeps future participation and review separate from completed work.

## Dataset

Three checksum-pinned official-hosted document snapshots yield 427 page/section-aware passages. The original 100 authored prompts contain 50 paired scenarios. Scenario-grouped 60/20/20 splits precede training. A separate deterministic synthetic exporter creates verbatim incomplete excerpts and application-policy templates without inventing legal reference answers or falsely assigning reviewers.

The executed experiment used 60 training and 20 validation examples; test scenarios were excluded. The [data card](DATA_CARD.md) records provenance, hashes, labels, source rights, missing information, OCR issues and template/holdout limitations.

## Model and completed experiment

Gemma 3 1B Instruct is the base model. The initial real inference checks exposed repeated citations and English answers to Kiswahili prompts. A real LoRA run then trained 372,736 parameters for three epochs on a free Tesla T4. Synthetic validation loss fell from 4.3451 to 3.9514; training took approximately 124 seconds. This is evidence that the training pipeline ran, not evidence of factual or translation accuracy.

The [model card](MODEL_CARD.md) records the pinned base revision, recipe, hardware, trainable-parameter count, artifact hash and limits. The [verification record](VERIFICATION.md) separates code tests, retrieval checks, actual generation and human evaluation.

The completed matched base-versus-adapter experiment made 16 real generation calls plus eight policy-only responses. It exposed invented citations without retrieval and persistent English/truncated responses to Kiswahili RAG prompts in both models. No Kiswahili RAG quality improvement was demonstrated; no factual-quality scores were fabricated. These negative results are part of the capstone findings, not hidden failures.

## Clean coding and reproduction

The Python package separates source acquisition, immutable contracts, retrieval, routing, generation, validation, evaluation and training. Optional model dependencies do not load at import time. The browser app has no runtime dependencies, renders untrusted content as text and verifies its source-data files. Python tests, JavaScript tests, strict typing, formatting checks and package builds are reproducible; GitHub Actions performs quality checks and deploys the web app from tracked source.

For the portable demo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui,dev]'
msituguide prepare
streamlit run src/msituguide/ui.py --server.address 127.0.0.1
```

For the existing static evidence bundle:

```bash
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
python -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

For a fresh research run on an authenticated CUDA runtime:

```bash
python -m pip install -e '.[train]'
msituguide export-research-training --output .msituguide/research-contract-v1
msituguide --model-revision dcc83ea841ab6100d6b47a070329e1ba4cf78752 train .msituguide/research-contract-v1 --research --epochs 3 --output adapters/research-contract-001
python scripts/run_research_comparison.py --adapter adapters/research-contract-001/adapter --output reports/research-comparison
```

Use empty output directories, the same prepared corpus and the runtime repairs documented in `VERIFICATION.md`. Never paste authentication tokens into notebook source. The [Colab workflow](../notebooks/colab_workflow.ipynb) and [course alignment](COURSE_ALIGNMENT.md) explain the correspondence to the course.

## Demonstration sequence

1. Open the live app and ask “Can I graze livestock, cut trees or plant trees in a forest?” Inspect each general explanation and its source links. Use “More questions” to explore the 23 authored topics, not a promise of unlimited coverage.
2. Switch to Kiswahili and ask “Naweza kuchunga mifugo, kukata miti au kupanda miti msituni?” Show the separate explanations and next steps. Explain why the original quotations remain English and the summaries are not certified translations.
3. Ask whether firewood collection is allowed today. Show the local-confirmation referral rather than a permit decision.
4. Open the source register and the Act edition discrepancy.
5. Present the actual training manifest and base/adapter comparisons. Distinguish format/citation checks, validation loss and unmeasured factual quality.

Weak model results do not invalidate this prototype's research contribution. Present them alongside the useful evidence-search baseline and a specific path to improvement.
