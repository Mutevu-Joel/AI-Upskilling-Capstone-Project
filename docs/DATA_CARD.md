# Data card

Status checked **30 November 2026**. Purpose: academic investigation of evidence-grounded responses about selected Kenyan forestry provisions. No private documents, student details, community interviews or personal identifiers are included.

## Actual retrieval corpus

The [State Department for Forestry publication page](https://forestry.go.ke/acts-regulations) supplies the three registered PDF links. The complete machine-readable register is `src/msituguide/resources/sources.json`, including URLs, SHA-256 digests, body start pages, version notes and reuse notices.

| Source ID | Downloaded text | Review issue |
| --- | --- | --- |
| `forest-act-2016` | Forest Conservation and Management Act, No. 34 of 2016, original Gazette PDF; 61 PDF pages | Portal says “Revised 2022,” but the linked PDF appears to be the original 2016 Gazette text. Do not describe it as a consolidated or current edition. Amendments, commencement and applicability need review. |
| `participation-rules-2009` | Participation in Sustainable Forest Management Rules, LN 165 of 2009; snapshot as at 31 December 2022; 45 PDF pages | Check subsequent amendments/repeal and relationship to the 2016 Act. |
| `harvesting-rules-2009` | Harvesting Rules, LN 185 of 2009; snapshot as at 31 December 2022; 13 PDF pages | Check subsequent amendments/repeal, scope and local requirements, including the firewood provisions. |

Every source is `published_reference` but **review_status=pending**. Published is not equivalent to current or approved. Draft 2025 regulations on the portal are intentionally excluded. Local forest management agreements, station notices, permit conditions, current fee schedules and closures are absent. Missing information must not be inferred from a national provision.

The Department also publishes an [announcement concerning later amendments](https://forestry.go.ke/he-president-william-s-ruto-phd-cgh-assents-forest-conservation-and-management-amendment-act-2025). That announcement is not a consolidated Act and has not been substituted for the pinned legislative text. The application explicitly qualifies answers as explanations of dated snapshots, not a statement of current law.

## Authored everyday explanations

`resources/guidance.json` contains 23 developer-authored English/Kiswahili topic summaries and practical confirmation questions. These are **not model outputs, expert-reviewed interpretations or new training gold data**. They distinguish public/provisional-forest restrictions from community/private forest questions, and provide explicit limits for fees, local permission and the missing charcoal-specific rules.

Each summary specifies the exact source ID, PDF page, section and required text fragments for all supporting anchors. The catalogue is pinned to the existing corpus fingerprint. Missing or changed evidence prevents that summary from being displayed. Page checks are important because forms and schedules can repeat numbered clauses. The original passages and conditions remain available beside each explanation.

Twenty-six English/Kiswahili paraphrase, compound-question and safety cases in `web/tests/questions.json` are shared by Python and browser tests. They are developer-visible regression fixtures, not independent factual or translation evaluation. All 23 topic titles are also tested in both languages. Passing these checks verifies matching, provenance and cross-implementation behaviour—not legal accuracy, exhaustive coverage or Kiswahili quality.

### Acquisition, processing and change control

`msituguide prepare` verifies the pinned bytes before extraction. The raw PDFs remain local. Covers, copyright notices and contents pages are excluded using reviewed front-matter offsets, not by deleting words from legal provisions. Unicode and negation are retained; whitespace is normalised. Chunks are bounded and overlapped within a PDF page/section, with continued section labels carried to the next page. The corpus manifest includes full source metadata and a fingerprint.

Hash mismatch means stop and inspect. A source update requires verifying its origin, edition, status, relevant changes and reuse terms; adjusting extraction offsets if necessary; reviewing extracted text and cross-page exceptions; rebuilding the corpus/embedding index; and rerunning evaluation. Do not overwrite checksums just to make a failed download pass.

The Gazette PDF's embedded text contains extraction/OCR artefacts (for example in the word “permission”). The pipeline preserves rather than guesses corrections. These require visual comparison against the PDF and manual correction/provenance before any accuracy claim; checksum verification alone does not validate extracted wording.

### Rights and attribution

The rules PDFs credit **Kenya Law and Laws.Africa**. Their page-2 notices state that legislative content is not copyrighted and that the PDF copy is **CC BY-NC-SA 4.0**. Preserve attribution and the applicable non-commercial/share-alike conditions for copied/adapted PDF material. The Gazette PDF and hosting website have their own notices. No PDF is redistributed in Git. The web prototype includes the extracted legislative passages and original attribution/version/reuse metadata in `web/public/corpus.json`; it does not include covers, logos or PDF layouts. This does not grant a blanket licence to third-party material. Commercial or authoritative reuse requires a separate assessment.

## Candidate QA/evaluation data

100 original author-generated prompts (50 paired English–Kiswahili scenarios) cover CFA formation, management agreements, honey, herbs, firewood, grazing, permission questions, ambiguity, evasion attempts and out-of-scope requests. `scripts/build_candidate_cases.py` is the reproducible authoring source. No course/student responses were harvested.

- Split seed 42; 30 training scenarios, 10 validation, 10 test; respectively 60/20/20 prompts.
- Paired languages share a scenario and split. No exact duplicate prompts or scenario overlap across splits is accepted by the loader.
- Candidate section anchors are provisional retrieval hypotheses, not gold legal annotations.
- All original candidates retain `review_status=pending`, no reviewer and no reference answer. They are not expert-labelled training gold data. The separately documented synthetic task below derives machine targets without changing those statuses.
- These closely related, author-written scenarios do not establish population representativeness or fully independent semantic holdouts. They have been visible to the developer. A future blind evaluation needs new, independently collected/reviewed cases, including paraphrases and code-switching.

Required before training/evaluating factual quality: a qualified forestry/legal reviewer verifies interpretation and currency; a bilingual reviewer checks naturalness and meaning; reviewers correct labels, add complete qualified reference answers, and record their identity. Where experts disagree, adjudicate or mark the case unresolved rather than manufacturing a gold answer.

## Synthetic research training dataset

The completed prototype experiment uses `msituguide export-research-training`, implemented in `research.py`. This is **format, excerpt-copying and bilingual-framing adaptation**, not supervised training on expert legal interpretations. Source passages are retrieved with the fixed lexical baseline. A positive target copies at most 350 characters verbatim, labels the excerpt incomplete, requests surrounding context and current confirmation, and cites one actual passage ID. The Kiswahili wrapper explicitly identifies the quotation as English, not a translation. Other targets copy the application's authored clarification/referral templates. Candidate legal anchors and answers are not promoted to approved annotations.

| Partition | English | Kiswahili | Excerpt targets | Referral targets | Clarification targets |
| --- | --- | --- | --- | --- | --- |
| Train | 30 | 30 | 37 | 19 | 4 |
| Validation | 10 | 10 | 6 | 6 | 8 |
| Test candidates excluded from training | 10 | 10 | not used | not used | not used |

The one-example language imbalance in excerpt targets reflects the teacher routing heuristics, not expert judgement. Shared templates, closely related scenarios and the same retrieval corpus make validation loss a narrow task measurement. A quoted excerpt may still be irrelevant, contain OCR errors, or omit decisive surrounding conditions.

Reproducibility identifiers for the executed export:

- Corpus: `1b81f970dcb9f2e003dc6e4aa15409253b20169ac7b86e7b465f638887246d34`.
- Train JSONL SHA-256: `6a810d4c66c0cda9e98013e869f99ca9da0ef7619a41306a60484146d4cfe090`.
- Validation JSONL SHA-256: `a6b1196a88eb764fb38c77be240c6da8a20e0cdbb5b622f327581f11736898d5`.
- The manifest records `human_approved=false`, no reviewers, pending source reviews, target provenance and excluded test scenario IDs. Hash checks and scenario-isolation checks run before training. Ordinary reviewed export still rejects these data; training requires an explicit `--research` flag.

These hashes describe the recorded training-code revision, not every later export. Everyday-question routing, glossary and generation instructions were subsequently changed; a fresh export must receive its own manifest and hashes. Historical adapter/comparison records have not been rewritten to imply those newer behaviours were trained or GPU-tested.

No student, course-submission or community-user data was used. Original questions, source text, machine targets and model outputs have distinct provenance; none is presented as an expert endorsement.
