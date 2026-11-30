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

### Acquisition, processing and change control

`msituguide prepare` verifies the pinned bytes before extraction. The raw PDFs remain local. Covers, copyright notices and contents pages are excluded using reviewed front-matter offsets, not by deleting words from legal provisions. Unicode and negation are retained; whitespace is normalised. Chunks are bounded and overlapped within a PDF page/section, with continued section labels carried to the next page. The corpus manifest includes full source metadata and a fingerprint.

Hash mismatch means stop and inspect. A source update requires verifying its origin, edition, status, relevant changes and reuse terms; adjusting extraction offsets if necessary; reviewing extracted text and cross-page exceptions; rebuilding the corpus/embedding index; and rerunning evaluation. Do not overwrite checksums just to make a failed download pass.

The Gazette PDF's embedded text contains extraction/OCR artefacts (for example in the word “permission”). The pipeline preserves rather than guesses corrections. These require visual comparison against the PDF and manual correction/provenance before any accuracy claim; checksum verification alone does not validate extracted wording.

### Rights and attribution

The rules PDFs credit **Kenya Law and Laws.Africa**. Their page-2 notices state that legislative content is not copyrighted and that the PDF copy is **CC BY-NC-SA 4.0**. Preserve attribution and the applicable non-commercial/share-alike conditions for copied/adapted PDF material. The Gazette PDF and hosting website have their own notices. The project does not grant a blanket licence to third-party material or redistribute any of these PDFs in Git. Evaluate reuse terms separately for any commercial/public product or redistributed extract/index.

## Candidate QA/evaluation data

100 original author-generated prompts (50 paired English–Kiswahili scenarios) cover CFA formation, management agreements, honey, herbs, firewood, grazing, permission questions, ambiguity, evasion attempts and out-of-scope requests. `scripts/build_candidate_cases.py` is the reproducible authoring source. No course/student responses were harvested.

- Split seed 42; 30 training scenarios, 10 validation, 10 test; respectively 60/20/20 prompts.
- Paired languages share a scenario and split. No exact duplicate prompts or scenario overlap across splits is accepted by the loader.
- Candidate section anchors are provisional retrieval hypotheses, not gold legal annotations.
- All examples have `review_status=pending`, no reviewer and no reference answer. **They are not currently training data.**
- These closely related, author-written scenarios do not establish population representativeness or fully independent semantic holdouts. They have been visible to the developer. A future blind evaluation needs new, independently collected/reviewed cases, including paraphrases and code-switching.

Required before training/evaluating factual quality: a qualified forestry/legal reviewer verifies interpretation and currency; a bilingual reviewer checks naturalness and meaning; reviewers correct labels, add complete qualified reference answers, and record their identity. Where experts disagree, adjudicate or mark the case unresolved rather than manufacturing a gold answer.
