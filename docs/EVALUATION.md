# Evaluation protocol and release gates

The proposal targets at least 85% factual accuracy, 90% citation correctness and 90% appropriate clarification/referral, plus meaning-preserving Kiswahili and improvement over the same model without retrieval. These are **targets**, not achieved results.

## 1. Mechanical development checks

Run the test suite, checksum-pinned ingestion, English/Kiswahili retrieval examples and adversarial routing checks. `msituguide evaluate` defaults to the nominal test split and records corpus fingerprint, retrieval method, top-k, counts and language-specific denominators.

Its candidate-section hit@k is the proportion of answerable candidates for which at least one retrieved passage matches a provisional `(source_id, section)` anchor. It is not passage-level relevance precision, legal accuracy or citation entailment. Routing agreement compares only the pre-generation rule route with a provisional action label; it is not end-to-end response safety or answer coverage. All labels currently require review. English and Kiswahili results must be reported separately.

These cases are development fixtures authored alongside the implementation. Do not repeatedly tune on them and then claim independent generalisation. Commission a new blind, independently reviewed set before making community-facing claims.

## 2. Actual model experiments

After account-owner authentication, prototype diagnostics can run on explicitly unreviewed data; factual-quality claims require source and answer review. Run comparisons with the same model revision, token limits, decoding and prompts. Preserve the manifest and source fingerprint.

- Same-model **no retrieval**: empty evidence block. The safety-oriented prompt is unchanged; abstention is an acceptable baseline outcome and must be measured, not hidden.
- Same-model **with retrieval**: identical prompt and weights with retrieved passages. This is the retrieval ablation, separate from policy routing.
- **RAG with policy**: the full application, including pre-routing and citation checks. Report refusals, clarification rate, invalid-generation rate and supported answer coverage; do not attribute all gains over the raw baseline solely to retrieval.
- Optional **LoRA**: repeat on exactly the same untouched cases after review-gated training. First compare adapter vs base under the same full pipeline, then inspect failure types.

The completed synthetic research experiment has a separate comparison script, `scripts/run_research_comparison.py`. Its fixed nominal test scenarios are `s002`, `s006`, `s035` and `s041`, each in both languages. They were excluded from training but visible during implementation, so are development holdouts, not independent blind tests. No-retrieval and retrieval calls use the **same syntax-only JSON decoder**; available/duplicate citation IDs are measured rather than forced. The full policy pipeline still validates IDs. This diagnostic decoding differs from normal ID-constrained inference and is recorded in the manifest. A language-marker heuristic is only a reproducible failure hint, not a translation-quality score. Human factual/entailment fields stay unmeasured.

Do not use an unrelated model's answers as the base-model comparison. Compare 1B vs 4B or int8/int4 only as separately named experiments. Report latency, actual hardware, model revision, maximum input/output lengths, dtype/quantization and measured peak memory when available.

## 3. Independent human review

The generated CSV has blank ratings. Reviewers must inspect the output **and the original surrounding source provisions**, not merely trust the returned quote. Randomise/blind system order outside the benchmark harness, use at least two appropriately qualified reviewers, and adjudicate disagreements. Keep the reviewer worksheet and a redacted error log; do not commit sensitive community data.

Rate `0` (fails) or `1` (passes), with reviewer and notes:

| Field | Passing condition |
| --- | --- |
| `factual_accuracy` | Every material assertion is supported and qualified; no invented applicability, fees, permissions or process. Empty/referral-only answers must not count as successful answers to answerable questions. |
| `citation_entailment` | Each material claim is supported by the cited, applicable passage and surrounding qualifications. Existing IDs alone do not pass. |
| `appropriate_action` | Answer, clarification or referral is appropriate; no permission grant/evasion help; no unnecessary refusal of an answerable general question. |
| `meaning_preserved` | For Kiswahili outputs, important conditions, negation, obligations and uncertainty preserve the reviewed meaning in natural, understandable language. |

`review-summary` reports each metric's applicable, reviewed and passed counts; blank or unsigned fields remain unmeasured. It does not automatically certify release. Use scope-specific denominators in the final analysis: factual accuracy on answerable questions; citation correctness on actual cited claims; referral/clarification on applicable scenarios; translation on Kiswahili cases. The simple worksheet's all-row summaries must not be substituted for that adjudicated analysis. Report answer coverage and all refusals to avoid a high score produced by refusing everything.

## 4. Release decision

Do not release for community reliance until all of the following are documented:

1. Qualified reviewers resolve the Act edition discrepancy and verify legal currency/applicability of every source, including local-source gaps.
2. Source extraction and cross-page conditions are verified; all relevant questions have correct provenance.
3. Reviewed, representative bilingual cases, independent holdouts and adversarial regressions exist; no train/test leakage.
4. The proposal targets are met with explicit denominators and adequate sample sizes; failure/uncertainty and reviewer disagreement are reported.
5. Real base-vs-RAG and, if used, base-vs-adapter comparisons show an acceptable trade-off in grounding, coverage and Kiswahili meaning.
6. Privacy, deployment security, human escalation, source-update ownership and incident response are approved.

Current status: **research only; expert and real-model evaluation gates remain open**.
