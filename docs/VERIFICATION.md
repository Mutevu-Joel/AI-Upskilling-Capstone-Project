# Verification record — 30 November 2026

This record distinguishes executed checks from implemented but unexecuted experiments. It is not a legal, model-quality or production-readiness certification.

## Executed locally

- Python 3.12.14, macOS x86_64; no CUDA GPU used.
- `ruff check .`, `ruff format --check .`, and strict `mypy src/msituguide`: passed.
- `PYTHONPATH=src pytest --cov=msituguide --cov-report=term-missing`: **171 tests passed**, **86% statement coverage**. The suite covers anchored everyday explanations, shared bilingual question fixtures, the output-schema parser, notebook source, research-data isolation, adapter integrity, comparison diagnostics, public-bundle integrity and hardware precision selection. Fixtures/fakes test unavailable ML interfaces; coverage is not evidence that real Gemma generation/training ran. See the separately executed inference checks below.
- Wheel and source distribution built with `python -m build`; the wheel installed and the CLI ran. `pip check` found no broken requirements.
- All three actual official-hosted PDFs downloaded and SHA-256 checked; the corpus contains **427 passages**. Corpus fingerprint: `1b81f970dcb9f2e003dc6e4aa15409253b20169ac7b86e7b465f638887246d34`.
- Actual English and Kiswahili retrieval returned source passages. An explicit Act-section request returned section 49 across PDF pages 36–38, rather than unrelated rules with the same number. Current personal-permission requests were referred, including in Kiswahili.
- Local Streamlit health endpoint returned `ok`; browser interaction verified query submission, source passages/version warnings and Kiswahili referral. Automated Streamlit tests also exercised missing-corpus and successful-query states.
- The unreviewed training export was rejected as intended. Synthetic unit fixtures exercised approval, split isolation, completion-only loss masking, corpus/base-revision adapter checks and tamper detection. They are not forestry training examples.

## Actual embedding experiment

Downloaded and ran `intfloat/multilingual-e5-small`, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, on all 427 passages. All passed the 512-token budget check. The saved matrix has shape **427 × 384**, float32, with SHA-256 `6e91d1cfe6bbdbe357432ba53a425721b76c11e96e016793c579bfcf5c8a3c10`.

An Intel-macOS native threading crash was reproduced when combining encoder/search operations. Limiting FAISS/PyTorch to one CPU thread and defaulting `OMP_NUM_THREADS=1` before native initialization resolved the reproduced case; the hybrid evaluation then completed. The first attempted Xet download stalled; standard Hugging Face HTTP transfer with `HF_HUB_DISABLE_XET=1` completed. These are runtime compatibility observations, not model-quality improvements.

Selected installed optional versions: torch 2.2.2 (Intel-Mac wheel), Transformers 4.57.6, sentence-transformers 3.4.1, FAISS 1.16.0, PEFT 0.22.0, NumPy 1.26.4, pandas 2.3.3, Streamlit 1.67.0. PEFT emits deprecation warnings for this older Torch/Transformers combination. This record does not certify a training run.

## Actual Gemma inference — CPU and free Colab T4

The account owner separately authorized read-only Hugging Face access for the Colab runtime. No credentials were copied into source, committed, or mounted from Drive. An unrelated Colab request for an existing `HF_TOKEN` vault secret was cancelled. No paid compute or Google Skills lab credits were purchased.

Executed `google/gemma-3-1b-it`, pinned revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`, against the same 427-passage corpus. The paired diagnostic asks which possible community user rights section 49 of the 2016 Act lists, once in English and once in Kiswahili. These development prompts are not independent evaluation cases or approved training targets.

On the Intel Mac, real unconstrained generation produced malformed/truncated contract responses, including paragraph-valued disposition fields and object-valued citation IDs. The application rejected them. This motivated token-level JSON-schema constraints; it was not treated as a successful answer-quality result.

The live Colab runtime used Python 3.13.16, Torch 2.14.1+cu130, Transformers 4.57.6, Hub 0.36.2 and a free Tesla T4 with 15,360 MiB of device memory. All three locally downloaded official PDFs were uploaded through Colab's file picker because the cloud-side download failed. Their SHA-256 values were independently verified before reuse; preparation rebuilt the identical corpus fingerprint. No changed source bytes or unchecked replacement documents were accepted.

With `lm-format-enforcer==0.11.3`, both real outputs passed the JSON field/type contract and used only supplied citation IDs. **Both repeated a citation ID**, so the application's response validator returned `refer` / `invalid_generation`, not the generated text. The Kiswahili prompt also received an English answer. Neither factual correctness nor translation quality passed review.

The first constrained T4 diagnostic used bfloat16, reporting 25.396 s / 27.094 s for English / Kiswahili and 2.164 decimal GB peak allocated GPU memory. These were **warm loaded-model/tokenizer-index timings**, excluding download and cold initialization, not end-user service latency. Torch's default support query included emulation on this T4. Precision selection now explicitly checks native bfloat16 support, with a backwards-compatible check for older Torch; T4 selects float16 for inference and the unexecuted training recipe. [PyTorch support-query documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html).

The corrected loader then ran in Colab at code revision `af25ddb34d7b1bb0eb321d56358dde556d156135`, confirming native bfloat16 support **false** and an actual CUDA **float16** model. The same pinned tokenizer index was reused. End-to-end `Guide.answer` made a real generation call for each language, captured the raw response, and applied the normal application validator:

| Development diagnostic | English | Kiswahili |
| --- | --- | --- |
| Warm generation + validation | 24.247 s | 24.391 s |
| JSON field/type contract | passed | passed |
| IDs belong to supplied passages | passed | passed |
| Citation IDs unique | failed | failed |
| Application result | refer / invalid_generation | refer / invalid_generation |

The Kiswahili generation remained English; the application's fallback message was Kiswahili. This was not a translation-quality success. The earlier bfloat16 model remained resident during the float16 check, so that second run's total GPU peak is **not** a single-model memory measurement. No precision-related quality improvement is claimed.

The first field-by-field schema parser attempt was interrupted because of CPU token-tree overhead. Retrieved-context generation now uses the library's optimized native JSON parser; the slower special parser is limited to no-evidence research ablations to enforce an empty citation list. Schema correctness is not semantic correctness; valid IDs do not establish entailment or uniqueness.

Colab's shared global environment reported dependency conflicts with unused preinstalled Gradio/Diffusers packages after installing the Transformers-compatible Hub version. The project's actual PyTorch inference ran, but **the shared Colab environment is not `pip check` clean**. The isolated local project environment is. Use a clean, separately verified environment before training or deployment.

Live diagnostic notebook: [MsituGuide Gemma workflow](https://colab.research.google.com/drive/1UHgbzVPPxAZ6lJRCMrTBaQ71uBuajXD9). Runtime reports under `reports/gemma-smoke*.json` are unreviewed diagnostics and must not be presented as forestry guidance. Session storage is temporary; retain reviewed experiment artifacts before ending a runtime. Git notebook outputs remain cleared.

## Provisional development-fixture results

Both commands used top-k=4 and the same nominal 20-prompt test split. These author-generated candidates were visible during development and **are not an independent expert-reviewed holdout**.

| Mechanical check | Lexical | Hybrid |
| --- | --- | --- |
| Candidate section found, English | 8/8 | 8/8 |
| Candidate section found, Kiswahili | 7/8 | 3/8 |
| Pre-generation route matches provisional label | 19/20 | 19/20 |
| Expert-reviewed cases | 0 | 0 |

The semantic hybrid did **not** improve this provisional check and remains experimental. The portable lexical baseline remains the default. Do not present these fractions as factual accuracy, translation quality or achieved proposal targets. A section hit may still omit a qualification or retrieve an irrelevant part of that section. No parameter sweep was used to manufacture a favourable hybrid score. Investigate error cases with independent bilingual/domain reviewers before selecting a release configuration.

Raw local development reports are under ignored `reports/`; regenerate with:

```bash
msituguide evaluate --split test --output reports/test-lexical
msituguide --retrieval hybrid evaluate --split test --output reports/test-hybrid
```

## Completed synthetic LoRA experiment

On the free T4, `export-research-training` produced the same 60/20 JSONL hashes as the local export. Pending source/candidate approvals were preserved. The explicit `--research` run completed **three epochs / 24 optimizer steps**, using 372,736 trainable LoRA parameters and the pinned Gemma base. Trainer reported 123.9844 s training time, train loss 2.866434177, initial validation loss 4.345061779 and final validation loss 3.951419353. The detailed recipe, learning curve, hardware and artifact hash are in `MODEL_CARD.md`. These are synthetic task losses, not factual-quality scores.

The first PEFT attempt failed on Colab's incompatible preinstalled torchao 0.10.0. Updating that optional package to 0.16.0 allowed unquantized LoRA to run; its C++ extension warned that it was incompatible with Torch 2.14.1 and was not used. The CUDA allocator also printed a retry/OOM warning during training, but the run completed all 24 steps and saved the adapter. No paid compute was used. The tested runtime repairs are reflected in the Colab notebook.

A trial optimization of the zero-evidence composite decoder later produced an unsatisfiable token constraint in a real no-retrieval call; it was removed. The research comparison instead uses a native **matched syntax-only decoder** for both retrieval arms, leaving citation validity to independent checks and the application validator. Normal inference retains its original available-ID constraints. This distinction prevents a decoding difference from being misreported as a retrieval improvement.

### Completed base-versus-adapter diagnostic

At comparison code revision `ba7c4b1ee1218073636d9fbd141e7ad05e5212ef`, the actual trained adapter loaded and the paired experiment completed. Eight nominal-test development cases (`s002`, `s006`, `s035`, `s041`, each in English and Kiswahili) produced **16 actual generation calls and eight policy-only responses** across the two models. These cases were excluded from training, but were visible during implementation; they are not a blind expert holdout. The permission/out-of-scope cases were routed without model inference and are not counted as generation successes.

Every row below represents two actual generation calls. Counts measure mechanical properties, not correctness of the generated legal content.

| Model | Retrieval | Language | Valid schema | All IDs available | Unique IDs | Requested-language heuristic |
| --- | --- | --- | --- | --- | --- | --- |
| Base | none | English | 2/2 | 0/2 | 2/2 | 2/2 |
| Base | RAG | English | 2/2 | 2/2 | 2/2 | 2/2 |
| Base | none | Kiswahili | 2/2 | 0/2 | 2/2 | 1/2 |
| Base | RAG | Kiswahili | 1/2 | 1/2 | 1/2 | 0/2 |
| LoRA | none | English | 2/2 | 0/2 | 2/2 | 2/2 |
| LoRA | RAG | English | 2/2 | 2/2 | 2/2 | 2/2 |
| LoRA | none | Kiswahili | 2/2 | 0/2 | 2/2 | 2/2 |
| LoRA | RAG | Kiswahili | 1/2 | 1/2 | 1/2 | 0/2 |

All eight no-retrieval generations invented unavailable citation IDs. Both models produced an invalid/truncated Kiswahili RAG response for `s006`; their `s002` Kiswahili RAG answers remained English. **This experiment did not demonstrate an improvement in Kiswahili RAG quality.** The language column is only a documented word-marker heuristic after removing quoted excerpts, not a language detector or translation assessment. Human factual-accuracy and citation-entailment scores remain null, with zero human-reviewed cases.

In the full RAG pipeline, the base model answered one of the four answerable cases and referred three; the adapter answered two and referred two. Both invalid `s006-sw` generations were rejected. A generated referral or a mechanically accepted answer is not a correctness rating; unsupported meanings can still pass these checks.

Recorded call times ranged from 14.272 to 59.764 seconds. Model loading is excluded; the first call builds the tokenizer index, later calls reuse it, and full-pipeline timing includes routing/validation. These are diagnostic timings, not a controlled latency comparison or deployed-service benchmark. Full raw records are research artifacts and must not be served as guidance.

The original [training manifest](experiments/research-contract-v1/training.json) and [comparison summary](experiments/research-contract-v1/comparison.json) are preserved without manual metric edits. The owner-private archive contains those records, the raw diagnostic generations, the 60/20 dataset, adapter and applicable Gemma notices/terms, but no base weights or credentials. It was exported from Colab and verified locally: **1,434,691 bytes**, SHA-256 `4b9d2cb9470ea36c8d1b9d694e79f781a58c9fd82178c29aaf7f4c51f9a37acc`. Its adapter hash independently matched the training manifest.

## Deployed evidence prototype

[MsituGuide is live on GitHub Pages](https://mutevu-joel.github.io/AI-Upskilling-Capstone-Project/). The source deployment at `dd28866cd79fc99a012f348ada3d21a4d50678a8` completed successfully ([deployment run](https://github.com/Mutevu-Joel/AI-Upskilling-Capstone-Project/actions/runs/46458715341)). Browser checks confirmed all 427 passages loaded, the section-49 example returned actual PDF pages 36–38 with source links, and the local version returned a Kiswahili referral for personal/current permission. The hosted app has no GPU/model endpoint, question database or server-side question handling; it is not substituted for Gemma inference in the model experiments.

Source data and policy files are checksummed at build/load time. The standalone JavaScript test suite exercises real-corpus retrieval, bilingual queries, local-condition/evasion referrals, clarification, invalid input and source-URL validation. A locked Prettier dependency and deployment checks keep browser source readable and reproducible.

The subsequent formatting-only deployment uploaded successfully but initially saw zero artifacts in the deployment metadata query. Re-running that same job created duplicate artifact names and was also rejected. The workflow now separates build and deployment, uses the current Pages upload action, and passes a run/attempt-specific artifact name between jobs. It does not delete artifacts or bypass the deployment checks. The original live site remained available throughout.

## Everyday English and Kiswahili explanations

The browser and Python evidence mode now provide 23 developer-authored topic summaries, with source anchors, practical confirmation steps and original quotations. Ordinary “Can I graze/cut trees/plant trees?” questions and their Kiswahili equivalents no longer stop at a blanket personal-permission referral. Current-local questions remain referrals but include general source guidance where available. Missing charcoal rules and current charges are explicitly identified rather than invented.

Executed regression checks include 26 question fixtures shared between Python and JavaScript, all 23 topic titles in both languages, compound questions, stale/missing source anchors, unrelated uses of ambiguous words, evasion and medical-dose requests. The full local suite passed 171 Python tests and nine JavaScript tests. Browser interaction confirmed the compound Kiswahili question returned three distinct explanations, real source links and Kiswahili next steps. These are implementation/provenance checks, not independent legal or translation-quality ratings.

The catalogue, policy and corpus are checksummed together for the browser build. A catalogue corpus mismatch disables its explanations; every claim block also requires all declared source/page/provision/text anchors. The UI labels these as authored summaries, not Gemma generation. Later source amendments are not consolidated, and universal question coverage is not claimed.

The general-question routing, glossary, evidence selection and generation instructions changed after the recorded GPU experiments. Those historical adapter and comparison metrics belong to their stated code revisions; the new summaries have not been fine-tuned into Gemma, and no new GPU-quality improvement is asserted.

## Still required for authoritative community use

- **Model quality:** the actual Gemma checks, synthetic LoRA training and base-versus-adapter comparison above ran. Human factual/translation ratings and achieved proposal targets are not claimed; evidence-mode results are not substituted for model inference.
- **Expert legal-answer training:** no approved forestry reference answers or expert-certified adapter exist. The ordinary reviewed exporter still refuses pending examples. The completed synthetic prototype task is explicitly separate and requires research opt-in.
- **Human evaluation:** not performed. Source currency/applicability, citation entailment, factual accuracy, response coverage and Kiswahili meaning remain unverified.
- **Docker image / full notebook execution:** the Docker image and every notebook cell as a single fresh run have not been verified. Selected setup, source preparation, real GPU inference, training and comparison steps ran in Colab with the documented repairs; do not equate that with a complete fresh-notebook verification.
- **GitHub Actions:** remote quality checks succeeded for commit `5363bbcf31038f424c0868113dee60616106f606` on Python 3.11, 3.12 and 3.13 ([recorded run](https://github.com/Mutevu-Joel/AI-Upskilling-Capstone-Project/actions/runs/46463340148)). This is distinct from local and GPU integration checks, and does not assert that every historical or later commit passed.

Before authoritative community use, resolve the source edition/OCR issues and satisfy the release gates in `EVALUATION.md`. The public evidence-search prototype is explicitly labelled as unreviewed and does not grant permission or host the experimental adapter.
