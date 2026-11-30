# Verification record — 30 November 2026

This record distinguishes executed checks from implemented but unexecuted experiments. It is not a legal, model-quality or production-readiness certification.

## Executed locally

- Python 3.12.14, macOS x86_64; no CUDA GPU used.
- `ruff check .`, `ruff format --check .`, and strict `mypy src/msituguide`: passed.
- `PYTHONPATH=src pytest --cov=msituguide --cov-report=term-missing`: **86 tests passed**, **85% statement coverage**. The suite also covers the actual character-level output-schema parser, notebook source, checkpoint reporting and hardware precision selection. Fixtures/fakes test unavailable ML interfaces; coverage is not evidence that real Gemma generation/training ran. See the separately executed inference checks below.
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

## Not executed / still required

- **Model-vs-model benchmarks:** the actual two-question Gemma checks above ran; the complete three-arm held-out comparison has not. No human factual/translation rating or achieved proposal target is claimed; evidence-mode results were not substituted for model inference.
- **LoRA training:** not run. There are no approved forestry training answers, trained adapters, training-loss curves or achieved fine-tuning scores. Account access and a CUDA runtime have now been demonstrated; expert source review and approved bilingual train/validation answers remain missing. Training export still refuses the unreviewed candidates.
- **Human evaluation:** not performed. Source currency/applicability, citation entailment, factual accuracy, response coverage and Kiswahili meaning remain unverified.
- **Docker image / full notebook execution:** the Docker image and every notebook cell as a single fresh run have not been verified. Selected setup, source preparation and real GPU inference steps ran in Colab with the documented repairs; do not equate that with a complete training workflow run.
- **GitHub Actions:** remote quality checks succeeded for commit `af25ddb34d7b1bb0eb321d56358dde556d156135` on Python 3.11, 3.12 and 3.13 ([recorded run](https://github.com/Mutevu-Joel/AI-Upskilling-Capstone-Project/actions/runs/46448630024)). This is distinct from local and GPU integration checks, and does not assert that every historical or later commit passed.

Before any community-facing deployment, resolve the source edition/OCR issues and satisfy the release gates in `EVALUATION.md`.
