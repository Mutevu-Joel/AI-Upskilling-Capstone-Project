# Verification record — 30 November 2026

This record distinguishes executed checks from implemented but unexecuted experiments. It is not a legal, model-quality or production-readiness certification.

## Executed locally

- Python 3.12.14, macOS x86_64; no CUDA GPU used.
- `ruff check .`, `ruff format --check .`, and strict `mypy src/msituguide`: passed.
- `pytest --cov=msituguide --cov-report=term-missing`: **69 tests passed**, approximately **85% statement coverage**. The optional UI was included. Fixtures/fakes test unavailable ML interfaces; coverage is not evidence that real Gemma generation/training ran.
- Wheel and source distribution built with `python -m build`; the wheel installed and the CLI ran. `pip check` found no broken requirements.
- All three actual official-hosted PDFs downloaded and SHA-256 checked; the corpus contains **427 passages**. Corpus fingerprint: `1b81f970dcb9f2e003dc6e4aa15409253b20169ac7b86e7b465f638887246d34`.
- Actual English and Kiswahili retrieval returned source passages. An explicit Act-section request returned section 49 across PDF pages 36–38, rather than unrelated rules with the same number. Current personal-permission requests were referred, including in Kiswahili.
- Local Streamlit health endpoint returned `ok`; browser interaction verified query submission, source passages/version warnings and Kiswahili referral. Automated Streamlit tests also exercised missing-corpus and successful-query states.
- The unreviewed training export was rejected as intended. Synthetic unit fixtures exercised approval, split isolation, completion-only loss masking, corpus/base-revision adapter checks and tamper detection. They are not forestry training examples.

## Actual embedding experiment

Downloaded and ran `intfloat/multilingual-e5-small`, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, on all 427 passages. All passed the 512-token budget check. The saved matrix has shape **427 × 384**, float32, with SHA-256 `6e91d1cfe6bbdbe357432ba53a425721b76c11e96e016793c579bfcf5c8a3c10`.

An Intel-macOS native threading crash was reproduced when combining encoder/search operations. Limiting FAISS/PyTorch to one CPU thread and defaulting `OMP_NUM_THREADS=1` before native initialization resolved the reproduced case; the hybrid evaluation then completed. The first attempted Xet download stalled; standard Hugging Face HTTP transfer with `HF_HUB_DISABLE_XET=1` completed. These are runtime compatibility observations, not model-quality improvements.

Selected installed optional versions: torch 2.2.2 (Intel-Mac wheel), Transformers 4.57.6, sentence-transformers 3.4.1, FAISS 1.16.0, PEFT 0.22.0, NumPy 1.26.4, pandas 2.3.3, Streamlit 1.67.0. PEFT emits deprecation warnings for this older Torch/Transformers combination. Use a separately verified modern CUDA environment for real training; this record does not certify a GPU recipe run.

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

- **Gemma generation and model-vs-model benchmarks:** the actual loading attempt reached the account-access gate and returned an actionable authentication error. No Gemma response quality was measured; evidence-mode results were not substituted.
- **LoRA training:** not run. There are no approved forestry training answers, trained adapters, training-loss curves or achieved fine-tuning scores. Expert source review, approved bilingual examples, account-owner model access and a CUDA runtime are required.
- **Human evaluation:** not performed. Source currency/applicability, citation entailment, factual accuracy, response coverage and Kiswahili meaning remain unverified.
- **Docker image / full Colab execution:** supplied but not executed end-to-end locally.
- **GitHub Actions:** workflow supplied; local checks above are distinct from remote CI status.

Before any community-facing deployment, resolve the source edition/OCR issues and satisfy the release gates in `EVALUATION.md`.
