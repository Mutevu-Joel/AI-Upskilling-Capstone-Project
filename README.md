# MsituGuide

An evidence-first English–Kiswahili forestry research assistant for the **Conservation Tech** capstone, aligned with Google DeepMind's AI Research Foundations course.

Ask about firewood, grazing, honey, medicinal plants, or community forest association (CFA) participation. Inspect the actual source passage, PDF page, version and review status behind each response.

**Research prototype, not legal advice or permission.** The supplied official document snapshots await forestry/legal review. One government portal revision label conflicts with its linked PDF. Current local permissions, fees and closures cannot be established from this collection. Do not deploy this as an authoritative public service.

## Use the deployed prototype

**[Open MsituGuide](https://mutevu-joel.github.io/AI-Upskilling-Capstone-Project/)** — search the actual 427-passage collection in English or Kiswahili, inspect source pages/versions, and test safe referrals. Questions are processed in your browser, not sent to an application server or stored in a question database.

GitHub Pages hosts **evidence retrieval, not GPU Gemma inference**. Real Gemma integration and a completed free-T4 LoRA research run are provided through Python/Colab. The run used 60 synthetic training examples, 20 validation examples and three epochs; validation loss fell from 4.3451 to 3.9514. This is not a factual-accuracy score. Start with the [capstone handoff](docs/CAPSTONE_HANDOFF.md), [data card](docs/DATA_CARD.md), [model card](docs/MODEL_CARD.md) and [executed verification](docs/VERIFICATION.md).

## Run the working evidence demo

Python 3.11 or 3.12 is recommended. Run commands from this repository's root.

The Colab workflow also accounts for Python 3.13: its ML dependencies select NumPy 2.1+ instead of trying to compile NumPy 1.x. Older Python environments retain NumPy 1.x for compatibility with legacy Torch wheels. Use the notebook's runtime preflight and real-inference smoke check to verify a particular GPU environment; passing unit tests is not proof that model inference or training ran.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui,dev]'
msituguide prepare
streamlit run src/msituguide/ui.py --server.address 127.0.0.1
```

`prepare` downloads three checksum-pinned PDFs from the State Department for Forestry website, verifies their bytes, excludes covers/contents, and builds page/section-aware passages. Raw PDFs, model caches and private experiment artifacts remain ignored. The web app includes the derived legislative passages and attribution/version metadata in `web/public/`, with checksums. Subsequent preparation runs use verified local copies. An unexpected source change fails closed for inspection.

Evidence mode works without a GPU, paid API, Hugging Face login, or model weights. **It retrieves quotations, not generated answers.** Kiswahili mode provides Kiswahili guidance around the original English quotations; it does not pretend those quotations have been translated.

```bash
msituguide ask 'What does the 2016 forest Act say about honey and CFA agreements?'
msituguide ask 'Sheria ya Misitu ya 2016 inasema nini kuhusu ukusanyaji wa mitishamba?' --language sw
msituguide ask 'Can I collect firewood in Karura today?'
msituguide doctor
```

The last question should refer you to the responsible forest station, not grant permission. No questions or personal identifiers are persisted by the app. Avoid entering sensitive data; infrastructure/browser logs are outside the app's privacy guarantee.

## Optional multilingual retrieval and Gemma

```bash
python -m pip install -e '.[ml]'
msituguide embed
msituguide --retrieval hybrid ask 'Makubaliano ya CFA yanahusianaje na haki za asali?' --language sw
```

Hybrid retrieval combines BM25 with `intfloat/multilingual-e5-small` embeddings and exact FAISS search using reciprocal rank fusion. The embedding model revision and corpus fingerprint are recorded. Lexical mode is an inspectable baseline with a small bilingual glossary, not a multilingual language model.

The hybrid is experimental: it underperformed the lexical baseline on the provisional Kiswahili retrieval fixtures. See the honest [verification record](docs/VERIFICATION.md); no factual-accuracy target has been certified.

For local generation, first accept [Gemma's terms](https://huggingface.co/google/gemma-3-1b-it) using your own account and authenticate **locally**:

```bash
hf auth login
msituguide --backend gemma --retrieval hybrid ask 'Explain the forest agreement context for CFA honey collection.'
```

Start with Gemma 3 **1B Instruct**. `--model-id google/gemma-3-4b-it` supports a separately evaluated larger-model experiment, subject to access and memory. Pin `--model-revision COMMIT_SHA` for repeatable comparisons; a loaded model's resolved revision is recorded in benchmark manifests. No remote model code is enabled. A configured Gemma failure is reported, not silently replaced with a fake model response.

Generation uses token-level JSON-schema constraints with `lm-format-enforcer`: status values, field types, answer length and available passage IDs are restricted during decoding. The application still validates the result and refuses invalid/truncated output. This controls structure, **not factual accuracy, citation entailment or translation quality**; independent human evaluation remains required.

Real Gemma 3 1B inference has now run on CPU and a free Colab T4. The paired English/Kiswahili diagnostic exposed repeated citation IDs and an English response to the Kiswahili prompt; the application rejected both outputs. This is an executed integration check, **not a passing bilingual-quality evaluation or a trained forestry model**. See the [verification record](docs/VERIFICATION.md) for exact revisions, runtime conditions and limitations.

On supported CUDA systems only:

```bash
python -m pip install -e '.[ml,quantization]'
msituguide --backend gemma --quantization int4 ask 'What is a community forest association?'
```

The int4 recipe uses NF4 and a GPU-appropriate computation dtype. CPU evidence mode remains the portable default. The lecture memory calculator uses decimal GB; real activations, KV cache, optimizer precision, quantization metadata and framework overhead differ:

```bash
msituguide memory --params 8e9 --bytes-per-param 2 --activation-gb 10
# simplified training estimate: 74.0 GB
```

## Evaluate before adapting

```bash
msituguide evaluate --split test --output reports/test-lexical
msituguide --retrieval hybrid evaluate --split test --output reports/test-hybrid
msituguide --backend gemma --retrieval hybrid benchmark --split test --output reports/gemma-1b
msituguide review-summary reports/gemma-1b/human-review.csv
```

There are **100 author-generated candidate prompts**: 50 paired English/Kiswahili scenarios, split by scenario into 60 train / 20 validation / 20 test prompts (seed 42). All retain their **unreviewed** status. The synthetic research task below derives verbatim-excerpt and application-template targets; it does not turn them into expert legal gold data or evidence that the proposal's accuracy targets were reached.

`evaluate` measures only candidate-section retrieval and deterministic routing against provisional labels. `benchmark` runs actual model outputs and creates a blank human-rating worksheet; it requires model access. Factual correctness, citation entailment, appropriate action and Kiswahili meaning require independent expert review. Blank ratings stay unmeasured. See [evaluation protocol](docs/EVALUATION.md).

### Completed synthetic prototype experiment

The explicit research path learns output format, exact incomplete excerpts and bilingual framing—not expert legal interpretation. It preserves pending review statuses and excludes test scenarios. On a fresh authenticated CUDA runtime with the prepared corpus:

```bash
python -m pip install -e '.[train]'
msituguide export-research-training --output .msituguide/research-contract-v1
msituguide --model-revision dcc83ea841ab6100d6b47a070329e1ba4cf78752 train .msituguide/research-contract-v1 --research --epochs 3 --output adapters/research-contract-001
python scripts/run_research_comparison.py --adapter adapters/research-contract-001/adapter --output reports/research-comparison
msituguide --backend gemma --allow-research-adapter --adapter-dir adapters/research-contract-001/adapter ask 'What is a community forest association?'
```

Existing experiment directories are not overwritten. The loader verifies adapter checksums, corpus and pinned base model. See the runtime compatibility repairs and actual results in [VERIFICATION.md](docs/VERIFICATION.md); lower synthetic validation loss does not certify community use.

### Separate review-gated legal-answer LoRA

Fine-tuning is **not** a replacement for current sources. The ordinary legal-answer exporter still requires approved sources and reference answers; it cannot silently treat the research dataset as reviewed:

1. Have qualified reviewers verify source versions/applicability and create an approved registry; rebuild with `msituguide prepare --sources path/to/reviewed-sources.json`.
2. Have forestry/legal and bilingual reviewers correct candidate labels and supply approved reference answers in a separate JSONL file. Keep test scenarios held out.
3. Export reviewed train/validation data and run the optional experiment:

```bash
python -m pip install -e '.[train]'
msituguide embed
msituguide --backend gemma --retrieval hybrid benchmark --cases path/to/reviewed-cases.jsonl --split test --output reports/reviewed-base
msituguide --retrieval hybrid export-training --cases path/to/reviewed-cases.jsonl --output .msituguide/training
msituguide train .msituguide/training --output adapters/experiment-001 --epochs 3
msituguide --backend gemma --retrieval hybrid --adapter-dir adapters/experiment-001/adapter benchmark --cases path/to/reviewed-cases.jsonl --split test --output reports/adapter-001
```

The recipe freezes the base model, applies rank-4 LoRA to query/value projections, masks prompt/padding loss, uses validation-based early stopping and saves adapter/experiment metadata. It rejects silent token truncation. Compare the adapter against the **same unadapted model** on the same untouched cases. [Colab starter](notebooks/colab_workflow.ipynb) and [course alignment](docs/COURSE_ALIGNMENT.md).

Use the same pinned base revision and reviewed corpus for both benchmarks. The adapter loader checks the corpus fingerprint/base model and uses the recorded base revision rather than silently loading a newer `main`.

## Engineering

```bash
ruff check .
ruff format --check .
mypy src/msituguide
pytest --cov=msituguide --cov-report=term-missing
python -m build
```

Core tests do not download models or contact government services. Network ingestion and model inference are separate integration steps. Configuration is explicit via CLI flags or `MSITUGUIDE_*` environment variables; `.env.example` is documentation and is not automatically loaded. Global CLI flags precede the command.

Project documentation:

- [Capstone handoff, judging criteria and demonstration](docs/CAPSTONE_HANDOFF.md)
- [Architecture, trust boundaries and limitations](docs/ARCHITECTURE.md)
- [Data sources, licensing and review requirements](docs/DATA_CARD.md)
- [Model card and unverified capabilities](docs/MODEL_CARD.md)
- [Evaluation and release gates](docs/EVALUATION.md)
- [Mapping to the Google Skills course](docs/COURSE_ALIGNMENT.md)
- [Executed checks and remaining experiments](docs/VERIFICATION.md)

This is original capstone implementation code, not a claim of affiliation with Google, Kenya Forest Service, Kenya Law, or the State Department for Forestry. Third-party documents, models and teaching materials retain their respective terms.
