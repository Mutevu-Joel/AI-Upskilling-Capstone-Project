# Model card

## Intended configuration

- Generator: `google/gemma-3-1b-it`, pretrained instruction-tuned Gemma 3; optional separately evaluated `google/gemma-3-4b-it` inference experiment.
- Retrieval encoder: `intfloat/multilingual-e5-small`, optional; a pinned resolved revision is saved with the embedding matrix.
- Portable baseline: BM25 with a small explicit English–Kiswahili glossary; **no language model generation** in evidence-only mode.
- Everyday-answer layer: 23 source-anchored, developer-authored bilingual topic summaries with explicit local-confirmation steps. This is deterministic application content, **not a new Gemma capability or training result**. The summaries and original English quotations are labelled separately.
- Adaptation: a completed rank-4 LoRA research experiment on the 1B model's query/value projections, using the synthetic excerpt/format task in the data card. Expert legal-answer training remains separately gated. The project owner's experiment bundle contains the adapter; base weights are not redistributed.

Gemma access is gated. The account owner must accept the model terms and authenticate locally; the project does not accept terms on their behalf. Model and embedding licences remain separate from the project code and document-source terms.

## Inference and training controls

Weights are loaded using safetensors and `trust_remote_code=False`. A mutable model revision is resolved once; tokenizer and weights use the same resolved commit. Gemma's user/assistant chat template is used, with application instructions in the user turn rather than an unsupported system role. Input budgets are checked before inference; source text is not silently truncated.

On CPU, inference uses float32. On supported CUDA systems it uses bfloat16 only when natively supported (not merely emulated), otherwise float16. T4 therefore selects float16. Optional bitsandbytes int8 or NF4 quantization is explicitly CUDA-only in this project. Lower precision saves weight memory but can change numerical behaviour and response quality; measure task performance, latency and actual peak memory before accepting it. The simple calculator is not a capacity guarantee.

The optional LoRA recipe uses seed 42, learning rate 5e-5, batch size 1 with accumulation 8, up to 3 epochs by default, completion-only labels, masked padding, validation loss, early stopping and safe adapter serialization. It requires a CUDA GPU. An adapter and its base model/revision must be evaluated together, with no test-set training. Saving an adapter is not proof it improves grounding or translation.

## Capability and release limits

No achieved factual-accuracy, citation-entailment, Kiswahili-quality or production-readiness claim is made. Code-path tests using synthetic fixtures cannot establish model quality. A valid citation ID can still accompany an unsupported claim. Small models may omit exceptions, hallucinate procedural steps, produce invalid JSON, mishandle Kiswahili, or over-refer safe questions.

The application cannot grant permissions, issue permits, resolve disputes, supply certified translations, confirm local facts, or replace a forestry/legal professional. The source snapshots themselves await review. Never present a response as an official Kenya Forest Service decision.

Record actual completed checks and unavailable experiments in `VERIFICATION.md`. If actual generation or training has not run, report that explicitly rather than substituting evidence-mode outputs or provisional retrieval metrics.

The initial CPU/T4 inference diagnostic failed citation validation and the Kiswahili-language requirement. The research fine-tuning run below has now completed; independent human factual/translation evaluation has not. The response-format decoder is not a language detector or factual verifier.

## Completed research adaptation

Base model `google/gemma-3-1b-it`, revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`; training code `c8f45ac5ffa70fccfeed4bdeb5e475b67ff31d6b`. Executed on a free Colab Tesla T4 using Python 3.13.16, Torch 2.14.1+cu130, Transformers 4.57.6 and PEFT 0.21.2. Native bfloat16 was unavailable, so training used float16 with float32 LoRA parameters. Colab's incompatible preinstalled torchao 0.10.0 was updated to 0.16.0; its optional C++ extension remained unavailable and was not used by this unquantized experiment.

The fixed backbone has approximately one billion parameters. **372,736 parameters** were trainable out of **1,000,258,688**, with LoRA rank 4, alpha 8, dropout 0.05, query/value projections, learning rate 5e-5, batch size 1, gradient accumulation 8, completion-only loss, gradient checkpointing and seed 42. Three epochs took **123.9844 seconds** of Trainer-reported training time. Peak allocated memory in the training process was **7.058 GB**, not total device usage across other processes.

| Synthetic validation measurement | Loss |
| --- | --- |
| Before training | 4.345061779 |
| After epoch 1 | 4.134496689 |
| After epoch 2 | 4.003162384 |
| After epoch 3 | 3.951419353 |

Lower loss shows improved fit to these templates/excerpts, **not improved factual accuracy, legal safety or Kiswahili meaning**. The data contain 60 training and 20 validation examples; no nominal test scenario was included. The [original training manifest](experiments/research-contract-v1/training.json) and [comparison summary](experiments/research-contract-v1/comparison.json) preserve the machine-generated measurements. See `VERIFICATION.md` for actual generation comparisons and failures. The final adapter safetensors SHA-256 is `e13b3b24e11ba3ba111d5f80f7995b7e43fa14cc615182f0fa9ad3ae6a6b2c36`.

Research adapters require `--allow-research-adapter`; the loader verifies base model, pinned revision, source-corpus fingerprint and recorded artifact checksums. They do not become approved by being loadable. The deployed GitHub Pages app uses browser evidence retrieval, **not a hosted Gemma model**; the real model is run through the Python/Colab workflow. Gemma terms and use restrictions remain applicable to the adapter.
