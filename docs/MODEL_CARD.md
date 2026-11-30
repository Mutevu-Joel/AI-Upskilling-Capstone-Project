# Model card

## Intended configuration

- Generator: `google/gemma-3-1b-it`, pretrained instruction-tuned Gemma 3; optional separately evaluated `google/gemma-3-4b-it` inference experiment.
- Retrieval encoder: `intfloat/multilingual-e5-small`, optional; a pinned resolved revision is saved with the embedding matrix.
- Portable baseline: BM25 with a small explicit English–Kiswahili glossary; **no language model generation** in evidence-only mode.
- Optional adaptation: rank-4 LoRA on the 1B model's query/value projection layers, trained only after reviewed sources/reference answers exist. This repository does not contain a trained forestry adapter or new model weights.

Gemma access is gated. The account owner must accept the model terms and authenticate locally; the project does not accept terms on their behalf. Model and embedding licences remain separate from the project code and document-source terms.

## Inference and training controls

Weights are loaded using safetensors and `trust_remote_code=False`. A mutable model revision is resolved once; tokenizer and weights use the same resolved commit. Gemma's user/assistant chat template is used, with application instructions in the user turn rather than an unsupported system role. Input budgets are checked before inference; source text is not silently truncated.

On CPU, inference uses float32. On supported CUDA systems it uses bfloat16 only when natively supported (not merely emulated), otherwise float16. T4 therefore selects float16. Optional bitsandbytes int8 or NF4 quantization is explicitly CUDA-only in this project. Lower precision saves weight memory but can change numerical behaviour and response quality; measure task performance, latency and actual peak memory before accepting it. The simple calculator is not a capacity guarantee.

The optional LoRA recipe uses seed 42, learning rate 5e-5, batch size 1 with accumulation 8, up to 3 epochs by default, completion-only labels, masked padding, validation loss, early stopping and safe adapter serialization. It requires a CUDA GPU. An adapter and its base model/revision must be evaluated together, with no test-set training. Saving an adapter is not proof it improves grounding or translation.

## Capability and release limits

No achieved factual-accuracy, citation-entailment, Kiswahili-quality or production-readiness claim is made. Code-path tests using synthetic fixtures cannot establish model quality. A valid citation ID can still accompany an unsupported claim. Small models may omit exceptions, hallucinate procedural steps, produce invalid JSON, mishandle Kiswahili, or over-refer safe questions.

The application cannot grant permissions, issue permits, resolve disputes, supply certified translations, confirm local facts, or replace a forestry/legal professional. The source snapshots themselves await review. Never present a response as an official Kenya Forest Service decision.

Record actual completed checks and unavailable experiments in `VERIFICATION.md`. If actual generation or training has not run, report that explicitly rather than substituting evidence-mode outputs or provisional retrieval metrics.

Actual CPU/T4 inference has run, but the two-language development diagnostic did not pass the application's citation validation or Kiswahili-language requirement. No fine-tuning or human quality evaluation has run. The response-format decoder is not a language detector or factual verifier.
