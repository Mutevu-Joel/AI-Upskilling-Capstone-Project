# Alignment with AI Research Foundations

Reviewed against the [Google Skills learning path](https://www.skills.google/paths/3135) and the official [Google DeepMind course repository](https://github.com/google-deepmind/ai-foundations) at commit **5338de78c28ecd87548a3b003038b095abf5cb93**. This implementation applies the course's experimental method; it does not claim every course lab has been reproduced or every training experiment completed.

| Course concept | Application here | Evidence in code |
| --- | --- | --- |
| Language data and representations | Preserve raw PDFs; retain Unicode, negation, version, page and section; page-aware overlapping chunks | `ingest.py`, `sources.py` |
| Representation and retrieval | Inspectable BM25 baseline; optional multilingual E5 embeddings; FAISS and reciprocal rank fusion | `retrieval.py` |
| Transformer / instruction models | Pretrained Gemma 3 IT; actual tokenizer chat template; user/assistant turns without an unsupported system role | `generation.py` |
| Fine-tuning | Executed frozen-backbone rank-4 LoRA; query/value projections; completion-only loss; transparent synthetic research targets separate from expert-approved data | `training.py`, `research.py` |
| Alignment and responsible use | Data/model cards, conservative routing, trusted citation construction, expert review and explicit limitations | `policy.py`, `service.py`, these docs |
| Acceleration and memory | 1B first; separately evaluate 4B; optional CUDA int8/NF4; lecture memory calculator | `generation.py`, `memory.py` |
| Capstone preparation | Define community context, source provenance, intended users, exclusions, data quality and impact | `DATA_CARD.md`, `ARCHITECTURE.md` |
| Capstone experimentation | Baseline before adaptation; scenario-grouped splits, blank human-review worksheet, independent bilingual evaluation, explicit experiment metadata | `evaluation.py`, `training.py` |

## Specific course material consulted

- [Conversational worked example, lab 8.7](https://github.com/google-deepmind/ai-foundations/blob/5338de78c28ecd87548a3b003038b095abf5cb93/course_8/gdm_lab_8_7_conversation_worked_example.ipynb): contextual QA and response diversity. Here, 50 original paired scenarios cover information seeking, ambiguity, local conditions, unsafe requests and out-of-scope questions. They are candidates, not validated answers.
- [Data preparation, lab 8.8](https://github.com/google-deepmind/ai-foundations/blob/5338de78c28ecd87548a3b003038b095abf5cb93/course_8/gdm_lab_8_8_conversation_stage_2_prepare_your_data_for_building_your_model.ipynb): retain originals, clean cautiously, remove duplicate/conflicting examples, split data before training, use input/output examples and a data card. Paired translations stay in the same split here; training export excludes test scenarios.
- [Training and evaluation, lab 8.9](https://github.com/google-deepmind/ai-foundations/blob/5338de78c28ecd87548a3b003038b095abf5cb93/course_8/gdm_lab_8_9_conversation_stage_3_train_and_evaluate_your_model.ipynb): compare baseline and adapted outputs on the same prompts, prevent overfitting, log experiments, test paraphrases, and use human evaluation. Word-overlap metrics are not used as proof of factual correctness.
- [Gemma LoRA, lab 5.6](https://github.com/google-deepmind/ai-foundations/blob/5338de78c28ecd87548a3b003038b095abf5cb93/course_5/gdm_lab_5_6_fine_tune_gemma_with_lora.ipynb): small trainable adapters rather than full model training. Our optional recipe starts at rank 4 and learning rate 5e-5; these are starting hyperparameters, not measured optima.
- [GPU memory, lab 7.4](https://github.com/google-deepmind/ai-foundations/blob/5338de78c28ecd87548a3b003038b095abf5cb93/course_7/gdm_lab_7_4_estimate_gpu_memory.ipynb): parameter + gradient + two Adam states + activations. The provided 8B/bfloat16/10 GB example is tested at 74 GB. The estimator deliberately states its simplifying assumptions.

## Deliberate implementation choices

The course demonstrates training with Keras. This project uses Hugging Face Transformers and PEFT for local inference and optional LoRA, with equivalent concepts rather than copied notebook code. It reuses pretrained representations instead of training a language model from scratch: the available forestry corpus is small, version-sensitive, and cannot itself establish safe response behaviour.

RAG is the first experiment. A real free-T4 LoRA experiment now uses a clearly labelled synthetic excerpt/format task, preserving scenario splits and recording data/model/code hashes, losses and hardware. This fits the hackathon's prototype scope without silently treating synthetic questions or targets as expert annotations. Legal-interpretation training remains gated on actual review. The course's example hyperparameters do not substitute for project-specific evaluation.

Course material retains its original attribution and licences (see its repository). This project does not redistribute course notebooks or represent Google as the author of this implementation.

## Module 8 responsible innovation review

The [module 8 review](MODULE_8_REVIEW.md) applies the conversational pathway to the finished prototype. It includes a fictional community scenario, stakeholder power and engagement, a governance brief, a sustainability plan, and release gates for expert and community review. It distinguishes completed technical work from proposed consultation and personal learning reflections.
