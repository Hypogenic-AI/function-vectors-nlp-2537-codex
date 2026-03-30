# Resources Catalog

## Summary
This catalog lists papers, datasets, and code repositories gathered for the research topic **Function Vectors for Summarization**.

## Papers
Total papers downloaded: 10

| Title | Authors | Year | File | Key Info |
|------|---------|------|------|----------|
| Function Vectors in Large Language Models | Todd et al. | 2023/2024 | papers/2310.15213_function_vectors_in_large_language_models.pdf | Core function-vector mechanism |
| Steering Language Models With Activation Engineering | Turner et al. | 2023 | papers/2308.10248_steering_language_models_with_activation_engineering.pdf | ActAdd steering baseline |
| Representation Engineering | Zou et al. | 2023 | papers/2310.01405_representation_engineering_a_top_down_approach_to_ai_transparency.pdf | RepReading/RepControl |
| Steering Llama 2 via CAA | Rimsky et al. | 2023 | papers/2312.06681_steering_llama_2_via_contrastive_activation_addition.pdf | Contrastive activation steering |
| CTRLsum | He et al. | 2020 | papers/2012.04281_ctrlsum_towards_generic_controllable_text_summarization.pdf | Controllable summarization baseline |
| Controllable Multi-document Summarization with LLMs | Kurisinkel, Chen | 2023 | papers/2310.03473_controllable_multi_document_summarization_with_llms.pdf | Coverage/coherence control |
| Information-Theoretic Distillation for Reference-less Summarization | Ryu et al. | 2024 | papers/2403.13780_information_theoretic_distillation_for_reference_less_summarization.pdf | Reference-less quality objective |
| Exploring Iterative Controllable Summarization with LLMs | Do et al. | 2024 | papers/2411.12460_exploring_iterative_controllable_summarization_with_llms.pdf | Iterative control metrics |
| InstructGPT | Ouyang et al. | 2022 | papers/2203.02155_training_language_models_to_follow_instructions_with_human_feedback.pdf | Alignment constraints context |
| PEGASUS | Zhang et al. | 2020 | papers/1912.08777_pegasus_pre_training_with_extracted_gap_sentences_for_abstractive_summarization.pdf | Strong summarization pretraining |

See `papers/README.md` for details.

## Datasets
Total datasets downloaded: 3

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| CNN/DailyMail (subset) | HF `cnn_dailymail/3.0.0` | 3,000 examples | News summarization | datasets/cnn_dailymail_3_0_0/ | train/val/test = 2000/500/500 |
| XSum (subset) | HF `xsum` | 3,000 examples | Extreme summarization | datasets/xsum/ | train/val/test = 2000/500/500 |
| SAMSum | HF `knkarthick/samsum` | 16,368 examples | Dialogue summarization | datasets/samsum/ | full splits downloaded |

See `datasets/README.md` for download/loading instructions.

## Code Repositories
Total repositories cloned: 5

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| ctrl-sum | https://github.com/salesforce/ctrl-sum | Controllable summarization baseline | code/ctrl-sum/ | Includes scripts/checkpoints |
| function_vectors | https://github.com/ericwtodd/function_vectors | Official function vector code | code/function_vectors/ | Directly aligned with hypothesis |
| representation-engineering | https://github.com/andyzoujm/representation-engineering | RepE tooling | code/representation-engineering/ | rep-reading / rep-control pipelines |
| CAA | https://github.com/nrimsky/CAA | Contrastive activation steering | code/CAA/ | Layerwise steering/eval scripts |
| activation_steering | https://github.com/cma1114/activation_steering | Practical steering experiments | code/activation_steering/ | Useful hook/eval notebooks |

See `code/README.md` for detailed notes.

## Resource Gathering Notes

### Search Strategy
- Attempted local `paper-finder` script first.
- Fallback to arXiv and Semantic Scholar due service/rate-limit issues.
- Prioritized papers connecting latent activation vectors with summarization controllability.

### Selection Criteria
- Direct relevance to function vectors / representation steering.
- Direct relevance to controllable summarization.
- Availability of code or practical methods for reproduction.

### Challenges Encountered
- `paper-finder` produced empty output in this run.
- arXiv API and some Semantic Scholar queries returned HTTP 429.
- Worked around by targeted known-paper retrieval via direct arXiv PDF links.

### Gaps and Workarounds
- Some recent controllable summarization papers lack clear official code links.
- Added adjacent implementation repos (RepE/CAA/activation steering) as practical substitutes.

## Recommendations for Experiment Design
1. **Primary datasets**: CNN/DailyMail + XSum for main evaluation; SAMSum for transfer test.
2. **Baseline methods**: Prompt-only control, CTRLsum-style explicit control, no-control decoding.
3. **Evaluation metrics**: ROUGE + constraint compliance/failure rate + iteration count.
4. **Code to adapt/reuse**: `function_vectors` for extraction/intervention, `representation-engineering`/`CAA` for vector construction and layerwise steering infrastructure.

## Research Execution Log (2026-03-30)
- Implemented experiment scripts:
  - `src/run_experiments.py`
  - `src/analyze_results.py`
- Used real OpenAI API models for all generation/embedding calls.
- Generated outputs in `results/` including:
  - `eval_outputs.csv`, `eval_outputs.jsonl`
  - `function_vectors.json`
  - `summary_stats.csv`, `stat_tests.csv`
  - `default_constraints.csv`, `dataset_quality.csv`
  - plots in `results/plots/`
- Final write-up completed in `REPORT.md` and summarized in `README.md`.
