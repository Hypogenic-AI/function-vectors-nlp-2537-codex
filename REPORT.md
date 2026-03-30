## 1. Executive Summary
Research question: can function vectors (originally validated on simple tasks) generalize to summarization, and can they reveal default summarization constraints in aligned LLMs?

Key finding: a function-vector-inspired black-box method (contrastive summary embedding vectors + vector-selected anchor exemplars) produced directional behavior changes but did **not** significantly improve control compliance over prompt-only controls after FDR correction on this pilot (24 examples per target).

Practical implication: for API-only LLM usage, prompt control remains the stronger baseline on constraint satisfaction, while representation-derived vectors currently look more useful for analysis (revealing default priors such as brevity/compression behavior) than for reliable control gains.

## 2. Goal
Hypothesis tested:
- H1: function-vector-style interventions can steer summarization attributes.
- H2: steering direction matches vector construction polarity.
- H3: vector steering outperforms prompt-only control.
- H4: effects transfer across datasets.

Why it matters:
- Summarization is deployed widely and needs controllability beyond brittle prompt wording.
- If compact latent directions transfer to summarization, we gain a path toward mechanistic control and interpretability of alignment priors.

Problem solved:
- First end-to-end test in this workspace of function-vector-inspired summarization control with real API calls on multiple summarization datasets.

Expected impact:
- Clarifies current feasibility and limitations for translating function-vector ideas from simple tasks to long-form generation.

## 3. Data Construction
### Dataset Description
| Dataset | Source | Split Sizes (train/val/test) | Domain |
|---|---|---:|---|
| CNN/DailyMail subset | HF `cnn_dailymail/3.0.0` local copy | 2000 / 500 / 500 | News summarization |
| XSum subset | HF `xsum` local copy | 2000 / 500 / 500 | Extreme single-sentence news summarization |
| SAMSum | HF `knkarthick/samsum` local copy | 14731 / 818 / 819 | Dialogue summarization |

Known limitations:
- Subset-scale for CNN/DailyMail and XSum (resource finder subset), so effect estimates are noisy.
- News/dialogue domains differ substantially, so transfer effects can be confounded by style shift.

### Example Samples
| Dataset | Source Snippet | Reference Snippet |
|---|---|---|
| CNN/DailyMail | "The Palestinian Authority officially became the 123rd member of the International Criminal Court..." | "Membership gives the ICC jurisdiction over alleged crimes committed in Palestinian territories..." |
| XSum | "Prison Link Cymru had 1,099 referrals... some ex-offenders were living rough..." | "There is a 'chronic' need for more housing for prison leavers in Wales..." |
| SAMSum | "Hannah: Hey, do you have Betty's number?... Ask Larry..." | "Hannah needs Betty's number but Amanda doesn't have it..." |

### Data Quality
(Computed and saved in `results/dataset_quality.csv`)
- Missing values: 0.0% source and 0.0% reference for all three datasets.
- Duplicate sources: CNN/DailyMail 110, XSum 1, SAMSum 569.
- 3-sigma source-length outliers: CNN 26, XSum 49, SAMSum 275.
- 3-sigma reference-length outliers: CNN 4, XSum 34, SAMSum 134.

### Preprocessing Steps
1. Loaded datasets from local Arrow stores with `datasets.load_from_disk`.
2. Selected fields per dataset (`article/highlights`, `document/summary`, `dialogue/summary`).
3. Random sampling with fixed seed (42):
- vector construction set: 20 CNN train examples.
- evaluation: 8 test examples per dataset.
4. Token normalization for metric computation (alphanumeric lowercasing).
5. Computed n-gram overlap and ROUGE metrics per output.

### Train/Val/Test Splits
- Original dataset splits preserved.
- This study used:
- Vector training: CNN train sample (n=20).
- Main evaluation: test split samples for each dataset (n=8 each).
- Validation split not used for model tuning (no training in this black-box API setup).

## 4. Experiment Description
### Methodology
#### High-Level Approach
Because API models do not expose internal activations, I used a function-vector-inspired proxy:
1. Generate contrastive summaries (short vs long, extractive vs abstractive).
2. Embed outputs with `text-embedding-3-large`.
3. Compute mean contrast directions (summary-space vectors).
4. Use vector-aligned exemplar selection as a steering intervention.
5. Compare against prompt-only controls and no-control baseline.

#### Why This Method?
- Preserves the core function-vector idea (contrastive direction representing function).
- Works with real production APIs (no simulated agents).
- Alternative rejected: direct hidden-state injection (not available for closed API models).

### Implementation Details
#### Tools and Libraries
- Python 3.12.8
- openai 2.30.0
- datasets 4.8.4
- pandas 3.0.1
- numpy 2.4.4
- scipy 1.17.1
- rouge-score 0.1.2
- matplotlib 3.10.8
- seaborn 0.13.2

#### Algorithms/Models
- Generation model: `gpt-4.1-mini` (fallback `gpt-4.1` if needed).
- Embedding model: `text-embedding-3-large`.
- Steering vectors:
- length vector = centroid(short) - centroid(long)
- style vector = centroid(extractive) - centroid(abstractive)

#### Hyperparameters
| Parameter | Value | Selection Method |
|---|---:|---|
| seed | 42 | fixed reproducibility |
| temperature | 0.2 | low-variance generation |
| max_output_tokens | 220 | accommodates long control target |
| vector_train_size | 20 | pilot-scale budgeted run |
| eval_per_dataset | 8 | pilot-scale across 3 datasets |
| exemplar_count | 2 | small anchor context to limit token cost |

#### Training Procedure / Analysis Pipeline
1. Build contrastive summary bank on CNN train sample.
2. Compute centroids/vectors and save (`results/function_vectors.json`).
3. Run conditions per example:
- `no_control`
- `prompt_only` for each target
- `vector_steered` for each target
4. Evaluate ROUGE + control metrics + compliance.
5. Run paired tests (t-test + Wilcoxon), bootstrap CIs, FDR correction.

### Experimental Protocol
#### Reproducibility Information
- Number of runs for averaging: 1 run (deterministic-ish low-temperature API sampling).
- Random seed: 42.
- Hardware detected: 2x NVIDIA GeForce RTX 3090 (24GB each), but experiments were API-based (GPU not used for inference).
- Batch size / mixed precision: N/A (no local model training or batched GPU inference in this API-based study).
- Execution time: ~14 minutes for experiment + analysis scripts.

#### Evaluation Metrics
- ROUGE-1/2/L: lexical overlap with references.
- Summary word count: direct length-control metric.
- Extractive trigram overlap: proxy for extractive behavior.
- Compliance: threshold-based binary success per target.

### Raw Results
#### Tables
Overall non-baseline comparison:

| Method | ROUGE-L (mean±std) | Compliance (mean±std) | Summary Words (mean±std) | Extractive Overlap (mean±std) |
|---|---|---|---|---|
| Prompt-only | 0.163 ± 0.081 | 0.844 ± 0.365 | 102.8 ± 53.1 | 0.234 ± 0.222 |
| Vector-steered | 0.174 ± 0.089 | 0.802 ± 0.401 | 98.2 ± 53.4 | 0.212 ± 0.213 |

Default (no-control) behavior:
- pooled mean summary words: 98.0
- pooled extractive trigram overlap: 0.196
- pooled ROUGE-L: 0.179

Per-dataset default constraints (`results/default_constraints.csv`):
- CNN/DailyMail: summary_wc 131.75, extractive_overlap 0.186
- XSum: summary_wc 118.13, extractive_overlap 0.252
- SAMSum: summary_wc 44.13, extractive_overlap 0.150

#### Visualizations
- `results/plots/compliance_by_condition.png`
- `results/plots/length_control_boxplot.png`
- `results/plots/style_control_boxplot.png`
- `results/plots/default_length_by_dataset.png`

#### Output Locations
- Results CSV: `results/eval_outputs.csv`
- Raw outputs JSONL: `results/eval_outputs.jsonl`
- Statistical tests: `results/stat_tests.csv`
- Aggregates: `results/summary_stats.csv`
- Vectors: `results/function_vectors.json`
- Plots: `results/plots/`

## 5. Result Analysis
### Key Findings
1. Vector steering did not beat prompt-only control on compliance overall (0.802 vs 0.844).
2. Vector steering improved mean ROUGE-L over prompt-only (0.174 vs 0.163), but still below no-control baseline (0.179).
3. Directional changes were mixed:
- short target stayed fully compliant (both 1.00), with slightly shorter vector-steered outputs.
- long and extractive targets degraded under vector steering on SAMSum/XSum.
4. No comparison survived FDR < 0.05 (0/24 significant tests).

### Hypothesis Testing Results
- H0: no paired difference between vector-steered and prompt-only on target metrics/compliance.
- Best uncorrected p-values were for extractive overlap reductions (e.g., SAMSum extractive target p=0.010; XSum extractive target p=0.022), but both lost significance after FDR correction (q=0.244 and q=0.246).
- Example effect size: SAMSum extractive overlap, Cohen’s d = -1.233 (large negative effect, meaning vector steering reduced extractiveness vs prompt-only).
- Conclusion: insufficient evidence for H3 (vector > prompt-only). H1/H2 only weakly supported in limited directions; H4 not supported robustly.

### Comparison to Baselines
- Versus prompt-only:
- ROUGE-L improved slightly (+0.011 absolute) with vector steering.
- Compliance dropped (-0.042 absolute).
- Versus no-control:
- Both controlled methods lower ROUGE-L than no-control average.

### Surprises and Insights
- The vector intervention acted as a mild regularizer improving lexical quality while weakening explicit constraint adherence for some targets.
- Extractive target was unexpectedly fragile under vector-steered exemplars, especially on SAMSum and XSum.

### Error Analysis
Common failure modes:
- `long` target on short-dialogue data (SAMSum): model resisted very long outputs.
- `extractive` target on highly abstractive news (XSum): vector-steered examples sometimes encouraged paraphrasing.
- Occasional target drift when exemplar style conflicted with domain style.

### Limitations
- API black-box proxy, not true hidden-state injection.
- Small sample size (n=8 per dataset test subset).
- Single run; no multi-seed variance for API stochasticity.
- No human factuality evaluation.
- Cost telemetry not instrumented in this pilot.

## 6. Conclusions
Function-vector-inspired summarization steering is feasible in an API setting and can induce measurable behavior shifts, but this pilot does not show statistically reliable compliance gains over strong prompt-only controls. The method is currently more convincing as an interpretability probe than as a control mechanism.

Implications:
- Practical: prompt-only remains the default choice for strict controllability in this setup.
- Theoretical: summarization appears to involve stronger task/domain priors that are not easily overridden by lightweight vector-derived anchors.

Confidence in findings: moderate for pilot-scale conclusions, low for definitive generalization due to sample size and proxy limitations.

## 7. Next Steps
### Immediate Follow-ups
1. Increase evaluation set size (>=100 per target) and run multi-seed repeats.
2. Add a true open-weight activation-injection experiment (e.g., Llama-family) to compare against API proxy steering.
3. Tune exemplar-selection objective by explicitly optimizing for target compliance rather than cosine blend only.

### Alternative Approaches
- Combine vector anchors with iterative self-critique control loops.
- Learn attribute-specific linear probes and use them for rejection sampling.

### Broader Extensions
- Extend to factuality/coverage constraints with entity-level scoring.
- Test cross-model transfer of learned vectors (GPT-4.1 -> GPT-5 family).

### Open Questions
- Which parts of summarization behavior are genuinely linear in representation space?
- Are default summarization constraints alignment-induced, pretraining-induced, or both?
- Can vector methods be made robust without sacrificing quality/compliance trade-offs?

## 8. Validation Checklist
### Code Validation
- All scripts run without errors in `.venv`.
- Reproducibility check passed: `results/eval_outputs.csv` hash was identical across two full reruns.
- Paths are workspace-relative and portable within this repository.
- Random seed is fixed (`42`) in experiment code.
- No train/test leakage in evaluation setup (vector construction uses CNN train; evaluation uses test subsets).

### Scientific Validation
- Paired statistical tests used for matched examples (t-test + Wilcoxon).
- Bootstrap confidence intervals and effect sizes are reported.
- Multiple-comparison correction applied (Benjamini-Hochberg FDR).
- Conclusions are constrained to pilot-scale evidence.
- Alternative explanations (domain shift, proxy steering limits, sample size) are documented.

### Documentation Validation
- Planning, implementation, analysis, and reporting artifacts are present.
- Plot files have titles, axes labels, and legends.
- Reproduction steps and output paths are documented in `README.md`.

## References
- Todd et al., *Function Vectors in Large Language Models* (2023/2024).
- Turner et al., *Steering Language Models with Activation Engineering* (2023).
- Zou et al., *Representation Engineering* (2023).
- He et al., *CTRLsum* (2020).
- Kurisinkel & Chen, *Controllable Multi-document Summarization with LLMs* (2023).
- Do et al., *Exploring Iterative Controllable Summarization with LLMs* (2024).
- Ouyang et al., *InstructGPT* (2022).
